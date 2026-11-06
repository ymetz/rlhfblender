import asyncio
import base64
import importlib.util
import json
import logging
import os
import re
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Any, Literal

import cv2
import numpy as np
from databases import Database
from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from rlhfblender.data_collection import framework_selector
from rlhfblender.data_collection.episode_recorder import (
    BenchmarkSummary,
)
from rlhfblender.data_handling import database_handler as db_handler
from rlhfblender.data_models.feedback_models import FeedbackType, UnprocessedFeedback
from rlhfblender.data_models.global_models import (
    Environment,
    EpisodeID,
    Experiment,
)
from rlhfblender.utils import convert_to_serializable, process_env_name

database = Database(os.environ.get("RLHFBLENDER_DB_HOST", "sqlite:///rlhfblender.db"))

router = APIRouter(prefix="/data")
logger = logging.getLogger(__name__)
survey_file_lock = Lock()


MUJOCO_MODEL_XML_BY_ENV = {
    # Start deliberately small. This keeps the browser viewer path honest while
    # leaving room to add more environments once their asset bundles are tested.
    # MetaWorld's "sweep-into" task uses the special table-with-hole model.
    # The similarly named sawyer_sweep_v3.xml is the plain sweep task.
    "metaworld-sweep-into-v3": Path("sawyer_xyz") / "sawyer_table_with_hole.xml",
}


def _get_metaworld_assets_root() -> Path:
    spec = importlib.util.find_spec("metaworld")
    if spec is None or not spec.submodule_search_locations:  # pragma: no cover - depends on optional env package
        raise HTTPException(status_code=404, detail="MetaWorld assets are not installed")
    return Path(next(iter(spec.submodule_search_locations))).resolve() / "assets"


def _get_mujoco_model_root_xml(env_name: str) -> tuple[Path, Path]:
    normalized_env_name = process_env_name(env_name)
    model_relpath = MUJOCO_MODEL_XML_BY_ENV.get(normalized_env_name)
    if model_relpath is None:
        raise HTTPException(status_code=404, detail=f"No browser MuJoCo model bundle registered for {env_name}")

    assets_root = _get_metaworld_assets_root()
    root_xml_path = (assets_root / model_relpath).resolve()
    if not root_xml_path.is_file():
        raise HTTPException(status_code=404, detail=f"MuJoCo model XML not found for {env_name}")
    return assets_root, root_xml_path


@lru_cache(maxsize=8)
def _collect_mujoco_bundle_files(assets_root: Path, root_xml_path: Path) -> tuple[Path, ...]:
    """
    Collect the XML include graph and referenced binary assets for one model.

    MetaWorld's XML asset paths are authored relative to the top-level task XML,
    while `<include>` paths are relative to the XML file containing them. MuJoCo
    follows that convention when the top-level XML is loaded from disk, so we
    preserve it when building the browser-side virtual file system manifest.
    """

    xml_files: set[Path] = set()
    asset_files: set[Path] = set()

    def visit_xml(xml_path: Path) -> None:
        resolved_xml_path = xml_path.resolve()
        if resolved_xml_path in xml_files:
            return
        if not resolved_xml_path.is_file():
            raise HTTPException(status_code=404, detail=f"MuJoCo XML include not found: {resolved_xml_path.name}")
        if not resolved_xml_path.is_relative_to(assets_root):
            raise HTTPException(status_code=400, detail="MuJoCo XML include escapes the asset root")

        xml_files.add(resolved_xml_path)
        tree = ET.parse(resolved_xml_path)
        for element in tree.iter():
            file_attr = element.get("file")
            if not file_attr:
                continue

            if element.tag == "include":
                visit_xml((resolved_xml_path.parent / file_attr).resolve())
                continue

            asset_path = (root_xml_path.parent / file_attr).resolve()
            if not asset_path.is_relative_to(assets_root):
                raise HTTPException(status_code=400, detail="MuJoCo asset path escapes the asset root")
            if not asset_path.is_file():
                raise HTTPException(status_code=404, detail=f"MuJoCo asset not found: {asset_path.name}")
            asset_files.add(asset_path)

    visit_xml(root_xml_path)
    return tuple(sorted(xml_files | asset_files))


@router.get("/get_available_frameworks", response_model=list[str])
def get_available_frameworks():
    """
    Return a list of all available frameworks
    :return:
    """
    return framework_selector.get_framework_list()


@router.get("/get_algorithms", response_model=list[str])
def get_algorithms(selected_framework: str):
    """
    Return a list of all available algorithms for the given framework
    :param selected_framework:
    :return:
    """
    return framework_selector.get_connector(selected_framework).get_algorithms()


class BenchmarkModel(BaseModel):
    """
    A request model for a single benchmark run
    """

    env_id: str = ""
    benchmark_id: str = ""
    checkpoint_step: int = -1


class VideoRequestModel(BenchmarkModel):
    episode_id: int = -1


class BenchmarkResponseModel(BaseModel):
    n_steps: int
    models: list[BenchmarkSummary]
    env_space_info: dict


class FeedbackModel(BenchmarkModel):
    episode_id: int = -1
    feedback: dict | None = None
    feedback_type: FeedbackType = FeedbackType.rating
    feedback_time: float = -1.0


@router.get("/get_rewards", response_model=list, tags=["DATA"])
async def get_rewards(
    env_name: str,
    benchmark_id: int,
    checkpoint_step: int,
    episode_num: int,
):
    """Return step rewards a list for the selected episode"""
    # Replace with your rewards file path
    rewards = np.load(
        os.path.join(
            "data",
            "rewards",
            process_env_name(env_name),
            f"{process_env_name(env_name)}_{benchmark_id}_{checkpoint_step}",
            f"rewards_{episode_num}.npy",
        ),
    )

    return rewards.tolist()


@router.get("/get_uncertainty", response_model=list, tags=["DATA"])
async def get_uncertainty(
    env_name: str,
    benchmark_id: int,
    checkpoint_step: int,
    episode_num: int,
):
    """Return step rewards a list for the selected episode"""
    uncertainty_path = os.path.join(
        "data",
        "uncertainty",
        process_env_name(env_name),
        f"{process_env_name(env_name)}_{benchmark_id}_{checkpoint_step}",
        f"uncertainty_{episode_num}.npy",
    )

    if not os.path.exists(uncertainty_path):
        logger.warning(
            "Uncertainty file missing for env=%s benchmark=%s checkpoint=%s episode=%s (%s)",
            env_name,
            benchmark_id,
            checkpoint_step,
            episode_num,
            uncertainty_path,
        )
        return []

    uncertainty = np.load(uncertainty_path)

    return uncertainty.tolist()


@router.get("/get_video", response_class=FileResponse)
async def get_video(
    env_name: str,
    benchmark_id: int,
    checkpoint_step: int,
    episode_num: int,
):
    # Replace with your video file path
    return FileResponse(
        os.path.join(
            "data",
            "renders",
            process_env_name(env_name),
            f"{process_env_name(env_name)}_{benchmark_id}_{checkpoint_step}",
            f"{episode_num}.mp4",
        ),
        media_type="video/mp4",
    )


@router.get("/get_mujoco_model_manifest", response_model=dict[str, Any], tags=["DATA"])
async def get_mujoco_model_manifest(env_name: str):
    """
    Return the XML/include/asset manifest needed to reconstruct a MuJoCo model
    inside the browser's virtual filesystem.
    """

    assets_root, root_xml_path = _get_mujoco_model_root_xml(env_name)
    bundle_files = _collect_mujoco_bundle_files(assets_root, root_xml_path)
    return {
        "env_name": process_env_name(env_name),
        "root_xml": str(root_xml_path.relative_to(assets_root)),
        "files": [str(path.relative_to(assets_root)) for path in bundle_files],
    }


@router.get("/get_mujoco_asset_file", response_class=FileResponse, tags=["DATA"])
async def get_mujoco_asset_file(env_name: str, path: str):
    """
    Stream one file from a registered MuJoCo model bundle.

    The manifest endpoint defines the allow-listed model root; requests are
    still constrained to the MetaWorld asset directory to prevent traversal.
    """

    assets_root, root_xml_path = _get_mujoco_model_root_xml(env_name)
    allowed_files = set(_collect_mujoco_bundle_files(assets_root, root_xml_path))
    requested_path = (assets_root / path).resolve()
    if not requested_path.is_relative_to(assets_root) or requested_path not in allowed_files:
        raise HTTPException(status_code=404, detail="MuJoCo asset not found")
    return FileResponse(requested_path)


@router.get("/get_mujoco_trajectory", response_model=dict[str, Any], tags=["DATA"])
async def get_mujoco_trajectory(
    env_name: str,
    benchmark_id: int,
    checkpoint_step: int,
    episode_num: int,
):
    """
    Return a browser-friendly sequence of MuJoCo states for trajectory replay.

    Existing MetaWorld recordings already store the exact state pair we need
    (`qpos`, `qvel`) under `data/env_states`, so this keeps the first viewer path
    compatible with data that has already been collected.
    """

    env_component = process_env_name(env_name)
    env_states_path = (
        Path("data")
        / "env_states"
        / env_component
        / f"{env_component}_{benchmark_id}_{checkpoint_step}"
        / f"env_states_{episode_num}.npy"
    )
    if not env_states_path.is_file():
        raise HTTPException(status_code=404, detail="MuJoCo trajectory state file not found")

    raw_states = np.load(env_states_path, allow_pickle=True)
    states: list[dict[str, list[float]]] = []
    for raw_state in raw_states:
        try:
            state_item = raw_state[0] if isinstance(raw_state, (list, np.ndarray)) and len(raw_state) > 0 else raw_state
            if hasattr(state_item, "item") and not isinstance(state_item, dict):
                try:
                    state_item = state_item.item()
                except Exception:
                    pass
            if isinstance(state_item, dict):
                state_payload = state_item.get("state") if isinstance(state_item.get("state"), dict) else state_item
            else:
                state_payload = None
            if not isinstance(state_payload, dict):
                continue
            qpos = np.asarray(state_payload.get("qpos"), dtype=float)
            qvel = np.asarray(state_payload.get("qvel", state_payload.get("qval")), dtype=float)
            if qpos.size == 0 or qvel.size == 0:
                continue
            states.append({"qpos": qpos.tolist(), "qvel": qvel.tolist()})
        except (TypeError, ValueError, IndexError):
            continue

    if not states:
        raise HTTPException(status_code=404, detail="No MuJoCo-compatible states found in trajectory")

    return {
        "env_name": env_component,
        "states": states,
    }


@router.get("/get_thumbnail", response_class=FileResponse)
async def get_thumbnail(
    env_name: str,
    benchmark_id: int,
    checkpoint_step: int,
    episode_num: int,
):
    """
    Should return a telling thumbnail at some point, right now just fetches
    the first frame of an episode.
    """
    return FileResponse(
        os.path.join(
            "data",
            "thumbnails",
            process_env_name(env_name),
            f"{process_env_name(env_name)}_{benchmark_id}_{checkpoint_step}",
            f"{episode_num}.jpg",
        ),
        media_type="image/jpg",
    )


class DetailRequest(BaseModel):
    env_name: str
    benchmark_id: int
    checkpoint_step: int
    episode_num: int


class SingleStepDetailRequest(DetailRequest):
    step: int


@router.post("/get_single_step_details", response_model=dict[str, Any], tags=["DATA"])
async def get_single_step_details(request: SingleStepDetailRequest):
    """
    Returns a dictionary containing all the data for a single step: the action distribution, the action, the reward,
    the info dict, and action space.
    """
    action_space = {}
    db_env = await db_handler.get_single_entry(database, Environment, key=request.env_name, key_column="registration_id")
    if db_env is not None:
        action_space = db_env.action_space_info

    episode_path = os.path.join(
        "data",
        "episodes",
        process_env_name(request.env_name),
        f"{process_env_name(request.env_name)}_{request.benchmark_id}_{request.checkpoint_step}",
        f"benchmark_{request.episode_num}.npz",
    )

    try:
        episode_benchmark_data = np.load(
            episode_path,
            allow_pickle=True,
        )
    except FileNotFoundError:
        logger.warning("Episode file not found for single-step details: %s", episode_path)
        return convert_to_serializable(
            {
                "action_distribution": [0.0],
                "action": 0,
                "reward": 0.0,
                "info": {},
                "action_space": action_space,
            },
        )

    probs = episode_benchmark_data["probs"] if "probs" in episode_benchmark_data else []
    actions = episode_benchmark_data["actions"] if "actions" in episode_benchmark_data else []
    rewards = episode_benchmark_data["rewards"] if "rewards" in episode_benchmark_data else []
    infos = episode_benchmark_data["infos"] if "infos" in episode_benchmark_data else []

    if len(actions) == 0 or len(rewards) == 0 or len(infos) == 0:
        logger.warning("Episode data incomplete for single-step details: %s", episode_path)
        return convert_to_serializable(
            {
                "action_distribution": [0.0],
                "action": 0,
                "reward": 0.0,
                "info": {},
                "action_space": action_space,
            },
        )

    safe_step = int(np.clip(request.step, 0, len(actions) - 1))

    try:
        action_distribution = probs[safe_step] if len(probs) > safe_step else [0.0]
    except IndexError:
        action_distribution = [0.0]
    action = actions[safe_step]
    reward = rewards[safe_step]
    info = infos[safe_step]

    return convert_to_serializable(
        {
            "action_distribution": action_distribution,
            "action": action,
            "reward": reward,
            "info": info,
            "action_space": action_space,
        }
    )


@router.post("/get_actions_for_episode", response_model=list[int | float | list[float]], tags=["DATA"])
async def get_actions_for_episode(request: DetailRequest):
    """
    Returns a list of all actions for a given episode
    """
    episode_benchmark_data = np.load(
        os.path.join(
            "data",
            "episodes",
            process_env_name(request.env_name),
            f"{process_env_name(request.env_name)}_{request.benchmark_id}_{request.checkpoint_step}",
            f"benchmark_{request.episode_num}.npz",
        ),
        allow_pickle=True,
    )

    return episode_benchmark_data["actions"].tolist()


class SaveFeatureFeedbackRequest(BaseModel):
    session_id: str


@router.post("/save_feature_feedback")
async def save_feature_feedback(request: Request, image: UploadFile = None):

    save_image_name = request.query_params.get("save_image_name", None)

    image = image or File(...)
    import base64
    import io

    from PIL import Image

    contents = await image.read()

    contents_str = contents.decode("utf-8")

    # Remove the first part of the string "data:image/png;base64,"
    contents_str = contents_str.replace("data:image/png;base64,", "")

    img = Image.open(io.BytesIO(base64.b64decode(contents_str)))

    # Save image
    os.makedirs(os.path.join("logs", "feature_feedback"), exist_ok=True)
    img.save(os.path.join("logs", "feature_feedback", save_image_name + ".png"))

    return {"message": "Image saved successfully"}


class ActionLabelRequest(BaseModel):
    envId: str


class ClusterFrameRequest(BaseModel):
    """Request model for extracting frames from cluster selection"""

    cluster_indices: list[int]  # List of step indices within their respective episodes
    episode_data: list[dict]  # List of episode information for each trajectory
    max_states_to_show: int = 12


@router.post("/get_action_label_urls", response_model=list[str])
async def get_action_label_urls(request: ActionLabelRequest):
    """
    Returns a list of urls for the action labels of the given environment
    """
    db_env = await db_handler.get_single_entry(database, Environment, key=request.envId, key_column="registration_id")
    if db_env is None:
        return []
    db_env_name = process_env_name(db_env.env_name)

    # Check in data/action_labels/<env_name> for all files
    action_label_dir = os.path.join("data", "action_labels", db_env_name)
    if not os.path.isdir(action_label_dir):
        return []
    action_label_files = [file for file in os.listdir(action_label_dir) if file.endswith(".png") or file.endswith(".svg")]

    # Return the urls
    return [f"/action_labels/{db_env_name}/{file}" for file in action_label_files]


@router.post("/get_cluster_frames", response_model=list[str])
async def get_cluster_frames(request: ClusterFrameRequest):
    """
    Extract frames from videos for cluster selection.
    Returns base64-encoded images for the specified steps from each trajectory.
    Each cluster_index corresponds to a step within its respective episode.
    """
    try:
        frame_images = []

        # Process each cluster index with its corresponding episode data
        for cluster_index, episode_info in zip(request.cluster_indices, request.episode_data):
            # Extract episode details
            env_name = episode_info.get("env_name", "")
            benchmark_id = episode_info.get("benchmark_id", 0)
            checkpoint_step = episode_info.get("checkpoint_step", 0)
            episode_num = episode_info.get("episode_num", 0)

            # Construct video path using same pattern as get_video endpoint
            video_path = os.path.join(
                "data",
                "renders",
                process_env_name(env_name),
                f"{process_env_name(env_name)}_{benchmark_id}_{checkpoint_step}",
                f"{episode_num}.mp4",
            )

            if not os.path.exists(video_path):
                # Skip if video doesn't exist but log the issue
                print(f"Warning: Video not found at {video_path}")
                continue

            # Extract frame at the specified step index within this episode
            frame_base64 = extract_frame_from_video(video_path, cluster_index)
            if frame_base64:
                frame_images.append(frame_base64)

        return frame_images

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error extracting frames: {e!s}")


def extract_frame_from_video(video_path: str, frame_index: int) -> str | None:
    """
    Extract a specific frame from a video file and return as base64-encoded string.
    """
    try:
        # Open the video file
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            return None

        # Set frame position
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)

        # Read the frame
        ret, frame = cap.read()
        cap.release()

        if not ret:
            return None

        # Convert BGR to RGB
        # frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_rgb = frame

        # Encode frame as JPEG
        _, buffer = cv2.imencode(".jpg", frame_rgb, [cv2.IMWRITE_JPEG_QUALITY, 90])

        # Convert to base64
        frame_base64 = base64.b64encode(buffer).decode("utf-8")

        return f"data:image/jpeg;base64,{frame_base64}"

    except Exception as e:
        print(f"Error extracting frame from {video_path} at index {frame_index}: {e}")
        return None


@router.post("/reset_sampler")
async def reset_sampler(request: Request):
    """
    Resets the sampler for the given experiment
    """
    experiment_id = request.query_params.get("experiment_id", None)
    sampling_strategy = request.query_params.get("sampling_strategy", None)
    session_name = request.query_params.get("session_name", None)
    phase = request.query_params.get("phase", None)

    if experiment_id is None:
        return "No experiment id given"

    experiment: Experiment = await db_handler.get_single_entry(database, Experiment, key=experiment_id)
    environment = await db_handler.get_single_entry(database, Environment, key=experiment.env_id, key_column="registration_id")

    logger.info(
        "reset_sampler start: experiment_id=%s env_id=%s sampling_strategy=%s session_name=%s phase=%s",
        experiment_id,
        experiment.env_id,
        sampling_strategy,
        session_name,
        phase,
    )

    custom_logger_id = None
    if session_name:
        custom_logger_id = session_name
        if phase:
            custom_logger_id = f"{session_name}_phase_{phase}"

    try:
        session_id = await asyncio.wait_for(
            request.app.state.logger.reset(
                experiment,
                environment,
                custom_logger_id=custom_logger_id,
            ),
            timeout=15.0,
        )
    except asyncio.TimeoutError as exc:
        logger.error(
            "reset_sampler timeout while resetting logger. "
            "This is often caused by Google Sheets connectivity issues. "
            "Set RLHFBLENDER_LOGGER_TYPE=csv to disable remote sheets logging."
        )
        raise HTTPException(
            status_code=504,
            detail="Logger reset timed out (possible Google Sheets connectivity issue).",
        ) from exc

    print("Resetting sampler:", experiment_id, experiment.env_id, sampling_strategy)

    request.app.state.sampler.set_sampler(
        experiment, environment, request.app.state.logger, sampling_strategy=sampling_strategy
    )

    request.app.state.feedback_translator.set_translator(experiment, environment, request.app.state.logger)

    return {
        "session_id": session_id,
        "environment_id": experiment.env_id,
    }


@router.post("/step_sampler")
async def step_sampler(request: Request):
    """
    Steps the sampler to return the next batch of episodes
    """
    session_id = request.query_params.get("session_id", None)
    exp_id = request.query_params.get("experiment_id", None)

    if session_id is None or exp_id is None:
        return "No session id or experiment id given"

    # if trained, the database exp. will have an updated checkpoint list
    updated_experiment = await db_handler.get_single_entry(database, Experiment, key=exp_id)

    if updated_experiment is not None:
        request.app.state.sampler.step_sampler(updated_experiment)


@router.get("/get_all_episodes", response_model=list[EpisodeID])
async def get_all_episodes(request: Request):
    """
    Returns all episodes for the current configuration of the sampler
    :param request:
    :return:
    """
    return request.app.state.sampler.get_full_episode_list()


@router.post("/give_feedback")
async def give_feedback(request: Request):
    """
    Provides feedback for a given episode
    """
    ui_feedback = await request.json()
    if not ui_feedback:
        return "Empty feedback"

    for feedback in ui_feedback:
        feedback = UnprocessedFeedback(**feedback)
        request.app.state.feedback_translator.give_feedback(feedback.session_id, feedback)

    return "Feedback received"


class StudySurveyPhase(BaseModel):
    index: int
    total: int
    phase_type: Literal[
        "preference-only",
        "mixed-feedback",
        "visual-interactive-feedback",
        "standard",
    ]
    phase_kind: Literal["baseline", "mixed", "active-learning", "standard"]
    label: str


class StudySurveySubmission(BaseModel):
    participant_id: str
    session_id: str | None = None
    survey_schema: str = "rlhfblender-study-survey-v1"
    survey_type: Literal["demographics", "phase", "overall"]
    submitted_at: str
    responses: dict[str, Any]
    phase: StudySurveyPhase | None = None


def _survey_log_directory() -> Path:
    return Path(os.environ.get("RLHFBLENDER_SURVEY_LOG_DIR", "logs/surveys"))


def _read_survey_document(file_path: Path, participant_id: str, survey_schema: str) -> dict[str, Any]:
    if not file_path.exists():
        now = datetime.now(UTC).isoformat()
        return {
            "survey_schema": survey_schema,
            "participant_id": participant_id,
            "created_at": now,
            "updated_at": now,
            "source_session_ids": [],
            "demographics": None,
            "phases": {},
            "overall": None,
        }

    try:
        document = json.loads(file_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=500, detail="Existing survey file could not be read safely") from exc

    if not isinstance(document, dict) or document.get("participant_id") != participant_id:
        raise HTTPException(status_code=409, detail="Survey file does not match the submitted participant ID")

    return document


def _write_survey_document(file_path: Path, document: dict[str, Any]) -> None:
    temporary_path = file_path.with_suffix(".json.tmp")
    try:
        temporary_path.write_text(
            json.dumps(document, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary_path, file_path)
    except OSError as exc:
        raise HTTPException(status_code=500, detail="Survey responses could not be written") from exc
    finally:
        temporary_path.unlink(missing_ok=True)


@router.post("/save_survey_response")
def save_survey_response(submission: StudySurveySubmission):
    """
    Save one participant's integrated study survey to a dedicated JSON file.

    Repeated submissions replace the matching survey section, so each
    participant has one demographics record, one record per phase type, and one
    overall-comparison record.
    """
    participant_id = submission.participant_id.strip()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", participant_id):
        raise HTTPException(
            status_code=422,
            detail="participant_id may only contain letters, numbers, dots, underscores, and hyphens",
        )
    if submission.survey_type == "phase" and submission.phase is None:
        raise HTTPException(status_code=422, detail="Phase metadata is required for a phase survey")
    if submission.phase is not None:
        if submission.phase.index < 1 or submission.phase.total < submission.phase.index:
            raise HTTPException(status_code=422, detail="Invalid phase index or total")

    survey_directory = _survey_log_directory()
    file_path = survey_directory / f"{participant_id}.json"
    received_at = datetime.now(UTC).isoformat()
    response_record = {
        "submitted_at": submission.submitted_at,
        "server_received_at": received_at,
        "session_id": submission.session_id,
        "responses": submission.responses,
    }

    with survey_file_lock:
        try:
            survey_directory.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise HTTPException(status_code=500, detail="Survey log directory could not be created") from exc

        document = _read_survey_document(file_path, participant_id, submission.survey_schema)
        document["survey_schema"] = submission.survey_schema
        document["updated_at"] = received_at
        source_session_ids = document.setdefault("source_session_ids", [])
        if submission.session_id and submission.session_id not in source_session_ids:
            source_session_ids.append(submission.session_id)

        if submission.survey_type == "demographics":
            document["demographics"] = response_record
        elif submission.survey_type == "overall":
            document["overall"] = response_record
        else:
            phase = submission.phase
            assert phase is not None
            document.setdefault("phases", {})[phase.phase_type] = {
                **response_record,
                "index": phase.index,
                "total": phase.total,
                "phase_type": phase.phase_type,
                "phase_kind": phase.phase_kind,
                "label": phase.label,
            }

        _write_survey_document(file_path, document)

    return {
        "status": "saved",
        "participant_id": participant_id,
        "survey_type": submission.survey_type,
        "phase_type": submission.phase.phase_type if submission.phase else None,
        "file": file_path.name,
    }


# Store for active human-in-the-loop training sessions (shared with dynamic_rlhf module)
active_rlhf_sessions = {}


@router.post("/submit_session")
async def submit_current_feedback(request: Request):
    """
    Submits the current feedback and call post-processing (duplication, common format, etc)
    Saves processed feedback for later integration with DynamicRLHF training.
    """
    session_id = request.query_params.get("session_id", None)
    save_dynamic_rlhf = request.query_params.get("saveDynamicRLHFFormat", "false").lower() == "true"

    if session_id is None:
        return "No session id given"

    # Process feedback through the feedback translator
    processed_feedback = request.app.state.feedback_translator.process()

    print(f"Current session_id: {session_id}")
    print(f"Processed feedback count: {len(processed_feedback) if processed_feedback else 0}")

    if processed_feedback is not None and save_dynamic_rlhf:
        # Save processed feedback as pickle file for training integration
        feedback_dir = f"sessions/{session_id}"
        os.makedirs(feedback_dir, exist_ok=True)

        # Also save in DynamicRLHF format for direct consumption by training
        from rlhfblender.data_collection.feedback_dataset_adapter import FeedbackDatasetAdapter

        dynamic_rlhf_file = os.path.join(feedback_dir, "dynamic_rlhf_feedback.pkl")
        success = FeedbackDatasetAdapter.save_dynamic_rlhf_format(processed_feedback, dynamic_rlhf_file)
        if success:
            print(f"Successfully saved DynamicRLHF format feedback to {dynamic_rlhf_file}")
        else:
            print("Failed to save DynamicRLHF format feedback")
    else:
        print("No processed feedback to save")

    return "Feedback submitted"
