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
from rlhfblender.utils.benchmark_paths import (
    load_start_states_metadata,
    normalize_start_id,
    resolve_artifact_path,
)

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


@router.get("/get_start_states", response_model=dict[str, Any], tags=["DATA"])
async def get_start_states(
    benchmark_id: int,
    checkpoint_step: int | None = None,
):
    """Return available starting positions / prompts and their labels for an experiment."""
    try:
        db_exp = await db_handler.get_single_entry(database, Experiment, key=benchmark_id)
    except TypeError:
        db_exp = None
    if db_exp is None:
        raise HTTPException(status_code=404, detail=f"Experiment {benchmark_id} not found")
    start_states = load_start_states_metadata(
        env_name=db_exp.env_id,
        benchmark_id=benchmark_id,
        checkpoint_step=checkpoint_step,
    )
    return {
        "benchmark_id": benchmark_id,
        "env_name": db_exp.env_id,
        "start_states": start_states,
    }


@router.get("/get_rewards", response_model=list, tags=["DATA"])
async def get_rewards(
    env_name: str,
    benchmark_id: int,
    checkpoint_step: int,
    episode_num: int,
    start_id: int = 0,
):
    """Return step rewards as a list for the selected episode"""
    rewards_path = resolve_artifact_path(
        category="rewards",
        env_name=env_name,
        benchmark_id=benchmark_id,
        checkpoint_step=checkpoint_step,
        episode_num=episode_num,
        start_id=start_id,
    )
    rewards = np.load(rewards_path)
    return rewards.tolist()


@router.get("/get_uncertainty", response_model=list, tags=["DATA"])
async def get_uncertainty(
    env_name: str,
    benchmark_id: int,
    checkpoint_step: int,
    episode_num: int,
    start_id: int = 0,
):
    """Return step uncertainty as a list for the selected episode"""
    uncertainty_path = resolve_artifact_path(
        category="uncertainty",
        env_name=env_name,
        benchmark_id=benchmark_id,
        checkpoint_step=checkpoint_step,
        episode_num=episode_num,
        start_id=start_id,
    )

    if not uncertainty_path.exists():
        logger.warning(
            "Uncertainty file missing for env=%s benchmark=%s checkpoint=%s start=%s episode=%s (%s)",
            env_name,
            benchmark_id,
            checkpoint_step,
            start_id,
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
    start_id: int = 0,
):
    video_path = resolve_artifact_path(
        category="renders",
        env_name=env_name,
        benchmark_id=benchmark_id,
        checkpoint_step=checkpoint_step,
        episode_num=episode_num,
        start_id=start_id,
    )
    return FileResponse(str(video_path), media_type="video/mp4")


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
    start_id: int = 0,
):
    """
    Return a browser-friendly sequence of MuJoCo states for trajectory replay.
    """

    env_component = process_env_name(env_name)
    env_states_path = resolve_artifact_path(
        category="env_states",
        env_name=env_component,
        benchmark_id=benchmark_id,
        checkpoint_step=checkpoint_step,
        episode_num=episode_num,
        start_id=start_id,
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


def _load_or_build_text_trajectory(
    env_name: str,
    benchmark_id: int,
    checkpoint_step: int,
    episode_num: int,
    start_id: int = 0,
) -> dict[str, Any] | None:
    """Load `data/text_trajectories/.../start_<sid>/episode_<episode_num>.json` or reconstruct & cache on demand."""
    from rlhfblender.data_collection.llm_text_trajectory_env import (
        build_text_trajectory_payload,
        is_text_environment_id,
        save_text_trajectory_json,
    )

    env_component = process_env_name(env_name)
    json_path = resolve_artifact_path(
        category="text_trajectories",
        env_name=env_component,
        benchmark_id=benchmark_id,
        checkpoint_step=checkpoint_step,
        episode_num=episode_num,
        start_id=start_id,
    )

    if json_path.is_file():
        try:
            return json.loads(json_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Failed to parse cached text trajectory %s: %s", json_path, exc)

    if not is_text_environment_id(env_name):
        return None

    env_states_path = resolve_artifact_path(
        category="env_states",
        env_name=env_component,
        benchmark_id=benchmark_id,
        checkpoint_step=checkpoint_step,
        episode_num=episode_num,
        start_id=start_id,
    )
    episode_npz_path = resolve_artifact_path(
        category="episodes",
        env_name=env_component,
        benchmark_id=benchmark_id,
        checkpoint_step=checkpoint_step,
        episode_num=episode_num,
        start_id=start_id,
    )

    raw_states = None
    actions = None
    rewards = None
    infos = None

    if env_states_path.is_file():
        raw_states = np.load(env_states_path, allow_pickle=True)
    if episode_npz_path.is_file():
        with np.load(episode_npz_path, allow_pickle=True) as ep_data:
            if "actions" in ep_data:
                actions = ep_data["actions"]
            if "rewards" in ep_data:
                rewards = ep_data["rewards"]
            if "infos" in ep_data:
                infos = ep_data["infos"]
            if raw_states is None and "env_states" in ep_data:
                raw_states = ep_data["env_states"]

    if raw_states is None and infos is None:
        return None

    payload = build_text_trajectory_payload(
        env_name=env_component,
        episode_num=episode_num,
        env_states=raw_states,
        actions=actions,
        rewards=rewards,
        infos=infos,
    )
    if payload is not None:
        try:
            write_path = resolve_artifact_path(
                category="text_trajectories",
                env_name=env_component,
                benchmark_id=benchmark_id,
                checkpoint_step=checkpoint_step,
                episode_num=episode_num,
                start_id=start_id,
                for_write=True,
            )
            save_text_trajectory_json(payload, write_path)
        except Exception as exc:
            logger.debug("Could not cache reconstructed text trajectory %s: %s", json_path, exc)
    return payload


@router.get("/get_text_trajectory", response_model=dict[str, Any], tags=["DATA"])
async def get_text_trajectory(
    env_name: str,
    benchmark_id: int,
    checkpoint_step: int,
    episode_num: int,
    start_id: int = 0,
):
    """Return structured JSON chat/chunk trajectory for text-based RL environments."""
    payload = _load_or_build_text_trajectory(
        env_name=env_name,
        benchmark_id=benchmark_id,
        checkpoint_step=checkpoint_step,
        episode_num=episode_num,
        start_id=start_id,
    )
    if payload is None:
        raise HTTPException(status_code=404, detail="No text trajectory available for this episode")
    return payload


@router.get("/get_thumbnail", response_class=FileResponse)
async def get_thumbnail(
    env_name: str,
    benchmark_id: int,
    checkpoint_step: int,
    episode_num: int,
    start_id: int = 0,
):
    """
    Should return a telling thumbnail at some point, right now just fetches
    the saved thumbnail of an episode.
    """
    thumb_path = resolve_artifact_path(
        category="thumbnails",
        env_name=env_name,
        benchmark_id=benchmark_id,
        checkpoint_step=checkpoint_step,
        episode_num=episode_num,
        start_id=start_id,
    )
    return FileResponse(str(thumb_path), media_type="image/jpg")


class DetailRequest(BaseModel):
    env_name: str
    benchmark_id: int
    checkpoint_step: int
    start_id: int = 0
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

    episode_path = str(
        resolve_artifact_path(
            category="episodes",
            env_name=request.env_name,
            benchmark_id=request.benchmark_id,
            checkpoint_step=request.checkpoint_step,
            episode_num=request.episode_num,
            start_id=request.start_id,
        )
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
        resolve_artifact_path(
            category="episodes",
            env_name=request.env_name,
            benchmark_id=request.benchmark_id,
            checkpoint_step=request.checkpoint_step,
            episode_num=request.episode_num,
            start_id=request.start_id,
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


class ClusterSegmentRange(BaseModel):
    start: int
    end: int


class ClusterFrameRequest(BaseModel):
    """Request model for extracting frames or consecutive-segment GIFs from cluster selection"""

    cluster_indices: list[int] = []  # Fallback single step indices within their respective episodes
    cluster_segments: list[ClusterSegmentRange] | None = None  # Optional [start, end] consecutive step ranges
    episode_data: list[dict]  # List of episode information for each trajectory/segment
    max_states_to_show: int = 9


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
    Extract animated GIFs for consecutive cluster segments (when `cluster_segments` is provided)
    or static JPEG frames for individual step indices (`cluster_indices`).
    """
    try:
        limit = max(1, int(request.max_states_to_show or 9))

        def _extract_batch() -> list[str]:
            frame_images: list[str] = []

            if request.cluster_segments is not None and len(request.cluster_segments) > 0:
                pairs = list(zip(request.cluster_segments, request.episode_data))[:limit]
                for seg_range, episode_info in pairs:
                    env_name = episode_info.get("env_name", "")
                    benchmark_id = episode_info.get("benchmark_id", 0)
                    checkpoint_step = episode_info.get("checkpoint_step", 0)
                    start_id = normalize_start_id(episode_info.get("start_id", 0))
                    episode_num = episode_info.get("episode_num", 0)

                    video_path = str(
                        resolve_artifact_path(
                            category="renders",
                            env_name=env_name,
                            benchmark_id=benchmark_id,
                            checkpoint_step=checkpoint_step,
                            episode_num=episode_num,
                            start_id=start_id,
                        )
                    )

                    if not os.path.exists(video_path):
                        print(f"Warning: Video not found at {video_path}")
                        frame_images.append("")
                        continue

                    media_data_uri = extract_segment_gif_from_video(
                        video_path,
                        seg_range.start,
                        seg_range.end,
                    )
                    frame_images.append(media_data_uri or "")

                return frame_images

            # Fallback: single-frame extraction per cluster_index
            for cluster_index, episode_info in list(zip(request.cluster_indices, request.episode_data))[:limit]:
                env_name = episode_info.get("env_name", "")
                benchmark_id = episode_info.get("benchmark_id", 0)
                checkpoint_step = episode_info.get("checkpoint_step", 0)
                start_id = normalize_start_id(episode_info.get("start_id", 0))
                episode_num = episode_info.get("episode_num", 0)

                video_path = str(
                    resolve_artifact_path(
                        category="renders",
                        env_name=env_name,
                        benchmark_id=benchmark_id,
                        checkpoint_step=checkpoint_step,
                        episode_num=episode_num,
                        start_id=start_id,
                    )
                )

                if not os.path.exists(video_path):
                    print(f"Warning: Video not found at {video_path}")
                    frame_images.append("")
                    continue

                frame_base64 = extract_frame_from_video(video_path, cluster_index)
                frame_images.append(frame_base64 or "")

            return frame_images

        return await asyncio.to_thread(_extract_batch)

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error extracting frames: {e!s}")


@router.post("/get_cluster_text_states", response_model=list[dict[str, Any]], tags=["DATA"])
async def get_cluster_text_states(request: ClusterFrameRequest):
    """Return structured text/chat step snippets for cluster inspection in text-based RL environments."""
    snippets: list[dict[str, Any]] = []
    for step_idx, episode_info in zip(request.cluster_indices, request.episode_data):
        env_name = str(episode_info.get("env_name", ""))
        benchmark_id = int(episode_info.get("benchmark_id", 0))
        checkpoint_step = int(episode_info.get("checkpoint_step", 0))
        start_id = normalize_start_id(episode_info.get("start_id", 0))
        episode_num = int(episode_info.get("episode_num", 0))

        payload = _load_or_build_text_trajectory(
            env_name=env_name,
            benchmark_id=benchmark_id,
            checkpoint_step=checkpoint_step,
            episode_num=episode_num,
            start_id=start_id,
        )
        if not payload or not payload.get("steps"):
            snippets.append(
                {
                    "episode_num": episode_num,
                    "step": int(step_idx),
                    "available": False,
                }
            )
            continue

        steps = payload["steps"]
        clamped_step = max(0, min(int(step_idx), len(steps) - 1))
        step_obj = steps[clamped_step]
        snippets.append(
            {
                "episode_num": episode_num,
                "step": int(step_idx),
                "available": True,
                "domain": payload.get("domain", ""),
                "prompt": payload.get("prompt", ""),
                "stage_label": step_obj.get("stage_label", f"Step {clamped_step}"),
                "strategy": step_obj.get("strategy"),
                "strategy_label": step_obj.get("strategy_label"),
                "new_chunk": step_obj.get("new_chunk"),
                "full_text": step_obj.get("full_text", ""),
                "chunks_count": len(step_obj.get("chunks") or []),
                "total_stages": payload.get("total_stages", len(steps)),
            }
        )
    return snippets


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


def extract_segment_gif_from_video(
    video_path: str,
    start_frame: int,
    end_frame: int,
    max_frames: int = 36,
    max_dim: int = 240,
) -> str | None:
    """
    Extract consecutive frames [start_frame, end_frame] from a video file and return
    an animated looping GIF data URI (or a JPEG data URI when start_frame == end_frame).
    """
    import io
    from PIL import Image

    try:
        s_idx = max(0, int(start_frame))
        e_idx = max(s_idx, int(end_frame))
        if s_idx == e_idx:
            return extract_frame_from_video(video_path, s_idx)

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return None

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if total_frames > 0:
            s_idx = min(s_idx, total_frames - 1)
            e_idx = min(max(s_idx, e_idx), total_frames - 1)

        if s_idx == e_idx:
            cap.release()
            return extract_frame_from_video(video_path, s_idx)

        cap.set(cv2.CAP_PROP_POS_FRAMES, s_idx)
        raw_frames: list[np.ndarray] = []
        target_count = e_idx - s_idx + 1
        for _ in range(target_count):
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            raw_frames.append(frame)
        cap.release()

        if not raw_frames:
            return None
        if len(raw_frames) == 1:
            _, buffer = cv2.imencode(".jpg", raw_frames[0], [cv2.IMWRITE_JPEG_QUALITY, 90])
            return f"data:image/jpeg;base64,{base64.b64encode(buffer).decode('utf-8')}"

        total_segment_len = len(raw_frames)
        if total_segment_len > max_frames:
            sample_positions = np.linspace(0, total_segment_len - 1, max_frames, dtype=int)
            raw_frames = [raw_frames[int(pos)] for pos in sample_positions]

        pil_frames: list[Image.Image] = []
        for frame_bgr in raw_frames:
            h, w = frame_bgr.shape[:2]
            if max(h, w) > max_dim and h > 0 and w > 0:
                scale = max_dim / float(max(h, w))
                new_w = max(1, int(round(w * scale)))
                new_h = max(1, int(round(h * scale)))
                frame_bgr = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            pil_frames.append(Image.fromarray(frame_rgb))

        effective_fps = min(max(fps if fps > 1.0 else 12.0, 8.0), 15.0)
        stride = max(1.0, float(total_segment_len) / float(len(pil_frames)))
        frame_ms = int(np.clip(round((1000.0 / effective_fps) * stride), 55, 220))
        durations = [frame_ms] * len(pil_frames)
        durations[-1] = max(frame_ms * 2, 280)

        gif_buffer = io.BytesIO()
        pil_frames[0].save(
            gif_buffer,
            format="GIF",
            save_all=True,
            append_images=pil_frames[1:],
            duration=durations,
            loop=0,
        )
        gif_base64 = base64.b64encode(gif_buffer.getvalue()).decode("utf-8")
        return f"data:image/gif;base64,{gif_base64}"

    except Exception as e:
        print(f"Error extracting segment GIF from {video_path} [{start_frame}..{end_frame}]: {e}")
        return None


MAX_ACTIVE_PARTICIPANT_SESSIONS = 256


def _ensure_session_stores(app_state: Any) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    if not hasattr(app_state, "session_samplers"):
        app_state.session_samplers = {}
    if not hasattr(app_state, "session_translators"):
        app_state.session_translators = {}
    if not hasattr(app_state, "session_loggers"):
        app_state.session_loggers = {}
    return app_state.session_samplers, app_state.session_translators, app_state.session_loggers


def _get_session_sampler(app_state: Any, session_id: str | None = None, experiment_id: int | str | None = None):
    samplers, _, _ = _ensure_session_stores(app_state)
    if session_id and session_id in samplers:
        return samplers[session_id]
    if experiment_id is not None:
        try:
            exp_int = int(experiment_id)
            for s in reversed(list(samplers.values())):
                if getattr(s, "experiment", None) is not None and int(s.experiment.id) == exp_int:
                    return s
        except (TypeError, ValueError):
            pass
    if samplers:
        return next(reversed(samplers.values()))
    return app_state.sampler


def _get_session_translator(app_state: Any, session_id: str | None = None):
    _, translators, _ = _ensure_session_stores(app_state)
    if session_id and session_id in translators:
        return translators[session_id]
    if translators:
        return next(reversed(translators.values()))
    return app_state.feedback_translator


@router.post("/reset_sampler")
async def reset_sampler(request: Request):
    """
    Resets an isolated sampler, feedback translator, and logger for a participant session.
    """
    from rlhfblender.data_collection.feedback_translator import FeedbackTranslator
    from rlhfblender.data_collection.sampler import Sampler

    experiment_id = request.query_params.get("experiment_id", None)
    sampling_strategy = request.query_params.get("sampling_strategy", None) or "sequential"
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

    create_logger_fn = getattr(request.app.state, "create_logger", None)
    session_logger = create_logger_fn(experiment, environment) if callable(create_logger_fn) else request.app.state.logger

    try:
        session_id = await asyncio.wait_for(
            session_logger.reset(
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

    print("Resetting isolated session sampler:", session_id, experiment_id, experiment.env_id, sampling_strategy)

    samplers, translators, loggers = _ensure_session_stores(request.app.state)

    session_sampler = Sampler(experiment, environment, os.path.join("data", "renders"), logger=session_logger)
    session_sampler.set_sampler(experiment, environment, session_logger, sampling_strategy=sampling_strategy)

    session_translator = FeedbackTranslator(experiment, environment, logger=session_logger)
    session_translator.set_translator(experiment, environment, session_logger)

    # Evict oldest sessions if over capacity
    while len(samplers) >= MAX_ACTIVE_PARTICIPANT_SESSIONS:
        oldest_key = next(iter(samplers))
        samplers.pop(oldest_key, None)
        translators.pop(oldest_key, None)
        loggers.pop(oldest_key, None)

    samplers[session_id] = session_sampler
    translators[session_id] = session_translator
    loggers[session_id] = session_logger

    # Keep global pointers updated as fallback for legacy single-user callers without session_id
    request.app.state.sampler = session_sampler
    request.app.state.feedback_translator = session_translator
    request.app.state.logger = session_logger

    return {
        "session_id": session_id,
        "environment_id": experiment.env_id,
    }


@router.post("/step_sampler")
async def step_sampler(request: Request):
    """
    Steps the session's sampler to return the next batch of episodes
    """
    session_id = request.query_params.get("session_id", None)
    exp_id = request.query_params.get("experiment_id", None)

    if session_id is None or exp_id is None:
        return "No session id or experiment id given"

    # if trained, the database exp. will have an updated checkpoint list
    updated_experiment = await db_handler.get_single_entry(database, Experiment, key=exp_id)

    if updated_experiment is not None:
        sampler = _get_session_sampler(request.app.state, session_id=session_id, experiment_id=exp_id)
        sampler.step_sampler(updated_experiment)


@router.get("/get_all_episodes", response_model=list[EpisodeID])
async def get_all_episodes(
    request: Request,
    session_id: str | None = None,
    experiment_id: int | None = None,
):
    """
    Returns all episodes for the session's sampler (falling back to the matching experiment or latest sampler).
    """
    sampler = _get_session_sampler(request.app.state, session_id=session_id, experiment_id=experiment_id)
    return sampler.get_full_episode_list()


@router.post("/give_feedback")
async def give_feedback(request: Request):
    """
    Provides feedback for a given episode, routed to the isolated session translator.
    """
    ui_feedback = await request.json()
    if not ui_feedback:
        return "Empty feedback"

    for feedback in ui_feedback:
        feedback = UnprocessedFeedback(**feedback)
        translator = _get_session_translator(request.app.state, session_id=feedback.session_id)
        translator.give_feedback(feedback.session_id, feedback)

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

    # Process feedback through the session-isolated feedback translator
    translator = _get_session_translator(request.app.state, session_id=session_id)
    processed_feedback = translator.process()
    if not processed_feedback:
        cached = getattr(translator, "last_processed_by_session", {}).get(session_id)
        if not cached:
            cached = getattr(request.app.state.feedback_translator, "last_processed_by_session", {}).get(session_id)
        if cached:
            processed_feedback = cached

    print(f"Current session_id: {session_id}")
    print(f"Processed feedback count: {len(processed_feedback) if processed_feedback else 0}")

    if processed_feedback and (save_dynamic_rlhf or len(processed_feedback) > 0):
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
