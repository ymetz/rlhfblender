import asyncio
import base64
import json
import logging
import os
import pickle
import re
import time
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription
from aiortc.rtcconfiguration import RTCIceServer
from databases import Database
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from PIL import Image

from rlhfblender.data_collection import webrtc_demo_session
from rlhfblender.data_collection.demo_session import (
    create_new_session,
    demo_perform_step,
)
from rlhfblender.data_collection.webrtc_demo_session import GymEnvironmentTrack
from rlhfblender.data_handling import database_handler as db_handler
from rlhfblender.data_models.global_models import Environment, Experiment
from rlhfblender.projections.generate_projections import process_env_name
from rlhfblender.projections.inverse_projection_handler import InverseProjectionHandler
from rlhfblender.projections.inverse_state_projection_handler import InverseStateProjectionHandler
from rlhfblender.projections.joint_projection_metadata import select_joint_projection_metadata
from rlhfblender.projections.projection_handler import ProjectionHandler
from rlhfblender.utils import convert_to_serializable
from rlhfblender.utils.benchmark_paths import (
    build_projection_hash,
    get_benchmark_dir,
    legacy_projection_hash,
    list_available_start_ids,
    load_start_states_metadata,
    normalize_start_id,
    resolve_artifact_path,
    resolve_projection_cache_path,
)
from rlhfblender.utils.data_generation import encode_video
from rlhfblender.utils.observations import numeric_observations

database = Database(os.environ.get("RLHFBLENDER_DB_HOST", "sqlite:///rlhfblender.db"))
logger = logging.getLogger(__name__)

router = APIRouter(prefix="/demo_generation")

# Global cache for ICE server credentials
_ice_server_cache: dict[str, Any] = {"servers": None, "credential": None, "expires_at": 0}


@dataclass
class DemoArtifactsContext:
    session_id: str
    experiment_id: int | None
    environment_id: str
    current_checkpoint: int | None = None
    projection_method: str | None = None
    projection_props: dict | None = None
    exp: Experiment | None = None


def _sanitize_component(value: Any | None) -> str:
    """Create a filesystem-friendly identifier component."""
    if value is None:
        return "unknown"
    text = str(value).strip()
    if not text:
        return "unknown"
    for token in ("/", "\\", ":", " "):
        text = text.replace(token, "_")
    return text


def _build_projection_output_dir(environment_id: str, experiment_id: int | None, checkpoint: int | None) -> Path:
    env_component = _sanitize_component(environment_id)
    exp_component = f"exp-{experiment_id}" if experiment_id is not None else "exp-unknown"
    checkpoint_component = f"checkpoint-{checkpoint}" if checkpoint is not None else "checkpoint-unset"
    output_dir = Path("data") / "saved_projections" / "generated_demos" / env_component / exp_component / checkpoint_component
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _find_joint_projection_metadata(
    environment_id: str,
    experiment_id: int | None,
    projection_method: str,
    checkpoint_step: int | None = None,
    fallback_to_pca: bool = True,
) -> tuple[Path | None, InverseStateProjectionHandler | None, str, Path | None, list[str]]:
    """
    Find the latest joint projection metadata for the given env/exp and return:
      (metadata_path, state_handler, effective_method, state_model_path)

    - Searches both saved_projections/joint_obs_state and saved_projections/joint
    - Falls back to PCA if the requested method is missing
    - Resolves and loads the inverse state model if available, preferring the path embedded
      in metadata; if not there, globs for a *_state_model.pkl with matching prefix.
    """
    if experiment_id is None:
        return None, None, projection_method, None, []

    try:
        checkpoint_step = int(checkpoint_step) if checkpoint_step is not None else None
    except (TypeError, ValueError):
        checkpoint_step = None

    # 1) try requested method (falling back across experiment_ids for live-learning sessions)
    warnings: list[str] = []
    effective_method = projection_method or "PCA"
    meta = select_joint_projection_metadata(
        environment_id,
        effective_method,
        experiment_id=experiment_id,
        checkpoint_step=checkpoint_step,
        prefer_obs_state=True,
    )
    if meta is None and experiment_id is not None:
        meta = select_joint_projection_metadata(
            environment_id,
            effective_method,
            experiment_id=None,
            checkpoint_step=checkpoint_step,
            prefer_obs_state=True,
        )

    # 2) fallback to PCA if needed
    if fallback_to_pca and meta is None and effective_method != "PCA":
        warning = (
            f"No joint metadata found for method={effective_method}; "
            "falling back to PCA metadata."
        )
        warnings.append(warning)
        logger.warning(warning)
        print(f"Warning: {warning}")
        effective_method = "PCA"
        meta = select_joint_projection_metadata(
            environment_id,
            effective_method,
            experiment_id=experiment_id,
            checkpoint_step=checkpoint_step,
            prefer_obs_state=True,
        )
        if meta is None and experiment_id is not None:
            meta = select_joint_projection_metadata(
                environment_id,
                effective_method,
                experiment_id=None,
                checkpoint_step=checkpoint_step,
                prefer_obs_state=True,
            )

    # Early out if still nothing
    if meta is None:
        warning = (
            f"No joint projection metadata found for env={environment_id}, exp={experiment_id}, "
            f"checkpoint={checkpoint_step}, method={effective_method}. "
            "A local projection fit may be used and can be misaligned."
        )
        warnings.append(warning)
        logger.warning(warning)
        print(f"Warning: {warning}")
        return None, None, effective_method, None, warnings

    # 3) try to resolve a state model path
    state_model_path: Path | None = None
    try:
        with meta.open("r", encoding="utf-8") as f:
            md = json.load(f)
        if md.get("state_model_path"):
            cand = Path(md["state_model_path"])
            if cand.exists():
                state_model_path = cand
    except Exception:
        pass

    # 4) if metadata didn't have it (or file is missing), glob a sensible fallback
    if state_model_path is None:
        joint_state_dir = Path("data") / "saved_projections" / "joint_obs_state"
        env_component = _sanitize_component(environment_id)
        exp_component = _sanitize_component(experiment_id)
        patt_state_model = f"{env_component}_{exp_component}_joint_obs_state_{effective_method}_*_state_model.pkl"
        candidates = [p for p in joint_state_dir.glob(patt_state_model) if p.exists()] if joint_state_dir.exists() else []
        if not candidates and joint_state_dir.exists():
            patt_any_exp = f"{env_component}_*_joint_obs_state_{effective_method}_*_state_model.pkl"
            candidates = [p for p in joint_state_dir.glob(patt_any_exp) if p.exists()]
        state_model_path = max(candidates, key=lambda p: p.stat().st_mtime) if candidates else None

    # 5) create handler if we found a model
    state_handler: InverseStateProjectionHandler | None = None
    if state_model_path and state_model_path.exists():
        try:
            state_handler = InverseStateProjectionHandler()
            state_handler.load_model(str(state_model_path))
        except Exception as e:
            print(f"Warning: failed to load inverse state model: {e}")
            state_handler = None

    return meta, state_handler, effective_method, state_model_path, warnings


def _load_npz_arrays(npz_path: Path) -> dict[str, np.ndarray]:
    with np.load(npz_path, allow_pickle=True) as data:
        return {key: data[key] for key in data.files}


def _normalize_obs_for_projection(obs: np.ndarray) -> np.ndarray:
    if isinstance(obs, np.ndarray) and obs.dtype == object:
        if len(obs) == 0:
            return np.zeros((0, 1), dtype=np.float32)
        obs = np.stack(obs.astype(np.float32))
    obs_array = np.array(obs, dtype=np.float32)
    if obs_array.ndim == 0:
        return obs_array.reshape(1, 1)
    if obs_array.ndim == 1:
        return obs_array.reshape(-1, 1)
    if obs_array.ndim > 2:
        return obs_array.reshape(obs_array.shape[0], -1)
    return obs_array


def _resolve_vecnormalize_stats_path(base_dir: str, checkpoint_step: int | None) -> Path | None:
    if not base_dir:
        return None
    base_path = Path(base_dir)
    if not base_path.exists():
        return None

    default_path = base_path / "vecnormalize.pkl"
    parsed_checkpoint = checkpoint_step if isinstance(checkpoint_step, int) else None

    if parsed_checkpoint is not None and parsed_checkpoint >= 0:
        exact_path = base_path / f"vecnormalize_{parsed_checkpoint}_steps.pkl"
        if exact_path.exists():
            return exact_path

        checkpoint_candidates: list[tuple[int, Path]] = []
        for candidate in base_path.glob("vecnormalize_*_steps.pkl"):
            match = re.search(r"vecnormalize_(\d+)_steps\.pkl$", candidate.name)
            if not match:
                continue
            try:
                step = int(match.group(1))
            except ValueError:
                continue
            checkpoint_candidates.append((step, candidate))

        if checkpoint_candidates:
            earlier = [item for item in checkpoint_candidates if item[0] <= parsed_checkpoint]
            if earlier:
                return max(earlier, key=lambda item: item[0])[1]
            return min(checkpoint_candidates, key=lambda item: abs(item[0] - parsed_checkpoint))[1]

    if default_path.exists():
        return default_path
    return None


def _resolve_track_vecnormalize_stats_path(
    track: GymEnvironmentTrack | DemoArtifactsContext,
) -> Path | None:
    exp = getattr(track, "exp", None)
    exp_path_value = getattr(exp, "path", "") or ""
    if not exp_path_value:
        return None
    exp_path = Path(exp_path_value)

    env_component = process_env_name(track.environment_id)
    candidates = [
        exp_path / env_component,
        exp_path,
    ]

    checkpoint_step = track.current_checkpoint if isinstance(track.current_checkpoint, int) else None
    for candidate in candidates:
        stats_path = _resolve_vecnormalize_stats_path(str(candidate), checkpoint_step)
        if stats_path is not None:
            return stats_path
    return None


def _normalize_demo_obs_with_vecnormalize(
    track: GymEnvironmentTrack | DemoArtifactsContext,
    obs_array: np.ndarray,
) -> tuple[np.ndarray, str | None]:
    exp = getattr(track, "exp", None)
    env_config = getattr(exp, "environment_config", None)
    normalize_value = env_config.get("normalize", False) if isinstance(env_config, dict) else False
    if isinstance(normalize_value, str):
        normalize_enabled = normalize_value.strip().lower() in {"1", "true", "yes", "on"}
    else:
        normalize_enabled = bool(normalize_value)
    if not normalize_enabled:
        return obs_array, None

    stats_path = _resolve_track_vecnormalize_stats_path(track)
    if stats_path is None:
        return obs_array, "Environment is configured with normalization, but VecNormalize stats were not found."

    try:
        with stats_path.open("rb") as handle:
            vecnormalize_obj = pickle.load(handle)
    except Exception as exc:
        return obs_array, f"Failed to load VecNormalize stats from {stats_path}: {exc}"

    obs_rms = getattr(vecnormalize_obj, "obs_rms", None)
    if obs_rms is None:
        return obs_array, f"VecNormalize stats at {stats_path} did not contain obs_rms."

    try:
        mean = np.asarray(obs_rms.mean, dtype=np.float32).reshape(-1)
        var = np.asarray(obs_rms.var, dtype=np.float32).reshape(-1)
        epsilon = float(getattr(vecnormalize_obj, "epsilon", 1e-8))
        clip_obs = float(getattr(vecnormalize_obj, "clip_obs", 10.0))
    except Exception as exc:
        return obs_array, f"Failed parsing VecNormalize stats from {stats_path}: {exc}"

    if obs_array.ndim != 2:
        return obs_array, "Observation array for normalization is not 2D; skipping VecNormalize transform."
    if mean.shape[0] != obs_array.shape[1] or var.shape[0] != obs_array.shape[1]:
        return (
            obs_array,
            f"VecNormalize dimensionality mismatch (obs_dim={obs_array.shape[1]} vs stats_dim={mean.shape[0]}).",
        )

    denom = np.sqrt(np.maximum(var, 1e-12) + epsilon)
    normalized_obs = (obs_array - mean) / denom
    normalized_obs = np.clip(normalized_obs, -clip_obs, clip_obs).astype(np.float32)
    message = f"Applied VecNormalize observation transform using stats from {stats_path}."
    return normalized_obs, message


def _find_episode_directory(environment_id: str, experiment_id: int, checkpoint_step: int, start_id: int = 0) -> Path | None:
    for env_component in {environment_id, process_env_name(environment_id), _sanitize_component(environment_id)}:
        candidate = get_benchmark_dir(
            category="episodes",
            env_name=env_component,
            benchmark_id=experiment_id,
            checkpoint_step=checkpoint_step,
            start_id=start_id,
        )
        if candidate.exists():
            return candidate
    return None


def _load_reference_projection_dataset(
    environment_id: str,
    experiment_id: int,
    checkpoint_step: int,
    projection_method: str,
    start_id: int = 0,
) -> tuple[np.ndarray, np.ndarray] | None:
    projection_cache_path = resolve_projection_cache_path(
        Path("data") / "saved_projections",
        environment_id,
        experiment_id,
        checkpoint_step,
        projection_method,
        start_id,
        suffix=".npz",
    )
    episode_dir = _find_episode_directory(environment_id, experiment_id, checkpoint_step, start_id=start_id)
    if episode_dir is None:
        return None

    def _episode_sort_key(path: Path) -> int:
        try:
            return int(path.stem.split("_")[-1])
        except Exception:
            return 10**9

    episode_files = sorted(episode_dir.glob("benchmark_*.npz"), key=_episode_sort_key)
    if not episode_files:
        return None

    obs_chunks: list[np.ndarray] = []
    for episode_file in episode_files:
        try:
            with np.load(episode_file, allow_pickle=True) as episode_npz:
                if "obs" not in episode_npz:
                    continue
                episode_obs = _normalize_obs_for_projection(episode_npz["obs"])
                if episode_obs.shape[0] > 0:
                    obs_chunks.append(episode_obs)
        except Exception:
            continue

    if not obs_chunks:
        return None

    ref_obs = np.concatenate(obs_chunks, axis=0).astype(np.float32, copy=False)

    ref_coords: np.ndarray | None = None
    if projection_cache_path.exists():
        try:
            with np.load(projection_cache_path, allow_pickle=True) as cached_projection:
                if "projection_array" in cached_projection:
                    ref_coords = np.asarray(cached_projection["projection_array"], dtype=np.float32)
        except Exception:
            ref_coords = None

    if ref_coords is None:
        from rlhfblender.projections.generate_projections import (
            is_spatial_env_map,
            project_observations_to_env_map,
        )

        if is_spatial_env_map(environment_id, projection_method):
            ref_coords, _ = project_observations_to_env_map(ref_obs, environment_id)

    if ref_coords is None or ref_coords.ndim != 2 or ref_coords.shape[1] < 2 or ref_coords.shape[0] == 0:
        return None

    n = min(ref_obs.shape[0], ref_coords.shape[0])
    if n <= 1:
        return None
    return ref_obs[:n], ref_coords[:n, :2]


def _project_demo_with_reference_knn(
    demo_obs: np.ndarray,
    environment_id: str,
    experiment_id: int | None,
    checkpoint_step: int | None,
    projection_method: str,
) -> tuple[np.ndarray | None, str | None]:
    if experiment_id is None or checkpoint_step is None:
        return None, None

    reference_dataset = _load_reference_projection_dataset(
        environment_id,
        experiment_id,
        checkpoint_step,
        projection_method,
    )
    if reference_dataset is None:
        return None, None

    ref_obs, ref_coords = reference_dataset
    demo_obs_array = _normalize_obs_for_projection(demo_obs)
    if demo_obs_array.shape[0] == 0:
        return None, None

    common_dims = min(ref_obs.shape[1], demo_obs_array.shape[1])
    if common_dims <= 0:
        return None, None

    ref_obs = ref_obs[:, :common_dims]
    demo_obs_array = demo_obs_array[:, :common_dims]

    # Feature-wise normalization stabilizes nearest-neighbor matching.
    feature_mean = np.mean(ref_obs, axis=0)
    feature_std = np.std(ref_obs, axis=0)
    feature_std = np.where(feature_std < 1e-6, 1.0, feature_std)
    ref_norm = (ref_obs - feature_mean) / feature_std
    demo_norm = (demo_obs_array - feature_mean) / feature_std

    try:
        from sklearn.neighbors import NearestNeighbors
    except Exception:
        return None, None

    neighbor_count = min(3, ref_norm.shape[0])
    if neighbor_count <= 0:
        return None, None

    knn = NearestNeighbors(n_neighbors=neighbor_count, metric="euclidean")
    knn.fit(ref_norm)
    distances, indices = knn.kneighbors(demo_norm, return_distance=True)

    if neighbor_count == 1:
        projected = ref_coords[indices[:, 0]].astype(np.float32)
    else:
        weights = 1.0 / ((distances + 1e-6) ** 2)
        weighted = (weights[:, :, None] * ref_coords[indices]).sum(axis=1)
        normalization = np.maximum(weights.sum(axis=1, keepdims=True), 1e-6)
        projected = (weighted / normalization).astype(np.float32)

    # Light smoothing to avoid jitter in KNN lookup.
    if projected.shape[0] > 1:
        smooth_alpha = 0.75
        for i in range(1, projected.shape[0]):
            projected[i] = smooth_alpha * projected[i] + (1.0 - smooth_alpha) * projected[i - 1]

    info = (
        "Used nearest-neighbor alignment in observation space against cached "
        f"{projection_method} checkpoint trajectories."
    )
    return projected, info


def _compute_episode_indices(dones: np.ndarray) -> list[int]:
    episode_indices: list[int] = []
    current_episode = 0
    for flag in dones:
        episode_indices.append(current_episode)
        if bool(flag):
            current_episode += 1
    return episode_indices


def _prepare_demo_artifacts(
    track: GymEnvironmentTrack | DemoArtifactsContext,
    demo_path: Path,
    *,
    projection_method_override: str | None = None,
    projection_props_override: dict | None = None,
) -> dict[str, Any]:
    if not demo_path.exists():
        raise FileNotFoundError(f"Demo file not found: {demo_path}")

    metadata_path = demo_path.with_suffix(".json")
    metadata_dict: dict[str, Any] = {}
    if metadata_path.exists():
        with metadata_path.open("r", encoding="utf-8") as meta_file:
            metadata_dict = json.load(meta_file)

    demo_arrays = _load_npz_arrays(demo_path)

    actions = np.array(demo_arrays.get("actions", []))
    rewards = np.array(demo_arrays.get("rewards", []))
    dones = np.array(demo_arrays.get("dones", []))
    episode_steps_raw = np.array(demo_arrays.get("episode_steps", np.arange(len(actions))))
    obs_array = demo_arrays.get("obs", np.array([]))

    obs_array = numeric_observations(obs_array)

    if obs_array.ndim == 0 and actions.shape[0] > 0:
        obs_array = np.repeat(obs_array[None], actions.shape[0], axis=0)

    num_steps = actions.shape[0]

    if obs_array.shape[0] > num_steps:
        obs_array = obs_array[:num_steps]
    elif obs_array.shape[0] < num_steps:
        if obs_array.shape[0] == 0:
            obs_array = np.zeros((num_steps, 1), dtype=np.float32)
        else:
            last_frame = obs_array[-1]
            pad = np.repeat(last_frame[None, ...], num_steps - obs_array.shape[0], axis=0)
            obs_array = np.concatenate([obs_array, pad], axis=0)

    if rewards.shape[0] > num_steps:
        rewards = rewards[:num_steps]
    elif rewards.shape[0] < num_steps:
        rewards = np.pad(rewards, (0, num_steps - rewards.shape[0]), mode="constant")

    if dones.shape[0] > num_steps:
        dones = dones[:num_steps]
    elif dones.shape[0] < num_steps:
        dones = np.pad(dones, (0, num_steps - dones.shape[0]), mode="constant")

    if episode_steps_raw.shape[0] >= num_steps:
        episode_steps = episode_steps_raw[:num_steps]
    elif episode_steps_raw.shape[0] > 0:
        start_idx = int(episode_steps_raw[-1]) + 1
        extra = np.arange(start_idx, start_idx + (num_steps - episode_steps_raw.shape[0]))
        episode_steps = np.concatenate([episode_steps_raw, extra])
    else:
        episode_steps = np.arange(num_steps)

    # Normalize observation shape for projection handler
    obs_array = np.array(obs_array, dtype=np.float32)
    if obs_array.ndim > 2:
        obs_array = obs_array.reshape(obs_array.shape[0], -1)
    elif obs_array.ndim == 1:
        obs_array = obs_array.reshape(-1, 1)

    raw_obs_unnormalized = obs_array.copy() if obs_array.ndim == 2 and obs_array.shape[0] > 0 else None
    obs_array, normalization_message = _normalize_demo_obs_with_vecnormalize(track, obs_array)

    # Prepare renders and encode video if available
    video_path: Path | None = None
    renders = demo_arrays.get("renders")
    if isinstance(renders, np.ndarray) and renders.ndim == 4 and renders.shape[0] > 0:
        video_base = demo_path.with_suffix("")
        candidate_path = Path(f"{video_base}.mp4")
        if not candidate_path.exists():
            render_frames = renders
            if render_frames.dtype != np.uint8:
                if render_frames.size and render_frames.max() <= 1.0:
                    render_frames = (render_frames * 255.0).clip(0, 255).astype(np.uint8)
                else:
                    render_frames = render_frames.clip(0, 255).astype(np.uint8)
            encode_video(render_frames, str(video_base))
        video_path = candidate_path

    from rlhfblender.projections.generate_projections import (
        ENV_MAP_METHOD,
        has_spatial_env_map,
        is_spatial_env_map,
        project_observations_to_env_map,
    )

    default_demo_method = ENV_MAP_METHOD if has_spatial_env_map(track.environment_id) else "PCA"
    projection_method = (
        projection_method_override or track.projection_method or metadata_dict.get("projection_method") or default_demo_method
    )
    projection_props = projection_props_override or track.projection_props
    use_env_map = is_spatial_env_map(track.environment_id, projection_method)

    meta_path = None
    metadata_warnings: list[str] = []
    if not use_env_map:
        meta_path, _, projection_method, _, metadata_warnings = _find_joint_projection_metadata(
            track.environment_id,
            track.experiment_id,
            projection_method,
            checkpoint_step=track.current_checkpoint,
            fallback_to_pca=False,
        )
    projection_warnings: list[str] = list(metadata_warnings)
    if normalization_message:
        projection_warnings.append(normalization_message)

    joint_metadata: dict[str, Any] = {}
    if meta_path and meta_path.exists():
        with meta_path.open("r", encoding="utf-8") as joint_file:
            joint_metadata = json.load(joint_file)
            if projection_props is None:
                projection_props = joint_metadata.get("projection_props")

    projection_array = np.zeros((0, 2), dtype=np.float32)
    if use_env_map and raw_obs_unnormalized is not None:
        projection_array, _ = project_observations_to_env_map(raw_obs_unnormalized, track.environment_id)
    elif meta_path is not None:
        handler = ProjectionHandler(
            projection_method=projection_method,
            projection_props=projection_props,
            joint_projection_path=str(meta_path),
        )
        try:
            # For pre-fitted joint projections, always use transform to keep points in the
            # exact global frame without sequence-window reshaping.
            if getattr(handler, "is_fitted", False) and hasattr(handler.embedding_method, "transform"):
                projection_raw = handler.transform(np.asarray(obs_array, dtype=np.float32))
            else:
                sequence_length = joint_metadata.get("sequence_length", 1)
                projection_raw = handler.fit(
                    obs_array,
                    sequence_length=sequence_length,
                    step_range=None,
                    episode_indices=None,
                    actions=None,
                    suffix=f"user_demo_{track.session_id}",
                )
            projection_array = np.array(projection_raw, dtype=np.float32)
        except Exception as exc:
            print(f"Failed to project demo {demo_path.name}: {exc}")
            projection_array = np.zeros((0, 2), dtype=np.float32)

    if projection_array.size > 0 and projection_array.shape[0] != obs_array.shape[0]:
        projection_warnings.append(
            f"Joint projection returned {projection_array.shape[0]} points for {obs_array.shape[0]} observations; "
            "falling back to reference alignment."
        )

    # Fallback 1: align with cached checkpoint trajectories in the same projection frame.
    if (projection_array.size == 0 or projection_array.shape[0] != obs_array.shape[0]) and obs_array.size > 0:
        knn_projection, knn_info = _project_demo_with_reference_knn(
            obs_array,
            track.environment_id,
            track.experiment_id,
            track.current_checkpoint,
            projection_method or "PCA",
        )
        if knn_projection is not None and knn_projection.shape[0] == obs_array.shape[0]:
            projection_array = knn_projection
            if knn_info:
                projection_warnings.append(knn_info)

    # Fallback 2: if everything else failed, generate a fresh 2D projection directly.
    if (projection_array.size == 0 or projection_array.shape[0] != obs_array.shape[0]) and obs_array.size > 0:
        warning = (
            f"Projection fallback activated for demo {demo_path.name}. "
            "Using a local fit because no suitable joint projection transform was available."
        )
        projection_warnings.append(warning)
        logger.warning(warning)
        print(f"Warning: {warning}")
        try:
            fallback_method = projection_method or "PCA"
            fallback_props = projection_props or {}
            fallback_handler = ProjectionHandler(
                projection_method=fallback_method,
                projection_props=fallback_props,
            )
            projection_raw = fallback_handler.fit(
                obs_array,
                sequence_length=1,
                step_range=None,
                episode_indices=None,
                actions=None,
                suffix=f"user_demo_{track.session_id}_local",
            )
            projection_array = np.array(projection_raw, dtype=np.float32)
        except Exception as exc:
            print(f"Fallback projection failed for demo {demo_path.name}: {exc}")
            projection_array = np.zeros((0, 2), dtype=np.float32)

    episode_indices = _compute_episode_indices(dones)
    projection_output_dir = _build_projection_output_dir(track.environment_id, track.experiment_id, track.current_checkpoint)
    projection_json_path = projection_output_dir / f"{demo_path.stem}.json"

    payload: dict[str, Any] = {
        "demo_file": str(demo_path),
        "metadata_file": str(metadata_path) if metadata_path.exists() else None,
        "projection_file": str(projection_json_path),
        "projection_method": projection_method,
        "joint_metadata_path": str(meta_path) if meta_path else None,
        "projection": projection_array.tolist(),
        "actions": actions.tolist(),
        "rewards": rewards.tolist(),
        "dones": dones.tolist(),
        "episode_indices": episode_indices,
        "episode_steps": episode_steps.astype(int).tolist(),
        "video_path": str(video_path) if video_path else None,
        "total_reward": float(rewards.sum()) if rewards.size else 0.0,
        "num_steps": int(num_steps),
        "metadata": metadata_dict,
        "warnings": projection_warnings,
    }

    with projection_json_path.open("w", encoding="utf-8") as proj_file:
        json.dump(payload, proj_file, indent=2)

    return payload


def _next_demo_number_for_session(session_id: str, out_dir: Path) -> int:
    pattern = f"{_sanitize_component(session_id)}_*.npz"
    max_num = -1
    for path in out_dir.glob(pattern):
        stem = path.stem
        recorder_match = re.search(r"_demo-(\d+)(?:_|$)", stem)
        if recorder_match:
            max_num = max(max_num, int(recorder_match.group(1)))
            continue
        parts = stem.rsplit("_", 1)
        if len(parts) != 2:
            continue
        try:
            max_num = max(max_num, int(parts[1]))
        except ValueError:
            continue
    return max_num + 1


def _normalize_dash_sequence(data: Any, fallback: list, target_len: int) -> list:
    if data is None:
        data = fallback
    if not isinstance(data, list):
        data = list(data)
    if len(data) >= target_len:
        return data[:target_len]
    if len(data) == 0:
        if len(fallback) == 0:
            return [0] * target_len
        return (fallback + [fallback[-1]] * target_len)[:target_len]
    return data + [data[-1]] * (target_len - len(data))


def _save_dash_demo_payload(
    *,
    session_id: str,
    experiment_id: int | None,
    environment_id: str,
    checkpoint: int | None,
    projection_method: str | None,
    projection_props: dict | None,
    demo_number: int | None,
    dash_demo: dict,
    exp: Experiment | None = None,
) -> tuple[int, Path, dict[str, Any]]:
    if not isinstance(dash_demo, dict):
        raise ValueError("dash_demo payload must be an object")

    obs = dash_demo.get("obs", [])
    if not isinstance(obs, list) or len(obs) == 0:
        raise ValueError("dash_demo.obs must be a non-empty list")

    target_len = len(obs)
    actions = _normalize_dash_sequence(dash_demo.get("actions"), [[0.0, 0.0, 0.0]], target_len)
    rewards = _normalize_dash_sequence(dash_demo.get("rewards"), [0.0], target_len)
    dones = _normalize_dash_sequence(dash_demo.get("dones"), [False], target_len)
    episode_steps = _normalize_dash_sequence(dash_demo.get("episode_steps"), list(range(target_len)), target_len)
    infos = _normalize_dash_sequence(dash_demo.get("infos"), [{}], target_len)
    env_states = _normalize_dash_sequence(dash_demo.get("env_states"), [None], target_len)
    timestamps = _normalize_dash_sequence(dash_demo.get("timestamps"), [None], target_len)

    # Ensure final sample is terminal for episode indexing.
    if target_len > 0:
        dones[target_len - 1] = True

    output_dir = Path("data") / "generated_demos" / "dash"
    output_dir.mkdir(parents=True, exist_ok=True)

    if demo_number is None:
        demo_number = _next_demo_number_for_session(session_id, output_dir)

    safe_session_id = _sanitize_component(session_id)
    demo_path = output_dir / f"{safe_session_id}_{int(demo_number)}.npz"

    obs_arr = np.asarray(obs, dtype=np.float32)
    actions_arr = np.asarray(actions, dtype=np.float32)
    rewards_arr = np.asarray(rewards, dtype=np.float32)
    dones_arr = np.asarray(dones, dtype=bool)
    episode_steps_arr = np.asarray(episode_steps, dtype=np.int32)
    infos_arr = np.asarray(infos, dtype=object)
    env_states_arr = np.asarray(env_states, dtype=object)
    timestamps_arr = np.asarray(timestamps, dtype=object)

    np.savez(
        demo_path,
        obs=obs_arr,
        actions=actions_arr,
        rewards=rewards_arr,
        dones=dones_arr,
        infos=infos_arr,
        env_states=env_states_arr,
        episode_steps=episode_steps_arr,
        timestamps=timestamps_arr,
    )

    metadata = {
        "session_id": session_id,
        "demo_number": int(demo_number),
        "experiment_id": experiment_id,
        "environment_id": environment_id,
        "checkpoint": checkpoint,
        "projection_method": projection_method,
        "created_at": int(time.time()),
        "num_steps": target_len,
        "source": "dash_iframe",
        "dash_metadata": dash_demo.get("metadata", {}),
    }
    metadata_path = demo_path.with_suffix(".json")
    with metadata_path.open("w", encoding="utf-8") as meta_file:
        json.dump(metadata, meta_file, indent=2)

    context = DemoArtifactsContext(
        session_id=session_id,
        experiment_id=experiment_id,
        environment_id=environment_id,
        current_checkpoint=checkpoint,
        projection_method=projection_method,
        projection_props=projection_props,
        exp=exp,
    )
    artifacts = _prepare_demo_artifacts(
        context,
        demo_path,
        projection_method_override=projection_method,
        projection_props_override=projection_props,
    )
    return int(demo_number), demo_path, artifacts


def _save_browser_mujoco_payload(
    *,
    session_id: str,
    experiment_id: int | None,
    environment_id: str,
    checkpoint: int | None,
    projection_method: str | None,
    projection_props: dict | None,
    demo_number: int | None,
    browser_demo: dict,
    exp: Experiment | None = None,
) -> tuple[int, Path, dict[str, Any]]:
    """Persist a browser-simulated MuJoCo demo in the recorder-compatible format."""
    if not isinstance(browser_demo, dict):
        raise ValueError("browser_mujoco_demo payload must be an object")

    obs = browser_demo.get("obs", [])
    if not isinstance(obs, list) or len(obs) == 0:
        raise ValueError("browser_mujoco_demo.obs must be a non-empty list")

    target_len = len(obs)
    actions = _normalize_dash_sequence(browser_demo.get("actions"), [[0.0]], target_len)
    rewards = _normalize_dash_sequence(browser_demo.get("rewards"), [0.0], target_len)
    dones = _normalize_dash_sequence(browser_demo.get("dones"), [False], target_len)
    episode_steps = _normalize_dash_sequence(
        browser_demo.get("episode_steps"),
        list(range(target_len)),
        target_len,
    )
    infos = _normalize_dash_sequence(browser_demo.get("infos"), [{}], target_len)
    env_states = _normalize_dash_sequence(browser_demo.get("env_states"), [None], target_len)
    timestamps = _normalize_dash_sequence(browser_demo.get("timestamps"), [None], target_len)
    dones[-1] = True

    env_component = _sanitize_component(environment_id)
    exp_component = f"exp-{experiment_id}" if experiment_id is not None else "exp-unknown"
    checkpoint_component = f"checkpoint-{checkpoint}" if checkpoint is not None else "checkpoint-unset"
    output_dir = Path("data") / "generated_demos" / env_component / exp_component / checkpoint_component
    output_dir.mkdir(parents=True, exist_ok=True)
    if demo_number is None:
        demo_number = _next_demo_number_for_session(session_id, output_dir)

    timestamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    demo_path = output_dir / (
        f"{_sanitize_component(session_id)}_demo-{int(demo_number):03d}_{timestamp}.npz"
    )
    rewards_array = np.asarray(rewards, dtype=np.float32)
    np.savez(
        demo_path,
        obs=np.asarray(obs, dtype=np.float32),
        actions=np.asarray(actions, dtype=np.float32),
        rewards=rewards_array,
        dones=np.asarray(dones, dtype=bool),
        infos=np.asarray(infos, dtype=object),
        env_states=np.asarray(env_states, dtype=object),
        episode_steps=np.asarray(episode_steps, dtype=np.int32),
        episode_rewards=np.asarray([float(rewards_array.sum())], dtype=np.float32),
        episode_lengths=np.asarray([target_len], dtype=np.int32),
        additional_metrics={},
    )

    metadata = {
        "session_id": session_id,
        "demo_number": int(demo_number),
        "experiment_id": experiment_id,
        "environment_id": environment_id,
        "checkpoint": checkpoint,
        "projection_method": projection_method,
        "created_at": timestamp,
        "total_steps": target_len,
        "total_reward": float(rewards_array.sum()),
        "episode_rewards": [float(rewards_array.sum())],
        "episode_lengths": [target_len],
        "source": str(browser_demo.get("source") or "browser_mujoco"),
        "rendered_frames_saved": False,
        "timestamps": timestamps,
        "browser_metadata": browser_demo.get("metadata", {}),
    }
    metadata_path = demo_path.with_suffix(".json")
    with metadata_path.open("w", encoding="utf-8") as meta_file:
        json.dump(metadata, meta_file, indent=2)

    context = DemoArtifactsContext(
        session_id=session_id,
        experiment_id=experiment_id,
        environment_id=environment_id,
        current_checkpoint=checkpoint,
        projection_method=projection_method,
        projection_props=projection_props,
        exp=exp,
    )
    artifacts = _prepare_demo_artifacts(
        context,
        demo_path,
        projection_method_override=projection_method,
        projection_props_override=projection_props,
    )

    text_trajectory = browser_demo.get("text_trajectory")
    if isinstance(text_trajectory, dict):
        text_json_path = demo_path.with_name(f"{demo_path.stem}_text.json")
        with text_json_path.open("w", encoding="utf-8") as tf:
            json.dump(text_trajectory, tf, indent=2, ensure_ascii=False)
        artifacts["text_trajectory"] = text_trajectory
        artifacts["text_trajectory_file"] = str(text_json_path)

    return int(demo_number), demo_path, artifacts


def _coerce_optional_int(value: Any) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _is_lunar_lander_env(environment_id: str | None) -> bool:
    return "lunarlander" in str(environment_id or "").lower().replace("_", "").replace("-", "")


def _lunar_state_from_observation(obs_vec: Any, base_state: dict[str, Any] | None = None) -> dict[str, Any]:
    """Reconstruct a JSON-serializable LunarLander physics state from an 8D observation vector."""
    VIEWPORT_W = 600.0
    VIEWPORT_H = 400.0
    SCALE = 30.0
    FPS = 50.0
    LEG_AWAY = 20.0
    LEG_DOWN = 18.0

    W = VIEWPORT_W / SCALE
    H = VIEWPORT_H / SCALE
    half_w = W / 2.0
    half_h = H / 2.0
    helipad_y = float((base_state or {}).get("helipad_y") or (H / 4.0))
    helipad_x1 = float((base_state or {}).get("helipad_x1") or (W / 10.0 * 4.0))
    helipad_x2 = float((base_state or {}).get("helipad_x2") or (W / 10.0 * 6.0))

    obs_arr = np.asarray(obs_vec, dtype=float).reshape(-1)
    if obs_arr.size < 6:
        obs_arr = np.zeros(8, dtype=float)
    pos_x = float(obs_arr[0]) * half_w + half_w
    pos_y = float(obs_arr[1]) * half_h + helipad_y + (LEG_DOWN / SCALE)
    vel_x = float(obs_arr[2]) * FPS / half_w
    vel_y = float(obs_arr[3]) * FPS / half_h
    angle = float(obs_arr[4])
    ang_vel = float(obs_arr[5]) * FPS / 20.0
    leg0_contact = bool(obs_arr[6] >= 0.5) if obs_arr.size > 6 else False
    leg1_contact = bool(obs_arr[7] >= 0.5) if obs_arr.size > 7 else False

    leg_offset = LEG_AWAY / SCALE
    out: dict[str, Any] = {
        "lander": {
            "position": [pos_x, pos_y],
            "angle": angle,
            "linearVelocity": [vel_x, vel_y],
            "angularVelocity": ang_vel,
        },
        "legs": [
            {
                "position": [pos_x + leg_offset, pos_y - (LEG_DOWN / SCALE) * 0.5],
                "angle": angle - 0.05,
                "ground_contact": leg0_contact,
            },
            {
                "position": [pos_x - leg_offset, pos_y - (LEG_DOWN / SCALE) * 0.5],
                "angle": angle + 0.05,
                "ground_contact": leg1_contact,
            },
        ],
        "helipad_y": helipad_y,
        "helipad_x1": helipad_x1,
        "helipad_x2": helipad_x2,
        "prev_shaping": (base_state or {}).get("prev_shaping"),
        "sky_polys": (base_state or {}).get("sky_polys") or [],
        "observation": [float(v) for v in obs_arr[:8]] if obs_arr.size >= 8 else [float(v) for v in obs_arr],
    }
    return out


def _serialize_lunar_state(state_payload: Any, fallback_obs: Any = None) -> dict[str, Any]:
    """Normalize a saved LunarLander state dict (or observation vector) for the browser widget."""
    obs_candidate = fallback_obs
    inner = state_payload
    if isinstance(state_payload, dict):
        if obs_candidate is None and state_payload.get("observation") is not None:
            obs_candidate = state_payload.get("observation")
        if isinstance(state_payload.get("state"), dict):
            inner = state_payload["state"]
    if isinstance(inner, dict) and isinstance(inner.get("lander"), dict):
        lander = inner["lander"]
        pos = list(np.asarray(lander.get("position", [10.0, 13.33]), dtype=float).reshape(-1)[:2])
        vel = list(np.asarray(lander.get("linearVelocity", [0.0, 0.0]), dtype=float).reshape(-1)[:2])
        angle = float(lander.get("angle", 0.0))
        ang_vel = float(lander.get("angularVelocity", 0.0))
        legs_raw = inner.get("legs") or []
        legs_out = []
        for idx, leg in enumerate(legs_raw[:2]):
            leg_pos = list(
                np.asarray(
                    leg.get("position", [pos[0] + (1 if idx == 0 else -1) * (20.0 / 30.0), pos[1]]),
                    dtype=float,
                ).reshape(-1)[:2]
            )
            legs_out.append(
                {
                    "position": [float(leg_pos[0]), float(leg_pos[1])],
                    "angle": float(leg.get("angle", angle + (-0.05 if idx == 0 else 0.05))),
                    "ground_contact": bool(leg.get("ground_contact", False)),
                }
            )
        while len(legs_out) < 2:
            sign = 1 if len(legs_out) == 0 else -1
            legs_out.append(
                {
                    "position": [float(pos[0] + sign * (20.0 / 30.0)), float(pos[1])],
                    "angle": float(angle - 0.05 * sign),
                    "ground_contact": False,
                }
            )
        helipad_y = float(inner.get("helipad_y", 400.0 / 30.0 / 4.0))
        helipad_x1 = float(inner.get("helipad_x1", 600.0 / 30.0 * 0.4))
        helipad_x2 = float(inner.get("helipad_x2", 600.0 / 30.0 * 0.6))
        half_w = 600.0 / 30.0 / 2.0
        half_h = 400.0 / 30.0 / 2.0
        if obs_candidate is not None:
            obs_list = [float(x) for x in np.asarray(obs_candidate, dtype=float).reshape(-1)[:8]]
        else:
            obs_list = [
                (pos[0] - half_w) / half_w,
                (pos[1] - (helipad_y + 18.0 / 30.0)) / half_h,
                vel[0] * half_w / 50.0,
                vel[1] * half_h / 50.0,
                angle,
                20.0 * ang_vel / 50.0,
                1.0 if legs_out[0]["ground_contact"] else 0.0,
                1.0 if legs_out[1]["ground_contact"] else 0.0,
            ]
        sky_polys_raw = inner.get("sky_polys") or []
        sky_polys = [
            [[float(pt[0]), float(pt[1])] for pt in poly]
            for poly in sky_polys_raw
            if isinstance(poly, (list, tuple)) and len(poly) >= 2
        ]
        prev_shaping = inner.get("prev_shaping")
        return {
            "lander": {
                "position": [float(pos[0]), float(pos[1])],
                "angle": angle,
                "linearVelocity": [float(vel[0]), float(vel[1])],
                "angularVelocity": ang_vel,
            },
            "legs": legs_out,
            "helipad_y": helipad_y,
            "helipad_x1": helipad_x1,
            "helipad_x2": helipad_x2,
            "prev_shaping": float(prev_shaping) if prev_shaping is not None else None,
            "sky_polys": sky_polys,
            "observation": obs_list,
        }
    if obs_candidate is not None:
        return _lunar_state_from_observation(obs_candidate, inner if isinstance(inner, dict) else None)
    if isinstance(inner, (list, tuple, np.ndarray)):
        return _lunar_state_from_observation(inner)
    return _lunar_state_from_observation(np.zeros(8, dtype=float))


def _resolve_nearest_projected_state(
    environment_id: str,
    experiment_id: int | None,
    checkpoint: int | None,
    coordinate_values: list[float],
    projection_method: str = "PCA",
    start_id: int = 0,
) -> tuple[Any, np.ndarray | None]:
    """
    Fallback when no pre-trained InverseStateProjectionHandler (.pkl) exists (e.g. live learning):
    locate the nearest projected state in the current (or latest) checkpoint's 2D projection and
    return its saved ``(env_state, observation)``.
    """
    if experiment_id is None:
        return None, None
    from rlhfblender.utils.benchmark_paths import build_projection_hash

    candidate_checkpoints: list[int] = []
    if checkpoint is not None:
        candidate_checkpoints.append(int(checkpoint))
    for ckpt in (0, 1, 2, 3, 4, 5):
        if ckpt not in candidate_checkpoints:
            candidate_checkpoints.append(ckpt)

    target_xy = np.asarray(coordinate_values, dtype=np.float32).reshape(1, 2)
    env_clean = process_env_name(environment_id)

    for ckpt in candidate_checkpoints:
        coords_2d: np.ndarray | None = None
        proj_hash = build_projection_hash(env_clean, experiment_id, ckpt, projection_method, start_id)
        json_path = Path("data") / "saved_projections" / f"{proj_hash}.json"
        if json_path.is_file():
            try:
                with json_path.open("r", encoding="utf-8") as f:
                    pdata = json.load(f)
                raw_pts = pdata.get("projection")
                if isinstance(raw_pts, list) and len(raw_pts) > 0:
                    coords_2d = np.asarray(raw_pts, dtype=np.float32)[:, :2]
            except Exception:
                coords_2d = None
        if coords_2d is None:
            ref_ds = _load_reference_projection_dataset(environment_id, experiment_id, ckpt, projection_method, start_id)
            if ref_ds is not None:
                _, coords_2d = ref_ds
        if coords_2d is None or coords_2d.shape[0] == 0:
            continue

        ep_dir = _find_episode_directory(environment_id, experiment_id, ckpt, start_id=start_id)
        if ep_dir is None:
            continue

        def _ep_sort(p: Path) -> int:
            try:
                return int(p.stem.split("_")[-1])
            except Exception:
                return 10**9

        ep_files = sorted(ep_dir.glob("benchmark_*.npz"), key=_ep_sort)
        if not ep_files:
            continue

        dists = np.linalg.norm(coords_2d - target_xy, axis=1)
        ranked_global_indices = np.argsort(dists)

        # Build an index of (ep_num, local_step, ep_len, obs_vec) so we can prefer controllable
        # non-terminal states when a 2D coordinate is clicked.
        flat_records: list[tuple[int, int, int, np.ndarray]] = []
        for ep_file in ep_files:
            ep_num = _ep_sort(ep_file)
            try:
                with np.load(ep_file, allow_pickle=True) as ep_npz:
                    obs_arr = _normalize_obs_for_projection(ep_npz["obs"])
            except Exception:
                continue
            ep_len = len(obs_arr)
            for local_step in range(ep_len):
                flat_records.append((ep_num, local_step, ep_len, obs_arr[local_step]))

        if not flat_records:
            continue

        is_lunar = _is_lunar_lander_env(environment_id)
        chosen_record: tuple[int, int, int, np.ndarray] | None = None
        for idx_raw in ranked_global_indices:
            g_idx = int(idx_raw)
            if g_idx < 0 or g_idx >= len(flat_records):
                continue
            ep_num, local_step, ep_len, obs_vec = flat_records[g_idx]
            if is_lunar and obs_vec.size >= 6:
                # Skip terminal crash frames or states already at the horizontal out-of-bounds edge
                if local_step >= max(1, ep_len - 2):
                    continue
                if abs(float(obs_vec[0])) >= 0.82 or float(obs_vec[1]) <= 0.12 or abs(float(obs_vec[4])) >= 0.65:
                    continue
            chosen_record = (ep_num, local_step, ep_len, obs_vec)
            break

        if chosen_record is None:
            first_valid = min(int(ranked_global_indices[0]), len(flat_records) - 1)
            chosen_record = flat_records[max(0, first_valid)]

        ep_num, local_step, _, obs_vec = chosen_record
        state_path = resolve_artifact_path(
            category="env_states",
            env_name=environment_id,
            benchmark_id=experiment_id,
            checkpoint_step=ckpt,
            episode_num=ep_num,
            start_id=start_id,
        )
        if state_path.is_file():
            try:
                raw_states = np.load(state_path, allow_pickle=True)
                s_idx = max(0, min(local_step, len(raw_states) - 1))
                item = raw_states[s_idx]
                if isinstance(item, (list, np.ndarray)) and len(item) > 0:
                    item = item[0]
                if hasattr(item, "item") and not isinstance(item, dict):
                    try:
                        item = item.item()
                    except Exception:
                        pass
                return item, obs_vec
            except Exception:
                pass
        return {"observation": obs_vec}, obs_vec
    return None, None


@router.post("/browser_demo_initial_state")
async def browser_demo_initial_state(request: Request):
    """Resolve one initial state used to start an in-browser MuJoCo or LunarLander session."""
    params = await request.json()
    environment_id = params.get("environment_id")
    experiment_id = _coerce_optional_int(params.get("experiment_id"))
    checkpoint = _coerce_optional_int(params.get("checkpoint"))
    coordinate = params.get("coordinate")
    start_id = normalize_start_id(params.get("start_id", 0))
    state_payload: Any = None
    fallback_obs: np.ndarray | None = None

    if not environment_id:
        raise HTTPException(status_code=400, detail="environment_id is required")

    is_lunar = _is_lunar_lander_env(environment_id)

    if coordinate is not None:
        if isinstance(coordinate, dict):
            coordinate_values = [coordinate.get("x"), coordinate.get("y")]
        else:
            coordinate_values = coordinate
        if (
            not isinstance(coordinate_values, list)
            or len(coordinate_values) != 2
            or not all(isinstance(value, (int, float)) for value in coordinate_values)
        ):
            raise HTTPException(status_code=400, detail="coordinate must contain numeric x and y values")

        from rlhfblender.projections.generate_projections import ENV_MAP_METHOD, is_spatial_env_map

        req_proj_method = str(params.get("projection_method") or (ENV_MAP_METHOD if is_lunar else "PCA"))
        if is_lunar and is_spatial_env_map(environment_id, req_proj_method):
            cx, cy = float(coordinate_values[0]), float(coordinate_values[1])
            fallback_obs = np.array([cx, cy, 0.0, -0.06, 0.0, 0.0, 0.0, 0.0], dtype=float)
            state_payload = None
            base_lunar_terrain: dict[str, Any] | None = None
            # Inherit terrain geometry from the active starting state metadata or first episode state
            if experiment_id is not None:
                try:
                    from rlhfblender.utils.benchmark_paths import load_start_states_metadata

                    starts_meta = load_start_states_metadata(
                        environment_id,
                        experiment_id,
                        checkpoint_step=checkpoint,
                    )
                    matched = next((s for s in starts_meta if int(s.get("start_id", -1)) == start_id), None)
                    if matched is None and starts_meta:
                        matched = starts_meta[0]
                    if isinstance(matched, dict) and matched.get("sky_polys"):
                        base_lunar_terrain = matched
                except Exception:
                    base_lunar_terrain = None

                if base_lunar_terrain is None and checkpoint is not None:
                    ref_state_path = resolve_artifact_path(
                        category="env_states",
                        env_name=environment_id,
                        benchmark_id=experiment_id,
                        checkpoint_step=checkpoint,
                        episode_num=0,
                        start_id=start_id,
                    )
                    if ref_state_path.is_file():
                        try:
                            ref_raw = np.load(ref_state_path, allow_pickle=True)[0]
                            if hasattr(ref_raw, "item") and not isinstance(ref_raw, dict):
                                ref_raw = ref_raw.item()
                            ref_st = (
                                ref_raw.get("state")
                                if isinstance(ref_raw, dict) and isinstance(ref_raw.get("state"), dict)
                                else ref_raw
                            )
                            if isinstance(ref_st, dict) and ref_st.get("sky_polys"):
                                base_lunar_terrain = ref_st
                        except Exception:
                            base_lunar_terrain = None

            if base_lunar_terrain is not None:
                state_payload = _lunar_state_from_observation(fallback_obs, base_state=base_lunar_terrain)
        else:
            state_handler = None
            if not is_spatial_env_map(environment_id, req_proj_method):
                _, state_handler, _, _, _ = _find_joint_projection_metadata(
                    environment_id,
                    experiment_id,
                    req_proj_method,
                    checkpoint_step=checkpoint,
                )
            if state_handler is not None:
                try:
                    state_payload = state_handler.predict(
                        np.asarray([coordinate_values], dtype=np.float32),
                    )[0]
                except Exception:
                    state_payload = None
            if state_payload is None:
                state_payload, fallback_obs = _resolve_nearest_projected_state(
                    environment_id,
                    experiment_id,
                    checkpoint,
                    [float(coordinate_values[0]), float(coordinate_values[1])],
                    projection_method=req_proj_method,
                    start_id=start_id,
                )
            if state_payload is None:
                raise HTTPException(status_code=404, detail="No inverse state projection model found")
    else:
        benchmark_id = _coerce_optional_int(params.get("benchmark_id"))
        if benchmark_id is None:
            benchmark_id = experiment_id
        episode_num = _coerce_optional_int(params.get("episode_num"))
        step = _coerce_optional_int(params.get("step"))
        if benchmark_id is None or checkpoint is None or episode_num is None:
            if is_lunar:
                return {"state": _serialize_lunar_state(None)}
            raise HTTPException(status_code=400, detail="episode, benchmark, and checkpoint are required")
        state_path = resolve_artifact_path(
            category="env_states",
            env_name=environment_id,
            benchmark_id=benchmark_id,
            checkpoint_step=checkpoint,
            episode_num=episode_num,
            start_id=start_id,
        )
        ep_path = resolve_artifact_path(
            category="episodes",
            env_name=environment_id,
            benchmark_id=benchmark_id,
            checkpoint_step=checkpoint,
            episode_num=episode_num,
            start_id=start_id,
        )
        if ep_path.is_file():
            try:
                with np.load(ep_path, allow_pickle=True) as ep_npz:
                    if "obs" in ep_npz and len(ep_npz["obs"]) > 0:
                        obs_idx = max(0, min(step or 0, len(ep_npz["obs"]) - 1))
                        fallback_obs = np.asarray(ep_npz["obs"][obs_idx], dtype=float)
            except Exception:
                pass
        if state_path.is_file():
            raw_states = np.load(state_path, allow_pickle=True)
            state_index = max(0, min(step or 0, len(raw_states) - 1))
            raw_state = raw_states[state_index]
            state_item = raw_state[0] if isinstance(raw_state, (list, np.ndarray)) and len(raw_state) > 0 else raw_state
            if hasattr(state_item, "item") and not isinstance(state_item, dict):
                try:
                    state_item = state_item.item()
                except Exception:
                    pass
            state_payload = state_item
        elif not is_lunar:
            raise HTTPException(status_code=404, detail="Initial trajectory state file not found")

    if is_lunar:
        return {"state": _serialize_lunar_state(state_payload, fallback_obs=fallback_obs)}

    if isinstance(state_payload, dict) and isinstance(state_payload.get("state"), dict):
        state_payload = state_payload["state"]
    if not isinstance(state_payload, dict):
        raise HTTPException(status_code=404, detail="Initial state is not MuJoCo-compatible")
    qpos = np.asarray(state_payload.get("qpos"), dtype=float)
    qvel = np.asarray(state_payload.get("qvel", state_payload.get("qval")), dtype=float)
    if qpos.size == 0 or qvel.size == 0:
        raise HTTPException(status_code=404, detail="Initial state is missing qpos or qvel")
    return {"state": {"qpos": qpos.tolist(), "qvel": qvel.tolist()}}


@router.post("/save_browser_demo")
async def save_browser_demo(request: Request):
    """Save a complete browser-recorded MuJoCo, LunarLander, or Text RL trajectory."""
    params = await request.json()
    try:
        experiment_id = _coerce_optional_int(params.get("experiment_id"))
        exp = (
            await db_handler.get_single_entry(database, Experiment, key=experiment_id)
            if experiment_id is not None
            else None
        )
        demo_payload = (
            params.get("browser_mujoco_demo")
            or params.get("browser_lunar_demo")
            or params.get("browser_text_demo")
        )
        demo_number, saved_path, artifacts = _save_browser_mujoco_payload(
            session_id=params["session_id"],
            experiment_id=experiment_id,
            environment_id=params["environment_id"],
            checkpoint=_coerce_optional_int(params.get("checkpoint")),
            projection_method=params.get("projection_method"),
            projection_props=params.get("projection_props"),
            demo_number=_coerce_optional_int(params.get("demo_number")),
            browser_demo=demo_payload,
            exp=exp,
        )
        return {
            "success": True,
            "message": f"Browser demo saved as {saved_path.name}",
            "demo_number": demo_number,
            "file_path": str(saved_path),
            "artifacts": artifacts,
        }
    except (KeyError, TypeError, ValueError) as exc:
        return {"success": False, "message": f"Error: {exc!s}"}


def _serialize_llm_state_for_json(state: dict[str, Any]) -> dict[str, Any]:
    return {
        "task_idx": int(state["task_idx"]),
        "stage_idx": int(state["stage_idx"]),
        "chosen_actions": [int(a) for a in state["chosen_actions"]],
        "emitted_chunks": state["emitted_chunks"],
        "prefix_embedding": np.asarray(state["prefix_embedding"], dtype=float).tolist(),
        "current_embedding": np.asarray(state["current_embedding"], dtype=float).tolist(),
        "style_ema": np.asarray(state["style_ema"], dtype=float).tolist(),
        "total_words": int(state["total_words"]),
        "coherence": float(state["coherence"]),
    }


@router.post("/init_text_demo")
async def init_text_demo(request: Request):
    """Initialize an interactive browser text-trajectory correction or demonstration session."""
    from rlhfblender.data_collection.llm_text_trajectory_env import (
        ACTION_NAMES,
        STRATEGY_DISPLAY_LABELS,
        LLMChunkTrajectoryEnv,
        _unwrap_saved_env_state,
        build_state_step_snapshot,
    )

    params = await request.json()
    environment_id = str(params.get("environment_id") or "llm-chunk-traj-v0")
    benchmark_id = _coerce_optional_int(params.get("benchmark_id") or params.get("experiment_id"))
    checkpoint = _coerce_optional_int(params.get("checkpoint"))
    start_id = normalize_start_id(params.get("start_id", 0))
    episode_num = _coerce_optional_int(params.get("episode_num"))
    step = _coerce_optional_int(params.get("step"))

    env = LLMChunkTrajectoryEnv(render_mode=None)
    if "start_id" in params and params.get("start_id") is not None:
        obs, _ = env.reset(options={"task_index": start_id})
    else:
        obs, _ = env.reset()

    restored = False
    if benchmark_id is not None and checkpoint is not None and episode_num is not None:
        states_path = resolve_artifact_path(
            category="env_states",
            env_name=environment_id,
            benchmark_id=benchmark_id,
            checkpoint_step=checkpoint,
            episode_num=episode_num,
            start_id=start_id,
        )
        if states_path.is_file():
            raw_states = np.load(states_path, allow_pickle=True)
            valid_states = [_unwrap_saved_env_state(s) for s in raw_states]
            valid_states = [
                s for s in valid_states if isinstance(s, dict) and "task_idx" in s and "emitted_chunks" in s
            ]
            if valid_states:
                first_task = int(valid_states[0]["task_idx"])
                same_task = [s for s in valid_states if int(s.get("task_idx", -1)) == first_task]
                if same_task:
                    target_idx = max(0, min(step if step is not None else 0, len(same_task) - 1))
                    chosen_st = same_task[target_idx]
                    # If at terminal stage, step back one stage so user can author a corrective chunk
                    total_stages = len(env._bank[first_task % len(env._bank)]["stages"])
                    if int(chosen_st.get("stage_idx", 0)) >= total_stages and len(same_task) >= 2:
                        chosen_st = same_task[-2]
                    obs = env.set_state(chosen_st)
                    restored = True

    if not restored and isinstance(params.get("task_index"), int):
        obs, _ = env.reset(options={"task_index": int(params["task_index"])})

    cur_state = env.get_state()
    snapshot = build_state_step_snapshot(cur_state, step_idx=int(cur_state["stage_idx"]), bank=env._bank)
    return {
        "success": True,
        "environment_id": environment_id,
        "obs": np.asarray(obs, dtype=float).tolist(),
        "env_state": _serialize_llm_state_for_json(cur_state),
        "snapshot": snapshot,
        "available_actions": [
            {"id": i, "name": ACTION_NAMES[i], "label": STRATEGY_DISPLAY_LABELS[i]}
            for i in range(len(ACTION_NAMES))
        ],
        "all_tasks": [
            {"task_idx": idx, "domain": t["domain"], "prompt": t["prompt"]}
            for idx, t in enumerate(env._bank)
        ],
    }


@router.post("/step_text_demo")
async def step_text_demo(request: Request):
    """Advance an interactive browser text-trajectory session by one strategy choice or custom chunk."""
    from rlhfblender.data_collection.llm_text_trajectory_env import (
        LLMChunkTrajectoryEnv,
        build_state_step_snapshot,
    )

    params = await request.json()
    raw_state = params.get("env_state")
    if not isinstance(raw_state, dict):
        raise HTTPException(status_code=400, detail="env_state dict is required")

    action_idx = int(params.get("action", 0))
    custom_text = params.get("custom_text")
    custom_str = str(custom_text).strip() if isinstance(custom_text, str) and custom_text.strip() else None

    env = LLMChunkTrajectoryEnv(render_mode=None)
    env.reset(seed=0)
    env.set_state(raw_state)
    next_obs, reward, terminated, truncated, info = env.step_with_custom_text(action_idx, custom_text=custom_str)
    next_state = env.get_state()
    snapshot = build_state_step_snapshot(
        next_state,
        step_idx=int(next_state["stage_idx"]),
        bank=env._bank,
        step_reward=float(reward),
    )
    one_hot = [1.0 if i == action_idx else 0.0 for i in range(env.action_space.n)]
    return {
        "success": True,
        "obs": np.asarray(next_obs, dtype=float).tolist(),
        "action": action_idx,
        "action_one_hot": one_hot,
        "reward": float(reward),
        "done": bool(terminated or truncated),
        "info": info,
        "env_state": _serialize_llm_state_for_json(next_state),
        "snapshot": snapshot,
    }


async def create_expiring_turn_credential() -> dict[str, Any]:
    """
    Create expiring TURN credentials using the Metered API.
    Returns the credential info including username, password, and apiKey.
    """
    secret_key = os.environ.get("METERED_SECRET_KEY")
    application_name = os.environ.get("METERED_APP_NAME")
    if not secret_key:
        raise HTTPException(500, detail="METERED_SECRET_KEY not configured")
    if not application_name:
        raise HTTPException(500, detail="METERED_APP_NAME not configured")

    # Create credential that expires in 4 hours (1800 seconds)
    url = f"https://{application_name}.metered.live/api/v1/turn/credential?secretKey={secret_key}"

    async with httpx.AsyncClient() as client:
        response = await client.post(
            url,
            headers={"Content-Type": "application/json"},
            json={"expiryInSeconds": 1800, "label": "rlhfblender-session"},  # 30 mins
        )

        if response.status_code != 200:
            raise HTTPException(500, detail=f"Failed to create TURN credential: {response.text}")

        return response.json()


async def get_cached_ice_servers() -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """
    Get cached ICE servers or create new ones if cache is expired.
    Returns (ice_servers_data, credential) tuple.
    """
    current_time = time.time()

    # Check if cache is still valid (with 5min safety margin)
    if _ice_server_cache["expires_at"] > current_time and _ice_server_cache["servers"] is not None:
        print("Using cached ICE servers")
        return _ice_server_cache["servers"], _ice_server_cache["credential"]

    try:
        print("Creating new ICE server credentials")
        # Create new credentials
        credential = await create_expiring_turn_credential()
        ice_servers_data = await get_ice_servers_from_credential(credential["apiKey"])

        # Cache with expiry (25min to be safe, original is 30min)
        _ice_server_cache.update(
            {"servers": ice_servers_data, "credential": credential, "expires_at": current_time + 1500}  # 25 minutes
        )

        return ice_servers_data, credential

    except Exception as e:
        print(f"Failed to get ICE servers: {e}")
        # Return fallback
        fallback_servers = [{"urls": "stun:stun.l.google.com:19302"}]
        return fallback_servers, None


async def get_ice_servers_from_credential(api_key: str) -> list[dict[str, Any]]:
    """
    Fetch ICE servers using the API key from expiring credential.
    """
    application_name = os.environ.get("METERED_APP_NAME")
    if not application_name:
        raise HTTPException(500, detail="METERED_APP_NAME not configured")

    url = f"https://{application_name}.metered.live/api/v1/turn/credentials?apiKey={api_key}"

    async with httpx.AsyncClient() as client:
        response = await client.get(url)

        if response.status_code != 200:
            raise HTTPException(500, detail=f"Failed to fetch ICE servers: {response.text}")

        return response.json()


@router.get("/ice_servers")
async def ice_servers():
    """
    Return cached or newly created ICE servers for WebRTC (TURN/STUN).
    This lets the frontend fetch ICE config before creating RTCPeerConnection.
    """
    try:
        ice_servers_data, credential = await get_cached_ice_servers()
        return JSONResponse(
            {
                "iceServers": ice_servers_data,
                "credentialExpiry": credential.get("expiryInSeconds", 1800) if credential else 1800,
            }
        )
    except Exception as e:
        # Fallback to public STUN to avoid total failure
        return JSONResponse({"iceServers": [{"urls": "stun:stun.l.google.com:19302"}], "error": str(e)})


@router.post("/initialize_demo_session")
async def initialize_demo_session(request: Request):
    """
    To generate demos, we initialize a gym environment in a separate process, then communicate with it via
    a socket. This function initializes the environment via a gym id, optional seed and returns the port
    :param request:
    :return:
    """
    request = await request.json()
    env_id = request.get("env_id", None)
    exp_id = request.get("exp_id", None)
    seed = request["seed"]
    session_id = request["session_id"]

    action_space = {}
    exp = await db_handler.get_single_entry(database, Experiment, key=exp_id)
    db_env = await db_handler.get_single_entry(database, Environment, key=env_id, key_column="registration_id")
    if db_env is not None:
        action_space = db_env.action_space_info

    try:
        pid, demo_number = await create_new_session(session_id, exp, db_env, int(seed))

        first_step = demo_perform_step(session_id, [])
        success = True
    except Exception:
        pid = -1
        first_step = {"reward": 0, "done": False, "infos": {}}
        success = False

    return {
        "pid": pid,
        "demo_number": demo_number,
        "action_space": action_space,
        "step": first_step,
        "success": success,
    }


@router.post("/demo_step")
async def demo_step(request: Request):
    """
    Performs a step in the demo environment
    :param request:
    :return:
    """
    request = await request.json()
    session_id = request["session_id"]
    action = request["action"]

    try:
        return_data = demo_perform_step(session_id, action)
        success = True
    except Exception:
        return_data = {"reward": 0, "done": False, "infos": {}}
        success = False

    return {"step": return_data, "success": success}


@router.post("/end_demo_session")
async def end_demo_session(request: Request):
    """
    Closes the demo session
    :param request:
    :return:
    """
    request = await request.json()
    session_id = request["session_id"]
    pid = request.get("pid")
    webrtc_enabled = request.get("webrtc_enabled", False)

    if webrtc_enabled:
        # Close WebRTC demo session
        success = await stop_webrtc_demo_session(session_id)
        return {"success": success, "session_type": "webrtc"}

    return {"success": True, "session_type": "standard", "session_id": session_id, "pid": pid}


async def stop_webrtc_demo_session(session_id: str) -> bool:
    """
    Helper function to stop a WebRTC demo session
    """
    try:
        if session_id in webrtc_demo_session.gym_sessions:
            # Save demo data before cleaning up
            track = webrtc_demo_session.gym_sessions[session_id]
            try:
                demo_number = track.demo_counter
                saved_path = track.save_demo_data(demo_number)
                if saved_path:
                    artifacts = _prepare_demo_artifacts(track, saved_path)
                    print(f"Successfully saved WebRTC demo data for session {session_id}")
                    print(f"Artifacts stored at {artifacts.get('projection_file')}")
                else:
                    print(f"No demo data recorded for session {session_id}")
            except Exception as e:
                print(f"Error saving WebRTC demo data: {e}")

            # Clean up the gym session
            track.stop()
            del webrtc_demo_session.gym_sessions[session_id]
        return True
    except Exception as e:
        print(f"Error stopping WebRTC demo session: {e}")
        return False


@router.post("/save_webrtc_demo")
async def save_webrtc_demo(request: Request):
    """
    Save the current WebRTC demo session data to file
    """
    request = await request.json()
    session_id = request["session_id"]
    environment_id = request.get("environment_id")
    experiment_id = request.get("experiment_id")
    dash_demo = request.get("dash_demo")
    projection_method = request.get("projection_method")
    projection_props = request.get("projection_props")
    checkpoint = request.get("checkpoint")
    demo_number = request.get("demo_number")

    try:
        if session_id not in webrtc_demo_session.gym_sessions:
            if dash_demo is not None:
                checkpoint_num = None
                if checkpoint is not None:
                    try:
                        checkpoint_num = int(checkpoint)
                    except (TypeError, ValueError):
                        checkpoint_num = None

                exp_num = None
                if experiment_id is not None:
                    try:
                        exp_num = int(experiment_id)
                    except (TypeError, ValueError):
                        exp_num = None

                env_name = environment_id or "dash-driving-v0"
                exp = (
                    await db_handler.get_single_entry(database, Experiment, key=exp_num)
                    if exp_num is not None
                    else None
                )
                saved_demo_number, saved_path, artifacts = _save_dash_demo_payload(
                    session_id=session_id,
                    experiment_id=exp_num,
                    environment_id=env_name,
                    checkpoint=checkpoint_num,
                    projection_method=projection_method,
                    projection_props=projection_props,
                    demo_number=demo_number,
                    dash_demo=dash_demo,
                    exp=exp,
                )
                return {
                    "success": True,
                    "message": f"Dash demo saved as {saved_path.name}",
                    "demo_number": saved_demo_number,
                    "file_path": str(saved_path),
                    "artifacts": artifacts,
                }

            return {"success": False, "message": "Session not found"}

        track = webrtc_demo_session.gym_sessions[session_id]

        if checkpoint is not None:
            try:
                track.current_checkpoint = int(checkpoint)
            except (TypeError, ValueError):
                track.current_checkpoint = None

        if projection_method:
            track.projection_method = projection_method
        if projection_props:
            track.projection_props = projection_props

        if demo_number is None:
            demo_number = track.demo_counter

        try:
            demo_number = int(demo_number)
        except (TypeError, ValueError):
            demo_number = track.demo_counter

        saved_path = track.save_demo_data(demo_number)

        if not saved_path:
            return {"success": False, "message": "Failed to save demo data"}

        artifacts = _prepare_demo_artifacts(
            track,
            saved_path,
            projection_method_override=projection_method,
            projection_props_override=projection_props,
        )

        return {
            "success": True,
            "message": f"Demo saved as {saved_path.name}",
            "demo_number": demo_number,
            "file_path": str(saved_path),
            "artifacts": artifacts,
        }

    except Exception as e:
        return {"success": False, "message": f"Error: {e!s}"}


@router.post("/gym_offer")
async def gym_offer(request: Request):
    """
    WebRTC offer for gymnasium environment streaming.
    Body JSON: {sdp, type, session_id, experiment_id, environment_id, coordinate?, episode_num?, step?}
    """
    params = await request.json()

    try:
        client_offer = RTCSessionDescription(sdp=params["sdp"], type=params["type"])
        session_id = params["session_id"]
        experiment_id = params["experiment_id"]
        environment_id = params["environment_id"]

        # Optional parameters for state loading
        coordinate = params.get("coordinate")  # [x, y] coordinate pair
        episode_num = params.get("episode_num")  # Episode number for saved state loading
        start_id = normalize_start_id(params.get("start_id", 0))
        step = params.get("step")  # Step number for saved state loading
        checkpoint = params.get("checkpoint")
        projection_method = params.get("projection_method")
        projection_props = params.get("projection_props")
        checkpoint_step: int | None = None
        if checkpoint is not None:
            try:
                checkpoint_step = int(checkpoint)
            except (TypeError, ValueError):
                checkpoint_step = None

        print("Received WebRTC offer for session:", session_id, "experiment:", experiment_id, " environment:", environment_id)
        if coordinate:
            print(f"  Will load state from coordinate: {coordinate}")
        elif episode_num is not None and step is not None:
            print(f"  Will load saved state from checkpoint {checkpoint}, episode {episode_num}, step {step}")
    except KeyError as e:
        raise HTTPException(400, detail=f"Missing required parameter: {e}")

    exp = await db_handler.get_single_entry(database, Experiment, key=experiment_id)
    if exp is None:
        raise HTTPException(404, detail="Experiment not found")

    db_env = await db_handler.get_single_entry(database, Environment, key=environment_id, key_column="registration_id")
    if db_env is None:
        raise HTTPException(404, detail="Environment not found")

    # Get ICE servers using caching
    ice_servers_data, credential = await get_cached_ice_servers()

    # Convert to RTCIceServer objects for WebRTC peer connection
    ice_servers = []
    for server in ice_servers_data:
        ice_servers.append(
            RTCIceServer(urls=[server["urls"]], username=server.get("username"), credential=server.get("credential"))
        )

    print(f"Using {len(ice_servers)} ICE servers for WebRTC connection")

    pc = RTCPeerConnection(configuration=RTCConfiguration(iceServers=ice_servers))

    webrtc_demo_session.pcs.add(pc)

    # Try to create or reuse gymnasium environment track for this session
    try:
        print(f"Creating track for {db_env.registration_id}")

        # Load initial state if coordinate or env_state is provided
        initial_state = None
        if coordinate:
            try:
                meta_path, state_handler, method, model_path, _ = _find_joint_projection_metadata(
                    environment_id,
                    experiment_id,
                    projection_method or "PCA",
                    checkpoint_step=checkpoint_step,
                )
                if not state_handler:
                    raise HTTPException(404, detail="No inverse state projection model found for this experiment/environment")

                print(f"Loading state from coordinate {coordinate} using model {model_path}")
                predicted_states = state_handler.predict(np.array([coordinate], dtype=np.float32))

                initial_state = predicted_states[0]
                print("Successfullxwxy predicted initial state from coordinate")

            except Exception as e:
                print(f"Failed to load initial state from coordinate: {e}")
                initial_state = None
        elif episode_num is not None and step is not None:
            try:
                episode_file_path = str(
                    resolve_artifact_path(
                        category="env_states",
                        env_name=environment_id,
                        benchmark_id=experiment_id,
                        checkpoint_step=checkpoint,
                        episode_num=episode_num,
                        start_id=start_id,
                    )
                )

                # Load the episode data
                env_states = np.load(episode_file_path, allow_pickle=True)

                # Check if the requested step exists
                if step >= len(env_states):
                    raise Exception(f"Step {step} not found in episode {episode_num} (max step: {len(env_states)-1})")

                # Get the env_state for the requested step (handles both wrapped {"state": ...} and direct state dicts)
                step_entry = env_states[step]
                if isinstance(step_entry, (list, np.ndarray)) and len(step_entry) > 0:
                    step_entry = step_entry[0]
                if hasattr(step_entry, "item") and not isinstance(step_entry, dict):
                    try:
                        step_entry = step_entry.item()
                    except Exception:
                        pass
                env_state = step_entry.get("state") if isinstance(step_entry, dict) and "state" in step_entry else step_entry

                if env_state is None:
                    raise Exception(f"env_state is None for episode {episode_num}, step {step}")

                # Handle numpy objects
                initial_state = env_state.item() if hasattr(env_state, "item") else env_state
                print(f"Successfully loaded saved state from episode {episode_num}, step {step}")

            except FileNotFoundError:
                print(f"Episode file not found for episode {episode_num}")
                initial_state = None
            except Exception as e:
                print(f"Failed to load saved state: {e}")
                initial_state = None

        # Session cache with TTL
        SESSION_TTL_SECONDS = 30 * 60
        import time as _time

        # Lazy cleanup of expired sessions
        try:
            to_delete = []
            for sid, t in list(webrtc_demo_session.gym_sessions.items()):
                if getattr(t, "stopped", False):
                    to_delete.append(sid)
                    continue
                last_access = getattr(t, "last_access", 0)
                if last_access and (_time.time() - last_access) > SESSION_TTL_SECONDS:
                    try:
                        t.stop()
                    except Exception:
                        pass
                    to_delete.append(sid)
            for sid in to_delete:
                del webrtc_demo_session.gym_sessions[sid]
        except Exception as e:
            print(f"Session cleanup warning: {e}")

        # Reuse existing track if available and not expired
        # If a specific initial_state was requested (e.g. inverse projection coordinate),
        # recreate the track so the state is guaranteed to be applied.
        if session_id in webrtc_demo_session.gym_sessions and initial_state is not None:
            try:
                webrtc_demo_session.gym_sessions[session_id].stop()
            except Exception:
                pass
            del webrtc_demo_session.gym_sessions[session_id]

        if session_id in webrtc_demo_session.gym_sessions:
            gym_track = webrtc_demo_session.gym_sessions[session_id]
            print(f"Reusing existing environment for session {session_id}")
            gym_track.touch()
            if checkpoint is not None:
                try:
                    gym_track.current_checkpoint = int(checkpoint)
                except (TypeError, ValueError):
                    gym_track.current_checkpoint = None
            if projection_method:
                gym_track.projection_method = projection_method
            if projection_props:
                gym_track.projection_props = projection_props
        else:
            gym_track = GymEnvironmentTrack(
                session_id=session_id,
                exp=exp,
                db_env=db_env,
                seed=42,
                initial_state=initial_state,
                checkpoint_step=checkpoint_step,
                target_width=480,
                target_height=360,
                target_fps=15,
            )
            # Small delay to ensure track is properly initialized
            await asyncio.sleep(0.1)
            gym_track.current_checkpoint = checkpoint_step
            if projection_method:
                gym_track.projection_method = projection_method
            if projection_props:
                gym_track.projection_props = projection_props
            webrtc_demo_session.gym_sessions[session_id] = gym_track
            print(f"Created and cached new environment for session {session_id}")

        # Use MediaRelay to subscribe a per-connection track to the shared session track
        local_track = webrtc_demo_session.relay.subscribe(gym_track)
        sender = pc.addTrack(local_track)
        # Prefer H264 when available (often hardware-accelerated in browsers)
        try:
            from aiortc.rtcrtpsender import RTCRtpSender

            caps = RTCRtpSender.getCapabilities("video")
            preferred = [c for c in caps.codecs if getattr(c, "mimeType", "").lower() == "video/h264"]
            fallback = [c for c in caps.codecs if getattr(c, "mimeType", "").lower() != "video/h264"]
            for transceiver in pc.getTransceivers():
                if transceiver.kind == "video" and hasattr(transceiver, "setCodecPreferences"):
                    transceiver.setCodecPreferences(preferred + fallback)
        except Exception as e:
            print(f"Codec preference setup skipped: {e}")
        print("Track created successfully")

        # Store data channel handler mapping
        print(f"Session {session_id} ready")

    except Exception as e:
        print(f"Failed to create gymnasium track: {e}")
        import traceback

        traceback.print_exc()
        # Continue without raising - let WebRTC try to work without the track
        print("Continuing without gymnasium track - WebRTC will work with limited functionality")

    @pc.on("datachannel")
    def on_datachannel(channel):
        print(f"Data channel received: {channel.label}")

        # Store reference to the data channel for this session
        webrtc_demo_session.data_channels[session_id] = channel

        @channel.on("open")
        def on_open():
            print(f"Data channel {channel.label} opened")
            try:
                channel.send("server_ready")
            except Exception as e:
                print(f"Error sending server_ready: {e}")

        @channel.on("close")
        def on_close():
            print(f"Data channel {channel.label} closed")
            if session_id in webrtc_demo_session.data_channels:
                del webrtc_demo_session.data_channels[session_id]

        @channel.on("message")
        def on_message(message):
            # Handle both string and bytes messages
            try:
                if isinstance(message, bytes):
                    message_str = message.decode("utf-8")
                elif isinstance(message, str):
                    message_str = message
                else:
                    print(f"Unexpected message type: {type(message)}")
                    return

                # Handle ping/pong for connection testing
                if message_str.startswith("ping"):
                    response = "pong" + message_str[4:]
                    channel.send(response)
                    return

                # Forward control messages to gymnasium track
                if session_id in webrtc_demo_session.gym_sessions:
                    webrtc_demo_session.gym_sessions[session_id].handle_control_message(message_str)
                else:
                    print(f"Session {session_id} not found")

            except Exception as e:
                print(f"Error processing message: {e}")

    @pc.on("connectionstatechange")
    async def on_conn_state():
        print(f"Connection state changed to: {pc.connectionState}")
        if pc.connectionState == "failed":
            print(f"Connection failed for session {session_id}, cleaning up...")
            await pc.close()
            webrtc_demo_session.pcs.discard(pc)
            if session_id in webrtc_demo_session.gym_sessions:
                # Clean up the track properly
                try:
                    track = webrtc_demo_session.gym_sessions[session_id]
                    track.stop()
                except Exception as e:
                    print(f"Error stopping track: {e}")
                del webrtc_demo_session.gym_sessions[session_id]
                print(f"Cleaned up session {session_id}")
        elif pc.connectionState == "connected":
            print(f"Successfully connected session {session_id}")

    await pc.setRemoteDescription(client_offer)

    answer = await pc.createAnswer()

    await pc.setLocalDescription(answer)

    return JSONResponse(
        {
            "sdp": pc.localDescription.sdp,
            "type": pc.localDescription.type,
            "session_id": session_id,
            "iceServers": ice_servers_data,
            "credentialExpiry": credential.get("expiryInSeconds", 1800) if credential else 1800,
        }
    )


@router.post("/coordinate_to_render")
async def coordinate_to_render(request: Request):
    """
    Convert 2D coordinates to environment state using inverse state projection,
    load that state into an environment, and return a rendered frame.

    This enables generating novel states from clicking on projection visualizations.
    """
    try:
        request_data = await request.json()

        # Extract parameters
        coordinates = np.array(request_data.get("coordinates"))  # Shape: (N, 2) or (2,)
        env_id = request_data.get("env_id")
        exp_id = request_data.get("exp_id")

        if coordinates is None:
            raise HTTPException(status_code=400, detail="coordinates are required")
        if env_id is None:
            raise HTTPException(status_code=400, detail="env_id is required")
        if exp_id is None:
            raise HTTPException(status_code=400, detail="exp_id is required")

        # Ensure coordinates are 2D array
        if coordinates.ndim == 1:
            coordinates = coordinates.reshape(1, -1)

        # Get environment and experiment info from database
        exp = await db_handler.get_single_entry(database, Experiment, key=exp_id)
        db_env = await db_handler.get_single_entry(database, Environment, key=env_id, key_column="registration_id")

        if exp is None:
            raise HTTPException(status_code=404, detail=f"Experiment {exp_id} not found")
        if db_env is None:
            raise HTTPException(status_code=404, detail=f"Environment {env_id} not found")

        meta_path, state_handler, method, model_path, _ = _find_joint_projection_metadata(
            env_id, exp_id, "PCA", checkpoint_step=None
        )
        target_state = None
        if state_handler:
            try:
                predicted_states = state_handler.predict(coordinates.astype(np.float32))
                if predicted_states:
                    target_state = predicted_states[0]
            except Exception:
                target_state = None

        if target_state is None:
            resolved_state, _ = _resolve_nearest_projected_state(
                env_id,
                _coerce_optional_int(exp_id),
                _coerce_optional_int(request_data.get("checkpoint")),
                [float(coordinates[0, 0]), float(coordinates[0, 1])],
                projection_method="PCA",
            )
            if isinstance(resolved_state, dict):
                target_state = resolved_state.get("state") if "state" in resolved_state else resolved_state
            else:
                target_state = resolved_state

        if target_state is None:
            raise HTTPException(status_code=404, detail="No inverse state projection model found")

        print(f"Predicted state from coordinates {coordinates.tolist()}: {target_state}")

        # Create render from state using helper function
        try:
            render_frame = webrtc_demo_session.create_render_from_state(exp, db_env, target_state)

            # Convert numpy array to base64 encoded image
            if isinstance(render_frame, np.ndarray):
                # Convert to PIL Image
                if render_frame.dtype != np.uint8:
                    render_frame = (render_frame * 255).astype(np.uint8)

                image = Image.fromarray(render_frame)

                # Convert to base64
                buffer = BytesIO()
                image.save(buffer, format="PNG")
                img_str = base64.b64encode(buffer.getvalue()).decode()

                return JSONResponse(
                    {
                        "success": True,
                        "render_frame": img_str,
                        "coordinates": coordinates.tolist(),
                        "state_keys": list(target_state.keys()) if isinstance(target_state, dict) else None,
                    }
                )
            else:
                raise HTTPException(status_code=500, detail="Environment rendering failed")

        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to load state or render: {e!s}")

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal server error: {e!s}")


def _build_painted_trajectory_output_dir(environment_id: str, experiment_id: int | None, checkpoint: int | None) -> Path:
    env_component = _sanitize_component(environment_id)
    exp_component = f"exp-{experiment_id}" if experiment_id is not None else "exp-unknown"
    checkpoint_component = f"checkpoint-{checkpoint}" if checkpoint is not None else "checkpoint-unset"
    output_dir = Path("data") / "saved_projections" / "painted_trajectories" / env_component / exp_component / checkpoint_component
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _build_painted_demo_output_dir(environment_id: str, experiment_id: int | None, checkpoint: int | None) -> Path:
    env_component = _sanitize_component(environment_id)
    exp_component = f"exp-{experiment_id}" if experiment_id is not None else "exp-unknown"
    checkpoint_component = f"checkpoint-{checkpoint}" if checkpoint is not None else "checkpoint-unset"
    output_dir = Path("data") / "generated_demos" / "painted_trajectories" / env_component / exp_component / checkpoint_component
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _frame_to_base64(render_frame: np.ndarray) -> str:
    if render_frame.dtype != np.uint8:
        render_frame = np.clip(render_frame * 255.0, 0, 255).astype(np.uint8)
    image = Image.fromarray(render_frame)
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()


def _resample_painted_coordinates(raw_coords: np.ndarray, target_steps: int | None = None) -> np.ndarray:
    """Resample freehand 2D coordinates evenly along arc-length while preserving exact start and end points."""
    pts = np.asarray(raw_coords, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError("coordinates must have shape (N, 2)")
    finite_mask = np.all(np.isfinite(pts), axis=1)
    pts = pts[finite_mask]
    if len(pts) < 2:
        raise ValueError("At least two finite [x, y] coordinates are required")

    dedup: list[np.ndarray] = [pts[0]]
    for pt in pts[1:]:
        if float(np.hypot(pt[0] - dedup[-1][0], pt[1] - dedup[-1][1])) > 1e-7:
            dedup.append(pt)
    if len(dedup) < 2:
        dedup.append(pts[-1].copy())
    clean = np.vstack(dedup)

    seg_lens = np.hypot(np.diff(clean[:, 0]), np.diff(clean[:, 1]))
    cum_s = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total_len = float(cum_s[-1])
    if total_len <= 1e-8:
        return clean[:2].astype(np.float32)

    if target_steps is not None:
        n_steps = int(np.clip(int(target_steps), 4, 128))
    else:
        n_steps = int(np.clip(max(len(clean), 32), 28, 50))

    sample_s = np.linspace(0.0, total_len, n_steps, dtype=np.float64)
    xs = np.interp(sample_s, cum_s, clean[:, 0])
    ys = np.interp(sample_s, cum_s, clean[:, 1])
    resampled = np.stack([xs, ys], axis=1).astype(np.float32)
    resampled[0] = clean[0].astype(np.float32)
    resampled[-1] = clean[-1].astype(np.float32)
    return resampled


def _load_rollout_transitions_for_painting(
    environment_id: str,
    experiment_id: int,
    checkpoint_step: int | None,
    projection_method: str,
    start_id: int = 0,
    exp: Experiment | None = None,
) -> dict[str, Any] | None:
    """Load reference `(coords_2d, obs, actions, dones)` for inverse projection & action inference."""
    from rlhfblender.projections.generate_projections import (
        is_spatial_env_map,
        project_observations_to_env_map,
    )

    candidate_ckpts: list[int] = []
    if checkpoint_step is not None:
        candidate_ckpts.append(int(checkpoint_step))
    if exp is not None and getattr(exp, "checkpoint_list", None):
        for raw_c in reversed(list(exp.checkpoint_list or [])):
            parsed_c = _coerce_optional_int(raw_c)
            if parsed_c is not None and parsed_c not in candidate_ckpts:
                candidate_ckpts.append(parsed_c)
    for fallback_c in (0, 1, 2, 3, 4, 5):
        if fallback_c not in candidate_ckpts:
            candidate_ckpts.append(fallback_c)

    use_env_map = is_spatial_env_map(environment_id, projection_method)
    exp_path = (getattr(exp, "path", None) or getattr(exp, "exp_path", None)) if exp is not None else None

    for ckpt in candidate_ckpts:
        sids = [start_id]
        if use_env_map:
            avail_sids = list_available_start_ids(environment_id, experiment_id, ckpt)
            for s_cand in avail_sids:
                if s_cand not in sids:
                    sids.append(s_cand)

        obs_list: list[np.ndarray] = []
        act_list: list[np.ndarray] = []
        done_list: list[np.ndarray] = []
        coord_list: list[np.ndarray] = []

        for sid_curr in sids:
            ep_dir = _find_episode_directory(environment_id, experiment_id, ckpt, start_id=sid_curr)
            if ep_dir is None:
                continue

            def _sort_ep(p: Path) -> int:
                try:
                    return int(p.stem.split("_")[-1])
                except Exception:
                    return 10**9

            ep_files = sorted(ep_dir.glob("benchmark_*.npz"), key=_sort_ep)
            if not ep_files:
                continue

            sid_obs_chunks: list[np.ndarray] = []
            sid_act_chunks: list[np.ndarray] = []
            sid_done_chunks: list[np.ndarray] = []
            for ep_f in ep_files:
                try:
                    with np.load(ep_f, allow_pickle=True) as npz_d:
                        if "obs" not in npz_d:
                            continue
                        ep_obs = _normalize_obs_for_projection(npz_d["obs"])
                        n_ep = int(ep_obs.shape[0])
                        if n_ep == 0:
                            continue
                        sid_obs_chunks.append(ep_obs)
                        if "actions" in npz_d and len(npz_d["actions"]) >= n_ep:
                            sid_act_chunks.append(np.asarray(npz_d["actions"][:n_ep]))
                        else:
                            sid_act_chunks.append(np.zeros((n_ep, 1), dtype=np.float32))
                        if "dones" in npz_d and len(npz_d["dones"]) >= n_ep:
                            d_arr = np.asarray(npz_d["dones"][:n_ep], dtype=bool).copy()
                        else:
                            d_arr = np.zeros(n_ep, dtype=bool)
                        d_arr[-1] = True
                        sid_done_chunks.append(d_arr)
                except Exception:
                    continue

            if not sid_obs_chunks:
                continue
            sid_obs = np.concatenate(sid_obs_chunks, axis=0).astype(np.float32, copy=False)
            sid_act = np.concatenate(sid_act_chunks, axis=0)
            sid_done = np.concatenate(sid_done_chunks, axis=0)

            sid_coords: np.ndarray | None = None
            if use_env_map:
                sid_coords, _ = project_observations_to_env_map(sid_obs, environment_id, exp_path=exp_path)
            else:
                proj_npz = resolve_projection_cache_path(
                    Path("data") / "saved_projections",
                    environment_id,
                    experiment_id,
                    ckpt,
                    projection_method,
                    sid_curr,
                    suffix=".npz",
                )
                if proj_npz.exists():
                    try:
                        with np.load(proj_npz, allow_pickle=True) as cached_p:
                            if "projection_array" in cached_p:
                                sid_coords = np.asarray(cached_p["projection_array"], dtype=np.float32)
                    except Exception:
                        sid_coords = None
                if sid_coords is None:
                    env_clean = process_env_name(environment_id)
                    p_hash = build_projection_hash(env_clean, experiment_id, ckpt, projection_method, sid_curr)
                    json_cand = Path("data") / "saved_projections" / f"{p_hash}.json"
                    if json_cand.is_file():
                        try:
                            pdata = json.loads(json_cand.read_text(encoding="utf-8"))
                            if isinstance(pdata.get("projection"), list) and pdata["projection"]:
                                sid_coords = np.asarray(pdata["projection"], dtype=np.float32)
                        except Exception:
                            sid_coords = None

            if sid_coords is None or sid_coords.ndim != 2 or sid_coords.shape[1] < 2 or sid_coords.shape[0] == 0:
                continue

            n_align = min(sid_obs.shape[0], sid_coords.shape[0], sid_act.shape[0], sid_done.shape[0])
            if n_align <= 1:
                continue
            obs_list.append(sid_obs[:n_align])
            act_list.append(sid_act[:n_align])
            done_val = sid_done[:n_align].copy()
            done_val[-1] = True
            done_list.append(done_val)
            coord_list.append(sid_coords[:n_align, :2].astype(np.float32))

        if obs_list and coord_list:
            return {
                "checkpoint": ckpt,
                "obs": np.concatenate(obs_list, axis=0),
                "actions": np.concatenate(act_list, axis=0),
                "dones": np.concatenate(done_list, axis=0),
                "coords": np.concatenate(coord_list, axis=0),
            }

    return None


def _reconstruct_env_map_painted_observations(
    coordinates: np.ndarray,
    environment_id: str,
    ref_bundle: dict[str, Any] | None,
    db_env: Environment,
    exp: Experiment | None,
) -> np.ndarray:
    """Reconstruct exact physical-map observations along a painted 2D path in `EnvMap` mode."""
    from scipy import spatial as sp_spatial

    from rlhfblender.projections.generate_projections import (
        dash_topdown_xy_to_frenet,
        get_spatial_env_spec,
        project_observations_to_env_map,
    )

    spec = get_spatial_env_spec(environment_id) or {"kind": "lunarlander", "x_range": (-1.0, 1.0), "y_range": (-0.59, 1.41)}
    kind = spec["kind"]
    n_steps = int(coordinates.shape[0])

    obs_shape = (db_env.observation_space_info or {}).get("shape") if db_env is not None else None
    default_obs_dim = int(np.prod(obs_shape)) if isinstance(obs_shape, (list, tuple)) and len(obs_shape) > 0 else 8
    ref_obs = ref_bundle["obs"] if ref_bundle is not None else None
    ref_coords = ref_bundle["coords"] if ref_bundle is not None else None
    obs_dim = int(ref_obs.shape[1]) if ref_obs is not None and ref_obs.ndim == 2 else default_obs_dim

    recon = np.zeros((n_steps, obs_dim), dtype=np.float32)
    base_x = tuple(float(v) for v in spec["x_range"])
    base_y = tuple(float(v) for v in spec["y_range"])

    if ref_obs is not None and ref_coords is not None and len(ref_obs) > 0:
        span_x = max(base_x[1] - base_x[0], 1e-3)
        span_y = max(base_y[1] - base_y[0], 1e-3)
        scale_vec = np.array([[1.0 / span_x, 1.0 / span_y]], dtype=np.float32)
        tree = sp_spatial.KDTree(np.asarray(ref_coords[:, :2], dtype=np.float32) * scale_vec)
        k = min(8, len(ref_obs))
        dists, idxs = tree.query(coordinates * scale_vec, k=k)
        if k == 1:
            dists = dists[:, None]
            idxs = idxs[:, None]
        weights = 1.0 / (np.asarray(dists, dtype=np.float32) ** 2 + 1e-3)
        weights /= np.sum(weights, axis=1, keepdims=True)
        recon[:, :] = np.sum(ref_obs[idxs, :] * weights[:, :, None], axis=1).astype(np.float32)

    exp_path = (getattr(exp, "path", None) or getattr(exp, "exp_path", None)) if exp is not None else None
    tmeta: dict[str, Any] = {}
    if ref_obs is not None and len(ref_obs) > 0:
        _, tmeta = project_observations_to_env_map(ref_obs, environment_id, exp_path=exp_path)

    # Smooth path tangent per painted step for physically consistent velocity features
    dx = np.gradient(coordinates[:, 0]).astype(np.float32)
    dy = np.gradient(coordinates[:, 1]).astype(np.float32)

    if kind == "lunarlander":
        recon[:, 0] = coordinates[:, 0]
        if obs_dim > 1:
            recon[:, 1] = coordinates[:, 1]
        if obs_dim >= 6:
            # ~5 Box2D frames per painted point (~0.1s/pt) -> normalized velocity ~ delta / 0.1
            recon[:, 2] = np.clip(dx * 8.0, -0.85, 0.85)
            recon[:, 3] = np.clip(dy * 8.0, -0.85, 0.85)
            recon[:, 4] = np.clip(-dx * 1.5, -0.25, 0.25)
            recon[:, 5] = np.gradient(recon[:, 4]).astype(np.float32) * 2.0
        if obs_dim >= 8:
            on_pad = (np.abs(coordinates[:, 0]) <= 0.22) & (coordinates[:, 1] <= 0.05) & (coordinates[:, 1] >= -0.14)
            in_air = coordinates[:, 1] > 0.08
            recon[in_air, 6] = 0.0
            recon[in_air, 7] = 0.0
            recon[on_pad, 2:6] *= 0.2
            recon[on_pad, 6] = 1.0
            recon[on_pad, 7] = 1.0
    elif kind == "metaworld":
        gx_val = coordinates[:, 0].copy()
        gy_val = coordinates[:, 1].copy()
        prev_coords = np.vstack([coordinates[0:1], coordinates[:-1]])
        prev_gx = prev_coords[:, 0].copy()
        prev_gy = prev_coords[:, 1].copy()
        if tmeta.get("vecnorm") and "mean" in tmeta and "std" in tmeta:
            m = tmeta["mean"]
            s = tmeta["std"]
            gx_val = (gx_val - float(m[0])) / max(float(s[0]), 1e-6)
            gy_val = (gy_val - float(m[1])) / max(float(s[1]), 1e-6)
            prev_gx = (prev_gx - float(m[0])) / max(float(s[0]), 1e-6)
            prev_gy = (prev_gy - float(m[1])) / max(float(s[1]), 1e-6)
        recon[:, 0] = gx_val
        if obs_dim > 1:
            recon[:, 1] = gy_val
        # MetaWorld V3 stacks 2 frames of 18D state + 3D goal -> update previous-frame hand XY too
        if obs_dim >= 36:
            recon[:, 18] = prev_gx
            recon[:, 19] = prev_gy
    elif kind == "intersection":
        recon[:, 0] = 1.0
        if obs_dim > 1:
            recon[:, 1] = coordinates[:, 0] / 80.0
        if obs_dim > 2:
            recon[:, 2] = -coordinates[:, 1] / 80.0
        if obs_dim >= 5:
            # Ego velocity along tangent (in Highway-env normalized units ~ m/s / 20)
            recon[:, 3] = np.clip(dx * 0.35, -0.8, 0.8)
            recon[:, 4] = np.clip(-dy * 0.35, -0.8, 0.8)
        if obs_dim >= 7:
            headings = np.arctan2(-dy, dx)
            recon[:, 5] = np.cos(headings).astype(np.float32)
            recon[:, 6] = np.sin(headings).astype(np.float32)
    elif kind == "dash":
        station_raw, lat_raw = dash_topdown_xy_to_frenet(coordinates, scenario_key="rough_road")
        station_m = station_raw.astype(np.float32, copy=True)
        lat_m = lat_raw.astype(np.float32, copy=True)
        if tmeta.get("vecnorm") and "mean" in tmeta and "std" in tmeta:
            m = tmeta["mean"]
            s = tmeta["std"]
            station_m = (station_m - float(m[0])) / max(float(s[0]), 1e-6)
            lat_m = (lat_m - float(m[1])) / max(float(s[1]), 1e-6)
        if obs_dim > 2:
            recon[:, 2] = station_m
        if obs_dim > 3:
            recon[:, 3] = lat_m
        if obs_dim > 7:
            recon[:, 7] = (np.abs(lat_raw) > 3.75).astype(np.float32)

    return recon


def _load_or_fit_inverse_obs_handler(
    environment_id: str,
    experiment_id: int,
    checkpoint_step: int | None,
    projection_method: str,
    start_id: int,
    ref_bundle: dict[str, Any] | None,
) -> tuple[InverseProjectionHandler | None, Path | None]:
    """Load a cached `InverseProjectionHandler` (.pth) or fit and cache one on the checkpoint's rollouts."""
    models_dir = Path("data") / "saved_projections" / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    env_clean = process_env_name(environment_id)
    ckpt = ref_bundle["checkpoint"] if ref_bundle is not None else (checkpoint_step if checkpoint_step is not None else 0)

    candidates: list[Path] = [
        models_dir / f"{build_projection_hash(env_clean, experiment_id, ckpt, projection_method, start_id)}_inverse.pth",
        models_dir / f"{legacy_projection_hash(env_clean, experiment_id, ckpt, projection_method)}_inverse.pth",
    ]
    if start_id != 0:
        candidates.append(
            models_dir / f"{build_projection_hash(env_clean, experiment_id, ckpt, projection_method, 0)}_inverse.pth"
        )
    for glob_pat in (
        f"{env_clean}_{experiment_id}_*_{projection_method}_inverse.pth",
        f"{env_clean}_*_{projection_method}_inverse.pth",
    ):
        for matched in sorted(models_dir.glob(glob_pat), key=lambda p: p.stat().st_mtime, reverse=True):
            if matched not in candidates:
                candidates.append(matched)

    for cand in candidates:
        if cand.is_file():
            try:
                handler = InverseProjectionHandler(save_model=False, save_dir=str(models_dir))
                handler.load_model(str(cand))
                return handler, cand
            except Exception as exc:
                logger.warning("Failed loading cached inverse obs model %s: %s", cand, exc)

    if ref_bundle is not None and len(ref_bundle["obs"]) >= 8:
        try:
            import torch

            handler = InverseProjectionHandler(
                model_type="mlp",
                num_epochs=25,
                batch_size=min(64, max(4, len(ref_bundle["obs"]) // 2)),
                save_model=False,
                save_dir=str(models_dir),
            )
            handler.fit(data=ref_bundle["obs"], coords=ref_bundle["coords"], validation_split=0.1, verbose=False)
            save_target = models_dir / f"{build_projection_hash(env_clean, experiment_id, ckpt, projection_method, start_id)}_inverse.pth"
            try:
                torch.save(
                    {
                        "model_state_dict": handler.model.state_dict(),
                        "model_type": handler.model_type,
                        "data_shape": ref_bundle["obs"].shape,
                        "hidden_dims": handler.hidden_dims,
                    },
                    save_target,
                )
            except Exception:
                pass
            return handler, save_target
        except Exception as exc:
            logger.warning("On-the-fly InverseProjectionHandler fit failed: %s", exc)

    return None, None


def _infer_actions_for_painted_trajectory(
    painted_obs: np.ndarray,
    coordinates: np.ndarray,
    ref_bundle: dict[str, Any] | None,
    db_env: Environment | None,
    environment_id: str,
    projection_method: str,
) -> np.ndarray:
    """Infer realistic actions along the painted trajectory via rollout transition k-NN + kinematic bounds."""
    from scipy import spatial as sp_spatial

    from rlhfblender.projections.generate_projections import get_spatial_env_spec, is_spatial_env_map

    n_steps = int(painted_obs.shape[0])
    act_info = (db_env.action_space_info or {}) if db_env is not None else {}
    label_str = str(act_info.get("label") or "")
    is_discrete = "discrete" in label_str.lower()
    raw_shape = act_info.get("shape") or ([1] if is_discrete else [2])
    act_dim = int(np.prod(raw_shape)) if isinstance(raw_shape, (list, tuple)) and len(raw_shape) > 0 else 1
    low_bounds = act_info.get("low")
    high_bounds = act_info.get("high")

    inferred: np.ndarray | None = None
    if ref_bundle is not None and len(ref_bundle["obs"]) >= 3:
        r_obs = np.asarray(ref_bundle["obs"], dtype=np.float32)
        r_act = np.asarray(ref_bundle["actions"])
        r_done = np.asarray(ref_bundle["dones"], dtype=bool)
        valid_idx = np.where(~r_done[:-1])[0]
        if valid_idx.size >= 2 and r_obs.shape[1] == painted_obs.shape[1]:
            s_cur = r_obs[valid_idx]
            ds_cur = r_obs[valid_idx + 1] - s_cur
            a_cur = r_act[valid_idx]

            p_next = np.vstack([painted_obs[1:], painted_obs[-1:]])
            dp_cur = p_next - painted_obs

            s_mean = np.mean(s_cur, axis=0)
            s_std = np.where(np.std(s_cur, axis=0) < 1e-6, 1.0, np.std(s_cur, axis=0))
            ds_mean = np.mean(ds_cur, axis=0)
            ds_std = np.where(np.std(ds_cur, axis=0) < 1e-6, 1.0, np.std(ds_cur, axis=0))

            ref_feat = np.hstack([(s_cur - s_mean) / s_std, 2.0 * (ds_cur - ds_mean) / ds_std]).astype(np.float32)
            qry_feat = np.hstack([(painted_obs - s_mean) / s_std, 2.0 * (dp_cur - ds_mean) / ds_std]).astype(np.float32)

            k = min(7, len(ref_feat))
            tree = sp_spatial.KDTree(ref_feat)
            dists, nn_idx = tree.query(qry_feat, k=k)
            if k == 1:
                dists = dists[:, None]
                nn_idx = nn_idx[:, None]
            weights = 1.0 / (np.asarray(dists, dtype=np.float32) ** 2 + 1e-3)
            weights /= np.sum(weights, axis=1, keepdims=True)

            if is_discrete or (a_cur.ndim == 1 and np.issubdtype(a_cur.dtype, np.integer)):
                a_flat = np.asarray(a_cur).reshape(len(a_cur), -1)
                if a_flat.shape[1] == 1:
                    chosen = np.zeros(n_steps, dtype=np.int64)
                    for t_i in range(n_steps):
                        votes: dict[int, float] = {}
                        for j_i in range(k):
                            cls = int(round(float(a_flat[nn_idx[t_i, j_i], 0])))
                            votes[cls] = votes.get(cls, 0.0) + float(weights[t_i, j_i])
                        chosen[t_i] = max(votes.items(), key=lambda kv: kv[1])[0]
                    inferred = chosen if a_cur.ndim == 1 else chosen.reshape(n_steps, 1)
                else:
                    # One-hot discrete actions
                    weighted_oh = np.sum(a_flat[nn_idx] * weights[:, :, None], axis=1)
                    best_cls = np.argmax(weighted_oh, axis=1)
                    oh_out = np.zeros_like(weighted_oh, dtype=np.float32)
                    oh_out[np.arange(n_steps), best_cls] = 1.0
                    inferred = oh_out
            else:
                a_mat = np.asarray(a_cur, dtype=np.float32).reshape(len(a_cur), -1)
                inferred = np.sum(a_mat[nn_idx] * weights[:, :, None], axis=1).astype(np.float32)

    if inferred is None:
        if is_discrete:
            inferred = np.zeros(n_steps, dtype=np.int64)
        else:
            inferred = np.zeros((n_steps, act_dim), dtype=np.float32)

    # For MetaWorld direct tabletop coordinate painting, blend XY displacement directly into action[:, 0:2]
    if (
        not is_discrete
        and inferred.ndim == 2
        and inferred.shape[1] >= 2
        and is_spatial_env_map(environment_id, projection_method)
        and (get_spatial_env_spec(environment_id) or {}).get("kind") == "metaworld"
    ):
        dx = np.gradient(coordinates[:, 0]).astype(np.float32)
        dy = np.gradient(coordinates[:, 1]).astype(np.float32)
        inferred[:, 0] = np.clip(0.35 * inferred[:, 0] + 0.65 * np.clip(dx * 25.0, -1.0, 1.0), -1.0, 1.0)
        inferred[:, 1] = np.clip(0.35 * inferred[:, 1] + 0.65 * np.clip(dy * 25.0, -1.0, 1.0), -1.0, 1.0)

    if not is_discrete and inferred.ndim == 2 and low_bounds is not None and high_bounds is not None:
        try:
            lo = np.asarray(low_bounds, dtype=np.float32).reshape(1, -1)
            hi = np.asarray(high_bounds, dtype=np.float32).reshape(1, -1)
            if lo.shape[1] == inferred.shape[1] and hi.shape[1] == inferred.shape[1]:
                inferred = np.clip(inferred, lo, hi)
        except Exception:
            pass

    return inferred


def _render_painted_states_preview(
    exp: Experiment,
    db_env: Environment,
    states: list[Any],
    output_dir: Path,
    stem: str,
    seed: int = 42,
) -> tuple[Path | None, list[str], list[str]]:
    """Render inverse-projected environment states using a single reusable env instance."""
    warnings: list[str] = []
    preview_frames: list[str] = []
    if not states:
        return None, preview_frames, warnings

    env_lower = str(exp.env_id or "").lower()
    if "dash-driving" in env_lower or "llm-chunk" in env_lower:
        return None, preview_frames, warnings

    renders: list[np.ndarray] = []
    env_wrapper = None
    env = None
    try:
        from multi_type_feedback.save_reset_wrapper import SaveResetEnvWrapper

        from rlhfblender.data_collection.environment_handler import get_environment

        env_wrapper = get_environment(
            env_name=exp.env_id,
            environment_config=exp.environment_config,
            n_envs=1,
            additional_packages=db_env.additional_gym_packages,
            gym_entry_point=db_env.gym_entry_point,
        )
        base_env = env_wrapper.envs[0] if hasattr(env_wrapper, "envs") else env_wrapper
        env = SaveResetEnvWrapper(base_env)
        env.reset(seed=seed)

        env_to_check = env.unwrapped if hasattr(env, "unwrapped") else env
        rotate_corner = bool(
            hasattr(env_to_check, "camera_name") and str(getattr(env_to_check, "camera_name", "")).startswith("corner")
        )

        for idx, state in enumerate(states):
            if state is None:
                continue
            try:
                inner_state = state.get("state") if isinstance(state, dict) and "state" in state else state
                env.load_state({"state": inner_state, "observation": None})
                frame = env.render()
                if isinstance(frame, np.ndarray):
                    if rotate_corner:
                        frame = np.rot90(frame, k=2)
                    renders.append(frame)
            except Exception as exc:
                if idx == 0:
                    warnings.append(f"State preview render unavailable for {exp.env_id}: {exc}")
                    break
    except Exception as exc:
        warnings.append(f"Could not initialize preview renderer for {exp.env_id}: {exc}")
    finally:
        try:
            if env_wrapper is not None and hasattr(env_wrapper, "close"):
                env_wrapper.close()
            elif env is not None and hasattr(env, "close"):
                env.close()
        except Exception:
            pass

    if not renders:
        return None, preview_frames, warnings

    sample_count = min(6, len(renders))
    sample_indices = np.linspace(0, len(renders) - 1, sample_count, dtype=int)
    for s_idx in sample_indices:
        try:
            preview_frames.append(f"data:image/png;base64,{_frame_to_base64(renders[int(s_idx)])}")
        except Exception:
            pass

    video_base = output_dir / stem
    try:
        encode_video(np.asarray(renders), str(video_base))
        candidate_path = video_base.with_suffix(".mp4")
        if candidate_path.exists():
            return candidate_path, preview_frames, warnings
    except Exception as exc:
        warnings.append(f"Failed to encode painted trajectory video: {exc}")

    return None, preview_frames, warnings


@router.post("/paint_latent_trajectory")
async def paint_latent_trajectory(request: Request):
    """
    Persist a user-painted 2D trajectory in projection space (either direct `EnvMap`
    coordinates or learned `PCA` / `UMAP` / `t-SNE` embeddings), inverse-project it
    into `(observations, actions[, env_states])`, and save a training-ready `.npz`
    demonstration file for `DynamicRLHF`.
    """
    try:
        from scipy import spatial as sp_spatial

        from rlhfblender.projections.generate_projections import ENV_MAP_METHOD, is_spatial_env_map

        request_data = await request.json()
        raw_coordinates = request_data.get("coordinates")
        if not raw_coordinates:
            raise HTTPException(status_code=400, detail="coordinates are required")

        raw_arr = np.asarray(raw_coordinates, dtype=np.float32)
        if raw_arr.ndim != 2 or raw_arr.shape[1] != 2 or len(raw_arr) < 2:
            raise HTTPException(status_code=400, detail="coordinates must be an array of at least two [x, y] pairs")

        target_steps = _coerce_optional_int(request_data.get("target_steps"))
        coordinates = _resample_painted_coordinates(raw_arr, target_steps=target_steps)

        env_id = request_data.get("env_id")
        exp_id = _coerce_optional_int(request_data.get("exp_id"))
        if not env_id:
            raise HTTPException(status_code=400, detail="env_id is required")
        if exp_id is None:
            raise HTTPException(status_code=400, detail="exp_id must be a valid integer")

        checkpoint_step = _coerce_optional_int(request_data.get("checkpoint"))
        start_id = normalize_start_id(request_data.get("start_id", 0))
        session_id = str(request_data.get("session_id") or f"painted_{int(time.time() * 1000)}")
        requested_method = str(request_data.get("projection_method") or ENV_MAP_METHOD)

        exp = await db_handler.get_single_entry(database, Experiment, key=exp_id)
        if exp is None:
            raise HTTPException(status_code=404, detail=f"Experiment {exp_id} not found")
        db_env = await db_handler.get_single_entry(database, Environment, key=env_id, key_column="registration_id")
        if db_env is None:
            raise HTTPException(status_code=404, detail=f"Environment {env_id} not found")

        use_env_map = is_spatial_env_map(env_id, requested_method)
        effective_method = ENV_MAP_METHOD if use_env_map else requested_method

        ref_bundle = _load_rollout_transitions_for_painting(
            environment_id=env_id,
            experiment_id=exp_id,
            checkpoint_step=checkpoint_step,
            projection_method=effective_method,
            start_id=start_id,
            exp=exp,
        )

        warnings: list[str] = []
        predicted_obs: np.ndarray | None = None
        predicted_states: list[Any] = []
        inverse_source = "unknown"
        model_path_str: str | None = None
        meta_path_str: str | None = None

        if use_env_map:
            predicted_obs = _reconstruct_env_map_painted_observations(
                coordinates=coordinates,
                environment_id=env_id,
                ref_bundle=ref_bundle,
                db_env=db_env,
                exp=exp,
            )
            inverse_source = "env_map_direct"
            if _is_lunar_lander_env(env_id):
                base_lunar: dict[str, Any] | None = None
                try:
                    starts_meta = load_start_states_metadata(env_id, exp_id, checkpoint_step=checkpoint_step)
                    matched = next((s for s in starts_meta if int(s.get("start_id", -1)) == start_id), None)
                    if matched is None and starts_meta:
                        matched = starts_meta[0]
                    if isinstance(matched, dict):
                        base_lunar = matched
                except Exception:
                    base_lunar = None
                predicted_states = [_lunar_state_from_observation(obs_row, base_state=base_lunar) for obs_row in predicted_obs]
        else:
            obs_handler, obs_model_path = _load_or_fit_inverse_obs_handler(
                environment_id=env_id,
                experiment_id=exp_id,
                checkpoint_step=checkpoint_step,
                projection_method=effective_method,
                start_id=start_id,
                ref_bundle=ref_bundle,
            )
            if obs_handler is not None:
                raw_pred = obs_handler.predict(coordinates)
                predicted_obs = np.asarray(raw_pred, dtype=np.float32)
                if predicted_obs.ndim > 2:
                    predicted_obs = predicted_obs.reshape(predicted_obs.shape[0], -1)
                inverse_source = "inverse_projection_mlp"
                model_path_str = str(obs_model_path) if obs_model_path else None

            meta_path, state_handler, _, state_model_path, joint_warnings = _find_joint_projection_metadata(
                env_id,
                exp_id,
                effective_method,
                checkpoint_step=checkpoint_step,
                fallback_to_pca=(effective_method == "PCA"),
            )
            warnings.extend(joint_warnings)
            if meta_path is not None:
                meta_path_str = str(meta_path)
            if state_handler is not None:
                try:
                    predicted_states = state_handler.predict(coordinates)
                    if model_path_str is None and state_model_path is not None:
                        model_path_str = str(state_model_path)
                    if predicted_obs is None and predicted_states:
                        flat_rows = []
                        for st in predicted_states:
                            if isinstance(st, dict):
                                row_vals: list[float] = []
                                for k_name in sorted(st.keys()):
                                    row_vals.extend(np.asarray(st[k_name], dtype=np.float32).reshape(-1).tolist())
                                flat_rows.append(row_vals)
                        if flat_rows:
                            cand_obs = np.asarray(flat_rows, dtype=np.float32)
                            expected_shape = (db_env.observation_space_info or {}).get("shape")
                            expected_dim = (
                                int(np.prod(expected_shape))
                                if isinstance(expected_shape, (list, tuple)) and len(expected_shape) > 0
                                else cand_obs.shape[1]
                            )
                            if cand_obs.shape[1] == expected_dim:
                                predicted_obs = cand_obs
                                inverse_source = "inverse_state_projection"
                except Exception as st_exc:
                    warnings.append(f"Inverse state model prediction warning: {st_exc}")

            if predicted_obs is None and ref_bundle is not None and len(ref_bundle["obs"]) > 0:
                r_coords = ref_bundle["coords"]
                r_obs = ref_bundle["obs"]
                tree = sp_spatial.KDTree(r_coords)
                k = min(6, len(r_obs))
                dists, idxs = tree.query(coordinates, k=k)
                if k == 1:
                    dists = dists[:, None]
                    idxs = idxs[:, None]
                w = 1.0 / (np.asarray(dists, dtype=np.float32) ** 2 + 1e-4)
                w /= np.sum(w, axis=1, keepdims=True)
                predicted_obs = np.sum(r_obs[idxs] * w[:, :, None], axis=1).astype(np.float32)
                inverse_source = "nearest_projection_interpolation"

            if not predicted_states and predicted_obs is not None and _is_lunar_lander_env(env_id):
                predicted_states = [_lunar_state_from_observation(obs_row) for obs_row in predicted_obs]

        if predicted_obs is None or len(predicted_obs) == 0:
            raise HTTPException(
                status_code=404,
                detail=(
                    "No inverse projection model or reference rollout data found for this experiment/checkpoint. "
                    "Load projection data first before painting a trajectory."
                ),
            )

        inferred_actions = _infer_actions_for_painted_trajectory(
            painted_obs=predicted_obs,
            coordinates=coordinates,
            ref_bundle=ref_bundle,
            db_env=db_env,
            environment_id=env_id,
            projection_method=effective_method,
        )

        n_steps = int(len(coordinates))
        rewards_arr = np.zeros(n_steps, dtype=np.float32)
        dones_list = [False for _ in range(n_steps)]
        dones_list[-1] = True
        dones_arr = np.asarray(dones_list, dtype=bool)
        episode_steps_arr = np.arange(n_steps, dtype=np.int32)
        infos_arr = np.asarray([{"source": "latent_painter", "projection_coordinate": coordinates[i].tolist()} for i in range(n_steps)], dtype=object)
        env_states_for_npz = (
            np.asarray(predicted_states, dtype=object)
            if len(predicted_states) == n_steps
            else np.asarray([None for _ in range(n_steps)], dtype=object)
        )

        safe_session_id = _sanitize_component(session_id)
        timestamp_ms = int(time.time() * 1000)
        stem = f"{safe_session_id}_painted_{timestamp_ms}"

        demo_output_dir = _build_painted_demo_output_dir(env_id, exp_id, checkpoint_step)
        demo_npz_path = demo_output_dir / f"{stem}.npz"
        np.savez(
            demo_npz_path,
            obs=np.asarray(predicted_obs, dtype=np.float32),
            actions=inferred_actions,
            rewards=rewards_arr,
            dones=dones_arr,
            infos=infos_arr,
            env_states=env_states_for_npz,
            episode_steps=episode_steps_arr,
            episode_rewards=np.asarray([0.0], dtype=np.float32),
            episode_lengths=np.asarray([n_steps], dtype=np.int32),
        )

        artifact_dir = _build_painted_trajectory_output_dir(env_id, exp_id, checkpoint_step)
        artifact_path = artifact_dir / f"{stem}.json"
        video_path, preview_frames, render_warnings = _render_painted_states_preview(
            exp=exp,
            db_env=db_env,
            states=predicted_states,
            output_dir=artifact_dir,
            stem=stem,
        )

        serializable_states = convert_to_serializable(predicted_states) if predicted_states else []
        state_keys = (
            sorted(serializable_states[0].keys())
            if serializable_states and isinstance(serializable_states[0], dict)
            else []
        )

        payload: dict[str, Any] = {
            "success": True,
            "trajectory_id": stem,
            "session_id": session_id,
            "environment_id": env_id,
            "experiment_id": exp_id,
            "checkpoint": checkpoint_step,
            "start_id": start_id,
            "projection_method": effective_method,
            "requested_projection_method": requested_method,
            "joint_metadata_path": meta_path_str,
            "inverse_model_path": model_path_str,
            "inverse_source": inverse_source,
            "projection": coordinates.tolist(),
            "episode_indices": [0 for _ in range(n_steps)],
            "rewards": rewards_arr.tolist(),
            "dones": dones_list,
            "state_keys": state_keys,
            "demo_file": str(demo_npz_path),
            "artifact_file": str(artifact_path),
            "video_path": str(video_path) if video_path else None,
            "preview_frames": preview_frames,
            "num_steps": n_steps,
            "obs_dim": int(predicted_obs.shape[1]) if predicted_obs.ndim == 2 else 1,
            "action_dim": int(inferred_actions.shape[1]) if inferred_actions.ndim == 2 else 1,
            "metadata": {
                "source": "latent_painter",
                "coordinate_space": "display",
                "inverse_source": inverse_source,
                "projection_method": effective_method,
                "obs_dim": int(predicted_obs.shape[1]) if predicted_obs.ndim == 2 else 1,
                "action_dim": int(inferred_actions.shape[1]) if inferred_actions.ndim == 2 else 1,
            },
            "warnings": [*warnings, *render_warnings],
        }

        with artifact_path.open("w", encoding="utf-8") as artifact_file:
            json.dump(convert_to_serializable(payload), artifact_file, indent=2)

        return JSONResponse(convert_to_serializable(payload))

    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Failed to paint latent trajectory")
        raise HTTPException(status_code=500, detail=f"Internal server error: {exc!s}")


@router.post("/initialize_demo_from_coordinate")
async def initialize_demo_from_coordinate(request: Request):
    """
    Initialize a new demo session starting from a state predicted from 2D coordinates.
    Similar to initialize_demo_session but loads a specific state from coordinates.
    """
    try:
        request_data = await request.json()

        # Extract parameters
        joint_projection_path = request_data.get("joint_projection_path")
        coordinates = np.array(request_data.get("coordinates"))
        env_id = request_data.get("env_id")
        exp_id = request_data.get("exp_id")
        seed = request_data.get("seed", 42)
        session_id = request_data.get("session_id")
        checkpoint = request_data.get("checkpoint")
        checkpoint_step: int | None = None
        if checkpoint is not None:
            try:
                checkpoint_step = int(checkpoint)
            except (TypeError, ValueError):
                checkpoint_step = None

        if not all([joint_projection_path, coordinates is not None, env_id, exp_id, session_id]):
            raise HTTPException(status_code=400, detail="Missing required parameters")

        # Ensure coordinates are 2D array
        if coordinates.ndim == 1:
            coordinates = coordinates.reshape(1, -1)

        # Load projection handler and predict state (same as above)
        projection_handler = ProjectionHandler(joint_projection_path=joint_projection_path)

        if not hasattr(projection_handler, "state_model_path") or projection_handler.state_model_path is None:
            raise HTTPException(status_code=400, detail="No inverse state projection model found in joint projection")

        state_handler = InverseStateProjectionHandler()
        state_handler.load_model(projection_handler.state_model_path)
        predicted_states = state_handler.predict(coordinates)

        print("PREDICTED STATES:", predicted_states)

        if not predicted_states:
            raise HTTPException(status_code=500, detail="Failed to predict states from coordinates")

        target_state = predicted_states[0]

        # Get database entries
        exp = await db_handler.get_single_entry(database, Experiment, key=exp_id)
        db_env = await db_handler.get_single_entry(database, Environment, key=env_id, key_column="registration_id")

        if exp is None or db_env is None:
            raise HTTPException(status_code=404, detail="Experiment or environment not found")

        # Create WebRTC demo session with the predicted state as initial_state
        try:
            gym_track = GymEnvironmentTrack(
                session_id=session_id,
                exp=exp,
                db_env=db_env,
                seed=int(seed),
                initial_state=target_state,
                checkpoint_step=checkpoint_step,
            )

            # Store the track in the global sessions dict
            webrtc_demo_session.gym_sessions[session_id] = gym_track

            success = True
            demo_number = 0  # WebRTC sessions don't use demo numbers the same way
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to create demo session: {e!s}")

        return JSONResponse(
            {
                "success": success,
                "session_id": session_id,
                "demo_number": demo_number,
                "action_space": db_env.action_space_info,
                "coordinates": coordinates.tolist(),
                "state_keys": list(target_state.keys()) if isinstance(target_state, dict) else None,
                "message": "WebRTC demo session created with predicted state. Use WebRTC to connect and start demo.",
            }
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal server error: {e!s}")



@router.on_event("shutdown")
async def on_shutdown():
    """Handle router shutdown - close all WebRTC connections"""
    coros = [pc.close() for pc in webrtc_demo_session.pcs]
    await asyncio.gather(*coros)
    webrtc_demo_session.pcs.clear()
