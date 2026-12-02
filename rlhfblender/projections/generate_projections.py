"""
Generate projections and inverse projections for RLHFBlender

This script loads episodes, computes projections, and also computes inverse projections
with a grid of samples. The results are cached for use in the web interface.
"""

import argparse
import asyncio
import glob
import json
import os
import sys
import traceback
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import torch
from databases import Database
from pydantic import BaseModel
from scipy import spatial
from sklearn.cluster import DBSCAN

from rlhfblender.data_handling.database_handler import get_single_entry
from rlhfblender.data_models.global_models import EpisodeID, Experiment

# Import the InverseProjectionHandler
from rlhfblender.projections.inverse_projection_handler import InverseProjectionHandler
from rlhfblender.projections.projection_handler import ProjectionHandler
from rlhfblender.utils.benchmark_paths import (
    build_projection_hash,
    legacy_projection_hash,
    list_available_episodes,
    normalize_start_id,
    resolve_artifact_path,
)
from rlhfblender.utils.observations import numeric_observations

database = Database(os.environ.get("RLHFBLENDER_DB_HOST", "sqlite:///rlhfblender.db"))

# Create directory for saving inverse projection models
INVERSE_MODELS_DIR = Path("data/saved_projections/models")
INVERSE_MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Create directory for caching inverse projection results
INVERSE_CACHE_DIR = Path("data/saved_projections")
INVERSE_CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Exact normalized observation bounds matching the 600x400 (20m x 13.33m) Gymnasium LunarLander viewport:
#   obs[0] = (pos.x - 10.0) / 10.0          -> [-1.0, +1.0]  (helipad flags at -0.20 and +0.20)
#   obs[1] = (pos.y - 3.9333) / 6.6667      -> [-0.59, +1.41] (helipad surface at -0.09, rested CoM at 0.0)
LUNAR_VIEWPORT_X_RANGE: tuple[float, float] = (-1.0, 1.0)
LUNAR_VIEWPORT_Y_RANGE: tuple[float, float] = (-0.59, 1.41)

ENV_MAP_METHOD: str = "EnvMap"

SPATIAL_ENV_MAP_SPECS: dict[str, dict[str, Any]] = {
    "lunarlander": {
        "kind": "lunarlander",
        "space_tag": "env_map_lunar_v3",
        "x_range": LUNAR_VIEWPORT_X_RANGE,
        "y_range": LUNAR_VIEWPORT_Y_RANGE,
        "display_aspect": 1.50,  # 20.0 m / 13.3333 m (600x400 viewport)
    },
    "metaworld": {
        "kind": "metaworld",
        "space_tag": "env_map_metaworld_v4",
        "x_range": (-0.74, 0.74),  # Full 1.40m MuJoCo tabletop X [-0.70, +0.70] + 4cm margin
        "y_range": (-0.06, 1.04),  # Exact MuJoCo tabletop Y (Sawyer base at y=0.0, table [0.20, 1.00], hole [0.76, 0.92])
        "display_aspect": 1.48 / 1.10,
    },
    "intersection": {
        "kind": "intersection",
        "space_tag": "env_map_intersection_v3",
        "x_range": (-46.0, 46.0),  # Intersection East-West meters (obs[1] * 80.0)
        "y_range": (-58.0, 42.0),  # Intersection South-North meters (-obs[2] * 80.0; South approach at bottom)
        "display_aspect": 0.92,
    },
    "dash": {
        "kind": "dash",
        "space_tag": "env_map_dash_v3",
        "x_range": (-41.0, 121.0),  # Top-down world lateral Z (meters; 162m wide, 1:1 isotropic with Y)
        "y_range": (-108.0, 68.0),  # Top-down world forward X (meters; 176m tall, start at bottom -> S-bend -> hairpin)
        "display_aspect": 162.0 / 176.0,
    },
}

# Exact Catmull-Rom road spline anchor points from `dash-rl-env/js/simulator/examples.js` ("Rough road")
_DASH_ROUGH_ROAD_ANCHORS: tuple[tuple[float, float], ...] = (
    (-102.46078, 26.38513),
    (-68.69821, 25.79776),
    (-55.94913, 19.50427),
    (-25.32284, 12.61830),
    (-16.60240, 10.77390),
    (-6.70800, 11.78013),
    (31.36054, 12.11554),
    (47.04057, 14.79880),
    (56.85048, 23.26776),
    (56.84979, 35.25828),
    (46.95511, 43.89463),
    (25.48979, 43.55924),
    (8.13326, 52.27990),
    (-15.34437, 64.10242),
)

_DASH_SPLINE_TABLE_CACHE: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}


def _catmull_rom_scalar(t: float, p0: float, p1: float, p2: float, p3: float) -> float:
    v0 = (p2 - p0) * 0.5
    v1 = (p3 - p1) * 0.5
    t2 = t * t
    t3 = t * t2
    return (2.0 * p1 - 2.0 * p2 + v0 + v1) * t3 + (-3.0 * p1 + 3.0 * p2 - 2.0 * v0 - v1) * t2 + v0 * t + p1


def _get_dash_road_spline_table(
    scenario_key: str = "rough_road",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build exact Catmull-Rom arc-length lookup table matching `dash-rl-env/js/autonomy/LanePath.js`."""
    cached = _DASH_SPLINE_TABLE_CACHE.get(scenario_key)
    if cached is not None:
        return cached

    anchors = _DASH_ROUGH_ROAD_ANCHORS
    n_anchors = len(anchors)
    pts_x: list[float] = []
    pts_y: list[float] = []
    tan_x: list[float] = []
    tan_y: list[float] = []
    cum_s: list[float] = []
    running_s = 0.0
    prev_xy: tuple[float, float] | None = None

    for seg_idx in range(n_anchors - 1):
        p0 = anchors[0] if seg_idx == 0 else anchors[seg_idx - 1]
        p1 = anchors[seg_idx]
        p2 = anchors[seg_idx + 1]
        p3 = anchors[seg_idx + 2] if (seg_idx + 2) < n_anchors else p2
        seg_chord = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
        points_per_seg = max(20, int(np.ceil(seg_chord * 4.0)))
        num_pts = points_per_seg + 1 if seg_idx == (n_anchors - 2) else points_per_seg
        delta = 1e-4

        for i in range(num_pts):
            t = i / float(points_per_seg)
            cx = _catmull_rom_scalar(t, p0[0], p1[0], p2[0], p3[0])
            cy = _catmull_rom_scalar(t, p0[1], p1[1], p2[1], p3[1])
            if prev_xy is not None:
                running_s += float(np.hypot(cx - prev_xy[0], cy - prev_xy[1]))
            prev_xy = (cx, cy)

            t1 = max(0.0, t - delta)
            t2 = min(1.0, t + delta)
            x1 = _catmull_rom_scalar(t1, p0[0], p1[0], p2[0], p3[0])
            y1 = _catmull_rom_scalar(t1, p0[1], p1[1], p2[1], p3[1])
            x2 = _catmull_rom_scalar(t2, p0[0], p1[0], p2[0], p3[0])
            y2 = _catmull_rom_scalar(t2, p0[1], p1[1], p2[1], p3[1])
            dx, dy = x2 - x1, y2 - y1
            norm = float(np.hypot(dx, dy)) or 1.0

            pts_x.append(cx)
            pts_y.append(cy)
            tan_x.append(dx / norm)
            tan_y.append(dy / norm)
            cum_s.append(running_s)

    table = (
        np.asarray(cum_s, dtype=np.float64),
        np.asarray(pts_x, dtype=np.float64),
        np.asarray(pts_y, dtype=np.float64),
        np.asarray(tan_x, dtype=np.float64),
        np.asarray(tan_y, dtype=np.float64),
    )
    _DASH_SPLINE_TABLE_CACHE[scenario_key] = table
    return table


def dash_frenet_to_topdown_xy(station: np.ndarray, latitude: np.ndarray, scenario_key: str = "rough_road") -> np.ndarray:
    """
    Convert Frenet `(station, latitude)` meters into isotropic 2D overhead `(map_x, map_y)` meters
    aligned with the driver-forward top-down view (`map_x = world_y`, `map_y = world_x`).
    """
    cum_s, pts_x, pts_y, tan_x, tan_y = _get_dash_road_spline_table(scenario_key)
    s_arr = np.asarray(station, dtype=np.float64)
    l_arr = np.asarray(latitude, dtype=np.float64)
    s_max = float(cum_s[-1])
    s_clamped = np.clip(s_arr, 0.0, s_max)

    cx = np.interp(s_clamped, cum_s, pts_x)
    cy = np.interp(s_clamped, cum_s, pts_y)
    tx = np.interp(s_clamped, cum_s, tan_x)
    ty = np.interp(s_clamped, cum_s, tan_y)
    tnorm = np.maximum(np.hypot(tx, ty), 1e-8)
    tx /= tnorm
    ty /= tnorm

    # Linearly extrapolate tangent rays slightly before s=0 or past s=s_max
    under = s_arr < 0.0
    if np.any(under):
        cx = np.where(under, pts_x[0] + tan_x[0] * s_arr, cx)
        cy = np.where(under, pts_y[0] + tan_y[0] * s_arr, cy)
    over = s_arr > s_max
    if np.any(over):
        ds = s_arr - s_max
        cx = np.where(over, pts_x[-1] + tan_x[-1] * ds, cx)
        cy = np.where(over, pts_y[-1] + tan_y[-1] * ds, cy)

    # Normal in LanePath.js: (-tangent.y, +tangent.x); car rear-axle offset ~1.35m behind car center
    wx = cx + (-ty) * l_arr + tx * 1.35
    wy = cy + tx * l_arr + ty * 1.35
    return np.stack([wy, wx], axis=1).astype(np.float32)


def dash_topdown_xy_to_frenet(
    map_xy: np.ndarray,
    scenario_key: str = "rough_road",
) -> tuple[np.ndarray, np.ndarray]:
    """Invert 2D overhead `(map_x = world_y, map_y = world_x)` coordinates back to `(station, latitude)` meters."""
    cum_s, pts_x, pts_y, tan_x, tan_y = _get_dash_road_spline_table(scenario_key)
    arr = np.asarray(map_xy, dtype=np.float64)
    wy = arr[:, 0]
    wx = arr[:, 1]
    spline_xy = np.stack([pts_x, pts_y], axis=1)
    query_wxy = np.stack([wx, wy], axis=1)
    tree = spatial.KDTree(spline_xy)
    _, idxs = tree.query(query_wxy, k=1)
    dx = wx - pts_x[idxs]
    dy = wy - pts_y[idxs]
    tx = tan_x[idxs]
    ty = tan_y[idxs]
    station_m = cum_s[idxs] + dx * tx + dy * ty - 1.35
    lat_m = dx * (-ty) + dy * tx
    return station_m.astype(np.float32), lat_m.astype(np.float32)


def is_env_map_method(projection_method: str | None) -> bool:
    """Return True when the requested projection method is the 2D physical environment map."""
    return str(projection_method or "").strip().lower() in ("envmap", "env_map", "position2d", "2d_map")


def get_spatial_env_spec(env_name: str | None) -> dict[str, Any] | None:
    """Return canonical 2D spatial map specification for LunarLander, MetaWorld, Intersection, or Dash-Driving."""
    slug = str(env_name or "").lower().replace("_", "").replace("-", "")
    if "lunarlander" in slug:
        return SPATIAL_ENV_MAP_SPECS["lunarlander"]
    if "metaworld" in slug:
        return SPATIAL_ENV_MAP_SPECS["metaworld"]
    if "intersection" in slug:
        return SPATIAL_ENV_MAP_SPECS["intersection"]
    if "dash" in slug:
        return SPATIAL_ENV_MAP_SPECS["dash"]
    return None


def has_spatial_env_map(env_name: str | None) -> bool:
    """Return True if the environment supports a 2D physical position map."""
    return get_spatial_env_spec(env_name) is not None


def is_spatial_env_map(env_name: str | None, projection_method: str | None = ENV_MAP_METHOD) -> bool:
    """Return True when both the environment supports a 2D map and the requested method is `EnvMap`."""
    return has_spatial_env_map(env_name) and is_env_map_method(projection_method)


def is_lunar_position_projection(env_name: str | None, projection_method: str | None = ENV_MAP_METHOD) -> bool:
    """Backward-compatible helper for LunarLander 2D map checks."""
    spec = get_spatial_env_spec(env_name)
    return bool(spec and spec["kind"] == "lunarlander" and is_env_map_method(projection_method))


def _load_vecnormalize_stats(
    env_name: str | None,
    exp_path: str | None,
    sample_obs0: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float] | None:
    """
    Load `(mean, std, eps)` from `{exp_path}/{env_name}/vecnormalize.pkl` if present.
    If `exp_path` is unset or has no `vecnormalize.pkl`, search matching baseline model folders and
    pick the stats whose step-0 unnormalization best matches the environment's canonical reset state.
    """
    import pickle

    candidates: list[Path] = []
    if exp_path:
        if env_name:
            candidates.append(Path(exp_path) / str(env_name) / "vecnormalize.pkl")
        candidates.append(Path(exp_path) / "vecnormalize.pkl")

    def _read_vn(cand: Path) -> tuple[np.ndarray, np.ndarray, float] | None:
        try:
            with cand.open("rb") as vf:
                vn = pickle.load(vf)
            rms = getattr(vn, "obs_rms", None)
            if rms is not None and hasattr(rms, "mean") and hasattr(rms, "var"):
                eps = float(getattr(vn, "epsilon", 1e-8))
                mean = np.asarray(rms.mean, dtype=np.float64).reshape(-1)
                std = np.sqrt(np.maximum(np.asarray(rms.var, dtype=np.float64).reshape(-1), 0.0) + eps)
                return mean, std, eps
        except Exception:
            pass
        return None

    for cand in candidates:
        if cand.is_file():
            loaded = _read_vn(cand)
            if loaded is not None:
                return loaded

    if env_name:
        fallback_paths = sorted(
            Path("multi-type-feedback/train_baselines/gt_agents").glob(f"**/{env_name}/vecnormalize.pkl")
        )
        parsed = [res for p in fallback_paths if (res := _read_vn(p)) is not None]
        if len(parsed) == 1:
            return parsed[0]
        if len(parsed) > 1 and sample_obs0 is not None and sample_obs0.size >= 3:
            # Pick the VecNormalize stats whose step-0 hand reconstruction matches Sawyer reset [0.0046, 0.6014, 0.1951]
            target0 = np.array([0.0046, 0.6014, 0.1951], dtype=np.float64)
            best_vn = min(
                parsed,
                key=lambda item: float(np.linalg.norm(sample_obs0[:3].astype(np.float64) * item[1][:3] + item[0][:3] - target0))
                if item[0].size >= 3
                else 1e9,
            )
            return best_vn
        if parsed:
            return parsed[0]
    return None


def project_observations_to_env_map(
    obs: np.ndarray,
    env_name: str | None,
    exp_path: str | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Deterministically extract 2D physical map coordinates `(x, y)` from raw or VecNormalized
    observations for LunarLander, MetaWorld, Intersection, and Dash-Driving.
    """
    arr = np.asarray(obs, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.shape[0] == 0:
        return np.zeros((0, 2), dtype=np.float32), {"kind": "empty"}

    spec = get_spatial_env_spec(env_name)
    if spec is None:
        cols = arr[:, :2] if arr.shape[1] >= 2 else np.pad(arr, ((0, 0), (0, 2 - arr.shape[1])))
        return np.asarray(cols, dtype=np.float32), {"kind": "raw_xy"}

    kind = spec["kind"]
    if kind == "lunarlander":
        xy = arr[:, :2].astype(np.float32, copy=True)
        return xy, {"kind": kind, "vecnorm": False}

    if kind == "metaworld":
        ee_x = arr[:, 0].astype(np.float64)
        ee_y = arr[:, 1].astype(np.float64)
        # In raw 39-D MetaWorld sweep-into-v3, goal Y (col 37) is fixed at ~0.84, whereas VecNormalize shifts constant
        # goal cols (36:39) to 0.000! (Fallback range check handles truncated observations cleanly.)
        if arr.shape[1] >= 38:
            was_norm = bool(float(np.median(np.abs(arr[:, 37]))) < 0.25)
        else:
            was_norm = bool(float(np.min(ee_y)) < 0.12 or float(np.max(ee_y)) > 1.15)
        mean_xy = np.array([0.0007, 0.7160], dtype=np.float64)
        std_xy = np.array([0.0860, 0.1326], dtype=np.float64)
        if was_norm:
            vn = _load_vecnormalize_stats(env_name, exp_path, sample_obs0=arr[0])
            if vn is not None and vn[0].size >= 2:
                mean_xy = vn[0][:2]
                std_xy = vn[1][:2]
            ee_x = ee_x * std_xy[0] + mean_xy[0]
            ee_y = ee_y * std_xy[1] + mean_xy[1]
        xy = np.stack([ee_x, ee_y], axis=1).astype(np.float32)
        return xy, {"kind": kind, "vecnorm": was_norm, "mean": mean_xy.tolist(), "std": std_xy.tolist()}

    if kind == "intersection":
        # Slot 0 stores [1.0, pos_x / 80.0, pos_y / 80.0, ...]; flip +Y (South/down) so North is +Y up on map.
        ix = (arr[:, 1] * 80.0) if arr.shape[1] > 1 else arr[:, 0]
        iy = (-arr[:, 2] * 80.0) if arr.shape[1] > 2 else np.zeros_like(ix)
        xy = np.stack([ix, iy], axis=1).astype(np.float32)
        return xy, {"kind": kind, "vecnorm": False}

    if kind == "dash":
        # Dash observation: [speed, steering, station, latitude, ...]; user demos share [2]=station, [3]=latitude.
        station = arr[:, 2].astype(np.float64) if arr.shape[1] > 2 else np.zeros(arr.shape[0], dtype=np.float64)
        lat = arr[:, 3].astype(np.float64) if arr.shape[1] > 3 else np.zeros(arr.shape[0], dtype=np.float64)
        # Raw Dash sim_time (col 9) and nearestObstacleDistance (col 6) are strictly >= 0; VecNormalize shifts t=0 to -0.467.
        was_norm = bool(
            (arr.shape[1] > 9 and float(np.min(arr[:, 9])) < -0.02)
            or (arr.shape[1] > 6 and float(np.min(arr[:, 6])) < -0.02)
            or float(np.min(station)) < -0.25
        )
        mean_sl = np.array([17.774, 0.722], dtype=np.float64)
        std_sl = np.array([12.660, 1.2613], dtype=np.float64)
        if was_norm:
            vn = _load_vecnormalize_stats(env_name, exp_path, sample_obs0=arr[0])
            if vn is not None and vn[0].size >= 4:
                mean_sl = np.array([vn[0][2], vn[0][3]], dtype=np.float64)
                std_sl = np.array([vn[1][2], vn[1][3]], dtype=np.float64)
            station = station * std_sl[0] + mean_sl[0]
            lat = lat * std_sl[1] + mean_sl[1]
        xy = dash_frenet_to_topdown_xy(station, lat, scenario_key="rough_road")
        return xy, {"kind": kind, "vecnorm": was_norm, "mean": mean_sl.tolist(), "std": std_sl.tolist()}

    return arr[:, :2].astype(np.float32, copy=True), {"kind": kind, "vecnorm": False}


class InverseProjectionOptions(BaseModel):
    """
    Options for inverse projection computation.
    """

    model_type: str = "auto"  # Options: "auto", "mlp", "cnn", "vae"
    num_epochs: int = 30
    learning_rate: float = 0.001
    batch_size: int = 64
    validation_split: float = 0.1
    grid_resolution: int = 20
    auto_grid_range: bool = True
    x_range: tuple[float, float] = (-5.0, 5.0)
    y_range: tuple[float, float] = (-5.0, 5.0)
    grid_margin: float = 1.5
    force_retrain: bool = False


# Function to process environment name
def process_env_name(env_name: str) -> str:
    """Process environment name to be compatible with filesystem."""
    return env_name.replace("/", "_").replace(":", "_")


# Function to get available episodes for a given configuration
def get_available_episodes(experiment: Experiment, checkpoint_step: int, start_id: int = 0) -> list[int]:
    """
    Find all available rollout numbers for a given `(experiment, checkpoint_step, start_id)`.
    """
    return list_available_episodes(
        env_name=experiment.env_id,
        benchmark_id=experiment.id,
        checkpoint_step=checkpoint_step,
        start_id=start_id,
    )


# Function to get episode file path
def get_episode_file_path(episode_id: EpisodeID, data_type: str = "episodes") -> str:
    """
    Generate file path for a specific episode and data type (respecting `episode_id.start_id`).
    """
    return str(
        resolve_artifact_path(
            category=data_type,
            env_name=episode_id.env_name,
            benchmark_id=episode_id.benchmark_id,
            checkpoint_step=episode_id.checkpoint_step,
            episode_num=episode_id.episode_num,
            start_id=getattr(episode_id, "start_id", 0),
        )
    )


# Function to load episode data
async def load_episode_data(episodes: list[EpisodeID]) -> dict[str, np.ndarray]:
    """
    Load episode data for a list of episode IDs.

    Args:
        episodes: List of episode identifiers

    Returns:
        Dictionary with concatenated episode data
    """
    obs_list = []
    renders_list = []
    actions_list = []
    dones_list = []
    features_list = []
    probs_list = []
    rewards_list = []
    infos_list = []
    episode_steps = []

    for i, episode_id in enumerate(episodes):
        try:
            # Load episode data
            episode_file = get_episode_file_path(episode_id, "episodes")
            print(f"Loading episode data from {episode_file}")
            episode_data = np.load(episode_file, allow_pickle=True)

            # Collect data (restoring terminal_observation on text environments when VecEnv auto-reset)
            ep_obs = episode_data["obs"]
            ep_dones = episode_data["dones"]
            ep_infos = episode_data["infos"] if "infos" in episode_data else None
            from rlhfblender.data_collection.llm_text_trajectory_env import (
                is_text_environment_id,
                restore_text_terminal_observations,
            )

            if is_text_environment_id(episode_id.env_name):
                ep_obs = restore_text_terminal_observations(ep_obs, ep_dones, ep_infos)

            obs_list.append(ep_obs)
            actions_list.append(episode_data["actions"])
            dones_list.append(ep_dones)

            # Add probs if they exist, otherwise use placeholder
            if "probs" in episode_data:
                probs_list.append(episode_data["probs"])
            else:
                # Create placeholder probs based on action space size
                if len(episode_data["actions"].shape) > 1:
                    action_size = episode_data["actions"].shape[1]
                else:
                    action_size = 1
                placeholder_probs = np.zeros((len(episode_data["obs"]), action_size))
                probs_list.append(placeholder_probs)

            rewards_list.append(episode_data["rewards"])
            infos_list.append(episode_data["infos"])

            # Track step indices for temporal information
            steps = np.arange(len(episode_data["obs"]))
            episode_steps.extend(steps.tolist())

            # Try to load features if they exist, otherwise use empty placeholders
            if "features" in episode_data:
                features_list.append(episode_data["features"])
            else:
                # Create empty features with appropriate shape based on obs
                feature_shape = (len(episode_data["obs"]), 128)  # Default feature dimension
                features_list.append(np.zeros(feature_shape))

            # Try to load renders if they exist, otherwise use empty placeholders
            if "renders" in episode_data:
                renders_list.append(episode_data["renders"])
            else:
                # For now, just use empty renders since they're optional
                renders_list.append(np.array([]))

        except Exception as e:
            print(f"Error loading episode {i}: {e}")
            traceback.print_exc()
            continue

    # Concatenate all data (or return empty arrays if no data was loaded)
    result = {
        "obs": np.concatenate(obs_list) if obs_list else np.array([]),
        "actions": np.concatenate(actions_list) if actions_list else np.array([]),
        "dones": np.concatenate(dones_list) if dones_list else np.array([]),
        "features": np.concatenate(features_list) if features_list else np.array([]),
        "probs": np.concatenate(probs_list) if probs_list else np.array([]),
        "rewards": np.concatenate(rewards_list) if rewards_list else np.array([]),
        "infos": np.concatenate(infos_list) if infos_list else np.array([]),
        "episode_steps": np.array(episode_steps) if episode_steps else np.array([]),
        "renders": np.concatenate(renders_list) if renders_list and len(renders_list[0]) > 0 else np.array([]),
    }

    return result


# Function to reproject observations
async def reproject_observations(obs: np.ndarray, env_name: str) -> np.ndarray:
    """
    Reproject observations using a feature extractor.

    Args:
        obs: Observations to reproject
        env_name: Environment name for caching

    Returns:
        Reprojected features
    """
    try:
        # Check if cached reprojected features exist
        reproject_file_name = f"{process_env_name(env_name)}_reproject"

        if os.path.exists(os.path.join("data", "saved_embeddings", reproject_file_name) + ".npy"):
            print(f"Loading cached reprojected features from {reproject_file_name}")
            return np.load(os.path.join("data", "saved_embeddings", reproject_file_name) + ".npy")

        print("Reprojecting observations with feature extractor")

        # Placeholder for actual feature extraction
        # In a real implementation, you would:
        # 1. Import your feature extractor (e.g., ResnetFeatureExtractor)
        # 2. Process observations in batches
        # 3. Return the extracted features

        # For now, simulate the feature extraction with random features
        features = np.random.random((obs.shape[0], 128))

        # Save the features for future use
        os.makedirs(os.path.join("data", "saved_embeddings"), exist_ok=True)
        np.save(os.path.join("data", "saved_embeddings", reproject_file_name), features)

        return features

    except Exception as e:
        print(f"Error in reprojection: {e}")
        traceback.print_exc()
        # Return random features as fallback
        return np.random.random((obs.shape[0], 128))


# Function to preprocess input data for projection
def preprocess_input_data(
    episode_data: dict[str, np.ndarray],
    sequence_length: int,
    step_range: list[int] | None,
    append_time: bool,
    reproject: bool,
    env_name: str,
    transition_embedding: bool = True,
    feature_embedding: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """
    Preprocess the input data for projection.

    Args:
        episode_data: Dictionary containing episode data
        sequence_length: Sequence length for projection
        step_range: Range of steps to include
        append_time: Whether to append temporal information
        reproject: Whether to use reprojected features
        env_name: Environment name (for reprojection caching)

    Returns:
        Tuple containing (embedding_input, feature_input, transition_input, episode_indices)
    """
    obs = numeric_observations(episode_data["obs"])
    features = episode_data["features"]
    probs = episode_data["probs"]
    dones = episode_data["dones"]
    renders = episode_data["renders"]

    # Apply step range if specified
    if step_range:
        start, end = step_range
        obs = obs[start:end]
        features = features[start:end]
        probs = probs[start:end]
        if len(dones) > 0:
            dones = dones[start:end]
        if len(renders) > 0:
            renders = renders[start:end]

    # Image dimensionality does not identify Atari frame stacks. Preserve the
    # recorded states for MiniGrid and other image environments; the projection
    # handler flattens each observation without changing the timestep axis.
    embedding_input = obs

    # Handle reprojection if requested
    if reproject:
        # This would be an async call in real code, but for simplicity we'll make it sync here
        # In real code: embedding_input = await reproject_observations(renders if len(renders) > 0 else obs, env_name)
        loop = asyncio.get_event_loop()
        source = renders if len(renders) > 0 else obs
        embedding_input = loop.run_until_complete(reproject_observations(source, env_name))

    # Prepare episode indices for temporal information
    episode_indices = None
    if append_time:
        episode_indices = episode_data["episode_steps"]
        if len(episode_indices) > 0:
            max_episode_index = np.max(episode_indices)
            if max_episode_index > 0:  # Avoid division by zero
                # Scale the episode indices to match the range of embedding input
                if len(embedding_input.shape) > 1 and embedding_input.shape[0] > 0:
                    max_input_val = np.max(embedding_input[0]) if np.max(embedding_input[0]) > 0 else 1
                    episode_indices = episode_indices * max_input_val / max_episode_index

    # Prepare transition input for transition embedding, if props are 0 everywhere, return None
    if transition_embedding and probs is not None and np.sum(probs) >= 1.0:
        transition_input = probs
    else:
        transition_input = None

    return embedding_input, features, transition_input, episode_indices


# Function to compute projections and clusters
def compute_projections_and_clusters(
    embedding_input: np.ndarray,
    feature_input: np.ndarray,
    transition_input: np.ndarray,
    episode_indices: np.ndarray | None,
    sequence_length: int,
    step_range: list[int] | None,
    projection_method: str,
    use_one_d_projection: bool,
    actions: np.ndarray,
    projection_props: dict[str, Any],
    suffix: str,
    joint_projection_path: str | None = None,
) -> dict[str, Any]:
    """
    Compute projections and cluster the projected data.

    Args:
        embedding_input: Input data for main projection
        feature_input: Input features for feature projection
        transition_input: Input transitions for transition projection
        episode_indices: Temporal indices (if append_time is True)
        sequence_length: Sequence length for projection
        step_range: Range of steps to include
        projection_method: Projection method to use
        use_one_d_projection: Whether to use 1D projection
        actions: Action data for projection
        projection_props: Additional projection properties
        suffix: Suffix for caching

    Returns:
        Dictionary with projection results
    """
    # Initialize projection handler
    if joint_projection_path:
        print(f"Using joint projection from: {joint_projection_path}")
        handler = ProjectionHandler(
            projection_method=projection_method, projection_props=projection_props, joint_projection_path=joint_projection_path
        )
    else:
        handler = ProjectionHandler(projection_method=projection_method, projection_props=projection_props)

    # Set dimensionality based on option
    if use_one_d_projection:
        handler.embedding_method.n_components = 1
    else:
        handler.embedding_method.n_components = 2

    if joint_projection_path:
        print("Using pre-fitted joint projection model")

    # Compute main projection
    print(f"Computing main projection with method {projection_method}")
    main_projection = handler.fit(
        embedding_input,
        sequence_length=sequence_length,
        step_range=step_range,
        episode_indices=episode_indices,
        actions=actions,
        suffix=suffix,
    )

    print("Computing feature projection")
    feature_input = None  # we don't use it right now
    if feature_input is not None and feature_input.shape[0] > 0:
        aux_feature_handler = ProjectionHandler(
            projection_method=projection_method, projection_props=projection_props
        )
        aux_feature_handler.embedding_method.n_components = 1 if use_one_d_projection else 2
        feature_projection = aux_feature_handler.fit(
            feature_input,
            sequence_length=sequence_length,
            step_range=step_range,
            episode_indices=episode_indices,
            actions=None,
            suffix=f"{suffix}_features",
        )
    else:
        feature_projection = np.zeros((0, 2))

    # Compute transition projection using a standalone handler (never the observation-space joint model)
    print("Computing transition projection")
    if transition_input is not None and transition_input.shape[0] > 0:
        aux_transition_handler = ProjectionHandler(
            projection_method=projection_method, projection_props=projection_props
        )
        aux_transition_handler.embedding_method.n_components = 1 if use_one_d_projection else 2
        transition_projection = aux_transition_handler.fit(
            transition_input,
            sequence_length=sequence_length,
            step_range=step_range,
            episode_indices=None,
            actions=None,
            suffix=f"{suffix}_transition",
        )
    else:
        transition_projection = np.zeros((0, 2))

    # Normalize main projection
    """if main_projection.shape[0] > 0:
        min_val = main_projection.min()
        max_val = main_projection.max()
        if max_val > min_val:
            main_projection = (main_projection - min_val) / (max_val - min_val)

    # Normalize feature projection
    if feature_projection.shape[0] > 0:
        min_val = feature_projection.min()
        max_val = feature_projection.max()
        if max_val > min_val:
            feature_projection = (feature_projection - min_val) / (max_val - min_val)

    # Normalize transition projection
    if transition_projection.shape[0] > 0:
        min_val = transition_projection.min()
        max_val = transition_projection.max()
        if max_val > min_val:
            transition_projection = (transition_projection - min_val) / (max_val - min_val)
    """

    return {
        "projection_array": main_projection,
        "feature_projection": feature_projection,
        "transition_projection": transition_projection,
    }


# Function to cluster and compute point merging
def compute_clusters_and_merging(projection_array: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute clusters and merged points for the projection.

    Args:
        projection_array: Projected data

    Returns:
        Tuple of (labels, centroids, merged_points, connections)
    """
    # Use DBSCAN for clustering
    dbscan = DBSCAN(eps=0.02, min_samples=8)
    dbscan.fit(projection_array)
    labels = dbscan.labels_

    # Compute centroids for each cluster
    unique_labels = np.unique(labels)
    centroids = np.array([np.mean(projection_array[np.where(labels == label)], axis=0) for label in unique_labels])

    # Find connected components for point merging
    components = list(
        nx.connected_components(
            nx.from_edgelist(
                (i, j)
                for i, js in enumerate(spatial.KDTree(projection_array).query_ball_point(projection_array, 0.015))
                for j in js
            )
        )
    )

    # Create clusters mapping
    clusters = {j: i for i, js in enumerate(components) for j in js}

    # Compute merged points with stats
    merged_points = []
    for c in components:
        c_list = list(c)
        if len(c_list) > 0:
            point_data = projection_array[c_list]
            # Compute mean and add shape info
            mean_point = np.mean(point_data, axis=0)
            shape_info = np.array([point_data.shape[0]])  # Number of points in the component
            merged_point = np.concatenate([mean_point, shape_info])
            merged_points.append(merged_point)

    # Convert to numpy array with safe fallback
    if len(merged_points) > 0:
        merged_points = np.array(merged_points)
    else:
        # Create empty array with proper shape if no points
        merged_points = np.zeros((0, projection_array.shape[1] + 1))

    # Compute connections between merged points
    if len(clusters) > 1:
        # Create adjacency matrix
        adj_matrix = np.zeros((len(merged_points), len(merged_points)))
        for i in range(len(clusters) - 1):
            if i in clusters and i + 1 in clusters:
                adj_matrix[clusters[i], clusters[i + 1]] += 1.0

        # Extract non-zero connections
        connections = np.transpose(np.nonzero(adj_matrix))
        connection_values = np.array([adj_matrix[i, j] for i, j in connections])

        # Add connection strengths as third column
        if len(connections) > 0:
            connections = np.concatenate((connections, connection_values[:, None]), axis=1)

        # Compute flow statistics for merged points
        change_in_connections = np.zeros((len(merged_points), 3))
        for i in range(len(merged_points)):
            incoming_connections = np.sum(adj_matrix[:, i])
            outgoing_connections = np.sum(adj_matrix[i, :])
            change_in_connections[i, 0] = incoming_connections
            change_in_connections[i, 1] = outgoing_connections
            change_in_connections[i, 2] = incoming_connections - outgoing_connections

        # Clean extreme values
        change_in_connections[change_in_connections > 5] = 1
        change_in_connections[change_in_connections < -5] = -1

        # Append flow statistics to merged points
        merged_points = np.concatenate((merged_points, change_in_connections), axis=1)
    else:
        # If there are no connections, return empty arrays
        connections = np.zeros((0, 3))

    return labels, centroids, merged_points, connections


# Function to compute projection
async def compute_projection(
    episode_data: dict[str, np.ndarray],
    projection_method: str = "UMAP",
    sequence_length: int = 1,
    step_range: str = "[]",
    reproject: bool = False,
    use_one_d_projection: bool = False,
    append_time: bool = False,
    projection_props: dict[str, Any] = {},
    projection_hash: str | None = None,
    env_name: str = "",
    transition_embedding: bool = True,
    feature_embedding: bool = True,
    joint_projection_path: str | None = None,
    exp_path: str | None = None,
) -> dict[str, Any]:
    """
    Compute projection for the provided episode data.

    Args:
        episode_data: Dictionary containing loaded episode data
        projection_method: Name of projection method to use
        sequence_length: Sequence length for projection
        step_range: Range of steps to include
        reproject: Whether to reproject observations
        use_one_d_projection: Whether to use 1D projection
        append_time: Whether to append time information
        projection_props: Additional projection properties
        projection_hash: Hash for caching projections
        env_name: Environment name for caching

    Returns:
        Dictionary with projection results
    """
    try:
        def _read_npz_scalar(data: Any, key: str, default: Any):
            if key not in data:
                return default
            value = data[key]
            try:
                if isinstance(value, np.ndarray):
                    if value.shape == ():
                        return value.item()
                    if value.size == 1:
                        return value.reshape(-1)[0].item()
                return value
            except Exception:
                return default

        # Convert step_range from string to list if provided
        step_range_list = None
        if step_range != "[]":
            step_range_list = [int(sr) for sr in step_range.strip("[]").split(",")]

        env_spec = get_spatial_env_spec(env_name)
        use_env_map = bool(env_spec and is_env_map_method(projection_method) and not use_one_d_projection)
        effective_method = "PCA" if (is_env_map_method(projection_method) and not use_env_map) else projection_method
        effective_props = (
            {"_projection_space": env_spec["space_tag"]}
            if use_env_map and env_spec is not None
            else (projection_props or {})
        )
        effective_joint_path = None if use_env_map else joint_projection_path

        # Check if cached projection exists
        if projection_hash is not None:
            projection_save_path = os.path.join("data", "saved_projections", f"{projection_hash}.npz")
            if os.path.exists(projection_save_path):
                print(f"Loading cached projection from {projection_save_path}")
                cached_projection = np.load(projection_save_path, allow_pickle=True)
                requested_props_json = json.dumps(effective_props, sort_keys=True)
                requested_joint_path = str(effective_joint_path or "")

                has_cache_meta = all(
                    key in cached_projection
                    for key in (
                        "meta_sequence_length",
                        "meta_step_range",
                        "meta_reproject",
                        "meta_use_one_d_projection",
                        "meta_append_time",
                        "meta_projection_props",
                        "meta_joint_projection_path",
                    )
                )

                if not has_cache_meta and not use_env_map:
                    print(
                        "Warning: Using legacy cached projection without request metadata. "
                        f"hash={projection_hash}"
                    )
                    return {
                        "projection": cached_projection["projection_array"].tolist(),
                        "labels": cached_projection["labels"].tolist(),
                        "centroids": cached_projection["centroids"].tolist(),
                        "merged_points": cached_projection["merged_points"].tolist(),
                        "connections": cached_projection["connections"].tolist(),
                        "feature_projection": cached_projection["feature_projection"].tolist(),
                        "transition_projection": cached_projection["transition_projection"].tolist(),
                        "actions": cached_projection["actions"].tolist(),
                        "dones": cached_projection["dones"].tolist(),
                        "episode_indices": cached_projection["episode_indices"].tolist(),
                    }

                cached_sequence_length = int(_read_npz_scalar(cached_projection, "meta_sequence_length", 1))
                cached_step_range = str(_read_npz_scalar(cached_projection, "meta_step_range", "[]"))
                cached_reproject = bool(_read_npz_scalar(cached_projection, "meta_reproject", False))
                cached_use_one_d = bool(_read_npz_scalar(cached_projection, "meta_use_one_d_projection", False))
                cached_append_time = bool(_read_npz_scalar(cached_projection, "meta_append_time", False))
                cached_props_json = str(_read_npz_scalar(cached_projection, "meta_projection_props", "{}"))
                cached_joint_path = str(_read_npz_scalar(cached_projection, "meta_joint_projection_path", ""))
                cached_space_tag = str(_read_npz_scalar(cached_projection, "meta_space_tag", ""))
                requested_space_tag = str((get_spatial_env_spec(env_name) or {}).get("space_tag", "")) if use_env_map else ""

                cache_matches_request = (
                    cached_sequence_length == int(sequence_length)
                    and cached_step_range == str(step_range)
                    and cached_reproject == bool(reproject)
                    and cached_use_one_d == bool(use_one_d_projection)
                    and cached_append_time == bool(append_time)
                    and cached_props_json == requested_props_json
                    and cached_joint_path == requested_joint_path
                    and cached_space_tag == requested_space_tag
                )

                if cache_matches_request:
                    return {
                        "projection": cached_projection["projection_array"].tolist(),
                        "labels": cached_projection["labels"].tolist(),
                        "centroids": cached_projection["centroids"].tolist(),
                        "merged_points": cached_projection["merged_points"].tolist(),
                        "connections": cached_projection["connections"].tolist(),
                        "feature_projection": cached_projection["feature_projection"].tolist(),
                        "transition_projection": cached_projection["transition_projection"].tolist(),
                        "actions": cached_projection["actions"].tolist(),
                        "dones": cached_projection["dones"].tolist(),
                        "episode_indices": cached_projection["episode_indices"].tolist(),
                    }

                print(
                    "Warning: Cached projection settings do not match current request. "
                    f"Recomputing projection for hash={projection_hash}. "
                    f"(cached sequence_length={cached_sequence_length}, requested sequence_length={sequence_length})"
                )

        # Preprocess input data
        embedding_input, feature_input, transition_input, episode_indices = preprocess_input_data(
            episode_data,
            sequence_length,
            step_range_list,
            append_time,
            reproject,
            env_name,
            transition_embedding=transition_embedding,
            feature_embedding=feature_embedding,
        )

        # Compute projections (direct 2D environment map when EnvMap is active, dimensionality reduction otherwise)
        if use_env_map:
            raw_obs_2d = numeric_observations(episode_data["obs"])
            if step_range_list is not None and len(step_range_list) == 2:
                raw_obs_2d = raw_obs_2d[step_range_list[0] : step_range_list[1]]
            projection_array, _ = project_observations_to_env_map(raw_obs_2d, env_name, exp_path=exp_path)
            feature_projection = np.zeros((0, 2), dtype=np.float32)
            transition_projection = np.zeros((0, 2), dtype=np.float32)
        else:
            projection_results = await asyncio.to_thread(
                compute_projections_and_clusters,
                embedding_input,
                feature_input,
                transition_input,
                episode_indices,
                sequence_length,
                step_range_list,
                effective_method,
                use_one_d_projection,
                episode_data["actions"],
                effective_props,
                projection_hash if projection_hash else "",
                joint_projection_path=effective_joint_path,
            )

            # Extract projection arrays
            projection_array = projection_results["projection_array"]
            feature_projection = projection_results["feature_projection"]
            transition_projection = projection_results["transition_projection"]

        # Compute clusters and merged points
        labels, centroids, merged_points, connections = await asyncio.to_thread(
            compute_clusters_and_merging, projection_array
        )

        episode_indices = []
        current_episode = 0
        for i, done in enumerate(episode_data["dones"]):
            episode_indices.append(current_episode)
            if done:
                current_episode += 1

        # Save projection if hash is provided
        if projection_hash is not None:
            os.makedirs(os.path.join("data", "saved_projections"), exist_ok=True)
            projection_save_path = os.path.join("data", "saved_projections", f"{projection_hash}.npz")
            print(f"Saving projection to {projection_save_path}")

            np.savez(
                projection_save_path,
                projection_array=projection_array,
                labels=labels,
                centroids=centroids,
                merged_points=merged_points,
                connections=connections,
                feature_projection=feature_projection,
                transition_projection=transition_projection,
                actions=episode_data["actions"],
                dones=episode_data["dones"],
                episode_indices=episode_indices,
                meta_sequence_length=np.array(int(sequence_length), dtype=np.int32),
                meta_step_range=np.array(str(step_range)),
                meta_reproject=np.array(bool(reproject)),
                meta_use_one_d_projection=np.array(bool(use_one_d_projection)),
                meta_append_time=np.array(bool(append_time)),
                meta_projection_props=np.array(json.dumps(effective_props, sort_keys=True)),
                meta_joint_projection_path=np.array(str(effective_joint_path or "")),
                meta_space_tag=np.array(
                    str((get_spatial_env_spec(env_name) or {}).get("space_tag", "")) if use_env_map else ""
                ),
            )

        # Return results
        return {
            "projection": projection_array.tolist(),
            "labels": labels.tolist(),
            "centroids": centroids.tolist(),
            "merged_points": merged_points.tolist(),
            "connections": connections.tolist(),
            "feature_projection": feature_projection.tolist(),
            "transition_projection": transition_projection.tolist(),
            "actions": episode_data["actions"].tolist(),
            "dones": episode_data["dones"].tolist(),
            "episode_indices": episode_indices,
        }

    except Exception as e:
        print(f"Error computing projection: {e}")
        traceback.print_exc()
        return {
            "projection": [],
            "labels": [],
            "centroids": [],
            "merged_points": [],
            "connections": [],
            "feature_projection": [],
            "transition_projection": [],
            "actions": [],
            "dones": [],
            "episode_indices": [],
        }


def _build_spatial_env_grid(
    original_data: np.ndarray,
    coords_2d: np.ndarray,
    resolution: int,
    env_name: str,
    exp_path: str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[float, float], tuple[float, float]]:
    """Build exact 2D physical map grid reconstructions over the canonical environment viewport in < 2 ms."""
    spec = get_spatial_env_spec(env_name)
    if spec is None:
        spec = SPATIAL_ENV_MAP_SPECS["lunarlander"]

    kind = spec["kind"]
    base_x = tuple(float(v) for v in spec["x_range"])
    base_y = tuple(float(v) for v in spec["y_range"])
    if coords_2d.ndim == 2 and coords_2d.shape[0] > 0:
        x_range = (min(base_x[0], float(np.min(coords_2d[:, 0]))), max(base_x[1], float(np.max(coords_2d[:, 0]))))
        y_range = (min(base_y[0], float(np.min(coords_2d[:, 1]))), max(base_y[1], float(np.max(coords_2d[:, 1]))))
    else:
        x_range, y_range = base_x, base_y

    xs = np.linspace(x_range[0], x_range[1], resolution, dtype=np.float32)
    ys = np.linspace(y_range[0], y_range[1], resolution, dtype=np.float32)
    grid_x, grid_y = np.meshgrid(xs, ys)
    grid_coords = np.stack([grid_x.flatten(), grid_y.flatten()], axis=1).astype(np.float32)

    obs_dim = int(original_data.shape[1]) if original_data.ndim > 1 else 8
    grid_recon = np.zeros((grid_coords.shape[0], obs_dim), dtype=np.float32)

    # Smoothly interpolate all observation dimensions from nearby rollout observations first,
    # then overwrite the exact 2D spatial position slots for each environment.
    if original_data.ndim == 2 and original_data.shape[0] > 0:
        k = min(8, original_data.shape[0])
        # Normalize distance query by axis spans so anisotropic domains (e.g. Dash station vs lat) interpolate isotropically
        span_x = max(x_range[1] - x_range[0], 1e-3)
        span_y = max(y_range[1] - y_range[0], 1e-3)
        scale_vec = np.array([[1.0 / span_x, 1.0 / span_y]], dtype=np.float32)
        tree = spatial.KDTree(np.asarray(coords_2d[:, :2], dtype=np.float32) * scale_vec)
        dists, idxs = tree.query(grid_coords * scale_vec, k=k)
        if k == 1:
            dists = dists[:, None]
            idxs = idxs[:, None]
        weights = 1.0 / (np.asarray(dists, dtype=np.float32) ** 2 + 1e-3)
        weights /= np.sum(weights, axis=1, keepdims=True)
        grid_recon[:, :] = np.sum(original_data[idxs, :] * weights[:, :, None], axis=1).astype(np.float32)

    _, tmeta = project_observations_to_env_map(original_data, env_name, exp_path=exp_path)

    if kind == "lunarlander":
        grid_recon[:, 0] = grid_coords[:, 0]
        if obs_dim > 1:
            grid_recon[:, 1] = grid_coords[:, 1]
        if obs_dim >= 8:
            on_pad = (np.abs(grid_coords[:, 0]) <= 0.22) & (grid_coords[:, 1] <= 0.05) & (grid_coords[:, 1] >= -0.14)
            in_air = grid_coords[:, 1] > 0.08
            grid_recon[in_air, 6] = 0.0
            grid_recon[in_air, 7] = 0.0
            grid_recon[on_pad, 2:6] *= 0.25
            grid_recon[on_pad, 6] = 1.0
            grid_recon[on_pad, 7] = 1.0
    elif kind == "metaworld":
        gx_val = grid_coords[:, 0]
        gy_val = grid_coords[:, 1]
        if tmeta.get("vecnorm") and "mean" in tmeta and "std" in tmeta:
            m = tmeta["mean"]
            s = tmeta["std"]
            gx_val = (gx_val - float(m[0])) / max(float(s[0]), 1e-6)
            gy_val = (gy_val - float(m[1])) / max(float(s[1]), 1e-6)
        grid_recon[:, 0] = gx_val
        if obs_dim > 1:
            grid_recon[:, 1] = gy_val
    elif kind == "intersection":
        grid_recon[:, 0] = 1.0
        if obs_dim > 1:
            grid_recon[:, 1] = grid_coords[:, 0] / 80.0
        if obs_dim > 2:
            grid_recon[:, 2] = -grid_coords[:, 1] / 80.0
    elif kind == "dash":
        station_raw, lat_raw = dash_topdown_xy_to_frenet(grid_coords, scenario_key="rough_road")
        station_m = station_raw.copy()
        lat_m = lat_raw.copy()
        if tmeta.get("vecnorm") and "mean" in tmeta and "std" in tmeta:
            m = tmeta["mean"]
            s = tmeta["std"]
            station_m = (station_m - float(m[0])) / max(float(s[0]), 1e-6)
            lat_m = (lat_m - float(m[1])) / max(float(s[1]), 1e-6)
        if obs_dim > 2:
            grid_recon[:, 2] = station_m
        if obs_dim > 3:
            grid_recon[:, 3] = lat_m
        if obs_dim > 7:
            grid_recon[:, 7] = (np.abs(lat_raw) > 3.75).astype(np.float32)

    return grid_recon, grid_coords, grid_x, grid_y, x_range, y_range


# Function to compute inverse projection
def compute_inverse_projection(
    original_data: np.ndarray,
    coords_2d: np.ndarray,
    inverse_options: InverseProjectionOptions,
    cache_key: str,
    global_model_path: str | None = None,
    env_name: str = "",
    projection_method: str = "PCA",
    exp_path: str | None = None,
) -> dict[str, Any]:
    """
    Compute inverse projection and grid of samples.
    """
    try:
        cache_file = INVERSE_CACHE_DIR / f"{cache_key}.json"
        model_file = INVERSE_MODELS_DIR / f"{cache_key}.pth"
        env_spec = get_spatial_env_spec(env_name)
        use_env_map = bool(env_spec and is_env_map_method(projection_method))

        if use_env_map and env_spec is not None:
            space_tag = env_spec["space_tag"]
            if not inverse_options.force_retrain and cache_file.exists():
                try:
                    cached = json.loads(cache_file.read_text(encoding="utf-8"))
                    if cached.get("inverse_model_info", {}).get("projection_space") == space_tag:
                        return cached
                except Exception:
                    pass
            grid_recon, coords, grid_x, grid_y, x_range, y_range = _build_spatial_env_grid(
                np.asarray(original_data, dtype=np.float32),
                np.asarray(coords_2d, dtype=np.float32),
                int(inverse_options.grid_resolution),
                env_name=env_name,
                exp_path=exp_path,
            )
            results = {
                "inverse_model_info": {
                    "model_type": space_tag,
                    "projection_space": space_tag,
                    "data_shape": list(original_data.shape),
                },
                "grid_samples": {
                    "reconstructions": grid_recon.tolist(),
                    "coords": coords.tolist(),
                    "grid_x": grid_x.tolist(),
                    "grid_y": grid_y.tolist(),
                    "x_range": list(x_range),
                    "y_range": list(y_range),
                    "resolution": int(inverse_options.grid_resolution),
                },
                "model_path": "",
            }
            try:
                cache_file.parent.mkdir(parents=True, exist_ok=True)
                cache_file.write_text(json.dumps(results), encoding="utf-8")
            except Exception as cache_err:
                print(f"Warning: could not write spatial env map inverse cache {cache_file}: {cache_err}")
            return results

        # Check if we can use cached results
        if not inverse_options.force_retrain and cache_file.exists() and model_file.exists():
            print(f"Loading cached inverse projection from {cache_file}")
            with open(cache_file) as f:
                return json.load(f)

        print("Computing inverse projection")

        obs_dim = original_data.shape[1] if len(original_data.shape) > 1 else original_data.shape[0]

        # ── Step 1: try the pre-trained global inverse-state model ────────────
        global_model_result = None
        if global_model_path and os.path.exists(global_model_path):
            try:
                from rlhfblender.projections.inverse_state_projection_handler import InverseStateProjectionHandler

                print(f"Attempting global inverse-state model: {global_model_path}")
                state_handler = InverseStateProjectionHandler()
                state_handler.load_model(global_model_path)

                # Determine grid ranges for the global model path
                if inverse_options.auto_grid_range:
                    x_min, x_max = coords_2d[:, 0].min(), coords_2d[:, 0].max()
                    y_min, y_max = coords_2d[:, 1].min(), coords_2d[:, 1].max()
                    x_margin = (x_max - x_min) * (inverse_options.grid_margin - 1) / 2
                    y_margin = (y_max - y_min) * (inverse_options.grid_margin - 1) / 2
                    gm_x_range = (x_min - x_margin, x_max + x_margin)
                    gm_y_range = (y_min - y_margin, y_max + y_margin)
                else:
                    gm_x_range = inverse_options.x_range
                    gm_y_range = inverse_options.y_range

                x = np.linspace(gm_x_range[0], gm_x_range[1], inverse_options.grid_resolution)
                y = np.linspace(gm_y_range[0], gm_y_range[1], inverse_options.grid_resolution)
                gm_grid_x, gm_grid_y = np.meshgrid(x, y)
                gm_grid_coords = np.stack([gm_grid_x.flatten(), gm_grid_y.flatten()], axis=1)

                state_preds = state_handler.predict(gm_grid_coords)
                # Flatten each state dict to a 1-D vector
                flat_states = []
                for sp in state_preds:
                    flat = []
                    for key in sorted(sp.keys()):
                        flat.extend(np.array(sp[key]).flatten().astype(np.float64))
                    flat_states.append(flat)
                gm_grid_recon = np.array(flat_states)

                state_dim = gm_grid_recon.shape[1]
                if state_dim == obs_dim:
                    print(f"Global model dim ({state_dim}) matches obs dim — using global model for reconstructions.")
                    global_model_result = {
                        "grid_recon": gm_grid_recon,
                        "grid_coords": gm_grid_coords,
                        "grid_x": gm_grid_x,
                        "grid_y": gm_grid_y,
                        "x_range": gm_x_range,
                        "y_range": gm_y_range,
                        "model_type": "global_state_model",
                    }
                else:
                    print(
                        f"Global model dim ({state_dim}) != obs dim ({obs_dim}) — "
                        "falling back to local inverse projection training."
                    )
            except Exception as gm_err:
                print(f"Global model failed ({gm_err}) — falling back to local inverse projection training.")
                traceback.print_exc()

        # ── Step 2: local MLP training (primary when no global model, fallback otherwise) ─
        if global_model_result is None:
            # Set up the inverse projection handler
            handler = InverseProjectionHandler(
                model_type=inverse_options.model_type,
                learning_rate=inverse_options.learning_rate,
                batch_size=inverse_options.batch_size,
                num_epochs=inverse_options.num_epochs,
                save_model=True,
                save_dir=str(INVERSE_MODELS_DIR),
                device=None,  # Auto-detect
            )

            # Determine suitable model type based on data shape
            if len(original_data.shape) > 2:  # Image-like data
                model_type = "cnn" if inverse_options.model_type == "auto" else inverse_options.model_type
            else:  # Vector data
                model_type = "mlp" if inverse_options.model_type == "auto" else inverse_options.model_type
                handler.model_type = model_type

            # Train the inverse projection model
            print(f"Training inverse projection model with {inverse_options.num_epochs} epochs")
            history = handler.fit(
                data=original_data, coords=coords_2d, validation_split=inverse_options.validation_split, verbose=True
            )

        # ── Step 3: assemble final grid samples ──────────────────────────────
        if global_model_result is not None:
            # Use pre-computed results from the global model
            grid_recon = global_model_result["grid_recon"]
            coords = global_model_result["grid_coords"]
            grid_x = global_model_result["grid_x"]
            grid_y = global_model_result["grid_y"]
            x_range = global_model_result["x_range"]
            y_range = global_model_result["y_range"]
            inverse_model_info = {
                "model_type": global_model_result["model_type"],
                "source": global_model_path,
                "data_shape": list(original_data.shape),
            }
            saved_model_path = global_model_path
        else:
            # Determine grid ranges for the locally trained model
            if inverse_options.auto_grid_range:
                x_min, x_max = coords_2d[:, 0].min(), coords_2d[:, 0].max()
                y_min, y_max = coords_2d[:, 1].min(), coords_2d[:, 1].max()
                x_margin = (x_max - x_min) * (inverse_options.grid_margin - 1) / 2
                y_margin = (y_max - y_min) * (inverse_options.grid_margin - 1) / 2
                x_range = (x_min - x_margin, x_max + x_margin)
                y_range = (y_min - y_margin, y_max + y_margin)
            else:
                x_range = inverse_options.x_range
                y_range = inverse_options.y_range

            # Generate grid samples
            print(f"Generating grid samples with resolution {inverse_options.grid_resolution}")
            grid_recon, coords, (grid_x, grid_y) = handler.create_latent_space_grid(
                x_range=x_range, y_range=y_range, resolution=inverse_options.grid_resolution, return_coords=True
            )

            inverse_model_info = {
                "model_type": model_type,
                "training_history": {
                    "train_loss": [float(loss) for loss in history["train_loss"]],
                    "val_loss": [float(loss) for loss in history.get("val_loss", [])],
                },
                "data_shape": list(original_data.shape),
                "num_epochs": inverse_options.num_epochs,
                "learning_rate": inverse_options.learning_rate,
                "batch_size": inverse_options.batch_size,
            }

            # Save local model
            torch.save(
                {
                    "model_state_dict": handler.model.state_dict(),
                    "model_type": model_type,
                    "data_shape": original_data.shape,
                    "hidden_dims": handler.hidden_dims,
                },
                model_file,
            )
            saved_model_path = str(model_file)

        # Convert grid data to JSON-serializable format
        grid_samples = {
            "reconstructions": grid_recon.tolist(),
            "coords": coords.tolist(),
            "grid_x": grid_x.tolist(),
            "grid_y": grid_y.tolist(),
            "x_range": list(x_range),
            "y_range": list(y_range),
            "resolution": inverse_options.grid_resolution,
        }

        results = {"inverse_model_info": inverse_model_info, "grid_samples": grid_samples, "model_path": saved_model_path}
        try:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps(results), encoding="utf-8")
        except Exception as cache_err:
            print(f"Warning: could not write inverse cache {cache_file}: {cache_err}")

        print(
            f"Inverse projection completed. Grid: {inverse_options.grid_resolution}x{inverse_options.grid_resolution}, "
            f"recon shape: {grid_recon.shape}"
        )
        return results

    except Exception as e:
        print(f"Error computing inverse projection: {e}")
        traceback.print_exc()
        return {"inverse_model_info": {}, "grid_samples": {}, "model_path": ""}


# Main function
async def generate_projections(
    experiment_id: str,
    checkpoint_step: int,
    projection_method: str = "UMAP",
    sequence_length: int = 1,
    step_range: str = "[]",
    reproject: bool = False,
    use_one_d_projection: bool = False,
    append_time: bool = False,
    projection_props: dict[str, Any] = {},
    transition_embedding: bool = True,
    feature_embedding: bool = True,
    compute_inverse: bool = False,
    inverse_options: InverseProjectionOptions = InverseProjectionOptions(),
    joint_projection_path: str | None = None,
    start_id: int = 0,
    inverse_training_obs: np.ndarray | None = None,
    inverse_training_coords: np.ndarray | None = None,
    shared_inverse_cache_key: str | None = None,
) -> dict[str, Any]:
    """
    Generate projections for episodes matching `(experiment_id, checkpoint_step, start_id)`.
    """
    sid = normalize_start_id(start_id)

    db_experiment: Experiment = await get_single_entry(
        database,
        Experiment,
        experiment_id,
        key_column="exp_name",
    )
    env_name = process_env_name(db_experiment.env_id)

    # Find available episodes
    episode_nums = get_available_episodes(experiment=db_experiment, checkpoint_step=checkpoint_step, start_id=sid)

    if not episode_nums:
        print(
            f"No episodes found for {env_name} (benchmark_id={db_experiment.id}, "
            f"checkpoint_step={checkpoint_step}, start_id={sid})"
        )
        return {
            "projection": [],
            "labels": [],
            "centroids": [],
            "merged_points": [],
            "connections": [],
            "feature_projection": [],
            "transition_projection": [],
            "inverse_results": None,
        }

    print(f"Found {len(episode_nums)} episodes (start_{sid}): {episode_nums}")

    # Create episode IDs
    episodes = [
        EpisodeID(
            env_name=env_name,
            benchmark_type="random" if db_experiment.framework == "random" else "trained",
            benchmark_id=db_experiment.id,
            checkpoint_step=checkpoint_step,
            start_id=sid,
            episode_num=episode_num,
        )
        for episode_num in episode_nums
    ]

    # Load episode data
    episode_data = await load_episode_data(episodes)
    raw_episode_obs = episode_data["obs"]
    proj_norm_cfg = (db_experiment.environment_config or {}).get("projection_normalization")
    if proj_norm_cfg is None:
        from rlhfblender.data_collection.llm_text_trajectory_env import (
            DEFAULT_TEXT_PROJECTION_NORMALIZATION,
            is_text_environment_id,
        )

        if is_text_environment_id(db_experiment.env_id):
            proj_norm_cfg = DEFAULT_TEXT_PROJECTION_NORMALIZATION
    if (
        isinstance(proj_norm_cfg, dict)
        and proj_norm_cfg.get("enabled", True)
        and len(raw_episode_obs) > 0
        and not is_spatial_env_map(db_experiment.env_id, projection_method)
    ):
        from rlhfblender.utils.obs_normalization import StructuredObsNormalizer

        episode_data = {
            **episode_data,
            "obs": StructuredObsNormalizer(proj_norm_cfg).transform_batch(numeric_observations(raw_episode_obs)),
        }

    # Create projection hash for caching (with legacy start_0 read fallback)
    projection_hash = build_projection_hash(env_name, db_experiment.id, checkpoint_step, projection_method, sid)
    if sid == 0 and not (INVERSE_CACHE_DIR / f"{projection_hash}.npz").exists():
        legacy_hash = legacy_projection_hash(env_name, db_experiment.id, checkpoint_step, projection_method)
        if (INVERSE_CACHE_DIR / f"{legacy_hash}.npz").exists() and not compute_inverse:
            projection_hash = legacy_hash

    exp_path_str = getattr(db_experiment, "path", None) or getattr(db_experiment, "exp_path", None)

    # Compute projection
    projection_results = await compute_projection(
        episode_data=episode_data,
        projection_method=projection_method,
        sequence_length=sequence_length,
        step_range=step_range,
        reproject=reproject,
        use_one_d_projection=use_one_d_projection,
        append_time=append_time,
        projection_props=projection_props,
        projection_hash=projection_hash,
        env_name=db_experiment.env_id,
        transition_embedding=transition_embedding,
        feature_embedding=feature_embedding,
        joint_projection_path=joint_projection_path,
        exp_path=exp_path_str,
    )

    # Compute inverse projection if requested
    inverse_results = None
    if compute_inverse and len(projection_results["projection"]) > 0:
        print("Computing inverse projection...")

        coords_2d = (
            np.asarray(inverse_training_coords, dtype=np.float64)
            if inverse_training_coords is not None and len(inverse_training_coords) > 0
            else np.array(projection_results["projection"])
        )
        original_data = (
            np.asarray(inverse_training_obs)
            if inverse_training_obs is not None and len(inverse_training_obs) > 0
            else raw_episode_obs
        )

        if len(coords_2d) != len(original_data):
            n = min(len(coords_2d), len(original_data))
            print(
                f"Warning: projection size ({len(coords_2d)}) != obs size ({len(original_data)}). "
                f"Truncating both to {n} aligned pairs for inverse projection training."
            )
            coords_2d = coords_2d[:n]
            original_data = original_data[:n]

        global_model_path = None
        joint_obs_state_dir = Path("data/saved_projections/joint_obs_state")
        if joint_obs_state_dir.exists():
            candidates = sorted(joint_obs_state_dir.glob(f"{env_name}_{db_experiment.id}_*_state_model.pkl"))
            if not candidates and sid == 0:
                candidates = sorted(joint_obs_state_dir.glob(f"{env_name}_*_state_model.pkl"))
            if candidates:
                global_model_path = str(candidates[-1])
                print(f"Found global inverse-state model: {global_model_path}")

        inv_opts = inverse_options.model_copy(deep=True)
        if joint_projection_path and inv_opts.auto_grid_range:
            try:
                print(f"Loading global bounds from joint projection: {joint_projection_path}")
                with open(joint_projection_path) as f:
                    joint_metadata = json.load(f)

                if "global_x_range" in joint_metadata and "global_y_range" in joint_metadata:
                    inv_opts.x_range = tuple(joint_metadata["global_x_range"])
                    inv_opts.y_range = tuple(joint_metadata["global_y_range"])
                    inv_opts.auto_grid_range = False
                    print(
                        f"Using global bounds from joint projection: x_range={inv_opts.x_range}, y_range={inv_opts.y_range}"
                    )
                else:
                    print("Warning: Global bounds not found in joint projection metadata, using auto-computed bounds")
            except Exception as e:
                print(f"Warning: Failed to load global bounds from joint projection: {e}")

        inverse_results = compute_inverse_projection(
            original_data=original_data,
            coords_2d=coords_2d,
            inverse_options=inv_opts,
            cache_key=shared_inverse_cache_key or (projection_hash + "_inverse"),
            global_model_path=global_model_path,
            env_name=db_experiment.env_id,
            projection_method=projection_method,
            exp_path=exp_path_str,
        )

    projection_results["inverse_results"] = inverse_results
    projection_results["projection_hash"] = projection_hash
    projection_results["start_id"] = sid

    return projection_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate projections and inverse projections for RLHFBlender")

    # Episode identification parameters
    parser.add_argument("--experiment-name", type=str, required=True, help="Benchmark/Experiment ID")
    parser.add_argument("--checkpoint", type=int, default=-1, help="Checkpoint step")

    # Projection parameters
    parser.add_argument("--projection-method", type=str, default="UMAP", help="Projection method to use")
    parser.add_argument("--sequence-length", type=int, default=1, help="Sequence length for projection")
    parser.add_argument("--step-range", type=str, default="[]", help="Range of steps to include, e.g. '[0,100]'")
    parser.add_argument("--reproject", action="store_true", help="Whether to reproject observations")
    parser.add_argument("--one-d-projection", action="store_true", help="Use 1D projection instead of 2D")
    parser.add_argument("--append-time", action="store_true", help="Append time information")
    parser.add_argument("--save-to", type=str, default=None, help="Custom path to save the projection")
    parser.add_argument("--n-neighbors", type=int, default=15, help="Number of neighbors for UMAP/t-SNE (if applicable)")
    parser.add_argument("--min-dist", type=float, default=0.1, help="Minimum distance for UMAP (if applicable)")
    parser.add_argument("--metric", type=str, default="euclidean", help="Distance metric for projection methods")
    parser.add_argument("--no-clustering", action="store_true", help="Skip clustering and point merging steps")
    parser.add_argument("--no-transition", action="store_true", help="Skip transition embedding computation")
    parser.add_argument("--no-feature", action="store_true", help="Skip feature embedding computation")

    # Joint projection parameter
    parser.add_argument(
        "--joint-projection-path",
        type=str,
        default=None,
        help="Path to joint projection metadata file (.json) or handler file (.pkl)",
    )

    # Inverse projection parameters
    parser.add_argument("--compute-inverse", action="store_true", help="Compute inverse projection")
    parser.add_argument(
        "--inverse-model-type", type=str, default="auto", help="Inverse model type ('auto', 'mlp', 'cnn', 'vae')"
    )
    parser.add_argument("--inverse-epochs", type=int, default=30, help="Number of epochs for inverse model training")
    parser.add_argument("--inverse-lr", type=float, default=0.001, help="Learning rate for inverse model")
    parser.add_argument("--inverse-batch-size", type=int, default=64, help="Batch size for inverse model training")
    parser.add_argument("--grid-resolution", type=int, default=20, help="Resolution of the grid for inverse projection")
    parser.add_argument("--auto-grid-range", action="store_true", help="Automatically determine grid range")
    parser.add_argument(
        "--grid-margin", type=float, default=1.5, help="Margin to add around the data when auto-computing grid range"
    )
    parser.add_argument("--x-range", type=str, default="-5,5", help="Range for x-axis in grid, format: 'min,max'")
    parser.add_argument("--y-range", type=str, default="-5,5", help="Range for y-axis in grid, format: 'min,max'")
    parser.add_argument("--force-retrain", action="store_true", help="Force retraining of inverse model even if cached")

    args = parser.parse_args()

    # Build projection properties from relevant arguments
    params = {
        "UMAP": {"n_neighbors": args.n_neighbors, "min_dist": args.min_dist, "n_components": 2, "metric": args.metric},
        "PCA": {"n_components": 2},
        "t-SNE": {"perplexity": 30, "early_exaggeration": 12, "learning_rate": 200, "n_components": 2},
        "ParametricAngleUMAP": {
            "n_neighbors": args.n_neighbors,
            "min_dist": args.min_dist,
            "n_components": 2,
            "metric": args.metric,
            "action_angle_weight": 0.5,
        },
    }

    # Parse x and y range for grid
    x_range = tuple(float(x) for x in args.x_range.split(","))
    y_range = tuple(float(y) for y in args.y_range.split(","))

    # Create inverse projection options
    inverse_options = InverseProjectionOptions(
        model_type=args.inverse_model_type,
        num_epochs=args.inverse_epochs,
        learning_rate=args.inverse_lr,
        batch_size=args.inverse_batch_size,
        grid_resolution=args.grid_resolution,
        auto_grid_range=args.auto_grid_range,
        x_range=x_range,
        y_range=y_range,
        grid_margin=args.grid_margin,
        force_retrain=args.force_retrain,
    )

    # Run the projection generation
    try:
        print(f"Generating projections for experiment_name={args.experiment_name}, checkpoint_step={args.checkpoint}")
        print(f"Using method: {args.projection_method}, sequence length: {args.sequence_length}")
        print(f"Additional options: reproject={args.reproject}, 1D={args.one_d_projection}, append_time={args.append_time}")

        if args.compute_inverse:
            print(f"Computing inverse projection with model type: {args.inverse_model_type}")
            print(f"Inverse training parameters: epochs={args.inverse_epochs}, batch_size={args.inverse_batch_size}")
            print(f"Grid parameters: resolution={args.grid_resolution}, auto_range={args.auto_grid_range}")

        # Run the main projection generation function
        projection_results = asyncio.run(
            generate_projections(
                experiment_id=args.experiment_name,
                checkpoint_step=args.checkpoint,
                projection_method=args.projection_method,
                sequence_length=args.sequence_length,
                step_range=args.step_range,
                reproject=args.reproject,
                use_one_d_projection=args.one_d_projection,
                append_time=args.append_time,
                projection_props=params[args.projection_method],
                transition_embedding=not args.no_transition,
                feature_embedding=not args.no_feature,
                compute_inverse=args.compute_inverse,
                inverse_options=inverse_options,
                joint_projection_path=args.joint_projection_path,
            )
        )
        save_path = projection_results.get(
            "projection_hash", f"{args.experiment_name}_{args.checkpoint}_{args.projection_method}"
        )

        # Check if we got valid results
        if projection_results["projection"] and len(projection_results["projection"]) > 0:
            print(f"Projection generated with {len(projection_results['projection'])} points")

            # Check inverse results
            if args.compute_inverse and projection_results["inverse_results"]:
                print("Inverse projection successfully computed")
                inverse_model_info = projection_results["inverse_results"]["inverse_model_info"]
                grid_samples = projection_results["inverse_results"]["grid_samples"]
                model_path = projection_results["inverse_results"]["model_path"]

                print(f"Inverse model type: {inverse_model_info.get('model_type', 'unknown')}")
                print(
                    f"Final training loss: {inverse_model_info.get('training_history', {}).get('train_loss', [])[-1] if inverse_model_info.get('training_history', {}).get('train_loss', []) else 'N/A'}"
                )
                print(f"Grid samples: {grid_samples.get('resolution', 0)}x{grid_samples.get('resolution', 0)} grid")
                print(f"Model saved at: {model_path}")

        json_path = os.path.join("data", "saved_projections", f"{save_path}.json")
        os.makedirs(os.path.dirname(json_path), exist_ok=True)

        # Convert numpy arrays to lists for JSON serialization
        json_results = {}
        for key, value in projection_results.items():
            if key == "inverse_results":
                # Already in JSON-serializable format
                json_results[key] = value
            elif hasattr(value, "tolist"):  # Convert numpy arrays to lists
                json_results[key] = value.tolist()
            else:
                json_results[key] = value

        with open(json_path, "w") as f:
            json.dump(json_results, f)
        print(f"Results saved as JSON to {json_path}")

        print("Projection generation completed successfully.")
    except Exception as e:
        print(f"Error generating projections: {e}")
        traceback.print_exc()
        sys.exit(1)
