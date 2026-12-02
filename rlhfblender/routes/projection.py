import hashlib
import json
import logging
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from databases import Database
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from rlhfblender.data_handling.database_handler import get_single_entry

# Import projection computation functions
from rlhfblender.data_models.global_models import Environment, Experiment, _sanitize_for_pydantic
from rlhfblender.projections.generate_projections import (
    ENV_MAP_METHOD,
    LUNAR_VIEWPORT_X_RANGE,
    LUNAR_VIEWPORT_Y_RANGE,
    EpisodeID,
    compute_projection,
    get_available_episodes,
    get_spatial_env_spec,
    has_spatial_env_map,
    is_lunar_position_projection,
    is_spatial_env_map,
    load_episode_data,
    process_env_name,
    project_observations_to_env_map,
)
from rlhfblender.projections.joint_projection_metadata import select_joint_projection_metadata

# Import projection handlers
from rlhfblender.projections.inverse_projection_handler import InverseProjectionHandler
from rlhfblender.projections.inverse_state_projection_handler import InverseStateProjectionHandler
from rlhfblender.projections.state_query_engine import (
    evaluate_query_ast,
    extract_checkpoint_query_context,
    parse_natural_query,
)
from rlhfblender.utils.benchmark_paths import (
    build_projection_hash,
    legacy_projection_hash,
    load_start_states_metadata,
    normalize_start_id,
    resolve_projection_cache_path,
)

# Initialize database
database = Database(os.environ.get("RLHFBLENDER_DB_HOST", "sqlite:///rlhfblender.db"))

# Create router
router = APIRouter(prefix="/projection")

# Initialize logger
logger = logging.getLogger(__name__)

# Create directory for saving inverse projection models
INVERSE_MODELS_DIR = Path("data/saved_projections/models")
INVERSE_MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Create directory for caching results
CACHE_DIR = Path("data/saved_projections")
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _build_projection_hash(
    env_name: str,
    experiment_id: int,
    checkpoint_step: int,
    projection_method: str,
    start_id: int = 0,
) -> str:
    return build_projection_hash(env_name, experiment_id, checkpoint_step, projection_method, start_id)


async def _load_action_space_info(env_id: str) -> dict[str, Any] | None:
    """Fetch registered Environment.action_space_info for action glyph rendering."""
    try:
        db_env = await get_single_entry(database, Environment, env_id, key_column="registration_id")
        if db_env is not None and isinstance(db_env.action_space_info, dict):
            return _sanitize_for_pydantic(db_env.action_space_info)
    except Exception as exc:
        logger.debug("Could not load action_space_info for %s: %s", env_id, exc)
    return None


def _load_projection_trajectories(
    env_name: str,
    experiment_id: int,
    checkpoint_step: int,
    projection_method: str,
    start_id: int = 0,
) -> dict[str, Any] | None:
    """Load cached projection trajectories for a `(checkpoint, start_id)` if available."""

    projection_path = resolve_projection_cache_path(
        CACHE_DIR,
        env_name,
        experiment_id,
        checkpoint_step,
        projection_method,
        start_id,
        suffix=".npz",
    )

    if not projection_path.exists():
        logger.warning("Projection cache not found for %s", projection_path)
        return None

    try:
        with np.load(projection_path, allow_pickle=True) as data:
            if "projection_array" not in data or "episode_indices" not in data:
                logger.warning("Projection cache missing required arrays: %s", projection_path)
                return None

            projection_array = data["projection_array"]
            episode_indices = data["episode_indices"]

    except Exception as exc:  # pragma: no cover - defensive
        logger.error("Failed to load projection cache %s: %s", projection_path, exc)
        return None

    if projection_array.shape[0] != episode_indices.shape[0]:
        logger.warning(
            "Projection cache shape mismatch for %s: points=%s, indices=%s",
            projection_path,
            projection_array.shape,
            episode_indices.shape,
        )
        return None

    trajectories: dict[int, list[list[float]]] = defaultdict(list)
    total_points = 0

    for point, idx in zip(projection_array, episode_indices):
        if point is None:
            continue
        try:
            x, y = float(point[0]), float(point[1])
        except (TypeError, ValueError):  # pragma: no cover - safeguard against malformed points
            continue
        episode_id = int(idx)
        trajectories[episode_id].append([x, y])
        total_points += 1

    ordered = [
        {"episode": episode, "points": pts} for episode, pts in sorted(trajectories.items(), key=lambda item: item[0]) if pts
    ]

    return {
        "episodes": ordered,
        "episode_count": len(ordered),
        "point_count": total_points,
        "start_id": normalize_start_id(start_id),
    }


@router.post("/generate_projection", response_model=dict[str, Any], tags=["PROJECTION"])
async def generate_projection(
    benchmark_id: int,
    checkpoint_step: int,
    projection_method: str = "UMAP",
    sequence_length: int = 1,
    step_range: str = "[]",
    reproject: bool = False,
    use_one_d_projection: bool = False,
    append_time: bool = False,
    start_id: int = 0,
    projection_props: dict[str, Any] = {},
):
    """
    Compute projection for all rollouts matching `(benchmark_id, checkpoint_step, start_id)`.
    """
    sid = normalize_start_id(start_id)
    db_experiment = await get_single_entry(database, Experiment, benchmark_id)
    env_name = process_env_name(db_experiment.env_id)
    action_space_info = await _load_action_space_info(db_experiment.env_id)
    available_start_states = load_start_states_metadata(
        db_experiment.env_id,
        db_experiment.id,
        checkpoint_step=checkpoint_step,
    )

    projection_hash = build_projection_hash(env_name, db_experiment.id, checkpoint_step, projection_method, sid)
    if sid == 0 and not (CACHE_DIR / f"{projection_hash}.npz").exists():
        legacy_hash = legacy_projection_hash(env_name, db_experiment.id, checkpoint_step, projection_method)
        if (CACHE_DIR / f"{legacy_hash}.npz").exists():
            projection_hash = legacy_hash

    episode_nums = get_available_episodes(experiment=db_experiment, checkpoint_step=checkpoint_step, start_id=sid)

    if not episode_nums:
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
            "start_id": sid,
            "available_start_states": available_start_states,
            "action_space_info": action_space_info,
        }

    episodes = [
        EpisodeID(
            env_name=env_name,
            benchmark_type="random" if db_experiment.framework == "random" else "trained",
            benchmark_id=benchmark_id,
            checkpoint_step=checkpoint_step,
            start_id=sid,
            episode_num=episode_num,
        )
        for episode_num in episode_nums
    ]

    episode_data = await load_episode_data(episodes)
    from rlhfblender.data_collection.llm_text_trajectory_env import (
        DEFAULT_TEXT_PROJECTION_NORMALIZATION,
        build_compact_text_graph_metadata,
        is_text_environment_id,
    )

    is_text_env = is_text_environment_id(db_experiment.env_id)
    proj_norm_cfg = (db_experiment.environment_config or {}).get("projection_normalization")
    if proj_norm_cfg is None and is_text_env:
        proj_norm_cfg = DEFAULT_TEXT_PROJECTION_NORMALIZATION
    use_env_map = is_spatial_env_map(db_experiment.env_id, projection_method) and not use_one_d_projection
    if (
        isinstance(proj_norm_cfg, dict)
        and proj_norm_cfg.get("enabled", True)
        and len(episode_data["obs"]) > 0
        and not use_env_map
    ):
        from rlhfblender.utils.obs_normalization import StructuredObsNormalizer
        from rlhfblender.utils.observations import numeric_observations

        episode_data = {
            **episode_data,
            "obs": StructuredObsNormalizer(proj_norm_cfg).transform_batch(numeric_observations(episode_data["obs"])),
        }

    joint_metadata_path = None
    if not use_env_map:
        joint_metadata_path = select_joint_projection_metadata(
            db_experiment.env_id,
            projection_method,
            experiment_id=db_experiment.id,
            checkpoint_step=checkpoint_step,
            start_id=sid,
            prefer_obs_state=True,
        )
        if joint_metadata_path is not None:
            logger.info("Using joint projection metadata: %s", joint_metadata_path)
        else:
            logger.warning(
                "No joint projection metadata found for env=%s exp=%s checkpoint=%s start=%s method=%s. "
                "Projection may not align with existing global frame.",
                db_experiment.env_id,
                db_experiment.id,
                checkpoint_step,
                sid,
                projection_method,
            )

    forward_projection = await compute_projection(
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
        joint_projection_path=str(joint_metadata_path) if joint_metadata_path else None,
        exp_path=getattr(db_experiment, "path", None) or getattr(db_experiment, "exp_path", None),
    )
    forward_projection["start_id"] = sid
    forward_projection["available_start_states"] = available_start_states
    forward_projection["action_space_info"] = action_space_info

    if is_text_env:
        from rlhfblender.routes.data import _load_or_build_text_trajectory

        text_trajectories_meta: dict[str, Any] = {}
        for episode_num in episode_nums:
            try:
                raw_payload = _load_or_build_text_trajectory(
                    env_name=db_experiment.env_id,
                    benchmark_id=benchmark_id,
                    checkpoint_step=checkpoint_step,
                    episode_num=episode_num,
                    start_id=sid,
                )
                compact = build_compact_text_graph_metadata(raw_payload)
                if compact is not None:
                    text_trajectories_meta[str(episode_num)] = compact
            except Exception as exc:
                logger.debug("Could not load compact text trajectory for ep %s: %s", episode_num, exc)
        forward_projection["text_trajectories"] = text_trajectories_meta

    return forward_projection


@router.get("/get_projection_methods", response_model=list[str], tags=["PROJECTION"])
async def get_projection_methods():
    """
    Return a list of all available projection methods.
    """
    return [ENV_MAP_METHOD, "PCA", "UMAP", "t-SNE"]


@router.get("/get_projection_method_params", response_model=dict[str, Any], tags=["PROJECTION"])
async def get_projection_method_params(projection_method: str = "UMAP"):
    """
    Return the parameters for the given projection method.
    """
    params = {
        ENV_MAP_METHOD: {},
        "UMAP": {"n_neighbors": 15, "min_dist": 0.1, "n_components": 2, "metric": "euclidean"},
        "PCA": {"n_components": 2},
        "t-SNE": {"perplexity": 30, "early_exaggeration": 12, "learning_rate": 200, "n_components": 2},
    }

    return params.get(projection_method, {})


async def _load_env_map_start_points(
    db_experiment: Experiment,
    checkpoint_step: int,
    target_sid: int,
) -> dict[str, Any] | None:
    """Load 2D physical map coordinates, step rewards, uncertainties, and rollout arrays for one `start_id`."""
    from rlhfblender.utils.benchmark_paths import resolve_artifact_path
    from rlhfblender.utils.observations import numeric_observations

    env_name = process_env_name(db_experiment.env_id)
    ep_nums = get_available_episodes(experiment=db_experiment, checkpoint_step=checkpoint_step, start_id=target_sid)
    if not ep_nums:
        return None

    ep_refs = [
        EpisodeID(
            env_name=env_name,
            benchmark_type="random" if db_experiment.framework == "random" else "trained",
            benchmark_id=db_experiment.id,
            checkpoint_step=checkpoint_step,
            start_id=target_sid,
            episode_num=ep_num,
        )
        for ep_num in ep_nums
    ]
    ep_loaded = await load_episode_data(ep_refs)
    if len(ep_loaded["obs"]) == 0:
        return None

    raw_obs = numeric_observations(ep_loaded["obs"])
    orig_coords, _ = project_observations_to_env_map(
        raw_obs,
        db_experiment.env_id,
        exp_path=getattr(db_experiment, "path", None) or getattr(db_experiment, "exp_path", None),
    )
    n_pts = int(orig_coords.shape[0])
    if n_pts == 0:
        return None

    orig_preds: np.ndarray | None = None
    orig_uncs: np.ndarray | None = None
    for donor_method in ("PCA", "UMAP", "t-SNE"):
        donor_file = resolve_projection_cache_path(
            CACHE_DIR,
            env_name,
            db_experiment.id,
            checkpoint_step,
            donor_method,
            target_sid,
            suffix="_inverse_predictions.json",
        )
        if donor_file.exists():
            try:
                donor = json.loads(donor_file.read_text(encoding="utf-8"))
                dp = donor.get("original_predictions")
                du = donor.get("original_uncertainties")
                if isinstance(dp, list) and isinstance(du, list) and len(dp) == n_pts and len(du) == n_pts:
                    orig_preds = np.asarray(dp, dtype=np.float32)
                    orig_uncs = np.asarray(du, dtype=np.float32)
                    break
            except Exception:
                continue

    if orig_preds is None or orig_uncs is None:
        rew_chunks: list[np.ndarray] = []
        unc_chunks: list[np.ndarray] = []
        for ep_num in ep_nums:
            r_path = resolve_artifact_path("rewards", db_experiment.env_id, db_experiment.id, checkpoint_step, ep_num, start_id=target_sid)
            u_path = resolve_artifact_path("uncertainty", db_experiment.env_id, db_experiment.id, checkpoint_step, ep_num, start_id=target_sid)
            if r_path.is_file():
                try:
                    rew_chunks.append(np.asarray(np.load(r_path), dtype=np.float32).reshape(-1))
                except Exception:
                    pass
            if u_path.is_file():
                try:
                    unc_chunks.append(np.asarray(np.load(u_path), dtype=np.float32).reshape(-1))
                except Exception:
                    pass
        if rew_chunks and sum(len(c) for c in rew_chunks) == n_pts:
            orig_preds = np.concatenate(rew_chunks).astype(np.float32)
        else:
            orig_preds = np.asarray(ep_loaded["rewards"], dtype=np.float32).reshape(-1)[:n_pts]
        if unc_chunks and sum(len(c) for c in unc_chunks) == n_pts:
            orig_uncs = np.concatenate(unc_chunks).astype(np.float32)
        else:
            orig_uncs = np.full(n_pts, 0.15, dtype=np.float32)

    return {
        "coords": orig_coords,
        "preds": orig_preds,
        "uncs": orig_uncs,
        "ep_loaded": ep_loaded,
    }


async def _synthesize_env_map_grid_predictions(
    db_experiment: Experiment,
    checkpoint_step: int,
    sid: int,
    prediction_file: Path,
    resolution: int = 28,
) -> dict[str, Any] | None:
    """
    Synthesize `<hash>_EnvMap_inverse_predictions.json` by pooling observations, rewards, and
    uncertainties across ALL starting positions of `(db_experiment.id, checkpoint_step)` so that
    `Start 1..K` at the same checkpoint share a single globally consistent reward/uncertainty map.
    """
    from scipy import spatial as sp_spatial

    from rlhfblender.utils.benchmark_paths import list_available_start_ids

    spec = get_spatial_env_spec(db_experiment.env_id)
    if spec is None:
        return None

    target_bundle = await _load_env_map_start_points(db_experiment, checkpoint_step, sid)
    if target_bundle is None:
        return None

    all_sids = list_available_start_ids(db_experiment.env_id, db_experiment.id, checkpoint_step)
    if sid not in all_sids:
        all_sids = sorted(set(all_sids) | {sid})

    pooled_coord_list = [target_bundle["coords"]]
    pooled_pred_list = [target_bundle["preds"]]
    pooled_unc_list = [target_bundle["uncs"]]
    for other_sid in all_sids:
        if other_sid == sid:
            continue
        other_bundle = await _load_env_map_start_points(db_experiment, checkpoint_step, other_sid)
        if other_bundle is not None:
            pooled_coord_list.append(other_bundle["coords"])
            pooled_pred_list.append(other_bundle["preds"])
            pooled_unc_list.append(other_bundle["uncs"])

    orig_coords = target_bundle["coords"]
    orig_preds = target_bundle["preds"]
    orig_uncs = target_bundle["uncs"]
    ep_loaded = target_bundle["ep_loaded"]

    pooled_coords = np.vstack(pooled_coord_list).astype(np.float32)
    pooled_preds = np.concatenate(pooled_pred_list).astype(np.float32)
    pooled_uncs = np.concatenate(pooled_unc_list).astype(np.float32)
    n_pooled = int(pooled_coords.shape[0])

    base_x = tuple(float(v) for v in spec["x_range"])
    base_y = tuple(float(v) for v in spec["y_range"])
    x_range = (min(base_x[0], float(np.min(pooled_coords[:, 0]))), max(base_x[1], float(np.max(pooled_coords[:, 0]))))
    y_range = (min(base_y[0], float(np.min(pooled_coords[:, 1]))), max(base_y[1], float(np.max(pooled_coords[:, 1]))))

    xs = np.linspace(x_range[0], x_range[1], resolution, dtype=np.float32)
    ys = np.linspace(y_range[0], y_range[1], resolution, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    grid_coords = np.stack([gx.flatten(), gy.flatten()], axis=1).astype(np.float32)

    span_x = max(x_range[1] - x_range[0], 1e-3)
    span_y = max(y_range[1] - y_range[0], 1e-3)
    scale_vec = np.array([[1.0 / span_x, 1.0 / span_y]], dtype=np.float32)
    tree = sp_spatial.KDTree(pooled_coords * scale_vec)
    k = min(12, n_pooled)
    dists, idxs = tree.query(grid_coords * scale_vec, k=k)
    if k == 1:
        dists = dists[:, None]
        idxs = idxs[:, None]
    dists_f = np.asarray(dists, dtype=np.float32)
    weights = 1.0 / (dists_f**2 + 2.5e-3)
    weights /= np.sum(weights, axis=1, keepdims=True)

    grid_preds = np.sum(pooled_preds[idxs] * weights, axis=1).astype(np.float32)
    local_unc = np.sum(pooled_uncs[idxs] * weights, axis=1).astype(np.float32)
    # Increase epistemic uncertainty smoothly in unexplored map regions far from ANY observed start-state rollout
    min_norm_dist = dists_f[:, 0]
    u_low = float(np.percentile(pooled_uncs, 10)) if pooled_uncs.size else 0.05
    u_high = max(float(np.percentile(pooled_uncs, 95)) if pooled_uncs.size else 0.35, u_low + 0.12)
    far_blend = np.clip((min_norm_dist - 0.04) / 0.22, 0.0, 1.0)
    grid_uncs = (1.0 - far_blend) * local_unc + far_blend * np.maximum(local_unc, u_high)

    ep_indices: list[int] = []
    cur_ep = 0
    for d_flag in ep_loaded["dones"]:
        ep_indices.append(cur_ep)
        if d_flag:
            cur_ep += 1

    payload: dict[str, Any] = {
        "grid_coordinates": grid_coords.tolist(),
        "grid_x": gx.tolist(),
        "grid_y": gy.tolist(),
        "grid_predictions": grid_preds.tolist(),
        "grid_uncertainties": grid_uncs.tolist(),
        "original_coordinates": orig_coords.tolist(),
        "original_predictions": orig_preds.tolist(),
        "original_uncertainties": orig_uncs.tolist(),
        "pooled_coordinates": pooled_coords.tolist(),
        "pooled_predictions": pooled_preds.tolist(),
        "pooled_uncertainties": pooled_uncs.tolist(),
        "pooled_start_count": len(all_sids),
        "original_actions": ep_loaded["actions"].tolist(),
        "episode_indices": ep_indices,
        "dones": ep_loaded["dones"].tolist(),
        "projection_space": spec["space_tag"],
    }
    try:
        prediction_file.parent.mkdir(parents=True, exist_ok=True)
        prediction_file.write_text(json.dumps(payload), encoding="utf-8")
    except Exception as write_exc:
        logger.debug("Could not cache synthesized EnvMap prediction file %s: %s", prediction_file, write_exc)
    return payload


@router.post("/load_grid_projection_data", response_model=dict[str, Any], tags=["PROJECTION"])
async def load_grid_projection_data(
    benchmark_id: int,
    checkpoint_step: int,
    projection_method: str = "UMAP",
    start_id: int = 0,
    allow_missing: bool = False,
):
    """
    Load pre-computed reward and uncertainty predictions for grid projections at `(benchmark_id, checkpoint_step, start_id)`.
    """
    sid = normalize_start_id(start_id)
    try:
        db_experiment = await get_single_entry(database, Experiment, benchmark_id)
        env_name = process_env_name(db_experiment.env_id)

        prediction_file = resolve_projection_cache_path(
            CACHE_DIR,
            env_name,
            db_experiment.id,
            checkpoint_step,
            projection_method,
            sid,
            suffix="_inverse_predictions.json",
        )

        prediction_data: dict[str, Any] | None = None
        is_env_map = is_spatial_env_map(db_experiment.env_id, projection_method)
        expected_space_tag = (get_spatial_env_spec(db_experiment.env_id) or {}).get("space_tag") if is_env_map else None
        if prediction_file.exists():
            with open(prediction_file) as f:
                prediction_data = json.load(f)
            if is_env_map:
                from rlhfblender.utils.benchmark_paths import list_available_start_ids

                expected_starts = max(1, len(list_available_start_ids(db_experiment.env_id, db_experiment.id, checkpoint_step)))
                if (
                    prediction_data.get("projection_space") != expected_space_tag
                    or int(prediction_data.get("pooled_start_count", 0)) < expected_starts
                ):
                    prediction_data = None
        if prediction_data is None and is_env_map:
            prediction_data = await _synthesize_env_map_grid_predictions(
                db_experiment=db_experiment,
                checkpoint_step=checkpoint_step,
                sid=sid,
                prediction_file=prediction_file,
            )

        if prediction_data is not None:
            try:
                projection_cache_file = resolve_projection_cache_path(
                    CACHE_DIR,
                    env_name,
                    db_experiment.id,
                    checkpoint_step,
                    projection_method,
                    sid,
                    suffix=".npz",
                )
                if projection_cache_file.exists():
                    with np.load(projection_cache_file, allow_pickle=True) as cached_projection:
                        if "episode_indices" in cached_projection:
                            prediction_data["episode_indices"] = cached_projection["episode_indices"].tolist()
                        if "dones" in cached_projection:
                            prediction_data["dones"] = cached_projection["dones"].tolist()
                        if "actions" in cached_projection and "original_actions" not in prediction_data:
                            prediction_data["original_actions"] = cached_projection["actions"].tolist()
            except Exception as enrich_error:
                logger.warning("Failed to enrich grid projection data with episode indices: %s", enrich_error)

            prediction_data["start_id"] = sid
            prediction_data["available_start_states"] = load_start_states_metadata(
                db_experiment.env_id,
                db_experiment.id,
                checkpoint_step=checkpoint_step,
            )
            prediction_data["action_space_info"] = await _load_action_space_info(db_experiment.env_id)
            return prediction_data

        if allow_missing:
            return {
                "available": False,
                "start_id": sid,
                "grid_coordinates": [],
                "grid_predictions": [],
                "grid_uncertainties": [],
                "original_coordinates": [],
                "original_predictions": [],
                "original_uncertainties": [],
            }

        raise HTTPException(
            status_code=404,
            detail=f"No prediction data found for benchmark_id={benchmark_id}, checkpoint_step={checkpoint_step}, start_id={sid}. "
            f"Run predict_reward_and_uncertainty.py script first to generate predictions.",
        )

    except Exception as e:
        if isinstance(e, HTTPException):
            raise e
        raise HTTPException(status_code=500, detail=f"Error loading grid projection data: {e!s}")


def load_global_bounds(
    benchmark_id: int | None = None,
    env_id: str | None = None,
    projection_method: str = "UMAP",
    start_id: int | None = 0,
):
    """
    Load global bounds from joint projection metadata if available, respecting `start_id`.
    """
    if is_spatial_env_map(env_id, projection_method):
        spec = get_spatial_env_spec(env_id)
        if spec is not None:
            return tuple(spec["x_range"]), tuple(spec["y_range"])
    if benchmark_id is None and env_id is None:
        return None, None

    try:
        if env_id is not None:
            selected = select_joint_projection_metadata(
                env_id,
                projection_method,
                experiment_id=benchmark_id,
                start_id=start_id,
                prefer_obs_state=True,
            )
            if selected is not None and selected.exists():
                joint_metadata = json.loads(selected.read_text(encoding="utf-8"))
                if "global_x_range" in joint_metadata and "global_y_range" in joint_metadata:
                    return tuple(joint_metadata["global_x_range"]), tuple(joint_metadata["global_y_range"])

        import glob

        patterns = []
        if benchmark_id is not None:
            patterns.extend(
                [
                    f"data/saved_projections/joint_obs_state/*_{benchmark_id}_joint_obs_state_{projection_method}_*_metadata.json",
                    f"data/saved_projections/joint/*_{benchmark_id}_joint_{projection_method}_*_metadata.json",
                ]
            )
        elif env_id is not None:
            patterns.extend(
                [
                    f"data/saved_projections/joint_obs_state/{env_id}_*_joint_obs_state_{projection_method}_*_metadata.json",
                    f"data/saved_projections/joint/{env_id}_*_joint_{projection_method}_*_metadata.json",
                ]
            )

        candidates = []
        for patt in patterns:
            candidates.extend(glob.glob(patt))

        if candidates:
            norm_sid = normalize_start_id(start_id) if start_id is not None else None
            matching = []
            fallback = []
            for path_str in candidates:
                try:
                    md = json.loads(Path(path_str).read_text(encoding="utf-8"))
                except Exception:
                    continue
                cand_sid = md.get("start_id")
                if norm_sid is not None and cand_sid is not None and int(cand_sid) == norm_sid:
                    matching.append((os.path.getctime(path_str), md))
                elif cand_sid is None:
                    fallback.append((os.path.getctime(path_str), md))
            chosen_pool = matching or fallback
            if chosen_pool:
                _, joint_metadata = max(chosen_pool, key=lambda entry: entry[0])
                if "global_x_range" in joint_metadata and "global_y_range" in joint_metadata:
                    return tuple(joint_metadata["global_x_range"]), tuple(joint_metadata["global_y_range"])

    except Exception as e:
        logger.warning(f"Failed to load global bounds: {e}")

    return None, None


GRID_IMAGE_RENDER_VERSION = 11


def _checkpoint_shares_projection_frame(
    benchmark_id: int,
    env_id: str,
    checkpoint_step: int,
    projection_method: str,
    all_sids: list[int],
) -> bool:
    """Return True when all `start_id`s at `(benchmark_id, checkpoint_step)` share a common 2D coordinate frame."""
    if len(all_sids) <= 1:
        return False
    if is_spatial_env_map(env_id, projection_method):
        return True
    selected = select_joint_projection_metadata(
        env_id,
        projection_method,
        experiment_id=benchmark_id,
        checkpoint_step=checkpoint_step,
        start_id=all_sids[0],
        prefer_obs_state=True,
    )
    if selected is None or not selected.exists():
        return False
    try:
        md = json.loads(selected.read_text(encoding="utf-8"))
        if md.get("start_id") is None:
            return True
    except Exception:
        return False
    return all(
        select_joint_projection_metadata(
            env_id,
            projection_method,
            experiment_id=benchmark_id,
            checkpoint_step=checkpoint_step,
            start_id=s,
            prefer_obs_state=True,
        )
        == selected
        for s in all_sids[1:]
    )


@router.post("/load_grid_projection_image", response_model=dict[str, Any], tags=["PROJECTION"])
async def load_grid_projection_image(
    benchmark_id: int,
    checkpoint_step: int,
    projection_method: str = "UMAP",
    map_type: str = "prediction",  # Options: "prediction", "uncertainty", "both"
    color_scale: str = "cividis",  # Configurable VSUP color scale (e.g. "cividis", "viridis", "plasma", "rdylbu")
    show_contours: bool = False,  # Optional confidence-fading iso-reward contour lines (off by default)
    start_id: int = 0,
):
    """
    Load pre-computed grid projection image for `(benchmark_id, checkpoint_step, start_id)`.
    Pools datapoints across all shared-frame starting positions at `checkpoint_step` so every
    start tab at the same checkpoint displays a single unified reward & uncertainty background.
    """
    from rlhfblender.utils.benchmark_paths import list_available_start_ids

    sid = normalize_start_id(start_id)

    prediction_data = await load_grid_projection_data(
        benchmark_id=benchmark_id,
        checkpoint_step=checkpoint_step,
        projection_method=projection_method,
        start_id=sid,
    )

    canonical_scale = InverseProjectionHandler.normalize_color_scale_name(color_scale)
    safe_scale_slug = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in canonical_scale)
    pred_timestamp = prediction_data.get("prediction_timestamp")

    # load experiment from benchmark_id
    db_experiment = await get_single_entry(database, Experiment, benchmark_id)

    all_sids = list_available_start_ids(db_experiment.env_id, db_experiment.id, checkpoint_step)
    if sid not in all_sids:
        all_sids = sorted(set(all_sids) | {sid})
    pool_across_starts = _checkpoint_shares_projection_frame(
        benchmark_id=benchmark_id,
        env_id=db_experiment.env_id,
        checkpoint_step=checkpoint_step,
        projection_method=projection_method,
        all_sids=all_sids,
    )

    # Load global bounds for consistent scaling across checkpoints
    global_x_range, global_y_range = load_global_bounds(benchmark_id, db_experiment.env_id, projection_method, start_id=sid)

    # grid_coordinates are lists of lists, convert to numpy array
    prediction_data["grid_coordinates"] = np.array(prediction_data["grid_coordinates"])
    prediction_data["original_coordinates"] = np.array(prediction_data["original_coordinates"])

    surface_grid_coords = prediction_data["grid_coordinates"]
    surface_grid_preds = np.asarray(prediction_data["grid_predictions"], dtype=float)
    surface_grid_uncs = np.asarray(prediction_data["grid_uncertainties"], dtype=float)
    surface_orig_coords = prediction_data["original_coordinates"]
    surface_orig_preds = np.asarray(prediction_data["original_predictions"], dtype=float)
    surface_orig_uncs = np.asarray(prediction_data["original_uncertainties"], dtype=float)

    if pool_across_starts:
        if (
            "pooled_coordinates" in prediction_data
            and "pooled_predictions" in prediction_data
            and "pooled_uncertainties" in prediction_data
        ):
            surface_orig_coords = np.asarray(prediction_data["pooled_coordinates"], dtype=float)
            surface_orig_preds = np.asarray(prediction_data["pooled_predictions"], dtype=float)
            surface_orig_uncs = np.asarray(prediction_data["pooled_uncertainties"], dtype=float)
        else:
            grid_c_list = [surface_grid_coords] if surface_grid_coords.size > 0 else []
            grid_p_list = [surface_grid_preds] if surface_grid_preds.size > 0 else []
            grid_u_list = [surface_grid_uncs] if surface_grid_uncs.size > 0 else []
            orig_c_list = [surface_orig_coords] if surface_orig_coords.size > 0 else []
            orig_p_list = [surface_orig_preds] if surface_orig_preds.size > 0 else []
            orig_u_list = [surface_orig_uncs] if surface_orig_uncs.size > 0 else []
            for other_sid in all_sids:
                if other_sid == sid:
                    continue
                other_data = await load_grid_projection_data(
                    benchmark_id=benchmark_id,
                    checkpoint_step=checkpoint_step,
                    projection_method=projection_method,
                    start_id=other_sid,
                    allow_missing=True,
                )
                if not other_data or other_data.get("available") is False:
                    continue
                ogc = np.asarray(other_data.get("grid_coordinates", []), dtype=float)
                ogp = np.asarray(other_data.get("grid_predictions", []), dtype=float)
                ogu = np.asarray(other_data.get("grid_uncertainties", []), dtype=float)
                ooc = np.asarray(other_data.get("original_coordinates", []), dtype=float)
                oop = np.asarray(other_data.get("original_predictions", []), dtype=float)
                oou = np.asarray(other_data.get("original_uncertainties", []), dtype=float)
                if ogc.ndim == 2 and ogc.shape[0] > 0 and len(ogp) == ogc.shape[0] and len(ogu) == ogc.shape[0]:
                    grid_c_list.append(ogc)
                    grid_p_list.append(ogp)
                    grid_u_list.append(ogu)
                if ooc.ndim == 2 and ooc.shape[0] > 0 and len(oop) == ooc.shape[0] and len(oou) == ooc.shape[0]:
                    orig_c_list.append(ooc)
                    orig_p_list.append(oop)
                    orig_u_list.append(oou)
            if grid_c_list:
                # Average identical grid coordinates or stack distinct grids cleanly
                if all(g.shape == grid_c_list[0].shape and np.allclose(g, grid_c_list[0], atol=1e-4) for g in grid_c_list[1:]):
                    surface_grid_coords = grid_c_list[0]
                    surface_grid_preds = np.mean(np.stack(grid_p_list, axis=0), axis=0)
                    surface_grid_uncs = np.mean(np.stack(grid_u_list, axis=0), axis=0)
                else:
                    surface_grid_coords = np.vstack(grid_c_list)
                    surface_grid_preds = np.concatenate(grid_p_list)
                    surface_grid_uncs = np.concatenate(grid_u_list)
            if orig_c_list:
                surface_orig_coords = np.vstack(orig_c_list)
                surface_orig_preds = np.concatenate(orig_p_list)
                surface_orig_uncs = np.concatenate(orig_u_list)

    # Expand global bounds to include the extents of the pooled grid and original coordinates
    try:
        coord_chunks = [
            arr
            for arr in (surface_grid_coords, surface_orig_coords)
            if isinstance(arr, np.ndarray) and arr.ndim == 2 and arr.size > 0
        ]
        if coord_chunks:
            combined_coords = np.vstack(coord_chunks)
            min_x, max_x = float(np.min(combined_coords[:, 0])), float(np.max(combined_coords[:, 0]))
            min_y, max_y = float(np.min(combined_coords[:, 1])), float(np.max(combined_coords[:, 1]))
            if global_x_range is None or global_y_range is None:
                global_x_range = (min_x, max_x)
                global_y_range = (min_y, max_y)
            else:
                gx0, gx1 = global_x_range
                gy0, gy1 = global_y_range
                global_x_range = (min(gx0, min_x), max(gx1, max_x))
                global_y_range = (min(gy0, min_y), max(gy1, max_y))
    except Exception as e:
        logger.warning(f"Failed to expand bounds with coordinates: {e}")

    def _compute_surface_payload() -> dict[str, Any]:
        if map_type == "both":
            payload = InverseProjectionHandler.precompute_bivariate_interpolated_surface(
                grid_coords=surface_grid_coords,
                grid_predictions=surface_grid_preds,
                grid_uncertainties=surface_grid_uncs,
                additional_coords=surface_orig_coords,
                additional_predictions=surface_orig_preds,
                additional_uncertainties=surface_orig_uncs,
                resolution=500,
                global_x_range=global_x_range,
                global_y_range=global_y_range,
                color_scale=canonical_scale,
                show_contours=show_contours,
            )
        else:
            single_grid_vals = surface_grid_preds if map_type == "prediction" else surface_grid_uncs
            single_orig_vals = surface_orig_preds if map_type == "prediction" else surface_orig_uncs
            single_cmap = canonical_scale if map_type == "prediction" else "viridis"
            payload = InverseProjectionHandler.precompute_interpolated_surface(
                grid_coords=surface_grid_coords,
                grid_values=single_grid_vals,
                resolution=500,
                additional_coords=surface_orig_coords,
                additional_values=single_orig_vals,
                global_x_range=global_x_range,
                global_y_range=global_y_range,
                cmap=single_cmap,
            )
        payload["render_version"] = GRID_IMAGE_RENDER_VERSION
        payload["color_scale"] = canonical_scale
        payload["show_contours"] = bool(show_contours)
        payload["pooled_start_count"] = len(all_sids) if pool_across_starts else 1
        if is_spatial_env_map(db_experiment.env_id, projection_method):
            payload["space_tag"] = (get_spatial_env_spec(db_experiment.env_id) or {}).get("space_tag", "")
        if pred_timestamp:
            payload["prediction_timestamp"] = pred_timestamp
        return payload

    # Share a single checkpoint-pooled cache path across all starts when `pool_across_starts` is True
    start_slug = f"_pooled_n{len(all_sids)}" if pool_across_starts else f"_s{sid}"
    if map_type == "both" and not (canonical_scale == "cividis" and not show_contours):
        contour_slug = "contours" if show_contours else "nocontours"
        data_path = CACHE_DIR / f"{benchmark_id}_{checkpoint_step}{start_slug}_{projection_method}_{map_type}_{safe_scale_slug}_{contour_slug}.json"
    elif map_type == "prediction" and canonical_scale != "cividis":
        data_path = CACHE_DIR / f"{benchmark_id}_{checkpoint_step}{start_slug}_{projection_method}_{map_type}_{safe_scale_slug}.json"
    else:
        data_path = CACHE_DIR / f"{benchmark_id}_{checkpoint_step}{start_slug}_{projection_method}_{map_type}.json"
        if sid == 0 and not data_path.exists():
            legacy_data_path = CACHE_DIR / f"{benchmark_id}_{checkpoint_step}_{projection_method}_{map_type}.json"
            canonical_pred_path = CACHE_DIR / f"{build_projection_hash(process_env_name(db_experiment.env_id), db_experiment.id, checkpoint_step, projection_method, 0)}_inverse_predictions.json"
            if legacy_data_path.exists() and not canonical_pred_path.exists():
                data_path = legacy_data_path

    image_data: dict[str, Any] | None = None
    if data_path.exists():
        try:
            cached = json.loads(data_path.read_text())
            version_mismatch = cached.get("render_version", 1) != GRID_IMAGE_RENDER_VERSION
            scale_mismatch = cached.get("color_scale", "cividis") != canonical_scale
            contour_mismatch = map_type == "both" and bool(cached.get("show_contours", False)) != bool(show_contours)
            timestamp_mismatch = bool(
                pred_timestamp
                and cached.get("prediction_timestamp")
                and cached.get("prediction_timestamp") != pred_timestamp
            )

            bounds_mismatch = False
            oc = prediction_data["original_coordinates"]
            if isinstance(oc, np.ndarray) and oc.size > 0 and "x_range" in cached and "y_range" in cached:
                x_min_c, x_max_c = float(np.min(oc[:, 0])), float(np.max(oc[:, 0]))
                y_min_c, y_max_c = float(np.min(oc[:, 1])), float(np.max(oc[:, 1]))
                xr = tuple(cached["x_range"])
                yr = tuple(cached["y_range"])
                if x_min_c < xr[0] or x_max_c > xr[1] or y_min_c < yr[0] or y_max_c > yr[1]:
                    bounds_mismatch = True

            expected_img_space_tag = (
                (get_spatial_env_spec(db_experiment.env_id) or {}).get("space_tag", "")
                if is_spatial_env_map(db_experiment.env_id, projection_method)
                else None
            )
            space_mismatch = bool(expected_img_space_tag and cached.get("space_tag") != expected_img_space_tag)

            if not (version_mismatch or scale_mismatch or contour_mismatch or timestamp_mismatch or bounds_mismatch or space_mismatch):
                image_data = cached
        except Exception as e:
            logger.warning(f"Failed to validate cached image {data_path}: {e}")

    if image_data is None:
        image_data = _compute_surface_payload()
        with open(data_path, "w") as f:
            json.dump(image_data, f)

    def _safe_range(values: Any) -> tuple[float, float]:
        arr = np.asarray(values, dtype=float).reshape(-1)
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            return 0.0, 1.0
        vmin = float(np.min(finite))
        vmax = float(np.max(finite))
        if np.isclose(vmin, vmax):
            eps = abs(vmin) * 1e-6 + 1e-6
            return vmin - eps, vmax + eps
        return vmin, vmax

    def _normalize_values(values: Any, vmin: float, vmax: float) -> list[float]:
        arr = np.asarray(values, dtype=float).reshape(-1)
        denom = float(vmax) - float(vmin)
        if not np.isfinite(denom) or np.isclose(denom, 0.0):
            return np.zeros(arr.shape, dtype=float).tolist()
        norm = (arr - float(vmin)) / denom
        norm = np.clip(norm, 0.0, 1.0)
        norm = np.where(np.isfinite(norm), norm, 0.0)
        return norm.tolist()

    pred_min_default, pred_max_default = _safe_range(prediction_data.get("original_predictions", []))
    uncert_min_default, uncert_max_default = _safe_range(prediction_data.get("original_uncertainties", []))

    if map_type == "prediction":
        pred_min = float(image_data.get("min_value", pred_min_default))
        pred_max = float(image_data.get("max_value", pred_max_default))
        uncert_min, uncert_max = uncert_min_default, uncert_max_default
    elif map_type == "uncertainty":
        pred_min, pred_max = pred_min_default, pred_max_default
        uncert_min = float(image_data.get("min_value", uncert_min_default))
        uncert_max = float(image_data.get("max_value", uncert_max_default))
    else:  # map_type == "both"
        pred_min = float(image_data.get("prediction_min_value", image_data.get("min_value", pred_min_default)))
        pred_max = float(image_data.get("prediction_max_value", image_data.get("max_value", pred_max_default)))
        uncert_min = float(image_data.get("uncertainty_min_value", uncert_min_default))
        uncert_max = float(image_data.get("uncertainty_max_value", uncert_max_default))

    # Add projection bounds from the data
    image_data["projection_bounds"] = {
        "x_min": image_data["x_range"][0],
        "x_max": image_data["x_range"][1],
        "y_min": image_data["y_range"][0],
        "y_max": image_data["y_range"][1],
        "min_val": pred_min,
        "max_val": pred_max,
        "uncertainty_min_val": uncert_min,
        "uncertainty_max_val": uncert_max,
    }
    # Also expose the original coordinates used for prediction, so the UI
    # can render trajectories exactly in the same coordinate frame as the
    # background image (global/joint space when available).
    try:
        image_data["original_coordinates"] = prediction_data["original_coordinates"].tolist()
    except Exception:
        # prediction_data may already be a list
        try:
            image_data["original_coordinates"] = list(prediction_data["original_coordinates"])
        except Exception:
            image_data["original_coordinates"] = []
    # Normalize trajectory values with the SAME ranges used by the background map.
    image_data["original_predictions"] = _normalize_values(prediction_data.get("original_predictions", []), pred_min, pred_max)
    image_data["original_uncertainties"] = _normalize_values(
        prediction_data.get("original_uncertainties", []), uncert_min, uncert_max
    )
    # Optional sequencing data for trajectory reconstruction on the frontend.
    image_data["episode_indices"] = prediction_data.get("episode_indices", [])
    image_data["dones"] = prediction_data.get("dones", [])
    image_data["original_actions"] = prediction_data.get("original_actions", [])
    image_data["start_id"] = sid
    image_data["available_start_states"] = prediction_data.get("available_start_states") or load_start_states_metadata(
        db_experiment.env_id,
        db_experiment.id,
        checkpoint_step=checkpoint_step,
    )
    image_data["action_space_info"] = prediction_data.get("action_space_info") or await _load_action_space_info(
        db_experiment.env_id
    )

    return image_data


class UncertaintyDifferenceRequest(BaseModel):
    """Request payload for uncertainty difference computation (cross-checkpoint for a shared starting position)."""

    benchmark_id: int
    current_checkpoint_step: int
    previous_checkpoint_step: int
    projection_method: str = "UMAP"
    start_id: int = 0


@router.post("/load_uncertainty_difference", response_model=dict[str, Any], tags=["PROJECTION"])
async def load_uncertainty_difference(
    request: UncertaintyDifferenceRequest,
):
    """Compute the uncertainty difference between two checkpoints for a given starting position (`start_id`)."""

    benchmark_id = request.benchmark_id
    current_checkpoint_step = request.current_checkpoint_step
    previous_checkpoint_step = request.previous_checkpoint_step
    projection_method = request.projection_method
    sid = normalize_start_id(request.start_id)

    if previous_checkpoint_step is None:
        raise HTTPException(status_code=400, detail="previous_checkpoint_step is required")

    if previous_checkpoint_step == current_checkpoint_step:
        raise HTTPException(status_code=400, detail="Checkpoints must be different to compute a difference")

    db_experiment = await get_single_entry(database, Experiment, benchmark_id)
    if db_experiment is None:
        raise HTTPException(status_code=404, detail=f"Experiment {benchmark_id} not found")
    env_name = process_env_name(db_experiment.env_id)
    available_start_states = load_start_states_metadata(
        db_experiment.env_id,
        db_experiment.id,
        checkpoint_step=current_checkpoint_step,
    )

    cache_filename = (
        f"{benchmark_id}_{previous_checkpoint_step}_{current_checkpoint_step}_s{sid}_{projection_method}_uncertainty_diff.json"
    )
    cache_path = CACHE_DIR / cache_filename

    if cache_path.exists():
        try:
            with cache_path.open("r") as cache_file:
                cached_payload = json.load(cache_file)
            cached_payload.setdefault("start_id", sid)
            cached_payload["available_start_states"] = available_start_states
            return cached_payload
        except Exception as exc:  # pragma: no cover - best effort cache read
            logger.warning("Failed to load cached uncertainty difference: %s", exc)
    elif sid == 0:
        legacy_cache_path = CACHE_DIR / (
            f"{benchmark_id}_{previous_checkpoint_step}_{current_checkpoint_step}_{projection_method}_uncertainty_diff.json"
        )
        canonical_pred = CACHE_DIR / (
            f"{build_projection_hash(env_name, db_experiment.id, current_checkpoint_step, projection_method, 0)}_inverse_predictions.json"
        )
        if legacy_cache_path.exists() and not canonical_pred.exists():
            try:
                cached_payload = json.loads(legacy_cache_path.read_text(encoding="utf-8"))
                cached_payload.setdefault("start_id", 0)
                cached_payload["available_start_states"] = available_start_states
                return cached_payload
            except Exception as exc:
                logger.warning("Failed to load legacy cached uncertainty difference: %s", exc)

    try:
        current_prediction = await load_grid_projection_data(
            benchmark_id=benchmark_id,
            checkpoint_step=current_checkpoint_step,
            projection_method=projection_method,
            start_id=sid,
        )
        previous_prediction = await load_grid_projection_data(
            benchmark_id=benchmark_id,
            checkpoint_step=previous_checkpoint_step,
            projection_method=projection_method,
            start_id=sid,
        )
    except HTTPException as exc:
        raise HTTPException(status_code=exc.status_code, detail=f"Failed to load projection data: {exc.detail}") from exc

    grid_coords_current = np.asarray(current_prediction.get("grid_coordinates", []), dtype=float)
    grid_coords_prev = np.asarray(previous_prediction.get("grid_coordinates", []), dtype=float)

    grid_unc_current = np.asarray(current_prediction.get("grid_uncertainties", []), dtype=float)
    grid_unc_prev = np.asarray(previous_prediction.get("grid_uncertainties", []), dtype=float)

    if grid_unc_current.size == 0 or grid_unc_prev.size == 0:
        raise HTTPException(status_code=404, detail="Missing grid uncertainty data for one of the checkpoints")

    # Align grid coordinates across checkpoints; fall back to shared coordinates if grids differ
    if (
        grid_coords_current.shape == grid_coords_prev.shape
        and grid_coords_current.size == grid_coords_prev.size
        and np.allclose(grid_coords_current, grid_coords_prev)
    ):
        aligned_coords = grid_coords_current
        aligned_current = grid_unc_current
        aligned_previous = grid_unc_prev
    else:
        current_map = {tuple(np.round(coord, 6)): val for coord, val in zip(grid_coords_current, grid_unc_current)}
        previous_map = {tuple(np.round(coord, 6)): val for coord, val in zip(grid_coords_prev, grid_unc_prev)}
        shared_keys = sorted(set(current_map.keys()) & set(previous_map.keys()))

        if not shared_keys:
            raise HTTPException(status_code=500, detail="No overlapping grid coordinates between checkpoints")

        aligned_coords = np.array(shared_keys, dtype=float)
        aligned_current = np.array([current_map[key] for key in shared_keys], dtype=float)
        aligned_previous = np.array([previous_map[key] for key in shared_keys], dtype=float)

    grid_difference = aligned_current - aligned_previous
    max_abs_diff = float(np.max(np.abs(grid_difference))) if grid_difference.size else 0.0

    if max_abs_diff == 0.0:
        value_range = (-1e-6, 1e-6)
    else:
        value_range = (-max_abs_diff, max_abs_diff)

    global_x_range, global_y_range = load_global_bounds(benchmark_id, db_experiment.env_id, projection_method, start_id=sid)

    def extend_bounds(existing_range: tuple[float, float] | None, values: np.ndarray) -> tuple[float, float] | None:
        if values.size == 0:
            return existing_range
        min_val = float(np.min(values))
        max_val = float(np.max(values))
        if existing_range is None:
            return (min_val, max_val)
        return (min(existing_range[0], min_val), max(existing_range[1], max_val))

    original_current = np.asarray(current_prediction.get("original_coordinates", []), dtype=float)
    original_previous = np.asarray(previous_prediction.get("original_coordinates", []), dtype=float)

    combined_original = None
    if original_current.size and original_previous.size:
        combined_original = np.vstack((original_previous, original_current))
    elif original_current.size:
        combined_original = original_current
    elif original_previous.size:
        combined_original = original_previous

    if combined_original is not None and combined_original.size:
        global_x_range = extend_bounds(global_x_range, combined_original[:, 0])
        global_y_range = extend_bounds(global_y_range, combined_original[:, 1])

    diff_image_data = InverseProjectionHandler.precompute_interpolated_surface(
        grid_coords=aligned_coords,
        grid_values=grid_difference,
        resolution=500,
        global_x_range=global_x_range,
        global_y_range=global_y_range,
        cmap="RdBu_r",
        value_range=value_range,
    )

    projection_bounds = {
        "x_min": diff_image_data["x_range"][0],
        "x_max": diff_image_data["x_range"][1],
        "y_min": diff_image_data["y_range"][0],
        "y_max": diff_image_data["y_range"][1],
    }

    statistics_payload = {
        "grid": {
            "min": float(np.min(grid_difference)) if grid_difference.size else 0.0,
            "max": float(np.max(grid_difference)) if grid_difference.size else 0.0,
            "mean": float(np.mean(grid_difference)) if grid_difference.size else 0.0,
            "median": float(np.median(grid_difference)) if grid_difference.size else 0.0,
            "std": float(np.std(grid_difference)) if grid_difference.size else 0.0,
            "fraction_decrease": float(np.mean(grid_difference < 0)) if grid_difference.size else 0.0,
        },
        "current_mean_uncertainty": float(np.mean(aligned_current)) if aligned_current.size else 0.0,
        "previous_mean_uncertainty": float(np.mean(aligned_previous)) if aligned_previous.size else 0.0,
    }

    trajectories_current = _load_projection_trajectories(
        env_name=db_experiment.env_id,
        experiment_id=db_experiment.id,
        checkpoint_step=current_checkpoint_step,
        projection_method=projection_method,
        start_id=sid,
    )
    trajectories_previous = _load_projection_trajectories(
        env_name=db_experiment.env_id,
        experiment_id=db_experiment.id,
        checkpoint_step=previous_checkpoint_step,
        projection_method=projection_method,
        start_id=sid,
    )

    response_payload = {
        "current_checkpoint": current_checkpoint_step,
        "previous_checkpoint": previous_checkpoint_step,
        "start_id": sid,
        "available_start_states": available_start_states,
        "difference_image": diff_image_data["image"],
        "projection_bounds": projection_bounds,
        "difference_range": {
            "min": float(value_range[0]),
            "max": float(value_range[1]),
        },
        "difference_stats": statistics_payload,
        "grid": {
            "coordinates": aligned_coords.tolist(),
            "difference": grid_difference.tolist(),
            "current_uncertainty": aligned_current.tolist(),
            "previous_uncertainty": aligned_previous.tolist(),
        },
        "trajectories": {
            "current": trajectories_current,
            "previous": trajectories_previous,
        },
    }

    try:
        with cache_path.open("w") as cache_file:
            json.dump(response_payload, cache_file)
    except Exception as exc:  # pragma: no cover - cache writes are best effort
        logger.warning("Failed to cache uncertainty difference: %s", exc)

    return response_payload


def generate_cache_key(
    benchmark_id: int,
    checkpoint_step: int,
    projection_method: str,
    sequence_length: int,
    step_range: str,
    inverse_model_type: str,
    num_training_epochs: int,
    original_data: np.ndarray,
    coords_2d: np.ndarray,
):
    """
    Generate a cache key based on request parameters and data.

    Args:
        benchmark_id: Benchmark ID
        checkpoint_step: Checkpoint step
        projection_method: Projection method name
        sequence_length: Sequence length
        step_range: Step range
        inverse_model_type: Inverse model type
        num_training_epochs: Number of training epochs
        original_data: Original data
        coords_2d: 2D coordinates

    Returns:
        Cache key as string
    """
    # Create a hash of the request parameters and data shape
    key_dict = {
        "benchmark_id": benchmark_id,
        "checkpoint_step": checkpoint_step,
        "projection_method": projection_method,
        "sequence_length": sequence_length,
        "step_range": step_range,
        "inverse_model_type": inverse_model_type,
        "num_training_epochs": num_training_epochs,
        "data_shape": list(original_data.shape),
        "data_hash": hashlib.md5(original_data.tobytes()).hexdigest(),
        "coords_hash": hashlib.md5(coords_2d.tobytes()).hexdigest(),
    }

    key_str = json.dumps(key_dict, sort_keys=True)
    return hashlib.md5(key_str.encode()).hexdigest()


class CoordinateToStateRequest(BaseModel):
    """Request to map coordinates to environment states."""

    coordinates: list[list[float]]  # List of [x, y] coordinates
    model_path: str  # Path to trained inverse state projection model


@router.post("/coordinates_to_states", tags=["STATE_PROJECTION"])
async def coordinates_to_states(request: CoordinateToStateRequest):
    """
    Map 2D coordinates to environment states for demo generation.

    Args:
        coordinates: List of [x, y] coordinate pairs
        model_path: Path to trained inverse state projection model

    Returns:
        List of environment states compatible with SaveResetWrapper
    """
    try:
        # Load trained model
        handler = InverseStateProjectionHandler()
        handler.load_model(request.model_path)

        # Convert coordinates to numpy array
        coords_np = np.array(request.coordinates)

        # Predict states
        predicted_states = handler.predict(coords_np)

        # Convert numpy arrays to lists for JSON serialization
        serializable_states = []
        for state in predicted_states:
            serializable_state = {}
            for key, value in state.items():
                if isinstance(value, np.ndarray):
                    serializable_state[key] = value.tolist()
                else:
                    serializable_state[key] = value
            serializable_states.append(serializable_state)

        return {"states": serializable_states, "coordinates": request.coordinates, "num_states": len(serializable_states)}

    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Model not found: {request.model_path}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error predicting states: {e!s}")


class EvaluateStateQueryRequest(BaseModel):
    """Request payload for semantic & structured state/trajectory/transition querying."""

    benchmark_id: int
    checkpoint_step: int
    start_id: int = 0
    query_text: str | None = None
    ast: dict[str, Any] | None = None
    selected_state_index: int | None = None
    predicted_rewards: list[float] | None = None
    predicted_uncertainties: list[float] | None = None
    divergences: list[float] | None = None
    projection_coords: list[list[float]] | None = None


@router.get("/query_context", response_model=dict[str, Any], tags=["PROJECTION", "QUERY"])
async def get_projection_query_context(benchmark_id: int, checkpoint_step: int, start_id: int = 0):
    """
    Return semantic & kinematic step-level features, summary statistics, and
    standardized state/action vectors for interactive querying on the projection canvas.
    """
    db_experiment = await get_single_entry(database, Experiment, benchmark_id)
    if db_experiment is None:
        raise HTTPException(status_code=404, detail=f"Experiment {benchmark_id} not found")
    return await extract_checkpoint_query_context(db_experiment, checkpoint_step, start_id=normalize_start_id(start_id))


@router.post("/evaluate_query", response_model=dict[str, Any], tags=["PROJECTION", "QUERY"])
async def evaluate_projection_query(request: EvaluateStateQueryRequest):
    """
    Parse natural-language or structured AST queries over states, state-action
    transitions, and trajectories, returning matching global state & episode indices.
    """
    db_experiment = await get_single_entry(database, Experiment, request.benchmark_id)
    if db_experiment is None:
        raise HTTPException(status_code=404, detail=f"Experiment {request.benchmark_id} not found")

    context = await extract_checkpoint_query_context(
        db_experiment,
        request.checkpoint_step,
        start_id=normalize_start_id(request.start_id),
    )
    ast = request.ast
    if ast is None:
        ast = parse_natural_query(
            request.query_text or "",
            is_robotics=bool(context.get("is_robotics", False)),
            physical_units=bool(context.get("physical_units", False)),
        )

    evaluation = evaluate_query_ast(
        ast=ast,
        context=context,
        predicted_rewards=request.predicted_rewards,
        predicted_uncertainties=request.predicted_uncertainties,
        divergences=request.divergences,
        projection_coords=request.projection_coords,
        selected_state_index=request.selected_state_index,
    )
    return {
        "parsed_ast": ast,
        **evaluation,
    }
