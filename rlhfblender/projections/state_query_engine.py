"""
Semantic & Structured State / Trajectory / State-Action Query Engine for RLHFBlender.

Supports:
1. Kinematic & semantic feature extraction for robotics (`metaworld-*` Sawyer XYZ tasks,
   automatically recovering unnormalized physical coordinates from `data/env_states/`
   via MuJoCo forward kinematics when `obs.npy` was saved under `VecNormalize`) as well
   as general RL environments.
2. Composable structured query AST evaluation over `states`, `transitions` (states with
   actions), and `trajectories`, supporting scalar operators (`above`, `below`, `equal`,
   `between`) and vector/feature relational operators (`similar_to`, `different_from`)
   against numeric literals or dataset landmarks (`median`, `mean`, `p25`, `p75`,
   `selected_state`, `initial_state`, `goal_state`).
3. Deterministic natural-language + robotics kinematic phrase parsing into transparent,
   editable structured query clauses.
"""

from __future__ import annotations

import logging
import math
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from rlhfblender.projections.generate_projections import (
    EpisodeID,
    get_available_episodes,
    load_episode_data,
    process_env_name,
)
from rlhfblender.utils.observations import numeric_observations

logger = logging.getLogger(__name__)

# Default MetaWorld Sweep-Into goal hole position in Sawyer world coordinates (meters)
METAWORLD_SWEEP_INTO_DEFAULT_GOAL = np.array([0.0, 0.84, 0.02], dtype=np.float64)

# Cache extracted per-checkpoint query contexts in memory (bounded manually)
_QUERY_CONTEXT_CACHE: dict[tuple[str, int, int], dict[str, Any]] = {}
_MAX_CACHE_ENTRIES = 16


def is_robotics_env(env_id: str) -> bool:
    norm = (env_id or "").lower()
    return any(tok in norm for tok in ("metaworld", "sawyer", "fetch", "franka", "panda", "robotics"))


def _looks_like_raw_metaworld_obs(obs: np.ndarray) -> bool:
    """
    Detect whether a 39D MetaWorld observation array is in raw physical meters
    rather than standardized by `VecNormalize`.
    """
    if obs.ndim != 2 or obs.shape[0] == 0 or obs.shape[1] < 39:
        return False
    tcp_y = obs[:, 1]
    gripper = obs[:, 3]
    goal_y = obs[:, 37]
    # Raw Sawyer workspace has tcp_y in [0.30, 1.05], gripper in [0.0, 1.05], goal_y ~ 0.5..0.95 (not all 0.0)
    in_workspace_y = bool(np.nanmin(tcp_y) > 0.20 and np.nanmax(tcp_y) < 1.25)
    in_gripper_bounds = bool(np.nanmin(gripper) >= -0.15 and np.nanmax(gripper) <= 1.25)
    has_goal = bool(np.nanmax(np.abs(goal_y)) > 0.2)
    return in_workspace_y and in_gripper_bounds and has_goal


@lru_cache(maxsize=4)
def _load_metaworld_mujoco_model(env_id: str) -> tuple[Any, Any] | None:
    """
    Optionally load the MuJoCo model + data for MetaWorld forward kinematics
    when `obs.npy` was saved with `VecNormalize`.
    """
    try:
        import importlib.util

        import mujoco  # type: ignore

        spec = importlib.util.find_spec("metaworld")
        if spec is None or not spec.submodule_search_locations:
            return None
        assets_root = Path(next(iter(spec.submodule_search_locations))).resolve() / "assets"
        norm_env = process_env_name(env_id).lower()
        if "sweep-into" in norm_env or "sweep_into" in norm_env:
            xml_path = assets_root / "sawyer_xyz" / "sawyer_table_with_hole.xml"
        else:
            return None
        if not xml_path.is_file():
            return None
        model = mujoco.MjModel.from_xml_path(str(xml_path))
        data = mujoco.MjData(model)
        return model, data
    except Exception as exc:
        logger.debug("Optional MuJoCo FK unavailable for %s: %s", env_id, exc)
        return None


def _extract_qpos_list_for_episode(
    env_name: str,
    benchmark_id: int,
    checkpoint_step: int,
    episode_num: int,
) -> list[np.ndarray] | None:
    env_states_path = (
        Path("data")
        / "env_states"
        / env_name
        / f"{env_name}_{benchmark_id}_{checkpoint_step}"
        / f"env_states_{episode_num}.npy"
    )
    if not env_states_path.is_file():
        return None
    try:
        raw_states = np.load(env_states_path, allow_pickle=True)
        qpos_list: list[np.ndarray] = []
        for raw_state in raw_states:
            item = raw_state[0] if isinstance(raw_state, (list, np.ndarray)) and len(raw_state) > 0 else raw_state
            if hasattr(item, "item") and not isinstance(item, dict):
                try:
                    item = item.item()
                except Exception:
                    pass
            payload = item.get("state") if isinstance(item, dict) and isinstance(item.get("state"), dict) else item
            if not isinstance(payload, dict) or "qpos" not in payload:
                return None
            qpos_list.append(np.asarray(payload["qpos"], dtype=np.float64))
        return qpos_list if qpos_list else None
    except Exception as exc:
        logger.debug("Could not read env_states for %s ep %s: %s", env_name, episode_num, exc)
        return None


def _reconstruct_metaworld_kinematics_from_env_states(
    env_id: str,
    env_name: str,
    benchmark_id: int,
    checkpoint_step: int,
    episode_nums: list[int],
    expected_total_steps: int,
) -> dict[str, np.ndarray] | None:
    """
    Reconstruct physical Sawyer TCP, gripper opening, and object positions from
    `data/env_states/` when `obs.npy` was normalized by `VecNormalize`.
    """
    all_qpos: list[np.ndarray] = []
    for ep_num in episode_nums:
        ep_qpos = _extract_qpos_list_for_episode(env_name, benchmark_id, checkpoint_step, ep_num)
        if ep_qpos is None:
            return None
        all_qpos.extend(ep_qpos)

    if len(all_qpos) != expected_total_steps or len(all_qpos) == 0:
        return None

    mj_pair = _load_metaworld_mujoco_model(env_id)
    if mj_pair is not None:
        import mujoco  # type: ignore

        model, data = mj_pair
        n = len(all_qpos)
        arm_xyz = np.zeros((n, 3), dtype=np.float64)
        gripper_open = np.zeros(n, dtype=np.float64)
        puck_xyz = np.zeros((n, 3), dtype=np.float64)

        # Lookup IDs once
        end_effector_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "endeffector")
        hand_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hand")
        right_claw_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "rightclaw")
        left_claw_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "leftclaw")
        obj_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "obj")

        for idx, qpos in enumerate(all_qpos):
            data.qpos[: min(len(qpos), len(data.qpos))] = qpos[: len(data.qpos)]
            data.qvel[:] = 0.0
            mujoco.mj_forward(model, data)

            if right_claw_body >= 0 and left_claw_body >= 0:
                rc = np.asarray(data.xpos[right_claw_body], dtype=np.float64)
                lc = np.asarray(data.xpos[left_claw_body], dtype=np.float64)
                if end_effector_site >= 0:
                    arm_xyz[idx] = data.site_xpos[end_effector_site]
                else:
                    arm_xyz[idx] = 0.5 * (rc + lc)
                gripper_open[idx] = float(min(1.0, np.linalg.norm(rc - lc) / 0.10))
            elif end_effector_site >= 0:
                arm_xyz[idx] = data.site_xpos[end_effector_site]
            elif hand_body >= 0:
                arm_xyz[idx] = data.xpos[hand_body]

            if obj_body >= 0:
                puck_xyz[idx] = data.xpos[obj_body]
            elif len(qpos) >= 12:
                puck_xyz[idx] = qpos[9:12]

        goal_xyz = np.tile(METAWORLD_SWEEP_INTO_DEFAULT_GOAL, (n, 1))
        return {
            "arm_xyz": arm_xyz,
            "gripper_open": gripper_open,
            "puck_xyz": puck_xyz,
            "goal_xyz": goal_xyz,
            "physical_units": np.array(True),
        }

    # Lightweight fallback when MuJoCo C bindings aren't installed:
    # object freejoint position is directly in qpos[9:12] and gripper fingers in qpos[7:9].
    qpos_mat = np.vstack(all_qpos)
    if qpos_mat.shape[1] >= 12:
        puck_xyz = qpos_mat[:, 9:12]
        finger_gap = np.clip(np.abs(qpos_mat[:, 7] - qpos_mat[:, 8]) / 0.08, 0.0, 1.0)
        return {
            "puck_xyz": puck_xyz,
            "gripper_open": finger_gap,
            "goal_xyz": np.tile(METAWORLD_SWEEP_INTO_DEFAULT_GOAL, (len(all_qpos), 1)),
            "physical_units": np.array(False),
        }
    return None


def _compute_feature_stats(values: np.ndarray) -> dict[str, float]:
    clean = values[np.isfinite(values)]
    if clean.size == 0:
        return {"min": 0.0, "max": 0.0, "mean": 0.0, "median": 0.0, "p25": 0.0, "p75": 0.0, "std": 0.0}
    return {
        "min": round(float(np.min(clean)), 5),
        "max": round(float(np.max(clean)), 5),
        "mean": round(float(np.mean(clean)), 5),
        "median": round(float(np.median(clean)), 5),
        "p25": round(float(np.percentile(clean, 25)), 5),
        "p75": round(float(np.percentile(clean, 75)), 5),
        "std": round(float(np.std(clean)), 5),
    }


def _build_robotics_feature_specs(physical_units: bool) -> list[dict[str, Any]]:
    unit_m = "m" if physical_units else "norm"
    return [
        {"id": "arm_x", "label": "Robot Arm Left/Right (X)", "category": "robotics_state", "unit": unit_m},
        {"id": "arm_y", "label": "Robot Arm Depth (Y)", "category": "robotics_state", "unit": unit_m},
        {"id": "arm_z", "label": "Robot Arm Height (Z)", "category": "robotics_state", "unit": unit_m},
        {"id": "gripper_open", "label": "Gripper Openness", "category": "robotics_state", "unit": "0..1"},
        {"id": "arm_speed", "label": "Arm Step Speed", "category": "robotics_state", "unit": f"{unit_m}/step"},
        {"id": "arm_to_puck_dist", "label": "Gripper-to-Puck Distance", "category": "robotics_state", "unit": unit_m},
        {"id": "puck_to_goal_dist", "label": "Puck-to-Goal Distance", "category": "robotics_state", "unit": unit_m},
        {"id": "puck_x", "label": "Puck Left/Right (X)", "category": "robotics_state", "unit": unit_m},
        {"id": "puck_y", "label": "Puck Depth (Y)", "category": "robotics_state", "unit": unit_m},
        {"id": "puck_z", "label": "Puck Height (Z)", "category": "robotics_state", "unit": unit_m},
        {"id": "action_dx", "label": "Action Move Left/Right (ΔX)", "category": "action", "unit": "-1..1"},
        {"id": "action_dy", "label": "Action Move Back/Forward (ΔY)", "category": "action", "unit": "-1..1"},
        {"id": "action_dz", "label": "Action Move Down/Up (ΔZ)", "category": "action", "unit": "-1..1"},
        {"id": "action_gripper", "label": "Action Gripper Open/Close", "category": "action", "unit": "-1..1"},
        {"id": "action_magnitude", "label": "Action Magnitude", "category": "action", "unit": "L2"},
        {"id": "env_reward", "label": "Environment Reward", "category": "metric", "unit": ""},
        {"id": "episode_progress", "label": "Episode Progress", "category": "metric", "unit": "0..1"},
        {"id": "state", "label": "Full Kinematic State", "category": "vector", "unit": "vec"},
        {"id": "action", "label": "Full Action Vector", "category": "vector", "unit": "vec"},
    ]


def _build_general_feature_specs(obs_dim: int, act_dim: int) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = [
        {"id": "env_reward", "label": "Environment Reward", "category": "metric", "unit": ""},
        {"id": "action_magnitude", "label": "Action Magnitude", "category": "action", "unit": "L2"},
        {"id": "episode_progress", "label": "Episode Progress", "category": "metric", "unit": "0..1"},
        {"id": "state", "label": "Full State Vector", "category": "vector", "unit": "vec"},
        {"id": "action", "label": "Full Action Vector", "category": "vector", "unit": "vec"},
    ]
    for d in range(min(act_dim, 6)):
        specs.append({"id": f"action_{d}", "label": f"Action Dim {d}", "category": "action", "unit": ""})
    for d in range(min(obs_dim, 8)):
        specs.append({"id": f"obs_{d}", "label": f"State Dim {d}", "category": "state", "unit": ""})
    return specs


async def extract_checkpoint_query_context(
    experiment: Any,
    checkpoint_step: int,
    start_id: int = 0,
) -> dict[str, Any]:
    """
    Build (and cache) the semantic query context for `(experiment, checkpoint_step, start_id)`.
    """
    env_id = str(experiment.env_id)
    sid = int(start_id or 0)
    cache_key = (env_id, int(experiment.id), int(checkpoint_step), sid)
    if cache_key in _QUERY_CONTEXT_CACHE:
        return _QUERY_CONTEXT_CACHE[cache_key]

    env_name = process_env_name(env_id)
    episode_nums = get_available_episodes(experiment=experiment, checkpoint_step=checkpoint_step, start_id=sid)
    if not episode_nums:
        return {
            "env_id": env_id,
            "is_robotics": is_robotics_env(env_id),
            "physical_units": False,
            "total_states": 0,
            "episode_nums": [],
            "episode_indices": [],
            "features": {},
            "feature_specs": [],
            "feature_stats": {},
            "state_vectors": [],
        }

    episodes = [
        EpisodeID(
            env_name=env_name,
            benchmark_type="random" if experiment.framework == "random" else "trained",
            benchmark_id=int(experiment.id),
            checkpoint_step=int(checkpoint_step),
            start_id=sid,
            episode_num=ep_num,
        )
        for ep_num in episode_nums
    ]
    episode_data = await load_episode_data(episodes)
    obs = np.asarray(numeric_observations(episode_data["obs"]), dtype=np.float64)
    if obs.ndim == 1:
        obs = obs[:, None]
    elif obs.ndim > 2:
        obs = obs.reshape(obs.shape[0], -1)

    actions = np.asarray(episode_data["actions"], dtype=np.float64)
    if actions.ndim == 1:
        actions = actions[:, None]
    elif actions.ndim > 2:
        actions = actions.reshape(actions.shape[0], -1)

    rewards = np.asarray(episode_data["rewards"], dtype=np.float64).reshape(-1)
    dones = np.asarray(episode_data["dones"], dtype=bool).reshape(-1)

    n_steps = len(obs)
    episode_indices: list[int] = []
    step_in_episode = np.zeros(n_steps, dtype=np.float64)
    episode_progress = np.zeros(n_steps, dtype=np.float64)

    curr_ep = 0
    ep_start = 0
    for i in range(n_steps):
        episode_indices.append(curr_ep)
        if dones[i] or i == n_steps - 1:
            ep_len = max(1, i - ep_start + 1)
            for j in range(ep_start, i + 1):
                step_in_episode[j] = float(j - ep_start)
                episode_progress[j] = float(j - ep_start) / float(max(1, ep_len - 1))
            curr_ep += 1
            ep_start = i + 1

    robotics = is_robotics_env(env_id) and obs.shape[1] >= 7
    features: dict[str, np.ndarray] = {}
    physical_units = False

    if robotics:
        if _looks_like_raw_metaworld_obs(obs):
            arm_xyz = obs[:, 0:3]
            gripper_open = obs[:, 3]
            puck_xyz = obs[:, 4:7]
            goal_xyz = obs[:, 36:39] if obs.shape[1] >= 39 else np.tile(METAWORLD_SWEEP_INTO_DEFAULT_GOAL, (n_steps, 1))
            physical_units = True
        else:
            fk = _reconstruct_metaworld_kinematics_from_env_states(
                env_id=env_id,
                env_name=env_name,
                benchmark_id=int(experiment.id),
                checkpoint_step=int(checkpoint_step),
                episode_nums=episode_nums,
                expected_total_steps=n_steps,
            )
            if fk is not None and "arm_xyz" in fk:
                arm_xyz = fk["arm_xyz"]
                gripper_open = fk["gripper_open"]
                puck_xyz = fk["puck_xyz"]
                goal_xyz = fk["goal_xyz"]
                physical_units = True
            else:
                arm_xyz = obs[:, 0:3]
                gripper_open = fk["gripper_open"] if fk is not None and "gripper_open" in fk else obs[:, 3]
                puck_xyz = fk["puck_xyz"] if fk is not None and "puck_xyz" in fk else obs[:, 4:7]
                goal_xyz = (
                    fk["goal_xyz"]
                    if fk is not None and "goal_xyz" in fk
                    else (obs[:, 36:39] if obs.shape[1] >= 39 else np.zeros((n_steps, 3)))
                )
                physical_units = False

        # Per-episode arm step displacement speed
        arm_speed = np.zeros(n_steps, dtype=np.float64)
        for i in range(1, n_steps):
            if episode_indices[i] == episode_indices[i - 1]:
                arm_speed[i] = float(np.linalg.norm(arm_xyz[i] - arm_xyz[i - 1]))
            else:
                arm_speed[i] = 0.0

        arm_to_puck_dist = np.linalg.norm(arm_xyz - puck_xyz, axis=1)
        puck_to_goal_dist = np.linalg.norm(puck_xyz - goal_xyz, axis=1)

        act_padded = np.zeros((n_steps, 4), dtype=np.float64)
        act_cols = min(4, actions.shape[1])
        act_padded[:, :act_cols] = actions[:, :act_cols]

        features = {
            "arm_x": arm_xyz[:, 0],
            "arm_y": arm_xyz[:, 1],
            "arm_z": arm_xyz[:, 2],
            "gripper_open": gripper_open,
            "arm_speed": arm_speed,
            "arm_to_puck_dist": arm_to_puck_dist,
            "puck_to_goal_dist": puck_to_goal_dist,
            "puck_x": puck_xyz[:, 0],
            "puck_y": puck_xyz[:, 1],
            "puck_z": puck_xyz[:, 2],
            "action_dx": act_padded[:, 0],
            "action_dy": act_padded[:, 1],
            "action_dz": act_padded[:, 2],
            "action_gripper": act_padded[:, 3],
            "action_magnitude": np.linalg.norm(actions, axis=1),
            "env_reward": rewards,
            "step": step_in_episode,
            "episode_progress": episode_progress,
        }
        state_vec_matrix = np.column_stack(
            [
                arm_xyz[:, 0],
                arm_xyz[:, 1],
                arm_xyz[:, 2],
                gripper_open,
                puck_xyz[:, 0],
                puck_xyz[:, 1],
                puck_xyz[:, 2],
                arm_to_puck_dist,
                puck_to_goal_dist,
            ]
        )
        feature_specs = _build_robotics_feature_specs(physical_units)
    else:
        features = {
            "env_reward": rewards,
            "action_magnitude": np.linalg.norm(actions, axis=1),
            "step": step_in_episode,
            "episode_progress": episode_progress,
        }
        for d in range(min(actions.shape[1], 6)):
            features[f"action_{d}"] = actions[:, d]
        for d in range(min(obs.shape[1], 8)):
            features[f"obs_{d}"] = obs[:, d]
        state_vec_matrix = obs[:, : min(obs.shape[1], 16)]
        feature_specs = _build_general_feature_specs(obs.shape[1], actions.shape[1])

    # Standardize state_vec_matrix so Euclidean similarity across dimensions is scale-balanced
    col_med = np.nanmedian(state_vec_matrix, axis=0)
    col_std = np.nanstd(state_vec_matrix, axis=0)
    col_std = np.where(col_std < 1e-6, 1.0, col_std)
    standardized_state_vecs = np.round((state_vec_matrix - col_med) / col_std, 4)

    feature_stats = {key: _compute_feature_stats(arr) for key, arr in features.items()}
    serialized_features = {key: np.round(arr, 5).tolist() for key, arr in features.items()}

    payload = {
        "env_id": env_id,
        "is_robotics": robotics,
        "physical_units": physical_units,
        "total_states": n_steps,
        "episode_nums": episode_nums,
        "episode_indices": episode_indices,
        "features": serialized_features,
        "feature_specs": feature_specs,
        "feature_stats": feature_stats,
        "state_vectors": standardized_state_vecs.tolist(),
        "action_vectors": np.round(actions, 4).tolist(),
    }

    if len(_QUERY_CONTEXT_CACHE) >= _MAX_CACHE_ENTRIES:
        oldest_key = next(iter(_QUERY_CONTEXT_CACHE))
        _QUERY_CONTEXT_CACHE.pop(oldest_key, None)
    _QUERY_CONTEXT_CACHE[cache_key] = payload
    return payload


# ==============================================================================
# Deterministic Natural-Language Parser & Structured AST Evaluator
# ==============================================================================


def parse_natural_query(query_text: str, is_robotics: bool = True, physical_units: bool = True) -> dict[str, Any]:
    """
     deterministically translate free-form natural language or semi-structured query
    strings into a transparent StructuredQueryAST dictionary.
    """
    raw = (query_text or "").strip()
    lower = raw.lower()

    target = "states"
    trajectory_agg = "any_step"
    if re.search(r"\b(trajector(?:y|ies)|episodes?)\b", lower):
        target = "trajectories"
        if re.search(r"\b(end(?:s|ing)?|final|finish(?:es|ing)?)\b", lower):
            trajectory_agg = "final_step"
        elif re.search(r"\b(most|majority|mostly|at least 25%|sustained)\b", lower):
            trajectory_agg = "at_least_25pct"
        elif re.search(r"\b(average|avg|mean|total)\b", lower):
            trajectory_agg = "episode_mean"
    elif re.search(r"\b(states?\s+with\s+actions?|state[- ]actions?|transitions?)\b", lower):
        target = "transitions"

    combinator = "or" if re.search(r"\s+or\s+", lower) and not re.search(r"\s+and\s+", lower) else "and"

    # Strip leading target boilerplate ("all states where", "trajectories with", etc.)
    cleaned = re.sub(
        r"^(?:find\s+|show\s+|select\s+|get\s+)?(?:all\s+)?"
        r"(?:states?\s+with\s+actions?|state[- ]actions?|transitions?|trajector(?:y|ies)|episodes?|states?)"
        r"(?:\s+(?:where|with|having|that\s+have|in\s+which|ending\s+with))?\s*",
        "",
        lower,
    ).strip()

    split_pattern = r"\s+(?:and|or)\s+|,\s*(?=[a-z])"
    segments = [seg.strip() for seg in re.split(split_pattern, cleaned) if seg.strip()]
    if not segments:
        segments = [lower]

    clauses: list[dict[str, Any]] = []
    saw_action_phrase = False

    for seg in segments:
        parsed = _parse_single_segment(seg, is_robotics=is_robotics, physical_units=physical_units)
        if parsed:
            for c in parsed:
                if str(c.get("field", "")).startswith("action"):
                    saw_action_phrase = True
                clauses.append(c)

    if not clauses:
        clauses.append(
            {
                "field": "predicted_reward",
                "operator": "above",
                "reference": "median",
                "value": 0.0,
                "quantile": 0.20,
            }
        )

    if saw_action_phrase and target == "states" and "state" not in lower.split()[:2]:
        target = "transitions"

    return {
        "target": target,
        "combinator": combinator,
        "trajectory_agg": trajectory_agg,
        "clauses": clauses,
    }


def _parse_reference(ref_str: str) -> tuple[str, float]:
    s = ref_str.strip().lower()
    if re.search(r"\b(selected|current|clicked|anchor)\b", s):
        return "selected_state", 0.0
    if re.search(r"\bmedian\b", s):
        return "median", 0.0
    if re.search(r"\b(mean|average|avg)\b", s):
        return "mean", 0.0
    if re.search(r"\b(initial|start|first|beginning)\b", s):
        return "initial_state", 0.0
    if re.search(r"\b(goal|best|target|optimal)\b", s):
        return "goal_state", 0.0
    if re.search(r"\b(p75|75th|top\s*25%|upper\s*quartile)\b", s):
        return "p75", 0.0
    if re.search(r"\b(p25|25th|bottom\s*25%|lower\s*quartile)\b", s):
        return "p25", 0.0
    num_match = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", s)
    if num_match:
        return "value", float(num_match.group(0))
    return "median", 0.0


_FIELD_SYNONYMS: list[tuple[str, str]] = [
    (r"\b(predicted\s+reward|reward\s+prediction)\b", "predicted_reward"),
    (r"\b(env(?:ironment)?\s+reward|true\s+reward)\b", "env_reward"),
    (r"\brewards?\b", "predicted_reward"),
    (r"\buncertaint(?:y|ies)\b", "uncertainty"),
    (r"\b(divergence|decision\s+fork)\b", "divergence"),
    (r"\b(gripper[- ]to[- ]puck|arm[- ]to[- ]puck|distance\s+to\s+(?:puck|object))\b", "arm_to_puck_dist"),
    (r"\b(puck[- ]to[- ]goal|distance\s+to\s+(?:goal|hole))\b", "puck_to_goal_dist"),
    (r"\b(arm\s*x|tcp\s*x|hand\s*x)\b", "arm_x"),
    (r"\b(arm\s*y|tcp\s*y|hand\s*y|reach\s+depth)\b", "arm_y"),
    (r"\b(arm\s*z|tcp\s*z|hand\s*z|arm\s+height|gripper\s+height)\b", "arm_z"),
    (r"\b(gripper|claw)\b", "gripper_open"),
    (r"\b(arm\s+speed|hand\s+speed|speed|velocity)\b", "arm_speed"),
    (r"\b(puck\s*x|object\s*x)\b", "puck_x"),
    (r"\b(puck\s*y|object\s*y)\b", "puck_y"),
    (r"\b(puck\s*z|object\s*z|puck\s+height)\b", "puck_z"),
    (r"\b(action\s+magnitude|action\s+norm|effort)\b", "action_magnitude"),
    (r"\b(action\s*dx|action\s*x)\b", "action_dx"),
    (r"\b(action\s*dy|action\s*y)\b", "action_dy"),
    (r"\b(action\s*dz|action\s*z)\b", "action_dz"),
    (r"\bactions?\b", "action"),
    (r"\bstates?\b", "state"),
    (r"\bsteps?\b", "step"),
]


def _parse_single_segment(seg: str, is_robotics: bool, physical_units: bool) -> list[dict[str, Any]]:
    s = seg.strip().lower()
    if not s:
        return []

    # 1. Robotics spatial & kinematic natural-language phrases
    if is_robotics:
        # Puck / object spatial phrases (check before arm left/right so "puck on the left" maps to puck_x)
        if re.search(r"\b(puck|object|block)\b.*\b(in\s+hole|near\s+goal|at\s+goal|reaches?\s+goal|swept|goal)\b", s) or re.search(
            r"\b(reaches?\s+goal|task\s+solved|in\s+the\s+hole)\b", s
        ):
            return [
                {
                    "field": "puck_to_goal_dist",
                    "operator": "below",
                    "reference": "value" if physical_units else "p25",
                    "value": 0.08,
                    "quantile": 0.20,
                }
            ]
        if re.search(r"\b(puck|object|block)\b.*\bleft\b", s):
            return [
                {
                    "field": "puck_x",
                    "operator": "below",
                    "reference": "value" if physical_units else "median",
                    "value": -0.02,
                    "quantile": 0.20,
                }
            ]
        if re.search(r"\b(puck|object|block)\b.*\bright\b", s):
            return [
                {
                    "field": "puck_x",
                    "operator": "above",
                    "reference": "value" if physical_units else "median",
                    "value": 0.02,
                    "quantile": 0.20,
                }
            ]

        # Action motion phrases ("moving left", "pushing forward", "closing gripper", etc.)
        if re.search(r"\b(moving|action|pushing|pulling|going)\s+left\b", s):
            return [{"field": "action_dx", "operator": "below", "reference": "value", "value": -0.25, "quantile": 0.20}]
        if re.search(r"\b(moving|action|pushing|pulling|going)\s+right\b", s):
            return [{"field": "action_dx", "operator": "above", "reference": "value", "value": 0.25, "quantile": 0.20}]
        if re.search(r"\b(moving|action|pushing|reaching)\s+(forward|ahead)\b", s):
            return [{"field": "action_dy", "operator": "above", "reference": "value", "value": 0.25, "quantile": 0.20}]
        if re.search(r"\b(moving|action|pulling|retracting)\s+(back|backward)\b", s):
            return [{"field": "action_dy", "operator": "below", "reference": "value", "value": -0.25, "quantile": 0.20}]
        if re.search(r"\b(moving\s+up|lifting|raising)\b", s):
            return [{"field": "action_dz", "operator": "above", "reference": "value", "value": 0.25, "quantile": 0.20}]
        if re.search(r"\b(moving\s+down|lowering|descending)\b", s):
            return [{"field": "action_dz", "operator": "below", "reference": "value", "value": -0.25, "quantile": 0.20}]
        if re.search(r"\bclosing\s+(?:the\s+)?(gripper|claw)\b", s):
            return [{"field": "action_gripper", "operator": "above", "reference": "value", "value": 0.25, "quantile": 0.20}]
        if re.search(r"\bopening\s+(?:the\s+)?(gripper|claw)\b", s):
            return [{"field": "action_gripper", "operator": "below", "reference": "value", "value": -0.25, "quantile": 0.20}]

        # Robot arm position phrases ("robot arm on the left", "arm on the right", "arm high", etc.)
        if re.search(r"\b(arm|robot|gripper|hand|end[- ]effector)?\s*(?:is\s+)?(?:on\s+the\s+|to\s+the\s+|at\s+the\s+)?left\b", s):
            return [
                {
                    "field": "arm_x",
                    "operator": "below",
                    "reference": "value" if physical_units else "median",
                    "value": -0.02,
                    "quantile": 0.20,
                }
            ]
        if re.search(r"\b(arm|robot|gripper|hand|end[- ]effector)?\s*(?:is\s+)?(?:on\s+the\s+|to\s+the\s+|at\s+the\s+)?right\b", s):
            return [
                {
                    "field": "arm_x",
                    "operator": "above",
                    "reference": "value" if physical_units else "median",
                    "value": 0.02,
                    "quantile": 0.20,
                }
            ]
        if re.search(r"\b(arm|robot|gripper|hand)\b.*\b(center(?:ed)?|middle)\b", s):
            return [
                {
                    "field": "arm_x",
                    "operator": "equal",
                    "reference": "value" if physical_units else "median",
                    "value": 0.0,
                    "quantile": 0.20,
                }
            ]
        if re.search(r"\b(gripper|claw)\s+(?:is\s+)?(closed|shut|pinching)\b|\b(grasping|holding)\b", s):
            return [
                {
                    "field": "gripper_open",
                    "operator": "below",
                    "reference": "value" if physical_units else "p25",
                    "value": 0.50,
                    "quantile": 0.20,
                }
            ]
        if re.search(r"\b(gripper|claw)\s+(?:is\s+)?open\b", s):
            return [
                {
                    "field": "gripper_open",
                    "operator": "above",
                    "reference": "value" if physical_units else "median",
                    "value": 0.75,
                    "quantile": 0.20,
                }
            ]
        if re.search(r"\b(near|close\s+to|touching|at)\s+(?:the\s+)?(puck|object|block)\b", s):
            return [
                {
                    "field": "arm_to_puck_dist",
                    "operator": "below",
                    "reference": "value" if physical_units else "p25",
                    "value": 0.10,
                    "quantile": 0.20,
                }
            ]
        if re.search(r"\bfar\s+from\s+(?:the\s+)?(puck|object|block)\b", s):
            return [
                {
                    "field": "arm_to_puck_dist",
                    "operator": "above",
                    "reference": "value" if physical_units else "p75",
                    "value": 0.20,
                    "quantile": 0.20,
                }
            ]
        if re.search(r"\b(arm|gripper|hand)\s+(?:is\s+)?(high|raised|up|elevated)\b|\babove\s+table\b", s):
            return [
                {
                    "field": "arm_z",
                    "operator": "above",
                    "reference": "value" if physical_units else "p75",
                    "value": 0.14,
                    "quantile": 0.20,
                }
            ]
        if re.search(r"\b(arm|gripper|hand)\s+(?:is\s+)?(low|down)\b|\bnear\s+table\b", s):
            return [
                {
                    "field": "arm_z",
                    "operator": "below",
                    "reference": "value" if physical_units else "p25",
                    "value": 0.105,
                    "quantile": 0.20,
                }
            ]
        if re.search(r"\b(arm|gripper|hand)\s+(?:is\s+)?(forward|far|extended)\b", s):
            return [
                {
                    "field": "arm_y",
                    "operator": "above",
                    "reference": "value" if physical_units else "p75",
                    "value": 0.68,
                    "quantile": 0.20,
                }
            ]
        if re.search(r"\b(arm|gripper|hand)\s+(?:is\s+)?(back|retracted|close\s+to\s+base)\b", s):
            return [
                {
                    "field": "arm_y",
                    "operator": "below",
                    "reference": "value" if physical_units else "p25",
                    "value": 0.55,
                    "quantile": 0.20,
                }
            ]

    # 2. Shorthand metric adjectives ("high reward", "low uncertainty", "high divergence")
    if re.search(r"\bhigh\s+uncertaint", s) or s in ("uncertain", "most uncertain"):
        return [{"field": "uncertainty", "operator": "above", "reference": "p75", "value": 0.0, "quantile": 0.25}]
    if re.search(r"\blow\s+uncertaint", s) or s in ("confident", "certain"):
        return [{"field": "uncertainty", "operator": "below", "reference": "p25", "value": 0.0, "quantile": 0.25}]
    if re.search(r"\bhigh\s+reward", s):
        return [{"field": "predicted_reward", "operator": "above", "reference": "p75", "value": 0.0, "quantile": 0.25}]
    if re.search(r"\blow\s+reward", s):
        return [{"field": "predicted_reward", "operator": "below", "reference": "p25", "value": 0.0, "quantile": 0.25}]
    if re.search(r"\b(high\s+divergence|decision\s+points?|divergent)\b", s):
        return [{"field": "divergence", "operator": "above", "reference": "value", "value": 0.28, "quantile": 0.20}]

    # 3. General structured relational expressions:
    #    "[field] [above/below/equal to/similar to/different from] [0.0 / median state / selected state]"
    op_match = re.search(
        r"^(.*?)\s*(?:is\s+|are\s+)?"
        r"(similar\s+to|close\s+to|like|near|"
        r"different\s+from|far\s+from|unlike|!=|"
        r"above|greater\s+than|more\s+than|over|>=|>|"
        r"below|less\s+than|under|<=|<|"
        r"equal\s+to|equals?|==|=|around|approximately)\s+(.+)$",
        s,
    )
    if op_match:
        lhs, op_raw, rhs = op_match.group(1).strip(), op_match.group(2).strip(), op_match.group(3).strip()
        field = "state"
        for pattern, mapped_field in _FIELD_SYNONYMS:
            if re.search(pattern, lhs):
                field = mapped_field
                break

        if re.match(r"^(similar|close|like|near)", op_raw):
            operator = "similar_to"
        elif re.match(r"^(different|far|unlike|!=)", op_raw):
            operator = "different_from"
        elif re.match(r"^(above|greater|more|over|>)", op_raw):
            operator = "above"
        elif re.match(r"^(below|less|under|<)", op_raw):
            operator = "below"
        else:
            operator = "equal"

        ref_kind, num_val = _parse_reference(rhs)
        if operator in ("similar_to", "different_from") and ref_kind == "value":
            ref_kind = "median"

        return [
            {
                "field": field,
                "operator": operator,
                "reference": ref_kind,
                "value": num_val,
                "quantile": 0.20 if operator == "similar_to" else 0.25,
            }
        ]

    # Bare "similar to median state" / "different from selected state" without explicit LHS
    bare_rel = re.search(r"^(similar\s+to|close\s+to|different\s+from|far\s+from)\s+(.+)$", s)
    if bare_rel:
        op_raw, rhs = bare_rel.group(1), bare_rel.group(2)
        operator = "similar_to" if op_raw.startswith(("similar", "close")) else "different_from"
        field = "action" if "action" in rhs else "state"
        ref_kind, num_val = _parse_reference(rhs)
        if ref_kind == "value":
            ref_kind = "median"
        return [
            {
                "field": field,
                "operator": operator,
                "reference": ref_kind,
                "value": num_val,
                "quantile": 0.20 if operator == "similar_to" else 0.25,
            }
        ]

    return []


def evaluate_query_ast(
    ast: dict[str, Any],
    context: dict[str, Any],
    predicted_rewards: list[float] | None = None,
    predicted_uncertainties: list[float] | None = None,
    divergences: list[float] | None = None,
    projection_coords: list[list[float]] | None = None,
    selected_state_index: int | None = None,
) -> dict[str, Any]:
    """
    Evaluate a StructuredQueryAST against a checkpoint query context and optional
    live frontend arrays (`predicted_rewards`, `predicted_uncertainties`, etc.).
    """
    n = int(context.get("total_states", 0))
    episode_indices = [int(x) for x in context.get("episode_indices", [])]
    if n == 0 or len(episode_indices) != n:
        return {
            "target": ast.get("target", "states"),
            "matched_state_indices": [],
            "matched_episode_indices": [],
            "episode_match_counts": {},
            "total_states": n,
            "total_episodes": 0,
        }

    features: dict[str, np.ndarray] = {
        k: np.asarray(v, dtype=np.float64) for k, v in context.get("features", {}).items()
    }
    if predicted_rewards and len(predicted_rewards) == n:
        features["predicted_reward"] = np.asarray(predicted_rewards, dtype=np.float64)
    elif "env_reward" in features:
        features["predicted_reward"] = features["env_reward"]

    if predicted_uncertainties and len(predicted_uncertainties) == n:
        features["uncertainty"] = np.asarray(predicted_uncertainties, dtype=np.float64)
    else:
        features["uncertainty"] = np.zeros(n, dtype=np.float64)

    if divergences and len(divergences) == n:
        features["divergence"] = np.asarray(divergences, dtype=np.float64)
    else:
        features["divergence"] = np.zeros(n, dtype=np.float64)

    state_vecs = np.asarray(context.get("state_vectors", []), dtype=np.float64)
    action_vecs = np.asarray(context.get("action_vectors", []), dtype=np.float64)
    proj_vecs = (
        np.asarray(projection_coords, dtype=np.float64)
        if projection_coords and len(projection_coords) == n
        else np.zeros((n, 2), dtype=np.float64)
    )

    step_arr = features.get("step", np.zeros(n, dtype=np.float64))
    reward_arr = features.get("predicted_reward", features.get("env_reward", np.zeros(n, dtype=np.float64)))

    clauses = ast.get("clauses") or []
    combinator = str(ast.get("combinator", "and")).lower()
    target = str(ast.get("target", "states")).lower()
    trajectory_agg = str(ast.get("trajectory_agg", "any_step")).lower()

    # Special case: episode_mean aggregation evaluates scalar clauses on episode means
    unique_episodes = sorted(set(episode_indices))
    ep_to_indices: dict[int, list[int]] = {ep: [] for ep in unique_episodes}
    for idx, ep in enumerate(episode_indices):
        ep_to_indices[ep].append(idx)

    clause_masks: list[np.ndarray] = []
    for clause in clauses:
        mask = _evaluate_clause_mask(
            clause=clause,
            n=n,
            features=features,
            state_vecs=state_vecs,
            action_vecs=action_vecs,
            proj_vecs=proj_vecs,
            step_arr=step_arr,
            reward_arr=reward_arr,
            selected_state_index=selected_state_index,
            ep_to_indices=ep_to_indices if target == "trajectories" and trajectory_agg == "episode_mean" else None,
        )
        clause_masks.append(mask)

    if not clause_masks:
        combined_mask = np.ones(n, dtype=bool)
    elif combinator == "or":
        combined_mask = np.logical_or.reduce(clause_masks)
    else:
        combined_mask = np.logical_and.reduce(clause_masks)

    # For transitions ("states with actions"), exclude terminal steps that have no outgoing edge if needed,
    # though every step in RLHFBlender episodes has a recorded action `a_t`.
    matched_episode_indices: list[int] = []
    episode_match_counts: dict[str, int] = {}

    if target == "trajectories":
        final_mask = np.zeros(n, dtype=bool)
        for ep in unique_episodes:
            idxs = ep_to_indices[ep]
            if not idxs:
                continue
            step_matches = int(np.sum(combined_mask[idxs]))
            is_ep_match = False
            if trajectory_agg == "final_step":
                is_ep_match = bool(combined_mask[idxs[-1]])
            elif trajectory_agg == "at_least_25pct":
                is_ep_match = (step_matches / len(idxs)) >= 0.25
            else:
                # any_step or episode_mean (already broadcast across episode steps)
                is_ep_match = step_matches > 0

            episode_match_counts[str(ep)] = step_matches if is_ep_match else 0
            if is_ep_match:
                matched_episode_indices.append(ep)
                final_mask[idxs] = True
        matched_state_indices = np.flatnonzero(final_mask).astype(int).tolist()
    else:
        matched_state_indices = np.flatnonzero(combined_mask).astype(int).tolist()
        for ep in unique_episodes:
            idxs = ep_to_indices[ep]
            cnt = int(np.sum(combined_mask[idxs]))
            episode_match_counts[str(ep)] = cnt
            if cnt > 0:
                matched_episode_indices.append(ep)

    return {
        "target": target,
        "matched_state_indices": matched_state_indices,
        "matched_episode_indices": matched_episode_indices,
        "episode_match_counts": episode_match_counts,
        "total_states": n,
        "total_episodes": len(unique_episodes),
    }


def _resolve_vector_anchor(
    mat: np.ndarray,
    reference: str,
    step_arr: np.ndarray,
    reward_arr: np.ndarray,
    selected_state_index: int | None,
) -> np.ndarray:
    if reference == "selected_state" and selected_state_index is not None and 0 <= selected_state_index < len(mat):
        return mat[selected_state_index]
    if reference == "mean":
        return np.nanmean(mat, axis=0)
    if reference == "initial_state":
        init_mask = step_arr == 0
        if np.any(init_mask):
            return np.nanmedian(mat[init_mask], axis=0)
    if reference == "goal_state":
        thresh = np.nanpercentile(reward_arr, 95)
        goal_mask = reward_arr >= thresh
        if np.any(goal_mask):
            return np.nanmedian(mat[goal_mask], axis=0)
    return np.nanmedian(mat, axis=0)


def _resolve_scalar_anchor(
    arr: np.ndarray,
    reference: str,
    value: float,
    step_arr: np.ndarray,
    reward_arr: np.ndarray,
    selected_state_index: int | None,
) -> float:
    if reference == "value":
        return float(value)
    if reference == "selected_state" and selected_state_index is not None and 0 <= selected_state_index < len(arr):
        return float(arr[selected_state_index])
    if reference == "mean":
        return float(np.nanmean(arr))
    if reference == "p75":
        return float(np.nanpercentile(arr, 75))
    if reference == "p25":
        return float(np.nanpercentile(arr, 25))
    if reference == "initial_state":
        init_mask = step_arr == 0
        if np.any(init_mask):
            return float(np.nanmedian(arr[init_mask]))
    if reference == "goal_state":
        thresh = np.nanpercentile(reward_arr, 95)
        goal_mask = reward_arr >= thresh
        if np.any(goal_mask):
            return float(np.nanmedian(arr[goal_mask]))
    return float(np.nanmedian(arr))


def _evaluate_clause_mask(
    clause: dict[str, Any],
    n: int,
    features: dict[str, np.ndarray],
    state_vecs: np.ndarray,
    action_vecs: np.ndarray,
    proj_vecs: np.ndarray,
    step_arr: np.ndarray,
    reward_arr: np.ndarray,
    selected_state_index: int | None,
    ep_to_indices: dict[int, list[int]] | None = None,
) -> np.ndarray:
    field = str(clause.get("field", "state"))
    operator = str(clause.get("operator", "above"))
    reference = str(clause.get("reference", "median"))
    value = float(clause.get("value", 0.0) or 0.0)
    quantile = float(clause.get("quantile", 0.20) or 0.20)
    quantile = max(0.02, min(0.80, quantile))

    is_vector_field = field in ("state", "action", "projection_2d")
    if is_vector_field or operator in ("similar_to", "different_from"):
        if field == "action" and len(action_vecs) == n:
            mat = action_vecs
        elif field == "projection_2d" and len(proj_vecs) == n:
            mat = proj_vecs
        elif field in features:
            mat = features[field][:, None]
        elif len(state_vecs) == n:
            mat = state_vecs
        else:
            return np.zeros(n, dtype=bool)

        anchor = _resolve_vector_anchor(mat, reference, step_arr, reward_arr, selected_state_index)
        dists = np.linalg.norm(mat - anchor[None, :], axis=1)

        if operator == "different_from":
            cutoff = float(np.nanpercentile(dists, (1.0 - quantile) * 100.0))
            return dists >= cutoff
        else:
            # Default vector operator (`similar_to` / `equal` / `below`) selects closest quantile
            cutoff = float(np.nanpercentile(dists, quantile * 100.0))
            return dists <= cutoff

    arr = features.get(field)
    if arr is None:
        return np.zeros(n, dtype=bool)

    eval_arr = arr
    if ep_to_indices is not None:
        eval_arr = np.copy(arr)
        for idxs in ep_to_indices.values():
            if idxs:
                eval_arr[idxs] = float(np.nanmean(arr[idxs]))

    target_val = _resolve_scalar_anchor(eval_arr, reference, value, step_arr, reward_arr, selected_state_index)

    if operator == "above":
        return eval_arr > target_val
    if operator == "below":
        return eval_arr < target_val
    if operator == "between":
        upper = float(clause.get("value_to", target_val))
        lo, hi = min(target_val, upper), max(target_val, upper)
        return (eval_arr >= lo) & (eval_arr <= hi)
    # "equal" within 5% of empirical span (or 1e-4 minimum)
    span = float(np.nanmax(eval_arr) - np.nanmin(eval_arr))
    tol = max(1e-4, 0.05 * span)
    return np.abs(eval_arr - target_val) <= tol
