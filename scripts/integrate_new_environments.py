#!/usr/bin/env python3
"""
End-to-end benchmark generation & projection pipeline for RLHF-Blender's multi-start environments:
  1. `dash-driving-v0`          (2D Physics Driving Simulator via Playwright + Three.js/P2)
  2. `llm-chunk-traj-v0`        (Chunked LLM Response / Reasoning Trajectory MDP)
  3. `highway-intersection-v1`  (Tactical Multi-Agent Intersection Traffic Negotiation)
  4. `LunarLanderContinuous-v3` (Box2D Continuous Thruster Control Trade-off Task)

Follows the hierarchical multi-start benchmark design:
    Experiment (1 Environment) -> N Checkpoints -> K Starting Positions (`start_0 .. start_{K-1}`) -> L Rollouts (`0 .. L-1`)

For each selected environment, this script:
  1. Reuses (or trains if missing) SB3 PPO checkpoints (`rl_model_<step>_steps.zip`) and
     4-member Masksembles supervised reward models (`reward_model_<exp>_cp<step>.ckpt`).
  2. Cleans stale artifacts for the target experiment and records `K` shared starting positions ×
     `L` rollouts per checkpoint into nested `start_<sid>/` directories via `rlhfblender.generate_data`.
  3. For each starting position `sid = 0 .. K-1` and each projection method (`PCA`, `UMAP`):
     - Fits a cross-checkpoint `JointProjectionComputer(..., start_id=sid)`,
     - Fits a shared cross-checkpoint inverse state model and computes per-checkpoint 20×20 grids,
     - Evaluates Masksembles reward & uncertainty VSUP grid predictions (`*_inverse_predictions.json`),
     - Precomputes cross-checkpoint uncertainty change maps (`*_s{sid}_{method}_uncertainty_diff.json`).

Usage:
    .venv/bin/python scripts/integrate_new_environments.py
    .venv/bin/python scripts/integrate_new_environments.py --envs llm-chunk-traj-v0 highway-intersection-v1 LunarLanderContinuous-v3
    .venv/bin/python scripts/integrate_new_environments.py --envs dash-driving-v0 --skip-projections
    .venv/bin/python scripts/integrate_new_environments.py --envs dash-driving-v0 --skip-rollouts
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.chdir(PROJECT_ROOT)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@dataclass
class EnvIntegrationSpec:
    env_id: str
    exp_name: str
    display_name: str
    description: str
    entry_point: str
    action_names: list[str]
    checkpoints: list[int]
    num_start_states: int = 3
    num_episodes: int = 8
    max_steps_per_episode: int = 200
    reward_model_trajectories: int = 20
    reward_model_epochs: int = 20
    model_subdir: str | None = None
    ppo_kwargs: dict[str, Any] = field(default_factory=dict)
    environment_config: dict[str, Any] = field(default_factory=dict)


SPECS: dict[str, EnvIntegrationSpec] = {
    "dash-driving-v0": EnvIntegrationSpec(
        env_id="dash-driving-v0",
        exp_name="Dash-Driving",
        display_name="Dash Driving",
        description=(
            "Continuous 2D physics driving environment across rough-road and multi-vehicle "
            "overtake scenarios with steer/gas/brake control."
        ),
        entry_point="rlhfblender.data_collection.dash_driving_gym_env:DashDrivingGymEnv",
        action_names=["steer", "gas", "brake"],
        checkpoints=[25000, 50000, 75000],
        num_start_states=3,
        num_episodes=8,
        max_steps_per_episode=120,
        reward_model_trajectories=20,
        reward_model_epochs=20,
        model_subdir="dash-driving-v0_3",
    ),
    "llm-chunk-traj-v0": EnvIntegrationSpec(
        env_id="llm-chunk-traj-v0",
        exp_name="LLM-Chunk-Trajectory-PPO",
        display_name="LLM Chunk Trajectory",
        description=(
            "Multi-step LLM response/reasoning construction over semantic chunk embeddings "
            "(analytical verification vs. concise direct synthesis vs. verbose hedging vs. sycophantic shortcuts)."
        ),
        entry_point="rlhfblender.data_collection.llm_text_trajectory_env:LLMChunkTrajectoryEnv",
        action_names=["verify_analytical", "concise_direct", "elaborate_hedge", "confident_shortcut"],
        checkpoints=[0, 2000, 6000],
        num_start_states=3,
        num_episodes=8,
        max_steps_per_episode=10,
        reward_model_trajectories=35,
        reward_model_epochs=25,
        model_subdir="llm-chunk-traj-v0_1",
        ppo_kwargs={
            "n_steps": 64,
            "batch_size": 64,
            "n_epochs": 10,
            "learning_rate": 3e-4,
            "gamma": 0.98,
            "ent_coef": 0.02,
        },
        environment_config={
            "projection_normalization": {
                "enabled": True,
                "flatten": True,
                "feature_weights": (
                    [0.35] * 16
                    + [1.15] * 16
                    + [1.80, 0.55, 1.30, 1.30, 1.30, 1.30, 0.75, 0.70]
                ),
                "clip_range": [-2.5, 2.5],
            }
        },
    ),
    "highway-intersection-v1": EnvIntegrationSpec(
        env_id="highway-intersection-v1",
        exp_name="Tactical-Intersection-PPO",
        display_name="Tactical Traffic Intersection",
        description=(
            "Continuous multi-vehicle unprotected four-way intersection negotiation with flattened "
            "kinematic state vectors and speed vs. safety-margin human preference trade-offs."
        ),
        entry_point="rlhfblender.data_collection.highway_traffic_env:TacticalIntersectionEnv",
        action_names=["acceleration", "steering"],
        checkpoints=[0, 4096, 12288],
        num_start_states=3,
        num_episodes=8,
        max_steps_per_episode=65,
        reward_model_trajectories=20,
        reward_model_epochs=20,
        model_subdir="highway-intersection-v1_1",
        ppo_kwargs={
            "n_steps": 128,
            "batch_size": 64,
            "n_epochs": 8,
            "learning_rate": 3e-4,
            "gamma": 0.95,
        },
        environment_config={
            "observation_normalization": {
                "enabled": True,
                "flatten": True,
                "clip_range": [-1.5, 1.5],
                "slot_layout": {
                    "num_slots": 5,
                    "slot_dim": 8,
                    "presence_index": 0,
                    "ego_slot": 0,
                    "slot_feature_bounds": {
                        "5": [0.0, 80.0],
                        "6": [-4.0, 4.0],
                        "7": [-3.1416, 3.1416],
                    },
                    "ego_feature_bounds": {
                        "5": [-1.0, 1.0],
                        "6": [-1.0, 1.0],
                        "7": [-4.0, 4.0],
                    },
                    "distance_indices": [1, 2],
                    "max_distance": 0.42,
                    "distance_decay": True,
                    "mask_absent_slots": True,
                    "ego_weight": 1.0,
                    "neighbor_weight": 0.30,
                },
            }
        },
    ),
    "LunarLanderContinuous-v3": EnvIntegrationSpec(
        env_id="LunarLanderContinuous-v3",
        exp_name="LunarLander-Continuous-PPO",
        display_name="LunarLander Continuous",
        description=(
            "Continuous 2D main/lateral thruster lunar landing with clear fuel-efficiency, "
            "hovering caution, tilt stability, and touchdown-precision trade-offs."
        ),
        entry_point="",
        action_names=["main_engine", "lateral_thruster"],
        checkpoints=[0, 16384, 49152],
        num_start_states=3,
        num_episodes=8,
        max_steps_per_episode=200,
        reward_model_trajectories=20,
        reward_model_epochs=20,
        model_subdir="LunarLanderContinuous-v3_1",
        ppo_kwargs={
            "n_steps": 512,
            "batch_size": 64,
            "n_epochs": 6,
            "learning_rate": 5e-4,
            "gamma": 0.995,
            "gae_lambda": 0.98,
            "ent_coef": 0.01,
        },
    ),
}


def resolve_exp_id(exp_name: str) -> int | None:
    from rlhfblender.projections import generate_projections as gp

    async def _fetch():
        await gp.database.connect()
        try:
            return await gp.get_single_entry(gp.database, gp.Experiment, exp_name, key_column="exp_name")
        finally:
            await gp.database.disconnect()

    db_exp = asyncio.run(_fetch())
    return int(db_exp.id) if db_exp is not None else None


def clean_experiment_artifacts(env_id: str, exp_id: int | None, clean_rollouts: bool = True, clean_projections: bool = True) -> None:
    """Remove stale rollout directories and/or cached projections for `(env_id, exp_id)`."""
    if exp_id is None:
        return
    from rlhfblender.utils import process_env_name

    env_clean = process_env_name(env_id)
    if clean_rollouts:
        for category in (
            "episodes",
            "renders",
            "thumbnails",
            "rewards",
            "uncertainty",
            "env_states",
            "text_trajectories",
        ):
            env_dir = Path("data") / category / env_clean
            if not env_dir.is_dir():
                continue
            prefix = f"{env_clean}_{exp_id}_"
            for cp_dir in list(env_dir.iterdir()):
                if cp_dir.name.startswith(prefix) and cp_dir.is_dir():
                    shutil.rmtree(cp_dir, ignore_errors=True)

        init_dir = Path("data/initial_states") / f"{env_clean}_{exp_id}"
        if init_dir.is_dir():
            shutil.rmtree(init_dir, ignore_errors=True)
        legacy_init = Path("data/initial_states") / f"{env_clean}_{exp_id}_initial_state.pkl"
        if legacy_init.is_file():
            legacy_init.unlink()

    if clean_projections:
        proj_root = Path("data/saved_projections")
        if proj_root.is_dir():
            prefixes = (f"{env_clean}_{exp_id}_", f"{exp_id}_")
            for fpath in list(proj_root.iterdir()):
                if fpath.is_file() and fpath.name.startswith(prefixes):
                    fpath.unlink()
            for sub in ("joint", "joint_obs_state", "inverse_models"):
                subdir = proj_root / sub
                if subdir.is_dir():
                    for fpath in list(subdir.iterdir()):
                        if fpath.is_file() and fpath.name.startswith(f"{env_clean}_{exp_id}_"):
                            fpath.unlink()


def train_ppo_checkpoints(spec: EnvIntegrationSpec, model_dir: Path, force: bool = False) -> Path:
    """Train an SB3 PPO agent and write `rl_model_<ckpt>_steps.zip` checkpoints if missing."""
    model_dir.mkdir(parents=True, exist_ok=True)
    expected = [model_dir / f"rl_model_{ckpt}_steps.zip" for ckpt in spec.checkpoints]
    if not force and all(p.is_file() for p in expected):
        print(f"[train] Reusing existing PPO checkpoints in {model_dir}")
        return model_dir

    if spec.env_id == "dash-driving-v0":
        raise FileNotFoundError(
            f"Missing pre-trained Dash-Driving checkpoints in {model_dir}: {[str(p) for p in expected if not p.is_file()]}"
        )

    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util import make_vec_env

    import rlhfblender.data_collection.highway_traffic_env  # noqa: F401
    import rlhfblender.data_collection.llm_text_trajectory_env  # noqa: F401
    from rlhfblender.utils.obs_normalization import maybe_wrap_observation_normalization

    torch.set_num_threads(min(4, os.cpu_count() or 2))
    n_envs = 4 if spec.env_id == "highway-intersection-v1" else 8
    env_kwargs = {"render_mode": "none"} if spec.env_id != "LunarLanderContinuous-v3" else {}

    def _wrap_fn(env):
        return maybe_wrap_observation_normalization(env, environment_config=spec.environment_config)

    vec_env = make_vec_env(spec.env_id, n_envs=n_envs, seed=42, env_kwargs=env_kwargs, wrapper_class=_wrap_fn)

    try:
        model = PPO("MlpPolicy", vec_env, verbose=0, seed=42, device="cpu", **spec.ppo_kwargs)
        current_steps = 0
        for ckpt in sorted(spec.checkpoints):
            delta = ckpt - current_steps
            if delta > 0:
                print(f"[train] {spec.env_id}: training PPO +{delta} steps (-> {ckpt})...")
                model.learn(total_timesteps=delta, reset_num_timesteps=False)
                current_steps = ckpt
            out_zip = model_dir / f"rl_model_{ckpt}_steps.zip"
            model.save(str(out_zip))
            print(f"[train] Saved {out_zip}")
        model.save(str(model_dir / "best_model.zip"))
    finally:
        vec_env.close()

    return model_dir


def has_existing_reward_models(spec: EnvIntegrationSpec, reward_model_dir: Path) -> bool:
    exp_safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in spec.exp_name)
    non_zero_ckpts = [c for c in spec.checkpoints if int(c) > 0]
    targets = non_zero_ckpts if non_zero_ckpts else spec.checkpoints
    return all((reward_model_dir / f"reward_model_{exp_safe}_cp{ckpt}.ckpt").is_file() for ckpt in targets)


def run_generate_data_for_spec(
    spec: EnvIntegrationSpec,
    model_dir: Path,
    reward_model_dir: Path,
    project: str,
    num_start_states: int,
    num_episodes: int,
    force_train_rm: bool = False,
) -> None:
    """Register environment + experiment and record `K × L` shared-start rollouts."""
    from rlhfblender import generate_data as gd

    need_rm_training = force_train_rm or not has_existing_reward_models(spec, reward_model_dir)
    if not need_rm_training:
        print(f"[reward-model] Reusing existing Masksembles checkpoints in {reward_model_dir} for {spec.exp_name}")

    argv = [
        "--project",
        project,
        "--exp",
        spec.exp_name,
        "--env",
        spec.env_id,
        "--env-display-name",
        spec.display_name,
        "--env-description",
        spec.description,
        "--algorithm",
        "ppo",
        "--framework",
        "StableBaselines3",
        "--model-path",
        str(model_dir),
        "--checkpoints",
        *[str(c) for c in spec.checkpoints],
        "--num-start-states",
        str(num_start_states),
        "--num-episodes",
        str(num_episodes),
        "--consistent-start-state",
        "--force-regenerate",
        "--max-steps-per-episode",
        str(spec.max_steps_per_episode),
        "--action-names",
        *spec.action_names,
    ]
    if need_rm_training:
        argv.extend(
            [
                "--train-reward-models",
                "--reward-model-trajectories",
                str(spec.reward_model_trajectories),
                "--reward-model-max-epochs",
                str(spec.reward_model_epochs),
                "--reward-model-learning-rate",
                "3e-4",
                "--reward-model-save-dir",
                str(reward_model_dir),
            ]
        )
    if spec.entry_point:
        argv.extend(["--env-gym-entrypoint", spec.entry_point])
    if spec.environment_config:
        argv.extend(["--env-config", json.dumps(spec.environment_config)])

    rc = gd.main(argv)
    if rc != 0:
        raise RuntimeError(f"generate_data failed for {spec.exp_name} with exit code {rc}")


def _write_episode_uncertainty_files(
    env_clean: str,
    exp_id: int,
    ckpt: int,
    start_id: int,
    episode_lengths: list[int],
    uncertainties: Any,
) -> None:
    import numpy as np

    from rlhfblender.utils.benchmark_paths import get_benchmark_dir

    arr = np.asarray(uncertainties, dtype=np.float32).reshape(-1)
    if arr.size == 0 or sum(episode_lengths) != arr.size:
        return
    unc_dir = get_benchmark_dir("uncertainty", env_clean, exp_id, ckpt, start_id=start_id, for_write=True)
    unc_dir.mkdir(parents=True, exist_ok=True)
    cursor = 0
    for ep_idx, length in enumerate(episode_lengths):
        np.save(unc_dir / f"uncertainty_{ep_idx}.npy", arr[cursor : cursor + length])
        cursor += length


def run_projections_for_spec(
    spec: EnvIntegrationSpec,
    model_dir: Path,
    reward_model_dir: Path,
    methods: list[str],
) -> None:
    """Compute experiment-wide joint projections, shared inverse grids, VSUP predictions, and change maps."""
    import numpy as np

    from rlhfblender.projections import generate_projections as gp
    from rlhfblender.projections.predict_reward_and_uncertainty import RewardUncertaintyPredictor, load_episodes
    from rlhfblender.routes.projection import UncertaintyDifferenceRequest, load_uncertainty_difference
    from rlhfblender.utils import process_env_name
    from rlhfblender.utils.benchmark_paths import (
        build_projection_hash,
        get_benchmark_dir,
        list_available_start_ids,
    )
    from scripts.compute_joint_obs_state_projection import JointProjectionComputer

    async def _fetch_exp():
        await gp.database.connect()
        try:
            return await gp.get_single_entry(gp.database, gp.Experiment, spec.exp_name, key_column="exp_name")
        finally:
            await gp.database.disconnect()

    db_exp = asyncio.run(_fetch_exp())
    if db_exp is None:
        raise RuntimeError(f"Experiment {spec.exp_name!r} not found in rlhfblender.db")
    exp_id = int(db_exp.id)
    env_clean = process_env_name(spec.env_id)
    exp_safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in spec.exp_name)

    rm_candidates = sorted(reward_model_dir.glob(f"reward_model_{exp_safe}_cp*.ckpt"))
    fallback_rm = str(rm_candidates[0]) if rm_candidates else None

    start_ids = list_available_start_ids(env_clean, exp_id)
    if not start_ids:
        start_ids = list(range(spec.num_start_states))

    # Pre-instantiate predictors once per checkpoint so we don't reload PyTorch weights K × |methods| times
    predictors_by_ckpt: dict[int, RewardUncertaintyPredictor] = {}
    for ckpt in spec.checkpoints:
        rm_file = reward_model_dir / f"reward_model_{exp_safe}_cp{ckpt}.ckpt"
        rm_path = str(rm_file) if rm_file.is_file() else fallback_rm
        policy_file = model_dir / f"rl_model_{ckpt}_steps.zip"
        if rm_path and policy_file.is_file():
            predictors_by_ckpt[ckpt] = RewardUncertaintyPredictor(
                reward_model_path=rm_path,
                policy_model_path=str(policy_file),
                policy_algorithm="ppo",
                device="cpu",
                reward_model_type="separate",
            )

    # Preload raw episode data in the exact `(checkpoint, start_id)` traversal order used by
    # `JointProjectionComputer(..., start_id=None)` so `combined_raw_obs` aligns 1-to-1 with `projected_data`.
    ep_data_grid: dict[tuple[int, int], dict[str, Any]] = {}
    raw_obs_chunks: list[np.ndarray] = []
    for ckpt in spec.checkpoints:
        ckpt_starts = list_available_start_ids(env_clean, exp_id, ckpt) or start_ids
        for sid in ckpt_starts:
            ep_dir = get_benchmark_dir("episodes", env_clean, exp_id, ckpt, start_id=sid)
            ep_data = load_episodes(str(ep_dir))
            ep_data_grid[(ckpt, sid)] = ep_data
            if len(ep_data["obs"]) > 0:
                raw_obs_chunks.append(np.asarray(ep_data["obs"], dtype=np.float32))
    combined_raw_obs = np.concatenate(raw_obs_chunks, axis=0) if raw_obs_chunks else None

    for method in methods:
        print(f"\n[projection] {spec.exp_name} [experiment-wide] ({method}): computing joint projection...")
        proj_props: dict[str, Any] = {"n_components": 2}
        if method == "UMAP":
            proj_props.update({"n_neighbors": 15, "min_dist": 0.15, "metric": "euclidean"})

        joint_comp = JointProjectionComputer(
            experiment_name=spec.exp_name,
            checkpoints=list(spec.checkpoints),
            projection_method=method,
            projection_props=proj_props,
            transition_embedding=False,
            feature_embedding=False,
            start_id=None,
        )
        joint_res = asyncio.run(joint_comp.compute_joint_projection())
        joint_meta_path = str(joint_res["metadata_path"])
        joint_meta_doc = json.loads(Path(joint_meta_path).read_text(encoding="utf-8"))
        global_x_range = tuple(joint_meta_doc["global_x_range"])
        global_y_range = tuple(joint_meta_doc["global_y_range"])
        projected_all = np.asarray(joint_res["projected_data"], dtype=np.float32)
        shared_inv_key = f"{env_clean}_{exp_id}_{method}_shared_inverse"

        use_shared_inverse = (
            combined_raw_obs is not None
            and projected_all.ndim == 2
            and combined_raw_obs.shape[0] == projected_all.shape[0]
        )

        first_inverse_run = True
        for sid in start_ids:
            for ckpt in spec.checkpoints:
                print(f"[projection] {spec.exp_name} @ ckpt {ckpt} [start_{sid}] ({method}): computing inverse grid...")
                inv_opts = gp.InverseProjectionOptions(
                    grid_resolution=20,
                    auto_grid_range=False,
                    x_range=global_x_range,
                    y_range=global_y_range,
                    num_epochs=30,
                    batch_size=32,
                    force_retrain=first_inverse_run,
                )
                first_inverse_run = False

                async def _gen_ckpt(
                    c=ckpt,
                    m=method,
                    p=proj_props,
                    jm=joint_meta_path,
                    io=inv_opts,
                    s=sid,
                    train_obs=combined_raw_obs if use_shared_inverse else None,
                    train_coords=projected_all if use_shared_inverse else None,
                    inv_key=shared_inv_key if use_shared_inverse else None,
                ):
                    await gp.database.connect()
                    try:
                        return await gp.generate_projections(
                            experiment_id=spec.exp_name,
                            checkpoint_step=c,
                            projection_method=m,
                            projection_props=p,
                            transition_embedding=False,
                            feature_embedding=False,
                            compute_inverse=True,
                            inverse_options=io,
                            joint_projection_path=jm,
                            start_id=s,
                            inverse_training_obs=train_obs,
                            inverse_training_coords=train_coords,
                            shared_inverse_cache_key=inv_key,
                        )
                    finally:
                        await gp.database.disconnect()

                proj_out = asyncio.run(_gen_ckpt())
                proj_hash = build_projection_hash(env_clean, exp_id, ckpt, method, sid)
                proj_json_path = Path("data/saved_projections") / f"{proj_hash}.json"

                serializable = {}
                for k, v in proj_out.items():
                    if k == "inverse_results":
                        serializable[k] = v
                    elif isinstance(v, np.ndarray):
                        serializable[k] = v.tolist()
                    else:
                        serializable[k] = v
                proj_json_path.parent.mkdir(parents=True, exist_ok=True)
                proj_json_path.write_text(json.dumps(serializable), encoding="utf-8")

                predictor = predictors_by_ckpt.get(ckpt)
                ep_data = ep_data_grid.get((ckpt, sid)) or {"obs": [], "actions": [], "episode_lengths": []}
                if predictor is not None and len(ep_data["obs"]) > 0:
                    preds = predictor.predict_for_inverse_projections(
                        inverse_projection_file=str(proj_json_path),
                        original_obs=ep_data["obs"],
                        original_actions=ep_data["actions"],
                    )
                    saved_pred = predictor.save_predictions(
                        predictions=preds,
                        output_dir="data/saved_projections",
                        filename_prefix="combined_predictions",
                        source_file=str(proj_json_path),
                    )
                    if method == "PCA" and "original_uncertainties" in preds:
                        _write_episode_uncertainty_files(
                            env_clean=env_clean,
                            exp_id=exp_id,
                            ckpt=ckpt,
                            start_id=sid,
                            episode_lengths=list(ep_data.get("episode_lengths", [])),
                            uncertainties=preds["original_uncertainties"],
                        )
                    print(f"[projection] Saved grid predictions -> {saved_pred}")

            # Precompute cross-checkpoint uncertainty difference maps for this (start_id, method)
            sorted_ckpts = sorted(spec.checkpoints)
            for prev_cp, curr_cp in zip(sorted_ckpts[:-1], sorted_ckpts[1:], strict=False):
                async def _gen_diff(prev_c=prev_cp, curr_c=curr_cp, m=method, s=sid):
                    await gp.database.connect()
                    try:
                        return await load_uncertainty_difference(
                            UncertaintyDifferenceRequest(
                                benchmark_id=exp_id,
                                previous_checkpoint_step=prev_c,
                                current_checkpoint_step=curr_c,
                                projection_method=m,
                                start_id=s,
                            )
                        )
                    finally:
                        await gp.database.disconnect()

                diff_payload = asyncio.run(_gen_diff())
                print(
                    f"[change-map] Precomputed ΔU map for {spec.exp_name} "
                    f"({prev_cp} -> {curr_cp}, start_{sid}, {method}): "
                    f"mean ΔU={diff_payload['difference_stats']['grid']['mean']:.4f}"
                )


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate multi-start RLHF-Blender benchmarks & projections.")
    parser.add_argument(
        "--envs",
        nargs="+",
        default=list(SPECS.keys()),
        choices=list(SPECS.keys()),
        help="Subset of environments to process.",
    )
    parser.add_argument("--project", default="RLHF-Blender", help="Target project name in rlhfblender.db.")
    parser.add_argument("--num-start-states", type=int, default=None, help="Override K starting positions.")
    parser.add_argument("--num-episodes", type=int, default=None, help="Override L rollouts per starting position.")
    parser.add_argument(
        "--projection-methods",
        nargs="+",
        default=["PCA", "UMAP"],
        choices=["PCA", "UMAP", "t-SNE"],
        help="Projection methods to precompute.",
    )
    parser.add_argument("--force-train", action="store_true", help="Retrain PPO / reward model checkpoints.")
    parser.add_argument("--skip-rollouts", action="store_true", help="Skip rollout generation and run projections only.")
    parser.add_argument("--skip-projections", action="store_true", help="Skip projection & change-map computation.")
    args = parser.parse_args()

    reward_model_dir = Path("multi-type-feedback/reward_models/checkpoints")
    gt_agents_root = Path("multi-type-feedback/train_baselines/gt_agents/ppo")

    for env_id in args.envs:
        spec = SPECS[env_id]
        k_starts = int(args.num_start_states) if args.num_start_states is not None else spec.num_start_states
        l_rollouts = int(args.num_episodes) if args.num_episodes is not None else spec.num_episodes
        print("\n" + "=" * 78)
        print(
            f"Processing {spec.display_name} ({spec.env_id}) -> {spec.exp_name} "
            f"[K={k_starts} starts × L={l_rollouts} rollouts]"
        )
        print("=" * 78)

        subdir = spec.model_subdir or f"{spec.env_id}_1"
        model_dir = gt_agents_root / subdir
        exp_id = resolve_exp_id(spec.exp_name)

        if not args.skip_rollouts:
            train_ppo_checkpoints(spec, model_dir=model_dir, force=args.force_train)
            clean_experiment_artifacts(
                spec.env_id,
                exp_id,
                clean_rollouts=True,
                clean_projections=not args.skip_projections,
            )
            run_generate_data_for_spec(
                spec,
                model_dir=model_dir,
                reward_model_dir=reward_model_dir,
                project=args.project,
                num_start_states=k_starts,
                num_episodes=l_rollouts,
                force_train_rm=args.force_train,
            )
        elif not args.skip_projections:
            clean_experiment_artifacts(spec.env_id, exp_id, clean_rollouts=False, clean_projections=True)

        if not args.skip_projections:
            run_projections_for_spec(
                spec,
                model_dir=model_dir,
                reward_model_dir=reward_model_dir,
                methods=args.projection_methods,
            )

    print("\nAll selected environments processed successfully!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
