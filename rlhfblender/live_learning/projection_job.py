"""
Projection + reward/uncertainty-grid job for the live learning loop.

Previously, every phase spawned two fresh Python interpreters (``generate_projections.py`` and
``predict_reward_and_uncertainty.py``), each paying the full torch/sklearn/umap import cost and
the server event loop was blocked while waiting for them. This module runs both steps in a single
function that is executed in a persistent worker process (see ``pipeline.get_projection_executor``),
so the heavy imports only happen once per server lifetime.

It can also be run as a script with the same semantics:
    python -m rlhfblender.live_learning.projection_job --experiment-name ... --checkpoint ...
"""

from __future__ import annotations

import argparse
import asyncio
import glob
import json
import os
import time
from typing import Any


def _process_env_name(env_name: str) -> str:
    return env_name.replace("/", "_").replace(":", "_")


def resolve_joint_projection_path(env_id: str, base_experiment_id: int | str | None = None, method: str = "PCA") -> str | None:
    """
    Find a joint projection metadata file for the environment.

    The live loop projects new episodes into a fixed (joint) embedding so the 2D layout stays stable
    across phases. Prefer the joint projection of the experiment the live session was cloned from.
    """
    env_name = _process_env_name(env_id)
    candidates = sorted(glob.glob(os.path.join("data", "saved_projections", "joint", f"{env_name}_*_joint_{method}_*_metadata.json")))
    if not candidates:
        return None
    if base_experiment_id is not None:
        preferred = [c for c in candidates if os.path.basename(c).startswith(f"{env_name}_{base_experiment_id}_joint_")]
        if preferred:
            return preferred[-1]
    return candidates[-1]


def warmup() -> float:
    """Import the heavy projection/prediction modules once in the worker process."""
    start = time.time()
    try:
        import rlhfblender.projections.generate_projections  # noqa: F401
        import rlhfblender.projections.predict_reward_and_uncertainty  # noqa: F401
    except Exception as exc:  # pragma: no cover - best effort
        print(f"[live-learning projection] warmup failed: {exc}")
    return time.time() - start


def run_projection_job(job: dict[str, Any]) -> dict[str, Any]:
    """
    Compute the projection (+ inverse projection grid) and the reward/uncertainty predictions.

    Expected keys in ``job``:
        experiment_name, experiment_id, env_id, checkpoint_step, projection_method (default PCA),
        joint_projection_path (optional), reward_model_path, reward_model_type, policy_model_path,
        policy_algorithm, state_file (optional), grid_resolution (default 20)

    Returns a dict with ``projection_file``, ``prediction_file``, ``timings`` and ``error`` (if any).
    """
    import numpy as np

    from rlhfblender.projections import generate_projections as gp

    timings: dict[str, float] = {}
    result: dict[str, Any] = {"projection_file": None, "prediction_file": None, "timings": timings, "error": None}

    method = job.get("projection_method", "PCA")
    checkpoint_step = int(job["checkpoint_step"])
    start_id = int(job.get("start_id", 0))
    env_name = _process_env_name(job["env_id"])
    from rlhfblender.utils.benchmark_paths import build_projection_hash, get_benchmark_dir

    projection_hash = build_projection_hash(env_name, job["experiment_id"], checkpoint_step, method, start_id)
    projection_file = os.path.join("data", "saved_projections", f"{projection_hash}.json")
    episode_path = str(
        get_benchmark_dir(
            category="episodes",
            env_name=job["env_id"],
            benchmark_id=job["experiment_id"],
            checkpoint_step=checkpoint_step,
            start_id=start_id,
        )
    )

    # ---- 1. Projection + inverse projection grid -------------------------------------------
    t0 = time.time()
    inverse_options = gp.InverseProjectionOptions(
        grid_resolution=int(job.get("grid_resolution", 20)),
        auto_grid_range=True,
    )
    params = {
        "UMAP": {"n_neighbors": 15, "min_dist": 0.1, "n_components": 2, "metric": "euclidean"},
        "PCA": {"n_components": 2},
        "t-SNE": {"perplexity": 30, "early_exaggeration": 12, "learning_rate": 200, "n_components": 2},
    }

    async def _project():
        await gp.database.connect()
        try:
            return await gp.generate_projections(
                experiment_id=job["experiment_name"],
                checkpoint_step=checkpoint_step,
                projection_method=method,
                projection_props=params.get(method, {"n_components": 2}),
                transition_embedding=False,
                feature_embedding=False,
                compute_inverse=True,
                inverse_options=inverse_options,
                joint_projection_path=job.get("joint_projection_path"),
                start_id=start_id,
            )
        finally:
            await gp.database.disconnect()

    try:
        projection_results = asyncio.run(_project())
    except Exception as exc:
        import traceback

        traceback.print_exc()
        result["error"] = f"projection failed: {exc}"
        return result

    if not projection_results.get("projection"):
        result["error"] = "projection returned no points"
        return result

    os.makedirs(os.path.dirname(projection_file), exist_ok=True)
    json_results = {}
    for key, value in projection_results.items():
        if key == "inverse_results":
            json_results[key] = value
        elif isinstance(value, np.ndarray):
            json_results[key] = value.tolist()
        else:
            json_results[key] = value
    with open(projection_file, "w") as f:
        json.dump(json_results, f)
    result["projection_file"] = projection_file
    timings["projection"] = time.time() - t0

    # ---- 2. Reward / uncertainty predictions on the grid ----------------------------------
    reward_model_path = job.get("reward_model_path")
    policy_model_path = job.get("policy_model_path")
    if not reward_model_path or not os.path.exists(reward_model_path) or not policy_model_path or not os.path.exists(policy_model_path):
        result["error"] = "missing reward model or policy for prediction"
        return result

    t1 = time.time()
    try:
        import torch

        from rlhfblender.projections.predict_reward_and_uncertainty import RewardUncertaintyPredictor, load_episodes

        predictor = RewardUncertaintyPredictor(
            reward_model_path=reward_model_path,
            policy_model_path=policy_model_path,
            policy_algorithm=job.get("policy_algorithm", "ppo"),
            device="cuda" if torch.cuda.is_available() else "cpu",
            reward_model_type=job.get("reward_model_type", "unified"),
            state_file=job.get("state_file"),
        )
        episode_data = load_episodes(episode_path)
        grid_predictions = predictor.predict_for_inverse_projections(
            inverse_projection_file=projection_file,
            original_obs=episode_data["obs"],
            original_actions=episode_data["actions"],
            action_space_size=job.get("action_space_size"),
        )
        result["prediction_file"] = predictor.save_predictions(
            predictions=grid_predictions,
            output_dir=os.path.join("data", "saved_projections"),
            filename_prefix="combined_predictions",
            source_file=projection_file,
        )
    except Exception as exc:
        import traceback

        traceback.print_exc()
        result["error"] = f"prediction failed: {exc}"
    finally:
        import gc

        gc.collect()
    timings["prediction"] = time.time() - t1
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the live-learning projection + prediction job")
    parser.add_argument("--experiment-name", required=True)
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--env-id", required=True)
    parser.add_argument("--checkpoint", type=int, required=True)
    parser.add_argument("--projection-method", default="PCA")
    parser.add_argument("--joint-projection-path", default=None)
    parser.add_argument("--reward-model", required=True)
    parser.add_argument("--reward-model-type", default="unified")
    parser.add_argument("--policy-model", required=True)
    parser.add_argument("--policy-algorithm", default="ppo")
    parser.add_argument("--state-file", default=None)
    args = parser.parse_args()

    job = {
        "experiment_name": args.experiment_name,
        "experiment_id": args.experiment_id,
        "env_id": args.env_id,
        "checkpoint_step": args.checkpoint,
        "projection_method": args.projection_method,
        "joint_projection_path": args.joint_projection_path
        or resolve_joint_projection_path(args.env_id, method=args.projection_method),
        "reward_model_path": args.reward_model,
        "reward_model_type": args.reward_model_type,
        "policy_model_path": args.policy_model,
        "policy_algorithm": args.policy_algorithm,
        "state_file": args.state_file,
    }
    print(json.dumps(run_projection_job(job), indent=2, default=str))


if __name__ == "__main__":
    main()
