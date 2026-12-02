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
    Compute the projection (+ inverse projection grid) and the reward/uncertainty predictions
    across one or more starting positions (`start_ids` / `start_id`).

    Expected keys in ``job``:
        experiment_name, experiment_id, env_id, checkpoint_step, projection_method (default PCA),
        joint_projection_path (optional), reward_model_path, reward_model_type, policy_model_path,
        policy_algorithm, state_file (optional), grid_resolution (default 20),
        start_ids (optional list[int], defaults to [start_id])

    Returns a dict with ``projection_file``, ``prediction_file``, ``projection_files``,
    ``prediction_files``, ``timings`` and ``error`` (if any).
    """
    import numpy as np

    from rlhfblender.projections import generate_projections as gp
    from rlhfblender.utils.benchmark_paths import build_projection_hash, get_benchmark_dir

    timings: dict[str, float] = {}
    result: dict[str, Any] = {
        "projection_file": None,
        "prediction_file": None,
        "projection_files": [],
        "prediction_files": [],
        "timings": timings,
        "error": None,
    }

    method = job.get("projection_method", "PCA")
    checkpoint_step = int(job["checkpoint_step"])
    raw_start_ids = job.get("start_ids")
    if isinstance(raw_start_ids, (list, tuple)) and len(raw_start_ids) > 0:
        start_ids = [int(s) for s in raw_start_ids]
    else:
        start_ids = [int(job.get("start_id", 0))]
    env_name = _process_env_name(job["env_id"])

    # For spatial environments, precompute both EnvMap (default) and PCA so legend switching is instant.
    methods_to_run: list[str] = [method]
    if gp.has_spatial_env_map(job["env_id"]):
        methods_to_run = []
        for candidate_m in (gp.ENV_MAP_METHOD, method, "PCA"):
            if candidate_m not in methods_to_run:
                methods_to_run.append(candidate_m)

    # ---- 1. Projection + inverse projection grids across all start_ids & methods ------------
    t0 = time.time()
    inverse_options = gp.InverseProjectionOptions(
        grid_resolution=int(job.get("grid_resolution", 20)),
        auto_grid_range=True,
    )
    params = {
        gp.ENV_MAP_METHOD: {},
        "UMAP": {"n_neighbors": 15, "min_dist": 0.1, "n_components": 2, "metric": "euclidean"},
        "PCA": {"n_components": 2},
        "t-SNE": {"perplexity": 30, "early_exaggeration": 12, "learning_rate": 200, "n_components": 2},
    }

    per_start_meta: list[tuple[int, str, str, str]] = []

    async def _project_all():
        await gp.database.connect()
        try:
            outputs: list[tuple[int, str, dict[str, Any]]] = []
            for m_name in methods_to_run:
                joint_path = None if gp.is_env_map_method(m_name) else job.get("joint_projection_path")
                for sid in start_ids:
                    res_s = await gp.generate_projections(
                        experiment_id=job["experiment_name"],
                        checkpoint_step=checkpoint_step,
                        projection_method=m_name,
                        projection_props=params.get(m_name, {"n_components": 2}),
                        transition_embedding=False,
                        feature_embedding=False,
                        compute_inverse=True,
                        inverse_options=inverse_options,
                        joint_projection_path=joint_path,
                        start_id=sid,
                    )
                    outputs.append((sid, m_name, res_s))
            return outputs
        finally:
            await gp.database.disconnect()

    try:
        projected_list = asyncio.run(_project_all())
    except Exception as exc:
        import traceback

        traceback.print_exc()
        result["error"] = f"projection failed: {exc}"
        return result

    for sid, m_name, projection_results in projected_list:
        if not projection_results.get("projection"):
            continue
        projection_hash = build_projection_hash(env_name, job["experiment_id"], checkpoint_step, m_name, sid)
        projection_file = os.path.join("data", "saved_projections", f"{projection_hash}.json")
        episode_path = str(
            get_benchmark_dir(
                category="episodes",
                env_name=job["env_id"],
                benchmark_id=job["experiment_id"],
                checkpoint_step=checkpoint_step,
                start_id=sid,
            )
        )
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
        result["projection_files"].append(projection_file)
        per_start_meta.append((sid, m_name, projection_file, episode_path))

    if not per_start_meta:
        result["error"] = "projection returned no points"
        return result

    result["projection_file"] = per_start_meta[0][2]
    timings["projection"] = time.time() - t0

    # ---- 2. Reward / uncertainty predictions on the grid (load predictor once) --------------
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
        episode_cache: dict[str, dict[str, Any]] = {}
        saved_by_method: dict[str, list[tuple[int, str, dict[str, Any]]]] = {}
        for _sid, _m_name, projection_file, episode_path in per_start_meta:
            if episode_path not in episode_cache:
                episode_cache[episode_path] = load_episodes(episode_path)
            episode_data = episode_cache[episode_path]
            grid_predictions = predictor.predict_for_inverse_projections(
                inverse_projection_file=projection_file,
                original_obs=episode_data["obs"],
                original_actions=episode_data["actions"],
                action_space_size=job.get("action_space_size"),
            )
            pred_file = predictor.save_predictions(
                predictions=grid_predictions,
                output_dir=os.path.join("data", "saved_projections"),
                filename_prefix="combined_predictions",
                source_file=projection_file,
            )
            result["prediction_files"].append(pred_file)
            saved_by_method.setdefault(_m_name, []).append((_sid, pred_file, grid_predictions))

        # Pool start-state predictions per checkpoint for EnvMap so all start tabs share one unified background
        env_spec = gp.get_spatial_env_spec(job["env_id"])
        for _m_name, entries in saved_by_method.items():
            if not gp.is_env_map_method(_m_name) or env_spec is None:
                continue
            if len(entries) <= 1:
                for _sid, pfile, gdict in entries:
                    gdict["projection_space"] = env_spec["space_tag"]
                    with open(pfile, "w") as pf_out:
                        json.dump(gdict, pf_out)
                continue
            from scipy import spatial as sp_spatial

            pooled_c = np.vstack([np.asarray(e[2]["original_coordinates"], dtype=np.float32) for e in entries if len(e[2].get("original_coordinates", [])) > 0])
            pooled_p = np.concatenate([np.asarray(e[2]["original_predictions"], dtype=np.float32) for e in entries if len(e[2].get("original_predictions", [])) > 0])
            pooled_u = np.concatenate([np.asarray(e[2]["original_uncertainties"], dtype=np.float32) for e in entries if len(e[2].get("original_uncertainties", [])) > 0])
            if pooled_c.shape[0] == 0:
                continue
            bx = tuple(float(v) for v in env_spec["x_range"])
            by = tuple(float(v) for v in env_spec["y_range"])
            xr = (min(bx[0], float(np.min(pooled_c[:, 0]))), max(bx[1], float(np.max(pooled_c[:, 0]))))
            yr = (min(by[0], float(np.min(pooled_c[:, 1]))), max(by[1], float(np.max(pooled_c[:, 1]))))
            res_n = 28
            xs = np.linspace(xr[0], xr[1], res_n, dtype=np.float32)
            ys = np.linspace(yr[0], yr[1], res_n, dtype=np.float32)
            gx, gy = np.meshgrid(xs, ys)
            gcoords = np.stack([gx.flatten(), gy.flatten()], axis=1).astype(np.float32)
            svec = np.array([[1.0 / max(xr[1] - xr[0], 1e-3), 1.0 / max(yr[1] - yr[0], 1e-3)]], dtype=np.float32)
            tree = sp_spatial.KDTree(pooled_c * svec)
            k_nn = min(12, int(pooled_c.shape[0]))
            dists, idxs = tree.query(gcoords * svec, k=k_nn)
            if k_nn == 1:
                dists, idxs = dists[:, None], idxs[:, None]
            dists_f = np.asarray(dists, dtype=np.float32)
            w = 1.0 / (dists_f**2 + 2.5e-3)
            w /= np.sum(w, axis=1, keepdims=True)
            gpreds = np.sum(pooled_p[idxs] * w, axis=1).astype(np.float32)
            lunc = np.sum(pooled_u[idxs] * w, axis=1).astype(np.float32)
            u_low = float(np.percentile(pooled_u, 10))
            u_high = max(float(np.percentile(pooled_u, 95)), u_low + 0.12)
            fblend = np.clip((dists_f[:, 0] - 0.04) / 0.22, 0.0, 1.0)
            guncs = (1.0 - fblend) * lunc + fblend * np.maximum(lunc, u_high)
            for _sid, pfile, gdict in entries:
                gdict["grid_coordinates"] = gcoords.tolist()
                gdict["grid_x"] = gx.tolist()
                gdict["grid_y"] = gy.tolist()
                gdict["grid_predictions"] = gpreds.tolist()
                gdict["grid_uncertainties"] = guncs.tolist()
                gdict["pooled_coordinates"] = pooled_c.tolist()
                gdict["pooled_predictions"] = pooled_p.tolist()
                gdict["pooled_uncertainties"] = pooled_u.tolist()
                gdict["pooled_start_count"] = len(entries)
                gdict["projection_space"] = env_spec["space_tag"]
                with open(pfile, "w") as pf_out:
                    json.dump(gdict, pf_out)
        if result["prediction_files"]:
            result["prediction_file"] = result["prediction_files"][0]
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
