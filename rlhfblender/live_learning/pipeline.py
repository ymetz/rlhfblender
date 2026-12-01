"""
Orchestration helpers for the live learning loop (sample -> feedback -> retrain -> sample).

Speed-ups compared to the original sequential implementation:

* Heavy work runs in worker threads/processes so the FastAPI event loop (status polling, other
  participants) is never blocked.
* Trajectories are collected in parallel by a persistent, pre-warmed process pool. Workers write
  videos/thumbnails/episode files directly instead of dumping all renders into one consolidated
  ``.npz`` that is re-read and split afterwards.
* Reward-model uncertainties are computed for all collected steps in a few batched forward passes
  (instead of one ensemble forward pass per environment step during collection).
* The 2D projection + reward/uncertainty grid is only computed when the phase needs it (visual
  interactive interface) and runs in a persistent warm process instead of two fresh interpreters.
"""

from __future__ import annotations

import asyncio
import json
import multiprocessing as mp
import os
import shutil
import threading
import time
from concurrent.futures import Future, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Any

import numpy as np

from rlhfblender.live_learning import projection_job, rollout_worker

DATA_SUBDIRS = ("episodes", "rewards", "uncertainty", "env_states", "renders", "thumbnails")

_executor_lock = threading.Lock()
_rollout_executor: ProcessPoolExecutor | None = None
_rollout_executor_workers = 0
_projection_executor: ProcessPoolExecutor | None = None
_rollout_warm_keys: set[tuple] = set()
_projection_warm = False


# --------------------------------------------------------------------------------------------
# Executors
# --------------------------------------------------------------------------------------------
def _mp_context():
    # "spawn" is the only start method that is safe with torch/MuJoCo/OpenGL on macOS and Linux.
    return mp.get_context("spawn")


def effective_cpu_count() -> int:
    """Return usable CPU cores, respecting Linux cgroup v1/v2 quotas and CPU affinity."""
    candidates: list[int] = []
    if hasattr(os, "sched_getaffinity"):
        try:
            affinity = len(os.sched_getaffinity(0))
            if affinity > 0:
                candidates.append(affinity)
        except Exception:
            pass
    # cgroup v2: /sys/fs/cgroup/cpu.max -> "<quota> <period>"
    try:
        with open("/sys/fs/cgroup/cpu.max") as f:
            parts = f.read().strip().split()
            if len(parts) == 2 and parts[0] != "max":
                quota, period = int(parts[0]), int(parts[1])
                if quota > 0 and period > 0:
                    candidates.append(max(1, quota // period))
    except Exception:
        pass
    # cgroup v1: /sys/fs/cgroup/cpu/cpu.cfs_quota_us & cpu.cfs_period_us
    try:
        with open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us") as fq, open("/sys/fs/cgroup/cpu/cpu.cfs_period_us") as fp:
            quota, period = int(fq.read().strip()), int(fp.read().strip())
            if quota > 0 and period > 0:
                candidates.append(max(1, quota // period))
    except Exception:
        pass
    host_cpus = os.cpu_count() or 2
    if host_cpus > 0:
        candidates.append(host_cpus)
    return max(1, min(candidates)) if candidates else 2


def effective_memory_limit_gb() -> float | None:
    """Return container memory limit in GiB if constrained by Linux cgroup v1/v2, else None."""
    paths = (
        "/sys/fs/cgroup/memory.max",
        "/sys/fs/cgroup/memory/memory.limit_in_bytes",
    )
    for path in paths:
        try:
            with open(path) as f:
                raw = f.read().strip()
            if not raw or raw == "max":
                continue
            limit_bytes = int(raw)
            # Ignore effectively unlimited cgroup v1 values (>= 1 TiB)
            if 0 < limit_bytes < (1 << 40):
                return limit_bytes / float(1 << 30)
        except Exception:
            continue
    return None


def is_memory_constrained(threshold_gb: float = 6.0) -> bool:
    """True when running inside a container with a cgroup memory limit <= threshold_gb."""
    mem_gb = effective_memory_limit_gb()
    return mem_gb is not None and mem_gb <= threshold_gb


def _use_shared_projection_pool() -> bool:
    return os.environ.get("RLHFBLENDER_DEDICATED_PROJECTION_WORKER", "0").strip().lower() not in {"1", "true", "yes"}


def default_num_rollout_workers(n_trajectories: int) -> int:
    env_value = os.environ.get("RLHFBLENDER_LIVE_WORKERS")
    if env_value:
        try:
            return max(1, int(env_value))
        except ValueError:
            pass
    cpu_count = effective_cpu_count()
    mem_gb = effective_memory_limit_gb()
    if mem_gb is not None and mem_gb <= 4.5:
        # In a 4 GiB container, 1 persistent worker + main server keeps total RSS ~1.7 GiB.
        max_by_mem = 1
    elif mem_gb is not None and mem_gb <= 6.5:
        max_by_mem = 2
    else:
        max_by_mem = 8
    # Leave some cores for RL training / the web server.
    return max(1, min(n_trajectories, max(1, cpu_count - 1 if cpu_count <= 4 else cpu_count - 2), max_by_mem))


MAX_WORKER_TASKS_PER_CHILD = int(os.environ.get("RLHFBLENDER_WORKER_MAX_TASKS", "24"))


def _make_process_pool(max_workers: int) -> ProcessPoolExecutor:
    try:
        return ProcessPoolExecutor(
            max_workers=max_workers,
            mp_context=_mp_context(),
            max_tasks_per_child=MAX_WORKER_TASKS_PER_CHILD if MAX_WORKER_TASKS_PER_CHILD > 0 else None,
        )
    except TypeError:  # Python < 3.11 fallback
        return ProcessPoolExecutor(max_workers=max_workers, mp_context=_mp_context())


def get_rollout_executor(n_workers: int) -> ProcessPoolExecutor:
    global _rollout_executor, _rollout_executor_workers
    with _executor_lock:
        if _rollout_executor is not None and _rollout_executor_workers >= n_workers:
            return _rollout_executor
        if _rollout_executor is not None:
            _rollout_executor.shutdown(wait=False, cancel_futures=True)
            _rollout_warm_keys.clear()
        _rollout_executor = _make_process_pool(n_workers)
        _rollout_executor_workers = n_workers
        return _rollout_executor


def _reset_rollout_executor() -> None:
    global _rollout_executor, _rollout_executor_workers
    with _executor_lock:
        if _rollout_executor is not None:
            _rollout_executor.shutdown(wait=False, cancel_futures=True)
        _rollout_executor = None
        _rollout_executor_workers = 0
        _rollout_warm_keys.clear()


def get_projection_executor() -> ProcessPoolExecutor:
    global _projection_executor
    with _executor_lock:
        if _projection_executor is None:
            _projection_executor = _make_process_pool(1)
        return _projection_executor


def _reset_projection_executor() -> None:
    global _projection_executor, _projection_warm
    with _executor_lock:
        if _projection_executor is not None:
            _projection_executor.shutdown(wait=False, cancel_futures=True)
        _projection_executor = None
        _projection_warm = False


def shutdown_executors() -> None:
    """Shut down all worker pools (called on server shutdown)."""
    _reset_rollout_executor()
    _reset_projection_executor()


def warmup_rollout_workers(env_name: str, env_kwargs: dict | None, env_seed: int | None, n_workers: int) -> list[Future]:
    """Start the worker pool and build environments in the background (non-blocking)."""
    key = (env_name, repr(sorted((env_kwargs or {}).items())), env_seed, n_workers)
    if key in _rollout_warm_keys:
        return []
    try:
        executor = get_rollout_executor(n_workers)
        futures = [executor.submit(rollout_worker.warmup, env_name, env_kwargs, env_seed, True) for _ in range(n_workers)]
        _rollout_warm_keys.add(key)
        return futures
    except Exception as exc:  # pragma: no cover - best effort
        print(f"[live-learning] could not warm up rollout workers: {exc}")
        return []


def warmup_projection_worker() -> Future | None:
    global _projection_warm
    if _projection_warm:
        return None
    if _use_shared_projection_pool():
        # Reuse the rollout worker pool instead of spawning an extra ~700 MB dedicated process;
        # trajectory collection and projection never overlap within an iteration.
        _projection_warm = True
        return None
    try:
        future = get_projection_executor().submit(projection_job.warmup)
        _projection_warm = True
        return future
    except Exception as exc:  # pragma: no cover - best effort
        print(f"[live-learning] could not warm up projection worker: {exc}")
        return None


# --------------------------------------------------------------------------------------------
# Paths / files
# --------------------------------------------------------------------------------------------
def process_env_name(env_name: str) -> str:
    # Must match the naming used by the sampler / data routes for data directories.
    from rlhfblender.utils import process_env_name as _process_env_name

    return _process_env_name(env_name)


def output_name_for(env_name: str, exp_id: int | str, checkpoint_step: int, start_id: int = 0) -> str:
    env_processed = process_env_name(env_name)
    return os.path.join(env_processed, f"{env_processed}_{exp_id}_{checkpoint_step}", f"start_{int(start_id)}")


def clear_output_dirs(output_name: str, data_root: str = "data") -> None:
    """Remove stale display data of a previous (e.g. failed) attempt for this checkpoint."""
    for sub in DATA_SUBDIRS:
        path = os.path.join(data_root, sub, output_name)
        if os.path.isdir(path):
            shutil.rmtree(path, ignore_errors=True)


def write_feedback_status(
    session_id: str, phase: int, status: str, avg_reward: float, avg_uncertainty: float, num_trajectories: int
) -> None:
    """Keep writing ``sessions/<id>/feedback_status.json`` for tools that read it."""
    try:
        sessions_dir = Path(f"sessions/{session_id}")
        sessions_dir.mkdir(parents=True, exist_ok=True)
        with open(sessions_dir / "feedback_status.json", "w") as f:
            json.dump(
                {
                    "status": status,
                    "phase": phase,
                    "avg_predicted_reward": float(avg_reward),
                    "avg_uncertainty": float(avg_uncertainty),
                    "num_trajectories": int(num_trajectories),
                    "timestamp": time.time(),
                },
                f,
                indent=2,
            )
    except Exception as exc:
        print(f"[live-learning] error saving feedback status: {exc}")


# --------------------------------------------------------------------------------------------
# Training steps (run in worker threads)
# --------------------------------------------------------------------------------------------
def load_feedback_for_phase(drlhf, feedback_dir: str, phase: int) -> dict[str, Any]:
    """
    Load the feedback submitted for this phase into the DynamicRLHF buffers.

    Consumed files are moved to ``<feedback_dir>/consumed/phase_<n>/`` so feedback is never loaded
    twice (previously, a feedback type that received no new feedback in a later phase had its old
    file re-loaded, duplicating it in the buffer).
    """
    if not os.path.isdir(feedback_dir):
        print(f"[live-learning] no feedback directory {feedback_dir}")
        return {"total_loaded": 0}
    files = sorted(f for f in os.listdir(feedback_dir) if f.startswith("dynamic_rlhf_feedback_") and f.endswith(".pkl"))
    if not files:
        print(f"[live-learning] no new feedback files in {feedback_dir}")
        return {"total_loaded": 0}

    stats = drlhf.load_feedback_dataset(os.path.join(feedback_dir, "dynamic_rlhf_feedback_"))

    consumed_dir = os.path.join(feedback_dir, "consumed", f"phase_{phase}")
    os.makedirs(consumed_dir, exist_ok=True)
    for name in files:
        try:
            shutil.move(os.path.join(feedback_dir, name), os.path.join(consumed_dir, name))
        except OSError as exc:
            print(f"[live-learning] could not move consumed feedback file {name}: {exc}")
    return stats if isinstance(stats, dict) else {"total_loaded": 0}


def has_feedback(drlhf) -> bool:
    return any(len(drlhf.feedback_buffers[ft]) > 0 for ft in drlhf.feedback_types)


class _ProgressCallback:
    """Factory for an SB3 callback that reports RL training progress into a dict."""

    @staticmethod
    def create(progress: dict[str, Any], total_steps: int):
        from stable_baselines3.common.callbacks import BaseCallback

        class ProgressCallback(BaseCallback):
            def _on_training_start(self) -> None:
                self._start = self.model.num_timesteps

            def _on_step(self) -> bool:
                if total_steps > 0 and self.n_calls % 50 == 0:
                    progress["rl_progress"] = min(1.0, (self.model.num_timesteps - self._start) / total_steps)
                return True

        return ProgressCallback()


def _ensure_vec_env_reset(rl_agent) -> None:
    """Ensure every Monitor sub-env is reset before SB3 collect_rollouts steps it."""
    env = getattr(rl_agent, "env", None)
    if env is None:
        return
    needs_reset = getattr(rl_agent, "_last_obs", None) is None
    if not needs_reset:
        try:
            unwrapped_envs = getattr(env, "envs", None)
            if unwrapped_envs:
                for sub_env in unwrapped_envs:
                    cur = sub_env
                    while cur is not None:
                        if getattr(cur, "needs_reset", False):
                            needs_reset = True
                            break
                        cur = getattr(cur, "env", None)
                    if needs_reset:
                        break
        except Exception:
            pass
    if needs_reset:
        rl_agent._last_obs = env.reset()
        rl_agent._last_episode_starts = np.ones((env.num_envs,), dtype=bool)


def train_rl_agent(drlhf, total_steps: int, progress: dict[str, Any] | None = None) -> None:
    """
    Train the RL agent for ``total_steps`` additional steps on the learned reward.

    Previously ``ExperimentManager.learn`` was used, which trains for the *full* ``n_timesteps``
    budget every phase and closes the training env afterwards.
    """
    if total_steps is None or total_steps <= 0:
        return
    # Small MLP policies train slightly faster with few intra-op threads (benchmark: 4 threads ~10-15%
    # faster than all 10 cores), and it leaves cores for the env subprocesses.
    try:
        import torch

        torch.set_num_threads(max(1, int(os.environ.get("RLHFBLENDER_LIVE_TORCH_THREADS", "4"))))
        torch.distributions.Distribution.set_default_validate_args(False)
    except (ValueError, ImportError):
        pass

    _ensure_vec_env_reset(drlhf.rl_agent)

    # On the first RLHF phase after loading a ground-truth pretrained checkpoint, reset VecNormalize's
    # return running variance (which otherwise carries the ground-truth reward scale, e.g. std ~32.3)
    # and run a brief critic-only warmup so the value network adapts to the learned reward scale before
    # actor policy gradients are applied.
    if not getattr(drlhf, "_live_critic_warmed_up", False):
        drlhf._live_critic_warmed_up = True
        try:
            from stable_baselines3.common.running_mean_std import RunningMeanStd

            vn = drlhf.rl_agent.get_vec_normalize_env()
            if vn is not None and hasattr(vn, "ret_rms"):
                vn.ret_rms = RunningMeanStd(shape=())
        except Exception:
            pass
        try:
            actor_params = []
            for name, param in drlhf.rl_agent.policy.named_parameters():
                if "value" not in name and "vf" not in name:
                    actor_params.append((param, param.requires_grad))
                    param.requires_grad = False
            try:
                warmup_steps = min(int(total_steps), 2 * int(drlhf.rl_agent.n_steps) * int(drlhf.rl_agent.n_envs))
                if warmup_steps > 0:
                    drlhf.rl_agent.learn(total_timesteps=warmup_steps, reset_num_timesteps=False)
            finally:
                for param, req in actor_params:
                    param.requires_grad = req
        except Exception as exc:
            print(f"[live-learning] critic warmup skipped due to error: {exc}")
            try:
                drlhf.rl_agent._last_obs = None
            except Exception:
                pass

    _ensure_vec_env_reset(drlhf.rl_agent)
    callback = _ProgressCallback.create(progress, total_steps) if progress is not None else None
    drlhf.rl_agent.learn(total_timesteps=int(total_steps), reset_num_timesteps=False, callback=callback)
    if progress is not None:
        progress["rl_progress"] = 1.0


def save_rollout_policy(drlhf, path: str) -> str:
    """Save the current policy to a private path that only the rollout workers read."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    drlhf.rl_agent.save(path)
    return path if path.endswith(".zip") else path + ".zip"


def _obs_rms_for(drlhf) -> dict | None:
    try:
        vec_normalize = drlhf.rl_agent.get_vec_normalize_env()
    except Exception:
        vec_normalize = None
    if vec_normalize is None or not getattr(vec_normalize, "norm_obs", False):
        return None
    rms = vec_normalize.obs_rms
    if isinstance(rms, dict):  # dict observation spaces are not supported here
        return None
    return {
        "mean": np.asarray(rms.mean),
        "var": np.asarray(rms.var),
        "epsilon": float(vec_normalize.epsilon),
        "clip_obs": float(vec_normalize.clip_obs),
    }


def collect_live_episodes(
    drlhf,
    policy_path: str | None,
    output_name: str,
    n_trajectories: int,
    segment_length: int,
    reset_seed_base: int,
    n_workers: int,
    progress: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Collect ``n_trajectories`` episodes in parallel and write their display data."""
    clear_output_dirs(output_name)

    n_workers = max(1, min(n_workers, n_trajectories))
    chunks = [list(range(i, n_trajectories, n_workers)) for i in range(n_workers)]
    base_task = {
        "env_name": drlhf.env_name,
        "env_kwargs": dict(drlhf.env_kwargs or {}),
        "env_seed": drlhf.seed,
        "algorithm": str(drlhf.algorithm),
        "policy_path": policy_path,
        "segment_length": int(segment_length),
        "output_name": output_name,
        "obs_rms": _obs_rms_for(drlhf),
        # Special case for the MetaWorld renderer, which produces upside-down frames.
        "rotate_renders": "metaworld" in drlhf.env_name.lower(),
        "render": True,
    }
    tasks = [
        {**base_task, "episode_indices": chunk, "reset_seed": int(reset_seed_base) + worker_idx}
        for worker_idx, chunk in enumerate(chunks)
        if chunk
    ]

    results: list[dict[str, Any]] = []
    try:
        executor = get_rollout_executor(n_workers)
        futures = [executor.submit(rollout_worker.collect_episodes, task) for task in tasks]
        for done_count, future in enumerate(futures, start=1):
            results.extend(future.result())
            if progress is not None:
                progress["collection_progress"] = done_count / len(futures)
    except BrokenProcessPool as exc:
        print(f"[live-learning] rollout worker pool broke ({exc}); falling back to in-process collection")
        _reset_rollout_executor()
        results = []
        for task in tasks:
            results.extend(rollout_worker.collect_episodes(task))

    results.sort(key=lambda item: item["episode_idx"])
    return results


def write_uncertainties(drlhf, episodes: list[dict[str, Any]], output_name: str, data_root: str = "data") -> tuple[float, float]:
    """
    Compute reward-model uncertainty for every collected step in one batched pass and save it.

    Returns ``(avg_episode_return, avg_episode_uncertainty)``.
    """
    if not episodes:
        return 0.0, 0.0

    lengths = [len(ep["obs"]) for ep in episodes]
    all_obs = np.concatenate([ep["obs"] for ep in episodes], axis=0)
    all_actions = np.concatenate([np.asarray(ep["actions"]).reshape(len(ep["actions"]), -1) for ep in episodes], axis=0)
    uncertainties = drlhf.compute_step_uncertainties_batched(all_obs, all_actions)

    out_dir = os.path.join(data_root, "uncertainty", output_name)
    os.makedirs(out_dir, exist_ok=True)
    episode_uncertainties = []
    offset = 0
    for ep, length in zip(episodes, lengths):
        values = uncertainties[offset : offset + length]
        offset += length
        np.save(os.path.join(out_dir, f"uncertainty_{ep['episode_idx']}.npy"), values)
        episode_uncertainties.append(float(np.mean(values)) if length else 0.0)

    avg_return = float(np.mean([float(np.sum(ep["rewards"])) for ep in episodes]))
    avg_uncertainty = float(np.mean(episode_uncertainties)) if episode_uncertainties else 0.0
    return avg_return, avg_uncertainty


# --------------------------------------------------------------------------------------------
# Projections
# --------------------------------------------------------------------------------------------
async def run_projection_job_async(job: dict[str, Any], timeout: float = 600.0) -> dict[str, Any]:
    """Run the projection + prediction job in a worker process (non-blocking)."""
    loop = asyncio.get_running_loop()
    use_rollout_pool = _use_shared_projection_pool() or _rollout_executor is not None
    executor = get_rollout_executor(1) if use_rollout_pool else get_projection_executor()
    try:
        future = loop.run_in_executor(executor, projection_job.run_projection_job, job)
        return await asyncio.wait_for(future, timeout=timeout)
    except BrokenProcessPool as exc:
        if use_rollout_pool:
            _reset_rollout_executor()
        else:
            _reset_projection_executor()
        return {"error": f"projection worker crashed: {exc}"}
    except asyncio.TimeoutError:
        # The worker may be stuck; recycle it so the next phase starts with a clean process.
        if use_rollout_pool:
            _reset_rollout_executor()
        else:
            _reset_projection_executor()
        return {"error": f"projection job timed out after {timeout}s"}
