"""
Process-pool workers for parallel trajectory collection in the live learning loop.

Every worker process keeps a cache of environments and loaded policies so that consecutive phases
do not pay the environment construction / policy loading cost again. Each task collects a slice of
the requested episodes and writes everything that does not depend on the reward model directly to
disk (episode ``.npz``, rewards, env states, video, thumbnail). Only observations/actions are sent
back to the parent, which computes the reward-model uncertainty for all steps in one batched pass.

All functions in this module must stay importable without side effects and picklable, since they
are executed in ``spawn``-ed worker processes.
"""

from __future__ import annotations

import os
import pickle
import random
import time
from typing import Any

import numpy as np

# Per-process bounded LRU caches (keep worker RSS flat across many concurrent participants)
_MAX_ENV_CACHE = 3
_MAX_POLICY_CACHE = 2
_ENV_CACHE: dict[tuple, Any] = {}
_POLICY_CACHE: dict[tuple, Any] = {}


def _limit_threads() -> None:
    """Avoid CPU oversubscription: each worker is single-threaded, parallelism comes from processes."""
    try:
        import torch

        torch.set_num_threads(1)
    except Exception:
        pass


def _env_cache_key(env_name: str, env_kwargs: dict | None, seed: int | None, render: bool) -> tuple:
    return (env_name, repr(sorted((env_kwargs or {}).items())), seed, render)


def _get_env(env_name: str, env_kwargs: dict | None, seed: int | None, render: bool):
    key = _env_cache_key(env_name, env_kwargs, seed, render)
    env = _ENV_CACHE.pop(key, None)
    if env is None:
        from multi_type_feedback.utils import TrainingUtils

        while len(_ENV_CACHE) >= _MAX_ENV_CACHE:
            _, evicted_env = _ENV_CACHE.pop(next(iter(_ENV_CACHE)))
            try:
                evicted_env.close()
            except Exception:
                pass
        kwargs = dict(env_kwargs or {})
        if render:
            kwargs["render_mode"] = "rgb_array"
        env = TrainingUtils.setup_environment(env_name, seed, env_kwargs=kwargs)
    _ENV_CACHE[key] = env
    return env


def _get_policy(algorithm: str, policy_path: str):
    mtime = os.path.getmtime(policy_path) if os.path.exists(policy_path) else 0.0
    key = (algorithm.lower(), policy_path, mtime)
    policy = _POLICY_CACHE.pop(key, None)
    if policy is None:
        from stable_baselines3 import PPO, SAC

        for stale_key in [k for k in list(_POLICY_CACHE) if k[1] == policy_path]:
            _POLICY_CACHE.pop(stale_key, None)
        while len(_POLICY_CACHE) >= _MAX_POLICY_CACHE:
            _POLICY_CACHE.pop(next(iter(_POLICY_CACHE)), None)
        algo_cls = SAC if algorithm.lower() == "sac" else PPO
        policy = algo_cls.load(policy_path, device="cpu")
    _POLICY_CACHE[key] = policy
    return policy


def warmup(env_name: str, env_kwargs: dict | None, seed: int | None, render: bool = True) -> float:
    """
    Pre-import heavy modules and build the environment in this worker.

    Submitted while the reward model / RL agent is training, so the worker pool is warm by the
    time trajectories need to be collected.
    """
    start = time.time()
    _limit_threads()
    try:
        import stable_baselines3  # noqa: F401

        _get_env(env_name, env_kwargs, seed, render)
    except Exception as exc:  # pragma: no cover - warmup is best-effort
        print(f"[live-learning worker] warmup failed: {exc}")
    return time.time() - start


_WORKING_VIDEO_CODEC: str | None = None


def _encode_video(renders: np.ndarray, path: str, fps: int | None = None) -> None:
    global _WORKING_VIDEO_CODEC
    os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "-8")
    os.environ.setdefault("OPENCV_LOG_LEVEL", "OFF")
    import cv2

    try:
        cv2.setLogLevel(0)
    except Exception:
        pass

    if renders is None or len(renders) == 0:
        return
    if fps is None:
        fps = 1 if len(renders) <= 10 else (8 if len(renders) <= 45 else 24)
    height, width = renders.shape[1], renders.shape[2]
    codecs = [_WORKING_VIDEO_CODEC] if _WORKING_VIDEO_CODEC else ["avc1", "mp4v"]
    out = None
    for codec in codecs:
        writer = cv2.VideoWriter(f"{path}.mp4", cv2.VideoWriter_fourcc(*codec), fps, (width, height))
        if writer.isOpened():
            _WORKING_VIDEO_CODEC = codec
            out = writer
            break
        writer.release()
    if out is None:
        out = cv2.VideoWriter(f"{path}.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    for render in renders:
        out.write(cv2.cvtColor(np.ascontiguousarray(render), cv2.COLOR_RGB2BGR))
    out.release()


def _write_thumbnail(renders: np.ndarray, path: str) -> None:
    import cv2

    if renders is not None and renders.ndim == 4 and renders.shape[0] > 1:
        image = renders[-2]  # second-to-last frame (same convention as the offline pipeline)
    else:
        image = np.zeros((128, 128, 3), dtype=np.uint8)
    cv2.imwrite(path, cv2.cvtColor(np.ascontiguousarray(image), cv2.COLOR_RGB2BGR))


def _one_hot(action: Any, dim: int) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    vec[int(np.asarray(action).item())] = 1.0
    return vec


def collect_episodes(task: dict[str, Any]) -> list[dict[str, Any]]:
    """
    Collect a slice of episodes and write their display data.

    Expected keys in ``task``:
        env_name, env_kwargs, env_seed, algorithm, policy_path (or None for random actions),
        episode_indices (global indices to use for file names), segment_length, reset_seed,
        output_name (``{env}/{env}_{exp_id}_{checkpoint}``), data_root (default "data"),
        obs_rms (optional dict with mean/var/epsilon/clip_obs for VecNormalize'd policies),
        rotate_renders (bool), render (bool)

    Returns one dict per episode with ``episode_idx``, ``obs``, ``actions`` and ``rewards``.
    """
    _limit_threads()

    env_name: str = task["env_name"]
    env_kwargs: dict = task.get("env_kwargs") or {}
    from rlhfblender.data_collection.llm_text_trajectory_env import (
        build_text_trajectory_payload,
        is_text_environment_id,
        save_text_trajectory_json,
    )

    is_text_env = is_text_environment_id(env_name)
    render: bool = bool(task.get("render", True)) and not is_text_env
    segment_length: int = int(task.get("segment_length", 200))
    output_name: str = task["output_name"]
    data_root: str = task.get("data_root", "data")
    rotate_renders: bool = bool(task.get("rotate_renders", False))
    obs_rms: dict | None = task.get("obs_rms")

    reset_seed = task.get("reset_seed")

    env = _get_env(env_name, env_kwargs, task.get("env_seed"), render)
    # Important: load the policy BEFORE seeding per-episode RNGs, because SB3's ``PPO.load`` /
    # ``SAC.load`` internally calls ``set_random_seed(model.seed)`` which resets numpy/random/torch
    # global RNGs back to the training seed (e.g. 0) across all worker processes.
    policy = _get_policy(task["algorithm"], task["policy_path"]) if task.get("policy_path") else None

    import gymnasium as gym
    from gymnasium.utils import seeding as gym_seeding

    is_discrete = isinstance(env.action_space, gym.spaces.Discrete)
    one_hot_dim = env.action_space.n if is_discrete else None

    dir_names = ["episodes", "rewards", "env_states"]
    if is_text_env:
        dir_names.append("text_trajectories")
    else:
        dir_names.extend(["renders", "thumbnails"])
    dirs = {
        name: os.path.join(data_root, name, output_name)
        for name in dir_names
    }
    for directory in dirs.values():
        os.makedirs(directory, exist_ok=True)

    base_seed = int(reset_seed) if reset_seed is not None else int(time.time() * 1000) % 100_000
    start_id = int(task.get("start_id", 0))
    fixed_env_seed = task.get("fixed_env_seed")
    reset_options = task.get("reset_options")
    initial_state_path = task.get("initial_state_path")
    initial_state = None
    if initial_state_path and os.path.isfile(initial_state_path):
        try:
            with open(initial_state_path, "rb") as sf:
                loaded_st = pickle.load(sf)
            initial_state = loaded_st[0] if isinstance(loaded_st, list) and loaded_st else loaded_st
        except Exception as exc:
            print(f"[live-learning worker] could not load initial state {initial_state_path}: {exc}")

    results: list[dict[str, Any]] = []
    for episode_idx in task["episode_indices"]:
        ep_seed = (base_seed * 1009 + start_id * 31337 + int(episode_idx) * 9176 + 17) & 0x7FFFFFFF
        if fixed_env_seed is not None or initial_state is not None:
            env_reset_seed = int(fixed_env_seed) if fixed_env_seed is not None else (100 + start_id * 137)
            try:
                env.unwrapped._np_random, _ = gym_seeding.np_random(env_reset_seed)
                if reset_options:
                    obs, _ = env.reset(seed=env_reset_seed, options=dict(reset_options))
                else:
                    obs, _ = env.reset(seed=env_reset_seed)
            except Exception:
                try:
                    obs, _ = env.reset(seed=env_reset_seed)
                except TypeError:
                    obs, _ = env.reset()
            if initial_state is not None and hasattr(env, "load_state"):
                try:
                    restored_obs = env.load_state(initial_state)
                    if restored_obs is not None:
                        obs = restored_obs
                except Exception as exc:
                    print(f"[live-learning worker] load_state fallback for start_{start_id}: {exc}")
            # Seed policy/action RNGs AFTER restoring the shared start state so rollouts diverge stochastically
            np.random.seed(ep_seed)
            random.seed(ep_seed)
            try:
                import torch

                torch.manual_seed(ep_seed)
            except Exception:
                pass
            try:
                env.action_space.seed(ep_seed)
            except Exception:
                pass
        else:
            np.random.seed(ep_seed)
            random.seed(ep_seed)
            try:
                import torch

                torch.manual_seed(ep_seed)
            except Exception:
                pass
            try:
                env.action_space.seed(ep_seed)
            except Exception:
                pass
            # Pre-seed ``env.unwrapped._np_random`` BEFORE ``env.reset()`` because MetaWorld's
            # ``RandomTaskSelectWrapper.reset()`` calls ``_set_random_task()`` (using ``self.np_random``)
            # before forwarding ``seed`` to ``super().reset(seed=...)``.
            try:
                env.unwrapped._np_random, _ = gym_seeding.np_random(ep_seed)
                obs, _ = env.reset()
            except Exception:
                try:
                    obs, _ = env.reset(seed=ep_seed)
                except TypeError:
                    obs, _ = env.reset()

        obs_list, act_list, rew_list, done_list, state_list, render_list = [], [], [], [], [], []
        ep_render = render
        render_img = None
        if ep_render:
            try:
                render_img = env.render()
            except Exception as exc:
                print(f"[live-learning worker] offscreen render unavailable ({exc}); continuing headless")
                ep_render = False

        for _ in range(segment_length):
            if policy is None:
                action = env.action_space.sample()
            else:
                policy_obs = obs
                if obs_rms is not None:
                    policy_obs = np.clip(
                        (obs - obs_rms["mean"]) / np.sqrt(obs_rms["var"] + obs_rms["epsilon"]),
                        -obs_rms["clip_obs"],
                        obs_rms["clip_obs"],
                    )
                action, _ = policy.predict(policy_obs, deterministic=False)

            save_state = env.save_state(observation=obs)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = bool(terminated or truncated)

            obs_list.append(np.squeeze(np.asarray(obs)))
            act_list.append(_one_hot(action, one_hot_dim) if is_discrete else np.squeeze(np.asarray(action)))
            rew_list.append(float(reward))
            done_list.append(done)
            state_list.append(save_state)
            if ep_render and render_img is not None:
                frame = np.rot90(render_img, k=2) if rotate_renders else render_img
                render_list.append(np.ascontiguousarray(frame))
                render_img = env.render()

            obs = next_obs
            if done:
                break

        n_steps = len(obs_list)
        if n_steps == 0:
            continue
        done_list[-1] = True  # every collected segment is treated as a finished episode

        obs_arr = np.asarray(obs_list)
        act_arr = np.asarray(act_list)
        rew_arr = np.asarray(rew_list, dtype=np.float32)
        infos = np.array([{"timestep": t, "episode_id": episode_idx} for t in range(n_steps)], dtype=object)

        np.savez(
            os.path.join(dirs["episodes"], f"benchmark_{episode_idx}.npz"),
            obs=obs_arr,
            actions=act_arr,
            rewards=rew_arr,
            dones=np.asarray(done_list),
            infos=infos,
            probs=np.zeros(n_steps, dtype=np.float32),
        )
        np.save(os.path.join(dirs["rewards"], f"rewards_{episode_idx}.npy"), rew_arr)
        env_states = np.empty(n_steps, dtype=object)
        env_states[:] = state_list
        np.save(os.path.join(dirs["env_states"], f"env_states_{episode_idx}.npy"), env_states, allow_pickle=True)

        if is_text_env:
            payload = build_text_trajectory_payload(
                env_name=env_name,
                episode_num=int(episode_idx),
                env_states=state_list,
                actions=act_arr,
                rewards=rew_arr,
                infos=infos,
                trajectory_bank_path=env_kwargs.get("trajectory_bank_path"),
            )
            if payload is not None:
                save_text_trajectory_json(
                    payload,
                    os.path.join(dirs["text_trajectories"], f"episode_{episode_idx}.json"),
                )
        elif ep_render and render_list:
            renders = np.asarray(render_list)
            _encode_video(renders, os.path.join(dirs["renders"], str(episode_idx)))
            _write_thumbnail(renders, os.path.join(dirs["thumbnails"], f"{episode_idx}.jpg"))

        results.append(
            {
                "start_id": start_id,
                "episode_idx": episode_idx,
                "obs": obs_arr.astype(np.float32, copy=False),
                "actions": act_arr.astype(np.float32, copy=False),
                "rewards": rew_arr,
                "output_name": output_name,
            }
        )

    return results
