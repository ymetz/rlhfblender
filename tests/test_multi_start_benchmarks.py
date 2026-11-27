"""Unit tests for the nested multi-start benchmark scheme (`Experiment > N Checkpoints > K Starts > L Rollouts`)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from rlhfblender.data_collection.sampler import Sampler
from rlhfblender.data_models.global_models import Environment, Experiment
from rlhfblender.projections.projection_handler import ProjectionHandler
from rlhfblender.utils.benchmark_paths import (
    build_projection_hash,
    get_benchmark_dir,
    list_available_episodes,
    list_available_start_ids,
    load_start_states_metadata,
    resolve_artifact_path,
    resolve_initial_state_path,
    resolve_projection_cache_path,
    save_start_states_metadata,
)


def test_benchmark_paths_nested_and_legacy_fallback(tmp_path: Path) -> None:
    data_root = tmp_path / "data"

    # Legacy flat layout for start_id=0
    legacy_cp_dir = data_root / "episodes" / "CartPole-v1" / "CartPole-v1_7_1000"
    legacy_cp_dir.mkdir(parents=True)
    legacy_ep = legacy_cp_dir / "benchmark_0.npz"
    np.savez(legacy_ep, obs=np.zeros((3, 4), dtype=np.float32))

    assert resolve_artifact_path("episodes", "CartPole-v1", 7, 1000, 0, start_id=0, data_root=data_root) == legacy_ep
    assert list_available_start_ids("CartPole-v1", 7, checkpoint_step=1000, data_root=data_root) == [0]
    assert list_available_episodes("CartPole-v1", 7, 1000, start_id=0, data_root=data_root) == [0]

    # Nested multi-start layout
    for sid in (0, 1, 2):
        start_dir = get_benchmark_dir("episodes", "llm-chunk-traj-v0", 124, 2000, start_id=sid, data_root=data_root, for_write=True)
        start_dir.mkdir(parents=True, exist_ok=True)
        for ep in range(8):
            np.savez(start_dir / f"benchmark_{ep}.npz", obs=np.ones((4, 8), dtype=np.float32) * (sid + 1))

    save_start_states_metadata(
        env_name="llm-chunk-traj-v0",
        benchmark_id=124,
        start_states=[
            {"start_id": 0, "short_label": "Prompt 1", "subtitle": "Bayes Screening", "kind": "prompt"},
            {"start_id": 1, "short_label": "Prompt 2", "subtitle": "SQL Auth Review", "kind": "prompt"},
            {"start_id": 2, "short_label": "Prompt 3", "subtitle": "Queue Tail Latency", "kind": "prompt"},
        ],
        rollouts_per_start=8,
        data_root=data_root,
    )

    assert list_available_start_ids("llm-chunk-traj-v0", 124, checkpoint_step=2000, data_root=data_root) == [0, 1, 2]
    assert list_available_episodes("llm-chunk-traj-v0", 124, 2000, start_id=2, data_root=data_root) == list(range(8))

    meta = load_start_states_metadata("llm-chunk-traj-v0", 124, checkpoint_step=2000, data_root=data_root)
    assert [m["start_id"] for m in meta] == [0, 1, 2]
    assert meta[1]["label"] == "Prompt 2"
    assert meta[1]["subtitle"] == "SQL Auth Review"
    assert meta[1]["episode_count"] == 8

    # Initial state legacy fallback vs nested write path
    legacy_init = data_root / "initial_states" / "metaworld-sweep-into-v3_1_initial_state.pkl"
    legacy_init.parent.mkdir(parents=True, exist_ok=True)
    legacy_init.write_bytes(b"legacy")
    assert resolve_initial_state_path("metaworld-sweep-into-v3", 1, start_id=0, data_root=data_root) == legacy_init
    nested_init = resolve_initial_state_path("metaworld-sweep-into-v3", 1, start_id=0, data_root=data_root, for_write=True)
    assert nested_init.name == "start_0.pkl"

    # Projection cache legacy fallback vs canonical s<id> hash
    proj_dir = data_root / "saved_projections"
    proj_dir.mkdir(parents=True, exist_ok=True)
    legacy_proj = proj_dir / "metaworld-sweep-into-v3_1_100000_PCA.npz"
    legacy_proj.write_bytes(b"proj")
    assert resolve_projection_cache_path(proj_dir, "metaworld-sweep-into-v3", 1, 100000, "PCA", start_id=0) == legacy_proj
    assert build_projection_hash("llm-chunk-traj-v0", 124, 2000, "PCA", start_id=1) == "llm-chunk-traj-v0_124_2000_s1_PCA"


def test_sampler_discovers_all_starting_positions_in_order(tmp_path: Path) -> None:
    renders_root = tmp_path / "renders"
    for ckpt in (0, 2000):
        for sid in (0, 1, 2):
            rdir = renders_root / "llm-chunk-traj-v0" / f"llm-chunk-traj-v0_124_{ckpt}" / f"start_{sid}"
            rdir.mkdir(parents=True, exist_ok=True)
            for ep in range(3):
                (rdir / f"{ep}.mp4").write_bytes(b"mp4")

    exp = Experiment(
        id=124,
        exp_name="LLM-Chunk-Trajectory-PPO",
        env_id="llm-chunk-traj-v0",
        checkpoint_list=["0", "2000"],
    )
    env = Environment(env_name="LLM Chunk", registration_id="llm-chunk-traj-v0")
    sampler = Sampler(exp, env, saved_episode_dir=str(renders_root))

    eps = sampler.get_full_episode_list()
    assert len(eps) == 2 * 3 * 3
    assert [(e.checkpoint_step, e.start_id, e.episode_num) for e in eps[:6]] == [
        (0, 0, 0),
        (0, 0, 1),
        (0, 0, 2),
        (0, 1, 0),
        (0, 1, 1),
        (0, 1, 2),
    ]


def test_projection_handler_maps_identical_start_observations_to_exact_same_2d_coord() -> None:
    rng = np.random.default_rng(7)
    shared_start = rng.normal(size=(1, 12)).astype(np.float32)
    rollouts = []
    for _ in range(8):
        steps = [shared_start[0]]
        cur = shared_start[0].copy()
        for _step in range(5):
            cur = cur + rng.normal(scale=0.25, size=12).astype(np.float32)
            steps.append(cur)
        rollouts.append(np.stack(steps, axis=0))
    all_obs = np.concatenate(rollouts, axis=0)

    for method in ("PCA", "UMAP"):
        handler = ProjectionHandler(projection_method=method, projection_props={"n_components": 2})
        coords = handler.fit(all_obs, sequence_length=1)
        start_coords = coords[0::6]
        assert start_coords.shape == (8, 2)
        for i in range(1, 8):
            assert np.array_equal(start_coords[0], start_coords[i]), f"{method} start mismatch at rollout {i}"

        # Transforming a second checkpoint sharing the same initial observation must also match bit-for-bit
        new_rollout = np.vstack([shared_start, rng.normal(size=(5, 12)).astype(np.float32)])
        transformed = handler.transform(new_rollout)
        assert np.array_equal(transformed[0], start_coords[0])


def test_vecenv_episode_recorder_preserves_exact_shared_start_across_rollouts_and_checkpoints(tmp_path: Path) -> None:
    import gymnasium as gym
    from multi_type_feedback.save_reset_wrapper import SaveResetEnvWrapper
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    import rlhfblender.data_collection.llm_text_trajectory_env  # noqa: F401
    from rlhfblender.data_collection.episode_recorder import EpisodeRecorder
    from rlhfblender.data_models.agent import RandomAgent

    base_vec = DummyVecEnv([lambda: SaveResetEnvWrapper(gym.make("llm-chunk-traj-v0"))])
    vec_env = VecNormalize(base_vec, norm_obs=True, norm_reward=True)
    # Seed non-trivial running stats, then ensure EpisodeRecorder freezes them across rollouts & checkpoints
    vec_env.reset()
    for _ in range(10):
        vec_env.step([vec_env.action_space.sample()])

    agent = RandomAgent(vec_env.observation_space, vec_env.action_space, vec_env)
    init_state_file = tmp_path / "start_0.pkl"

    rec1 = EpisodeRecorder(
        agent=agent,
        env=vec_env,
        n_eval_episodes=4,
        max_steps=10,
        save_path=str(tmp_path / "ckpt_1"),
        overwrite=True,
        render=False,
        reset_to_initial_state=True,
        persistent_initial_state_path=str(init_state_file),
        initial_seed=123,
    )
    rec1.record_episodes()

    rec2 = EpisodeRecorder(
        agent=agent,
        env=vec_env,
        n_eval_episodes=4,
        max_steps=10,
        save_path=str(tmp_path / "ckpt_2"),
        overwrite=True,
        render=False,
        reset_to_initial_state=True,
        persistent_initial_state_path=str(init_state_file),
        initial_seed=999,
    )
    rec2.record_episodes()
    vec_env.close()

    d1 = np.load(tmp_path / "ckpt_1.npz", allow_pickle=True)
    d2 = np.load(tmp_path / "ckpt_2.npz", allow_pickle=True)
    starts1 = [0] + [i + 1 for i, done in enumerate(d1["dones"][:-1]) if done]
    starts2 = [0] + [i + 1 for i, done in enumerate(d2["dones"][:-1]) if done]
    assert len(starts1) == 4 and len(starts2) == 4

    ref_obs0 = d1["obs"][starts1[0]]
    for idx in starts1[1:]:
        assert np.array_equal(ref_obs0, d1["obs"][idx])
    for idx in starts2:
        assert np.array_equal(ref_obs0, d2["obs"][idx])


def test_dash_driving_gym_registration_and_dynamic_rlhf_init(tmp_path: Path, monkeypatch) -> None:
    from types import SimpleNamespace

    import gymnasium as gym
    from multi_type_feedback.dynamic_rlhf_human import DynamicRLHF
    from train_baselines.exp_manager import ExperimentManager

    from rlhfblender.data_collection.dash_driving_gym_env import DashDrivingGymEnv
    from rlhfblender.data_collection.environment_handler import _register_builtin_custom_envs
    from rlhfblender.routes.dynamic_rlhf import effective_rl_hyperparams

    class _FakeDashRuntime:
        def env_reset(self, options):
            return {"observation": {"speed": 10.0, "latitude": 1.85, "nearestObstacleDistance": 45.0}, "info": {}}

        def env_step(self, payload):
            return {
                "observation": {"speed": 10.2, "latitude": 1.80, "nearestObstacleDistance": 44.0},
                "reward": 0.5,
                "terminated": False,
                "truncated": False,
                "info": {},
            }

        def close(self, timeout: float = 20.0) -> None:
            pass

    monkeypatch.setattr(
        DashDrivingGymEnv,
        "_ensure_runtime",
        lambda self: setattr(self, "_runtime", self._runtime or _FakeDashRuntime()),
    )

    _register_builtin_custom_envs()
    assert "dash-driving-v0" in gym.envs.registry

    hp = effective_rl_hyperparams("ppo", None, env_id="dash-driving-v0")
    assert hp is not None and hp["n_envs"] == 1

    em = ExperimentManager(
        args=SimpleNamespace(),
        algo="ppo",
        env_id="dash-driving-v0",
        log_folder=str(tmp_path),
        vec_env_type="dummy",
        hyperparams=hp,
    )
    loaded_hp = em.get_hyperparam_config_for_algo()
    assert loaded_hp["policy"] == "MlpPolicy"

    drlhf = DynamicRLHF(
        oracle=None,
        env_name="dash-driving-v0",
        env_kwargs={},
        algorithm="ppo",
        feedback_types=["evaluative", "comparative", "demonstrative", "descriptive"],
        nr_of_iterations=2,
        n_feedback_per_iteration=10,
        feedback_buffer_size=100,
        rl_steps_per_iteration=512,
        reward_training_epochs=2,
        device="cpu",
        num_ensemble_models=2,
        initial_feedback_count=10,
        seed=42,
        exp_manager=em,
    )
    assert drlhf.rl_agent is not None
    drlhf.rl_agent.get_env().close()


