"""Compatibility tests for newly integrated RLHF-Blender environments."""

from __future__ import annotations

import pickle
from types import SimpleNamespace

import numpy as np
import pytest
from multi_type_feedback.utils import TrainingUtils
from train_baselines.exp_manager import ExperimentManager

from rlhfblender.data_collection import environment_handler


def test_llm_chunk_trajectory_env_end_to_end():
    env = TrainingUtils.setup_environment("llm-chunk-traj-v0", seed=7, env_kwargs={"render_mode": "rgb_array"})
    try:
        obs, info = env.reset(seed=7)
        assert env.observation_space.contains(obs)
        assert obs.shape == (40,)
        assert "mission" in info and len(info["mission"]) > 0

        saved = env.save_state(observation=obs)
        blob = pickle.dumps(saved)
        assert len(blob) > 0

        next_obs, reward, terminated, truncated, step_info = env.step(0)
        assert env.observation_space.contains(next_obs)
        assert isinstance(reward, float)
        assert not terminated and not truncated
        assert "chunk_text" in step_info and len(step_info["chunk_text"]) > 10

        frame = env.render()
        assert frame is not None
        assert frame.ndim == 3 and frame.shape[2] == 3 and frame.dtype == np.uint8

        # Restore initial state and verify identical deterministic transition
        restored_obs = env.load_state(pickle.loads(blob))
        assert np.allclose(restored_obs, obs)
        replay_obs, replay_reward, _, _, _ = env.step(0)
        assert np.allclose(replay_obs, next_obs)
        assert np.isclose(replay_reward, reward)
    finally:
        env.close()


@pytest.mark.parametrize("env_id,expected_obs_dim", [("highway-intersection-v1", 40), ("highway-merge-v0", 25)])
def test_tactical_traffic_envs_flattened_and_picklable(env_id: str, expected_obs_dim: int):
    env = TrainingUtils.setup_environment(env_id, seed=3, env_kwargs={"render_mode": "rgb_array"})
    try:
        obs, info = env.reset(seed=3)
        assert obs.shape == (expected_obs_dim,)
        assert env.observation_space.contains(obs)
        assert "mission" in info

        # Render attaches offscreen viewer; state snapshot must still be cleanly picklable
        frame = env.render()
        assert frame is not None and frame.ndim == 3 and frame.dtype == np.uint8

        saved = env.save_state(observation=obs)
        blob = pickle.dumps(saved)
        restored = env.load_state(pickle.loads(blob))
        assert restored.shape == (expected_obs_dim,)

        action = env.action_space.sample()
        next_obs, reward, _, _, _ = env.step(action)
        assert next_obs.shape == (expected_obs_dim,)
        assert np.isfinite(reward)
    finally:
        env.close()


def test_tactical_intersection_multi_step_episode_lengths():
    env = TrainingUtils.setup_environment("highway-intersection-v1", seed=11, env_kwargs={"render_mode": "none"})
    try:
        for ep in range(5):
            obs, info = env.reset(seed=100 + ep)
            assert info["min_gap_m"] >= 20.0, f"Spawned too close to traffic: {info['min_gap_m']}"
            assert not info["crashed"]
            steps = 0
            for _ in range(65):
                action = env.action_space.sample()
                obs, _, terminated, truncated, _ = env.step(action)
                steps += 1
                if terminated or truncated:
                    break
            assert steps >= 10, f"Episode {ep} terminated prematurely after {steps} step(s)"

        # Verify braking (-1) vs throttle (+1) actually modulates ego speed
        env.reset(seed=42)
        _, _, _, _, brake_info = env.step(np.array([-1.0, 0.0], dtype=np.float32))
        env.reset(seed=42)
        _, _, _, _, accel_info = env.step(np.array([1.0, 0.0], dtype=np.float32))
        assert accel_info["speed"] > brake_info["speed"] + 1.5
    finally:
        env.close()


def test_lunar_lander_continuous_v3_save_restore_and_vec_env():
    vec_env = environment_handler.get_environment("LunarLanderContinuous-v3", n_envs=1)
    try:
        obs = vec_env.reset()
        assert obs.shape == (1, 8)
        single_env = vec_env.envs[0]
        saved = single_env.save_state(observation=obs[0])
        blob = pickle.dumps(saved)
        restored = single_env.load_state(pickle.loads(blob))
        assert restored.shape == (8,)
    finally:
        vec_env.close()


@pytest.mark.parametrize(
    "env_id,algo",
    [
        ("llm-chunk-traj-v0", "ppo"),
        ("highway-intersection-v1", "ppo"),
        ("highway-intersection-v1", "sac"),
        ("LunarLanderContinuous-v3", "ppo"),
        ("LunarLanderContinuous-v3", "sac"),
    ],
)
def test_experiment_manager_hyperparams_registered(tmp_path, env_id: str, algo: str):
    exp_manager = ExperimentManager(
        args=SimpleNamespace(),
        algo=algo,
        env_id=env_id,
        log_folder=str(tmp_path / "logs"),
    )
    hyperparams, _ = exp_manager.read_hyperparameters()
    assert "policy" in hyperparams


def test_db_backed_structured_obs_norm_wrapper_unifies_start_states():
    obs_norm_cfg = {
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

    vec_env = environment_handler.get_environment(
        "highway-intersection-v1",
        n_envs=1,
        environment_config={"observation_normalization": obs_norm_cfg},
    )
    live_env = TrainingUtils.setup_environment(
        "highway-intersection-v1",
        seed=5,
        env_kwargs={"render_mode": "none", "observation_normalization": obs_norm_cfg},
    )
    try:
        # Collect 8 distinct initial states and verify they cluster tightly instead of splitting by slot count
        starts = []
        for s in range(8):
            obs_s, _ = live_env.reset(seed=200 + s)
            assert np.all(np.abs(obs_s) <= 1.5 + 1e-6)
            starts.append(obs_s)

        pairwise_dists = [
            float(np.linalg.norm(starts[i] - starts[j]))
            for i in range(len(starts))
            for j in range(i + 1, len(starts))
        ]
        assert max(pairwise_dists) < 0.75, f"Start states still split too far apart: max={max(pairwise_dists):.3f}"

        # Verify SaveResetEnvWrapper recomputes normalized obs even when saved without explicit observation
        single_env = vec_env.envs[0]
        obs0 = vec_env.reset()[0]
        state_only = single_env.save_state(observation=None)
        restored_obs = single_env.load_state(state_only)
        assert np.allclose(restored_obs, obs0, atol=1e-5)
    finally:
        vec_env.close()
        live_env.close()


def test_llm_text_trajectory_json_export_and_custom_chunk(tmp_path) -> None:
    """Verify JSON text trajectory export (including SB3 auto-reset terminal reconstruction) and custom chunk stepping."""
    from rlhfblender.data_collection.llm_text_trajectory_env import (
        LLMChunkTrajectoryEnv,
        build_text_trajectory_payload,
        is_text_environment_id,
        save_text_trajectory_json,
    )

    assert is_text_environment_id("llm-chunk-traj-v0")
    assert not is_text_environment_id("LunarLanderContinuous-v3")

    env = LLMChunkTrajectoryEnv(render_mode=None, task_index=1)
    obs, _ = env.reset(seed=7)
    states = [env.get_state()]
    actions = []
    rewards = []

    for step_idx in range(4):
        act = step_idx % 2
        obs, rew, term, trunc, _ = env.step(act)
        actions.append(act)
        rewards.append(rew)
        states.append(env.get_state())
        assert not (term or trunc)

    # Simulate SB3 VecEnv auto-reset on the 5th (terminal) action:
    actions.append(0)
    rewards.append(0.8)
    # Trailing state slot after VecEnv auto-reset jumps to a different task at stage 0
    env.reset(options={"task_index": 3})
    states.append(env.get_state())
    actions.append(0)
    rewards.append(0.0)

    payload = build_text_trajectory_payload(
        env_name="llm-chunk-traj-v0",
        episode_num=2,
        env_states=states,
        actions=actions,
        rewards=rewards,
    )
    assert payload is not None
    assert len(payload["steps"]) == 6
    assert len(payload["steps"][0]["chunks"]) == 0
    # Terminal step 5 must have all 5 emitted chunks reconstructed cleanly despite auto-reset!
    assert len(payload["steps"][5]["chunks"]) == 5
    assert payload["steps"][5]["task_id"] == payload["task_id"]

    out_json = save_text_trajectory_json(payload, tmp_path / "episode_2.json")
    assert out_json.is_file()

    # Also verify custom text authoring embeds cleanly into 40-D obs space
    env.reset(options={"task_index": 1})
    custom_obs, custom_rew, _, _, info = env.step_with_custom_text(
        0, custom_text="Use parameterized queries (`?` placeholders) instead of f-strings."
    )
    assert custom_obs.shape == (40,)
    assert np.isfinite(custom_obs).all()
    assert "parameterized queries" in info["chunk_text"]
    assert np.isfinite(custom_rew)


def test_reasoning_trace_chunking_and_terminal_obs_recovery() -> None:
    """Verify raw reasoning trace chunking, strategy classification, and terminal observation recovery."""
    from rlhfblender.data_collection.llm_text_trajectory_env import (
        build_compact_text_graph_metadata,
        build_text_trajectory_payload,
        classify_reasoning_chunk_strategy,
        restore_text_terminal_observations,
        segment_reasoning_trace,
    )

    raw_cot = (
        "Let's define events explicitly: P(D)=0.001 and P(+|D)=0.99. "
        "First, out of 100,000 patients, 100 have D so 99 test positive, while 999 healthy patients test false positive. "
        "Therefore, P(D|+) = 99 / 1,098 = 9.02%. "
        "Sanity check: the 1% false-positive rate acts on 99.9% of the population. "
        "Final answer: ~9.0% posterior probability; order a confirmatory test."
    )
    chunks = segment_reasoning_trace(raw_cot, max_chunks=5)
    assert len(chunks) >= 3
    assert chunks[0]["stage_label"] == "Problem Framing"
    assert chunks[-1]["stage_label"] == "Actionable Takeaway"

    act_shortcut, strat_shortcut, _ = classify_reasoning_chunk_strategy(
        "Your 99% intuition is right on track and practically undeniable!"
    )
    assert act_shortcut == 3
    assert strat_shortcut == "confident_shortcut"

    # Single-step raw CoT info payload should auto-segment into multi-stage steps
    seg_payload = build_text_trajectory_payload(
        env_name="text-traj-cot-v0",
        episode_num=0,
        infos=[{"prompt": "Compute posterior P(D|+).", "full_text": raw_cot}],
    )
    assert seg_payload is not None
    assert len(seg_payload["steps"]) == len(chunks) + 1
    compact = build_compact_text_graph_metadata(seg_payload)
    assert compact is not None
    assert len(compact["steps"]) == len(seg_payload["steps"])

    # Verify terminal observation recovery replaces SB3 VecEnv auto-reset row
    fake_obs = np.zeros((3, 40), dtype=np.float32)
    fake_obs[1, 32] = 0.8
    true_term = np.ones((40,), dtype=np.float32)
    restored = restore_text_terminal_observations(
        fake_obs,
        dones=[False, False, True],
        infos=[{}, {}, {"terminal_observation": true_term}],
    )
    assert np.allclose(restored[2], true_term)
    assert np.allclose(fake_obs[2], 0.0)


def test_olmo3_think_rollout_benchmark_artifacts() -> None:
    """Verify ingested `Olmo-3-7B-Think-RLVR` (`olmo3-think-traj-v0`) episodes, text traces, and projection/graph routes."""
    import asyncio
    import json
    from pathlib import Path

    from rlhfblender.data_collection.llm_text_trajectory_env import (
        build_compact_text_graph_metadata,
        is_text_environment_id,
    )
    from rlhfblender.routes import projection as proj_route

    assert is_text_environment_id("olmo3-think-traj-v0")

    txt_root = Path("data/text_trajectories/olmo3-think-traj-v0")
    if not txt_root.is_dir():
        pytest.skip("Olmo-3 rollout benchmark not yet ingested in data/text_trajectories")

    ep_files = sorted(txt_root.glob("olmo3-think-traj-v0_*_0/start_0/episode_*.json"))
    assert len(ep_files) == 8, f"Expected 8 episodes for ckpt 0 start_0, found {len(ep_files)}"

    doc = json.loads(ep_files[0].read_text(encoding="utf-8"))
    assert doc["env_name"] == "olmo3-think-traj-v0"
    assert len(doc["available_actions"]) == 5
    assert len(doc["steps"]) == 6

    compact = build_compact_text_graph_metadata(doc)
    assert compact is not None
    assert len(compact["steps"]) == 6
    assert compact["steps"][0]["stage_label"] == "Initial Prompt"
    assert compact["steps"][-1]["stage_idx"] == 5

    # Extract benchmark_id from folder name `olmo3-think-traj-v0_<id>_0`
    exp_id = int(ep_files[0].parent.parent.name.split("_")[-2])

    async def _verify_routes():
        await proj_route.database.connect()
        try:
            fwd = await proj_route.generate_projection(
                benchmark_id=exp_id,
                checkpoint_step=450,
                projection_method="PCA",
                start_id=0,
            )
            assert len(fwd["projection"]) == 48  # 8 episodes * 6 steps
            assert len(fwd["available_start_states"]) == 3
            assert len(fwd["text_trajectories"]) == 8
            assert fwd["action_space_info"]["shape"] == [5]

            grid = await proj_route.load_grid_projection_data(
                benchmark_id=exp_id,
                checkpoint_step=450,
                projection_method="PCA",
                start_id=0,
            )
            assert len(grid["original_coordinates"]) == 48
            assert len(grid["grid_predictions"]) == 400
            assert len(grid["grid_uncertainties"]) == 400
        finally:
            await proj_route.database.disconnect()

    asyncio.run(_verify_routes())


