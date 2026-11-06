import asyncio
import json
from types import SimpleNamespace

import gymnasium as gym
import minigrid  # noqa: F401 -- register environments
import numpy as np
import pytest
from minigrid.wrappers import ImgObsWrapper
from multi_type_feedback.save_reset_wrapper import SaveResetEnvWrapper

from rlhfblender.data_collection.webrtc_demo_session import GymEnvironmentTrack
from rlhfblender.projections.generate_projections import compute_projection
from rlhfblender.projections.projection_handler import ProjectionHandler
from rlhfblender.utils import convert_to_serializable


@pytest.mark.parametrize("shape", [(6, 7, 7, 3), (6, 7, 7), (6, 1, 7, 7, 3), (1, 7, 7, 3)])
def test_grid_projection_preserves_timesteps_and_input(shape):
    observations = np.random.default_rng(1).integers(0, 10, shape, dtype=np.uint8)
    original = observations.copy()
    steps = len(observations)
    data = dict(
        obs=observations, features=np.array([]), probs=np.ones((steps, 1)),
        dones=np.ones(steps, dtype=bool), renders=np.array([]), actions=np.zeros(steps),
    )
    result = asyncio.run(compute_projection(data, projection_method="PCA"))
    assert np.asarray(result["projection"]).shape == (steps, 2)
    assert len(result["labels"]) == steps
    assert result["episode_indices"] == list(range(steps))
    assert np.isfinite(result["projection"]).all()
    np.testing.assert_array_equal(observations, original)


def test_legacy_babyai_dictionary_observations():
    observations = np.empty(5, dtype=object)
    for i in range(5):
        observations[i] = np.array({"image": np.full((7, 7, 3), i), "mission": "go to the goal"}, dtype=object)
    result = asyncio.run(compute_projection(dict(
        obs=observations, features=np.array([]), probs=np.ones(5),
        dones=np.array([False] * 4 + [True]), renders=np.array([]), actions=np.zeros(5),
    ), projection_method="PCA"))
    assert np.asarray(result["projection"]).shape == (5, 2)
    assert np.asarray(result["transition_projection"]).shape == (5, 2)


def test_scalar_and_sequence_projections_keep_sample_axis():
    handler = ProjectionHandler("PCA")
    assert handler.fit(np.arange(4), sequence_length=1).shape == (4, 2)
    assert handler.fit(np.arange(12).reshape(4, 3), sequence_length=3).shape == (4, 2)


def test_discrete_action_space_details_are_json_serializable():
    payload = convert_to_serializable({"action_space": {"shape": (np.int64(7),)}, "action": np.int64(2)})
    assert json.loads(json.dumps(payload)) == {"action_space": {"shape": [7]}, "action": 2}


def test_legacy_dictionary_demo_artifacts(tmp_path, monkeypatch):
    from rlhfblender.routes.demo_generation import DemoArtifactsContext, _prepare_demo_artifacts

    monkeypatch.chdir(tmp_path)
    observations = np.empty(2, dtype=object)
    observations[:] = [{"image": np.full((7, 7, 3), i), "mission": "go to the goal"} for i in range(2)]
    demo_path = tmp_path / "demo.npz"
    np.savez(demo_path, obs=observations, actions=[0, 2], rewards=[0, 0], dones=[False, True])
    result = _prepare_demo_artifacts(DemoArtifactsContext(
        session_id="legacy-babyai", experiment_id=2, environment_id="BabyAI-MiniBossLevel-v0",
    ), demo_path)
    assert result["num_steps"] == 2
    assert np.asarray(result["projection"]).shape == (2, 2)


def test_minigrid_snapshots_and_restored_observations():
    env = SaveResetEnvWrapper(ImgObsWrapper(gym.make("MiniGrid-Empty-5x5-v0", render_mode="rgb_array")))
    try:
        env.reset(seed=42)
        env.step(2)
        saved = env.save_state()
        expected_grid = saved["state"]["grid"].encode().copy()
        expected_image = env.unwrapped.gen_obs()["image"].copy()
        env.unwrapped.grid.set(0, 0, None)
        np.testing.assert_array_equal(saved["state"]["grid"].encode(), expected_grid)
        env.step(1)
        restored = env.load_state(saved)
        np.testing.assert_array_equal(saved["state"]["grid"].encode(), expected_grid)
        np.testing.assert_array_equal(restored, expected_image)
        assert env.unwrapped.step_count == 1
        assert env.unwrapped.grid is not saved["state"]["grid"]
    finally:
        env.close()


@pytest.mark.parametrize("env_id", ["MiniGrid-Empty-5x5-v0", "BabyAI-GoToRedBallGrey-v0"])
def test_webrtc_grid_actions_render_restore_and_save(env_id, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    async def exercise():
        exp = SimpleNamespace(id=2, exp_name="test-grid", environment_config={
            "env_wrapper": "minigrid.wrappers.ImgObsWrapper",
        }, demo_gen_environment_config={})
        db_env = SimpleNamespace(registration_id=env_id, additional_gym_packages=["minigrid"], gym_entry_point="")
        track = GymEnvironmentTrack("test-grid", exp, db_env, target_fps=120)
        corrected = None
        try:
            await track._init_task
            assert track.env is not None
            direction = track.env.unwrapped.agent_dir
            track.handle_control_message(json.dumps({"type": "keydown", "key": "arrowright"}))
            await track.recv()
            await track.recv()
            assert track.step_count == 1  # holding a key does not step at video FPS
            assert track.env.unwrapped.agent_dir == (direction + 1) % 4
            track.handle_control_message(json.dumps({"type": "keyup", "key": "arrowright"}))
            track.handle_control_message(json.dumps({"type": "action", "action": 0}))
            frame = await track.recv()
            assert frame.width == 480 and frame.height == 360
            assert track.env.unwrapped.agent_dir == direction
            state = track.env.save_state()["state"]
            corrected = GymEnvironmentTrack("test-correction", exp, db_env, initial_state=state, target_fps=120)
            await corrected._init_task
            assert corrected.obs is not None
            np.testing.assert_array_equal(corrected.obs, track.obs)
            corrected.handle_control_message(json.dumps({"type": "action", "action": 1}))
            await corrected.recv()
            path = corrected.save_demo_data()
            assert path is not None
            with np.load(path, allow_pickle=True) as data:
                assert data["actions"].tolist() == [1]
                assert data["obs"].shape == (1, 7, 7, 3)
                assert len(data["env_states"]) == 1
        finally:
            track.stop()
            if corrected is not None:
                corrected.stop()

    asyncio.run(exercise())
