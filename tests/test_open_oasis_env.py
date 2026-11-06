from __future__ import annotations

import numpy as np

from rlhfblender.world_models.open_oasis.actions import ACTION_KEYS, action_names, discrete_index_to_one_hot
from rlhfblender.world_models.open_oasis.gym_env import OpenOasisEnv


def test_open_oasis_env_steps_and_restores_state():
    env = OpenOasisEnv(width=64, height=36, max_episode_steps=4)
    obs, info = env.reset(seed=123)

    assert obs.shape == (36, 64, 3)
    assert obs.dtype == np.uint8
    assert info["world_model"] == "open_oasis"

    state = env.get_state()
    next_obs, _, _, truncated, next_info = env.step(action_names().index("forward"))

    assert next_obs.shape == obs.shape
    assert not truncated
    assert next_info["action_name"] == "forward"

    env.set_state(state)
    restored_obs = env.render()
    np.testing.assert_array_equal(restored_obs, obs)


def test_open_oasis_action_encoding_matches_vpt_keys():
    forward = discrete_index_to_one_hot(action_names().index("forward"))
    look_left = discrete_index_to_one_hot(action_names().index("look_left"))

    assert forward.shape == (len(ACTION_KEYS),)
    assert forward[ACTION_KEYS.index("forward")] == 1.0
    assert look_left[ACTION_KEYS.index("cameraX")] < 0.0
