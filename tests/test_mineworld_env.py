from __future__ import annotations

import numpy as np

from rlhfblender.world_models.mineworld_actions import action_names, discrete_index_to_action_dict
from rlhfblender.world_models.mineworld_env import MineWorldEnv


def test_mineworld_env_steps_and_restores_state():
    env = MineWorldEnv(width=96, height=56, max_episode_steps=4)
    obs, info = env.reset(seed=123)

    assert obs.shape == (56, 96, 3)
    assert obs.dtype == np.uint8
    assert info["world_model"] == "mineworld"

    state = env.get_state()
    next_obs, _, _, truncated, next_info = env.step(action_names().index("forward"))

    assert next_obs.shape == obs.shape
    assert not truncated
    assert next_info["action_name"] == "forward"

    env.set_state(state)
    np.testing.assert_array_equal(env.render(), obs)


def test_mineworld_action_dict_matches_expected_keys():
    action = discrete_index_to_action_dict(action_names().index("forward_look_left"))

    assert action["forward"] == 1
    assert action["camera"] == [0, -10]
    assert action["attack"] == 0
