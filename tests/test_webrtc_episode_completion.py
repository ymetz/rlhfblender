import asyncio
import json
from types import SimpleNamespace

import numpy as np
import pytest

from rlhfblender.data_collection.webrtc_demo_session import GymEnvironmentTrack, data_channels


@pytest.mark.parametrize(
    "max_steps,actions,terminated,truncated",
    [
        (100, [2, 2, 1, 2, 2], True, False),  # Reach the MiniGrid goal.
        (1, [2], False, True),  # Reach the time limit before the goal.
        (5, [2, 2, 1, 2, 2], True, True),
    ],
)
def test_demo_stops_at_environment_done(max_steps, actions, terminated, truncated, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    async def exercise():
        exp = SimpleNamespace(
            id=2,
            exp_name="test-completion",
            environment_config={
                "env_wrapper": "minigrid.wrappers.ImgObsWrapper",
                "env_kwargs": {"max_steps": max_steps},
            },
            demo_gen_environment_config={},
        )
        db_env = SimpleNamespace(
            registration_id="MiniGrid-Empty-5x5-v0",
            additional_gym_packages=["minigrid"],
            gym_entry_point="",
        )
        messages = []
        channel = SimpleNamespace(readyState="open", send=lambda message: messages.append(json.loads(message)))
        monkeypatch.setitem(data_channels, "completed-demo", channel)
        track = GymEnvironmentTrack("completed-demo", exp, db_env, target_fps=120)
        restarted = None
        try:
            await track._init_task
            track.handle_control_message(json.dumps({"type": "get_status"}))
            assert messages[-1]["done"] is False
            for action in actions + [0, 2]:  # Queued input must not spill into another episode.
                track.handle_control_message(json.dumps({"type": "action", "action": action}))
            for _ in actions:
                terminal_frame = await track.recv()

            assert track.episode_done
            assert track.step_count == len(actions)
            assert track.env.unwrapped.step_count == len(actions)
            assert track.action_queue.empty()
            assert not track.pressed_keys
            assert messages[-1] == {
                "type": "episode_status", "step_count": len(actions), "done": True,
                "terminated": terminated, "truncated": truncated,
            }
            if terminated:
                assert tuple(track.env.unwrapped.agent_pos) == (3, 3)

            # Further input is ignored, but the terminal frame keeps streaming.
            track.handle_control_message(json.dumps({"type": "keydown", "key": "arrowright"}))
            track.handle_control_message(json.dumps({"type": "action", "action": 1}))
            frozen_frame = await track.recv()
            np.testing.assert_array_equal(frozen_frame.to_ndarray(), terminal_frame.to_ndarray())
            assert track.step_count == len(actions)
            assert track.action_queue.empty()

            # Reconnected clients can recover the completed state.
            track.handle_control_message(json.dumps({"type": "get_status"}))
            assert messages[-1]["done"] is True

            path = track.save_demo_data()
            assert path is not None
            with np.load(path, allow_pickle=True) as saved:
                assert saved["actions"].tolist() == actions
                assert saved["dones"].tolist() == [False] * (len(actions) - 1) + [True]
                assert saved["episode_lengths"].tolist() == [len(actions)]

            restarted = GymEnvironmentTrack("restarted-demo", exp, db_env, target_fps=120)
            await restarted._init_task
            assert not restarted.episode_done
            assert restarted.step_count == 0
            assert tuple(restarted.env.unwrapped.agent_pos) == (1, 1)
        finally:
            track.stop()
            if restarted is not None:
                restarted.stop()

    asyncio.run(exercise())
