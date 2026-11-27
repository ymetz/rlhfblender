import asyncio
from types import SimpleNamespace

from rlhfblender.projections.state_query_engine import (
    evaluate_query_ast,
    extract_checkpoint_query_context,
    parse_natural_query,
)


def _synthetic_context():
    return {
        "env_id": "metaworld-sweep-into-v3",
        "is_robotics": True,
        "physical_units": True,
        "total_states": 6,
        "episode_nums": [0, 1],
        "episode_indices": [0, 0, 0, 1, 1, 1],
        "features": {
            "arm_x": [-0.18, -0.12, -0.08, 0.14, 0.20, 0.25],
            "arm_y": [0.60, 0.70, 0.81, 0.45, 0.46, 0.46],
            "arm_z": [0.16, 0.09, 0.09, 0.20, 0.21, 0.22],
            "gripper_open": [0.95, 0.35, 0.35, 1.0, 1.0, 1.0],
            "arm_to_puck_dist": [0.16, 0.05, 0.04, 0.30, 0.32, 0.34],
            "puck_to_goal_dist": [0.20, 0.11, 0.04, 0.24, 0.24, 0.24],
            "action_dx": [-0.6, -0.4, 0.0, 0.5, 0.4, 0.3],
            "env_reward": [0.1, 1.0, 9.0, 0.05, 0.04, 0.03],
            "step": [0, 1, 2, 0, 1, 2],
        },
        "state_vectors": [
            [-1.2, 0.2],
            [-1.0, 0.5],
            [-0.9, 0.9],
            [1.1, -0.5],
            [1.2, -0.6],
            [1.3, -0.6],
        ],
        "action_vectors": [
            [-0.6, 0.4, -0.5, 0.7],
            [-0.4, 0.6, -0.1, 0.8],
            [0.0, 0.5, 0.0, 0.8],
            [0.5, -0.1, 0.2, -0.8],
            [0.4, 0.0, 0.1, -0.8],
            [0.3, 0.0, 0.0, -0.8],
        ],
    }


def test_parse_and_evaluate_robotics_spatial_queries():
    ctx = _synthetic_context()

    left_ast = parse_natural_query("robot arm on the left", is_robotics=True, physical_units=True)
    left_res = evaluate_query_ast(left_ast, ctx)
    assert left_res["matched_state_indices"] == [0, 1, 2]
    assert left_res["matched_episode_indices"] == [0]

    right_ast = parse_natural_query("robot arm on the right", is_robotics=True, physical_units=True)
    right_res = evaluate_query_ast(right_ast, ctx)
    assert right_res["matched_state_indices"] == [3, 4, 5]
    assert right_res["matched_episode_indices"] == [1]


def test_parse_and_evaluate_transitions_and_trajectories():
    ctx = _synthetic_context()

    trans_ast = parse_natural_query("states with actions moving left", is_robotics=True, physical_units=True)
    assert trans_ast["target"] == "transitions"
    trans_res = evaluate_query_ast(trans_ast, ctx)
    assert trans_res["matched_state_indices"] == [0, 1]

    traj_ast = parse_natural_query("trajectories where puck reaches goal", is_robotics=True, physical_units=True)
    assert traj_ast["target"] == "trajectories"
    traj_res = evaluate_query_ast(traj_ast, ctx)
    assert traj_res["matched_episode_indices"] == [0]
    assert traj_res["matched_state_indices"] == [0, 1, 2]


def test_similarity_and_difference_landmarks():
    ctx = _synthetic_context()

    sim_ast = parse_natural_query(
        "all states with state similar to selected state",
        is_robotics=True,
        physical_units=True,
    )
    sim_res = evaluate_query_ast(sim_ast, ctx, selected_state_index=4)
    assert 4 in sim_res["matched_state_indices"]
    assert all(idx >= 3 for idx in sim_res["matched_state_indices"])

    diff_act_ast = parse_natural_query(
        "states with actions where action is different from selected state",
        is_robotics=True,
        physical_units=True,
    )
    diff_act_res = evaluate_query_ast(diff_act_ast, ctx, selected_state_index=0)
    assert all(idx >= 3 for idx in diff_act_res["matched_state_indices"])


def test_extract_real_metaworld_checkpoint_if_present():
    exp = SimpleNamespace(id=108, env_id="metaworld-sweep-into-v3", framework="StableBaselines3")
    ctx = asyncio.run(extract_checkpoint_query_context(exp, 250000))
    if ctx["total_states"] > 0:
        assert ctx["is_robotics"] is True
        assert ctx["physical_units"] is True
        assert "arm_x" in ctx["features"]
        assert "puck_to_goal_dist" in ctx["features"]
        assert len(ctx["features"]["arm_x"]) == ctx["total_states"]
