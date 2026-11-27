from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np

MINEWORLD_ACTION_KEYS = [
    "ESC",
    "back",
    "drop",
    "forward",
    "hotbar.1",
    "hotbar.2",
    "hotbar.3",
    "hotbar.4",
    "hotbar.5",
    "hotbar.6",
    "hotbar.7",
    "hotbar.8",
    "hotbar.9",
    "inventory",
    "jump",
    "left",
    "right",
    "sneak",
    "sprint",
    "swapHands",
    "attack",
    "use",
    "pickItem",
]


@dataclass(frozen=True)
class MineWorldDiscreteAction:
    name: str
    buttons: Mapping[str, int] = field(default_factory=dict)
    camera: tuple[int, int] = (0, 0)  # MineWorld convention: (camera_y, camera_x)


DEFAULT_MINEWORLD_ACTIONS: tuple[MineWorldDiscreteAction, ...] = (
    MineWorldDiscreteAction("noop"),
    MineWorldDiscreteAction("forward", {"forward": 1}),
    MineWorldDiscreteAction("forward_sprint", {"forward": 1, "sprint": 1}),
    MineWorldDiscreteAction("back", {"back": 1}),
    MineWorldDiscreteAction("left", {"left": 1}),
    MineWorldDiscreteAction("right", {"right": 1}),
    MineWorldDiscreteAction("jump", {"jump": 1}),
    MineWorldDiscreteAction("forward_jump", {"forward": 1, "jump": 1}),
    MineWorldDiscreteAction("attack", {"attack": 1}),
    MineWorldDiscreteAction("use", {"use": 1}),
    MineWorldDiscreteAction("look_left", camera=(0, -12)),
    MineWorldDiscreteAction("look_right", camera=(0, 12)),
    MineWorldDiscreteAction("look_up", camera=(-8, 0)),
    MineWorldDiscreteAction("look_down", camera=(8, 0)),
    MineWorldDiscreteAction("forward_look_left", {"forward": 1}, camera=(0, -10)),
    MineWorldDiscreteAction("forward_look_right", {"forward": 1}, camera=(0, 10)),
)


def action_names(actions: Sequence[MineWorldDiscreteAction] = DEFAULT_MINEWORLD_ACTIONS) -> list[str]:
    return [action.name for action in actions]


def action_to_dict(action: MineWorldDiscreteAction) -> dict:
    action_dict = {key: 0 for key in MINEWORLD_ACTION_KEYS}
    for key, value in action.buttons.items():
        if key not in action_dict:
            raise KeyError(f"Unknown MineWorld action key: {key}")
        action_dict[key] = int(value)
    action_dict["camera"] = [int(action.camera[0]), int(action.camera[1])]
    return action_dict


def discrete_index_to_action_dict(
    action_index: int,
    actions: Sequence[MineWorldDiscreteAction] = DEFAULT_MINEWORLD_ACTIONS,
) -> dict:
    return action_to_dict(actions[int(action_index)])


def indices_to_action_dicts(
    action_indices: Sequence[int],
    actions: Sequence[MineWorldDiscreteAction] = DEFAULT_MINEWORLD_ACTIONS,
) -> list[dict]:
    return [discrete_index_to_action_dict(index, actions) for index in action_indices]


def action_camera_array(action: MineWorldDiscreteAction) -> np.ndarray:
    return np.asarray(action.camera, dtype=np.float32)
