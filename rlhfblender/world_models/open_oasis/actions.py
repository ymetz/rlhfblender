from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np

# Open-Oasis follows the VPT/Minecraft action vector used by its utils.py.
ACTION_KEYS = [
    "inventory",
    "ESC",
    "hotbar.1",
    "hotbar.2",
    "hotbar.3",
    "hotbar.4",
    "hotbar.5",
    "hotbar.6",
    "hotbar.7",
    "hotbar.8",
    "hotbar.9",
    "forward",
    "back",
    "left",
    "right",
    "cameraX",
    "cameraY",
    "jump",
    "sneak",
    "sprint",
    "swapHands",
    "attack",
    "use",
    "pickItem",
    "drop",
]


@dataclass(frozen=True)
class OasisDiscreteAction:
    name: str
    buttons: Mapping[str, float] = field(default_factory=dict)
    camera: tuple[float, float] = (0.0, 0.0)


DEFAULT_DISCRETE_ACTIONS: tuple[OasisDiscreteAction, ...] = (
    OasisDiscreteAction("noop"),
    OasisDiscreteAction("forward", {"forward": 1.0}),
    OasisDiscreteAction("forward_sprint", {"forward": 1.0, "sprint": 1.0}),
    OasisDiscreteAction("back", {"back": 1.0}),
    OasisDiscreteAction("left", {"left": 1.0}),
    OasisDiscreteAction("right", {"right": 1.0}),
    OasisDiscreteAction("jump", {"jump": 1.0}),
    OasisDiscreteAction("forward_jump", {"forward": 1.0, "jump": 1.0}),
    OasisDiscreteAction("attack", {"attack": 1.0}),
    OasisDiscreteAction("use", {"use": 1.0}),
    OasisDiscreteAction("look_left", camera=(-0.35, 0.0)),
    OasisDiscreteAction("look_right", camera=(0.35, 0.0)),
    OasisDiscreteAction("look_up", camera=(0.0, -0.25)),
    OasisDiscreteAction("look_down", camera=(0.0, 0.25)),
    OasisDiscreteAction("forward_look_left", {"forward": 1.0}, camera=(-0.25, 0.0)),
    OasisDiscreteAction("forward_look_right", {"forward": 1.0}, camera=(0.25, 0.0)),
)


def action_names(actions: Sequence[OasisDiscreteAction] = DEFAULT_DISCRETE_ACTIONS) -> list[str]:
    return [action.name for action in actions]


def action_to_one_hot(action: OasisDiscreteAction) -> np.ndarray:
    encoded = np.zeros(len(ACTION_KEYS), dtype=np.float32)

    for key, value in action.buttons.items():
        if key not in ACTION_KEYS:
            raise KeyError(f"Unknown Open-Oasis action key: {key}")
        encoded[ACTION_KEYS.index(key)] = float(np.clip(value, 0.0, 1.0))

    camera_x, camera_y = action.camera
    encoded[ACTION_KEYS.index("cameraX")] = float(np.clip(camera_x, -1.0, 1.0))
    encoded[ACTION_KEYS.index("cameraY")] = float(np.clip(camera_y, -1.0, 1.0))
    return encoded


def discrete_index_to_one_hot(
    action_index: int,
    actions: Sequence[OasisDiscreteAction] = DEFAULT_DISCRETE_ACTIONS,
) -> np.ndarray:
    return action_to_one_hot(actions[int(action_index)])


def indices_to_one_hot(
    action_indices: Sequence[int],
    actions: Sequence[OasisDiscreteAction] = DEFAULT_DISCRETE_ACTIONS,
) -> np.ndarray:
    if len(action_indices) == 0:
        return np.zeros((0, len(ACTION_KEYS)), dtype=np.float32)
    return np.stack([discrete_index_to_one_hot(index, actions) for index in action_indices]).astype(np.float32)
