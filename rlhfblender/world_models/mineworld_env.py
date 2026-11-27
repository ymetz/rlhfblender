from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import gymnasium as gym
import numpy as np

from rlhfblender.world_models.mineworld_actions import (
    DEFAULT_MINEWORLD_ACTIONS,
    MineWorldDiscreteAction,
    action_camera_array,
    action_names,
    discrete_index_to_action_dict,
)
from rlhfblender.world_models.mineworld_subprocess import MineWorldScriptConfig, MineWorldSubprocessGenerator


class MineWorldEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 6}

    def __init__(
        self,
        render_mode: str | None = "rgb_array",
        width: int = 384,
        height: int = 224,
        max_episode_steps: int = 128,
        fps: int = 6,
        backend: str = "procedural",
        mineworld_dir: str | None = None,
        model_ckpt: str = "checkpoints/300M_16f.ckpt",
        config: str = "configs/300M_16f.yaml",
        output_dir: str | None = None,
        python_executable: str | None = None,
        top_k: int | None = 50,
        top_p: float | None = None,
        accelerate_algo: str = "naive",
        device: str = "cuda",
        dtype: str = "float16",
        actions: Sequence[MineWorldDiscreteAction] = DEFAULT_MINEWORLD_ACTIONS,
    ):
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"Unsupported render_mode={render_mode!r}; expected 'rgb_array' or None.")
        if backend not in {"procedural", "subprocess", "mineworld"}:
            raise ValueError("backend must be one of: procedural, subprocess, mineworld")

        self.render_mode = render_mode
        self.width = int(width)
        self.height = int(height)
        self.max_episode_steps = int(max_episode_steps)
        self.fps = int(fps)
        self.backend = "subprocess" if backend == "mineworld" else backend
        self.output_dir = Path(output_dir).expanduser().resolve() if output_dir else None
        self.actions = tuple(actions)

        self.action_space = gym.spaces.Discrete(len(self.actions))
        self.observation_space = gym.spaces.Box(0, 255, shape=(self.height, self.width, 3), dtype=np.uint8)
        self.script_config = MineWorldScriptConfig(
            mineworld_dir=mineworld_dir,
            model_ckpt=model_ckpt,
            config=config,
            python_executable=python_executable,
            fps=fps,
            top_k=top_k,
            top_p=top_p,
            accelerate_algo=accelerate_algo,
            device=device,
            dtype=dtype,
        )

        self._rng = np.random.default_rng()
        self._step_count = 0
        self._position = np.array([0.0, 0.0], dtype=np.float32)
        self._yaw = 0.0
        self._last_action = 0
        self._action_history: list[int] = []
        self._current_frame = self._make_frame()

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._step_count = 0
        self._position = np.array([0.0, 0.0], dtype=np.float32)
        self._yaw = 0.0
        self._last_action = 0
        self._action_history = []
        self._current_frame = self._make_frame()
        return self._current_frame.copy(), self._info()

    def step(self, action: int):
        action_index = int(action)
        if not self.action_space.contains(action_index):
            raise ValueError(f"Action {action_index} is outside {self.action_space}.")
        self._last_action = action_index
        self._action_history.append(action_index)
        self._apply_procedural_dynamics(self.actions[action_index])
        self._step_count += 1
        self._current_frame = self._make_frame()
        terminated = False
        truncated = self._step_count >= self.max_episode_steps
        return self._current_frame.copy(), 0.0, terminated, truncated, self._info()

    def render(self):
        return self._current_frame.copy()

    def close(self):
        pass

    def action_meanings(self) -> list[str]:
        return action_names(self.actions)

    def action_to_dict(self, action: int) -> dict:
        return discrete_index_to_action_dict(int(action), self.actions)

    def get_state(self) -> dict[str, Any]:
        return {
            "world_model": "mineworld",
            "backend": self.backend,
            "step_count": self._step_count,
            "position": self._position.copy(),
            "yaw": self._yaw,
            "last_action": self._last_action,
            "action_history": list(self._action_history),
            "current_frame": self._current_frame.copy(),
            "rng_state": self._rng.bit_generator.state,
        }

    def set_state(self, state: dict[str, Any]) -> None:
        self._step_count = int(state.get("step_count", 0))
        self._position = np.asarray(state.get("position", [0.0, 0.0]), dtype=np.float32)
        self._yaw = float(state.get("yaw", 0.0))
        self._last_action = int(state.get("last_action", 0))
        self._action_history = [int(item) for item in state.get("action_history", [])]
        self._current_frame = np.asarray(state.get("current_frame", self._make_frame()), dtype=np.uint8).copy()
        rng_state = state.get("rng_state")
        if rng_state:
            self._rng = np.random.default_rng()
            self._rng.bit_generator.state = rng_state

    def generate_video(self, output_path: str | Path | None = None) -> Path:
        if self.backend != "subprocess":
            raise RuntimeError("Real MineWorld generation requires backend='subprocess' or backend='mineworld'.")
        if output_path is None:
            output_dir = self.output_dir or Path("data/world_model_rollouts/mineworld")
            output_dir.mkdir(parents=True, exist_ok=True)
            output_path = output_dir / f"mineworld_rollout_{id(self)}_{self._step_count}.mp4"
        generator = MineWorldSubprocessGenerator(self.script_config, self.actions)
        return generator.generate_video(self._action_history, self._current_frame, output_path)

    def _apply_procedural_dynamics(self, action: MineWorldDiscreteAction) -> None:
        camera = action_camera_array(action)
        self._yaw += float(camera[1]) / 90.0 * 0.45
        speed = 1.0 + 0.5 * float(action.buttons.get("sprint", 0))
        forward = float(action.buttons.get("forward", 0)) - float(action.buttons.get("back", 0))
        strafe = float(action.buttons.get("right", 0)) - float(action.buttons.get("left", 0))
        direction = np.array([math.cos(self._yaw), math.sin(self._yaw)], dtype=np.float32)
        right = np.array([-direction[1], direction[0]], dtype=np.float32)
        self._position += speed * (forward * direction + 0.8 * strafe * right)
        if action.buttons.get("jump", 0):
            self._position += 0.12 * self._rng.normal(size=2).astype(np.float32)
        self._position[1] += float(camera[0]) / 90.0 * 0.2

    def _make_frame(self) -> np.ndarray:
        yy, xx = np.mgrid[0 : self.height, 0 : self.width]
        drift_x = self._position[0] * 7.5
        drift_y = self._position[1] * 6.0
        red = (75 + 42 * np.sin((xx + drift_x) / 32.0) + 20 * np.cos(yy / 21.0)).clip(0, 255)
        green = (105 + 65 * np.sin((xx * 0.2 + yy * 0.6 + drift_y) / 27.0)).clip(0, 255)
        blue = (95 + 48 * np.cos((yy - drift_y + math.sin(self._yaw) * 24.0) / 25.0)).clip(0, 255)
        frame = np.stack([red, green, blue], axis=-1).astype(np.uint8)
        horizon = int(np.clip(self.height * (0.47 + 0.08 * math.sin(self._yaw)), 10, self.height - 10))
        frame[:horizon, :, 2] = np.maximum(frame[:horizon, :, 2], 145)
        frame[horizon:, :, 1] = np.maximum(frame[horizon:, :, 1], 120)
        cx, cy = self.width // 2, self.height // 2
        frame[cy - 1 : cy + 2, cx - 10 : cx + 11] = [240, 240, 240]
        frame[cy - 10 : cy + 11, cx - 1 : cx + 2] = [240, 240, 240]
        return frame

    def _info(self) -> dict[str, Any]:
        return {
            "world_model": "mineworld",
            "backend": self.backend,
            "step_count": self._step_count,
            "action_name": self.actions[self._last_action].name,
            "action_dict": self.action_to_dict(self._last_action),
            "position": self._position.copy(),
            "yaw": self._yaw,
        }
