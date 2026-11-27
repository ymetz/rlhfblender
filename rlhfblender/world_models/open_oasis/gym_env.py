from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import gymnasium as gym
import numpy as np

from rlhfblender.world_models.open_oasis.actions import (
    DEFAULT_DISCRETE_ACTIONS,
    OasisDiscreteAction,
    action_names,
    discrete_index_to_one_hot,
)
from rlhfblender.world_models.open_oasis.subprocess_backend import OpenOasisScriptConfig, OpenOasisSubprocessGenerator


class OpenOasisEnv(gym.Env):
    """Gymnasium-compatible wrapper for action-conditioned Oasis rollouts.

    The default backend is a lightweight procedural stand-in. It keeps the
    RLHFBlender data-collection and state-saving paths usable immediately. For
    real Open-Oasis video generation, collect actions through the env and call
    generate_video(), which delegates to the upstream generate.py script.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(
        self,
        render_mode: str | None = "rgb_array",
        width: int = 256,
        height: int = 144,
        max_episode_steps: int = 128,
        fps: int = 20,
        backend: str = "procedural",
        open_oasis_dir: str | None = None,
        oasis_ckpt: str = "oasis500m.safetensors",
        vae_ckpt: str = "vit-l-20.safetensors",
        prompt_path: str | None = None,
        output_dir: str | None = None,
        ddim_steps: int = 10,
        python_executable: str | None = None,
        n_prompt_frames: int = 1,
        video_offset: int | None = None,
        device: str = "auto",
        dtype: str = "auto",
        auto_generate_on_truncation: bool = False,
        actions: Sequence[OasisDiscreteAction] = DEFAULT_DISCRETE_ACTIONS,
    ):
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"Unsupported render_mode={render_mode!r}; expected 'rgb_array' or None.")
        if backend not in {"procedural", "subprocess", "open_oasis"}:
            raise ValueError("backend must be one of: procedural, subprocess, open_oasis")

        self.render_mode = render_mode
        self.width = int(width)
        self.height = int(height)
        self.max_episode_steps = int(max_episode_steps)
        self.fps = int(fps)
        self.backend = "subprocess" if backend == "open_oasis" else backend
        self.prompt_path = prompt_path
        self.output_dir = Path(output_dir).expanduser().resolve() if output_dir else None
        self.auto_generate_on_truncation = auto_generate_on_truncation
        self.actions = tuple(actions)

        self.action_space = gym.spaces.Discrete(len(self.actions))
        self.observation_space = gym.spaces.Box(0, 255, shape=(self.height, self.width, 3), dtype=np.uint8)

        self.script_config = OpenOasisScriptConfig(
            open_oasis_dir=open_oasis_dir,
            oasis_ckpt=oasis_ckpt,
            vae_ckpt=vae_ckpt,
            prompt_path=prompt_path,
            python_executable=python_executable,
            fps=fps,
            ddim_steps=ddim_steps,
            n_prompt_frames=n_prompt_frames,
            video_offset=video_offset,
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
        info = self._info()

        if truncated and self.auto_generate_on_truncation and self.backend == "subprocess":
            info["generated_video_path"] = str(self.generate_video())

        return self._current_frame.copy(), 0.0, terminated, truncated, info

    def render(self):
        return self._current_frame.copy()

    def close(self):
        pass

    def action_meanings(self) -> list[str]:
        return action_names(self.actions)

    def action_to_one_hot(self, action: int) -> np.ndarray:
        return discrete_index_to_one_hot(int(action), self.actions)

    def get_state(self) -> dict[str, Any]:
        return {
            "world_model": "open_oasis",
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
            raise RuntimeError("Real Open-Oasis generation requires backend='subprocess' or backend='open_oasis'.")
        if output_path is None:
            output_dir = self.output_dir or Path("data/world_model_rollouts/open_oasis")
            output_dir.mkdir(parents=True, exist_ok=True)
            output_path = output_dir / f"open_oasis_rollout_{id(self)}_{self._step_count}.mp4"

        generator = OpenOasisSubprocessGenerator(self.script_config, self.actions)
        return generator.generate_video(self._action_history, output_path)

    def _apply_procedural_dynamics(self, action: OasisDiscreteAction) -> None:
        camera_x, camera_y = action.camera
        self._yaw += float(camera_x) * 0.45
        speed = 1.0 + 0.55 * float(action.buttons.get("sprint", 0.0))
        forward = float(action.buttons.get("forward", 0.0)) - float(action.buttons.get("back", 0.0))
        strafe = float(action.buttons.get("right", 0.0)) - float(action.buttons.get("left", 0.0))
        jump = float(action.buttons.get("jump", 0.0))

        direction = np.array([math.cos(self._yaw), math.sin(self._yaw)], dtype=np.float32)
        right = np.array([-direction[1], direction[0]], dtype=np.float32)
        self._position += speed * (forward * direction + 0.8 * strafe * right)
        if jump:
            self._position += 0.15 * self._rng.normal(size=2).astype(np.float32)
        if camera_y:
            self._position[1] += float(camera_y) * 0.15

    def _make_frame(self) -> np.ndarray:
        yy, xx = np.mgrid[0 : self.height, 0 : self.width]
        drift_x = self._position[0] * 9.0
        drift_y = self._position[1] * 7.0
        yaw_wave = math.sin(self._yaw)

        red = (70 + 45 * np.sin((xx + drift_x) / 26.0) + 35 * np.cos((yy + drift_y) / 31.0)).clip(0, 255)
        green = (95 + 55 * np.sin((xx * 0.45 + yy * 0.35 + drift_x) / 29.0)).clip(0, 255)
        blue = (125 + 45 * np.cos((yy - drift_y + yaw_wave * 30.0) / 24.0)).clip(0, 255)
        frame = np.stack([red, green, blue], axis=-1).astype(np.uint8)

        horizon = int(np.clip(self.height * (0.48 + 0.12 * math.sin(self._yaw)), 12, self.height - 12))
        frame[:horizon, :, 2] = np.maximum(frame[:horizon, :, 2], 150)
        frame[horizon:, :, 1] = np.maximum(frame[horizon:, :, 1], 105)

        cx = int(self.width / 2 + math.sin(self._yaw) * self.width * 0.22)
        cy = int(self.height / 2 + math.cos(self._yaw) * self.height * 0.10)
        frame[max(0, cy - 1) : min(self.height, cy + 2), max(0, cx - 10) : min(self.width, cx + 11)] = [245, 245, 245]
        frame[max(0, cy - 10) : min(self.height, cy + 11), max(0, cx - 1) : min(self.width, cx + 2)] = [245, 245, 245]

        if self._last_action != 0:
            color = np.array(
                [
                    80 + (self._last_action * 37) % 150,
                    90 + (self._last_action * 53) % 140,
                    110 + (self._last_action * 71) % 120,
                ],
                dtype=np.uint8,
            )
            frame[self.height - 10 : self.height - 4, 8 : 8 + min(80, self._last_action * 5)] = color

        return frame

    def _info(self) -> dict[str, Any]:
        return {
            "world_model": "open_oasis",
            "backend": self.backend,
            "step_count": self._step_count,
            "action_name": self.actions[self._last_action].name,
            "action_one_hot": self.action_to_one_hot(self._last_action),
            "position": self._position.copy(),
            "yaw": self._yaw,
        }
