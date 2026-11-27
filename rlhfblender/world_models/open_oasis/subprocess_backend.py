from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from rlhfblender.world_models.open_oasis.actions import DEFAULT_DISCRETE_ACTIONS, OasisDiscreteAction, indices_to_one_hot


@dataclass
class OpenOasisScriptConfig:
    open_oasis_dir: str | None = None
    oasis_ckpt: str = "oasis500m.safetensors"
    vae_ckpt: str = "vit-l-20.safetensors"
    prompt_path: str | None = None
    python_executable: str | None = None
    fps: int = 20
    ddim_steps: int = 10
    n_prompt_frames: int = 1
    video_offset: int | None = None
    device: str = "auto"
    dtype: str = "auto"

    def resolved_repo_dir(self) -> Path:
        repo_dir = self.open_oasis_dir or os.environ.get("OPEN_OASIS_DIR")
        if not repo_dir:
            raise ValueError("Set open_oasis_dir or OPEN_OASIS_DIR to the etched-ai/open-oasis checkout.")
        path = Path(repo_dir).expanduser().resolve()
        if not (path / "generate.py").is_file():
            raise FileNotFoundError(f"Open-Oasis generate.py not found in {path}")
        return path


class OpenOasisSubprocessGenerator:
    """Offline subprocess runner for the local Open-Oasis generate.py.

    This intentionally runs as a subprocess so RLHFBlender does not import the
    heavy torch model stack during normal app startup.
    """

    def __init__(
        self,
        config: OpenOasisScriptConfig | None = None,
        actions: Sequence[OasisDiscreteAction] = DEFAULT_DISCRETE_ACTIONS,
    ):
        self.config = config or OpenOasisScriptConfig()
        self.actions = actions

    def generate_video(self, action_indices: Sequence[int], output_path: str | Path) -> Path:
        repo_dir = self.config.resolved_repo_dir()
        output_path = Path(output_path).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)

        python_executable = self.config.python_executable or sys.executable
        one_hot_actions = indices_to_one_hot(action_indices, self.actions)

        with tempfile.TemporaryDirectory(prefix="open_oasis_actions_") as tmpdir:
            actions_path = Path(tmpdir) / "rollout.one_hot_actions.pt"
            try:
                import torch
            except ImportError as exc:
                raise ImportError("Open-Oasis subprocess generation needs torch installed in this Python environment.") from exc

            # Open-Oasis expects a leading zero action and then slices to num_frames.
            torch.save(torch.from_numpy(one_hot_actions), actions_path)

            command = [
                python_executable,
                "generate.py",
                "--oasis-ckpt",
                self.config.oasis_ckpt,
                "--vae-ckpt",
                self.config.vae_ckpt,
                "--actions-path",
                str(actions_path),
                "--num-frames",
                str(max(1, len(action_indices) + self.config.n_prompt_frames)),
                "--output-path",
                str(output_path),
                "--fps",
                str(self.config.fps),
                "--ddim-steps",
                str(self.config.ddim_steps),
                "--n-prompt-frames",
                str(self.config.n_prompt_frames),
                "--device",
                self.config.device,
                "--dtype",
                self.config.dtype,
            ]
            if self.config.prompt_path:
                command.extend(["--prompt-path", self.config.prompt_path])
            if self.config.video_offset is not None:
                command.extend(["--video-offset", str(self.config.video_offset)])

            env = os.environ.copy()
            if self.config.device in {"auto", "mps"}:
                env.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

            subprocess.run(command, cwd=str(repo_dir), check=True, env=env)

        return output_path
