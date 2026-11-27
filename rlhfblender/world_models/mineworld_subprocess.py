from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from rlhfblender.world_models.mineworld_actions import (
    DEFAULT_MINEWORLD_ACTIONS,
    MineWorldDiscreteAction,
    indices_to_action_dicts,
)


@dataclass
class MineWorldScriptConfig:
    mineworld_dir: str | None = None
    model_ckpt: str = "checkpoints/300M_16f.ckpt"
    config: str = "configs/300M_16f.yaml"
    python_executable: str | None = None
    fps: int = 6
    top_k: int | None = 50
    top_p: float | None = None
    accelerate_algo: str = "naive"
    device: str = "cuda"
    dtype: str = "float16"

    def resolved_repo_dir(self) -> Path:
        repo_dir = self.mineworld_dir or os.environ.get("MINEWORLD_DIR") or "mineworld"
        path = Path(repo_dir).expanduser().resolve()
        if not (path / "generate_rollout.py").is_file():
            raise FileNotFoundError(
                f"MineWorld generate_rollout.py not found in {path}. "
                "Use the local microsoft/mineworld checkout patched by RLHFBlender."
            )
        return path


class MineWorldSubprocessGenerator:
    def __init__(
        self,
        config: MineWorldScriptConfig | None = None,
        actions: Sequence[MineWorldDiscreteAction] = DEFAULT_MINEWORLD_ACTIONS,
    ):
        self.config = config or MineWorldScriptConfig()
        self.actions = actions

    def generate_video(
        self,
        action_indices: Sequence[int],
        prompt_frame: np.ndarray,
        output_path: str | Path,
    ) -> Path:
        repo_dir = self.config.resolved_repo_dir()
        output_path = Path(output_path).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)

        python_executable = self.config.python_executable or sys.executable
        action_dicts = indices_to_action_dicts(action_indices, self.actions)

        with tempfile.TemporaryDirectory(prefix="mineworld_rollout_") as tmpdir:
            tmpdir_path = Path(tmpdir)
            prompt_path = tmpdir_path / "prompt.png"
            actions_path = tmpdir_path / "actions.json"

            from PIL import Image

            Image.fromarray(np.asarray(prompt_frame, dtype=np.uint8)).save(prompt_path)
            actions_path.write_text(json.dumps(action_dicts), encoding="utf-8")

            command = [
                python_executable,
                "generate_rollout.py",
                "--model-ckpt",
                self.config.model_ckpt,
                "--config",
                self.config.config,
                "--prompt-path",
                str(prompt_path),
                "--actions-path",
                str(actions_path),
                "--output-path",
                str(output_path),
                "--frames",
                str(max(1, len(action_indices))),
                "--fps",
                str(self.config.fps),
                "--accelerate-algo",
                self.config.accelerate_algo,
                "--device",
                self.config.device,
                "--dtype",
                self.config.dtype,
            ]
            if self.config.top_k is not None:
                command.extend(["--top-k", str(self.config.top_k)])
            if self.config.top_p is not None:
                command.extend(["--top-p", str(self.config.top_p)])

            subprocess.run(command, cwd=str(repo_dir), check=True)

        return output_path
