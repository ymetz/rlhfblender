from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from rlhfblender.world_models.open_oasis.actions import action_names
from rlhfblender.world_models.open_oasis.gym_env import OpenOasisEnv


def choose_action(policy: str, env: OpenOasisEnv, rng: np.random.Generator) -> int:
    names = env.action_meanings()
    if policy == "random":
        return int(env.action_space.sample())
    if policy == "forward":
        return names.index("forward") if "forward" in names else 0
    if policy == "forward_sprint":
        return names.index("forward_sprint") if "forward_sprint" in names else choose_action("forward", env, rng)
    if policy == "forward_wander":
        choices = [name for name in ("forward", "forward_look_left", "forward_look_right", "forward_jump") if name in names]
        return names.index(str(rng.choice(choices))) if choices else choose_action("forward", env, rng)
    raise ValueError(f"Unknown policy: {policy}")


def write_mp4(path: Path, frames: list[np.ndarray], fps: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    try:
        for frame in frames:
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect simple Open-Oasis-style world-model rollouts.")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--policy", choices=["random", "forward", "forward_sprint", "forward_wander"], default="forward_wander")
    parser.add_argument("--output-dir", type=Path, default=Path("data/world_model_rollouts/open_oasis"))
    parser.add_argument("--backend", choices=["procedural", "subprocess", "open_oasis"], default="procedural")
    parser.add_argument("--open-oasis-dir", type=str, default=None)
    parser.add_argument("--oasis-ckpt", type=str, default="oasis500m.safetensors")
    parser.add_argument("--vae-ckpt", type=str, default="vit-l-20.safetensors")
    parser.add_argument("--prompt-path", type=str, default=None)
    parser.add_argument("--python-executable", type=str, default=None)
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    parser.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    parser.add_argument("--generate-oasis-video", action="store_true")
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--height", type=int, default=144)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for episode_idx in range(args.episodes):
        env = OpenOasisEnv(
            backend=args.backend,
            open_oasis_dir=args.open_oasis_dir,
            oasis_ckpt=args.oasis_ckpt,
            vae_ckpt=args.vae_ckpt,
            prompt_path=args.prompt_path,
            python_executable=args.python_executable,
            device=args.device,
            dtype=args.dtype,
            output_dir=str(args.output_dir),
            width=args.width,
            height=args.height,
            max_episode_steps=args.steps,
            fps=args.fps,
        )
        obs, _ = env.reset(seed=args.seed + episode_idx)
        frames = [obs]
        actions: list[int] = []

        for _ in range(args.steps):
            action = choose_action(args.policy, env, rng)
            obs, _, _, truncated, _ = env.step(action)
            frames.append(obs)
            actions.append(action)
            if truncated:
                break

        prefix = args.output_dir / f"episode_{episode_idx:04d}"
        write_mp4(prefix.with_suffix(".procedural.mp4"), frames, args.fps)
        np.savez_compressed(
            prefix.with_suffix(".npz"),
            actions=np.asarray(actions, dtype=np.int64),
            action_names=np.asarray(action_names(), dtype=object),
            frames=np.asarray(frames, dtype=np.uint8),
        )

        if args.generate_oasis_video:
            oasis_path = prefix.with_suffix(".open_oasis.mp4")
            env.generate_video(oasis_path)
            print(f"episode {episode_idx}: wrote {prefix.with_suffix('.procedural.mp4')} and {oasis_path}")
        else:
            print(f"episode {episode_idx}: wrote {prefix.with_suffix('.procedural.mp4')} and {prefix.with_suffix('.npz')}")


if __name__ == "__main__":
    main()
