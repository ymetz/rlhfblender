"""Materialize structured JSON text-trajectory files (`data/text_trajectories/.../episode_*.json`)
from recorded episodes and remove legacy MP4 renders for text-based RL environments.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from rlhfblender.data_collection.llm_text_trajectory_env import (
    build_text_trajectory_payload,
    save_text_trajectory_json,
)


def export_all_llm_trajectories(env_name: str = "llm-chunk-traj-v0", remove_mp4: bool = True) -> int:
    episodes_root = Path("data") / "episodes" / env_name
    states_root = Path("data") / "env_states" / env_name
    text_root = Path("data") / "text_trajectories" / env_name
    renders_root = Path("data") / "renders" / env_name

    if not episodes_root.is_dir():
        print(f"No episodes directory found at {episodes_root}")
        return 0

    exported_count = 0
    for ckpt_dir in sorted(episodes_root.iterdir()):
        if not ckpt_dir.is_dir():
            continue
        sub_name = ckpt_dir.name
        for ep_npz in sorted(ckpt_dir.glob("benchmark_*.npz")):
            stem = ep_npz.stem  # benchmark_0
            ep_idx = int(stem.split("_")[-1])
            st_path = states_root / sub_name / f"env_states_{ep_idx}.npy"
            raw_states = np.load(st_path, allow_pickle=True) if st_path.is_file() else None
            with np.load(ep_npz, allow_pickle=True) as ep_data:
                actions = ep_data["actions"] if "actions" in ep_data else None
                rewards = ep_data["rewards"] if "rewards" in ep_data else None
                infos = ep_data["infos"] if "infos" in ep_data else None

            payload = build_text_trajectory_payload(
                env_name=env_name,
                episode_num=ep_idx,
                env_states=raw_states,
                actions=actions,
                rewards=rewards,
                infos=infos,
            )
            if payload is not None:
                out_json = text_root / sub_name / f"episode_{ep_idx}.json"
                save_text_trajectory_json(payload, out_json)
                exported_count += 1

    if remove_mp4 and renders_root.is_dir():
        shutil.rmtree(renders_root)
        print(f"Removed legacy MP4 directory {renders_root}")

    print(f"Exported {exported_count} JSON text trajectories under {text_root}")
    return exported_count


if __name__ == "__main__":
    export_all_llm_trajectories()
