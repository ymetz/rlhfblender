#!/usr/bin/env python3
"""
Idempotent migration script that reorganizes flat RLHF-Blender benchmark directories
into nested `start_0/` subdirectories under each `<env>_<exp_id>_<checkpoint>/` folder,
migrates legacy `data/initial_states/<env>_<exp_id>_initial_state.pkl` files into
`data/initial_states/<env>_<exp_id>/start_0.pkl`, and writes `start_states_metadata.json`.
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rlhfblender.utils.benchmark_paths import (
    save_start_states_metadata,
    start_states_metadata_path,
)

ARTIFACT_CATEGORIES = (
    "episodes",
    "renders",
    "thumbnails",
    "rewards",
    "uncertainty",
    "env_states",
    "text_trajectories",
)

START_DIR_RE = re.compile(r"^start_\d+$")
INITIAL_STATE_LEGACY_RE = re.compile(r"^(.+)_(-?\d+)_initial_state\.pkl$")


def parse_checkpoint_dir(env_name: str, dir_name: str) -> tuple[str, str] | None:
    prefix = f"{env_name}_"
    if not dir_name.startswith(prefix):
        return None
    rest = dir_name[len(prefix) :]
    if "_" not in rest:
        return None
    exp_id, checkpoint = rest.rsplit("_", 1)
    return exp_id, checkpoint


def migrate_benchmark_directories(
    data_root: Path,
    skip_exp_ids: set[str] | None = None,
    dry_run: bool = False,
) -> dict[str, int]:
    skip_exp_ids = skip_exp_ids or set()
    moved_dirs = 0
    moved_files = 0
    discovered_experiments: set[tuple[str, str]] = set()

    for category in ARTIFACT_CATEGORIES:
        cat_dir = data_root / category
        if not cat_dir.is_dir():
            continue
        for env_dir in sorted(cat_dir.iterdir()):
            if not env_dir.is_dir() or env_dir.name.startswith("."):
                continue
            env_name = env_dir.name
            for cp_dir in sorted(env_dir.iterdir()):
                if not cp_dir.is_dir() or cp_dir.name.startswith("."):
                    continue
                parsed = parse_checkpoint_dir(env_name, cp_dir.name)
                if parsed is not None:
                    exp_id, _ = parsed
                    if exp_id in skip_exp_ids:
                        continue
                    discovered_experiments.add((env_name, exp_id))

                direct_files = [
                    child
                    for child in sorted(cp_dir.iterdir())
                    if child.is_file() and not child.name.startswith(".")
                ]
                if not direct_files:
                    continue

                target_start_dir = cp_dir / "start_0"
                moved_dirs += 1
                if not dry_run:
                    target_start_dir.mkdir(parents=True, exist_ok=True)
                for file_path in direct_files:
                    dest_path = target_start_dir / file_path.name
                    if not dry_run:
                        if dest_path.exists():
                            file_path.unlink()
                        else:
                            shutil.move(str(file_path), str(dest_path))
                    moved_files += 1

    # Migrate legacy initial_states/*.pkl files
    init_root = data_root / "initial_states"
    migrated_init_states = 0
    if init_root.is_dir():
        for child in sorted(init_root.iterdir()):
            if not child.is_file() or child.name.startswith("."):
                continue
            match = INITIAL_STATE_LEGACY_RE.match(child.name)
            if not match:
                continue
            env_name, exp_id = match.group(1), match.group(2)
            if exp_id in skip_exp_ids:
                continue
            discovered_experiments.add((env_name, exp_id))
            dest_dir = init_root / f"{env_name}_{exp_id}"
            dest_file = dest_dir / "start_0.pkl"
            if not dry_run:
                dest_dir.mkdir(parents=True, exist_ok=True)
                if not dest_file.exists():
                    shutil.copy2(str(child), str(dest_file))
                child.unlink()
            migrated_init_states += 1

    # Write default single-start metadata where missing
    metadata_written = 0
    for env_name, exp_id in sorted(discovered_experiments):
        meta_path = start_states_metadata_path(env_name, exp_id, data_root=data_root)
        if meta_path.exists():
            continue
        if not dry_run:
            save_start_states_metadata(
                env_name=env_name,
                benchmark_id=exp_id,
                start_states=[
                    {
                        "start_id": 0,
                        "short_label": "Start 1",
                        "label": "Start 1",
                        "subtitle": "Fixed Initial State",
                        "kind": "single",
                    }
                ],
                data_root=data_root,
            )
        metadata_written += 1

    return {
        "moved_dirs": moved_dirs,
        "moved_files": moved_files,
        "migrated_init_states": migrated_init_states,
        "metadata_written": metadata_written,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Migrate flat benchmark dirs into start_0/ subdirectories.")
    parser.add_argument("--data-root", type=str, default="data", help="Root data directory (default: data).")
    parser.add_argument(
        "--skip-exp-ids",
        nargs="*",
        default=[],
        help="Experiment IDs to skip (e.g., experiments scheduled for fresh multi-start regeneration).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Report planned moves without modifying files.")
    args = parser.parse_args()

    stats = migrate_benchmark_directories(
        data_root=Path(args.data_root),
        skip_exp_ids={str(x) for x in args.skip_exp_ids},
        dry_run=args.dry_run,
    )
    mode_str = "DRY RUN" if args.dry_run else "MIGRATED"
    print(
        f"[{mode_str}] checkpoint_dirs={stats['moved_dirs']} "
        f"files_moved={stats['moved_files']} "
        f"initial_states_moved={stats['migrated_init_states']} "
        f"metadata_written={stats['metadata_written']}"
    )


if __name__ == "__main__":
    main()
