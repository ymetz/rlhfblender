"""
Centralized filesystem layout and discovery helpers for RLHF-Blender benchmark artifacts.

Canonical benchmark hierarchy:
    Experiment (1 Environment) -> N Checkpoints -> K Starting Positions (`start_<k>`) -> L Rollouts (`0..L-1`)

All artifact categories (`episodes`, `renders`, `thumbnails`, `rewards`, `uncertainty`,
`env_states`, `text_trajectories`) store per-rollout files inside:
    data/<category>/<env_clean>/<env_clean>_<exp_id>_<checkpoint_step>/start_<start_id>/

For backward compatibility with legacy single-start recordings that have not yet been
migrated into `start_0/`, read lookups automatically fall back to the parent checkpoint
directory when `start_id == 0`.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from rlhfblender.utils import process_env_name

_START_DIR_RE = re.compile(r"^start_(\d+)$")
_EPISODE_NPZ_RE = re.compile(r"^benchmark_(\d+)\.npz$")
_RENDER_MP4_RE = re.compile(r"^(\d+)\.mp4$")
_TEXT_JSON_RE = re.compile(r"^episode_(\d+)\.json$")


def normalize_start_id(start_id: int | str | None) -> int:
    if start_id is None or start_id == "":
        return 0
    try:
        parsed = int(start_id)
        return max(0, parsed)
    except (TypeError, ValueError):
        return 0


def checkpoint_dir_name(env_name: str, benchmark_id: int | str, checkpoint_step: int | str) -> str:
    env_clean = process_env_name(env_name)
    return f"{env_clean}_{benchmark_id}_{checkpoint_step}"


def start_dir_name(start_id: int | str | None = 0) -> str:
    return f"start_{normalize_start_id(start_id)}"


def get_checkpoint_root_dir(
    category: str,
    env_name: str,
    benchmark_id: int | str,
    checkpoint_step: int | str,
    *,
    data_root: str | Path = "data",
) -> Path:
    env_clean = process_env_name(env_name)
    return Path(data_root) / category / env_clean / checkpoint_dir_name(env_clean, benchmark_id, checkpoint_step)


def get_benchmark_dir(
    category: str,
    env_name: str,
    benchmark_id: int | str,
    checkpoint_step: int | str,
    start_id: int | str | None = 0,
    *,
    data_root: str | Path = "data",
    for_write: bool = False,
) -> Path:
    sid = normalize_start_id(start_id)
    cp_dir = get_checkpoint_root_dir(
        category=category,
        env_name=env_name,
        benchmark_id=benchmark_id,
        checkpoint_step=checkpoint_step,
        data_root=data_root,
    )
    nested_dir = cp_dir / start_dir_name(sid)
    if for_write:
        return nested_dir
    if nested_dir.is_dir():
        return nested_dir
    if sid == 0 and cp_dir.is_dir():
        # Only fall back to flat cp_dir if it contains direct files rather than exclusively start_* dirs
        has_start_subdirs = any(_START_DIR_RE.match(child.name) for child in cp_dir.iterdir() if child.is_dir())
        if not has_start_subdirs:
            return cp_dir
    return nested_dir


def artifact_filename(category: str, episode_num: int | str) -> str:
    if category == "episodes":
        return f"benchmark_{episode_num}.npz"
    if category == "renders":
        return f"{episode_num}.mp4"
    if category == "thumbnails":
        return f"{episode_num}.jpg"
    if category == "rewards":
        return f"rewards_{episode_num}.npy"
    if category == "uncertainty":
        return f"uncertainty_{episode_num}.npy"
    if category == "env_states":
        return f"env_states_{episode_num}.npy"
    if category == "text_trajectories":
        return f"episode_{episode_num}.json"
    raise ValueError(f"Unknown benchmark artifact category: {category!r}")


def resolve_artifact_path(
    category: str,
    env_name: str,
    benchmark_id: int | str,
    checkpoint_step: int | str,
    episode_num: int | str,
    start_id: int | str | None = 0,
    *,
    data_root: str | Path = "data",
    for_write: bool = False,
) -> Path:
    sid = normalize_start_id(start_id)
    fname = artifact_filename(category, episode_num)
    cp_dir = get_checkpoint_root_dir(
        category=category,
        env_name=env_name,
        benchmark_id=benchmark_id,
        checkpoint_step=checkpoint_step,
        data_root=data_root,
    )
    nested_path = cp_dir / start_dir_name(sid) / fname
    if for_write:
        return nested_path
    if nested_path.exists():
        return nested_path
    if sid == 0:
        legacy_path = cp_dir / fname
        if legacy_path.exists():
            return legacy_path
    return nested_path


def initial_states_dir(
    env_name: str,
    benchmark_id: int | str,
    *,
    data_root: str | Path = "data",
) -> Path:
    env_clean = process_env_name(env_name)
    return Path(data_root) / "initial_states" / f"{env_clean}_{benchmark_id}"


def resolve_initial_state_path(
    env_name: str,
    benchmark_id: int | str,
    start_id: int | str | None = 0,
    *,
    data_root: str | Path = "data",
    for_write: bool = False,
) -> Path:
    sid = normalize_start_id(start_id)
    env_clean = process_env_name(env_name)
    nested_path = initial_states_dir(env_clean, benchmark_id, data_root=data_root) / f"start_{sid}.pkl"
    if for_write or nested_path.exists():
        return nested_path
    if sid == 0:
        legacy_path = Path(data_root) / "initial_states" / f"{env_clean}_{benchmark_id}_initial_state.pkl"
        if legacy_path.exists():
            return legacy_path
    return nested_path


def start_states_metadata_path(
    env_name: str,
    benchmark_id: int | str,
    *,
    data_root: str | Path = "data",
) -> Path:
    return initial_states_dir(env_name, benchmark_id, data_root=data_root) / "start_states_metadata.json"


def save_start_states_metadata(
    env_name: str,
    benchmark_id: int | str,
    start_states: list[dict[str, Any]],
    *,
    rollouts_per_start: int | None = None,
    data_root: str | Path = "data",
) -> Path:
    meta_path = start_states_metadata_path(env_name, benchmark_id, data_root=data_root)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    normalized_entries: list[dict[str, Any]] = []
    for idx, entry in enumerate(start_states):
        sid = normalize_start_id(entry.get("start_id", idx))
        short_label = str(entry.get("short_label") or f"Start {sid + 1}")
        label = str(entry.get("label") or short_label)
        normalized_entries.append(
            {
                **entry,
                "start_id": sid,
                "short_label": short_label,
                "label": label,
                "subtitle": str(entry.get("subtitle") or ""),
            }
        )
    payload: dict[str, Any] = {
        "env_name": process_env_name(env_name),
        "benchmark_id": int(benchmark_id) if str(benchmark_id).lstrip("-").isdigit() else benchmark_id,
        "num_start_states": len(normalized_entries),
        "start_states": sorted(normalized_entries, key=lambda item: int(item["start_id"])),
    }
    if rollouts_per_start is not None:
        payload["rollouts_per_start"] = int(rollouts_per_start)
    meta_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return meta_path


def _extract_episode_numbers_in_dir(directory: Path) -> list[int]:
    if not directory.is_dir():
        return []
    nums: set[int] = set()
    for child in directory.iterdir():
        if not child.is_file():
            continue
        for regex in (_EPISODE_NPZ_RE, _RENDER_MP4_RE, _TEXT_JSON_RE):
            m = regex.match(child.name)
            if m:
                nums.add(int(m.group(1)))
                break
    return sorted(nums)


def list_available_episodes(
    env_name: str,
    benchmark_id: int | str,
    checkpoint_step: int | str,
    start_id: int | str | None = 0,
    *,
    data_root: str | Path = "data",
) -> list[int]:
    sid = normalize_start_id(start_id)
    for category in ("episodes", "renders", "text_trajectories"):
        target_dir = get_benchmark_dir(
            category=category,
            env_name=env_name,
            benchmark_id=benchmark_id,
            checkpoint_step=checkpoint_step,
            start_id=sid,
            data_root=data_root,
            for_write=False,
        )
        nums = _extract_episode_numbers_in_dir(target_dir)
        if nums:
            return nums
    return []


def list_available_start_ids(
    env_name: str,
    benchmark_id: int | str,
    checkpoint_step: int | str | None = None,
    *,
    data_root: str | Path = "data",
) -> list[int]:
    env_clean = process_env_name(env_name)
    found: set[int] = set()

    categories = ("episodes", "renders", "text_trajectories")
    for category in categories:
        cat_env_dir = Path(data_root) / category / env_clean
        if not cat_env_dir.is_dir():
            continue
        if checkpoint_step is not None:
            cp_dirs = [cat_env_dir / checkpoint_dir_name(env_clean, benchmark_id, checkpoint_step)]
        else:
            prefix = f"{env_clean}_{benchmark_id}_"
            cp_dirs = [d for d in cat_env_dir.iterdir() if d.is_dir() and d.name.startswith(prefix)]

        for cp_dir in cp_dirs:
            if not cp_dir.is_dir():
                continue
            start_subdirs = []
            for child in cp_dir.iterdir():
                if child.is_dir():
                    m = _START_DIR_RE.match(child.name)
                    if m and _extract_episode_numbers_in_dir(child):
                        start_subdirs.append(int(m.group(1)))
            if start_subdirs:
                found.update(start_subdirs)
            elif _extract_episode_numbers_in_dir(cp_dir):
                found.add(0)

    if not found:
        meta_path = start_states_metadata_path(env_clean, benchmark_id, data_root=data_root)
        if meta_path.is_file():
            try:
                raw = json.loads(meta_path.read_text(encoding="utf-8"))
                for item in raw.get("start_states", []):
                    found.add(normalize_start_id(item.get("start_id", 0)))
            except Exception:
                pass

    return sorted(found)


def load_start_states_metadata(
    env_name: str,
    benchmark_id: int | str,
    checkpoint_step: int | str | None = None,
    *,
    data_root: str | Path = "data",
) -> list[dict[str, Any]]:
    env_clean = process_env_name(env_name)
    meta_by_id: dict[int, dict[str, Any]] = {}
    meta_path = start_states_metadata_path(env_clean, benchmark_id, data_root=data_root)
    if meta_path.is_file():
        try:
            doc = json.loads(meta_path.read_text(encoding="utf-8"))
            for item in doc.get("start_states", []):
                if isinstance(item, dict):
                    sid = normalize_start_id(item.get("start_id", 0))
                    meta_by_id[sid] = dict(item)
        except Exception:
            pass

    available_ids = list_available_start_ids(
        env_name=env_clean,
        benchmark_id=benchmark_id,
        checkpoint_step=checkpoint_step,
        data_root=data_root,
    )
    if not available_ids and meta_by_id:
        available_ids = sorted(meta_by_id.keys())
    if not available_ids:
        available_ids = [0]

    out: list[dict[str, Any]] = []
    for sid in available_ids:
        saved = meta_by_id.get(sid, {})
        short_label = str(saved.get("short_label") or f"Start {sid + 1}")
        subtitle = str(saved.get("subtitle") or "")
        full_label = str(saved.get("full_label") or (f"{short_label}: {subtitle}" if subtitle else short_label))
        ep_count = (
            len(
                list_available_episodes(
                    env_name=env_clean,
                    benchmark_id=benchmark_id,
                    checkpoint_step=checkpoint_step,
                    start_id=sid,
                    data_root=data_root,
                )
            )
            if checkpoint_step is not None
            else int(saved.get("episode_count", 0) or 0)
        )
        out.append(
            {
                **saved,
                "start_id": sid,
                "short_label": short_label,
                "label": short_label,
                "full_label": full_label,
                "subtitle": subtitle,
                "episode_count": ep_count,
            }
        )
    return out


def build_projection_hash(
    env_name: str,
    benchmark_id: int | str,
    checkpoint_step: int | str,
    projection_method: str,
    start_id: int | str | None = 0,
) -> str:
    sid = normalize_start_id(start_id)
    return f"{process_env_name(env_name)}_{benchmark_id}_{checkpoint_step}_s{sid}_{projection_method}"


def legacy_projection_hash(
    env_name: str,
    benchmark_id: int | str,
    checkpoint_step: int | str,
    projection_method: str,
) -> str:
    return f"{process_env_name(env_name)}_{benchmark_id}_{checkpoint_step}_{projection_method}"


def resolve_projection_cache_path(
    cache_dir: str | Path,
    env_name: str,
    benchmark_id: int | str,
    checkpoint_step: int | str,
    projection_method: str,
    start_id: int | str | None = 0,
    *,
    suffix: str = ".npz",
    for_write: bool = False,
) -> Path:
    sid = normalize_start_id(start_id)
    base = Path(cache_dir)
    canonical = base / f"{build_projection_hash(env_name, benchmark_id, checkpoint_step, projection_method, sid)}{suffix}"
    if for_write or canonical.exists():
        return canonical
    if sid == 0:
        legacy = base / f"{legacy_projection_hash(env_name, benchmark_id, checkpoint_step, projection_method)}{suffix}"
        if legacy.exists():
            return legacy
    return canonical
