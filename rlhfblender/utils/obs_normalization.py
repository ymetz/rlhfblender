"""
Generalizable, database-configurable Observation Normalization & Slot-Weighting Wrapper.

Settings live in `Experiment.environment_config["observation_normalization"]` (persisted in
`rlhfblender.db` and editable via `python -m rlhfblender.generate_data --env-config ...` or
the `/update_data` API) and can also be attached directly as a Gymnasium `env_wrapper`:
`rlhfblender.utils.obs_normalization:StructuredObsNormWrapper`.

Supported capabilities:
  * **Flattening** multi-dimensional numeric spaces (e.g. `(N_vehicles, F)` -> `(N_vehicles * F,)`).
  * **Per-feature bounds normalization** (`feature_bounds`: `{idx: [low, high]}` -> `[-1, 1]`).
  * **Structured slot-table normalization** (`slot_layout` for multi-entity / sensor-slot spaces):
      - `slot_feature_bounds` & `ego_feature_bounds` (normalize unscaled columns like `long_off`),
      - `mask_absent_slots` (zero all features when `presence <= 0`),
      - `max_distance` + `distance_indices` (ignore off-screen entities beyond camera radius),
      - `distance_decay` (taper neighbor slots smoothly by `1 - dist / max_distance` so entities
        entering/leaving perception range transition through `0.0` with **zero jump** in PCA/UMAP),
      - `ego_weight` & `neighbor_weight` (balance ego progression vs. surrounding context).
  * **Per-feature weights** (`feature_weights`: list or `{idx: weight}`) & `clip_range`.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from pydantic import BaseModel, Field


class SlotLayoutConfig(BaseModel):
    """Configuration for `[ego, neighbor_1, ..., neighbor_K]` slotted observations."""

    num_slots: int
    slot_dim: int
    presence_index: int | None = 0
    ego_slot: int = 0
    slot_feature_bounds: dict[str, tuple[float, float]] = Field(default_factory=dict)
    ego_feature_bounds: dict[str, tuple[float, float]] = Field(default_factory=dict)
    distance_indices: list[int] = Field(default_factory=lambda: [1, 2])
    max_distance: float | None = None
    distance_decay: bool = False
    mask_absent_slots: bool = True
    ego_weight: float = 1.0
    neighbor_weight: float = 1.0


class ObservationNormalizationConfig(BaseModel):
    """Declarative JSON-serializable schema stored in `Experiment.environment_config`."""

    enabled: bool = True
    flatten: bool = True
    use_space_bounds: bool = False
    feature_bounds: dict[str, tuple[float, float]] = Field(default_factory=dict)
    slot_layout: SlotLayoutConfig | None = None
    feature_weights: list[float] | dict[str, float] | None = None
    shift: list[float] | None = None
    scale: list[float] | None = None
    clip_range: tuple[float, float] | None = (-1.5, 1.5)


def _linear_to_unit(values: np.ndarray, low: float, high: float) -> np.ndarray:
    span = float(high) - float(low)
    if abs(span) < 1e-8:
        return np.zeros_like(values, dtype=np.float32)
    return (2.0 * (values - float(low)) / span - 1.0).astype(np.float32)


class StructuredObsNormalizer:
    """Pure-NumPy single-step & batched transformer shared by Gym wrappers and projections."""

    def __init__(
        self,
        config: dict[str, Any] | ObservationNormalizationConfig,
        observation_space: gym.spaces.Space | None = None,
    ) -> None:
        self.cfg = (
            config
            if isinstance(config, ObservationNormalizationConfig)
            else ObservationNormalizationConfig.model_validate(config)
        )
        self._space_low: np.ndarray | None = None
        self._space_high: np.ndarray | None = None
        if (
            self.cfg.use_space_bounds
            and isinstance(observation_space, spaces.Box)
            and np.all(np.isfinite(observation_space.low))
            and np.all(np.isfinite(observation_space.high))
        ):
            self._space_low = observation_space.low.astype(np.float32).reshape(-1)
            self._space_high = observation_space.high.astype(np.float32).reshape(-1)

    def transform_single(self, obs: np.ndarray) -> np.ndarray:
        arr = np.asarray(obs, dtype=np.float32)
        if not self.cfg.enabled:
            return arr.reshape(-1) if self.cfg.flatten else arr

        orig_shape = arr.shape
        flat = np.nan_to_num(arr.reshape(-1), nan=0.0, posinf=1e4, neginf=-1e4).copy()

        # 1. Optional space bounds -> [-1, 1]
        if self._space_low is not None and self._space_high is not None and self._space_low.size == flat.size:
            span = np.where(np.abs(self._space_high - self._space_low) > 1e-8, self._space_high - self._space_low, 1.0)
            flat = 2.0 * (flat - self._space_low) / span - 1.0

        # 2. Optional z-score / affine shift & scale
        if self.cfg.shift is not None and len(self.cfg.shift) == flat.size:
            flat = flat - np.asarray(self.cfg.shift, dtype=np.float32)
        if self.cfg.scale is not None and len(self.cfg.scale) == flat.size:
            denom = np.asarray(self.cfg.scale, dtype=np.float32)
            flat = flat / np.where(np.abs(denom) > 1e-8, denom, 1.0)

        # 3. Explicit flat feature bounds
        for idx_str, (lo, hi) in self.cfg.feature_bounds.items():
            idx = int(idx_str)
            if 0 <= idx < flat.size:
                flat[idx] = float(_linear_to_unit(np.array(flat[idx], dtype=np.float32), lo, hi))

        # 4. Structured slot-table processing (ego + neighbor slots)
        slot_cfg = self.cfg.slot_layout
        if slot_cfg is not None and slot_cfg.num_slots * slot_cfg.slot_dim == flat.size:
            slots = flat.reshape(slot_cfg.num_slots, slot_cfg.slot_dim).copy()

            # Pre-extract presence flags before bounds rescaling modifies column 0
            if slot_cfg.presence_index is not None and 0 <= slot_cfg.presence_index < slot_cfg.slot_dim:
                present = slots[:, slot_cfg.presence_index] > 0.5
            else:
                present = np.ones(slot_cfg.num_slots, dtype=bool)
            if 0 <= slot_cfg.ego_slot < slot_cfg.num_slots:
                present[slot_cfg.ego_slot] = True

            # Normalize shared neighbor slot columns (and ego unless overridden in ego_feature_bounds)
            for col_str, (lo, hi) in slot_cfg.slot_feature_bounds.items():
                col = int(col_str)
                if 0 <= col < slot_cfg.slot_dim:
                    for s_idx in range(slot_cfg.num_slots):
                        if s_idx == slot_cfg.ego_slot and col_str in slot_cfg.ego_feature_bounds:
                            continue
                        slots[s_idx, col] = float(
                            np.clip(_linear_to_unit(np.array(slots[s_idx, col], dtype=np.float32), lo, hi), -1.0, 1.0)
                        )

            for col_str, (lo, hi) in slot_cfg.ego_feature_bounds.items():
                col = int(col_str)
                if 0 <= slot_cfg.ego_slot < slot_cfg.num_slots and 0 <= col < slot_cfg.slot_dim:
                    slots[slot_cfg.ego_slot, col] = float(
                        np.clip(
                            _linear_to_unit(np.array(slots[slot_cfg.ego_slot, col], dtype=np.float32), lo, hi),
                            -1.0,
                            1.0,
                        )
                    )

            # Mask absent slots & apply distance cutoff / continuous proximity taper on neighbor slots
            valid_dist_cols = [c for c in slot_cfg.distance_indices if 0 <= c < slot_cfg.slot_dim]
            for s_idx in range(slot_cfg.num_slots):
                if s_idx == slot_cfg.ego_slot:
                    slots[s_idx] *= float(slot_cfg.ego_weight)
                    continue

                if slot_cfg.mask_absent_slots and not present[s_idx]:
                    slots[s_idx] = 0.0
                    continue

                proximity_factor = 1.0
                if slot_cfg.max_distance is not None and slot_cfg.max_distance > 1e-6 and valid_dist_cols:
                    dist = float(np.linalg.norm(slots[s_idx, valid_dist_cols]))
                    if dist >= slot_cfg.max_distance:
                        slots[s_idx] = 0.0
                        continue
                    if slot_cfg.distance_decay:
                        proximity_factor = max(0.0, 1.0 - dist / float(slot_cfg.max_distance))

                slots[s_idx] *= float(slot_cfg.neighbor_weight) * proximity_factor

            flat = slots.reshape(-1)

        # 5. Optional per-dimension feature weights
        if isinstance(self.cfg.feature_weights, list) and len(self.cfg.feature_weights) == flat.size:
            flat = flat * np.asarray(self.cfg.feature_weights, dtype=np.float32)
        elif isinstance(self.cfg.feature_weights, dict):
            for idx_str, weight in self.cfg.feature_weights.items():
                idx = int(idx_str)
                if 0 <= idx < flat.size:
                    flat[idx] *= float(weight)

        # 6. Final clip
        if self.cfg.clip_range is not None:
            lo, hi = float(self.cfg.clip_range[0]), float(self.cfg.clip_range[1])
            flat = np.clip(flat, lo, hi)

        return flat.astype(np.float32) if self.cfg.flatten else flat.reshape(orig_shape).astype(np.float32)

    def transform_batch(self, obs_batch: np.ndarray) -> np.ndarray:
        batch = np.asarray(obs_batch, dtype=np.float32)
        if batch.ndim <= 1:
            return self.transform_single(batch)
        return np.stack([self.transform_single(row) for row in batch], axis=0)


class StructuredObsNormWrapper(gym.ObservationWrapper):
    """Gymnasium `ObservationWrapper` driven by `ObservationNormalizationConfig`."""

    def __init__(
        self,
        env: gym.Env,
        config: dict[str, Any] | ObservationNormalizationConfig | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(env)
        merged_cfg = dict(config or {}) if not isinstance(config, ObservationNormalizationConfig) else config.model_dump()
        if kwargs:
            merged_cfg.update(kwargs)
        self.normalizer = StructuredObsNormalizer(merged_cfg, observation_space=env.observation_space)
        self.obs_norm_config = self.normalizer.cfg.model_dump()

        if isinstance(env.observation_space, spaces.Box):
            flat_dim = int(np.prod(env.observation_space.shape))
            target_shape = (flat_dim,) if self.normalizer.cfg.flatten else env.observation_space.shape
            if self.normalizer.cfg.clip_range is not None:
                lo, hi = float(self.normalizer.cfg.clip_range[0]), float(self.normalizer.cfg.clip_range[1])
            else:
                lo, hi = -np.inf, np.inf
            self.observation_space = spaces.Box(low=lo, high=hi, shape=target_shape, dtype=np.float32)

    def observation(self, observation: np.ndarray) -> np.ndarray:
        return self.normalizer.transform_single(observation)


def extract_obs_norm_config(
    environment_config: dict[str, Any] | None = None,
    env_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Extract an enabled `observation_normalization` dict from `environment_config` or `env_kwargs`."""
    cfg = None
    if isinstance(environment_config, dict):
        cfg = environment_config.get("observation_normalization")
    if cfg is None and isinstance(env_kwargs, dict):
        cfg = env_kwargs.get("observation_normalization")
    if isinstance(cfg, dict) and cfg.get("enabled", True):
        return cfg
    return None


def maybe_wrap_observation_normalization(
    env: gym.Env,
    environment_config: dict[str, Any] | None = None,
    env_kwargs: dict[str, Any] | None = None,
) -> gym.Env:
    """Wrap `env` in `StructuredObsNormWrapper` if `observation_normalization` is configured."""
    cfg = extract_obs_norm_config(environment_config=environment_config, env_kwargs=env_kwargs)
    if cfg is None:
        return env
    return StructuredObsNormWrapper(env, config=cfg)
