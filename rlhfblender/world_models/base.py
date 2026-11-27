from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np


@dataclass
class LatentTrajectory:
    """Projection-space trajectory plus model-native latent states."""

    projection: np.ndarray
    latents: list[Any]
    metadata: dict[str, Any] = field(default_factory=dict)


class WorldModelAdapter(Protocol):
    """Boundary for world models that consume latent trajectories."""

    name: str

    def encode_projection_states(self, projection: np.ndarray, inverse_states: list[Any]) -> LatentTrajectory:
        """Convert inverse-projected states into the model-native latent representation."""
