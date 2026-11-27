from __future__ import annotations

from typing import Any

import numpy as np

from rlhfblender.world_models.base import LatentTrajectory


class MineWorldLatentAdapter:
    """
    Storage adapter for MineWorld-style latent trajectory control.

    The public MineWorld repo currently exposes inference/demo scripts rather
    than a stable pip package API, so this adapter deliberately avoids importing
    MineWorld at module import time. The projection UI can still persist a
    model-latent artifact now; a concrete encoder/decoder can be added here
    once checkpoint/config locations are available in deployment.
    """

    name = "mineworld"

    def encode_projection_states(self, projection: np.ndarray, inverse_states: list[Any]) -> LatentTrajectory:
        return LatentTrajectory(
            projection=np.asarray(projection, dtype=np.float32),
            latents=inverse_states,
            metadata={
                "world_model": self.name,
                "latent_format": "inverse_projection_state",
            },
        )
