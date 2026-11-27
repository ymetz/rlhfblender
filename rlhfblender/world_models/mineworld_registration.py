from __future__ import annotations

from typing import Any

from rlhfblender.data_collection.environment_handler import initial_registration
from rlhfblender.data_models.global_models import Environment
from rlhfblender.world_models.mineworld_actions import action_names

MINEWORLD_ENV_ID = "MineWorld-v0"
MINEWORLD_ENTRY_POINT = "rlhfblender.world_models.mineworld_env:MineWorldEnv"
MINEWORLD_ADDITIONAL_PACKAGES = ["rlhfblender.world_models.mineworld_env"]


def mineworld_environment_kwargs(
    env_id: str = MINEWORLD_ENV_ID,
    backend: str = "procedural",
    env_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "env_id": env_id,
        "entry_point": MINEWORLD_ENTRY_POINT,
        "additional_gym_packages": MINEWORLD_ADDITIONAL_PACKAGES,
        "gym_env_kwargs": {"backend": backend, **(env_kwargs or {})},
        "action_names": action_names(),
    }


def create_mineworld_environment_model(
    env_id: str = MINEWORLD_ENV_ID,
    backend: str = "procedural",
    env_kwargs: dict[str, Any] | None = None,
) -> Environment:
    return initial_registration(**mineworld_environment_kwargs(env_id=env_id, backend=backend, env_kwargs=env_kwargs))
