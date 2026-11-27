from __future__ import annotations

from typing import Any

from rlhfblender.data_collection.environment_handler import initial_registration
from rlhfblender.data_models.global_models import Environment
from rlhfblender.world_models.open_oasis.actions import action_names

OPEN_OASIS_ENV_ID = "OpenOasis-v0"
OPEN_OASIS_ENTRY_POINT = "rlhfblender.world_models.open_oasis.gym_env:OpenOasisEnv"
OPEN_OASIS_ADDITIONAL_PACKAGES = ["rlhfblender.world_models.open_oasis"]


def open_oasis_environment_kwargs(
    env_id: str = OPEN_OASIS_ENV_ID,
    backend: str = "procedural",
    env_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "env_id": env_id,
        "entry_point": OPEN_OASIS_ENTRY_POINT,
        "additional_gym_packages": OPEN_OASIS_ADDITIONAL_PACKAGES,
        "gym_env_kwargs": {"backend": backend, **(env_kwargs or {})},
        "action_names": action_names(),
    }


def create_open_oasis_environment_model(
    env_id: str = OPEN_OASIS_ENV_ID,
    backend: str = "procedural",
    env_kwargs: dict[str, Any] | None = None,
) -> Environment:
    return initial_registration(**open_oasis_environment_kwargs(env_id=env_id, backend=backend, env_kwargs=env_kwargs))
