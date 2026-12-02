import os
import shutil
import time
from collections import Counter
from copy import deepcopy
from pathlib import Path
from typing import Any

import cv2
import gymnasium as gym
import numpy as np
from databases import Database
from stable_baselines3.common.vec_env import VecEnv

import rlhfblender.data_collection.environment_handler as environment_handler
import rlhfblender.data_collection.framework_selector as framework_selector
import rlhfblender.data_handling.database_handler as db_handler
from rlhfblender.data_collection.episode_recorder import EpisodeRecorder
from rlhfblender.data_models.global_models import Environment, Experiment, Project
from rlhfblender.utils import process_env_name
from rlhfblender.utils.benchmark_paths import (
    get_benchmark_dir,
    normalize_start_id,
    resolve_artifact_path,
    resolve_initial_state_path,
    save_start_states_metadata,
)
from rlhfblender.utils.read_sb3_configs import read_sb3_configs

# Initialize database
database = Database(os.environ.get("RLHFBLENDER_DB_HOST", "sqlite:///rlhfblender.db"))

DATA_ROOT_DIR = "data"
BENCHMARK_DIR = "saved_benchmarks"


def _resolve_norm_env_path(model_path: str, env_id: str) -> str:
    """
    Resolve directory that should contain SB3 stats/config artifacts.
    Supports both:
      - <run_dir>/<processed_env>/vecnormalize.pkl
      - <processed_env_dir>/vecnormalize.pkl
    """
    env_component = process_env_name(env_id)
    candidates = [
        os.path.join(model_path, env_component),
        model_path,
    ]

    for candidate in candidates:
        if os.path.isfile(os.path.join(candidate, "vecnormalize.pkl")) or os.path.isfile(os.path.join(candidate, "config.yml")):
            return candidate

    return candidates[0]


def _read_training_config(model_path: str, env_id: str) -> dict[str, Any]:
    """Best-effort read of SB3 zoo `config.yml` for env wrapper settings."""
    env_component = process_env_name(env_id)
    config_candidates = [
        os.path.join(model_path, env_component, "config.yml"),
        os.path.join(model_path, "config.yml"),
    ]

    for config_path in config_candidates:
        if not os.path.isfile(config_path):
            continue
        try:
            parsed = read_sb3_configs(config_path)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            continue

    return {}


def _parse_normalize_kwargs(normalize_value: Any) -> tuple[bool, dict[str, Any]]:
    """Normalize SB3 `normalize` config into (enabled, kwargs)."""
    if isinstance(normalize_value, dict):
        return True, dict(normalize_value)

    if isinstance(normalize_value, str):
        stripped = normalize_value.strip()
        if stripped.lower() in {"", "false", "0", "none"}:
            return False, {}
        if stripped.startswith("dict("):
            try:
                parsed = eval(stripped, {"__builtins__": {}, "dict": dict}, {})
                if isinstance(parsed, dict):
                    return True, dict(parsed)
            except Exception:
                pass
        return True, {}

    return bool(normalize_value), {}


def _resolve_benchmark_environment_config(
    exp: Experiment,
    model_path: str,
    norm_env_path: str,
) -> dict[str, Any]:
    """
    Compose environment config for benchmark rollouts.
    Ensures normalization settings are available when training used VecNormalize.
    """
    env_config = deepcopy(exp.environment_config) if isinstance(exp.environment_config, dict) else {}
    env_config.setdefault("env_kwargs", {})

    training_config = _read_training_config(model_path=model_path, env_id=exp.env_id)

    if "normalize" not in env_config:
        normalize_enabled = False
        normalize_kwargs: dict[str, Any] = {}

        if "normalize" in training_config:
            normalize_enabled, normalize_kwargs = _parse_normalize_kwargs(training_config.get("normalize"))
        elif os.path.isfile(os.path.join(norm_env_path, "vecnormalize.pkl")):
            # Fallback: if stats exist, assume training used VecNormalize.
            normalize_enabled = True

        if normalize_enabled:
            env_config["normalize"] = True
            env_config["normalize_kwargs"] = normalize_kwargs

    if env_config.get("normalize", False):
        env_config.setdefault("normalize_kwargs", {})

        # Align with SB3 behavior: include gamma in normalize kwargs when available.
        if "gamma" in training_config and "gamma" not in env_config["normalize_kwargs"]:
            env_config["normalize_kwargs"]["gamma"] = training_config["gamma"]

    if "frame_stack" not in env_config and "frame_stack" in training_config:
        env_config["frame_stack"] = training_config["frame_stack"]

    return env_config


def _sanitize_for_filename(value: str) -> str:
    """Return a filesystem-friendly name."""
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in value)


def _normalize_observation_step(obs_step: Any, expected_obs_dim: int) -> np.ndarray | None:
    """Flatten and validate one observation step against the expected dimension."""
    flat_obs = np.asarray(obs_step, dtype=np.float32).reshape(-1)
    if expected_obs_dim > 0 and flat_obs.size != expected_obs_dim:
        return None
    return flat_obs


def _normalize_action_step(
    action_step: Any,
    is_discrete_action: bool,
    action_dim: int,
) -> tuple[np.ndarray | None, str | None]:
    """Normalize one action step to fixed dimensional representation."""
    flat_action = np.asarray(action_step)

    if is_discrete_action:
        flat_action = flat_action.reshape(-1)
        if flat_action.size == 0:
            return None, "invalid_action"
        if flat_action.size == action_dim and np.isfinite(flat_action).all():
            action_index = int(np.argmax(flat_action))
        else:
            action_index = int(flat_action[0])
        if action_index < 0 or action_index >= action_dim:
            return None, "invalid_action"
        one_hot = np.zeros(action_dim, dtype=np.float32)
        one_hot[action_index] = 1.0
        return one_hot, None

    flat_action = np.asarray(action_step, dtype=np.float32).reshape(-1)
    if action_dim > 0 and flat_action.size != action_dim:
        return None, "dim_mismatch"
    return flat_action, None


def _filter_consistent_supervised_samples(
    samples: list[tuple[tuple[Any, Any, Any], Any]],
    checkpoint_step: str,
) -> list[tuple[tuple[Any, Any, Any], Any]]:
    """Keep only samples matching the most common tensor-shape signature."""
    if not samples:
        return samples

    shape_counter = Counter(
        (
            tuple(sample[0][0].shape),  # obs tensor shape
            tuple(sample[0][1].shape),  # action tensor shape
            tuple(sample[0][2].shape),  # mask tensor shape
        )
        for sample in samples
    )
    target_signature, _ = shape_counter.most_common(1)[0]
    filtered_samples = []
    for sample in samples:
        signature = (
            tuple(sample[0][0].shape),
            tuple(sample[0][1].shape),
            tuple(sample[0][2].shape),
        )
        if signature == target_signature:
            filtered_samples.append(sample)

    if len(filtered_samples) < len(samples):
        print(
            "[INFO] Dropped inconsistent supervised samples before training: "
            f"kept={len(filtered_samples)}, dropped={len(samples) - len(filtered_samples)}, "
            f"target_signature={target_signature}, checkpoint={checkpoint_step}"
        )

    return filtered_samples


def _create_supervised_reward_model(
    env_id: str,
    observation_space: gym.spaces.Space,
    action_space: gym.spaces.Space,
    learning_rate: float,
    ensemble_count: int,
):
    """Create reward model architecture compatible with environment observation/action spaces."""
    from multi_type_feedback.networks import (
        SingleCnnNetwork,
        SingleNetwork,
        calculate_single_reward_loss,
    )

    is_visual_env = "ALE/" in env_id or "procgen" in env_id
    model_class = SingleCnnNetwork if is_visual_env else SingleNetwork
    return model_class(
        input_spaces=(observation_space, action_space),
        hidden_dim=256,
        action_hidden_dim=(16 if is_visual_env else 32),
        layer_num=(3 if is_visual_env else 6),
        cnn_channels=((16, 32, 32) if is_visual_env else None),
        output_dim=1,
        loss_function=calculate_single_reward_loss,
        learning_rate=learning_rate,
        ensemble_count=ensemble_count,
    )


def _maybe_warm_start_reward_model(reward_model, warm_start_checkpoint: str | None) -> None:
    """Load model weights from a previous checkpoint when available."""
    import torch

    if not warm_start_checkpoint or not os.path.isfile(warm_start_checkpoint):
        return

    try:
        warm_state = torch.load(warm_start_checkpoint, map_location="cpu", weights_only=False)
        state_dict = (
            warm_state["state_dict"]
            if isinstance(warm_state, dict) and "state_dict" in warm_state
            else warm_state
        )
        reward_model.load_state_dict(state_dict, strict=False)
        print(f"[INFO] Warm-started reward model from {warm_start_checkpoint}")
    except Exception as warm_error:
        print(f"[WARN] Failed to warm-start from {warm_start_checkpoint}: {warm_error}")


def _extract_step_reward_samples(
    episode_data: dict[str, np.ndarray],
    max_trajectories: int,
    observation_space: gym.spaces.Space,
    action_space: gym.spaces.Space,
) -> list[tuple[tuple[Any, Any, Any], Any]]:
    """
    Convert episode-wise benchmark recordings into supervised single-step samples:
    ((obs_t, act_t, mask_t), reward_t).
    """
    import torch

    if max_trajectories <= 0:
        return []

    is_discrete_action = isinstance(action_space, gym.spaces.Discrete)
    action_dim = action_space.n if is_discrete_action else int(np.prod(getattr(action_space, "shape", ()) or (1,)))
    expected_obs_dim = int(np.prod(getattr(observation_space, "shape", ()) or (1,)))

    samples: list[tuple[tuple[Any, Any, Any], Any]] = []
    used_trajectories = 0
    skipped_counts = {"dim_mismatch": 0, "invalid_action": 0, "non_finite_reward": 0}

    n_episodes = min(
        len(episode_data.get("obs", [])),
        len(episode_data.get("actions", [])),
        len(episode_data.get("rewards", [])),
        len(episode_data.get("dones", [])),
    )

    for episode_idx in range(n_episodes):
        if used_trajectories >= max_trajectories:
            break

        obs_episode = np.asarray(episode_data["obs"][episode_idx])
        action_episode = np.asarray(episode_data["actions"][episode_idx])
        reward_episode = np.asarray(episode_data["rewards"][episode_idx])
        done_episode = np.asarray(episode_data["dones"][episode_idx])

        if obs_episode.size == 0 or action_episode.size == 0 or reward_episode.size == 0:
            continue

        flat_done = done_episode.reshape(-1) if done_episode.shape else np.array([done_episode])
        if flat_done.size == 0 or not bool(flat_done[-1]):
            # Ignore incomplete trajectories.
            continue

        used_trajectories += 1
        n_steps = min(obs_episode.shape[0], action_episode.shape[0], reward_episode.shape[0])

        for step_idx in range(n_steps):
            obs_step = _normalize_observation_step(obs_episode[step_idx], expected_obs_dim)
            if obs_step is None:
                skipped_counts["dim_mismatch"] += 1
                continue

            normalized_action, error_type = _normalize_action_step(
                action_episode[step_idx], is_discrete_action=is_discrete_action, action_dim=action_dim
            )
            if normalized_action is None:
                skipped_counts[error_type or "dim_mismatch"] += 1
                continue

            reward_value = float(np.asarray(reward_episode[step_idx]).reshape(-1)[0])
            if not np.isfinite(reward_value):
                skipped_counts["non_finite_reward"] += 1
                continue

            obs_tensor = torch.as_tensor(obs_step, dtype=torch.float32).unsqueeze(0)
            action_tensor = torch.as_tensor(normalized_action, dtype=torch.float32).unsqueeze(0)
            mask_tensor = torch.ones((1, 1), dtype=torch.float32)
            reward_tensor = torch.as_tensor(reward_value, dtype=torch.float32)

            samples.append(((obs_tensor, action_tensor, mask_tensor), reward_tensor))

    if any(value > 0 for value in skipped_counts.values()):
        print(
            "[INFO] Supervised sample filtering summary: "
            f"dim_mismatch={skipped_counts['dim_mismatch']}, "
            f"invalid_action={skipped_counts['invalid_action']}, "
            f"non_finite_reward={skipped_counts['non_finite_reward']}, "
            f"kept={len(samples)}"
        )

    return samples


def _build_and_train_supervised_reward_model(  # noqa: C901
    samples: list[tuple[tuple[Any, Any, Any], Any]],
    observation_space: gym.spaces.Space,
    action_space: gym.spaces.Space,
    env_id: str,
    exp_name: str,
    checkpoint_step: str,
    save_dir: str,
    warm_start_checkpoint: str | None = None,
    max_epochs: int = 100,
    patience: int = 8,
    validation_split: float = 0.2,
    batch_size: int = 64,
    learning_rate: float = 1e-5,
    ensemble_count: int = 4,
    seed: int = 42,
) -> str | None:
    """Train a supervised reward model from step-level samples and save as a PL-compatible checkpoint."""
    if len(samples) < 4:
        print(
            f"[WARN] Not enough supervised samples for checkpoint {checkpoint_step}. "
            f"Need >=4, got {len(samples)}. Skipping reward model training."
        )
        return None

    samples = _filter_consistent_supervised_samples(samples=samples, checkpoint_step=checkpoint_step)

    if len(samples) < 4:
        print(
            f"[WARN] Not enough consistent supervised samples for checkpoint {checkpoint_step} after filtering. "
            f"Need >=4, got {len(samples)}. Skipping reward model training."
        )
        return None

    import pytorch_lightning as pl
    import torch
    from pytorch_lightning import Callback, Trainer
    from pytorch_lightning.callbacks.early_stopping import EarlyStopping
    from torch.utils.data import DataLoader, Dataset, random_split

    class _StepRewardDataset(Dataset):
        def __init__(self, data: list[tuple[tuple[Any, Any, Any], Any]]):
            self.data = data

        def __len__(self):
            return len(self.data)

        def __getitem__(self, index):
            return self.data[index]

    class _BestStateCallback(Callback):
        def __init__(self):
            super().__init__()
            self.best_val_loss = float("inf")
            self.best_state_dict: dict[str, Any] | None = None

        def on_validation_epoch_end(self, trainer, pl_module):
            if trainer.sanity_checking:
                return
            metric = trainer.callback_metrics.get("val_loss")
            if metric is None:
                return
            val_loss = float(metric.detach().cpu().item())
            if np.isfinite(val_loss) and val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.best_state_dict = {
                    key: value.detach().cpu().clone()
                    for key, value in pl_module.state_dict().items()
                }

    pl.seed_everything(seed, workers=True)

    full_dataset = _StepRewardDataset(samples)
    raw_val_size = int(len(full_dataset) * validation_split)
    val_size = min(max(1, raw_val_size), len(full_dataset) - 1)
    train_size = len(full_dataset) - val_size

    if train_size < 1 or val_size < 1:
        print(
            f"[WARN] Invalid train/validation split for checkpoint {checkpoint_step} "
            f"(train={train_size}, val={val_size}). Skipping."
        )
        return None

    split_generator = torch.Generator().manual_seed(seed)
    train_set, val_set = random_split(full_dataset, lengths=[train_size, val_size], generator=split_generator)

    effective_ensemble = ensemble_count if train_size >= ensemble_count else 1

    # Masksemble-based models require enough samples and ensemble-compatible batching.
    # Fall back to a single model if either split is too small.
    if effective_ensemble > 1 and (train_size < effective_ensemble or val_size < effective_ensemble):
        print(
            f"[INFO] Falling back to ensemble_count=1 for checkpoint {checkpoint_step} "
            f"(train_size={train_size}, val_size={val_size}, requested_ensemble={effective_ensemble})."
        )
        effective_ensemble = 1

    effective_batch_size = max(1, min(batch_size, train_size))
    if effective_ensemble > 1:
        # Ensure train batch size is a positive multiple of ensemble size.
        effective_batch_size = (effective_batch_size // effective_ensemble) * effective_ensemble
        if effective_batch_size < effective_ensemble:
            effective_batch_size = effective_ensemble

    val_batch_size = max(1, min(effective_batch_size, val_size))
    if effective_ensemble > 1:
        val_batch_size = (val_batch_size // effective_ensemble) * effective_ensemble
        if val_batch_size < effective_ensemble:
            val_batch_size = effective_ensemble

    train_loader = DataLoader(
        train_set,
        batch_size=effective_batch_size,
        shuffle=True,
        pin_memory=False,
        num_workers=0,
        drop_last=effective_ensemble > 1,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=val_batch_size,
        shuffle=False,
        pin_memory=False,
        num_workers=0,
        drop_last=effective_ensemble > 1,
    )

    reward_model = _create_supervised_reward_model(
        env_id=env_id,
        observation_space=observation_space,
        action_space=action_space,
        learning_rate=learning_rate,
        ensemble_count=effective_ensemble,
    )
    _maybe_warm_start_reward_model(reward_model=reward_model, warm_start_checkpoint=warm_start_checkpoint)

    best_state_callback = _BestStateCallback()
    early_stopping = EarlyStopping(
        monitor="val_loss",
        mode="min",
        patience=max(1, patience),
        min_delta=1e-6,
    )

    accelerator = "gpu" if torch.cuda.is_available() else "cpu"
    trainer = Trainer(
        max_epochs=max(1, max_epochs),
        accelerator=accelerator,
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        callbacks=[early_stopping, best_state_callback],
        check_val_every_n_epoch=1,
        num_sanity_val_steps=0,
        enable_model_summary=False,
    )

    trainer.fit(reward_model, train_dataloaders=train_loader, val_dataloaders=val_loader)

    if best_state_callback.best_state_dict is not None:
        reward_model.load_state_dict(best_state_callback.best_state_dict)

    sanitized_exp_name = _sanitize_for_filename(exp_name if exp_name else process_env_name(env_id))
    model_filename = f"reward_model_{sanitized_exp_name}_cp{checkpoint_step}.ckpt"
    model_path = str(Path(save_dir) / model_filename)
    Path(save_dir).mkdir(parents=True, exist_ok=True)

    checkpoint_dict = {
        "state_dict": deepcopy(reward_model.state_dict()),
        "lr_schedulers": [],
        "epoch": int(getattr(trainer, "current_epoch", 0)),
        "global_step": int(getattr(trainer, "global_step", 0)),
        "pytorch-lightning_version": pl.__version__,
        "hyper_parameters": reward_model.hparams,
        "optimizer_states": [],
        "callbacks": {},
    }
    torch.save(checkpoint_dict, model_path)

    val_metric = trainer.callback_metrics.get("val_loss")
    if val_metric is not None:
        print(
            f"[INFO] Trained reward model for checkpoint {checkpoint_step}. "
            f"Best val_loss={float(val_metric.detach().cpu().item()):.6f}. Saved to: {model_path}"
        )
    else:
        print(f"[INFO] Trained reward model for checkpoint {checkpoint_step}. Saved to: {model_path}")

    return model_path


async def init_db():
    # Make sure all database tables exist
    await db_handler.create_table_from_model(database, Project)
    await db_handler.create_table_from_model(database, Experiment)
    await db_handler.create_table_from_model(database, Environment)


def get_custom_thumbnail_creator(env_id: str):
    try:
        if "BabyAI" in env_id:
            from rlhfblender.utils.babyai_utils import trajectory_plotter as tp

            return tp.generate_thumbnail
    except Exception:
        return None

    return None


import asyncio

_REGISTRATION_LOCKS: dict[int, asyncio.Lock] = {}


def _get_registration_lock() -> asyncio.Lock:
    loop = asyncio.get_running_loop()
    lock = _REGISTRATION_LOCKS.get(id(loop))
    if lock is None:
        lock = asyncio.Lock()
        _REGISTRATION_LOCKS[id(loop)] = lock
    return lock


async def add_to_project(project: str = "RLHF-Blender", env: str | None = None, exp: str | None = None):
    """Add an environment or experiment to a project atomically under concurrent sessions."""
    async with _get_registration_lock():
        # Check if project exists
        if not await db_handler.check_if_exists(database, Project, key=project, key_column="project_name"):
            # Register new project
            await db_handler.add_entry(
                database,
                Project,
                Project(project_name=project, created_timestamp=int(time.time())).model_dump(),
            )
            existing_envs = []
            existing_exps = []
        else:
            # Get the project and existing envs and exps
            project_obj: Project = await db_handler.get_single_entry(database, Project, key=project, key_column="project_name")
            existing_envs = project_obj.project_environments
            existing_exps = project_obj.project_experiments

        # Now add env or exp to project
        if env is not None and env not in existing_envs:
            await db_handler.update_entry(
                database,
                Project,
                key=project,
                key_column="project_name",
                data={"project_environments": [*existing_envs, env]},
            )
        if exp is not None and exp not in existing_exps:
            await db_handler.update_entry(
                database,
                Project,
                key=project,
                key_column="project_name",
                data={"project_experiments": [*existing_exps, exp]},
            )


async def register_env(
    env_id: str,
    entry_point: str | None = "",
    display_name: str = "",
    additional_gym_packages: list[str] | None = None,
    env_kwargs: dict | None = None,
    action_names: list[str] | None = None,
    env_description: str = "",
    project: str = "RLHF-Blender",
):
    """Register an environment in the database."""
    env_name = display_name if display_name != "" else env_id
    env_kwargs = env_kwargs if env_kwargs is not None else {}
    additional_gym_packages = additional_gym_packages if additional_gym_packages is not None else []

    # Check if environment is already registered
    if not await db_handler.check_if_exists(database, Environment, key=env_id, key_column="registration_id"):
        # Register the environment
        env: Environment = environment_handler.initial_registration(
            env_id=env_id,
            entry_point=entry_point,
            additional_gym_packages=additional_gym_packages,
            gym_env_kwargs=env_kwargs,
            action_names=action_names,
        )

        env.env_name = env_name
        env.description = env_description

        await db_handler.add_entry(database, Environment, env.model_dump())
        print(f"Registered environment {env_name} in project {project}")
    else:
        print(f"Environment with id {env_id} already exists. Skipping registration.")
    await add_to_project(project=project, env=env_id)


def merge_environment_config(current: dict, updates: dict) -> dict:
    """Merge explicit settings recursively, preserving unspecified experiment settings."""
    merged = dict(current)
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = merge_environment_config(merged[key], value)
        else:
            merged[key] = value
    return merged


async def register_experiment(
    exp_name: str,
    env_id: str,
    algorithm: str | None = None,
    env_kwargs: dict | None = None,
    path: str | None = "",
    framework: str = "StableBaselines3",
    exp_kwargs: dict | None = None,
    project: str | None = "RLHF-Blender",
    environment_config: dict | None = None,
):
    """Register or configure an experiment and attach it to the selected project."""
    config_updates = merge_environment_config(environment_config or {}, {"env_kwargs": env_kwargs} if env_kwargs else {})
    exp_kwargs = exp_kwargs if exp_kwargs is not None else {}

    # Check if experiment is already registered
    if not await db_handler.check_if_exists(database, Experiment, key=exp_name, key_column="exp_name"):
        exp = Experiment(
            exp_name=exp_name,
            env_id=env_id,
            path=path,
            algorithm=algorithm.lower() if algorithm else "",
            environment_config=merge_environment_config({"env_kwargs": {}}, config_updates),
            framework=framework,
            **exp_kwargs,
        )
        await db_handler.add_entry(database, Experiment, exp.model_dump())
        print(f"Registered experiment {exp_name} in project {project}")
    else:
        exp = await db_handler.get_single_entry(database, Experiment, key=exp_name, key_column="exp_name")
        if exp.env_id != env_id:
            raise ValueError(f"Experiment {exp_name!r} belongs to {exp.env_id!r}, not {env_id!r}. Use a new experiment name.")
        if config_updates:
            await db_handler.update_entry(
                database,
                Experiment,
                key=exp.id,
                data={"environment_config": merge_environment_config(exp.environment_config, config_updates)},
            )
            print(f"Updated environment configuration for experiment {exp_name}")
        else:
            print(f"Experiment with name {exp_name} already exists. Keeping its configuration.")
    await add_to_project(project=project, env=env_id, exp=exp_name)


_DASH_DEFAULT_START_SPECS: list[dict[str, Any]] = [
    {
        "subtitle": "Straight Approach",
        "scenario_name": "rough_road",
        "reset_options": {
            "scenarioName": "rough_road",
            "startMode": "manual",
            "clearRecording": True,
            "startStation": 2.0,
            "startLatitude": 1.85,
            "initialSpeed": 6.5,
        },
    },
    {
        "subtitle": "S-Bend Obstacles",
        "scenario_name": "rough_road",
        "reset_options": {
            "scenarioName": "rough_road",
            "startMode": "manual",
            "clearRecording": True,
            "startStation": 26.0,
            "startLatitude": 1.55,
            "initialSpeed": 5.0,
        },
    },
    {
        "subtitle": "Curve Approach",
        "scenario_name": "rough_road",
        "reset_options": {
            "scenarioName": "rough_road",
            "startMode": "manual",
            "clearRecording": True,
            "startStation": 74.0,
            "startLatitude": 0.55,
            "initialSpeed": 5.0,
        },
    },
    {
        "subtitle": "Upper Sweeping Curve",
        "scenario_name": "rough_road",
        "reset_options": {
            "scenarioName": "rough_road",
            "startMode": "manual",
            "clearRecording": True,
            "startStation": 146.0,
            "startLatitude": -0.9,
            "initialSpeed": 6.5,
        },
    },
]


def _build_start_specs_for_run(benchmark_run: dict[str, Any], env_id: str) -> list[dict[str, Any]]:
    """Build ordered starting-position descriptors `0 .. K-1` for a benchmark run."""
    explicit_specs = benchmark_run.get("start_state_specs")
    if isinstance(explicit_specs, list) and explicit_specs:
        out = []
        for idx, spec in enumerate(explicit_specs):
            item = dict(spec) if isinstance(spec, dict) else {}
            sid = normalize_start_id(item.get("start_id", idx))
            item["start_id"] = sid
            item.setdefault("short_label", f"Start {sid + 1}")
            item.setdefault("label", item["short_label"])
            out.append(item)
        return out

    if "start_id" in benchmark_run and benchmark_run.get("num_start_states") is None:
        sid = normalize_start_id(benchmark_run.get("start_id", 0))
        return [
            {
                "start_id": sid,
                "short_label": f"Start {sid + 1}",
                "label": str(benchmark_run.get("start_label") or f"Start {sid + 1}"),
                "seed": benchmark_run.get("seed", 100 + sid * 137),
                "reset_options": benchmark_run.get("reset_options"),
            }
        ]

    num_starts = max(1, int(benchmark_run.get("num_start_states", 1) or 1))
    seeds = benchmark_run.get("start_state_seeds") or []
    from rlhfblender.data_collection.llm_text_trajectory_env import DEFAULT_TRAJECTORY_BANK, is_text_environment_id

    specs: list[dict[str, Any]] = []
    for sid in range(num_starts):
        seed_val = int(seeds[sid]) if sid < len(seeds) else (100 + sid * 137)
        if is_text_environment_id(env_id):
            bank_entry = DEFAULT_TRAJECTORY_BANK[sid % len(DEFAULT_TRAJECTORY_BANK)]
            task_title = str(bank_entry.get("id", f"prompt_{sid + 1}")).replace("_", " ").title()
            domain = str(bank_entry.get("domain", ""))
            short_label = f"Prompt {sid + 1}"
            specs.append(
                {
                    "start_id": sid,
                    "short_label": short_label,
                    "subtitle": task_title,
                    "domain": domain,
                    "prompt": str(bank_entry.get("prompt", "")),
                    "label": f"{short_label}: {task_title}",
                    "seed": seed_val,
                    "reset_options": {"task_index": sid},
                }
            )
        elif "dash-driving" in env_id.lower():
            dash_preset = _DASH_DEFAULT_START_SPECS[sid % len(_DASH_DEFAULT_START_SPECS)]
            scen_title = str(dash_preset["subtitle"])
            scen_key = str(dash_preset["scenario_name"])
            short_label = f"Start {sid + 1}"
            specs.append(
                {
                    "start_id": sid,
                    "short_label": short_label,
                    "subtitle": scen_title,
                    "scenario_name": scen_key,
                    "label": f"{short_label}: {scen_title}",
                    "seed": seed_val,
                    "reset_options": dict(dash_preset["reset_options"]),
                }
            )
        else:
            short_label = f"Start {sid + 1}"
            specs.append(
                {
                    "start_id": sid,
                    "short_label": short_label,
                    "subtitle": "",
                    "label": short_label,
                    "seed": seed_val,
                    "reset_options": None,
                }
            )
    return specs


async def run_benchmark(requests: list[dict]) -> list[tuple[dict[str, Any], int, list[dict[str, Any]]]]:
    """Run benchmarks across checkpoints and starting positions."""
    completed_runs: list[tuple[dict[str, Any], int, list[dict[str, Any]]]] = []
    latest_reward_models_by_exp: dict[str, str] = {}
    for benchmark_run in requests:
        env_key = benchmark_run.get("env") or benchmark_run.get("env_id") or ""
        benchmark_run["env"] = env_key
        exp_key = benchmark_run.get("exp", "")
        checkpoint_step = benchmark_run.get("checkpoint_step", -1)

        # Check if experiment exists
        if exp_key != "" and await db_handler.check_if_exists(
            database, Experiment, key=exp_key, key_column="exp_name"
        ):
            exp: Experiment = await db_handler.get_single_entry(
                database, Experiment, key=exp_key, key_column="exp_name"
            )
            database_env = await db_handler.get_single_entry(
                database, Environment, key=exp.env_id, key_column="registration_id"
            )
            benchmark_run["env"] = exp.env_id if not benchmark_run.get("env") else benchmark_run["env"]
        else:
            # Register experiment and environment if necessary
            if not await db_handler.check_if_exists(
                database, Environment, key=benchmark_run["env"], key_column="registration_id"
            ):
                await register_env(env_id=benchmark_run["env"], project=benchmark_run.get("project", "RLHF-Blender"))
            database_env = await db_handler.get_single_entry(
                database, Environment, key=benchmark_run["env"], key_column="registration_id"
            )
            # Create and register a "dummy" experiment
            exp_name = f"{benchmark_run['env']}_{benchmark_run['benchmark_type']}_experiment"
            await register_experiment(
                exp_name=exp_name,
                env_id=benchmark_run["env"],
                path=benchmark_run.get("path", ""),
                algorithm=benchmark_run.get("algorithm", None),
                framework=benchmark_run.get("framework", "random"),
                env_kwargs=benchmark_run.get("env_kwargs", {}),
                project=benchmark_run.get("project", "RLHF-Blender"),
                environment_config=benchmark_run.get("environment_config"),
            )
            exp = await db_handler.get_single_entry(database, Experiment, key=exp_name, key_column="exp_name")

        # Add the current checkpoint to the experiment
        existing_checkpoints = list(exp.checkpoint_list) if exp.checkpoint_list else []
        if str(checkpoint_step) not in [str(c) for c in existing_checkpoints]:
            existing_checkpoints.append(str(checkpoint_step))
            existing_checkpoints.sort(key=lambda x: int(x))
            exp.checkpoint_list = existing_checkpoints
            await db_handler.update_entry(
                database,
                Experiment,
                key=exp.id,
                data={"checkpoint_list": existing_checkpoints},
            )

        norm_env_path = _resolve_norm_env_path(model_path=benchmark_run.get("path", ""), env_id=exp.env_id)
        benchmark_env_config = _resolve_benchmark_environment_config(
            exp=exp,
            model_path=benchmark_run.get("path", ""),
            norm_env_path=norm_env_path,
        )

        benchmark_env = (
            environment_handler.get_environment(
                exp.env_id,
                environment_config=benchmark_env_config,
                n_envs=1,
                norm_env_path=norm_env_path,
                checkpoint_step=checkpoint_step,
                additional_packages=database_env.additional_gym_packages,
                gym_entry_point=database_env.gym_entry_point,
            )
            if "BabyAI" not in exp.env_id
            else gym.make(exp.env_id, render_mode="rgb_array")
        )

        framework = exp.framework
        if benchmark_run.get("benchmark_type") == "random":
            framework = "Random"

        agent = framework_selector.get_agent(framework=framework)(
            observation_space=benchmark_env.observation_space,
            action_space=benchmark_env.action_space,
            exp=exp,
            env=benchmark_env,
            device="auto",
            checkpoint_step=checkpoint_step,
        )

        from rlhfblender.data_collection.llm_text_trajectory_env import is_text_environment_id

        is_text_env = is_text_environment_id(exp.env_id)
        start_specs = _build_start_specs_for_run(benchmark_run, exp.env_id)
        use_consistent_start = bool(benchmark_run.get("consistent_start_state", True)) or len(start_specs) > 1
        force_overwrite = bool(benchmark_run.get("force_overwrite", False))

        recorded_specs: list[dict[str, Any]] = []
        for spec in start_specs:
            sid = normalize_start_id(spec.get("start_id", 0))
            ep_dir = get_benchmark_dir(
                category="episodes",
                env_name=exp.env_id,
                benchmark_id=exp.id,
                checkpoint_step=checkpoint_step,
                start_id=sid,
                data_root=DATA_ROOT_DIR,
                for_write=True,
            )
            st_dir = get_benchmark_dir(
                category="env_states",
                env_name=exp.env_id,
                benchmark_id=exp.id,
                checkpoint_step=checkpoint_step,
                start_id=sid,
                data_root=DATA_ROOT_DIR,
                for_write=True,
            )
            if not force_overwrite and ep_dir.is_dir() and any(ep_dir.glob("benchmark_*.npz")) and st_dir.is_dir() and any(st_dir.glob("env_states_*.npy")):
                print(
                    f"[INFO] Skipping {exp.env_id} exp={exp.id} ckpt={checkpoint_step} start_{sid}: "
                    "rollouts already exist."
                )
                continue

            if force_overwrite:
                for cat in ("episodes", "rewards", "uncertainty", "renders", "thumbnails", "env_states", "text_trajectories"):
                    cat_dir = get_benchmark_dir(
                        category=cat,
                        env_name=exp.env_id,
                        benchmark_id=exp.id,
                        checkpoint_step=checkpoint_step,
                        start_id=sid,
                        data_root=DATA_ROOT_DIR,
                        for_write=True,
                    )
                    if cat_dir.is_dir():
                        shutil.rmtree(cat_dir, ignore_errors=True)

            save_file_stem = os.path.join(
                process_env_name(exp.env_id),
                f"{process_env_name(exp.env_id)}_{exp.id}_{checkpoint_step}_start_{sid}",
            )
            persistent_state_path = (
                str(
                    resolve_initial_state_path(
                        env_name=exp.env_id,
                        benchmark_id=exp.id,
                        start_id=sid,
                        data_root=DATA_ROOT_DIR,
                        for_write=True,
                    )
                )
                if use_consistent_start
                else None
            )

            recorder = EpisodeRecorder(
                agent=agent,
                env=benchmark_env,
                n_eval_episodes=int(benchmark_run.get("n_episodes", 8)),
                max_steps=benchmark_run.get("max_steps", int(2e4)),
                save_path=os.path.join(DATA_ROOT_DIR, BENCHMARK_DIR, save_file_stem),
                overwrite=True,
                render=not is_text_env,
                deterministic=False,
                reset_to_initial_state=use_consistent_start,
                persistent_initial_state_path=persistent_state_path,
                initial_seed=spec.get("seed"),
                reset_options=spec.get("reset_options"),
            )
            recorder.record_episodes()

            enriched_spec = dict(spec)
            if isinstance(getattr(recorder, "initial_info", None), dict) and recorder.initial_info:
                init_info = recorder.initial_info
                if not enriched_spec.get("subtitle") and init_info.get("task_id"):
                    enriched_spec["subtitle"] = str(init_info["task_id"]).replace("_", " ").title()
                if init_info.get("domain") and not enriched_spec.get("domain"):
                    enriched_spec["domain"] = str(init_info["domain"])
            enriched_spec["episode_count"] = int(benchmark_run.get("n_episodes", 8))
            recorded_specs.append(enriched_spec)

        if start_specs:
            save_start_states_metadata(
                env_name=exp.env_id,
                benchmark_id=exp.id,
                start_states=recorded_specs if len(recorded_specs) == len(start_specs) else start_specs,
                rollouts_per_start=int(benchmark_run.get("n_episodes", 8)),
                data_root=DATA_ROOT_DIR,
            )

        should_train_reward_model = (
            benchmark_run.get("train_reward_model", False)
            and benchmark_run.get("benchmark_type") != "random"
            and int(benchmark_run.get("reward_model_trajectories", 0)) > 0
        )

        if should_train_reward_model:
            reward_exp_key = str(exp.exp_name)
            warm_start_path = latest_reward_models_by_exp.get(reward_exp_key)
            reward_sample_name = os.path.join(
                process_env_name(exp.env_id),
                f"{process_env_name(exp.env_id)}_{exp.id}_{checkpoint_step}_reward_samples_tmp",
            )
            reward_sample_path = os.path.join(DATA_ROOT_DIR, BENCHMARK_DIR, reward_sample_name)

            reward_recorder = EpisodeRecorder(
                agent=agent,
                env=benchmark_env,
                n_eval_episodes=int(benchmark_run.get("reward_model_trajectories", 100)),
                max_steps=benchmark_run.get("max_steps", int(2e4)),
                save_path=reward_sample_path,
                overwrite=True,
                render=False,
                deterministic=False,
                reset_to_initial_state=False,
            )

            trained_model_path = None
            reward_npz_path = f"{reward_sample_path}.npz"
            reward_npz = None
            try:
                print(
                    f"[INFO] Sampling {benchmark_run.get('reward_model_trajectories', 100)} trajectories "
                    f"for supervised reward training at checkpoint {checkpoint_step}."
                )
                reward_recorder.record_episodes()
                reward_npz = np.load(reward_npz_path, allow_pickle=True)
                reward_episode_data = split_data(reward_npz)
                samples = _extract_step_reward_samples(
                    reward_episode_data,
                    max_trajectories=int(benchmark_run.get("reward_model_trajectories", 100)),
                    observation_space=benchmark_env.observation_space,
                    action_space=benchmark_env.action_space,
                )

                trained_model_path = _build_and_train_supervised_reward_model(
                    samples=samples,
                    observation_space=benchmark_env.observation_space,
                    action_space=benchmark_env.action_space,
                    env_id=exp.env_id,
                    exp_name=benchmark_run.get("exp", ""),
                    checkpoint_step=str(checkpoint_step),
                    save_dir=str(benchmark_run.get("reward_model_save_dir", "multi-type-feedback/reward_models/checkpoints")),
                    warm_start_checkpoint=warm_start_path,
                    max_epochs=int(benchmark_run.get("reward_model_max_epochs", 100)),
                    patience=int(benchmark_run.get("reward_model_patience", 8)),
                    validation_split=float(benchmark_run.get("reward_model_val_split", 0.2)),
                    batch_size=int(benchmark_run.get("reward_model_batch_size", 64)),
                    learning_rate=float(benchmark_run.get("reward_model_learning_rate", 1e-5)),
                    ensemble_count=int(benchmark_run.get("reward_model_ensemble_count", 4)),
                    seed=int(benchmark_run.get("reward_model_seed", 42)),
                )
            except Exception as reward_model_error:
                print(
                    f"[WARN] Reward model training failed for checkpoint "
                    f"{checkpoint_step}: {reward_model_error}"
                )
            finally:
                if reward_npz is not None:
                    reward_npz.close()
                if os.path.isfile(reward_npz_path):
                    os.remove(reward_npz_path)

            if trained_model_path:
                latest_reward_models_by_exp[reward_exp_key] = trained_model_path

        if recorded_specs:
            completed_runs.append((benchmark_run, exp.id, recorded_specs))

        if isinstance(benchmark_env, VecEnv):
            benchmark_env.close()
        elif hasattr(benchmark_env, "close"):
            benchmark_env.close()

    return completed_runs


def split_data(data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Splits the data into episodes."""
    episode_ends = np.argwhere(data["dones"])
    episodes = {}
    for name, data_item in data.items():
        if data_item.shape:
            episodes[name] = np.split(data_item, episode_ends.flatten() + 1)
        else:
            episodes[name] = data_item
    return episodes


def _adaptive_video_fps(num_frames: int, default_fps: int = 24) -> int:
    """Keep 1-frame-per-step alignment while ensuring short text/tactical episodes play at readable speed."""
    if num_frames <= 10:
        return 1
    if num_frames <= 45:
        return 8
    return default_fps


_WORKING_VIDEO_CODEC: str | None = None


def encode_video(renders: np.ndarray, path: str, fps: int | None = None) -> None:
    """Encodes renders into a .mp4 video and saves it at path."""
    global _WORKING_VIDEO_CODEC
    if renders is None or len(renders) == 0:
        return
    if fps is None:
        fps = _adaptive_video_fps(len(renders))
    os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "-8")
    os.environ.setdefault("OPENCV_LOG_LEVEL", "OFF")
    try:
        cv2.setLogLevel(0)
    except Exception:
        pass
    size = (renders.shape[2], renders.shape[1])
    codecs = [_WORKING_VIDEO_CODEC] if _WORKING_VIDEO_CODEC else ["avc1", "mp4v"]
    out = None
    for codec in codecs:
        try:
            writer = cv2.VideoWriter(f"{path}.mp4", cv2.VideoWriter_fourcc(*codec), fps, size)
            if writer.isOpened():
                _WORKING_VIDEO_CODEC = codec
                out = writer
                break
            writer.release()
        except Exception:
            continue
    if out is None:
        out = cv2.VideoWriter(f"{path}.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for render in renders:
        render = cv2.cvtColor(np.ascontiguousarray(render), cv2.COLOR_RGB2BGR)
        out.write(render)
    out.release()


async def generate_data(benchmark_dicts: list[dict]):
    """Main async method to generate benchmark rollouts across checkpoints and starting positions."""
    if not benchmark_dicts:
        return
    print(f"Running processing for {len(benchmark_dicts)} benchmark checkpoint configurations.")
    completed_runs = await run_benchmark(benchmark_dicts)
    if completed_runs:
        print(f"Processing benchmark artifacts for {len(completed_runs)} checkpoint runs.")
        await _process_benchmark_data(completed_runs)


async def _process_benchmark_data(completed_runs: list[tuple[dict[str, Any], int, list[dict[str, Any]]]]):
    """Process saved `.npz` recordings into per-start-state episodes, videos, thumbnails, rewards, and text JSONs."""
    from rlhfblender.data_collection.llm_text_trajectory_env import (
        build_text_trajectory_payload,
        is_text_environment_id,
        save_text_trajectory_json,
    )

    for benchmark_run, exp_id, recorded_specs in completed_runs:
        env_id = benchmark_run.get("env") or benchmark_run.get("env_id") or ""
        env_clean = process_env_name(env_id)
        checkpoint_step = benchmark_run.get("checkpoint_step", -1)
        target_rollouts = int(benchmark_run.get("n_episodes", 8))
        is_text_env = is_text_environment_id(env_id)

        for spec in recorded_specs:
            sid = normalize_start_id(spec.get("start_id", 0))
            raw_npz_path = Path(DATA_ROOT_DIR) / BENCHMARK_DIR / env_clean / f"{env_clean}_{exp_id}_{checkpoint_step}_start_{sid}.npz"
            if not raw_npz_path.is_file():
                continue

            with np.load(raw_npz_path, allow_pickle=True) as data:
                episode_data = split_data(dict(data))

            dones_splits = episode_data.get("dones", [])
            valid_indices: list[int] = []
            for raw_idx, done_chunk in enumerate(dones_splits):
                flat_done = np.asarray(done_chunk).reshape(-1)
                obs_chunk = np.asarray(episode_data["obs"][raw_idx]) if raw_idx < len(episode_data.get("obs", [])) else np.array([])
                if flat_done.size == 0 or obs_chunk.size == 0:
                    continue
                if bool(flat_done[-1]):
                    valid_indices.append(raw_idx)
                if len(valid_indices) >= target_rollouts:
                    break

            ep_dir = get_benchmark_dir("episodes", env_id, exp_id, checkpoint_step, sid, data_root=DATA_ROOT_DIR, for_write=True)
            rew_dir = get_benchmark_dir("rewards", env_id, exp_id, checkpoint_step, sid, data_root=DATA_ROOT_DIR, for_write=True)
            unc_dir = get_benchmark_dir("uncertainty", env_id, exp_id, checkpoint_step, sid, data_root=DATA_ROOT_DIR, for_write=True)
            st_dir = get_benchmark_dir("env_states", env_id, exp_id, checkpoint_step, sid, data_root=DATA_ROOT_DIR, for_write=True)
            ep_dir.mkdir(parents=True, exist_ok=True)
            rew_dir.mkdir(parents=True, exist_ok=True)

            for out_idx, raw_idx in enumerate(valid_indices):
                save_episode = {}
                for name, values in episode_data.items():
                    if name in {"additional_metrics", "renders", "env_states"}:
                        continue
                    if isinstance(values, list) and raw_idx < len(values):
                        save_episode[name] = values[raw_idx]
                    else:
                        save_episode[name] = values
                np.savez(ep_dir / f"benchmark_{out_idx}.npz", **save_episode)
                np.save(
                    rew_dir / f"rewards_{out_idx}.npy",
                    np.asarray([rew for rew in episode_data["rewards"][raw_idx]]),
                )

                if "env_states" in episode_data and episode_data["env_states"] is not None:
                    st_dir.mkdir(parents=True, exist_ok=True)
                    np.save(st_dir / f"env_states_{out_idx}.npy", episode_data["env_states"][raw_idx])

                if "uncertainty" in episode_data:
                    unc_dir.mkdir(parents=True, exist_ok=True)
                    np.save(
                        unc_dir / f"uncertainty_{out_idx}.npy",
                        np.asarray([unc for unc in episode_data["uncertainty"][raw_idx]]),
                    )
                elif "infos" in episode_data:
                    infos_chunk = episode_data["infos"][raw_idx]
                    entropies = []
                    for info in infos_chunk:
                        info_obj = info.item() if hasattr(info, "item") and not isinstance(info, dict) else info
                        if isinstance(info_obj, dict) and "entropy" in info_obj:
                            entropies.append(info_obj["entropy"])
                    if len(entropies) == len(infos_chunk) and entropies:
                        unc_dir.mkdir(parents=True, exist_ok=True)
                        np.save(unc_dir / f"uncertainty_{out_idx}.npy", np.asarray(entropies))

            if is_text_env:
                text_dir = get_benchmark_dir(
                    "text_trajectories", env_id, exp_id, checkpoint_step, sid, data_root=DATA_ROOT_DIR, for_write=True
                )
                text_dir.mkdir(parents=True, exist_ok=True)
                for out_idx, raw_idx in enumerate(valid_indices):
                    payload = build_text_trajectory_payload(
                        env_name=env_clean,
                        episode_num=out_idx,
                        env_states=(
                            episode_data["env_states"][raw_idx]
                            if "env_states" in episode_data and episode_data["env_states"] is not None
                            else None
                        ),
                        actions=episode_data["actions"][raw_idx],
                        rewards=episode_data["rewards"][raw_idx],
                        infos=episode_data["infos"][raw_idx] if "infos" in episode_data else None,
                    )
                    if payload is not None:
                        save_text_trajectory_json(payload, text_dir / f"episode_{out_idx}.json")
            else:
                renders_dir = get_benchmark_dir(
                    "renders", env_id, exp_id, checkpoint_step, sid, data_root=DATA_ROOT_DIR, for_write=True
                )
                thumbs_dir = get_benchmark_dir(
                    "thumbnails", env_id, exp_id, checkpoint_step, sid, data_root=DATA_ROOT_DIR, for_write=True
                )
                renders_dir.mkdir(parents=True, exist_ok=True)
                thumbs_dir.mkdir(parents=True, exist_ok=True)
                custom_thumbnail_creator = get_custom_thumbnail_creator(env_id)

                for out_idx, raw_idx in enumerate(valid_indices):
                    renders = episode_data["renders"][raw_idx] if "renders" in episode_data else None
                    if renders is not None and hasattr(renders, "shape") and len(renders) > 0:
                        encode_video(renders, str(renders_dir / str(out_idx)))
                    if custom_thumbnail_creator is not None:
                        save_image = custom_thumbnail_creator(
                            env_id,
                            episode_data["infos"][raw_idx][0].get("seed", None),
                            episode_data["actions"][raw_idx],
                        )
                    elif renders is not None and len(renders.shape) == 4 and renders.shape[0] > 1:
                        save_image = renders[-2]
                    elif renders is not None and len(renders.shape) == 4 and renders.shape[0] == 1:
                        save_image = renders[0]
                    else:
                        save_image = np.zeros((128, 128, 3), dtype=np.uint8)
                    save_image = cv2.cvtColor(save_image, cv2.COLOR_RGB2BGR)
                    cv2.imwrite(str(thumbs_dir / f"{out_idx}.jpg"), save_image)

            raw_npz_path.unlink(missing_ok=True)
