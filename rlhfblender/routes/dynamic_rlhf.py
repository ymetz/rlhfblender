import asyncio
import gc
import importlib
import os
import random
import re
import time
import traceback
import uuid
from types import SimpleNamespace
from typing import Any

import gymnasium as gym
from databases import Database
from fastapi import APIRouter, BackgroundTasks, Request
from fastapi.responses import JSONResponse
from multi_type_feedback.dynamic_rlhf_human import DynamicRLHF
from pydantic import BaseModel
from train_baselines.exp_manager import ExperimentManager

from rlhfblender.data_collection.environment_handler import _register_builtin_custom_envs
from rlhfblender.data_handling import database_handler as db_handler
from rlhfblender.data_models.global_models import Environment, Experiment
from rlhfblender.live_learning import pipeline
from rlhfblender.live_learning.projection_job import resolve_joint_projection_path
from rlhfblender.utils.data_generation import register_experiment

database = Database(os.environ.get("RLHFBLENDER_DB_HOST", "sqlite:///rlhfblender.db"))

router = APIRouter(prefix="/dynamic_rlhf")

# Import shared store for active human-in-the-loop training sessions
from rlhfblender.routes.data import active_rlhf_sessions  # noqa: E402

# Simulation store for web demo
simulation_store = {}

# Project that per-session live-learning experiments are attached to (keeps the main project clean)
LIVE_PROJECT = os.environ.get("RLHFBLENDER_LIVE_PROJECT", "RLHF-Blender-Live")

# Default RL training budget per live phase and vectorized env type for RL training.
# Benchmark (MetaWorld, 10-core M-series): SubprocVecEnv is 1.3-2x faster than DummyVecEnv for
# 16-64 envs incl. the learned-reward wrapper (env stepping ~10K vs ~4.5K steps/s).
# On lightweight environments (LunarLander, Highway, LLM, Dash) or inside memory-constrained
# containers (<= 6 GiB RAM), DummyVecEnv steps at 15K-50K steps/s in-process with zero extra RAM.
DEFAULT_RL_STEPS = 100_000
DEFAULT_VEC_ENV_TYPE = "dummy"
DEFAULT_LIVE_NUM_START_STATES = 4
DEFAULT_TRAJECTORIES_PER_PHASE = 16
DEFAULT_PHASE1_COMPARISONS = 20
DEFAULT_SUBSEQUENT_COMPARISONS = 15

# Default PPO overrides for live training (merged below any per-setup ``rl_hyperparams``).
# 32 subproc envs saturate env stepping on a 10-core machine; with batch 1024 / 10 epochs a 100K-step
# phase takes ~14s (vs. ~80s with the offline config: 16 envs, batch 64, 20 epochs) at ~1K gradient
# steps per 100K env steps, and achieves the best ground-truth reward & success gain per wall-clock
# second (batch 512 is ~18s at ~2K grad steps; batch 256 is ~20s at ~4K grad steps).
# Disable with RLHFBLENDER_LIVE_PPO_DEFAULTS=0.
DEFAULT_LIVE_PPO_HYPERPARAMS = {
    "n_envs": 32,
    "n_steps": 256,
    "batch_size": 1024,
    "n_epochs": 10,
    "clip_range": 0.2,
    "target_kl": 0.02,
}

# Memory-friendly MetaWorld PPO config for container deployments (<= 6 GiB RAM / 3-4 vCPUs).
DEFAULT_CONTAINER_METAWORLD_PPO_HYPERPARAMS = {
    "n_envs": 16,
    "n_steps": 256,
    "batch_size": 1024,
    "n_epochs": 10,
    "clip_range": 0.2,
    "target_kl": 0.02,
}

# Lightweight continuous control: 8 in-process DummyVecEnv instances step at ~40K steps/s with < 50 MB RAM.
DEFAULT_LIGHTWEIGHT_PPO_HYPERPARAMS = {
    "n_envs": 8,
    "n_steps": 256,
    "batch_size": 512,
    "n_epochs": 10,
    "clip_range": 0.2,
    "target_kl": 0.02,
}

# Tuned LunarLander PPO defaults: smaller minibatches (128) and no target_kl early-stopping so
# 40,960-step live rounds get enough gradient updates to learn touchdown control while staying fast (~4s).
DEFAULT_LUNARLANDER_PPO_HYPERPARAMS = {
    "n_envs": 8,
    "n_steps": 512,
    "batch_size": 128,
    "n_epochs": 6,
    "clip_range": 0.2,
}

DEFAULT_HIGHWAY_PPO_HYPERPARAMS = {
    "n_envs": 8,
    "n_steps": 128,
    "batch_size": 256,
    "n_epochs": 10,
    "clip_range": 0.2,
    "target_kl": 0.02,
}

DEFAULT_LLM_ENV_PPO_HYPERPARAMS = {
    "n_envs": 8,
    "n_steps": 64,
    "batch_size": 128,
    "n_epochs": 10,
    "clip_range": 0.2,
    "target_kl": 0.02,
}

# Browser/Playwright-backed environments launch a Chromium instance per env; keep live PPO lightweight.
DEFAULT_BROWSER_ENV_PPO_HYPERPARAMS = {
    "n_envs": 1,
    "n_steps": 256,
    "batch_size": 64,
    "n_epochs": 10,
    "clip_range": 0.2,
    "target_kl": 0.02,
}


def _is_browser_backed_env(env_id: str | None) -> bool:
    return "dash-driving" in str(env_id or "").lower()


def _is_metaworld_env(env_id: str | None) -> bool:
    return "metaworld" in str(env_id or "").lower()


def default_vec_env_type(env_id: str | None = None) -> str:
    """Choose 'dummy' (in-process) vs 'subproc' (BatchedSubprocVecEnv) for RL training."""
    env_override = os.environ.get("RLHFBLENDER_LIVE_VEC_ENV")
    if env_override and env_override.strip().lower() in {"dummy", "subproc"}:
        return env_override.strip().lower()
    if _is_browser_backed_env(env_id):
        return "dummy"
    # Only MetaWorld benefits from subprocess vectorization, and only when the host is not
    # memory-constrained (in <= 6 GiB containers, DummyVecEnv avoids extra ~350 MB worker processes).
    if _is_metaworld_env(env_id) and not pipeline.is_memory_constrained():
        return "subproc"
    return "dummy"


def default_segment_length(env_id: str | None = None) -> int:
    """Environment-appropriate default candidate rollout horizon (in steps)."""
    lower = str(env_id or "").lower()
    if "lunarlander" in lower:
        # LunarLander controlled braking descent + Box2D sleep settle takes ~220-340 steps.
        return 350
    return 200


def default_rl_steps_per_iteration(env_id: str | None = None) -> int:
    """Environment-appropriate default RL training step budget per live iteration."""
    env_override = _parse_int(os.environ.get("RLHFBLENDER_LIVE_RL_STEPS"), None)
    if env_override is not None and env_override > 0:
        return env_override
    lower = str(env_id or "").lower()
    if _is_browser_backed_env(lower):
        return 2_048
    if "llm-chunk" in lower:
        return 4_096
    if "highway" in lower or "intersection" in lower or "roundabout" in lower or "merge" in lower:
        return 16_384
    if "lunarlander" in lower:
        return 40_960
    if _is_metaworld_env(lower):
        return 49_152 if pipeline.is_memory_constrained() else DEFAULT_RL_STEPS
    return 20_480 if pipeline.is_memory_constrained() else DEFAULT_RL_STEPS


def effective_rl_hyperparams(
    algorithm: str,
    overrides: dict[str, Any] | None,
    env_id: str | None = None,
) -> dict[str, Any] | None:
    defaults: dict[str, Any] = {}
    if str(algorithm).lower() == "ppo" and os.environ.get("RLHFBLENDER_LIVE_PPO_DEFAULTS", "1") != "0":
        lower = str(env_id or "").lower()
        if _is_browser_backed_env(lower):
            defaults = dict(DEFAULT_BROWSER_ENV_PPO_HYPERPARAMS)
        elif "llm-chunk" in lower:
            defaults = dict(DEFAULT_LLM_ENV_PPO_HYPERPARAMS)
        elif "highway" in lower or "intersection" in lower or "roundabout" in lower or "merge" in lower:
            defaults = dict(DEFAULT_HIGHWAY_PPO_HYPERPARAMS)
        elif "lunarlander" in lower:
            defaults = dict(DEFAULT_LUNARLANDER_PPO_HYPERPARAMS)
        elif _is_metaworld_env(lower):
            defaults = dict(
                DEFAULT_CONTAINER_METAWORLD_PPO_HYPERPARAMS
                if pipeline.is_memory_constrained()
                else DEFAULT_LIVE_PPO_HYPERPARAMS
            )
        else:
            defaults = dict(DEFAULT_LIGHTWEIGHT_PPO_HYPERPARAMS)
    merged = {**defaults, **(overrides or {})}
    return merged or None


async def _ensure_gym_env_registered(env_id: str) -> None:
    """Ensure built-in and DB-registered custom environments are registered in Gymnasium."""
    _register_builtin_custom_envs()
    if env_id in gym.envs.registry or "metaworld" in env_id.lower():
        return
    try:
        db_env = await db_handler.get_single_entry(
            database, Environment, key=env_id, key_column="registration_id"
        )
    except Exception:
        db_env = None
    if db_env is None:
        return
    for pkg in getattr(db_env, "additional_gym_packages", None) or []:
        if pkg:
            try:
                importlib.import_module(pkg)
            except ImportError:
                pass
    entry_point = getattr(db_env, "gym_entry_point", None)
    if entry_point and env_id not in gym.envs.registry:
        gym.register(id=env_id, entry_point=entry_point)

# Session states in which a training iteration is still running
RUNNING_STATES = {
    "queued",
    "initializing",
    "starting",
    "training",
    "collecting_initial_data",
    "loading_feedback",
    "training_reward_models",
    "training_rl_agent",
    "saving_checkpoint",
    "saving_models",
    "collecting_trajectories",
    "computing_uncertainty",
    "processing_trajectories",
    "generating_projections",
}

PROGRESS_MAPPING = {
    "idle": 0.0,
    "queued": 0.03,
    "initializing": 0.04,
    "starting": 0.05,
    "training": 0.1,
    "collecting_initial_data": 0.2,
    "loading_feedback": 0.1,
    "training_reward_models": 0.2,
    "training_rl_agent": 0.3,
    "saving_checkpoint": 0.66,
    "saving_models": 0.66,
    "collecting_trajectories": 0.67,
    "computing_uncertainty": 0.9,
    "processing_trajectories": 0.9,
    "generating_projections": 0.93,
    "completed": 1.0,
    "error": 0.0,
}

STATUS_MESSAGES = {
    "idle": "No training in progress",
    "queued": "Waiting in training queue...",
    "initializing": "Initializing the learning agent...",
    "starting": "Initializing training iteration...",
    "training": "Training in progress...",
    "collecting_initial_data": "Collecting initial trajectories...",
    "loading_feedback": "Loading and processing human feedback...",
    "training_reward_models": "Training reward models with feedback...",
    "training_rl_agent": "Training RL agent with updated reward models...",
    "saving_checkpoint": "Saving training checkpoint...",
    "saving_models": "Saving trained models...",
    "collecting_trajectories": "Collecting new trajectories with the updated agent...",
    "computing_uncertainty": "Computing reward model uncertainty...",
    "processing_trajectories": "Processing trajectories for visualization...",
    "generating_projections": "Generating projections and uncertainty maps...",
    "completed": "Training iteration completed successfully",
}


def is_simulation_mode(mode: str | None = None) -> bool:
    """
    Decide whether a training request is simulated (pre-recorded data) or live.

    The client can request a mode per call (``mode=live`` / ``mode=simulated``), e.g. derived from the
    study setup's backend config. Without an explicit mode, the ``SIMULATE_TRAINING`` env var decides
    (default: simulated).
    """
    if mode:
        return mode.strip().lower() not in {"live", "train", "training", "real"}
    return os.environ.get("SIMULATE_TRAINING", "true").lower() == "true"


def _sanitize_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "-", str(value))[:120]


def _parse_bool(value: Any, default: bool) -> bool:
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _parse_int(value: Any, default: int | None) -> int | None:
    if value is None or value == "":
        return default
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def parse_live_options(query_params: Any, body: dict[str, Any] | None) -> dict[str, Any]:
    """
    Collect live-learning options from the request (query params override the JSON body).

    Supported options (all optional):
        compute_projections   - compute 2D projection + reward/uncertainty grid (visual interactive UI)
        n_trajectories        - number of trajectories to collect per phase (default 15)
        segment_length        - max steps per trajectory (default 200)
        rl_steps_per_iteration- RL steps per phase (default 100K, env RLHFBLENDER_LIVE_RL_STEPS)
        num_iterations        - planned number of retraining phases (default 5)
        n_workers             - number of parallel rollout workers (default: auto)
        init_from_checkpoint  - initialise the policy from the base experiment's checkpoint (default true)
        vec_env_type          - "dummy" or "subproc" envs for RL training (env RLHFBLENDER_LIVE_VEC_ENV)
        rl_hyperparams        - dict overriding the algorithm hyperparams (e.g. n_envs, n_steps, batch_size)
    """
    body = body or {}
    config = body.get("feedbackModelConfig") if isinstance(body.get("feedbackModelConfig"), dict) else body

    def pick(key: str) -> Any:
        if key in query_params:
            return query_params.get(key)
        return config.get(key)

    rl_hyperparams = config.get("rl_hyperparams")
    raw_vec_env_type = pick("vec_env_type") or os.environ.get("RLHFBLENDER_LIVE_VEC_ENV")
    vec_env_type = str(raw_vec_env_type).strip().lower() if raw_vec_env_type else None

    raw_seg_len = _parse_int(pick("segment_length"), None)
    n_trajectories = max(1, _parse_int(pick("n_trajectories"), DEFAULT_TRAJECTORIES_PER_PHASE))
    default_starts = min(DEFAULT_LIVE_NUM_START_STATES, n_trajectories)
    num_start_states = max(1, min(n_trajectories, _parse_int(pick("num_start_states"), default_starts)))
    return {
        "compute_projections": _parse_bool(pick("compute_projections"), True),
        "n_trajectories": n_trajectories,
        "num_start_states": num_start_states,
        "segment_length": max(1, raw_seg_len) if raw_seg_len is not None else None,
        "rl_steps_per_iteration": _parse_int(
            pick("rl_steps_per_iteration"), _parse_int(os.environ.get("RLHFBLENDER_LIVE_RL_STEPS"), None)
        ),
        "num_iterations": max(1, _parse_int(pick("num_iterations"), 5)),
        "n_workers": _parse_int(pick("n_workers"), None),
        "init_from_checkpoint": _parse_bool(pick("init_from_checkpoint"), True),
        "vec_env_type": vec_env_type if vec_env_type in {"dummy", "subproc"} else None,
        "rl_hyperparams": dict(rl_hyperparams) if isinstance(rl_hyperparams, dict) else None,
        "phase1_comparisons": max(1, _parse_int(pick("phase1_comparisons"), DEFAULT_PHASE1_COMPARISONS)),
        "subsequent_comparisons": max(1, _parse_int(pick("subsequent_comparisons"), DEFAULT_SUBSEQUENT_COMPARISONS)),
    }


def update_session_saved_paths(session: dict[str, Any], checkpoint_base_path: str) -> None:
    """Load saved model paths from the checkpoint state file and cache them on the session."""
    import pickle

    state_path = f"{checkpoint_base_path}_state.pkl"
    session["last_saved_models"] = {}
    session["last_saved_agent"] = ""

    if not os.path.exists(state_path):
        print(f"Checkpoint state file not found at {state_path}")
        return

    try:
        with open(state_path, "rb") as f:
            state_data = pickle.load(f)
    except Exception as exc:
        print(f"Failed to load checkpoint state from {state_path}: {exc}")
        return

    saved_models = state_data.get("saved_model_paths") or {}
    saved_agent = state_data.get("saved_agent_path") or ""

    session["last_saved_models"] = saved_models
    session["last_saved_agent"] = saved_agent
    session["last_saved_state"] = state_path

    print(
        f"Updated session saved paths: models={list(saved_models.keys())}, " f"agent={'present' if saved_agent else 'missing'}"
    )


def _select_reward_model(saved_models: dict[str, str]) -> tuple[str | None, str]:
    """Pick the reward model checkpoint used for the projection grid predictions."""
    if "unified" in saved_models and saved_models["unified"]:
        path = saved_models["unified"]
        basename = os.path.basename(path).lower()
        if "multi-head" in basename or "multi_head" in basename:
            return path, "multi-head"
        return path, "unified"
    if saved_models:
        return list(saved_models.values())[0], "separate"
    return None, "separate"


def resolve_pretrained_policy(experiment: Experiment, checkpoint: Any) -> str | None:
    """Find the policy checkpoint the pre-recorded data of ``experiment``/``checkpoint`` came from."""
    if checkpoint is None or not experiment.path:
        return None
    try:
        checkpoint_int = int(float(checkpoint))
    except (TypeError, ValueError):
        return None
    candidate = os.path.join(experiment.path, f"rl_model_{checkpoint_int}_steps.zip")
    if os.path.isfile(candidate):
        return candidate
    checkpoints = [_parse_int(c, None) for c in (experiment.checkpoint_list or [])]
    checkpoints = [c for c in checkpoints if c is not None]
    if checkpoints and checkpoint_int == max(checkpoints):
        final_model = os.path.join(experiment.path, f"{experiment.env_id}.zip")
        if os.path.isfile(final_model):
            return final_model
    return None


async def ensure_live_experiment(base_exp: Experiment, training_session_id: str) -> Experiment:
    """
    Get (or create) the per-session experiment that live-learning data is written to.

    Writing new checkpoints into the shared, pre-recorded experiment would pollute its checkpoint
    list and data directories for every other participant (and collide between parallel sessions).
    """
    if str(base_exp.path or "").startswith("dynamic_rlhf_models/"):
        return base_exp  # already a session-specific experiment (e.g. created via the DynamicRLHF modal)

    live_name = f"{base_exp.exp_name}-live-{_sanitize_name(training_session_id)}"
    await register_experiment(
        exp_name=live_name,
        env_id=base_exp.env_id,
        env_kwargs=(base_exp.environment_config or {}).get("env_kwargs", {}),
        path=f"dynamic_rlhf_models/{_sanitize_name(training_session_id)}",
        algorithm=base_exp.algorithm,
        framework=base_exp.framework,
        project=LIVE_PROJECT,
        exp_kwargs={"demo_gen_environment_config": base_exp.demo_gen_environment_config or {}},
        environment_config=base_exp.environment_config,
    )
    return await db_handler.get_single_entry(database, Experiment, key=live_name, key_column="exp_name")


async def initialize_dynamic_rlhf_session(
    session_id: str,
    experiment_id: str,
    num_iterations: int = 5,
    resume_from_checkpoint: int = None,
    pretrained_policy_path: str | None = None,
    rl_steps_per_iteration: int | None = None,
    n_feedback_per_iteration: int = DEFAULT_SUBSEQUENT_COMPARISONS,
    rl_hyperparams: dict[str, Any] | None = None,
    vec_env_type: str | None = None,
) -> dict[str, Any]:
    """
    Initialize a DynamicRLHF session for the given experiment.
    Returns the session data or raises an exception if initialization fails.

    The (slow) construction of environments/models runs in a worker thread so that the server stays
    responsive.
    """
    exp: Experiment = await db_handler.get_single_entry(database, Experiment, key=experiment_id)
    if exp is None:
        raise ValueError("No experiment found")

    await _ensure_gym_env_registered(exp.env_id)

    session_folder = f"dynamic_rlhf_models/{_sanitize_name(session_id)}"
    env_cfg = dict(exp.environment_config or {})
    env_kwargs = dict(env_cfg.get("env_kwargs") or {})
    obs_norm_cfg = env_cfg.get("observation_normalization")
    if isinstance(obs_norm_cfg, dict) and obs_norm_cfg.get("enabled", True):
        env_kwargs["observation_normalization"] = obs_norm_cfg

    def _build() -> DynamicRLHF:
        _register_builtin_custom_envs()
        merged_hp = dict(effective_rl_hyperparams(exp.algorithm, rl_hyperparams, env_id=exp.env_id) or {})
        if isinstance(obs_norm_cfg, dict) and obs_norm_cfg.get("enabled", True):
            merged_hp["env_wrapper"] = [
                {"rlhfblender.utils.obs_normalization.StructuredObsNormWrapper": {"config": obs_norm_cfg}}
            ]
        resolved_vec_type = (
            vec_env_type
            if vec_env_type in {"dummy", "subproc"}
            else default_vec_env_type(exp.env_id)
        )
        if _is_browser_backed_env(exp.env_id) and vec_env_type is None and not os.environ.get("RLHFBLENDER_LIVE_VEC_ENV"):
            resolved_vec_type = "dummy"
        # Create ExperimentManager for proper hyperparameter loading.
        # Set eval_freq=-1 so ExperimentManager does not construct an unused evaluation VecEnv.
        exp_manager = ExperimentManager(
            args=SimpleNamespace(),
            algo=exp.algorithm.lower(),
            env_id=exp.env_id,
            log_folder=session_folder,
            trained_agent=pretrained_policy_path or "",
            eval_freq=-1,
            vec_env_type=resolved_vec_type,
            # Optional overrides of the algorithm hyperparams (e.g. n_envs / n_steps / batch_size)
            hyperparams=merged_hp or None,
        )

        rl_steps = (
            rl_steps_per_iteration
            if rl_steps_per_iteration is not None and rl_steps_per_iteration > 0
            else default_rl_steps_per_iteration(exp.env_id)
        )

        return DynamicRLHF(
            oracle=None,  # No oracle for human feedback
            env_name=exp.env_id,
            env_kwargs=env_kwargs,
            algorithm=exp.algorithm,
            feedback_types=["evaluative", "comparative", "demonstrative", "corrective", "descriptive"],
            nr_of_iterations=num_iterations,
            n_feedback_per_iteration=n_feedback_per_iteration,
            feedback_buffer_size=1000,
            rl_steps_per_iteration=rl_steps,
            reward_training_epochs=20,
            device="cpu",
            num_ensemble_models=4,
            initial_feedback_count=DEFAULT_PHASE1_COMPARISONS,
            seed=42,
            exp_manager=exp_manager,
        )

    has_initial_data = False
    drlhf = None
    if resume_from_checkpoint is not None and resume_from_checkpoint >= 0:
        print(f"Attempting to resume from checkpoint {resume_from_checkpoint}")
        drlhf = await load_full_checkpoint(
            session_id,
            exp,
            resume_from_checkpoint,
            rl_hyperparams=rl_hyperparams,
            vec_env_type=vec_env_type,
        )
        if drlhf is not None:
            has_initial_data = True
            print(f"Successfully loaded complete DynamicRLHF state from checkpoint {resume_from_checkpoint}")
        else:
            print(f"Warning: Could not load checkpoint {resume_from_checkpoint}, starting fresh")

    if drlhf is None:
        if pretrained_policy_path:
            print(f"Initializing live learning policy from {pretrained_policy_path}")
        else:
            print("Starting with fresh untrained models")
        drlhf = await asyncio.to_thread(_build)

    now = time.time()
    session_data = {
        "drlhf": drlhf,
        "experiment_id": exp.id,
        "env_name": exp.env_id,
        "algorithm": exp.algorithm,
        "status": "initialized",
        "created_at": now,
        "last_active_at": now,
        "phase": resume_from_checkpoint if resume_from_checkpoint is not None else 0,
        "training_step": resume_from_checkpoint if resume_from_checkpoint is not None else 0,
        "save_path": session_folder,
        "session_id": session_id,
        "has_initial_data": has_initial_data,
        "resume_from_checkpoint": resume_from_checkpoint,
        "pretrained_policy_path": pretrained_policy_path,
    }

    if has_initial_data and resume_from_checkpoint is not None:
        checkpoint_path = f"dynamic_rlhf_models/{session_id}_checkpoint_{resume_from_checkpoint}"
        update_session_saved_paths(session_data, checkpoint_path)

    return session_data


async def load_full_checkpoint(
    session_id: str,
    experiment: Experiment,
    checkpoint: int,
    rl_hyperparams: dict[str, Any] | None = None,
    vec_env_type: str | None = None,
):
    """
    Load a complete DynamicRLHF checkpoint using the existing save/load functionality.
    """
    try:
        checkpoint_path = f"dynamic_rlhf_models/{session_id}_checkpoint_{checkpoint}"
        state_file = f"{checkpoint_path}_state.pkl"

        if not os.path.exists(checkpoint_path) and not os.path.exists(state_file):
            print(f"Checkpoint not found: {checkpoint_path}")
            return None

        print(f"Loading DynamicRLHF checkpoint from: {checkpoint_path}")

        def _load():
            _register_builtin_custom_envs()
            merged_hp = dict(effective_rl_hyperparams(experiment.algorithm, rl_hyperparams, env_id=experiment.env_id) or {})
            env_cfg = dict(experiment.environment_config or {})
            obs_norm_cfg = env_cfg.get("observation_normalization")
            if isinstance(obs_norm_cfg, dict) and obs_norm_cfg.get("enabled", True):
                merged_hp["env_wrapper"] = [
                    {"rlhfblender.utils.obs_normalization.StructuredObsNormWrapper": {"config": obs_norm_cfg}}
                ]
            resolved_vec_type = (
                vec_env_type
                if vec_env_type in {"dummy", "subproc"}
                else default_vec_env_type(experiment.env_id)
            )
            exp_manager = ExperimentManager(
                args=SimpleNamespace(),
                algo=experiment.algorithm.lower(),
                env_id=experiment.env_id,
                log_folder=f"dynamic_rlhf_models/{_sanitize_name(session_id)}",
                eval_freq=-1,
                vec_env_type=resolved_vec_type,
                hyperparams=merged_hp or None,
            )
            return DynamicRLHF.load(load_path=checkpoint_path, oracle=None, exp_manager=exp_manager)

        drlhf = await asyncio.to_thread(_load)
        print(f"Successfully loaded DynamicRLHF checkpoint {checkpoint}")
        return drlhf

    except Exception as e:
        print(f"Error loading DynamicRLHF checkpoint: {e}")
        traceback.print_exc()
        return None


@router.get("/config", response_model=dict[str, Any])
async def get_dynamic_rlhf_config():
    """Server-side defaults and live queue metrics for the live learning loop."""
    seen_ids: set[int] = set()
    warm_sessions = 0
    for s in active_rlhf_sessions.values():
        if id(s) not in seen_ids:
            seen_ids.add(id(s))
            if s.get("drlhf") is not None:
                warm_sessions += 1
    return {
        "simulate_training": is_simulation_mode(),
        "default_rollout_workers": pipeline.default_num_rollout_workers(DEFAULT_TRAJECTORIES_PER_PHASE),
        "default_trajectories_per_phase": DEFAULT_TRAJECTORIES_PER_PHASE,
        "default_phase1_comparisons": DEFAULT_PHASE1_COMPARISONS,
        "default_subsequent_comparisons": DEFAULT_SUBSEQUENT_COMPARISONS,
        "max_concurrent_trainings": max_concurrent_trainings(),
        "max_in_memory_sessions": max_in_memory_sessions(),
        "active_trainings": len(_training_active_sessions),
        "queued_trainings": len(_training_waiting_sessions),
        "in_memory_sessions": warm_sessions,
    }


@router.post("/start_dynamic_rlhf_training", response_model=dict[str, Any])
async def start_dynamic_rlhf_training(request: Request):
    """
    Start a new DynamicRLHF training session with experiment creation.
    Only available when SIMULATE_TRAINING=false for actual training.
    """
    # Check if we're in actual training mode (not simulation)
    if is_simulation_mode():
        return JSONResponse(
            status_code=403, content={"status": "error", "message": "DynamicRLHF training not available in simulation mode"}
        )

    try:
        request_data = await request.json()
        num_iterations = request_data.get("num_iterations", 5)
        experiment_name = request_data.get("experiment_name")
        environment_id = request_data.get("environment_id")
        clone_from_experiment = request_data.get("clone_from_experiment")
        resume_from_checkpoint = request_data.get("resume_from_checkpoint", None)

        if not experiment_name:
            return JSONResponse(status_code=400, content={"status": "error", "message": "Missing experiment_name"})

        if not clone_from_experiment and not environment_id:
            return JSONResponse(
                status_code=400,
                content={"status": "error", "message": "Either clone_from_experiment or environment_id must be provided"},
            )

        # Generate unique session ID
        session_id = str(uuid.uuid4())
        clone_exp: Experiment | None = None

        # Clone experiment if requested
        if clone_from_experiment:
            # Get the experiment to clone
            clone_exp = await db_handler.get_single_entry(
                database, Experiment, key=clone_from_experiment, key_column="exp_name"
            )
            if clone_exp:
                # Use environment from cloned experiment
                actual_env_id = clone_exp.env_id
                actual_env_kwargs = (clone_exp.environment_config or {}).get("env_kwargs", {})

                demo_gen_environment_config = clone_exp.demo_gen_environment_config or {}

                # Register new experiment with cloned settings
                await register_experiment(
                    exp_name=experiment_name,
                    env_id=actual_env_id,
                    env_kwargs=actual_env_kwargs,
                    path=f"dynamic_rlhf_models/{session_id}",  # Use session-specific path
                    algorithm=clone_exp.algorithm,
                    framework=clone_exp.framework,
                    project="RLHF-Blender",
                    exp_kwargs={"demo_gen_environment_config": demo_gen_environment_config},
                    environment_config=clone_exp.environment_config,
                )
            else:
                return JSONResponse(
                    status_code=404,
                    content={"status": "error", "message": f"Experiment to clone '{clone_from_experiment}' not found"},
                )
        else:
            # Use provided environment_id for new experiment
            actual_env_id = environment_id
            actual_env_kwargs = {}

            # Register new experiment with default settings
            await register_experiment(
                exp_name=experiment_name,
                env_id=actual_env_id,
                env_kwargs=actual_env_kwargs,
                path=f"dynamic_rlhf_models/{session_id}",
                algorithm="ppo",  # Default algorithm
                framework="StableBaselines3",
                project="RLHF-Blender",
            )

        # Get the created experiment
        exp = await db_handler.get_single_entry(database, Experiment, key=experiment_name, key_column="exp_name")

        if not exp:
            return JSONResponse(status_code=500, content={"status": "error", "message": "Failed to create experiment"})

        # Add checkpoint 0 to the experiment's checkpoint list and ensure session path is current
        existing_checkpoints = list(exp.checkpoint_list or [])
        if 0 not in existing_checkpoints:
            existing_checkpoints.append(0)
            existing_checkpoints.sort()
        await db_handler.update_entry(
            database,
            Experiment,
            key=exp.id,
            data={
                "checkpoint_list": existing_checkpoints,
                "path": f"dynamic_rlhf_models/{session_id}",
            },
        )
        exp = await db_handler.get_single_entry(database, Experiment, key=exp.id)

        options = parse_live_options({}, {"num_iterations": num_iterations})
        if resume_from_checkpoint is not None and int(resume_from_checkpoint) > 0:
            # Resuming an existing checkpoint loads synchronously
            session_data = await initialize_dynamic_rlhf_session(
                session_id, str(exp.id), num_iterations, resume_from_checkpoint
            )
            session_data["experiment_name"] = experiment_name
            session_data["options"] = options
        else:
            # Lazy initialization: defer heavy model/env construction to Phase 0's background task
            # so this HTTP request returns immediately (< 50 ms) and never triggers a 504 Gateway Timeout.
            pretrained_policy_path = None
            if clone_exp is not None and options["init_from_checkpoint"]:
                clone_checkpoints = [_parse_int(c, None) for c in (clone_exp.checkpoint_list or [])]
                clone_checkpoints = [c for c in clone_checkpoints if c is not None]
                if clone_checkpoints:
                    pretrained_policy_path = resolve_pretrained_policy(clone_exp, max(clone_checkpoints))
            env_kwargs_full = {
                **((exp.environment_config or {}).get("env_kwargs") or {}),
                **(
                    {"observation_normalization": exp.environment_config["observation_normalization"]}
                    if isinstance((exp.environment_config or {}).get("observation_normalization"), dict)
                    else {}
                ),
            }
            session_data = {
                "drlhf": None,
                "session_id": session_id,
                "experiment_id": exp.id,
                "experiment_name": experiment_name,
                "base_experiment_id": clone_exp.id if clone_exp is not None else exp.id,
                "env_name": exp.env_id,
                "env_kwargs": env_kwargs_full,
                "algorithm": exp.algorithm,
                "save_path": f"dynamic_rlhf_models/{_sanitize_name(session_id)}",
                "training_step": 0,
                "phase": 0,
                "status": "idle",
                "options": options,
                "pending_init": {
                    "experiment_id": exp.id,
                    "env_id": exp.env_id,
                    "env_kwargs": env_kwargs_full,
                    "num_iterations": options["num_iterations"],
                    "pretrained_policy_path": pretrained_policy_path,
                    "rl_steps_per_iteration": options["rl_steps_per_iteration"],
                    "n_trajectories": options["n_trajectories"],
                    "subsequent_comparisons": options["subsequent_comparisons"],
                    "rl_hyperparams": options["rl_hyperparams"],
                    "vec_env_type": options["vec_env_type"],
                },
            }

        # Store the active session
        active_rlhf_sessions[session_id] = session_data

        print(f"DynamicRLHF training session started: {session_id} for experiment '{experiment_name}'")

        return JSONResponse(
            content={
                "status": "success",
                "message": f"DynamicRLHF training started for experiment '{experiment_name}'",
                "session_id": session_id,
                "experiment_id": exp.id,
                "experiment_name": experiment_name,
                "env_name": exp.env_id,
                "algorithm": session_data["algorithm"],
                "model_path": exp.path,
            }
        )

    except Exception as e:
        error_msg = f"Error starting DynamicRLHF training: {e!s}\n{traceback.format_exc()}"
        print(error_msg)

        return JSONResponse(
            status_code=500, content={"status": "error", "message": f"Failed to start DynamicRLHF training: {e!s}"}
        )


class FeedbackItem(BaseModel):
    """Model for feedback items."""

    feedback_type: str
    trajectory_id: int
    value: float
    metadata: dict[str, Any] = {}


# --------------------------------------------------------------------------------------------
# Concurrency queue & bounded in-memory session management (OOM protection)
# --------------------------------------------------------------------------------------------
_training_active_sessions: list[str] = []
_training_waiting_sessions: list[tuple[str, asyncio.Event]] = []
_background_training_tasks: set[asyncio.Task] = set()

MAX_TRACKED_RLHF_SESSIONS = 256
SESSION_IDLE_TTL_SECONDS = float(os.environ.get("RLHFBLENDER_SESSION_IDLE_TTL_SECONDS", "1800"))


def max_concurrent_trainings() -> int:
    """Maximum number of live-learning training iterations executing simultaneously per pod."""
    raw = os.environ.get("RLHFBLENDER_MAX_CONCURRENT_TRAININGS")
    if raw:
        try:
            return max(1, int(raw))
        except ValueError:
            pass
    # Default to 1: each training job already parallelizes across rollout worker processes and
    # PyTorch threads, so FIFO queueing gives lower average latency and strictly flat peak RAM.
    return 1


def max_in_memory_sessions() -> int:
    """Maximum number of idle DynamicRLHF instances kept warm in RAM before hibernating to disk."""
    raw = os.environ.get("RLHFBLENDER_MAX_MEMORY_SESSIONS")
    if raw:
        try:
            return max(1, int(raw))
        except ValueError:
            pass
    return 4 if pipeline.is_memory_constrained() else 8


def _queue_position_for(session_id: str | None) -> int | None:
    if not session_id:
        return None
    for idx, (waiting_sid, _) in enumerate(_training_waiting_sessions, start=1):
        if waiting_sid == session_id:
            return idx
    return None


async def _acquire_training_slot(session: dict[str, Any]) -> float:
    """Acquire a FIFO training slot, setting ``status='queued'`` while waiting."""
    sid = str(session.get("session_id") or "")
    limit = max_concurrent_trainings()
    t_wait_start = time.time()
    if len(_training_active_sessions) >= limit:
        waiter = asyncio.Event()
        _training_waiting_sessions.append((sid, waiter))
        session["status"] = "queued"
        session["queued_at"] = t_wait_start
        try:
            await waiter.wait()
        except BaseException:
            _training_waiting_sessions[:] = [(s, ev) for s, ev in _training_waiting_sessions if s != sid]
            if sid in _training_active_sessions:
                _release_training_slot(sid)
            raise
    else:
        _training_active_sessions.append(sid)
    session.pop("queued_at", None)
    return time.time() - t_wait_start


def _release_training_slot(session_id: str) -> None:
    """Release a training slot and reserve it immediately for the next FIFO waiter."""
    if session_id in _training_active_sessions:
        _training_active_sessions.remove(session_id)
    limit = max_concurrent_trainings()
    while _training_waiting_sessions and len(_training_active_sessions) < limit:
        next_sid, next_event = _training_waiting_sessions.pop(0)
        _training_active_sessions.append(next_sid)
        next_event.set()


def _unload_drlhf_instance(session: dict[str, Any]) -> bool:
    """Close training VecEnv and release the in-memory DynamicRLHF object (hibernating on disk)."""
    drlhf = session.get("drlhf")
    if drlhf is None:
        return False
    try:
        rl_agent = getattr(drlhf, "rl_agent", None)
        env = getattr(rl_agent, "env", None) if rl_agent is not None else None
        if env is not None:
            env.close()
    except Exception:
        pass
    last_ckpt = session.get("last_checkpoint_step")
    if last_ckpt is not None:
        session["hibernated_checkpoint"] = int(last_ckpt)
    session["drlhf"] = None
    return True


def _evict_idle_rlhf_sessions(exclude_session_id: str | None = None, reserve_one: bool = False) -> int:
    """
    Evict idle in-memory ``DynamicRLHF`` objects beyond ``max_in_memory_sessions()`` or older than
    ``SESSION_IDLE_TTL_SECONDS``. Hibernated sessions keep their metadata and reload transparently
    from their last saved checkpoint if the participant resumes later.
    """
    now = time.time()
    max_warm = max(0, max_in_memory_sessions() - (1 if reserve_one else 0))

    # Deduplicate aliased session dicts (a session may be indexed under two keys)
    unique_sessions: list[dict[str, Any]] = []
    seen_ids: set[int] = set()
    for sess in active_rlhf_sessions.values():
        if id(sess) not in seen_ids:
            seen_ids.add(id(sess))
            unique_sessions.append(sess)

    unloaded = 0
    idle_warm: list[dict[str, Any]] = []
    for sess in unique_sessions:
        if sess.get("drlhf") is None:
            continue
        sid = sess.get("session_id")
        if sid == exclude_session_id or sess.get("status") in RUNNING_STATES or sid in _training_active_sessions:
            continue
        last_active = float(sess.get("last_active_at") or sess.get("completed_at") or sess.get("created_at") or now)
        if SESSION_IDLE_TTL_SECONDS > 0 and (now - last_active) > SESSION_IDLE_TTL_SECONDS:
            if _unload_drlhf_instance(sess):
                unloaded += 1
        else:
            idle_warm.append(sess)

    # Count total warm sessions (including any currently active / excluded session)
    warm_count = sum(1 for s in unique_sessions if s.get("drlhf") is not None)
    if warm_count > max_warm and idle_warm:
        idle_warm.sort(
            key=lambda s: float(s.get("last_active_at") or s.get("completed_at") or s.get("created_at") or 0.0)
        )
        while warm_count > max_warm and idle_warm:
            victim = idle_warm.pop(0)
            if _unload_drlhf_instance(victim):
                unloaded += 1
                warm_count -= 1

    # Bound total metadata entries in active_rlhf_sessions & simulation_store
    if len(active_rlhf_sessions) > MAX_TRACKED_RLHF_SESSIONS:
        removable_keys = [
            k
            for k, v in active_rlhf_sessions.items()
            if v.get("drlhf") is None and v.get("status") not in RUNNING_STATES and k != exclude_session_id
        ]
        for k in removable_keys[: max(0, len(active_rlhf_sessions) - MAX_TRACKED_RLHF_SESSIONS)]:
            active_rlhf_sessions.pop(k, None)

    if len(simulation_store) > MAX_TRACKED_RLHF_SESSIONS:
        for k in list(simulation_store.keys())[: len(simulation_store) - MAX_TRACKED_RLHF_SESSIONS]:
            simulation_store.pop(k, None)

    if unloaded > 0:
        gc.collect()
    return unloaded


async def _ensure_session_initialized(session: dict[str, Any]) -> None:
    """Lazily create (or wake from disk hibernation) the DynamicRLHF instance for a session."""
    if session.get("drlhf") is not None:
        session["last_active_at"] = time.time()
        return

    # Ensure RAM budget has headroom before constructing/loading a DynamicRLHF instance
    _evict_idle_rlhf_sessions(exclude_session_id=session.get("session_id"), reserve_one=True)

    session["status"] = "initializing"
    hibernated_ckpt = session.get("hibernated_checkpoint")
    options = session.get("options") or parse_live_options({}, {})

    if hibernated_ckpt is not None and "pending_init" not in session:
        session_data = await initialize_dynamic_rlhf_session(
            session["session_id"],
            str(session["experiment_id"]),
            num_iterations=options["num_iterations"],
            resume_from_checkpoint=int(hibernated_ckpt),
            pretrained_policy_path=session.get("pretrained_policy_path"),
            rl_steps_per_iteration=options["rl_steps_per_iteration"],
            n_feedback_per_iteration=options["subsequent_comparisons"],
            rl_hyperparams=options["rl_hyperparams"],
            vec_env_type=options["vec_env_type"],
        )
        session.pop("hibernated_checkpoint", None)
    else:
        init = session["pending_init"]
        session_data = await initialize_dynamic_rlhf_session(
            session["session_id"],
            str(init["experiment_id"]),
            num_iterations=init["num_iterations"],
            pretrained_policy_path=init.get("pretrained_policy_path"),
            rl_steps_per_iteration=init.get("rl_steps_per_iteration"),
            n_feedback_per_iteration=init.get("subsequent_comparisons", DEFAULT_SUBSEQUENT_COMPARISONS),
            rl_hyperparams=init.get("rl_hyperparams"),
            vec_env_type=init.get("vec_env_type"),
        )
        session.pop("pending_init", None)

    # Keep the live bookkeeping (phase, status, options, ...) and add the initialized objects
    for key, value in session_data.items():
        if key not in {"phase", "training_step", "status", "session_id"}:
            session[key] = value
    session["last_active_at"] = time.time()


async def _add_checkpoint_to_experiment(exp_id: int, checkpoint_step: int) -> Experiment:
    exp: Experiment = await db_handler.get_single_entry(database, Experiment, key=exp_id)
    existing_checkpoints = list(exp.checkpoint_list or [])
    existing_values = {_parse_int(c, None) for c in existing_checkpoints}
    if checkpoint_step not in existing_values:
        existing_checkpoints.append(checkpoint_step)
        existing_checkpoints.sort(key=lambda c: _parse_int(c, 0))
        await db_handler.update_entry(database, Experiment, key=exp_id, data={"checkpoint_list": existing_checkpoints})
        print(f"Added checkpoint {checkpoint_step} to experiment {exp_id}")
        exp = await db_handler.get_single_entry(database, Experiment, key=exp_id)
    return exp


async def run_training_iteration_background(session_id: str, phase: int) -> None:
    """
    Background task that performs one live-learning iteration inside the FIFO training queue:

        [queue wait] -> load feedback -> train reward models -> train RL agent
        -> collect trajectories (parallel) -> uncertainty (batched)
        -> [projection + reward/uncertainty grid, only if needed]

    All blocking work runs in worker threads/processes so the event loop stays responsive.
    Updates the session status as it progresses.
    """
    session = active_rlhf_sessions[session_id]
    canonical_sid = str(session.get("session_id") or session_id)
    timings: dict[str, float] = {}
    session["timings"] = timings
    session["progress_detail"] = {}
    t_total = time.time()

    def _stage(name: str) -> float:
        session["status"] = name
        return time.time()

    slot_acquired = False
    try:
        queue_wait = await _acquire_training_slot(session)
        slot_acquired = True
        if queue_wait >= 0.05:
            timings["queue_wait"] = queue_wait
        t_exec = time.time()

        options = session.get("options") or parse_live_options({}, {})
        n_trajectories = options["n_trajectories"]
        n_workers = options["n_workers"] or pipeline.default_num_rollout_workers(n_trajectories)

        # Warm up worker processes as early as possible on multi-core hosts, or right after
        # session initialization inside memory/CPU-constrained containers to avoid CPU/RAM spikes.
        init_info = session.get("pending_init") or {}
        existing_drlhf = session.get("drlhf")
        env_name = session.get("env_name") or init_info.get("env_id")
        if _is_browser_backed_env(env_name) and options["n_workers"] is None:
            n_workers = min(n_workers, 2)
        if existing_drlhf is not None:
            env_kwargs, env_seed = dict(existing_drlhf.env_kwargs or {}), existing_drlhf.seed
        else:
            env_kwargs, env_seed = dict(init_info.get("env_kwargs") or session.get("env_kwargs") or {}), 42

        defer_worker_warmup = session.get("drlhf") is None and pipeline.is_memory_constrained()
        if not defer_worker_warmup:
            if env_name:
                pipeline.warmup_rollout_workers(env_name, env_kwargs, env_seed, n_workers)
            if options["compute_projections"]:
                pipeline.warmup_projection_worker()

        t = _stage("initializing") if session.get("drlhf") is None else _stage("starting")
        await _ensure_session_initialized(session)
        timings["initialization"] = time.time() - t

        if defer_worker_warmup:
            if env_name:
                pipeline.warmup_rollout_workers(env_name, env_kwargs, env_seed, n_workers)
            if options["compute_projections"]:
                pipeline.warmup_projection_worker()

        drlhf = session["drlhf"]
        exp_id = session["experiment_id"]
        env_name = session["env_name"]
        checkpoint_step = phase
        progress = session["progress_detail"]

        if phase > 0:
            # Step 1: Load and integrate human feedback from UI
            t = _stage("loading_feedback")
            feedback_dir = f"sessions/{session.get('feedback_session_id') or session_id}"
            try:
                stats = await asyncio.to_thread(pipeline.load_feedback_for_phase, drlhf, feedback_dir, phase)
                print(f"Feedback integration stats: {stats}")
            except Exception as e:
                print(f"Error loading DynamicRLHF feedback: {e}")
                traceback.print_exc()
            timings["loading_feedback"] = time.time() - t

            # Step 2: Train reward models with collected feedback
            if pipeline.has_feedback(drlhf):
                t = _stage("training_reward_models")
                try:
                    reward_metrics = await asyncio.to_thread(drlhf.train_reward_models)
                    print(f"Reward model training completed. Metrics: {reward_metrics}")
                except Exception as e:
                    print(f"Warning: Reward model training failed: {e}")
                    traceback.print_exc()
                timings["training_reward_models"] = time.time() - t
            else:
                print("Warning: no feedback available yet - skipping reward model training")

            # Step 3: Train RL agent with updated reward models (only the per-phase budget)
            t = _stage("training_rl_agent")
            rl_steps = options["rl_steps_per_iteration"]
            if rl_steps is None:
                rl_steps = drlhf.rl_steps_per_iteration
            try:
                await asyncio.to_thread(pipeline.train_rl_agent, drlhf, rl_steps, progress)
                print(f"RL agent training completed ({rl_steps} steps)")
            except Exception as e:
                print(f"Warning: RL agent training failed: {e}")
                traceback.print_exc()
            timings["training_rl_agent"] = time.time() - t

        # Step 4: Save the policy for the rollout workers, then collect trajectories in parallel while
        # the full checkpoint (reward models, feedback buffers, state) is written concurrently.
        t = _stage("saving_checkpoint")
        rollout_policy_path = os.path.join(session["save_path"], f"rollout_policy_{checkpoint_step}.zip")
        rollout_policy_path = await asyncio.to_thread(pipeline.save_rollout_policy, drlhf, rollout_policy_path)
        timings["saving_rollout_policy"] = time.time() - t

        t = _stage("collecting_trajectories" if phase > 0 else "collecting_initial_data")
        output_name = pipeline.output_name_for(env_name, exp_id, checkpoint_step)
        checkpoint_save_path = f"dynamic_rlhf_models/{canonical_sid}_checkpoint_{checkpoint_step}"

        async def _save_checkpoint() -> float:
            t_save = time.time()
            await asyncio.to_thread(drlhf.save, checkpoint_save_path, checkpoint_step, str(exp_id))
            return time.time() - t_save

        seg_length = options["segment_length"] or default_segment_length(env_name)
        num_starts = max(1, min(n_trajectories, int(options.get("num_start_states") or DEFAULT_LIVE_NUM_START_STATES)))
        start_specs = await asyncio.to_thread(
            pipeline.ensure_live_start_states,
            env_name,
            drlhf.env_kwargs,
            exp_id,
            drlhf.seed,
            num_starts,
            max(1, round(n_trajectories / num_starts)),
        )
        episodes, timings["saving_checkpoint"] = await asyncio.gather(
            asyncio.to_thread(
                pipeline.collect_live_episodes,
                drlhf,
                rollout_policy_path,
                output_name,
                n_trajectories,
                seg_length,
                1000 * (phase + 1),
                n_workers,
                progress,
                start_specs,
                exp_id,
                checkpoint_step,
            ),
            _save_checkpoint(),
        )
        timings["collecting_trajectories"] = time.time() - t
        update_session_saved_paths(session, checkpoint_save_path)
        if not episodes:
            raise RuntimeError("No trajectories were collected")

        # Step 5: Reward model uncertainty for every step, in one batched pass
        t = _stage("computing_uncertainty")
        avg_reward, avg_uncertainty = await asyncio.to_thread(pipeline.write_uncertainties, drlhf, episodes, output_name)
        timings["computing_uncertainty"] = time.time() - t

        # Release episode obs/action arrays immediately before projection
        num_episodes = len(episodes)
        del episodes

        pipeline.write_feedback_status(session_id, phase, "candidates_ready", avg_reward, avg_uncertainty, num_episodes)
        session["last_trajectories_path"] = os.path.join("data", "episodes", output_name)
        session["last_checkpoint_step"] = checkpoint_step
        session["has_initial_data"] = True
        session["results"] = {
            "avg_reward": avg_reward,
            "avg_uncertainty": avg_uncertainty,
            "num_trajectories": num_episodes,
        }

        # Step 6: 2D projection + reward/uncertainty grid, only needed by the visual interactive UI
        if options["compute_projections"]:
            t = _stage("generating_projections")
            from rlhfblender.projections.generate_projections import ENV_MAP_METHOD, has_spatial_env_map

            reward_model_path, reward_model_type = _select_reward_model(session.get("last_saved_models") or {})
            exp: Experiment = await db_handler.get_single_entry(database, Experiment, key=exp_id)
            base_experiment_id = session.get("base_experiment_id")
            default_live_proj = ENV_MAP_METHOD if has_spatial_env_map(env_name) else "PCA"
            job = {
                "experiment_name": exp.exp_name,
                "experiment_id": exp_id,
                "env_id": env_name,
                "checkpoint_step": checkpoint_step,
                "projection_method": default_live_proj,
                "joint_projection_path": resolve_joint_projection_path(env_name, base_experiment_id or exp_id, "PCA"),
                "reward_model_path": reward_model_path,
                "reward_model_type": reward_model_type,
                "policy_model_path": session.get("last_saved_agent"),
                "policy_algorithm": str(exp.algorithm).lower(),
                "state_file": session.get("last_saved_state"),
                "start_ids": [int(s["start_id"]) for s in start_specs],
            }
            projection_result = await pipeline.run_projection_job_async(job)
            if projection_result.get("error"):
                print(f"Warning: projection generation incomplete: {projection_result['error']}")
            timings["generating_projections"] = time.time() - t
            timings.update({f"projection_{k}": v for k, v in (projection_result.get("timings") or {}).items()})

        # Step 7: Publish the new checkpoint
        exp = await _add_checkpoint_to_experiment(exp_id, checkpoint_step)
        session["experiment"] = exp.model_dump()

        now_done = time.time()
        timings["execution"] = now_done - t_exec
        timings["total"] = now_done - t_total
        session["status"] = "completed"
        session["completed_at"] = now_done
        session["last_active_at"] = now_done
        print(f"Training iteration {phase} completed in {timings['total']:.1f}s. Timings: " f"{ {k: round(v, 1) for k, v in timings.items()} }")

    except Exception as e:
        # Mark training as failed
        session["status"] = "error"
        session["error"] = str(e)
        timings["total"] = time.time() - t_total
        session["last_active_at"] = time.time()
        print(f"Error in background training iteration: {e!s}\n{traceback.format_exc()}")
    finally:
        if slot_acquired:
            _release_training_slot(canonical_sid)
        _evict_idle_rlhf_sessions(exclude_session_id=canonical_sid)
        gc.collect()


async def _read_request_body(request: Request) -> dict[str, Any]:
    try:
        body = await request.json()
        return body if isinstance(body, dict) else {}
    except Exception:
        return {}


@router.post("/train_iteration", response_model=dict[str, Any])
async def train_iteration(request: Request, background_tasks: BackgroundTasks):
    """
    Performs a training iteration using DynamicRLHF with human feedback.

    Query parameters:
        session_id          - training session key (stable across the phases of one live loop)
        experiment_id       - experiment the current data belongs to (base experiment on first call)
        phase               - iteration index (0 = initial collection, 1+ = retraining)
        mode                - "live" or "simulated" (default: SIMULATE_TRAINING env var)
        feedback_session_id - logger session whose submitted feedback should be used (default: session_id)
        base_checkpoint     - checkpoint of the pre-recorded data the loop starts from (initial policy)
        + live options, see ``parse_live_options`` (may also be sent as JSON body)

    Returns:
        JSON response with submission status
    """
    params = request.query_params
    session_id = params.get("session_id", None)
    experiment_id = params.get("experiment_id", None)
    phase = int(params.get("phase", "0"))  # Default to phase 0

    if not session_id:
        return JSONResponse(status_code=400, content={"status": "error", "message": "Missing session_id parameter"})

    if not experiment_id:
        return JSONResponse(status_code=400, content={"status": "error", "message": "Missing experiment_id parameter"})

    if is_simulation_mode(params.get("mode")):
        # Start simulated training
        simulation_key = f"{session_id}_{phase}"

        print(f"Simulating training for session {session_id}, phase {phase}")

        # Get the next training step number (increment from previous phases)
        training_step = 0
        for key, data in simulation_store.items():
            if key.startswith(f"{session_id}_") and "final_training_step" in data:
                training_step = max(training_step, data["final_training_step"] + 1)

        simulation_store[simulation_key] = {
            "status": "training",
            "start_time": time.time(),
            "training_step": training_step,
            "uncertainty": random.uniform(0.1, 0.5),
            "avg_reward": random.uniform(0.3, 0.8),
            "progress": 0.0,
            "simulation": True,
        }

        return JSONResponse(
            content={
                "phaseStatus": "training_started",
                "message": "Training iteration started successfully",
                "phaseTrainingStep": training_step,
                "phaseUncertainty": 0.0,
                "phaseReward": 0.0,
                "session_id": session_id,
                "num_feedback": 0,
                "simulation": True,
            }
        )

    # DynamicRLHF-based training logic
    try:
        body = await _read_request_body(request)
        options = parse_live_options(params, body)
        session = active_rlhf_sessions.get(session_id)

        if session is None:
            # Re-use a session that already owns this (session-specific) experiment, e.g. one created via
            # /start_dynamic_rlhf_training, whose phase 0 was triggered with a different session key.
            for existing in list(active_rlhf_sessions.values()):
                if str(existing.get("experiment_id")) == str(experiment_id):
                    session = existing
                    active_rlhf_sessions[session_id] = existing
                    print(f"Re-using live session {existing.get('session_id')} for key {session_id}")
                    break

        if session is not None and session.get("status") in RUNNING_STATES:
            if session.get("phase") == phase:
                # Idempotent: the iteration for this phase is already running
                return JSONResponse(
                    content={
                        "phaseStatus": "training_started",
                        "message": "Training iteration already running",
                        "phaseTrainingStep": session.get("training_step", 0),
                        "phaseUncertainty": 0.0,
                        "phaseReward": 0.0,
                        "session_id": session_id,
                        "num_feedback": 0,
                        "simulation": False,
                    }
                )
            return JSONResponse(
                status_code=409,
                content={
                    "phaseStatus": "error",
                    "message": f"Training for phase {session.get('phase')} is still running",
                    "session_id": session_id,
                    "simulation": False,
                },
            )

        if session is None:
            # Register a new live session. The heavy initialization happens in the background task.
            base_exp: Experiment = await db_handler.get_single_entry(database, Experiment, key=experiment_id)
            live_exp = await ensure_live_experiment(base_exp, session_id)
            pretrained_policy_path = None
            if options["init_from_checkpoint"]:
                pretrained_policy_path = resolve_pretrained_policy(base_exp, params.get("base_checkpoint"))
                if pretrained_policy_path is None and params.get("base_checkpoint") is not None:
                    print(
                        f"Warning: no policy checkpoint found for {base_exp.exp_name} @ {params.get('base_checkpoint')}; "
                        "the live loop starts from a freshly initialized policy."
                    )
            session = {
                "drlhf": None,
                "session_id": session_id,
                "experiment_id": live_exp.id,
                "experiment_name": live_exp.exp_name,
                "base_experiment_id": base_exp.id,
                "env_name": live_exp.env_id,
                "env_kwargs": {
                    **((live_exp.environment_config or {}).get("env_kwargs") or {}),
                    **(
                        {"observation_normalization": live_exp.environment_config["observation_normalization"]}
                        if isinstance((live_exp.environment_config or {}).get("observation_normalization"), dict)
                        else {}
                    ),
                },
                "algorithm": live_exp.algorithm,
                "save_path": f"dynamic_rlhf_models/{_sanitize_name(session_id)}",
                "training_step": 0,
                "phase": phase,
                "status": "initializing",
                "pending_init": {
                    "experiment_id": live_exp.id,
                    "env_id": live_exp.env_id,
                    "env_kwargs": {
                        **((live_exp.environment_config or {}).get("env_kwargs") or {}),
                        **(
                            {"observation_normalization": live_exp.environment_config["observation_normalization"]}
                            if isinstance((live_exp.environment_config or {}).get("observation_normalization"), dict)
                            else {}
                        ),
                    },
                    "num_iterations": options["num_iterations"],
                    "pretrained_policy_path": pretrained_policy_path,
                    "rl_steps_per_iteration": options["rl_steps_per_iteration"],
                    "n_trajectories": options["n_trajectories"],
                    "subsequent_comparisons": options["subsequent_comparisons"],
                    "rl_hyperparams": options["rl_hyperparams"],
                    "vec_env_type": options["vec_env_type"],
                },
            }
            active_rlhf_sessions[session_id] = session
            print(f"Registered live learning session {session_id} (experiment {live_exp.exp_name})")
        else:
            print(f"Found existing session for {session_id}")

        will_queue = len(_training_active_sessions) >= max_concurrent_trainings()
        session["phase"] = phase
        session["training_step"] = session.get("training_step", 0) + 1
        session["status"] = (
            "queued"
            if will_queue
            else ("starting" if session.get("drlhf") is not None else "initializing")
        )
        session["last_active_at"] = time.time()
        session["feedback_session_id"] = params.get("feedback_session_id") or session_id
        session["options"] = options
        session.pop("error", None)
        session.pop("experiment", None)

        # Schedule the background training task immediately on the event loop (decoupled from HTTP response flush)
        bg_task = asyncio.create_task(run_training_iteration_background(session_id=session_id, phase=phase))
        _background_training_tasks.add(bg_task)
        bg_task.add_done_callback(_background_training_tasks.discard)

        print(f"Started background training task for session {session_id}, phase {phase}")

        return JSONResponse(
            content={
                "phaseStatus": "training_started",
                "message": "DynamicRLHF training iteration started successfully",
                "phaseTrainingStep": session["training_step"],
                "phaseUncertainty": 0.0,
                "phaseReward": 0.0,
                "session_id": session_id,
                "experiment_id": session["experiment_id"],
                "num_feedback": 0,
                "simulation": False,
            }
        )

    except Exception as e:
        error_msg = f"Error starting DynamicRLHF training iteration: {e!s}\n{traceback.format_exc()}"
        print(error_msg)

        return JSONResponse(
            status_code=500,
            content={
                "phaseStatus": "error",
                "message": f"Failed to start training: {e!s}",
                "phaseTrainingStep": 0,
                "phaseUncertainty": 0.0,
                "phaseReward": 0.0,
                "session_id": session_id,
                "num_feedback": 0,
                "simulation": False,
            },
        )


def _live_progress(session: dict[str, Any]) -> float:
    status = session.get("status", "idle")
    progress = PROGRESS_MAPPING.get(status, 0.0)
    detail = session.get("progress_detail") or {}
    if status == "training_rl_agent":
        progress += 0.35 * float(detail.get("rl_progress", 0.0))
    elif status in {"collecting_trajectories", "collecting_initial_data"}:
        progress += 0.2 * float(detail.get("collection_progress", 0.0))
    return min(progress, 1.0)


def _live_session_payload(session: dict[str, Any], phase: int) -> dict[str, Any]:
    """Common status payload for a live session and the requested phase."""
    status = session.get("status", "idle")
    if session.get("phase") != phase and status not in RUNNING_STATES:
        status = "idle"
    queue_pos = _queue_position_for(session.get("session_id")) if status == "queued" else None
    if status == "error":
        msg = f"Training failed: {session.get('error', 'Unknown error')}"
    elif status == "queued":
        pos_label = f"position {queue_pos}" if queue_pos is not None else "queued"
        msg = f"Waiting in training queue ({pos_label}) — starting shortly..."
    else:
        msg = STATUS_MESSAGES.get(status, f"DynamicRLHF session {status}")
    payload = {
        "status": status,
        "message": msg,
        "progress": _live_progress(session) if status != "idle" else 0.0,
        "phase": session.get("phase"),
        "training_step": session.get("training_step", 0),
        "timings": session.get("timings", {}),
        "queue_position": queue_pos,
        "simulation": False,
    }
    if status == "completed":
        payload["experiment"] = session.get("experiment")
        payload["checkpoint"] = session.get("last_checkpoint_step")
        payload["results"] = session.get("results", {})
    return payload


@router.get("/get_training_status", response_model=dict[str, Any])
async def get_training_status(request: Request):
    """
    Returns the training status of the current DynamicRLHF training iteration.

    Args:
        request: The HTTP request

    Returns:
        Dictionary with training status
    """
    session_id = request.query_params.get("session_id", None)
    phase = int(request.query_params.get("phase", "0"))  # Default to phase 0

    if session_id is None:
        return JSONResponse(status_code=400, content={"status": "error", "message": "No session id given"})

    simulation_key = f"{session_id}_{phase}"
    if simulation_key in simulation_store:
        sim_data = simulation_store[simulation_key]
        elapsed_time = time.time() - sim_data["start_time"]

        # Calculate progress (complete after 5 seconds)
        progress = min(elapsed_time / 5.0, 1.0)
        sim_data["progress"] = progress
        # Keep the training step constant during the 5-second simulation

        if progress >= 1.0:
            sim_data["status"] = "completed"

        return JSONResponse(
            content={
                "status": sim_data["status"],
                "message": ("Training in progress" if sim_data["status"] == "training" else "Training completed"),
                "progress": progress,
                "training_step": sim_data["training_step"],
                "simulation": True,
                "simulate_training": True,
            }
        )

    # DynamicRLHF-based training status
    if session_id not in active_rlhf_sessions:
        return JSONResponse(
            content={
                "status": "idle",
                "message": "No training in progress",
                "simulate_training": is_simulation_mode(),
            }
        )

    payload = _live_session_payload(active_rlhf_sessions[session_id], phase)
    payload["simulate_training"] = False
    return JSONResponse(content=payload)


@router.get("/get_training_results", response_model=dict[str, Any])
async def get_training_results(request: Request):
    """
    Returns the training results of the current DynamicRLHF training iteration:
    uncertainty and average predicted reward.

    Args:
        request: The HTTP request

    Returns:
        Dictionary with training results
    """
    session_id = request.query_params.get("session_id", None)
    phase = int(request.query_params.get("phase", "0"))  # Default to phase 0

    if session_id is None:
        return JSONResponse(status_code=400, content={"status": "error", "message": "No session id given"})

    simulation_key = f"{session_id}_{phase}"
    if simulation_key in simulation_store:
        sim_data = simulation_store[simulation_key]
        elapsed_time = time.time() - sim_data["start_time"]

        # Calculate progress (complete after 5 seconds)
        progress = min(elapsed_time / 5.0, 1.0)
        training_complete = progress >= 1.0

        # Update simulation data
        sim_data["progress"] = progress
        # Keep the training step constant during the 5-second simulation

        if training_complete:
            sim_data["status"] = "completed"
            # Store final training step for next phase increment
            final_step_key = f"{session_id}_final"
            simulation_store[final_step_key] = {"final_training_step": sim_data["training_step"]}
            # Clean up simulation data after completion
            del simulation_store[simulation_key]

        return JSONResponse(
            content={
                "phaseStatus": "completed" if training_complete else "training",
                "message": ("Training completed successfully" if training_complete else "Training in progress"),
                "phaseTrainingStep": sim_data["training_step"],
                "phaseUncertainty": sim_data["uncertainty"],
                "phaseReward": sim_data["avg_reward"],
                "trainingComplete": training_complete,
                "modelPath": "",
                "metrics": {
                    "training_step": sim_data["training_step"],
                    "progress": progress,
                },
                "simulation": True,
            }
        )

    # DynamicRLHF-based training results
    if session_id not in active_rlhf_sessions:
        return JSONResponse(
            content={
                "phaseStatus": "idle",
                "message": "No training data available",
                "phaseTrainingStep": 0,
                "phaseUncertainty": 0.0,
                "phaseReward": 0.0,
                "trainingComplete": False,
                "modelPath": "",
                "metrics": {},
                "simulation": False,
            }
        )

    session = active_rlhf_sessions[session_id]
    status_payload = _live_session_payload(session, phase)
    status = status_payload["status"]
    training_complete = status == "completed"
    results = session.get("results", {}) if training_complete else {}

    # Get basic metrics from the session
    metrics = {
        "training_step": session.get("training_step", 0),
        "feedback_types": session.get("feedback_types", []),
        "env_name": session.get("env_name", ""),
        "algorithm": session.get("algorithm", ""),
        "timings": session.get("timings", {}),
        "dynamic_rlhf": True,
    }

    return JSONResponse(
        content={
            "phaseStatus": "completed" if training_complete else ("error" if status == "error" else "training"),
            "message": status_payload["message"],
            "phaseTrainingStep": session.get("training_step", 0),
            "phaseUncertainty": results.get("avg_uncertainty", 0.0),
            "phaseReward": results.get("avg_reward", 0.0),
            "trainingComplete": training_complete,
            "modelPath": session.get("last_saved_agent", ""),
            "experiment": status_payload.get("experiment"),
            "checkpoint": status_payload.get("checkpoint"),
            "metrics": metrics,
            "simulation": False,
        }
    )
