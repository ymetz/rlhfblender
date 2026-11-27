"""
Pre-generated data for the RLHFBlender project (e.g. record videos, reward logs, etc.)
These can the be loaded in the user interface for studies
"""

import argparse
import asyncio
import json
import os
import sys
import traceback

from rlhfblender.data_collection import framework_selector as framework_selector
from rlhfblender.utils import process_env_name
from rlhfblender.utils.data_generation import generate_data, init_db, register_env, register_experiment


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate data for RLHFBlender")
    parser.add_argument("--exp", type=str, help="The experiment name.", default="")
    parser.add_argument("--env", type=str, help="The environment id.", default="", required=True)
    parser.add_argument(
        "--algorithm",
        type=str,
        help="The algorithm used for training. Defaults to None (e.g. when benchmarking with a random model).",
        default=None,
    )
    parser.add_argument(
        "--num-episodes",
        type=int,
        help="Number of rollouts (L) to record per starting position.",
        default=8,
    )
    parser.add_argument(
        "--num-start-states",
        type=int,
        help="Number of distinct starting positions/prompts (K) sampled per checkpoint.",
        default=3,
    )
    parser.add_argument(
        "--start-state-seeds",
        type=int,
        nargs="+",
        default=None,
        help="Optional explicit RNG seeds for the K starting positions.",
    )
    parser.add_argument(
        "--start-state-specs",
        type=str,
        default=None,
        help="Optional JSON array of starting position specs (labels, seeds, reset_options).",
    )
    parser.add_argument(
        "--force-regenerate",
        action="store_true",
        help="Overwrite existing benchmark data for the target checkpoints and starting positions.",
    )
    parser.add_argument(
        "--max-steps-per-episode",
        type=int,
        help="Maximum number of environment steps per episode during benchmark recording.",
        default=250,
    )

    group = parser.add_mutually_exclusive_group()
    group.add_argument("--random", action="store_true", help="Use random agent")
    group.add_argument("--model-path", type=str, default="", help="Path to the trained model")
    group.add_argument(
        "--model-base-path", type=str, default="rlhfblender_model", help="Base path to the trained model checkpoints"
    )

    parser.add_argument(
        "--checkpoints",
        type=str,
        nargs="+",
        default=["-1"],
        help="The checkpoint steps to use. Include 0 to also record a random baseline.",
    )

    parser.add_argument(
        "--project",
        type=str,
        help="(Optional) The project name. Defaults to RLHF-Blender.",
        default="RLHF-Blender",
    )

    # Args for env registration
    parser.add_argument(
        "--env-gym-entrypoint",
        type=str,
        help="(Optional) The gym entry point for the environment.",
        default="",
    )
    parser.add_argument(
        "--env-display-name",
        type=str,
        help="(Optional) The display name for the environment.",
        default="",
    )
    parser.add_argument(
        "--additional-gym-packages",
        type=str,
        nargs="+",
        help="(Optional) Additional gym packages to import.",
        default=[],
    )
    parser.add_argument(
        "--env-kwargs",
        type=str,
        nargs="+",
        help="Gym constructor arguments as key:value strings. Use --env-config for typed or nested values.",
        default=[],
    )
    parser.add_argument(
        "--env-config",
        help='Environment configuration as a JSON object, e.g. \'{"env_kwargs":{"max_steps":100}}\'. '
        "Merges into the existing experiment configuration; requires --exp.",
    )
    parser.add_argument(
        "--env-wrapper",
        help="Wrapper import path, e.g. minigrid.wrappers.ImgObsWrapper. Requires --exp.",
    )
    parser.add_argument(
        "--framework",
        type=str,
        help="(Optional) The framework used for training. Defaults to StableBaselines3.",
        default="StableBaselines3",
    )
    parser.add_argument(
        "--env-description",
        type=str,
        help="(Optional) A description for the environment.",
        default="",
    )
    parser.add_argument(
        "--action-names",
        type=str,
        nargs="+",
        help="(Optional) Names for the actions in the environment. Should match length of available action dims",
        default=[],
    )
    parser.add_argument(
        "--register-only",
        action="store_true",
        help="Register or configure metadata and project links without generating data.",
    )
    parser.add_argument(
        "--consistent-start-state",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Share each starting state across rollouts and checkpoints (default: True).",
    )
    parser.add_argument(
        "--train-reward-models",
        action="store_true",
        help="Enable supervised reward model training per checkpoint.",
    )
    parser.add_argument(
        "--reward-model-trajectories",
        type=int,
        default=100,
        help="Number of trajectories sampled per checkpoint for supervised reward model training.",
    )
    parser.add_argument(
        "--reward-model-save-dir",
        type=str,
        default="multi-type-feedback/reward_models/checkpoints",
        help="Output directory for trained reward models.",
    )
    parser.add_argument(
        "--reward-model-max-epochs",
        type=int,
        default=100,
        help="Maximum number of training epochs for each checkpoint reward model.",
    )
    parser.add_argument(
        "--reward-model-patience",
        type=int,
        default=8,
        help="Early-stopping patience for reward model training.",
    )
    parser.add_argument(
        "--reward-model-val-split",
        type=float,
        default=0.2,
        help="Validation split ratio used when training reward models.",
    )
    parser.add_argument(
        "--reward-model-batch-size",
        type=int,
        default=64,
        help="Batch size for supervised reward model training.",
    )
    parser.add_argument(
        "--reward-model-learning-rate",
        type=float,
        default=1e-5,
        help="Learning rate for reward model optimization.",
    )
    parser.add_argument(
        "--reward-model-ensemble-count",
        type=int,
        default=4,
        help="Ensemble count for the reward model network (set to 1 to disable Masksembles).",
    )
    parser.add_argument(
        "--reward-model-seed",
        type=int,
        default=42,
        help="Random seed for reward model training.",
    )

    return parser


def parse_environment_config(args: argparse.Namespace, parser: argparse.ArgumentParser) -> dict:
    """Validate configuration before registration can change the database."""
    if (args.env_config is not None or args.env_wrapper is not None or args.env_kwargs) and not args.exp:
        parser.error("--exp is required when setting environment configuration")
    config = {}
    if args.env_config is not None:
        try:
            config = json.loads(args.env_config)
        except json.JSONDecodeError as exc:
            parser.error(f"--env-config must be a JSON object: {exc}")
        if not isinstance(config, dict):
            parser.error("--env-config must be a JSON object")
        if "env_kwargs" in config and not isinstance(config["env_kwargs"], dict):
            parser.error("env_kwargs in --env-config must be a JSON object")
        if "env_wrapper" in config and not isinstance(config["env_wrapper"], (str, list, dict)):
            parser.error("env_wrapper in --env-config must be an import path string, list, or wrapper dict")
        if "observation_normalization" in config and not isinstance(config["observation_normalization"], dict):
            parser.error("observation_normalization in --env-config must be a JSON object")
    for kwarg in args.env_kwargs:
        key, separator, value = kwarg.partition(":")
        if not separator or not key:
            parser.error(f"Invalid --env-kwargs value {kwarg!r}; expected key:value")
        config.setdefault("env_kwargs", {})[key] = value
    if args.env_wrapper is not None:
        config["env_wrapper"] = args.env_wrapper
    return config


def main(argv: list[str] | None = None) -> int:
    parser = create_parser()
    args = parser.parse_args(argv)
    if not args.env:
        parser.error("Please specify an environment to generate data for")
    environment_config = parse_environment_config(args, parser)
    env_kwargs = environment_config.get("env_kwargs", {})

    # Initialize database
    asyncio.run(init_db())

    # Register environment if necessary
    asyncio.run(
        register_env(
            env_id=args.env,
            entry_point=args.env_gym_entrypoint,
            display_name=args.env_display_name,
            additional_gym_packages=args.additional_gym_packages,
            env_kwargs=env_kwargs,
            env_description=args.env_description,
            project=args.project,
            action_names=args.action_names,
        )
    )

    if args.random:
        args.model_path = ""
        checkpoints = ["-1"]
    else:
        checkpoints = args.checkpoints

    if not args.random:
        model_path = (
            args.model_path if args.model_path != "" else os.path.join(args.model_base_path, process_env_name(args.env))
        )
    else:
        model_path = args.model_path  # random agent does not need a model path

    # Register experiment if necessary
    if args.exp != "":
        asyncio.run(
            register_experiment(
                exp_name=args.exp,
                env_id=args.env,
                env_kwargs=env_kwargs,
                path=model_path,
                algorithm=args.algorithm.lower() if args.algorithm else None,
                framework="random" if args.random else args.framework,
                project=args.project,
                environment_config=environment_config,
            )
        )

    start_state_specs = None
    if args.start_state_specs:
        try:
            parsed_specs = json.loads(args.start_state_specs)
        except json.JSONDecodeError as exc:
            parser.error(f"--start-state-specs must be a JSON array: {exc}")
        if not isinstance(parsed_specs, list):
            parser.error("--start-state-specs must be a JSON array of objects")
        start_state_specs = parsed_specs

    benchmark_dicts = []
    for checkpoint in checkpoints:
        use_random_policy = args.random or checkpoint == "0"
        benchmark_dicts.append(
            {
                "env": args.env,
                "benchmark_type": "random" if use_random_policy else "trained",
                "exp": args.exp,
                "checkpoint_step": checkpoint,
                "n_episodes": args.num_episodes,
                "num_start_states": max(1, int(args.num_start_states)),
                "start_state_seeds": args.start_state_seeds,
                "start_state_specs": start_state_specs,
                "force_overwrite": bool(args.force_regenerate),
                "path": model_path,
                "env_kwargs": env_kwargs,
                "environment_config": environment_config,
                "project": args.project,
                "framework": "random" if use_random_policy else args.framework,
                "consistent_start_state": bool(args.consistent_start_state),
                "max_steps": args.max_steps_per_episode,
                "train_reward_model": (
                    args.train_reward_models
                    and not use_random_policy
                    and args.reward_model_trajectories > 0
                ),
                "reward_model_trajectories": args.reward_model_trajectories,
                "reward_model_save_dir": args.reward_model_save_dir,
                "reward_model_max_epochs": args.reward_model_max_epochs,
                "reward_model_patience": args.reward_model_patience,
                "reward_model_val_split": args.reward_model_val_split,
                "reward_model_batch_size": args.reward_model_batch_size,
                "reward_model_learning_rate": args.reward_model_learning_rate,
                "reward_model_ensemble_count": args.reward_model_ensemble_count,
                "reward_model_seed": args.reward_model_seed,
            }
        )

    if args.register_only:
        print(f"Registration/configuration complete for project {args.project}. Did not generate data.")
        return 0

    try:
        asyncio.run(generate_data(benchmark_dicts))
    except Exception as e:
        print(f"Error: {e} - Did not generate data.")
        # print stacktrace
        traceback.print_exc()
        return 1
    print("Data generation finished.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
