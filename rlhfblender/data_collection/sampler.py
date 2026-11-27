"""
A sampler for episodes for HITL experiments
"""

import os
from enum import Enum
from pathlib import Path

import numpy as np

from rlhfblender.data_models.global_models import Environment, EpisodeID, Experiment
from rlhfblender.logger import Logger
from rlhfblender.utils import process_env_name
from rlhfblender.utils.benchmark_paths import (
    list_available_episodes,
    load_start_states_metadata,
)


class SamplerType(Enum):
    sequential = 1
    random = 2
    model_based = 3
    manual = 4


class Sampler:
    """
    A sampler serving episodes for Blender experiments

    :param experiment: The experiment object
    :param env: The environment object
    :param saved_episode_dir: The directory where the episodes are saved
    :param max_episode_count: The maximum number of episodes to sample
    :param sampler_type: The type of sampler to use (sequential, random, model_based, manual)
    :param sample_model: The model to use for sampling (only used if sampler_type is model_based)
    """

    def __init__(
        self,
        experiment: Experiment,
        env: Environment,
        saved_episode_dir: str,
        max_episode_count: int = 1000,
        sampler_type: SamplerType = SamplerType.sequential,
        sample_model=None,
        logger: Logger = None,
    ):
        self.experiment = experiment
        self.env = env
        self.exp_checkpoint_list = experiment.checkpoint_list if experiment is not None else []
        self.saved_episode_dir = saved_episode_dir
        self.max_episode_count = max_episode_count
        self.sampler_type = sampler_type
        self.sample_model = sample_model
        self.logger = logger

        self.episode_count = None
        self.episode_buffer: list[EpisodeID] = []
        self.episode_pointer = 0

        if experiment is not None and env is not None:
            self.set_sampler(experiment, env, self.logger)

    def _resolve_data_root(self) -> Path:
        saved_path = Path(self.saved_episode_dir)
        if saved_path.name in {"renders", "episodes", "text_trajectories"}:
            return saved_path.parent
        return saved_path

    def _collect_episodes_for_checkpoint(self, env_id: str, checkpoint: int | str) -> list[EpisodeID]:
        data_root = self._resolve_data_root()
        benchmark_type = "random" if getattr(self.experiment, "framework", "") == "random" else "trained"
        collected: list[EpisodeID] = []

        start_meta = load_start_states_metadata(
            env_name=env_id,
            benchmark_id=self.experiment.id,
            checkpoint_step=checkpoint,
            data_root=data_root,
        )
        for meta in start_meta:
            sid = int(meta.get("start_id", 0))
            slabel = str(meta.get("label") or meta.get("short_label") or f"Start {sid + 1}")
            ep_nums = list_available_episodes(
                env_name=env_id,
                benchmark_id=self.experiment.id,
                checkpoint_step=checkpoint,
                start_id=sid,
                data_root=data_root,
            )
            for ep_num in ep_nums:
                collected.append(
                    EpisodeID(
                        benchmark_id=self.experiment.id,
                        benchmark_type=benchmark_type,
                        env_name=env_id,
                        checkpoint_step=int(checkpoint),
                        start_id=sid,
                        episode_num=int(ep_num),
                        start_label=slabel,
                    )
                )

        if collected:
            return collected

        # Fallback for custom `saved_episode_dir` roots that store `<env>/<env>_<id>_<cp>` directly
        env_clean = process_env_name(env_id)
        cp_path = Path(self.saved_episode_dir) / env_clean / f"{env_clean}_{self.experiment.id}_{checkpoint}"
        if not cp_path.is_dir():
            return []

        start_dirs = sorted(
            d for d in cp_path.iterdir() if d.is_dir() and d.name.startswith("start_") and d.name[6:].isdigit()
        )
        if start_dirs:
            for sdir in start_dirs:
                sid = int(sdir.name[6:])
                for child in sorted(sdir.iterdir()):
                    if child.is_file() and child.suffix in {".mp4", ".npz"}:
                        stem = child.stem.replace("benchmark_", "")
                        if stem.isdigit():
                            collected.append(
                                EpisodeID(
                                    benchmark_id=self.experiment.id,
                                    benchmark_type=benchmark_type,
                                    env_name=env_id,
                                    checkpoint_step=int(checkpoint),
                                    start_id=sid,
                                    episode_num=int(stem),
                                    start_label=f"Start {sid + 1}",
                                )
                            )
        else:
            for child in sorted(cp_path.iterdir()):
                if child.is_file() and child.suffix in {".mp4", ".npz"}:
                    stem = child.stem.replace("benchmark_", "")
                    if stem.isdigit():
                        collected.append(
                            EpisodeID(
                                benchmark_id=self.experiment.id,
                                benchmark_type=benchmark_type,
                                env_name=env_id,
                                checkpoint_step=int(checkpoint),
                                start_id=0,
                                episode_num=int(stem),
                                start_label="Start 1",
                            )
                        )
        return collected

    def set_sampler(
        self,
        experiment: Experiment,
        env: Environment,
        logger: Logger | None = None,
        sampling_strategy: str = "sequential",
    ) -> None:
        """
        Set the sampler
        :param experiment: The experiment object
        :param env: The environment object
        :param sampling_strategy: The sampling strategy to use (sequential, random, model_based, manual)
        :return: None
        """
        self.experiment = experiment
        self.env = env
        self.logger = logger

        self.episode_buffer = []
        self.exp_checkpoint_list = experiment.checkpoint_list
        # Generation stores artifacts by Gym ID; env_name is only a display label.
        env_id = env.registration_id or env.env_name
        for checkpoint in self.exp_checkpoint_list:
            self.episode_buffer.extend(self._collect_episodes_for_checkpoint(env_id, checkpoint))

        self.episode_buffer = sorted(
            self.episode_buffer,
            key=lambda x: (x.checkpoint_step, x.start_id, x.episode_num),
        )

        self.episode_count = len(self.episode_buffer)
        if self.episode_count > self.max_episode_count:
            pass

        self.episode_pointer = 0

        self.sampler_type = SamplerType[sampling_strategy]

        print(f"Sampler initialized with {self.episode_count} episodes")

        self.reset()

    def step_sampler(self, updated_experiment: Experiment, online_sampling: bool = True) -> None:
        """
        Step the sampler to the next checkpoint.
        Is called when a new model checkpoint has been created and episodes were saved.
        """

        # check if the database experiment has an updated checkpoint list, set episodes just from the new checkpoint(s)..so ignore the old ones
        if updated_experiment.checkpoint_list != self.exp_checkpoint_list:

            # get the new checkpoint list, not already in the self.exp checkpoint list
            if online_sampling:
                new_checkpoints = list(set(updated_experiment.checkpoint_list) - set(self.exp_checkpoint_list))
            else:
                new_checkpoints = updated_experiment.checkpoint_list  # sample from all checkpoints if not online sampling
            self.exp_checkpoint_list = updated_experiment.checkpoint_list
            env_id = self.env.registration_id or self.env.env_name

            # get the new episodes from the new checkpoint(s)
            for checkpoint in new_checkpoints:
                self.episode_buffer.extend(self._collect_episodes_for_checkpoint(env_id, checkpoint))
            self.episode_buffer = sorted(
                self.episode_buffer,
                key=lambda x: (x.checkpoint_step, x.start_id, x.episode_num),
            )
            self.episode_count = len(self.episode_buffer)
            if self.episode_count > self.max_episode_count:
                self.episode_buffer = self.episode_buffer[: self.max_episode_count]

            self.episode_pointer = 0
            self.exp = updated_experiment  # update the experiment object with the new one, so next time we can get the new checkpoint list

    def get_full_episode_list(self) -> list[EpisodeID]:
        """
        Return the full episode list
        :return: The full episode list
        """
        return self.episode_buffer

    def set_config(self, **kwargs) -> None:
        """
        Set the configuration of the sampler
        :param kwargs: The configuration parameters
        :return: None
        """
        for key, value in kwargs.items():
            if key == "max_episode_count":
                self.max_episode_count = value
            elif key == "sampler_type":
                self.sampler_type = value
            elif key == "sample_model":
                self.sample_model = value
            else:
                raise Exception(f"Invalid key {key} for sampler config")

    def reset(self) -> None:
        """
        Reset the sampler with the current configuration
        :return: None
        """
        if self.sampler_type == SamplerType.sequential:
            self.episode_pointer = 0

        if self.sample_model is not None:
            self.sample_model.reset()

    def sample(self, batch_size: int = 1) -> list[EpisodeID]:
        """
        Return a list of episodes. If batch_size is -1, return all episodes in random order
        :param batch_size: The batch size to sample
        :return: The list of episodes of length batch_size
        """

        if batch_size == -1:
            return [self.episode_buffer[i] for i in np.random.permutation(len(self.episode_buffer))]

        if self.sampler_type == SamplerType.sequential:
            sampled_batch = self.episode_buffer[self.episode_pointer : self.episode_pointer + batch_size]
            self.episode_pointer += batch_size
        elif self.sampler_type == SamplerType.random:
            sampled_batch = np.random.choice(self.episode_buffer, batch_size)
        elif self.sampler_type == SamplerType.model_based:
            sampled_batch = self.sample_model.sample(self.episode_buffer, batch_size)
        else:
            raise Exception("Invalid sampler type")
        return sampled_batch

    def configure_sampler(self, **kwargs) -> None:
        """
        Configure the sampler
        :param kwargs: The configuration parameters
        :return: None
        """
        self.sampler_type = kwargs.get("sampler_type", SamplerType.sequential)
        self.sample_model = kwargs.get("sample_model", None)
        self.max_episode_count = kwargs.get("max_episode_count", 1000)
        self.episode_pointer = kwargs.get("episode_pointer", 0)
