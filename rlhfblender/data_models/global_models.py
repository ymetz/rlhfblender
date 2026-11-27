import re
import numpy as np

# for eval() we might have to import numpy, add ignore for linting
from pydantic import BaseModel, field_validator


def _sanitize_for_pydantic(value):
    """Recursively convert NumPy scalars/arrays from `eval()` into pure Python types."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return [_sanitize_for_pydantic(v) for v in value.tolist()]
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            sk = _sanitize_for_pydantic(k)
            sv = _sanitize_for_pydantic(v)
            if sk == "label" and isinstance(sv, str) and "np." in sv:
                sv = re.sub(r"np\.(?:int|float|uint)\d*\(([^)]+)\)", r"\1", sv)
            out[sk] = sv
        return out
    if isinstance(value, list):
        return [_sanitize_for_pydantic(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_sanitize_for_pydantic(v) for v in value)
    return value

"""
    Main Data Models
    All data models should be defined here
    Functions/Data Tables are defined for these data models

"""


class Project(BaseModel):
    id: int = -1  # Is autofilled in database
    project_name: str = ""
    created_timestamp: int = -1
    project_path: str = ""
    project_description: str = ""
    project_tags: list = []
    project_environments: list = []
    project_datasets: list = []
    project_experiments: list = []
    wandb_entity: str = ""

    @field_validator(
        "project_tags",
        "project_environments",
        "project_datasets",
        "project_experiments",
        mode="before",
    )
    def process_(cls, in_list):
        if isinstance(in_list, list):
            return in_list
        return eval(in_list)


class Experiment(BaseModel):
    id: int = -1  # Is autofilled in database
    exp_name: str = ""
    created_timestamp: int = -1
    run_timestamp: int = -1
    last_modified: int = -1
    pid: int = -1
    status: list[str] = []
    env_id: str = "Cartpole-v1"
    environment_config: dict = {}
    demo_gen_environment_config: dict = {}
    framework: str = ""
    path: str = ""
    algorithm: str = ""
    hyperparams: dict = {}
    num_timesteps: int = -1
    checkpoint_frequency: int = -1
    checkpoint_list: list = []
    episodes_per_eval: int = -1
    parallel_envs: int = -1
    observation_space_info: dict | str = ""
    action_space_info: dict | str = ""
    exp_tags: list = []
    exp_comment: str = ""
    wandb_tracking: bool = False
    device: str = "auto"
    trained_agent_path: str = ""
    seed: int = 0

    @field_validator(
        "status",
        "checkpoint_list",
        "exp_tags",
        "environment_config",
        "demo_gen_environment_config",
        "hyperparams",
        mode="before",
    )
    def process_(cls, in_value):
        if isinstance(in_value, list | dict):
            return _sanitize_for_pydantic(in_value)
        return _sanitize_for_pydantic(eval(in_value, {"np": np}))


class Environment(BaseModel):
    id: int = -1  # Is autofilled in database
    env_name: str = ""
    registered: int = 0
    registration_id: str = ""
    observation_space_info: dict | str = ""
    action_space_info: dict | str = ""
    has_state_loading: int = 0
    description: str = ""
    tags: list = []
    gym_entry_point: str = ""
    additional_gym_packages: list[str] = []

    @field_validator(
        "tags",
        "additional_gym_packages",
        "observation_space_info",
        "action_space_info",
        mode="before",
    )
    def process_(cls, in_value):
        if isinstance(in_value, list | dict):
            return _sanitize_for_pydantic(in_value)
        if in_value == "":
            return ""
        return _sanitize_for_pydantic(eval(in_value, {"np": np}))


class Dataset(BaseModel):
    id: int = -1  # Is autofilled in database
    dataset_name: str = ""
    created_timestamp: int = -1
    dataset_path: str = ""
    dataset_description: str = ""
    dataset_tags: list = []
    dataset_environment: str = ""

    @field_validator("dataset_tags", mode="before")
    def process_(cls, in_list):
        if isinstance(in_list, list):
            return in_list
        return eval(in_list)


class TrackingItem(BaseModel):
    id: int = -1  # Is autofilled in database
    tracking_id: int = -1
    exp_id: int = -1
    exp_name: str = ""
    env_id: str = ""
    env_name: str = ""
    step_value: int = -1
    obs: str = ""
    is_image: int = 0
    has_state: int = 0
    state: str = ""
    dataset_sample_index: int = -1
    interpret_obs_as_state: int = 0


class EvaluationConfig(BaseModel):
    id: int = -1  # Is autofilled in database
    eval_name: str = ""
    exp_id: int = -1
    eval_config: dict = {}
    eval_tags: list = []
    eval_comment: str = ""
    eval_timestamp: int = -1

    @field_validator("eval_tags", mode="before")
    def process_(cls, in_list):
        if isinstance(in_list, list):
            return in_list
        return eval(in_list)


class RecordedEpisodes(BaseModel):
    env_id: str = ""
    obs: list = []
    rewards: list = []
    dones: list = []
    infos: list = []
    actions: list = []
    renders: list = []
    features: list = []
    probs: list = []
    episode_rewards: list = []
    episode_lengths: list = []
    env_space_info: dict = {}
    additional_metrics: dict = {}


class AggregatedRecordedEpisodes(BaseModel):
    episode_rewards: list = []
    episode_lengths: list = []
    additional_metrics: list = []


class EpisodeID(BaseModel):
    """
    Identifies one rollout in the benchmark hierarchy:
    Experiment (benchmark_id) -> Checkpoint (checkpoint_step) -> Starting Position (start_id) -> Rollout (episode_num).
    """

    env_name: str = ""  # e.g.: BreakoutNoFrameskip-v4
    benchmark_type: str = ""  # e.g.: trained
    benchmark_id: int = -1  # e.g.: 1
    checkpoint_step: int = -1  # e.g.: 1000000
    start_id: int = 0  # e.g.: 0..K-1 starting state / prompt index
    episode_num: int = -1  # e.g.: 0..L-1 rollout index within starting position
    start_label: str = ""  # optional human-readable label for starting position/prompt
