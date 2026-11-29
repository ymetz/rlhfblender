import argparse
import glob
import importlib
import os
from copy import deepcopy
from typing import Any, Callable, Dict, List, Optional, Tuple, Type, Union

import gymnasium as gym
import numpy as np
import stable_baselines3 as sb3  # noqa: F401
import torch as th  # noqa: F401
import yaml
from gymnasium import spaces
from gymnasium.wrappers import TimeLimit
from sb3_contrib import ARS, QRDQN, TQC, TRPO, RecurrentPPO
from stable_baselines3 import A2C, DDPG, DQN, PPO, SAC, TD3
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.sb2_compat.rmsprop_tf_like import (
    RMSpropTFLike,
)  # noqa: F401
from stable_baselines3.common.vec_env import (
    DummyVecEnv,
    SubprocVecEnv,
    VecEnv,
    VecFrameStack,
    VecNormalize,
)

# For custom activation fn
from torch import nn as nn

ALGOS: Dict[str, Type[BaseAlgorithm]] = {
    "a2c": A2C,
    "ddpg": DDPG,
    "dqn": DQN,
    "ppo": PPO,
    "sac": SAC,
    "td3": TD3,
    # SB3 Contrib,
    "ars": ARS,
    "qrdqn": QRDQN,
    "tqc": TQC,
    "trpo": TRPO,
    "ppo_lstm": RecurrentPPO,
}


def flatten_dict_observations(env: gym.Env) -> gym.Env:
    assert isinstance(env.observation_space, spaces.Dict)
    return gym.wrappers.FlattenObservation(env)


class EnvironmentName(str):
    """
    A name of an environment. Slashes are replaced by dashes so the name can be used
    for construction file paths and URLs without accidentally introducing hierarchy.
    """

    def __new__(cls, gym_id: str):
        normalized_str = gym_id.replace("/", "-")
        if ":" in normalized_str:
            split_by_colon = normalized_str.split(":")
            if len(split_by_colon) == 2:
                # split by colon and take the first part
                normalized_str = split_by_colon[1]
            else:
                raise ValueError(
                    f"Environment name {gym_id} contains more than one colon!"
                )
        normalized_name = super().__new__(cls, normalized_str)
        normalized_name._gym_id = gym_id
        return normalized_name

    @property
    def gym_id(self):
        """
        The gym id corresponding to the environment name.

        This is the value to be passed to `gym.make`
        """
        return self._gym_id


class ModelName(str):
    """
    A name of a model. Derived from the used algorithm and the environment that has been
    trained on. Since a normalized environment name is used, it is safe to construct
    file paths and URLs from the model name.
    """

    def __new__(cls, algo_name: str, environment_name: EnvironmentName):
        return super().__new__(cls, f"{algo_name}-{environment_name}")

    @property
    def filename(self):
        """
        The filename under which the model is stored

        when saving it using `model.save(model_name)`
        """
        return f"{self}.zip"


def get_wrapper_class(hyperparams: Dict[str, Any], key: str = "env_wrapper") -> Optional[Callable[[gym.Env], gym.Env]]:
    """
    Get one or more Gym environment wrapper class specified as a hyper parameter
    "env_wrapper".
    Works also for VecEnvWrapper with the key "vec_env_wrapper".

    e.g.
    env_wrapper: gym_minigrid.wrappers.FlatObsWrapper

    for multiple, specify a list:

    env_wrapper:
        - train_baselines.wrappers.PlotActionWrapper
        - train_baselines.wrappers.TimeFeatureWrapper


    :param hyperparams:
    :return: maybe a callable to wrap the environment
        with one or multiple gym.Wrapper
    """

    def get_module_name(wrapper_name):
        return ".".join(wrapper_name.split(".")[:-1])

    def get_class_name(wrapper_name):
        return wrapper_name.split(".")[-1]

    if key in hyperparams.keys():
        wrapper_name = hyperparams.get(key)

        if wrapper_name is None:
            return None

        if not isinstance(wrapper_name, list):
            wrapper_names = [wrapper_name]
        else:
            wrapper_names = wrapper_name

        wrapper_classes = []
        wrapper_kwargs = []
        # Handle multiple wrappers
        for wrapper_name in wrapper_names:
            # Handle keyword arguments
            if isinstance(wrapper_name, dict):
                assert len(wrapper_name) == 1, (
                    "You have an error in the formatting "
                    f"of your YAML file near {wrapper_name}. "
                    "You should check the indentation."
                )
                wrapper_dict = wrapper_name
                wrapper_name = next(iter(wrapper_dict.keys()))
                kwargs = wrapper_dict[wrapper_name]
            else:
                kwargs = {}
            wrapper_module = importlib.import_module(get_module_name(wrapper_name))
            wrapper_class = getattr(wrapper_module, get_class_name(wrapper_name))
            wrapper_classes.append(wrapper_class)
            wrapper_kwargs.append(kwargs)

        def wrap_env(env: gym.Env) -> gym.Env:
            """
            :param env:
            :return:
            """
            for wrapper_class, kwargs in zip(wrapper_classes, wrapper_kwargs):
                env = wrapper_class(env, **kwargs)
            return env

        return wrap_env
    else:
        return None


def get_class_by_name(name: str) -> Type:
    """
    Imports and returns a class given the name, e.g. passing
    'stable_baselines3.common.callbacks.CheckpointCallback' returns the
    CheckpointCallback class.

    :param name:
    :return:
    """

    def get_module_name(name: str) -> str:
        return ".".join(name.split(".")[:-1])

    def get_class_name(name: str) -> str:
        return name.split(".")[-1]

    module = importlib.import_module(get_module_name(name))
    return getattr(module, get_class_name(name))


def get_callback_list(hyperparams: Dict[str, Any]) -> List[BaseCallback]:
    """
    Get one or more Callback class specified as a hyper-parameter
    "callback".
    e.g.
    callback: stable_baselines3.common.callbacks.CheckpointCallback

    for multiple, specify a list:

    callback:
        - train_baselines.callbacks.PlotActionWrapper
        - stable_baselines3.common.callbacks.CheckpointCallback

    :param hyperparams:
    :return:
    """

    callbacks: List[BaseCallback] = []

    if "callback" in hyperparams.keys():
        callback_name = hyperparams.get("callback")

        if callback_name is None:
            return callbacks

        if not isinstance(callback_name, list):
            callback_names = [callback_name]
        else:
            callback_names = callback_name

        # Handle multiple wrappers
        for callback_name in callback_names:
            # Handle keyword arguments
            if isinstance(callback_name, dict):
                assert len(callback_name) == 1, (
                    "You have an error in the formatting "
                    f"of your YAML file near {callback_name}. "
                    "You should check the indentation."
                )
                callback_dict = callback_name
                callback_name = next(iter(callback_dict.keys()))
                kwargs = callback_dict[callback_name]
            else:
                kwargs = {}

            callback_class = get_class_by_name(callback_name)
            callbacks.append(callback_class(**kwargs))

    return callbacks


def create_test_env(
    env_id: str,
    n_envs: int = 1,
    stats_path: Optional[str] = None,
    seed: int = 0,
    log_dir: Optional[str] = None,
    should_render: bool = True,
    hyperparams: Optional[Dict[str, Any]] = None,
    env_kwargs: Optional[Dict[str, Any]] = None,
) -> VecEnv:
    """
    Create environment for testing a trained agent

    :param env_id:
    :param n_envs: number of processes
    :param stats_path: path to folder containing saved running averaged
    :param seed: Seed for random number generator
    :param log_dir: Where to log rewards
    :param should_render: For Pybullet env, display the GUI
    :param hyperparams: Additional hyperparams (ex: n_stack)
    :param env_kwargs: Optional keyword argument to pass to the env constructor
    :return:
    """
    # Create the environment and wrap it if necessary
    assert hyperparams is not None
    env_wrapper = get_wrapper_class(hyperparams)

    hyperparams = {} if hyperparams is None else hyperparams

    if "env_wrapper" in hyperparams.keys():
        del hyperparams["env_wrapper"]

    vec_env_kwargs: Dict[str, Any] = {}
    # Avoid potential shared memory issue
    vec_env_cls = SubprocVecEnv if n_envs > 1 else DummyVecEnv

    # Fix for gym 0.26, to keep old behavior
    env_kwargs = env_kwargs or {}
    env_kwargs = deepcopy(env_kwargs)
    if "render_mode" not in env_kwargs and should_render:
        env_kwargs.update(render_mode="human")

    spec = gym.spec(env_id)

    # Define make_env here, so it works with subprocesses
    # when the registry was modified with `--gym-packages`
    # See https://github.com/HumanCompatibleAI/imitation/pull/160
    def make_env(**kwargs) -> gym.Env:
        return spec.make(**kwargs)

    env = make_vec_env(
        make_env,
        n_envs=n_envs,
        monitor_dir=log_dir,
        seed=seed,
        wrapper_class=env_wrapper,
        env_kwargs=env_kwargs,
        vec_env_cls=vec_env_cls,  # type: ignore[arg-type]
        vec_env_kwargs=vec_env_kwargs,
    )

    if "vec_env_wrapper" in hyperparams.keys():
        vec_env_wrapper = get_wrapper_class(hyperparams, "vec_env_wrapper")
        assert vec_env_wrapper is not None
        env = vec_env_wrapper(env)  # type: ignore[assignment, arg-type]
        del hyperparams["vec_env_wrapper"]

    # Load saved stats for normalizing input and rewards
    # And optionally stack frames
    if stats_path is not None:
        if hyperparams["normalize"]:
            print("Loading running average")
            print(f"with params: {hyperparams['normalize_kwargs']}")
            path_ = os.path.join(stats_path, "vecnormalize.pkl")
            if os.path.exists(path_):
                env = VecNormalize.load(path_, env)
                # Deactivate training and reward normalization
                env.training = False
                env.norm_reward = False
            else:
                raise ValueError(f"VecNormalize stats {path_} not found")

        n_stack = hyperparams.get("frame_stack", 0)
        if n_stack > 0:
            print(f"Stacking {n_stack} frames")
            env = VecFrameStack(env, n_stack)
    return env


def linear_schedule(initial_value: Union[float, str]) -> Callable[[float], float]:
    """
    Linear learning rate schedule.

    :param initial_value: (float or str)
    :return: (function)
    """
    # Force conversion to float
    initial_value_ = float(initial_value)

    def func(progress_remaining: float) -> float:
        """
        Progress will decrease from 1 (beginning) to 0
        :param progress_remaining: (float)
        :return: (float)
        """
        return progress_remaining * initial_value_

    return func


def get_trained_models(log_folder: str) -> Dict[str, Tuple[str, str]]:
    """
    :param log_folder: Root log folder
    :return: Dict representing the trained agents
    """
    trained_models = {}
    for algo in os.listdir(log_folder):
        if not os.path.isdir(os.path.join(log_folder, algo)):
            continue
        for model_folder in os.listdir(os.path.join(log_folder, algo)):
            args_files = glob.glob(os.path.join(log_folder, algo, model_folder, "*/args.yml"))
            if len(args_files) != 1:
                continue  # we expect only one sub-folder with an args.yml file
            with open(args_files[0]) as fh:
                env_id = yaml.load(fh, Loader=yaml.UnsafeLoader)["env"]

            model_name = ModelName(algo, EnvironmentName(env_id))
            trained_models[model_name] = (algo, env_id)
    return trained_models

def get_latest_run_id(log_path: str, env_name: EnvironmentName) -> int:
    """
    Returns the latest run number for the given log name and log path,
    by finding the greatest number in the directories.

    :param log_path: path to log folder
    :param env_name:
    :return: latest run number
    """
    max_run_id = 0
    for path in glob.glob(os.path.join(log_path, env_name + "_[0-9]*")):
        run_id = path.split("_")[-1]
        path_without_run_id = path[: -len(run_id) - 1]
        if path_without_run_id.endswith(env_name) and run_id.isdigit() and int(run_id) > max_run_id:
            max_run_id = int(run_id)
    return max_run_id


def get_saved_hyperparams(
    stats_path: str,
    norm_reward: bool = False,
    test_mode: bool = False,
) -> Tuple[Dict[str, Any], Optional[str]]:
    """
    Retrieve saved hyperparameters given a path.
    Return empty dict and None if the path is not valid.

    :param stats_path:
    :param norm_reward:
    :param test_mode:
    :return:
    """
    hyperparams: Dict[str, Any] = {}
    if not os.path.isdir(stats_path):
        return hyperparams, None
    else:
        config_file = os.path.join(stats_path, "config.yml")
        if os.path.isfile(config_file):
            # Load saved hyperparameters
            with open(os.path.join(stats_path, "config.yml")) as f:
                hyperparams = yaml.load(f, Loader=yaml.UnsafeLoader)
            hyperparams["normalize"] = hyperparams.get("normalize", False)
        else:
            obs_rms_path = os.path.join(stats_path, "obs_rms.pkl")
            hyperparams["normalize"] = os.path.isfile(obs_rms_path)

        # Load normalization params
        if hyperparams["normalize"]:
            if isinstance(hyperparams["normalize"], str):
                normalize_kwargs = eval(hyperparams["normalize"])
                if test_mode:
                    normalize_kwargs["norm_reward"] = norm_reward
            else:
                normalize_kwargs = {
                    "norm_obs": hyperparams["normalize"],
                    "norm_reward": norm_reward,
                }
            hyperparams["normalize_kwargs"] = normalize_kwargs
    return hyperparams, stats_path


class StoreDict(argparse.Action):
    """
    Custom argparse action for storing dict.

    In: args1:0.0 args2:"dict(a=1)"
    Out: {'args1': 0.0, arg2: dict(a=1)}
    """

    def __init__(self, option_strings, dest, nargs=None, **kwargs):
        self._nargs = nargs
        super().__init__(option_strings, dest, nargs=nargs, **kwargs)

    def __call__(self, parser, namespace, values, option_string=None):
        arg_dict = {}
        for arguments in values:
            key = arguments.split(":")[0]
            value = ":".join(arguments.split(":")[1:])
            # Evaluate the string as python code
            arg_dict[key] = eval(value)
        setattr(namespace, self.dest, arg_dict)


def get_model_path(
    exp_id: int,
    folder: str,
    algo: str,
    env_name: EnvironmentName,
    load_best: bool = False,
    load_checkpoint: Optional[str] = None,
    load_last_checkpoint: bool = False,
) -> Tuple[str, str, str]:
    if exp_id == 0:
        exp_id = get_latest_run_id(os.path.join(folder, algo), env_name)
        print(f"Loading latest experiment, id={exp_id}")
    # Sanity checks
    if exp_id > 0:
        log_path = os.path.join(folder, algo, f"{env_name}_{exp_id}")
    else:
        log_path = os.path.join(folder, algo)

    assert os.path.isdir(log_path), f"The {log_path} folder was not found"

    model_name = ModelName(algo, env_name)

    if load_best:
        model_path = os.path.join(log_path, "best_model.zip")
        name_prefix = f"best-model-{model_name}"
    elif load_checkpoint is not None:
        model_path = os.path.join(log_path, f"rl_model_{load_checkpoint}_steps.zip")
        name_prefix = f"checkpoint-{load_checkpoint}-{model_name}"
    elif load_last_checkpoint:
        checkpoints = glob.glob(os.path.join(log_path, "rl_model_*_steps.zip"))
        if len(checkpoints) == 0:
            raise ValueError(f"No checkpoint found for {algo} on {env_name}, path: {log_path}")

        def step_count(checkpoint_path: str) -> int:
            # path follow the pattern "rl_model_*_steps.zip", we count from the back to ignore any other _ in the path
            return int(checkpoint_path.split("_")[-2])

        checkpoints = sorted(checkpoints, key=step_count)
        model_path = checkpoints[-1]
        name_prefix = f"checkpoint-{step_count(model_path)}-{model_name}"
    else:
        # Default: load latest model
        model_path = os.path.join(log_path, f"{env_name}.zip")
        name_prefix = f"final-model-{model_name}"

    found = os.path.isfile(model_path)
    if not found:
        raise ValueError(f"No model found for {algo} on {env_name}, path: {model_path}")

    return name_prefix, model_path, log_path


# ======= Metaworld compabtability ========
def _batched_subproc_worker(remote, parent_remote, env_fn_wrappers) -> None:
    parent_remote.close()
    envs = [fn.var() for fn in env_fn_wrappers]
    n = len(envs)
    obs_buf = np.zeros((n, *envs[0].observation_space.shape), dtype=envs[0].observation_space.dtype)
    rew_buf = np.zeros(n, dtype=np.float32)
    done_buf = np.zeros(n, dtype=bool)
    try:
        while True:
            cmd, data = remote.recv()
            if cmd == "step":
                infos = []
                for i, env in enumerate(envs):
                    obs, rew, term, trunc, info = env.step(data[i])
                    done = bool(term or trunc)
                    if done:
                        info["terminal_observation"] = obs
                        obs, _ = env.reset()
                    obs_buf[i] = obs
                    rew_buf[i] = rew
                    done_buf[i] = done
                    infos.append(info if (done or "episode" in info) else {"success": info.get("success", 0.0)})
                remote.send((obs_buf, rew_buf, done_buf, infos))
            elif cmd == "reset":
                for i, env in enumerate(envs):
                    obs, _ = env.reset()
                    obs_buf[i] = obs
                remote.send(obs_buf)
            elif cmd == "close":
                for env in envs:
                    env.close()
                remote.close()
                break
            elif cmd == "get_attr":
                remote.send([getattr(env, data) for env in envs])
            elif cmd == "set_attr":
                attr_name, value = data
                for env in envs:
                    setattr(env, attr_name, value)
                remote.send(None)
            elif cmd == "env_method":
                method_name, method_args, method_kwargs = data
                remote.send([getattr(env, method_name)(*method_args, **method_kwargs) for env in envs])
            elif cmd == "env_is_wrapped":
                from stable_baselines3.common.env_util import is_wrapped

                remote.send([is_wrapped(env, data) for env in envs])
    except EOFError:
        pass


def default_vec_workers() -> int:
    """Return a memory- and cgroup-safe worker count for BatchedSubprocVecEnv."""
    env_val = os.environ.get("RLHFBLENDER_VEC_WORKERS")
    if env_val is not None and env_val != "":
        try:
            return max(0, int(env_val))
        except ValueError:
            pass
    # Check Linux cgroup v2 / v1 memory limit
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            with open(path) as f:
                raw = f.read().strip()
            if raw and raw != "max":
                limit_bytes = int(raw)
                if 0 < limit_bytes <= (6 << 30):  # <= 6 GiB container
                    return 2
        except Exception:
            continue
    # Check Linux cgroup v2 / v1 CPU quota
    cpus = os.cpu_count() or 2
    try:
        with open("/sys/fs/cgroup/cpu.max") as f:
            parts = f.read().strip().split()
            if len(parts) == 2 and parts[0] != "max":
                q, p = int(parts[0]), int(parts[1])
                if q > 0 and p > 0:
                    cpus = min(cpus, max(1, q // p))
    except Exception:
        pass
    return max(1, min(8, cpus - 1 if cpus <= 4 else cpus - 2))


class BatchedSubprocVecEnv(VecEnv):
    """PufferLib-inspired VecEnv where K worker processes each step M environments sequentially,
    reducing OS pipe IPC and context-switching overhead by a factor of M.
    """

    def __init__(self, env_fns: List[Callable[[], gym.Env]], n_workers: int = 8):
        import multiprocessing as mp
        from stable_baselines3.common.vec_env.base_vec_env import CloudpickleWrapper

        n_envs = len(env_fns)
        self.n_workers = max(1, min(n_workers, n_envs))
        while n_envs % self.n_workers != 0 and self.n_workers > 1:
            self.n_workers -= 1
        self.envs_per_worker = n_envs // self.n_workers

        dummy = env_fns[0]()
        obs_space = dummy.observation_space
        act_space = dummy.action_space
        dummy.close()
        super().__init__(n_envs, obs_space, act_space)

        ctx = mp.get_context("spawn")
        self.remotes, self.work_remotes = zip(*[ctx.Pipe() for _ in range(self.n_workers)])
        self.processes = []
        for w_idx, (work_remote, remote) in enumerate(zip(self.work_remotes, self.remotes)):
            chunk = env_fns[w_idx * self.envs_per_worker : (w_idx + 1) * self.envs_per_worker]
            args = (work_remote, remote, [CloudpickleWrapper(fn) for fn in chunk])
            proc = ctx.Process(target=_batched_subproc_worker, args=args, daemon=True)
            proc.start()
            self.processes.append(proc)
            work_remote.close()

    def step_async(self, actions: np.ndarray) -> None:
        chunks = np.asarray(actions).reshape(self.n_workers, self.envs_per_worker, *actions.shape[1:])
        for remote, chunk in zip(self.remotes, chunks):
            remote.send(("step", chunk))

    def step_wait(self):
        results = [remote.recv() for remote in self.remotes]
        obs, rews, dones, infos_nested = zip(*results)
        infos = [info for chunk in infos_nested for info in chunk]
        return np.concatenate(obs, axis=0), np.concatenate(rews, axis=0), np.concatenate(dones, axis=0), infos

    def reset(self):
        for remote in self.remotes:
            remote.send(("reset", None))
        obs = [remote.recv() for remote in self.remotes]
        return np.concatenate(obs, axis=0)

    def close(self) -> None:
        if getattr(self, "closed", False):
            return
        for remote in self.remotes:
            try:
                remote.send(("close", None))
            except Exception:
                pass
        for proc in self.processes:
            proc.join(timeout=5)
        self.closed = True

    def get_attr(self, attr_name: str, indices=None) -> List[Any]:
        for remote in self.remotes:
            remote.send(("get_attr", attr_name))
        flat = [item for remote in self.remotes for item in remote.recv()]
        return [flat[i] for i in self._get_indices(indices)]

    def set_attr(self, attr_name: str, value: Any, indices=None) -> None:
        for remote in self.remotes:
            remote.send(("set_attr", (attr_name, value)))
        for remote in self.remotes:
            remote.recv()

    def env_method(self, method_name: str, *method_args, indices=None, **method_kwargs) -> List[Any]:
        for remote in self.remotes:
            remote.send(("env_method", (method_name, method_args, method_kwargs)))
        flat = [item for remote in self.remotes for item in remote.recv()]
        return [flat[i] for i in self._get_indices(indices)]

    def env_is_wrapped(self, wrapper_class: Type[gym.Wrapper], indices=None) -> List[bool]:
        for remote in self.remotes:
            remote.send(("env_is_wrapped", wrapper_class))
        flat = [item for remote in self.remotes for item in remote.recv()]
        return [flat[i] for i in self._get_indices(indices)]


def make_vec_metaworld_env(
    env_id: str,
    n_envs: int = 1,
    reward_thres: float = 0.5,
    seed: Optional[int] = None,
    start_index: int = 0,
    monitor_dir: Optional[str] = None,
    wrapper_class: Optional[Callable[[gym.Env], gym.Env]] = None,
    env_kwargs: Optional[Dict[str, Any]] = None,
    vec_env_cls: Optional[Type[Union[DummyVecEnv, SubprocVecEnv]]] = None,
    vec_env_kwargs: Optional[Dict[str, Any]] = None,
    monitor_kwargs: Optional[Dict[str, Any]] = None,
    fast_rlhf: bool = False,
) -> VecEnv:
    """
    Create a wrapped, monitored ``VecEnv``.
    By default it uses a ``DummyVecEnv`` which is usually faster
    than a ``SubprocVecEnv``.

    :param env_id: the environment ID or the environment class
    :param n_envs: the number of environments you wish to have in parallel
    :param seed: the initial seed for the random number generator
    :param start_index: start rank index
    :param monitor_dir: Path to a folder where the monitor files will be saved.
        If None, no file will be written, however, the env will still be wrapped
        in a Monitor wrapper to provide additional information about training.
    :param wrapper_class: Additional wrapper to use on the environment.
        This can also be a function with single argument that wraps the environment in many things.
    :param env_kwargs: Optional keyword argument to pass to the env constructor
    :param vec_env_cls: A custom ``VecEnv`` class constructor. Default: None.
    :param vec_env_kwargs: Keyword arguments to pass to the ``VecEnv`` class constructor.
    :param monitor_kwargs: Keyword arguments to pass to the ``Monitor`` class constructor.
    :param fast_rlhf: When True (RLHF training where a learned reward wrapper replaces the env
        reward), skip MetaWorld's expensive ground-truth shaped reward calculation and compute
        only ``info['success']``.
    :return: The wrapped environment
    """
    from train_baselines.wrappers import MetaWorldMonitor

    env_kwargs = {"disable_env_checker": True, **(env_kwargs or {})}
    vec_env_kwargs = {} if vec_env_kwargs is None else vec_env_kwargs
    monitor_kwargs = {} if monitor_kwargs is None else monitor_kwargs

    def make_env(rank):
        def _init():
            # Importing metaworld registers the "Meta-World/*" env ids. This is needed inside
            # SubprocVecEnv workers, which do not inherit the registry of the parent process.
            import metaworld  # noqa: F401

            env_seed = (seed + rank) if seed is not None else None
            print("METAWORLD SEED:", env_seed, rank)
            env = gym.make("Meta-World/MT1", env_name=env_id, seed=env_seed, **env_kwargs)
            if env_seed is not None:
                env.action_space.seed(env_seed)
            if fast_rlhf and hasattr(env.unwrapped, "_target_pos") and os.environ.get("RLHFBLENDER_FAST_MW_EVAL", "1") != "0":
                unwrapped = env.unwrapped

                def _fast_evaluate_state(obs, action, _u=unwrapped):
                    target_to_obj = float(np.linalg.norm(obs[4:7] - _u._target_pos))
                    return 0.0, {"success": float(target_to_obj <= 0.05)}

                unwrapped.evaluate_state = _fast_evaluate_state
            # Wrap the env in a Monitor wrapper
            # to have additional training information
            monitor_path = os.path.join(monitor_dir, str(rank)) if monitor_dir is not None else None
            # Create the monitor folder if needed
            if monitor_path is not None:
                os.makedirs(monitor_dir, exist_ok=True)

            env = MetaWorldMonitor(env, filename=monitor_path, **monitor_kwargs)

            # Optionally, wrap the environment with the provided wrapper
            if wrapper_class is not None:
                env = wrapper_class(env)
            return env

        return _init

    # No custom VecEnv is passed
    if vec_env_cls is None:
        # Default: use a DummyVecEnv
        vec_env_cls = DummyVecEnv

    env_fns = [make_env(i + start_index) for i in range(n_envs)]
    n_workers = default_vec_workers()
    if vec_env_cls is SubprocVecEnv and n_workers > 0 and n_envs > n_workers:
        return BatchedSubprocVecEnv(env_fns, n_workers=n_workers)
    return vec_env_cls(env_fns, **vec_env_kwargs)
