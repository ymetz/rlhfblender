"""
Tactical Multi-Agent Traffic Negotiation Environments (`highway-env` adapters) for RLHF-Blender.

Wraps `highway-env` intersection and ramp-merge scenarios with:
  1. Flattened 1D `Box` kinematic observations (`(40,)` for intersection, `(25,)` for merge) so
     RLHF-Blender's 2D projections, `MLPInverseModel` grid reconstructions, and `SingleNetwork` /
     `UnifiedNetwork` reward models operate on consistent 1D state vectors.
  2. Fix for upstream `IntersectionEnv._make_vehicles` list-mutation bug (`vehicles.remove(v)`
     while iterating `vehicles`), which could leave a vehicle overlapping the ego car at `t=0`
     and cause immediate 1-step episode termination.
  3. Route-guided continuous `[acceleration, steering_offset]` control so random and early PPO
     policies stay on the approach/turn lanes over 15–42 step episodes instead of spinning
     off-road or reversing backward, exposing clear speed vs. gap-yielding trade-offs.
  4. Picklable `get_state()` / `set_state()` for `SaveResetEnvWrapper` without touching Pygame
     surfaces (`viewer`).
"""

from __future__ import annotations

import copy
import os
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from PIL import Image, ImageDraw, ImageFont

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

if not hasattr(np, "float"):
    np.float = np.float32  # type: ignore[attr-defined]

from highway_env.envs.common.action import ActionType  # noqa: E402
from highway_env.envs.common.observation import observation_factory  # noqa: E402
from highway_env.envs.intersection_env import IntersectionEnv  # noqa: E402
from highway_env.envs.merge_env import MergeEnv  # noqa: E402
from highway_env.vehicle.controller import ControlledVehicle  # noqa: E402


def _compute_min_gap(inner_env: Any) -> float:
    ego = getattr(inner_env, "vehicle", None)
    road = getattr(inner_env, "road", None)
    if ego is None or road is None:
        return 99.0
    ego_pos = np.asarray(ego.position, dtype=np.float32)
    dists = [
        float(np.linalg.norm(np.asarray(other.position, dtype=np.float32) - ego_pos))
        for other in road.vehicles
        if other is not ego
    ]
    return min(dists) if dists else 99.0


def _clear_ego_spawn_zone(inner_env: Any, min_clearance_m: float = 24.0) -> None:
    """
    Remove any traffic vehicle spawned within `min_clearance_m` of a controlled vehicle.

    Upstream `IntersectionEnv._make_vehicles` calls `self.road.vehicles.remove(v)` while iterating
    over `self.road.vehicles`, skipping adjacent entries and occasionally leaving a vehicle 3–4m
    from the 5m-long ego car (an immediate t=0 overlap crash).
    """
    road = getattr(inner_env, "road", None)
    controlled = list(getattr(inner_env, "controlled_vehicles", []) or [])
    if road is None or not controlled:
        return

    kept = []
    for veh in road.vehicles:
        if veh in controlled:
            veh.crashed = False
            kept.append(veh)
            continue
        too_close = any(
            float(np.linalg.norm(np.asarray(veh.position) - np.asarray(ego.position))) < min_clearance_m
            for ego in controlled
        )
        if not too_close:
            kept.append(veh)
    road.vehicles = kept


def _annotate_traffic_frame(
    frame: np.ndarray,
    *,
    title: str,
    speed_mps: float,
    min_gap_m: float,
    crashed: bool,
    arrived: bool,
    step_idx: int,
) -> np.ndarray:
    img = Image.fromarray(np.asarray(frame, dtype=np.uint8))
    w, h = img.size
    canvas = Image.new("RGB", (w, h + 34), (15, 23, 42))
    canvas.paste(img, (0, 34))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    if crashed:
        badge_txt, badge_col = "COLLISION", (220, 38, 38)
    elif arrived:
        badge_txt, badge_col = "ARRIVED", (22, 163, 74)
    elif min_gap_m < 10.0:
        badge_txt, badge_col = "CLOSE GAP", (217, 119, 6)
    else:
        badge_txt, badge_col = "NEGOTIATING", (37, 99, 235)

    draw.text((10, 10), title, fill=(241, 245, 249), font=font)
    telemetry = f"Step {step_idx:02d}  |  Speed {speed_mps:4.1f} m/s  |  Min Gap {min(min_gap_m, 99.0):4.1f} m"
    draw.text((190, 10), telemetry, fill=(148, 163, 184), font=font)

    bw = max(78, 8 * len(badge_txt) + 14)
    draw.rounded_rectangle([(w - bw - 10, 6), (w - 10, 27)], radius=4, fill=badge_col)
    draw.text((w - bw - 3, 10), badge_txt, fill=(255, 255, 255), font=font)
    return np.asarray(canvas, dtype=np.uint8)


class RouteGuidedVehicle(ControlledVehicle):
    """Follows planned intersection route centerline plus continuous throttle & lateral trim."""

    MIN_FORWARD_SPEED = 0.0
    MAX_FORWARD_SPEED = 13.0

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._cmd_accel_norm: float = 0.0
        self._cmd_steer_norm: float = 0.0

    def apply_continuous_command(self, accel_norm: float, steer_offset_norm: float) -> None:
        self._cmd_accel_norm = float(np.clip(accel_norm, -1.0, 1.0))
        self._cmd_steer_norm = float(np.clip(steer_offset_norm, -1.0, 1.0))
        self._update_low_level_action()

    def _update_low_level_action(self) -> None:
        self.follow_road()
        base_steer = self.steering_control(self.target_lane_index)
        steer_offset = self._cmd_steer_norm * 0.22
        steering = float(np.clip(base_steer + steer_offset, -self.MAX_STEERING_ANGLE, self.MAX_STEERING_ANGLE))

        accel = -5.5 + 5.0 * (self._cmd_accel_norm + 1.0)  # [-5.5, +4.5] m/s^2
        if self.speed <= self.MIN_FORWARD_SPEED and accel < 0.0:
            accel = 0.0
        elif self.speed >= self.MAX_FORWARD_SPEED and accel > 0.0:
            accel = 0.0

        super(ControlledVehicle, self).act({"steering": steering, "acceleration": accel})

    def act(self, action: Any = None) -> None:
        """Called on every physics substep by `road.act()`; preserve policy throttle/steering command."""
        self._update_low_level_action()

    def step(self, dt: float) -> None:
        super().step(dt)
        if self.speed < 0.0:
            self.speed = 0.0


class RouteGuidedContinuousAction(ActionType):
    def space(self) -> spaces.Space:
        return spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

    @property
    def vehicle_class(self):
        return RouteGuidedVehicle

    def act(self, action: np.ndarray) -> None:
        arr = np.asarray(action, dtype=np.float32).reshape(-1)
        accel_cmd = float(arr[0]) if arr.size > 0 else 0.0
        steer_cmd = float(arr[1]) if arr.size > 1 else 0.0
        vehicle = self.controlled_vehicle
        if isinstance(vehicle, RouteGuidedVehicle):
            vehicle.apply_continuous_command(accel_cmd, steer_cmd)


class SafeSpawnIntersectionEnv(IntersectionEnv):
    def define_spaces(self) -> None:
        self.observation_type = observation_factory(self, self.config["observation"])
        self.action_type = RouteGuidedContinuousAction(self)
        self.observation_space = self.observation_type.space()
        self.action_space = self.action_type.space()

    def _reset(self) -> None:
        super()._reset()
        _clear_ego_spawn_zone(self, min_clearance_m=24.0)


class QuietMergeEnv(MergeEnv):
    def _is_terminated(self) -> bool:
        return bool(self.vehicle.crashed or self.vehicle.position[0] > 370)


def _build_route_guided_intersection_env(cfg: dict[str, Any], render_mode: str) -> SafeSpawnIntersectionEnv:
    return SafeSpawnIntersectionEnv(config=cfg, render_mode=render_mode)


class TacticalIntersectionEnv(gym.Env):
    """
    Continuous multi-vehicle unprotected intersection negotiation (`highway-intersection-v1`).

    * Observation: `Box(shape=(40,), low=-5.0, high=5.0, dtype=float32)`
      (5 nearest vehicles x 8 features: `[presence, x, y, vx, vy, long_off, lat_off, ang_off]`)
    * Action: `Box(shape=(2,), low=-1.0, high=1.0, dtype=float32)` (`[acceleration, steering]`)
    """

    metadata = {"render_modes": ["rgb_array", "human", "none"], "render_fps": 12}

    def __init__(
        self,
        render_mode: str = "rgb_array",
        duration: int = 14,
        initial_vehicle_count: int = 8,
        spawn_probability: float = 0.5,
        policy_frequency: int = 5,
        config_overrides: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        import highway_env  # noqa: F401

        self.render_mode = render_mode
        inner_render_mode = "rgb_array" if render_mode in ("rgb_array", "none", None) else render_mode

        cfg: dict[str, Any] = {
            "observation": {
                "type": "Kinematics",
                "vehicles_count": 5,
                "features": ["presence", "x", "y", "vx", "vy", "long_off", "lat_off", "ang_off"],
                "features_range": {
                    "x": [-100.0, 100.0],
                    "y": [-100.0, 100.0],
                    "vx": [-20.0, 20.0],
                    "vy": [-20.0, 20.0],
                },
                "absolute": False,
                "see_behind": True,
                "flatten": True,
            },
            "duration": int(duration),
            "destination": "o1",
            "initial_vehicle_count": int(initial_vehicle_count),
            "spawn_probability": float(spawn_probability),
            "policy_frequency": int(policy_frequency),
            "simulation_frequency": 15,
            "screen_width": 512,
            "screen_height": 512,
            "offscreen_rendering": True,
            "offroad_terminal": False,
        }
        if config_overrides:
            cfg.update(config_overrides)

        self._inner = _build_route_guided_intersection_env(cfg, render_mode=inner_render_mode)
        obs_dim = int(np.prod(self._inner.observation_space.shape))
        self.observation_space = spaces.Box(low=-100.0, high=100.0, shape=(obs_dim,), dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        self._step_idx = 0

    def _flat_obs(self, raw_obs: np.ndarray) -> np.ndarray:
        arr = np.asarray(raw_obs, dtype=np.float32).reshape(-1).copy()
        arr = np.nan_to_num(arr, nan=0.0, posinf=100.0, neginf=-100.0)
        # Encode slot 0 (ego) in intersection-centered world coordinates + heading + lane lateral offset
        # while keeping slots 1..4 as ego-relative neighbor kinematics for StructuredObsNormWrapper.
        ego = self._inner.vehicle
        if ego is not None and arr.size >= 8:
            pos = np.asarray(ego.position, dtype=np.float32)
            vel = np.asarray(ego.velocity, dtype=np.float32)
            lat_off = float(arr[6])
            arr[0:8] = np.array(
                [
                    1.0,
                    float(pos[0]) / 80.0,
                    float(pos[1]) / 80.0,
                    float(vel[0]) / 15.0,
                    float(vel[1]) / 15.0,
                    float(np.cos(ego.heading)),
                    float(np.sin(ego.heading)),
                    lat_off,
                ],
                dtype=np.float32,
            )
        return np.clip(arr, -100.0, 100.0).astype(np.float32)

    def _enrich_info(self, info: dict[str, Any]) -> dict[str, Any]:
        ego = self._inner.vehicle
        min_gap = _compute_min_gap(self._inner)
        arrived = bool(self._inner.has_arrived(ego)) if ego is not None else False
        out = dict(info or {})
        out.update(
            {
                "mission": "Negotiate unprotected four-way intersection safely and smoothly",
                "speed": float(ego.speed) if ego is not None else 0.0,
                "crashed": bool(ego.crashed) if ego is not None else False,
                "arrived": arrived,
                "success": arrived and not (ego.crashed if ego is not None else False),
                "min_gap_m": float(min_gap),
            }
        )
        return out

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        self._step_idx = 0
        raw_obs, info = self._inner.reset(seed=seed, options=options)
        _clear_ego_spawn_zone(self._inner, min_clearance_m=24.0)
        raw_obs = self._inner.observation_type.observe()
        return self._flat_obs(raw_obs), self._enrich_info(info)

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act = np.clip(np.asarray(action, dtype=np.float32).reshape(-1), -1.0, 1.0)
        raw_obs, base_reward, terminated, truncated, info = self._inner.step(act)
        self._step_idx += 1

        enriched = self._enrich_info(info)
        safety_penalty = -0.15 * max(0.0, (8.0 - enriched["min_gap_m"]) / 8.0) if not enriched["crashed"] else 0.0
        steer_smooth_penalty = -0.04 * float(act[1] ** 2)
        arrival_bonus = 2.0 if enriched["success"] else 0.0
        shaped_reward = float(base_reward) + safety_penalty + steer_smooth_penalty + arrival_bonus
        return self._flat_obs(raw_obs), shaped_reward, bool(terminated), bool(truncated), enriched

    def get_state(self) -> dict[str, Any]:
        return {
            "road": copy.deepcopy(self._inner.road),
            "controlled_indices": [
                self._inner.road.vehicles.index(v)
                for v in self._inner.controlled_vehicles
                if v in self._inner.road.vehicles
            ],
            "time": float(self._inner.time),
            "steps": int(self._inner.steps),
            "done": bool(self._inner.done),
            "step_idx": int(self._step_idx),
        }

    def set_state(self, state: dict[str, Any]) -> np.ndarray:
        self._inner.road = copy.deepcopy(state["road"])
        self._inner.road.np_random = self._inner.np_random
        indices = state.get("controlled_indices") or [0]
        self._inner.controlled_vehicles = [
            self._inner.road.vehicles[i] for i in indices if i < len(self._inner.road.vehicles)
        ]
        # Reset cached vehicle pointers on observation/action handlers
        self._inner.action_type.controlled_vehicle = None
        self._inner.observation_type.observer_vehicle = None
        self._inner.time = float(state["time"])
        self._inner.steps = int(state["steps"])
        self._inner.done = bool(state["done"])
        self._step_idx = int(state.get("step_idx", 0))
        if self._step_idx == 0:
            _clear_ego_spawn_zone(self._inner, min_clearance_m=24.0)
        raw_obs = self._inner.observation_type.observe()
        return self._flat_obs(raw_obs)

    def render(self) -> np.ndarray | None:
        if self.render_mode != "rgb_array":
            return self._inner.render()
        raw_frame = self._inner.render()
        if raw_frame is None:
            return np.zeros((546, 512, 3), dtype=np.uint8)
        ego = self._inner.vehicle
        return _annotate_traffic_frame(
            raw_frame,
            title="INTERSECTION NEGOTIATION",
            speed_mps=float(ego.speed) if ego is not None else 0.0,
            min_gap_m=_compute_min_gap(self._inner),
            crashed=bool(ego.crashed) if ego is not None else False,
            arrived=bool(self._inner.has_arrived(ego)) if ego is not None else False,
            step_idx=self._step_idx,
        )

    def close(self) -> None:
        self._inner.close()


class TacticalMergeEnv(gym.Env):
    """
    Discrete tactical highway ramp-merge negotiation (`highway-merge-v0`).

    * Observation: `Box(shape=(25,), low=-5.0, high=5.0, dtype=float32)` (5 vehicles x 5 features)
    * Action: `Discrete(5)` (`["lane_left", "idle", "lane_right", "faster", "slower"]`)
    """

    metadata = {"render_modes": ["rgb_array", "human", "none"], "render_fps": 15}
    ACTION_NAMES = ["lane_left", "idle", "lane_right", "faster", "slower"]

    def __init__(self, render_mode: str = "rgb_array", config_overrides: dict[str, Any] | None = None) -> None:
        super().__init__()
        import highway_env  # noqa: F401

        self.render_mode = render_mode
        inner_render_mode = "rgb_array" if render_mode in ("rgb_array", "none", None) else render_mode
        cfg: dict[str, Any] = {
            "observation": {
                "type": "Kinematics",
                "vehicles_count": 5,
                "features": ["presence", "x", "y", "vx", "vy"],
                "flatten": True,
            },
            "screen_width": 600,
            "screen_height": 220,
            "offscreen_rendering": True,
        }
        if config_overrides:
            cfg.update(config_overrides)

        self._inner = QuietMergeEnv(config=cfg, render_mode=inner_render_mode)
        obs_dim = int(np.prod(self._inner.observation_space.shape))
        self.observation_space = spaces.Box(low=-5.0, high=5.0, shape=(obs_dim,), dtype=np.float32)
        self.action_space = spaces.Discrete(int(self._inner.action_space.n))
        self._step_idx = 0

    def _flat_obs(self, raw_obs: np.ndarray) -> np.ndarray:
        arr = np.asarray(raw_obs, dtype=np.float32).reshape(-1)
        return np.clip(np.nan_to_num(arr, nan=0.0, posinf=5.0, neginf=-5.0), -5.0, 5.0)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        self._step_idx = 0
        raw_obs, info = self._inner.reset(seed=seed, options=options)
        ego = self._inner.vehicle
        info = dict(info or {})
        info["mission"] = "Merge cooperatively past highway on-ramp traffic without collisions"
        info["speed"] = float(ego.speed) if ego is not None else 0.0
        return self._flat_obs(raw_obs), info

    def step(self, action: int | np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act_idx = int(np.asarray(action).reshape(-1)[0])
        raw_obs, reward, terminated, truncated, info = self._inner.step(act_idx)
        self._step_idx += 1
        ego = self._inner.vehicle
        arrived = bool(ego is not None and ego.position[0] > 370 and not ego.crashed)
        info = dict(info or {})
        info.update(
            {
                "mission": "Merge cooperatively past highway on-ramp traffic without collisions",
                "speed": float(ego.speed) if ego is not None else 0.0,
                "crashed": bool(ego.crashed) if ego is not None else False,
                "arrived": arrived,
                "success": arrived,
                "min_gap_m": _compute_min_gap(self._inner),
            }
        )
        return self._flat_obs(raw_obs), float(reward), bool(terminated), bool(truncated), info

    def get_state(self) -> dict[str, Any]:
        return {
            "road": copy.deepcopy(self._inner.road),
            "controlled_indices": [
                self._inner.road.vehicles.index(v)
                for v in self._inner.controlled_vehicles
                if v in self._inner.road.vehicles
            ],
            "time": float(self._inner.time),
            "steps": int(self._inner.steps),
            "done": bool(self._inner.done),
            "step_idx": int(self._step_idx),
        }

    def set_state(self, state: dict[str, Any]) -> np.ndarray:
        self._inner.road = copy.deepcopy(state["road"])
        self._inner.road.np_random = self._inner.np_random
        indices = state.get("controlled_indices") or [0]
        self._inner.controlled_vehicles = [
            self._inner.road.vehicles[i] for i in indices if i < len(self._inner.road.vehicles)
        ]
        self._inner.action_type.controlled_vehicle = None
        self._inner.observation_type.observer_vehicle = None
        self._inner.time = float(state["time"])
        self._inner.steps = int(state["steps"])
        self._inner.done = bool(state["done"])
        self._step_idx = int(state.get("step_idx", 0))
        raw_obs = self._inner.observation_type.observe()
        return self._flat_obs(raw_obs)

    def render(self) -> np.ndarray | None:
        if self.render_mode != "rgb_array":
            return self._inner.render()
        raw_frame = self._inner.render()
        if raw_frame is None:
            return np.zeros((254, 600, 3), dtype=np.uint8)
        ego = self._inner.vehicle
        return _annotate_traffic_frame(
            raw_frame,
            title="HIGHWAY MERGE NEGOTIATION",
            speed_mps=float(ego.speed) if ego is not None else 0.0,
            min_gap_m=_compute_min_gap(self._inner),
            crashed=bool(ego.crashed) if ego is not None else False,
            arrived=bool(ego is not None and ego.position[0] > 370 and not ego.crashed),
            step_idx=self._step_idx,
        )

    def close(self) -> None:
        self._inner.close()


def register_tactical_traffic_envs() -> None:
    """Idempotently register tactical traffic negotiation environments."""
    if "highway-intersection-v1" not in gym.envs.registry:
        gym.register(
            id="highway-intersection-v1",
            entry_point="rlhfblender.data_collection.highway_traffic_env:TacticalIntersectionEnv",
            max_episode_steps=65,
        )
    if "highway-merge-v0" not in gym.envs.registry:
        gym.register(
            id="highway-merge-v0",
            entry_point="rlhfblender.data_collection.highway_traffic_env:TacticalMergeEnv",
            max_episode_steps=50,
        )


register_tactical_traffic_envs()
