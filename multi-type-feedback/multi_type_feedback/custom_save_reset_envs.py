import gymnasium as gym
import numpy as np

"""
    For a list of supported environments, see the CUSTOM_ENVS dict at the bottom of the file
"""

class LunarLanderSaveLoadWrapper(gym.Wrapper):
    """
    A wrapper that adds save_state and load_state methods to a LunarLander environment.
    It captures the dynamic state of the lander and its legs, and restores them
    by first calling reset() (to reinitialize the Box2D world) and then setting the state.
    """

    def __init__(self, env):
        super().__init__(env)
        # Dynamically import constants (Box2D-related) only when needed.
        from gymnasium.envs.box2d.lunar_lander import (
            FPS,
            LEG_DOWN,
            SCALE,
            VIEWPORT_H,
            VIEWPORT_W,
        )

        self.VIEWPORT_W = VIEWPORT_W
        self.VIEWPORT_H = VIEWPORT_H
        self.SCALE = SCALE
        self.FPS = FPS
        self.LEG_DOWN = LEG_DOWN

    def get_state(self):
        """
        Save the essential state of the LunarLander.
        Returns a dictionary containing the state and (optionally) an observation.
        """
        if self.unwrapped.lander is None:
            self.env.reset()
        state = {
            "lander": {
                "position": (
                    self.unwrapped.lander.position.x,
                    self.unwrapped.lander.position.y,
                ),
                "angle": self.unwrapped.lander.angle,
                "linearVelocity": (
                    self.unwrapped.lander.linearVelocity.x,
                    self.unwrapped.lander.linearVelocity.y,
                ),
                "angularVelocity": self.unwrapped.lander.angularVelocity,
            },
            "legs": [
                {
                    "position": (leg.position.x, leg.position.y),
                    "angle": leg.angle,
                    "ground_contact": leg.ground_contact,
                }
                for leg in self.unwrapped.legs
            ],
            # Save wind indices if wind is enabled.
            "wind_idx": self.unwrapped.wind_idx if self.unwrapped.enable_wind else None,
            "torque_idx": (
                self.unwrapped.torque_idx if self.unwrapped.enable_wind else None
            ),
            "prev_shaping": self.unwrapped.prev_shaping,
            "helipad_y": float(self.unwrapped.helipad_y),
            "helipad_x1": float(getattr(self.unwrapped, "helipad_x1", 0.0)),
            "helipad_x2": float(getattr(self.unwrapped, "helipad_x2", 0.0)),
            "sky_polys": [
                [[float(pt[0]), float(pt[1])] for pt in poly]
                for poly in (getattr(self.unwrapped, "sky_polys", None) or [])
            ],
        }
        return state

    def set_state(self, state):
        """
        Load a previously saved state into the LunarLander environment.
        First calls reset() to reinitialize the Box2D world, then restores the state.
        Returns an observation computed from the restored state.
        """
        if state is None:
            raise ValueError("No state provided for loading.")
        if self.unwrapped.lander is None:
            self.env.reset()

        # Support loading from an 8D observation vector (e.g. predicted from 2D coordinates)
        if not isinstance(state, dict) or "lander" not in state:
            obs_vec = state.get("observation") if isinstance(state, dict) else state
            obs_arr = np.asarray(obs_vec, dtype=float).reshape(-1)
            if obs_arr.size < 6:
                raise ValueError("Invalid LunarLander state payload.")
            half_w = self.VIEWPORT_W / self.SCALE / 2.0
            half_h = self.VIEWPORT_H / self.SCALE / 2.0
            helipad_y = float(getattr(self.unwrapped, "helipad_y", (self.VIEWPORT_H / self.SCALE) / 4.0))
            pos_x = float(obs_arr[0]) * half_w + half_w
            pos_y = float(obs_arr[1]) * half_h + helipad_y + (self.LEG_DOWN / self.SCALE)
            vel_x = float(obs_arr[2]) * self.FPS / half_w
            vel_y = float(obs_arr[3]) * self.FPS / half_h
            angle = float(obs_arr[4])
            ang_vel = float(obs_arr[5]) * self.FPS / 20.0
            leg0_contact = bool(obs_arr[6] >= 0.5) if obs_arr.size > 6 else False
            leg1_contact = bool(obs_arr[7] >= 0.5) if obs_arr.size > 7 else False
            leg_away = 20.0 / self.SCALE
            state = {
                "lander": {
                    "position": (pos_x, pos_y),
                    "angle": angle,
                    "linearVelocity": (vel_x, vel_y),
                    "angularVelocity": ang_vel,
                },
                "legs": [
                    {
                        "position": (pos_x + leg_away, pos_y),
                        "angle": angle - 0.05,
                        "ground_contact": leg0_contact,
                    },
                    {
                        "position": (pos_x - leg_away, pos_y),
                        "angle": angle + 0.05,
                        "ground_contact": leg1_contact,
                    },
                ],
                "helipad_y": helipad_y,
            }

        if "helipad_y" in state:
            self.unwrapped.helipad_y = float(state["helipad_y"])
        if "helipad_x1" in state and hasattr(self.unwrapped, "helipad_x1"):
            self.unwrapped.helipad_x1 = float(state["helipad_x1"])
        if "helipad_x2" in state and hasattr(self.unwrapped, "helipad_x2"):
            self.unwrapped.helipad_x2 = float(state["helipad_x2"])

        # Restore lander state.
        lander_state = state["lander"]
        self.unwrapped.lander.position = lander_state["position"]
        self.unwrapped.lander.angle = lander_state["angle"]
        self.unwrapped.lander.linearVelocity = lander_state["linearVelocity"]
        self.unwrapped.lander.angularVelocity = lander_state["angularVelocity"]
        self.unwrapped.lander.awake = True

        # Restore legs state.
        legs_state = state["legs"]
        if len(legs_state) != len(self.unwrapped.legs):
            raise ValueError("Mismatch in number of legs in saved state.")
        for leg, saved_leg in zip(self.unwrapped.legs, legs_state):
            leg.position = saved_leg["position"]
            leg.angle = saved_leg["angle"]
            leg.ground_contact = saved_leg["ground_contact"]
            leg.awake = True

        if self.unwrapped.enable_wind:
            self.unwrapped.wind_idx = state.get("wind_idx", self.unwrapped.wind_idx)
            self.unwrapped.torque_idx = state.get(
                "torque_idx", self.unwrapped.torque_idx
            )
        self.unwrapped.prev_shaping = state.get("prev_shaping", None)

        return self.get_obs()

    def get_obs(self):
        """
        Recompute and return the observation based on the current state.
        This replicates the computation in LunarLander.step.
        """
        pos = self.unwrapped.lander.position
        vel = self.unwrapped.lander.linearVelocity
        obs = np.array(
            [
                (pos.x - self.VIEWPORT_W / self.SCALE / 2)
                / (self.VIEWPORT_W / self.SCALE / 2),
                (pos.y - (self.unwrapped.helipad_y + self.LEG_DOWN / self.SCALE))
                / (self.VIEWPORT_H / self.SCALE / 2),
                vel.x * (self.VIEWPORT_W / self.SCALE / 2) / self.FPS,
                vel.y * (self.VIEWPORT_H / self.SCALE / 2) / self.FPS,
                self.unwrapped.lander.angle,
                20.0 * self.unwrapped.lander.angularVelocity / self.FPS,
                1.0 if self.unwrapped.legs[0].ground_contact else 0.0,
                1.0 if self.unwrapped.legs[1].ground_contact else 0.0,
            ],
            dtype=np.float32,
        )
        return obs


CUSTOM_SAVE_RESET_WRAPPERS = {
    "LunarLander": lambda env: LunarLanderSaveLoadWrapper(env),
}