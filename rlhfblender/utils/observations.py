import numpy as np


def numeric_observations(observations: np.ndarray) -> np.ndarray:
    """Extract numeric images from legacy MiniGrid/BabyAI Dict recordings.

    Keep the timestep and image axes intact; projection callers flatten later.
    Mission strings are metadata and are not numeric projection features.
    """
    observations = np.asarray(observations)
    if observations.dtype != object or observations.size == 0:
        return observations
    unpacked = []
    for observation in observations:
        while isinstance(observation, np.ndarray) and observation.ndim == 0:
            observation = observation.item()
        if isinstance(observation, dict):
            observation = observation["image"]
        unpacked.append(observation)
    return np.stack(unpacked).astype(np.float32)
