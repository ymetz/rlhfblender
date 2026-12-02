import os
import pickle
import random
from typing import Dict, List, Tuple, Union

import numpy as np
import torch
from numpy.typing import NDArray
from scipy.stats import truncnorm, uniform
from torch.utils.data import Dataset

from multi_type_feedback.datatypes import FeedbackData, FeedbackType, SegmentT

def truncated_uniform_vectorized(mean, width, low=0, upp=9):
    # Handle scalar inputs
    scalar_input = np.isscalar(mean) and np.isscalar(width)
    mean = np.atleast_1d(mean)
    width = np.atleast_1d(width)

    # Calculate the bounds of the uniform distribution
    lower = mean - width / 2
    upper = mean + width / 2

    # Clip the bounds to [low, upp]
    lower = np.clip(lower, low, upp)
    upper = np.clip(upper, low, upp)

    # Generate random values
    r = np.random.uniform(size=mean.shape)

    # Calculate the result
    result = lower + r * (upper - lower)

    return result[0] if scalar_input else result


def truncated_gaussian_vectorized(mean, width, low=0, upp=9, min_width=1e-6):
    # Handle scalar inputs
    scalar_input = np.isscalar(mean) and np.isscalar(width)
    mean = np.atleast_1d(mean)
    width = np.atleast_1d(width)

    # Ensure width is positive to avoid numerical issues
    width = np.maximum(width, min_width)

    # Calculate the bounds of the distribution
    lower = np.maximum(mean - width / 2, low)
    upper = np.minimum(mean + width / 2, upp)

    # Calculate parameters for truncated normal distribution
    a = (lower - mean) / (width / 4)  # 4 sigma range
    b = (upper - mean) / (width / 4)

    # Generate samples from truncated normal distribution
    result = truncnorm.rvs(a, b, loc=mean, scale=width / 4, size=mean.shape)

    return result[0] if scalar_input else result


def discounted_sum_numpy(rewards, gamma):
    return np.sum(rewards * (gamma ** np.arange(len(rewards))))


_RANDOM_SEGMENT_CACHE: Dict[Tuple[str, int], Dict] = {}


def _get_or_generate_random_data(
    env_name: str,
    env,
    segment_len: int,
    reference_demos: List[List[Tuple]],
    seed: int = 1234,
) -> Dict:
    """Load pre-sampled random segments if present on disk, or synthesize & cache random rollouts on the fly."""
    sample_path = os.path.join("multi-type-feedback", "samples", f"random_{env_name}.pkl")
    if env_name and os.path.isfile(sample_path):
        with open(sample_path, "rb") as random_file:
            return pickle.load(random_file)

    cache_key = (str(env_name), int(segment_len))
    if cache_key in _RANDOM_SEGMENT_CACHE:
        return _RANDOM_SEGMENT_CACHE[cache_key]

    segments: List[List[Tuple]] = []
    created_env = False
    work_env = env
    if work_env is None and env_name:
        try:
            import gymnasium as gym

            work_env = gym.make(env_name)
            created_env = True
        except Exception:
            work_env = None

    if work_env is not None:
        try:
            import gymnasium as gym

            is_discrete = isinstance(work_env.action_space, gym.spaces.Discrete)
            n_disc = work_env.action_space.n if is_discrete else 0
            for ep_idx in range(24):
                try:
                    obs, _ = work_env.reset(seed=int(seed) + ep_idx * 37)
                except TypeError:
                    obs, _ = work_env.reset()
                seg = []
                for _ in range(max(1, segment_len)):
                    raw_act = work_env.action_space.sample()
                    next_obs, rew, term, trunc, _ = work_env.step(raw_act)
                    if is_discrete:
                        act_arr = np.zeros(n_disc, dtype=np.float32)
                        act_arr[int(raw_act)] = 1.0
                    else:
                        act_arr = np.asarray(raw_act, dtype=np.float32).reshape(-1)
                    seg.append((np.asarray(obs, dtype=np.float32), act_arr, float(rew)))
                    obs = next_obs
                    if term or trunc:
                        break
                if seg:
                    segments.append(seg)
        except Exception as exc:
            print(f"Warning: On-the-fly random rollout generation failed for {env_name}: {exc}")
        finally:
            if created_env:
                try:
                    work_env.close()
                except Exception:
                    pass

    # Fallback if no environment could be stepped: synthesize noisy segments matching demo shapes
    if not segments and reference_demos:
        rng = np.random.default_rng(seed)
        all_obs = np.vstack([np.asarray(p[0], dtype=np.float32) for d in reference_demos for p in d])
        all_act = np.vstack([np.asarray(p[1], dtype=np.float32).reshape(1, -1) for d in reference_demos for p in d])
        obs_mean, obs_std = all_obs.mean(axis=0), np.maximum(all_obs.std(axis=0), 0.1)
        act_min, act_max = np.minimum(all_act.min(axis=0), -1.0), np.maximum(all_act.max(axis=0), 1.0)
        for _ in range(16):
            seg = [
                (
                    rng.normal(obs_mean, obs_std).astype(np.float32),
                    rng.uniform(act_min, act_max).astype(np.float32),
                    0.0,
                )
                for _ in range(max(1, segment_len))
            ]
            segments.append(seg)

    data = {"segments": segments}
    if segments:
        _RANDOM_SEGMENT_CACHE[cache_key] = data
    return data


def _chunk_sequence(sequence: List[Tuple], chunk_size: int) -> List[List[Tuple]]:
    """Split a trajectory into full chunks of chunk_size, anchored with the terminal window instead of a tiny remainder."""
    if not sequence or chunk_size <= 0:
        return [sequence] if sequence else []
    n = len(sequence)
    if n <= chunk_size:
        return [sequence]
    chunks = [sequence[i : i + chunk_size] for i in range(0, n - chunk_size + 1, chunk_size)]
    if n % chunk_size != 0:
        # Anchor the final window to the end of the trajectory (e.g. touchdown / crash) so every chunk
        # has full length `chunk_size` instead of a short remainder that biases summed segment rewards.
        chunks.append(sequence[-chunk_size:])
    return chunks


def _expand_feedback_sequences(
    feedback_data: Dict,
    feedback_type: FeedbackType,
    segment_len: int,
) -> Dict:
    """Ensure all trajectory-based feedback operates on segments of length <= segment_len."""
    if feedback_data is None:
        return feedback_data

    # Convert to dict copy to avoid mutating callers unexpectedly
    data = dict(feedback_data)

    if feedback_type == "evaluative":
        segments = data.get("segments", [])
        ratings = data.get("ratings", [])
        opt_gaps = data.get("opt_gaps", [])
        expanded_segments = []
        expanded_ratings = []
        expanded_opt_gaps = []

        for idx, seg in enumerate(segments):
            chunks = _chunk_sequence(seg, segment_len)
            rating = ratings[idx] if idx < len(ratings) else 0.0
            opt_gap = opt_gaps[idx] if idx < len(opt_gaps) else 0.0
            for chunk in chunks:
                expanded_segments.append(chunk)
                expanded_ratings.append(rating)
                expanded_opt_gaps.append(opt_gap)

        data["segments"] = expanded_segments
        data["ratings"] = expanded_ratings
        data["opt_gaps"] = expanded_opt_gaps

    elif feedback_type == "comparative":
        segments = data.get("segments", [])
        opt_gaps = data.get("opt_gaps", [])
        preferences = data.get("preferences", [])

        expanded_segments = []
        expanded_opt_gaps = []
        index_mapping: Dict[int, List[int]] = {}

        for idx, seg in enumerate(segments):
            chunks = _chunk_sequence(seg, segment_len)
            opt_gap = opt_gaps[idx] if idx < len(opt_gaps) else 0.0
            new_indices = []
            for chunk in chunks:
                new_index = len(expanded_segments)
                expanded_segments.append(chunk)
                expanded_opt_gaps.append(opt_gap)
                new_indices.append(new_index)
            index_mapping[idx] = new_indices

        expanded_preferences = []
        for pref_entry in preferences:
            if len(pref_entry) < 3:
                continue
            idx1, idx2, pref_value = pref_entry
            new_list_1 = index_mapping.get(idx1, [])
            new_list_2 = index_mapping.get(idx2, [])
            if not new_list_1 or not new_list_2:
                continue
            pair_count = max(len(new_list_1), len(new_list_2))
            if len(new_list_1) != len(new_list_2):
                print(
                    f"Info: Preference segments have different lengths "
                    f"(idx1={idx1}: {len(new_list_1)} chunks, idx2={idx2}: {len(new_list_2)} chunks); "
                    f"pairing tail chunks against terminal chunk."
                )
            for offset in range(pair_count):
                c1 = new_list_1[min(offset, len(new_list_1) - 1)]
                c2 = new_list_2[min(offset, len(new_list_2) - 1)]
                expanded_preferences.append([c1, c2, pref_value])

        data["segments"] = expanded_segments
        data["opt_gaps"] = expanded_opt_gaps
        data["preferences"] = expanded_preferences

    elif feedback_type == "demonstrative":
        demos = data.get("demos", [])
        expanded_demos = []
        for demo in demos:
            expanded_demos.extend(_chunk_sequence(demo, segment_len))
        data["demos"] = expanded_demos

    elif feedback_type == "corrective":
        corrections = data.get("corrections", [])
        expanded_corrections = []

        for correction in corrections:
            if not correction or len(correction) < 2:
                continue
            ref, corr = correction[0], correction[1]
            ref_chunks = _chunk_sequence(ref, segment_len)
            corr_chunks = _chunk_sequence(corr, segment_len)
            if not ref_chunks or not corr_chunks:
                continue
            pair_count = max(len(ref_chunks), len(corr_chunks))
            if len(ref_chunks) != len(corr_chunks):
                print(
                    f"Info: Correction segments have different lengths "
                    f"(ref={len(ref_chunks)} chunks, corr={len(corr_chunks)} chunks); "
                    f"pairing tail chunks against terminal chunk."
                )
            for offset in range(pair_count):
                r_chunk = ref_chunks[min(offset, len(ref_chunks) - 1)]
                c_chunk = corr_chunks[min(offset, len(corr_chunks) - 1)]
                expanded_corrections.append([r_chunk, c_chunk])
        data["corrections"] = expanded_corrections

    return data


class FeedbackDataset(Dataset):
    """PyTorch Dataset for loading the feedback data."""

    def __init__(
        self,
        feedback_data: FeedbackData,
        feedback_type: FeedbackType,
        n_feedback: int,
        env_name: str = "",
        noise_level: float = 0.0,  # depending on the feedback, we use different types of noise (e.g. flip the preference, add noise to the rating or description)
        segment_len: int = 50,
        env=None,
        seed: int = 1234,
        zero_tolerance: float = 1e6,
        discount_factor: float = 0.99,
        stratifier=None,
    ):
        """Initialize dataset."""
        print("Loading dataset...")

        self.targets: Union[
            List[SegmentT],
            List[NDArray],
            Tuple[SegmentT, SegmentT, SegmentT],
            Tuple[NDArray, NDArray, NDArray],
        ] = []
        self.preds: List[int] = []
        self.ranks: List[float] = []  # For RT-rank loss
        self.partition_ids: List[int] = []  # For stratification

        feedback_data = _expand_feedback_sequences(feedback_data, feedback_type, segment_len)

        if not feedback_data:
            self.targets = torch.empty((0, segment_len if segment_len else 1))
            self.preds = torch.empty(0)
            return self.targets, self.preds

        if feedback_type == "evaluative":
            for seg in feedback_data["segments"]:
                obs = torch.vstack([torch.as_tensor(p[0]).float() for p in seg])
                actions = torch.vstack([torch.as_tensor(p[1]).float() for p in seg])
                
                # Create mask for valid timesteps
                original_len = obs.size(0)
                mask = torch.ones(original_len, 1)

                # Pad both trajectories to the maximum length
                if original_len < segment_len:
                    pad_size = segment_len - original_len
                    obs = torch.cat([obs, torch.zeros(pad_size, *obs.shape[1:])], dim=0)
                    actions = torch.cat([actions, torch.zeros(pad_size, *actions.shape[1:])], dim=0)
                    mask = torch.cat([mask, torch.zeros(pad_size, 1)], dim=0)

                self.targets.append((obs, actions, mask))

            self.preds = [np.float32(r) for r in feedback_data["ratings"]]
            # add noise to the ratings
            if noise_level > 0:
                # apply noise, accounting for clipping at the borders [0,9]
                noisy_preds = truncated_gaussian_vectorized(
                    mean=self.preds,
                    width=noise_level * 10 * np.ones_like(self.preds),
                    low=0,
                    upp=9,
                )
                self.preds = [np.float32(r) for r in np.atleast_1d(noisy_preds)]
            
            # Initialize empty ranks and partition_ids for non-comparative feedback
            self.ranks = [0.0] * len(self.targets)
            self.partition_ids = [0] * len(self.targets)
        elif feedback_type == "comparative":
            rews_min, rews_max = np.min(
                [e * -1 for e in feedback_data["opt_gaps"]]
            ), np.max([e * -1 for e in feedback_data["opt_gaps"]])
            ref_diff = np.abs(rews_max - rews_min)

            # Collect all examples for stratification
            all_examples = []
            flipped = 0
            for comp in feedback_data["preferences"]:
                # seg 1
                obs = torch.vstack([torch.as_tensor(p[0]).float() for p in feedback_data["segments"][comp[0]]])
                actions = torch.vstack([torch.as_tensor(p[1]).float() for p in feedback_data["segments"][comp[0]]])
                
                # seg 2
                obs2 = torch.vstack([torch.as_tensor(p[0]).float() for p in feedback_data["segments"][comp[1]]])
                actions2 = torch.vstack([torch.as_tensor(p[1]).float() for p in feedback_data["segments"][comp[1]]])

                # Create masks for valid timesteps
                len_obs = obs.size(0)
                len_obs2 = obs2.size(0)
                mask = torch.ones(len_obs, 1)
                mask2 = torch.ones(len_obs2, 1)

                # Calculate reward difference for synthetic ranking
                rew1 = -feedback_data["opt_gaps"][comp[0]]
                rew2 = -feedback_data["opt_gaps"][comp[1]]
                reward_diff = abs(rew1 - rew2)
                
                # Synthetic rank based on negative reward difference (higher diff = stronger preference)
                synthetic_rank = -reward_diff
                
                # Create example metadata for stratification
                trajectory_length = max(len_obs, len_obs2)
                example_metadata = {
                    "rank": synthetic_rank,
                    "trajectory_length": trajectory_length,
                    "evaluator": "default",  # Could be extended to use actual evaluator info
                }
                all_examples.append(example_metadata)

                # Pad both trajectories to the maximum length, necessary for batching with data loader
                if len_obs < segment_len:
                    pad_size = segment_len - len_obs
                    obs = torch.cat([obs, torch.zeros(pad_size, *obs.shape[1:])], dim=0)
                    actions = torch.cat([actions, torch.zeros(pad_size, *actions.shape[1:])], dim=0)
                    mask = torch.cat([mask, torch.zeros(pad_size, 1)], dim=0)
                    
                if len_obs2 < segment_len:
                    pad_size = segment_len - len_obs2
                    obs2 = torch.cat([obs2, torch.zeros(pad_size, *obs2.shape[1:])], dim=0)
                    actions2 = torch.cat([actions2, torch.zeros(pad_size, *actions2.shape[1:])], dim=0)
                    mask2 = torch.cat([mask2, torch.zeros(pad_size, 1)], dim=0)

                # add noise and recompute preferences
                if noise_level > 0:
                    rew1_noisy = truncated_gaussian_vectorized(
                        mean=np.array(rew1),
                        width=np.array(noise_level) * ref_diff,
                        low=rews_min,
                        upp=rews_max,
                    )
                    rew2_noisy = truncated_gaussian_vectorized(
                        mean=np.array(rew2),
                        width=np.array(noise_level) * ref_diff,
                        low=rews_min,
                        upp=rews_max,
                    )

                    # put the "chosen" segment first
                    if rew1_noisy > rew2_noisy:
                        self.targets.append(((obs, actions, mask), (obs2, actions2, mask2)))
                    else:
                        self.targets.append(((obs2, actions2, mask2), (obs, actions, mask)))
                        flipped += 1
                    self.preds.append(0)
                else:
                    if rew2 > rew1:
                        self.targets.append(((obs2, actions2, mask2), (obs, actions, mask)))
                    else:
                        self.targets.append(((obs, actions, mask), (obs2, actions2, mask2)))
                    self.preds.append(0)
                
                self.ranks.append(np.float32(synthetic_rank))
            
            # Compute stratification partitions if stratifier is provided
            if stratifier is not None and all_examples:
                rng = np.random.default_rng(seed)
                self.partition_ids = stratifier.compute_partitions(all_examples, rng)
                print(f"Computed {len(set(self.partition_ids))} partitions for RT-rank loss")
            else:
                # Default: all examples in same partition
                self.partition_ids = [0] * len(self.targets)

        elif feedback_type == "demonstrative":
            random_data = _get_or_generate_random_data(
                env_name=env_name,
                env=env,
                segment_len=segment_len,
                reference_demos=feedback_data.get("demos", []),
                seed=seed,
            )
            is_discrete_env = False
            n_discrete_actions = 0
            if env is not None:
                import gymnasium as gym

                if isinstance(env.action_space, gym.spaces.Discrete):
                    is_discrete_env = True
                    n_discrete_actions = int(env.action_space.n)

            def _to_action_matrix(seg_steps) -> np.ndarray:
                rows = []
                for p in seg_steps:
                    a = np.asarray(p[1], dtype=np.float32).reshape(-1)
                    if is_discrete_env and a.size == 1 and n_discrete_actions > 1:
                        oh = np.zeros(n_discrete_actions, dtype=np.float32)
                        oh[int(np.clip(round(float(a[0])), 0, n_discrete_actions - 1))] = 1.0
                        rows.append(oh)
                    else:
                        rows.append(a)
                return np.vstack(rows)

            for demo in feedback_data["demos"]:
                if not demo:
                    continue
                obs = np.vstack([np.asarray(p[0], dtype=np.float32) for p in demo])
                actions = _to_action_matrix(demo)

                if noise_level > 0.0:
                    # Calculate statistics across all data points, keeping the feature dimensions
                    obs_min, obs_max, obs_std = (
                        np.min(obs, axis=0),
                        np.max(obs, axis=0),
                        np.std(obs, axis=0),
                    )
                    non_zero_obs_std = obs_std > zero_tolerance

                    acts_min, acts_max, acts_std = (
                        np.min(actions, axis=0),
                        np.max(actions, axis=0),
                        np.std(actions, axis=0),
                    )
                    non_zero_acts_std = acts_std > zero_tolerance

                    # Process each batch separately
                    noisy_obs = []
                    noisy_actions = []

                    for i in range(obs.shape[0]):
                        obs_for_noise = obs[i]
                        if np.any(non_zero_obs_std):
                            obs_for_noise[:, non_zero_obs_std] = (
                                truncated_gaussian_vectorized(
                                    mean=obs_for_noise[:, non_zero_obs_std],
                                    width=np.array(noise_level) * obs_std[non_zero_obs_std],
                                    low=obs_min[non_zero_obs_std],
                                    upp=obs_max[non_zero_obs_std],
                                )
                            )
                        noisy_obs.append(obs_for_noise)

                        acts_for_noise = actions[i]
                        if np.any(non_zero_acts_std):
                            acts_for_noise[:, non_zero_acts_std] = (
                                truncated_gaussian_vectorized(
                                    mean=acts_for_noise[:, non_zero_acts_std],
                                    width=np.array(noise_level) * acts_std[non_zero_acts_std],
                                    low=acts_min[non_zero_acts_std],
                                    upp=acts_max[non_zero_acts_std],
                                )
                            )
                        noisy_actions.append(acts_for_noise)

                    obs = np.stack(noisy_obs)
                    actions = np.stack(noisy_actions)

                obs = torch.as_tensor(obs).float()
                actions = torch.as_tensor(actions).float()
                
                # Create mask for demo
                original_len_demo = obs.size(0)
                mask_demo = torch.ones(original_len_demo, 1)

                # Use a random segment as the negative counterpart
                rand_segments = random_data.get("segments", [])
                if not rand_segments:
                    continue
                rand_index = random.randrange(0, len(rand_segments))
                rand_seg = rand_segments[rand_index][:segment_len]
                obs_rand = torch.vstack([torch.as_tensor(p[0]).float() for p in rand_seg])
                actions_rand = torch.as_tensor(_to_action_matrix(rand_seg)).float()
                
                # Create mask for random segment
                original_len_rand = obs_rand.size(0)
                mask_rand = torch.ones(original_len_rand, 1)

                # Pad both trajectories to the maximum length
                if original_len_demo < segment_len:
                    pad_size = segment_len - original_len_demo
                    obs = torch.cat([obs, torch.zeros(pad_size, *obs.shape[1:])], dim=0)
                    actions = torch.cat([actions, torch.zeros(pad_size, *actions.shape[1:])], dim=0)
                    mask_demo = torch.cat([mask_demo, torch.zeros(pad_size, 1)], dim=0)
                    
                if original_len_rand < segment_len:
                    pad_size = segment_len - original_len_rand
                    obs_rand = torch.cat([obs_rand, torch.zeros(pad_size, *obs_rand.shape[1:])], dim=0)
                    actions_rand = torch.cat([actions_rand, torch.zeros(pad_size, *actions_rand.shape[1:])], dim=0)
                    mask_rand = torch.cat([mask_rand, torch.zeros(pad_size, 1)], dim=0)

                self.targets.append(((obs_rand, actions_rand, mask_rand), (obs, actions, mask_demo)))
                self.preds.append(1)  # assume that the demonstration is optimal

            # Initialize empty ranks and partition_ids for demonstrative feedback
            self.ranks = [0.0] * len(self.targets)
            self.partition_ids = [0] * len(self.targets)

        elif feedback_type == "corrective":
            is_discrete_env = False
            n_discrete_actions = 0
            if env is not None:
                import gymnasium as gym

                if isinstance(env.action_space, gym.spaces.Discrete):
                    is_discrete_env = True
                    n_discrete_actions = int(env.action_space.n)

            def _to_action_tensor(seg_steps) -> torch.Tensor:
                rows = []
                for p in seg_steps:
                    a = np.asarray(p[1], dtype=np.float32).reshape(-1)
                    if is_discrete_env and a.size == 1 and n_discrete_actions > 1:
                        oh = np.zeros(n_discrete_actions, dtype=np.float32)
                        oh[int(np.clip(round(float(a[0])), 0, n_discrete_actions - 1))] = 1.0
                        rows.append(oh)
                    else:
                        rows.append(a)
                return torch.as_tensor(np.vstack(rows)).float()

            gamma = float(discount_factor)
            opt_gaps = feedback_data.get("opt_gaps") or []
            if noise_level > 0.0:
                if opt_gaps:
                    rews_min = float(np.min([-e for e in opt_gaps]))
                    rews_max = float(np.max([-e for e in opt_gaps]))
                else:
                    ep_sums = [
                        discounted_sum_numpy(np.array([p[2] for p in seg]), gamma)
                        for comp in feedback_data.get("corrections", [])
                        for seg in comp[:2]
                        if seg
                    ]
                    rews_min = float(min(ep_sums)) if ep_sums else -100.0
                    rews_max = float(max(ep_sums)) if ep_sums else 100.0
                rew_diff = max(abs(rews_max - rews_min), 1e-6)

            flipped = 0
            for comp in feedback_data["corrections"]:
                if not comp or len(comp) < 2 or not comp[0] or not comp[1]:
                    continue
                obs1 = torch.vstack([torch.as_tensor(p[0]).float() for p in comp[0]])
                actions1 = _to_action_tensor(comp[0])

                obs2 = torch.vstack([torch.as_tensor(p[0]).float() for p in comp[1]])
                actions2 = _to_action_tensor(comp[1])

                # Create masks for valid timesteps
                original_len1 = obs1.size(0)
                original_len2 = obs2.size(0)
                mask1 = torch.ones(original_len1, 1)
                mask2 = torch.ones(original_len2, 1)

                # Pad both trajectories to the maximum length
                if original_len1 < segment_len:
                    pad_size = segment_len - original_len1
                    obs1 = torch.cat([obs1, torch.zeros(pad_size, *obs1.shape[1:])], dim=0)
                    actions1 = torch.cat([actions1, torch.zeros(pad_size, *actions1.shape[1:])], dim=0)
                    mask1 = torch.cat([mask1, torch.zeros(pad_size, 1)], dim=0)
                    
                if original_len2 < segment_len:
                    pad_size = segment_len - original_len2
                    obs2 = torch.cat([obs2, torch.zeros(pad_size, *obs2.shape[1:])], dim=0)
                    actions2 = torch.cat([actions2, torch.zeros(pad_size, *actions2.shape[1:])], dim=0)
                    mask2 = torch.cat([mask2, torch.zeros(pad_size, 1)], dim=0)

                # add noise and recompute preferences
                if noise_level > 0.0:
                    rews1 = discounted_sum_numpy(np.array([p[2] for p in comp[0]]), gamma)
                    rews2 = discounted_sum_numpy(np.array([p[2] for p in comp[1]]), gamma)

                    rew1 = truncated_gaussian_vectorized(
                        mean=rews1,
                        width=np.array(noise_level) * rew_diff,
                        low=min(rews_min, rews1),
                        upp=max(rews_max, rews1),
                    ).item()
                    rew2 = truncated_gaussian_vectorized(
                        mean=rews2,
                        width=np.array(noise_level) * rew_diff,
                        low=min(rews_min, rews2),
                        upp=max(rews_max, rews2),
                    ).item()

                    if rew2 > rew1:
                        self.targets.append(((obs1, actions1, mask1), (obs2, actions2, mask2)))
                    else:
                        self.targets.append(((obs2, actions2, mask2), (obs1, actions1, mask1)))
                        flipped += 1
                    self.preds.append(1)
                else:
                    self.targets.append(((obs1, actions1, mask1), (obs2, actions2, mask2)))
                    self.preds.append(1)
            
            # Initialize empty ranks and partition_ids for corrective feedback
            self.ranks = [0.0] * len(self.targets)
            self.partition_ids = [0] * len(self.targets)

        elif feedback_type == "descriptive":
            cluster_rews = np.array([cr[2] for cr in feedback_data["description"]])
            cluster_rew_min, cluster_rew_max = cluster_rews.min(), cluster_rews.max()
            cluster_rew_diff = np.abs(cluster_rew_max - cluster_rew_min)

            for cluster_representative in feedback_data["description"]:
                obs = torch.as_tensor(cluster_representative[0]).unsqueeze(0).float()
                actions = torch.as_tensor(cluster_representative[1]).unsqueeze(0).float()
                mask = torch.ones(1, 1)  # Single timestep mask
                
                self.targets.append((obs, actions, mask))

                if noise_level > 0.0:
                    rew = truncated_gaussian_vectorized(
                        mean=np.array(cluster_representative[2]),
                        width=np.array(noise_level) * cluster_rew_diff,
                        low=cluster_rew_min,
                        upp=cluster_rew_max,
                    )
                    self.preds.append(np.float32(rew.item()))
                else:
                    self.preds.append(np.float32(cluster_representative[2]))
            
            # Initialize empty ranks and partition_ids for descriptive feedback
            self.ranks = [0.0] * len(self.targets)
            self.partition_ids = [0] * len(self.targets)

        elif feedback_type == "descriptive_preference":
            cluster_rews = np.array([cr[2] for cr in feedback_data["description"]])
            cluster_rew_min, cluster_rew_max = cluster_rews.min(), cluster_rews.max()
            cluster_rew_diff = np.abs(cluster_rew_max - cluster_rew_min)

            flipped = 0
            for cpref in feedback_data["description_preference"]:
                idx_1 = cpref[0]
                idx_2 = cpref[1]

                # cluster 1
                obs1 = torch.as_tensor(feedback_data["description"][idx_1][0]).unsqueeze(0).float()
                actions1 = torch.as_tensor(feedback_data["description"][idx_1][1]).unsqueeze(0).float()
                mask1 = torch.ones(1, 1)

                # cluster 2
                obs2 = torch.as_tensor(feedback_data["description"][idx_2][0]).unsqueeze(0).float()
                actions2 = torch.as_tensor(feedback_data["description"][idx_2][1]).unsqueeze(0).float()
                mask2 = torch.ones(1, 1)

                # add noise and recompute preferences
                if noise_level > 0:
                    rew1 = feedback_data["description"][idx_1][2]
                    rew2 = feedback_data["description"][idx_2][2]

                    rew1 = truncated_gaussian_vectorized(
                        mean=np.array(rew1),
                        width=np.array(noise_level) * cluster_rew_diff,
                        low=cluster_rew_min,
                        upp=cluster_rew_max,
                    ).item()
                    rew2 = truncated_gaussian_vectorized(
                        mean=np.array(rew2),
                        width=np.array(noise_level) * cluster_rew_diff,
                        low=cluster_rew_min,
                        upp=cluster_rew_max,
                    ).item()

                    if rew2 > rew1:
                        self.targets.append(((obs1, actions1, mask1), (obs2, actions2, mask2)))
                    else:
                        self.targets.append(((obs2, actions2, mask2), (obs1, actions1, mask1)))
                        flipped += 1
                    self.preds.append(cpref[2])
                else:
                    self.targets.append(((obs1, actions1, mask1), (obs2, actions2, mask2)))
                    self.preds.append(cpref[2])
            
            # Initialize empty ranks and partition_ids for descriptive_preference feedback
            self.ranks = [0.0] * len(self.targets)
            self.partition_ids = [0] * len(self.targets)
        else:
            raise NotImplementedError("Dataset not implemented for this feedback type.")

        print("Dataset loaded")
        print(f"N TARGETS AVAILABLE: {len(self.targets)}, N_FEEDBACK: {n_feedback}")

        self._use_rt_rank = stratifier is not None

        if n_feedback != -1 and n_feedback < len(self.targets):
            # is a bit inefficient as we first collected the entire dataset..but we just have to do it once
            rng = np.random.default_rng(seed)
            indices = rng.choice(len(self.targets), size=n_feedback, replace=False)

            self.targets = [self.targets[i] for i in indices]
            self.preds = [self.preds[i] for i in indices]

    def __len__(self):
        """Return size of dataset."""
        return len(self.targets)

    def __getitem__(self, index):
        """Return item with given index."""
        if getattr(self, "_use_rt_rank", False) and hasattr(self, "ranks") and len(self.ranks) > 0:
            # Return additional data for RT-rank loss
            return (self.targets[index], self.preds[index],
                    np.float32(self.ranks[index]), self.partition_ids[index])
        return self.targets[index], self.preds[index]


class LoadFeedbackDataset(FeedbackDataset):
    """Load feedback dataset from file."""

    def __init__(
        self,
        dataset_path: str,
        feedback_type: FeedbackType,
        n_feedback: int,
        env_name: str = "",
        noise_level: float = 0.0,
        segment_len: int = 50,
        env=None,
        seed: int = 1234,
        discount_factor: float = 0.99,
        stratifier=None,
    ):

        with open(dataset_path, "rb") as feedback_file:
            feedback_data: FeedbackData = pickle.load(feedback_file)

        super().__init__(
            feedback_data,
            feedback_type,
            n_feedback,
            env_name,
            noise_level,
            segment_len,
            env,
            seed,
            discount_factor=discount_factor,
            stratifier=stratifier,
        )


class BufferDataset(Dataset):

    def __init__(self, buffer):
        self.buffer = buffer

    def __len__(self):
        """Return size of dataset."""
        return len(self.buffer)

    def __getitem__(self, index):
        """Return item with given index."""
        return self.buffer[index]


FEEDBACK_TYPE_TO_KEY = {
    "evaluative": "segments",
    "comparative": "segments",
    "demonstrative": "demos",
    "corrective": "corrections",
    "descriptive": "description",
    "descriptive_preference": "description_preference",
}


def load_flat_buffer_into_feedback_dataset(
    feedback_buffer: List[SegmentT], feedback_type: FeedbackType
) -> dict:
    """Maps feedback buffer to the appropriate feedback data structure."""
    if feedback_type not in FEEDBACK_TYPE_TO_KEY:
        raise NotImplementedError(f"Feedback type {feedback_type} not implemented.")
    return {FEEDBACK_TYPE_TO_KEY[feedback_type]: feedback_buffer}
