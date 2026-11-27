"""
Generate projections and inverse projections for RLHFBlender

This script loads episodes, computes projections, and also computes inverse projections
with a grid of samples. The results are cached for use in the web interface.
"""

import argparse
import asyncio
import glob
import json
import os
import sys
import traceback
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import torch
from databases import Database
from pydantic import BaseModel
from scipy import spatial
from sklearn.cluster import DBSCAN

from rlhfblender.data_handling.database_handler import get_single_entry
from rlhfblender.data_models.global_models import EpisodeID, Experiment

# Import the InverseProjectionHandler
from rlhfblender.projections.inverse_projection_handler import InverseProjectionHandler
from rlhfblender.projections.projection_handler import ProjectionHandler
from rlhfblender.utils.benchmark_paths import (
    build_projection_hash,
    legacy_projection_hash,
    list_available_episodes,
    normalize_start_id,
    resolve_artifact_path,
)
from rlhfblender.utils.observations import numeric_observations

database = Database(os.environ.get("RLHFBLENDER_DB_HOST", "sqlite:///rlhfblender.db"))

# Create directory for saving inverse projection models
INVERSE_MODELS_DIR = Path("data/saved_projections/models")
INVERSE_MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Create directory for caching inverse projection results
INVERSE_CACHE_DIR = Path("data/saved_projections")
INVERSE_CACHE_DIR.mkdir(parents=True, exist_ok=True)


class InverseProjectionOptions(BaseModel):
    """
    Options for inverse projection computation.
    """

    model_type: str = "auto"  # Options: "auto", "mlp", "cnn", "vae"
    num_epochs: int = 30
    learning_rate: float = 0.001
    batch_size: int = 64
    validation_split: float = 0.1
    grid_resolution: int = 20
    auto_grid_range: bool = True
    x_range: tuple[float, float] = (-5.0, 5.0)
    y_range: tuple[float, float] = (-5.0, 5.0)
    grid_margin: float = 1.5
    force_retrain: bool = False


# Function to process environment name
def process_env_name(env_name: str) -> str:
    """Process environment name to be compatible with filesystem."""
    return env_name.replace("/", "_").replace(":", "_")


# Function to get available episodes for a given configuration
def get_available_episodes(experiment: Experiment, checkpoint_step: int, start_id: int = 0) -> list[int]:
    """
    Find all available rollout numbers for a given `(experiment, checkpoint_step, start_id)`.
    """
    return list_available_episodes(
        env_name=experiment.env_id,
        benchmark_id=experiment.id,
        checkpoint_step=checkpoint_step,
        start_id=start_id,
    )


# Function to get episode file path
def get_episode_file_path(episode_id: EpisodeID, data_type: str = "episodes") -> str:
    """
    Generate file path for a specific episode and data type (respecting `episode_id.start_id`).
    """
    return str(
        resolve_artifact_path(
            category=data_type,
            env_name=episode_id.env_name,
            benchmark_id=episode_id.benchmark_id,
            checkpoint_step=episode_id.checkpoint_step,
            episode_num=episode_id.episode_num,
            start_id=getattr(episode_id, "start_id", 0),
        )
    )


# Function to load episode data
async def load_episode_data(episodes: list[EpisodeID]) -> dict[str, np.ndarray]:
    """
    Load episode data for a list of episode IDs.

    Args:
        episodes: List of episode identifiers

    Returns:
        Dictionary with concatenated episode data
    """
    obs_list = []
    renders_list = []
    actions_list = []
    dones_list = []
    features_list = []
    probs_list = []
    rewards_list = []
    infos_list = []
    episode_steps = []

    for i, episode_id in enumerate(episodes):
        try:
            # Load episode data
            episode_file = get_episode_file_path(episode_id, "episodes")
            print(f"Loading episode data from {episode_file}")
            episode_data = np.load(episode_file, allow_pickle=True)

            # Collect data (restoring terminal_observation on text environments when VecEnv auto-reset)
            ep_obs = episode_data["obs"]
            ep_dones = episode_data["dones"]
            ep_infos = episode_data["infos"] if "infos" in episode_data else None
            from rlhfblender.data_collection.llm_text_trajectory_env import (
                is_text_environment_id,
                restore_text_terminal_observations,
            )

            if is_text_environment_id(episode_id.env_name):
                ep_obs = restore_text_terminal_observations(ep_obs, ep_dones, ep_infos)

            obs_list.append(ep_obs)
            actions_list.append(episode_data["actions"])
            dones_list.append(ep_dones)

            # Add probs if they exist, otherwise use placeholder
            if "probs" in episode_data:
                probs_list.append(episode_data["probs"])
            else:
                # Create placeholder probs based on action space size
                if len(episode_data["actions"].shape) > 1:
                    action_size = episode_data["actions"].shape[1]
                else:
                    action_size = 1
                placeholder_probs = np.zeros((len(episode_data["obs"]), action_size))
                probs_list.append(placeholder_probs)

            rewards_list.append(episode_data["rewards"])
            infos_list.append(episode_data["infos"])

            # Track step indices for temporal information
            steps = np.arange(len(episode_data["obs"]))
            episode_steps.extend(steps.tolist())

            # Try to load features if they exist, otherwise use empty placeholders
            if "features" in episode_data:
                features_list.append(episode_data["features"])
            else:
                # Create empty features with appropriate shape based on obs
                feature_shape = (len(episode_data["obs"]), 128)  # Default feature dimension
                features_list.append(np.zeros(feature_shape))

            # Try to load renders if they exist, otherwise use empty placeholders
            if "renders" in episode_data:
                renders_list.append(episode_data["renders"])
            else:
                # For now, just use empty renders since they're optional
                renders_list.append(np.array([]))

        except Exception as e:
            print(f"Error loading episode {i}: {e}")
            traceback.print_exc()
            continue

    # Concatenate all data (or return empty arrays if no data was loaded)
    result = {
        "obs": np.concatenate(obs_list) if obs_list else np.array([]),
        "actions": np.concatenate(actions_list) if actions_list else np.array([]),
        "dones": np.concatenate(dones_list) if dones_list else np.array([]),
        "features": np.concatenate(features_list) if features_list else np.array([]),
        "probs": np.concatenate(probs_list) if probs_list else np.array([]),
        "rewards": np.concatenate(rewards_list) if rewards_list else np.array([]),
        "infos": np.concatenate(infos_list) if infos_list else np.array([]),
        "episode_steps": np.array(episode_steps) if episode_steps else np.array([]),
        "renders": np.concatenate(renders_list) if renders_list and len(renders_list[0]) > 0 else np.array([]),
    }

    return result


# Function to reproject observations
async def reproject_observations(obs: np.ndarray, env_name: str) -> np.ndarray:
    """
    Reproject observations using a feature extractor.

    Args:
        obs: Observations to reproject
        env_name: Environment name for caching

    Returns:
        Reprojected features
    """
    try:
        # Check if cached reprojected features exist
        reproject_file_name = f"{process_env_name(env_name)}_reproject"

        if os.path.exists(os.path.join("data", "saved_embeddings", reproject_file_name) + ".npy"):
            print(f"Loading cached reprojected features from {reproject_file_name}")
            return np.load(os.path.join("data", "saved_embeddings", reproject_file_name) + ".npy")

        print("Reprojecting observations with feature extractor")

        # Placeholder for actual feature extraction
        # In a real implementation, you would:
        # 1. Import your feature extractor (e.g., ResnetFeatureExtractor)
        # 2. Process observations in batches
        # 3. Return the extracted features

        # For now, simulate the feature extraction with random features
        features = np.random.random((obs.shape[0], 128))

        # Save the features for future use
        os.makedirs(os.path.join("data", "saved_embeddings"), exist_ok=True)
        np.save(os.path.join("data", "saved_embeddings", reproject_file_name), features)

        return features

    except Exception as e:
        print(f"Error in reprojection: {e}")
        traceback.print_exc()
        # Return random features as fallback
        return np.random.random((obs.shape[0], 128))


# Function to preprocess input data for projection
def preprocess_input_data(
    episode_data: dict[str, np.ndarray],
    sequence_length: int,
    step_range: list[int] | None,
    append_time: bool,
    reproject: bool,
    env_name: str,
    transition_embedding: bool = True,
    feature_embedding: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """
    Preprocess the input data for projection.

    Args:
        episode_data: Dictionary containing episode data
        sequence_length: Sequence length for projection
        step_range: Range of steps to include
        append_time: Whether to append temporal information
        reproject: Whether to use reprojected features
        env_name: Environment name (for reprojection caching)

    Returns:
        Tuple containing (embedding_input, feature_input, transition_input, episode_indices)
    """
    obs = numeric_observations(episode_data["obs"])
    features = episode_data["features"]
    probs = episode_data["probs"]
    dones = episode_data["dones"]
    renders = episode_data["renders"]

    # Apply step range if specified
    if step_range:
        start, end = step_range
        obs = obs[start:end]
        features = features[start:end]
        probs = probs[start:end]
        if len(dones) > 0:
            dones = dones[start:end]
        if len(renders) > 0:
            renders = renders[start:end]

    # Image dimensionality does not identify Atari frame stacks. Preserve the
    # recorded states for MiniGrid and other image environments; the projection
    # handler flattens each observation without changing the timestep axis.
    embedding_input = obs

    # Handle reprojection if requested
    if reproject:
        # This would be an async call in real code, but for simplicity we'll make it sync here
        # In real code: embedding_input = await reproject_observations(renders if len(renders) > 0 else obs, env_name)
        loop = asyncio.get_event_loop()
        source = renders if len(renders) > 0 else obs
        embedding_input = loop.run_until_complete(reproject_observations(source, env_name))

    # Prepare episode indices for temporal information
    episode_indices = None
    if append_time:
        episode_indices = episode_data["episode_steps"]
        if len(episode_indices) > 0:
            max_episode_index = np.max(episode_indices)
            if max_episode_index > 0:  # Avoid division by zero
                # Scale the episode indices to match the range of embedding input
                if len(embedding_input.shape) > 1 and embedding_input.shape[0] > 0:
                    max_input_val = np.max(embedding_input[0]) if np.max(embedding_input[0]) > 0 else 1
                    episode_indices = episode_indices * max_input_val / max_episode_index

    # Prepare transition input for transition embedding, if props are 0 everywhere, return None
    if transition_embedding and probs is not None and np.sum(probs) >= 1.0:
        transition_input = probs
    else:
        transition_input = None

    return embedding_input, features, transition_input, episode_indices


# Function to compute projections and clusters
def compute_projections_and_clusters(
    embedding_input: np.ndarray,
    feature_input: np.ndarray,
    transition_input: np.ndarray,
    episode_indices: np.ndarray | None,
    sequence_length: int,
    step_range: list[int] | None,
    projection_method: str,
    use_one_d_projection: bool,
    actions: np.ndarray,
    projection_props: dict[str, Any],
    suffix: str,
    joint_projection_path: str | None = None,
) -> dict[str, Any]:
    """
    Compute projections and cluster the projected data.

    Args:
        embedding_input: Input data for main projection
        feature_input: Input features for feature projection
        transition_input: Input transitions for transition projection
        episode_indices: Temporal indices (if append_time is True)
        sequence_length: Sequence length for projection
        step_range: Range of steps to include
        projection_method: Projection method to use
        use_one_d_projection: Whether to use 1D projection
        actions: Action data for projection
        projection_props: Additional projection properties
        suffix: Suffix for caching

    Returns:
        Dictionary with projection results
    """
    # Initialize projection handler
    if joint_projection_path:
        print(f"Using joint projection from: {joint_projection_path}")
        handler = ProjectionHandler(
            projection_method=projection_method, projection_props=projection_props, joint_projection_path=joint_projection_path
        )
    else:
        handler = ProjectionHandler(projection_method=projection_method, projection_props=projection_props)

    # Set dimensionality based on option
    if use_one_d_projection:
        handler.embedding_method.n_components = 1
    else:
        handler.embedding_method.n_components = 2

    if joint_projection_path:
        print("Using pre-fitted joint projection model")

    # Compute main projection
    print(f"Computing main projection with method {projection_method}")
    main_projection = handler.fit(
        embedding_input,
        sequence_length=sequence_length,
        step_range=step_range,
        episode_indices=episode_indices,
        actions=actions,
        suffix=suffix,
    )

    print("Computing feature projection")
    feature_input = None  # we don't use it right now
    if feature_input is not None and feature_input.shape[0] > 0:
        aux_feature_handler = ProjectionHandler(
            projection_method=projection_method, projection_props=projection_props
        )
        aux_feature_handler.embedding_method.n_components = 1 if use_one_d_projection else 2
        feature_projection = aux_feature_handler.fit(
            feature_input,
            sequence_length=sequence_length,
            step_range=step_range,
            episode_indices=episode_indices,
            actions=None,
            suffix=f"{suffix}_features",
        )
    else:
        feature_projection = np.zeros((0, 2))

    # Compute transition projection using a standalone handler (never the observation-space joint model)
    print("Computing transition projection")
    if transition_input is not None and transition_input.shape[0] > 0:
        aux_transition_handler = ProjectionHandler(
            projection_method=projection_method, projection_props=projection_props
        )
        aux_transition_handler.embedding_method.n_components = 1 if use_one_d_projection else 2
        transition_projection = aux_transition_handler.fit(
            transition_input,
            sequence_length=sequence_length,
            step_range=step_range,
            episode_indices=None,
            actions=None,
            suffix=f"{suffix}_transition",
        )
    else:
        transition_projection = np.zeros((0, 2))

    # Normalize main projection
    """if main_projection.shape[0] > 0:
        min_val = main_projection.min()
        max_val = main_projection.max()
        if max_val > min_val:
            main_projection = (main_projection - min_val) / (max_val - min_val)

    # Normalize feature projection
    if feature_projection.shape[0] > 0:
        min_val = feature_projection.min()
        max_val = feature_projection.max()
        if max_val > min_val:
            feature_projection = (feature_projection - min_val) / (max_val - min_val)

    # Normalize transition projection
    if transition_projection.shape[0] > 0:
        min_val = transition_projection.min()
        max_val = transition_projection.max()
        if max_val > min_val:
            transition_projection = (transition_projection - min_val) / (max_val - min_val)
    """

    return {
        "projection_array": main_projection,
        "feature_projection": feature_projection,
        "transition_projection": transition_projection,
    }


# Function to cluster and compute point merging
def compute_clusters_and_merging(projection_array: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute clusters and merged points for the projection.

    Args:
        projection_array: Projected data

    Returns:
        Tuple of (labels, centroids, merged_points, connections)
    """
    # Use DBSCAN for clustering
    dbscan = DBSCAN(eps=0.02, min_samples=8)
    dbscan.fit(projection_array)
    labels = dbscan.labels_

    # Compute centroids for each cluster
    unique_labels = np.unique(labels)
    centroids = np.array([np.mean(projection_array[np.where(labels == label)], axis=0) for label in unique_labels])

    # Find connected components for point merging
    components = list(
        nx.connected_components(
            nx.from_edgelist(
                (i, j)
                for i, js in enumerate(spatial.KDTree(projection_array).query_ball_point(projection_array, 0.015))
                for j in js
            )
        )
    )

    # Create clusters mapping
    clusters = {j: i for i, js in enumerate(components) for j in js}

    # Compute merged points with stats
    merged_points = []
    for c in components:
        c_list = list(c)
        if len(c_list) > 0:
            point_data = projection_array[c_list]
            # Compute mean and add shape info
            mean_point = np.mean(point_data, axis=0)
            shape_info = np.array([point_data.shape[0]])  # Number of points in the component
            merged_point = np.concatenate([mean_point, shape_info])
            merged_points.append(merged_point)

    # Convert to numpy array with safe fallback
    if len(merged_points) > 0:
        merged_points = np.array(merged_points)
    else:
        # Create empty array with proper shape if no points
        merged_points = np.zeros((0, projection_array.shape[1] + 1))

    # Compute connections between merged points
    if len(clusters) > 1:
        # Create adjacency matrix
        adj_matrix = np.zeros((len(merged_points), len(merged_points)))
        for i in range(len(clusters) - 1):
            if i in clusters and i + 1 in clusters:
                adj_matrix[clusters[i], clusters[i + 1]] += 1.0

        # Extract non-zero connections
        connections = np.transpose(np.nonzero(adj_matrix))
        connection_values = np.array([adj_matrix[i, j] for i, j in connections])

        # Add connection strengths as third column
        if len(connections) > 0:
            connections = np.concatenate((connections, connection_values[:, None]), axis=1)

        # Compute flow statistics for merged points
        change_in_connections = np.zeros((len(merged_points), 3))
        for i in range(len(merged_points)):
            incoming_connections = np.sum(adj_matrix[:, i])
            outgoing_connections = np.sum(adj_matrix[i, :])
            change_in_connections[i, 0] = incoming_connections
            change_in_connections[i, 1] = outgoing_connections
            change_in_connections[i, 2] = incoming_connections - outgoing_connections

        # Clean extreme values
        change_in_connections[change_in_connections > 5] = 1
        change_in_connections[change_in_connections < -5] = -1

        # Append flow statistics to merged points
        merged_points = np.concatenate((merged_points, change_in_connections), axis=1)
    else:
        # If there are no connections, return empty arrays
        connections = np.zeros((0, 3))

    return labels, centroids, merged_points, connections


# Function to compute projection
async def compute_projection(
    episode_data: dict[str, np.ndarray],
    projection_method: str = "UMAP",
    sequence_length: int = 1,
    step_range: str = "[]",
    reproject: bool = False,
    use_one_d_projection: bool = False,
    append_time: bool = False,
    projection_props: dict[str, Any] = {},
    projection_hash: str | None = None,
    env_name: str = "",
    transition_embedding: bool = True,
    feature_embedding: bool = True,
    joint_projection_path: str | None = None,
) -> dict[str, Any]:
    """
    Compute projection for the provided episode data.

    Args:
        episode_data: Dictionary containing loaded episode data
        projection_method: Name of projection method to use
        sequence_length: Sequence length for projection
        step_range: Range of steps to include
        reproject: Whether to reproject observations
        use_one_d_projection: Whether to use 1D projection
        append_time: Whether to append time information
        projection_props: Additional projection properties
        projection_hash: Hash for caching projections
        env_name: Environment name for caching

    Returns:
        Dictionary with projection results
    """
    try:
        def _read_npz_scalar(data: Any, key: str, default: Any):
            if key not in data:
                return default
            value = data[key]
            try:
                if isinstance(value, np.ndarray):
                    if value.shape == ():
                        return value.item()
                    if value.size == 1:
                        return value.reshape(-1)[0].item()
                return value
            except Exception:
                return default

        # Convert step_range from string to list if provided
        step_range_list = None
        if step_range != "[]":
            step_range_list = [int(sr) for sr in step_range.strip("[]").split(",")]

        # Check if cached projection exists
        if projection_hash is not None:
            projection_save_path = os.path.join("data", "saved_projections", f"{projection_hash}.npz")
            if os.path.exists(projection_save_path):
                print(f"Loading cached projection from {projection_save_path}")
                cached_projection = np.load(projection_save_path, allow_pickle=True)
                requested_props_json = json.dumps(projection_props or {}, sort_keys=True)
                requested_joint_path = str(joint_projection_path or "")

                has_cache_meta = all(
                    key in cached_projection
                    for key in (
                        "meta_sequence_length",
                        "meta_step_range",
                        "meta_reproject",
                        "meta_use_one_d_projection",
                        "meta_append_time",
                        "meta_projection_props",
                        "meta_joint_projection_path",
                    )
                )

                if not has_cache_meta:
                    print(
                        "Warning: Using legacy cached projection without request metadata. "
                        f"hash={projection_hash}"
                    )
                    return {
                        "projection": cached_projection["projection_array"].tolist(),
                        "labels": cached_projection["labels"].tolist(),
                        "centroids": cached_projection["centroids"].tolist(),
                        "merged_points": cached_projection["merged_points"].tolist(),
                        "connections": cached_projection["connections"].tolist(),
                        "feature_projection": cached_projection["feature_projection"].tolist(),
                        "transition_projection": cached_projection["transition_projection"].tolist(),
                        "actions": cached_projection["actions"].tolist(),
                        "dones": cached_projection["dones"].tolist(),
                        "episode_indices": cached_projection["episode_indices"].tolist(),
                    }

                cached_sequence_length = int(_read_npz_scalar(cached_projection, "meta_sequence_length", 1))
                cached_step_range = str(_read_npz_scalar(cached_projection, "meta_step_range", "[]"))
                cached_reproject = bool(_read_npz_scalar(cached_projection, "meta_reproject", False))
                cached_use_one_d = bool(_read_npz_scalar(cached_projection, "meta_use_one_d_projection", False))
                cached_append_time = bool(_read_npz_scalar(cached_projection, "meta_append_time", False))
                cached_props_json = str(_read_npz_scalar(cached_projection, "meta_projection_props", "{}"))
                cached_joint_path = str(_read_npz_scalar(cached_projection, "meta_joint_projection_path", ""))

                cache_matches_request = (
                    cached_sequence_length == int(sequence_length)
                    and cached_step_range == str(step_range)
                    and cached_reproject == bool(reproject)
                    and cached_use_one_d == bool(use_one_d_projection)
                    and cached_append_time == bool(append_time)
                    and cached_props_json == requested_props_json
                    and cached_joint_path == requested_joint_path
                )

                if cache_matches_request:
                    return {
                        "projection": cached_projection["projection_array"].tolist(),
                        "labels": cached_projection["labels"].tolist(),
                        "centroids": cached_projection["centroids"].tolist(),
                        "merged_points": cached_projection["merged_points"].tolist(),
                        "connections": cached_projection["connections"].tolist(),
                        "feature_projection": cached_projection["feature_projection"].tolist(),
                        "transition_projection": cached_projection["transition_projection"].tolist(),
                        "actions": cached_projection["actions"].tolist(),
                        "dones": cached_projection["dones"].tolist(),
                        "episode_indices": cached_projection["episode_indices"].tolist(),
                    }

                print(
                    "Warning: Cached projection settings do not match current request. "
                    f"Recomputing projection for hash={projection_hash}. "
                    f"(cached sequence_length={cached_sequence_length}, requested sequence_length={sequence_length})"
                )

        # Preprocess input data
        embedding_input, feature_input, transition_input, episode_indices = preprocess_input_data(
            episode_data,
            sequence_length,
            step_range_list,
            append_time,
            reproject,
            env_name,
            transition_embedding=transition_embedding,
            feature_embedding=feature_embedding,
        )

        # Compute projections
        projection_results = await asyncio.to_thread(
            compute_projections_and_clusters,
            embedding_input,
            feature_input,
            transition_input,
            episode_indices,
            sequence_length,
            step_range_list,
            projection_method,
            use_one_d_projection,
            episode_data["actions"],
            projection_props,
            projection_hash if projection_hash else "",
            joint_projection_path=joint_projection_path,
        )

        # Extract projection arrays
        projection_array = projection_results["projection_array"]
        feature_projection = projection_results["feature_projection"]
        transition_projection = projection_results["transition_projection"]

        # Compute clusters and merged points
        labels, centroids, merged_points, connections = await asyncio.to_thread(
            compute_clusters_and_merging, projection_array
        )

        episode_indices = []
        current_episode = 0
        for i, done in enumerate(episode_data["dones"]):
            episode_indices.append(current_episode)
            if done:
                current_episode += 1

        # Save projection if hash is provided
        if projection_hash is not None:
            os.makedirs(os.path.join("data", "saved_projections"), exist_ok=True)
            projection_save_path = os.path.join("data", "saved_projections", f"{projection_hash}.npz")
            print(f"Saving projection to {projection_save_path}")

            np.savez(
                projection_save_path,
                projection_array=projection_array,
                labels=labels,
                centroids=centroids,
                merged_points=merged_points,
                connections=connections,
                feature_projection=feature_projection,
                transition_projection=transition_projection,
                actions=episode_data["actions"],
                dones=episode_data["dones"],
                episode_indices=episode_indices,
                meta_sequence_length=np.array(int(sequence_length), dtype=np.int32),
                meta_step_range=np.array(str(step_range)),
                meta_reproject=np.array(bool(reproject)),
                meta_use_one_d_projection=np.array(bool(use_one_d_projection)),
                meta_append_time=np.array(bool(append_time)),
                meta_projection_props=np.array(json.dumps(projection_props or {}, sort_keys=True)),
                meta_joint_projection_path=np.array(str(joint_projection_path or "")),
            )

        # Return results
        return {
            "projection": projection_array.tolist(),
            "labels": labels.tolist(),
            "centroids": centroids.tolist(),
            "merged_points": merged_points.tolist(),
            "connections": connections.tolist(),
            "feature_projection": feature_projection.tolist(),
            "transition_projection": transition_projection.tolist(),
            "actions": episode_data["actions"].tolist(),
            "dones": episode_data["dones"].tolist(),
            "episode_indices": episode_indices,
        }

    except Exception as e:
        print(f"Error computing projection: {e}")
        traceback.print_exc()
        return {
            "projection": [],
            "labels": [],
            "centroids": [],
            "merged_points": [],
            "connections": [],
            "feature_projection": [],
            "transition_projection": [],
            "actions": [],
            "dones": [],
            "episode_indices": [],
        }


# Function to compute inverse projection
def compute_inverse_projection(
    original_data: np.ndarray,
    coords_2d: np.ndarray,
    inverse_options: InverseProjectionOptions,
    cache_key: str,
    global_model_path: str | None = None,
) -> dict[str, Any]:
    """
    Compute inverse projection and grid of samples.

    First tries a pre-trained global inverse-state model (``global_model_path``).
    If the global model's output dimension matches the observation dimension, its
    predictions are used directly for the grid reconstructions.  Otherwise (or
    when no global model is provided) a local MLP is trained on the current
    episode data.

    Args:
        original_data: Original high-dimensional data (obs), shape (N, obs_dim)
        coords_2d: 2D coordinates from forward projection, shape (N, 2)
        inverse_options: Options for inverse projection
        cache_key: Cache key for storing results
        global_model_path: Optional path to a pre-trained InverseStateProjectionHandler pkl

    Returns:
        Dictionary with inverse projection results
    """
    try:
        cache_file = INVERSE_CACHE_DIR / f"{cache_key}.json"
        model_file = INVERSE_MODELS_DIR / f"{cache_key}.pth"

        # Check if we can use cached results
        if not inverse_options.force_retrain and cache_file.exists() and model_file.exists():
            print(f"Loading cached inverse projection from {cache_file}")
            with open(cache_file) as f:
                return json.load(f)

        print("Computing inverse projection")

        obs_dim = original_data.shape[1] if len(original_data.shape) > 1 else original_data.shape[0]

        # ── Step 1: try the pre-trained global inverse-state model ────────────
        global_model_result = None
        if global_model_path and os.path.exists(global_model_path):
            try:
                from rlhfblender.projections.inverse_state_projection_handler import InverseStateProjectionHandler

                print(f"Attempting global inverse-state model: {global_model_path}")
                state_handler = InverseStateProjectionHandler()
                state_handler.load_model(global_model_path)

                # Determine grid ranges for the global model path
                if inverse_options.auto_grid_range:
                    x_min, x_max = coords_2d[:, 0].min(), coords_2d[:, 0].max()
                    y_min, y_max = coords_2d[:, 1].min(), coords_2d[:, 1].max()
                    x_margin = (x_max - x_min) * (inverse_options.grid_margin - 1) / 2
                    y_margin = (y_max - y_min) * (inverse_options.grid_margin - 1) / 2
                    gm_x_range = (x_min - x_margin, x_max + x_margin)
                    gm_y_range = (y_min - y_margin, y_max + y_margin)
                else:
                    gm_x_range = inverse_options.x_range
                    gm_y_range = inverse_options.y_range

                x = np.linspace(gm_x_range[0], gm_x_range[1], inverse_options.grid_resolution)
                y = np.linspace(gm_y_range[0], gm_y_range[1], inverse_options.grid_resolution)
                gm_grid_x, gm_grid_y = np.meshgrid(x, y)
                gm_grid_coords = np.stack([gm_grid_x.flatten(), gm_grid_y.flatten()], axis=1)

                state_preds = state_handler.predict(gm_grid_coords)
                # Flatten each state dict to a 1-D vector
                flat_states = []
                for sp in state_preds:
                    flat = []
                    for key in sorted(sp.keys()):
                        flat.extend(np.array(sp[key]).flatten().astype(np.float64))
                    flat_states.append(flat)
                gm_grid_recon = np.array(flat_states)

                state_dim = gm_grid_recon.shape[1]
                if state_dim == obs_dim:
                    print(f"Global model dim ({state_dim}) matches obs dim — using global model for reconstructions.")
                    global_model_result = {
                        "grid_recon": gm_grid_recon,
                        "grid_coords": gm_grid_coords,
                        "grid_x": gm_grid_x,
                        "grid_y": gm_grid_y,
                        "x_range": gm_x_range,
                        "y_range": gm_y_range,
                        "model_type": "global_state_model",
                    }
                else:
                    print(
                        f"Global model dim ({state_dim}) != obs dim ({obs_dim}) — "
                        "falling back to local inverse projection training."
                    )
            except Exception as gm_err:
                print(f"Global model failed ({gm_err}) — falling back to local inverse projection training.")
                traceback.print_exc()

        # ── Step 2: local MLP training (primary when no global model, fallback otherwise) ─
        if global_model_result is None:
            # Set up the inverse projection handler
            handler = InverseProjectionHandler(
                model_type=inverse_options.model_type,
                learning_rate=inverse_options.learning_rate,
                batch_size=inverse_options.batch_size,
                num_epochs=inverse_options.num_epochs,
                save_model=True,
                save_dir=str(INVERSE_MODELS_DIR),
                device=None,  # Auto-detect
            )

            # Determine suitable model type based on data shape
            if len(original_data.shape) > 2:  # Image-like data
                model_type = "cnn" if inverse_options.model_type == "auto" else inverse_options.model_type
            else:  # Vector data
                model_type = "mlp" if inverse_options.model_type == "auto" else inverse_options.model_type
                handler.model_type = model_type

            # Train the inverse projection model
            print(f"Training inverse projection model with {inverse_options.num_epochs} epochs")
            history = handler.fit(
                data=original_data, coords=coords_2d, validation_split=inverse_options.validation_split, verbose=True
            )

        # ── Step 3: assemble final grid samples ──────────────────────────────
        if global_model_result is not None:
            # Use pre-computed results from the global model
            grid_recon = global_model_result["grid_recon"]
            coords = global_model_result["grid_coords"]
            grid_x = global_model_result["grid_x"]
            grid_y = global_model_result["grid_y"]
            x_range = global_model_result["x_range"]
            y_range = global_model_result["y_range"]
            inverse_model_info = {
                "model_type": global_model_result["model_type"],
                "source": global_model_path,
                "data_shape": list(original_data.shape),
            }
            saved_model_path = global_model_path
        else:
            # Determine grid ranges for the locally trained model
            if inverse_options.auto_grid_range:
                x_min, x_max = coords_2d[:, 0].min(), coords_2d[:, 0].max()
                y_min, y_max = coords_2d[:, 1].min(), coords_2d[:, 1].max()
                x_margin = (x_max - x_min) * (inverse_options.grid_margin - 1) / 2
                y_margin = (y_max - y_min) * (inverse_options.grid_margin - 1) / 2
                x_range = (x_min - x_margin, x_max + x_margin)
                y_range = (y_min - y_margin, y_max + y_margin)
            else:
                x_range = inverse_options.x_range
                y_range = inverse_options.y_range

            # Generate grid samples
            print(f"Generating grid samples with resolution {inverse_options.grid_resolution}")
            grid_recon, coords, (grid_x, grid_y) = handler.create_latent_space_grid(
                x_range=x_range, y_range=y_range, resolution=inverse_options.grid_resolution, return_coords=True
            )

            inverse_model_info = {
                "model_type": model_type,
                "training_history": {
                    "train_loss": [float(loss) for loss in history["train_loss"]],
                    "val_loss": [float(loss) for loss in history.get("val_loss", [])],
                },
                "data_shape": list(original_data.shape),
                "num_epochs": inverse_options.num_epochs,
                "learning_rate": inverse_options.learning_rate,
                "batch_size": inverse_options.batch_size,
            }

            # Save local model
            torch.save(
                {
                    "model_state_dict": handler.model.state_dict(),
                    "model_type": model_type,
                    "data_shape": original_data.shape,
                    "hidden_dims": handler.hidden_dims,
                },
                model_file,
            )
            saved_model_path = str(model_file)

        # Convert grid data to JSON-serializable format
        grid_samples = {
            "reconstructions": grid_recon.tolist(),
            "coords": coords.tolist(),
            "grid_x": grid_x.tolist(),
            "grid_y": grid_y.tolist(),
            "x_range": list(x_range),
            "y_range": list(y_range),
            "resolution": inverse_options.grid_resolution,
        }

        results = {"inverse_model_info": inverse_model_info, "grid_samples": grid_samples, "model_path": saved_model_path}
        try:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps(results), encoding="utf-8")
        except Exception as cache_err:
            print(f"Warning: could not write inverse cache {cache_file}: {cache_err}")

        print(
            f"Inverse projection completed. Grid: {inverse_options.grid_resolution}x{inverse_options.grid_resolution}, "
            f"recon shape: {grid_recon.shape}"
        )
        return results

    except Exception as e:
        print(f"Error computing inverse projection: {e}")
        traceback.print_exc()
        return {"inverse_model_info": {}, "grid_samples": {}, "model_path": ""}


# Main function
async def generate_projections(
    experiment_id: str,
    checkpoint_step: int,
    projection_method: str = "UMAP",
    sequence_length: int = 1,
    step_range: str = "[]",
    reproject: bool = False,
    use_one_d_projection: bool = False,
    append_time: bool = False,
    projection_props: dict[str, Any] = {},
    transition_embedding: bool = True,
    feature_embedding: bool = True,
    compute_inverse: bool = False,
    inverse_options: InverseProjectionOptions = InverseProjectionOptions(),
    joint_projection_path: str | None = None,
    start_id: int = 0,
    inverse_training_obs: np.ndarray | None = None,
    inverse_training_coords: np.ndarray | None = None,
    shared_inverse_cache_key: str | None = None,
) -> dict[str, Any]:
    """
    Generate projections for episodes matching `(experiment_id, checkpoint_step, start_id)`.
    """
    sid = normalize_start_id(start_id)

    db_experiment: Experiment = await get_single_entry(
        database,
        Experiment,
        experiment_id,
        key_column="exp_name",
    )
    env_name = process_env_name(db_experiment.env_id)

    # Find available episodes
    episode_nums = get_available_episodes(experiment=db_experiment, checkpoint_step=checkpoint_step, start_id=sid)

    if not episode_nums:
        print(
            f"No episodes found for {env_name} (benchmark_id={db_experiment.id}, "
            f"checkpoint_step={checkpoint_step}, start_id={sid})"
        )
        return {
            "projection": [],
            "labels": [],
            "centroids": [],
            "merged_points": [],
            "connections": [],
            "feature_projection": [],
            "transition_projection": [],
            "inverse_results": None,
        }

    print(f"Found {len(episode_nums)} episodes (start_{sid}): {episode_nums}")

    # Create episode IDs
    episodes = [
        EpisodeID(
            env_name=env_name,
            benchmark_type="random" if db_experiment.framework == "random" else "trained",
            benchmark_id=db_experiment.id,
            checkpoint_step=checkpoint_step,
            start_id=sid,
            episode_num=episode_num,
        )
        for episode_num in episode_nums
    ]

    # Load episode data
    episode_data = await load_episode_data(episodes)
    raw_episode_obs = episode_data["obs"]
    proj_norm_cfg = (db_experiment.environment_config or {}).get("projection_normalization")
    if proj_norm_cfg is None:
        from rlhfblender.data_collection.llm_text_trajectory_env import (
            DEFAULT_TEXT_PROJECTION_NORMALIZATION,
            is_text_environment_id,
        )

        if is_text_environment_id(db_experiment.env_id):
            proj_norm_cfg = DEFAULT_TEXT_PROJECTION_NORMALIZATION
    if isinstance(proj_norm_cfg, dict) and proj_norm_cfg.get("enabled", True) and len(raw_episode_obs) > 0:
        from rlhfblender.utils.obs_normalization import StructuredObsNormalizer

        episode_data = {
            **episode_data,
            "obs": StructuredObsNormalizer(proj_norm_cfg).transform_batch(numeric_observations(raw_episode_obs)),
        }

    # Create projection hash for caching (with legacy start_0 read fallback)
    projection_hash = build_projection_hash(env_name, db_experiment.id, checkpoint_step, projection_method, sid)
    if sid == 0 and not (INVERSE_CACHE_DIR / f"{projection_hash}.npz").exists():
        legacy_hash = legacy_projection_hash(env_name, db_experiment.id, checkpoint_step, projection_method)
        if (INVERSE_CACHE_DIR / f"{legacy_hash}.npz").exists() and not compute_inverse:
            projection_hash = legacy_hash

    # Compute projection
    projection_results = await compute_projection(
        episode_data=episode_data,
        projection_method=projection_method,
        sequence_length=sequence_length,
        step_range=step_range,
        reproject=reproject,
        use_one_d_projection=use_one_d_projection,
        append_time=append_time,
        projection_props=projection_props,
        projection_hash=projection_hash,
        env_name=env_name,
        transition_embedding=transition_embedding,
        feature_embedding=feature_embedding,
        joint_projection_path=joint_projection_path,
    )

    # Compute inverse projection if requested
    inverse_results = None
    if compute_inverse and len(projection_results["projection"]) > 0:
        print("Computing inverse projection...")

        coords_2d = (
            np.asarray(inverse_training_coords, dtype=np.float64)
            if inverse_training_coords is not None and len(inverse_training_coords) > 0
            else np.array(projection_results["projection"])
        )
        original_data = (
            np.asarray(inverse_training_obs)
            if inverse_training_obs is not None and len(inverse_training_obs) > 0
            else raw_episode_obs
        )

        if len(coords_2d) != len(original_data):
            n = min(len(coords_2d), len(original_data))
            print(
                f"Warning: projection size ({len(coords_2d)}) != obs size ({len(original_data)}). "
                f"Truncating both to {n} aligned pairs for inverse projection training."
            )
            coords_2d = coords_2d[:n]
            original_data = original_data[:n]

        global_model_path = None
        joint_obs_state_dir = Path("data/saved_projections/joint_obs_state")
        if joint_obs_state_dir.exists():
            candidates = sorted(joint_obs_state_dir.glob(f"{env_name}_{db_experiment.id}_*_state_model.pkl"))
            if not candidates and sid == 0:
                candidates = sorted(joint_obs_state_dir.glob(f"{env_name}_*_state_model.pkl"))
            if candidates:
                global_model_path = str(candidates[-1])
                print(f"Found global inverse-state model: {global_model_path}")

        inv_opts = inverse_options.model_copy(deep=True)
        if joint_projection_path and inv_opts.auto_grid_range:
            try:
                print(f"Loading global bounds from joint projection: {joint_projection_path}")
                with open(joint_projection_path) as f:
                    joint_metadata = json.load(f)

                if "global_x_range" in joint_metadata and "global_y_range" in joint_metadata:
                    inv_opts.x_range = tuple(joint_metadata["global_x_range"])
                    inv_opts.y_range = tuple(joint_metadata["global_y_range"])
                    inv_opts.auto_grid_range = False
                    print(
                        f"Using global bounds from joint projection: x_range={inv_opts.x_range}, y_range={inv_opts.y_range}"
                    )
                else:
                    print("Warning: Global bounds not found in joint projection metadata, using auto-computed bounds")
            except Exception as e:
                print(f"Warning: Failed to load global bounds from joint projection: {e}")

        inverse_results = compute_inverse_projection(
            original_data=original_data,
            coords_2d=coords_2d,
            inverse_options=inv_opts,
            cache_key=shared_inverse_cache_key or (projection_hash + "_inverse"),
            global_model_path=global_model_path,
        )

    projection_results["inverse_results"] = inverse_results
    projection_results["projection_hash"] = projection_hash
    projection_results["start_id"] = sid

    return projection_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate projections and inverse projections for RLHFBlender")

    # Episode identification parameters
    parser.add_argument("--experiment-name", type=str, required=True, help="Benchmark/Experiment ID")
    parser.add_argument("--checkpoint", type=int, default=-1, help="Checkpoint step")

    # Projection parameters
    parser.add_argument("--projection-method", type=str, default="UMAP", help="Projection method to use")
    parser.add_argument("--sequence-length", type=int, default=1, help="Sequence length for projection")
    parser.add_argument("--step-range", type=str, default="[]", help="Range of steps to include, e.g. '[0,100]'")
    parser.add_argument("--reproject", action="store_true", help="Whether to reproject observations")
    parser.add_argument("--one-d-projection", action="store_true", help="Use 1D projection instead of 2D")
    parser.add_argument("--append-time", action="store_true", help="Append time information")
    parser.add_argument("--save-to", type=str, default=None, help="Custom path to save the projection")
    parser.add_argument("--n-neighbors", type=int, default=15, help="Number of neighbors for UMAP/t-SNE (if applicable)")
    parser.add_argument("--min-dist", type=float, default=0.1, help="Minimum distance for UMAP (if applicable)")
    parser.add_argument("--metric", type=str, default="euclidean", help="Distance metric for projection methods")
    parser.add_argument("--no-clustering", action="store_true", help="Skip clustering and point merging steps")
    parser.add_argument("--no-transition", action="store_true", help="Skip transition embedding computation")
    parser.add_argument("--no-feature", action="store_true", help="Skip feature embedding computation")

    # Joint projection parameter
    parser.add_argument(
        "--joint-projection-path",
        type=str,
        default=None,
        help="Path to joint projection metadata file (.json) or handler file (.pkl)",
    )

    # Inverse projection parameters
    parser.add_argument("--compute-inverse", action="store_true", help="Compute inverse projection")
    parser.add_argument(
        "--inverse-model-type", type=str, default="auto", help="Inverse model type ('auto', 'mlp', 'cnn', 'vae')"
    )
    parser.add_argument("--inverse-epochs", type=int, default=30, help="Number of epochs for inverse model training")
    parser.add_argument("--inverse-lr", type=float, default=0.001, help="Learning rate for inverse model")
    parser.add_argument("--inverse-batch-size", type=int, default=64, help="Batch size for inverse model training")
    parser.add_argument("--grid-resolution", type=int, default=20, help="Resolution of the grid for inverse projection")
    parser.add_argument("--auto-grid-range", action="store_true", help="Automatically determine grid range")
    parser.add_argument(
        "--grid-margin", type=float, default=1.5, help="Margin to add around the data when auto-computing grid range"
    )
    parser.add_argument("--x-range", type=str, default="-5,5", help="Range for x-axis in grid, format: 'min,max'")
    parser.add_argument("--y-range", type=str, default="-5,5", help="Range for y-axis in grid, format: 'min,max'")
    parser.add_argument("--force-retrain", action="store_true", help="Force retraining of inverse model even if cached")

    args = parser.parse_args()

    # Build projection properties from relevant arguments
    params = {
        "UMAP": {"n_neighbors": args.n_neighbors, "min_dist": args.min_dist, "n_components": 2, "metric": args.metric},
        "PCA": {"n_components": 2},
        "t-SNE": {"perplexity": 30, "early_exaggeration": 12, "learning_rate": 200, "n_components": 2},
        "ParametricAngleUMAP": {
            "n_neighbors": args.n_neighbors,
            "min_dist": args.min_dist,
            "n_components": 2,
            "metric": args.metric,
            "action_angle_weight": 0.5,
        },
    }

    # Parse x and y range for grid
    x_range = tuple(float(x) for x in args.x_range.split(","))
    y_range = tuple(float(y) for y in args.y_range.split(","))

    # Create inverse projection options
    inverse_options = InverseProjectionOptions(
        model_type=args.inverse_model_type,
        num_epochs=args.inverse_epochs,
        learning_rate=args.inverse_lr,
        batch_size=args.inverse_batch_size,
        grid_resolution=args.grid_resolution,
        auto_grid_range=args.auto_grid_range,
        x_range=x_range,
        y_range=y_range,
        grid_margin=args.grid_margin,
        force_retrain=args.force_retrain,
    )

    # Run the projection generation
    try:
        print(f"Generating projections for experiment_name={args.experiment_name}, checkpoint_step={args.checkpoint}")
        print(f"Using method: {args.projection_method}, sequence length: {args.sequence_length}")
        print(f"Additional options: reproject={args.reproject}, 1D={args.one_d_projection}, append_time={args.append_time}")

        if args.compute_inverse:
            print(f"Computing inverse projection with model type: {args.inverse_model_type}")
            print(f"Inverse training parameters: epochs={args.inverse_epochs}, batch_size={args.inverse_batch_size}")
            print(f"Grid parameters: resolution={args.grid_resolution}, auto_range={args.auto_grid_range}")

        # Run the main projection generation function
        projection_results = asyncio.run(
            generate_projections(
                experiment_id=args.experiment_name,
                checkpoint_step=args.checkpoint,
                projection_method=args.projection_method,
                sequence_length=args.sequence_length,
                step_range=args.step_range,
                reproject=args.reproject,
                use_one_d_projection=args.one_d_projection,
                append_time=args.append_time,
                projection_props=params[args.projection_method],
                transition_embedding=not args.no_transition,
                feature_embedding=not args.no_feature,
                compute_inverse=args.compute_inverse,
                inverse_options=inverse_options,
                joint_projection_path=args.joint_projection_path,
            )
        )
        save_path = projection_results.get(
            "projection_hash", f"{args.experiment_name}_{args.checkpoint}_{args.projection_method}"
        )

        # Check if we got valid results
        if projection_results["projection"] and len(projection_results["projection"]) > 0:
            print(f"Projection generated with {len(projection_results['projection'])} points")

            # Check inverse results
            if args.compute_inverse and projection_results["inverse_results"]:
                print("Inverse projection successfully computed")
                inverse_model_info = projection_results["inverse_results"]["inverse_model_info"]
                grid_samples = projection_results["inverse_results"]["grid_samples"]
                model_path = projection_results["inverse_results"]["model_path"]

                print(f"Inverse model type: {inverse_model_info.get('model_type', 'unknown')}")
                print(
                    f"Final training loss: {inverse_model_info.get('training_history', {}).get('train_loss', [])[-1] if inverse_model_info.get('training_history', {}).get('train_loss', []) else 'N/A'}"
                )
                print(f"Grid samples: {grid_samples.get('resolution', 0)}x{grid_samples.get('resolution', 0)} grid")
                print(f"Model saved at: {model_path}")

        json_path = os.path.join("data", "saved_projections", f"{save_path}.json")
        os.makedirs(os.path.dirname(json_path), exist_ok=True)

        # Convert numpy arrays to lists for JSON serialization
        json_results = {}
        for key, value in projection_results.items():
            if key == "inverse_results":
                # Already in JSON-serializable format
                json_results[key] = value
            elif hasattr(value, "tolist"):  # Convert numpy arrays to lists
                json_results[key] = value.tolist()
            else:
                json_results[key] = value

        with open(json_path, "w") as f:
            json.dump(json_results, f)
        print(f"Results saved as JSON to {json_path}")

        print("Projection generation completed successfully.")
    except Exception as e:
        print(f"Error generating projections: {e}")
        traceback.print_exc()
        sys.exit(1)
