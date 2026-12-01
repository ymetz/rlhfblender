import inspect
import json
import os
import pickle

import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, LocallyLinearEmbedding


def _get_umap_class():
    import umap

    return umap.UMAP


def _get_parametric_umap():
    from rlhfblender.projections.parametric_umap import ParametricUMAP, load_ParametricUMAP

    return ParametricUMAP, load_ParametricUMAP


class ProjectionHandler:
    """
    Embedding Visualization Helper with support for joint projections
    """

    def __init__(self, projection_method: str = "UMAP", projection_props: dict = None, **kwargs):
        self.in_fitting = None
        self.is_fitted = False
        self.joint_projection_path = kwargs.get("joint_projection_path", None)
        self.projection_results = None  # Store projection results consistently
        self.state_model_path = None  # Path to inverse state projection model for joint obs-state projections

        # If a joint projection path is provided, load it
        if self.joint_projection_path:
            self.load_joint_projection(self.joint_projection_path)
        else:
            self.set_embedding_method(projection_method, projection_props)

        self.save_embedding = False
        self.save_embedding_path = None

    def set_embedding_props(self, projection_props: dict, **kwargs):
        if "save_embedding" in kwargs:
            self.save_embedding = kwargs["save_embedding"]
            kwargs.pop("save_embedding")
        if "save_embedding_path" in kwargs:
            # Overwrite the default settings with the stored model
            self.save_embedding_path = kwargs.pop("save_embedding_path")
            # If path is not empty, load the embedding from the path
            if self.save_embedding_path != "" and (
                self.embedding_method.__class__.__name__ == "ParametricUMAP"
                or self.embedding_method.__class__.__name__ == "ParametricAngleUMAP"
            ):
                _, load_parametric_umap = _get_parametric_umap()
                self.embedding_method = load_parametric_umap(
                    os.path.join("data", "saved_embeddings", "parametric_embedding", self.save_embedding_path)
                )

    def set_embedding_method(self, embedding_method: str, projection_props: dict = None):
        projection_props = projection_props if projection_props else {}
        embedding_class = None

        if embedding_method == "UMAP":
            embedding_class = _get_umap_class()
        elif embedding_method == "ParametricUMAP":
            embedding_class, _ = _get_parametric_umap()
        elif embedding_method == "t-SNE":
            embedding_class = TSNE
        elif embedding_method == "LLE":
            embedding_class = LocallyLinearEmbedding
        elif embedding_method == "PCA":
            embedding_class = PCA
        else:
            raise ValueError(f"Unknown embedding method: {embedding_method}")

        # Get valid parameters by inspecting the class signature
        signature = inspect.signature(embedding_class.__init__)
        valid_params = set(signature.parameters.keys()) - {"self"}

        # Filter projection_props to only include valid parameters
        filtered_props = {k: v for k, v in projection_props.items() if k in valid_params}

        # Set default n_components if not specified and it's a valid parameter
        if "n_components" in valid_params and "n_components" not in filtered_props:
            filtered_props["n_components"] = 2
        if embedding_method == "UMAP":
            if "random_state" in valid_params and "random_state" not in filtered_props:
                filtered_props["random_state"] = 42
            if "transform_seed" in valid_params and "transform_seed" not in filtered_props:
                filtered_props["transform_seed"] = 42

        # Initialize the embedding method with the filtered properties
        self.embedding_method = embedding_class(**filtered_props)

    def load_joint_projection(self, joint_projection_path: str):
        """
        Load a pre-fitted joint projection.

        Args:
            joint_projection_path: Path to the joint projection metadata file or handler pickle file
        """
        print(f"Loading joint projection from: {joint_projection_path}")

        if joint_projection_path.endswith(".json"):
            # Load from metadata file
            with open(joint_projection_path) as f:
                metadata = json.load(f)

            # Handle joint observation-state projection format
            if "state_model_path" in metadata:
                # Load the underlying observation projection first
                obs_proj_metadata_path = metadata["observation_projection_metadata"]
                if not os.path.exists(obs_proj_metadata_path):
                    raise FileNotFoundError(f"Observation projection metadata not found: {obs_proj_metadata_path}")

                # Recursively load the observation projection
                self.load_joint_projection(obs_proj_metadata_path)

                # Store reference to state model for later use if needed
                self.state_model_path = metadata["state_model_path"]
                return

            # Handle old observation projection format
            elif "handler_path" in metadata:
                handler_path = metadata["handler_path"]
                if not os.path.exists(handler_path):
                    raise FileNotFoundError(f"Joint projection handler not found: {handler_path}")

                # Load the fitted handler data
                with open(handler_path, "rb") as f:
                    save_data = pickle.load(f)

                # Handle both old format (direct handler) and new format (save_data dict)
                if isinstance(save_data, dict):
                    # New format
                    self.embedding_method = save_data["embedding_method"]
                    self.projection_results = save_data["projection_results"]
                    self.is_fitted = save_data.get("is_fitted", True)
                else:
                    # Old format - save_data is the handler itself
                    fitted_handler = save_data
                    self.embedding_method = fitted_handler.embedding_method
                    self.projection_results = getattr(fitted_handler, "projection_results", None)
                    # Try to get results from method-specific storage if not available
                    if self.projection_results is None and hasattr(fitted_handler.embedding_method, "embedding_"):
                        self.projection_results = fitted_handler.embedding_method.embedding_
                    self.is_fitted = True

                print(f"Loaded observation projection: {metadata['projection_method']}")
                print(f"Experiment: {metadata['experiment_name']}")
                print(f"Checkpoints: {metadata['checkpoints']}")
                return

            else:
                raise ValueError(
                    "Unsupported joint projection format - missing required metadata keys (need either 'state_model_path' or 'handler_path')"
                )

    def fit(self, data: np.ndarray, sequence_length: int, step_range=None, episode_indices=None, actions=None, suffix=""):
        """
        Fit the embedding method to the data.

        If a joint projection has been loaded, this will transform the data using the pre-fitted model
        instead of fitting a new one.
        """
        if step_range:
            data = data[step_range[0] : step_range[1]]

        # Estimators expect one row per timestep, including for grid/image
        # observations and scalar transition probabilities. Never squeeze away
        # the sample axis (e.g. a one-step demonstration).
        data = np.asarray(data, dtype=np.float64)
        if data.ndim == 0 or len(data) == 0:
            raise ValueError("Cannot project empty observations")
        data = data.reshape(len(data), -1)
        if sequence_length > 1:
            # Pad the history so projection rows stay aligned with actions and
            # episode indices, even for sequences shorter than the window.
            padded = np.pad(data, ((sequence_length - 1, 0), (0, 0)), mode="edge")
            data = np.stack([padded[i : i + sequence_length].ravel() for i in range(len(data))])

        # If we have high dimensional data, first apply PCA before the UMAP embedding
        if np.prod(data.shape[1:]) > 100 and self.embedding_method.__class__.__name__ != "PCA":
            pca = PCA(n_components=min(50, *data.shape))
            data = pca.fit_transform(data.reshape(data.shape[0], np.prod(data.shape[1:])))

        self.in_fitting = True

        if episode_indices is not None:
            data = np.concatenate((data, np.expand_dims(episode_indices, -1)), axis=1)

        if actions is not None:
            pass
            # data = np.concatenate((data, np.expand_dims(actions, -1)), axis=1)

        # Check if we're using a pre-fitted joint projection
        if self.is_fitted:
            print("Using pre-fitted joint projection for transformation...")
            if hasattr(self.embedding_method, "transform") or getattr(self, "_fitted_row_lookup", None):
                projected_data = self._transform_deduplicated(data)
            else:
                print("Warning: Pre-fitted model doesn't support transform. Results may be inconsistent.")
                projected_data = self.embedding_method.fit_transform(data)

            self.projection_results = projected_data

        else:
            # Normal fitting process
            if self.save_embedding_path != "" and (self.embedding_method.__class__.__name__ == "ParametricUMAP"):
                projected_data = self._transform_deduplicated(data)
            else:
                if isinstance(self.embedding_method, PCA):
                    dimensions = self.embedding_method.n_components
                    self.embedding_method.n_components = min(dimensions, *data.shape)
                    projected_data = self.embedding_method.fit_transform(data)
                    projected_data = np.pad(projected_data, ((0, 0), (0, dimensions - projected_data.shape[1])))
                    self.embedding_method.n_components = dimensions
                else:
                    projected_data = self.embedding_method.fit_transform(data)

            # Snap identical input observations (e.g., shared starting states across rollouts/checkpoints)
            # to bit-identical 2D coordinates and cache fitted lookup for exact cross-checkpoint reuse.
            projected_data = self._canonicalize_and_cache_fitted_rows(data, projected_data)

            self.projection_results = projected_data

            if hasattr(self.embedding_method, "embedding_"):
                self.embedding_method.embedding_ = projected_data

            if self.save_embedding and (
                self.embedding_method.__class__.__name__ == "ParametricUMAP"
                or self.embedding_method.__class__.__name__ == "ParametricAngleUMAP"
            ):
                self.embedding_method.save(
                    os.path.join(
                        "data", "saved_embeddings", "parametric_embedding", "overwrite_" + self.save_embedding_path + suffix
                    )
                )

        self.in_fitting = False
        return self.projection_results

    @staticmethod
    def _deduplicate_rows(data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rounded = np.round(np.asarray(data, dtype=np.float64), 6)
        unique_rows, inverse_idx = np.unique(rounded, axis=0, return_inverse=True)
        unique_first_idx = np.zeros(len(unique_rows), dtype=int)
        seen: set[int] = set()
        for row_i, u_i in enumerate(inverse_idx):
            u_int = int(u_i)
            if u_int not in seen:
                seen.add(u_int)
                unique_first_idx[u_int] = row_i
        return unique_first_idx, inverse_idx

    def _canonicalize_and_cache_fitted_rows(self, data: np.ndarray, projected_data: np.ndarray) -> np.ndarray:
        arr = np.asarray(data, dtype=np.float64)
        proj = np.asarray(projected_data)
        if arr.ndim != 2 or len(arr) == 0 or len(proj) != len(arr):
            return projected_data
        unique_first_idx, inverse_idx = self._deduplicate_rows(arr)
        canonical_unique = proj[unique_first_idx]
        canonical_proj = canonical_unique[inverse_idx]
        rounded_unique = np.round(arr[unique_first_idx], 6)
        lookup: dict[bytes, np.ndarray] = {}
        for r_row, p_row in zip(rounded_unique, canonical_unique, strict=False):
            lookup[np.ascontiguousarray(r_row, dtype=np.float64).tobytes()] = p_row.copy()
        self._fitted_row_lookup = lookup
        return canonical_proj

    def _transform_deduplicated(self, data: np.ndarray) -> np.ndarray:
        arr = np.asarray(data, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        elif arr.ndim > 2:
            arr = arr.reshape(len(arr), -1)
        unique_first_idx, inverse_idx = self._deduplicate_rows(arr)
        unique_inputs = arr[unique_first_idx]
        rounded_unique = np.round(unique_inputs, 6)
        lookup: dict[bytes, np.ndarray] = getattr(self, "_fitted_row_lookup", None) or {}

        out_unique: list[np.ndarray | None] = [None] * len(unique_inputs)
        missing_positions: list[int] = []
        for idx, r_row in enumerate(rounded_unique):
            key = np.ascontiguousarray(r_row, dtype=np.float64).tobytes()
            cached = lookup.get(key)
            if cached is not None:
                out_unique[idx] = cached
            else:
                missing_positions.append(idx)

        if missing_positions:
            if not hasattr(self.embedding_method, "transform"):
                raise ValueError(f"Transform not supported for {self.embedding_method.__class__.__name__}")
            missing_inputs = unique_inputs[missing_positions]
            transformed_missing = np.asarray(self.embedding_method.transform(missing_inputs))
            if isinstance(self.embedding_method, PCA):
                target_dim = getattr(self.embedding_method, "n_components", transformed_missing.shape[1])
                if transformed_missing.shape[1] < target_dim:
                    transformed_missing = np.pad(
                        transformed_missing,
                        ((0, 0), (0, target_dim - transformed_missing.shape[1])),
                    )
            for pos, proj_row in zip(missing_positions, transformed_missing, strict=False):
                out_unique[pos] = proj_row

        stacked_unique = np.stack([row for row in out_unique if row is not None], axis=0)
        return stacked_unique[inverse_idx]

    def transform(self, data: np.array):
        """
        Transform new data using the fitted embedding method, preserving exact 2D coordinates
        for identical input observations (e.g., shared starting states).
        """
        if not self.is_fitted and not hasattr(self.embedding_method, "transform") and not getattr(self, "_fitted_row_lookup", None):
            raise ValueError("Embedding method is not fitted or doesn't support transformation")

        return self._transform_deduplicated(data)

    def get_state(self):
        """
        Return the current state of the embedding method.
        """
        # Try to get results from our consistent storage first
        if self.projection_results is not None:
            return self.projection_results

        # Fall back to method-specific storage for backwards compatibility
        if hasattr(self.embedding_method, "embedding_"):
            return self.embedding_method.embedding_

        # If neither exists, return None
        return None

    def is_fitting(self):
        """
        Return whether the embedding method is currently fitting.
        """
        return self.in_fitting

    @staticmethod
    def load_joint_projection_results(joint_projection_path: str) -> dict:
        """
        Load the results of a joint projection (coordinates for each checkpoint).

        Args:
            joint_projection_path: Path to the joint projection metadata file

        Returns:
            Dictionary with checkpoint coordinates and metadata
        """
        if joint_projection_path.endswith(".json"):
            with open(joint_projection_path) as f:
                metadata = json.load(f)

            results_path = metadata["results_path"]
            if not os.path.exists(results_path):
                raise FileNotFoundError(f"Joint projection results not found: {results_path}")

            # Load the projection results
            results_data = np.load(results_path)

            # Extract per-checkpoint coordinates
            checkpoint_coords = {}
            for checkpoint in metadata["checkpoints"]:
                key = f"checkpoint_{checkpoint}"
                if key in results_data:
                    checkpoint_coords[checkpoint] = results_data[key]

            return {"metadata": metadata, "checkpoint_coordinates": checkpoint_coords, "checkpoints": metadata["checkpoints"]}
        else:
            raise ValueError("Joint projection path must be a .json metadata file")

    @staticmethod
    def get_available_embedding_methods() -> list[str]:
        """
        Return a list of all available embedding methods.
        """
        return ["UMAP", "ParametricUMAP", "ParametricAngleUMAP", "t-SNE", "LLE"]

    @staticmethod
    def get_embedding_method_params(embedding_method: str) -> dict:
        """
        Return the parameters of the embedding method.
        """
        param_dict = {}
        if embedding_method == "UMAP":
            module = _get_umap_class()
        elif embedding_method == "ParametricUMAP":
            module, _ = _get_parametric_umap()
        elif embedding_method == "t-SNE":
            module = TSNE
        elif embedding_method == "LLE":
            module = LocallyLinearEmbedding
        elif embedding_method == "PCA":
            module = PCA
        else:
            raise ValueError(f"Unknown embedding method: {embedding_method}")
        for param in inspect.signature(module.__init__).parameters.values():
            if not param.default == inspect.Signature.empty and ProjectionHandler.is_jsonable(param.default):
                param_dict[param.name] = param.default
        return param_dict

    @staticmethod
    def is_jsonable(x) -> bool:
        """
        Check if a value is JSONable.
        """
        try:
            json.dumps(x)
            return True
        except (TypeError, OverflowError):
            return False
