import base64
import math
import os
from io import BytesIO

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from matplotlib.colors import LinearSegmentedColormap, Normalize
from scipy.interpolate import Rbf, griddata
from scipy.ndimage import gaussian_filter
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from rlhfblender.projections.inverse_projection_architectures import get_inverse_model


class InverseProjectionHandler:
    """
    Handler for inverse projection tasks. Takes 2D coordinates from dimensionality
    reduction techniques and maps them back to the original high-dimensional space.
    """

    def __init__(
        self,
        model_type="auto",
        hidden_dims=None,
        learning_rate=0.001,
        batch_size=64,
        num_epochs=30,
        device=None,
        save_model=True,
        save_dir="models",
        weight_decay=0.01,
        use_scheduler=True,
        warmup_epochs=3,
        min_lr_ratio=0.1,
    ):
        """
        Initialize the inverse projection handler.

        Args:
            model_type: Type of model to use ('auto', 'mlp', 'cnn', 'vae')
            hidden_dims: List of hidden dimensions for MLP and VAE models
            learning_rate: Initial learning rate for the optimizer
            batch_size: Batch size for training
            num_epochs: Number of epochs for training
            device: Device to use for training ('cuda', 'cpu', or None for auto-detection)
            save_model: Whether to save the trained model
            save_dir: Directory to save the trained model
            weight_decay: Weight decay for AdamW optimizer
            use_scheduler: Whether to use learning rate scheduler
            warmup_epochs: Number of epochs for linear warmup
            min_lr_ratio: Minimum learning rate as ratio of initial learning rate
        """
        self.model_type = model_type
        self.hidden_dims = hidden_dims
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.num_epochs = num_epochs
        self.save_model = save_model
        self.save_dir = save_dir
        self.weight_decay = weight_decay
        self.use_scheduler = use_scheduler
        self.warmup_epochs = warmup_epochs
        self.min_lr_ratio = min_lr_ratio

        # Auto-detect device if not specified
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.model = None
        self.optimizer = None
        self.scheduler = None
        self.loss_fn = nn.MSELoss()
        self.scaler = None  # For potential data scaling/normalization

        # Create save directory if it doesn't exist
        if self.save_model and not os.path.exists(self.save_dir):
            os.makedirs(self.save_dir)

    def _create_scheduler(self, total_steps):
        """
        Create a learning rate scheduler with linear warmup followed by linear decay.

        Args:
            total_steps: Total number of training steps
        """
        if not self.use_scheduler:
            return None

        warmup_steps = self.warmup_epochs * (total_steps // self.num_epochs)
        decay_steps = total_steps - warmup_steps
        min_lr = self.learning_rate * self.min_lr_ratio

        def lr_lambda(step):
            if step < warmup_steps:
                # Linear warmup
                return step / warmup_steps
            else:
                # Linear decay
                progress = (step - warmup_steps) / decay_steps
                return max(self.min_lr_ratio, 1.0 - progress * (1.0 - self.min_lr_ratio))

        return optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)

    def fit(self, data, coords, validation_split=0.1, verbose=True):
        """
        Fit the inverse projection model to map from 2D coordinates to original data.

        Args:
            data: Original high-dimensional data (numpy array or torch tensor)
            coords: 2D coordinates from projection (numpy array or torch tensor)
            validation_split: Fraction of data to use for validation
            verbose: Whether to print training progress

        Returns:
            Dictionary of training history (loss values per epoch and learning rates)
        """
        # Convert data to PyTorch tensors if needed
        if isinstance(data, np.ndarray):
            data = torch.from_numpy(data).float()
        if isinstance(coords, np.ndarray):
            coords = torch.from_numpy(coords).float()

        # Get data shape to determine the model architecture
        data_shape = data.shape

        # Initialize the model based on the data shape
        self.model = get_inverse_model(data_shape, self.model_type)
        if self.hidden_dims is not None and self.model_type in ["mlp", "vae"]:
            # Reinitialize with custom hidden dimensions if specified
            if self.model_type == "mlp":
                self.model = get_inverse_model(data_shape, "mlp", self.hidden_dims)
            elif self.model_type == "vae":
                self.model = get_inverse_model(data_shape, "vae", self.hidden_dims)

        self.model = self.model.to(self.device)

        # Initialize AdamW optimizer with weight decay
        self.optimizer = optim.AdamW(self.model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)

        # Prepare data for training
        dataset = TensorDataset(coords, data)

        # Split into training and validation sets
        val_size = int(len(dataset) * validation_split)
        train_size = len(dataset) - val_size
        train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])

        # drop_last=True prevents BatchNorm1d from receiving a single-sample batch
        # (which would raise "Expected more than 1 value per channel when training").
        effective_batch_size = max(2, min(self.batch_size, train_size))
        train_loader = DataLoader(train_dataset, batch_size=effective_batch_size, shuffle=True, drop_last=True)
        val_loader = DataLoader(val_dataset, batch_size=max(1, min(effective_batch_size, max(1, val_size))), shuffle=False, drop_last=False)

        if len(train_loader) == 0:
            raise ValueError(
                f"Training dataset ({train_size} samples) is too small for batch_size={self.batch_size}. "
                "Reduce batch_size or collect more data."
            )

        # Calculate total steps for scheduler
        total_steps = len(train_loader) * self.num_epochs

        # Initialize learning rate scheduler
        self.scheduler = self._create_scheduler(total_steps)

        # Training history
        history = {"train_loss": [], "val_loss": [], "learning_rates": []}

        # Training loop
        for epoch in range(self.num_epochs):
            # Training phase
            self.model.train()
            train_loss = 0
            epoch_lrs = []

            pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{self.num_epochs}", disable=not verbose)

            for batch_coords, batch_data in pbar:
                batch_coords, batch_data = batch_coords.to(self.device), batch_data.to(self.device)

                # Forward pass
                reconstructed = self.model(batch_coords)

                # Compute loss
                loss = self.loss_fn(reconstructed, batch_data)

                # Backward pass and optimize
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

                # Update learning rate scheduler
                if self.scheduler is not None:
                    current_lr = self.scheduler.get_last_lr()[0]
                    epoch_lrs.append(current_lr)
                    self.scheduler.step()
                else:
                    epoch_lrs.append(self.learning_rate)

                train_loss += loss.item() * batch_coords.size(0)

                # Update progress bar with current learning rate
                current_lr = epoch_lrs[-1] if epoch_lrs else self.learning_rate
                pbar.set_postfix({"loss": loss.item(), "lr": f"{current_lr:.2e}"})

            train_loss /= len(train_dataset)
            history["train_loss"].append(train_loss)
            history["learning_rates"].append(np.mean(epoch_lrs))

            # Validation phase
            if val_size > 0:
                self.model.eval()
                val_loss = 0

                with torch.no_grad():
                    for batch_coords, batch_data in val_loader:
                        batch_coords, batch_data = batch_coords.to(self.device), batch_data.to(self.device)
                        reconstructed = self.model(batch_coords)
                        loss = self.loss_fn(reconstructed, batch_data)
                        val_loss += loss.item() * batch_coords.size(0)

                val_loss /= len(val_dataset)
                history["val_loss"].append(val_loss)

                if verbose:
                    current_lr = history["learning_rates"][-1]
                    print(
                        f"Epoch {epoch+1}/{self.num_epochs}, "
                        f"Train Loss: {train_loss:.4f}, "
                        f"Val Loss: {val_loss:.4f}, "
                        f"LR: {current_lr:.2e}"
                    )
            else:
                if verbose:
                    current_lr = history["learning_rates"][-1]
                    print(f"Epoch {epoch+1}/{self.num_epochs}, " f"Train Loss: {train_loss:.4f}, " f"LR: {current_lr:.2e}")

        # Save the model if requested
        if self.save_model:
            model_file = os.path.join(self.save_dir, f"inverse_projection_{self.model_type}.pth")
            torch.save(
                {
                    "model_state_dict": self.model.state_dict(),
                    "model_type": self.model_type,
                    "data_shape": data_shape,
                    "hidden_dims": self.hidden_dims,
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler else None,
                    "weight_decay": self.weight_decay,
                    "use_scheduler": self.use_scheduler,
                    "warmup_epochs": self.warmup_epochs,
                    "min_lr_ratio": self.min_lr_ratio,
                },
                model_file,
            )
            if verbose:
                print(f"Model saved to {model_file}")

        return history

    def predict(self, coords):
        """
        Predict the original data points from 2D coordinates.

        Args:
            coords: 2D coordinates (numpy array or torch tensor)

        Returns:
            Predicted original data points
        """
        if self.model is None:
            raise ValueError("Model not trained yet. Call fit() first.")

        # Convert to PyTorch tensor if needed
        if isinstance(coords, np.ndarray):
            coords = torch.from_numpy(coords).float()

        # Move to device
        coords = coords.to(self.device)

        # Set model to evaluation mode
        self.model.eval()

        # Predict
        with torch.no_grad():
            predictions = self.model(coords)

        # Return as numpy array
        return predictions.cpu().numpy()

    def visualize_reconstructions(self, coords, original_data=None, num_samples=5, figsize=(15, 5)):
        """
        Visualize reconstructions from 2D coordinates.

        Args:
            coords: 2D coordinates
            original_data: Original data for comparison (optional)
            num_samples: Number of samples to visualize
            figsize: Figure size
        """
        if self.model is None:
            raise ValueError("Model not trained yet. Call fit() first.")

        # Get reconstructions
        reconstructions = self.predict(coords[:num_samples])

        # Determine if we're dealing with images
        is_image = len(reconstructions.shape) > 2

        # Create figure
        if is_image:
            fig, axes = plt.subplots(2 if original_data is not None else 1, num_samples, figsize=figsize)

            for i in range(num_samples):
                # Plot reconstruction
                recon_img = reconstructions[i]
                # Transpose if needed (channels last to channels first)
                if recon_img.shape[0] not in [1, 3]:
                    recon_img = np.transpose(recon_img, (1, 2, 0))

                if original_data is not None:
                    axes[1, i].imshow(recon_img)
                    axes[1, i].set_title(f"Reconstruction {i+1}")
                    axes[1, i].axis("off")

                    # Plot original
                    orig_img = original_data[i]
                    if orig_img.shape[0] not in [1, 3]:
                        orig_img = np.transpose(orig_img, (1, 2, 0))
                    axes[0, i].imshow(orig_img)
                    axes[0, i].set_title(f"Original {i+1}")
                    axes[0, i].axis("off")
                else:
                    axes[i].imshow(recon_img)
                    axes[i].set_title(f"Reconstruction {i+1}")
                    axes[i].axis("off")
        else:
            # For non-image data, create a simple plot of feature values
            fig, axes = plt.subplots(2 if original_data is not None else 1, 1, figsize=figsize)

            for i in range(num_samples):
                # Plot reconstruction
                if original_data is not None:
                    axes[1].plot(reconstructions[i], label=f"Reconstruction {i+1}")
                    # Plot original
                    axes[0].plot(original_data[i], label=f"Original {i+1}")
                else:
                    axes.plot(reconstructions[i], label=f"Reconstruction {i+1}")

            if original_data is not None:
                axes[0].set_title("Original Data")
                axes[0].legend()
                axes[1].set_title("Reconstructions")
                axes[1].legend()
            else:
                axes.set_title("Reconstructions")
                axes.legend()

        plt.tight_layout()
        plt.show()

    def load_model(self, model_path):
        """
        Load a trained model from a file.

        Args:
            model_path: Path to the saved model
        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")

        # Load the checkpoint
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)

        # Extract model information
        model_type = checkpoint.get("model_type", "mlp")
        data_shape = checkpoint.get("data_shape")
        hidden_dims = checkpoint.get("hidden_dims")

        # Initialize the model
        self.model_type = model_type
        self.hidden_dims = hidden_dims
        self.model = get_inverse_model(data_shape, model_type)

        # Load the state dict
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model = self.model.to(self.device)

        # Set to evaluation mode
        self.model.eval()

        print(f"Model loaded from {model_path}")

    def create_latent_space_grid(self, x_range=(-5, 5), y_range=(-5, 5), resolution=20, return_coords=False):
        """
        Create a grid in the latent space and generate reconstructions for visualization.

        Args:
            x_range: Range for x-axis
            y_range: Range for y-axis
            resolution: Number of points per dimension
            return_coords: Whether to return the grid coordinates

        Returns:
            Grid of reconstructions and optionally grid coordinates
        """
        if self.model is None:
            raise ValueError("Model not trained yet. Call fit() first.")

        # Create grid
        x = np.linspace(x_range[0], x_range[1], resolution)
        y = np.linspace(y_range[0], y_range[1], resolution)
        grid_x, grid_y = np.meshgrid(x, y)

        # Flatten grid to list of coordinates
        coords = np.stack((grid_x.flatten(), grid_y.flatten()), axis=1)

        # Generate reconstructions
        reconstructions = self.predict(coords)

        if return_coords:
            return reconstructions, coords, (grid_x, grid_y)
        return reconstructions

    @staticmethod
    def precompute_interpolated_surface(
        grid_coords,
        grid_values,
        additional_coords=None,
        additional_values=None,
        resolution=400,
        method="linear",
        mask_radius=None,
        global_x_range=None,
        global_y_range=None,
        cmap="viridis",
        value_range=None,
    ):
        """
        Creates an interpolated surface prioritizing original data over grid data.
        """
        # Convert to numpy arrays
        grid_coords = np.array(grid_coords)
        grid_values = np.array(grid_values)

        # If we have original data points to incorporate
        if additional_coords is not None and additional_values is not None:
            additional_coords = np.array(additional_coords)
            additional_values = np.array(additional_values)

            # Calculate optimal mask_radius if not provided
            if mask_radius is None:
                # Compute average distance between neighboring grid points
                from scipy.spatial import KDTree

                tree = KDTree(grid_coords)
                distances, _ = tree.query(grid_coords, k=5)  # query k=5 nearest neighbors
                avg_dist = np.mean(distances[:, 1:])  # exclude self-distance (first column)
                mask_radius = avg_dist * 0.75  # 75% of average distance is a good default

            # Create a mask for grid points that should be excluded
            grid_mask = np.ones(len(grid_coords), dtype=bool)

            # For each original point, mask nearby grid points
            for orig_coord in additional_coords:
                distances = np.sqrt(np.sum((grid_coords - orig_coord) ** 2, axis=1))
                grid_mask = grid_mask & (distances >= mask_radius)

            # Apply the mask to keep only grid points that are far from original points
            masked_grid_coords = grid_coords[grid_mask]
            masked_grid_values = grid_values[grid_mask]

            # Combine masked grid points with original points
            points = np.vstack((masked_grid_coords, additional_coords))
            values = np.append(masked_grid_values, additional_values)
        else:
            # If no original points, use all grid points
            points = grid_coords
            values = grid_values

        # Use global bounds if provided, otherwise compute from data
        if global_x_range is not None and global_y_range is not None:
            x_min, x_max = global_x_range
            y_min, y_max = global_y_range
        else:
            x_min, x_max = min(points[:, 0]), max(points[:, 0])
            y_min, y_max = min(points[:, 1]), max(points[:, 1])

        # Add half-cell buffer so pixel edges align with domain edges
        # Using resolution cells across the range => (resolution-1) intervals
        dx = (x_max - x_min) / max(resolution - 1, 1)
        dy = (y_max - y_min) / max(resolution - 1, 1)
        x_buffer = dx / 2.0
        y_buffer = dy / 2.0

        xi = np.linspace(x_min - x_buffer, x_max + x_buffer, resolution)
        yi = np.linspace(y_min - y_buffer, y_max + y_buffer, resolution)
        xi_grid, yi_grid = np.meshgrid(xi, yi)

        # Perform the interpolation (fill NaNs outside the convex hull BEFORE smoothing)
        if method == "rbf":
            rbf = Rbf(points[:, 0], points[:, 1], values, function="multiquadric")
            zi_grid = rbf(xi_grid, yi_grid)
        else:
            try:
                zi_grid = griddata(points, values, (xi_grid, yi_grid), method=method)
            except Exception:
                zi_grid = griddata(points, values, (xi_grid, yi_grid), method="nearest")

            if np.any(np.isnan(zi_grid)):
                zi_grid_nearest = griddata(points, values, (xi_grid, yi_grid), method="nearest")
                zi_grid = np.where(np.isnan(zi_grid), zi_grid_nearest, zi_grid)

        effective_sigma = 1.5 * (resolution / 500.0)
        zi_grid = gaussian_filter(zi_grid, sigma=effective_sigma)

        # Prepare plotting metadata
        if value_range is not None:
            vmin, vmax = value_range
        else:
            vmin = float(np.min(values))
            vmax = float(np.max(values))

        # Guard against degenerate ranges (e.g. uniform values)
        if math.isclose(vmin, vmax):
            epsilon = abs(vmin) * 1e-6 + 1e-6
            vmin -= epsilon
            vmax += epsilon

        _, colormap = InverseProjectionHandler.resolve_vsup_colormap(cmap)
        norm = Normalize(vmin=vmin, vmax=vmax)
        rgba = colormap(np.clip(norm(zi_grid), 0.0, 1.0))

        # Export exact pixel-aligned PNG without Matplotlib figure aspect letterboxing
        buf = BytesIO()
        plt.imsave(buf, np.flipud(rgba), format="png")
        buf.seek(0)
        img_str = base64.b64encode(buf.read()).decode("utf-8")

        # Return metadata along with the image
        return {
            "image": img_str,
            "min_value": float(min(values)),
            "max_value": float(max(values)),
            "x_range": [float(x_min) - x_buffer, float(x_max) + x_buffer],
            "y_range": [float(y_min) - y_buffer, float(y_max) + y_buffer],
            "point_count": len(points),
            "interpolation_method": method,
            "mask_radius": float(mask_radius) if mask_radius is not None else None,
            "original_points_count": len(additional_coords) if additional_coords is not None else 0,
            "grid_points_used": len(masked_grid_coords) if additional_coords is not None else len(grid_coords),
        }

    CIVIDIS_STOPS = np.array(
        [
            [0.000, 0.125, 0.318],
            [0.039, 0.196, 0.416],
            [0.169, 0.267, 0.431],
            [0.302, 0.337, 0.427],
            [0.412, 0.412, 0.439],
            [0.498, 0.486, 0.459],
            [0.580, 0.561, 0.471],
            [0.678, 0.643, 0.463],
            [0.792, 0.729, 0.416],
            [0.918, 0.820, 0.337],
            [0.992, 0.918, 0.271],
        ],
        dtype=float,
    )

    @staticmethod
    def normalize_color_scale_name(color_scale: str | None) -> str:
        """Normalize user/API color_scale identifiers to canonical names."""
        raw = (color_scale or "cividis").strip().lower()
        aliases = {
            "cividis": "cividis",
            "default": "cividis",
            "viridis": "viridis",
            "plasma": "plasma",
            "rdylbu": "rdylbu",
            "rdylbu_r": "rdylbu",
            "coolwarm": "rdylbu",
            "rd_bu": "RdBu_r",
            "rdbu_r": "RdBu_r",
        }
        if raw in aliases:
            return aliases[raw]
        try:
            plt.get_cmap(color_scale)
            return str(color_scale).strip()
        except Exception:
            return "cividis"

    @staticmethod
    def resolve_vsup_colormap(color_scale: str | None = "cividis"):
        """Return (canonical_name, matplotlib Colormap) for the requested scale."""
        canonical = InverseProjectionHandler.normalize_color_scale_name(color_scale)
        if canonical == "cividis":
            return canonical, LinearSegmentedColormap.from_list(
                "vsup_cividis", InverseProjectionHandler.CIVIDIS_STOPS, N=256
            )
        if canonical == "viridis":
            return canonical, plt.get_cmap("viridis")
        if canonical == "plasma":
            return canonical, plt.get_cmap("plasma")
        if canonical == "rdylbu":
            return canonical, plt.get_cmap("RdYlBu_r")
        try:
            return canonical, plt.get_cmap(canonical)
        except Exception:
            return "cividis", LinearSegmentedColormap.from_list(
                "vsup_cividis", InverseProjectionHandler.CIVIDIS_STOPS, N=256
            )

    @staticmethod
    def interpolate_brbg(t):
        """Backward-compatible helper interpolating the default Cividis stops."""
        colors = InverseProjectionHandler.CIVIDIS_STOPS
        t_arr = np.clip(t, 0.0, 1.0)
        scaled_t = t_arr * (len(colors) - 1)
        idx = np.minimum(np.floor(scaled_t).astype(int), len(colors) - 2)
        frac = (scaled_t - idx)[..., None] if np.ndim(t_arr) > 0 else (scaled_t - idx)
        return colors[idx] + frac * (colors[idx + 1] - colors[idx])

    @staticmethod
    def quantize_vsup_tree(v: np.ndarray, u: np.ndarray, layers: int = 4, branching: int = 2):
        """
        True hierarchical VSUP binary-tree quantization:
        merges value bins as uncertainty increases (e.g. 8 -> 4 -> 2 -> 1 for layers=4, branching=2),
        preventing crossing X-junction step edges.
        """
        layer_idx = np.clip(np.floor(u * layers).astype(int), 0, layers - 1)
        n_vbins = branching ** (layers - 1 - layer_idx)
        v_bin = np.clip(np.floor(v * n_vbins).astype(int), 0, n_vbins - 1)
        v_q = (v_bin + 0.5) / n_vbins
        u_q = (layer_idx + 0.5) / layers
        return v_q, u_q

    @staticmethod
    def generate_vsup_colormap(
        resolution: int = 256,
        color_scale: str = "cividis",
        mode: str = "continuous",
        layers: int = 4,
        branching: int = 2,
        alpha_min: float = 0.03,
        alpha_max: float = 0.84,
        alpha_gamma: float = 1.35,
    ) -> np.ndarray:
        """
        Generate a 2D RGBA Value-Suppressing Uncertainty Palette (resolution x resolution x 4):
        - Axis 0 (rows): uncertainty in [0, 1]
        - Axis 1 (cols): normalized reward value in [0, 1]
        - RGB holds pure base color from `color_scale`; Alpha encodes confidence `(1 - u)^gamma`.
        - `mode="continuous"` produces smooth RGBA VSUP; `mode="tree"` applies hierarchical 8->4->2->1 merging.
        """
        _, cmap = InverseProjectionHandler.resolve_vsup_colormap(color_scale)
        lin = np.linspace(0.0, 1.0, resolution)
        v_grid, u_grid = np.meshgrid(lin, lin)
        if mode == "tree":
            v_mapped, u_mapped = InverseProjectionHandler.quantize_vsup_tree(
                v_grid, u_grid, layers=layers, branching=branching
            )
        else:
            v_mapped, u_mapped = v_grid, u_grid

        base_rgb = cmap(np.clip(v_mapped, 0.0, 1.0))[..., :3]
        confidence = np.clip(1.0 - u_mapped, 0.0, 1.0) ** alpha_gamma
        alpha = (alpha_min + (alpha_max - alpha_min) * confidence)[..., None]
        return np.concatenate([base_rgb, np.clip(alpha, 0.0, 1.0)], axis=-1)

    @staticmethod
    def precompute_bivariate_interpolated_surface(
        grid_coords,
        grid_predictions,
        grid_uncertainties,
        additional_coords=None,
        additional_predictions=None,
        additional_uncertainties=None,
        resolution=400,
        method="linear",
        mask_radius=None,
        global_x_range=None,
        global_y_range=None,
        color_scale="cividis",
        vsup_mode="continuous",
        show_contours=False,
        smooth_sigma=3.5,
        alpha_min=0.03,
        alpha_max=0.84,
        alpha_gamma=1.35,
        robust_percentiles=(2.0, 98.0),
    ):
        """
        Creates a bivariate RGBA VSUP surface combining reward prediction and uncertainty:
        - Fills NaNs outside the convex hull BEFORE Gaussian smoothing to avoid Voronoi border blocks.
        - Uses continuous RGBA opacity VSUP (or hierarchical VSUP tree) with configurable `color_scale`.
        - Optionally overlays confidence-fading iso-reward contour lines (`show_contours=True`).
        - Exports an exact pixel-aligned RGBA PNG without Matplotlib aspect-ratio letterboxing.
        """
        grid_coords = np.asarray(grid_coords, dtype=float)
        grid_predictions = np.asarray(grid_predictions, dtype=float)
        grid_uncertainties = np.asarray(grid_uncertainties, dtype=float)

        if (
            additional_coords is not None
            and additional_predictions is not None
            and additional_uncertainties is not None
            and len(additional_coords) > 0
        ):
            additional_coords = np.asarray(additional_coords, dtype=float)
            additional_predictions = np.asarray(additional_predictions, dtype=float)
            additional_uncertainties = np.asarray(additional_uncertainties, dtype=float)

            if len(grid_coords) > 0:
                from scipy.spatial import KDTree

                if mask_radius is None:
                    k_neighbors = min(5, len(grid_coords))
                    if k_neighbors > 1:
                        tree = KDTree(grid_coords)
                        distances, _ = tree.query(grid_coords, k=k_neighbors)
                        avg_dist = float(np.mean(distances[:, 1:]))
                        mask_radius = avg_dist * 0.75
                    else:
                        mask_radius = 0.0

                orig_tree = KDTree(additional_coords)
                nearest_orig_dist, _ = orig_tree.query(grid_coords, k=1)
                grid_mask = nearest_orig_dist >= mask_radius

                masked_grid_coords = grid_coords[grid_mask]
                masked_grid_predictions = grid_predictions[grid_mask]
                masked_grid_uncertainties = grid_uncertainties[grid_mask]

                coords = np.vstack((masked_grid_coords, additional_coords))
                preds = np.concatenate((masked_grid_predictions, additional_predictions))
                uncertainties = np.concatenate((masked_grid_uncertainties, additional_uncertainties))
            else:
                masked_grid_coords = grid_coords
                coords = additional_coords
                preds = additional_predictions
                uncertainties = additional_uncertainties
        else:
            masked_grid_coords = grid_coords
            coords = grid_coords
            preds = grid_predictions
            uncertainties = grid_uncertainties

        if global_x_range is not None and global_y_range is not None:
            x_min, x_max = float(global_x_range[0]), float(global_x_range[1])
            y_min, y_max = float(global_y_range[0]), float(global_y_range[1])
        else:
            x_min, x_max = float(np.min(coords[:, 0])), float(np.max(coords[:, 0]))
            y_min, y_max = float(np.min(coords[:, 1])), float(np.max(coords[:, 1]))

        if math.isclose(x_min, x_max):
            x_min, x_max = x_min - 0.5, x_max + 0.5
        if math.isclose(y_min, y_max):
            y_min, y_max = y_min - 0.5, y_max + 0.5

        dx = (x_max - x_min) / max(resolution - 1, 1)
        dy = (y_max - y_min) / max(resolution - 1, 1)
        x_buffer = dx / 2.0
        y_buffer = dy / 2.0

        xi = np.linspace(x_min - x_buffer, x_max + x_buffer, resolution)
        yi = np.linspace(y_min - y_buffer, y_max + y_buffer, resolution)
        xi_grid, yi_grid = np.meshgrid(xi, yi)

        # 1. Interpolate and fill NaNs BEFORE Gaussian smoothing
        try:
            zi_pred = griddata(coords, preds, (xi_grid, yi_grid), method=method)
            zi_uncertainty = griddata(coords, uncertainties, (xi_grid, yi_grid), method=method)
        except Exception:
            zi_pred = griddata(coords, preds, (xi_grid, yi_grid), method="nearest")
            zi_uncertainty = griddata(coords, uncertainties, (xi_grid, yi_grid), method="nearest")

        if np.any(np.isnan(zi_pred)):
            zi_pred_nearest = griddata(coords, preds, (xi_grid, yi_grid), method="nearest")
            zi_pred = np.where(np.isnan(zi_pred), zi_pred_nearest, zi_pred)

        if np.any(np.isnan(zi_uncertainty)):
            zi_uncertainty_nearest = griddata(coords, uncertainties, (xi_grid, yi_grid), method="nearest")
            zi_uncertainty = np.where(np.isnan(zi_uncertainty), zi_uncertainty_nearest, zi_uncertainty)

        effective_sigma = float(smooth_sigma) * (resolution / 500.0)
        if effective_sigma > 0:
            zi_pred = gaussian_filter(zi_pred, sigma=effective_sigma)
            zi_uncertainty = gaussian_filter(zi_uncertainty, sigma=effective_sigma)

        # 2. Compute robust value & uncertainty ranges so outlier corners don't crush interior contrast
        def _robust_bounds(arr: np.ndarray) -> tuple[float, float]:
            finite = arr[np.isfinite(arr)]
            if finite.size == 0:
                return 0.0, 1.0
            if robust_percentiles is not None and finite.size >= 20:
                lo, hi = np.percentile(finite, robust_percentiles)
                if math.isclose(float(lo), float(hi)):
                    lo, hi = float(np.min(finite)), float(np.max(finite))
            else:
                lo, hi = float(np.min(finite)), float(np.max(finite))
            if math.isclose(float(lo), float(hi)):
                eps = abs(float(lo)) * 1e-6 + 1e-6
                return float(lo) - eps, float(hi) + eps
            return float(lo), float(hi)

        pred_min, pred_max = _robust_bounds(preds)
        unc_min, unc_max = _robust_bounds(uncertainties)

        zi_pred_norm = np.clip((zi_pred - pred_min) / (pred_max - pred_min), 0.0, 1.0)
        zi_uncertainty_norm = np.clip((zi_uncertainty - unc_min) / (unc_max - unc_min), 0.0, 1.0)

        # 3. Apply VSUP mapping (continuous RGBA opacity by default, or hierarchical binary tree)
        canonical_scale, cmap = InverseProjectionHandler.resolve_vsup_colormap(color_scale)
        if vsup_mode == "tree":
            v_mapped, u_mapped = InverseProjectionHandler.quantize_vsup_tree(zi_pred_norm, zi_uncertainty_norm)
        else:
            v_mapped, u_mapped = zi_pred_norm, zi_uncertainty_norm

        base_rgb = cmap(v_mapped)[..., :3]
        confidence = np.clip(1.0 - u_mapped, 0.0, 1.0) ** alpha_gamma
        fill_alpha = alpha_min + (alpha_max - alpha_min) * confidence

        # 4. Optionally bake confidence-fading iso-reward contours directly into RGBA
        if show_contours:
            levels = np.linspace(0.1, 0.9, 9)
            grad_mag = np.hypot(np.gradient(zi_pred_norm, axis=0), np.gradient(zi_pred_norm, axis=1))
            valid_grad = grad_mag > 1e-4
            contour_mask = np.zeros_like(zi_pred_norm, dtype=float)
            safe_grad = np.maximum(grad_mag, 1e-5)
            for lv in levels:
                dist_px = np.where(valid_grad, np.abs(zi_pred_norm - lv) / safe_grad, 1e6)
                contour_mask = np.maximum(contour_mask, np.clip(1.25 - dist_px, 0.0, 1.0))

            conf_weight = np.clip(1.0 - zi_uncertainty_norm, 0.0, 1.0) ** 1.4
            stroke_alpha = 0.52 * contour_mask * conf_weight
            stroke_rgb = np.array([0.08, 0.12, 0.18], dtype=float)[None, None, :]

            out_alpha = stroke_alpha + fill_alpha * (1.0 - stroke_alpha)
            out_rgb = (
                stroke_rgb * stroke_alpha[..., None]
                + base_rgb * (fill_alpha * (1.0 - stroke_alpha))[..., None]
            ) / np.maximum(out_alpha[..., None], 1e-6)
            rgba = np.concatenate([np.clip(out_rgb, 0.0, 1.0), np.clip(out_alpha[..., None], 0.0, 1.0)], axis=-1)
        else:
            rgba = np.concatenate([np.clip(base_rgb, 0.0, 1.0), np.clip(fill_alpha[..., None], 0.0, 1.0)], axis=-1)

        # 5. Export exact pixel-aligned RGBA PNG (flipud puts y_max at top row 0, zero letterboxing)
        buf = BytesIO()
        plt.imsave(buf, np.flipud(rgba), format="png")
        buf.seek(0)
        img_str = base64.b64encode(buf.read()).decode("utf-8")

        return {
            "image": img_str,
            "min_value": float(pred_min),
            "max_value": float(pred_max),
            "prediction_min_value": float(pred_min),
            "prediction_max_value": float(pred_max),
            "uncertainty_min_value": float(unc_min),
            "uncertainty_max_value": float(unc_max),
            "color_scale": canonical_scale,
            "show_contours": bool(show_contours),
            "vsup_mode": vsup_mode,
            "x_range": [float(x_min) - x_buffer, float(x_max) + x_buffer],
            "y_range": [float(y_min) - y_buffer, float(y_max) + y_buffer],
            "point_count": len(coords),
            "interpolation_method": method,
            "mask_radius": float(mask_radius) if mask_radius is not None else None,
            "original_points_count": len(additional_coords) if additional_coords is not None else 0,
            "grid_points_used": len(masked_grid_coords),
        }


# Example usage
if __name__ == "__main__":
    # Create synthetic data
    np.random.seed(42)

    # 1D vector example
    data_dim = 30
    num_samples = 1000

    # Generate random data
    original_data = np.random.randn(num_samples, data_dim)

    # Generate random 2D coordinates (simulating projection output)
    coords_2d = np.random.randn(num_samples, 2)

    # Create and fit the handler
    handler = InverseProjectionHandler(model_type="mlp", num_epochs=20, batch_size=32, verbose=True)

    history = handler.fit(original_data, coords_2d)

    # Generate predictions
    test_coords = np.random.randn(5, 2)
    predictions = handler.predict(test_coords)

    print(f"Input shape: {test_coords.shape}")
    print(f"Output shape: {predictions.shape}")

    # Visualize reconstructions
    handler.visualize_reconstructions(coords_2d, original_data)

    # Create and visualize a latent space grid
    grid_recon = handler.create_latent_space_grid(resolution=10)
    print(f"Grid shape: {grid_recon.shape}")
