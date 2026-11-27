import base64
from io import BytesIO

import matplotlib.image as mpimg
import numpy as np

from rlhfblender.projections.inverse_projection_handler import InverseProjectionHandler


def _make_synthetic_grid():
    xs = np.linspace(-3.0, 1.5, 12)
    ys = np.linspace(-0.6, 0.8, 12)
    gx, gy = np.meshgrid(xs, ys)
    coords = np.column_stack([gx.ravel(), gy.ravel()])
    # Reward increases left -> right; uncertainty increases bottom -> top
    preds = (coords[:, 0] - xs.min()) / (xs.max() - xs.min())
    uncs = (coords[:, 1] - ys.min()) / (ys.max() - ys.min())
    return coords, preds, uncs


def _decode_rgba(b64_png: str) -> np.ndarray:
    raw = base64.b64decode(b64_png)
    return mpimg.imread(BytesIO(raw), format="png")


def test_bivariate_surface_has_no_aspect_letterboxing_and_encodes_opacity():
    coords, preds, uncs = _make_synthetic_grid()
    res = InverseProjectionHandler.precompute_bivariate_interpolated_surface(
        grid_coords=coords,
        grid_predictions=preds,
        grid_uncertainties=uncs,
        resolution=120,
        global_x_range=(-3.0, 1.5),
        global_y_range=(-0.6, 0.8),
        color_scale="cividis",
    )
    assert res["show_contours"] is False

    img = _decode_rgba(res["image"])
    assert img.shape == (120, 120, 4)

    # Bottom row corresponds to y_min (lowest uncertainty -> highest confidence alpha)
    # Top row corresponds to y_max (highest uncertainty -> lowest alpha)
    bottom_alpha = float(np.mean(img[-1, :, 3]))
    top_alpha = float(np.mean(img[0, :, 3]))
    assert bottom_alpha > 0.70
    assert top_alpha < 0.15

    # Left and right edges at the confident bottom row must carry actual Cividis navy/yellow RGB,
    # proving there are zero white Matplotlib aspect-ratio letterbox margins!
    bottom_left_rgb = img[-1, 0, :3]
    bottom_right_rgb = img[-1, -1, :3]
    assert bottom_left_rgb[2] > bottom_left_rgb[0]  # navy blue at low reward
    assert bottom_right_rgb[0] > 0.85 and bottom_right_rgb[1] > 0.75  # yellow at high reward


def test_configurable_color_scales_and_contour_toggle():
    coords, preds, uncs = _make_synthetic_grid()

    civ = InverseProjectionHandler.precompute_bivariate_interpolated_surface(
        grid_coords=coords,
        grid_predictions=preds,
        grid_uncertainties=uncs,
        resolution=100,
        color_scale="cividis",
        show_contours=False,
    )
    vir = InverseProjectionHandler.precompute_bivariate_interpolated_surface(
        grid_coords=coords,
        grid_predictions=preds,
        grid_uncertainties=uncs,
        resolution=100,
        color_scale="viridis",
        show_contours=False,
    )
    with_contours = InverseProjectionHandler.precompute_bivariate_interpolated_surface(
        grid_coords=coords,
        grid_predictions=preds,
        grid_uncertainties=uncs,
        resolution=100,
        color_scale="viridis",
        show_contours=True,
    )
    rw = InverseProjectionHandler.precompute_bivariate_interpolated_surface(
        grid_coords=coords,
        grid_predictions=preds,
        grid_uncertainties=uncs,
        resolution=100,
        color_scale="coolwarm",
        show_contours=True,
    )

    assert civ["color_scale"] == "cividis"
    assert vir["color_scale"] == "viridis"
    assert rw["color_scale"] == "rdylbu"

    img_civ = _decode_rgba(civ["image"])
    img_vir = _decode_rgba(vir["image"])
    img_vir_c = _decode_rgba(with_contours["image"])

    # Midpoint of Viridis is chromatic teal-green (G > R), distinct from Cividis neutral grey
    mid_vir = img_vir[-5, 50, :3]
    mid_civ = img_civ[-5, 50, :3]
    assert mid_vir[1] - mid_vir[0] > 0.25
    assert abs(float(mid_civ[1]) - float(mid_civ[0])) < 0.08

    # Confidence-fading contours increase alpha / darken pixels along confident reward level sets,
    # while leaving high-uncertainty top rows nearly unchanged
    confident_diff = float(np.max(np.abs(img_vir_c[-10:, :, :3] - img_vir[-10:, :, :3])))
    uncertain_diff = float(np.max(np.abs(img_vir_c[:5, :, 3] - img_vir[:5, :, 3])))
    assert confident_diff > 0.10
    assert uncertain_diff < 0.03


def test_vsup_colormap_tree_merges_high_uncertainty_bins():
    tree_map = InverseProjectionHandler.generate_vsup_colormap(
        resolution=64,
        color_scale="viridis",
        mode="tree",
        layers=4,
        branching=2,
    )
    assert tree_map.shape == (64, 64, 4)
    # Highest uncertainty row (layer 3) merges all value columns into 1 single bin
    top_row_rgb = tree_map[-1, :, :3]
    assert np.allclose(top_row_rgb, top_row_rgb[0:1], atol=1e-6)
    # Lowest uncertainty row (layer 0) has multiple distinct reward bins
    bottom_row_rgb = tree_map[0, :, :3]
    assert not np.allclose(bottom_row_rgb[0], bottom_row_rgb[-1], atol=0.1)
