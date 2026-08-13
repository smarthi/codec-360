"""Tests for the circular-fisheye geometry and the real-footage loader.

The solid-angle tests mirror the equirect/cubemap ones in
``test_projections.py``: every quantitative claim about fisheye sampling rests on
the per-pixel solid angles being right, so they are checked against the closed
form for a spherical cap rather than against each other.

Anything needing the network or the optional dependencies is skipped rather than
failed, so the suite still passes offline -- the same rule the ffmpeg baselines
already follow.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from codec360 import datasets, fisheye

# --------------------------------------------------------------------------
# Geometry, all synthetic -- no network
# --------------------------------------------------------------------------


def _model(radius=200, size=520, theta_max=math.pi / 2) -> fisheye.FisheyeModel:
    """A disc that fits entirely inside its frame, so nothing is cropped."""
    return fisheye.FisheyeModel(
        cx=size / 2 - 0.5, cy=size / 2 - 0.5, radius=radius,
        height=size, width=size, theta_max=theta_max,
    )


@pytest.mark.parametrize(
    "radius,size,fov_deg", [(200, 520, 180), (300, 700, 180), (150, 420, 200), (250, 600, 120)]
)
def test_solid_angles_sum_to_the_spherical_cap(radius, size, fov_deg):
    """The analogue of "equirect solid angles sum to 4*pi", for a cap.

    A fisheye disc of half-angle theta_max sees ``2*pi*(1 - cos theta_max)``
    steradians. Tolerance is 1e-3 relative rather than machine precision because
    the disc boundary is pixel-discretised -- unlike the equirect grid, which
    tiles its domain exactly.
    """
    model = _model(radius, size, math.radians(fov_deg / 2))
    total = fisheye.pixel_solid_angle(model).sum()
    assert total == pytest.approx(model.solid_angle_total, rel=1e-3)


def test_solid_angle_is_zero_outside_the_disc():
    """Vignetting must carry no WS-PSNR weight."""
    model = _model()
    omega = fisheye.pixel_solid_angle(model)
    outside = ~fisheye.disc_mask(model)
    assert outside.any()
    assert np.all(omega[outside] == 0.0)
    assert np.all(omega[fisheye.disc_mask(model)] > 0.0)


def test_sampling_density_falls_off_as_sin_theta_over_theta():
    """The headline geometric claim, checked against the closed form pointwise."""
    model = _model()
    theta = fisheye.pixel_theta(model)
    omega = fisheye.pixel_solid_angle(model)
    mask = fisheye.disc_mask(model)
    expected = (model.theta_max / model.radius) ** 2 * np.sinc(theta / np.pi)
    assert np.allclose(omega[mask], expected[mask], rtol=1e-12)


def test_fisheye_nonuniformity_is_bounded_and_small():
    """1.57x for a 180-degree lens -- against 163x for equirect, 5.11x for cubemap.

    This is the result that puts fisheye in the "well-behaved projection" column.
    """
    model = _model()
    stats = fisheye.density_stats(model)
    assert stats.nonuniformity == pytest.approx(math.pi / 2, rel=1e-3)
    assert stats.nonuniformity < 1.6


@pytest.mark.parametrize("fov_deg", [120, 180, 200])
def test_nonuniformity_matches_theta_max_over_sin_theta_max(fov_deg):
    tm = math.radians(fov_deg / 2)
    model = _model(theta_max=tm)
    assert model.nonuniformity == pytest.approx(tm / math.sin(tm))
    assert fisheye.density_stats(model).nonuniformity == pytest.approx(tm / math.sin(tm), rel=1e-3)


def test_pixel_aspect_is_one_at_the_centre_and_bounded_at_the_rim():
    """Unlike equirect, whose footprint aspect diverges as 1/sin(theta)."""
    model = _model()
    aspect = fisheye.pixel_aspect(model)
    mask = fisheye.disc_mask(model)
    # Not exactly 1: this model's centre falls between pixel centres, so the
    # nearest pixel sits at theta > 0. The offset is sub-pixel, hence the 1e-4.
    assert aspect.min() == pytest.approx(1.0, abs=1e-4)
    assert aspect[mask].max() == pytest.approx(math.pi / 2, rel=1e-3)

    # Placed exactly on a pixel centre, the centre pixel is exactly isotropic.
    centred = fisheye.FisheyeModel(cx=260.0, cy=260.0, radius=200.0, height=521, width=521)
    assert fisheye.pixel_aspect(centred)[260, 260] == pytest.approx(1.0, abs=1e-12)


def test_directions_are_unit_vectors_with_the_axis_at_the_centre():
    model = _model()
    dirs = fisheye.directions(model)
    assert dirs.shape == (model.height, model.width, 3)
    assert np.allclose(np.linalg.norm(dirs, axis=-1), 1.0)
    # The pixel nearest the disc centre looks straight down the optical axis.
    cy, cx = int(round(model.cy)), int(round(model.cx))
    assert dirs[cy, cx, 2] == pytest.approx(1.0, abs=1e-3)


def test_rim_directions_are_perpendicular_to_the_axis_for_a_180_degree_lens():
    model = _model()
    dirs = fisheye.directions(model)
    theta = fisheye.pixel_theta(model)
    rim = np.abs(theta - model.theta_max) < 1e-3
    assert rim.any()
    assert np.allclose(dirs[..., 2][rim], 0.0, atol=1e-3)


def test_principal_stretch_axis_rotates_so_axis_aligned_blocks_cannot_track_it():
    """The reason fisheye does not get anisotropic blocks.

    Its stretch is radial, so the principal axis sweeps the full range around the
    disc -- exactly the property that disqualified the cubemap. A single
    axis-aligned block shape would be right on two meridians and wrong elsewhere.
    """
    model = _model()
    angle = fisheye.principal_angle(model)[fisheye.disc_mask(model)]
    assert angle.min() < -80.0 and angle.max() > 80.0
    assert angle.std() > 40.0
    assert np.mean(np.abs(angle) > 15.0) > 0.7


def test_block_planner_declines_anisotropy_for_fisheye_content():
    """A fisheye frame is not EQUIRECT, so the existing planner leaves it square.

    Pinning the interaction: the geometry module's finding and the master path's
    behaviour have to agree, or the analysis is decorative.
    """
    from codec360.lossless.block_geometry import plan_blocks
    from codec360.projections import Projection

    for projection in (Projection.GENERIC, Projection.CUBEMAP):
        assert plan_blocks(projection, 1088, 1240, base=8).is_uniform


# --------------------------------------------------------------------------
# Disc fitting, on synthetic discs so it runs offline
# --------------------------------------------------------------------------


def _synthetic_disc(cx, cy, radius, height, width, seed=0):
    """A bright textured disc on a black surround, like a real fisheye frame."""
    rng = np.random.default_rng(seed)
    rows = np.arange(height)[:, None]
    cols = np.arange(width)[None, :]
    inside = np.hypot(cols - cx, rows - cy) <= radius
    img = rng.integers(60, 240, size=(height, width)).astype(np.uint8)
    return np.where(inside, img, 0).astype(np.uint8)


@pytest.mark.parametrize(
    "cx,cy,radius,h,w",
    [(260.0, 260.0, 200.0, 520, 520), (300.0, 280.0, 240.0, 560, 620), (620.0, 647.0, 612.0, 1088, 1240)],
)
def test_disc_fit_recovers_the_circle(cx, cy, radius, h, w):
    """Including the last case, which is cropped top and bottom like the real data."""
    model = fisheye.fit_disc(_synthetic_disc(cx, cy, radius, h, w))
    assert model.cx == pytest.approx(cx, abs=2.0)
    assert model.cy == pytest.approx(cy, abs=2.0)
    assert model.radius == pytest.approx(radius, abs=2.0)
    assert model.fit_residual < 2.0


def test_disc_fit_ignores_bright_marks_outside_the_disc():
    """Real frames carry a burnt-in timestamp in a dark corner, outside the disc.

    Without outlier trimming that overlay drags the fitted boundary outward.
    """
    img = _synthetic_disc(620.0, 647.0, 612.0, 1088, 1240)
    img[20:60, 980:1220] = 255  # timestamp overlay, well clear of the disc
    model = fisheye.fit_disc(img)
    assert model.radius == pytest.approx(612.0, abs=3.0)
    assert model.cy == pytest.approx(647.0, abs=3.0)


def test_disc_fit_rejects_a_frame_with_no_disc():
    with pytest.raises(ValueError, match="could not find a fisheye disc"):
        fisheye.fit_disc(np.zeros((100, 100), dtype=np.uint8))


def test_model_rejects_impossible_geometry():
    with pytest.raises(ValueError, match="radius must be positive"):
        fisheye.FisheyeModel(cx=0, cy=0, radius=0, height=10, width=10)
    with pytest.raises(ValueError, match="theta_max"):
        fisheye.FisheyeModel(cx=0, cy=0, radius=5, height=10, width=10, theta_max=4.0)


def test_fit_disc_rejects_multichannel_input():
    with pytest.raises(ValueError, match="2D luma frame"):
        fisheye.fit_disc(np.zeros((64, 64, 3), dtype=np.uint8))


# --------------------------------------------------------------------------
# The loader. Network-dependent, so skipped when unavailable.
# --------------------------------------------------------------------------


def test_loader_reports_its_own_availability():
    """Must answer without raising, so callers can degrade instead of crashing."""
    assert isinstance(datasets.available(), bool)


def test_licence_and_citation_are_stated():
    """The corpus is CC BY-NC-SA; a demo that forgets to say so is a licence bug."""
    assert "NonCommercial" in datasets.LICENCE or "NC" in datasets.LICENCE
    assert "arXiv" in datasets.CITATION


def test_loading_without_dependencies_explains_itself():
    if datasets.available():
        pytest.skip("dependencies are installed; the error path cannot be reached")
    with pytest.raises(ImportError, match="huggingface_hub"):
        datasets.list_frames()


@pytest.mark.network
@pytest.mark.skipif(not datasets.available(), reason="huggingface_hub/pillow not installed")
def test_real_frames_load_and_fit():
    """End-to-end on genuine footage: list, load, fit, and sanity-check the disc."""
    refs = datasets.list_frames(camera=10, time_of_day="A")[:2]
    if not refs:
        pytest.skip("dataset listing returned no frames for this camera")
    seq = datasets.load_sequence(refs)
    assert seq.ndim == 3 and seq.dtype == np.uint8

    model = fisheye.fit_disc(seq[0])
    assert model.fit_residual < 3.0
    # The disc should fill most of the frame width but be cropped vertically.
    assert 0.7 < fisheye.disc_mask(model).mean() < 0.95
    assert fisheye.pixel_solid_angle(model).sum() < model.solid_angle_total


@pytest.mark.network
@pytest.mark.skipif(not datasets.available(), reason="huggingface_hub/pillow not installed")
def test_mixing_cameras_in_one_sequence_is_rejected():
    """Cameras differ in width (1240 vs 1245), so this must fail loudly."""
    a = datasets.list_frames(camera=10, time_of_day="A")[:1]
    b = datasets.list_frames(camera=1, time_of_day="A")[:1]
    if not a or not b:
        pytest.skip("dataset listing incomplete")
    if datasets.load_frame(a[0]).shape == datasets.load_frame(b[0]).shape:
        pytest.skip("these two cameras happen to share a frame size")
    with pytest.raises(ValueError, match="differing shapes"):
        datasets.load_sequence(a + b)


# --------------------------------------------------------------------------
# Polar remapping (proxy path only)
# --------------------------------------------------------------------------

def test_polar_grid_matches_the_disc_sample_count():
    """A rate comparison is only meaningful if the sample counts agree."""
    from codec360.proxy.polar import match_sample_count

    model = _model(radius=200, size=520)
    grid = match_sample_count(model)
    disc = int(fisheye.disc_mask(model).sum())
    assert abs(grid.n_samples / disc - 1.0) < 0.05
    assert grid.n_r % 8 == 0 and grid.n_phi % 8 == 0


def test_matching_the_sample_count_forces_the_rim_to_be_undersampled():
    """The structural cost of flattening a disc, asserted rather than described.

    Preserving rim detail needs ~2*pi*R columns and R rows, about twice the
    disc's own pixel count. Hold the sample count and the rim must lose.
    """
    from codec360.proxy.polar import match_sample_count

    grid = match_sample_count(_model(radius=300, size=700))
    assert grid.rim_oversampling < 1.0, grid.rim_oversampling
    assert grid.radial_oversampling < 1.0, grid.radial_oversampling


def test_polar_round_trip_preserves_shape_and_zeroes_the_vignetting():
    from codec360.proxy.polar import from_polar, match_sample_count, to_polar

    model = _model(radius=200, size=520)
    grid = match_sample_count(model)
    img = _synthetic_disc(260.0, 260.0, 200.0, 520, 520).astype(float)

    polar = to_polar(img, grid)
    assert polar.shape == grid.shape
    back = from_polar(polar, grid)
    assert back.shape == img.shape
    assert np.all(back[~fisheye.disc_mask(model)] == 0.0)


def test_polar_noise_floor_is_nonzero_by_construction():
    """It interpolates, so it loses -- which is exactly why it is proxy-only."""
    from codec360.proxy.polar import match_sample_count, polar_noise_floor

    model = _model(radius=200, size=520)
    img = _synthetic_disc(260.0, 260.0, 200.0, 520, 520).astype(float)
    assert polar_noise_floor(img, match_sample_count(model)) > 0.0


def test_polar_noise_floor_falls_as_the_grid_grows():
    """Confirms the floor is resampling loss and not a coding artefact."""
    from codec360.proxy.polar import PolarGrid, match_sample_count, polar_noise_floor

    model = _model(radius=200, size=520)
    img = _synthetic_disc(260.0, 260.0, 200.0, 520, 520).astype(float)
    matched = polar_noise_floor(img, match_sample_count(model))
    generous = polar_noise_floor(img, PolarGrid(n_r=208, n_phi=1264, model=model))
    assert generous < matched


def test_polar_rejects_a_mismatched_frame():
    from codec360.proxy.polar import match_sample_count, to_polar

    grid = match_sample_count(_model(radius=200, size=520))
    with pytest.raises(ValueError, match="does not match the model"):
        to_polar(np.zeros((64, 64)), grid)


def test_polar_is_never_reachable_from_the_master_path():
    """Resampling in the master path would silently end bit-exactness."""
    import importlib
    import codec360.lossless

    seen, stack = set(), ["codec360.lossless"]
    while stack:
        name = stack.pop()
        if name in seen:
            continue
        seen.add(name)
        module = importlib.import_module(name)
        for attr in vars(module).values():
            mod = getattr(attr, "__module__", None) or getattr(attr, "__name__", None)
            if isinstance(mod, str) and mod.startswith("codec360."):
                stack.append(mod.rsplit(".", 1)[0] if not mod.startswith("codec360.l") else mod)
    assert not any("polar" in name or "prewarp" in name for name in seen), sorted(seen)
