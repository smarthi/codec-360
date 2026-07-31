"""Tests for the synthetic harness: signals, projections, sampling density.

The solid-angle tests are the important ones. Every quantitative claim about
equirect oversampling rests on the per-pixel solid angles being exact, so they are
checked against the analytic total (4*pi steradians) to near machine precision
rather than to a loose tolerance.
"""

from __future__ import annotations

import numpy as np
import pytest

from codec360 import projections, sequence, spherical


@pytest.mark.parametrize("size", [(8, 4), (64, 32), (512, 256), (300, 150)])
def test_equirect_solid_angles_sum_to_full_sphere(size):
    w, h = size
    total = projections.equirect_pixel_solid_angle(w, h).sum()
    assert total == pytest.approx(4.0 * np.pi, abs=1e-12)


@pytest.mark.parametrize("n", [1, 2, 8, 64, 128])
def test_cubemap_solid_angles_sum_to_full_sphere(n):
    total = projections.cubemap_pixel_solid_angle(n).sum()
    assert total == pytest.approx(4.0 * np.pi, abs=1e-12)


@pytest.mark.parametrize("n", [4, 16, 64])
def test_cubemap_faces_are_unit_vectors_and_distinct(n):
    dirs = projections.cubemap_directions(n)
    assert dirs.shape == (6, n, n, 3)
    assert np.allclose(np.linalg.norm(dirs, axis=-1), 1.0)
    # Each face must look along its own axis, i.e. no two faces overlap.
    face, _, _ = projections.direction_to_face_uv(dirs.reshape(-1, 3))
    assert np.array_equal(face, np.repeat(np.arange(6), n * n))


@pytest.mark.parametrize("size", [(16, 8), (64, 32)])
def test_equirect_directions_are_unit_vectors(size):
    w, h = size
    dirs = projections.equirect_directions(w, h)
    assert dirs.shape == (h, w, 3)
    assert np.allclose(np.linalg.norm(dirs, axis=-1), 1.0)


def test_equirect_oversamples_the_poles_by_the_predicted_factor():
    """The headline sampling-density claim, checked numerically against theory.

    For an equirect grid of height H the first pixel row sits at colatitude
    pi/(2H), so its sampling density exceeds the equator's by ~2H/pi. This is the
    quantitative form of "equirect wastes samples at the poles".
    """
    for h in (64, 128, 256, 512):
        omega = projections.equirect_pixel_solid_angle(2 * h, h)
        measured = omega.max() / omega.min()
        predicted = 2.0 * h / np.pi
        assert measured == pytest.approx(predicted, rel=0.02)


def test_cubemap_nonuniformity_is_bounded_by_3_sqrt_3():
    """Unlike equirect, cubemap density variation does not grow with resolution."""
    limit = 3.0 * np.sqrt(3.0)
    ratios = []
    for n in (16, 64, 256, 1024):
        omega = projections.cubemap_pixel_solid_angle(n)
        ratio = omega.max() / omega.min()
        assert ratio < limit
        ratios.append(ratio)
    # Monotonically approaching the bound from below.
    assert ratios == sorted(ratios)
    assert ratios[-1] == pytest.approx(limit, rel=0.01)


def test_equirect_pixel_footprints_degenerate_at_the_poles():
    aspect = projections.equirect_pixel_aspect(512, 256)
    assert aspect.min() == pytest.approx(1.0, rel=0.02)   # equator: square
    assert aspect.max() > 100.0                            # poles: slivers


def test_cubemap_pixel_footprints_stay_near_isotropic():
    aspect = projections.cubemap_pixel_aspect(128)
    assert aspect.max() < np.sqrt(3.0) + 1e-6


def test_density_report_is_self_consistent():
    report = projections.sampling_density_report(equirect_size=(256, 128), cubemap_face=64)
    assert report.equirect.n_samples == 256 * 128
    assert report.cubemap.n_samples == 6 * 64 * 64
    assert report.equirect.nonuniformity > 10 * report.cubemap.nonuniformity
    assert report.equirect.solid_angle_total == pytest.approx(4 * np.pi, abs=1e-12)
    assert "non-uniformity" in report.format_table()


@pytest.mark.parametrize("name", ["gradient", "checker", "perlin"])
def test_signals_are_in_unit_range_and_deterministic(name):
    signal = spherical.SIGNALS[name]()
    dirs = projections.equirect_directions(64, 32)
    a, b = signal(dirs), signal(dirs)
    assert np.array_equal(a, b)
    assert a.min() >= 0.0 and a.max() <= 1.0


@pytest.mark.parametrize("name", ["gradient", "checker", "perlin"])
def test_signals_are_pure_functions_of_direction(name):
    """A signal's value at a direction must not depend on what else was sampled.

    This is the invariant the whole projection comparison rests on: equirect and
    cubemap must sample *the same* continuous field, or the difference between
    their compression ratios is partly a difference between two different signals.

    It is an easy invariant to break by accident. Normalising fBm output to [0, 1]
    using the min/max of the incoming batch does exactly that, and nothing else in
    this suite would notice -- sampling the same grid twice still agrees.
    """
    signal = spherical.SIGNALS[name]()
    eq = projections.equirect_directions(64, 32)
    cm = projections.cubemap_directions(32)
    probe = np.array(
        [[0.3, 0.5, np.sqrt(1 - 0.09 - 0.25)], [0.0, 0.0, 1.0], [-0.6, 0.8, 0.0]]
    )

    alone = signal(probe)
    for context in (eq.reshape(-1, 3), cm.reshape(-1, 3)):
        embedded = signal(np.concatenate([probe, context]))[: len(probe)]
        assert np.array_equal(embedded, alone), f"{name} depends on its sampling batch"

    # ...and a sub-patch of a grid must match the same patch of the whole grid.
    assert np.array_equal(signal(eq)[4:8, 10:14], signal(eq[4:8, 10:14]))


@pytest.mark.parametrize("name", ["gradient", "checker", "perlin"])
def test_frame_types_differ_in_high_frequency_content(name):
    """Sanity check that the three content classes are genuinely different."""
    frame = projections.render_equirect(spherical.SIGNALS[name](), 256, 128).astype(float)
    roughness = float(np.mean(np.abs(np.diff(frame, axis=1))))
    expected = {"gradient": (0.0, 1.0), "checker": (5.0, 300.0), "perlin": (0.5, 12.0)}[name]
    assert expected[0] <= roughness <= expected[1]


def test_perlin_is_continuous_across_the_equirect_seam():
    """A seam artefact here would be mistaken for a codec artefact later."""
    frame = projections.render_equirect(spherical.perlin_sphere(), 256, 128).astype(float)
    seam = np.abs(frame[:, 0].astype(float) - frame[:, -1].astype(float)).mean()
    interior = np.abs(np.diff(frame, axis=1)).mean()
    assert seam < 3.0 * interior


@pytest.mark.parametrize("bit_depth", (8, 16))
def test_quantise_hits_full_range(bit_depth):
    values = np.array([0.0, 0.5, 1.0])
    out = spherical.quantise(values, bit_depth)
    assert out[0] == 0
    assert out[-1] == (1 << bit_depth) - 1


def test_face_grid_packing_round_trips():
    faces = projections.render_cubemap(spherical.perlin_sphere(), 32)
    grid = projections.faces_to_grid(faces)
    assert grid.shape == (64, 96)
    assert np.array_equal(projections.grid_to_faces(grid), faces)


def test_cubemap_resampling_approximates_the_original_equirect():
    """equirect -> cubemap -> equirect should be close, but is not lossless."""
    frame = projections.render_equirect(spherical.gradient_sphere(), 256, 128)
    faces = projections.equirect_to_cubemap(frame, 96)
    back = projections.cubemap_to_equirect(faces, 256, 128)
    assert np.mean(np.abs(back.astype(float) - frame.astype(float))) < 3.0


def test_sequence_is_mostly_static_with_a_moving_object():
    frames = sequence.generate_equirect_sequence(
        sequence.SequenceSpec(n_frames=10, equirect_size=(128, 64))
    )
    assert frames.shape == (10, 64, 128)
    diffs = np.diff(frames.astype(np.int64), axis=0)
    changed = np.count_nonzero(diffs) / diffs.size
    assert 0.0 < changed < 0.15, "sequence should be dominated by static background"
    assert np.abs(diffs).max() > 20, "the moving object should produce real edges"


def test_cubemap_sequence_shape():
    frames = sequence.generate_cubemap_sequence(
        sequence.SequenceSpec(n_frames=4, cubemap_face=16)
    )
    assert frames.shape == (4, 32, 48)
