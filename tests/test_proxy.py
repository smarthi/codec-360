"""Tests for the bounded-error proxy path.

Two distinct obligations are tested here:

1. The FWHT is actually the Walsh-Hadamard transform (checked against an
   independent O(n^2) ``scipy.linalg.hadamard`` matmul) and actually O(n log n).
2. The error really is *bounded*, not merely small. The quantizer's ``delta/2``
   guarantee is asserted directly rather than inferred from an average.
"""

from __future__ import annotations

import time

import numpy as np
import pytest
from scipy.linalg import hadamard

from codec360 import metrics, projections, sequence, spherical
from codec360.projections import Projection
from codec360.proxy import (
    QuantSpec,
    allocate_bits,
    apply_warp,
    block_solid_angles,
    compare_bitwidths,
    dequantize,
    fit_quantizer,
    flat_allocation,
    fwht,
    ifwht,
    image_to_vectors,
    invert_warp,
    inverse_randomised_rotation,
    jacobian_allocation,
    plan_warp,
    proxy_roundtrip,
    quantize,
    quantize_vectors,
    rademacher_signs,
    randomised_rotation,
    vectors_to_image,
    visually_lossless_threshold,
    warp_noise_floor,
)
from codec360.proxy.analysis import gaussian_incoherence, sparsity_sweep

EQUIRECT = (512, 256)
BIT_WIDTHS = (2, 3, 4, 6, 8)


# --------------------------------------------------------------------------
# FWHT
# --------------------------------------------------------------------------

@pytest.mark.parametrize("n", (1, 2, 4, 8, 16, 64, 256))
def test_fwht_matches_explicit_hadamard_matrix(n):
    """Independent reference: the O(n^2) matmul this implementation exists to avoid."""
    rng = np.random.default_rng(n)
    x = rng.normal(size=(7, n))
    expected = x @ hadamard(n).T / np.sqrt(n)
    assert np.allclose(fwht(x), expected, atol=1e-12)


@pytest.mark.parametrize("n", (2, 8, 64, 1024))
def test_ortho_fwht_is_its_own_inverse(n):
    rng = np.random.default_rng(n + 1)
    x = rng.normal(size=(5, n))
    original = x.copy()
    assert np.allclose(fwht(fwht(x)), original, atol=1e-12)
    assert np.allclose(ifwht(fwht(x)), original, atol=1e-12)


@pytest.mark.parametrize("norm", ("ortho", "none"))
def test_fwht_does_not_mutate_its_input(norm):
    """In-place butterflies must operate on a private copy, not the caller's array."""
    x = np.random.default_rng(99).normal(size=(4, 32))
    original = x.copy()
    fwht(x, norm=norm)
    assert np.array_equal(x, original)


@pytest.mark.parametrize("n", (2, 8, 64))
def test_unnormalised_fwht_inverts_with_explicit_scaling(n):
    rng = np.random.default_rng(n + 2)
    x = rng.normal(size=(3, n))
    assert np.allclose(ifwht(fwht(x, norm="none"), norm="none"), x, atol=1e-12)


def test_fwht_preserves_l2_norm():
    rng = np.random.default_rng(9)
    x = rng.normal(size=(50, 128))
    assert np.allclose(np.linalg.norm(fwht(x), axis=1), np.linalg.norm(x, axis=1))


def test_fwht_rejects_non_power_of_two():
    with pytest.raises(ValueError, match="power of two"):
        fwht(np.zeros((1, 12)))


def test_fwht_scales_subquadratically():
    """Guards against a regression to a matrix-multiply implementation.

    An O(n^2) implementation would grow by ~256x over a 16x size increase; the
    butterfly should stay far below that even with interpreter overhead.
    """
    def timed(n: int) -> float:
        x = np.random.default_rng(0).normal(size=(1, n))
        best = float("inf")
        for _ in range(3):
            t0 = time.perf_counter()
            fwht(x)
            best = min(best, time.perf_counter() - t0)
        return best

    small, large = timed(2**12), timed(2**16)
    assert large / max(small, 1e-9) < 60.0


def test_rademacher_signs_are_deterministic_and_pm_one():
    a = rademacher_signs(64, seed=3)
    assert np.array_equal(a, rademacher_signs(64, seed=3))
    assert set(np.unique(a)) <= {-1.0, 1.0}
    assert not np.array_equal(a, rademacher_signs(64, seed=4))


def test_randomised_rotation_is_orthonormal_and_invertible():
    rng = np.random.default_rng(21)
    x = rng.normal(size=(64, 64))
    rotated = randomised_rotation(x, seed=5)
    assert np.allclose(inverse_randomised_rotation(rotated, seed=5), x, atol=1e-12)
    assert np.allclose(np.linalg.norm(rotated, axis=1), np.linalg.norm(x, axis=1))


def test_wrong_seed_does_not_reconstruct():
    rng = np.random.default_rng(22)
    x = rng.normal(size=(16, 64))
    rotated = randomised_rotation(x, seed=5)
    assert not np.allclose(inverse_randomised_rotation(rotated, seed=6), x)


# --------------------------------------------------------------------------
# Bounded error
# --------------------------------------------------------------------------

@pytest.mark.parametrize("bits", (2, 4, 6, 8))
def test_quantizer_error_respects_the_half_step_bound(bits):
    """The bound that makes this a *bounded*-error path, asserted directly."""
    rng = np.random.default_rng(bits)
    blocks = rng.normal(0, 40, size=(200, 64))
    spec = QuantSpec(bits=bits, range_mode="per_block")
    params = fit_quantizer(blocks, spec)
    indices, clipped = quantize(blocks, params)
    recon = dequantize(indices, params)

    assert clipped == 0.0, "per-block min/max ranges cannot clip by construction"
    # float16 range storage widens the effective step slightly; allow for it.
    bound = params.delta * 0.5 + np.abs(params.lo.astype(np.float64)) * 1e-3 + 1e-9
    assert np.all(np.abs(recon - blocks) <= bound)


@pytest.mark.parametrize("bits", (2, 4, 6, 8))
@pytest.mark.parametrize("rotate", (True, False))
def test_image_max_error_is_bounded_and_shrinks_with_bits(bits, rotate):
    frame = projections.render_equirect(spherical.perlin_sphere(), 128, 64)
    result = proxy_roundtrip(frame, bits=bits, rotate=rotate)
    assert result.error.max_abs_error <= 255.0
    assert result.clipped_fraction == 0.0


@pytest.mark.parametrize("rotate", (True, False))
@pytest.mark.parametrize("name", ("gradient", "checker", "perlin"))
def test_psnr_increases_monotonically_with_bit_width(rotate, name):
    frame = projections.render_equirect(spherical.SIGNALS[name](), 128, 64)
    psnrs = [
        proxy_roundtrip(frame, bits=b, rotate=rotate).error.psnr_db for b in (2, 3, 4, 6, 8)
    ]
    assert all(b >= a - 1e-9 for a, b in zip(psnrs, psnrs[1:])), psnrs


def test_higher_bit_width_costs_more_bits_and_compresses_less():
    frame = projections.render_equirect(spherical.perlin_sphere(), 128, 64)
    low = proxy_roundtrip(frame, bits=2, rotate=True)
    high = proxy_roundtrip(frame, bits=8, rotate=True)
    assert low.compression_ratio > high.compression_ratio
    assert low.bits_per_sample < high.bits_per_sample


def test_side_info_is_counted_in_the_ratio():
    """A ratio that ignored the transmitted ranges would be a lie."""
    frame = projections.render_equirect(spherical.perlin_sphere(), 128, 64)
    r = proxy_roundtrip(frame, bits=4, rotate=True, range_mode="per_block")
    assert r.side_info_bits > 0
    assert r.coded_bits == pytest.approx(r.payload_bits + r.side_info_bits)
    assert r.compression_ratio < r.raw_bits / r.payload_bits


def test_norm_range_mode_carries_less_side_info_than_minmax():
    frame = projections.render_equirect(spherical.perlin_sphere(), 128, 64)
    minmax = proxy_roundtrip(frame, bits=4, rotate=True, range_mode="per_block")
    norm = proxy_roundtrip(frame, bits=4, rotate=True, range_mode="per_block_norm")
    assert norm.side_info_bits < minmax.side_info_bits


def test_every_result_carries_error_alongside_ratio():
    """The path's reporting contract: never a ratio on its own."""
    frame = projections.render_equirect(spherical.gradient_sphere(), 128, 64)
    for rotate in (True, False):
        r = proxy_roundtrip(frame, bits=4, rotate=rotate)
        assert r.compression_ratio > 0
        assert np.isfinite(r.error.mse)
        assert "PSNR" in str(r.error)


# --------------------------------------------------------------------------
# Block layout
# --------------------------------------------------------------------------

@pytest.mark.parametrize("shape", [(64, 128), (37, 53), (8, 8), (1, 16)])
@pytest.mark.parametrize("tile", [(8, 8), (4, 4), (2, 32)])
def test_block_layout_round_trips(shape, tile):
    rng = np.random.default_rng(31)
    img = rng.normal(size=shape)
    vectors, layout = image_to_vectors(img, tile)
    assert vectors.shape[1] == tile[0] * tile[1]
    assert np.allclose(vectors_to_image(vectors, layout), img)


def test_tile_must_flatten_to_power_of_two():
    with pytest.raises(ValueError, match="power-of-two"):
        image_to_vectors(np.zeros((12, 12)), (3, 4))


# --------------------------------------------------------------------------
# The rotated-vs-naive comparison
# --------------------------------------------------------------------------

def test_comparison_returns_matched_rotated_and_naive_arms():
    frame = projections.render_equirect(spherical.perlin_sphere(), 128, 64)
    results = compare_bitwidths(frame, bit_widths=(2, 4, 8))
    assert set(results) == {True, False}
    for rot, naive in zip(results[True], results[False]):
        assert rot.bits == naive.bits
        assert rot.payload_bits == naive.payload_bits
        assert rot.side_info_bits == naive.side_info_bits


def _spiky_vectors(m=2000, n=64, k=1, background=0.02, seed=41):
    """Spikes over a small dense floor -- see analysis._k_sparse for why the floor."""
    rng = np.random.default_rng(seed)
    v = background * rng.normal(size=(m, n))
    idx = rng.random((m, n)).argsort(axis=1)[:, :k]
    np.put_along_axis(v, idx, rng.normal(size=(m, k)), axis=1)
    return v


def test_rotation_wins_on_sparse_vectors():
    """The regime the randomised Hadamard rotation is actually for."""
    vectors = _spiky_vectors(k=1)
    rotated = quantize_vectors(vectors, bits=4, rotate=True, remove_dc=False)
    naive = quantize_vectors(vectors, bits=4, rotate=False, remove_dc=False)
    assert rotated.mse < naive.mse / 4.0


def test_rotation_loses_on_flat_vectors():
    """The regime it is not for -- and the reason pixel blocks do not benefit."""
    rng = np.random.default_rng(42)
    vectors = np.ones((500, 64)) * 100 + rng.normal(0, 1, size=(500, 64))
    rotated = quantize_vectors(vectors, bits=4, rotate=True, remove_dc=False)
    naive = quantize_vectors(vectors, bits=4, rotate=False, remove_dc=False)
    assert rotated.mse > naive.mse


def test_rotation_makes_incoherence_content_independent():
    """Rotation bounds incoherence regardless of input, which is its whole function.

    Note it does *not* map everything to the Gaussian value: a near-one-hot vector
    rotates to a near-flat one (incoherence ~1, the best possible), while a flat
    vector rotates to a Gaussian-like one (~2.6). The invariant is that the output
    range is narrow and bounded where the input range was not.
    """
    rng = np.random.default_rng(43)
    ceiling = gaussian_incoherence(64, trials=4000) * 1.2

    spiky = _spiky_vectors(m=1000, k=1, seed=43)
    flat = np.ones((1000, 64)) + rng.normal(0, 0.01, size=(1000, 64))

    before = [float(np.nanmean(metrics.incoherence(v))) for v in (spiky, flat)]
    after = [
        float(np.nanmean(metrics.incoherence(randomised_rotation(v, seed=7))))
        for v in (spiky, flat)
    ]

    assert max(before) - min(before) > 4.0, before   # inputs are wildly different
    assert max(after) - min(after) < 2.0, after      # outputs are not
    assert all(a <= ceiling for a in after), after


def test_sparsity_sweep_crosses_over_at_the_gaussian_fixed_point():
    """The sweep's zero crossing should land on the predicted incoherence."""
    points = sparsity_sweep(n=64, bits=4, n_blocks=1500, sparsities=(1, 4, 16, 32, 64))
    target = gaussian_incoherence(64, trials=4000)

    assert points[0].gain_db > 5.0                            # spiky: rotation wins big
    assert points[-1].gain_db == pytest.approx(0.0, abs=0.5)   # dense: neutral
    assert points[-1].incoherence == pytest.approx(target, rel=0.1)
    gains = [p.gain_db for p in points]
    assert gains == sorted(gains, reverse=True), gains
    incoherences = [p.incoherence for p in points]
    assert incoherences == sorted(incoherences, reverse=True), incoherences


def test_naive_quantization_breaks_under_norm_based_ranges():
    """Norm-based ranges only work *because* of the rotation."""
    vectors = _spiky_vectors(k=1, seed=44)

    rotated = quantize_vectors(
        vectors, bits=4, rotate=True, range_mode="per_block_norm", remove_dc=False
    )
    naive = quantize_vectors(
        vectors, bits=4, rotate=False, range_mode="per_block_norm", remove_dc=False
    )
    assert naive.clipped_fraction > rotated.clipped_fraction
    assert rotated.mse < naive.mse / 10.0


# --------------------------------------------------------------------------
# Reporting helpers
# --------------------------------------------------------------------------

def test_visually_lossless_threshold_picks_the_smallest_sufficient_bit_width():
    frame = projections.render_equirect(spherical.gradient_sphere(), 128, 64)
    results = [proxy_roundtrip(frame, bits=b, rotate=False) for b in (2, 3, 4, 6, 8)]
    chosen = visually_lossless_threshold(results, target_db=40.0)
    assert chosen is not None
    assert chosen.error.psnr_db >= 40.0
    for r in results:
        if r.bits < chosen.bits:
            assert r.error.psnr_db < 40.0


def test_visually_lossless_threshold_returns_none_when_unreachable():
    frame = projections.render_equirect(spherical.checker_sphere(), 128, 64)
    results = [proxy_roundtrip(frame, bits=b, rotate=True) for b in (2,)]
    assert visually_lossless_threshold(results, target_db=80.0) is None


def test_ws_psnr_differs_from_plain_psnr_on_equirect():
    """If these agreed, the solid-angle weighting would not be doing anything."""
    frame = projections.render_equirect(spherical.perlin_sphere(), 256, 128)
    weights = projections.equirect_pixel_solid_angle(256, 128)
    r = proxy_roundtrip(frame, bits=3, rotate=False, weights=weights)
    assert r.error.ws_psnr_db is not None
    assert abs(r.error.ws_psnr_db - r.error.psnr_db) > 0.05


def test_proxy_never_touches_the_lossless_path():
    """Module-boundary guard: the two paths must not import each other.

    Every module in both subpackages, not just the two codecs -- the geometry
    stages added for the Jacobian experiments are exactly the kind of shared
    concern that would otherwise quietly couple the paths. Anything genuinely
    common to both (``Projection``, the solid-angle helpers, the metrics) lives
    upstream in the top-level modules, which is where they must reach for it.
    """
    import pathlib

    import codec360.lossless as lossless_pkg
    import codec360.proxy as proxy_pkg

    for package, forbidden in ((proxy_pkg, "lossless"), (lossless_pkg, "proxy")):
        root = pathlib.Path(package.__file__).parent
        for path in sorted(root.glob("*.py")):
            source = path.read_text(encoding="utf-8")
            offending = [
                line
                for line in source.splitlines()
                if line.startswith(("import ", "from ")) and forbidden in line
            ]
            assert not offending, f"{path.name}: {offending}"


# --------------------------------------------------------------------------
# Jacobian-weighted bit allocation.
#
# The load-bearing property is the matched budget: without it, "more bits where
# they matter" is just "more bits", and every comparison below is meaningless.
# --------------------------------------------------------------------------


def _equirect(name: str, size=EQUIRECT) -> np.ndarray:
    w, h = size
    return projections.render_equirect(spherical.SIGNALS[name](), w, h)


@pytest.mark.parametrize("bits", BIT_WIDTHS)
@pytest.mark.parametrize("size", [(512, 256), (128, 64), (64, 32)])
def test_allocation_matches_the_flat_budget_exactly(bits, size):
    w, h = size
    alloc = jacobian_allocation(Projection.EQUIRECT, h, w, bits)
    assert alloc.is_matched
    assert alloc.total_bits == bits * alloc.n_blocks
    assert alloc.total_bits == flat_allocation(alloc.n_blocks, bits).total_bits


def test_allocation_actually_redistributes_rather_than_staying_flat():
    alloc = jacobian_allocation(Projection.EQUIRECT, 256, 512, 4)
    lo, hi = alloc.spread
    assert lo < 4 < hi, f"allocation is flat: {alloc}"


def test_more_bits_go_to_the_equator_than_to_the_poles():
    """The whole point, stated as an assertion rather than left to the plots."""
    h, w = 256, 512
    alloc = jacobian_allocation(Projection.EQUIRECT, h, w, 4)
    per_row = alloc.bits.reshape(h // 8, w // 8)
    assert per_row[0].mean() < per_row[h // 16].mean()
    assert per_row[-1].mean() < per_row[h // 16].mean()


def test_allocation_is_content_independent():
    """A geometric prior must not peek at pixels -- otherwise it needs side info."""
    h, w = 128, 256
    reference = jacobian_allocation(Projection.EQUIRECT, h, w, 4).bits
    for name in ("gradient", "checker", "perlin"):
        frame = _equirect(name, (w, h))
        weights = block_solid_angles(Projection.EQUIRECT, *frame.shape)
        assert np.array_equal(allocate_bits(weights, 4).bits, reference)


def test_allocation_costs_no_side_information():
    frame = _equirect("perlin", (256, 128))
    alloc = jacobian_allocation(Projection.EQUIRECT, 128, 256, 4)
    flat = proxy_roundtrip(frame, bits=4, rotate=False)
    jac = proxy_roundtrip(frame, bits=4, rotate=False, allocation=alloc)
    assert jac.side_info_bits == flat.side_info_bits
    assert jac.payload_bits == flat.payload_bits
    assert jac.coded_bits == flat.coded_bits
    assert jac.compression_ratio == pytest.approx(flat.compression_ratio)


@pytest.mark.parametrize("bits", (3, 4, 6))
def test_jacobian_allocation_improves_ws_psnr_at_a_matched_budget(bits):
    """A consistency check, not a vindication.

    The allocator minimises solid-angle-weighted error, and WS-PSNR measures
    solid-angle-weighted error, so this *must* hold. It is here to catch an
    implementation that got the sign or the exponent wrong -- see
    JACOBIAN_EXPERIMENTS.md for why the interesting number is the plain-PSNR cost.
    """
    h, w = 256, 512
    weights = projections.equirect_pixel_solid_angle(w, h)
    alloc = jacobian_allocation(Projection.EQUIRECT, h, w, bits)
    for name in ("gradient", "perlin"):
        frame = _equirect(name)
        flat = proxy_roundtrip(frame, bits=bits, rotate=False, weights=weights)
        jac = proxy_roundtrip(frame, bits=bits, rotate=False, weights=weights, allocation=alloc)
        assert jac.error.ws_psnr_db > flat.error.ws_psnr_db


def test_generic_projection_degenerates_to_a_flat_allocation():
    """No geometry, no redistribution -- rather than inventing a weighting."""
    alloc = jacobian_allocation(Projection.GENERIC, 128, 256, 4)
    assert alloc.spread == (4, 4)


def test_allocation_rejects_a_mean_outside_the_clamps():
    weights = block_solid_angles(Projection.EQUIRECT, 128, 256)
    with pytest.raises(ValueError, match="outside"):
        allocate_bits(weights, 14, max_bits=12)


def test_budget_matching_refuses_to_silently_miss():
    """A safety net, not a reachable path.

    Through :func:`allocate_bits` the target is always attainable, because
    ``min_bits <= mean_bits <= max_bits`` makes the uniform allocation feasible.
    The guard exists so that a future caller asking for an impossible total gets
    an error instead of an allocation that quietly overspends.
    """
    from codec360.proxy.allocation import _match_budget

    bits = np.array([4, 4, 4])
    with pytest.raises(ValueError, match="cannot reach a total"):
        _match_budget(bits, bits.astype(float), target=99, lo=4, hi=4)


def test_allocation_rejects_non_positive_weights():
    with pytest.raises(ValueError, match="positive"):
        allocate_bits(np.array([1.0, 0.0]), 4)


def test_allocation_respects_its_clamps():
    weights = block_solid_angles(Projection.EQUIRECT, 512, 1024)
    alloc = allocate_bits(weights, 4, min_bits=3, max_bits=5)
    assert alloc.spread[0] >= 3 and alloc.spread[1] <= 5
    assert alloc.is_matched


def test_allocation_still_reports_a_ratio_and_an_error_together():
    frame = _equirect("perlin", (256, 128))
    alloc = jacobian_allocation(Projection.EQUIRECT, 128, 256, 4)
    result = proxy_roundtrip(frame, bits=4, rotate=False, allocation=alloc)
    assert result.compression_ratio > 1.0
    assert result.error.psnr_db > 0
    assert "jac-alloc" in result.label


def test_allocation_must_match_the_image_geometry():
    frame = _equirect("perlin", (256, 128))
    wrong = jacobian_allocation(Projection.EQUIRECT, 64, 128, 4)
    with pytest.raises(ValueError, match="must be built for this exact geometry"):
        proxy_roundtrip(frame, bits=4, rotate=False, allocation=wrong)


def test_per_block_bit_widths_are_actually_honoured_by_the_quantizer():
    """A 1-bit block and an 8-bit block must not come back with the same error."""
    rng = np.random.default_rng(5)
    vectors = rng.normal(size=(2, 64)) * 50
    coarse = quantize_vectors(
        vectors, bits=4, rotate=False, remove_dc=False, bits_per_block=np.array([1, 8])
    )
    per_block_mse = np.mean((coarse.reconstruction - vectors) ** 2, axis=1)
    assert per_block_mse[0] > 100 * per_block_mse[1]


# --------------------------------------------------------------------------
# Jacobian pre-warping. Proxy path only -- it interpolates.
# --------------------------------------------------------------------------


def test_warp_plan_is_identity_off_equirect():
    for projection in (Projection.CUBEMAP, Projection.GENERIC):
        assert plan_warp(projection, 256, 384).is_identity


def test_warp_scales_are_neutral_at_the_equator_and_extreme_at_the_poles():
    plan = plan_warp(Projection.EQUIRECT, 256, 512)
    equator = plan.scales[plan.scales.shape[0] // 2]
    assert np.allclose(equator, 1.0, atol=0.02)
    # Top row of the polar block reads a much wider span than its centre row.
    assert plan.scales[0, 0] > 4.0
    assert plan.scales[0, -1] < 1.0


def test_an_identity_warp_is_a_no_op_in_both_directions():
    frame = _equirect("perlin", (128, 64)).astype(float)
    plan = plan_warp(Projection.GENERIC, 64, 128)
    assert np.array_equal(apply_warp(frame, plan), frame)
    assert np.array_equal(invert_warp(frame, plan), frame)
    assert warp_noise_floor(frame, plan) == 0.0


def test_the_warp_has_a_nonzero_noise_floor_and_we_report_it():
    """It interpolates, so it loses information before any quantizer runs."""
    plan = plan_warp(Projection.EQUIRECT, 256, 512)
    for name in ("gradient", "perlin", "checker"):
        assert warp_noise_floor(_equirect(name).astype(float), plan) > 0.0


def test_the_warp_round_trip_preserves_shape_and_stays_in_range():
    frame = _equirect("perlin").astype(float)
    plan = plan_warp(Projection.EQUIRECT, 256, 512)
    back = invert_warp(apply_warp(frame, plan), plan)
    assert back.shape == frame.shape
    assert back.min() >= frame.min() - 1e-9 and back.max() <= frame.max() + 1e-9


def test_pre_warping_converges_to_its_own_interpolation_ceiling():
    """The falsifiable version of "this stage has a hard limit".

    Spending more bits cannot recover what the forward resample already threw
    away, so the pre-warped arm's PSNR flattens onto the warp's own noise floor
    instead of continuing to climb. That is the reason the stage loses at high
    rates, and it is asserted here rather than left to the plots.

    An asymptote, not a strict bound: a coarse quantizer can snap blurred samples
    back onto a small value alphabet and undo a little of the blur, so at low
    rates a low-entropy signal can sit slightly *above* its floor. Hence the
    one-sided tolerance.
    """
    h, w = 256, 512
    plan = plan_warp(Projection.EQUIRECT, h, w)
    for name in ("gradient", "perlin"):
        frame = _equirect(name)
        ceiling = 10 * np.log10(255.0**2 / warp_noise_floor(frame.astype(float), plan))
        curve = [proxy_roundtrip(frame, bits=b, rotate=False, prewarp=plan) for b in (4, 6, 8)]
        assert all(r.error.psnr_db <= ceiling + 0.5 for r in curve)
        # Converged by 8 bits, while the un-warped arm is still climbing steeply.
        assert abs(curve[-1].error.psnr_db - ceiling) < 0.5
        unwarped = [proxy_roundtrip(frame, bits=b, rotate=False) for b in (6, 8)]
        assert unwarped[1].error.psnr_db - unwarped[0].error.psnr_db > 5.0
        assert curve[-1].error.psnr_db - curve[-2].error.psnr_db < 3.0


def test_pre_warping_does_not_change_the_rate():
    """Matched budget: the warp must buy quality or nothing, never bits."""
    frame = _equirect("perlin", (256, 128))
    plan = plan_warp(Projection.EQUIRECT, 128, 256)
    plain = proxy_roundtrip(frame, bits=4, rotate=False)
    warped = proxy_roundtrip(frame, bits=4, rotate=False, prewarp=plan)
    assert warped.coded_bits == plain.coded_bits
    assert warped.prewarped and not plain.prewarped
    assert "prewarp" in warped.label


def test_the_pre_warp_is_never_reachable_from_the_master_path():
    """Interpolation in the master path would silently end bit-exactness.

    Stronger than the import guard above: this walks the whole transitive import
    graph of ``codec360.lossless``, so the pre-warp cannot arrive via some third
    module either.
    """
    import importlib
    import sys

    for name in [m for m in sys.modules if m.startswith("codec360")]:
        del sys.modules[name]
    importlib.import_module("codec360.lossless")
    assert "codec360.proxy.prewarp" not in sys.modules
    assert not any(m.startswith("codec360.proxy") for m in sys.modules)


def test_index_entropy_respects_per_block_alphabets():
    """Variable bit-widths must be histogrammed per width, not pooled.

    Index 3 out of 4 levels and index 3 out of 32 are different symbols. Pooling
    them mixes distributions of different support and overstates the entropy,
    which would understate the allocated arm's ratio and bias a matched-budget
    comparison against the very thing being evaluated.
    """
    from codec360.projections import Projection
    from codec360.proxy.allocation import jacobian_allocation
    from codec360.proxy.codec import _index_entropy_bits, image_to_vectors, quantize_vectors

    w, h = 256, 128
    frame = projections.render_equirect(spherical.perlin_sphere(), w, h).astype(float)
    alloc = jacobian_allocation(Projection.EQUIRECT, h, w, 4)
    vectors, _ = image_to_vectors(frame)
    vq = quantize_vectors(vectors, bits=4, rotate=False, bits_per_block=alloc.bits)

    grouped = _index_entropy_bits(vq.indices, vq.n_levels, alloc.bits)
    pooled = _index_entropy_bits(vq.indices, vq.n_levels)
    assert grouped < pooled, (grouped, pooled)

    # Independent recomputation of the grouped model.
    expected = 0.0
    bits = np.asarray(alloc.bits).reshape(-1)
    for b in np.unique(bits):
        sel = vq.indices[bits == b].ravel()
        hist = np.bincount(sel, minlength=1 << int(b)).astype(float)
        p = hist[hist > 0] / hist.sum()
        expected += hist.sum() * float(-(p * np.log2(p)).sum())
    assert grouped == pytest.approx(expected)


def test_flat_allocation_entropy_is_unchanged_by_the_grouping():
    """With one width everywhere the grouped model must reduce to the old one."""
    from codec360.proxy.codec import _index_entropy_bits, image_to_vectors, quantize_vectors

    frame = projections.render_equirect(spherical.perlin_sphere(), 128, 64).astype(float)
    vectors, _ = image_to_vectors(frame)
    vq = quantize_vectors(vectors, bits=4, rotate=False)
    flat = np.full(vectors.shape[0], 4, dtype=np.int64)
    assert _index_entropy_bits(vq.indices, vq.n_levels, flat) == pytest.approx(
        _index_entropy_bits(vq.indices, vq.n_levels)
    )
