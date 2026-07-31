"""Tests for the metrics module and the optional/generic baselines."""

from __future__ import annotations

import numpy as np
import pytest

from codec360 import metrics, projections, sequence, spherical
from codec360.baselines import (
    ffmpeg_available,
    ffmpeg_baselines,
    generic_baselines,
)


def test_identical_frames_give_zero_error_and_infinite_psnr():
    frame = projections.render_equirect(spherical.perlin_sphere(), 64, 32)
    assert metrics.mse(frame, frame) == 0.0
    assert metrics.psnr(frame, frame) == float("inf")
    assert metrics.max_abs_error(frame, frame) == 0.0


def test_psnr_matches_its_definition():
    a = np.zeros((8, 8))
    b = np.full((8, 8), 10.0)
    assert metrics.mse(a, b) == pytest.approx(100.0)
    assert metrics.psnr(a, b) == pytest.approx(10 * np.log10(255.0**2 / 100.0))


def test_shape_mismatch_is_rejected():
    with pytest.raises(ValueError, match="shape mismatch"):
        metrics.mse(np.zeros((4, 4)), np.zeros((4, 5)))


def test_ws_psnr_downweights_polar_error():
    """Error concentrated at the poles must score better under WS-PSNR."""
    w, h = 128, 64
    weights = projections.equirect_pixel_solid_angle(w, h)
    reference = np.full((h, w), 128.0)

    polar = reference.copy()
    polar[:4, :] += 40.0
    equatorial = reference.copy()
    equatorial[h // 2 - 2 : h // 2 + 2, :] += 40.0

    # Same number of corrupted pixels, so plain PSNR cannot tell them apart.
    assert metrics.psnr(reference, polar) == pytest.approx(metrics.psnr(reference, equatorial))
    assert metrics.ws_psnr(reference, polar, weights) > metrics.ws_psnr(
        reference, equatorial, weights
    )


def test_incoherence_bounds_are_respected():
    n = 64
    flat = np.ones((1, n))
    one_hot = np.zeros((1, n))
    one_hot[0, 0] = 1.0
    assert metrics.incoherence(flat)[0] == pytest.approx(1.0)
    assert metrics.incoherence(one_hot)[0] == pytest.approx(np.sqrt(n))


def test_incoherence_of_zero_vector_is_nan_not_a_crash():
    assert np.isnan(metrics.incoherence(np.zeros((1, 8)))[0])


def test_error_stats_string_includes_all_fields():
    a = np.zeros((8, 8))
    b = np.ones((8, 8))
    text = str(metrics.error_stats(a, b, weights=np.ones((8, 8))))
    assert "MSE" in text and "PSNR" in text and "max|err|" in text


def test_compression_ratio_rejects_nonpositive_size():
    with pytest.raises(ValueError):
        metrics.compression_ratio(100, 0)


# --------------------------------------------------------------------------
# Baselines
# --------------------------------------------------------------------------

def test_generic_baselines_report_plausible_ratios():
    frames = sequence.generate_equirect_sequence(
        sequence.SequenceSpec(n_frames=6, equirect_size=(64, 32))
    )
    results = generic_baselines(frames)
    assert len(results) == 4
    for r in results:
        assert r.raw_bytes == frames.nbytes
        assert r.compression_ratio > 1.0


def test_generic_compressors_beat_the_block_codec_on_synthetic_structure():
    """Pins a real limitation so it cannot be quietly lost.

    A general-purpose LZ compressor beats the block-transform master path on the
    smooth-gradient frame, by a wide margin. This is not a bug in the codec; it is a
    property of the synthetic content. The gradient frame's rows are nearly
    identical to one another and the checkerboard repeats exactly, so the redundancy
    is *long-range and periodic* -- LZ77 matches whole rows, while an 8x8 block
    transform can only see 8 pixels in any direction.

    The consequence for the report matters more than the number: absolute
    compression ratios on this synthetic harness are not predictive of real 360
    footage, which has neither exact row repetition nor exact periodicity. The
    synthetic frames are here to verify correctness and to compare codec variants
    against each other, and this test exists so that nobody reads the ratio table as
    a performance forecast.
    """
    from codec360.lossless import TemporalMode, roundtrip

    frame = projections.render_equirect(spherical.gradient_sphere(), 256, 128)
    ours = roundtrip(frame, mode=TemporalMode.INTRA)
    best_generic = max(r.compression_ratio for r in generic_baselines(frame))

    assert ours.bit_exact
    assert best_generic > ours.compression_ratio


def test_block_skip_flag_earns_its_place_on_static_content():
    """The temporal skip flag must measurably help, or it is just header bloat."""
    from codec360.lossless import CodingMode, TemporalMode, encode_frames

    frames = sequence.generate_equirect_sequence(
        sequence.SequenceSpec(n_frames=12, equirect_size=(128, 64))
    )
    intra = encode_frames(frames, mode=TemporalMode.INTRA, coding=CodingMode.TRANSFORM)
    inter = encode_frames(frames, mode=TemporalMode.DIFFERENCE, coding=CodingMode.TRANSFORM)
    assert len(inter) < len(intra) / 4


def test_ffmpeg_baselines_stub_out_cleanly_when_unavailable():
    """The prototype must run on a machine with no media tooling."""
    frames = sequence.generate_equirect_sequence(
        sequence.SequenceSpec(n_frames=4, equirect_size=(64, 32))
    )
    results = ffmpeg_baselines(frames, verify=False)
    assert len(results) >= 1
    for r in results:
        if ffmpeg_available():
            if r.available:
                assert r.compression_ratio > 0
            else:
                assert r.reason
        else:
            assert not r.available
            assert "not found" in r.reason
            assert r.compression_ratio is None
            assert "unavailable" in str(r)


@pytest.mark.skipif(not ffmpeg_available(), reason="ffmpeg binary not installed")
@pytest.mark.parametrize(
    "encoder", ("FFV1", "AV1 (libaom, lossless)", "HEVC (x265, lossless)")
)
def test_ffmpeg_lossless_encoders_are_actually_lossless(encoder):
    """Every encoder we *call* lossless must survive a decode-back check.

    Not a formality. ffmpeg 8.0 accepts libaom's top-level ``-lossless 1`` and
    then silently discards it, falling back to CRF 32; the baseline reported a
    ~2x inflated ratio under a "lossless AV1" label until this test existed.
    A flag named lossless is not evidence of losslessness.
    """
    frames = sequence.generate_equirect_sequence(
        sequence.SequenceSpec(n_frames=4, equirect_size=(64, 32))
    )
    (result,) = ffmpeg_baselines(frames, encoders=(encoder,), verify=True)
    if not result.available:
        pytest.skip(f"{encoder} unavailable in this ffmpeg build: {result.reason}")
    assert result.lossless_verified is True, str(result)
    assert result.usable_as_lossless_baseline


def test_a_lossy_encode_is_not_offered_as_a_lossless_baseline():
    """A failed verification must disqualify the ratio, not just annotate it."""
    from codec360.baselines.ffmpeg_baseline import FFmpegResult

    lossy = FFmpegResult("bogus", available=True, raw_bytes=1000, compressed_bytes=10,
                         lossless_verified=False)
    assert not lossy.usable_as_lossless_baseline
    assert "NOT LOSSLESS" in str(lossy)
    assert "not\ncomparable" in str(lossy) or "not comparable" in str(lossy)

    good = FFmpegResult("fine", available=True, raw_bytes=1000, compressed_bytes=500,
                        lossless_verified=True)
    assert good.usable_as_lossless_baseline
    assert "2.00x" in str(good)
