"""The non-negotiable tests: the master path must be bit-exact, always.

Every test in this file compares with ``np.array_equal`` on the raw integer
arrays. There is no tolerance parameter anywhere, deliberately -- "close" is a
failure for an archival master. If a test here fails, the bitstream it produced
must not be used, and the fix is to the codec, never to the assertion.
"""

from __future__ import annotations

import numpy as np
import pytest

from codec360 import projections, sequence, spherical
from codec360.lossless import (
    CodingMode,
    TemporalMode,
    decode_frames,
    encode_frames,
    roundtrip,
)

FRAME_TYPES = ("gradient", "checker", "perlin")
RESOLUTIONS = ((64, 32), (256, 128))


def _equirect(name: str, size, bit_depth: int = 8) -> np.ndarray:
    w, h = size
    return projections.render_equirect(spherical.SIGNALS[name](), w, h, bit_depth=bit_depth)


def _cubemap(name: str, face: int, bit_depth: int = 8) -> np.ndarray:
    return projections.faces_to_grid(
        projections.render_cubemap(spherical.SIGNALS[name](), face, bit_depth=bit_depth)
    )


@pytest.mark.parametrize("name", FRAME_TYPES)
@pytest.mark.parametrize("size", RESOLUTIONS)
def test_equirect_frame_is_bit_exact(name, size):
    frame = _equirect(name, size)
    result = roundtrip(frame, mode=TemporalMode.INTRA)
    assert result.bit_exact
    assert np.array_equal(decode_frames(result.bitstream)[0], frame)


@pytest.mark.parametrize("name", FRAME_TYPES)
@pytest.mark.parametrize("face", (32, 64))
def test_cubemap_frame_is_bit_exact(name, face):
    frame = _cubemap(name, face)
    result = roundtrip(frame, mode=TemporalMode.INTRA)
    assert result.bit_exact
    assert np.array_equal(decode_frames(result.bitstream)[0], frame)


@pytest.mark.parametrize("block", (4, 8, 16))
@pytest.mark.parametrize("coding", tuple(CodingMode))
def test_every_coding_mode_is_bit_exact(block, coding):
    """Each mode individually, not just whichever one the encoder happens to pick."""
    frame = _equirect("perlin", (128, 64))
    result = roundtrip(frame, block=block, mode=TemporalMode.INTRA, coding=coding)
    assert result.bit_exact
    assert result.coding is coding


@pytest.mark.parametrize("mode", tuple(TemporalMode))
def test_sequence_is_bit_exact(mode):
    frames = sequence.generate_equirect_sequence(
        sequence.SequenceSpec(n_frames=12, equirect_size=(128, 64))
    )
    result = roundtrip(frames, mode=mode)
    assert result.bit_exact
    assert np.array_equal(decode_frames(result.bitstream), frames)


def test_cubemap_sequence_is_bit_exact():
    frames = sequence.generate_cubemap_sequence(
        sequence.SequenceSpec(n_frames=8, cubemap_face=32)
    )
    result = roundtrip(frames, mode=TemporalMode.DIFFERENCE)
    assert result.bit_exact


def test_uint16_is_bit_exact():
    frame = _equirect("perlin", (128, 64), bit_depth=16)
    assert frame.dtype == np.uint16
    result = roundtrip(frame, mode=TemporalMode.INTRA)
    assert result.bit_exact
    assert decode_frames(result.bitstream).dtype == np.uint16


@pytest.mark.parametrize("shape", [(37, 53), (65, 1), (1, 129), (3, 3)])
def test_non_block_aligned_shapes_are_bit_exact(shape):
    """Padding must not leak into the reconstruction."""
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 256, size=shape, dtype=np.uint8)
    assert roundtrip(frame, mode=TemporalMode.INTRA).bit_exact


@pytest.mark.parametrize(
    "frame",
    [
        np.zeros((32, 32), dtype=np.uint8),
        np.full((32, 32), 255, dtype=np.uint8),
        np.array([[0, 255] * 16] * 32, dtype=np.uint8),
    ],
    ids=["all-zero", "all-max", "extreme-alternating"],
)
def test_degenerate_frames_are_bit_exact(frame):
    assert roundtrip(frame, mode=TemporalMode.INTRA).bit_exact


def test_random_noise_is_bit_exact():
    """Incompressible input is the case most likely to break a container."""
    rng = np.random.default_rng(1234)
    frames = rng.integers(0, 256, size=(4, 64, 64), dtype=np.uint8)
    result = roundtrip(frames, mode=TemporalMode.DIFFERENCE)
    assert result.bit_exact


def test_master_path_never_expands_its_input():
    """The STORED fallback must cap the bitstream at raw size plus a small header."""
    rng = np.random.default_rng(7)
    frames = rng.integers(0, 256, size=(2, 64, 64), dtype=np.uint8)
    stream = encode_frames(frames, mode=TemporalMode.DIFFERENCE)
    overhead = len(stream) - frames.nbytes
    assert overhead <= 64, f"bitstream exceeded raw size by {overhead} bytes"


def test_verification_failure_raises_loudly():
    """A corrupted reconstruction must not be reported as a success."""
    import codec360.lossless.codec as codec_module

    frame = _equirect("gradient", (64, 32))
    original_decode = codec_module.decode_frames
    try:
        codec_module.decode_frames = lambda bs: original_decode(bs) + 1
        with pytest.raises(AssertionError, match="LOSSLESS PATH VIOLATION"):
            codec_module.roundtrip(frame, mode=TemporalMode.INTRA)
    finally:
        codec_module.decode_frames = original_decode


def test_bitstream_is_self_describing():
    frame = _equirect("gradient", (64, 32))
    stream = encode_frames(frame, mode=TemporalMode.INTRA)
    assert stream[:6] == b"C360M1"
    with pytest.raises(ValueError, match="not a codec-360 master bitstream"):
        decode_frames(b"XXXXXX" + stream[6:])


def test_compression_ratio_is_reported_and_positive():
    frame = _equirect("gradient", (256, 128))
    result = roundtrip(frame, mode=TemporalMode.INTRA)
    assert result.compression_ratio > 1.0
    assert result.raw_bytes == frame.size
    assert 0 < result.bits_per_sample < 8.0
