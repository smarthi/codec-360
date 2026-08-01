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
    BlockMode,
    CodingMode,
    Projection,
    TemporalMode,
    decode_frames,
    encode_frames,
    plan_blocks,
    roundtrip,
)
from codec360.lossless.block_geometry import Band, BlockPlan, candidate_shapes
from codec360.lossless.reversible_transform import (
    inverse_transform_blocks_2d,
    inverse_transform_plan,
    pad_to_plan,
    transform_blocks_2d,
    transform_plan,
    unpad_from_blocks,
)

FRAME_TYPES = ("gradient", "checker", "perlin")
RESOLUTIONS = ((64, 32), (256, 128))
BLOCK_MODES = tuple(BlockMode)
#: Every shape :func:`candidate_shapes` can emit at the default base of 8.
SHAPES = candidate_shapes(8)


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


# ---------------------------------------------------------------------------
# Anisotropic block geometry.
#
# Every assertion below is the same np.array_equal contract as the rest of this
# file. Non-square blocks change *which* samples the transform mixes, and nothing
# else -- if any of these fail, the block plan has broken invertibility and the
# feature must not ship, regardless of what it does to the compression ratio.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bh,bw", SHAPES)
def test_every_candidate_block_shape_inverts_exactly(bh, bw):
    """The transform itself, on each shape the planner is allowed to choose."""
    rng = np.random.default_rng(11)
    image = rng.integers(-4000, 4000, size=(bh * 3, bw * 5), dtype=np.int64)
    coeffs = transform_blocks_2d(image, bh, bw)
    assert np.array_equal(inverse_transform_blocks_2d(coeffs, bh, bw), image)


@pytest.mark.parametrize("bh,bw", SHAPES)
def test_uniform_plan_of_every_shape_inverts_exactly(bh, bw):
    """A whole-frame plan built from one shape, including the padding path.

    ``plan_blocks`` never emits a uniform non-square plan, so this constructs one
    directly -- otherwise the extreme shapes are only reachable at resolutions too
    large to test cheaply.
    """
    rng = np.random.default_rng(12)
    plan = BlockPlan(
        bands=(Band(0, bh * 4, bh, bw),),
        height=bh * 4,
        width=bw * 3,
        projection=Projection.EQUIRECT,
        base=8,
    )
    frame = rng.integers(0, 256, size=(bh * 4 - 1, bw * 3 - 1), dtype=np.int64)
    padded, original = pad_to_plan(frame, plan)
    coeffs = transform_plan(padded, plan)
    back = unpad_from_blocks(inverse_transform_plan(coeffs, plan), original)
    assert np.array_equal(back, frame)


@pytest.mark.parametrize("name", FRAME_TYPES)
@pytest.mark.parametrize("size", RESOLUTIONS)
def test_anisotropic_equirect_frame_is_bit_exact(name, size):
    frame = _equirect(name, size)
    result = roundtrip(
        frame,
        mode=TemporalMode.INTRA,
        projection=Projection.EQUIRECT,
        block_mode=BlockMode.ANISOTROPIC,
    )
    assert result.bit_exact
    assert np.array_equal(decode_frames(result.bitstream)[0], frame)


def test_anisotropic_plan_covering_all_four_shapes_is_bit_exact():
    """1x64 bands only appear at 512 rows and up, so exercise them for real."""
    frame = _equirect("gradient", (1024, 512))
    plan = plan_blocks(Projection.EQUIRECT, 512, 1024)
    assert {(b.bh, b.bw) for b in plan.bands} == set(SHAPES), plan.describe()

    result = roundtrip(
        frame,
        mode=TemporalMode.INTRA,
        projection=Projection.EQUIRECT,
        block_mode=BlockMode.ANISOTROPIC,
    )
    assert result.bit_exact
    assert np.array_equal(decode_frames(result.bitstream)[0], frame)


@pytest.mark.parametrize("coding", tuple(CodingMode))
@pytest.mark.parametrize("block_mode", BLOCK_MODES)
def test_anisotropic_survives_every_coding_mode(coding, block_mode):
    frame = _equirect("perlin", (128, 64))
    result = roundtrip(
        frame,
        mode=TemporalMode.INTRA,
        coding=coding,
        projection=Projection.EQUIRECT,
        block_mode=block_mode,
    )
    assert result.bit_exact
    assert result.coding is coding


@pytest.mark.parametrize("mode", tuple(TemporalMode))
def test_anisotropic_sequence_is_bit_exact(mode):
    frames = sequence.generate_equirect_sequence(
        sequence.SequenceSpec(n_frames=12, equirect_size=(128, 64))
    )
    result = roundtrip(
        frames,
        mode=mode,
        projection=Projection.EQUIRECT,
        block_mode=BlockMode.ANISOTROPIC,
    )
    assert result.bit_exact
    assert np.array_equal(decode_frames(result.bitstream), frames)


@pytest.mark.parametrize("shape", [(37, 53), (65, 1), (1, 129), (3, 3), (9, 200)])
def test_anisotropic_non_block_aligned_shapes_are_bit_exact(shape):
    """Bands pad to a multiple of the widest block, which is 64, not 8."""
    rng = np.random.default_rng(3)
    frame = rng.integers(0, 256, size=shape, dtype=np.uint8)
    result = roundtrip(
        frame,
        mode=TemporalMode.INTRA,
        projection=Projection.EQUIRECT,
        block_mode=BlockMode.ANISOTROPIC,
    )
    assert result.bit_exact
    assert np.array_equal(decode_frames(result.bitstream)[0], frame)


def test_anisotropic_uint16_is_bit_exact():
    frame = _equirect("perlin", (128, 64), bit_depth=16)
    result = roundtrip(
        frame,
        mode=TemporalMode.INTRA,
        projection=Projection.EQUIRECT,
        block_mode=BlockMode.ANISOTROPIC,
    )
    assert result.bit_exact
    assert decode_frames(result.bitstream).dtype == np.uint16


def test_anisotropic_random_noise_is_bit_exact():
    rng = np.random.default_rng(99)
    frames = rng.integers(0, 256, size=(4, 64, 64), dtype=np.uint8)
    result = roundtrip(
        frames,
        mode=TemporalMode.DIFFERENCE,
        projection=Projection.EQUIRECT,
        block_mode=BlockMode.ANISOTROPIC,
    )
    assert result.bit_exact


def test_anisotropic_never_expands_its_input():
    """The STORED ceiling must still bind with a non-uniform block plan."""
    rng = np.random.default_rng(8)
    frames = rng.integers(0, 256, size=(2, 64, 64), dtype=np.uint8)
    stream = encode_frames(
        frames,
        mode=TemporalMode.DIFFERENCE,
        projection=Projection.EQUIRECT,
        block_mode=BlockMode.ANISOTROPIC,
    )
    assert len(stream) - frames.nbytes <= 64


def test_block_geometry_costs_no_side_information():
    """The plan is derived from the header, so it must add exactly zero bytes.

    Anything else would mean the band layout leaked into the stream, and the
    ratio comparison against fixed blocks would stop being like for like.
    """
    frame = _equirect("gradient", (256, 128))
    kwargs = dict(mode=TemporalMode.INTRA, coding=CodingMode.STORED, projection=Projection.EQUIRECT)
    fixed = encode_frames(frame, block_mode=BlockMode.FIXED, **kwargs)
    aniso = encode_frames(frame, block_mode=BlockMode.ANISOTROPIC, **kwargs)
    assert len(fixed) == len(aniso)


def test_decoder_rebuilds_the_plan_from_the_header_alone():
    """Same geometry in, same plan out -- on both sides, with nothing transmitted."""
    for height, width in ((256, 512), (128, 128), (37, 53)):
        encoder_plan = plan_blocks(Projection.EQUIRECT, height, width)
        decoder_plan = plan_blocks(Projection.EQUIRECT, height, width)
        assert encoder_plan == decoder_plan
        assert encoder_plan.height >= height and encoder_plan.width >= width


def test_cubemap_and_generic_plans_stay_square():
    """Anisotropy is requested but declined -- see block_geometry's module docstring."""
    for projection in (Projection.CUBEMAP, Projection.GENERIC):
        plan = plan_blocks(projection, 256, 384, anisotropic=True)
        assert plan.is_uniform
        assert {(b.bh, b.bw) for b in plan.bands} == {(8, 8)}


def test_anisotropic_plan_preserves_block_area_and_count():
    """Shape changes, area does not -- which is what makes the rate comparison fair."""
    plan = plan_blocks(Projection.EQUIRECT, 512, 1024)
    for band in plan.bands:
        assert band.bh * band.bw == 64
        assert band.n_rows % band.bh == 0
        assert plan.width % band.bw == 0
    fixed = plan_blocks(Projection.EQUIRECT, 512, 1024, anisotropic=False)
    assert plan.n_blocks == fixed.n_blocks


def test_bands_tile_the_frame_exactly_with_no_gaps():
    plan = plan_blocks(Projection.EQUIRECT, 512, 1024)
    assert plan.bands[0].row_start == 0
    assert plan.bands[-1].row_stop == plan.height
    for previous, band in zip(plan.bands, plan.bands[1:]):
        assert previous.row_stop == band.row_start


def test_block_aspect_follows_the_latitude_it_was_derived_from():
    """Wider blocks toward the poles, square at the equator, symmetric about it."""
    plan = plan_blocks(Projection.EQUIRECT, 512, 1024)
    aspects = [b.aspect for b in plan.bands]
    assert aspects == sorted(aspects[: len(aspects) // 2], reverse=True) + sorted(
        aspects[len(aspects) // 2 :]
    )
    middle = next(b for b in plan.bands if b.row_start <= 256 < b.row_stop)
    assert middle.aspect == 1.0
    assert plan.bands[0].aspect == plan.bands[-1].aspect > 1.0


# --------------------------------------------------------------------------
# The block-geometry race
# --------------------------------------------------------------------------

def test_anisotropic_blocks_can_lose_on_near_nyquist_content():
    """Pins the reason the geometry needs a race at all.

    Anisotropic bands are not universally a win. A 2x32 block laid across
    near-Nyquist content spans many sign changes where a square 8x8 spans few, so
    forcing the anisotropic plan there *inflates* the stream. This is the exact
    shape of the argument that already justifies racing the coding modes.

    Asserting the loss rather than hiding it: if a future change makes
    anisotropic universally better this test should fail and be deleted, not
    quietly relaxed.
    """
    frame = _equirect("checker", (512, 256))
    forced = {
        bm: len(
            encode_frames(
                frame,
                mode=TemporalMode.INTRA,
                coding=CodingMode.TRANSFORM,
                projection=Projection.EQUIRECT,
                block_mode=bm,
            )
        )
        for bm in BlockMode
    }
    assert forced[BlockMode.ANISOTROPIC] > forced[BlockMode.FIXED], forced


@pytest.mark.parametrize("name", FRAME_TYPES)
def test_block_mode_race_never_loses_to_either_forced_mode(name):
    """``block_mode=None`` must be no worse than whichever mode would have won."""
    frame = _equirect(name, (512, 256))
    raced = len(
        encode_frames(frame, mode=TemporalMode.INTRA, projection=Projection.EQUIRECT)
    )
    for bm in BlockMode:
        forced = len(
            encode_frames(
                frame, mode=TemporalMode.INTRA, projection=Projection.EQUIRECT, block_mode=bm
            )
        )
        assert raced <= forced, f"{name}: raced {raced} > forced {bm.name} {forced}"


def test_race_reports_the_geometry_that_actually_won():
    """``LosslessResult.block_mode`` must reflect the header, not the request."""
    result = roundtrip(
        _equirect("checker", (512, 256)),
        mode=TemporalMode.INTRA,
        projection=Projection.EQUIRECT,
    )
    assert result.bit_exact
    # The checkerboard picks BYPASS, which has no blocks; whichever geometry byte
    # is written, the decoder must agree and the plan must match it.
    assert result.block_mode is BlockMode(result.bitstream[10 + 2])
    assert result.plan.is_uniform == (result.block_mode is BlockMode.FIXED)


@pytest.mark.parametrize("projection", [Projection.GENERIC, Projection.CUBEMAP])
def test_race_is_free_for_non_equirect_projections(projection):
    """Both geometries collapse to the same uniform plan off equirect."""
    frame = _equirect("perlin", (128, 64))
    sizes = {
        bm: len(
            encode_frames(
                frame, mode=TemporalMode.INTRA, projection=projection, block_mode=bm
            )
        )
        for bm in BlockMode
    }
    assert sizes[BlockMode.FIXED] == sizes[BlockMode.ANISOTROPIC]
