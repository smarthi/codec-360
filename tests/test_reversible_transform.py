"""Unit tests for the reversible integer transform and the entropy stage.

The transform is tested independently of the codec because an invertibility bug
here is the single most likely way for the master path to stop being lossless, and
it would show up in the codec test as a confusing container failure.
"""

from __future__ import annotations

import numpy as np
import pytest

from codec360.lossless import entropy
from codec360.lossless.reversible_transform import (
    coefficient_levels,
    inverse_transform_blocks,
    inverse_wht_int,
    pad_to_blocks,
    transform_blocks,
    unpad_from_blocks,
    wht_int,
)


@pytest.mark.parametrize("n", (1, 2, 4, 8, 16, 32, 64, 128))
def test_1d_transform_is_exactly_invertible(n):
    rng = np.random.default_rng(n)
    x = rng.integers(-10_000, 10_000, size=(23, n), dtype=np.int64)
    assert np.array_equal(inverse_wht_int(wht_int(x)), x)


@pytest.mark.parametrize("axis", (-1, -2, 0, 1))
def test_transform_is_invertible_along_any_axis(axis):
    rng = np.random.default_rng(3)
    x = rng.integers(-500, 500, size=(8, 8, 8), dtype=np.int64)
    assert np.array_equal(inverse_wht_int(wht_int(x, axis=axis), axis=axis), x)


def test_transform_produces_integers_only():
    rng = np.random.default_rng(4)
    x = rng.integers(0, 256, size=(4, 16), dtype=np.int64)
    coeffs = wht_int(x)
    assert np.issubdtype(coeffs.dtype, np.integer)


def test_negative_values_use_floor_semantics():
    """Lifting rounds with floor; a truncating divide would break invertibility."""
    x = np.array([[-7, -2, 5, -9, 3, -1, 0, 8]], dtype=np.int64)
    assert np.array_equal(inverse_wht_int(wht_int(x)), x)


def test_extreme_magnitudes_survive():
    limit = np.iinfo(np.int32).max
    x = np.array([[-limit, limit] * 4], dtype=np.int64)
    assert np.array_equal(inverse_wht_int(wht_int(x)), x)


def test_constant_block_compacts_into_one_coefficient():
    """Energy compaction is the point of the transform; check it actually happens."""
    x = np.full((1, 64), 100, dtype=np.int64)
    coeffs = wht_int(x)
    assert coeffs[0, 0] == 100
    assert np.count_nonzero(coeffs[0, 1:]) == 0


@pytest.mark.parametrize("block", (2, 4, 8, 16, 32))
def test_2d_block_transform_is_exactly_invertible(block):
    rng = np.random.default_rng(block)
    img = rng.integers(0, 256, size=(2 * block, 3 * block), dtype=np.int64)
    assert np.array_equal(inverse_transform_blocks(transform_blocks(img, block), block), img)


def test_2d_transform_rejects_misaligned_input():
    img = np.zeros((10, 10), dtype=np.int64)
    with pytest.raises(ValueError, match="whole number"):
        transform_blocks(img, 8)


@pytest.mark.parametrize("block", (4, 8))
@pytest.mark.parametrize("shape", [(17, 23), (1, 1), (8, 9)])
def test_padding_round_trips(block, shape):
    rng = np.random.default_rng(5)
    img = rng.integers(0, 256, size=shape, dtype=np.uint8)
    padded, original = pad_to_blocks(img, block)
    assert padded.shape[0] % block == 0 and padded.shape[1] % block == 0
    assert np.array_equal(unpad_from_blocks(padded, original), img)


def test_non_power_of_two_length_is_rejected():
    with pytest.raises(ValueError, match="power of two"):
        wht_int(np.zeros((1, 6), dtype=np.int64))


@pytest.mark.parametrize("block", (2, 4, 8, 16))
def test_coefficient_levels_cover_expected_range(block):
    levels = coefficient_levels(block)
    assert levels.shape == (block, block)
    assert levels[0, 0] == 0
    assert levels.max() == int(np.log2(block))


# --------------------------------------------------------------------------
# Entropy stage
# --------------------------------------------------------------------------

@pytest.mark.parametrize("n_contexts", (1, 4))
def test_entropy_round_trip_is_exact(n_contexts):
    rng = np.random.default_rng(11)
    values = rng.integers(-5000, 5000, size=4096, dtype=np.int64)
    contexts = rng.integers(0, n_contexts, size=4096, dtype=np.int64)
    payload = entropy.encode_values(values, contexts, n_contexts)
    assert np.array_equal(entropy.decode_values(payload, contexts, n_contexts), values)


def test_entropy_handles_all_zero_and_single_value():
    for values in (np.zeros(1000, dtype=np.int64), np.full(1000, -42, dtype=np.int64)):
        contexts = np.zeros(1000, dtype=np.int64)
        payload = entropy.encode_values(values, contexts, 1)
        assert np.array_equal(entropy.decode_values(payload, contexts, 1), values)


def test_entropy_handles_wide_magnitudes():
    """Bucket widths above the 16-bit chunk limit must still round-trip."""
    values = np.array([0, 1, -1, 2**20, -(2**20), 2**40, -(2**40)], dtype=np.int64)
    contexts = np.zeros(values.size, dtype=np.int64)
    payload = entropy.encode_values(values, contexts, 1)
    assert np.array_equal(entropy.decode_values(payload, contexts, 1), values)


def test_entropy_handles_empty_contexts():
    """A context with no symbols must not be given an unnormalisable model."""
    values = np.arange(-50, 50, dtype=np.int64)
    contexts = np.zeros(values.size, dtype=np.int64)  # context 3 stays empty
    payload = entropy.encode_values(values, contexts, 4)
    assert np.array_equal(entropy.decode_values(payload, contexts, 4), values)


def test_direct_entropy_round_trip_is_exact():
    rng = np.random.default_rng(12)
    values = rng.integers(-255, 256, size=3000, dtype=np.int64)
    contexts = rng.integers(0, 2, size=3000, dtype=np.int64)
    payload = entropy.encode_direct(values, contexts, 2, alphabet=511, offset=255)
    assert np.array_equal(entropy.decode_direct(payload, contexts, 2), values)


def test_direct_entropy_rejects_out_of_range_values():
    values = np.array([1000], dtype=np.int64)
    with pytest.raises(ValueError, match="outside the declared"):
        entropy.encode_direct(values, np.zeros(1, dtype=np.int64), 1, alphabet=511, offset=255)


def test_entropy_geometry_mismatch_is_detected():
    values = np.arange(100, dtype=np.int64)
    contexts = np.zeros(100, dtype=np.int64)
    payload = entropy.encode_values(values, contexts, 1)
    with pytest.raises(ValueError):
        entropy.decode_values(payload, np.zeros(99, dtype=np.int64), 1)


def test_coder_is_close_to_its_entropy_bound():
    rng = np.random.default_rng(13)
    values = rng.normal(0, 30, size=50_000).astype(np.int64)
    contexts = np.zeros(values.size, dtype=np.int64)
    actual_bits = 8 * len(entropy.encode_values(values, contexts, 1))
    bound = entropy.estimate_entropy_bits(values, contexts, 1)
    assert 1.0 <= actual_bits / bound < 1.10
