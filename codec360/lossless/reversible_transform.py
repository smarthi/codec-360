"""Reversible integer-to-integer Walsh-Hadamard transform (lifting form).

Choice of transform
-------------------
Of the two candidates (lifting-based integer WHT vs. the JPEG2000 reversible 5/3
wavelet) this implements the **lifting-based Walsh-Hadamard**. Rationale: the
same butterfly network is reused by the proxy path's floating-point FWHT, so the
two paths share a structural story while keeping their code and their numerics
completely separate.

How it is made exactly invertible
---------------------------------
The ordinary 2-point Hadamard step ``(a, b) -> (a + b, a - b)`` is not an
integer-to-integer bijection at fixed word length: it grows the dynamic range by
one bit per stage and the naive normalised version ``((a+b)/2, a-b)`` loses the
low bit of ``a + b``.

The fix is the classic reversible S-transform, a two-step lifting factorisation::

    d = b - a                 (difference, exact)
    s = a + floor(d / 2)      ( == floor((a + b) / 2) )

which inverts exactly, in integer arithmetic, with no rounding ambiguity::

    a = s - floor(d / 2)
    b = d + a

Each lifting step updates one channel using only a *rounded* function of the
other, un-updated channel, so the rounding is reproducible by the decoder. That
is the entire trick, and it is what makes the master path bit-exact rather than
"lossless up to rounding".

Composing this step over the standard radix-2 butterfly network (stage strides
1, 2, 4, ... n/2) gives a multi-level, energy-compacting, exactly invertible
integer transform in O(n log n). The sum channel is normalised by 2 at every
stage while the difference channel is not, so the result is a scaled relative of
the orthonormal WHT rather than the WHT itself -- irrelevant for a lossless
codec, where only invertibility and energy compaction matter, but it is why this
module never claims to compute "the" WHT.

Floor division is used explicitly (``np.floor_divide``) rather than a right
shift, so behaviour on negative values is floor semantics by definition on every
platform and dtype rather than relying on the C implementation's arithmetic
shift.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "wht_int",
    "inverse_wht_int",
    "transform_blocks",
    "inverse_transform_blocks",
    "pad_to_blocks",
    "unpad_from_blocks",
    "coefficient_levels",
]

_WORK_DTYPE = np.int64


def _check_pow2(n: int) -> int:
    if n < 1 or (n & (n - 1)) != 0:
        raise ValueError(f"transform length must be a power of two, got {n}")
    return n


def wht_int(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Forward reversible integer WHT along ``axis`` (length must be a power of 2)."""
    # An explicit C-contiguous copy is load-bearing twice over: the reshape below
    # must produce a *view* for the in-place butterfly to land in `out`, and `out`
    # must not alias the caller's array or the transform would corrupt its input.
    out = np.array(np.moveaxis(np.asarray(x), axis, -1), dtype=_WORK_DTYPE, copy=True, order="C")
    n = _check_pow2(out.shape[-1])

    stride = 1
    while stride < n:
        # Pair element j with j + stride within each group of 2*stride.
        view = out.reshape(*out.shape[:-1], n // (2 * stride), 2, stride)
        a = view[..., 0, :]
        b = view[..., 1, :]
        d = b - a
        s = a + np.floor_divide(d, 2)
        view[..., 0, :] = s
        view[..., 1, :] = d
        stride *= 2

    return np.moveaxis(out, -1, axis)


def inverse_wht_int(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Exact inverse of :func:`wht_int`."""
    out = np.array(np.moveaxis(np.asarray(x), axis, -1), dtype=_WORK_DTYPE, copy=True, order="C")
    n = _check_pow2(out.shape[-1])

    stride = n // 2
    while stride >= 1:
        view = out.reshape(*out.shape[:-1], n // (2 * stride), 2, stride)
        s = view[..., 0, :]
        d = view[..., 1, :]
        a = s - np.floor_divide(d, 2)
        b = d + a
        view[..., 0, :] = a
        view[..., 1, :] = b
        stride //= 2

    return np.moveaxis(out, -1, axis)


def pad_to_blocks(image: np.ndarray, block: int) -> tuple[np.ndarray, tuple[int, int]]:
    """Edge-replicate ``image`` up to a whole number of ``block`` x ``block`` blocks.

    Replication rather than zero padding: a zero pad would inject a large
    artificial edge into the boundary blocks and cost real bits.
    """
    h, w = image.shape
    ph = (-h) % block
    pw = (-w) % block
    if ph or pw:
        image = np.pad(image, ((0, ph), (0, pw)), mode="edge")
    return image, (h, w)


def unpad_from_blocks(image: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    h, w = shape
    return image[:h, :w]


def _to_blocks(image: np.ndarray, block: int) -> np.ndarray:
    h, w = image.shape
    return (
        image.reshape(h // block, block, w // block, block)
        .transpose(0, 2, 1, 3)
        .reshape(-1, block, block)
    )


def _from_blocks(blocks: np.ndarray, height: int, width: int, block: int) -> np.ndarray:
    return (
        blocks.reshape(height // block, width // block, block, block)
        .transpose(0, 2, 1, 3)
        .reshape(height, width)
    )


def transform_blocks(image: np.ndarray, block: int = 8) -> np.ndarray:
    """Separable 2D reversible integer WHT on non-overlapping blocks.

    Returns an int64 array the same shape as ``image`` (which must already be a
    whole number of blocks -- see :func:`pad_to_blocks`).
    """
    _check_pow2(block)
    h, w = image.shape
    if h % block or w % block:
        raise ValueError(f"image {image.shape} is not a whole number of {block}x{block} blocks")
    blocks = _to_blocks(np.asarray(image, dtype=_WORK_DTYPE), block)
    blocks = wht_int(blocks, axis=-1)   # rows
    blocks = wht_int(blocks, axis=-2)   # then columns
    return _from_blocks(blocks, h, w, block)


def inverse_transform_blocks(coeffs: np.ndarray, block: int = 8) -> np.ndarray:
    """Exact inverse of :func:`transform_blocks`.

    Inverts the column pass first, mirroring the forward order. The two passes do
    not commute once rounding is involved, so getting this order wrong is a
    silent bit-exactness bug -- hence the dedicated round-trip test.
    """
    _check_pow2(block)
    h, w = coeffs.shape
    blocks = _to_blocks(np.asarray(coeffs, dtype=_WORK_DTYPE), block)
    blocks = inverse_wht_int(blocks, axis=-2)
    blocks = inverse_wht_int(blocks, axis=-1)
    return _from_blocks(blocks, h, w, block)


def coefficient_levels(block: int) -> np.ndarray:
    """Subband level of every coefficient position in a block, shape (block, block).

    Level 0 is the coarsest (DC-like) coefficient and ``log2(block)`` the finest
    detail band. Used purely as the entropy coder's context: coefficients in the
    same level have similar magnitude statistics, so one probability table per
    level captures most of the available context gain for a few hundred bytes of
    header.
    """
    _check_pow2(block)
    n_levels = int(np.log2(block))
    idx = np.arange(block)
    # A coefficient at index i belongs to level 0 if i == 0, else
    # floor(log2(i)) + 1 -- the dyadic band that the butterfly network places it in.
    lvl_1d = np.where(idx == 0, 0, np.floor(np.log2(np.maximum(idx, 1))).astype(int) + 1)
    lvl = np.maximum(lvl_1d[:, None], lvl_1d[None, :])
    return np.minimum(lvl, n_levels)
