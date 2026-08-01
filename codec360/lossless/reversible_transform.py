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

from .block_geometry import Band, BlockPlan

__all__ = [
    "wht_int",
    "inverse_wht_int",
    "transform_blocks",
    "inverse_transform_blocks",
    "transform_blocks_2d",
    "inverse_transform_blocks_2d",
    "pad_to_blocks",
    "pad_to_plan",
    "unpad_from_blocks",
    "coefficient_levels",
    "coefficient_levels_2d",
    "transform_plan",
    "inverse_transform_plan",
    "plan_level_map",
    "plan_n_levels",
    "band_view",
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


def pad_to_plan(image: np.ndarray, plan: BlockPlan) -> tuple[np.ndarray, tuple[int, int]]:
    """Edge-replicate ``image`` up to the padded dimensions a plan requires.

    Same replicate-don't-zero reasoning as :func:`pad_to_blocks`; the plan just
    knows about per-band widths so the target size can differ from a square
    multiple.
    """
    h, w = image.shape
    ph = plan.height - h
    pw = plan.width - w
    if ph < 0 or pw < 0:
        raise ValueError(f"image {image.shape} exceeds plan {(plan.height, plan.width)}")
    if ph or pw:
        image = np.pad(image, ((0, ph), (0, pw)), mode="edge")
    return image, (h, w)


def _to_blocks(image: np.ndarray, bh: int, bw: int) -> np.ndarray:
    h, w = image.shape
    return (
        image.reshape(h // bh, bh, w // bw, bw)
        .transpose(0, 2, 1, 3)
        .reshape(-1, bh, bw)
    )


def _from_blocks(blocks: np.ndarray, height: int, width: int, bh: int, bw: int) -> np.ndarray:
    return (
        blocks.reshape(height // bh, width // bw, bh, bw)
        .transpose(0, 2, 1, 3)
        .reshape(height, width)
    )


def band_view(array: np.ndarray, band: Band) -> np.ndarray:
    """The rows of ``array`` (2D, or 3D with a leading frame axis) owned by ``band``."""
    return array[..., band.row_start : band.row_stop, :]


def transform_blocks_2d(image: np.ndarray, bh: int, bw: int) -> np.ndarray:
    """Separable 2D reversible integer WHT on non-overlapping ``bh x bw`` blocks.

    Returns an int64 array the same shape as ``image`` (which must already be a
    whole number of blocks). ``bh`` and ``bw`` are independent powers of two, so
    a band near the pole can use a long, short block without changing anything
    else about the pipeline. ``bh == 1`` is legal and means "no vertical
    transform": a length-1 butterfly is the identity, which falls out of the
    existing loop without a special case.
    """
    _check_pow2(bh)
    _check_pow2(bw)
    h, w = image.shape
    if h % bh or w % bw:
        raise ValueError(f"image {image.shape} is not a whole number of {bh}x{bw} blocks")
    blocks = _to_blocks(np.asarray(image, dtype=_WORK_DTYPE), bh, bw)
    blocks = wht_int(blocks, axis=-1)   # rows
    blocks = wht_int(blocks, axis=-2)   # then columns
    return _from_blocks(blocks, h, w, bh, bw)


def inverse_transform_blocks_2d(coeffs: np.ndarray, bh: int, bw: int) -> np.ndarray:
    """Exact inverse of :func:`transform_blocks_2d`.

    Inverts the column pass first, mirroring the forward order. The two passes do
    not commute once rounding is involved, so getting this order wrong is a
    silent bit-exactness bug -- hence the dedicated round-trip test.
    """
    _check_pow2(bh)
    _check_pow2(bw)
    h, w = coeffs.shape
    blocks = _to_blocks(np.asarray(coeffs, dtype=_WORK_DTYPE), bh, bw)
    blocks = inverse_wht_int(blocks, axis=-2)
    blocks = inverse_wht_int(blocks, axis=-1)
    return _from_blocks(blocks, h, w, bh, bw)


def transform_blocks(image: np.ndarray, block: int = 8) -> np.ndarray:
    """Square-block form of :func:`transform_blocks_2d`, kept as the common case."""
    return transform_blocks_2d(image, block, block)


def inverse_transform_blocks(coeffs: np.ndarray, block: int = 8) -> np.ndarray:
    """Exact inverse of :func:`transform_blocks`."""
    return inverse_transform_blocks_2d(coeffs, block, block)


def transform_plan(image: np.ndarray, plan: BlockPlan) -> np.ndarray:
    """Apply the reversible transform band by band, per the plan's block shapes.

    The output keeps the image's own layout -- coefficients stay where their
    block is -- so everything downstream (contexts, skip flags, the significance
    mask) can address them by position without knowing about bands.
    """
    src = np.asarray(image, dtype=_WORK_DTYPE)
    if src.shape != (plan.height, plan.width):
        raise ValueError(f"image {src.shape} does not match plan {(plan.height, plan.width)}")
    out = np.empty_like(src)
    for band in plan.bands:
        out[band.row_start : band.row_stop] = transform_blocks_2d(
            src[band.row_start : band.row_stop], band.bh, band.bw
        )
    return out


def inverse_transform_plan(coeffs: np.ndarray, plan: BlockPlan) -> np.ndarray:
    """Exact inverse of :func:`transform_plan`.

    Bands are independent -- no block spans a band boundary, by construction --
    so they invert in any order and each one inverts exactly.
    """
    src = np.asarray(coeffs, dtype=_WORK_DTYPE)
    if src.shape != (plan.height, plan.width):
        raise ValueError(f"coeffs {src.shape} does not match plan {(plan.height, plan.width)}")
    out = np.empty_like(src)
    for band in plan.bands:
        out[band.row_start : band.row_stop] = inverse_transform_blocks_2d(
            src[band.row_start : band.row_stop], band.bh, band.bw
        )
    return out


def _levels_1d(n: int) -> np.ndarray:
    """Dyadic subband index of each position along one transform axis."""
    idx = np.arange(n)
    # Position i belongs to level 0 if i == 0, else floor(log2(i)) + 1 -- the
    # dyadic band the butterfly network places it in.
    return np.where(idx == 0, 0, np.floor(np.log2(np.maximum(idx, 1))).astype(int) + 1)


def coefficient_levels_2d(bh: int, bw: int) -> np.ndarray:
    """Subband level of every coefficient position in a ``bh x bw`` block.

    Level 0 is the coarsest (DC-like) coefficient and ``log2(max(bh, bw))`` the
    finest detail band. Used purely as the entropy coder's context: coefficients
    in the same level have similar magnitude statistics, so one probability table
    per level captures most of the available context gain for a few hundred bytes
    of header.

    For a non-square block the cap is set by the *longer* axis, so a 1x64 band
    gets 7 levels where an 8x8 band gets 4. The codec allocates the union across
    all bands, and bands that never reach the finer levels simply leave those
    tables empty -- they cost a few zero bytes after zlib and nothing in the
    coded stream.
    """
    _check_pow2(bh)
    _check_pow2(bw)
    cap = int(np.log2(max(bh, bw)))
    lvl = np.maximum(_levels_1d(bh)[:, None], _levels_1d(bw)[None, :])
    return np.minimum(lvl, cap)


def coefficient_levels(block: int) -> np.ndarray:
    """Square-block form of :func:`coefficient_levels_2d`."""
    return coefficient_levels_2d(block, block)


def plan_level_map(plan: BlockPlan) -> np.ndarray:
    """Per-coefficient subband level for a whole padded frame, shape (H, W).

    A pure function of the plan, which is itself a pure function of header
    fields -- so like the fixed-block context map this is rebuilt by the decoder
    rather than transmitted.
    """
    out = np.empty((plan.height, plan.width), dtype=np.int64)
    for band in plan.bands:
        tile = coefficient_levels_2d(band.bh, band.bw)
        out[band.row_start : band.row_stop] = np.tile(
            tile, (band.blocks_down, band.blocks_across(plan.width))
        )
    return out


def plan_n_levels(plan: BlockPlan) -> int:
    """Number of distinct subband levels across every band of a plan."""
    return max(int(np.log2(max(b.bh, b.bw))) for b in plan.bands) + 1
