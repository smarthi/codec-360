"""Geometric rate allocation: bit-widths from solid angle, not from pixel values.

The idea in one line
--------------------
An equirect frame's pixels do not represent equal amounts of sphere. A polar
pixel covers up to 163x less solid angle than an equatorial one at 512x256, so a
bit spent fixing a polar pixel buys 163x less *viewed* quality than the same bit
spent at the equator. A flat bit-width ignores that. This module spends the same
total number of bits, distributed by geometry.

Why this belongs in the proxy path and nowhere else
---------------------------------------------------
It is a rate-distortion decision -- it deliberately makes some blocks worse to
make others better. The master path has no rate knob to turn (ALGORITHM.md §4),
and adding one would be a data-loss bug, so this stage exists only here.

The derivation
--------------
WS-MSE weights each sample's squared error by its solid angle ``omega``:

    WS-MSE = sum_p omega_p e_p^2 / sum_p omega_p

Under the standard high-rate model a uniform quantizer with ``b`` bits over a
fixed span has ``E[e^2] = delta^2/12 ∝ 4^{-b}``. For block ``i`` with total solid
angle ``W_i`` the weighted error is therefore ``∝ W_i * 4^{-b_i}``, and
minimising ``sum_i W_i 4^{-b_i}`` subject to a fixed ``sum_i b_i`` gives, by a
one-line Lagrange argument,

    b_i = b_mean + (1/2) * log2( W_i / geomean(W) )

That is the whole allocator. The ``1/2 log2`` is not a tuning knob -- it is the
exponent that makes the marginal distortion reduction per bit equal across
blocks, which is the condition for an optimum.

Note the deliberate omission: the real high-rate rule also contains a
``+(1/2) log2(sigma_i^2 / geomean(sigma^2))`` term for each block's content
variance. It is left out on purpose. This allocator must be **purely geometric**
so that it costs zero side information -- the decoder derives ``W_i`` from the
projection type and frame size it already has -- and so that it composes cleanly
with the content-adaptive machinery that already exists (the ``per_block_norm``
range mode, whose incoherence argument is about content). Geometry sets the
baseline; content can adjust on top of it later.

Reading the results honestly
----------------------------
This allocator optimises exactly the quantity WS-PSNR measures. Reporting that it
improves WS-PSNR is therefore not evidence that it is a good idea -- it is a
consistency check, and if it *failed* that check the implementation would be
wrong. The interesting numbers are how much plain PSNR it gives up in exchange,
and whether the WS-PSNR gain is large enough to care about. Both are reported in
JACOBIAN_EXPERIMENTS.md.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .. import projections
from ..projections import Projection

__all__ = [
    "BitAllocation",
    "block_solid_angles",
    "allocate_bits",
    "jacobian_allocation",
    "flat_allocation",
]


@dataclass
class BitAllocation:
    """Per-block bit-widths plus the evidence that the budget was actually matched."""

    bits: np.ndarray = field(repr=False)
    mean_bits: float
    target_total_bits: int
    #: Solid angle weight each block was allocated from, for plotting.
    weights: np.ndarray = field(repr=False, default=None)

    @property
    def total_bits(self) -> int:
        return int(self.bits.sum())

    @property
    def n_blocks(self) -> int:
        return int(self.bits.size)

    @property
    def is_matched(self) -> bool:
        """The budget constraint, as a checkable property rather than a promise."""
        return self.total_bits == self.target_total_bits

    @property
    def spread(self) -> tuple[int, int]:
        return int(self.bits.min()), int(self.bits.max())

    def __str__(self) -> str:
        lo, hi = self.spread
        return (
            f"{self.n_blocks} blocks, {self.mean_bits:.3f} bits/dim mean, "
            f"range [{lo}, {hi}], total {self.total_bits} "
            f"(target {self.target_total_bits}, matched={self.is_matched})"
        )


def block_solid_angles(
    projection: Projection,
    height: int,
    width: int,
    tile: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Mean solid angle of each block, in the block order ``image_to_vectors`` uses.

    Derived entirely from the projection type and frame dimensions -- the same
    quantities the block plan in the master path is derived from, and the same
    per-pixel solid angles already used for WS-PSNR weighting. No pixel values
    are read, which is what keeps the allocation free of side information.
    """
    th, tw = tile
    if projection is Projection.EQUIRECT:
        omega = projections.equirect_pixel_solid_angle(width, height)
    elif projection is Projection.CUBEMAP:
        face = height // 2
        if height * 3 != width * 2 or face * 2 != height:
            raise ValueError(f"{height}x{width} is not a 3x2 cubemap grid")
        omega = projections.faces_to_grid(projections.cubemap_pixel_solid_angle(face))
    else:
        # No geometry to exploit: every block weighs the same, so the allocator
        # degenerates to a flat allocation, which is the honest outcome.
        omega = np.ones((height, width), dtype=np.float64)

    ph, pw = (-height) % th, (-width) % tw
    if ph or pw:
        omega = np.pad(omega, ((0, ph), (0, pw)), mode="edge")
    hp, wp = omega.shape
    return (
        omega.reshape(hp // th, th, wp // tw, tw)
        .transpose(0, 2, 1, 3)
        .reshape(-1, th * tw)
        .mean(axis=1)
    )


def _match_budget(bits: np.ndarray, ideal: np.ndarray, target: int, lo: int, hi: int) -> np.ndarray:
    """Nudge integer bit-widths until they sum to exactly ``target``.

    Each step moves the block that is currently furthest from its unrounded ideal
    in the needed direction, so the result stays as close to the continuous
    optimum as an integer allocation can be. Clamped blocks are simply not
    eligible, which is why this loops rather than doing a single pass.
    """
    bits = bits.copy()
    while True:
        diff = target - int(bits.sum())
        if diff == 0:
            return bits
        step = 1 if diff > 0 else -1
        eligible = np.flatnonzero(bits < hi) if step > 0 else np.flatnonzero(bits > lo)
        if eligible.size == 0:
            raise ValueError(
                f"cannot reach a total of {target} bits within the [{lo}, {hi}] "
                f"per-block limits; nearest is {int(bits.sum())}"
            )
        # Largest shortfall first when adding, largest excess first when removing.
        slack = (ideal - bits)[eligible] * step
        order = eligible[np.argsort(-slack)]
        take = order[: min(abs(diff), order.size)]
        bits[take] += step


def allocate_bits(
    weights: np.ndarray,
    mean_bits: int,
    *,
    min_bits: int = 1,
    max_bits: int = 12,
) -> BitAllocation:
    """Distribute ``mean_bits`` per dimension across blocks by their weight.

    The returned allocation sums to *exactly* ``mean_bits * n_blocks``, so a
    comparison against a flat allocation at the same ``mean_bits`` is matched on
    total payload bits to the bit -- not approximately, and not on average.
    """
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    if w.size == 0:
        raise ValueError("need at least one block")
    if w.min() <= 0:
        raise ValueError("solid angle weights must be positive")
    if not min_bits <= mean_bits <= max_bits:
        raise ValueError(f"mean_bits {mean_bits} outside [{min_bits}, {max_bits}]")

    log_w = np.log2(w)
    ideal = mean_bits + 0.5 * (log_w - log_w.mean())
    bits = np.clip(np.rint(ideal), min_bits, max_bits).astype(np.int64)

    target = int(mean_bits) * w.size
    bits = _match_budget(bits, ideal, target, min_bits, max_bits)

    return BitAllocation(
        bits=bits, mean_bits=float(mean_bits), target_total_bits=target, weights=w
    )


def jacobian_allocation(
    projection: Projection,
    height: int,
    width: int,
    mean_bits: int,
    *,
    tile: tuple[int, int] = (8, 8),
    min_bits: int = 1,
    max_bits: int = 12,
) -> BitAllocation:
    """:func:`allocate_bits` driven by the projection's own per-pixel solid angles."""
    weights = block_solid_angles(projection, height, width, tile)
    return allocate_bits(weights, mean_bits, min_bits=min_bits, max_bits=max_bits)


def flat_allocation(n_blocks: int, mean_bits: int) -> BitAllocation:
    """The baseline: every block gets the same bit-width. Same total, by construction."""
    bits = np.full(n_blocks, int(mean_bits), dtype=np.int64)
    return BitAllocation(
        bits=bits,
        mean_bits=float(mean_bits),
        target_total_bits=int(mean_bits) * n_blocks,
        weights=np.ones(n_blocks),
    )
