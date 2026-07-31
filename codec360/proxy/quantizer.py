"""Uniform scalar quantization for the proxy path, and its side information.

Three range modes, because *what the quantizer range is allowed to depend on* is
the single variable that decides whether the Hadamard rotation helps or hurts.
This is not an implementation detail; it is the experiment.

``per_block`` (peak-adaptive)
    Each block transmits its own ``[min, max]`` as two float16 values (32 bits of
    side info per block). This is the strongest form of the naive baseline: it
    adapts to local dynamic range *and* to one-sidedness, so a residual block of
    mostly zeros with a positive bump gets a range of ``[0, peak]`` rather than
    ``[-peak, peak]``. A rotation destroys that one-sidedness, so this baseline is
    genuinely hard to beat.

``per_block_norm`` (norm-adaptive)
    Each block transmits only its L2 norm (16 bits) and the range is
    ``+/- clip_sigma * ||x||_2 / sqrt(n)``. Half the side info of ``per_block``,
    and it is the mode the randomised-Hadamard argument is actually about: after
    rotation the coefficients are provably close to i.i.d. Gaussian with standard
    deviation ``||x||_2 / sqrt(n)``, so a fixed multiple of sigma clips almost
    nothing. Without a rotation, the same rule catastrophically clips any spiky
    block. This is where the rotation earns its keep.

``global``
    One range for the whole frame, optionally clipped at
    ``mean +/- clip_sigma * std``. Negligible side info, but the step size is set
    by the most extreme block in the frame.

Error bound
-----------
With a mid-tread quantizer over ``[lo, hi]`` and ``L = 2**bits`` levels, step
``delta = (hi - lo) / (L - 1)``, any value *inside* the range reconstructs with
``|error| <= delta/2`` exactly -- that is what makes this a bounded-error path
rather than a merely lossy one, and it is asserted in the tests. Values outside
the range are clipped and are not covered by the bound, so the clipped fraction is
reported alongside every result and is never allowed to be silent.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["QuantSpec", "QuantParams", "RANGE_MODES", "fit_quantizer", "quantize", "dequantize"]

RANGE_MODES = ("per_block", "per_block_norm", "global")


@dataclass(frozen=True)
class QuantSpec:
    """Configuration of the uniform quantizer."""

    bits: int
    range_mode: str = "per_block"
    #: Range half-width in units of sigma, for ``per_block_norm`` and (optionally)
    #: ``global``. 3.0 leaves ~0.3% of Gaussian coefficients clipped.
    clip_sigma: float = 3.0

    def __post_init__(self) -> None:
        if not 1 <= self.bits <= 16:
            raise ValueError(f"bits must be in [1, 16], got {self.bits}")
        if self.range_mode not in RANGE_MODES:
            raise ValueError(f"unknown range_mode {self.range_mode!r}; have {RANGE_MODES}")
        if self.clip_sigma <= 0:
            raise ValueError("clip_sigma must be positive")

    @property
    def n_levels(self) -> int:
        return 1 << self.bits


@dataclass
class QuantParams:
    """Transmitted quantizer state.

    Ranges are held at float16 precision because that is what a bitstream would
    carry. Keeping full-precision ranges in the encoder while transmitting float16
    would make every reported error figure optimistic, so the encoder dequantizes
    from exactly the same values the decoder will see.
    """

    lo: np.ndarray            # float16, shape (n_ranges, 1)
    hi: np.ndarray
    spec: QuantSpec
    n_blocks: int

    @property
    def delta(self) -> np.ndarray:
        lo = self.lo.astype(np.float64)
        hi = self.hi.astype(np.float64)
        span = hi - lo
        # A constant block has zero span; any positive step reproduces it exactly.
        return np.where(span > 0, span / (self.spec.n_levels - 1), 1.0)

    def side_info_bits(self) -> float:
        """Bits needed to transmit the ranges, counted in every reported ratio."""
        if self.spec.range_mode == "per_block":
            return 32.0 * self.n_blocks       # two float16 per block
        if self.spec.range_mode == "per_block_norm":
            return 16.0 * self.n_blocks       # one float16 (the norm) per block
        return 32.0                            # one global pair


def fit_quantizer(blocks: np.ndarray, spec: QuantSpec) -> QuantParams:
    """Choose quantizer ranges for ``blocks`` of shape (n_blocks, n)."""
    b = np.asarray(blocks, dtype=np.float64)
    if b.ndim != 2:
        raise ValueError(f"expected (n_blocks, n), got {b.shape}")
    n_blocks, n = b.shape

    if spec.range_mode == "per_block":
        lo = b.min(axis=1, keepdims=True)
        hi = b.max(axis=1, keepdims=True)
    elif spec.range_mode == "per_block_norm":
        # Only the norm is transmitted; the range is derived from it by a rule
        # both sides know, so the decoder needs no min/max.
        sigma = np.linalg.norm(b, axis=1, keepdims=True) / np.sqrt(n)
        lo = -spec.clip_sigma * sigma
        hi = spec.clip_sigma * sigma
    else:
        mean, std = b.mean(), b.std()
        lo = np.array([[mean - spec.clip_sigma * std]])
        hi = np.array([[mean + spec.clip_sigma * std]])

    return QuantParams(
        lo=lo.astype(np.float16), hi=hi.astype(np.float16), spec=spec, n_blocks=n_blocks
    )


def quantize(blocks: np.ndarray, params: QuantParams) -> tuple[np.ndarray, float]:
    """Quantize to integer indices. Returns (indices, fraction of clipped samples)."""
    b = np.asarray(blocks, dtype=np.float64)
    lo = params.lo.astype(np.float64)
    levels = params.spec.n_levels

    idx = np.rint((b - lo) / params.delta)
    clipped = float(np.count_nonzero((idx < 0) | (idx > levels - 1)) / b.size)
    return np.clip(idx, 0, levels - 1).astype(np.int64), clipped


def dequantize(indices: np.ndarray, params: QuantParams) -> np.ndarray:
    """Reconstruct block values from integer indices."""
    return params.lo.astype(np.float64) + np.asarray(indices, dtype=np.float64) * params.delta
