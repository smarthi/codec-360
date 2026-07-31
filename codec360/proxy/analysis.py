"""Why the rotation helps, when it helps: the incoherence sweep.

The headline finding of the proxy path is negative -- on 360 *pixel* blocks the
randomised Hadamard rotation does not beat naive uniform quantization -- so the
report needs more than the measurement itself. It needs the mechanism, otherwise
the result reads as "the technique failed here" rather than "the technique's
precondition is not met here, and here is the precondition".

The mechanism is one number. For a uniform quantizer whose range is set from a
block's peak magnitude, the reconstruction error normalised by signal energy is

    NMSE = incoherence^2 / (3 * (2^bits - 1)^2),          incoherence = sqrt(n) * |x|_inf / |x|_2

so the quantizer's efficiency *is* the incoherence of its input. A randomised
Hadamard rotation replaces whatever incoherence the input had with the incoherence
of a random Gaussian vector, empirically ~2.6 for n = 64 (asymptotically
sqrt(2 ln n) = 2.88). It is therefore a variance-reduction device, not a
compaction device: it helps iff the input is spikier than random, it is neutral at
the fixed point, and it *hurts* on flat input.

:func:`sparsity_sweep` walks a family of vectors from maximally spiky (1-sparse,
incoherence sqrt(n)) to dense Gaussian, and measures the rotated/naive gap at each
point. The zero crossing of that curve should land on the Gaussian fixed point,
which is a falsifiable prediction rather than a story.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..metrics import incoherence
from .codec import DEFAULT_SEED, quantize_vectors

__all__ = ["SweepPoint", "sparsity_sweep", "gaussian_incoherence"]


@dataclass
class SweepPoint:
    """One point on the incoherence/sparsity sweep."""

    label: str
    incoherence: float
    bits: int
    range_mode: str
    mse_rotated: float
    mse_naive: float
    clipped_rotated: float
    clipped_naive: float

    @property
    def gain_db(self) -> float:
        """Rotation's advantage in dB. Positive means the rotation wins."""
        if self.mse_rotated <= 0:
            return float("inf") if self.mse_naive > 0 else 0.0
        if self.mse_naive <= 0:
            return float("-inf")
        return float(10.0 * np.log10(self.mse_naive / self.mse_rotated))


def gaussian_incoherence(n: int, *, trials: int = 20000, seed: int = 12345) -> float:
    """Mean incoherence of an i.i.d. Gaussian vector of length ``n``.

    This is the value a randomised rotation drives any input towards, and hence
    the predicted break-even point of the sweep.
    """
    rng = np.random.default_rng(seed)
    return float(np.nanmean(incoherence(rng.normal(size=(trials, n)))))


def _k_sparse(
    k: int, n: int, m: int, rng: np.random.Generator, background: float = 0.02
) -> np.ndarray:
    """``k`` large spikes over a small dense noise floor.

    The noise floor is not decoration. An *exactly* k-sparse vector with k=1 has
    only two distinct values, and a uniform quantizer with its range pinned to
    ``[0, peak]`` represents both of them exactly at any bit-width -- so both arms
    score zero error and the comparison measures nothing but float round-off. Real
    residuals always have a low-amplitude floor, and it is precisely that floor
    which a peak-pinned quantizer destroys and a rotation preserves.
    """
    v = background * rng.normal(size=(m, n))
    idx = rng.random((m, n)).argsort(axis=1)[:, :k]
    np.put_along_axis(v, idx, rng.normal(size=(m, k)), axis=1)
    return v


def sparsity_sweep(
    *,
    n: int = 64,
    bits: int = 4,
    range_mode: str = "per_block",
    sparsities: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64),
    n_blocks: int = 4000,
    background: float = 0.02,
    seed: int = 0,
    quant_seed: int = DEFAULT_SEED,
) -> list[SweepPoint]:
    """Measure the rotated-vs-naive gap across a sparsity (hence incoherence) range.

    Uses zero-mean synthetic vectors rather than image blocks so that sparsity is
    the only variable; ``remove_dc`` is off for the same reason.
    """
    rng = np.random.default_rng(seed)
    points: list[SweepPoint] = []

    for k in sparsities:
        if k > n:
            continue
        vectors = _k_sparse(k, n, n_blocks, rng, background)
        runs = {
            rotate: quantize_vectors(
                vectors,
                bits=bits,
                rotate=rotate,
                range_mode=range_mode,
                remove_dc=False,
                seed=quant_seed,
            )
            for rotate in (True, False)
        }
        points.append(
            SweepPoint(
                label=f"k={k}",
                incoherence=float(np.nanmean(incoherence(vectors))),
                bits=bits,
                range_mode=range_mode,
                mse_rotated=runs[True].mse,
                mse_naive=runs[False].mse,
                clipped_rotated=runs[True].clipped_fraction,
                clipped_naive=runs[False].clipped_fraction,
            )
        )
    return points
