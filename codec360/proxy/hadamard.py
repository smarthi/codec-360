"""Fast Walsh-Hadamard transform: O(n log n) butterfly, plus randomised rotation.

Why not ``scipy.linalg.hadamard`` and a matmul
---------------------------------------------
Building the n x n Hadamard matrix and multiplying costs O(n^2) time and O(n^2)
memory per block size, which stops being viable well before the block sizes this
prototype wants to sweep. The butterfly below is O(n log n) with no matrix
materialised at all. ``scipy.linalg.hadamard`` is used in the *tests* as an
independent reference for small n, which is the appropriate place for an O(n^2)
implementation.

Normalisation
-------------
``ortho`` normalisation (a 1/sqrt(n) factor folded in as 1/sqrt(2) per stage)
makes the transform orthonormal and therefore its own inverse. That matters here
beyond convenience: an orthonormal rotation preserves the L2 norm, so quantization
error measured in the transform domain equals quantization error in the pixel
domain, and the MSE comparison against the un-rotated baseline is apples to
apples rather than confounded by a scale factor.

The randomised part
-------------------
:func:`randomised_rotation` applies a random sign flip (a Rademacher diagonal)
before the Hadamard, i.e. the standard ``H @ D`` "randomised Hadamard" rotation.
The signs are essential, not decoration: the plain Hadamard transform is a fixed
orthonormal matrix and there are inputs it maps to something *worse* conditioned
than the input -- a checkerboard block, whose energy the plain Hadamard collapses
onto a single coefficient. Randomising the signs makes the poor cases a
measure-zero coincidence rather than a property of the content, which is what
turns "usually helps" into a distribution-free guarantee. The signs are generated
from a seed that both encoder and decoder hold, so they cost zero bits.
"""

from __future__ import annotations

import numpy as np

__all__ = ["fwht", "ifwht", "rademacher_signs", "randomised_rotation", "inverse_randomised_rotation"]


def _check_pow2(n: int) -> int:
    if n < 1 or (n & (n - 1)) != 0:
        raise ValueError(f"FWHT length must be a power of two, got {n}")
    return n


def fwht(x: np.ndarray, *, axis: int = -1, norm: str = "ortho") -> np.ndarray:
    """Fast Walsh-Hadamard transform along ``axis`` in O(n log n).

    ``norm='ortho'`` gives an orthonormal, self-inverse transform.
    ``norm='none'`` gives the unnormalised integer-valued transform (each output
    scaled by sqrt(n) relative to ortho).
    """
    if norm not in ("ortho", "none"):
        raise ValueError("norm must be 'ortho' or 'none'")

    # Must be an explicit copy into a fresh C-contiguous buffer: the butterfly
    # updates through a reshaped view, so sharing the caller's buffer would both
    # corrupt the input and make any "is it self-inverse?" check vacuous.
    out = np.array(np.moveaxis(np.asarray(x), axis, -1), dtype=np.float64, copy=True, order="C")
    n = _check_pow2(out.shape[-1])

    stride = 1
    while stride < n:
        view = out.reshape(*out.shape[:-1], n // (2 * stride), 2, stride)
        a = view[..., 0, :].copy()
        b = view[..., 1, :].copy()
        view[..., 0, :] = a + b
        view[..., 1, :] = a - b
        stride *= 2

    if norm == "ortho":
        out /= np.sqrt(n)
    return np.moveaxis(out, -1, axis)


def ifwht(x: np.ndarray, *, axis: int = -1, norm: str = "ortho") -> np.ndarray:
    """Inverse FWHT. Identical to :func:`fwht` under ortho normalisation."""
    if norm == "ortho":
        return fwht(x, axis=axis, norm="ortho")
    n = np.asarray(x).shape[axis]
    return fwht(x, axis=axis, norm="none") / n


def rademacher_signs(n: int, seed: int) -> np.ndarray:
    """Deterministic +/-1 vector of length ``n`` derived from ``seed``.

    Both encoder and decoder call this with the same seed, so the rotation is
    shared without transmitting anything.
    """
    rng = np.random.default_rng(seed)
    return np.where(rng.integers(0, 2, size=n) == 0, -1.0, 1.0)


def randomised_rotation(blocks: np.ndarray, *, seed: int) -> np.ndarray:
    """Apply ``H @ D`` to each row of ``blocks`` (shape (..., n))."""
    b = np.asarray(blocks, dtype=np.float64)
    signs = rademacher_signs(b.shape[-1], seed)
    return fwht(b * signs, norm="ortho")


def inverse_randomised_rotation(coeffs: np.ndarray, *, seed: int) -> np.ndarray:
    """Exact inverse of :func:`randomised_rotation` (up to float round-off)."""
    c = np.asarray(coeffs, dtype=np.float64)
    signs = rademacher_signs(c.shape[-1], seed)
    return fwht(c, norm="ortho") * signs
