"""Error and rate metrics shared by both paths.

Note the deliberate asymmetry in how the two paths use this module. The lossless
path only ever consults :func:`max_abs_error` (and only to produce a diagnostic
when the bit-exactness assertion has already failed); it has no rate-distortion
knob to tune. The proxy path uses all of it, and by convention never reports a
compression ratio without the matching error figure.

Both plain PSNR and WS-PSNR are provided. For 360 content plain PSNR computed on
an equirect frame is actively misleading: it weights every pixel equally, but
equirect pixels near the poles cover ~1/163rd of the solid angle of an equatorial
pixel at H=256, so a codec that wrecks the equator and preserves the poles can
still score well. WS-PSNR weights each pixel by its exact solid angle and is the
number to trust for a spherical comparison.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "ErrorStats",
    "mse",
    "psnr",
    "ws_mse",
    "ws_psnr",
    "max_abs_error",
    "error_stats",
    "incoherence",
    "compression_ratio",
]


def _diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    return a - b


def mse(reference: np.ndarray, reconstruction: np.ndarray) -> float:
    d = _diff(reference, reconstruction)
    return float(np.mean(d * d))


def psnr(reference: np.ndarray, reconstruction: np.ndarray, *, peak: float = 255.0) -> float:
    """Peak signal-to-noise ratio in dB; ``inf`` for an exact match."""
    e = mse(reference, reconstruction)
    if e == 0.0:
        return float("inf")
    return float(10.0 * np.log10(peak * peak / e))


def ws_mse(reference: np.ndarray, reconstruction: np.ndarray, weights: np.ndarray) -> float:
    """Solid-angle-weighted MSE. ``weights`` are per-pixel solid angles."""
    d = _diff(reference, reconstruction)
    w = np.asarray(weights, dtype=np.float64)
    if w.shape != d.shape:
        raise ValueError(f"weights {w.shape} must match frame shape {d.shape}")
    return float(np.sum(w * d * d) / np.sum(w))


def ws_psnr(
    reference: np.ndarray,
    reconstruction: np.ndarray,
    weights: np.ndarray,
    *,
    peak: float = 255.0,
) -> float:
    e = ws_mse(reference, reconstruction, weights)
    if e == 0.0:
        return float("inf")
    return float(10.0 * np.log10(peak * peak / e))


def max_abs_error(reference: np.ndarray, reconstruction: np.ndarray) -> float:
    return float(np.max(np.abs(_diff(reference, reconstruction))))


@dataclass
class ErrorStats:
    mse: float
    psnr_db: float
    max_abs_error: float
    ws_psnr_db: float | None = None

    def __str__(self) -> str:
        ws = "" if self.ws_psnr_db is None else f", WS-PSNR {self.ws_psnr_db:6.2f} dB"
        return (
            f"MSE {self.mse:10.4f}, PSNR {self.psnr_db:6.2f} dB{ws}, "
            f"max|err| {self.max_abs_error:6.1f}"
        )


def error_stats(
    reference: np.ndarray,
    reconstruction: np.ndarray,
    *,
    peak: float = 255.0,
    weights: np.ndarray | None = None,
) -> ErrorStats:
    return ErrorStats(
        mse=mse(reference, reconstruction),
        psnr_db=psnr(reference, reconstruction, peak=peak),
        max_abs_error=max_abs_error(reference, reconstruction),
        ws_psnr_db=None if weights is None else ws_psnr(reference, reconstruction, weights, peak=peak),
    )


def incoherence(vectors: np.ndarray) -> np.ndarray:
    """``sqrt(n) * ||x||_inf / ||x||_2`` for each row of ``vectors``.

    This is the statistic that predicts whether the proxy path's rotation will
    help. A uniform scalar quantizer sized to a block's peak magnitude spends its
    entire step budget on ``||x||_inf`` while the error it produces is judged
    against ``||x||_2``, so the ratio between them *is* the efficiency of the
    quantizer. The scaling by sqrt(n) puts a perfectly flat vector at 1.0 and a
    one-hot vector at sqrt(n).

    A randomised Hadamard rotation drives this quantity down towards
    O(sqrt(log n)) for any input, which is why it wins on spiky data and why it
    cannot win much on data that is already flat.
    """
    x = np.asarray(vectors, dtype=np.float64)
    x = x.reshape(-1, x.shape[-1])
    n = x.shape[-1]
    l2 = np.linalg.norm(x, axis=-1)
    linf = np.max(np.abs(x), axis=-1)
    out = np.full(l2.shape, np.nan)
    nz = l2 > 0
    out[nz] = np.sqrt(n) * linf[nz] / l2[nz]
    return out


def compression_ratio(raw_bits: float, coded_bits: float) -> float:
    if coded_bits <= 0:
        raise ValueError("coded_bits must be positive")
    return float(raw_bits / coded_bits)
