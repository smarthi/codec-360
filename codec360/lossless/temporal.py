"""Temporal decorrelation for the lossless path: integer frame differencing.

Naive differencing only, as scoped. The first frame is stored as-is (intra) and
every later frame is stored as ``frame[t] - frame[t-1]`` in exact integer
arithmetic. Because the residual is computed against the *reconstructed*
previous frame -- which, on a lossless path, is bit-identical to the original
previous frame -- there is no drift and no need for a reconstruction loop.

Where motion compensation would plug in
---------------------------------------
See :class:`MotionModel`. Differencing is the degenerate member of the family
"predict frame t from frame t-1, then code the residual". A real
motion-compensated predictor would replace :meth:`ZeroMotion.predict` with a
block-matched warp of the previous reconstructed frame and would additionally
emit a motion field into the bitstream. Two things make this a genuine project
rather than a drop-in on a 360 codec, which is why it is deliberately left as a
stub here:

1. Motion on a sphere is not translation in the projection plane. A rigid camera
   pan is a rotation of the sphere, which in equirect becomes a
   latitude-dependent shear (and near the poles a wrap-around), so plane block
   matching mispredicts exactly where equirect is already worst. On a cubemap it
   becomes a projective warp per face plus cross-face motion.
2. The residual must stay integer-exact. Any sub-pixel interpolation filter has
   to be specified to the bit, and the interpolated prediction must be computed
   identically by encoder and decoder, or the master path silently stops being
   lossless.

The interface below is sized so that adding a real predictor requires no change
to the transform, entropy, or container layers.
"""

from __future__ import annotations

from enum import Enum
from typing import Protocol

import numpy as np

__all__ = ["TemporalMode", "MotionModel", "ZeroMotion", "forward_temporal", "inverse_temporal"]

_WORK_DTYPE = np.int64


class TemporalMode(str, Enum):
    """How the temporal stage decorrelates a group of frames."""

    #: Every frame coded independently. Baseline for measuring the temporal gain.
    INTRA = "intra"
    #: Frame 0 intra, then first-order integer differences.
    DIFFERENCE = "difference"


class MotionModel(Protocol):
    """Predictor interface. Implement this to add motion compensation.

    ``predict`` must be a pure function of data the decoder already has (the
    previous reconstructed frame and the side info), and must return integers.
    """

    def predict(self, previous: np.ndarray, side_info: bytes) -> np.ndarray: ...

    def estimate(self, previous: np.ndarray, current: np.ndarray) -> bytes: ...


class ZeroMotion:
    """The stub: predicts frame ``t`` as frame ``t-1``, emitting no side info.

    This is what :data:`TemporalMode.DIFFERENCE` uses. It is a correct, if
    trivial, :class:`MotionModel`, which is the point -- it pins down the
    interface a real predictor has to satisfy.
    """

    def predict(self, previous: np.ndarray, side_info: bytes = b"") -> np.ndarray:
        if side_info:
            raise ValueError("ZeroMotion takes no side info")
        return previous

    def estimate(self, previous: np.ndarray, current: np.ndarray) -> bytes:
        del previous, current
        return b""


def forward_temporal(frames: np.ndarray, mode: TemporalMode) -> np.ndarray:
    """Decorrelate ``frames`` (n, h, w) into integer residuals of the same shape."""
    f = np.asarray(frames, dtype=_WORK_DTYPE)
    if f.ndim != 3:
        raise ValueError(f"expected (n_frames, h, w), got {f.shape}")

    if mode is TemporalMode.INTRA:
        return f.copy()
    if mode is TemporalMode.DIFFERENCE:
        out = np.empty_like(f)
        out[0] = f[0]
        out[1:] = f[1:] - f[:-1]
        return out
    raise ValueError(f"unknown temporal mode {mode!r}")


def inverse_temporal(residuals: np.ndarray, mode: TemporalMode) -> np.ndarray:
    """Exact inverse of :func:`forward_temporal`."""
    r = np.asarray(residuals, dtype=_WORK_DTYPE)

    if mode is TemporalMode.INTRA:
        return r.copy()
    if mode is TemporalMode.DIFFERENCE:
        # cumsum is the exact inverse of first differences in integer arithmetic.
        return np.cumsum(r, axis=0, dtype=_WORK_DTYPE)
    raise ValueError(f"unknown temporal mode {mode!r}")
