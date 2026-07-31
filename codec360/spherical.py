"""Synthetic spherical signals.

A "signal" here is a function of direction on the unit sphere, *not* an image.
That distinction is the whole point of this module: it lets the equirectangular
and cubemap projections in :mod:`codec360.projections` sample the same
underlying continuous field at their own pixel centres, so a comparison between
projections is not contaminated by resampling one projection out of the other.

Three content classes, chosen to span the compression difficulty range:

``gradient``
    Smooth, low-order, almost entirely DC + first-order energy. Best case for
    any transform codec.
``checker``
    Angular checkerboard. Deliberately near the Nyquist limit of the target
    sampling grid, so it is the worst case and it also exposes projection
    resampling error.
``perlin``
    Band-limited fractal noise. Stands in for real texture: broadband but with
    a decaying spectrum.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .perlin import fbm_sphere

__all__ = [
    "SphericalSignal",
    "gradient_sphere",
    "checker_sphere",
    "perlin_sphere",
    "moving_object_signal",
    "SIGNALS",
    "quantise",
]

# A spherical signal maps unit vectors of shape (..., 3) to values in [0, 1]
# with shape (...).
SphericalSignal = Callable[[np.ndarray], np.ndarray]


def _as_dirs(directions: np.ndarray) -> np.ndarray:
    d = np.asarray(directions, dtype=np.float64)
    if d.shape[-1] != 3:
        raise ValueError(f"expected trailing axis of length 3, got shape {d.shape}")
    return d


def gradient_sphere(*, seed: int = 0) -> SphericalSignal:
    """Smooth field: a fixed low-order spherical-harmonic-like combination.

    Contains only l <= 2 angular structure, so it is exactly the kind of content
    a block transform should compact into a handful of coefficients.
    """
    del seed  # deterministic by construction; accepted for a uniform factory API

    def signal(directions: np.ndarray) -> np.ndarray:
        d = _as_dirs(directions)
        x, y, z = d[..., 0], d[..., 1], d[..., 2]
        f = 0.45 + 0.30 * z + 0.15 * x * y + 0.10 * (x * x - y * y)
        return np.clip(f, 0.0, 1.0)

    return signal


def checker_sphere(*, n_theta: int = 24, n_phi: int = 48, seed: int = 0) -> SphericalSignal:
    """Angular checkerboard with ``n_theta`` x ``n_phi`` cells over the sphere.

    Note this is a checkerboard in *angle*, so cells shrink towards the poles.
    That is intentional: it puts genuinely higher spatial frequency at the poles,
    which is precisely where equirectangular oversamples, and lets us show that
    the oversampling buys nothing.
    """
    del seed

    def signal(directions: np.ndarray) -> np.ndarray:
        d = _as_dirs(directions)
        theta = np.arccos(np.clip(d[..., 2], -1.0, 1.0))          # [0, pi]
        phi = np.arctan2(d[..., 1], d[..., 0])                     # (-pi, pi]
        it = np.floor(theta / (np.pi / n_theta)).astype(np.int64)
        ip = np.floor((phi + np.pi) / (2.0 * np.pi / n_phi)).astype(np.int64)
        return ((it + ip) & 1).astype(np.float64)

    return signal


def perlin_sphere(
    *,
    seed: int = 7,
    base_frequency: float = 3.0,
    octaves: int = 5,
) -> SphericalSignal:
    """Fractal (fBm) Perlin noise texture on the sphere."""

    def signal(directions: np.ndarray) -> np.ndarray:
        return fbm_sphere(
            _as_dirs(directions),
            seed=seed,
            base_frequency=base_frequency,
            octaves=octaves,
        )

    return signal


SIGNALS: dict[str, Callable[..., SphericalSignal]] = {
    "gradient": gradient_sphere,
    "checker": checker_sphere,
    "perlin": perlin_sphere,
}


@dataclass(frozen=True)
class _MovingObject:
    """A bright spherical cap travelling along a great circle."""

    angular_radius: float = 0.18       # radians
    revolutions: float = 0.5           # over the whole sequence
    tilt: float = 0.6                  # radians away from the equator
    contrast: float = 0.55
    softness: float = 0.35             # fraction of the radius used for the edge ramp


def moving_object_signal(
    background: SphericalSignal,
    t: float,
    *,
    obj: _MovingObject | None = None,
) -> SphericalSignal:
    """Composite ``background`` with a moving cap at normalised time ``t`` in [0, 1].

    The background is static and the object moves, which is the temporal
    redundancy structure the lossless path's differencing stage is meant to
    exploit: frame differences should be zero almost everywhere and large only
    on the object's leading and trailing edges.
    """
    o = obj or _MovingObject()
    angle = 2.0 * np.pi * o.revolutions * t
    centre = np.array(
        [
            np.cos(angle) * np.cos(o.tilt),
            np.sin(angle) * np.cos(o.tilt),
            np.sin(o.tilt),
        ]
    )

    def signal(directions: np.ndarray) -> np.ndarray:
        d = _as_dirs(directions)
        base = background(d)
        cos_dist = np.clip(d @ centre, -1.0, 1.0)
        ang = np.arccos(cos_dist)
        inner = o.angular_radius * (1.0 - o.softness)
        # Smooth 0->1 ramp across the cap edge so the object is band-limited and
        # does not alias differently in the two projections.
        ramp = np.clip((o.angular_radius - ang) / max(o.angular_radius - inner, 1e-9), 0.0, 1.0)
        mask = ramp * ramp * (3.0 - 2.0 * ramp)
        return np.clip(base * (1.0 - o.contrast * mask) + o.contrast * mask, 0.0, 1.0)

    return signal


def quantise(values: np.ndarray, bit_depth: int = 8) -> np.ndarray:
    """Round a [0, 1] field to an unsigned integer sample grid.

    This is the only place the synthetic harness loses information; everything
    downstream in the lossless path treats the result as the ground truth that
    must be reproduced bit-exactly.
    """
    if bit_depth not in (8, 16):
        raise ValueError("bit_depth must be 8 or 16")
    peak = (1 << bit_depth) - 1
    dtype = np.uint8 if bit_depth == 8 else np.uint16
    return np.rint(np.clip(values, 0.0, 1.0) * peak).astype(dtype)
