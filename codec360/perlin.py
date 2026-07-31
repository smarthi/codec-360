"""Vectorised classic Perlin noise in 3D.

Sampled on the unit sphere this gives a band-limited, isotropic random texture
with no seams and no pole singularity, which is exactly what we want for a
synthetic 360 test frame: any seam or pole artefact we later observe comes from
the projection or the codec, not from the content generator.

Implemented here rather than pulled from a dependency so the synthetic harness
is reproducible bit-for-bit from a seed alone.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

__all__ = ["Perlin3D", "fbm_sphere"]


def _fade(t: np.ndarray) -> np.ndarray:
    """Perlin's 6t^5 - 15t^4 + 10t^3 quintic interpolant (C2 continuous)."""
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


class Perlin3D:
    """Classic (gradient) Perlin noise on a 3D integer lattice.

    Output is in roughly [-1, 1]; the theoretical bound for 3D Perlin noise is
    +/- sqrt(3)/2 ~= 0.866, so callers that need a strict [0, 1] range should
    normalise rather than assume.
    """

    def __init__(self, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(256).astype(np.int64)
        # Doubled table so lattice-corner lookups never need a modulo.
        self._perm = np.concatenate([perm, perm])

    @staticmethod
    def _grad(hashes: np.ndarray, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Dot product with one of 12 edge-of-cube gradient directions."""
        h = hashes & 15
        u = np.where(h < 8, x, y)
        v = np.where(h < 4, y, np.where((h == 12) | (h == 14), x, z))
        return np.where((h & 1) == 0, u, -u) + np.where((h & 2) == 0, v, -v)

    def noise(self, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        z = np.asarray(z, dtype=np.float64)

        xi = np.floor(x).astype(np.int64)
        yi = np.floor(y).astype(np.int64)
        zi = np.floor(z).astype(np.int64)
        xf, yf, zf = x - xi, y - yi, z - zi
        xi, yi, zi = xi & 255, yi & 255, zi & 255

        u, v, w = _fade(xf), _fade(yf), _fade(zf)

        p = self._perm
        a = p[xi] + yi
        b = p[xi + 1] + yi
        aa, ab = p[a] + zi, p[a + 1] + zi
        ba, bb = p[b] + zi, p[b + 1] + zi

        g = self._grad
        x1 = _lerp(g(p[aa], xf, yf, zf), g(p[ba], xf - 1, yf, zf), u)
        x2 = _lerp(g(p[ab], xf, yf - 1, zf), g(p[bb], xf - 1, yf - 1, zf), u)
        y1 = _lerp(x1, x2, v)

        x3 = _lerp(g(p[aa + 1], xf, yf, zf - 1), g(p[ba + 1], xf - 1, yf, zf - 1), u)
        x4 = _lerp(g(p[ab + 1], xf, yf - 1, zf - 1), g(p[bb + 1], xf - 1, yf - 1, zf - 1), u)
        y2 = _lerp(x3, x4, v)

        return _lerp(y1, y2, w)


def _lerp(a: np.ndarray, b: np.ndarray, t: np.ndarray) -> np.ndarray:
    return a + t * (b - a)


def _fbm_raw(
    directions: np.ndarray,
    seed: int,
    base_frequency: float,
    octaves: int,
    lacunarity: float,
    gain: float,
) -> np.ndarray:
    """Un-normalised fBm sum, in roughly [-0.87, 0.87]. Pure in ``directions``."""
    noise = Perlin3D(seed)

    total = np.zeros(directions.shape[:-1], dtype=np.float64)
    amplitude = 1.0
    frequency = base_frequency
    norm = 0.0
    # Offsets decorrelate the octaves; without them all octaves share lattice
    # alignment at the origin and produce a visible radial artefact.
    offsets = np.random.default_rng(seed + 977).uniform(-100.0, 100.0, size=(octaves, 3))

    for o in range(octaves):
        p = directions * frequency + offsets[o]
        total += amplitude * noise.noise(p[..., 0], p[..., 1], p[..., 2])
        norm += amplitude
        amplitude *= gain
        frequency *= lacunarity

    return total / norm


def _fibonacci_sphere(n: int) -> np.ndarray:
    """``n`` quasi-uniformly spread unit vectors, shape (n, 3).

    Used only to calibrate the normalisation below. It is deliberately *not* an
    equirect or cubemap grid: the calibration must not privilege either
    projection's sampling pattern, or the normalisation would smuggle the very
    projection dependence it exists to remove.
    """
    i = np.arange(n, dtype=np.float64) + 0.5
    z = 1.0 - 2.0 * i / n
    r = np.sqrt(np.maximum(1.0 - z * z, 0.0))
    phi = i * np.pi * (1.0 + np.sqrt(5.0))   # golden-angle increment
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=-1)


@lru_cache(maxsize=None)
def _fbm_normalisation(
    seed: int,
    base_frequency: float,
    octaves: int,
    lacunarity: float,
    gain: float,
    probe: int = 1 << 17,
    margin: float = 0.02,
) -> tuple[float, float]:
    """Fixed ``(lo, hi)`` for mapping this fBm field onto [0, 1].

    Calibrated once per parameter set against a fixed dense probe of the sphere
    and cached, so the affine map is a property of the *field* rather than of
    whatever batch of directions a caller happens to pass.

    That distinction is load-bearing. Normalising by the min/max of the incoming
    batch -- the obvious implementation -- makes the "signal" a function of the
    sampling grid, so an equirect render and a cubemap render of nominally the
    same field differ by an affine rescaling. Every projection comparison
    downstream would then be measuring that rescaling as well as the projection,
    which is exactly the contamination :mod:`codec360.spherical` claims to avoid.

    ``margin`` widens the calibrated interval slightly, since a finite probe will
    miss the field's true extrema and anything outside the interval gets clipped.
    """
    raw = _fbm_raw(_fibonacci_sphere(probe), seed, base_frequency, octaves, lacunarity, gain)
    lo, hi = float(raw.min()), float(raw.max())
    pad = margin * (hi - lo)
    return lo - pad, hi + pad


def fbm_sphere(
    directions: np.ndarray,
    *,
    seed: int = 0,
    base_frequency: float = 3.0,
    octaves: int = 5,
    lacunarity: float = 2.0,
    gain: float = 0.5,
) -> np.ndarray:
    """Fractional Brownian motion sampled at unit vectors, normalised to [0, 1].

    ``directions`` has shape (..., 3) and is assumed (but not required) to be
    unit length. Sampling 3D noise at radius 1 means neighbouring directions map
    to neighbouring lattice points, so the result is continuous everywhere on
    the sphere including across the equirectangular seam.

    The result is a pure function of each direction: sampling one direction alone,
    as part of an equirect grid, or as part of a cubemap grid all give the same
    value. See :func:`_fbm_normalisation` for why that takes deliberate effort.
    """
    directions = np.asarray(directions, dtype=np.float64)
    total = _fbm_raw(directions, seed, base_frequency, octaves, lacunarity, gain)

    lo, hi = _fbm_normalisation(seed, base_frequency, octaves, lacunarity, gain)
    if hi - lo < 1e-12:
        return np.full_like(total, 0.5)
    return np.clip((total - lo) / (hi - lo), 0.0, 1.0)
