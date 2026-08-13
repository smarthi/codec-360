"""Polar remapping of a fisheye disc. PROXY PATH ONLY.

The idea, and why it is not the pre-warp that already failed
------------------------------------------------------------
A fisheye's local stretch is **radial**, so in the image plane its principal axis
rotates with azimuth: horizontal at 3 o'clock, vertical at 12. That is exactly
what stops an axis-aligned block shape from tracking it, and it is why
:mod:`codec360.lossless.block_geometry` leaves fisheye content square
(``FISHEYE_DEMO.md`` §1).

Resample the disc onto a ``(radius, azimuth)`` grid and the rotation disappears.
Radial becomes one axis and tangential the other, everywhere, so the anisotropy
turns axis-aligned and a non-square block *can* track it. In other words polar
remapping is an attempt to convert fisheye from "the cubemap case" into "the
equirect case", where the repo's anisotropic machinery already works and already
pays.

``JACOBIAN_EXPERIMENTS.md`` §3 measured a *different* stage and found it not
worth shipping, so the distinction matters. That pre-warp was a same-sample-count
row resample, and its own docstring says it could only correct the **within-block**
variation of the Jacobian, never the **between-axis** anisotropy -- which it
identifies as the larger of the two defects. Polar remapping attacks precisely
the part the pre-warp could not reach. The earlier negative result is therefore
not evidence against this one.

Why it can never go in the master path
--------------------------------------
It interpolates. Bilinear resampling is not injective, so information is
destroyed before the quantizer runs and no care with rounding recovers it. Every
stage of the master path is an integer bijection (ALGORITHM.md §6.1); this is not
one. :func:`polar_noise_floor` measures the damage with no quantization at all,
and any result here has to be read against that ceiling.

The structural cost, which is the interesting part
--------------------------------------------------
A disc of radius ``R`` has about ``pi * R**2`` pixels. To preserve detail at the
rim a polar grid needs the full circumference there, ``n_phi ~ 2*pi*R``, and
``n_r ~ R`` radial steps -- about ``2*pi*R**2`` samples, **twice** the disc. So
polar cannot hold both the sample count and the rim resolution:

* match the sample count and the rim is undersampled (what
  :func:`match_sample_count` does, because a rate comparison has to be matched);
* keep the rim sharp and you are coding ~2x the samples, which is not a
  comparison any more.

That tension is inherent to flattening a disc, not an artefact of this code, and
it is reported alongside every number rather than chosen quietly.

The centre is the other wrinkle: every polar cell at ``r = 0`` maps to the same
pixel, so the innermost row is massively redundant. Cheap in rate (a constant row
costs almost nothing) but it is real oversampling of the least-dense part of the
lens, which is why *log*-polar would be the wrong variant here -- it spends even
more samples at the centre, where an equidistant fisheye already has the largest
solid angle per pixel.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..fisheye import FisheyeModel, disc_mask

__all__ = [
    "PolarGrid",
    "match_sample_count",
    "to_polar",
    "from_polar",
    "polar_noise_floor",
]


@dataclass(frozen=True)
class PolarGrid:
    """Target ``(n_r, n_phi)`` grid for a disc, plus what it cost to choose it."""

    n_r: int
    n_phi: int
    model: FisheyeModel

    @property
    def shape(self) -> tuple[int, int]:
        return self.n_r, self.n_phi

    @property
    def n_samples(self) -> int:
        return self.n_r * self.n_phi

    @property
    def rim_oversampling(self) -> float:
        """``n_phi`` divided by the rim circumference in pixels.

        Below 1.0 the outermost ring is undersampled -- detail at the edge of the
        disc is being thrown away before the codec ever sees it.
        """
        return self.n_phi / (2.0 * math.pi * self.model.radius)

    @property
    def radial_oversampling(self) -> float:
        return self.n_r / self.model.radius

    def __str__(self) -> str:
        return (
            f"polar {self.n_r}x{self.n_phi} ({self.n_samples} samples), "
            f"rim {self.rim_oversampling:.2f}x, radial {self.radial_oversampling:.2f}x"
        )


def match_sample_count(
    model: FisheyeModel, *, multiple: int = 8, aspect: float | None = None
) -> PolarGrid:
    """Pick ``(n_r, n_phi)`` with about as many samples as the disc has pixels.

    ``aspect`` is ``n_phi / n_r``; the natural value is the disc's own
    circumference-to-radius ratio, ``2*pi``. Both dimensions are rounded to a
    multiple of ``multiple`` so the proxy path can tile them without padding.

    Matching the sample count is what makes a rate comparison meaningful, and it
    is also what forces the rim to be undersampled -- see the module docstring.
    Both numbers are on the returned grid so neither can be reported without the
    other.
    """
    target = int(disc_mask(model).sum())
    ratio = 2.0 * math.pi if aspect is None else float(aspect)
    n_r = max(multiple, int(round(math.sqrt(target / ratio) / multiple)) * multiple)
    n_phi = max(multiple, int(round((target / n_r) / multiple)) * multiple)
    return PolarGrid(n_r=n_r, n_phi=n_phi, model=model)


def _polar_source_coords(grid: PolarGrid) -> tuple[np.ndarray, np.ndarray]:
    """Cartesian ``(x, y)`` each polar cell samples from, shape (n_r, n_phi)."""
    model = grid.model
    # Cell centres: radius spans [0, R], azimuth spans [0, 2*pi).
    r = (np.arange(grid.n_r, dtype=np.float64) + 0.5) * (model.radius / grid.n_r)
    phi = (np.arange(grid.n_phi, dtype=np.float64) + 0.5) * (2.0 * np.pi / grid.n_phi)
    rr = r[:, None]
    pp = phi[None, :]
    return model.cx + rr * np.cos(pp), model.cy + rr * np.sin(pp)


def _bilinear(image: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Bilinear sample with clamped edges."""
    h, w = image.shape
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    fx = x - x0
    fy = y - y0
    x0c = np.clip(x0, 0, w - 1)
    x1c = np.clip(x0 + 1, 0, w - 1)
    y0c = np.clip(y0, 0, h - 1)
    y1c = np.clip(y0 + 1, 0, h - 1)
    top = image[y0c, x0c] * (1 - fx) + image[y0c, x1c] * fx
    bot = image[y1c, x0c] * (1 - fx) + image[y1c, x1c] * fx
    return top * (1 - fy) + bot * fy


def to_polar(image: np.ndarray, grid: PolarGrid) -> np.ndarray:
    """Resample a fisheye frame onto the ``(radius, azimuth)`` grid. Lossy."""
    img = np.asarray(image, dtype=np.float64)
    if img.shape != grid.model.shape:
        raise ValueError(
            f"image {img.shape} does not match the model's {grid.model.shape}; a "
            "grid is tied to the disc it was built for"
        )
    x, y = _polar_source_coords(grid)
    return _bilinear(img, x, y)


def from_polar(polar: np.ndarray, grid: PolarGrid) -> np.ndarray:
    """Map a polar image back onto the Cartesian frame. Lossy, and not an inverse.

    Azimuth wraps, so the ``phi`` axis is sampled modulo ``n_phi`` -- physically
    right rather than a convenience, since azimuth is periodic. Radius clamps.
    Pixels outside the disc are returned as zero; they carry no signal and
    :func:`~codec360.fisheye.disc_mask` excludes them from every metric.
    """
    pol = np.asarray(polar, dtype=np.float64)
    if pol.shape != grid.shape:
        raise ValueError(f"polar image {pol.shape} does not match grid {grid.shape}")
    model = grid.model

    rows = np.arange(model.height, dtype=np.float64)[:, None]
    cols = np.arange(model.width, dtype=np.float64)[None, :]
    dx = cols - model.cx
    dy = rows - model.cy
    r = np.hypot(dx, dy)
    phi = np.mod(np.arctan2(dy, dx), 2.0 * np.pi)

    # Inverse of the cell-centre convention in _polar_source_coords.
    fr = r * (grid.n_r / model.radius) - 0.5
    fp = phi * (grid.n_phi / (2.0 * np.pi)) - 0.5

    r0 = np.floor(fr).astype(np.int64)
    p0 = np.floor(fp).astype(np.int64)
    wr = fr - r0
    wp = fp - p0
    r0c = np.clip(r0, 0, grid.n_r - 1)
    r1c = np.clip(r0 + 1, 0, grid.n_r - 1)
    p0c = p0 % grid.n_phi
    p1c = (p0 + 1) % grid.n_phi

    top = pol[r0c, p0c] * (1 - wp) + pol[r0c, p1c] * wp
    bot = pol[r1c, p0c] * (1 - wp) + pol[r1c, p1c] * wp
    out = top * (1 - wr) + bot * wr
    return np.where(disc_mask(model), out, 0.0)


def polar_noise_floor(image: np.ndarray, grid: PolarGrid) -> float:
    """MSE over the disc of a polar round trip with **no quantization**.

    The price of admission, paid before the stage delivers anything. A polar arm
    cannot beat this no matter how many bits it is given, so it is the first
    number to look at and it is what decides the experiment.
    """
    reference = np.asarray(image, dtype=np.float64)
    recovered = from_polar(to_polar(reference, grid), grid)
    mask = disc_mask(grid.model)
    diff = (recovered - reference)[mask]
    return float(np.mean(diff * diff))
