"""Jacobian pre-warping: resample blocks onto a locally-isotropic grid.

PROXY PATH ONLY -- this can never go in the master path
--------------------------------------------------------
Every stage of the master path is an integer bijection, which is what makes its
bit-exactness structural rather than lucky (ALGORITHM.md §4, §6.1). This stage is
a *resampling*: it evaluates the image between its own samples by linear
interpolation. That is not injective, it does not round-trip to the bit, and no
amount of care with rounding would make it so -- information is destroyed at the
forward warp, before the quantizer ever runs. :func:`warp_noise_floor` measures
exactly how much, and it is nonzero by construction.

So this module must not be imported from ``codec360.lossless``, and a test
asserts that it is not. Adding it to the master path would silently turn an
archival master into a lossy one, which is the specific failure mode the two-path
split exists to prevent.

What the warp can and cannot correct
------------------------------------
The local Jacobian of the equirect map takes a pixel offset to an arc offset on
the sphere::

    J(theta) = diag( pi/H , (2*pi/W) * sin(theta) )

It is diagonal, so it has two separable defects, and they are not equally
fixable at a fixed sample count:

1. **Between-axis anisotropy** -- the ratio of the two diagonal entries, which is
   the ``1/sin(theta)`` blow-up. Correcting it means covering more longitude
   samples per block without covering more latitude samples. That is a change of
   block *shape*, not of block content, and it is what the master path's
   anisotropic block plan does. A resampling that preserves the sample count
   cannot fix it: to make a polar block cover an isotropic patch you would have
   to read 163x more columns and throw 163x of them away, which changes both the
   tiling and the rate and so cannot be compared at a matched budget.

2. **Within-block variation** -- ``sin(theta)`` is not constant across a block's
   own rows. In the polar block row it varies by a factor of 15 from the block's
   top row to its bottom row, so the horizontal arc scale changes as you move
   down the block and a feature that is straight on the sphere fans out. *This*
   part a same-count resampling can correct, and it is what this module does.

So the warp implemented here is: **each row of each block is resampled
horizontally so that every row has the same arc-length sample spacing as its
block's centre row.** The scale factor is ``sin(theta_centre)/sin(theta_row)``,
which is exactly the ratio of the two rows' Jacobian entries -- the inverse local
Jacobian, applied along the only axis where it can be applied without changing
the sample count.

Being explicit about defect 1 matters for reading the results: if the pre-warp
comes out neutral or negative, that is not evidence that projection geometry
does not matter. It is evidence that the part of the geometry a same-count warp
can reach is the smaller part.

Longitude wraps, so source columns are taken modulo the frame width -- that is
physically correct here rather than a convenience, since column and longitude
are proportional in equirect.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..projections import Projection

__all__ = ["WarpPlan", "plan_warp", "apply_warp", "invert_warp", "warp_noise_floor"]


@dataclass(frozen=True)
class WarpPlan:
    """Per-row horizontal resampling scales, one set per block row.

    ``scales`` has shape ``(n_block_rows, tile_height)``: entry ``[b, k]`` is the
    source-pixel step used when reading row ``k`` of block row ``b``. A plan whose
    scales are all 1.0 is the identity and :func:`apply_warp` returns the input
    untouched.

    Like the block plan and the bit allocation, this is a pure function of the
    projection type and frame dimensions, so it costs no side information.
    """

    height: int
    width: int
    tile: tuple[int, int]
    projection: Projection
    scales: np.ndarray = field(repr=False)

    @property
    def is_identity(self) -> bool:
        return bool(np.allclose(self.scales, 1.0))

    @property
    def scale_range(self) -> tuple[float, float]:
        return float(self.scales.min()), float(self.scales.max())


def plan_warp(
    projection: Projection,
    height: int,
    width: int,
    *,
    tile: tuple[int, int] = (8, 8),
    max_scale: float = 16.0,
) -> WarpPlan:
    """Build the warp for a frame geometry.

    Non-equirect projections get the identity. The cubemap's distortion is real
    but its principal stretch axis rotates across a face (measured by
    ``cubemap_principal_angle``), and a per-row horizontal scale cannot represent
    a rotating stretch -- it would have to be a full 2D affine resample per
    block, which is a different experiment.
    """
    th, tw = tile
    hp = height + (-height) % th
    n_block_rows = hp // th

    if projection is not Projection.EQUIRECT:
        return WarpPlan(
            height=height,
            width=width,
            tile=tile,
            projection=projection,
            scales=np.ones((n_block_rows, th), dtype=np.float64),
        )

    rows = np.arange(hp, dtype=np.float64).reshape(n_block_rows, th)
    # Padding replicates the edge row, so clamp into the real frame the same way.
    theta = (np.minimum(rows, height - 1) + 0.5) * math.pi / height
    sin_row = np.maximum(np.sin(theta), 1e-12)

    centre_row = np.minimum(rows.mean(axis=1), height - 1)
    theta_c = (centre_row + 0.5) * math.pi / height
    sin_centre = np.maximum(np.sin(theta_c), 1e-12)[:, None]

    scales = np.clip(sin_centre / sin_row, 1.0 / max_scale, max_scale)
    return WarpPlan(
        height=height, width=width, tile=tile, projection=projection, scales=scales
    )


def _resample_rows(image: np.ndarray, plan: WarpPlan, scales: np.ndarray) -> np.ndarray:
    """Horizontally resample every row about its block's centre, at the given scales.

    One vectorised pass per (block row, row-within-block): the scale is shared by
    every block in that row, so the source coordinates for the whole image row
    are built at once.
    """
    th, tw = plan.tile
    img = np.asarray(image, dtype=np.float64)
    h, w = img.shape
    n_across = w // tw

    offsets = np.arange(tw, dtype=np.float64) - (tw - 1) / 2.0
    centres = np.arange(n_across, dtype=np.float64) * tw + (tw - 1) / 2.0

    out = np.empty_like(img)
    for row in range(h):
        s = scales[row // th, row % th]
        if s == 1.0:
            out[row] = img[row]
            continue
        src = (centres[:, None] + offsets[None, :] * s).reshape(-1)
        c0 = np.floor(src).astype(np.int64)
        frac = src - c0
        left = img[row, c0 % w]
        right = img[row, (c0 + 1) % w]
        out[row] = left + frac * (right - left)
    return out


def _pad(image: np.ndarray, plan: WarpPlan) -> tuple[np.ndarray, tuple[int, int]]:
    h, w = image.shape
    if (h, w) != (plan.height, plan.width):
        raise ValueError(
            f"image is {h}x{w} but the warp plan was built for "
            f"{plan.height}x{plan.width}; the scales are per latitude, so a plan "
            "cannot be reused across frame geometries"
        )
    th, tw = plan.tile
    ph, pw = (-h) % th, (-w) % tw
    if ph or pw:
        image = np.pad(image, ((0, ph), (0, pw)), mode="edge")
    return image, (h, w)


def apply_warp(image: np.ndarray, plan: WarpPlan) -> np.ndarray:
    """Warp an image onto the locally-isotropic grid. Lossy -- see the module docstring."""
    if plan.is_identity:
        return np.asarray(image, dtype=np.float64)
    padded, (h, w) = _pad(np.asarray(image, dtype=np.float64), plan)
    return _resample_rows(padded, plan, plan.scales)[:h, :w]


def invert_warp(image: np.ndarray, plan: WarpPlan) -> np.ndarray:
    """Map a warped reconstruction back to the projection grid.

    The reciprocal resampling. Structurally the inverse of :func:`apply_warp` and
    numerically not, because linear interpolation is not invertible -- which is
    the entire reason this stage is confined to the proxy path.
    """
    if plan.is_identity:
        return np.asarray(image, dtype=np.float64)
    padded, (h, w) = _pad(np.asarray(image, dtype=np.float64), plan)
    return _resample_rows(padded, plan, 1.0 / plan.scales)[:h, :w]


def warp_noise_floor(image: np.ndarray, plan: WarpPlan) -> float:
    """MSE of warping and unwarping with **no quantization in between**.

    This is the price of admission: error the pre-warp costs before it has
    delivered any benefit at all. Any comparison of pre-warped against
    fixed-square blocks has to be read against this number, because a pre-warped
    arm cannot do better than it no matter how many bits it is given.
    """
    reference = np.asarray(image, dtype=np.float64)
    return float(np.mean((invert_warp(apply_warp(reference, plan), plan) - reference) ** 2))
