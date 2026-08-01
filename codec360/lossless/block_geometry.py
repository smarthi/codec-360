"""Projection-aware block shapes: non-square blocks sized from the local Jacobian.

Why the fixed 8x8 block is wrong on a sphere
--------------------------------------------
A square block transform assumes its block covers an isotropic patch. In
equirectangular projection that assumption fails everywhere except the equator.
A pixel's along-longitude extent on the sphere is ``(2*pi/W) * sin(theta)`` while
its along-colatitude extent is ``pi/H`` regardless of latitude, so the footprint
degenerates into a sliver as ``sin(theta) -> 0`` (ALGORITHM.md §3.2). At H=256 the
worst footprint aspect is 163:1.

For a block of ``bh`` rows by ``bw`` columns the two angular extents are

    colatitude:  bh * (pi / H)
    longitude:   bw * (2*pi / W) * sin(theta)

and setting them equal gives the shape that covers an isotropic *spherical*
patch::

    bw / bh = W / (2 * H * sin(theta))

At the equator with W = 2H that is 1 -- square, which is why 8x8 is right there
and only there. Approaching the poles the ideal block gets wider and shorter.

This lines up with a second, independent argument. Near the poles the longitude
direction is massively oversampled: W pixels spanning a circle of tiny
circumference, so neighbouring samples along a row are nearly identical. A long
horizontal transform is exactly what captures that. The geometry argument and the
energy-compaction argument want the same thing, which is a good sign.

What this module produces
-------------------------
A :class:`BlockPlan`: a list of latitude bands, each with its own ``(bh, bw)``.
Block area is held constant across bands (default 64, matching the 8x8 baseline)
so that a band's blocks carry the same number of coefficients as before and the
rate comparison against fixed blocks is like for like -- only the *shape* changes.

**The plan is never transmitted.** It is a pure function of the projection type,
the frame dimensions and the base block size, all of which are already in the
container header, so the decoder rebuilds it exactly the way it rebuilds the
entropy context map (ALGORITHM.md §4.4). This is what keeps the feature free in
rate, and it is also why the plan must never depend on pixel values.

Cubemap
-------
:func:`plan_blocks` returns uniform square blocks for the cubemap, and that is a
finding rather than an omission. The gnomonic map's anisotropy is bounded at
1.73:1 (ALGORITHM.md §6.4.2), which is small, but more importantly its principal
stretch direction is *radial from the face centre* -- it points along +u on the
u-axis, along +v on the v-axis, and diagonally in between. An axis-aligned block
can only match a stretch that is itself axis-aligned, so a non-square block would
be correct on the face axes and wrong on the diagonals.
:func:`cubemap_principal_angle` measures that rotation so the claim is checked
rather than asserted, and a test pins it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..projections import Projection

__all__ = [
    "Projection",
    "Band",
    "BlockPlan",
    "plan_blocks",
    "candidate_shapes",
    "ideal_aspect_equirect",
    "cubemap_principal_angle",
]


@dataclass(frozen=True)
class Band:
    """A contiguous range of frame rows sharing one block shape.

    ``row_stop`` is exclusive, and ``row_stop - row_start`` is always a multiple
    of ``bh`` so the band tiles exactly.
    """

    row_start: int
    row_stop: int
    bh: int
    bw: int

    @property
    def n_rows(self) -> int:
        return self.row_stop - self.row_start

    @property
    def blocks_down(self) -> int:
        return self.n_rows // self.bh

    def blocks_across(self, width: int) -> int:
        return width // self.bw

    def n_blocks(self, width: int) -> int:
        return self.blocks_down * self.blocks_across(width)

    @property
    def aspect(self) -> float:
        return self.bw / self.bh


@dataclass(frozen=True)
class BlockPlan:
    """The full set of bands for one frame geometry, plus the padded dimensions.

    ``height`` and ``width`` are the *padded* dimensions the transform runs on;
    the unpadded frame size stays in the container header and the decoder crops
    to it, exactly as with fixed blocks.
    """

    bands: tuple[Band, ...]
    height: int
    width: int
    projection: Projection
    base: int

    @property
    def is_uniform(self) -> bool:
        """True when every band has the same square shape (the 8x8 baseline)."""
        shapes = {(b.bh, b.bw) for b in self.bands}
        return len(shapes) == 1 and next(iter(shapes))[0] == next(iter(shapes))[1]

    @property
    def n_blocks(self) -> int:
        return sum(b.n_blocks(self.width) for b in self.bands)

    @property
    def max_bh(self) -> int:
        return max(b.bh for b in self.bands)

    @property
    def max_bw(self) -> int:
        return max(b.bw for b in self.bands)

    def describe(self) -> str:
        rows = [f"{self.projection.name} {self.height}x{self.width} padded, base {self.base}"]
        for b in self.bands:
            rows.append(
                f"  rows {b.row_start:5d}-{b.row_stop - 1:<5d} "
                f"{b.bh:3d}x{b.bw:<3d} (aspect {b.aspect:5.1f}:1)  "
                f"{b.n_blocks(self.width):6d} blocks"
            )
        return "\n".join(rows)


def candidate_shapes(base: int) -> tuple[tuple[int, int], ...]:
    """Allowed ``(bh, bw)`` pairs: constant area, both dimensions powers of two.

    Starting from ``(base, base)`` each step halves the height and doubles the
    width, so the area stays at ``base**2`` and every dimension remains a power
    of two -- which the lifting transform requires on both axes. Only widening
    shapes are generated because the equirect ideal aspect ``W/(2H sin(theta))``
    is never below 1 for ``W >= 2H``.
    """
    if base < 1 or (base & (base - 1)):
        raise ValueError(f"base block size must be a power of two, got {base}")
    shapes = []
    bh, bw = base, base
    while bh >= 1:
        shapes.append((bh, bw))
        bh //= 2
        bw *= 2
    return tuple(shapes)


def ideal_aspect_equirect(theta: np.ndarray | float, height: int, width: int) -> np.ndarray:
    """``bw/bh`` that makes a block cover an isotropic patch of the sphere.

    Derived at the top of this module. Grows without bound toward the poles,
    which is the same ``1/sin(theta)`` divergence as the sampling-density result
    in ALGORITHM.md §6.4.1 -- the two are the same fact seen from different sides.
    """
    s = np.maximum(np.sin(np.asarray(theta, dtype=np.float64)), 1e-12)
    return width / (2.0 * height * s)


def _shape_for_aspect(target: float, shapes: tuple[tuple[int, int], ...]) -> tuple[int, int]:
    """Pick the candidate whose aspect is closest to ``target`` in log space.

    Log space because aspect is a ratio: being off by 2x should cost the same
    whether the target is 1 or 32.
    """
    log_target = math.log2(max(target, 1e-12))
    return min(shapes, key=lambda s: abs(math.log2(s[1] / s[0]) - log_target))


def _merge(raw: list[tuple[int, int, int, int]]) -> tuple[Band, ...]:
    """Coalesce consecutive row groups that share a shape into single bands."""
    bands: list[Band] = []
    for start, stop, bh, bw in raw:
        if bands and bands[-1].bh == bh and bands[-1].bw == bw and bands[-1].row_stop == start:
            prev = bands.pop()
            bands.append(Band(prev.row_start, stop, bh, bw))
        else:
            bands.append(Band(start, stop, bh, bw))
    return tuple(bands)


def plan_blocks(
    projection: Projection,
    height: int,
    width: int,
    *,
    base: int = 8,
    anisotropic: bool = True,
) -> BlockPlan:
    """Block shapes for a frame geometry. Pure function of its arguments.

    ``height`` and ``width`` are the *unpadded* frame dimensions -- the same ones
    the container header carries -- so encoder and decoder derive an identical
    plan without anything being transmitted.

    With ``anisotropic=False`` this returns the uniform ``base x base`` plan,
    which reproduces the pre-existing fixed-block behaviour exactly and is the
    baseline every anisotropic measurement is compared against.
    """
    shapes = candidate_shapes(base)

    if not anisotropic or projection is not Projection.EQUIRECT or height < 1 or width < 1:
        # CUBEMAP and GENERIC both land here. See the module docstring for why
        # the cubemap's bounded-but-rotating anisotropy is not something an
        # axis-aligned block shape can exploit.
        hp = -(-height // base) * base
        wp = -(-width // base) * base
        return BlockPlan(
            bands=(Band(0, hp, base, base),),
            height=hp,
            width=wp,
            projection=projection,
            base=base,
        )

    # Rows are assigned in groups of `base` so that every band height is a
    # multiple of `base`, hence a multiple of any bh in `shapes` (all of which
    # divide `base`). That is what lets bands tile exactly with no per-band
    # padding.
    hp = -(-height // base) * base
    n_groups = hp // base

    raw: list[tuple[int, int, int, int]] = []
    for g in range(n_groups):
        # Evaluate at the group's middle row, clamped into the real frame so the
        # padded tail reuses the last genuine latitude.
        mid = min(base * g + base / 2.0 - 0.5, height - 1)
        theta = (mid + 0.5) * math.pi / height
        bh, bw = _shape_for_aspect(float(ideal_aspect_equirect(theta, height, width)), shapes)
        raw.append((base * g, base * (g + 1), bh, bw))

    bands = _merge(raw)
    max_bw = max(b.bw for b in bands)
    wp = -(-width // max_bw) * max_bw
    return BlockPlan(bands=bands, height=hp, width=wp, projection=projection, base=base)


def cubemap_principal_angle(n: int) -> np.ndarray:
    """Angle (degrees) of the gnomonic map's principal stretch direction per pixel.

    Zero means the stretch is aligned with the face's u axis, so an axis-aligned
    non-square block could track it. The spread of this quantity across a face is
    the evidence for :func:`plan_blocks` declining to use anisotropic blocks on
    the cubemap: a single axis-aligned shape cannot match a direction that
    rotates through the block grid.
    """
    c = (np.arange(n) + 0.5) * (2.0 / n) - 1.0
    u = np.broadcast_to(c[None, :], (n, n))
    v = np.broadcast_to(-c[:, None], (n, n))
    r2 = 1.0 + u * u + v * v
    r = np.sqrt(r2)

    du = np.stack([1.0 / r - u * u / r**3, -u * v / r**3, -u / r**3], axis=-1)
    dv = np.stack([-u * v / r**3, 1.0 / r - v * v / r**3, -v / r**3], axis=-1)
    j = np.stack([du, dv], axis=-1)  # (n, n, 3, 2)

    # Right singular vector of the largest singular value, expressed in (u, v).
    _, _, vt = np.linalg.svd(j)
    principal = vt[..., 0, :]
    angle = np.degrees(np.arctan2(principal[..., 1], principal[..., 0]))
    # An SVD returns a direction, but a stretch is an *axis* -- v and -v describe
    # the same ellipse, and the sign it happens to return is arbitrary. Fold onto
    # [-90, 90) so the spread below measures real rotation, not sign flips.
    return (angle + 90.0) % 180.0 - 90.0
