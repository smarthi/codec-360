"""Circular fisheye geometry: disc fitting, solid angles, and local anisotropy.

Why this module exists
----------------------
The rest of the harness is synthetic and spherical. This module is the bridge to
*real* camera footage, which arrives as a circular fisheye disc inscribed in a
rectangular frame rather than as an equirect or cubemap grid. Everything the two
codec paths already consume from :mod:`codec360.projections` -- per-pixel solid
angles for WS-PSNR and for the Jacobian bit allocator, and a local footprint
aspect for block-shape decisions -- is re-derived here for the fisheye map.

The projection model
--------------------
Equidistant ("f-theta") fisheye, the usual model for surveillance and action
cameras: a ray at angle ``theta`` from the optical axis lands at image radius

    r = f * theta,        f = R / theta_max

for a disc of radius ``R`` covering a maximum field angle ``theta_max``. Azimuth
is preserved, so image polar angle *is* the ray's azimuth.

Real lenses are not exactly equidistant -- they are equidistant plus a low-order
polynomial correction, and the manufacturer rarely publishes it. Every geometric
quantity below is therefore *model-derived*, not measured, and would shift by a
few percent under a fitted polynomial model. That matters for the absolute
numbers and not at all for the qualitative results, which is stated here rather
than in a footnote because it is the main caveat on this whole module.

The two derivations
-------------------
Both fall out of ``dOmega = sin(theta) dtheta dphi`` against the image area
element ``dA = r dr dphi``, with ``theta = (theta_max / R) * r``.

*Solid angle per pixel.* Substituting ``dtheta = (theta_max/R) dr``::

    dOmega / dA = (theta_max / R)^2 * sin(theta) / theta

so a pixel's solid angle falls off as ``sin(theta)/theta`` from the disc centre
to its rim. Sampling density is the reciprocal, and its non-uniformity over the
whole disc is exactly ``theta_max / sin(theta_max)`` -- **1.57x for a 180-degree
fisheye**, against 163x for equirect at H=256 and 5.11x for a cubemap.
Fisheye is, in sampling terms, a well-behaved projection.

*Footprint aspect.* A radial image step ``dr`` maps to arc ``(theta_max/R) dr``,
a constant; a tangential step ``r dphi`` maps to arc ``sin(theta) dphi``. Their
ratio is::

    aspect(theta) = theta / sin(theta)

which is 1 at the centre and ``theta_max/sin(theta_max)`` at the rim -- the same
1.57 number, and bounded, unlike equirect's ``1/sin(theta)`` blow-up.

Why this does *not* get anisotropic blocks
------------------------------------------
The stretch is **radial**, so its principal axis rotates with azimuth around the
disc: horizontal at 3 o'clock, vertical at 12 o'clock, diagonal in between. An
axis-aligned non-square block can only track an axis-aligned stretch, so it would
be right on the horizontal and vertical meridians and wrong everywhere else. That
is precisely the argument
:func:`codec360.lossless.block_geometry.cubemap_principal_angle` already makes for
the cubemap, and :func:`principal_angle` here measures the same quantity so the
claim is checked rather than assumed. Fisheye is the cubemap case, not the
equirect case, and ``plan_blocks`` correctly declines anisotropy for it.

The invalid region is not black content
---------------------------------------
Pixels outside the disc are lens vignetting, not image data. They compress to
almost nothing and would flatter every ratio in this module if counted, so
:func:`disc_mask` exists and the demo reports coverage alongside every number.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

__all__ = [
    "FisheyeModel",
    "fit_disc",
    "disc_mask",
    "pixel_theta",
    "directions",
    "pixel_solid_angle",
    "pixel_aspect",
    "principal_angle",
    "density_stats",
]


@dataclass(frozen=True)
class FisheyeModel:
    """A fitted circular-fisheye disc plus its assumed field of view.

    ``cx``/``cy`` are the disc centre in pixel coordinates (column, row) and
    ``radius`` its radius in pixels. ``theta_max`` is the field angle reached at
    the rim, in radians -- ``pi/2`` for the usual 180-degree fisheye.
    """

    cx: float
    cy: float
    radius: float
    height: int
    width: int
    theta_max: float = math.pi / 2
    #: Median absolute residual of the circle fit, in pixels. Diagnostic.
    fit_residual: float = 0.0

    def __post_init__(self) -> None:
        if self.radius <= 0:
            raise ValueError(f"disc radius must be positive, got {self.radius}")
        if not 0.0 < self.theta_max <= math.pi:
            raise ValueError(f"theta_max must be in (0, pi], got {self.theta_max}")

    @property
    def focal(self) -> float:
        """``f`` in ``r = f * theta``, in pixels per radian."""
        return self.radius / self.theta_max

    @property
    def shape(self) -> tuple[int, int]:
        return self.height, self.width

    @property
    def aspect_max(self) -> float:
        """Worst footprint aspect on the disc, ``theta_max / sin(theta_max)``."""
        return self.theta_max / math.sin(self.theta_max)

    @property
    def nonuniformity(self) -> float:
        """max/min sampling density over the disc. Equal to :attr:`aspect_max`."""
        return self.aspect_max

    @property
    def solid_angle_total(self) -> float:
        """Steradians the disc subtends: a spherical cap of half-angle theta_max."""
        return float(2.0 * math.pi * (1.0 - math.cos(self.theta_max)))

    def __str__(self) -> str:
        return (
            f"fisheye {self.width}x{self.height}: centre=({self.cx:.1f}, {self.cy:.1f}) "
            f"R={self.radius:.1f}px FOV={math.degrees(2 * self.theta_max):.0f}deg "
            f"(fit residual {self.fit_residual:.2f}px)"
        )


def _kasa(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Algebraic (Kasa) circle fit: minimises error in ``x^2 + y^2``, closed form."""
    a = np.stack([x, y, np.ones_like(x)], axis=1)
    b = x * x + y * y
    c, *_ = np.linalg.lstsq(a, b, rcond=None)
    cx, cy = c[0] / 2.0, c[1] / 2.0
    return float(cx), float(cy), float(np.sqrt(c[2] + cx * cx + cy * cy))


def fit_disc(
    image: np.ndarray,
    *,
    threshold: float = 25.0,
    theta_max: float = math.pi / 2,
    min_run: int = 50,
    trim_iterations: int = 5,
) -> FisheyeModel:
    """Fit the illuminated disc in a fisheye frame.

    ``image`` is a 2D luma frame. The boundary is sampled as the leftmost and
    rightmost lit pixel of each row, then fitted with a trimmed algebraic circle
    fit.

    Two filters carry the accuracy, and both are necessary rather than defensive:

    * **Frame-border points are discarded.** These discs are wider than their
      frames -- the circle runs off the left and right edges -- so on many rows
      the extreme lit pixel sits on the frame border and is not on the circle at
      all. Including those points pulled the fit's median residual to 38px;
      dropping them brings it to 0.7px on FishEye8K.
    * **Outliers are trimmed and the fit repeated.** Burnt-in timestamp overlays
      sit in the dark corners *outside* the disc and would otherwise drag the
      boundary outward.

    Note the fit finds the disc, not the field of view: ``theta_max`` is an
    assumption about the lens that no amount of looking at one frame can
    establish. 180 degrees is the common case and the default.
    """
    img = np.asarray(image)
    if img.ndim != 2:
        raise ValueError(f"expected a 2D luma frame, got shape {img.shape}")
    height, width = img.shape

    lit = img > threshold
    points: list[tuple[float, float]] = []
    for row in range(height):
        cols = np.flatnonzero(lit[row])
        if cols.size < min_run:
            continue
        for col in (int(cols.min()), int(cols.max())):
            # Only interior points can lie on the circle; see the docstring.
            if 0 < col < width - 1 and 0 < row < height - 1:
                points.append((float(col), float(row)))

    if len(points) < 16:
        raise ValueError(
            "could not find a fisheye disc: too few boundary points. Is this a "
            "circular fisheye frame, and is `threshold` right for its exposure?"
        )

    pts = np.array(points, dtype=np.float64)
    x, y = pts[:, 0], pts[:, 1]
    cx, cy, radius = _kasa(x, y)
    for _ in range(trim_iterations):
        resid = np.abs(np.hypot(x - cx, y - cy) - radius)
        keep = resid < max(float(np.percentile(resid, 80)), 2.0)
        if int(keep.sum()) < 16:
            break
        x, y = x[keep], y[keep]
        cx, cy, radius = _kasa(x, y)

    resid = np.abs(np.hypot(x - cx, y - cy) - radius)
    return FisheyeModel(
        cx=cx,
        cy=cy,
        radius=radius,
        height=height,
        width=width,
        theta_max=theta_max,
        fit_residual=float(np.median(resid)),
    )


def _radius_grid(model: FisheyeModel) -> np.ndarray:
    """Distance of every pixel centre from the disc centre, shape (H, W)."""
    rows = np.arange(model.height, dtype=np.float64)[:, None]
    cols = np.arange(model.width, dtype=np.float64)[None, :]
    return np.hypot(cols - model.cx, rows - model.cy)


def disc_mask(model: FisheyeModel) -> np.ndarray:
    """Boolean mask of pixels inside the disc, shape (H, W).

    Everything outside is vignetting rather than image content. Ratios computed
    over the whole frame include it and are correspondingly flattered, so the
    demo reports disc coverage next to every number it prints.
    """
    return _radius_grid(model) <= model.radius


def pixel_theta(model: FisheyeModel) -> np.ndarray:
    """Field angle at every pixel centre, radians, shape (H, W).

    Clamped to ``theta_max`` outside the disc so downstream trigonometry stays
    finite; use :func:`disc_mask` to exclude those pixels rather than relying on
    the clamp to mean anything.
    """
    return np.minimum(_radius_grid(model) / model.focal, model.theta_max)


def directions(model: FisheyeModel) -> np.ndarray:
    """Unit ray direction at every pixel centre, shape (H, W, 3).

    ``+z`` is the optical axis. Azimuth is taken straight from the pixel's polar
    angle about the disc centre, which is what "equidistant" buys.
    """
    rows = np.arange(model.height, dtype=np.float64)[:, None]
    cols = np.arange(model.width, dtype=np.float64)[None, :]
    dx = cols - model.cx
    dy = rows - model.cy
    phi = np.arctan2(dy, dx)
    theta = pixel_theta(model)
    st, ct = np.sin(theta), np.cos(theta)
    return np.stack([st * np.cos(phi), st * np.sin(phi), np.broadcast_to(ct, theta.shape)], axis=-1)


def pixel_solid_angle(model: FisheyeModel) -> np.ndarray:
    """Solid angle of each pixel, steradians, shape (H, W).

    ``(theta_max/R)^2 * sin(theta)/theta``, derived in the module docstring.
    Pixels outside the disc are set to zero: they see no sphere, and giving them
    weight would let vignetting dominate a WS-PSNR average.

    The ``sinc``-like factor is evaluated as ``np.sinc(theta/pi)``, which is
    exactly ``sin(theta)/theta`` with the removable singularity at ``theta = 0``
    already handled -- the disc centre is a real pixel, not an edge case to guard.
    """
    theta = pixel_theta(model)
    scale = (model.theta_max / model.radius) ** 2
    omega = scale * np.sinc(theta / np.pi)
    return np.where(disc_mask(model), omega, 0.0)


def pixel_aspect(model: FisheyeModel) -> np.ndarray:
    """Footprint aspect ratio (>= 1) of each pixel, shape (H, W).

    ``theta / sin(theta)``: 1 at the disc centre, ``theta_max/sin(theta_max)`` at
    the rim. Bounded, unlike equirect. Pixels outside the disc take the rim value
    rather than diverging.
    """
    theta = pixel_theta(model)
    return 1.0 / np.sinc(theta / np.pi)


def principal_angle(model: FisheyeModel) -> np.ndarray:
    """Angle (degrees) of the local principal stretch axis, shape (H, W).

    The stretch is radial, so this is just the pixel's polar angle about the disc
    centre, folded onto ``[-90, 90)`` because a stretch is an *axis* and not a
    direction. Zero means the stretch is aligned with the image's x axis, which is
    the only case an axis-aligned block shape could exploit.

    The spread of this quantity over the disc is the evidence that fisheye should
    not get anisotropic blocks -- the same test the cubemap already fails.
    """
    rows = np.arange(model.height, dtype=np.float64)[:, None]
    cols = np.arange(model.width, dtype=np.float64)[None, :]
    angle = np.degrees(np.arctan2(rows - model.cy, cols - model.cx))
    return (angle + 90.0) % 180.0 - 90.0


@dataclass
class FisheyeDensity:
    """Sampling statistics over the disc, in the same terms as
    :class:`codec360.projections.ProjectionDensity` so the three projections can
    be printed in one table."""

    name: str
    shape: tuple[int, int]
    n_samples: int
    solid_angle_total: float
    density_min: float
    density_max: float
    aspect_max: float
    disc_coverage: float

    @property
    def nonuniformity(self) -> float:
        return self.density_max / self.density_min


def density_stats(model: FisheyeModel) -> FisheyeDensity:
    """Sampling density over the disc, computed from exact per-pixel solid angles.

    The total is checked against the closed form for a spherical cap in the tests,
    the same way the equirect and cubemap totals are checked against 4*pi.
    """
    omega = pixel_solid_angle(model)
    mask = disc_mask(model)
    inside = omega[mask]
    density = 1.0 / inside
    return FisheyeDensity(
        name="fisheye",
        shape=model.shape,
        n_samples=int(mask.sum()),
        solid_angle_total=float(inside.sum()),
        density_min=float(density.min()),
        density_max=float(density.max()),
        aspect_max=float(pixel_aspect(model)[mask].max()),
        disc_coverage=float(mask.mean()),
    )
