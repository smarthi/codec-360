"""Sphere-to-plane projections and a quantitative sampling-density analysis.

Two projections are provided, both sampling a continuous
:class:`~codec360.spherical.SphericalSignal` directly at their own pixel centres:

* **equirectangular** -- the naive baseline, and what Sphere Studios currently
  stitches to.
* **cubemap** -- six 90-degree faces.

The sampling-density section is the reason this module carries more maths than a
projection helper normally would. The claim "equirect oversamples the poles" is
easy to assert and easy to get wrong quantitatively, so every number reported by
:func:`sampling_density_report` is computed from *exact* per-pixel solid angles
(no small-angle approximation) that are verified in the test suite to sum to
4*pi steradians.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np

from .spherical import SphericalSignal, quantise

__all__ = [
    "FACE_NAMES",
    "Projection",
    "equirect_directions",
    "equirect_pixel_solid_angle",
    "equirect_pixel_aspect",
    "cubemap_directions",
    "cubemap_pixel_solid_angle",
    "cubemap_pixel_aspect",
    "render_equirect",
    "render_cubemap",
    "faces_to_grid",
    "grid_to_faces",
    "sample_equirect",
    "equirect_to_cubemap",
    "cubemap_to_equirect",
    "direction_to_face_uv",
    "ProjectionDensity",
    "DensityComparison",
    "sampling_density_report",
]

FACE_NAMES = ("+X", "-X", "+Y", "-Y", "+Z", "-Z")


class Projection(IntEnum):
    """How a 2D frame relates to the sphere.

    Lives here, upstream of both codec paths, because it is a statement about
    geometry rather than about coding. Both paths consume it -- the master path
    to derive block shapes, the proxy path to derive solid-angle weights -- and
    neither should have to import the other to name a projection.
    """

    #: No geometric assumption; treat the frame as a plain 2D image.
    GENERIC = 0
    #: Equirectangular: latitude-dependent anisotropy, unbounded toward the poles.
    EQUIRECT = 1
    #: Cubemap packed as a 3x2 grid of square faces.
    CUBEMAP = 2

# Orthonormal (right, up, forward) frame per face. A face pixel at cube
# coordinates (u, v) in [-1, 1]^2 looks along u*right + v*up + forward.
_FACE_FRAMES: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {
    "+X": (np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])),
    "-X": (np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([-1.0, 0.0, 0.0])),
    "+Y": (np.array([-1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0])),
    "-Y": (np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([0.0, -1.0, 0.0])),
    "+Z": (np.array([0.0, 1.0, 0.0]), np.array([-1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])),
    "-Z": (np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, -1.0])),
}


# --------------------------------------------------------------------------
# Equirectangular
# --------------------------------------------------------------------------

def _equirect_angles(width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """Pixel-centre colatitude (rows) and longitude (cols)."""
    theta = (np.arange(height) + 0.5) * (np.pi / height)          # (0, pi)
    phi = (np.arange(width) + 0.5) * (2.0 * np.pi / width) - np.pi  # (-pi, pi)
    return theta, phi


def equirect_directions(width: int, height: int) -> np.ndarray:
    """Unit vectors at equirectangular pixel centres, shape (height, width, 3)."""
    theta, phi = _equirect_angles(width, height)
    st, ct = np.sin(theta)[:, None], np.cos(theta)[:, None]
    cp, sp = np.cos(phi)[None, :], np.sin(phi)[None, :]
    return np.stack(
        [st * cp, st * sp, np.broadcast_to(ct, (height, width))], axis=-1
    )


def equirect_pixel_solid_angle(width: int, height: int) -> np.ndarray:
    """Exact solid angle of each equirect pixel, shape (height, width).

    A pixel spanning [theta0, theta1] x [phi0, phi1] subtends
    (phi1 - phi0) * (cos theta0 - cos theta1) exactly.
    """
    edges = np.arange(height + 1) * (np.pi / height)
    d_omega_row = (2.0 * np.pi / width) * (np.cos(edges[:-1]) - np.cos(edges[1:]))
    return np.repeat(d_omega_row[:, None], width, axis=1)


def equirect_pixel_aspect(width: int, height: int) -> np.ndarray:
    """Footprint aspect ratio (>= 1) of each equirect pixel on the sphere.

    The along-longitude extent is (2*pi/width) * sin(theta) and the
    along-colatitude extent is pi/height, so the footprint degenerates into a
    sliver as sin(theta) -> 0. This is the shape distortion that breaks the
    isotropy assumption baked into square block transforms and block motion
    search; it is a separate defect from the raw oversampling.
    """
    theta, _ = _equirect_angles(width, height)
    d_phi = 2.0 * np.pi / width
    d_theta = np.pi / height
    ratio = (d_phi * np.sin(theta)) / d_theta
    aspect = np.maximum(ratio, 1.0 / ratio)
    return np.repeat(aspect[:, None], width, axis=1)


# --------------------------------------------------------------------------
# Cubemap
# --------------------------------------------------------------------------

def _face_coords(n: int) -> np.ndarray:
    """Pixel-centre cube coordinates in (-1, 1), length n."""
    return (np.arange(n) + 0.5) * (2.0 / n) - 1.0


def cubemap_directions(n: int) -> np.ndarray:
    """Unit vectors at cubemap pixel centres, shape (6, n, n, 3).

    Face rows index ``v`` descending (top row first) so that each face can be
    displayed as an image without flipping.
    """
    c = _face_coords(n)
    u = c[None, :]
    v = -c[:, None]
    out = np.empty((6, n, n, 3), dtype=np.float64)
    for k, name in enumerate(FACE_NAMES):
        right, up, fwd = _FACE_FRAMES[name]
        d = u[..., None] * right + v[..., None] * up + fwd
        out[k] = d / np.linalg.norm(d, axis=-1, keepdims=True)
    return out


def _cube_corner_term(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.arctan2(u * v, np.sqrt(u * u + v * v + 1.0))


def cubemap_pixel_solid_angle(n: int) -> np.ndarray:
    """Exact solid angle of each cubemap pixel, shape (6, n, n).

    Uses the closed form for the solid angle of an axis-aligned rectangle on a
    cube face, via inclusion-exclusion over its four corners. All faces are
    congruent, so one face is computed and broadcast.
    """
    edges = np.arange(n + 1) * (2.0 / n) - 1.0
    u0, u1 = edges[:-1][None, :], edges[1:][None, :]
    v0, v1 = edges[:-1][:, None], edges[1:][:, None]
    omega = (
        _cube_corner_term(u1, v1)
        - _cube_corner_term(u1, v0)
        - _cube_corner_term(u0, v1)
        + _cube_corner_term(u0, v0)
    )
    return np.broadcast_to(omega[None, :, :], (6, n, n)).copy()


def cubemap_pixel_aspect(n: int) -> np.ndarray:
    """Footprint aspect ratio (>= 1) of each cubemap pixel, shape (6, n, n).

    Computed from the singular values of the Jacobian d(direction)/d(u, v),
    which is the exact local stretch of the gnomonic map.
    """
    c = _face_coords(n)
    u = np.broadcast_to(c[None, :], (n, n))
    v = np.broadcast_to(-c[:, None], (n, n))
    r2 = 1.0 + u * u + v * v
    r = np.sqrt(r2)

    # d/du of (u, v, 1)/r and d/dv of the same, in the face's local frame.
    du = np.stack([1.0 / r - u * u / r**3, -u * v / r**3, -u / r**3], axis=-1)
    dv = np.stack([-u * v / r**3, 1.0 / r - v * v / r**3, -v / r**3], axis=-1)
    j = np.stack([du, dv], axis=-1)              # (n, n, 3, 2)
    sv = np.linalg.svd(j, compute_uv=False)      # (n, n, 2)
    aspect = sv.max(axis=-1) / np.maximum(sv.min(axis=-1), 1e-300)
    return np.broadcast_to(aspect[None, :, :], (6, n, n)).copy()


def direction_to_face_uv(directions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map unit vectors to (face index, u, v) cube coordinates in [-1, 1]."""
    d = np.asarray(directions, dtype=np.float64)
    fwd = np.stack([_FACE_FRAMES[name][2] for name in FACE_NAMES])   # (6, 3)
    proj = d @ fwd.T                                                # (..., 6)
    face = np.argmax(proj, axis=-1)

    right = np.stack([_FACE_FRAMES[name][0] for name in FACE_NAMES])
    up = np.stack([_FACE_FRAMES[name][1] for name in FACE_NAMES])
    denom = np.take_along_axis(proj, face[..., None], axis=-1)[..., 0]
    denom = np.where(np.abs(denom) < 1e-12, 1e-12, denom)
    u = np.einsum("...i,...i->...", d, right[face]) / denom
    v = np.einsum("...i,...i->...", d, up[face]) / denom
    return face, np.clip(u, -1.0, 1.0), np.clip(v, -1.0, 1.0)


# --------------------------------------------------------------------------
# Rendering and layout
# --------------------------------------------------------------------------

def render_equirect(
    signal: SphericalSignal, width: int, height: int, *, bit_depth: int = 8
) -> np.ndarray:
    """Sample ``signal`` onto an equirect grid, quantised to integers."""
    return quantise(signal(equirect_directions(width, height)), bit_depth)


def render_cubemap(signal: SphericalSignal, n: int, *, bit_depth: int = 8) -> np.ndarray:
    """Sample ``signal`` onto 6 cube faces, quantised to integers, shape (6, n, n)."""
    return quantise(signal(cubemap_directions(n)), bit_depth)


def faces_to_grid(faces: np.ndarray) -> np.ndarray:
    """Pack (6, n, n) faces into a single (2n, 3n) image in a 3x2 grid.

    The codec paths operate on 2D arrays, so faces need a layout. Note the
    obvious caveat: adjacent faces in the grid are not adjacent on the sphere,
    so blocks straddling an internal seam see a discontinuity. Production codecs
    pad face borders with reprojected neighbours; that is out of scope here and
    the cost shows up as slightly worse cubemap compression ratios.
    """
    faces = np.asarray(faces)
    if faces.ndim != 3 or faces.shape[0] != 6 or faces.shape[1] != faces.shape[2]:
        raise ValueError(f"expected (6, n, n), got {faces.shape}")
    n = faces.shape[1]
    grid = np.empty((2 * n, 3 * n), dtype=faces.dtype)
    for k in range(6):
        r, c = divmod(k, 3)
        grid[r * n : (r + 1) * n, c * n : (c + 1) * n] = faces[k]
    return grid


def grid_to_faces(grid: np.ndarray) -> np.ndarray:
    """Inverse of :func:`faces_to_grid`."""
    grid = np.asarray(grid)
    n = grid.shape[0] // 2
    if grid.shape != (2 * n, 3 * n):
        raise ValueError(f"expected (2n, 3n), got {grid.shape}")
    faces = np.empty((6, n, n), dtype=grid.dtype)
    for k in range(6):
        r, c = divmod(k, 3)
        faces[k] = grid[r * n : (r + 1) * n, c * n : (c + 1) * n]
    return faces


def sample_equirect(image: np.ndarray, directions: np.ndarray) -> np.ndarray:
    """Bilinearly sample an equirect image at arbitrary directions.

    Wraps in longitude and clamps in colatitude. Used for the real-footage path
    where only a pre-stitched equirect master exists; the synthetic harness
    samples the continuous signal instead and so avoids this resampling loss.
    """
    img = np.asarray(image, dtype=np.float64)
    height, width = img.shape
    d = np.asarray(directions, dtype=np.float64)

    theta = np.arccos(np.clip(d[..., 2], -1.0, 1.0))
    phi = np.arctan2(d[..., 1], d[..., 0])

    y = theta * (height / np.pi) - 0.5
    x = (phi + np.pi) * (width / (2.0 * np.pi)) - 0.5

    y0 = np.floor(y).astype(np.int64)
    x0 = np.floor(x).astype(np.int64)
    fy, fx = y - y0, x - x0

    y0c = np.clip(y0, 0, height - 1)
    y1c = np.clip(y0 + 1, 0, height - 1)
    x0c = x0 % width
    x1c = (x0 + 1) % width

    top = img[y0c, x0c] * (1 - fx) + img[y0c, x1c] * fx
    bot = img[y1c, x0c] * (1 - fx) + img[y1c, x1c] * fx
    return top * (1 - fy) + bot * fy


def equirect_to_cubemap(image: np.ndarray, n: int) -> np.ndarray:
    """Resample an equirect image into 6 cube faces (bilinear)."""
    out = sample_equirect(image, cubemap_directions(n))
    return np.rint(out).astype(image.dtype) if np.issubdtype(image.dtype, np.integer) else out


def cubemap_to_equirect(faces: np.ndarray, width: int, height: int) -> np.ndarray:
    """Resample 6 cube faces back into an equirect image (bilinear, per face)."""
    faces_f = np.asarray(faces, dtype=np.float64)
    n = faces_f.shape[1]
    dirs = equirect_directions(width, height)
    face, u, v = direction_to_face_uv(dirs)

    # Cube coords -> face pixel coords (v is flipped by cubemap_directions).
    x = (u + 1.0) * (n / 2.0) - 0.5
    y = (-v + 1.0) * (n / 2.0) - 0.5
    x0 = np.clip(np.floor(x).astype(np.int64), 0, n - 1)
    y0 = np.clip(np.floor(y).astype(np.int64), 0, n - 1)
    x1 = np.clip(x0 + 1, 0, n - 1)
    y1 = np.clip(y0 + 1, 0, n - 1)
    fx = np.clip(x - x0, 0.0, 1.0)
    fy = np.clip(y - y0, 0.0, 1.0)

    top = faces_f[face, y0, x0] * (1 - fx) + faces_f[face, y0, x1] * fx
    bot = faces_f[face, y1, x0] * (1 - fx) + faces_f[face, y1, x1] * fx
    out = top * (1 - fy) + bot * fy
    if np.issubdtype(np.asarray(faces).dtype, np.integer):
        return np.rint(out).astype(np.asarray(faces).dtype)
    return out


# --------------------------------------------------------------------------
# Sampling density
# --------------------------------------------------------------------------

@dataclass
class ProjectionDensity:
    """Per-projection sampling statistics, all in samples per steradian."""

    name: str
    shape: tuple[int, ...]
    n_samples: int
    solid_angle_total: float
    density_min: float
    density_max: float
    density_uniform: float
    aspect_max: float
    #: Fraction of the sphere's *area* covered by samples denser than uniform.
    area_fraction_oversampled: float
    #: Fraction of *samples* that land in the top 10% of the density range.
    sample_fraction_top_decile: float
    #: Samples needed to reach ``density_min`` everywhere on the sphere, as a
    #: multiple of the information-theoretic ideal ``4*pi*density_min``.
    overhead_vs_ideal: float
    extra: dict[str, float] = field(default_factory=dict)

    @property
    def nonuniformity(self) -> float:
        """max/min sampling density. 1.0 would be a perfectly uniform sampling."""
        return self.density_max / self.density_min


def _density_stats(
    name: str, solid_angle: np.ndarray, aspect: np.ndarray
) -> ProjectionDensity:
    omega = np.asarray(solid_angle, dtype=np.float64).ravel()
    density = 1.0 / omega
    n = omega.size
    total = float(omega.sum())
    uniform = n / total

    d_min, d_max = float(density.min()), float(density.max())
    over = density > uniform
    threshold = d_min + 0.9 * (d_max - d_min)

    return ProjectionDensity(
        name=name,
        shape=tuple(np.shape(solid_angle)),
        n_samples=n,
        solid_angle_total=total,
        density_min=d_min,
        density_max=d_max,
        density_uniform=uniform,
        aspect_max=float(np.max(aspect)),
        area_fraction_oversampled=float(omega[over].sum() / total),
        sample_fraction_top_decile=float(np.count_nonzero(density >= threshold) / n),
        overhead_vs_ideal=float(n / (4.0 * np.pi * d_min)),
    )


@dataclass
class DensityComparison:
    equirect: ProjectionDensity
    cubemap: ProjectionDensity
    #: Equirect max/min density at several heights, to show the divergence.
    equirect_scaling: list[tuple[int, float]]
    cubemap_scaling: list[tuple[int, float]]

    def format_table(self) -> str:
        rows = [
            ("samples", f"{self.equirect.n_samples}", f"{self.cubemap.n_samples}"),
            (
                "sum of pixel solid angles (sr)",
                f"{self.equirect.solid_angle_total:.9f}",
                f"{self.cubemap.solid_angle_total:.9f}",
            ),
            (
                "density min (samples/sr)",
                f"{self.equirect.density_min:.1f}",
                f"{self.cubemap.density_min:.1f}",
            ),
            (
                "density max (samples/sr)",
                f"{self.equirect.density_max:.1f}",
                f"{self.cubemap.density_max:.1f}",
            ),
            (
                "density if uniform (samples/sr)",
                f"{self.equirect.density_uniform:.1f}",
                f"{self.cubemap.density_uniform:.1f}",
            ),
            (
                "non-uniformity (max/min)",
                f"{self.equirect.nonuniformity:.1f}x",
                f"{self.cubemap.nonuniformity:.2f}x",
            ),
            (
                "worst pixel footprint aspect",
                f"{self.equirect.aspect_max:.1f}:1",
                f"{self.cubemap.aspect_max:.2f}:1",
            ),
            (
                "sphere area sampled above uniform",
                f"{100 * self.equirect.area_fraction_oversampled:.1f}%",
                f"{100 * self.cubemap.area_fraction_oversampled:.1f}%",
            ),
            (
                "samples in top decile of density",
                f"{100 * self.equirect.sample_fraction_top_decile:.2f}%",
                f"{100 * self.cubemap.sample_fraction_top_decile:.2f}%",
            ),
            (
                "samples vs ideal at matched worst case",
                f"{self.equirect.overhead_vs_ideal:.2f}x",
                f"{self.cubemap.overhead_vs_ideal:.2f}x",
            ),
        ]
        w0 = max(len(r[0]) for r in rows)
        out = [f"{'metric'.ljust(w0)}  {'equirect':>16}  {'cubemap':>16}"]
        out.append("-" * (w0 + 38))
        out += [f"{r[0].ljust(w0)}  {r[1]:>16}  {r[2]:>16}" for r in rows]

        out.append("")
        out.append("non-uniformity vs resolution (does it stay bounded?)")
        out.append(f"  {'equirect H':>12}  {'max/min':>10}     {'cubemap N':>10}  {'max/min':>10}")
        for (h, eq), (n, cm) in zip(self.equirect_scaling, self.cubemap_scaling):
            out.append(f"  {h:>12}  {eq:>9.1f}x     {n:>10}  {cm:>9.2f}x")
        return "\n".join(out)


def sampling_density_report(
    *,
    equirect_size: tuple[int, int] = (512, 256),
    cubemap_face: int = 128,
    scaling_sizes: tuple[int, ...] = (64, 128, 256, 512, 1024),
) -> DensityComparison:
    """Compute the sampling-density comparison from exact per-pixel solid angles.

    The headline result is ``nonuniformity``: for equirect it grows linearly with
    height (the first pixel row has colatitude pi/(2H), so its density scales as
    1/sin(pi/(2H)) ~ 2H/pi), whereas for cubemap it is bounded by 3*sqrt(3) ~
    5.196 at any resolution.
    """
    w, h = equirect_size
    eq = _density_stats(
        "equirect", equirect_pixel_solid_angle(w, h), equirect_pixel_aspect(w, h)
    )
    cm = _density_stats(
        "cubemap", cubemap_pixel_solid_angle(cubemap_face), cubemap_pixel_aspect(cubemap_face)
    )

    eq.extra["polar_row_density_ratio_to_equator"] = eq.density_max / eq.density_min
    eq.extra["predicted_nonuniformity_2H_over_pi"] = 2.0 * h / np.pi
    cm.extra["predicted_nonuniformity_3sqrt3"] = 3.0 * np.sqrt(3.0)

    eq_scaling = []
    cm_scaling = []
    for size in scaling_sizes:
        omega_e = equirect_pixel_solid_angle(2 * size, size)
        eq_scaling.append((size, float(omega_e.max() / omega_e.min())))
        omega_c = cubemap_pixel_solid_angle(size)
        cm_scaling.append((size, float(omega_c.max() / omega_c.min())))

    return DensityComparison(eq, cm, eq_scaling, cm_scaling)
