"""Region partitioning: the fixed, projection-independent coordinate a
multi-vector representation is indexed by.

A region is a wedge of the *sphere*, named purely by `(theta, phi)`. That is
the one property this module exists to provide: region `k` means the same
physical wedge whether it was populated from an equirect frame or from a
cubemap, so two representations of the same content built from different
projections are comparable index-to-index without any alignment step. Losing
that property is exactly what :class:`EqualPixelCountRegions` demonstrates --
it is kept here only as the naive baseline that shows what breaks without it.

`EqualSolidAngleRegions` bands latitude by equal *solid angle*, not equal
`theta`, for the same reason :mod:`codec360.projections` reports exact
per-pixel solid angles rather than pixel counts: a `theta`-equal band near the
pole covers far less sphere than one at the equator, so equal-`theta` bands
would give the poles a disproportionate share of the region budget.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "solid_angle_lat_edges",
    "assign_edge",
    "EqualSolidAngleRegions",
    "EqualPixelCountRegions",
]


def solid_angle_lat_edges(n_lat: int) -> np.ndarray:
    """Colatitude band edges of equal solid angle, length ``n_lat + 1``.

    The solid angle between colatitude 0 and `theta` is `2*pi*(1 - cos(theta))`,
    so bands of equal solid angle are bands of equal `1 - cos(theta)`, i.e. equal
    spacing in `u = 1 - cos(theta)` over `[0, 2]`. This is independent of
    longitude and of any pixel grid -- a property of the sphere, not of a
    projection -- which is why it lives here rather than in
    :mod:`codec360.projections`.
    """
    u_edges = np.linspace(0.0, 2.0, n_lat + 1)
    return np.arccos(1.0 - u_edges)


def assign_edge(value: float, edges: np.ndarray) -> int:
    """Index of the bin in ``edges`` containing ``value``, clamped to range."""
    b = np.searchsorted(edges, value, side="right") - 1
    return int(np.clip(b, 0, len(edges) - 2))


class EqualSolidAngleRegions:
    """``n_lat * n_lon`` regions: latitude bands of equal solid angle crossed
    with longitude sectors of equal angle.

    Region assignment is a pure function of `(theta, phi)`, so it carries no
    memory of source resolution or projection -- the property the rest of the
    embeddings pipeline is built to exploit.
    """

    def __init__(self, n_lat: int, n_lon: int) -> None:
        self.n_lat = n_lat
        self.n_lon = n_lon
        self.n_regions = n_lat * n_lon
        self.lat_edges = solid_angle_lat_edges(n_lat)
        self.lon_edges = np.linspace(0.0, 2.0 * np.pi, n_lon + 1)

    def assign(self, theta: float, phi: float) -> int:
        lat_bin = assign_edge(theta, self.lat_edges)
        lon_bin = assign_edge(phi, self.lon_edges)
        return lat_bin * self.n_lon + lon_bin


class EqualPixelCountRegions:
    """Naive baseline, **not** the invention: equal pixel-count grid over a
    single 2D frame's own `(row, col)` patch indices.

    Included only for the A/B comparison in the Section 7 simulation
    (:mod:`scripts.run_embeddings_report`). It has no notion of solid angle or
    of the sphere at all, so region `k` here means "the same fractional
    position in *this* frame's own pixel grid" -- a meaning that does not
    survive a change of projection, which is the point of comparing against
    it.
    """

    def __init__(self, n_lat: int, n_lon: int, bh: int, bw: int) -> None:
        self.n_lat = n_lat
        self.n_lon = n_lon
        self.n_regions = n_lat * n_lon
        self.row_edges = np.linspace(0, bh, n_lat + 1)
        self.col_edges = np.linspace(0, bw, n_lon + 1)

    def assign(self, row: float, col: float) -> int:
        row_bin = assign_edge(row, self.row_edges)
        col_bin = assign_edge(col, self.col_edges)
        return row_bin * self.n_lon + col_bin
