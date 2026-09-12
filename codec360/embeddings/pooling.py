"""Weighted region pooling and the fixed-dimensional representation it
produces.

Two properties are load-bearing here, both inherited directly from
:mod:`codec360.projections` now that this package reads it rather than a
guessed reimplementation of it (see ``ALGORITHM.md`` Sec. 3 for the exact
per-pixel solid-angle derivations this module consumes):

* Patches are pooled by their *exact* per-pixel solid angle
  (:func:`~codec360.projections.equirect_pixel_solid_angle` /
  :func:`~codec360.projections.cubemap_pixel_solid_angle`), not by a
  latitude-only proxy. For cubemap in particular, solid angle varies with both
  face coordinates, not with colatitude alone, so a latitude-only weight would
  be systematically wrong off the face centre.
* Region membership is decided from the same unit-vector directions the
  projection itself samples at
  (:func:`~codec360.projections.equirect_directions` /
  :func:`~codec360.projections.cubemap_directions`), so a patch is assigned to
  its region by true `(theta, phi)`, never by pixel position.

A content field is a :data:`~codec360.spherical.SphericalSignal` -- a function
of unit direction, exactly as the compression side already defines it -- so
the same synthetic generators (`gradient_sphere`, `checker_sphere`,
`perlin_sphere`) work on both sides of this codebase without adaptation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import projections
from .regions import EqualSolidAngleRegions

__all__ = [
    "MultiVectorRepresentation",
    "build_representation_equirect",
    "build_representation_cubemap",
]


@dataclass
class MultiVectorRepresentation:
    """`N` region vectors, `N` fixed regardless of source resolution or
    projection. `region_scheme` records how regions were defined; two
    representations are only meaningfully comparable index-to-index if they
    share it along with `(n_lat, n_lon)`.
    """

    vectors: np.ndarray  # shape (N, feat_dim)
    n_lat: int
    n_lon: int
    region_scheme: str = "equal_solid_angle"

    @property
    def n_regions(self) -> int:
        return self.vectors.shape[0]


def _direction_to_theta_phi(directions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Invert the `(theta, phi) -> direction` map used throughout
    :mod:`codec360.projections` (`ALGORITHM.md` Sec. 2: `theta` colatitude from
    `+Z`, `phi` longitude). `phi` is wrapped to `[0, 2*pi)` to match
    :class:`~.regions.EqualSolidAngleRegions`'s longitude edges.
    """
    theta = np.arccos(np.clip(directions[..., 2], -1.0, 1.0))
    phi = np.mod(np.arctan2(directions[..., 1], directions[..., 0]), 2.0 * np.pi)
    return theta, phi


def _accumulate(
    vecs: np.ndarray,
    totals: np.ndarray,
    feats: np.ndarray,
    region_ids: np.ndarray,
    weights: np.ndarray,
) -> None:
    """Add one projection's weighted patch features into per-region sums.

    Shared by both source projections so the aggregation arithmetic cannot
    itself differ between an equirect and a cubemap build -- only the region
    assignment and the weights (both projection-specific) do.
    """
    for idx, region in enumerate(region_ids):
        vecs[region] += feats[idx] * weights[idx]
        totals[region] += weights[idx]


def build_representation_equirect(
    signal, h: int, w: int, patch: int, encoder, n_lat: int, n_lon: int,
    *, weighted: bool = True, bit_depth: int = 8,
) -> MultiVectorRepresentation:
    """Project (equirect) -> encode -> weight -> partition -> pool, for one
    equirectangular rendering of a spherical content field.
    """
    frame = projections.render_equirect(signal, w, h, bit_depth=bit_depth)
    directions = projections.equirect_directions(w, h)
    solid_angle = projections.equirect_pixel_solid_angle(w, h)
    theta, phi = _direction_to_theta_phi(directions)

    feats, bh, bw = encoder(frame, patch=patch)
    regions = EqualSolidAngleRegions(n_lat, n_lon)

    region_ids = np.empty(bh * bw, dtype=np.int64)
    weights = np.ones(bh * bw)
    idx = 0
    for i in range(bh):
        for j in range(bw):
            r, c = i * patch + patch // 2, j * patch + patch // 2
            region_ids[idx] = regions.assign(theta[r, c], phi[r, c])
            if weighted:
                weights[idx] = solid_angle[r, c]
            idx += 1

    vecs = np.zeros((regions.n_regions, feats.shape[1]))
    totals = np.zeros(regions.n_regions)
    _accumulate(vecs, totals, feats, region_ids, weights)
    nonzero = totals > 0
    vecs[nonzero] /= totals[nonzero, None]
    return MultiVectorRepresentation(vecs, n_lat, n_lon, "equal_solid_angle")


def build_representation_cubemap(
    signal, face_size: int, patch: int, encoder, n_lat: int, n_lon: int,
    *, weighted: bool = True, bit_depth: int = 8,
) -> MultiVectorRepresentation:
    """Same pipeline, cubemap source. Region index is defined purely by true
    `(theta, phi)`, so region `k` here corresponds to the same physical wedge
    as region `k` from :func:`build_representation_equirect` on the same
    content -- the cross-projection correspondence the Section 7 simulation
    (:mod:`scripts.run_embeddings_report`) measures directly.
    """
    faces = projections.render_cubemap(signal, face_size, bit_depth=bit_depth)
    directions = projections.cubemap_directions(face_size)
    solid_angle = projections.cubemap_pixel_solid_angle(face_size)

    regions = EqualSolidAngleRegions(n_lat, n_lon)
    vecs = None
    totals = np.zeros(regions.n_regions)

    for k in range(6):
        theta, phi = _direction_to_theta_phi(directions[k])
        feats, bh, bw = encoder(faces[k], patch=patch)
        if vecs is None:
            vecs = np.zeros((regions.n_regions, feats.shape[1]))

        region_ids = np.empty(bh * bw, dtype=np.int64)
        weights = np.ones(bh * bw)
        idx = 0
        for i in range(bh):
            for j in range(bw):
                r, c = i * patch + patch // 2, j * patch + patch // 2
                region_ids[idx] = regions.assign(theta[r, c], phi[r, c])
                if weighted:
                    weights[idx] = solid_angle[k, r, c]
                idx += 1
        _accumulate(vecs, totals, feats, region_ids, weights)

    nonzero = totals > 0
    vecs[nonzero] /= totals[nonzero, None]
    return MultiVectorRepresentation(vecs, n_lat, n_lon, "equal_solid_angle")
