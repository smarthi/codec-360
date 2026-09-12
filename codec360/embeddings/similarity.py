"""Multi-vector similarity between two region-indexed representations."""

from __future__ import annotations

import numpy as np

from .pooling import MultiVectorRepresentation

__all__ = ["cosine", "same_index_similarity", "max_sim_aggregation"]


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(np.dot(a, b) / (na * nb)) if na > 0 and nb > 0 else 0.0


def same_index_similarity(
    rep_a: MultiVectorRepresentation, rep_b: MultiVectorRepresentation
) -> float:
    """Mean cosine similarity at corresponding region indices -- the cheap
    comparison the fixed, projection-independent region index exists to
    enable. Only meaningful when both representations share `region_scheme`,
    `n_lat`, and `n_lon`; see :mod:`.regions` for why `region_scheme` matters.
    """
    assert rep_a.n_regions == rep_b.n_regions, "representations must share region layout"
    sims = [cosine(rep_a.vectors[k], rep_b.vectors[k]) for k in range(rep_a.n_regions)]
    return float(np.mean(sims))


def max_sim_aggregation(
    rep_a: MultiVectorRepresentation, rep_b: MultiVectorRepresentation
) -> float:
    """Late-interaction-style similarity: each region vector in `A` takes its
    best match anywhere in `B`, and vice versa, averaged. More tolerant of
    region misalignment than :func:`same_index_similarity`, at `O(N^2)`
    compute per pair instead of `O(N)`.
    """
    a, b = rep_a.vectors, rep_b.vectors
    sim_matrix = np.array([[cosine(x, y) for y in b] for x in a])
    a_to_b = sim_matrix.max(axis=1).mean()
    b_to_a = sim_matrix.max(axis=0).mean()
    return float((a_to_b + b_to_a) / 2.0)
