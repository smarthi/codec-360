"""Tests for the retrieval path: geometry-aware multi-vector embeddings.

Two groups beyond the pipeline's own correctness tests (ported from the
original standalone `spherical_embed` package) matter enough to call out:

* The equivalence tests document, permanently, the relationship between the
  solid-angle math `codec360/embeddings` now depends on directly and the
  guessed reimplementation it replaced. The equirect relationship turned out
  to be an *exact* identity up to a resolution-dependent constant; the
  cubemap one is only a convergent approximation. Both are worth pinning down
  so a future change to `codec360.projections` that silently breaks either
  assumption is caught here rather than in a retrieval-quality regression.
* `test_embeddings_never_imports_lossless_or_proxy` mirrors
  `test_proxy.test_proxy_never_touches_the_lossless_path`: retrieval is a
  third, independent capability, not a variant of either codec path.
"""

from __future__ import annotations

import pathlib

import numpy as np
import pytest

from codec360 import projections
from codec360.embeddings import (
    ContentIndex,
    EqualSolidAngleRegions,
    MultiVectorRepresentation,
    ProxyDescriptorEncoder,
    build_representation_cubemap,
    build_representation_equirect,
    max_sim_aggregation,
    same_index_similarity,
)
from codec360.embeddings.regions import solid_angle_lat_edges


def _synthetic_field(seed: int = 7):
    """A smooth-ish, deterministic function of direction -- not one of
    `codec360.spherical`'s canonical signals, but exercised in the same
    `SphericalSignal` convention (`directions -> [0, 1]`).
    """
    rng = np.random.default_rng(seed)
    terms = [
        (rng.uniform(0.15, 0.35), rng.integers(2, 7), rng.integers(2, 7), rng.uniform(0, 2 * np.pi))
        for _ in range(5)
    ]

    def signal(directions: np.ndarray) -> np.ndarray:
        theta = np.arccos(np.clip(directions[..., 2], -1.0, 1.0))
        phi = np.arctan2(directions[..., 1], directions[..., 0])
        val = np.zeros(directions.shape[:-1], dtype=np.float64)
        for a, m, n, ph in terms:
            val += a * np.cos(m * theta + n * phi + ph)
        return np.clip(0.5 + val, 0.0, 1.0)

    return signal


def _flat_field(directions: np.ndarray) -> np.ndarray:
    """Constant field: every patch should pool identically regardless of
    region, a useful degenerate case for sanity-checking the pooling weights.
    """
    return np.full(directions.shape[:-1], 0.5)


# --------------------------------------------------------------------------
# Ported from the original standalone package.
# --------------------------------------------------------------------------

def test_solid_angle_lat_edges_span_full_sphere():
    edges = solid_angle_lat_edges(8)
    assert abs(edges[0] - 0.0) < 1e-9
    assert abs(edges[-1] - np.pi) < 1e-9
    assert len(edges) == 9


def test_region_assignment_is_deterministic_and_in_range():
    regions = EqualSolidAngleRegions(4, 4)
    rng = np.random.default_rng(0)
    for _ in range(200):
        theta = rng.uniform(0, np.pi)
        phi = rng.uniform(0, 2 * np.pi)
        r1 = regions.assign(theta, phi)
        r2 = regions.assign(theta, phi)
        assert r1 == r2
        assert 0 <= r1 < regions.n_regions


def test_representation_self_similarity_is_one():
    encoder = ProxyDescriptorEncoder()
    rep = build_representation_equirect(_synthetic_field(), 64, 128, 8, encoder, 4, 4)
    sim = same_index_similarity(rep, rep)
    assert abs(sim - 1.0) < 1e-9


def test_flat_field_all_regions_equal():
    encoder = ProxyDescriptorEncoder()
    rep = build_representation_equirect(_flat_field, 64, 128, 8, encoder, 4, 4)
    first = rep.vectors[0]
    for v in rep.vectors[1:]:
        assert np.allclose(v, first, atol=1e-6), "flat field should pool uniformly across regions"


def test_max_sim_at_least_same_index_sim_for_permuted_regions():
    """`max_sim_aggregation` should be at least as forgiving as
    `same_index_similarity` when regions are shuffled, since it can re-match.
    """
    encoder = ProxyDescriptorEncoder()
    rep_a = build_representation_equirect(_synthetic_field(1), 64, 128, 8, encoder, 4, 4)
    rep_b = build_representation_equirect(_synthetic_field(1), 64, 128, 8, encoder, 4, 4)
    perm = np.random.default_rng(0).permutation(rep_b.n_regions)
    rep_b.vectors[:] = rep_b.vectors[perm]

    same_idx = same_index_similarity(rep_a, rep_b)
    max_sim = max_sim_aggregation(rep_a, rep_b)
    assert max_sim >= same_idx - 1e-9


def test_content_index_ranks_the_true_match_first():
    encoder = ProxyDescriptorEncoder()
    fields = {f"content_{s}": _synthetic_field(s) for s in (1, 2, 3)}
    index = ContentIndex(similarity_fn=same_index_similarity)
    for name, field in fields.items():
        index.add(name, build_representation_cubemap(field, 32, 8, encoder, 4, 4))

    query_name = "content_2"
    query_rep = build_representation_equirect(fields[query_name], 64, 128, 8, encoder, 4, 4)
    results = index.query(query_rep, top_k=len(fields))
    assert results[0][0] == query_name


# --------------------------------------------------------------------------
# Equivalence: the guessed shim vs. the real codec360.projections math.
# --------------------------------------------------------------------------

def test_equirect_guessed_weight_matches_codec360_up_to_a_resolution_constant():
    """The pre-integration shim guessed `solid_angle_weight_equirect(theta) =
    sin(theta)`. The real per-pixel solid angle
    (`equirect_pixel_solid_angle`) turns out to equal `sin(theta) * C(H, W)`
    *exactly* (to float64 precision), where `C(H, W) = (4*pi/W) *
    sin(pi/(2H))` is the constant ALGORITHM.md Sec. 3.2 derives from the
    sum-to-product identity -- not merely a large-H approximation. Confirming
    this is what justifies deleting the guessed fallback entirely rather than
    keeping it "just in case": the two were never a different computation,
    only a different normalization.
    """
    for w, h in [(64, 32), (128, 64), (256, 128), (300, 150), (512, 256)]:
        theta = (np.arange(h) + 0.5) * np.pi / h
        guessed = np.sin(theta)
        real = projections.equirect_pixel_solid_angle(w, h)
        constant = (4.0 * np.pi / w) * np.sin(np.pi / (2.0 * h))

        # No phi dependence: every column of a row carries the same solid angle.
        assert np.allclose(real, real[:, :1])
        assert np.allclose(real[:, 0], guessed * constant, rtol=1e-9)


def test_cubemap_pointwise_density_only_converges_to_codec360_solid_angle():
    """The shim never guessed a cubemap weight at all. The natural analogue
    of `sin(theta)` for a cube face is the pointwise Jacobian area density
    `1 / (1 + u^2 + v^2)^1.5` from the gnomonic map (ALGORITHM.md Sec. 3.3),
    evaluated at a pixel's centre rather than integrated over its extent.

    Unlike the equirect case above, this is genuinely only an approximation:
    it converges to the real, exactly-integrated
    `cubemap_pixel_solid_angle` as face resolution grows, but the two are
    *not* identical at any finite resolution -- reported here rather than
    silently rescaled to match, per the resolution mismatch this test exists
    to document.
    """
    prev_max_err = None
    for n in (8, 32, 128, 512):
        c = (np.arange(n) + 0.5) * (2.0 / n) - 1.0
        u, v = c[None, :], c[:, None]
        pointwise_density = 1.0 / (1.0 + u * u + v * v) ** 1.5
        approx = pointwise_density * (2.0 / n) ** 2

        real = projections.cubemap_pixel_solid_angle(n)[0]
        rel_err = np.abs(real - approx) / real

        assert rel_err.max() < 0.02
        if prev_max_err is not None:
            # Quadratic convergence: quadrupling n should cut error by
            # well over an order of magnitude, not merely by half.
            assert rel_err.max() < prev_max_err / 8.0
        prev_max_err = rel_err.max()


# --------------------------------------------------------------------------
# Module-boundary guard.
# --------------------------------------------------------------------------

def test_embeddings_never_imports_lossless_or_proxy():
    """Retrieval is a new, independent capability, not a variant of either
    compression path -- mirrors
    `test_proxy.test_proxy_never_touches_the_lossless_path`.
    """
    import codec360.embeddings as embeddings_pkg
    import codec360.lossless as lossless_pkg
    import codec360.proxy as proxy_pkg

    root = pathlib.Path(embeddings_pkg.__file__).parent
    for path in sorted(root.glob("*.py")):
        source = path.read_text(encoding="utf-8")
        offending = [
            line
            for line in source.splitlines()
            if line.startswith(("import ", "from "))
            and ("lossless" in line or "proxy" in line)
        ]
        assert not offending, f"{path.name}: {offending}"

    for package, forbidden in ((lossless_pkg, "embeddings"), (proxy_pkg, "embeddings")):
        pkg_root = pathlib.Path(package.__file__).parent
        for path in sorted(pkg_root.glob("*.py")):
            source = path.read_text(encoding="utf-8")
            offending = [
                line
                for line in source.splitlines()
                if line.startswith(("import ", "from ")) and forbidden in line
            ]
            assert not offending, f"{path.name}: {offending}"
