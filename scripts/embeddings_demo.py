#!/usr/bin/env python3
"""Retrieval demo: index cubemap representations, query with an equirect one.

    python scripts/embeddings_demo.py

This exercises `codec360.embeddings` end to end on the repo's own synthetic
content generators (`codec360.spherical`) rather than a standalone ad hoc
field, so the content is directly comparable to the compression-side numbers
in README.md: same frame types, same naming. Two of the five library items
are `perlin` at different seeds -- distinct content instances of the same
texture class -- to give the retrieval demo enough items to be non-trivial
without inventing a fourth signal.

Indexing the cubemap representations and querying with an equirect one
demonstrates the cross-projection correspondence claim structurally: region
`k` in a cubemap-built representation and region `k` in an equirect-built one
are comparable only because both are defined by true `(theta, phi)`, not by
pixel position (`codec360.embeddings.regions.EqualSolidAngleRegions`). See
`scripts/run_embeddings_report.py` for the quantitative version of this claim.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from codec360.embeddings import (
    ContentIndex,
    ProxyDescriptorEncoder,
    build_representation_cubemap,
    build_representation_equirect,
    same_index_similarity,
)
from codec360.spherical import checker_sphere, gradient_sphere, perlin_sphere

H, W, FACE, PATCH, N_LAT, N_LON = 64, 128, 32, 8, 4, 4


def main() -> None:
    encoder = ProxyDescriptorEncoder()
    fields = {
        "gradient": gradient_sphere(),
        "checker": checker_sphere(),
        "perlin_a": perlin_sphere(seed=7),
        "perlin_b": perlin_sphere(seed=11),
        "perlin_c": perlin_sphere(seed=23),
    }

    print("=== Building representations via codec360.embeddings ===")
    equirect_reps, cubemap_reps = {}, {}
    for name, field in fields.items():
        equirect_reps[name] = build_representation_equirect(field, H, W, PATCH, encoder, N_LAT, N_LON)
        cubemap_reps[name] = build_representation_cubemap(field, FACE, PATCH, encoder, N_LAT, N_LON)
        print(
            f"  {name:<10} equirect {equirect_reps[name].vectors.shape}  "
            f"cubemap {cubemap_reps[name].vectors.shape}"
        )

    print()
    print("=== Retrieval: index cubemap reps, query with an equirect one ===")
    index = ContentIndex(similarity_fn=same_index_similarity)
    for name, rep in cubemap_reps.items():
        index.add(name, rep)

    query_name = "perlin_b"
    query_rep = equirect_reps[query_name]
    results = index.query(query_rep, top_k=len(fields))
    print(f"  Query: equirect representation of '{query_name}'")
    print("  Ranked matches against the cubemap-indexed library:")
    for rank, (item_id, score) in enumerate(results, 1):
        marker = "  <-- true match" if item_id == query_name else ""
        print(f"    {rank}. {item_id}: same-index cosine sim = {score:.4f}{marker}")

    top_match = results[0][0]
    print()
    if top_match == query_name:
        print("  PASS: top retrieval result matches the true content item.")
    else:
        print(
            f"  FAIL: top result was '{top_match}', expected '{query_name}'. "
            "ProxyDescriptorEncoder is a hand-crafted, untrained descriptor on a "
            "small synthetic library -- see scripts/run_embeddings_report.py for "
            "the quantitative discrimination margin and its caveats."
        )


if __name__ == "__main__":
    main()
