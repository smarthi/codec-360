#!/usr/bin/env python3
"""Section 7 simulation: does equal-solid-angle region correspondence survive
a change of projection, more than a naive equal-pixel-count grid does?

    python scripts/run_embeddings_report.py [--out out] [--figures]

Methodology (reconstructed from the disclosure's Section 7 description and
`codec360.embeddings.regions`'s own docstrings, since the original standalone
experiment script was never part of this checkout -- noted explicitly here
rather than left implicit):

For each of the three canonical content types (`gradient`, `checker`,
`perlin` -- same generators and naming as the compression-side README table),
build two representations of the *same* field: one from an equirect
rendering, one from a cubemap rendering. Do this twice, with two different
region-partitioning schemes:

* `EqualSolidAngleRegions` -- region index is a pure function of true
  `(theta, phi)`, so it is the invention's actual mechanism
  (`codec360.embeddings.pooling`).
* `EqualPixelCountRegions` -- a naive equal-fraction grid over each
  projection's own pixel layout (the equirect frame; the cubemap's
  `faces_to_grid` packing). It has no notion of the sphere, so region `k`
  means "the same fractional pixel position", a meaning that does not survive
  a change of projection.

"Same-content" pairs are (equirect, cubemap) of the same field; "different-
content" pairs are (equirect, cubemap) of different fields. The **margin** is
`mean(same-content similarity) - mean(different-content similarity)`, using
`same_index_similarity` -- which *assumes* index `k` means the same thing on
both sides, exactly the assumption `EqualPixelCountRegions` fails to satisfy.
A scheme whose region correspondence is real should show a much larger
margin than one whose region correspondence is coincidental.

Reports whatever margins actually come out of the real
`codec360.projections` solid angles and the real `codec360.spherical`
generators -- not adjusted to reproduce any prior number.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from codec360 import projections
from codec360.embeddings import MultiVectorRepresentation, ProxyDescriptorEncoder, same_index_similarity
from codec360.embeddings.regions import EqualPixelCountRegions
from codec360.spherical import checker_sphere, gradient_sphere, perlin_sphere

H, W, FACE, PATCH, N_LAT, N_LON = 64, 128, 32, 8, 4, 4

CONTENT = {
    "gradient": gradient_sphere,
    "checker": checker_sphere,
    "perlin": perlin_sphere,
}


def _pool_naive(feats: np.ndarray, bh: int, bw: int, n_lat: int, n_lon: int) -> MultiVectorRepresentation:
    """Unweighted mean-pool into a naive equal-pixel-count grid over this
    frame's own `(row, col)` patch indices -- the comparison baseline, not
    the invention (`EqualPixelCountRegions`'s own docstring).
    """
    regions = EqualPixelCountRegions(n_lat, n_lon, bh, bw)
    vecs = np.zeros((regions.n_regions, feats.shape[1]))
    counts = np.zeros(regions.n_regions)
    idx = 0
    for i in range(bh):
        for j in range(bw):
            r = regions.assign(i, j)
            vecs[r] += feats[idx]
            counts[r] += 1
            idx += 1
    nonzero = counts > 0
    vecs[nonzero] /= counts[nonzero, None]
    return MultiVectorRepresentation(vecs, n_lat, n_lon, "equal_pixel_count")


def build_naive_equirect(signal, encoder) -> MultiVectorRepresentation:
    frame = projections.render_equirect(signal, W, H)
    feats, bh, bw = encoder(frame, patch=PATCH)
    return _pool_naive(feats, bh, bw, N_LAT, N_LON)


def build_naive_cubemap(signal, encoder) -> MultiVectorRepresentation:
    faces = projections.render_cubemap(signal, FACE)
    grid = projections.faces_to_grid(faces)
    feats, bh, bw = encoder(grid, patch=PATCH)
    return _pool_naive(feats, bh, bw, N_LAT, N_LON)


@dataclass
class MarginResult:
    scheme: str
    same_content: list[float]
    different_content: list[float]

    @property
    def margin(self) -> float:
        return float(np.mean(self.same_content) - np.mean(self.different_content))


def run_simulation():
    from codec360.embeddings import build_representation_cubemap, build_representation_equirect

    encoder = ProxyDescriptorEncoder()
    names = list(CONTENT)
    fields = {name: maker() for name, maker in CONTENT.items()}

    solid_angle = {"equirect": {}, "cubemap": {}}
    naive = {"equirect": {}, "cubemap": {}}
    for name, field in fields.items():
        solid_angle["equirect"][name] = build_representation_equirect(field, H, W, PATCH, encoder, N_LAT, N_LON)
        solid_angle["cubemap"][name] = build_representation_cubemap(field, FACE, PATCH, encoder, N_LAT, N_LON)
        naive["equirect"][name] = build_naive_equirect(field, encoder)
        naive["cubemap"][name] = build_naive_cubemap(field, encoder)

    results = {}
    for scheme_name, reps in (("equal_solid_angle", solid_angle), ("equal_pixel_count", naive)):
        same, diff = [], []
        for a in names:
            for b in names:
                sim = same_index_similarity(reps["equirect"][a], reps["cubemap"][b])
                (same if a == b else diff).append(sim)
        results[scheme_name] = MarginResult(scheme_name, same, diff)

    return results


def format_table(results) -> str:
    sa, pc = results["equal_solid_angle"], results["equal_pixel_count"]
    ratio = sa.margin / pc.margin if pc.margin != 0 else float("inf")
    rows = [
        ("same-content mean similarity", f"{np.mean(sa.same_content):.4f}", f"{np.mean(pc.same_content):.4f}"),
        (
            "different-content mean similarity",
            f"{np.mean(sa.different_content):.4f}",
            f"{np.mean(pc.different_content):.4f}",
        ),
        ("discrimination margin", f"{sa.margin:.4f}", f"{pc.margin:.4f}"),
    ]
    w0 = max(len(r[0]) for r in rows)
    out = [f"{'metric'.ljust(w0)}  {'equal-solid-angle':>18}  {'equal-pixel-count':>18}"]
    out.append("-" * (w0 + 42))
    out += [f"{r[0].ljust(w0)}  {r[1]:>18}  {r[2]:>18}" for r in rows]
    out.append("")
    out.append(f"margin ratio (equal-solid-angle / equal-pixel-count): {ratio:.2f}x")
    return "\n".join(out)


def make_figure(results, out_path: Path, dpi: int = 110) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sa, pc = results["equal_solid_angle"], results["equal_pixel_count"]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))

    ax = axes[0]
    labels = ["equal-solid-angle", "equal-pixel-count"]
    same_means = [np.mean(sa.same_content), np.mean(pc.same_content)]
    diff_means = [np.mean(sa.different_content), np.mean(pc.different_content)]
    x = np.arange(2)
    ax.bar(x - 0.18, same_means, width=0.36, label="same content", color="tab:green")
    ax.bar(x + 0.18, diff_means, width=0.36, label="different content", color="tab:red")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=10)
    ax.set_ylabel("mean same-index cosine similarity")
    ax.set_title("Cross-projection similarity by region scheme")
    ax.legend()

    ax = axes[1]
    margins = [sa.margin, pc.margin]
    bars = ax.bar(labels, margins, color=["tab:blue", "tab:gray"])
    ax.set_ylabel("discrimination margin (same - different)")
    ax.set_title(f"Margin ratio: {sa.margin / pc.margin:.2f}x")
    for b, m in zip(bars, margins):
        ax.annotate(f"{m:.3f}", (b.get_x() + b.get_width() / 2, m), ha="center", va="bottom")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  {out_path}  ({out_path.stat().st_size / 1024:.0f} KiB)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="out", help="directory for the text table")
    parser.add_argument("--figures", action="store_true", help="also write docs/figures/embeddings-simulation-results.png")
    args = parser.parse_args()

    print(f"Content: {list(CONTENT)}   grid: {N_LAT}x{N_LON}   equirect {W}x{H}   cubemap face {FACE}")
    print()
    results = run_simulation()
    table = format_table(results)
    print(table)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "embeddings_report.txt").write_text(table + "\n", encoding="utf-8")

    if args.figures:
        make_figure(results, ROOT / "docs" / "figures" / "embeddings-simulation-results.png")


if __name__ == "__main__":
    main()
