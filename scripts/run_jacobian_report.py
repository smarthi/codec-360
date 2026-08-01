#!/usr/bin/env python3
"""Jacobian-aware geometry: the three experiments, their tables and their figures.

    python scripts/run_jacobian_report.py [--out out_jacobian] [--quick] [--figures]

A sibling of ``run_report.py`` rather than an extension of it, because these are
paired A/B experiments against the shipped baseline rather than a description of
what the codec does. Sections:

1. Anisotropic block geometry (master path). Compression ratio and bits/px for
   Jacobian-shaped latitude bands against fixed 8x8, on every content type, with
   bit-exactness verified on both arms. Includes the per-band decomposition and
   the resolution scaling, which are what the whole-frame number hides.
2. Jacobian-weighted bit allocation (proxy path). PSNR *and* WS-PSNR at a matched
   total bit budget, against the closed-form prediction.
3. Jacobian pre-warping (proxy path only -- it interpolates). PSNR and WS-PSNR
   against fixed square blocks with flat allocation, plus the interpolation noise
   floor that caps the whole idea.

``--figures`` additionally writes 09-11 into ``docs/figures/``, in the style of
``make_figures.py``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from codec360 import projections as P
from codec360 import sequence as Q
from codec360 import spherical as S
from codec360.lossless import BlockMode, TemporalMode, decode_frames, plan_blocks, roundtrip
from codec360.lossless.block_geometry import cubemap_principal_angle, ideal_aspect_equirect
from codec360.projections import Projection
from codec360.proxy import (
    block_solid_angles,
    jacobian_allocation,
    plan_warp,
    proxy_roundtrip,
    warp_noise_floor,
)

FRAME_TYPES = ("gradient", "checker", "perlin")
BIT_WIDTHS = (2, 3, 4, 6, 8)
#: Figures always render at this size, whatever --quick does to the tables, so
#: that what is committed to docs/figures/ is reproducible and comparable.
FIGURE_SIZE = (512, 256)
ROTATED = "tab:red"
NAIVE = "tab:blue"
JACOBIAN = "tab:green"


def rule(title: str) -> None:
    print()
    print("=" * 82)
    print(title)
    print("=" * 82)


def sub(title: str) -> None:
    print()
    print(f"-- {title}")


def _equirect(name: str, size) -> np.ndarray:
    w, h = size
    return P.render_equirect(S.SIGNALS[name](), w, h)


def _cubemap(name: str, face: int) -> np.ndarray:
    return P.faces_to_grid(P.render_cubemap(S.SIGNALS[name](), face))


# --------------------------------------------------------------------------
# Section 1: anisotropic block geometry
# --------------------------------------------------------------------------


def scaling_sweep(heights=(128, 256, 512, 1024), names=("gradient", "perlin")):
    """Whole-frame gain against resolution. Shared by the table and the figure."""
    rows = []
    for name in names:
        sig = S.SIGNALS[name]()
        for hh in heights:
            frame = P.render_equirect(sig, 2 * hh, hh)
            common = dict(mode=TemporalMode.INTRA, projection=Projection.EQUIRECT)
            fx = roundtrip(frame, block_mode=BlockMode.FIXED, **common)
            an = roundtrip(frame, block_mode=BlockMode.ANISOTROPIC, **common)
            shapes = "+".join(sorted({f"{b.bh}x{b.bw}" for b in an.plan.bands if b.bh != b.bw}))
            rows.append(
                (name, hh, fx.compression_ratio, an.compression_ratio,
                 100.0 * (an.compression_ratio / fx.compression_ratio - 1.0), shapes)
            )
    return rows


def section_anisotropic(equirect_size, cubemap_face, n_frames: int, scaling: bool):
    rule("1. ANISOTROPIC BLOCK GEOMETRY (master path -- must stay bit-exact)")

    w, h = equirect_size
    print()
    print("  Block shapes come from the equirect footprint aspect  bw/bh = W / (2H sin(theta)),")
    print("  quantised to power-of-two shapes of constant area 64. Same block count, same")
    print("  coefficient count, zero side information -- the decoder recomputes the plan from")
    print("  the header. Only the shape changes, which is what makes the rate comparison fair.")
    print()
    print(plan_blocks(Projection.EQUIRECT, h, w).describe())

    sub("Ratio and bits/px, anisotropic bands vs fixed 8x8")
    print()
    header = (
        f"  {'content':26s} {'proj':9s} {'mode':10s} "
        f"{'fixed':>9s} {'aniso':>9s} {'gain':>8s} "
        f"{'fixed b/px':>11s} {'aniso b/px':>11s} {'exact':>10s}"
    )
    print(header)
    print("  " + "-" * (len(header) - 2))

    rows = []
    cases = [(f"{n} frame", _equirect(n, equirect_size), Projection.EQUIRECT, TemporalMode.INTRA)
             for n in FRAME_TYPES]
    cases += [(f"{n} frame", _cubemap(n, cubemap_face), Projection.CUBEMAP, TemporalMode.INTRA)
              for n in FRAME_TYPES]
    seq = Q.generate_equirect_sequence(
        Q.SequenceSpec(n_frames=n_frames, equirect_size=equirect_size)
    )
    cases.append((f"{n_frames}-frame sequence", seq, Projection.EQUIRECT, TemporalMode.DIFFERENCE))

    for label, data, projection, mode in cases:
        fixed = roundtrip(data, mode=mode, projection=projection, block_mode=BlockMode.FIXED)
        aniso = roundtrip(data, mode=mode, projection=projection, block_mode=BlockMode.ANISOTROPIC)
        # Belt and braces: verify the decode independently of roundtrip's own check.
        exact = np.array_equal(decode_frames(aniso.bitstream).reshape(data.shape), data)
        gain = 100.0 * (aniso.compression_ratio / fixed.compression_ratio - 1.0)
        rows.append((label, projection.name.lower(), fixed, aniso, gain))
        print(
            f"  {label:26s} {projection.name.lower():9s} {aniso.coding.name:10s} "
            f"{fixed.compression_ratio:8.2f}x {aniso.compression_ratio:8.2f}x {gain:+7.2f}% "
            f"{fixed.bits_per_sample:11.3f} {aniso.bits_per_sample:11.3f} "
            f"{'YES' if fixed.bit_exact and aniso.bit_exact and exact else 'NO':>10s}"
        )

    print()
    print("  Cubemap rows are identical by construction: the planner declines anisotropy there.")
    angle = cubemap_principal_angle(64)
    print(
        f"  Its stretch is bounded at {P.cubemap_pixel_aspect(64).max():.2f}:1, but the principal "
        f"axis rotates over [{angle.min():+.0f}, {angle.max():+.0f}] degrees across a face"
    )
    print(
        f"  (sd {angle.std():.0f} deg, {100 * np.mean(np.abs(angle) > 15):.0f}% of pixels more "
        "than 15 deg off the u axis), so an axis-aligned shape cannot track it."
    )

    scale_rows = []
    if scaling:
        sub("Does it scale? Equirect non-uniformity grows as 2H/pi, so the gain should too")
        print()
        print(f"  {'content':10s} {'size':>12s} {'fixed':>9s} {'aniso':>9s} {'gain':>8s}  shapes")
        print("  " + "-" * 62)
        scale_rows = scaling_sweep()
        for name, hh, fixed_ratio, aniso_ratio, gain, shapes in scale_rows:
            print(
                f"  {name:10s} {f'{2 * hh}x{hh}':>12s} {fixed_ratio:8.3f}x "
                f"{aniso_ratio:8.3f}x {gain:+7.2f}%  {shapes}"
            )

    return rows, scale_rows


# --------------------------------------------------------------------------
# Section 2: Jacobian-weighted bit allocation
# --------------------------------------------------------------------------


def allocation_sweep(equirect_size):
    """Flat vs Jacobian-weighted at every bit-width. Shared by the table and the figure."""
    w, h = equirect_size
    pixel_weights = P.equirect_pixel_solid_angle(w, h)
    results = {}
    for name in FRAME_TYPES:
        frame = _equirect(name, equirect_size)
        results[name] = []
        for bits in BIT_WIDTHS:
            alloc = jacobian_allocation(Projection.EQUIRECT, h, w, bits)
            flat = proxy_roundtrip(frame, bits=bits, rotate=False, weights=pixel_weights)
            jac = proxy_roundtrip(
                frame, bits=bits, rotate=False, weights=pixel_weights, allocation=alloc
            )
            results[name].append((bits, flat, jac))
    return results


def allocation_prediction(equirect_size):
    """Closed-form dB change, assuming every block has the same dynamic range."""
    w, h = equirect_size
    weights = block_solid_angles(Projection.EQUIRECT, h, w)
    gm = float(np.exp(np.mean(np.log(weights))))
    return (
        10 * np.log10(weights.mean() / gm),
        -10 * np.log10(gm * np.mean(1.0 / weights)),
        weights,
    )


def section_allocation(equirect_size):
    rule("2. JACOBIAN-WEIGHTED BIT ALLOCATION (proxy path, matched total budget)")

    w, h = equirect_size
    predicted_ws, predicted_psnr, block_weights = allocation_prediction(equirect_size)

    print()
    print("  b_i = b_mean + (1/2) log2( W_i / geomean(W) ), rounded to integers and nudged")
    print("  until the total matches the flat budget exactly. Purely geometric: no pixel is")
    print("  read, so the decoder derives the same widths and nothing is transmitted.")
    print()
    print("  WS-PSNR is the metric that matters here, and the reason has to be said out loud:")
    print("  the allocator minimises solid-angle-weighted error and WS-PSNR *is* solid-angle-")
    print("  weighted error, so a WS-PSNR gain is a consistency check, not a discovery. The")
    print("  informative number is what plain PSNR pays for it.")
    print()
    print("  Closed-form prediction, assuming every block has the same dynamic range:")
    print(f"    WS-PSNR  {predicted_ws:+.2f} dB   (10 log10 of mean(W)/geomean(W))")
    print(f"    PSNR     {predicted_psnr:+.2f} dB   (-10 log10 of geomean(W) * mean(1/W))")

    alloc4 = jacobian_allocation(Projection.EQUIRECT, h, w, 4)
    counts = np.bincount(alloc4.bits, minlength=13)
    spread = ", ".join(f"{b}b x{c}" for b, c in enumerate(counts) if c)
    print()
    print(f"  At a 4-bit mean: {alloc4}")
    print(f"    {spread}")

    sub("Jacobian-weighted vs flat allocation, identical total payload bits")
    print()
    header = (
        f"  {'content':10s} {'bits':>5s} {'PSNR flat':>10s} {'PSNR jac':>10s} {'dPSNR':>8s} "
        f"{'WS flat':>10s} {'WS jac':>10s} {'dWS':>8s} {'budget':>10s}"
    )
    print(header)
    print("  " + "-" * (len(header) - 2))

    results = allocation_sweep(equirect_size)
    for name in FRAME_TYPES:
        for bits, flat, jac in results[name]:
            matched = "matched" if flat.coded_bits == jac.coded_bits else "MISMATCH"
            print(
                f"  {name:10s} {bits:5d} {flat.error.psnr_db:10.2f} {jac.error.psnr_db:10.2f} "
                f"{jac.error.psnr_db - flat.error.psnr_db:+8.2f} "
                f"{flat.error.ws_psnr_db:10.2f} {jac.error.ws_psnr_db:10.2f} "
                f"{jac.error.ws_psnr_db - flat.error.ws_psnr_db:+8.2f} {matched:>10s}"
            )

    sub("Why the three contents disagree: how far each one breaks the equal-span assumption")
    print()
    print(f"  {'content':10s} {'corr(log W, log span)':>22s} {'polar span':>12s} {'equator span':>14s}")
    print("  " + "-" * 62)
    correlations = {}
    from codec360.proxy import image_to_vectors

    for name in FRAME_TYPES:
        frame = _equirect(name, equirect_size).astype(np.float64)
        vectors, _ = image_to_vectors(frame)
        centred = vectors - vectors.mean(axis=1, keepdims=True)
        span = centred.max(axis=1) - centred.min(axis=1)
        ok = span > 0
        corr = (
            float(np.corrcoef(np.log(block_weights[ok]), np.log(span[ok]))[0, 1])
            if ok.sum() > 2 else 0.0
        )
        across = w // 8
        correlations[name] = corr
        print(
            f"  {name:10s} {corr:+22.3f} {span[:across].mean():12.1f} "
            f"{span[len(span) // 2 - across:len(span) // 2 + across].mean():14.1f}"
        )
    print()
    print("  The allocator ignores content by design, so it earns more than the prediction when")
    print("  content happens to be flatter at the poles too, and less when it is not.")

    return results, (predicted_ws, predicted_psnr), block_weights, correlations


# --------------------------------------------------------------------------
# Section 3: Jacobian pre-warping
# --------------------------------------------------------------------------


def prewarp_sweep(equirect_size):
    """Pre-warped vs square blocks at every bit-width, plus the interpolation ceilings."""
    w, h = equirect_size
    pixel_weights = P.equirect_pixel_solid_angle(w, h)
    plan = plan_warp(Projection.EQUIRECT, h, w)

    ceilings = {}
    results = {}
    for name in FRAME_TYPES:
        frame = _equirect(name, equirect_size)
        floor = warp_noise_floor(frame.astype(np.float64), plan)
        ceilings[name] = 10 * np.log10(255.0**2 / floor) if floor > 0 else float("inf")
        results[name] = []
        for bits in BIT_WIDTHS:
            plain = proxy_roundtrip(frame, bits=bits, rotate=False, weights=pixel_weights)
            warped = proxy_roundtrip(
                frame, bits=bits, rotate=False, weights=pixel_weights, prewarp=plan
            )
            assert plain.coded_bits == warped.coded_bits, "rate must be matched"
            results[name].append((bits, plain, warped))
    return results, ceilings, plan


def section_prewarp(equirect_size):
    rule("3. JACOBIAN PRE-WARPING (proxy path ONLY -- it interpolates)")

    w, h = equirect_size
    results, ceilings, plan = prewarp_sweep(equirect_size)

    print()
    print("  Each row of each block is resampled horizontally so every row carries the same")
    print("  arc-length sample spacing as its block's centre row -- the inverse local Jacobian,")
    print("  applied along the one axis where it can be applied without changing the sample")
    print("  count. Scales run from {:.2f} to {:.2f}.".format(*plan.scale_range))
    print()
    print("  This cannot go in the master path. Linear interpolation is not injective, so the")
    print("  forward warp destroys information before the quantizer sees anything. Run with a")
    print("  flat allocation throughout, so this is not entangled with section 2.")

    sub("The ceiling: warp then unwarp with no quantization at all")
    print()
    print(f"  {'content':10s} {'noise-floor MSE':>17s} {'PSNR ceiling':>14s}")
    print("  " + "-" * 46)
    for name in FRAME_TYPES:
        floor = 255.0**2 / (10 ** (ceilings[name] / 10))
        print(f"  {name:10s} {floor:17.4f} {ceilings[name]:13.2f} dB")
    print()
    print("  The warped arm converges to those as the bit-width grows, and that single fact")
    print("  decides the experiment. It is an asymptote rather than a hard bound: a coarse")
    print("  quantizer can snap blurred samples back onto a small value alphabet and undo some")
    print("  of the blur, which is why the checkerboard sits a few tenths of a dB above its own")
    print("  floor at low rates. The effect is small and it disappears as rate rises.")

    sub("Pre-warped vs fixed square blocks, matched bit-width, flat allocation, no rotation")
    print()
    header = (
        f"  {'content':10s} {'bits':>5s} {'PSNR none':>10s} {'PSNR warp':>10s} {'dPSNR':>8s} "
        f"{'WS none':>10s} {'WS warp':>10s} {'dWS':>8s} {'vs ceiling':>11s}"
    )
    print(header)
    print("  " + "-" * (len(header) - 2))

    for name in FRAME_TYPES:
        for bits, plain, warped in results[name]:
            headroom = ceilings[name] - warped.error.psnr_db
            print(
                f"  {name:10s} {bits:5d} {plain.error.psnr_db:10.2f} {warped.error.psnr_db:10.2f} "
                f"{warped.error.psnr_db - plain.error.psnr_db:+8.2f} "
                f"{plain.error.ws_psnr_db:10.2f} {warped.error.ws_psnr_db:10.2f} "
                f"{warped.error.ws_psnr_db - plain.error.ws_psnr_db:+8.2f} {headroom:10.2f} dB"
            )

    print()
    print("  The 'vs ceiling' column is the whole story: once it reaches zero the pre-warped arm")
    print("  has stopped responding to bits entirely and is just reproducing its own blur.")

    return results, ceilings, plan


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------


def _save(fig, out_dir: Path, name: str, dpi: int) -> None:
    fig.tight_layout()
    path = out_dir / name
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  {path}  ({path.stat().st_size / 1024:.0f} KiB)")


def fig_anisotropic(out_dir: Path, dpi: int, scale_rows) -> None:
    """Where the shapes come from, where the bits move, and whether it scales."""
    w, h = FIGURE_SIZE
    plan = plan_blocks(Projection.EQUIRECT, h, w)
    fig, axes = plt.subplots(1, 4, figsize=(16.5, 4.2))

    theta = (np.arange(h) + 0.5) * np.pi / h
    ax = axes[0]
    ax.semilogy(np.degrees(theta), ideal_aspect_equirect(theta, h, w), color="k", lw=2,
                label=r"ideal  $W/(2H\sin\theta)$")
    chosen = np.concatenate([np.full(b.n_rows, b.aspect) for b in plan.bands])[:h]
    ax.semilogy(np.degrees(theta), chosen, color=ROTATED, lw=2, drawstyle="steps-mid",
                label="chosen (power-of-two, area 64)")
    ax.set_xlabel("colatitude (degrees)")
    ax.set_ylabel("block aspect  bw/bh")
    ax.set_title("(a) shapes track the footprint aspect\nin steps of 4x", fontsize=10)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7.5)

    # A north-polar crop: at full frame scale the 8-pixel grid is a grey wash and
    # the point of the panel -- that the tiles change shape -- is invisible.
    ax = axes[1]
    crop_rows, crop_cols = 64, 192
    frame = P.render_equirect(S.perlin_sphere(), w, h)
    ax.imshow(frame[:crop_rows, :crop_cols], cmap="gray", aspect="auto")
    for band in plan.bands:
        if band.row_start >= crop_rows:
            break
        stop = min(band.row_stop, crop_rows)
        for c in range(0, crop_cols + 1, band.bw):
            ax.plot([c - 0.5, c - 0.5], [band.row_start - 0.5, stop - 0.5],
                    color=ROTATED, lw=0.9)
        for r in range(band.row_start, stop + 1, band.bh):
            ax.plot([-0.5, crop_cols - 0.5], [r - 0.5, r - 0.5], color=ROTATED, lw=0.9)
        ax.text(2, (band.row_start + stop) / 2, f"{band.bh}x{band.bw}",
                color="yellow", fontsize=9, va="center", fontweight="bold")
    ax.set_xlim(-0.5, crop_cols - 0.5)
    ax.set_ylim(crop_rows - 0.5, -0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(f"(b) the tiling, north-polar crop\n(top {crop_rows} rows x {crop_cols} cols)",
                 fontsize=10)

    ax = axes[2]
    bands = list(plan.bands)
    # Bits actually spent per band, from the model's own entropy, fixed vs planned.
    from codec360.lossless import entropy
    from codec360.lossless.codec import (
        _build_contexts, _resolve_plan, _significant_mask, _skip_flags,
    )
    from codec360.lossless.reversible_transform import pad_to_plan, transform_plan

    def band_bits(image, plan_, r0, r1):
        stack = np.stack([transform_plan(pad_to_plan(image.astype(np.int64), plan_)[0], plan_)])
        ctx, n_ctx = _build_contexts(plan_, 1, TemporalMode.INTRA)
        keep = _significant_mask(_skip_flags(stack, plan_), plan_, 1)
        sl = (slice(None), slice(r0, r1), slice(None))
        values = stack[sl].reshape(-1)
        mask = keep[sl].reshape(-1)
        contexts = ctx.reshape(1, plan_.height, plan_.width)[sl].reshape(-1)
        return entropy.estimate_entropy_bits(values[mask], contexts[mask], n_ctx)

    fixed_plan = _resolve_plan(Projection.EQUIRECT, BlockMode.FIXED, 8, h, w)
    gradient = P.render_equirect(S.gradient_sphere(), w, h)
    labels, deltas, shares = [], [], []
    total = sum(band_bits(gradient, plan, b.row_start, b.row_stop) for b in bands)
    for band in bands:
        a = band_bits(gradient, plan, band.row_start, band.row_stop)
        f = band_bits(gradient, fixed_plan, band.row_start, band.row_stop)
        labels.append(f"{band.row_start}-{band.row_stop - 1}\n{band.bh}x{band.bw}")
        deltas.append(100.0 * (a / f - 1.0) if f > 0 else 0.0)
        shares.append(100.0 * a / total)
    colours = [JACOBIAN if d < -0.5 else "tab:gray" for d in deltas]
    ax.bar(range(len(bands)), deltas, color=colours)
    for i, (d, s) in enumerate(zip(deltas, shares)):
        ax.text(i, d - 1.2 if d < -0.5 else 0.6, f"{d:+.0f}%\n({s:.1f}% of bits)",
                ha="center", va="top" if d < -0.5 else "bottom", fontsize=7)
    ax.axhline(0, color="k", lw=1)
    ax.set_xticks(range(len(bands)))
    ax.set_xticklabels(labels, fontsize=6.5)
    ax.set_ylabel("change in coded bits vs fixed 8x8")
    ax.set_ylim(min(deltas) * 1.55 - 2, 12)
    ax.set_title("(c) gradient frame: the gain is real\nbut sits where the bits are not",
                 fontsize=10)
    ax.grid(alpha=0.3, axis="y")

    ax = axes[3]
    for name, colour in (("gradient", ROTATED), ("perlin", NAIVE)):
        pts = [(hh, g) for n, hh, _, _, g, _ in scale_rows if n == name]
        ax.semilogx([p[0] for p in pts], [p[1] for p in pts], "o-",
                    color=colour, lw=2, label=name, base=2)
    ax.axhline(0, color="k", lw=1)
    ax.set_xlabel("frame height H (equirect, W = 2H)")
    ax.set_ylabel("whole-frame ratio gain (%)")
    ax.set_title("(d) grows with resolution, because\nequirect distortion does too", fontsize=10)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)

    fig.suptitle(
        "Anisotropic block geometry: bit-exact, free of side information, and worth "
        "1-4% -- concentrated in the polar bands that hold ~1% of the bits",
        fontsize=11,
    )
    _save(fig, out_dir, "09_anisotropic_blocks.png", dpi)


def fig_allocation(out_dir: Path, dpi: int, results) -> None:
    """The allocation, and the PSNR-for-WS-PSNR trade it buys."""
    w, h = FIGURE_SIZE
    fig, axes = plt.subplots(1, 4, figsize=(16.5, 4.2))
    predicted_ws, predicted_psnr, _ = allocation_prediction(FIGURE_SIZE)

    alloc = jacobian_allocation(Projection.EQUIRECT, h, w, 4)
    ax = axes[0]
    im = ax.imshow(alloc.bits.reshape(h // 8, w // 8), cmap="viridis", aspect="auto")
    ax.set_title("(a) bits per block at a 4-bit mean\n(same total as flat, to the bit)",
                 fontsize=10)
    ax.set_xticks([])
    ax.set_ylabel("block row (pole to pole)")
    fig.colorbar(im, ax=ax, fraction=0.046, label="bits")

    ax = axes[1]
    weights = alloc.weights
    ideal = 4 + 0.5 * np.log2(weights / np.exp(np.mean(np.log(weights))))
    order = np.argsort(weights)
    ax.plot(weights[order], ideal[order], color="k", lw=2, label="continuous optimum")
    ax.plot(weights[order], alloc.bits[order], ".", color=JACOBIAN, ms=2,
            label="integer, budget-matched")
    ax.set_xscale("log")
    ax.set_xlabel("block solid angle (sr)")
    ax.set_ylabel("bits")
    ax.set_title(r"(b) $b_i = \bar{b} + \frac{1}{2}\log_2(W_i/\mathrm{gm}(W))$", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    for ax, metric, title in (
        (axes[2], "psnr", "(c) plain PSNR: the allocator pays"),
        (axes[3], "ws", "(d) WS-PSNR: the allocator collects"),
    ):
        for name, colour in (("gradient", ROTATED), ("perlin", NAIVE)):
            bits = [b for b, _, _ in results[name]]
            flat = [(f.error.psnr_db if metric == "psnr" else f.error.ws_psnr_db)
                    for _, f, _ in results[name]]
            jac = [(j.error.psnr_db if metric == "psnr" else j.error.ws_psnr_db)
                   for _, _, j in results[name]]
            ax.plot(bits, np.array(jac) - np.array(flat), "o-", color=colour, lw=2, label=name)
        ax.axhline(0, color="k", lw=1)
        ax.axhline(predicted_psnr if metric == "psnr" else predicted_ws,
                   color="k", ls=":", lw=1.4,
                   label=f"predicted {(predicted_psnr if metric == 'psnr' else predicted_ws):+.2f} dB")
        ax.set_xlabel("mean bits per dimension")
        ax.set_ylabel("dB, Jacobian minus flat")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle(
        "Jacobian-weighted allocation at a matched budget. It optimises exactly what WS-PSNR "
        "measures, so panel (d) is a consistency check;\npanel (c) is the price, and on Perlin "
        "both land on the closed-form prediction.",
        fontsize=11,
    )
    _save(fig, out_dir, "10_jacobian_allocation.png", dpi)


def fig_prewarp(out_dir: Path, dpi: int, results, ceilings, plan) -> None:
    """The warp, its noise floor, and the ceiling collision."""
    w, h = FIGURE_SIZE
    fig, axes = plt.subplots(1, 4, figsize=(16.5, 4.2))

    ax = axes[0]
    for row_in_block in range(8):
        ax.plot(plan.scales[:, row_in_block], np.arange(plan.scales.shape[0]),
                lw=1.4, label=f"row {row_in_block}" if row_in_block in (0, 7) else None)
    ax.axvline(1.0, color="k", ls=":", lw=1.4)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xticks([0.5, 1, 2, 4, 8])
    ax.set_xticklabels(["0.5x", "1x", "2x", "4x", "8x"])
    ax.minorticks_off()
    ax.set_xlabel("horizontal resample scale")
    ax.set_ylabel("block row (pole to pole)")
    ax.set_title("(a) the warp: rows within a block\nrescaled to a common arc spacing",
                 fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    from codec360.proxy import apply_warp, invert_warp

    frame = P.render_equirect(S.checker_sphere(), w, h).astype(np.float64)
    rows, cols = 24, 96
    strip = frame[:rows, :cols]
    back = invert_warp(apply_warp(frame, plan), plan)[:rows, :cols]
    ax = axes[1]
    ax.imshow(np.vstack([strip, np.full((3, cols), 128.0), back]), cmap="gray",
              aspect="auto", interpolation="nearest", vmin=0, vmax=255)
    ax.axhline(rows + 1, color=ROTATED, lw=2)
    ax.text(2, 2, "original", color=ROTATED, fontsize=9, va="top", fontweight="bold")
    ax.text(2, rows + 5, "warped and unwarped", color=ROTATED, fontsize=9, va="top",
            fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(f"(b) polar checkerboard, top {rows} rows\nthe resample has eaten the signal",
                 fontsize=10)

    ax = axes[2]
    names = list(ceilings)
    values = [ceilings[n] for n in names]
    bars = ax.bar(names, values, color=[ROTATED, "tab:gray", NAIVE], width=0.55)
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f} dB",
                ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_ylabel("PSNR ceiling (dB)")
    ax.set_ylim(0, max(values) * 1.22)
    ax.set_title("(c) noise floor with NO quantization\nthe warp's price of admission",
                 fontsize=10)
    ax.grid(alpha=0.3, axis="y")

    ax = axes[3]
    for name, colour in (("gradient", ROTATED), ("perlin", NAIVE)):
        bits = [b for b, _, _ in results[name]]
        ax.plot(bits, [p.error.psnr_db for _, p, _ in results[name]], "s--",
                color=colour, lw=2, label=f"{name}, no warp")
        ax.plot(bits, [x.error.psnr_db for _, _, x in results[name]], "o-",
                color=colour, lw=2, label=f"{name}, pre-warped")
        ax.axhline(ceilings[name], color=colour, ls=":", lw=1.3)
    ax.set_xlabel("bits per dimension")
    ax.set_ylabel("PSNR (dB)")
    ax.set_title("(d) the warped arms flatten onto their\nown ceilings (dotted) and stop",
                 fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5)

    fig.suptitle(
        "Jacobian pre-warping: a fixed interpolation cost paid up front for a compaction gain "
        "that never arrives.\nWorth at most +0.3 dB below 4 bits, and -14 dB above it.",
        fontsize=11,
    )
    _save(fig, out_dir, "11_jacobian_prewarp.png", dpi)


# --------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "out_jacobian")
    ap.add_argument("--figures", action="store_true", help="also write docs/figures/09-11")
    ap.add_argument("--figure-dir", type=Path, default=ROOT / "docs" / "figures")
    ap.add_argument("--dpi", type=int, default=110)
    ap.add_argument("--quick", action="store_true", help="small sizes, skip the scaling sweep")
    args = ap.parse_args()

    equirect = (256, 128) if args.quick else (512, 256)
    face = 64 if args.quick else 128
    n_frames = 8 if args.quick else 48

    print("codec-360 -- Jacobian-aware geometry and rate allocation")
    print(f"equirect {equirect[0]}x{equirect[1]}, cubemap 6x{face}^2, {n_frames}-frame sequence")

    _, scale_rows = section_anisotropic(equirect, face, n_frames, scaling=not args.quick)
    alloc_results, _, _, _ = section_allocation(equirect)
    warp_results, ceilings, warp_plan = section_prewarp(equirect)

    if args.figures:
        rule("FIGURES")
        args.figure_dir.mkdir(parents=True, exist_ok=True)
        if equirect != FIGURE_SIZE:
            # Committed figures are always at the canonical size, so that what is
            # in the docs does not depend on how the script happened to be run.
            print(f"\n  recomputing at {FIGURE_SIZE[0]}x{FIGURE_SIZE[1]} for the figures")
            alloc_results = allocation_sweep(FIGURE_SIZE)
            warp_results, ceilings, warp_plan = prewarp_sweep(FIGURE_SIZE)
        if not scale_rows:
            scale_rows = scaling_sweep()
        print()
        fig_anisotropic(args.figure_dir, args.dpi, scale_rows)
        fig_allocation(args.figure_dir, args.dpi, alloc_results)
        fig_prewarp(args.figure_dir, args.dpi, warp_results, ceilings, warp_plan)

    args.out.mkdir(parents=True, exist_ok=True)
    rule("DONE")
    print()
    print("  Summary: anisotropic blocks ship (small, free, bit-exact). Jacobian allocation is")
    print("  a real WS-PSNR/PSNR trade to be made deliberately. Pre-warping does not ship.")
    print("  Full write-up in JACOBIAN_EXPERIMENTS.md.")


if __name__ == "__main__":
    main()
