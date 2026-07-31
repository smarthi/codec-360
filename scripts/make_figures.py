#!/usr/bin/env python3
"""Generate the explanatory figures embedded in ALGORITHM.md and README.md.

These are deliberately *not* the same plots as ``run_report.py``. That script
plots results -- PSNR curves and rate-distortion points. This one draws the
mechanism: what the transform does to a block, what the rotation does to a
vector, why the skip flag exists, and where the sampling density actually goes.
A reader who has the mechanism can predict the results; a reader who only has
the results has to take them on trust.

Everything is computed from the real codebase on real synthetic content, with
fixed seeds. Nothing here is illustrative-only.

    python scripts/make_figures.py [--out docs/figures] [--dpi 110]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm, TwoSlopeNorm

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from codec360 import projections as P
from codec360 import sequence as Q
from codec360 import spherical as S
from codec360.lossless import CodingMode, TemporalMode, roundtrip
from codec360.lossless.reversible_transform import (
    coefficient_levels,
    pad_to_blocks,
    transform_blocks,
)
from codec360.metrics import incoherence
from codec360.proxy import proxy_roundtrip
from codec360.proxy.analysis import gaussian_incoherence, sparsity_sweep
from codec360.proxy.codec import DEFAULT_SEED, image_to_vectors, quantize_vectors
from codec360.proxy.hadamard import randomised_rotation

ROTATED = "tab:red"
NAIVE = "tab:blue"
EQUIRECT = (512, 256)
FACE = 128
SIGNALS = {
    "gradient": S.gradient_sphere,
    "checker": S.checker_sphere,
    "perlin": S.perlin_sphere,
}


def _save(fig, out_dir: Path, name: str, dpi: int) -> Path:
    fig.tight_layout()
    path = out_dir / name
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    size_kb = path.stat().st_size / 1024
    print(f"  {path}  ({size_kb:.0f} KiB)")
    return path


# --------------------------------------------------------------------------
# 1. What the harness produces
# --------------------------------------------------------------------------

def fig_signals(out_dir: Path, dpi: int) -> None:
    """The three synthetic signals, in both projections."""
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 5.6))
    w, h = EQUIRECT
    for c, (name, make) in enumerate(SIGNALS.items()):
        signal = make()
        axes[0][c].imshow(P.render_equirect(signal, w, h), cmap="viridis", aspect="auto")
        axes[0][c].set_title(f"{name} — equirect {w}x{h}", fontsize=10)
        axes[0][c].set_xlabel("longitude", fontsize=8)
        axes[0][c].set_ylabel("colatitude", fontsize=8)

        grid = P.faces_to_grid(P.render_cubemap(signal, FACE))
        axes[1][c].imshow(grid, cmap="viridis", aspect="auto")
        axes[1][c].set_title(f"{name} — cubemap 6x{FACE}² (3x2 grid)", fontsize=10)
        for k in range(1, 3):
            axes[1][c].axvline(k * FACE - 0.5, color="w", lw=1.2)
        axes[1][c].axhline(FACE - 0.5, color="w", lw=1.2)

    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(
        "Synthetic content: signals are functions of direction, sampled at each "
        "projection's own pixel centres (no resampling loss)",
        fontsize=11,
    )
    _save(fig, out_dir, "01_signals_and_projections.png", dpi)


# --------------------------------------------------------------------------
# 2. Where the samples go
# --------------------------------------------------------------------------

def fig_sampling_density(out_dir: Path, dpi: int) -> None:
    """Exact per-pixel solid angle, and how non-uniformity scales."""
    fig = plt.figure(figsize=(13.5, 7.2))
    gs = fig.add_gridspec(2, 3, hspace=0.38, wspace=0.42)
    w, h = EQUIRECT

    omega_e = P.equirect_pixel_solid_angle(w, h)
    ax = fig.add_subplot(gs[0, 0])
    im = ax.imshow(1.0 / omega_e, cmap="magma", norm=LogNorm(), aspect="auto")
    ax.set_title(f"equirect sampling density\n(samples/sr, log scale)", fontsize=10)
    ax.set_xlabel("longitude")
    ax.set_ylabel("colatitude (pole → pole)")
    ax.set_xticks([])
    fig.colorbar(im, ax=ax, fraction=0.046)

    omega_c = P.cubemap_pixel_solid_angle(FACE)
    ax = fig.add_subplot(gs[0, 1])
    im = ax.imshow(1.0 / P.faces_to_grid(omega_c), cmap="magma", aspect="auto")
    ax.set_title("cubemap sampling density\n(same units, linear scale)", fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.colorbar(im, ax=ax, fraction=0.046)

    ax = fig.add_subplot(gs[0, 2])
    theta = (np.arange(h) + 0.5) * np.pi / h
    ax.semilogy(np.degrees(theta), 1.0 / omega_e[:, 0], color=ROTATED, lw=2, label="measured")
    ax.semilogy(
        np.degrees(theta),
        (1.0 / omega_e[:, 0]).min() / np.sin(theta),
        "k:",
        lw=1.4,
        label=r"$\propto 1/\sin\theta$",
    )
    ax.set_title("equirect density vs colatitude", fontsize=10)
    ax.set_xlabel("colatitude (degrees)")
    ax.set_ylabel("samples / steradian")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    ax = fig.add_subplot(gs[1, :2])
    sizes = np.array([32, 64, 128, 256, 512, 1024, 2048])
    eq, cm = [], []
    for s in sizes:
        oe = P.equirect_pixel_solid_angle(2 * s, s)
        eq.append(oe.max() / oe.min())
        oc = P.cubemap_pixel_solid_angle(min(int(s), 512))
        cm.append(oc.max() / oc.min())
    ax.loglog(sizes, eq, "o-", color=ROTATED, lw=2, label="equirect (H)")
    ax.loglog(sizes, 2 * sizes / np.pi, "k:", lw=1.4, label=r"$2H/\pi$")
    ax.loglog(sizes, cm, "s-", color=NAIVE, lw=2, label="cubemap (N)")
    ax.axhline(3 * np.sqrt(3), color=NAIVE, ls=":", lw=1.4, label=r"$3\sqrt{3}=5.196$")
    ax.set_title(
        "Non-uniformity (max/min density) vs resolution: equirect grows without bound, "
        "cubemap is capped",
        fontsize=10,
    )
    ax.set_xlabel("resolution parameter")
    ax.set_ylabel("max / min density")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)

    ax = fig.add_subplot(gs[1, 2])
    overhead_e = [s * np.sin(np.pi / (2 * s)) for s in sizes]
    ax.semilogx(sizes, overhead_e, "o-", color=ROTATED, lw=2, label="equirect")
    ax.axhline(np.pi / 2, color=ROTATED, ls=":", lw=1.4, label=r"$\pi/2=1.571$")
    ax.axhline(6 / np.pi, color=NAIVE, ls="-", lw=2, label=r"cubemap $=6/\pi=1.910$")
    ax.set_ylim(1.4, 2.05)
    ax.set_title("samples vs ideal at matched\nworst-case density", fontsize=10)
    ax.set_xlabel("resolution parameter")
    ax.set_ylabel("x information-theoretic ideal")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="center right")

    fig.suptitle(
        "Sampling density from exact closed-form solid angles (verified to sum to 4π). "
        "Cubemap buys bounded non-uniformity at the cost of 21.6% more samples.",
        fontsize=11,
    )
    _save(fig, out_dir, "02_sampling_density.png", dpi)


# --------------------------------------------------------------------------
# 3. What the reversible transform does
# --------------------------------------------------------------------------

def fig_lossless_transform(out_dir: Path, dpi: int) -> None:
    """One block through the integer WHT, and why contexts are per subband level."""
    block = 8
    frame = P.render_equirect(S.perlin_sphere(), *EQUIRECT)
    padded, _ = pad_to_blocks(frame, block)
    coeffs = transform_blocks(padded, block)

    by, bx = 12, 20
    tile = padded[by * block : (by + 1) * block, bx * block : (bx + 1) * block]
    ctile = coeffs[by * block : (by + 1) * block, bx * block : (bx + 1) * block]
    levels = coefficient_levels(block)

    fig, axes = plt.subplots(1, 4, figsize=(15, 4.0))

    def annotate(ax, data, fmt="{:d}", thresh=None):
        vmax = np.abs(data).max() or 1
        for (i, j), v in np.ndenumerate(data):
            shade = abs(v) / vmax if thresh is None else abs(v) / thresh
            ax.text(
                j, i, fmt.format(int(v)),
                ha="center", va="center", fontsize=7.5,
                color="white" if shade > 0.55 else "black",
            )

    axes[0].imshow(tile, cmap="viridis")
    annotate(axes[0], tile)
    axes[0].set_title("(a) one 8x8 pixel block\n(uint8 samples)", fontsize=10)

    lim = np.abs(ctile).max()
    axes[1].imshow(ctile, cmap="coolwarm", norm=TwoSlopeNorm(0, -lim, lim))
    annotate(axes[1], ctile, thresh=lim)
    axes[1].set_title(
        "(b) integer WHT coefficients\nenergy compacted to the top-left", fontsize=10
    )

    axes[2].imshow(levels, cmap="Set2")
    annotate(axes[2], levels)
    axes[2].set_title(
        "(c) subband level = entropy context\n(never transmitted; a function of geometry)",
        fontsize=10,
    )

    for ax in axes[:3]:
        ax.set_xticks([])
        ax.set_yticks([])

    tiled = np.tile(levels, (coeffs.shape[0] // block, coeffs.shape[1] // block))
    ax = axes[3]
    for lvl in range(int(levels.max()) + 1):
        vals = np.abs(coeffs[tiled == lvl])
        vals = vals[vals > 0]
        ax.hist(
            np.log2(vals), bins=60, histtype="step", lw=1.8,
            label=f"level {lvl}  (n={(tiled == lvl).sum() // 1000}k)",
            density=True,
        )
    ax.set_title(
        "(d) magnitude distribution per level\nwhy one probability table each", fontsize=10
    )
    ax.set_xlabel(r"$\log_2$ |coefficient|")
    ax.set_ylabel("density")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)

    fig.suptitle(
        "Master path spatial stage: lifting Walsh-Hadamard is an exact integer bijection "
        "(no rounding loss anywhere)",
        fontsize=11,
    )
    _save(fig, out_dir, "03_lossless_transform.png", dpi)


# --------------------------------------------------------------------------
# 4. Temporal redundancy and the skip flag
# --------------------------------------------------------------------------

def fig_lossless_temporal(out_dir: Path, dpi: int) -> None:
    """Why differencing plus a skip flag is most of the master path's ratio."""
    block = 8
    spec = Q.SequenceSpec(n_frames=8, equirect_size=EQUIRECT)
    seq = Q.generate_equirect_sequence(spec).astype(np.int64)
    t = 4
    diff = seq[t] - seq[t - 1]

    padded, _ = pad_to_blocks(diff, block)
    coeffs = transform_blocks(padded, block)
    grid = coeffs.reshape(
        coeffs.shape[0] // block, block, coeffs.shape[1] // block, block
    ).transpose(0, 2, 1, 3)
    significant = np.any(grid != 0, axis=(2, 3))

    fig, axes = plt.subplots(1, 4, figsize=(15, 3.4))

    axes[0].imshow(seq[t], cmap="viridis", aspect="auto")
    axes[0].set_title(f"(a) frame {t}", fontsize=10)

    lim = max(np.abs(diff).max(), 1)
    axes[1].imshow(diff, cmap="coolwarm", norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    axes[1].set_title(
        f"(b) temporal residual (frame {t} − {t-1})\nnonzero on {100*np.mean(diff!=0):.1f}% of pixels",
        fontsize=10,
    )

    axes[2].imshow(significant, cmap="gray_r", aspect="auto", interpolation="nearest")
    axes[2].set_title(
        f"(c) block skip flags\n{100*significant.mean():.1f}% of blocks coded, rest cost 1 flag",
        fontsize=10,
    )

    for ax in axes[:3]:
        ax.set_xticks([])
        ax.set_yticks([])

    seq48 = Q.generate_equirect_sequence(
        Q.SequenceSpec(n_frames=48, equirect_size=EQUIRECT)
    )
    intra = roundtrip(seq48, mode=TemporalMode.INTRA)
    diff_r = roundtrip(seq48, mode=TemporalMode.DIFFERENCE)
    ax = axes[3]
    names = ["intra\n(no temporal)", "differenced\n+ skip flags"]
    vals = [intra.compression_ratio, diff_r.compression_ratio]
    bars = ax.bar(names, vals, color=[NAIVE, ROTATED], width=0.55)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}x",
                ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_ylabel("compression ratio")
    ax.set_ylim(0, max(vals) * 1.25)
    ax.set_title(
        f"(d) 48-frame sequence\ntemporal stage is worth {vals[1]/vals[0]:.0f}x", fontsize=10
    )
    ax.grid(alpha=0.3, axis="y")

    fig.suptitle(
        "Master path temporal stage: on 60fps content most residual blocks are identically "
        "zero, and saying so cheaply is worth 1.46x on its own",
        fontsize=11,
    )
    _save(fig, out_dir, "04_lossless_temporal.png", dpi)


# --------------------------------------------------------------------------
# 5. Why three coding modes exist
# --------------------------------------------------------------------------

def fig_lossless_modes(out_dir: Path, dpi: int) -> None:
    """The transform inflates near-Nyquist content; the mode race catches it."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    modes = ["TRANSFORM", "BYPASS", "STORED"]
    colours = {"TRANSFORM": "tab:purple", "BYPASS": "tab:green", "STORED": "tab:gray"}

    width = 0.26
    xs = np.arange(len(SIGNALS))
    chosen = {}
    for i, mode in enumerate(modes):
        sizes = []
        for name, make in SIGNALS.items():
            frame = P.render_equirect(make(), *EQUIRECT)
            r = roundtrip(frame)
            chosen[name] = (r.coding.name, r.raw_bytes)
            sizes.append(r.mode_sizes.get(mode, np.nan) / 1024)
        bars = axes[0].bar(xs + (i - 1) * width, sizes, width, label=mode, color=colours[mode])
        for b, v in zip(bars, sizes):
            axes[0].text(b.get_x() + b.get_width() / 2, v, f"{v:.0f}",
                         ha="center", va="bottom", fontsize=7)

    raw_kib = next(iter(chosen.values()))[1] / 1024
    axes[0].axhline(raw_kib, color="k", ls="--", lw=1.3, label=f"raw input ({raw_kib:.0f} KiB)")
    axes[0].set_xticks(xs)
    axes[0].set_xticklabels(
        [f"{n}\nchosen: {chosen[n][0]}" for n in SIGNALS], fontsize=9
    )
    axes[0].set_ylabel("coded size (KiB)")
    axes[0].set_title(
        "Every mode tried, smallest kept. On the checkerboard the\n"
        "transform inflates a 2-symbol image 3.5x over BYPASS.",
        fontsize=10,
    )
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3, axis="y")

    ax = axes[1]
    frame = P.render_equirect(S.checker_sphere(), *EQUIRECT)
    padded, _ = pad_to_blocks(frame, 8)
    coeffs = transform_blocks(padded, 8)
    ax.hist(padded.ravel(), bins=64, alpha=0.75, label="pixel values (2 symbols)",
            color=NAIVE, density=True)
    ax.hist(coeffs.ravel(), bins=64, alpha=0.6, label="WHT coefficients (spread wide)",
            color=ROTATED, density=True)
    ax.set_yscale("log")
    ax.set_xlabel("value")
    ax.set_ylabel("density (log)")
    ax.set_title(
        "Why: the checkerboard has a 2-value alphabet the transform\n"
        "converts into wide-magnitude coefficients.",
        fontsize=10,
    )
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    fig.suptitle(
        "Master path mode selection: the STORED ceiling is what makes "
        "'never expands the input' a guarantee rather than an observation",
        fontsize=11,
    )
    _save(fig, out_dir, "05_lossless_modes.png", dpi)


# --------------------------------------------------------------------------
# 6. What the rotation actually does
# --------------------------------------------------------------------------

def fig_rotation_mechanism(out_dir: Path, dpi: int) -> None:
    """The central mechanism: rotation flattens spikes, and flat input has none."""
    rng = np.random.default_rng(3)
    n = 64

    spiky = 0.02 * rng.normal(size=n)
    spiky[np.array([9, 40])] = [1.0, -0.75]
    frame = P.render_equirect(S.perlin_sphere(), *EQUIRECT)
    vectors, _ = image_to_vectors(frame.astype(np.float64))
    flat = vectors[1500] - vectors[1500].mean()

    fig, axes = plt.subplots(2, 3, figsize=(14.5, 7.0))

    for row, (vec, label) in enumerate(
        ((spiky, "spiky vector (2 spikes over a noise floor)"),
         (flat, "real DC-removed 8x8 pixel block")),
    ):
        rot = randomised_rotation(vec[None, :], seed=DEFAULT_SEED)[0]
        mu_b = float(incoherence(vec[None, :])[0])
        mu_a = float(incoherence(rot[None, :])[0])

        for col, (data, name, mu, colour) in enumerate(
            ((vec, "before rotation", mu_b, NAIVE), (rot, "after H·D rotation", mu_a, ROTATED))
        ):
            ax = axes[row][col]
            ax.stem(data, linefmt=colour, markerfmt=" ", basefmt="k-")
            span = data.max() - data.min()
            ax.axhline(data.max(), color="k", ls="--", lw=1)
            ax.axhline(data.min(), color="k", ls="--", lw=1)
            ax.fill_between([0, n - 1], data.min(), data.max(), color="k", alpha=0.05)
            ax.set_title(
                f"{name}\nincoherence μ = {mu:.2f},  quantizer span = {span:.2f}",
                fontsize=9.5,
            )
            ax.set_xlabel("coefficient index")
            ax.set_xlim(-1, n)
            ax.grid(alpha=0.3)
        axes[row][0].set_ylabel(f"{label}\n\nvalue", fontsize=9)

        ax = axes[row][2]
        bits = np.arange(2, 9)
        for data, name, colour in ((vec, "naive", NAIVE), (rot, "rotated", ROTATED)):
            span = data.max() - data.min()
            mse = (span / (2.0**bits - 1)) ** 2 / 12
            ax.semilogy(bits, mse, "o-", color=colour, label=name, lw=2)
        ax.set_title(
            "predicted MSE = δ²/12\n"
            + ("rotation wins here" if mu_b > mu_a else "rotation loses here"),
            fontsize=9.5,
        )
        ax.set_xlabel("bits per dimension")
        ax.set_ylabel("MSE")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8)

    fig.suptitle(
        "The rotation is a variance-reduction device, not a compaction device: it replaces the "
        "input's incoherence with a fixed ~2.6,\nwhich helps only if the input was spikier than that",
        fontsize=11,
    )
    _save(fig, out_dir, "06_rotation_mechanism.png", dpi)


# --------------------------------------------------------------------------
# 7. The falsifiable prediction and its crossover
# --------------------------------------------------------------------------

def fig_rotation_crossover(out_dir: Path, dpi: int) -> None:
    """Gain vs incoherence, with the zero crossing at the Gaussian fixed point."""
    n = 64
    fixed_point = gaussian_incoherence(n)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))

    styles = {"per_block": ("o-", ROTATED), "per_block_norm": ("s-", "tab:green")}
    for mode, (style, colour) in styles.items():
        pts = sparsity_sweep(n=n, bits=4, range_mode=mode)
        axes[0].plot(
            [p.incoherence for p in pts], [p.gain_db for p in pts],
            style, color=colour, lw=2, label=mode,
        )
        for p in pts:
            axes[0].annotate(p.label, (p.incoherence, p.gain_db), fontsize=6.5,
                             textcoords="offset points", xytext=(4, 4))
    axes[0].axhline(0, color="k", lw=1)
    axes[0].axvline(fixed_point, color="k", ls=":", lw=1.4)
    axes[0].annotate(
        f"rotation's own fixed point\nμ={fixed_point:.2f} (Gaussian).\n"
        "The gain curve crosses zero\nhere, as predicted.",
        xy=(fixed_point, 0.0), xytext=(0.16, 0.62), textcoords="axes fraction",
        fontsize=8, ha="left",
        arrowprops=dict(arrowstyle="->", lw=1, color="k"),
    )
    axes[0].set_xlabel("incoherence of the input, μ")
    axes[0].set_ylabel("rotation gain (dB)   positive = rotation wins")
    axes[0].set_title("(a) the prediction: gain crosses zero\nexactly at the fixed point", fontsize=10)
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)

    # A CDF rather than a histogram: the checkerboard's incoherence is so
    # concentrated that its density spike flattens every other curve to nothing,
    # and the question this panel answers is a cumulative one anyway -- what
    # fraction of blocks sit below the point where the rotation starts to hurt?
    ax = axes[1]
    for name, make in SIGNALS.items():
        vectors, _ = image_to_vectors(
            P.render_equirect(make(), *EQUIRECT).astype(np.float64)
        )
        centred = vectors - vectors.mean(axis=1, keepdims=True)
        mu = np.sort(incoherence(centred))
        mu = mu[np.isfinite(mu)]
        frac = np.arange(1, mu.size + 1) / mu.size
        below = float((mu < fixed_point).mean())
        ax.plot(mu, 100 * frac, lw=2, label=f"{name} — {100*below:.0f}% below")
    ax.axvline(fixed_point, color="k", ls=":", lw=1.6)
    ax.annotate(
        f"rotation moves every block to μ≈{fixed_point:.1f}\n"
        "→ blocks left of this line get worse",
        xy=(0.30, 0.42), xycoords="axes fraction", fontsize=8,
    )
    ax.axvline(np.sqrt(n), color="tab:gray", ls="--", lw=1.2)
    ax.annotate(r"$\sqrt{n}=8$" + " (one-hot)", xy=(0.90, 0.12),
                xycoords="axes fraction", fontsize=8, ha="right")
    ax.set_xlabel("incoherence of DC-removed 8x8 pixel blocks")
    ax.set_ylabel("% of blocks below")
    ax.set_title("(b) but real pixel blocks are already flatter\nthan the fixed point", fontsize=10)
    ax.set_xlim(0.8, 8.4)
    ax.set_ylim(0, 103)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")

    ax = axes[2]
    bits = (2, 3, 4, 6, 8)
    frame = P.render_equirect(S.perlin_sphere(), *EQUIRECT)
    for rotate, style, colour, label in (
        (True, "o-", ROTATED, "Hadamard-rotated"),
        (False, "s--", NAIVE, "naive (no rotation)"),
    ):
        psnr = [proxy_roundtrip(frame, bits=b, rotate=rotate).error.psnr_db for b in bits]
        ax.plot(bits, psnr, style, color=colour, lw=2, label=label)
    ax.axhline(40, color="k", ls=":", lw=1.2, label="40 dB rule of thumb")
    ax.set_xlabel("bits per dimension")
    ax.set_ylabel("PSNR (dB)")
    ax.set_title("(c) so on Perlin imagery the rotation\nloses ~1.4 dB at every bit-width", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    fig.suptitle(
        "The headline negative result, and the falsifiable prediction that explains it",
        fontsize=11,
    )
    _save(fig, out_dir, "07_rotation_crossover.png", dpi)


# --------------------------------------------------------------------------
# 8. What the two error profiles actually look like
# --------------------------------------------------------------------------

def fig_error_maps(out_dir: Path, dpi: int) -> None:
    """The L2-vs-Linf distinction, visible rather than asserted."""
    frame = P.render_equirect(S.perlin_sphere(), *EQUIRECT).astype(np.float64)
    bits = 3
    rot = proxy_roundtrip(frame, bits=bits, rotate=True)
    nai = proxy_roundtrip(frame, bits=bits, rotate=False)
    e_rot = rot.reconstruction - frame
    e_nai = nai.reconstruction - frame
    # Clipped at a shared percentile rather than the shared max: a handful of
    # outliers in the rotated arm would otherwise wash both maps out to white.
    lim = float(np.percentile(np.abs(np.concatenate([e_rot.ravel(), e_nai.ravel()])), 99.0))

    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    for ax, err, r, name in (
        (axes[0], e_nai, nai, "naive"),
        (axes[1], e_rot, rot, "Hadamard-rotated"),
    ):
        im = ax.imshow(err, cmap="coolwarm", norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
        ax.set_title(
            f"{name} @ {bits} bits\nPSNR {r.error.psnr_db:.2f} dB, "
            f"max|err| {r.error.max_abs_error:.1f}  "
            f"(colour clipped at ±{lim:.1f})",
            fontsize=10,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(im, ax=ax, fraction=0.03)

    ax = axes[2]
    ax.hist(np.abs(e_nai).ravel(), bins=80, histtype="step", lw=1.8, color=NAIVE,
            label=f"naive (max {np.abs(e_nai).max():.1f})", density=True)
    ax.hist(np.abs(e_rot).ravel(), bins=80, histtype="step", lw=1.8, color=ROTATED,
            label=f"rotated (max {np.abs(e_rot).max():.1f})", density=True)
    ax.set_yscale("log")
    ax.set_xlabel("|reconstruction error|")
    ax.set_ylabel("density (log)")
    ax.set_title(
        "The rotated arm's error tail is longer:\n"
        "it bounds MSE, not per-sample error",
        fontsize=10,
    )
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    fig.suptitle(
        "Bounded error, precisely: the naive arm guarantees |err| ≤ δ/2 per sample; the rotated "
        "arm only guarantees it in L2 per block",
        fontsize=11,
    )
    _save(fig, out_dir, "08_error_profiles.png", dpi)


FIGURES = {
    "signals": fig_signals,
    "density": fig_sampling_density,
    "transform": fig_lossless_transform,
    "temporal": fig_lossless_temporal,
    "modes": fig_lossless_modes,
    "rotation": fig_rotation_mechanism,
    "crossover": fig_rotation_crossover,
    "errors": fig_error_maps,
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "figures")
    ap.add_argument("--dpi", type=int, default=110)
    ap.add_argument("--only", choices=sorted(FIGURES), nargs="*")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    wanted = args.only or list(FIGURES)
    print(f"writing {len(wanted)} figures to {args.out}")
    for key in wanted:
        FIGURES[key](args.out, args.dpi)
    print("done")


if __name__ == "__main__":
    main()
