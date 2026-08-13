#!/usr/bin/env python3
"""Both codec paths on real fisheye footage from FishEye8K.

    python scripts/run_fisheye_demo.py [--frames 8] [--camera 10] [--figures]

Everything else in this repo is synthetic. `README.md` says outright that
absolute ratios on the synthetic harness are not a performance forecast -- real
footage has neither the exact row repetition nor the exact periodicity that lets
LZ77 walk all over an 8x8 block transform. That is a claim *about* real footage
made without any, and this script is the check.

Sections:

1. The footage and its geometry: disc fit, sampling density, and where fisheye
   sits between equirect and cubemap.
2. Lossless master path: ratio and bits/px on real frames, every round trip
   verified bit-exact, against FFV1 / lossless AV1 / lossless HEVC and LZMA.
3. Bounded-error proxy path: (ratio, error) pairs, rotated vs naive, with
   WS-PSNR weighted by the *fisheye* solid angles derived in section 1.
4. Temporal redundancy: real inter-frame statistics against the synthetic
   sequence's, which is where the synthetic harness flatters itself most.
5. Polar remapping: an attempt to make the fisheye's rotating anisotropy
   axis-aligned so non-square blocks could track it. It does not work, and the
   reason is structural.

Data: FishEye8K (Gochoo et al., CVPR 2023 Workshops, arXiv:2305.17449) via the
Voxel51/fisheye8k mirror. CC BY-NC-SA 4.0 -- non-commercial, share-alike. Frames
download on demand to the Hugging Face cache and are never written into this
repository; see codec360/datasets.py.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from codec360 import datasets, fisheye, metrics, projections, sequence, spherical
from codec360.baselines import ffmpeg_baselines, ffmpeg_version, generic_baselines
from codec360.lossless import CodingMode, TemporalMode, roundtrip
from codec360.proxy import compare_bitwidths, proxy_roundtrip, visually_lossless_threshold

BIT_WIDTHS = (2, 3, 4, 6, 8)
VISUALLY_LOSSLESS_DB = 40.0


def rule(title: str) -> None:
    print()
    print("=" * 82)
    print(title)
    print("=" * 82)


def sub(title: str) -> None:
    print()
    print(f"-- {title}")


# --------------------------------------------------------------------------
# 1. Footage and geometry
# --------------------------------------------------------------------------

def section_geometry(frames: np.ndarray, model: fisheye.FisheyeModel) -> np.ndarray:
    rule("1. THE FOOTAGE AND ITS GEOMETRY")

    print()
    print(f"  {frames.shape[0]} frames, {frames.shape[2]}x{frames.shape[1]}, "
          f"8-bit luma (the codec paths are single-channel; RGB is out of scope)")
    print(f"  {model}")

    stats = fisheye.density_stats(model)
    visible = stats.solid_angle_total
    print()
    print(f"  disc covers {100 * stats.disc_coverage:.1f}% of the frame; the rest is vignetting")
    print(f"  and is excluded from every solid-angle weight (it would otherwise dominate).")
    print(f"  The disc is wider than the frame is tall, so it is cropped top and bottom:")
    print(f"  {visible:.3f} sr visible of a {model.solid_angle_total:.3f} sr hemisphere "
          f"= {100 * visible / model.solid_angle_total:.1f}%.")

    sub("sampling density: where fisheye sits between equirect and cubemap")
    density = projections.sampling_density_report(equirect_size=(512, 256), cubemap_face=128)
    rows = [
        ("equirect 512x256", density.equirect.nonuniformity, density.equirect.aspect_max),
        ("cubemap 6x128^2", density.cubemap.nonuniformity, density.cubemap.aspect_max),
        (f"fisheye R={model.radius:.0f}", stats.nonuniformity, stats.aspect_max),
    ]
    print(f"  {'projection':20s} {'non-uniformity':>15s} {'worst aspect':>14s}")
    print("  " + "-" * 51)
    for name, nonuni, aspect in rows:
        print(f"  {name:20s} {nonuni:14.2f}x {aspect:13.2f}:1")

    print()
    print("  Fisheye is the well-behaved one. Its density varies as sin(theta)/theta, so")
    print(f"  non-uniformity is exactly theta_max/sin(theta_max) = {stats.nonuniformity:.3f}x and")
    print("  bounded by construction -- against equirect's 163x, which is unbounded in")
    print("  resolution. An equidistant fisheye spends its samples remarkably evenly.")

    sub("but it still does not get anisotropic blocks, for the cubemap's reason")
    angle = fisheye.principal_angle(model)[fisheye.disc_mask(model)]
    off_axis = 100.0 * float(np.mean(np.abs(angle) > 15.0))
    print(f"  The stretch is radial, so its principal axis rotates with azimuth: measured")
    print(f"  range [{angle.min():.0f}, {angle.max():.0f}] degrees, sd {angle.std():.0f}, "
          f"{off_axis:.0f}% of disc pixels more")
    print("  than 15 degrees off the image x axis. An axis-aligned block shape can only")
    print("  track an axis-aligned stretch, so it would be right on two meridians and wrong")
    print("  everywhere else -- exactly the finding that left the cubemap square")
    print("  (JACOBIAN_EXPERIMENTS.md section 1). plan_blocks declines anisotropy here, and")
    print("  a test pins that. Fisheye is the cubemap case, not the equirect case.")

    return fisheye.pixel_solid_angle(model)


# --------------------------------------------------------------------------
# 2. Lossless master path
# --------------------------------------------------------------------------

def section_lossless(frames: np.ndarray) -> dict:
    rule("2. LOSSLESS MASTER PATH ON REAL FOOTAGE (must be bit-exact)")

    sub("per-frame, coded independently")
    header = (
        f"  {'frame':16s} {'raw KiB':>9s} {'coded KiB':>10s} {'ratio':>7s} "
        f"{'bits/px':>8s} {'mode':>10s} {'bit-exact':>10s}"
    )
    print(header)
    print("  " + "-" * (len(header) - 2))
    ratios = []
    for i in range(min(4, frames.shape[0])):
        r = roundtrip(frames[i], mode=TemporalMode.INTRA)
        ratios.append(r.compression_ratio)
        print(
            f"  {'frame %d' % i:16s} {r.raw_bytes / 1024:9.1f} {r.compressed_bytes / 1024:10.1f} "
            f"{r.compression_ratio:6.2f}x {r.bits_per_sample:8.3f} {r.coding.name:>10s} "
            f"{'YES' if r.bit_exact else 'FAILED':>10s}"
        )
    print(f"\n  mean intra ratio on real frames: {np.mean(ratios):.2f}x")
    print("  For scale, the synthetic harness gets 4.69x on the gradient and 1.86x on")
    print("  Perlin. Real footage is sensor noise plus texture, and noise is incompressible")
    print("  losslessly -- this is the honest number the synthetic frames cannot give.")

    sub("whole sequence, intra vs temporal differencing")
    temporal = {}
    for mode in TemporalMode:
        r = roundtrip(frames, mode=mode)
        temporal[mode] = r
        print(
            f"    {mode.value:11s} ratio {r.compression_ratio:6.2f}x  "
            f"bits/px {r.bits_per_sample:6.3f}  mode {r.coding.name:10s} "
            f"bit-exact {'YES' if r.bit_exact else 'FAILED'}"
        )
    gain = (
        temporal[TemporalMode.DIFFERENCE].compression_ratio
        / temporal[TemporalMode.INTRA].compression_ratio
    )
    print(f"  Temporal differencing is worth {gain:.2f}x here.")
    print("  On the synthetic sequence it is worth 31.2x. Section 4 explains the gap.")

    sub("baselines on the same bytes")
    version = ffmpeg_version()
    print(f"  ffmpeg: {version if version else 'NOT INSTALLED -- external baselines stubbed out'}")
    ff = ffmpeg_baselines(frames, fps=30)
    for r in ff:
        print(f"    {r}")
    print("  general-purpose compressors:")
    gen = generic_baselines(frames)
    for r in gen:
        print(f"    {r}")
    ours = temporal[TemporalMode.DIFFERENCE].compression_ratio
    best_generic = max(r.compression_ratio for r in gen)
    best_video = max(
        (r.compression_ratio for r in ff if r.usable_as_lossless_baseline), default=None
    )
    print(f"    codec-360 master path: {ours:.2f}x")

    print()
    print("  Both the generic compressors and the real video codecs beat the master path on")
    print(f"  this content: LZMA {best_generic:.2f}x and, more tellingly, FFV1/AV1 around")
    print(f"  {best_video:.2f}x against our {ours:.2f}x. That gap is larger than on synthetic")
    print("  frames and it is the most useful thing this demo produces, so it gets said")
    print("  plainly rather than framed as a caveat:")
    print()
    print("    * FFV1 and lossless AV1 carry real spatial prediction -- a median/gradient")
    print("      predictor over already-decoded neighbours -- before their entropy stage.")
    print("      This codec has an 8x8 block transform and no spatial prediction at all.")
    print("      On noisy real texture, prediction is worth more than a block transform,")
    print("      and the ~1.5x gap is roughly what that missing stage costs.")
    print("    * On the synthetic harness the master path looked competitive (58.18x vs")
    print("      LZMA's 61.72x). That was the exactly-static background flattering it, not")
    print("      the codec being close to state of the art. Real footage removes the")
    print("      flattery. README's caveat that synthetic ratios are not a performance")
    print("      forecast is now measured rather than asserted -- and it turns out to have")
    print("      been understating the problem.")

    # Only encoders that survived their own decode-back check are comparable; a
    # lossy ratio plotted beside verified-lossless ones is the wrong comparison.
    baselines = {r.name: r.compression_ratio for r in ff if r.usable_as_lossless_baseline}
    baselines.update({r.name: r.compression_ratio for r in gen})
    baselines["codec-360 master path"] = ours

    return {
        "intra": temporal[TemporalMode.INTRA].compression_ratio,
        "difference": ours,
        "best_generic": best_generic,
        "best_video": best_video,
        "baselines": baselines,
        "all_exact": all(temporal[m].bit_exact for m in TemporalMode),
    }


# --------------------------------------------------------------------------
# 3. Proxy path
# --------------------------------------------------------------------------

def section_proxy(frames: np.ndarray, weights: np.ndarray) -> dict:
    rule("3. BOUNDED-ERROR PROXY PATH ON REAL FOOTAGE")
    print()
    print("  Every point is a (compression ratio, error) pair -- never a ratio alone.")
    print("  WS-PSNR is weighted by the fisheye solid angles from section 1, so it scores")
    print("  what the lens actually sees; pixels outside the disc carry zero weight.")

    frame = frames[0]
    results = compare_bitwidths(frame, bit_widths=BIT_WIDTHS, weights=weights)

    sub("rotated vs naive, matched bit-width and matched side-info budget")
    header = (
        f"  {'bits':>4s} {'ratio':>7s} {'PSNR rot':>9s} {'PSNR naive':>11s} {'gain dB':>8s} "
        f"{'WS rot':>8s} {'WS naive':>9s} {'max|err|':>9s}"
    )
    print(header)
    print("  " + "-" * (len(header) - 2))
    for rot, naive in zip(results[True], results[False]):
        gain = rot.error.psnr_db - naive.error.psnr_db
        print(
            f"  {rot.bits:4d} {rot.compression_ratio:6.2f}x {rot.error.psnr_db:9.2f} "
            f"{naive.error.psnr_db:11.2f} {gain:+8.2f} {rot.error.ws_psnr_db:8.2f} "
            f"{naive.error.ws_psnr_db:9.2f} {naive.error.max_abs_error:9.1f}"
        )

    gains = [
        r.error.psnr_db - n.error.psnr_db
        for r, n in zip(results[True], results[False])
        if np.isfinite(r.error.psnr_db - n.error.psnr_db)
    ]
    print()
    print(f"  Rotation gain on real footage: mean {np.mean(gains):+.2f} dB, "
          f"best {max(gains):+.2f}, worst {min(gains):+.2f}.")
    print("  Same verdict as the synthetic harness, and for the same measured reason: real")
    print("  pixel blocks are already flatter than a random rotation would make them, so the")
    print("  rotation has no spikes to smear and only widens the quantizer's span.")

    sub(f"crossover: smallest bit-width reaching {VISUALLY_LOSSLESS_DB:.0f} dB")
    for rotate in (False, True):
        arm = "rotated" if rotate else "naive"
        for use_ws in (False, True):
            chosen = visually_lossless_threshold(
                results[rotate], target_db=VISUALLY_LOSSLESS_DB, use_ws=use_ws
            )
            metric = "WS-PSNR" if use_ws else "PSNR"
            if chosen is None:
                print(f"    {arm:8s} {metric:8s} never reaches {VISUALLY_LOSSLESS_DB:.0f} dB "
                      f"in {BIT_WIDTHS}")
            else:
                value = chosen.error.ws_psnr_db if use_ws else chosen.error.psnr_db
                print(f"    {arm:8s} {metric:8s} {chosen.bits} bits "
                      f"({chosen.compression_ratio:.2f}x, {value:.2f} dB)")
    print()
    print("  Real texture needs more bits than the synthetic frames did (3 bits covered")
    print("  everything there). Quote the (ratio, error) pair, never the ratio alone.")
    return results


# --------------------------------------------------------------------------
# 4. Temporal redundancy, real vs synthetic
# --------------------------------------------------------------------------

def section_temporal(frames: np.ndarray) -> None:
    rule("4. TEMPORAL REDUNDANCY: REAL vs SYNTHETIC")

    real = np.diff(frames.astype(np.int64), axis=0)
    synth_frames = sequence.generate_equirect_sequence(
        sequence.SequenceSpec(n_frames=frames.shape[0], equirect_size=(256, 128))
    )
    synth = np.diff(synth_frames.astype(np.int64), axis=0)

    print()
    header = f"  {'sequence':28s} {'% samples changed':>18s} {'mean |delta|':>13s} {'max |delta|':>12s}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for name, d in (("FishEye8K (real)", real), ("synthetic harness", synth)):
        print(
            f"  {name:28s} {100 * np.count_nonzero(d) / d.size:17.1f}% "
            f"{np.abs(d).mean():13.2f} {np.abs(d).max():12d}"
        )

    print()
    print("  This is the single biggest way the synthetic harness flatters the codec. Its")
    print("  background is *exactly* static, so a differenced frame is identically zero")
    print("  almost everywhere and the block-skip flag gets nearly the whole frame for free.")
    print("  Real footage has sensor noise in every pixel of every frame, so almost nothing")
    print("  differences to exact zero and the skip flag has far less to skip.")
    print()
    print("  These frames are also sampled from video rather than consecutive at 60fps, so")
    print("  the inter-frame motion is much larger than a real 60fps master would show. The")
    print("  real temporal gain for Sphere Studios content sits somewhere between these two")
    print("  rows, and neither this demo nor the synthetic harness pins it down. Getting")
    print("  that number needs genuinely consecutive frames, which this dataset does not")
    print("  contain -- stated rather than glossed, because it is the main limitation here.")



# --------------------------------------------------------------------------
# 5. Polar remapping
# --------------------------------------------------------------------------

def section_polar(frames: np.ndarray, model: fisheye.FisheyeModel) -> dict:
    from codec360.proxy.polar import PolarGrid, match_sample_count, from_polar, polar_noise_floor, to_polar

    rule("5. POLAR REMAPPING: making the anisotropy axis-aligned (proxy path only)")

    frame = frames[0].astype(np.float64)
    mask = fisheye.disc_mask(model)
    omega = fisheye.pixel_solid_angle(model)

    def disc_metrics(recon):
        d = (recon - frame)[mask]
        mse = float(np.mean(d * d))
        ws = float(np.sum(omega[mask] * d * d) / np.sum(omega[mask]))
        peak = 255.0 ** 2
        return (10 * np.log10(peak / mse) if mse > 0 else float("inf"),
                10 * np.log10(peak / ws) if ws > 0 else float("inf"))

    print()
    print("  Section 1 said fisheye cannot use anisotropic blocks because its stretch axis")
    print("  rotates. Resampling the disc to (radius, azimuth) removes the rotation: radial")
    print("  becomes one axis and tangential the other, everywhere. That would turn fisheye")
    print("  into the equirect case, where the block machinery already pays. This is that")
    print("  experiment, and it is a different stage from the pre-warp in")
    print("  JACOBIAN_EXPERIMENTS.md section 3 -- that one could only reach the within-block")
    print("  variation; this reaches the between-axis anisotropy it could not.")

    grid = match_sample_count(model)
    full = PolarGrid(n_r=616, n_phi=3848, model=model)

    sub("the structural cost: a disc cannot be flattened for free")
    print(f"  {'grid':24s} {'samples':>10s} {'vs disc':>8s} {'rim':>6s} {'ceiling':>9s}")
    print("  " + "-" * 62)
    floors = {}
    for name, g in (("matched sample count", grid), ("full rim resolution", full)):
        floor = polar_noise_floor(frame, g)
        floors[name] = 10 * np.log10(255.0 ** 2 / floor)
        print(f"  {name:24s} {g.n_samples:10d} {g.n_samples / mask.sum():7.2f}x "
              f"{g.rim_oversampling:5.2f}x {floors[name]:8.2f} dB")
    print()
    print("  Preserving rim detail needs ~2*pi*R columns and R rows -- about twice the disc's")
    print("  own pixel count. Hold the sample count and the rim is undersampled at 0.67x;")
    print("  keep the rim sharp and you are coding 2.2x the samples, which is not a matched")
    print("  comparison any more. Either way the interpolation sets a hard ceiling.")

    sub("rate/distortion, measured over the disc only")
    header = f"  {'arm':30s} {'bits':>5s} {'Mbit':>8s} {'PSNR':>8s} {'WS-PSNR':>9s}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    cartesian = []
    for bits in BIT_WIDTHS:
        r = proxy_roundtrip(frame, bits=bits, rotate=False)
        psnr, ws = disc_metrics(r.reconstruction)
        cartesian.append((bits, r.coded_bits, psnr, ws))
        print(f"  {'cartesian 8x8 (baseline)':30s} {bits:5d} {r.coded_bits / 1e6:8.3f} "
              f"{psnr:8.2f} {ws:9.2f}")
    print()
    polar_rows = []
    for tile, label in (((8, 8), "polar 8x8"), ((4, 16), "polar 4x16"), ((16, 4), "polar 16x4")):
        for bits in (4, 8):
            r = proxy_roundtrip(to_polar(frame, grid), bits=bits, rotate=False, tile=tile)
            psnr, ws = disc_metrics(from_polar(r.reconstruction, grid))
            polar_rows.append((label, bits, r.coded_bits, psnr, ws))
            print(f"  {label:30s} {bits:5d} {r.coded_bits / 1e6:8.3f} {psnr:8.2f} {ws:9.2f}")

    ceiling = floors["matched sample count"]
    best_polar = max(r[3] for r in polar_rows)
    spread = max(r[3] for r in polar_rows) - min(r[3] for r in polar_rows)
    beats = [c for c in cartesian if c[2] > best_polar]
    print()
    print(f"  The polar arm reaches {best_polar:.2f} dB and stops: at 4 bits it is already")
    print(f"  within {ceiling - max(r[3] for r in polar_rows if r[1] == 4):.2f} dB of its own "
          f"{ceiling:.2f} dB ceiling, and 8 bits buys nothing.")
    if beats:
        b = min(beats, key=lambda c: c[1])
        print(f"  The Cartesian baseline passes it at {b[0]} bits ({b[2]:.2f} dB) for "
              f"{b[1] / 1e6:.3f} Mbit --")
        print(f"  less rate than the polar 4-bit point costs. Even the 2.2x-sample grid only")
        print(f"  ceilings at {floors['full rim resolution']:.2f} dB, still short of that.")
    print()
    print(f"  And the block shape makes no difference at all: 8x8, 4x16 and 16x4 land within")
    print(f"  {spread:.2f} dB of each other. That is the real finding. The resampling loss")
    print("  swamps the quantization error, so the experiment never reaches the regime where")
    print("  the axis-alignment hypothesis could be tested. Making the anisotropy tractable")
    print("  costs more than the anisotropy was ever worth.")
    return {"grid": grid, "floors": floors, "cartesian": cartesian, "polar": polar_rows}


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------

# Two-series arms keep the repo's existing meaning (make_figures.py): blue is the
# naive/baseline arm, red the rotated one. The three-projection trio adds orange.
# Both sets were checked with the palette validator rather than eyeballed --
# the obvious blue/red/green trio FAILS, green vs red measuring dE 3.9 under
# deuteranopia. blue/orange/red passes every check on all pairs.
NAIVE = "#1f77b4"
ROTATED = "#d62728"
PROJECTION_COLOURS = {"equirect": "#1f77b4", "cubemap": "#ff7f0e", "fisheye": "#d62728"}
HIGHLIGHT = "#d62728"
NEUTRAL = "#9aa0a6"
GRID = dict(alpha=0.25, lw=0.6)


def _finish(ax, *, title=None, xlabel=None, ylabel=None, legend=False):
    """Recessive grid and spines, per the house style in make_figures.py."""
    if title:
        ax.set_title(title, fontsize=10.5)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=9.5)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9.5)
    ax.grid(**GRID)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if legend:
        ax.legend(fontsize=8.5, frameon=False)


def make_figures(frames, model, weights, results, lossless, out_dir: Path,
                 want_frame_figure: bool = False) -> None:
    """Write the figures embedded in FISHEYE_DEMO.md.

    Licence note, and it decides what goes in which file. Everything here is
    computed from the *fitted lens model* and from *aggregate measurements* --
    solid angles from (cx, cy, R, theta_max), compression ratios, PSNR numbers,
    difference statistics. None of it reproduces pixels from the source frames,
    so none of it is a derivative of the CC BY-NC-SA imagery and all of it can be
    committed and rendered on GitHub.

    The one exception is the annotated photograph, which plainly *is* a
    derivative. It is written to a separate ``*_local.png`` name that .gitignore
    excludes, so running this script never quietly adds NC-licensed content to
    the repository.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    mask = fisheye.disc_mask(model)
    written = []

    # ---- 12: the lens geometry -------------------------------------------
    # Sequential magnitude -> one perceptually-uniform hue ramp (magma, as used
    # for the equirect density map in make_figures.py). The stretch-axis panel
    # is the one place a cyclic map is correct rather than a rainbow: the value
    # is an *axis* folded onto [-90, 90), so -90 and +90 are the same direction
    # and the colormap has to wrap or it would invent a discontinuity.
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5))

    density = np.where(mask, 1.0 / np.maximum(weights, 1e-30), np.nan)
    im = axes[0].imshow(density, cmap="magma")
    axes[0].set_title("sampling density (samples/sr)\nvaries only "
                      f"{fisheye.density_stats(model).nonuniformity:.2f}x across the disc", fontsize=10.5)
    axes[0].axis("off")
    fig.colorbar(im, ax=axes[0], fraction=0.046)

    angle = np.where(mask, fisheye.principal_angle(model), np.nan)
    im = axes[1].imshow(angle, cmap="twilight", vmin=-90, vmax=90)
    axes[1].set_title("principal stretch axis (deg)\nrotates with azimuth, so no "
                      "axis-aligned block tracks it", fontsize=10.5)
    axes[1].axis("off")
    fig.colorbar(im, ax=axes[1], fraction=0.046, ticks=[-90, -45, 0, 45, 90])

    # Both curves are dimensionless ratios, so they share one axis. A second
    # y-scale here would be the classic dual-axis mistake.
    frac = np.linspace(0.0, 1.0, 400)
    theta = frac * model.theta_max
    axes[2].plot(frac, np.sinc(theta / np.pi), "-", color=NAIVE, lw=2,
                 label=r"solid angle per pixel  $\sin\theta/\theta$")
    axes[2].plot(frac, 1.0 / np.sinc(theta / np.pi), "-", color=ROTATED, lw=2,
                 label=r"footprint aspect  $\theta/\sin\theta$")
    bound = model.aspect_max
    axes[2].axhline(bound, ls="--", color=NEUTRAL, lw=1)
    # Below the line, not above: above collides with the panel title.
    axes[2].annotate(f"bounded at {bound:.3f}", xy=(0.30, bound), xytext=(0, -12),
                     textcoords="offset points", fontsize=8.5, color="#444", va="top")
    axes[2].axhline(1.0, ls=":", color=NEUTRAL, lw=1)
    axes[2].set_xlim(0, 1)
    _finish(axes[2], title="radial profiles (both dimensionless)",
            xlabel="fraction of disc radius  r/R", ylabel="ratio", legend=True)

    fig.suptitle("Equidistant fisheye geometry, from the disc fitted to a real frame", fontsize=12)
    # Reserve headroom explicitly; the two-line panel titles otherwise run into it.
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    path = out_dir / "12_fisheye_geometry.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    written.append(path)

    # ---- 13: how the three projections compare ---------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))

    sizes = (64, 128, 256, 512, 1024, 2048)
    equirect = [2.0 * h / np.pi for h in sizes]
    cubemap = [
        float(projections.cubemap_pixel_solid_angle(min(n, 512)).max()
              / projections.cubemap_pixel_solid_angle(min(n, 512)).min())
        for n in sizes
    ]
    fish = [model.nonuniformity] * len(sizes)
    for label, series, marker in (
        ("equirect (2H x H)", equirect, "o-"),
        ("cubemap (6 x N^2)", cubemap, "s-"),
        ("fisheye (180 deg)", fish, "^-"),
    ):
        axes[0].plot(sizes, series, marker, color=PROJECTION_COLOURS[label.split()[0]],
                     lw=2, ms=6, label=label)
    axes[0].set_xscale("log", base=2)
    axes[0].set_yscale("log")
    # Direct labels as well as the legend, so identity never rests on colour alone.
    axes[0].annotate("unbounded:\ndoubles with resolution", xy=(sizes[-1], equirect[-1]),
                     xytext=(-150, -8), textcoords="offset points", fontsize=8.5,
                     color=PROJECTION_COLOURS["equirect"])
    # Above the line, not below: below runs into the x tick labels.
    axes[0].annotate(f"{model.nonuniformity:.2f}x, bounded at every resolution",
                     xy=(sizes[1], fish[1]), xytext=(4, 10), textcoords="offset points",
                     fontsize=8.5, color=PROJECTION_COLOURS["fisheye"])
    axes[0].set_ylim(1, 3000)
    _finish(axes[0], title="sampling non-uniformity vs resolution",
            xlabel="resolution parameter", ylabel="max/min sampling density", legend=True)

    # A dot plot, not bars. The range spans 100x so the axis has to be log, and a
    # bar on a log axis encodes nothing -- its length depends on where the axis
    # happens to start. A dot encodes position, which is what is being compared.
    names = ["equirect\n512x256", "cubemap\n6x128²", "fisheye\n180 deg"]
    aspects = [162.98, 1.72, model.aspect_max]
    keys = ("equirect", "cubemap", "fisheye")
    ypos = np.arange(len(names))[::-1]
    for y, value, key in zip(ypos, aspects, keys):
        axes[1].plot([1.0, value], [y, y], "-", color=PROJECTION_COLOURS[key], lw=1.2, alpha=0.35)
        axes[1].plot([value], [y], "o", color=PROJECTION_COLOURS[key], ms=11)
        axes[1].annotate(f"{value:.2f}:1", xy=(value, y), xytext=(12, 0),
                         textcoords="offset points", va="center", fontsize=9.5, color="#333")
    axes[1].axvline(1.0, ls=":", color=NEUTRAL, lw=1)
    axes[1].annotate("1:1, isotropic", xy=(1.0, ypos[-1]), xytext=(3, -20),
                     textcoords="offset points", fontsize=8.5, color="#555")
    axes[1].set_xscale("log")
    axes[1].set_xlim(0.8, 600)
    axes[1].set_yticks(ypos)
    axes[1].set_yticklabels(names)
    axes[1].set_ylim(-0.6, len(names) - 0.4)
    _finish(axes[1], title="worst pixel footprint aspect", xlabel="aspect ratio (log)")

    fig.suptitle("Fisheye is the well-behaved projection -- and the cubemap case for block shape",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    path = out_dir / "13_fisheye_projection_comparison.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    written.append(path)

    # ---- 14: the master path against the field ---------------------------
    # Magnitude ranking, so one hue with the entity of interest highlighted --
    # not seven categorical hues for what is a single measure.
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    entries = sorted(lossless["baselines"].items(), key=lambda kv: kv[1])
    labels = [k for k, _ in entries]
    values = [v for _, v in entries]
    colours = [HIGHLIGHT if "codec-360" in k else NEUTRAL for k in labels]
    bars = ax.barh(labels, values, color=colours, height=0.62)
    for bar, value in zip(bars, values):
        ax.annotate(f"{value:.2f}x", xy=(value, bar.get_y() + bar.get_height() / 2),
                    xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=9, color="#333")
    ax.set_xlim(0, max(values) * 1.25)
    _finish(ax, title="Lossless compression on real fisheye footage "
                      "(all verified lossless)", xlabel="compression ratio")
    # Point at our own bar by its real row index. Using 0 here would land on
    # whichever codec happens to sort lowest, which is not the same thing.
    ours_row = labels.index("codec-360 master path")
    # Below-right: the row above carries its own value label, and the row below
    # (zlib) has clear space past its bar.
    ax.annotate("spatial prediction is\nthe missing stage",
                xy=(lossless["difference"], ours_row), xytext=(78, -30),
                textcoords="offset points", fontsize=9, color=HIGHLIGHT,
                va="center", ha="left",
                arrowprops=dict(arrowstyle="->", color=HIGHLIGHT, lw=1.2,
                                connectionstyle="arc3,rad=0.25"))
    fig.tight_layout()
    path = out_dir / "14_fisheye_lossless.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    written.append(path)

    # ---- 15: the proxy path ----------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))
    for rotate, style, colour, label in (
        (False, "s--", NAIVE, "naive (no rotation)"),
        (True, "o-", ROTATED, "Hadamard-rotated"),
    ):
        psnr = [min(r.error.psnr_db, 120) for r in results[rotate]]
        axes[0].plot(BIT_WIDTHS, psnr, style, color=colour, lw=2, ms=7, label=label)
        axes[1].plot([r.compression_ratio for r in results[rotate]], psnr, style,
                     color=colour, lw=2, ms=7, label=label)
    for ax, xlabel, title in (
        (axes[0], "bits per dimension", "PSNR vs bit-width, matched budgets"),
        (axes[1], "compression ratio (side info included)", "(ratio, error) operating points"),
    ):
        ax.axhline(VISUALLY_LOSSLESS_DB, ls=":", color=NEUTRAL, lw=1.2)
        ax.annotate("40 dB rule of thumb", xy=(0.02, VISUALLY_LOSSLESS_DB),
                    xycoords=("axes fraction", "data"), xytext=(0, 4),
                    textcoords="offset points", fontsize=8.5, color="#555")
        _finish(ax, title=title, xlabel=xlabel, ylabel="PSNR (dB)")
    axes[0].legend(fontsize=8.5, frameon=False)
    gains = [r.error.psnr_db - n.error.psnr_db for r, n in zip(results[True], results[False])]
    fig.suptitle("Proxy path on real footage: the rotation loses "
                 f"{abs(np.mean(gains)):.2f} dB, replicating the synthetic result", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    path = out_dir / "15_fisheye_proxy.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    written.append(path)

    # ---- 16: temporal redundancy -----------------------------------------
    real = np.abs(np.diff(frames.astype(np.int64), axis=0)).ravel()
    synth = np.abs(np.diff(
        sequence.generate_equirect_sequence(
            sequence.SequenceSpec(n_frames=frames.shape[0], equirect_size=(256, 128))
        ).astype(np.int64), axis=0)).ravel()

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))
    changed = [100.0 * np.count_nonzero(synth) / synth.size,
               100.0 * np.count_nonzero(real) / real.size]
    bars = axes[0].bar(["synthetic\nharness", "FishEye8K\n(real)"], changed,
                       color=[NEUTRAL, HIGHLIGHT], width=0.55)
    for bar, value in zip(bars, changed):
        axes[0].annotate(f"{value:.1f}%", xy=(bar.get_x() + bar.get_width() / 2, value),
                         xytext=(0, 4), textcoords="offset points", ha="center",
                         fontsize=10, color="#333")
    axes[0].set_ylim(0, 100)
    _finish(axes[0], title="samples changing between frames",
            ylabel="% of samples")

    # Survival curve: one axis, both series, no binning artefacts.
    grid = np.arange(0, 41)
    for values, colour, label in ((synth, NEUTRAL, "synthetic harness"),
                                  (real, HIGHLIGHT, "FishEye8K (real)")):
        surv = [100.0 * np.mean(values > t) for t in grid]
        axes[1].plot(grid, surv, "-", color=colour, lw=2, label=label)
    _finish(axes[1], title="how big those changes are",
            xlabel=r"threshold $t$", ylabel=r"% of samples with $|\Delta| > t$", legend=True)

    fig.suptitle("Temporal redundancy: the synthetic harness's biggest flattery", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    path = out_dir / "16_fisheye_temporal.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    written.append(path)

    print()
    print("  committed figures (no source pixels -- model and measurements only):")
    for path in written:
        print(f"    {path}")

    # ---- the one derivative work, off by default -------------------------
    # Opt-in rather than automatic. This repository is Apache-2.0 and the source
    # frames are CC BY-NC-SA 4.0: the two licences do not mix, since Apache
    # permits commercial use and the NC clause forbids it. Nothing derived from
    # the imagery may be vendored here, so this figure is not produced unless
    # asked for, and .gitignore excludes it even then. Everything above is safe
    # because it plots the fitted model and aggregate measurements, not pixels.
    if not want_frame_figure:
        print("\n  frame overlay not rendered (pass --frame-figure to produce it locally;")
        print("  it is a derivative of CC BY-NC-SA imagery and cannot live in an "
              "Apache-2.0 repo)")
        return

    fig, ax = plt.subplots(figsize=(6.2, 5.6))
    ax.imshow(frames[0], cmap="gray", vmin=0, vmax=255)
    ax.add_patch(plt.Circle((model.cx, model.cy), model.radius, fill=False,
                            color=HIGHLIGHT, lw=1.6))
    ax.plot([model.cx], [model.cy], "+", color=HIGHLIGHT, ms=11)
    ax.set_title(f"fitted disc on a real frame\n{model.width}x{model.height}, "
                 f"R={model.radius:.0f}px, residual {model.fit_residual:.2f}px", fontsize=10.5)
    ax.set_xlim(0, model.width)
    ax.set_ylim(model.height, 0)
    ax.axis("off")
    fig.tight_layout()
    local = out_dir / "fisheye_frame_local.png"
    fig.savefig(local, dpi=120)
    plt.close(fig)
    print(f"\n  LOCAL ONLY, do not commit (derivative of CC BY-NC-SA imagery): {local}")


# --------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--frames", type=int, default=8, help="frames to fetch (default 8)")
    parser.add_argument("--camera", type=int, default=10, help="camera id (default 10)")
    parser.add_argument("--time-of-day", default="A", choices=("A", "E", "M", "N"))
    parser.add_argument("--figures", action="store_true", help="write figures")
    parser.add_argument(
        "--frame-figure", action="store_true",
        help="also render the annotated source frame. Local only: it is a derivative "
             "of CC BY-NC-SA imagery and must not be committed to this Apache-2.0 repo.",
    )
    parser.add_argument("--out", default="docs/figures", help="figure directory")
    args = parser.parse_args()

    if not datasets.available():
        print("This demo needs the optional real-footage dependencies:")
        print("    .venv/bin/pip install huggingface_hub pillow")
        print("\nEverything else in codec360 is synthetic and needs neither.")
        return 1

    print("codec-360 -- real fisheye footage demo")
    print(f"  source : {datasets.REPO_ID}")
    print(f"  licence: {datasets.LICENCE}")
    print(f"  cite   : {datasets.CITATION}")
    print("  Frames stream to the Hugging Face cache on demand and are never written")
    print("  into this repository.")

    refs = datasets.list_frames(camera=args.camera, time_of_day=args.time_of_day)
    if not refs:
        print(f"\nNo frames for camera {args.camera}, time {args.time_of_day}.")
        return 1
    refs = refs[: args.frames]
    print(f"\n  fetching {len(refs)} frames: {refs[0].name} .. {refs[-1].name}")
    frames = datasets.load_sequence(refs)

    model = fisheye.fit_disc(frames[0])
    weights = section_geometry(frames, model)
    lossless = section_lossless(frames)
    results = section_proxy(frames, weights)
    section_temporal(frames)
    polar = section_polar(frames, model)

    if args.figures:
        make_figures(frames, model, weights, results, lossless, Path(args.out),
                     want_frame_figure=args.frame_figure)

    stats = fisheye.density_stats(model)
    gains = [
        r.error.psnr_db - n.error.psnr_db for r, n in zip(results[True], results[False])
    ]

    rule("SUMMARY")
    print()
    print(f"  Geometry: an equidistant fisheye is a well-behaved projection -- sampling")
    print(f"  density varies {stats.nonuniformity:.2f}x against equirect's 163x, and its worst")
    print(f"  footprint aspect is {stats.aspect_max:.2f}:1. But its stretch is radial, so like the")
    print("  cubemap it cannot use axis-aligned anisotropic blocks. The existing planner")
    print("  already declines, which this demo confirms rather than discovers.")
    print()
    print(f"  Master path: bit-exact on every real frame and on the sequence "
          f"({'verified' if lossless['all_exact'] else 'FAILED'}), and")
    print(f"  {lossless['difference']:.2f}x on the sequence -- behind LZMA's "
          f"{lossless['best_generic']:.2f}x and well behind FFV1/AV1's "
          f"{lossless['best_video']:.2f}x.")
    print("  The synthetic harness made this codec look closer to the field than it is;")
    print("  the missing stage is spatial prediction, and real footage prices it at ~1.5x.")
    print("  That is the headline result of this demo and it is a negative one.")
    print()
    print(f"  Proxy path: the Hadamard rotation loses {abs(np.mean(gains)):.2f} dB on average on")
    print("  real blocks -- the same verdict the synthetic harness reached, for the same")
    print("  measured reason. A negative result that replicates on real data is worth more")
    print("  than one that only holds on synthetic content.")
    print()
    print("  Biggest limitation: these are sampled video frames, not consecutive ones, so")
    print("  the temporal numbers bound the real 60fps case rather than predict it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
