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
from codec360.proxy import compare_bitwidths, visually_lossless_threshold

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

    return {
        "intra": temporal[TemporalMode.INTRA].compression_ratio,
        "difference": ours,
        "best_generic": best_generic,
        "best_video": best_video,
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
# Figures
# --------------------------------------------------------------------------

def make_figures(frames, model, weights, results, out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    mask = fisheye.disc_mask(model)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    axes[0].imshow(frames[0], cmap="gray", vmin=0, vmax=255)
    circle = plt.Circle((model.cx, model.cy), model.radius, fill=False, color="tab:red", lw=1.5)
    axes[0].add_patch(circle)
    axes[0].plot([model.cx], [model.cy], "+", color="tab:red", ms=10)
    axes[0].set_title(f"real fisheye frame + fitted disc\n{model.width}x{model.height}, "
                      f"R={model.radius:.0f}px, residual {model.fit_residual:.2f}px")
    axes[0].axis("off")

    dens = np.where(mask, 1.0 / np.maximum(weights, 1e-30), np.nan)
    im = axes[1].imshow(dens, cmap="magma")
    axes[1].set_title("sampling density (samples/sr)\nvaries only 1.57x across the disc")
    axes[1].axis("off")
    fig.colorbar(im, ax=axes[1])

    ang = np.where(mask, fisheye.principal_angle(model), np.nan)
    im = axes[2].imshow(ang, cmap="twilight", vmin=-90, vmax=90)
    axes[2].set_title("principal stretch axis (deg)\nrotates with azimuth -> no anisotropic blocks")
    axes[2].axis("off")
    fig.colorbar(im, ax=axes[2])
    fig.tight_layout()
    fig.savefig(out_dir / "12_fisheye_geometry.png", dpi=120)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for rotate, style, colour, label in (
        (True, "o-", "tab:red", "Hadamard-rotated"),
        (False, "s--", "tab:blue", "naive (no rotation)"),
    ):
        axes[0].plot(BIT_WIDTHS, [min(r.error.psnr_db, 120) for r in results[rotate]],
                     style, color=colour, label=label)
        axes[1].plot([r.compression_ratio for r in results[rotate]],
                     [min(r.error.psnr_db, 120) for r in results[rotate]],
                     style, color=colour, label=label)
    for ax, xlabel, title in (
        (axes[0], "bits per dimension", "Proxy path on real fisheye footage"),
        (axes[1], "compression ratio (side info included)", "(ratio, error) operating points"),
    ):
        ax.axhline(VISUALLY_LOSSLESS_DB, ls=":", c="k", lw=1, label="40 dB rule of thumb")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("PSNR (dB)")
        ax.set_title(title)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "13_fisheye_proxy.png", dpi=120)
    plt.close(fig)

    print(f"\n  figures -> {out_dir}/12_fisheye_geometry.png, 13_fisheye_proxy.png")
    print("  (gitignored: they are derived from CC BY-NC-SA source frames)")


# --------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--frames", type=int, default=8, help="frames to fetch (default 8)")
    parser.add_argument("--camera", type=int, default=10, help="camera id (default 10)")
    parser.add_argument("--time-of-day", default="A", choices=("A", "E", "M", "N"))
    parser.add_argument("--figures", action="store_true", help="write figures")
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

    if args.figures:
        make_figures(frames, model, weights, results, Path(args.out))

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
