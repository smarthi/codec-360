# Real fisheye footage: what changes when the content stops being synthetic

Everything else in this repo is synthetic. [`README.md`](README.md) says outright
that absolute ratios on the synthetic harness are **not** a performance forecast,
because synthetic frames have exact long-range structure that a real scene does
not. That is a claim *about* real footage, made without any.

This demo supplies some, and the claim turns out to have been understating the
problem.

```bash
.venv/bin/pip install huggingface_hub pillow
.venv/bin/python scripts/run_fisheye_demo.py --frames 8 --figures
```

## The data

**FishEye8K** — 8,000 frames from 18 fisheye traffic cameras in Hsinchu, Taiwan,
sampled from 22 videos. Gochoo et al., CVPR 2023 Workshops
([arXiv:2305.17449](https://arxiv.org/abs/2305.17449)), via the
[`Voxel51/fisheye8k`](https://huggingface.co/datasets/Voxel51/fisheye8k) mirror.

**Licence: CC BY-NC-SA 4.0** — attribution, non-commercial, share-alike. Three
consequences, enforced rather than noted:

- **No frame is committed to this repository.** Frames stream into the Hugging
  Face cache on demand; the full corpus is 14.4 GB and the demo pulls eight
  files. A share-alike corpus vendored into a permissively-licensed prototype
  would be a licensing problem, not a convenience.
- Figures 12 and 13 are derived works, so they are gitignored too. Run the demo
  to regenerate them.
- If you use this repo commercially, this demo is the one part you cannot run
  against this dataset.

Three mismatches with what the dataset is usually described as, worth knowing
before reading any number below:

| expected | actual |
|---|---|
| video | 8,000 **still frames** sampled from video, not consecutive |
| 1080×1080 / 1280×1280 | **1240×1088** and 1245×1088; cameras differ |
| — | RGB, converted here to **8-bit luma** (the codec paths are single-channel) |

## 1. The geometry: fisheye is the well-behaved projection

An equidistant ("f-theta") fisheye puts a ray at angle `θ` from the optical axis
at image radius `r = f·θ`. Both quantities the codec paths need fall out of
`dΩ = sin θ dθ dφ` against the image area element `dA = r dr dφ`:

```
solid angle per pixel  ∝  sin(θ) / θ
footprint aspect       =  θ / sin(θ)
```

`codec360/fisheye.py` fits the disc from a frame (sub-pixel: 0.68px median
residual on FishEye8K) and derives both. The result:

| projection | sampling non-uniformity | worst footprint aspect |
|---|---|---|
| equirect 512×256 | **163.0x** (unbounded in resolution) | 163:1 |
| cubemap 6×128² | 5.11x | 1.72:1 |
| **fisheye, 180°** | **1.57x** | **1.57:1** |

Fisheye spends its samples remarkably evenly — non-uniformity is exactly
`θ_max/sin(θ_max)`, bounded by construction, and *better than the cubemap*. The
projection this repo spent its sampling-density section criticising, equirect, is
two orders of magnitude worse than the one a camera actually produces.

![Fisheye geometry](docs/figures/12_fisheye_geometry.png)

*(regenerate with `--figures`; not committed, see the licence note above)*

### It still does not get anisotropic blocks

The stretch is **radial**, so its principal axis rotates with azimuth — the
pinwheel in the right-hand panel. Measured over the disc it spans the full
[−90°, +90°] with sd 49°, and 82% of disc pixels sit more than 15° off the image
x axis.

That is exactly the property that disqualified the cubemap in
[`JACOBIAN_EXPERIMENTS.md`](JACOBIAN_EXPERIMENTS.md) §1: an axis-aligned block
shape can only track an axis-aligned stretch, so it would be right on two
meridians and wrong everywhere else. **Fisheye is the cubemap case, not the
equirect case.** `plan_blocks` already declines anisotropy for it, and a test
pins that so the analysis and the codec's behaviour cannot drift apart.

Worth stating plainly: this section *confirms* an existing design decision
against a third projection. It discovers nothing new. That is a fine outcome for
a design decision to have.

## 2. The master path: bit-exact, and further behind than the synthetic harness suggested

Every round trip verified with `np.array_equal`, on real frames and on the
sequence. That part holds.

The ratios do not flatter:

| | ratio | bits/px |
|---|---|---|
| single frame, intra (mean of 4) | 2.26x | 3.55 |
| 8-frame sequence, intra | 2.25x | 3.554 |
| 8-frame sequence, differenced | **2.62x** | 3.051 |

Against the baselines on the same bytes:

| codec | ratio | verified lossless |
|---|---|---|
| **AV1 (libaom, lossless)** | **4.07x** | yes |
| FFV1 | 4.06x | yes |
| lzma (temporal diff) | 3.49x | — |
| HEVC (x265, lossless) | 3.26x | yes |
| lzma (raw) | 3.24x | — |
| bz2 −9 | 3.05x | — |
| **codec-360 master path** | **2.62x** | yes (asserted) |
| zlib −9 | 2.45x | — |

**This is the headline result and it is negative.** On the synthetic harness the
master path looked competitive with LZMA (58.18x vs 61.72x). On real footage it
is last but one, and roughly **1.55x behind FFV1 and lossless AV1**.

The diagnosis is not mysterious. FFV1 and AV1 carry real **spatial prediction** —
a median/gradient predictor over already-decoded neighbours — ahead of their
entropy stage. This codec has an 8×8 block transform and no spatial prediction at
all. On noisy real texture, prediction is worth more than a block transform, and
~1.55x is roughly what the missing stage costs.

The synthetic harness could not have revealed this, because its exactly-static
background and exactly-periodic content made the temporal and transform stages
look far stronger than they are. The README caveat was right and too gentle.

**What this says to do next:** spatial prediction is now the highest-value
missing piece in the master path, ahead of the DCT/5-3-wavelet swap that
[`DECISIONS.md`](DECISIONS.md) §6.2 currently ranks first. That ranking was made
on synthetic evidence.

## 3. The proxy path: the negative result replicates

Matched bit-width, matched side-info budget, WS-PSNR weighted by the *fisheye*
solid angles from §1 (pixels outside the disc carry zero weight — they are
vignetting, and would otherwise dominate the average):

| bits | ratio | PSNR rotated | PSNR naive | gain | WS-PSNR naive |
|---|---|---|---|---|---|
| 2 | 2.91x | 30.61 | 33.43 | −2.82 | 32.87 |
| 3 | 2.13x | 37.98 | 40.49 | −2.50 | 40.10 |
| 4 | 1.68x | 44.61 | 47.14 | −2.53 | 46.73 |
| 6 | 1.19x | 57.07 | 59.58 | −2.50 | 59.20 |
| 8 | 0.91x | 69.19 | 71.77 | −2.58 | 71.36 |

The randomised Hadamard rotation loses **2.59 dB on average** on real fisheye
blocks — the same verdict the synthetic harness reached, for the same measured
reason: real pixel blocks are already flatter than a random rotation would make
them, so the rotation has no spikes to smear and only widens the quantizer's
span.

A negative result that replicates on real data is worth considerably more than
one that only holds on synthetic content. This is the strongest evidence in the
repo for the rotation recommendation.

**Crossover** (smallest bit-width reaching 40 dB): naive **3 bits** by both PSNR
and WS-PSNR (2.13x, 40.49 / 40.10 dB); rotated needs 4. Real texture is close to
the synthetic Perlin case, which also wanted 3 — the one place the synthetic
harness turned out to be predictive.

![Proxy path on real footage](docs/figures/13_fisheye_proxy.png)

## 4. Temporal redundancy: where the synthetic harness flatters most

| sequence | % samples changed | mean \|Δ\| | max \|Δ\| |
|---|---|---|---|
| FishEye8K (real) | **64.5%** | 4.31 | 210 |
| synthetic harness | **1.2%** | 0.59 | 127 |

A factor of 54 in how much of the frame changes between frames. The synthetic
background is *exactly* static, so a differenced frame is identically zero almost
everywhere and the block-skip flag — which
[`DECISIONS.md`](DECISIONS.md) §3.9 measures as worth 1.47x — gets nearly the
whole frame for free. Real footage has sensor noise in every pixel of every
frame, so almost nothing differences to exact zero.

That is why temporal differencing is worth **31.2x** on the synthetic sequence
and **1.16x** here.

**The honest caveat on this section**: these frames are *sampled* from video, not
consecutive at 60fps, so the inter-frame motion is far larger than a real 60fps
master would show. The true figure for Sphere Studios content sits somewhere
between these two rows and neither number pins it down. Getting it needs
genuinely consecutive frames, which this dataset does not contain. That is the
main limitation of this demo and the first thing to fix if it matters.

## What to take from this

1. **Fisheye is a good projection** — 1.57x sampling non-uniformity, better than
   cubemap, two orders of magnitude better than equirect. And it is the cubemap
   case for block geometry, confirming an existing decision.
2. **The master path needs spatial prediction.** 1.55x behind FFV1/AV1 on real
   content, and the synthetic harness hid that. This should be re-prioritised
   above the transform swap.
3. **The rotation result replicates on real data.** −2.59 dB, same mechanism.
4. **Synthetic temporal numbers are the least transferable thing in the repo.**
   1.2% vs 64.5% of samples changing is not a small discrepancy.

## Files

| file | what |
|---|---|
| `codec360/fisheye.py` | disc fitting, per-pixel solid angles, footprint aspect, principal stretch axis |
| `codec360/datasets.py` | on-demand FishEye8K loading; nothing is committed |
| `scripts/run_fisheye_demo.py` | the four sections above, plus figures 12–13 |
| `tests/test_fisheye.py` | geometry against closed forms, disc fitting, loader; network tests skip cleanly |
