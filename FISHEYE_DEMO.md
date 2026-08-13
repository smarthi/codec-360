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

**Licence: CC BY-NC-SA 4.0** — attribution, non-commercial, share-alike.

**This repository is Apache-2.0, and the two licences do not mix.** Apache
permits commercial use; the NC clause forbids it. So no dataset content — no
frame, and nothing derived from a frame — is vendored here, and the boundary is
enforced by construction rather than by care:

- **No frame is committed to this repository.** Frames stream into the Hugging
  Face cache on demand; the full corpus is 14.4 GB and the demo pulls eight
  files. A share-alike corpus vendored into a permissively-licensed prototype
  would be a licensing problem, not a convenience.
- **The committed figures reproduce no source pixels.** Every one below is
  computed from the *fitted lens model* — four numbers, `(cx, cy, R, θ_max)` —
  or from *aggregate measurements* like compression ratios and PSNR values.
  None is a derivative of the imagery, so all of them ship under Apache-2.0 with
  the rest of the repo.
- **The one genuinely derivative figure carries its own licence.** The annotated
  source frame below reproduces pixels, so it is *not* covered by this
  repository's licence — it is redistributed under CC BY-NC-SA 4.0, with the
  credit burned into the image and the carve-out recorded in
  [`docs/figures/CREDITS.md`](docs/figures/CREDITS.md). Delete it and nothing
  breaks; `--figures` regenerates it.
- **The code is Apache-2.0; only the *data* is NC.** Cloning and using this repo
  commercially is fine. Running *this demo against this dataset* is the one thing
  that is not, and that is a property of FishEye8K rather than of the code —
  point `--camera`/`--frames` at any other fisheye source and the restriction
  goes away.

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

`codec360/fisheye.py` fits the disc from a frame and derives both. The fit is
sub-pixel — 0.68px median residual — which matters because every number below
depends on `(cx, cy, R)` being right:

![Fitted disc on a real frame](docs/figures/17_fisheye_frame.png)

*Source frame: FishEye8K (Gochoo et al., CVPR 2023 Workshops,
[arXiv:2305.17449](https://arxiv.org/abs/2305.17449)), CC BY-NC-SA 4.0. This
image is not covered by the repository's licence — see
[`docs/figures/CREDITS.md`](docs/figures/CREDITS.md).*

Note the disc runs off the top and bottom of the frame: it is wider than the
sensor is tall, so 7.4% of the hemisphere is cropped away before the codec sees
anything. The burnt-in timestamp in the corner is also why the disc fit has to
reject outliers — it sits outside the disc and would otherwise drag the fitted
boundary outward.

The result:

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

Left, the sampling density over the disc: it falls as `sin θ/θ` from centre to
rim and the whole span is 1.57x. Right, the two radial profiles on one axis —
both are dimensionless ratios, so a second y-scale would be the dual-axis
mistake rather than a convenience.

How that compares to the projections this repo already handles:

![Projection comparison](docs/figures/13_fisheye_projection_comparison.png)

Equirect's non-uniformity is the only one that moves with resolution — it
doubles every time you double `H`, which is why the left panel is a straight
line on log-log. Cubemap and fisheye are flat because their bounds (`3√3` and
`θ_max/sin θ_max`) do not depend on resolution at all.

### It still does not get anisotropic blocks

The stretch is **radial**, so its principal axis rotates with azimuth — the
pinwheel in the centre panel of the geometry figure above. Measured over the disc
it spans the full [−90°, +90°] with sd 49°, and 82% of disc pixels sit more than
15° off the image x axis. (A cyclic colormap is correct there rather than
decorative: the value is an *axis* folded onto [−90°, 90°), so ±90° are the same
direction and a non-wrapping ramp would invent a seam that is not in the data.)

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

![Lossless on real footage](docs/figures/14_fisheye_lossless.png)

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

![Proxy path on real footage](docs/figures/15_fisheye_proxy.png)

Both arms sit on identical rate — payload bits, side-info bits and compression
ratio all match to the bit — so the vertical gap between the curves is error
and nothing else.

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

![Temporal redundancy](docs/figures/16_fisheye_temporal.png)

The right panel is the part that matters for the codec. It is not just that
more samples change; it is that they keep changing at every threshold. The
synthetic curve collapses almost immediately, so the block-skip flag finds
whole blocks of exact zeros. The real curve has a long tail, and a block needs
*every* coefficient to be zero before it can be skipped.

**The honest caveat on this section**: these frames are *sampled* from video, not
consecutive at 60fps, so the inter-frame motion is far larger than a real 60fps
master would show. The true figure for Sphere Studios content sits somewhere
between these two rows and neither number pins it down. Getting it needs
genuinely consecutive frames, which this dataset does not contain. That is the
main limitation of this demo and the first thing to fix if it matters.

## 5. Polar remapping: making the anisotropy tractable costs more than it was worth

§1 concluded that fisheye cannot use anisotropic blocks because its stretch axis
rotates. There is an obvious way to attack that: resample the disc onto a
`(radius, azimuth)` grid, where radial becomes one axis and tangential the other
*everywhere*. The rotation disappears, the anisotropy turns axis-aligned, and
fisheye becomes the equirect case — the one where this repo's block machinery
already pays.

This is a genuinely different stage from the pre-warp that
[`JACOBIAN_EXPERIMENTS.md`](JACOBIAN_EXPERIMENTS.md) §3 rejected. That was a
same-sample-count row resample, and its own docstring says it could only reach
the *within-block* variation of the Jacobian, never the *between-axis*
anisotropy it identified as the larger defect. Polar attacks exactly the part the
pre-warp could not. The earlier negative result is not evidence against this one.

It still fails, for a reason that turns out to be structural rather than
incidental.

### A disc cannot be flattened for free

Preserving rim detail needs the full circumference there, `n_φ ≈ 2πR`, and `n_r ≈
R` radial steps — about **twice** the disc's own pixel count. So polar cannot
hold both the sample count and the rim resolution:

| grid | samples | vs disc | rim | interpolation ceiling |
|---|---|---|---|---|
| matched sample count | 1,074,944 | 1.00x | **0.67x** | **35.99 dB** |
| full rim resolution | 2,370,368 | 2.20x | 1.00x | 39.25 dB |

Match the rate and the rim is undersampled; keep the rim sharp and you are coding
2.2x the samples, which is not a matched comparison any more.

### The numbers

Disc-only metrics, no rotation, matched-sample-count grid:

| arm | bits | Mbit | PSNR | WS-PSNR |
|---|---|---|---|---|
| cartesian 8×8 (baseline) | 2 | 3.710 | 32.67 | 32.87 |
| **cartesian 8×8** | **3** | **5.059** | **39.89** | **40.10** |
| cartesian 8×8 | 4 | 6.408 | 46.51 | 46.73 |
| cartesian 8×8 | 8 | 11.805 | 71.14 | 71.36 |
| polar 8×8 | 4 | 5.106 | 35.84 | 36.16 |
| polar 8×8 | 8 | 9.406 | 35.99 | 36.32 |
| polar 4×16 | 8 | 9.435 | 35.99 | 36.32 |
| polar 16×4 | 8 | 9.406 | 35.99 | 36.32 |

The polar arm reaches 35.99 dB and stops. At 4 bits it is already within 0.14 dB
of its own ceiling; 8 bits buys nothing at all. The Cartesian baseline passes it
at **3 bits for less rate** than the polar 4-bit point costs, and even the
2.2x-sample grid ceilings at 39.25 dB — still short.

### The finding is what *didn't* vary

**Block shape made no difference: 8×8, 4×16 and 16×4 land within 0.22 dB of each
other.** That is the result, and it is sharper than the rate comparison.

The whole point of going polar was to make anisotropic blocks usable. But the
resampling loss swamps the quantization error so completely that block shape
stops mattering — the experiment never reaches the regime where the hypothesis
could be tested at all. The cost of making the anisotropy tractable exceeds
anything the anisotropy was ever worth.

That is worth stating as a general result, because it is the same shape as the
pre-warp finding one level up: **where a geometric correction can be expressed as
geometry it is free and exact; where it has to be expressed as a resampling, it
costs more than it returns.** Equirect gets anisotropic blocks losslessly because
its stretch is already axis-aligned. Fisheye and cubemap cannot buy that
alignment, at any price tested here.

*(Log-polar specifically would be worse still. For an equidistant lens `r = f·θ`
plain polar is already linear in θ; log-polar spends even more samples near the
centre, which is where the disc already has the **largest** solid angle per pixel.
It earns its place for scale/rotation invariance or foveation, not for
equalizing sampling density on this lens.)*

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
5. **Polar remapping does not rescue the block geometry.** Flattening a disc
   costs a 36 dB interpolation ceiling, and under it block shape stops mattering
   entirely — the correction costs more than the distortion did.

## Files

| file | what |
|---|---|
| `codec360/fisheye.py` | disc fitting, per-pixel solid angles, footprint aspect, principal stretch axis |
| `codec360/datasets.py` | on-demand FishEye8K loading; nothing is committed |
| `codec360/proxy/polar.py` | polar remapping, its sample-count cost and its noise floor (proxy-only) |
| `scripts/run_fisheye_demo.py` | the four sections above, plus figures 12–16 |
| `tests/test_fisheye.py` | geometry against closed forms, disc fitting, loader; network tests skip cleanly |
