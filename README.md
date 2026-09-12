# codec-360

Prototype of a **dual-path codec** for 360-degree, 60fps spherical video, plus
a third, independent capability built on the same geometry: retrieval.

Two compression deliverables, serving different purposes and deliberately kept apart:

| | `codec360.lossless` | `codec360.proxy` |
|---|---|---|
| Purpose | archival / legal masters | editorial / preview proxies |
| Contract | **bit-exact**, always | bounded error, always **measured** |
| Rate control | none (no knob exists) | bits per dimension |
| Reported as | compression ratio + bit-exactness verdict | **(compression ratio, error) pairs** |
| Quantization | none anywhere in the path | uniform scalar, post-rotation |

The two paths share the synthetic content generator, the projections, and the
metrics module. They share no rate/distortion machinery, and a test asserts that
neither imports the other — a quantizer leaking into the master path is a
data-loss bug, and a lossless constraint leaking into the proxy path silently caps
its compression.

`codec360.embeddings` — geometry-aware multi-vector embeddings for retrieval —
shares the same projections and content generators but is neither a variant of
nor a dependency of either compression path; a test asserts that too. See
[§5](#5-retrieval-geometry-aware-multi-vector-embeddings) below.

**Further reading.** This file is the *results* document — what was measured and
what it means. Three companions:

- [`ALGORITHM.md`](ALGORITHM.md) — full specification of both paths: dataflow,
  normative bitstream syntax, decoder algorithm, and the derivations behind the
  bit-exactness proof, the error bound, and the incoherence prediction.
- [`DECISIONS.md`](DECISIONS.md) — every non-obvious design choice, the
  alternative it was chosen over, and the measurement that justifies it, plus
  known caveats and the improvements the measurements point at.
- [`FISHEYE_DEMO.md`](FISHEYE_DEMO.md) — the one part of this repo that runs on
  *real* camera footage (FishEye8K, CC BY-NC-SA). Fisheye geometry, and a
  measured check on this file's caveat that synthetic ratios are not a forecast:
  on real frames the master path lands 1.55x behind FFV1/AV1, which says spatial
  prediction is the missing stage. Also the polar-remapping experiment, which
  fails for a structural reason worth knowing.
- [`JACOBIAN_EXPERIMENTS.md`](JACOBIAN_EXPERIMENTS.md) — three attempts to use
  the projection's own geometry as an *input* to encoding rather than only to
  score results afterwards: anisotropic block shapes (ships, +0.9–3.7%,
  bit-exact), solid-angle bit allocation (a real WS-PSNR-for-PSNR trade), and
  block pre-warping (does not ship).

## Quick start

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt

.venv/bin/python -m pytest tests -q          # 323 tests, ~8s
.venv/bin/python scripts/run_report.py       # full report + plots into out/
.venv/bin/python scripts/make_figures.py     # explanatory figures into docs/figures/
.venv/bin/python scripts/run_jacobian_report.py --figures   # the geometry experiments
.venv/bin/python scripts/run_fisheye_demo.py --figures       # real footage (needs network)
.venv/bin/python scripts/embeddings_demo.py                 # retrieval demo (Claim 2)
.venv/bin/python scripts/run_embeddings_report.py --figures # Section 7 simulation
```

`run_report.py` takes `--quick` (small, ~3s) or `--full` (1024x512, 60 frames,
all three quantizer range modes). No network access and no media tooling required.

## Layout

```
codec360/
  spherical.py           synthetic spherical signals (functions of direction, not images)
  perlin.py              vectorised 3D Perlin/fBm noise
  projections.py         equirect + cubemap, exact per-pixel solid angles, density analysis
  sequence.py            static background + moving object, 60fps semantics
  metrics.py             MSE, PSNR, WS-PSNR, incoherence, compression ratio
  fisheye.py             circular-fisheye geometry: disc fit, solid angles, anisotropy
  datasets.py            on-demand real FishEye8K frames (optional deps, nothing vendored)
  lossless/              MASTER PATH
    block_geometry.py        Jacobian-derived block shapes per latitude band
    reversible_transform.py  integer-to-integer lifting Walsh-Hadamard
    temporal.py              integer frame differencing + motion-compensation stub
    entropy.py               context-modelled range coding (constriction)
    codec.py                 container, coding-mode decision, bit-exactness verification
  proxy/                 PROXY PATH
    hadamard.py              O(n log n) FWHT butterfly + randomised rotation
    quantizer.py             uniform scalar quantization, three range modes
    allocation.py            solid-angle bit allocation at a matched budget
    prewarp.py               block resampling to a locally isotropic grid (lossy)
    polar.py                 fisheye disc -> (radius, azimuth) remap (lossy, proxy-only)
    codec.py                 rotate/quantize/reconstruct, (ratio, error) reporting
    analysis.py              the incoherence sweep that explains the results
  embeddings/            RETRIEVAL PATH -- independent of both compression paths
    encoder.py               pluggable per-patch feature extractor (module 130)
    regions.py               equal-solid-angle region partitioning (module 140)
    pooling.py                weighted region pooling + representation (150/160)
    similarity.py             multi-vector similarity / retrieval engine (170)
    index.py                  in-memory content index + query interface (180/190)
  baselines/
    ffmpeg_baseline.py       FFV1 / lossless AV1 / lossless HEVC, stubs out if absent
    generic.py               zlib/bz2/lzma sanity floor
scripts/run_report.py            Step 4: everything, end to end
scripts/make_figures.py          the figures in the docs, all from real runs
scripts/run_jacobian_report.py   the three geometry experiments, tables + figures
scripts/run_fisheye_demo.py      both paths on real fisheye footage
scripts/embeddings_demo.py       retrieval demo: index cubemap, query equirect
scripts/run_embeddings_report.py Section 7 simulation: region-scheme discrimination margin
tests/                   323 tests
docs/figures/            generated, committed so the docs render on GitHub

ALGORITHM.md             full spec: dataflow, bitstream syntax, derivations
DECISIONS.md             design choices, their evidence, known caveats
JACOBIAN_EXPERIMENTS.md  geometry-driven encoding: what worked and what did not
FISHEYE_DEMO.md          real-footage demo: fisheye geometry and a reality check
README.md                this file: measured results and what they mean
```

## What the numbers say

All figures below are from `scripts/run_report.py` at its default size (equirect
512x256, cubemap 6x128², 48-frame sequence), reproducible from a seed.

### 1. Sampling density: equirect vs cubemap

Computed from **exact** per-pixel solid angles (closed form, no small-angle
approximation), verified in the tests to sum to 4π steradians to machine
precision.

| metric | equirect 512x256 | cubemap 6x128² |
|---|---|---|
| sampling non-uniformity (max/min) | **163.0x** | **5.11x** |
| worst pixel footprint aspect | 163:1 | 1.72:1 |
| samples vs ideal at matched worst-case density | 1.57x | 1.91x |

![Sampling density](docs/figures/02_sampling_density.png)

Equirect's non-uniformity is `2H/π` — it **doubles every time you double the
resolution** (40.7x at H=64, 651.9x at H=1024). Cubemap's is bounded by `3√3 ≈
5.196` at every resolution.

One honest counterpoint the folklore usually skips: at matched worst-case
sampling density, **cubemap needs ~21% more samples than equirect**, not fewer
(1.91x vs 1.57x the information-theoretic ideal). Equirect's excess sits at the
poles, where solid angle is small, so it costs less total area than the
eye-catching 163x suggests. The case for cubemap is bounded, near-isotropic
sampling — which is what square block transforms and block motion search
actually assume — not a smaller pixel count.

### 2. Lossless master path — every round trip bit-exact

| frame type | projection | ratio | bits/px | mode chosen | bit-exact |
|---|---|---|---|---|---|
| gradient | equirect | 4.69x | 1.705 | TRANSFORM | YES |
| gradient | cubemap | 4.18x | 1.914 | TRANSFORM | YES |
| checker | equirect | 7.96x | 1.005 | BYPASS | YES |
| checker | cubemap | 7.95x | 1.007 | BYPASS | YES |
| perlin | equirect | 1.86x | 4.297 | TRANSFORM | YES |
| perlin | cubemap | 1.74x | 4.587 | TRANSFORM | YES |
| 48-frame sequence, intra | equirect | 1.87x | 4.289 | TRANSFORM | YES |
| 48-frame sequence, differenced | equirect | **58.18x** | 0.138 | TRANSFORM | YES |

Temporal differencing is worth **31.2x** over coding every frame intra on
60fps-style content. The range coder lands within 1.2% of its own model's entropy
bound, so the remaining rate is in the model, not the coder.

Three findings worth acting on:

**The block transform is not universally a win.** On the near-Nyquist
checkerboard it *inflates* the data — a 2-symbol image becomes wide-magnitude
coefficients and the coded result is 58 KiB against a 128 KiB input plus wasted
raw bits. A `BYPASS` mode that skips the transform and models the value alphabet
directly gets 16 KiB instead, and a `STORED` mode caps the worst case so the
master path **can never expand its input**. The encoder tries each and keeps the
smallest.

**A block-skip flag is not optional on 60fps content.** Most blocks of a temporal
residual are identically zero; without a per-block significance flag the coder
pays a fraction of a bit for each of the 64 zero coefficients inside every one of
them. Measured by stubbing the flag out, it is worth **1.47x** on the 48-frame
sequence (39.6x → 58.2x) and 1.18x on a smaller 12-frame case at 128x64 (10.3x →
12.2x), both verified bit-exact either way. Without it the codec loses to plain
LZMA by a wide margin (39.6x vs 61.7x); with it the gap narrows to 58.2x vs
61.7x.

**Generic compressors beat this codec on the synthetic content.** LZMA on raw
frames gets 61.7x on the sequence against our 58.2x, and on single frames the gap
is far wider: 17.1x vs 4.7x on the gradient and 1506x vs 8.0x on the
checkerboard. This is reported rather than buried because it says two useful
things:

- The synthetic frames have *exact long-range* structure — near-identical rows, an
  exactly periodic checkerboard — that LZ77 matches across a whole frame and an
  8x8 block transform cannot see. Real footage has neither. **Absolute ratios on
  this harness are not a performance forecast**; the harness is for verifying
  correctness and comparing codec variants against each other.
- LZ77's unbounded string matching acts as a crude motion-compensated predictor on
  the translating object, which is exactly the job the temporal stage currently
  stubs out. That gap quantifies what motion compensation is worth here.

**External lossless baselines** (ffmpeg 8.0, 48-frame sequence). Every one is
verified by decoding the output back and comparing bytes, not by trusting the
encoder's flag:

| encoder | ratio | verified lossless |
|---|---|---|
| FFV1 | 2.39x | yes |
| AV1 (libaom, `lossless=1`) | **73.34x** | yes |
| HEVC (x265, `lossless=1`) | 57.73x | yes |
| codec-360 master path | 58.18x | yes (bit-exact assertion) |

Lossless AV1 beats everything here, including LZMA. That is the motion-compensation
point again and in the strongest available form: libaom has real inter prediction
and our temporal stage is a first-order difference, so on a sequence whose only
change is a *translating* object AV1 predicts what we cannot. It is the clearest
quantification in this report of what the MC stub is worth.

That verification step earned its place. ffmpeg 8.0 accepts libaom's top-level
`-lossless 1`, discards it with only an info-level message, and silently encodes at
the default CRF 32; the baseline reported **12.9x under a "lossless AV1" label for
what was actually a lossy encode**, against 6.0x for the genuine one. The decode-back
check is what caught it, and a test now pins all three encoders. If ffmpeg is absent
each comparison reports itself unavailable with a reason and everything else runs.

### 3. Bounded-error proxy path — the rotation does **not** beat the baseline here

This is the headline result, and it is negative. At matched bit-width **and**
matched side-info budget, on 360 pixel blocks:

| frame type | 4-bit rotated | 4-bit naive | rotation gain |
|---|---|---|---|
| gradient | 65.15 dB | 65.16 dB | −0.01 dB |
| perlin | 47.67 dB | 49.04 dB | −1.36 dB |
| checker | 28.21 dB | **exact** | −∞ |

The checkerboard case is the sharpest: a 2-valued block's min/max range
reproduces both of its values *exactly* at any bit-width ≥ 2, so naive
quantization is lossless and the rotation strictly destroys that.

![Why the rotation loses](docs/figures/06_rotation_mechanism.png)

The quantizer step is set by the **span** of what it must cover (dashed lines).
On a spiky vector the rotation collapses that span — two spikes get smeared
across all 64 coefficients — and error drops. On a real pixel block there are no
spikes to smear, so the rotation only *widens* the span, from 27.0 to 34.0, and
error rises. Same operation, opposite outcome.

**Why, in one number.** For a uniform quantizer whose range comes from a block's
peak magnitude,

```
NMSE = incoherence² / (3 · (2^bits − 1)²)        incoherence = √n · ‖x‖∞ / ‖x‖₂
```

so the quantizer's efficiency *is* the incoherence of its input. A randomised
Hadamard rotation replaces whatever incoherence the input had with a
content-independent value — measured 2.61 for n=64, asymptotically √(2 ln n) =
2.88. It is a **variance-reduction device, not a compaction device**: it helps
only when the input is spikier than random, is neutral at that fixed point, and
*hurts* below it. DC-removed 8x8 pixel blocks of all three frame types measure
1.2–2.3, i.e. already flatter than a random rotation would make them.

The prediction is falsifiable and it holds. Sweeping k-sparse vectors from spiky
to dense at 4 bits:

| input | incoherence | rotation gain (min/max range) | (norm-based range) |
|---|---|---|---|
| k=1 spikes | 7.12 | +11.15 dB | +16.54 dB |
| k=4 | 6.19 | +8.25 dB | +12.20 dB |
| k=16 | 4.23 | +4.17 dB | +6.50 dB |
| k=64 (dense Gaussian) | 2.61 | **−0.00 dB** | **−0.00 dB** |

![Rotation crossover](docs/figures/07_rotation_crossover.png)

The gain decays monotonically and hits exactly zero at the rotation's own fixed
point, then goes negative below it — which is where the pixel-block results sit.
The middle panel quantifies how badly: **83% of Perlin blocks, 96% of gradient
blocks and 100% of checkerboard blocks are already flatter than the rotation's
fixed point**, so for them it is moving in the wrong direction.

**Where the rotation does earn its place**, and what to use it for:

- Sparse/spiky residual coding: +4 to +16 dB at 4 bits.
- Fixed-rate quantization with minimal side info. The `per_block_norm` range mode
  transmits only each block's L2 norm (16 bits, half of what min/max costs) and
  derives the range as ±3σ. That rule only works *because* of the rotation:
  without it, spiky blocks clip catastrophically (measured 42x worse MSE, from
  209x the clipped-sample fraction). This is the setting the randomised-Hadamard
  argument is actually about.

Recommendation for Sphere Studios: **do not ship the Hadamard rotation for
pixel-block editorial proxies.** Spend the complexity on a decorrelating
transform (DCT or the 5/3 wavelet) instead, which attacks energy compaction —
the thing that is actually available in image blocks. Keep the rotation for
residual coding and for norm-based fixed-rate paths.

### 4. Crossover: where the proxy becomes "visually lossless"

Smallest bit-width reaching 40 dB (equirect 512x256, per-block ranges):

| frame type | naive | rotated |
|---|---|---|
| gradient | 2 bits (2.91x) | 2 bits (2.91x) |
| checker | 2 bits, exact | 6 bits (1.19x) |
| perlin | 3 bits (2.13x) | 3 bits (2.13x) |

40 dB is the conventional 8-bit rule of thumb and nothing more. PSNR models no
perceptual masking, and for headset viewing the relevant error is over the
*viewport*, not the whole sphere. **WS-PSNR** (solid-angle weighted) is reported
alongside every figure because plain PSNR on an equirect frame over-weights the
poles by up to 163x; on these frames it runs ~0.3–1.3 dB below plain PSNR.

Budget **3–4 bits/dimension** for editorial proxies of real textured footage, and
confirm by eye before trusting it.

### 5. Retrieval: geometry-aware multi-vector embeddings

`codec360.embeddings` builds a fixed-size, region-indexed representation of a
spherical content field: patches are weighted by their **exact** per-pixel
solid angle (the same `codec360.projections` functions the compression side
verifies to sum to 4π steradians), pooled into regions of equal solid angle
rather than equal pixel count, and reduced to `n_lat * n_lon` region vectors.
Because region membership is a pure function of true `(theta, phi)`, the same
region index means the same physical wedge of the sphere regardless of which
projection produced it — which is what lets a cubemap-built representation and
an equirect-built representation of the same content be compared index-to-index
without any alignment step (`scripts/embeddings_demo.py`).

**Section 7 simulation.** Does that cross-projection correspondence actually
buy more discrimination than a naive equal-pixel-count grid over each
projection's own layout? At a 4×4 region grid, on the repo's three canonical
content types (`gradient`, `checker`, `perlin` — same generators and naming
as §2's table), comparing every (equirect, cubemap) pair's same-index cosine
similarity:

| metric | equal-solid-angle | equal-pixel-count |
|---|---|---|
| same-content mean similarity | 0.9998 | 0.9990 |
| different-content mean similarity | 0.8683 | 0.8657 |
| discrimination margin | 0.1314 | 0.1333 |

![Embeddings simulation](docs/figures/embeddings-simulation-results.png)

**This does not reproduce the disclosure's earlier ~4.5x margin ratio** (there,
~0.65 equal-solid-angle vs ~0.14 equal-pixel-count) — measured here, the two
schemes are statistically indistinguishable (0.99x). The reason is visible in
the table: `gradient`, `checker`, and `perlin` are so different from each
other in local patch statistics (mean/std/gradient, from the deliberately
untrained `ProxyDescriptorEncoder`) that both region schemes already
discriminate them almost perfectly — the encoder's own signal-class
sensitivity dominates the margin, leaving no room for the region scheme to
matter. A follow-up run against five near-duplicate items (same `perlin`
texture family, different seeds) instead collapsed *both* schemes' margins
towards zero, meaning `ProxyDescriptorEncoder` cannot tell similar instances
apart well enough for either scheme's region correspondence to show up as a
discrimination advantage.

The earlier ~4.5x number was measured with a standalone ad hoc content
generator (`make_content_field`, five random low-order angular harmonics per
item — deliberately not reused here per this repo's generator conventions)
and an independently reimplemented, unverified solid-angle formula; neither
substitution was expected to be free, but a materially different finding is
reported rather than adjusted to match. The honest reading: the
region-correspondence mechanism is real and structurally necessary for
cross-projection comparison to mean anything at all (§7's demo still retrieves
the correct item), but this repo's canonical content types and hand-crafted
encoder are the wrong instrument to size *how much* discrimination margin it
buys — that needs either content genuinely similar enough to need
solid-angle-correct pooling to tell apart, or a trained encoder sensitive
enough to notice.

**What's not here.** Module 115 (multi-axis resampling for axis-invariance)
carries real prior-art risk against the Spherical CNN / gauge-equivariant
literature and needs a decision with patent counsel before any implementation
effort; a trained-encoder benchmark on real (non-synthetic) footage is the
natural next step but is out of scope for this verification pass; feature
standardization before similarity scoring (the disclosure's Section 7 used a
global z-score fit, which it reported as enlarging the margin) is a
reasonable small addition but was not required to verify correctness here.

## Design notes

### How the master path is made bit-exact

The ordinary 2-point Hadamard step `(a,b) → (a+b, a−b)` grows the dynamic range
by a bit per stage, and its normalised form `((a+b)/2, a−b)` loses the low bit.
The fix is the reversible S-transform, a two-step lifting factorisation:

```
forward:  d = b − a          inverse:  a = s − floor(d/2)
          s = a + floor(d/2)           b = d + a
```

Each step updates one channel using only a *rounded* function of the other,
un-updated channel, so the rounding is exactly reproducible by the decoder.
Composed over the standard radix-2 butterfly network this gives an
energy-compacting, exactly invertible integer transform in O(n log n).
`np.floor_divide` is used rather than a right shift so negative-value semantics
are floor by definition on every platform.

The entropy coder is `constriction`'s range coder (not hand-rolled). What this
project contributes is the model: exp-Golomb-style magnitude bucketing into a
64-symbol alphabet plus raw low bits, with one probability table per subband
level and per intra/difference frame class. Tables are measured and transmitted
(two-pass, semi-adaptive) so whole numpy arrays can be coded in one call instead
of a per-symbol Python loop — **and the table bytes are counted in every ratio
reported here.**

### What is deliberately out of scope

- **Motion-compensated inter-prediction** — stub only. `temporal.py` defines the
  `MotionModel` interface a real predictor must satisfy and documents the two
  things that make it a project rather than a drop-in: camera pan is a *rotation
  of the sphere*, which in equirect becomes a latitude-dependent shear (worst
  exactly where equirect is already worst); and any sub-pixel interpolation must
  be bit-specified or the master path silently stops being lossless.
- **HEALPix / octahedral projections** — cubemap is sufficient to make the
  sampling-density point quantitatively.
- **Projector calibration / warp metadata** — a geometric problem, separate from
  pixel compression; deliberately not conflated into the codec.
- **GPU acceleration** — CPU numpy throughout.

Two smaller known gaps, both measured rather than assumed:

- Cubemap faces are packed into a 3x2 grid, so blocks straddling an internal seam
  see a discontinuity that is not there on the sphere. Production codecs pad face
  borders with reprojected neighbours; the cost of not doing so shows up as the
  cubemap column running slightly behind equirect in the ratio table.
- The proxy path is intra-only. The residual experiments quantize residual frames
  directly rather than running a closed-loop temporal proxy, so they measure the
  rotation's effect on residual statistics without modelling error feedback.
