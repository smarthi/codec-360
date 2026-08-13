# codec-360 — design decisions and evidence

Every non-obvious choice in the prototype, the alternative it was chosen over,
and the measurement that justifies it. Where a choice is not backed by a
measurement, that is stated.

`ALGORITHM.md` specifies *what* the codec does. This document records *why*, and
is the place to look before changing something that appears arbitrary.

Measurements are from `scripts/run_report.py` at its default size (equirect
512×256, cubemap 6×128², 48-frame sequence) unless noted, on the development
machine, reproducible from a seed.

---

## 1. Structure

### 1.1 Two subpackages that share nothing rate-related

**Chosen:** `codec360.lossless` and `codec360.proxy` as independent subpackages.
Content generation, projections, and metrics sit in top-level modules that both
import.

**Over:** one codec with a `lossless=True` flag, or a shared transform layer with
a quantizer that can be set to unity.

**Why:** the two failure modes are asymmetric and both are silent. A quantizer
leaking into the master path is a data-loss bug that a tolerance-based test would
not catch. A lossless constraint leaking into the proxy path silently caps its
compression with no error anywhere. A test asserts neither subpackage imports the
other, so the separation cannot erode by accident.

**Cost:** the two paths each have their own Hadamard implementation — one
integer, one floating point. This is deliberate duplication. They are genuinely
different algorithms that happen to share a butterfly topology, and merging them
would mean one codebase with two numeric regimes, which is how a rounding
assumption ends up in the wrong place.

### 1.2 Synthetic signals are functions of direction, not stored images

**Chosen:** a spherical signal is a callable from unit vectors to values.
Projections sample it at their own pixel centres.

**Over:** generating one equirect image and resampling it into the cubemap.

**Why:** resampling would inject interpolation loss into the test content itself,
so any error measured downstream would be a mixture of codec error and harness
error — and the cubemap would be systematically penalised because it is the one
that got resampled. Sampling a continuous function means the harness contributes
zero error and the two projections are on equal footing.

The resampling helpers (`equirect_to_cubemap`, `cubemap_to_equirect`) exist for
the real-footage case where only a pre-stitched equirect master is available, and
are not used by the synthetic harness.

**This only works if the callable is genuinely pure in its argument.** A signal
whose value at a direction depends on what *else* was sampled in the same call is
not one field sampled two ways, it is two fields — and the whole argument above
collapses. That is not a hypothetical: the Perlin signal had exactly this defect
(§5.5). The invariant is now asserted in the tests and printed in the report.

### 1.3 Perlin noise is evaluated in 3D on the direction vector

**Over:** 2D noise in equirect coordinates, which is cheaper.

**Why:** 2D noise in equirect space is discontinuous at the longitude wrap and
degenerate at the poles. That would put seams into the test content that a codec
would then be measured on, confounding content artefacts with codec artefacts —
and it would do so exactly at the poles, which is where the projection comparison
is most interesting.

---

## 2. Geometry

### 2.1 Exact closed-form solid angles

**Chosen:** `Omega = Delta_phi * (cos theta_0 - cos theta_1)` for equirect, and
four-corner inclusion-exclusion with `atan2` for the cubemap.

**Over:** the small-angle approximation `Omega ≈ sin(theta) * Delta_theta * Delta_phi`.

**Why:** the entire claim of the density section is a *quantitative* comparison,
and the small-angle form is worst precisely at the poles where the interesting
behaviour is. The exact forms are verified in the tests to sum to `4*pi` to nine
decimal places, which is also what catches off-by-one errors in the edge
arithmetic — a bug that the approximation would hide inside its own error.

**Payoff:** the measured non-uniformity matches the closed form `1/sin(pi/2H)` to
four significant figures at every resolution tested (162.973 versus 162.976 at
H=256), and the sample-overhead figures match `pi/2` and `6/pi` to six digits.
The analysis is arithmetic, not curve-fitting.

### 2.2 Cubemap faces packed into a 3×2 grid — a known cost

**Chosen:** pack the six faces into one `(2N, 3N)` image.

**Why:** both codec paths take 2D arrays, and a layout is needed.

**Known cost, not hidden:** adjacent faces in the grid are not adjacent on the
sphere, so blocks straddling an internal seam see a discontinuity that does not
exist in the scene. Production codecs pad face borders with reprojected
neighbours. Not doing so is visible in the results — the cubemap column runs
consistently behind equirect in the ratio table (4.18× versus 4.69× on the
gradient, 1.74× versus 1.86× on Perlin). Part of that gap is the seams and part
is the 21.6% larger sample count; the experiment as built does not separate them.

---

## 3. Master path

### 3.1 Lifting Walsh-Hadamard rather than the 5/3 wavelet

The brief allowed either. **Chosen:** lifting-based integer WHT.

**Why:** the proxy path needs a floating-point Hadamard for the randomised
rotation regardless, so choosing the Hadamard for the master path means the two
paths share a structural story — the same butterfly topology, one in exact
integer arithmetic and one in floating point — while keeping their code and their
numerics completely separate. Choosing the 5/3 wavelet would have meant two
unrelated transforms and no such through-line.

**Not claimed:** that the WHT compacts energy better than 5/3. It almost
certainly does not on natural imagery. This is a defensible-but-unmeasured
choice, and the honest position is that the master path's ratios would probably
improve with a 5/3 or DCT-family transform. See §6.2.

### 3.2 `np.floor_divide`, never `>> 1`

**Why:** the lifting step's exactness (`ALGORITHM.md` §6.1.1) requires only that
the rounding be *deterministic and identical on both sides*. A right shift on
negative integers is an arithmetic shift in CPython and NumPy, which happens to
be floor — but it is a property of the implementation rather than of the
specification, and it varies across languages and dtypes. Writing `floor_divide`
makes the semantics part of the algorithm.

Cost: measurably nothing at these sizes.

### 3.3 Rows, then columns — and the inverse in the opposite order

**Why it matters:** the two passes **do not commute** once rounding is involved.
Inverting rows-then-columns produces output that is plausible and almost correct,
which is the worst kind of wrong. There is a dedicated round-trip test rather
than relying on the end-to-end test to catch it, because the end-to-end test
would catch it only for some inputs.

### 3.4 Edge-replicate padding, not zero padding

**Why:** a zero pad injects a large artificial step edge into every boundary
block, which the transform then spends real bits describing. Replication makes
the padded region flat and nearly free. The unpadded dimensions travel in the
header so the decoder crops.

### 3.5 Naive differencing; motion compensation stubbed

**Chosen:** first-order integer differencing, with `MotionModel` defining the
interface a real predictor would satisfy.

**Why not build it:** stated in the brief as out of scope, and there are two
reasons it is a project rather than a patch, both specific to the spherical
setting. Camera pan is a *rotation of the sphere*, which in equirect becomes a
latitude-dependent shear plus a polar wrap — so plane block matching mispredicts
worst exactly where equirect is already worst. And any sub-pixel interpolation
filter must be specified to the bit and computed identically on both sides, or
the master path silently stops being lossless.

**What it is worth:** differencing alone buys **31.2×** over intra coding
(58.18× versus 1.87× on the 48-frame sequence). Separately, LZMA on raw frames
reaches 61.28× — beating this codec — and its unbounded string matching is acting
as a crude motion-compensated predictor on the translating object. That gap is a
direct estimate of what real motion compensation is worth here, which is why the
comparison is reported rather than buried.

### 3.6 Two-pass semi-adaptive tables, not backward-adaptive

**Chosen:** measure probability tables from the data, transmit them in the
payload header.

**Over:** backward adaptation, which needs no header at all.

**Why:** a backward-adaptive coder must update its model after every symbol. In
Python that is a per-symbol interpreted loop and roughly a 100× slowdown, whereas
the two-pass scheme encodes whole NumPy arrays in one call. This is a
prototype-language constraint, stated as such — in C the choice would likely go
the other way.

**Kept honest:** the transmitted table bytes are counted in **every** compression
ratio this project reports. Nothing is measured against a hypothetical
zero-overhead header.

**Evidence the model is not leaking rate:** actual bits divided by the model's
own entropy bound is 1.000 on the intra sequence, 1.002 on a Perlin frame, and
1.012 on the differenced sequence. The range coder is performing at its model, so
remaining rate is in the *model*, not the coder — which is where to look for
improvements.

### 3.7 Magnitude bucketing into a 64-symbol alphabet

**Chosen:** zigzag, then split into `k = bit_length(u)` and `k-1` raw low bits.
Buckets get per-context adaptive tables; low bits get a uniform model.

**Over:** a flat alphabet over coefficient values.

**Why:** transform coefficients are unbounded and extremely heavy-tailed, so a
flat alphabet is not representable, let alone efficient. The bucket carries
nearly all the statistical structure in 64 symbols; the within-bucket low bits
are close to uniform and cost essentially nothing to model. Standard practice in
real codecs for exactly this reason.

Chunking the raw bits at 16 bits is a `constriction` constraint — its `Uniform`
model requires size below `2**24`.

### 3.8 Contexts are subband level × frame class, and are never transmitted

**Chosen:** context = 2D subband level (4 levels at `B=8`) crossed with intra
versus difference frame. Frame 0 gets its own disjoint range.

**Why the split:** intra and difference coefficient magnitudes differ by orders
of magnitude. Sharing tables across them wastes real rate.

**Why not transmitted:** the context array is a pure function of
`(T, H, W, B, mode)`, all of which are in the header. The decoder rebuilds it, so
the context model is free. This is the reason the context design could be made
finer without a rate penalty — an available improvement noted in §6.2.

### 3.9 Block skip flags — not optional

**Chosen:** one flag per block, coded with the direct coder; blocks flagged zero
emit no coefficient symbols.

**Measured** by stubbing `_skip_flags` to mark everything significant:

| content | flags off | flags on | gain |
|---|---|---|---|
| 12 frames, 128×64 | 10.17× | 12.00× | 1.18× |
| 48 frames, 512×256 | 39.64× | **58.18×** | **1.47×** |

Both variants verified bit-exact, so this is a pure rate win.

![Temporal stage and skip flags](docs/figures/04_lossless_temporal.png)

Panel (c) is why the number is so large: on a typical frame of this sequence only
**1.9%** of blocks contain a nonzero coefficient.

**Why it is structural rather than an optimisation:** on 60fps content most
blocks of a temporal residual are *identically* zero, and without the flag the
coder pays a fraction of a bit for each of the 64 zero coefficients in every one
of them. LZ77 gets the same redundancy for free by matching whole repeated
frames. Without the flag this codec loses to plain LZMA (39.49× against 61.28×)
by a wide margin; with it the gap narrows to 58.18× against 61.72×. A block codec
with no skip mechanism is not competitive on static content at all.

### 3.10 Three coding modes with a size race

**Chosen:** try `TRANSFORM`, `BYPASS`, and `STORED`; keep the smallest.

**Measured** on the 512×256 checkerboard — a 2-valued image, 128.0 KiB raw:

| mode | size | |
|---|---|---|
| `TRANSFORM` | 56.9 KiB | the transform *inflates* a 2-symbol image into wide-magnitude coefficients |
| `BYPASS` | **16.1 KiB** | models the value alphabet directly; chosen |
| `STORED` | 128.0 KiB | the ceiling |

![Coding mode selection](docs/figures/05_lossless_modes.png)

**Why:** the block transform is not universally a win, and the failure is not
subtle — it is a 3.5× rate penalty on near-Nyquist two-level content. An archival
codec that can inflate its input is not acceptable, and `STORED` turns "never
expands" from an observation into a guarantee: output is at most raw bytes plus a
27-byte header, always.

**Cost:** a few milliseconds of extra encode time and one header byte. The size
race also produces a free diagnostic — `return_sizes=True` reports every
candidate, which is how the table above was made.

**`BYPASS` is 8-bit only** because a 16-bit alphabet needs a `2*(2**17-1)`-byte
table per context, which would dwarf any payload. Requesting it explicitly at
16-bit raises; leaving the mode unspecified skips it silently.

### 3.11 One entropy stream for the whole group of pictures

**Why:** a single set of probability tables is amortised across all frames rather
than paid per frame. At 48 frames that is a 48× reduction in table overhead. The
cost is that the GOP is not randomly accessible — decoding frame 40 requires
decoding frames 0–39. Acceptable for an archival master, and it would not be for
an editorial format, which is one more reason the proxy path is separate.

### 3.12 `roundtrip` raises rather than returning a flag

**Chosen:** `AssertionError` on any non-bit-exact reconstruction, reporting the
number of differing samples and the worst absolute error.

**Why:** `bit_exact=False` is not metadata, it means the bitstream must not be
used. A master that is "almost" lossless is not a master. `verify=False` exists
for tests that deliberately probe failure handling.

---

## 4. Proxy path

### 4.1 Butterfly FWHT, not a Hadamard matmul

**Over:** `scipy.linalg.hadamard(n) @ x`.

**Why:** the matmul is `O(n^2)` in both time and memory per block size, which
stops being viable well before the block sizes this prototype sweeps. The
butterfly is `O(n log n)` with no matrix materialised. A test asserts the scaling
is subquadratic, so the property is enforced rather than assumed.

`scipy.linalg.hadamard` *is* used — in the tests, as an independent reference for
small `n`. That is the right place for an `O(n^2)` implementation: a slow
reference is exactly what you want to check a fast implementation against.

### 4.2 Orthonormal normalisation

**Why beyond convenience:** an orthonormal rotation preserves the L2 norm, so
quantization error measured in the transform domain equals quantization error in
the pixel domain. Without that, the rotated-versus-naive MSE comparison would be
confounded by a scale factor, and the central experiment would not mean anything.
It also makes the transform its own inverse.

### 4.3 The random signs are essential

**Chosen:** `H @ D` with a Rademacher diagonal from a shared seed.

**Over:** a plain Hadamard transform.

**Why:** the plain Hadamard is a fixed orthonormal matrix, and there are inputs
it maps to something *worse* conditioned than the input — a checkerboard block,
whose energy it collapses onto a single coefficient. Randomising the signs makes
the bad cases a measure-zero coincidence rather than a property of the content,
which is what turns "usually helps" into a distribution-free statement.

The seed is shared by both sides, so the rotation costs **zero bits**.

### 4.4 DC removal, charged to both arms

**Chosen:** subtract the per-block mean before rotating; transmit it as one
`float16` per block; charge those 16 bits per block to the rotated *and* the
naive arm.

**Why:** without it the comparison is rigged in the baseline's favour on image
data. Pixel blocks sit on a large positive offset; a min/max range absorbs that
offset for free, while the rotation concentrates it into a single coefficient of
magnitude `sqrt(n) * mean` that inflates the quantizer step for the whole block.
The first version of this experiment showed the rotation losing dramatically for
exactly this reason, which was a property of the setup rather than of the
rotation.

Removing the DC is also just what real transform codecs do with it.

**Note the result survived the fix.** After making the comparison fair, the
rotation still loses — by 1.37 dB rather than dramatically. Fixing a rigged
experiment made the negative result smaller and trustworthy instead of making it
go away.

### 4.5 Quantizer ranges held at `float16`

**Why:** `float16` is what a bitstream would carry. Keeping full-precision ranges
in the encoder while charging for `float16` in the rate would make every reported
error figure optimistic. The encoder dequantizes from exactly the values the
decoder will see, so the reported errors include the range-rounding error.

### 4.6 Three range modes, because that *is* the experiment

**Chosen:** `per_block` (min/max, 32 bits/block), `per_block_norm` (L2 norm, 16
bits/block, range `±3σ`), `global` (32 bits total).

**Why all three:** which quantity the range may depend on is the single variable
that decides whether the rotation helps. This is not a configuration surface, it
is the independent variable.

- `per_block` is the **strongest** form of the naive baseline: it adapts to local
  dynamic range *and* to one-sidedness, so a mostly-zero residual block with a
  positive bump gets `[0, peak]` rather than `[-peak, peak]`. A rotation destroys
  that one-sidedness. Choosing a weaker baseline would have manufactured a win.
- `per_block_norm` is what the randomised-Hadamard argument is actually about.
  Half the side info, and the `±3σ` rule works *only* because the rotation makes
  coefficients near-Gaussian with `σ = ||x||_2/sqrt(n)`. Measured on 1-sparse
  spiky vectors at 4 bits: dropping the rotation costs **42.4× worse MSE**,
  driven by **209×** the clipped fraction (incoherence 7.09 before the rotation,
  1.69 after). Reproduce with `_spiky_vectors(k=1, seed=44)` from
  `tests/test_proxy.py`.

**The headline negative result is a direct consequence of picking the strong
baseline for the headline table.** `ALGORITHM.md` §6.3 derives the 1.37 dB loss
and predicts it to within 0.04 dB.

### 4.7 Two compression ratios reported, and clipping never silent

`compression_ratio` is fixed-rate — what the bitstream costs with no entropy
coding. `entropy_compression_ratio` uses the measured zeroth-order entropy of the
quantizer indices, which is optimistic (no real coder hits its model's entropy)
but is the fairer number when the rotation changes the index *distribution* as
well as the error. Reporting only one of them would flatter one arm.

The `delta/2` error bound covers only values *inside* the range, so the clipped
fraction is reported on every result and is never allowed to be silent.

`ProxyResult` has no method returning a compression ratio without an error figure
attached. That is enforced by the dataclass's shape, not by convention.

---

## 5. Bugs found, and what they changed

Recorded because each one changed a result or a test, not for completeness.

### 5.1 The FWHT was mutating its input

`np.ascontiguousarray` returns *the same object* when its input is already
contiguous. The butterfly then updated through a reshaped view of the caller's
array, corrupting the input — and, worse, making the self-inverse test vacuous,
since it was comparing a mutated array against itself.

**Fix:** `np.array(..., copy=True, order="C")` in `fwht`, `wht_int`, and
`inverse_wht_int`, with a comment at each site explaining that the copy is
load-bearing. Tests now `.copy()` before comparing.

**Why it matters:** in `wht_int` this was a latent bit-exactness bug in the master
path. The copy is not defensive style; removing it breaks correctness.

### 5.2 Module and function sharing a name

`codec360/proxy/fwht.py` containing `fwht()`, and `quantize.py` containing
`quantize()`, made `from codec360.proxy import fwht` ambiguous — it resolved to
whichever the package `__init__` bound last, producing
`AttributeError: 'function' object has no attribute 'fwht'`.

**Fix:** renamed to `hadamard.py` and `quantizer.py`.

### 5.3 Sparse test vectors were degenerate

`_k_sparse` produced exactly-zero vectors outside the support, so a min/max
quantizer could represent them *exactly* and the rotated-versus-naive comparison
was measuring an artefact of the generator.

**Fix:** added a small dense noise floor, making the sparsity model realistic. The
assertion was also loosened from `mse < naive/100` to `mse < naive/10`, which
still represents a decisive win without depending on the noise floor's exact
scale.

### 5.4 A test that was asserting the wrong thing

`test_master_path_beats_every_generic_compressor` failed: LZMA on raw frames beat
the codec. The initial reading was "bug in the codec".

**Actual cause:** the synthetic frames have *exact long-range* structure —
near-identical rows, an exactly periodic checkerboard — that LZ77 matches across
a whole frame and an 8×8 block transform cannot see. Real footage has neither.

**Fix:** two changes. The block skip flag was implemented (§3.9), which was a real
missing feature the failure surfaced and which closed most of the gap. And the
test was rewritten as
`test_generic_compressors_beat_the_block_codec_on_synthetic_structure`, asserting
the finding rather than the wish.

**The takeaway is now in the README:** absolute ratios on this harness are not a
performance forecast. The harness is for verifying correctness and comparing
codec variants against each other.

### 5.5 The Perlin signal was not a function of direction

`fbm_sphere` normalised its output to [0, 1] using the min and max **of the batch
of directions it was handed**. That makes the "signal" a function of the sampling
grid, not of the sphere: the same direction evaluated alone, inside an equirect
grid, and inside a cubemap grid returned 0.5000, 0.5159, and 0.5144.

This contradicted the premise of §1.2 directly. Equirect and cubemap were not
sampling one continuous field at their own pixel centres; they were sampling two
fields differing by an affine rescaling, so every equirect-versus-cubemap number
was measuring that rescaling as well as the projection.

**Fix:** the affine map is now calibrated once per parameter set against a fixed
128k-point Fibonacci-sphere probe and cached (`_fbm_normalisation`). The probe is
deliberately neither an equirect nor a cubemap grid, so the calibration does not
privilege either projection. A 2% margin keeps the finite probe from clipping
real samples — measured clipping is 0.0000% on both projections at report sizes,
with ~96% of the [0, 1] range still used.

**What it changed:** Perlin ratios moved by about 1% (equirect 1.84× → 1.86×,
sequence 57.72× → 58.18×) and Perlin proxy PSNRs by ~0.3 dB. No conclusion moved.
The value is that the projection comparison now measures what it claims to.

**Why nothing caught it:** the existing determinism test sampled the *same* grid
twice and agreed. `test_signals_are_pure_functions_of_direction` now evaluates
fixed probe directions alone and embedded in each projection's grid and demands
exact equality — the report prints the same check, currently 0.

### 5.6 The "lossless AV1" baseline was lossy

Covered in §6.1: ffmpeg silently discarded `-lossless 1` and encoded at CRF 32,
so a lossy encode was reported at 12.9× under a lossless label. Caught by the
decode-back verification rather than by reading the flag. Two of these bugs
(§5.1, §5.5) were latent because a test compared something against itself; this
one was latent because nobody ran the code path at all — the numbers had only
ever been produced on a machine without ffmpeg.

---

## 6. Known caveats and open items

### 6.1 Caveats in what is reported

**`incoherence()` uses `||x||_inf`, but `per_block` mode's step comes from
`(max - min)/2`.** These differ whenever a block is not symmetric about its mean.
On DC-removed Perlin blocks the span-based statistic is 1.961 against the
reported incoherence of 2.240, so **the reported incoherence understates the
naive arm's advantage by about 1.2 dB**. The metric is still the right one for
the theory — it is what the closed-form NMSE expression is written in, and it is
range-mode independent — but a prediction made from it will be optimistic about
the rotation in `per_block` mode. `ALGORITHM.md` §6.3.3 does the calculation
correctly and matches the measurement to 0.04 dB.

**`entropy_bound_bits` excludes skipped blocks and container headers,** so
`coder_efficiency` slightly *overstates* coder overhead. It exists to catch rate
leaking out of the entropy stage, not to be a rate model.

**The proxy path is intra-only.** The residual experiments quantize residual
frames directly rather than running a closed-loop temporal proxy, so they measure
the rotation's effect on residual statistics without modelling error feedback.

**40 dB "visually lossless" is a rule of thumb.** PSNR models no perceptual
masking, and for headset viewing the relevant error is over the *viewport*, not
the whole sphere. WS-PSNR is reported alongside everything because plain PSNR on
an equirect frame over-weights the poles by up to 163×; on these frames it runs
0.3–1.3 dB below plain PSNR.

**Verify the encoder, do not trust its flag.** The external baselines decode
their own output back and compare bytes before reporting a ratio. This was
originally defensive; it turned out to be load-bearing. ffmpeg 8.0 accepts
libaom's top-level `-lossless 1`, drops it with only an info-level "Codec
AVOption lossless has not been used for any stream", and encodes at the default
CRF 32 instead — so the "lossless AV1" baseline was a *lossy* encode reporting
12.9× where the genuine one gets 6.0×, an overstatement of more than 2× in the
direction that flatters the baseline. The fix is `-aom-params lossless=1`, which
routes through libaom's private options; a test now asserts all three encoders
survive the decode-back check, and a failed verification disqualifies the ratio
rather than merely annotating it.

The lesson generalises past this one flag: an encoder that silently ignores an
option it does not recognise will happily produce a number, and a number under
the wrong label is worse than a missing one. If ffmpeg is absent, each comparison
reports itself unavailable with a reason and everything else still runs.

### 6.2 Improvements the measurements point at

Ordered by expected value, each with the evidence that suggests it.

**This ranking was re-ordered once already.** Items 1 and 2 below used to be 2
and 3, behind the transform swap. Real footage moved them
([`FISHEYE_DEMO.md`](FISHEYE_DEMO.md) §2): on the synthetic harness the master
path looked competitive with LZMA, and on real frames it lands 1.55× behind FFV1
and lossless AV1. The original ranking was made entirely on synthetic evidence,
which is exactly the kind of thing that harness is worst at.

1. **Spatial prediction in the master path.** The largest measured gap and the
   only one where a specific missing stage is identified. FFV1 and lossless AV1
   both run a median/gradient predictor over already-decoded neighbours ahead of
   their entropy stage; this codec has a block transform and no spatial
   prediction at all, and trails them by ~1.55× on real footage where it trailed
   LZMA by only 1.06× on synthetic. Note the attribution is inferred from what
   those codecs do, not demonstrated — nobody has added a predictor here and
   watched the gap close, and that experiment is cheap.
2. **Motion compensation.** LZMA's string matching already beats the temporal
   stage on the translating object (61.72× versus 58.18×), which puts a floor on
   what a real predictor is worth. The `MotionModel` interface is in place. Real
   footage weakens the *measurement* rather than the case: at 64.5% of samples
   changing between sampled frames versus 1.2% synthetic, neither number pins
   down the 60fps case.
3. **Replace the WHT with a DCT or 5/3 wavelet in the master path.** Coder
   efficiency is 1.000–1.012, so the remaining rate is in the *model*, not the
   coder. The WHT was chosen for structural symmetry with the proxy path (§3.1),
   not for compaction. Still worth doing, but it is a refinement of a stage that
   exists, where items 1 and 2 add stages that do not.
4. **A finer context model.** Contexts cost zero bits (§3.8), so adding
   neighbour-magnitude or significance context is free in rate. Currently only
   subband level × frame class.
5. **Face-border padding for the cubemap** (§2.2), worth some part of the
   0.5×–0.1× gap against equirect.
6. **Single-pass context grouping in the entropy stage.** It currently makes
   `n_contexts` masked passes over the whole array instead of one. Not a
   bottleneck at prototype resolutions, but it is `8×` more memory traffic than
   necessary.

**Tested and rejected, so it does not get retried.** Polar remapping of a
fisheye disc, to make its rotating anisotropy axis-aligned and let non-square
blocks track it ([`FISHEYE_DEMO.md`](FISHEYE_DEMO.md) §5). Flattening a disc
cannot hold both the sample count and the rim resolution, so it carries a
35.99 dB interpolation ceiling that the Cartesian baseline beats at 3 bits — and
under that ceiling block shape stops mattering entirely (8×8, 4×16 and 16×4
within 0.22 dB). Log-polar would be worse still: for an equidistant lens plain
polar is already linear in θ, and log-polar spends more samples at the disc
centre, which already has the largest solid angle per pixel.

### 6.3 The throughput gap is real

Measured master-path encode is 16.6 Msample/s, which extrapolates to **2.0 fps at
4096×2048 and 0.49 fps at 8192×4096** — roughly **30× short of 60fps at 4K and
120× short at 8K**.

This is a NumPy prototype whose inner loops are vectorised but whose entropy
coder is driven from Python. The gap is an engineering gap rather than an
algorithmic one, but it is a real gap and nothing in this project should be read
as a real-time claim.
