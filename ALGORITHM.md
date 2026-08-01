# codec-360 — algorithm specification

This document specifies the whole prototype: the geometry it operates on, both
codec paths end to end, the bitstream each produces, and the three derivations
the design rests on.

`README.md` is the companion *results* document — what the measured numbers are
and what they mean. `DECISIONS.md` records why each choice was made and what was
measured to justify it. `JACOBIAN_EXPERIMENTS.md` covers the three
geometry-driven encoding stages and what each was worth. This document is the
*what*: enough detail to reimplement either path from scratch and produce
byte-identical output.

**Reading order.** Section 1 is a summary for reviewers who want the shape of
the thing and the status of each claim. Sections 2–5 are the specification
proper, written for implementers. Section 6 collects the derivations. Sections
7–9 cover complexity, verification, and scope.

**Figures.** Every figure in this document is generated from the real codebase
on real synthetic content, with fixed seeds — none are illustrative-only.
Regenerate them with:

```bash
python scripts/make_figures.py                       # -> docs/figures/ 01-08
python scripts/run_jacobian_report.py --figures      # -> docs/figures/ 09-11
```

---

## 1. Summary for reviewers

The prototype implements two codec paths that share an input stage and share no
rate-distortion machinery at all.

```mermaid
flowchart TB
    S["spherical signal<br/><i>f: direction → value</i>"] --> PR{{"projection"}}
    PR -->|equirectangular| IMG["integer frames<br/>(T, H, W) uint8/uint16"]
    PR -->|cubemap 3x2 grid| IMG

    IMG --> M
    IMG --> P

    subgraph M ["MASTER PATH — archival, bit-exact"]
        direction TB
        M1["temporal integer differencing"] --> M2["reversible integer WHT<br/>on 8x8 blocks"]
        M2 --> M3["per-block skip flags"]
        M3 --> M4["context-modelled range coding"]
        M4 --> M5{{"try all 3 coding modes,<br/>keep the smallest"}}
    end

    subgraph P ["PROXY PATH — editorial, bounded error"]
        direction TB
        P1["tile into length-64 vectors"] --> P2["subtract per-block mean"]
        P2 --> P3["randomised Hadamard rotation<br/><i>optional — this is the experiment</i>"]
        P3 --> P4["uniform scalar quantization"]
        P4 --> P5["dequantize, unrotate, restore mean"]
    end

    M5 --> OUT1["bitstream<br/><b>decode == input, bit for bit</b>"]
    P5 --> OUT2["reconstruction +<br/><b>(ratio, error) pair</b>"]

    style M fill:#eef4ff,stroke:#4a76c4
    style P fill:#fff0ee,stroke:#c4614a
    style OUT1 fill:#e8f5e9,stroke:#3a7d44
    style OUT2 fill:#e8f5e9,stroke:#3a7d44
```

Every stage of the master path is an integer bijection, so bit-exactness is a
structural property rather than a tolerance that happens to be met. The proxy
path's only lossy stage is the quantizer, and its error is bounded and measured
at every operating point.

**Master path** (`codec360.lossless`) — for archival and legal masters.
Frame-to-frame integer differencing, then a reversible integer Walsh-Hadamard
transform on 8×8 blocks, then context-modelled range coding of the
coefficients. Every stage is an integer bijection, so reconstruction is
bit-exact by construction rather than by tolerance. The encoder additionally
tries two non-transform coding modes and keeps whichever is smallest, which
means the path has a hard guarantee never to expand its input.

**Proxy path** (`codec360.proxy`) — for editorial and preview. 8×8 blocks are
flattened to length-64 vectors, mean-centred, optionally hit with a randomised
Hadamard rotation, then uniformly quantized to a configurable bit-width. Every
operating point is reported as a (compression ratio, error) pair, and every
rotated measurement is paired with a naive measurement at the same bit-width
*and* the same side-information budget.

### Status of each claim

| Claim | Status | Where |
|---|---|---|
| Master path reconstruction is bit-exact | **Holds.** Proved in §6.1, asserted on every round trip, tested across content types, projections, bit depths, coding modes, and degenerate inputs | §4.3, §6.1 |
| Master path never expands its input | **Holds** by the `STORED` mode ceiling | §4.7 |
| Proxy path error is bounded | **Holds with a caveat that matters.** The `|error| <= delta/2` bound is per-sample for the un-rotated arm, but only per-*block* in L2 for the rotated arm; the rotated arm's worst-case per-sample error is `sqrt(n)` times looser | §6.2 |
| The Hadamard rotation improves rate-distortion | **Does not hold on this content.** It loses 1.4 dB on Perlin imagery under the peak-adaptive quantizer. §6.3 derives why, and the derivation predicts the measured loss to 0.04 dB | §6.3 |
| The rotation helps on spiky data | **Holds,** up to +11.15 dB, in the regime the theory identifies | §6.3 |
| Cubemap samples the sphere more uniformly | **Holds:** bounded at 5.196 versus equirect's unbounded `2H/pi` | §6.4 |
| Cubemap needs fewer samples | **Does not hold.** At matched worst-case density it needs 21.6% *more* | §6.4 |

The two negative results are the substance of the report, not failures of it.
Both were predicted by the theory once the theory was written down carefully,
which is the argument for §6 existing.

---

## 2. Notation and conventions

| Symbol | Meaning |
|---|---|
| `p` | sample bit depth, 8 or 16 |
| `B` | spatial block size, power of two, default 8 |
| `n` | transform vector length; `B*B = 64` for the proxy path, `B` per axis for the master path |
| `L` | number of quantizer levels, `2**bits` |
| `delta` | quantizer step size |
| `T` | number of frames in a group of pictures |
| `H`, `W` | equirect frame height and width |
| `N` | cubemap face edge length |
| `theta` | colatitude, 0 at `+Z` (north pole), `pi` at `-Z` |
| `phi` | longitude in `(-pi, pi]` |
| `mu(x)` | incoherence, `sqrt(n) * ||x||_inf / ||x||_2` |
| `floor_div(a, b)` | floor division; `-3 floor_div 2 == -2`, **not** `-1` |

Conventions that are normative:

- All multi-byte integers in bitstreams are **little-endian**.
- All array indexing is **row-major** (C order). Blocks are visited in raster
  order of blocks; within a block, coefficients are visited in raster order.
- Frames within a group of pictures are visited in presentation order.
- Rounding in the master path is **always** `floor`, never a right shift, and
  never a rounding mode that depends on the platform or dtype.
- Rounding in the proxy path quantizer is `np.rint`, i.e. round-half-to-**even**.
- The master path works in `int64` throughout. §6.1.2 shows this cannot overflow
  at any supported block size and bit depth.

---

## 3. Stage 0 — content and geometry

Both paths consume 2D integer arrays. This stage produces them. It is shared,
and it contains no rate or distortion machinery.

### 3.1 Synthetic spherical signals

A *spherical signal* is a callable mapping an array of unit direction vectors of
shape `(..., 3)` to scalar values in `[0, 1]` of shape `(...)`. Sampling a
continuous function of direction — rather than resampling a stored image — means
the harness introduces no interpolation loss of its own, so any error measured
downstream belongs to the codec.

Four signals, in `codec360.spherical`:

| Signal | Definition | Purpose |
|---|---|---|
| `gradient_sphere` | smooth function of `theta` and `phi` | easy case; low-frequency, highly compressible |
| `checker_sphere` | sign of a product of sinusoids in `theta`, `phi`, quantized to two levels | adversarial: near-Nyquist, two-symbol alphabet |
| `perlin_sphere` | fractal Brownian motion, 3D Perlin noise summed over octaves, evaluated on the direction vector | realistic broadband texture with a natural spectrum |
| `moving_object_signal` | a static background plus a disc of angular radius `r` whose centre traverses a great circle | temporal redundancy with a controlled amount of change per frame |

Perlin noise is evaluated in 3D on the direction vector itself, not in 2D on
projected coordinates. This matters: 2D noise in equirect space would be
discontinuous at the `phi` wrap and degenerate at the poles, which would put
seams into the test content and confound them with codec artefacts.

![Synthetic signals in both projections](docs/figures/01_signals_and_projections.png)

The checkerboard's polar cube faces show the effect directly: the same signal
that is a clean grid near the equator becomes a radial starburst at the poles,
which is the projection's distortion made visible rather than a property of the
signal.

`quantise(values, bit_depth)` maps `[0, 1]` floats to `uint8` or `uint16` by
`round(v * (2**bit_depth - 1))`, clipped.

### 3.2 Equirectangular projection

Pixel centres:

```
theta[i] = (i + 0.5) * pi / H         i = 0 .. H-1
phi[j]   = (j + 0.5) * 2*pi / W - pi  j = 0 .. W-1
```

Direction: `d = (sin(theta) cos(phi), sin(theta) sin(phi), cos(theta))`.

**Exact pixel solid angle.** A pixel spans `[theta_0, theta_1] x [phi_0, phi_1]`
with `theta_k = k*pi/H`. Integrating the area element `sin(theta) d(theta) d(phi)`:

```
Omega(i) = (2*pi / W) * (cos(theta_i) - cos(theta_{i+1}))
```

This is exact — no small-angle approximation. Applying the
sum-to-product identity gives the form used in the analysis:

```
Omega(i) = (4*pi / W) * sin(pi / (2H)) * sin(theta_centre)
```

The test suite verifies `sum(Omega) == 4*pi` to nine decimal places, which is
the check that catches an off-by-one in the edge arithmetic.

**Pixel footprint aspect ratio.** Along-longitude extent is
`(2*pi/W) * sin(theta)`; along-colatitude extent is `pi/H`. The ratio degenerates
as `sin(theta) -> 0`, so polar pixels are extreme slivers. This is a *separate*
defect from oversampling and it is the one that breaks square block transforms,
whose implicit assumption is that a block covers an isotropic patch.

### 3.3 Cubemap projection

Six faces, each with an orthonormal `(right, up, forward)` frame. A face pixel at
cube coordinates `(u, v)` in `[-1, 1]^2` looks along
`u*right + v*up + forward`, normalised. Face rows index `v` descending so each
face displays as an image without a flip.

Pixel centres: `c[k] = (k + 0.5) * 2/N - 1`.

**Exact pixel solid angle.** For an axis-aligned rectangle on the plane `z = 1`
the area element is `du dv / (1 + u^2 + v^2)^{3/2}`, whose antiderivative is
`atan(u*v / sqrt(1 + u^2 + v^2))`. Inclusion-exclusion over the four corners:

```
A(u, v)  = atan2(u*v, sqrt(u^2 + v^2 + 1))
Omega    = A(u1,v1) - A(u1,v0) - A(u0,v1) + A(u0,v0)
```

All six faces are congruent, so one face is computed and broadcast.

**Aspect ratio** is computed from the singular values of the Jacobian
`d(direction)/d(u, v)` — the exact local stretch of the gnomonic map — rather
than from a finite-difference approximation.

### 3.4 Face layout

The codec paths take 2D arrays, so the six faces are packed into a single
`(2N, 3N)` image in a 3×2 grid, face `k` at row `k // 3`, column `k % 3`.

Adjacent faces in this grid are **not** adjacent on the sphere. Blocks straddling
an internal seam therefore see a discontinuity that does not exist in the scene.
Production codecs pad face borders with reprojected neighbours; that is out of
scope here, and the cost shows up as slightly worse cubemap compression ratios.
This is a known limitation of the layout, not of the projection.

### 3.5 Sampling density metrics

Sampling density is `1 / Omega` in samples per steradian. Reported per
projection:

- `density_min`, `density_max`, and `nonuniformity = density_max / density_min`
- `aspect_max`, the worst pixel footprint aspect ratio
- `area_fraction_oversampled` — fraction of the sphere's *area* sampled above
  the uniform rate
- `sample_fraction_top_decile` — fraction of *samples* in the top 10% of the
  density range
- `overhead_vs_ideal = n_samples / (4*pi * density_min)` — samples used, as a
  multiple of the information-theoretic minimum needed to achieve
  `density_min` everywhere

The last metric is the one that decides which projection is more sample-efficient
at matched quality, and it is the one that produces the counter-intuitive result
in §6.4. Closed forms and their verification are in §6.4.

![Sampling density](docs/figures/02_sampling_density.png)

Reading the bottom-left panel: both curves are on log-log axes, so equirect's
straight line of slope 1 is the `2H/pi` growth and the cubemap's flat line is the
`3*sqrt(3)` cap. The bottom-right panel is the one that inverts the folklore —
equirect sits *below* cubemap on sample cost, at every resolution.

---

## 4. Master path (normative)

### 4.1 Pipeline

```
frames (T, H, W) uint8|uint16
  |
  |-- temporal stage: integer differencing            (bijection over Z)
  |
  |-- edge-replicate pad to a multiple of B
  |
  |-- 2D reversible integer WHT on BxB blocks         (bijection over Z)
  |
  |-- per-block skip flags
  |
  |-- context-modelled range coding
  |
  v
bitstream
```

The encoder runs this for `TRANSFORM`, and runs two shorter pipelines for
`BYPASS` and `STORED`, then keeps the smallest result (§4.7).

### 4.2 Temporal stage

Two modes. `INTRA` passes frames through unchanged. `DIFFERENCE` stores frame 0
as-is and every later frame as `frame[t] - frame[t-1]` in exact integer
arithmetic.

```
forward:  r[0] = f[0];  r[t] = f[t] - f[t-1]
inverse:  f    = cumsum(r, axis=0)
```

The residual is computed against the *reconstructed* previous frame. On a
lossless path that is bit-identical to the original previous frame, so there is
no drift and no reconstruction loop is needed. `cumsum` over `int64` is the exact
inverse of first differences.

Motion compensation is deliberately a stub. `MotionModel` pins down the
interface — `predict` must be a pure function of data the decoder already has,
and must return integers — so a real predictor can be added without touching the
transform, entropy, or container layers. Two reasons it is not a drop-in, and
both are properties of the spherical setting rather than of this code:

1. Motion on a sphere is not translation in the projection plane. A rigid camera
   pan is a rotation of the sphere, which in equirect becomes a
   latitude-dependent shear plus a wrap at the poles — so plane block matching
   mispredicts worst exactly where equirect is already worst. On a cubemap it
   becomes a projective warp per face, plus cross-face motion.
2. The residual must stay integer-exact, so any sub-pixel interpolation filter
   must be specified to the bit and computed identically on both sides, or the
   master path silently stops being lossless.

### 4.3 Reversible integer Walsh-Hadamard transform

The ordinary 2-point Hadamard step `(a, b) -> (a+b, a-b)` grows the dynamic
range by one bit per stage, and the normalised version `((a+b)/2, a-b)` loses the
low bit of `a+b`. Neither is an integer bijection at fixed word length.

The fix is the reversible S-transform, a two-step lifting factorisation:

```
forward:   d = b - a
           s = a + floor_div(d, 2)        ( == floor((a+b)/2) )

inverse:   a = s - floor_div(d, 2)
           b = d + a
```

Each lifting step updates one channel using only a rounded function of the
other, *un-updated* channel, so the rounding is reproducible by the decoder
exactly rather than approximately. Proof of exact invertibility, and the
overflow bound, in §6.1.

**Butterfly network.** The step is composed over the standard radix-2 network
with stage strides `1, 2, 4, ..., n/2`. At stride `s`, element `j` pairs with
`j + s` within each group of `2s`; the sum channel is written to the lower index
and the difference channel to the upper.

**Separable 2D.** `transform_blocks` applies the 1D transform along **rows
first, then columns**. `inverse_transform_blocks` inverts **columns first, then
rows**.

> The two passes do not commute once rounding is involved. Getting this order
> wrong is a silent bit-exactness bug — it produces plausible output that is
> merely almost correct. There is a dedicated round-trip test for it.

The sum channel is normalised by 2 at every stage while the difference channel is
not, so the result is a *scaled relative* of the orthonormal WHT, not the WHT
itself. Irrelevant for a lossless codec, where only invertibility and energy
compaction matter, but it is why the module never claims to compute "the" WHT.

![One block through the reversible transform](docs/figures/03_lossless_transform.png)

Panel (d) is the justification for §4.4. Level 0 — the single DC-like
coefficient — has a magnitude distribution centred around `2^7`, while levels 1
through 3 pile up near zero. A single probability table spanning both would spend
most of its mass in the wrong place.

**Padding.** `pad_to_blocks` edge-replicates up to a whole number of blocks.
Replication rather than zero padding: a zero pad would inject a large artificial
edge into the boundary blocks and cost real bits. The unpadded `(H, W)` travels
in the container header, so the decoder crops after inverting.

#### 4.3.1 Block geometry (normative)

Blocks need not be square. `bh` and `bw` are independent powers of two, and the
separable transform above applies unchanged — rows at length `bw`, then columns
at length `bh`. A length-1 axis is the identity, which the butterfly loop
produces without a special case, so `1 x 64` is legal and means "no vertical
transform".

With `blocks = 0` the plan is a single band of `B x B` and everything is as
before. With `blocks = 1` the plan is computed as follows, identically on both
sides:

```
1. shapes = [(B, B), (B/2, 2B), (B/4, 4B), ..., (1, B^2)]
     -- constant area B^2, both axes powers of two.
2. If projection != EQUIRECT: return one band of (B, B) covering
     Hp = ceil(H/B)*B rows, with Wp = ceil(W/B)*B.        (see below)
3. Otherwise, for each group g of B consecutive rows of Hp = ceil(H/B)*B:
     r     = min(B*g + B/2 - 0.5, H - 1)
     theta = (r + 0.5) * pi / H
     target = W / (2 * H * sin(theta))
     pick the shape minimising |log2(bw/bh) - log2(target)|
4. Merge consecutive groups with equal shapes into bands.
5. Wp = ceil(W / max_bands(bw)) * max_bands(bw).
```

Row groups are `B` rows tall and every candidate `bh` divides `B`, so each band
height is an exact multiple of its own `bh` and the bands tile with no per-band
padding. No block crosses a band boundary, so each band inverts independently
and exactly — anisotropy cannot affect invertibility, only rate.

`target` is the footprint aspect ratio derived in §3.2: it is the `bw/bh` that
makes a block cover an approximately isotropic patch of the *sphere* rather than
of the pixel grid. Step 2 declines the whole thing for the cubemap on purpose;
its stretch is bounded at 1.71:1 but its principal axis rotates across a face, so
no axis-aligned shape tracks it. Measurements for all of this are in
`JACOBIAN_EXPERIMENTS.md`.

### 4.4 Context model

The entropy coder conditions on the coefficient's **subband level** crossed with
**intra versus difference frame**.

1D level of index `i`: `0` if `i == 0`, else `floor(log2(i)) + 1`, capped at
`log2(B)`. 2D level: `max(row_level, col_level)`. For `B = 8`:

```
0 1 2 2 3 3 3 3
1 1 2 2 3 3 3 3
2 2 2 2 3 3 3 3
2 2 2 2 3 3 3 3
3 3 3 3 3 3 3 3
3 3 3 3 3 3 3 3
3 3 3 3 3 3 3 3
3 3 3 3 3 3 3 3
```

giving `n_levels = log2(B) + 1 = 4` levels with 1, 3, 12, and 48 coefficients
each. Frame 0 uses contexts `0 .. n_levels-1`; frames `1..T-1` use
`n_levels .. 2*n_levels-1`. So `n_contexts` is `n_levels` for `INTRA` or `T == 1`,
and `2 * n_levels` otherwise.

For a non-square block the cap is `log2(max(bh, bw))`, so a `1 x 64` band reaches
level 6 where an `8 x 8` band stops at 3. With an anisotropic plan `n_levels` is
the maximum over all bands, and bands that never reach the finer levels leave
those probability tables empty — a few zero bytes after zlib, and nothing at all
in the coded stream.

The intra and difference frames get **disjoint** context ranges because their
coefficient magnitude distributions differ by orders of magnitude; sharing tables
between them wastes rate.

> **The context array is never transmitted.** It is a pure function of
> `(T, H_padded, W_padded, B, mode)`, all of which are in the header, so the
> decoder rebuilds it. This is what keeps the context model free.

### 4.5 Block skip flags

One flag per block per frame: `1` if any coefficient in the block is nonzero.
Blocks whose flag is `0` contribute no coefficient symbols at all.

Flags are coded with their own context split — one context for `INTRA` or
`T == 1`, otherwise frame 0 versus the rest — using the direct coder of §4.6.2
with `alphabet = 2, offset = 0`.

On 60fps content most blocks of a temporal residual are *identically* zero.
Without the flag the coder pays a fraction of a bit for each of the 64 zero
coefficients in every such block. This is not a micro-optimisation: LZ77
obtains the same redundancy for free by matching whole repeated frames, so a
block codec with no skip mechanism is not competitive on static content at all.
Measured effect in `DECISIONS.md`.

![Temporal stage and skip flags](docs/figures/04_lossless_temporal.png)

Panel (c) is the whole argument in one image: on this frame only **1.9%** of
blocks contain any nonzero coefficient. The other 98.1% cost one flag each
instead of 64 near-zero symbols.

### 4.6 Entropy stage

The arithmetic coder itself is `constriction`'s range coder (Bamler, U. Tübingen)
— a tested implementation with exactly matched encoder/decoder semantics. What
this project contributes is the *model*.

Two coders share the module. Both are **two-pass (semi-adaptive)**: probability
tables are measured from the actual data and transmitted in the payload header.

> The transmitted tables are counted in **every** compression ratio this project
> reports. The trade is not hidden anywhere.

#### 4.6.1 Bucket coder — `encode_values` / `decode_values`

For heavy-tailed transform coefficients. Magic `b"C360E1"`.

**Binarisation** (exp-Golomb style). Each signed value is zigzag-mapped to a
non-negative integer, then split into a bucket index and raw low bits:

```
u      = 2*v      if v >= 0
         -2*v - 1 if v < 0
k      = u.bit_length()                  in [0, 63], so ALPHABET = 64
extra  = u - 2**(k-1)                    for k >= 2; k-1 raw bits
```

Bucket `k` carries almost all of the statistical structure and lives in a
64-symbol alphabet. The low bits within a bucket are close to uniform, so they
are coded with a `Uniform` model at essentially no modelling cost. A flat
alphabet over all possible coefficient values would be unusable.

**Tables.** One `uint16[64]` histogram per context, from `bincount` of the
bucket symbols in that context. Histograms exceeding `65535` are rescaled by
`(counts * 65535 + peak - 1) // peak`, whose ceiling form guarantees a nonzero
count never becomes zero — a zero-probability symbol that actually occurs would
be fatal. The table block is `zlib`-compressed at level 9.

**Stream order.** Exactly:

1. For `c = 0 .. n_contexts-1`: all bucket symbols whose context is `c`, in
   raster order, under `Categorical(table[c])`.
2. For `k = 2 .. 63`: all `extra` fields of values in bucket `k`, in raster
   order — and for each, chunk by chunk from the **low** end, chunk widths from
   splitting `k-1` bits into pieces of at most 16 bits, each chunk under
   `Uniform(2**width)`.

The 16-bit chunk cap exists because `constriction`'s `Uniform` model requires
size below `2**24`.

The decoder reproduces both groupings: the context of every position is a pure
function of geometry, and bucket widths are known once buckets are decoded. This
keeps everything vectorised — whole numpy arrays per call, no per-symbol Python
loop — while remaining exactly invertible.

Payload layout:

| Field | Type | Notes |
|---|---|---|
| magic | `6s` | `b"C360E1"` |
| n_contexts | `B` | must match the decoder's geometry |
| alphabet | `B` | always 64 |
| n_values | `I` | must match the decoder's context array length |
| table_len | `I` | compressed table length in bytes |
| n_words | `I` | number of `uint32` coder words |
| table_blob | `table_len` bytes | zlib of `uint16[n_contexts][64]` |
| words | `4 * n_words` bytes | `uint32` little-endian |

Header is 20 bytes. All three consistency fields are checked on decode and a
mismatch raises rather than producing garbage.

#### 4.6.2 Direct coder — `encode_direct` / `decode_direct`

For small alphabets. Magic `b"C360E2"`.

Bucket binarisation is the right model for heavy-tailed coefficients and the
wrong one for values drawn from a small set: a value of 255 lands in bucket 9 and
drags 8 incompressible raw bits with it, even when 255 is one of only two values
that ever occur in the frame. A two-level checkerboard is exactly that
pathological case.

This coder models the value alphabet directly — one flat `uint16[alphabet]` table
per context, symbol `= value + offset` — so a frame with `k` distinct values
costs about `log2(k)` bits per sample regardless of how large those values are.
Only viable for alphabets of a few hundred symbols, since the table is
transmitted and must stay small relative to the payload.

Stream order: for `c = 0 .. n_contexts-1`, all symbols of context `c` in raster
order.

Payload layout:

| Field | Type | Notes |
|---|---|---|
| magic | `6s` | `b"C360E2"` |
| n_contexts | `B` | |
| alphabet | `I` | |
| offset | `i` | **signed** |
| n_values | `I` | |
| table_len | `I` | |
| n_words | `I` | |
| table_blob | `table_len` bytes | zlib of `uint16[n_contexts][alphabet]` |
| words | `4 * n_words` bytes | |

Header is 27 bytes.

Used for two things: skip flags (`alphabet = 2, offset = 0`) and `BYPASS` mode
residuals (`alphabet = 511, offset = 255`).

### 4.7 Coding-mode decision

The block transform is not universally a win. On near-Nyquist two-level content
it takes an image with a 2-symbol alphabet and spreads it into wide-magnitude
coefficients; the coded result is **larger than the input**. Measured, not
hypothetical — see `DECISIONS.md`.

An archival codec that can inflate its input is not acceptable, so the encoder
tries every applicable mode and keeps the smallest:

| Mode | Value | Pipeline | Availability |
|---|---|---|---|
| `TRANSFORM` | 0 | pad, WHT, skip flags, bucket coder | always |
| `BYPASS` | 1 | no spatial transform; residuals through the direct coder | `p == 8` only |
| `STORED` | 2 | raw sample bytes | always |

`BYPASS` is restricted to 8-bit because a 16-bit alphabet would need a
`2 * (2**17 - 1)`-byte table per context, dwarfing the payload. Transform mode
handles those depths. Requesting `BYPASS` explicitly at 16-bit raises; leaving
the mode unspecified simply skips it.

`STORED` is the ceiling that makes "never expands" a guarantee rather than an
observation — the bitstream can never exceed the raw sample bytes plus the
27-byte header.

**The block geometry is raced on the same grounds.** Anisotropic latitude bands
(§4.3.1) are not universally a win either: on near-Nyquist content a long `2x32`
block spans many sign changes where a square `8x8` spans few, and forcing the
anisotropic plan there inflates the checkerboard frame by 12.7% in `TRANSFORM`
mode. So `TRANSFORM` is coded under both `blocks = 0` and `blocks = 1` and the
smaller wins, with the winning value written to the header. This is the default
(`block_mode=None`); passing an explicit `BlockMode` forces one, which is what
the measurement tables in `JACOBIAN_EXPERIMENTS.md` do. For any projection other
than equirect both settings yield the identical uniform plan, so the race costs
one redundant encode and changes nothing.

Cost of the search: a few milliseconds of extra encode time and one header byte.
Benefit: the guarantee, plus a per-content readout of when the transform is
actually earning its place. `encode_frames(..., return_sizes=True)` reports the
size of every candidate, which is what the report script uses.

![Coding mode selection](docs/figures/05_lossless_modes.png)

The right panel shows the mechanism. The checkerboard's pixels take exactly two
values; its WHT coefficients are spread across roughly `[-500, 500]`. The
transform has converted a 1-bit alphabet into wide-magnitude symbols, and the
entropy coder then has to pay for them.

### 4.8 Container syntax

```
offset  size  field         notes
------  ----  ------------  ---------------------------------------------
     0     6  magic         b"C360M1"
     6     1  version       3
     7     1  dtype         0 = uint8, 1 = uint16
     8     1  block         B, base spatial transform block size
     9     1  mode          0 = INTRA, 1 = DIFFERENCE
    10     1  coding        0 = TRANSFORM, 1 = BYPASS, 2 = STORED
    11     1  projection    0 = GENERIC, 1 = EQUIRECT, 2 = CUBEMAP
    12     1  blocks        0 = FIXED (B x B), 1 = ANISOTROPIC bands
    13     4  n_frames      uint32
    17     4  height        uint32, unpadded
    21     4  width         uint32, unpadded
    25     4  payload_len   uint32
    29   ...  payload
```

Header is 29 bytes, struct format `<6sBBBBBBBIIII`. A decoder must reject a
mismatched magic or version.

`projection` and `blocks` are the only inputs to the block geometry, and they
matter only for `TRANSFORM` — the other two coding modes have no blocks. With
`blocks = 1` the decoder recomputes the per-latitude-band block shapes from
`(projection, height, width, block)` by the procedure in §4.3.1; nothing about
the band layout is transmitted, for the same reason nothing about the context
model is (§4.4). Version 2 streams are not accepted: the field layout shifted,
and silently misreading a header is worse than refusing it.

Payload by coding mode:

- `STORED` — raw sample bytes, C order, `T*H*W*(p/8)` of them.
- `BYPASS` — one `C360E2` payload.
- `TRANSFORM` — `uint32 flag_len`, then a `C360E2` flag payload of exactly
  `flag_len` bytes, then a `C360E1` value payload occupying the remainder.

Everything needed to decode is in the header. The whole group of pictures is
entropy-coded as **one** stream so that a single set of probability tables is
amortised over all frames.

A worked example — one 256×128 Perlin equirect frame, `INTRA`, `TRANSFORM`:

```
header  : 433336304d31 03 00 08 00 00 00 00  01000000 80000000 00010000 b0540000
          "C360M1"    v3 u8 B=8 intra tf gen fixed
                                                   T=1      H=128    W=256   21680 B
payload : 2b000000 "C360E2" ...   43 bytes of flags
          "C360E1" ...            21633 bytes of coefficients
total   : 21709 bytes
```

### 4.9 Decoder algorithm

```
1. Parse the 29-byte header; reject on magic or version mismatch.
2. If coding == STORED: reinterpret payload as dtype, reshape (T, H, W), done
   apart from step 7.
3. If coding == BYPASS:
     a. rebuild bypass contexts from (T, H, W, mode)
     b. residuals = decode_direct(payload, contexts, n_contexts)
4. If coding == TRANSFORM:
     a. rebuild the block plan from (projection, blocks, B, H, W)  -> bands,
        padded (Hp, Wp).  With blocks == 0 this is one band of B x B and
        Hp = H + (-H) % B, Wp = W + (-W) % B.
     b. read flag_len; rebuild flag contexts from (T, n_blocks(plan), mode)
     c. flags = decode_direct(...)
     d. expand flags to a per-coefficient boolean mask, band by band
     e. rebuild coefficient contexts from (plan, T, mode); select by mask
     f. values = decode_values(...); scatter into a zero array of (T, Hp, Wp)
     g. per frame, per band: inverse WHT (columns then rows) at that band's
        (bh, bw); then crop the frame to (H, W)
5. Reconstruct frames: inverse_temporal(residuals, mode).
6. Cast to dtype.
7. Return (T, H, W).
```

Steps 4a–4e are the reason both the context model and the block geometry are
free: every one of those arrays is recomputed from header fields, never read
from the stream.

### 4.10 Conformance requirements

An implementation is conformant if, for every input of supported dtype and shape:

1. `decode_frames(encode_frames(x))` is equal to `x` in **shape, dtype, and
   every sample value**. Not "within tolerance" — `np.array_equal`.
2. `len(encode_frames(x)) <= 27 + x.nbytes`.
3. Its bitstreams are byte-identical to this implementation's for the same
   input and parameters.

`roundtrip()` checks (1) on every call and raises `AssertionError` on failure,
reporting the number of differing samples and the worst absolute error. The
failure is loud by design: a master that is "almost" lossless is not a master.

---

## 5. Proxy path (normative)

### 5.1 Pipeline

```
image (H, W)
  |
  |-- Jacobian pre-warp                               [optional; 0 bits; LOSSY]
  |
  |-- tile into (n_blocks, n) vectors, n = th*tw, edge-padded
  |
  |-- subtract per-block mean, rounded to float16     [side info: 16 bits/block]
  |
  |-- randomised Hadamard rotation H @ D              [optional; 0 bits]
  |
  |-- fit quantizer range                             [side info: 0-32 bits/block]
  |
  |-- uniform quantize to `bits`, or to per-block     [payload: bits/sample]
  |   widths from a geometric allocator               [optional; 0 bits]
  |
  |-- dequantize, inverse rotation, add back the mean
  |
  |-- inverse pre-warp                                [if pre-warped]
  |
  v
reconstruction + (ratio, error) pair
```

`rotate=False` runs the identical pipeline minus the rotation, at the same
bit-width and the same side-information budget. The pairing is built into
`compare_bitwidths` rather than bolted on afterwards, because a
rate-distortion number without its baseline is not a result.

The two optional geometric stages are both off by default and both cost zero
bits, being derived from the projection and frame size. The pre-warp is the only
stage in either path that is **not** a bijection even before quantization, which
is why it exists here and can never be moved to the master path. Specification
and measurements for both: `JACOBIAN_EXPERIMENTS.md`.

### 5.2 Blocking and DC removal

Tiles are 2D spatial regions flattened row-major, default 8×8 → length 64, **not**
raster runs — so a block corresponds to a compact region of the sphere. `n` must
be a power of two. Images are edge-padded to a whole number of tiles and cropped
on the way out.

The per-block mean is subtracted before rotation and transmitted as one `float16`
per block, **charged to both arms**.

Without this the comparison is rigged in the baseline's favour on image data:
pixel blocks sit on a large positive offset, a min/max range absorbs that offset
for free, and the rotation instead concentrates it into a single coefficient of
magnitude `sqrt(n) * mean` that inflates the quantizer step for the whole block.
Removing the DC is also just what real transform codecs do with it.

### 5.3 Fast Walsh-Hadamard transform

Standard radix-2 butterfly, strides `1, 2, 4, ..., n/2`:

```
at each stage, for each pair (a, b) at distance `stride`:
    a' = a + b
    b' = a - b
```

then a single `1/sqrt(n)` scaling for `norm="ortho"`.

`O(n log n)` time, no matrix materialised. Building the `n x n` Hadamard matrix
and multiplying would be `O(n^2)` in both time and memory, which stops being
viable well before the block sizes this prototype sweeps.
`scipy.linalg.hadamard` is used in the *tests* as an independent reference for
small `n`, which is the right place for an `O(n^2)` implementation.

`ortho` normalisation makes the transform orthonormal and hence its own inverse.
That matters beyond convenience: an orthonormal rotation preserves the L2 norm,
so quantization error in the transform domain equals quantization error in the
pixel domain, and the MSE comparison against the un-rotated baseline is not
confounded by a scale factor.

The implementation copies its input into a fresh C-contiguous buffer before
starting. The butterfly updates through a reshaped view, so sharing the caller's
buffer would corrupt the input *and* make any "is it self-inverse?" check
vacuous. This bit a working version of the code; see `DECISIONS.md`.

### 5.4 Randomised rotation

```
forward:  c = FWHT(x * signs) / sqrt(n)      i.e. H @ D
inverse:  x = FWHT(c) / sqrt(n) * signs
```

`signs` is a Rademacher (±1) vector from `np.random.default_rng(seed)`, mapping
`integers(0, 2) == 0` to `-1.0` and `1` to `+1.0`. Default seed
`0xC0DEC360 == 3235824480`.

The signs are essential, not decoration. The plain Hadamard transform is a fixed
orthonormal matrix, and there are inputs it maps to something *worse* conditioned
than the input — a checkerboard block, whose energy the plain Hadamard collapses
onto a single coefficient. Randomising the signs makes the bad cases a
measure-zero coincidence rather than a property of the content, which is what
turns "usually helps" into a distribution-free statement.

The seed is shared by both sides, so the rotation costs **zero bits**.

![What the rotation does to a vector](docs/figures/06_rotation_mechanism.png)

This figure is the whole proxy-path argument. The quantizer step is set by the
*span* of the values it has to cover, drawn as the dashed lines. On the spiky
vector (top) the rotation collapses a span of 1.75 down to 0.52 by spreading two
large spikes across all 64 coefficients — a smaller step, so less error. On a
real pixel block (bottom) there are no spikes to spread; the rotation *widens*
the span from 28.0 to 35.0 and the error goes up. Same operation, opposite
outcome, and the incoherence `μ` in each title is the statistic that tells them
apart.

### 5.5 Quantizer

Mid-tread uniform scalar quantizer. With `L = 2**bits` levels over `[lo, hi]`:

```
delta = (hi - lo) / (L - 1)      if hi > lo, else 1.0
q     = clip(rint((x - lo) / delta), 0, L-1)
x_hat = lo + q * delta
```

A constant block has zero span; any positive step reproduces it exactly, hence
the `1.0` fallback.

**Three range modes.** Which quantity the range is allowed to depend on is the
single variable that decides whether the rotation helps. This is not an
implementation detail — it is the experiment.

| Mode | Range | Side info | Role |
|---|---|---|---|
| `per_block` | `[min(x), max(x)]` per block | 32 bits/block (two `float16`) | **The strong baseline.** Adapts to local dynamic range *and* to one-sidedness |
| `per_block_norm` | `± clip_sigma * ||x||_2 / sqrt(n)` | 16 bits/block (the norm) | The mode the randomised-Hadamard argument is actually about |
| `global` | `mean ± clip_sigma * std` over the frame | 32 bits total | Negligible side info; step set by the most extreme block |

`clip_sigma` defaults to 3.0, leaving ~0.3% of Gaussian coefficients clipped.

`per_block` is genuinely hard to beat: a residual block of mostly zeros with a
positive bump gets `[0, peak]` rather than `[-peak, peak]`, and a rotation
destroys that one-sidedness. §6.3 quantifies exactly how much that costs.

`per_block_norm` is where the rotation earns its keep. After rotation the
coefficients are provably close to i.i.d. Gaussian with standard deviation
`||x||_2 / sqrt(n)`, so a fixed multiple of sigma clips almost nothing. Without a
rotation the same rule catastrophically clips any spiky block.

**Ranges are held at `float16`,** because that is what a bitstream would carry.
Keeping full-precision ranges in the encoder while transmitting `float16` would
make every reported error figure optimistic, so the encoder dequantizes from
exactly the values the decoder will see.

**Clipping is never silent.** Values outside `[lo, hi]` are clipped and are *not*
covered by the error bound, so the clipped fraction is reported alongside every
result.

### 5.6 Rate accounting

```
payload_bits    = bits * n_samples
side_info_bits  = range_bits + (16 * n_blocks if remove_dc else 0)
                  where range_bits = 32*n_blocks | 16*n_blocks | 32
raw_bits        = 8 * n_samples
```

Two ratios are reported, and the difference between them is not cosmetic:

- `compression_ratio = raw_bits / (payload_bits + side_info_bits)` — the
  fixed-rate number, what the bitstream costs with no entropy coding.
- `entropy_compression_ratio = raw_bits / (index_entropy_bits + side_info_bits)`
  — using the measured zeroth-order entropy of the quantizer indices. An
  estimate, and an optimistic one since no real coder reaches its model's
  entropy exactly, but it is the fairer number when the rotation changes the
  index *distribution* as well as the error.

`ProxyResult` has no method that returns a compression ratio without an error
figure attached, by design.

### 5.7 Visually lossless threshold

`visually_lossless_threshold(results, target_db=40.0)` returns the smallest
bit-width whose Peak-Signal-To-Noise-Ratio (PSNR) reaches the target.

40 dB is the conventional rule of thumb for 8-bit content and nothing more. PSNR
is not a perceptual metric, it does not model masking, and for 360 material
viewed through a headset the relevant quantity is error over the *viewport*, not
over the whole sphere. Treat the result as a starting point for an eyeball check,
not as a QC gate.

Weighted-to-Spherically Uniform PSNR (WS-PSNR) is available as `use_ws=True` and is the number to trust for a spherical
comparison — see §6.4.

---

## 6. Derivations

### 6.1 The master path is bit-exact

#### 6.1.1 The lifting step is a bijection over the integers

**Claim.** For all `a, b` in `Z`, the map `(a, b) -> (s, d)` with `d = b - a` and
`s = a + floor_div(d, 2)` is a bijection from `Z^2` to `Z^2`, with inverse
`a = s - floor_div(d, 2)`, `b = d + a`.

**Proof.** The decoder holds `(s, d)`. It computes `floor_div(d, 2)` from `d`
alone. Since `d` is transmitted exactly and `floor_div(·, 2)` is a deterministic
function of it, this is the *same integer* the encoder computed. Therefore

```
s - floor_div(d, 2) = (a + floor_div(d, 2)) - floor_div(d, 2) = a
d + a               = (b - a) + a                             = b
```

Both identities are exact in `Z`, with no assumption on the sign or magnitude of
`a` or `b`. ∎

The structural property doing the work: **each lifting step updates one channel
using a rounded function of the other channel only, and that other channel is
not modified in the same step.** So the rounding is not merely small — it is
*identical* on both sides. Any deterministic rounding function would serve;
`floor` is chosen so behaviour on negatives is defined by the specification
rather than by the platform's arithmetic shift. This is why the implementation
calls `np.floor_divide` rather than `>> 1`.

As a corollary, `s = floor((a + b) / 2)`, since `a + floor((b-a)/2) =
floor((2a + b - a)/2)` for integer `a`.

Composition preserves bijectivity, so the full butterfly network and the
separable 2D transform are bijections. The temporal stage is a bijection over
`Z` by the same argument (`cumsum` inverts first differences exactly). The
entropy stage is lossless by construction. Hence the whole path is a bijection,
and bit-exactness is a *structural property*, not a tolerance that happens to be
met.

#### 6.1.2 `int64` cannot overflow

Let `M_k` bound the coefficient magnitude after `k` butterfly stages. From
`|s| = |floor((a+b)/2)| <= (|a| + |b|)/2 <= M_{k-1}` and `|d| = |b - a| <=
2*M_{k-1}`, we get `M_k <= 2*M_{k-1}`, so after `log2(B)` stages per axis and
two axes:

```
M <= B^2 * M_0
```

For `B = 8` and 16-bit samples, the temporal residual satisfies
`M_0 <= 65535`, so `M <= 64 * 65535 = 4193 K`. The zigzag image is `<= 2M + 1`,
whose bit length is 24 — comfortably inside both `int64` and the 64-bucket
alphabet, which only binds at `|value| >= 2^62`.

The bound is loose in practice: on random 8-bit residuals in `[-255, 255]` the
worst coefficient observed over 200 trials was 3488 against a bound of 16320.

### 6.2 The proxy path error bound

**Claim.** For any `x` in `[lo, hi]`, the reconstruction satisfies
`|x_hat - x| <= delta/2`, exactly.

**Proof.** Let `t = (x - lo) / delta`. Since `x` is in range, `t` is in
`[0, L-1]`, so `q = rint(t)` needs no clipping and `q = rint(t)`. Then

```
x_hat - x = lo + q*delta - x = delta * (rint(t) - t)
```

and `|rint(t) - t| <= 1/2` for any rounding-to-nearest rule. Hence
`|x_hat - x| <= delta/2`. ∎

Two qualifications that are load-bearing:

**`delta` is computed from the transmitted `float16` ranges,** not from
full-precision ones, so the bound holds against exactly what the decoder sees.

**The bound is per-sample only for the un-rotated arm.** For the rotated arm the
quantization happens in the transform domain, and the error returns through
`R^T`. Since `R` is orthonormal:

```
||e_pixel||_2 = ||e_coeff||_2 <= sqrt(n) * delta/2
```

so the per-sample bound in the pixel domain degrades to
`||e_pixel||_inf <= sqrt(n) * delta/2` — a factor of `sqrt(n) = 8` looser at
`n = 64`. The **MSE** bound is unaffected in form:

```
naive:    MSE = mean(e_i^2) <= delta^2/4
rotated:  MSE = ||e_pixel||_2^2 / n = ||e_coeff||_2^2 / n <= delta^2/4
```

Both arms bound MSE by `delta^2/4` with their own `delta`; the entire difference
between them lives in `delta`, which is what §6.3 is about.

The looser L∞ bound is real and measured: at 3 bits on Perlin content the
rotated arm's worst sample error is 17.5 against the naive arm's 8.7 — a factor
of 2.0, well inside the factor-of-8 bound but not negligible. **If a downstream
consumer needs a per-sample guarantee rather than an average one, the un-rotated
arm is the one that provides it.**

![Error profiles](docs/figures/08_error_profiles.png)

The right panel makes the distinction concrete. The naive arm's error
distribution stops dead at 8.7 — that is the `delta/2` bound binding, per
sample. The rotated arm's runs on to 17.5 with a visible tail, because nothing
bounds it per sample; only the L2 norm per block is controlled. The two spatial
maps also differ in character: the naive arm's error is blocky, since each block
gets its own step size, while the rotated arm's is a finer, more uniform
texture.

### 6.3 When the rotation helps, and by how much

#### 6.3.1 The high-rate model

Under the standard high-resolution assumption the quantization error is uniform
on `[-delta/2, delta/2]`, so `MSE ≈ delta^2/12`. With a range spanning `S`,
`delta = S/(L-1)` and

```
MSE ≈ S^2 / (12 * (L-1)^2)
```

Validated against the naive arm on Perlin content, `per_block` mode:

| bits | measured MSE | `mean(delta^2)/12` |
|---|---|---|
| 4 | 0.87510 | 0.90325 |
| 6 | 0.05001 | 0.05120 |
| 8 | 0.00301 | 0.00313 |

Agreement to within 3%, so the model is sound.

#### 6.3.2 Incoherence

Normalising by the signal power `||x||_2^2 / n`, and taking a symmetric range of
half-width `||x||_inf` so that `S = 2*||x||_inf`:

```
NMSE = MSE * n / ||x||_2^2
     = n * ||x||_inf^2 / (3 * (2^b - 1)^2 * ||x||_2^2)
     = mu(x)^2 / (3 * (2^b - 1)^2)          where mu(x) = sqrt(n)*||x||_inf/||x||_2
```

So at a fixed bit-width, **NMSE is proportional to the square of the
incoherence.** The rotation preserves `||x||_2` exactly and changes only
`||x||_inf`, so its predicted gain is

```
delta_PSNR = 20 * log10( mu_before / mu_after )
```

`mu` ranges over `[1, sqrt(n)]`: `1` for a perfectly flat vector, `sqrt(n)` for a
one-hot vector. A randomised Hadamard rotation drives `mu` down to
`O(sqrt(log n))` for *any* input, with high probability over the signs. Hence the
two regimes:

- **Spiky input** (`mu_before` near `sqrt(n)`): large headroom, rotation wins.
  Measured up to **+11.15 dB** at `k = 1` sparsity, where `mu_before = 7.12`.
- **Flat input** (`mu_before` near 1): no headroom. The rotation cannot help and
  the `O(sqrt(log n))` floor means it will actively *hurt*. Measured
  **−0.00 dB** at `k = 64`.

![Rotation crossover](docs/figures/07_rotation_crossover.png)

Panel (a) is the falsifiable part: the gain curve is predicted to cross zero at
the rotation's own fixed point, and it does. Panel (b) explains why that dooms
the pixel-block case — **83% of Perlin blocks, 96% of gradient blocks, and 100%
of checkerboard blocks already sit below the fixed point**, so the rotation is
moving them in the wrong direction. Panel (c) is the consequence.

#### 6.3.3 Why it loses on real imagery

DC-removed Perlin pixel blocks are already fairly flat: `mu_before = 2.240`
against a maximum of `sqrt(64) = 8`. The rotation moves `mu` to 2.457 — the
wrong direction, because 2.24 is already below the rotation's own floor.

That accounts for `20*log10(2.240/2.457) = -0.80 dB`. The measured loss is
**−1.37 dB**. The gap is two effects the mean-incoherence formula elides:

1. **Span versus L∞.** `per_block` mode uses `[min, max]`, so the quantity that
   actually sets `delta` is `(max - min)/2`, not `||x||_inf`. These differ
   whenever a block is not symmetric about its mean. On this content the
   span-based statistic is 1.961 versus 2.256 after rotation — a further
   −1.22 dB, because the rotation symmetrises blocks and thereby *widens* their
   min-max span even while narrowing their peak.
2. **Averaging order.** MSE averages `delta_i^2` across blocks, and
   `mean(delta^2) != mean(delta)^2`. Predicting a ratio from a mean statistic is
   not exact.

Doing it properly — block-wise, span-based, averaging `delta^2` — predicts the
measurement almost exactly:

| bits | measured | `10*log10( mean(delta_naive^2) / mean(delta_rot^2) )` |
|---|---|---|
| 3 | −1.41 dB | −1.41 dB |
| 4 | −1.37 dB | −1.41 dB |
| 6 | −1.39 dB | −1.41 dB |
| 8 | −1.42 dB | −1.41 dB |

**The rotation's loss on this content is fully explained by theory, to within
0.04 dB.** It is not an implementation defect, and no amount of tuning will
recover it: a peak-adaptive quantizer on already-flat blocks is close to optimal,
and the rotation's job is to fix a problem this content does not have.

The corollary for practice: the rotation is the right tool when the quantizer
range *cannot* adapt per block — which is exactly `per_block_norm` and `global`
mode. In `per_block_norm` the rotation reduces MSE by **42.4×** on spiky
vectors and cuts the clipped fraction by **209×**.

### 6.4 Projection sampling density

#### 6.4.1 Equirect non-uniformity is unbounded

From §3.2, `Omega(i) = (4*pi/W) * sin(pi/(2H)) * sin(theta_centre)`. Density is
`1/Omega`, so density is *lowest* at the equator and highest at the poles, and

```
nonuniformity = Omega_max / Omega_min = sin(pi/2) / sin(pi/(2H)) = 1 / sin(pi/(2H)) ≈ 2H/pi
```

| H | measured | `1/sin(pi/2H)` |
|---|---|---|
| 64 | 40.735 | 40.748 |
| 256 | 162.973 | 162.976 |
| 1024 | 651.898 | 651.899 |

It grows **linearly with resolution** — the defect gets worse the more you spend.

#### 6.4.2 Cubemap non-uniformity is bounded

The face-centre pixel has the largest solid angle and the corner pixel the
smallest, with `(1 + u^2 + v^2)^{3/2}` going from `1` to `3^{3/2}`:

```
nonuniformity -> 3*sqrt(3) = 5.196     as N -> infinity
```

| N | measured | bound |
|---|---|---|
| 64 | 5.031 | 5.196 |
| 128 | 5.114 | 5.196 |
| 512 | 5.176 | 5.196 |

Aspect ratio is likewise bounded, approaching **1.73:1** — against equirect's
`163:1` at H=256, growing without limit.

#### 6.4.3 Cubemap needs *more* samples, not fewer

`overhead_vs_ideal = n_samples * Omega_max / (4*pi)`.

Equirect at `W = 2H`: `n = 2H^2` and `Omega_max = (2*pi/H) * sin(pi/(2H))`, so

```
overhead = 2H^2 * (2*pi/H) * sin(pi/(2H)) / (4*pi) = H * sin(pi/(2H)) -> pi/2 = 1.5708
```

Cubemap: `n = 6N^2` and `Omega_max ≈ 4/N^2` (the central pixel), so

```
overhead = 6N^2 * (4/N^2) / (4*pi) = 24/(4*pi) = 6/pi = 1.9099
```

Both confirmed to six digits (equirect 1.570757 at H=256; cubemap 1.909830 at
N=512). The ratio is

```
(6/pi) / (pi/2) = 12/pi^2 = 1.2159
```

**At matched worst-case sampling density, the cubemap needs 21.6% more samples
than equirect.** This inverts the usual folklore, and the reason is that
equirect's worst-sampled region is the *equator*, not the poles: equirect wastes
samples at the poles but is not short of them anywhere. Its real defects are the
unbounded non-uniformity of §6.4.1 and the anisotropic footprints of §3.2 — both
of which harm a *codec* rather than a sample budget.

So the honest trade is: the cubemap buys bounded non-uniformity and bounded
anisotropy at a cost of 21.6% more samples.

#### 6.4.4 Why WS-PSNR, not PSNR

Plain PSNR on an equirect frame weights every pixel equally. But polar pixels
cover `1/163` the solid angle of equatorial ones at H=256, so a codec that
wrecks the equator and preserves the poles still scores well. WS-PSNR weights
each pixel by its exact solid angle:

```
ws_mse = sum(w * (a-b)^2) / sum(w)     with w = per-pixel solid angle
```

and is the number to trust for a spherical comparison.

---

## 7. Complexity and measured throughput

| Stage | Complexity | Notes |
|---|---|---|
| Temporal differencing | `O(T*H*W)` | vectorised |
| Reversible WHT | `O(T*H*W*log B)` | `log B` stages per axis, in-place |
| Skip flags | `O(T*H*W)` | one reduction per block |
| Bucket coder | `O(n_contexts * N)` | see the note below |
| FWHT | `O(H*W*log n)` | |
| Quantizer | `O(H*W)` | |

**Known inefficiency.** The entropy stage selects each context with a boolean
mask over the whole array, so it makes `n_contexts` passes over `N` samples
rather than one. With 8 contexts that is 8 passes. An `argsort`-based grouping
would make it a single pass. It has not been a bottleneck at prototype
resolutions and has not been changed.

Measured on this machine, 48 frames at 512×256 (6.29 Msamples), `DIFFERENCE`
mode:

| | throughput |
|---|---|
| Master encode | 16.6 Msample/s |
| Master decode | 25.0 Msample/s |
| Proxy round trip, rotated, 4-bit | 22.4 Msample/s |

Extrapolating the master encode rate to real 360 resolutions: **2.0 fps** at
4096×2048 and **0.49 fps** at 8192×4096. Against a 60fps target that is roughly
**30× short at 4K and 120× short at 8K.** This is a NumPy prototype whose inner
loops are vectorised but whose entropy coder is called through Python; the gap is
an engineering gap, not an algorithmic one, but it is a real gap and nothing here
should be read as a real-time claim.

---

## 8. Verification

| Property | Test |
|---|---|
| Bit-exactness across content, projections, depths, modes, sequences, degenerate and random inputs | `tests/test_lossless_roundtrip.py` |
| Non-block-aligned shapes; verification failure is raised, not swallowed | `tests/test_lossless_roundtrip.py` |
| 1D/2D transform invertibility, axis handling, floor semantics, extreme values, non-power-of-two rejection | `tests/test_reversible_transform.py` |
| Entropy coder round trip, including small alphabets and single-symbol contexts | `tests/test_reversible_transform.py` |
| Solid angles sum to `4*pi`; polar oversampling; cubemap bounds; aspect ratios | `tests/test_projections.py` |
| FWHT against `scipy.linalg.hadamard`; self-inverse; L2 preservation; subquadratic scaling | `tests/test_proxy.py` |
| `delta/2` error bound; PSNR monotonicity in bit-width; side-info accounting | `tests/test_proxy.py` |
| Rotation wins on spiky vectors; incoherence behaviour; sweep crossover | `tests/test_proxy.py` |
| Metrics correctness; WS-PSNR weighting; generic and ffmpeg baselines | `tests/test_metrics_and_baselines.py` |

Run with `python -m pytest -q` or bare `pytest -q`; `tests/conftest.py` puts the
project root on `sys.path` so both work.

`scripts/run_report.py` is the end-to-end evaluation: it generates the synthetic
data, runs both paths, and emits the tables, the PSNR-versus-bit-width plot, and
the crossover summary. Every number in `README.md` and every measurement in this
document comes from it or from the test suite.

---

## 9. Out of scope

Deliberately excluded, with the reason:

- **Real motion-compensated inter-prediction.** §4.2 explains why this is a
  project rather than a patch on a spherical codec. The interface is in place.
- **HEALPix / octahedral projections.** Equirect and cubemap are enough to
  demonstrate the density analysis; more projections would add measurements
  without adding findings.
- **Projector calibration and warp metadata round-trip.**
- **GPU acceleration.** §7 is honest about where that would be needed.
- **Chroma, colour, and multi-channel content.** Single-channel throughout.
- **Rate control.** The proxy path exposes bit-width, not a target bitrate.
- **Face-border padding for the cubemap** (§3.4), which costs some cubemap
  compression ratio.
