"""Bounded-error proxy codec: rotate, quantize, and report (ratio, error) pairs.

Structure of the experiment
---------------------------
Every measurement in this module comes in matched pairs at identical bit-width
*and* identical side-info budget:

* ``rotate=True``  -- randomised Hadamard rotation, then uniform quantization.
* ``rotate=False`` -- the naive baseline: the same uniform quantizer applied
  directly per dimension, no rotation.

The pairing is built into :func:`compare_bitwidths` rather than bolted on
afterwards, because a rate-distortion number without its baseline is not a
result. Compression ratios are likewise never returned on their own -- every
:class:`ProxyResult` carries its error statistics.

DC removal
----------
The per-block mean is subtracted before rotation (and transmitted as one float16
per block, charged to *both* arms). Without this, the comparison is rigged in the
baseline's favour on image data: pixel blocks sit on a large positive offset, a
min/max range absorbs that offset for free, and the rotation instead concentrates
it into a single coefficient of magnitude ``sqrt(n) * mean`` that inflates the
quantizer step for the whole block. Removing the DC is also just what real
transform codecs do with it.

Blocks are 2D spatial tiles flattened to vectors (default 8x8 -> length 64), not
raster runs, so a block corresponds to a compact region of the sphere.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..metrics import ErrorStats, error_stats, incoherence
from .allocation import BitAllocation
from .hadamard import inverse_randomised_rotation, randomised_rotation
from .prewarp import WarpPlan, apply_warp, invert_warp
from .quantizer import QuantParams, QuantSpec, dequantize, fit_quantizer, quantize

__all__ = [
    "ProxyResult",
    "VectorQuantResult",
    "image_to_vectors",
    "vectors_to_image",
    "quantize_vectors",
    "proxy_roundtrip",
    "compare_bitwidths",
    "visually_lossless_threshold",
]

DEFAULT_SEED = 0xC0DEC360 & 0xFFFFFFFF


def image_to_vectors(image: np.ndarray, tile: tuple[int, int] = (8, 8)) -> tuple[np.ndarray, tuple]:
    """Split an image into flattened tiles of shape ``tile``.

    Returns ``(vectors, layout)`` where ``layout`` is everything
    :func:`vectors_to_image` needs to invert the operation.
    """
    img = np.asarray(image, dtype=np.float64)
    th, tw = tile
    n = th * tw
    if n & (n - 1):
        raise ValueError(f"tile {tile} must flatten to a power-of-two length, got {n}")

    h, w = img.shape
    ph, pw = (-h) % th, (-w) % tw
    if ph or pw:
        img = np.pad(img, ((0, ph), (0, pw)), mode="edge")
    hp, wp = img.shape

    vectors = (
        img.reshape(hp // th, th, wp // tw, tw)
        .transpose(0, 2, 1, 3)
        .reshape(-1, n)
    )
    return vectors, (h, w, hp, wp, th, tw)


def vectors_to_image(vectors: np.ndarray, layout: tuple) -> np.ndarray:
    """Inverse of :func:`image_to_vectors`."""
    h, w, hp, wp, th, tw = layout
    img = (
        np.asarray(vectors, dtype=np.float64)
        .reshape(hp // th, wp // tw, th, tw)
        .transpose(0, 2, 1, 3)
        .reshape(hp, wp)
    )
    return img[:h, :w]


@dataclass
class VectorQuantResult:
    """Result of quantizing a raw set of vectors, independent of any image layout.

    This is the primitive both :func:`proxy_roundtrip` and the diagnostic sweeps
    are built on, so the rotated/naive comparison is literally the same code path
    in both cases.
    """

    reconstruction: np.ndarray = field(repr=False)
    indices: np.ndarray = field(repr=False)
    mse: float = 0.0
    clipped_fraction: float = 0.0
    payload_bits: float = 0.0
    side_info_bits: float = 0.0
    delta_max: float = 0.0
    incoherence_before: float = 0.0
    incoherence_after: float = 0.0
    n_levels: int = 0


def quantize_vectors(
    vectors: np.ndarray,
    *,
    bits: int,
    rotate: bool,
    range_mode: str = "per_block",
    clip_sigma: float = 3.0,
    remove_dc: bool = True,
    seed: int = DEFAULT_SEED,
    bits_per_block: np.ndarray | None = None,
) -> VectorQuantResult:
    """Rotate (optionally), quantize, and reconstruct a set of vectors.

    ``vectors`` has shape (n_blocks, n) with n a power of two. ``rotate=False``
    gives the naive per-dimension baseline at the same bit-width and the same
    side-info budget.

    ``bits_per_block`` overrides the flat ``bits`` with one width per block, as
    produced by :mod:`codec360.proxy.allocation`. The payload cost is then the
    real sum rather than ``bits * n``, so a matched-budget comparison stays
    matched even though the widths differ.
    """
    x = np.asarray(vectors, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f"expected (n_blocks, n), got {x.shape}")
    n_blocks, n = x.shape

    if remove_dc:
        dc = x.mean(axis=1, keepdims=True).astype(np.float16).astype(np.float64)
        centred = x - dc
    else:
        dc = None
        centred = x

    coeffs = randomised_rotation(centred, seed=seed) if rotate else centred

    spec = QuantSpec(bits=bits, range_mode=range_mode, clip_sigma=clip_sigma)
    params: QuantParams = fit_quantizer(coeffs, spec, bits_per_block=bits_per_block)
    indices, clipped = quantize(coeffs, params)
    dequantized = dequantize(indices, params)

    recovered = inverse_randomised_rotation(dequantized, seed=seed) if rotate else dequantized
    if dc is not None:
        recovered = recovered + dc

    if bits_per_block is None:
        payload_bits = float(bits * x.size)
    else:
        payload_bits = float(np.sum(np.asarray(bits_per_block, dtype=np.float64)) * n)

    side_bits = params.side_info_bits() + (16.0 * n_blocks if remove_dc else 0.0)
    return VectorQuantResult(
        reconstruction=recovered,
        indices=indices,
        mse=float(np.mean((recovered - x) ** 2)),
        clipped_fraction=clipped,
        payload_bits=payload_bits,
        side_info_bits=side_bits,
        delta_max=float(np.max(params.delta)),
        incoherence_before=float(np.nanmean(incoherence(centred))),
        incoherence_after=float(np.nanmean(incoherence(coeffs))),
        n_levels=int(np.max(params.levels)),
    )


@dataclass
class ProxyResult:
    """A single (compression ratio, error) operating point.

    There is no method here that returns a compression ratio without an error
    figure attached, by design.
    """

    bits: int
    rotate: bool
    range_mode: str
    remove_dc: bool
    tile: tuple[int, int]
    n_samples: int
    payload_bits: float
    side_info_bits: float
    raw_bits: float
    index_entropy_bits: float
    clipped_fraction: float
    error: ErrorStats
    delta_max: float
    incoherence_before: float
    incoherence_after: float
    reconstruction: np.ndarray = field(repr=False, default=None)
    #: Per-block bit-widths, when a rate allocator set them. ``None`` means flat.
    allocation: "BitAllocation | None" = field(repr=False, default=None)
    #: True when blocks were resampled onto a locally-isotropic grid first.
    prewarped: bool = False

    @property
    def coded_bits(self) -> float:
        return self.payload_bits + self.side_info_bits

    @property
    def compression_ratio(self) -> float:
        """Fixed-rate ratio: what the bitstream costs with no entropy coding."""
        return self.raw_bits / self.coded_bits

    @property
    def entropy_compression_ratio(self) -> float:
        """Ratio if the quantizer indices were entropy coded to their measured
        zeroth-order entropy. An estimate, and an optimistic one -- no real coder
        reaches its model's entropy exactly -- but it is the fairer number when
        rotation changes the index distribution as well as the error."""
        return self.raw_bits / (self.index_entropy_bits + self.side_info_bits)

    @property
    def bits_per_sample(self) -> float:
        return self.coded_bits / self.n_samples

    @property
    def label(self) -> str:
        tags = "".join(
            [
                " jac-alloc" if self.allocation is not None else "",
                " prewarp" if self.prewarped else "",
            ]
        )
        return f"{'rotated' if self.rotate else 'naive  '} {self.bits}-bit{tags}"

    def __str__(self) -> str:
        return (
            f"{self.label}: ratio {self.compression_ratio:5.2f}x "
            f"({self.bits_per_sample:.2f} bits/sample), {self.error}"
        )


def _index_entropy_bits(
    indices: np.ndarray, n_levels: int, bits_per_block: np.ndarray | None = None
) -> float:
    """Zeroth-order entropy of the quantizer indices, in bits.

    When a rate allocator gives blocks different widths the indices no longer
    share an alphabet -- index 3 out of 4 levels and index 3 out of 32 mean
    different things -- so blocks are histogrammed per width group and the
    entropies summed. Pooling them into one histogram instead mixes distributions
    of different support and *overstates* the entropy by 8-17% on a
    Jacobian-allocated frame, which would understate that arm's ratio and quietly
    bias a matched-budget comparison against it.
    """
    idx = np.asarray(indices)

    def entropy_of(sel: np.ndarray, levels: int) -> float:
        hist = np.bincount(sel.ravel(), minlength=levels).astype(np.float64)
        total = hist.sum()
        if total == 0:
            return 0.0
        p = hist[hist > 0] / total
        return float(total * -(p * np.log2(p)).sum())

    if bits_per_block is None:
        return entropy_of(idx, n_levels)

    bpb = np.asarray(bits_per_block, dtype=np.int64).reshape(-1)
    return float(sum(entropy_of(idx[bpb == b], 1 << int(b)) for b in np.unique(bpb)))


def proxy_roundtrip(
    image: np.ndarray,
    *,
    bits: int,
    rotate: bool,
    tile: tuple[int, int] = (8, 8),
    range_mode: str = "per_block",
    clip_sigma: float = 3.0,
    remove_dc: bool = True,
    seed: int = DEFAULT_SEED,
    peak: float = 255.0,
    weights: np.ndarray | None = None,
    allocation: "BitAllocation | None" = None,
    prewarp: "WarpPlan | None" = None,
) -> ProxyResult:
    """Run one proxy encode/decode on an image and measure both rate and error.

    ``rotate=False`` is the naive per-dimension baseline at the same bit-width and
    the same side-info budget.

    ``allocation`` replaces the flat bit-width with per-block widths summing to
    the same total (see :mod:`codec360.proxy.allocation`). ``prewarp`` resamples
    each block onto a locally-isotropic grid first (see
    :mod:`codec360.proxy.prewarp`). The two are independent by design so their
    effects can be measured apart rather than as one combined number.
    """
    reference = np.asarray(image, dtype=np.float64)
    source = apply_warp(reference, prewarp) if prewarp is not None else reference
    vectors, layout = image_to_vectors(source, tile)

    if allocation is not None and allocation.n_blocks != vectors.shape[0]:
        raise ValueError(
            f"allocation covers {allocation.n_blocks} blocks but the image has "
            f"{vectors.shape[0]} -- the allocation must be built for this exact geometry"
        )

    vq = quantize_vectors(
        vectors,
        bits=bits,
        rotate=rotate,
        range_mode=range_mode,
        clip_sigma=clip_sigma,
        remove_dc=remove_dc,
        seed=seed,
        bits_per_block=None if allocation is None else allocation.bits,
    )
    recon_image = vectors_to_image(vq.reconstruction, layout)
    if prewarp is not None:
        recon_image = invert_warp(recon_image, prewarp)

    n_samples = reference.size
    return ProxyResult(
        bits=bits,
        rotate=rotate,
        range_mode=range_mode,
        remove_dc=remove_dc,
        tile=tile,
        n_samples=n_samples,
        payload_bits=vq.payload_bits,
        side_info_bits=vq.side_info_bits,
        raw_bits=float(8.0 * n_samples),
        index_entropy_bits=_index_entropy_bits(
            vq.indices, vq.n_levels, None if allocation is None else allocation.bits
        ),
        clipped_fraction=vq.clipped_fraction,
        error=error_stats(reference, recon_image, peak=peak, weights=weights),
        delta_max=vq.delta_max,
        incoherence_before=vq.incoherence_before,
        incoherence_after=vq.incoherence_after,
        reconstruction=recon_image,
        allocation=allocation,
        prewarped=prewarp is not None,
    )


def compare_bitwidths(
    image: np.ndarray,
    bit_widths=(2, 3, 4, 6, 8),
    **kwargs,
) -> dict[bool, list[ProxyResult]]:
    """Sweep bit-widths for rotated and naive quantization on the same image.

    Returns ``{True: [rotated results], False: [naive results]}`` in the order of
    ``bit_widths``.
    """
    return {
        rotate: [proxy_roundtrip(image, bits=b, rotate=rotate, **kwargs) for b in bit_widths]
        for rotate in (True, False)
    }


def visually_lossless_threshold(
    results: list[ProxyResult], *, target_db: float = 40.0, use_ws: bool = False
) -> ProxyResult | None:
    """Smallest bit-width in ``results`` whose PSNR reaches ``target_db``.

    40 dB is the conventional rule-of-thumb boundary for "visually lossless" on
    8-bit content. It is a rule of thumb and nothing more: PSNR is not a
    perceptual metric, it does not model masking, and for 360 material viewed
    through a headset the relevant quantity is error over the *viewport*, not over
    the whole sphere. Treat the number this returns as a starting point for an
    eyeball check, not as a QC gate.
    """
    ordered = sorted(results, key=lambda r: r.bits)
    for r in ordered:
        value = r.error.ws_psnr_db if use_ws and r.error.ws_psnr_db is not None else r.error.psnr_db
        if value >= target_db:
            return r
    return None
