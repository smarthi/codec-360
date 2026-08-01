"""Bounded-error proxy path: editorial/preview proxies.

This path is *allowed* to lose information. What it is not allowed to do is lose
information without measuring it, so every result it produces is a (compression
ratio, error) pair.

Nothing in here is imported by :mod:`codec360.lossless`, and nothing in here
imports from it. That separation is deliberate: a quantizer that leaks into the
master path is a data-loss bug, and a lossless constraint that leaks into this
path silently caps its compression.

Pipeline: block into vectors -> randomised Hadamard rotation -> uniform scalar
quantization -> dequantize -> inverse rotation.

Two optional geometric stages sit either side of that core, both driven purely by
the projection and both costing zero side information:

* :mod:`~codec360.proxy.allocation` -- per-block bit-widths from solid angle, at
  a matched total budget.
* :mod:`~codec360.proxy.prewarp` -- resampling each block onto a locally
  isotropic grid. Lossy by construction, hence proxy-path-only.
"""

from .allocation import (
    BitAllocation,
    allocate_bits,
    block_solid_angles,
    flat_allocation,
    jacobian_allocation,
)
from .codec import (
    DEFAULT_SEED,
    ProxyResult,
    VectorQuantResult,
    compare_bitwidths,
    image_to_vectors,
    proxy_roundtrip,
    quantize_vectors,
    vectors_to_image,
    visually_lossless_threshold,
)
from .hadamard import (
    fwht,
    ifwht,
    inverse_randomised_rotation,
    rademacher_signs,
    randomised_rotation,
)
from .prewarp import (
    WarpPlan,
    apply_warp,
    invert_warp,
    plan_warp,
    warp_noise_floor,
)
from .quantizer import (
    RANGE_MODES,
    QuantParams,
    QuantSpec,
    dequantize,
    fit_quantizer,
    quantize,
)

__all__ = [
    "DEFAULT_SEED",
    "ProxyResult",
    "VectorQuantResult",
    "BitAllocation",
    "allocate_bits",
    "block_solid_angles",
    "flat_allocation",
    "jacobian_allocation",
    "WarpPlan",
    "plan_warp",
    "apply_warp",
    "invert_warp",
    "warp_noise_floor",
    "quantize_vectors",
    "proxy_roundtrip",
    "compare_bitwidths",
    "visually_lossless_threshold",
    "image_to_vectors",
    "vectors_to_image",
    "fwht",
    "ifwht",
    "randomised_rotation",
    "inverse_randomised_rotation",
    "rademacher_signs",
    "QuantSpec",
    "QuantParams",
    "RANGE_MODES",
    "fit_quantizer",
    "quantize",
    "dequantize",
]
