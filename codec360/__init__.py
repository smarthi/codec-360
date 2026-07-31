"""codec-360: dual-path codec prototype for 360-degree / 60fps spherical video.

Two independent paths, deliberately kept in separate subpackages:

- ``codec360.lossless`` -- the archival master path. Bit-exact reconstruction,
  no quantization anywhere in the pipeline.
- ``codec360.proxy`` -- the editorial preview path. Rotate-then-quantize with a
  measured, bounded reconstruction error.

Everything upstream of the two paths (synthetic content, projections, metrics)
lives in the top-level modules so both paths can share it without sharing any
rate/distortion machinery.
"""

__version__ = "0.1.0"

__all__ = [
    "spherical",
    "projections",
    "sequence",
    "metrics",
    "lossless",
    "proxy",
    "baselines",
]
