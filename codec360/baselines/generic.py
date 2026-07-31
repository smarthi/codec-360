"""General-purpose compressors as an always-available sanity floor.

These are not video codecs and this is not a fair fight in either direction:
zlib/lzma/bz2 see no image structure at all, but LZMA in particular is a very
strong general model and will beat a weak codec outright. The question they answer
is the one that matters when ffmpeg is missing: *is the master path doing anything
that a generic compressor could not?* If LZMA on raw bytes beats the codec, the
codec is not earning its complexity.

Both raw frames and first-order temporal differences are measured, because a
generic compressor with differencing in front of it is a genuinely competitive
cheap baseline for near-static content and it would be dishonest to compare only
against its weakest form.
"""

from __future__ import annotations

import bz2
import lzma
import zlib
from dataclasses import dataclass

import numpy as np

__all__ = ["GenericResult", "generic_baselines"]


@dataclass
class GenericResult:
    name: str
    raw_bytes: int
    compressed_bytes: int

    @property
    def compression_ratio(self) -> float:
        return self.raw_bytes / self.compressed_bytes

    def __str__(self) -> str:
        return f"{self.name}: {self.compression_ratio:.2f}x"


def _difference_bytes(frames: np.ndarray) -> bytes:
    """First-order temporal differences, wrapped into the sample's own width.

    Wrapping modulo 2**bits keeps the byte width identical to the input so the
    comparison is like-for-like; the operation is reversible for the same reason.
    """
    a = frames.astype(np.int64)
    diff = np.empty_like(a)
    diff[0] = a[0]
    diff[1:] = a[1:] - a[:-1]
    modulus = 1 << (8 * frames.dtype.itemsize)
    return (diff % modulus).astype(frames.dtype).tobytes()


def generic_baselines(frames: np.ndarray) -> list[GenericResult]:
    """Compress ``frames`` (n, h, w) with stdlib compressors, raw and differenced."""
    arr = np.asarray(frames)
    if arr.ndim == 2:
        arr = arr[None, ...]
    raw = arr.tobytes()
    diffed = _difference_bytes(arr)

    variants = {
        "zlib -9 (raw)": lambda b: zlib.compress(b, 9),
        "bz2 -9 (raw)": lambda b: bz2.compress(b, 9),
        "lzma (raw)": lambda b: lzma.compress(b, preset=6),
    }
    results = [GenericResult(name, len(raw), len(fn(raw))) for name, fn in variants.items()]
    results.append(
        GenericResult("lzma (temporal diff)", len(raw), len(lzma.compress(diffed, preset=6)))
    )
    return results
