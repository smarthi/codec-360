"""End-to-end lossless master codec: container, encoder, decoder.

Bitstream layout (little-endian throughout)::

    magic   6 bytes  b"C360M1"
    version 1 byte
    dtype   1 byte   0 = uint8, 1 = uint16
    block   1 byte   spatial transform block size
    mode    1 byte   0 = intra, 1 = temporal difference
    coding  1 byte   0 = transform, 1 = transform bypass, 2 = stored raw
    n_frames, height, width   3 x uint32   (unpadded dimensions)
    payload_len uint32
    payload  <- single context-modelled range-coded stream for the whole GOP

Everything needed to decode is in the header; the decoder reconstructs the
entropy contexts from the geometry rather than reading them from the stream.

The whole group of pictures is entropy-coded as one stream so that a single set
of probability tables is amortised over all frames. The intra frame and the
difference frames get disjoint context ranges, because their coefficient
magnitude distributions differ by orders of magnitude and sharing tables between
them would waste rate.

Coding-mode decision
--------------------
The block transform is not universally a win. On near-Nyquist two-level content
(the synthetic checkerboard) it takes an image with a 2-symbol alphabet and
spreads it into wide-magnitude coefficients, and the coded result is *larger*
than the input -- measured, not hypothetical. An archival codec that can inflate
its input is not acceptable, so the encoder tries every applicable mode and keeps
the smallest, with a raw ``STORED`` mode as a hard ceiling. Cost is a few
milliseconds of extra encode time and one byte of header; the benefit is a
guarantee that the master path never expands, plus a per-content readout of when
the transform is actually earning its place.
"""

from __future__ import annotations

import struct
import time
from dataclasses import dataclass
from enum import IntEnum

import numpy as np

from . import entropy
from .reversible_transform import (
    coefficient_levels,
    inverse_transform_blocks,
    pad_to_blocks,
    transform_blocks,
    unpad_from_blocks,
)
from .temporal import TemporalMode, forward_temporal, inverse_temporal

__all__ = ["CodingMode", "LosslessResult", "encode_frames", "decode_frames", "roundtrip"]

_MAGIC = b"C360M1"
_VERSION = 2
_HEADER_FMT = "<6sBBBBBIIII"
_DTYPES = {0: np.uint8, 1: np.uint16}
_DTYPE_CODES = {np.dtype(np.uint8): 0, np.dtype(np.uint16): 1}


class CodingMode(IntEnum):
    """How the temporal residual is turned into a bitstream."""

    #: Reversible integer WHT on blocks, then bucket-modelled range coding.
    TRANSFORM = 0
    #: No spatial transform; residual values range-coded over their own alphabet.
    BYPASS = 1
    #: Raw sample bytes. The ceiling that stops the codec ever expanding input.
    STORED = 2


@dataclass
class LosslessResult:
    """Outcome of a lossless encode, with the bit-exactness verdict attached.

    ``bit_exact`` is not optional metadata -- a result with ``bit_exact=False``
    means the master path failed and the bitstream must not be used.
    """

    bitstream: bytes
    n_frames: int
    height: int
    width: int
    bytes_per_sample: int
    block: int
    mode: TemporalMode
    coding: CodingMode
    bit_exact: bool
    encode_seconds: float
    decode_seconds: float
    entropy_bound_bits: float
    #: Bitstream size for each mode the encoder considered, for reporting.
    mode_sizes: dict[str, int] | None = None

    @property
    def raw_bytes(self) -> int:
        return self.n_frames * self.height * self.width * self.bytes_per_sample

    @property
    def compressed_bytes(self) -> int:
        return len(self.bitstream)

    @property
    def compression_ratio(self) -> float:
        return self.raw_bytes / self.compressed_bytes

    @property
    def bits_per_sample(self) -> float:
        return 8.0 * self.compressed_bytes / (self.n_frames * self.height * self.width)

    @property
    def coder_efficiency(self) -> float:
        """Actual bits divided by the model's own entropy bound (>= 1.0 ideally ~1.0)."""
        if self.entropy_bound_bits <= 0:
            return float("nan")
        return (8.0 * self.compressed_bytes) / self.entropy_bound_bits


def _as_frames(frames: np.ndarray) -> np.ndarray:
    arr = np.asarray(frames)
    if arr.ndim == 2:
        arr = arr[None, ...]
    if arr.ndim != 3:
        raise ValueError(f"expected (n, h, w) or (h, w), got {arr.shape}")
    if arr.dtype not in _DTYPE_CODES:
        raise TypeError(f"lossless path takes uint8 or uint16 samples, got {arr.dtype}")
    return arr


def _build_contexts(n_frames: int, height: int, width: int, block: int, mode: TemporalMode):
    """Per-coefficient context ids, plus the context count.

    Contexts are (subband level) x (intra frame vs difference frame). The array
    is a pure function of the arguments, which is what lets the decoder rebuild
    it without any of it being transmitted.
    """
    levels = coefficient_levels(block)
    n_levels = int(levels.max()) + 1
    tile = np.tile(levels, (height // block, width // block))

    if mode is TemporalMode.INTRA or n_frames == 1:
        contexts = np.broadcast_to(tile, (n_frames, height, width)).reshape(-1)
        return np.ascontiguousarray(contexts), n_levels

    stacked = np.empty((n_frames, height, width), dtype=np.int64)
    stacked[0] = tile
    stacked[1:] = tile + n_levels
    return stacked.reshape(-1), 2 * n_levels


def _bypass_contexts(n_frames: int, height: int, width: int, mode: TemporalMode):
    """Contexts for bypass mode: intra frame vs difference frame, nothing more."""
    per_frame = height * width
    if mode is TemporalMode.INTRA or n_frames == 1:
        return np.zeros(n_frames * per_frame, dtype=np.int64), 1
    ctx = np.ones(n_frames * per_frame, dtype=np.int64)
    ctx[:per_frame] = 0
    return ctx, 2


def _bypass_alphabet(bytes_per_sample: int) -> tuple[int, int]:
    """(alphabet size, offset) for direct coding of residuals, or (0, 0) if unusable."""
    if bytes_per_sample != 1:
        # A 16-bit alphabet needs a 2 * (2**17 - 1) byte table per context, which
        # would dwarf the payload. Transform mode handles those depths.
        return 0, 0
    return 511, 255


def _block_grid(coeffs: np.ndarray, block: int) -> np.ndarray:
    """View a coefficient stack (n, hp, wp) as (n, hb, wb, block, block)."""
    n, hp, wp = coeffs.shape
    return coeffs.reshape(n, hp // block, block, wp // block, block).transpose(0, 1, 3, 2, 4)


def _skip_flags(coeffs: np.ndarray, block: int) -> np.ndarray:
    """One flag per block: 1 if any coefficient in it is nonzero.

    On 60fps content most blocks of a temporal residual are *identically* zero, and
    without this flag the coder pays a fraction of a bit for every one of the 64
    zero coefficients in every such block. Measured on the synthetic sequence, the
    flag is the difference between losing to plain LZMA and beating it -- LZ77 gets
    the same redundancy for free by matching whole repeated frames, so a codec
    without a skip mechanism is not actually competitive on static content.
    """
    grid = _block_grid(coeffs, block)
    return np.any(grid != 0, axis=(3, 4)).reshape(-1).astype(np.int64)


def _flag_contexts(n_frames: int, n_blocks_per_frame: int, mode: TemporalMode):
    """Skip flags get the same intra-vs-difference context split as coefficients."""
    if mode is TemporalMode.INTRA or n_frames == 1:
        return np.zeros(n_frames * n_blocks_per_frame, dtype=np.int64), 1
    ctx = np.ones(n_frames * n_blocks_per_frame, dtype=np.int64)
    ctx[:n_blocks_per_frame] = 0
    return ctx, 2


def _significant_mask(flags: np.ndarray, shape: tuple[int, int, int], block: int) -> np.ndarray:
    """Expand per-block flags to a per-coefficient boolean mask of ``shape``."""
    n, hp, wp = shape
    per_block = flags.reshape(n, hp // block, wp // block)
    expanded = np.repeat(np.repeat(per_block, block, axis=1), block, axis=2)
    return expanded.astype(bool)


def _transform_payload(residuals: np.ndarray, block: int, mode: TemporalMode) -> bytes:
    n = residuals.shape[0]
    coeffs = np.stack(
        [transform_blocks(pad_to_blocks(residuals[t], block)[0], block) for t in range(n)]
    )
    _, hp, wp = coeffs.shape

    flags = _skip_flags(coeffs, block)
    flag_ctx, n_flag_ctx = _flag_contexts(n, (hp // block) * (wp // block), mode)
    flag_payload = entropy.encode_direct(flags, flag_ctx, n_flag_ctx, alphabet=2, offset=0)

    contexts, n_contexts = _build_contexts(n, hp, wp, block, mode)
    keep = _significant_mask(flags, coeffs.shape, block).reshape(-1)
    value_payload = entropy.encode_values(
        coeffs.reshape(-1)[keep], contexts[keep], n_contexts
    )
    return struct.pack("<I", len(flag_payload)) + flag_payload + value_payload


def _transform_coefficients(payload: bytes, n: int, hp: int, wp: int, block: int, mode: TemporalMode):
    """Inverse of :func:`_transform_payload`: recover the full coefficient stack."""
    (flag_len,) = struct.unpack("<I", payload[:4])
    flag_ctx, n_flag_ctx = _flag_contexts(n, (hp // block) * (wp // block), mode)
    flags = entropy.decode_direct(payload[4 : 4 + flag_len], flag_ctx, n_flag_ctx)

    contexts, n_contexts = _build_contexts(n, hp, wp, block, mode)
    keep = _significant_mask(flags, (n, hp, wp), block).reshape(-1)
    values = entropy.decode_values(payload[4 + flag_len :], contexts[keep], n_contexts)

    coeffs = np.zeros(n * hp * wp, dtype=np.int64)
    coeffs[keep] = values
    return coeffs.reshape(n, hp, wp)


def _bypass_payload(residuals: np.ndarray, mode: TemporalMode, bytes_per_sample: int) -> bytes:
    alphabet, offset = _bypass_alphabet(bytes_per_sample)
    n, h, w = residuals.shape
    contexts, n_contexts = _bypass_contexts(n, h, w, mode)
    return entropy.encode_direct(
        residuals.reshape(-1), contexts, n_contexts, alphabet=alphabet, offset=offset
    )


def _pack(arr: np.ndarray, block: int, mode: TemporalMode, coding: CodingMode, payload: bytes) -> bytes:
    n, h, w = arr.shape
    header = struct.pack(
        _HEADER_FMT,
        _MAGIC,
        _VERSION,
        _DTYPE_CODES[arr.dtype],
        block,
        {TemporalMode.INTRA: 0, TemporalMode.DIFFERENCE: 1}[mode],
        int(coding),
        n,
        h,
        w,
        len(payload),
    )
    return header + payload


def encode_frames(
    frames: np.ndarray,
    *,
    block: int = 8,
    mode: TemporalMode = TemporalMode.DIFFERENCE,
    coding: CodingMode | None = None,
    return_sizes: bool = False,
) -> bytes | tuple[bytes, dict[str, int]]:
    """Encode integer frames losslessly. ``frames`` is (n, h, w) or (h, w).

    With ``coding=None`` (default) every applicable coding mode is tried and the
    smallest bitstream wins. Pass an explicit :class:`CodingMode` to force one,
    which is what the reporting script does to show what each mode costs.
    """
    arr = _as_frames(frames)
    residuals = forward_temporal(arr, mode)
    bps = arr.dtype.itemsize

    candidates: dict[CodingMode, bytes] = {}
    wanted = [coding] if coding is not None else list(CodingMode)

    for cm in wanted:
        if cm is CodingMode.TRANSFORM:
            candidates[cm] = _pack(arr, block, mode, cm, _transform_payload(residuals, block, mode))
        elif cm is CodingMode.BYPASS:
            if _bypass_alphabet(bps)[0] == 0:
                if coding is not None:
                    raise ValueError("bypass mode is only available for 8-bit samples")
                continue
            candidates[cm] = _pack(arr, block, mode, cm, _bypass_payload(residuals, mode, bps))
        elif cm is CodingMode.STORED:
            candidates[cm] = _pack(arr, block, mode, cm, arr.tobytes())

    best = min(candidates.items(), key=lambda kv: len(kv[1]))[1]
    if return_sizes:
        return best, {cm.name: len(bs) for cm, bs in candidates.items()}
    return best


def decode_frames(bitstream: bytes) -> np.ndarray:
    """Decode a bitstream produced by :func:`encode_frames`."""
    head_size = struct.calcsize(_HEADER_FMT)
    magic, version, dtype_code, block, mode_code, coding_code, n, h, w, payload_len = struct.unpack(
        _HEADER_FMT, bitstream[:head_size]
    )
    if magic != _MAGIC:
        raise ValueError("not a codec-360 master bitstream")
    if version != _VERSION:
        raise ValueError(f"unsupported bitstream version {version}")

    dtype = np.dtype(_DTYPES[dtype_code])
    mode = TemporalMode.INTRA if mode_code == 0 else TemporalMode.DIFFERENCE
    coding = CodingMode(coding_code)
    payload = bitstream[head_size : head_size + payload_len]

    if coding is CodingMode.STORED:
        return np.frombuffer(payload, dtype=dtype).reshape(n, h, w).copy()

    if coding is CodingMode.BYPASS:
        contexts, n_contexts = _bypass_contexts(n, h, w, mode)
        residuals = entropy.decode_direct(payload, contexts, n_contexts).reshape(n, h, w)
    else:
        hp = h + (-h) % block
        wp = w + (-w) % block
        coeffs = _transform_coefficients(payload, n, hp, wp, block, mode)
        residuals = np.empty((n, h, w), dtype=np.int64)
        for t in range(n):
            residuals[t] = unpad_from_blocks(inverse_transform_blocks(coeffs[t], block), (h, w))

    return inverse_temporal(residuals, mode).astype(dtype)


def _entropy_bound_bits(arr: np.ndarray, block: int, mode: TemporalMode) -> float:
    """Bucket-model entropy of the coefficients the transform mode would actually code.

    Diagnostic only. Skipped blocks and container headers are excluded, so the
    ratio of real bits to this bound slightly overstates coder overhead -- it is
    here to catch rate leaking out of the entropy stage, not to be a rate model.
    """
    residuals = forward_temporal(arr, mode)
    n = arr.shape[0]
    coeffs = np.stack(
        [transform_blocks(pad_to_blocks(residuals[t], block)[0], block) for t in range(n)]
    )
    _, hp, wp = coeffs.shape
    contexts, n_contexts = _build_contexts(n, hp, wp, block, mode)
    keep = _significant_mask(_skip_flags(coeffs, block), coeffs.shape, block).reshape(-1)
    return entropy.estimate_entropy_bits(coeffs.reshape(-1)[keep], contexts[keep], n_contexts)


def roundtrip(
    frames: np.ndarray,
    *,
    block: int = 8,
    mode: TemporalMode = TemporalMode.DIFFERENCE,
    coding: CodingMode | None = None,
    verify: bool = True,
) -> LosslessResult:
    """Encode, decode, and verify bit-exactness in one call.

    Raises :class:`AssertionError` when ``verify`` is set and reconstruction is
    not bit-identical. Failing loudly here is the entire contract of this path:
    a master that is "almost" lossless is not a master.
    """
    arr = _as_frames(frames)

    t0 = time.perf_counter()
    bitstream, sizes = encode_frames(arr, block=block, mode=mode, coding=coding, return_sizes=True)
    t1 = time.perf_counter()
    decoded = decode_frames(bitstream)
    t2 = time.perf_counter()

    exact = decoded.shape == arr.shape and decoded.dtype == arr.dtype and np.array_equal(decoded, arr)
    if verify and not exact:
        n_bad = int(np.count_nonzero(decoded.astype(np.int64) - arr.astype(np.int64)))
        worst = int(np.abs(decoded.astype(np.int64) - arr.astype(np.int64)).max())
        raise AssertionError(
            "LOSSLESS PATH VIOLATION: reconstruction is not bit-exact "
            f"({n_bad} differing samples, max |error| = {worst}). "
            "The master path must never lose a bit."
        )

    bound = _entropy_bound_bits(arr, block, mode)

    return LosslessResult(
        bitstream=bitstream,
        n_frames=arr.shape[0],
        height=arr.shape[1],
        width=arr.shape[2],
        bytes_per_sample=arr.dtype.itemsize,
        block=block,
        mode=mode,
        coding=CodingMode(bitstream[struct.calcsize("<6sBBBB")]),
        bit_exact=bool(exact),
        encode_seconds=t1 - t0,
        decode_seconds=t2 - t1,
        entropy_bound_bits=bound,
        mode_sizes=sizes,
    )
