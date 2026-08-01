"""End-to-end lossless master codec: container, encoder, decoder.

Bitstream layout (little-endian throughout)::

    magic      6 bytes  b"C360M1"
    version    1 byte
    dtype      1 byte   0 = uint8, 1 = uint16
    block      1 byte   base spatial transform block size
    mode       1 byte   0 = intra, 1 = temporal difference
    coding     1 byte   0 = transform, 1 = transform bypass, 2 = stored raw
    projection 1 byte   0 = generic, 1 = equirect, 2 = cubemap
    blocks     1 byte   0 = fixed square, 1 = anisotropic latitude bands
    n_frames, height, width   3 x uint32   (unpadded dimensions)
    payload_len uint32
    payload  <- single context-modelled range-coded stream for the whole GOP

Everything needed to decode is in the header; the decoder reconstructs the
entropy contexts from the geometry rather than reading them from the stream.
The same is true of the *block geometry* itself: with ``blocks = 1`` the
per-latitude-band block shapes are recomputed by
:func:`~codec360.lossless.block_geometry.plan_blocks` from ``projection``,
``height``, ``width`` and ``block``, all of which are already above. Nothing
about the band layout is transmitted.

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
from .block_geometry import BlockPlan, Projection, plan_blocks
from .reversible_transform import (
    inverse_transform_plan,
    pad_to_plan,
    plan_level_map,
    plan_n_levels,
    transform_plan,
    unpad_from_blocks,
)
from .temporal import TemporalMode, forward_temporal, inverse_temporal

__all__ = [
    "BlockMode",
    "CodingMode",
    "LosslessResult",
    "Projection",
    "encode_frames",
    "decode_frames",
    "roundtrip",
]

_MAGIC = b"C360M1"
_VERSION = 3
_HEADER_FMT = "<6sBBBBBBBIIII"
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


class BlockMode(IntEnum):
    """Block geometry for the spatial transform.

    ``ANISOTROPIC`` is a pure geometry decision derived from the header, so it
    costs no side information and cannot affect invertibility -- each band is
    still a set of non-overlapping power-of-two blocks running the same exact
    integer lifting transform.
    """

    #: Uniform ``block x block`` squares everywhere. The original behaviour.
    FIXED = 0
    #: Per-latitude-band shapes sized from the projection Jacobian.
    ANISOTROPIC = 1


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
    projection: Projection = Projection.GENERIC
    block_mode: BlockMode = BlockMode.FIXED
    #: The block geometry actually used. Derived, never transmitted.
    plan: BlockPlan | None = None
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


def _resolve_plan(
    projection: Projection, block_mode: BlockMode, block: int, height: int, width: int
) -> BlockPlan:
    """The block plan for one frame geometry. Identical on both sides by construction."""
    return plan_blocks(
        projection,
        height,
        width,
        base=block,
        anisotropic=block_mode is BlockMode.ANISOTROPIC,
    )


def _build_contexts(plan: BlockPlan, n_frames: int, mode: TemporalMode):
    """Per-coefficient context ids, plus the context count.

    Contexts are (subband level) x (intra frame vs difference frame). The array
    is a pure function of the arguments, which is what lets the decoder rebuild
    it without any of it being transmitted. With anisotropic bands the level map
    varies down the frame, but it is still a pure function of the plan, which is
    itself a pure function of header fields.
    """
    tile = plan_level_map(plan)
    n_levels = plan_n_levels(plan)

    if mode is TemporalMode.INTRA or n_frames == 1:
        contexts = np.broadcast_to(tile, (n_frames, plan.height, plan.width)).reshape(-1)
        return np.ascontiguousarray(contexts), n_levels

    stacked = np.empty((n_frames, plan.height, plan.width), dtype=np.int64)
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


def _skip_flags(coeffs: np.ndarray, plan: BlockPlan) -> np.ndarray:
    """One flag per block: 1 if any coefficient in it is nonzero.

    Ordered frame-major, then band in plan order, then raster within the band --
    a deterministic order the decoder reproduces from the plan.

    On 60fps content most blocks of a temporal residual are *identically* zero, and
    without this flag the coder pays a fraction of a bit for every one of the 64
    zero coefficients in every such block. Measured on the synthetic sequence, the
    flag is the difference between losing to plain LZMA and beating it -- LZ77 gets
    the same redundancy for free by matching whole repeated frames, so a codec
    without a skip mechanism is not actually competitive on static content.
    """
    n = coeffs.shape[0]
    parts = []
    for band in plan.bands:
        sub = coeffs[:, band.row_start : band.row_stop, :]
        grid = sub.reshape(
            n, band.blocks_down, band.bh, band.blocks_across(plan.width), band.bw
        )
        parts.append(np.any(grid != 0, axis=(2, 4)).reshape(n, -1))
    return np.concatenate(parts, axis=1).reshape(-1).astype(np.int64)


def _flag_contexts(n_frames: int, n_blocks_per_frame: int, mode: TemporalMode):
    """Skip flags get the same intra-vs-difference context split as coefficients."""
    if mode is TemporalMode.INTRA or n_frames == 1:
        return np.zeros(n_frames * n_blocks_per_frame, dtype=np.int64), 1
    ctx = np.ones(n_frames * n_blocks_per_frame, dtype=np.int64)
    ctx[:n_blocks_per_frame] = 0
    return ctx, 2


def _significant_mask(flags: np.ndarray, plan: BlockPlan, n: int) -> np.ndarray:
    """Expand per-block flags to a per-coefficient boolean mask, shape (n, H, W)."""
    per_frame = flags.reshape(n, plan.n_blocks)
    out = np.empty((n, plan.height, plan.width), dtype=bool)
    offset = 0
    for band in plan.bands:
        across = band.blocks_across(plan.width)
        count = band.blocks_down * across
        grid = per_frame[:, offset : offset + count].reshape(n, band.blocks_down, across)
        expanded = np.repeat(np.repeat(grid, band.bh, axis=1), band.bw, axis=2)
        out[:, band.row_start : band.row_stop, :] = expanded.astype(bool)
        offset += count
    return out


def _transform_payload(residuals: np.ndarray, plan: BlockPlan, mode: TemporalMode) -> bytes:
    n = residuals.shape[0]
    coeffs = np.stack(
        [transform_plan(pad_to_plan(residuals[t], plan)[0], plan) for t in range(n)]
    )

    flags = _skip_flags(coeffs, plan)
    flag_ctx, n_flag_ctx = _flag_contexts(n, plan.n_blocks, mode)
    flag_payload = entropy.encode_direct(flags, flag_ctx, n_flag_ctx, alphabet=2, offset=0)

    contexts, n_contexts = _build_contexts(plan, n, mode)
    keep = _significant_mask(flags, plan, n).reshape(-1)
    value_payload = entropy.encode_values(
        coeffs.reshape(-1)[keep], contexts[keep], n_contexts
    )
    return struct.pack("<I", len(flag_payload)) + flag_payload + value_payload


def _transform_coefficients(payload: bytes, n: int, plan: BlockPlan, mode: TemporalMode):
    """Inverse of :func:`_transform_payload`: recover the full coefficient stack."""
    (flag_len,) = struct.unpack("<I", payload[:4])
    flag_ctx, n_flag_ctx = _flag_contexts(n, plan.n_blocks, mode)
    flags = entropy.decode_direct(payload[4 : 4 + flag_len], flag_ctx, n_flag_ctx)

    contexts, n_contexts = _build_contexts(plan, n, mode)
    keep = _significant_mask(flags, plan, n).reshape(-1)
    values = entropy.decode_values(payload[4 + flag_len :], contexts[keep], n_contexts)

    coeffs = np.zeros(n * plan.height * plan.width, dtype=np.int64)
    coeffs[keep] = values
    return coeffs.reshape(n, plan.height, plan.width)


def _bypass_payload(residuals: np.ndarray, mode: TemporalMode, bytes_per_sample: int) -> bytes:
    alphabet, offset = _bypass_alphabet(bytes_per_sample)
    n, h, w = residuals.shape
    contexts, n_contexts = _bypass_contexts(n, h, w, mode)
    return entropy.encode_direct(
        residuals.reshape(-1), contexts, n_contexts, alphabet=alphabet, offset=offset
    )


def _pack(
    arr: np.ndarray,
    block: int,
    mode: TemporalMode,
    coding: CodingMode,
    projection: Projection,
    block_mode: BlockMode,
    payload: bytes,
) -> bytes:
    n, h, w = arr.shape
    header = struct.pack(
        _HEADER_FMT,
        _MAGIC,
        _VERSION,
        _DTYPE_CODES[arr.dtype],
        block,
        {TemporalMode.INTRA: 0, TemporalMode.DIFFERENCE: 1}[mode],
        int(coding),
        int(projection),
        int(block_mode),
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
    projection: Projection = Projection.GENERIC,
    block_mode: BlockMode | None = None,
    return_sizes: bool = False,
) -> bytes | tuple[bytes, dict[str, int]]:
    """Encode integer frames losslessly. ``frames`` is (n, h, w) or (h, w).

    With ``coding=None`` (default) every applicable coding mode is tried and the
    smallest bitstream wins. Pass an explicit :class:`CodingMode` to force one,
    which is what the reporting script does to show what each mode costs.

    ``block_mode=None`` (default) likewise races :class:`BlockMode.FIXED` against
    :class:`BlockMode.ANISOTROPIC` and keeps the smaller, so choosing anisotropic
    bands can never make a bitstream worse. Pass an explicit mode to force one,
    which is what the Jacobian report does to show what the geometry is worth.
    For any projection other than ``EQUIRECT`` both modes yield the identical
    uniform plan, so the race is free there and the result is unchanged.

    ``projection`` and ``block_mode`` together select the spatial block geometry.
    They only affect ``TRANSFORM`` mode -- ``BYPASS`` and ``STORED`` have no
    blocks -- but they are written to the header unconditionally so the stream
    stays self-describing.
    """
    arr = _as_frames(frames)
    residuals = forward_temporal(arr, mode)
    bps = arr.dtype.itemsize
    _, h, w = arr.shape

    candidates: dict[CodingMode, bytes] = {}
    wanted = [coding] if coding is not None else list(CodingMode)
    block_modes = list(BlockMode) if block_mode is None else [block_mode]

    def pack(cm: CodingMode, bm: BlockMode, payload: bytes) -> bytes:
        return _pack(arr, block, mode, cm, projection, bm, payload)

    for cm in wanted:
        if cm is CodingMode.TRANSFORM:
            # Race the block geometries for the same reason the coding modes are
            # raced: anisotropic bands are not universally a win either. On
            # near-Nyquist content a long 2x32 block spans many sign changes where
            # a square 8x8 spans few, and forcing ANISOTROPIC there costs 12.7% on
            # the synthetic checkerboard. Today that is masked because such content
            # picks BYPASS anyway, but that is the mode race saving it, not a
            # property of the geometry -- so the geometry gets its own race.
            best_bs = None
            for bm in block_modes:
                plan = _resolve_plan(projection, bm, block, h, w)
                bs = pack(cm, bm, _transform_payload(residuals, plan, mode))
                if best_bs is None or len(bs) < len(best_bs):
                    best_bs = bs
            candidates[cm] = best_bs
        elif cm is CodingMode.BYPASS:
            if _bypass_alphabet(bps)[0] == 0:
                if coding is not None:
                    raise ValueError("bypass mode is only available for 8-bit samples")
                continue
            # No blocks exist in this mode, so the header's block byte is inert.
            candidates[cm] = pack(cm, block_modes[0], _bypass_payload(residuals, mode, bps))
        elif cm is CodingMode.STORED:
            candidates[cm] = pack(cm, block_modes[0], arr.tobytes())

    best = min(candidates.items(), key=lambda kv: len(kv[1]))[1]
    if return_sizes:
        return best, {cm.name: len(bs) for cm, bs in candidates.items()}
    return best


def decode_frames(bitstream: bytes) -> np.ndarray:
    """Decode a bitstream produced by :func:`encode_frames`."""
    head_size = struct.calcsize(_HEADER_FMT)
    (
        magic, version, dtype_code, block, mode_code, coding_code,
        projection_code, block_mode_code, n, h, w, payload_len,
    ) = struct.unpack(_HEADER_FMT, bitstream[:head_size])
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
        # Rebuilt from the header alone -- nothing about the band layout is read
        # from the stream, exactly as with the entropy contexts.
        plan = _resolve_plan(
            Projection(projection_code), BlockMode(block_mode_code), block, h, w
        )
        coeffs = _transform_coefficients(payload, n, plan, mode)
        residuals = np.empty((n, h, w), dtype=np.int64)
        for t in range(n):
            residuals[t] = unpad_from_blocks(inverse_transform_plan(coeffs[t], plan), (h, w))

    return inverse_temporal(residuals, mode).astype(dtype)


def _entropy_bound_bits(arr: np.ndarray, plan: BlockPlan, mode: TemporalMode) -> float:
    """Bucket-model entropy of the coefficients the transform mode would actually code.

    Diagnostic only. Skipped blocks and container headers are excluded, so the
    ratio of real bits to this bound slightly overstates coder overhead -- it is
    here to catch rate leaking out of the entropy stage, not to be a rate model.
    """
    residuals = forward_temporal(arr, mode)
    n = arr.shape[0]
    coeffs = np.stack(
        [transform_plan(pad_to_plan(residuals[t], plan)[0], plan) for t in range(n)]
    )
    contexts, n_contexts = _build_contexts(plan, n, mode)
    keep = _significant_mask(_skip_flags(coeffs, plan), plan, n).reshape(-1)
    return entropy.estimate_entropy_bits(coeffs.reshape(-1)[keep], contexts[keep], n_contexts)


def roundtrip(
    frames: np.ndarray,
    *,
    block: int = 8,
    mode: TemporalMode = TemporalMode.DIFFERENCE,
    coding: CodingMode | None = None,
    projection: Projection = Projection.GENERIC,
    block_mode: BlockMode | None = None,
    verify: bool = True,
) -> LosslessResult:
    """Encode, decode, and verify bit-exactness in one call.

    Raises :class:`AssertionError` when ``verify`` is set and reconstruction is
    not bit-identical. Failing loudly here is the entire contract of this path:
    a master that is "almost" lossless is not a master.

    ``block_mode=None`` races the block geometries; the mode that won is read
    back off the header rather than assumed, the same way ``coding`` is.
    """
    arr = _as_frames(frames)

    t0 = time.perf_counter()
    bitstream, sizes = encode_frames(
        arr,
        block=block,
        mode=mode,
        coding=coding,
        projection=projection,
        block_mode=block_mode,
        return_sizes=True,
    )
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

    # Which geometry actually won, taken from the stream rather than assumed --
    # with block_mode=None the encoder may have picked either.
    chosen_block_mode = BlockMode(bitstream[struct.calcsize("<6sBBBBBB")])
    plan = _resolve_plan(projection, chosen_block_mode, block, arr.shape[1], arr.shape[2])
    bound = _entropy_bound_bits(arr, plan, mode)

    return LosslessResult(
        bitstream=bitstream,
        n_frames=arr.shape[0],
        height=arr.shape[1],
        width=arr.shape[2],
        bytes_per_sample=arr.dtype.itemsize,
        block=block,
        mode=mode,
        coding=CodingMode(bitstream[struct.calcsize("<6sBBBB")]),
        projection=projection,
        block_mode=chosen_block_mode,
        plan=plan,
        bit_exact=bool(exact),
        encode_seconds=t1 - t0,
        decode_seconds=t2 - t1,
        entropy_bound_bits=bound,
        mode_sizes=sizes,
    )
