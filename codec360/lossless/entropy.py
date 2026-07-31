"""Entropy stage: context-modelled range coding of integer residuals.

The arithmetic coder itself is not hand-rolled -- it is `constriction`'s
range coder (Bamler, U. Tuebingen), a tested implementation with exactly
matched encoder/decoder semantics. What this module contributes is the *model*:

Magnitude bucketing (exp-Golomb style binarisation)
    Transform coefficients have an unbounded, extremely heavy-tailed
    distribution, so a flat alphabet over all possible values is unusable. Each
    signed value is zigzag-mapped to a non-negative integer ``u``, split into a
    *bucket* ``k = u.bit_length()`` and ``k-1`` raw low bits. The bucket carries
    almost all of the statistical structure and lives in a 64-symbol alphabet;
    the low bits within a bucket are close to uniform, so they are coded with a
    uniform model at essentially no modelling cost. This is the same trick real
    codecs use for coefficient magnitudes.

Per-context probability tables
    Buckets are coded with one probability table per context, where the context
    is the coefficient's subband level (see
    :func:`~codec360.lossless.reversible_transform.coefficient_levels`). A
    level-0 coefficient and a finest-detail coefficient have wildly different
    magnitude distributions and sharing one table across them costs real bits.

Two-pass (semi-adaptive) rather than backward-adaptive
    Tables are measured from the actual data and transmitted in the header. This
    is a deliberate trade: a backward-adaptive coder needs no header but must
    update the model after every symbol, which in Python means a per-symbol
    interpreted loop and a ~100x slowdown, whereas the two-pass scheme encodes
    whole numpy arrays in one call. The header is small (a few hundred bytes) and
    -- importantly -- **it is counted in every compression ratio this project
    reports**, so the trade is not hidden.

Stream ordering
    All buckets are coded first (grouped by context), then all raw low bits
    (grouped by bucket width). The decoder can reproduce both groupings: the
    context of every position is a pure function of the frame geometry, and the
    bucket widths are known once the buckets have been decoded. This keeps
    everything vectorised while remaining exactly invertible.
"""

from __future__ import annotations

import struct
import zlib

import numpy as np

try:
    import constriction
except ImportError as exc:  # pragma: no cover - dependency is declared
    raise ImportError(
        "codec-360's lossless entropy stage requires `constriction`; "
        "install it with `pip install constriction`"
    ) from exc

__all__ = [
    "ALPHABET",
    "encode_values",
    "decode_values",
    "encode_direct",
    "decode_direct",
    "estimate_entropy_bits",
]

#: Bucket alphabet: k = u.bit_length() for u in [0, 2**63), so k in [0, 63].
ALPHABET = 64

_MAX_CHUNK_BITS = 16  # constriction's Uniform model requires size < 2**24
_MAX_TABLE_COUNT = 65535
_MAGIC = b"C360E1"


def _zigzag(values: np.ndarray) -> np.ndarray:
    """Signed -> non-negative, interleaving so small magnitudes stay small."""
    v = np.asarray(values, dtype=np.int64)
    return np.where(v >= 0, 2 * v, -2 * v - 1).astype(np.uint64)


def _unzigzag(u: np.ndarray) -> np.ndarray:
    u = np.asarray(u, dtype=np.uint64)
    even = (u & np.uint64(1)) == np.uint64(0)
    half = (u >> np.uint64(1)).astype(np.int64)
    return np.where(even, half, -half - 1).astype(np.int64)


def _bit_length(u: np.ndarray) -> np.ndarray:
    """Vectorised int.bit_length for uint64 input."""
    u = np.asarray(u, dtype=np.uint64)
    out = np.zeros(u.shape, dtype=np.int32)
    remaining = u.copy()
    # 64 iterations would be wasteful; halve the search with a coarse pass.
    for shift in (32, 16, 8, 4, 2, 1):
        big = remaining >= (np.uint64(1) << np.uint64(shift))
        out += (big * shift).astype(np.int32)
        remaining = np.where(big, remaining >> np.uint64(shift), remaining)
    return out + (remaining > np.uint64(0)).astype(np.int32)


def _chunk_widths(nbits: int) -> list[int]:
    """Split ``nbits`` raw bits into chunks a Uniform model can carry."""
    widths = []
    while nbits > 0:
        w = min(nbits, _MAX_CHUNK_BITS)
        widths.append(w)
        nbits -= w
    return widths


def _scale_counts(counts: np.ndarray) -> np.ndarray:
    """Compress a histogram into uint16 without turning nonzero into zero."""
    counts = np.asarray(counts, dtype=np.int64)
    peak = int(counts.max()) if counts.size else 0
    if peak <= _MAX_TABLE_COUNT:
        return counts.astype(np.uint16)
    scaled = (counts * _MAX_TABLE_COUNT + peak - 1) // peak
    return scaled.astype(np.uint16)


def _model(table_row: np.ndarray) -> "constriction.stream.model.Categorical":
    probs = np.asarray(table_row, dtype=np.float64)
    return constriction.stream.model.Categorical(probs, perfect=False)


def encode_values(values: np.ndarray, contexts: np.ndarray, n_contexts: int) -> bytes:
    """Range-code ``values`` (signed ints) using per-context bucket models.

    ``contexts`` must be an array of the same length holding a context id in
    ``[0, n_contexts)`` for each value, and must be reproducible by the decoder
    from the frame geometry alone -- it is not transmitted.
    """
    values = np.asarray(values, dtype=np.int64).ravel()
    contexts = np.asarray(contexts, dtype=np.int64).ravel()
    if values.shape != contexts.shape:
        raise ValueError(f"values {values.shape} and contexts {contexts.shape} must match")

    u = _zigzag(values)
    buckets = _bit_length(u)
    if buckets.size and int(buckets.max()) >= ALPHABET:
        raise OverflowError("residual magnitude exceeds the 64-bucket alphabet")

    table = np.zeros((n_contexts, ALPHABET), dtype=np.uint16)
    for c in range(n_contexts):
        sel = buckets[contexts == c]
        if sel.size:
            table[c] = _scale_counts(np.bincount(sel, minlength=ALPHABET))

    encoder = constriction.stream.queue.RangeEncoder()

    for c in range(n_contexts):
        sel = buckets[contexts == c]
        if sel.size:
            encoder.encode(sel.astype(np.int32), _model(table[c]))

    # Raw low bits, grouped by bucket width so each group shares one model.
    extras = (u - (np.uint64(1) << np.maximum(buckets - 1, 0).astype(np.uint64))).astype(np.uint64)
    for k in range(2, ALPHABET):
        mask = buckets == k
        if not np.any(mask):
            continue
        payload = extras[mask]
        offset = 0
        for width in _chunk_widths(k - 1):
            chunk = ((payload >> np.uint64(offset)) & np.uint64((1 << width) - 1)).astype(np.int32)
            encoder.encode(chunk, constriction.stream.model.Uniform(1 << width))
            offset += width

    words = encoder.get_compressed()
    table_blob = zlib.compress(table.tobytes(), 9)
    header = struct.pack(
        "<6sBBIII",
        _MAGIC,
        n_contexts,
        ALPHABET,
        values.size,
        len(table_blob),
        words.size,
    )
    return header + table_blob + words.astype(np.uint32).tobytes()


def decode_values(payload: bytes, contexts: np.ndarray, n_contexts: int) -> np.ndarray:
    """Exact inverse of :func:`encode_values`."""
    contexts = np.asarray(contexts, dtype=np.int64).ravel()

    head_size = struct.calcsize("<6sBBIII")
    magic, stored_ctx, alphabet, n_values, table_len, n_words = struct.unpack(
        "<6sBBIII", payload[:head_size]
    )
    if magic != _MAGIC:
        raise ValueError("not a codec-360 entropy payload")
    if stored_ctx != n_contexts or alphabet != ALPHABET:
        raise ValueError("entropy model geometry mismatch between encoder and decoder")
    if n_values != contexts.size:
        raise ValueError(f"payload holds {n_values} values but geometry implies {contexts.size}")

    off = head_size
    table = np.frombuffer(
        zlib.decompress(payload[off : off + table_len]), dtype=np.uint16
    ).reshape(n_contexts, ALPHABET)
    off += table_len
    words = np.frombuffer(payload[off : off + 4 * n_words], dtype=np.uint32)

    decoder = constriction.stream.queue.RangeDecoder(np.ascontiguousarray(words))

    buckets = np.zeros(contexts.size, dtype=np.int32)
    for c in range(n_contexts):
        idx = np.flatnonzero(contexts == c)
        if idx.size:
            buckets[idx] = decoder.decode(_model(table[c]), idx.size)

    u = np.zeros(contexts.size, dtype=np.uint64)
    u[buckets == 1] = np.uint64(1)
    for k in range(2, ALPHABET):
        idx = np.flatnonzero(buckets == k)
        if idx.size == 0:
            continue
        payload_bits = np.zeros(idx.size, dtype=np.uint64)
        offset = 0
        for width in _chunk_widths(k - 1):
            chunk = decoder.decode(constriction.stream.model.Uniform(1 << width), idx.size)
            payload_bits |= chunk.astype(np.uint64) << np.uint64(offset)
            offset += width
        u[idx] = (np.uint64(1) << np.uint64(k - 1)) + payload_bits

    return _unzigzag(u)


_MAGIC_DIRECT = b"C360E2"


def encode_direct(
    values: np.ndarray,
    contexts: np.ndarray,
    n_contexts: int,
    *,
    alphabet: int,
    offset: int,
) -> bytes:
    """Range-code small-alphabet integers with one flat table per context.

    The bucket binarisation used by :func:`encode_values` is the right model for
    heavy-tailed transform coefficients but the wrong one for values drawn from a
    small set: a value of 255 lands in bucket 9 and drags 8 incompressible raw
    bits with it, even when 255 is one of only two values that ever occur. A
    two-level checkerboard is exactly that pathological case.

    This coder instead models the value alphabet directly, so a frame with k
    distinct values costs about log2(k) bits per sample regardless of how large
    those values are. Only practical for alphabets of a few hundred symbols --
    the probability table is transmitted, so it must stay small relative to the
    payload.
    """
    values = np.asarray(values, dtype=np.int64).ravel()
    contexts = np.asarray(contexts, dtype=np.int64).ravel()
    symbols = values + offset
    if symbols.size and (symbols.min() < 0 or symbols.max() >= alphabet):
        raise ValueError("values fall outside the declared direct-coding alphabet")

    table = np.zeros((n_contexts, alphabet), dtype=np.uint16)
    for c in range(n_contexts):
        sel = symbols[contexts == c]
        if sel.size:
            table[c] = _scale_counts(np.bincount(sel, minlength=alphabet))

    encoder = constriction.stream.queue.RangeEncoder()
    for c in range(n_contexts):
        sel = symbols[contexts == c]
        if sel.size:
            encoder.encode(sel.astype(np.int32), _model(table[c]))

    words = encoder.get_compressed()
    table_blob = zlib.compress(table.tobytes(), 9)
    header = struct.pack(
        "<6sBIiIII",
        _MAGIC_DIRECT,
        n_contexts,
        alphabet,
        offset,
        values.size,
        len(table_blob),
        words.size,
    )
    return header + table_blob + words.astype(np.uint32).tobytes()


def decode_direct(payload: bytes, contexts: np.ndarray, n_contexts: int) -> np.ndarray:
    """Exact inverse of :func:`encode_direct`."""
    contexts = np.asarray(contexts, dtype=np.int64).ravel()
    fmt = "<6sBIiIII"
    head_size = struct.calcsize(fmt)
    magic, stored_ctx, alphabet, offset, n_values, table_len, n_words = struct.unpack(
        fmt, payload[:head_size]
    )
    if magic != _MAGIC_DIRECT:
        raise ValueError("not a codec-360 direct entropy payload")
    if stored_ctx != n_contexts or n_values != contexts.size:
        raise ValueError("direct entropy geometry mismatch between encoder and decoder")

    off = head_size
    table = np.frombuffer(
        zlib.decompress(payload[off : off + table_len]), dtype=np.uint16
    ).reshape(n_contexts, alphabet)
    off += table_len
    words = np.frombuffer(payload[off : off + 4 * n_words], dtype=np.uint32)

    decoder = constriction.stream.queue.RangeDecoder(np.ascontiguousarray(words))
    symbols = np.zeros(contexts.size, dtype=np.int64)
    for c in range(n_contexts):
        idx = np.flatnonzero(contexts == c)
        if idx.size:
            symbols[idx] = decoder.decode(_model(table[c]), idx.size)
    return symbols - offset


def estimate_entropy_bits(values: np.ndarray, contexts: np.ndarray, n_contexts: int) -> float:
    """Zeroth-order conditional entropy of the bucket symbols, in bits.

    Diagnostic only: a lower bound on what the bucket stage can achieve, useful
    for checking that the range coder is performing close to its model rather
    than leaking rate somewhere.
    """
    buckets = _bit_length(_zigzag(np.asarray(values).ravel()))
    contexts = np.asarray(contexts).ravel()
    total = 0.0
    for c in range(n_contexts):
        sel = buckets[contexts == c]
        if sel.size == 0:
            continue
        hist = np.bincount(sel, minlength=ALPHABET).astype(np.float64)
        p = hist[hist > 0] / sel.size
        total += sel.size * float(-(p * np.log2(p)).sum())
    # Raw low bits are incompressible under this model: k-1 bits per bucket k.
    total += float(np.maximum(buckets - 1, 0).sum())
    return total
