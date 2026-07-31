"""FFV1 / lossless-AV1 / lossless-HEVC baselines through an ``ffmpeg`` binary.

ffmpeg is optional. If the binary is missing (or lacks an encoder, or fails), each
affected baseline comes back as an :class:`FFmpegResult` with ``available=False``
and a human-readable reason, and the caller reports the gap instead of crashing.
Stubbing this out rather than failing is a requirement, not a convenience: the
prototype has to be runnable on a machine with no media tooling at all.

Frames are handed to ffmpeg as a raw ``gray`` (or ``gray16le``) rawvideo stream on
stdin, so there is no intermediate file format to account for and the comparison
is against the same bytes the codec-360 paths see.

The encoders are asked for *mathematically lossless* output, and the returned
result records whether that was verified by decoding back. A "lossless" baseline
that silently was not lossless would make every ratio in the comparison
meaningless, so ``lossless_verified`` is checked rather than trusted.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

__all__ = ["FFmpegResult", "ffmpeg_available", "ffmpeg_version", "ffmpeg_baselines"]

_TIMEOUT_SECONDS = 300


@dataclass
class FFmpegResult:
    """One external-codec data point, or an explanation of its absence."""

    name: str
    available: bool
    raw_bytes: int = 0
    compressed_bytes: int = 0
    lossless_verified: bool | None = None
    reason: str = ""

    @property
    def compression_ratio(self) -> float | None:
        if not self.available or self.compressed_bytes == 0:
            return None
        return self.raw_bytes / self.compressed_bytes

    def __str__(self) -> str:
        if not self.available:
            return f"{self.name}: unavailable ({self.reason})"
        verdict = {True: "verified lossless", False: "NOT LOSSLESS", None: "unverified"}[
            self.lossless_verified
        ]
        return f"{self.name}: {self.compression_ratio:.2f}x ({verdict})"


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


def ffmpeg_version() -> str | None:
    if not ffmpeg_available():
        return None
    try:
        out = subprocess.run(
            ["ffmpeg", "-version"], capture_output=True, text=True, timeout=30, check=True
        )
        return out.stdout.splitlines()[0].strip()
    except (subprocess.SubprocessError, OSError, IndexError):
        return None


_ENCODERS: dict[str, list[str]] = {
    # FFV1 is the reference intra/inter lossless video codec and the closest
    # published analogue to the master path here.
    "FFV1": ["-c:v", "ffv1", "-level", "3", "-coder", "1", "-context", "1", "-g", "1"],
    # AV1 and HEVC in mathematically lossless mode. Slower, usually tighter.
    "AV1 (libaom, lossless)": ["-c:v", "libaom-av1", "-lossless", "1", "-cpu-used", "6"],
    "HEVC (x265, lossless)": ["-c:v", "libx265", "-x265-params", "lossless=1", "-preset", "fast"],
}


def _pix_fmt(dtype: np.dtype) -> str:
    if dtype == np.uint8:
        return "gray"
    if dtype == np.uint16:
        return "gray16le"
    raise TypeError(f"no rawvideo pixel format for {dtype}")


def _run_one(
    name: str, encoder_args: list[str], frames: np.ndarray, fps: int, verify: bool
) -> FFmpegResult:
    n, h, w = frames.shape
    raw = frames.tobytes()
    pix_fmt = _pix_fmt(frames.dtype)

    input_args = [
        "-f", "rawvideo",
        "-pix_fmt", pix_fmt,
        "-s", f"{w}x{h}",
        "-r", str(fps),
        "-i", "pipe:0",
    ]

    with tempfile.TemporaryDirectory() as tmp:
        # Matroska takes all three encoders and stores raw gray without conversion.
        out_path = Path(tmp) / "out.mkv"
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *input_args, *encoder_args, str(out_path)]
        try:
            proc = subprocess.run(
                cmd, input=raw, capture_output=True, timeout=_TIMEOUT_SECONDS
            )
        except subprocess.TimeoutExpired:
            return FFmpegResult(name, False, reason=f"encode timed out after {_TIMEOUT_SECONDS}s")
        except OSError as exc:
            return FFmpegResult(name, False, reason=f"could not run ffmpeg: {exc}")

        if proc.returncode != 0 or not out_path.exists():
            err = proc.stderr.decode("utf-8", "replace").strip().splitlines()
            return FFmpegResult(
                name, False, reason=err[-1] if err else f"ffmpeg exited {proc.returncode}"
            )

        compressed = out_path.stat().st_size
        verified: bool | None = None
        if verify:
            decode_cmd = [
                "ffmpeg", "-hide_banner", "-loglevel", "error",
                "-i", str(out_path),
                "-f", "rawvideo", "-pix_fmt", pix_fmt, "pipe:1",
            ]
            try:
                dec = subprocess.run(decode_cmd, capture_output=True, timeout=_TIMEOUT_SECONDS)
                verified = dec.returncode == 0 and dec.stdout == raw
            except (subprocess.SubprocessError, OSError):
                verified = None

    return FFmpegResult(
        name=name,
        available=True,
        raw_bytes=len(raw),
        compressed_bytes=compressed,
        lossless_verified=verified,
    )


def ffmpeg_baselines(
    frames: np.ndarray,
    *,
    fps: int = 60,
    encoders: tuple[str, ...] | None = None,
    verify: bool = True,
) -> list[FFmpegResult]:
    """Compress ``frames`` (n, h, w) with each available lossless encoder.

    Always returns one result per requested encoder; unavailable ones carry
    ``available=False`` and a reason.
    """
    arr = np.asarray(frames)
    if arr.ndim == 2:
        arr = arr[None, ...]
    wanted = encoders or tuple(_ENCODERS)

    if not ffmpeg_available():
        return [
            FFmpegResult(
                name, False, reason="ffmpeg binary not found on PATH; baseline stubbed out"
            )
            for name in wanted
        ]

    return [_run_one(name, _ENCODERS[name], arr, fps, verify) for name in wanted]
