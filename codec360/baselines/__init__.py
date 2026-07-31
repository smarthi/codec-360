"""External and internal reference points for the compression numbers.

* :mod:`codec360.baselines.ffmpeg_baseline` -- FFV1 and lossless AV1/HEVC via an
  ``ffmpeg`` binary, if one is installed. Reports a clearly-marked "unavailable"
  result rather than failing when it is not.
* :mod:`codec360.baselines.generic` -- always-available stdlib compressors
  (zlib/lzma/bz2) on the raw frames. Not a video codec and not a fair comparison
  in either direction, but it does answer "is the codec doing anything a
  general-purpose compressor could not?", which is the question ffmpeg would
  otherwise have been the only way to answer.
"""

from .ffmpeg_baseline import (
    FFmpegResult,
    ffmpeg_available,
    ffmpeg_baselines,
    ffmpeg_version,
)
from .generic import generic_baselines

__all__ = [
    "FFmpegResult",
    "ffmpeg_available",
    "ffmpeg_version",
    "ffmpeg_baselines",
    "generic_baselines",
]
