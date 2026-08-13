"""Real fisheye footage: on-demand loading of the FishEye8K frames.

Source
------
FishEye8K -- 8,000 frames from 18 fisheye traffic cameras in Hsinchu, Taiwan,
sampled from 22 videos. Gochoo et al., CVPR 2023 Workshops (arXiv:2305.17449).
Fetched from the ``Voxel51/fisheye8k`` mirror on the Hugging Face Hub.

**Licence: CC BY-NC-SA 4.0.** Attribution, non-commercial, share-alike. Three
consequences this module enforces or documents rather than leaves to chance:

1. **No frame is ever committed to this repository.** Frames are downloaded on
   demand into the Hugging Face cache, which is outside the working tree, and
   nothing here writes an image into the repo. A share-alike corpus vendored into
   a permissively-licensed prototype would be a licensing problem, not a
   convenience.
2. The full dataset is 14.4 GB. Nothing here downloads it. The demo pulls a
   double-digit number of individual files, which is a few tens of MB.
3. Anything derived from these frames inherits the licence. The figures the demo
   writes are gitignored for that reason.

Everything else in ``codec360`` is synthetic and needs no network. This module is
the one exception, so ``huggingface_hub`` is an optional dependency and its
absence produces an explanatory error rather than an ImportError at import time.

Why this is worth having
------------------------
``README.md`` says outright that absolute ratios on the synthetic harness are not
a performance forecast, because synthetic frames have exact long-range structure
that LZ77 exploits and real footage does not. That is a claim about real footage
made without any. This module supplies some.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

__all__ = [
    "REPO_ID",
    "LICENCE",
    "CITATION",
    "FrameRef",
    "available",
    "list_frames",
    "load_frame",
    "load_sequence",
]

REPO_ID = "Voxel51/fisheye8k"
LICENCE = "CC BY-NC-SA 4.0 (attribution, non-commercial, share-alike)"
CITATION = (
    "Gochoo et al., 'FishEye8K: A Benchmark and Dataset for Fisheye Camera "
    "Object Detection', CVPR 2023 Workshops. arXiv:2305.17449"
)

#: ``data/cameraX_T_N.png`` -- X camera id, T time of day (A/E/M/N), N frame index.
_NAME = re.compile(r"^data/camera(\d+)_([AEMN])_(\d+)\.png$")

_HELP = (
    "loading real fisheye frames needs `huggingface_hub`; install it with\n"
    "    .venv/bin/pip install huggingface_hub pillow\n"
    "Everything else in codec360 is synthetic and needs neither."
)


@dataclass(frozen=True)
class FrameRef:
    """One frame in the dataset, identified without downloading it."""

    path: str
    camera: int
    time_of_day: str
    index: int

    @property
    def name(self) -> str:
        return self.path.rsplit("/", 1)[-1]


def available() -> bool:
    """True when the optional dependencies for real footage are installed."""
    try:
        import huggingface_hub  # noqa: F401
        import PIL  # noqa: F401
    except ImportError:
        return False
    return True


def _require() -> None:
    if not available():
        raise ImportError(_HELP)


def list_frames(camera: int | None = None, time_of_day: str | None = None) -> list[FrameRef]:
    """List frames in the dataset, newest-style sorted by (camera, time, index).

    Only the file *listing* is fetched, not the images -- so this is cheap and is
    how the demo picks a contiguous run without pulling 14.4 GB to find one.
    """
    _require()
    from huggingface_hub import list_repo_files

    refs = []
    for path in list_repo_files(REPO_ID, repo_type="dataset"):
        m = _NAME.match(path)
        if not m:
            continue
        ref = FrameRef(path, int(m.group(1)), m.group(2), int(m.group(3)))
        if camera is not None and ref.camera != camera:
            continue
        if time_of_day is not None and ref.time_of_day != time_of_day:
            continue
        refs.append(ref)
    return sorted(refs, key=lambda r: (r.camera, r.time_of_day, r.index))


def load_frame(ref: FrameRef | str, *, luma: bool = True) -> np.ndarray:
    """Download (or reuse a cached) frame and return it as a uint8 array.

    ``luma=True`` converts to a single channel. The codec paths are
    single-channel by design -- multi-channel content is out of scope, and the
    ffmpeg baselines already run on ``gray`` -- so luma is what makes real
    footage comparable to everything else in the harness. Conversion is PIL's
    ITU-R 601-2 luma, applied once here so every caller sees the same pixels.
    """
    _require()
    from huggingface_hub import hf_hub_download
    from PIL import Image

    path = ref.path if isinstance(ref, FrameRef) else ref
    local = hf_hub_download(REPO_ID, path, repo_type="dataset")
    img = Image.open(local)
    return np.asarray(img.convert("L") if luma else img.convert("RGB"), dtype=np.uint8)


def load_sequence(refs: list[FrameRef], *, luma: bool = True) -> np.ndarray:
    """Stack frames into an ``(n, h, w)`` array, as the codec paths expect.

    Raises when the frames are not all the same size. Cameras in this dataset do
    differ (1240x1088 and 1245x1088 both occur), so mixing cameras in one
    sequence is a mistake worth catching loudly rather than broadcasting around.
    """
    if not refs:
        raise ValueError("need at least one frame")
    frames = [load_frame(r, luma=luma) for r in refs]
    shapes = {f.shape for f in frames}
    if len(shapes) != 1:
        raise ValueError(
            f"frames have differing shapes {sorted(shapes)}; sequences must come "
            "from a single camera"
        )
    return np.stack(frames)
