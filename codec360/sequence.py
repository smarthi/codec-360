"""Synthetic 360 sequences: a static background plus one moving object.

Real Sphere Studios content is 60fps, so consecutive frames are highly
correlated. This generator reproduces that structure in the cheapest way that
still stresses a temporal stage: the background never changes, and a single cap
sweeps across the sphere. Frame differences are therefore exactly zero over most
of the frame and large only on the object's leading and trailing edges, which is
the signature a differencing stage should exploit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import projections
from .spherical import SIGNALS, SphericalSignal, moving_object_signal

__all__ = ["SequenceSpec", "generate_equirect_sequence", "generate_cubemap_sequence"]


@dataclass(frozen=True)
class SequenceSpec:
    """Parameters of a synthetic sequence.

    ``fps`` is carried purely as metadata: nothing in the prototype is
    frame-rate dependent, but the target is 60fps and the temporal-redundancy
    argument only holds at that rate, so it is worth recording.
    """

    background: str = "perlin"
    n_frames: int = 48
    fps: int = 60
    equirect_size: tuple[int, int] = (256, 128)
    cubemap_face: int = 64
    bit_depth: int = 8
    seed: int = 7

    def background_signal(self) -> SphericalSignal:
        if self.background not in SIGNALS:
            raise KeyError(f"unknown background {self.background!r}; have {sorted(SIGNALS)}")
        return SIGNALS[self.background](seed=self.seed)


def _frame_signals(spec: SequenceSpec):
    background = spec.background_signal()
    for i in range(spec.n_frames):
        t = i / max(spec.n_frames - 1, 1)
        yield moving_object_signal(background, t)


def generate_equirect_sequence(spec: SequenceSpec | None = None) -> np.ndarray:
    """Render the sequence as equirect frames, shape (n_frames, height, width)."""
    spec = spec or SequenceSpec()
    w, h = spec.equirect_size
    return np.stack(
        [
            projections.render_equirect(sig, w, h, bit_depth=spec.bit_depth)
            for sig in _frame_signals(spec)
        ]
    )


def generate_cubemap_sequence(spec: SequenceSpec | None = None) -> np.ndarray:
    """Render the sequence as packed cubemap grids, shape (n_frames, 2N, 3N)."""
    spec = spec or SequenceSpec()
    return np.stack(
        [
            projections.faces_to_grid(
                projections.render_cubemap(sig, spec.cubemap_face, bit_depth=spec.bit_depth)
            )
            for sig in _frame_signals(spec)
        ]
    )
