"""Patch encoders: the pluggable per-patch feature extractor.

Deliberately not tied to any projection or geometry -- an encoder only ever
sees a 2D frame (already rendered by :mod:`codec360.projections`) and a patch
size, and returns one feature vector per patch. Anything a callable of that
shape satisfies works; `Encoder` below is a hint, not an enforced interface.

Two implementations:

* :class:`ProxyDescriptorEncoder` -- a hand-crafted, deterministic descriptor
  (mean, std, two gradient stats per patch). Not a trained network. Its whole
  purpose is to isolate the effect of the geometry stages (projection,
  solid-angle weighting, region partitioning, pooling) from any effect of a
  specific learned model, which is why it is what the Section 7 simulation
  uses (:mod:`scripts.run_embeddings_report`).
* :class:`TorchViTEncoder` -- a thin wrapper around a real pretrained vision
  transformer (`timm`), for actual semantic embeddings. `torch`/`timm` are
  imported lazily in `__init__` so the rest of this package stays
  zero-dependency.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

__all__ = ["Encoder", "ProxyDescriptorEncoder", "TorchViTEncoder"]


class Encoder(Protocol):
    """`frame -> (features, n_patch_rows, n_patch_cols)`."""

    feat_dim: int

    def __call__(self, frame: np.ndarray, patch: int) -> tuple[np.ndarray, int, int]: ...


class ProxyDescriptorEncoder:
    """Hand-crafted, deterministic per-patch descriptor: not a trained
    encoder, so pipeline results can't be attributed to a specific model's
    idiosyncrasies.
    """

    feat_dim = 4

    def __call__(self, frame: np.ndarray, patch: int = 8) -> tuple[np.ndarray, int, int]:
        h, w = frame.shape
        bh, bw = h // patch, w // patch
        frame = frame[: bh * patch, : bw * patch].astype(np.float64)
        feats = np.zeros((bh * bw, self.feat_dim), dtype=np.float64)
        idx = 0
        for i in range(bh):
            for j in range(bw):
                block = frame[i * patch : (i + 1) * patch, j * patch : (j + 1) * patch]
                gx = np.diff(block, axis=1, prepend=block[:, :1]).mean()
                gy = np.diff(block, axis=0, prepend=block[:1, :]).mean()
                feats[idx] = [block.mean(), block.std(), gx, gy]
                idx += 1
        return feats, bh, bw


class TorchViTEncoder:
    """Wraps a pretrained ViT (via `timm`) to produce per-patch token
    features. Instantiate only where `torch`/`timm` are actually installed.
    """

    def __init__(self, model_name: str = "vit_small_patch16_224", pretrained: bool = True) -> None:
        import timm
        import torch

        self.torch = torch
        self.model = timm.create_model(model_name, pretrained=pretrained, num_classes=0)
        self.model.eval()
        self.feat_dim = self.model.num_features
        self.patch = 16  # matches patch16 model naming; adjust per model_name

    def __call__(self, frame: np.ndarray, patch: int | None = None) -> tuple[np.ndarray, int, int]:
        patch = patch or self.patch
        if frame.ndim == 2:
            frame = np.stack([frame] * 3, axis=-1)
        x = self.torch.from_numpy(frame / 255.0).permute(2, 0, 1).unsqueeze(0).float()
        with self.torch.no_grad():
            tokens = self.model.forward_features(x)  # (1, n_tokens[+cls], dim)
        tokens = tokens.squeeze(0).cpu().numpy()
        if tokens.shape[0] % 2 == 1:
            tokens = tokens[1:]  # drop CLS token if present
        h, w = frame.shape[0], frame.shape[1]
        bh, bw = h // patch, w // patch
        return tokens[: bh * bw], bh, bw
