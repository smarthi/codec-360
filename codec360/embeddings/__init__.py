"""Geometry-aware spherical multi-vector embeddings, for retrieval.

A third, independent capability alongside `codec360.lossless` and
`codec360.proxy` -- retrieval rather than compression -- sharing only the
upstream geometry and content modules (`codec360.projections`,
`codec360.spherical`) that every path in this repo shares. It does not import
`codec360.lossless` or `codec360.proxy`, and a test asserts that (mirroring
the existing lossless/proxy boundary test), because there is no retrieval
reason for either compression path to be a dependency here.

Pipeline: a content field (a `SphericalSignal`, i.e. a function of unit
direction) is rendered through an equirect or cubemap projection, encoded
patch-by-patch, weighted by exact per-pixel solid angle, pooled into a fixed
number of equal-solid-angle regions, and reduced to a fixed-size multi-vector
representation that is comparable index-to-index across source resolution
*and* source projection.

    codec360.spherical.SphericalSignal
      |
      |-- codec360.projections (render + exact solid angle)   [shared upstream]
      |
      |-- encoder.Encoder            patch -> feature vector
      |-- regions.EqualSolidAngleRegions   (theta, phi) -> region index
      |-- pooling.build_representation_*   weighted pool per region
      v
    pooling.MultiVectorRepresentation
      |
      |-- similarity.same_index_similarity / max_sim_aggregation
      |-- index.ContentIndex
"""

from .encoder import Encoder, ProxyDescriptorEncoder, TorchViTEncoder
from .index import ContentIndex
from .pooling import (
    MultiVectorRepresentation,
    build_representation_cubemap,
    build_representation_equirect,
)
from .regions import EqualPixelCountRegions, EqualSolidAngleRegions
from .similarity import cosine, max_sim_aggregation, same_index_similarity

__all__ = [
    "Encoder",
    "ProxyDescriptorEncoder",
    "TorchViTEncoder",
    "EqualSolidAngleRegions",
    "EqualPixelCountRegions",
    "MultiVectorRepresentation",
    "build_representation_equirect",
    "build_representation_cubemap",
    "cosine",
    "same_index_similarity",
    "max_sim_aggregation",
    "ContentIndex",
]
