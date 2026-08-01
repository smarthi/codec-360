"""Lossless master path: bit-exact archival/legal masters.

Hard invariant for everything in this subpackage: **no operation may discard
information**. There is no quantizer, no floating-point arithmetic anywhere in
the coding path, and no rate parameter. If a change to this subpackage makes
``decode(encode(x)) == x`` fail for any input, the change is wrong, not the test.

Pipeline: temporal integer differencing -> reversible integer lifting Walsh-
Hadamard on blocks -> context-modelled range coding.
"""

from .block_geometry import Band, BlockPlan, Projection, plan_blocks
from .codec import (
    BlockMode,
    CodingMode,
    LosslessResult,
    decode_frames,
    encode_frames,
    roundtrip,
)
from .reversible_transform import (
    coefficient_levels_2d,
    inverse_transform_blocks,
    inverse_transform_blocks_2d,
    inverse_transform_plan,
    inverse_wht_int,
    transform_blocks,
    transform_blocks_2d,
    transform_plan,
    wht_int,
)
from .temporal import (
    TemporalMode,
    inverse_temporal,
    forward_temporal,
)

__all__ = [
    "BlockMode",
    "CodingMode",
    "LosslessResult",
    "encode_frames",
    "decode_frames",
    "roundtrip",
    "wht_int",
    "inverse_wht_int",
    "transform_blocks",
    "inverse_transform_blocks",
    "transform_blocks_2d",
    "inverse_transform_blocks_2d",
    "transform_plan",
    "inverse_transform_plan",
    "coefficient_levels_2d",
    "Band",
    "BlockPlan",
    "Projection",
    "plan_blocks",
    "TemporalMode",
    "forward_temporal",
    "inverse_temporal",
]
