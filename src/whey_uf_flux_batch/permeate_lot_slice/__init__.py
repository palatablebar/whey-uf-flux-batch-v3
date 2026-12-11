"""Telemetry intake, causal CIP-cycle slicing, mask filtering, and canonical sharding."""

from .contracts import (
    FEATURE_KEYS,
    CanonicalShardPartition,
    LotSliceAudit,
    LotSliceResult,
    PermeateFrame,
)
from .service import (
    PermeateLotSlicer,
    assign_shard_index,
    canonical_sort_key,
    frame_from_mapping,
)

__all__ = [
    "FEATURE_KEYS",
    "CanonicalShardPartition",
    "LotSliceAudit",
    "LotSliceResult",
    "PermeateFrame",
    "PermeateLotSlicer",
    "assign_shard_index",
    "canonical_sort_key",
    "frame_from_mapping",
]
