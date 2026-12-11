"""Data contracts for spiral-wound UF permeate telemetry intake and sharding."""

from __future__ import annotations

from dataclasses import dataclass

FEATURE_KEYS: tuple[str, ...] = (
    "tmp_bar",
    "crossflow_ms",
    "protein_solids_pct",
    "feed_temp_c",
)


@dataclass(frozen=True, slots=True)
class PermeateFrame:
    """Single telemetry reading from an ultrafiltration membrane pressure housing."""

    skid_bank: str
    housing_id: str
    tick_id: int
    cip_cycle_ts: int
    tmp_bar: float
    crossflow_ms: float
    protein_solids_pct: float
    feed_temp_c: float
    flux_decay_lmh: float
    is_flush_pad: bool = False
    housing_weight: float = 1.0

    def feature_vector(self) -> tuple[float, float, float, float]:
        """Return ordered process feature tuple matching FEATURE_KEYS."""
        return (
            self.tmp_bar,
            self.crossflow_ms,
            self.protein_solids_pct,
            self.feed_temp_c,
        )

    def canonical_key(self) -> tuple[str, str, int]:
        """Return deterministic ordering key independent of transport arrival."""
        return (self.skid_bank, self.housing_id, self.tick_id)

    def to_dict(self) -> dict[str, object]:
        """Serialize frame to a JSON-compatible dictionary."""
        return {
            "skid_bank": self.skid_bank,
            "housing_id": self.housing_id,
            "tick_id": self.tick_id,
            "cip_cycle_ts": self.cip_cycle_ts,
            "tmp_bar": self.tmp_bar,
            "crossflow_ms": self.crossflow_ms,
            "protein_solids_pct": self.protein_solids_pct,
            "feed_temp_c": self.feed_temp_c,
            "flux_decay_lmh": self.flux_decay_lmh,
            "is_flush_pad": self.is_flush_pad,
            "housing_weight": self.housing_weight,
        }


@dataclass(frozen=True, slots=True)
class LotSliceAudit:
    """Counts of accepted and excluded telemetry rows during lot slicing."""

    total_received: int
    accepted: int
    dropped_future_cip: int
    dropped_flush_pad: int
    dropped_nonfinite: int
    dropped_invalid_meta: int
    dropped_duplicate: int
    cutoff_ts: int


@dataclass(frozen=True, slots=True)
class CanonicalShardPartition:
    """Deterministic shard bucket produced by canonical housing/tick routing."""

    shard_index: int
    num_shards: int
    frames: tuple[PermeateFrame, ...]


@dataclass(frozen=True, slots=True)
class LotSliceResult:
    """Output of causal filtering, deduplication, and canonical sharding."""

    frames: tuple[PermeateFrame, ...]
    shards: tuple[CanonicalShardPartition, ...]
    audit: LotSliceAudit
    payload_digest: str
