"""Causal CIP-cycle slicing, flush-pad isolation, and canonical sharding service."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Iterable, Mapping

from .contracts import (
    CanonicalShardPartition,
    LotSliceAudit,
    LotSliceResult,
    PermeateFrame,
)


def canonical_sort_key(frame: PermeateFrame) -> tuple[str, str, int]:
    """Return canonical sort key `(skid_bank, housing_id, tick_id)`."""
    return (frame.skid_bank, frame.housing_id, frame.tick_id)


def assign_shard_index(
    skid_bank: str,
    housing_id: str,
    tick_id: int,
    num_shards: int,
) -> int:
    """Deterministically assign a telemetry key to `[0, num_shards)` via SHA-256."""
    if num_shards <= 0:
        raise ValueError("num_shards must be positive")
    token = f"{skid_bank}|{housing_id}|{tick_id}".encode("utf-8")
    digest = hashlib.sha256(token).digest()
    raw_int = int.from_bytes(digest[:8], "big")
    return raw_int % num_shards


def frame_from_mapping(raw: Mapping[str, object]) -> PermeateFrame:
    """Parse a mapping (e.g., JSON object) into a typed PermeateFrame."""
    return PermeateFrame(
        skid_bank=str(raw["skid_bank"]),
        housing_id=str(raw["housing_id"]),
        tick_id=int(raw["tick_id"]),  # type: ignore[arg-type]
        cip_cycle_ts=int(raw["cip_cycle_ts"]),  # type: ignore[arg-type]
        tmp_bar=float(raw["tmp_bar"]),  # type: ignore[arg-type]
        crossflow_ms=float(raw["crossflow_ms"]),  # type: ignore[arg-type]
        protein_solids_pct=float(raw["protein_solids_pct"]),  # type: ignore[arg-type]
        feed_temp_c=float(raw["feed_temp_c"]),  # type: ignore[arg-type]
        flux_decay_lmh=float(raw["flux_decay_lmh"]),  # type: ignore[arg-type]
        is_flush_pad=bool(raw.get("is_flush_pad", False)),
        housing_weight=float(raw.get("housing_weight", 1.0)),  # type: ignore[arg-type]
    )


def _is_valid_metadata(frame: PermeateFrame) -> bool:
    if not frame.skid_bank or not frame.skid_bank.strip():
        return False
    if not frame.housing_id or not frame.housing_id.strip():
        return False
    if frame.tick_id < 0 or frame.cip_cycle_ts < 0:
        return False
    return True


def _has_finite_readings(frame: PermeateFrame) -> bool:
    values = (
        frame.tmp_bar,
        frame.crossflow_ms,
        frame.protein_solids_pct,
        frame.feed_temp_c,
        frame.flux_decay_lmh,
        frame.housing_weight,
    )
    if not all(math.isfinite(val) for val in values):
        return False
    return frame.housing_weight > 0.0


def _compute_canonical_digest(frames: tuple[PermeateFrame, ...], cutoff_ts: int) -> str:
    """Compute order-invariant SHA-256 digest over canonical sorted frames."""
    canonical_rows = [
        [
            f.skid_bank,
            f.housing_id,
            f.tick_id,
            f.cip_cycle_ts,
            f"{f.tmp_bar:.12g}",
            f"{f.crossflow_ms:.12g}",
            f"{f.protein_solids_pct:.12g}",
            f"{f.feed_temp_c:.12g}",
            f"{f.flux_decay_lmh:.12g}",
            f"{f.housing_weight:.12g}",
        ]
        for f in frames
    ]
    payload = json.dumps(
        {"cutoff_ts": cutoff_ts, "rows": canonical_rows},
        separators=(",", ":"),
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class PermeateLotSlicer:
    """Enforces causal CIP-cycle cutoffs, mask exclusion, and canonical sharding."""

    def __init__(self, num_shards: int = 4) -> None:
        if num_shards <= 0:
            raise ValueError("num_shards must be positive")
        self._num_shards = num_shards

    @property
    def num_shards(self) -> int:
        return self._num_shards

    def slice_lot(
        self,
        raw_frames: Iterable[PermeateFrame],
        cutoff_ts: int,
        deduplicate: bool = True,
    ) -> LotSliceResult:
        """Filter, deduplicate, canonically sort, and shard raw membrane frames."""
        if cutoff_ts < 0:
            raise ValueError("cutoff_ts must be non-negative")

        total = 0
        dropped_future = 0
        dropped_pad = 0
        dropped_nonfinite = 0
        dropped_meta = 0
        dropped_dup = 0
        accepted_map: dict[tuple[str, str, int], PermeateFrame] = {}
        accepted_list: list[PermeateFrame] = []

        for frame in raw_frames:
            total += 1
            if frame.is_flush_pad:
                dropped_pad += 1
                continue
            if not _is_valid_metadata(frame):
                dropped_meta += 1
                continue
            if frame.cip_cycle_ts > cutoff_ts:
                dropped_future += 1
                continue
            if not _has_finite_readings(frame):
                dropped_nonfinite += 1
                continue

            key = canonical_sort_key(frame)
            if deduplicate:
                if key in accepted_map:
                    dropped_dup += 1
                    continue
                accepted_map[key] = frame
            else:
                accepted_list.append(frame)

        ordered = tuple(
            sorted(
                accepted_map.values() if deduplicate else accepted_list,
                key=canonical_sort_key,
            )
        )
        shards = self.partition_shards(ordered)
        digest = _compute_canonical_digest(ordered, cutoff_ts)
        audit = LotSliceAudit(
            total_received=total,
            accepted=len(ordered),
            dropped_future_cip=dropped_future,
            dropped_flush_pad=dropped_pad,
            dropped_nonfinite=dropped_nonfinite,
            dropped_invalid_meta=dropped_meta,
            dropped_duplicate=dropped_dup,
            cutoff_ts=cutoff_ts,
        )
        return LotSliceResult(
            frames=ordered,
            shards=shards,
            audit=audit,
            payload_digest=digest,
        )

    def partition_shards(
        self,
        frames: Iterable[PermeateFrame],
    ) -> tuple[CanonicalShardPartition, ...]:
        """Partition frames into deterministic, internally sorted shard buckets."""
        buckets: list[list[PermeateFrame]] = [[] for _ in range(self._num_shards)]
        for frame in frames:
            idx = assign_shard_index(
                frame.skid_bank,
                frame.housing_id,
                frame.tick_id,
                self._num_shards,
            )
            buckets[idx].append(frame)
        return tuple(
            CanonicalShardPartition(
                shard_index=idx,
                num_shards=self._num_shards,
                frames=tuple(sorted(bucket, key=canonical_sort_key)),
            )
            for idx, bucket in enumerate(buckets)
        )

    def slice_micro_batches(
        self,
        frames: tuple[PermeateFrame, ...],
        batch_size: int,
    ) -> tuple[tuple[PermeateFrame, ...], ...]:
        """Split a sequence of frames into contiguous micro-batches of size `batch_size`."""
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if not frames:
            return ()
        return tuple(
            frames[start : start + batch_size]
            for start in range(0, len(frames), batch_size)
        )
