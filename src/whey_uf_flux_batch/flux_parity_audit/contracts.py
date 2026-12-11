"""Data contracts for six-mode parity auditing, fault replay, and benchmarking."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ModeOutcome:
    """Numerical result captured for one execution mode during parity auditing."""

    mode: str
    reduction_digest: str
    sample_count: int
    active_weights: tuple[float, float, float, float]
    polyak_weights: tuple[float, float, float, float]
    active_bias: float
    weighted_severity: float

    def to_dict(self) -> dict[str, object]:
        return {
            "mode": self.mode,
            "reduction_digest": self.reduction_digest,
            "sample_count": self.sample_count,
            "active_weights": list(self.active_weights),
            "polyak_weights": list(self.polyak_weights),
            "active_bias": self.active_bias,
            "weighted_severity": self.weighted_severity,
        }


@dataclass(frozen=True, slots=True)
class SixModeParityReport:
    """Comparison across single, micro, full, shuffled, sharded, and padded modes."""

    passed: bool
    exact_digest_match: bool
    max_abs_diff: float
    reference_digest: str
    outcomes: tuple[ModeOutcome, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "passed": self.passed,
            "exact_digest_match": self.exact_digest_match,
            "max_abs_diff": self.max_abs_diff,
            "reference_digest": self.reference_digest,
            "outcomes": [o.to_dict() for o in self.outcomes],
        }


@dataclass(frozen=True, slots=True)
class FaultReplayReport:
    """Verification summary covering parity, rollback fencing, withdrawal, and idempotency."""

    passed: bool
    six_mode_parity_passed: bool
    rollback_buffer_discarded: bool
    stale_revision_rejected: bool
    withdrawal_retraction_exact: bool
    idempotency_verified: bool
    details: dict[str, object]

    def to_dict(self) -> dict[str, object]:
        return {
            "passed": self.passed,
            "six_mode_parity_passed": self.six_mode_parity_passed,
            "rollback_buffer_discarded": self.rollback_buffer_discarded,
            "stale_revision_rejected": self.stale_revision_rejected,
            "withdrawal_retraction_exact": self.withdrawal_retraction_exact,
            "idempotency_verified": self.idempotency_verified,
            "details": self.details,
        }


@dataclass(frozen=True, slots=True)
class BenchmarkReport:
    """Throughput, P95 batch latency, and tracemalloc peak heap scaling telemetry."""

    items: int
    batches: int
    elapsed_ms: float
    throughput_items_per_sec: float
    p95_latency_ms: float
    peak_memory_kib: float
    scaled_2n_peak_kib: float
    memory_growth_ratio: float

    def to_dict(self) -> dict[str, object]:
        return {
            "items": self.items,
            "batches": self.batches,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "throughput_items_per_sec": round(self.throughput_items_per_sec, 2),
            "p95_latency_ms": round(self.p95_latency_ms, 3),
            "peak_memory_kib": round(self.peak_memory_kib, 2),
            "scaled_2n_peak_kib": round(self.scaled_2n_peak_kib, 2),
            "memory_growth_ratio": round(self.memory_growth_ratio, 3),
        }
