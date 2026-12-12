"""Contracts for the deterministic thousand-run membrane inspection workflow."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class MembraneCheckConfig:
    """Configuration for a single membrane-inspection sweep."""

    iterations: int = 1000
    micro_batch_size: int = 3
    seed_base: int = 2611
    lot_size: int = 12
    max_recorded_failures: int = 10

    def __post_init__(self) -> None:
        if self.iterations <= 0:
            raise ValueError("iterations must be positive")
        if self.micro_batch_size <= 0:
            raise ValueError("micro_batch_size must be positive")
        if self.lot_size <= 0:
            raise ValueError("lot_size must be positive")


@dataclass(frozen=True, slots=True)
class ChunkParityResult:
    """Full-batch vs canonical micro-batch equivalence for one inspection lot."""

    full_digest: str
    chunk_digest: str
    digest_equal: bool
    max_abs_weight_diff: float
    weights_exact_equal: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "full_digest": self.full_digest,
            "chunk_digest": self.chunk_digest,
            "digest_equal": self.digest_equal,
            "max_abs_weight_diff": self.max_abs_weight_diff,
            "weights_exact_equal": self.weights_exact_equal,
        }


@dataclass(frozen=True, slots=True)
class MembraneCheckReport:
    """Aggregate result of `MembraneInspector.run_checks`."""

    iterations: int
    passed: bool
    checks_passed: int
    checks_failed: int
    elapsed_ms: float
    checks_per_sec: float
    peak_memory_kib: float
    max_abs_diff: float
    continue_decisions: int
    stop_decisions: int
    parity_equivalent: bool
    rollback_reconciled: bool
    pipeline_chunk_parity_passed: bool
    adversarial_const_temp_offset_passed: bool
    failures: tuple[str, ...] = field(default_factory=tuple)
    details: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "command": "membrane-check",
            "iterations": self.iterations,
            "passed": self.passed,
            "checks_passed": self.checks_passed,
            "checks_failed": self.checks_failed,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "checks_per_sec": round(self.checks_per_sec, 2),
            "throughput_checks_per_sec": round(self.checks_per_sec, 2),
            "peak_memory_kib": round(self.peak_memory_kib, 2),
            "max_abs_diff": self.max_abs_diff,
            "continue_decisions": self.continue_decisions,
            "stop_decisions": self.stop_decisions,
            "parity_equivalent": self.parity_equivalent,
            "rollback_reconciled": self.rollback_reconciled,
            "pipeline_chunk_parity_passed": self.pipeline_chunk_parity_passed,
            "adversarial_const_temp_offset_passed": self.adversarial_const_temp_offset_passed,
            "failures": list(self.failures),
            "details": self.details,
        }
