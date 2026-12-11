"""Six-mode numerical parity auditor, fault-replay verifier, and O(N) benchmarker."""

from .contracts import (
    BenchmarkReport,
    FaultReplayReport,
    ModeOutcome,
    SixModeParityReport,
)
from .service import (
    FluxParityAuditor,
    generate_synthetic_uf_lot,
)

__all__ = [
    "BenchmarkReport",
    "FaultReplayReport",
    "FluxParityAuditor",
    "ModeOutcome",
    "SixModeParityReport",
    "generate_synthetic_uf_lot",
]
