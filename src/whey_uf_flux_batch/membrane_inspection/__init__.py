"""Thousand-run membrane inspection: admission sweeps, parity equivalence, rollback reconciliation."""

from .contracts import ChunkParityResult, MembraneCheckConfig, MembraneCheckReport
from .service import (
    MembraneInspector,
    canonical_full_vs_chunked,
    generate_adversarial_parity_lot,
    generate_gel_fouled_lot,
)

__all__ = [
    "ChunkParityResult",
    "MembraneCheckConfig",
    "MembraneCheckReport",
    "MembraneInspector",
    "canonical_full_vs_chunked",
    "generate_adversarial_parity_lot",
    "generate_gel_fouled_lot",
]
