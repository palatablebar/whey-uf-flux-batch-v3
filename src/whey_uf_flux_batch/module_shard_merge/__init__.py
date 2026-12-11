"""Fixed-point micro-flux integer shard reduction and late-housing retraction."""

from .contracts import (
    MICRO_FLUX_SCALE,
    HousingPartialSum,
    MergedFluxSummary,
    RetractionDelta,
)
from .service import (
    ModuleShardMerger,
    apply_housing_retraction,
    compute_reduction_digest,
    merge_housing_partials,
    merge_summaries,
    to_micro_flux,
)

__all__ = [
    "MICRO_FLUX_SCALE",
    "HousingPartialSum",
    "MergedFluxSummary",
    "ModuleShardMerger",
    "RetractionDelta",
    "apply_housing_retraction",
    "compute_reduction_digest",
    "merge_housing_partials",
    "merge_summaries",
    "to_micro_flux",
]
