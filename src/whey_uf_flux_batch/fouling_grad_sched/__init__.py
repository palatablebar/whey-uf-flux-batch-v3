"""Polyak-averaged micro-batch gradient accumulation with revision fencing."""

from .contracts import (
    GradStepReceipt,
    SchedulerConfig,
    SchedulerStateSnapshot,
    StagedGradBuffer,
    StaleRevisionError,
)
from .service import (
    FoulingGradScheduler,
    clip_gradient_vector,
    compute_cip_learning_rate,
)

__all__ = [
    "FoulingGradScheduler",
    "GradStepReceipt",
    "SchedulerConfig",
    "SchedulerStateSnapshot",
    "StagedGradBuffer",
    "StaleRevisionError",
    "clip_gradient_vector",
    "compute_cip_learning_rate",
]
