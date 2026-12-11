"""Data contracts for Polyak-averaged flux-decay gradient scheduling."""

from __future__ import annotations

from dataclasses import dataclass


class StaleRevisionError(RuntimeError):
    """Raised when a staged summary carries a stale or mismatched membrane revision."""


@dataclass(frozen=True, slots=True)
class SchedulerConfig:
    """Hyperparameters governing CIP learning-rate decay, clipping, and Polyak averaging."""

    base_learning_rate: float = 0.05
    cip_decay_rate: float = 0.15
    max_grad_norm: float = 2.5
    polyak_window: int = 16


@dataclass(frozen=True, slots=True)
class StagedGradBuffer:
    """Snapshot of uncommitted fixed-point integer gradients staged across micro-batches."""

    membrane_revision: int
    staged_batches: int
    staged_samples: int
    weight_units: int
    grad_weight_units: tuple[int, int, int, int]
    grad_bias_units: int

    def is_empty(self) -> bool:
        return self.staged_batches == 0 and self.staged_samples == 0


@dataclass(frozen=True, slots=True)
class SchedulerStateSnapshot:
    """Serializable checkpoint of active and Polyak-averaged flux-decay weights."""

    membrane_revision: int
    step_count: int
    cip_stage: int
    active_weights: tuple[float, float, float, float]
    active_bias: float
    polyak_weights: tuple[float, float, float, float]
    polyak_bias: float

    def to_dict(self) -> dict[str, object]:
        return {
            "membrane_revision": self.membrane_revision,
            "step_count": self.step_count,
            "cip_stage": self.cip_stage,
            "active_weights": list(self.active_weights),
            "active_bias": self.active_bias,
            "polyak_weights": list(self.polyak_weights),
            "polyak_bias": self.polyak_bias,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, object]) -> SchedulerStateSnapshot:
        aw = raw["active_weights"]
        pw = raw["polyak_weights"]
        return cls(
            membrane_revision=int(raw["membrane_revision"]),  # type: ignore[arg-type]
            step_count=int(raw["step_count"]),  # type: ignore[arg-type]
            cip_stage=int(raw["cip_stage"]),  # type: ignore[arg-type]
            active_weights=(float(aw[0]), float(aw[1]), float(aw[2]), float(aw[3])),  # type: ignore[index]
            active_bias=float(raw["active_bias"]),  # type: ignore[arg-type]
            polyak_weights=(float(pw[0]), float(pw[1]), float(pw[2]), float(pw[3])),  # type: ignore[index]
            polyak_bias=float(raw["polyak_bias"]),  # type: ignore[arg-type]
        )


@dataclass(frozen=True, slots=True)
class GradStepReceipt:
    """Telemetry returned when staged micro-batch gradients commit an optimization step."""

    from_revision: int
    to_revision: int
    step_count: int
    effective_lr: float
    raw_grad_norm: float
    clipped_grad_norm: float
    was_clipped: bool
    samples_consumed: int
    snapshot: SchedulerStateSnapshot
