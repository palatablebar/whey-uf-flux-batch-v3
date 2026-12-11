"""Data contracts for UF concentration-polarization gel-layer drift gating."""

from __future__ import annotations

from dataclasses import dataclass


class GateRevisionError(RuntimeError):
    """Raised when a drift evaluation receives a stale membrane revision."""


@dataclass(frozen=True, slots=True)
class GateConfig:
    """Thresholds controlling outlier-housing quarantine and gel-layer drift alarms."""

    quarantine_mad_sigma: float = 3.5
    drift_alert_threshold: float = 0.35
    baseline_ema_alpha: float = 0.25
    min_mad_scale: float = 0.25


@dataclass(frozen=True, slots=True)
class HousingDriftMetric:
    """Per-housing gel-layer fouling severity and stabilized normalized weight."""

    housing_id: str
    sample_count: int
    mean_severity: float
    normalized_weight: float
    is_quarantined: bool


@dataclass(frozen=True, slots=True)
class DriftBaselineSnapshot:
    """Serializable drift gate baseline for WAL checkpointing and rollback."""

    membrane_revision: int
    observed_batches: int
    baseline_severity: float
    quarantined_housings: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "membrane_revision": self.membrane_revision,
            "observed_batches": self.observed_batches,
            "baseline_severity": self.baseline_severity,
            "quarantined_housings": list(self.quarantined_housings),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, object]) -> DriftBaselineSnapshot:
        raw_q = raw.get("quarantined_housings", ())
        return cls(
            membrane_revision=int(raw["membrane_revision"]),  # type: ignore[arg-type]
            observed_batches=int(raw["observed_batches"]),  # type: ignore[arg-type]
            baseline_severity=float(raw["baseline_severity"]),  # type: ignore[arg-type]
            quarantined_housings=tuple(str(item) for item in raw_q),  # type: ignore[union-attr]
        )


@dataclass(frozen=True, slots=True)
class DriftDecision:
    """Result of evaluating a merged UF batch against gel-layer drift thresholds."""

    from_revision: int
    to_revision: int
    weighted_severity: float
    baseline_before: float
    baseline_after: float
    drift_delta: float
    alert_triggered: bool
    quarantined_housings: tuple[str, ...]
    housing_metrics: tuple[HousingDriftMetric, ...]
