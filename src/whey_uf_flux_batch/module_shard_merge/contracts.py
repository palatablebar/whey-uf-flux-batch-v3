"""Data contracts for fixed-point 10^12 micro-flux integer shard reduction."""

from __future__ import annotations

from dataclasses import dataclass

MICRO_FLUX_SCALE: int = 10**12


@dataclass(frozen=True, slots=True)
class HousingPartialSum:
    """Exact fixed-point integer accumulators for a single membrane pressure housing."""

    housing_id: str
    sample_count: int
    weight_units: int
    weighted_target_units: int
    feature_sum_units: tuple[int, int, int, int]
    grad_weight_units: tuple[int, int, int, int]
    grad_bias_units: int
    squared_error_units: int
    severity_sum_units: int

    def to_dict(self) -> dict[str, object]:
        return {
            "housing_id": self.housing_id,
            "sample_count": self.sample_count,
            "weight_units": self.weight_units,
            "weighted_target_units": self.weighted_target_units,
            "feature_sum_units": list(self.feature_sum_units),
            "grad_weight_units": list(self.grad_weight_units),
            "grad_bias_units": self.grad_bias_units,
            "squared_error_units": self.squared_error_units,
            "severity_sum_units": self.severity_sum_units,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, object]) -> HousingPartialSum:
        f_sums = raw["feature_sum_units"]
        g_sums = raw["grad_weight_units"]
        return cls(
            housing_id=str(raw["housing_id"]),
            sample_count=int(raw["sample_count"]),  # type: ignore[arg-type]
            weight_units=int(raw["weight_units"]),  # type: ignore[arg-type]
            weighted_target_units=int(raw["weighted_target_units"]),  # type: ignore[arg-type]
            feature_sum_units=(int(f_sums[0]), int(f_sums[1]), int(f_sums[2]), int(f_sums[3])),  # type: ignore[index]
            grad_weight_units=(int(g_sums[0]), int(g_sums[1]), int(g_sums[2]), int(g_sums[3])),  # type: ignore[index]
            grad_bias_units=int(raw["grad_bias_units"]),  # type: ignore[arg-type]
            squared_error_units=int(raw["squared_error_units"]),  # type: ignore[arg-type]
            severity_sum_units=int(raw["severity_sum_units"]),  # type: ignore[arg-type]
        )


@dataclass(frozen=True, slots=True)
class MergedFluxSummary:
    """Associative fixed-point reduction result across one or more membrane housings."""

    membrane_revision: int
    sample_count: int
    weight_units: int
    weighted_target_units: int
    feature_sum_units: tuple[int, int, int, int]
    grad_weight_units: tuple[int, int, int, int]
    grad_bias_units: int
    squared_error_units: int
    housing_partials: tuple[HousingPartialSum, ...]
    reduction_digest: str

    def mean_squared_error(self) -> float:
        if self.weight_units <= 0:
            return 0.0
        return self.squared_error_units / float(self.weight_units)

    def mean_flux_decay(self) -> float:
        if self.weight_units <= 0:
            return 0.0
        return self.weighted_target_units / float(self.weight_units)

    def to_dict(self) -> dict[str, object]:
        return {
            "membrane_revision": self.membrane_revision,
            "sample_count": self.sample_count,
            "weight_units": self.weight_units,
            "weighted_target_units": self.weighted_target_units,
            "feature_sum_units": list(self.feature_sum_units),
            "grad_weight_units": list(self.grad_weight_units),
            "grad_bias_units": self.grad_bias_units,
            "squared_error_units": self.squared_error_units,
            "housing_partials": [hp.to_dict() for hp in self.housing_partials],
            "reduction_digest": self.reduction_digest,
        }


@dataclass(frozen=True, slots=True)
class RetractionDelta:
    """Exact integer delta emitted when a late-arriving faulty housing is withdrawn."""

    housing_id: str
    removed_samples: int
    removed_weight_units: int
    removed_grad_weight_units: tuple[int, int, int, int]
    removed_grad_bias_units: int
    before_digest: str
    after_digest: str
