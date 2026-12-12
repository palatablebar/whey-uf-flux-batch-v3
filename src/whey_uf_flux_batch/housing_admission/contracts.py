"""Contracts for the membrane-housing ledger entry (膜壳入账) admission decision.

The admission entry is the single place where a housing's telemetry is booked
into a skid batch. It combines the gel-layer alarm / MAD quarantine signal with
the remaining healthy-housing coverage to decide whether the skid may keep
running on good membranes (``continue``) or must stop the batch (``stop_batch``).

Fouled housings are recorded in the audit verdict but never enter the official
decay-weight update when the decision is ``continue``; when the decision is
``stop_batch`` no official revision or weight step is advanced at all.
"""

from __future__ import annotations

from dataclasses import dataclass, field


class AdmissionAction:
    """Canonical continuation/stop actions emitted at the housing ledger entry."""

    CONTINUE: str = "continue"
    STOP_BATCH: str = "stop_batch"

    ALL: tuple[str, ...] = (CONTINUE, STOP_BATCH)


class HousingVerdictStatus:
    """Per-housing booking status."""

    ADMITTED: str = "admitted"
    QUARANTINED: str = "quarantined"


class FoulingSource:
    """Why a housing was classified as fouled."""

    NONE: str = "none"
    ALARM: str = "alarm"
    MAD_OUTLIER: str = "mad_outlier"
    SEVERITY_THRESHOLD: str = "severity_threshold"
    ALARM_AND_MAD: str = "alarm+mad"


@dataclass(frozen=True, slots=True)
class AdmissionPolicy:
    """Thresholds governing the continue-vs-stop decision at the housing entry.

    The policy deliberately keeps a floor on the number of independent good
    housings and admitted samples so that dropping fouled membranes cannot make
    the official Polyak weights jitter on a tiny sample, and caps the share of
    fouled housings: a gel event covering most of the skid forces a batch stop
    (and CIP) instead of training on a biased remnant.
    """

    min_good_housings: int = 2
    min_good_samples: int = 6
    max_fouled_fraction: float = 0.5
    mad_sigma: float = 3.5
    min_mad_scale: float = 0.25
    max_mean_severity: float | None = None

    def __post_init__(self) -> None:
        if self.min_good_housings < 1:
            raise ValueError("min_good_housings must be >= 1")
        if self.min_good_samples < 1:
            raise ValueError("min_good_samples must be >= 1")
        if not 0.0 < self.max_fouled_fraction <= 1.0:
            raise ValueError("max_fouled_fraction must lie in (0, 1]")
        if self.mad_sigma <= 0.0:
            raise ValueError("mad_sigma must be positive")
        if self.min_mad_scale <= 0.0:
            raise ValueError("min_mad_scale must be positive")
        if self.max_mean_severity is not None and self.max_mean_severity <= 0.0:
            raise ValueError("max_mean_severity must be positive when set")

    def to_dict(self) -> dict[str, object]:
        return {
            "min_good_housings": self.min_good_housings,
            "min_good_samples": self.min_good_samples,
            "max_fouled_fraction": self.max_fouled_fraction,
            "mad_sigma": self.mad_sigma,
            "min_mad_scale": self.min_mad_scale,
            "max_mean_severity": self.max_mean_severity,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, object]) -> AdmissionPolicy:
        return cls(
            min_good_housings=int(raw.get("min_good_housings", 2)),  # type: ignore[arg-type]
            min_good_samples=int(raw.get("min_good_samples", 6)),  # type: ignore[arg-type]
            max_fouled_fraction=float(raw.get("max_fouled_fraction", 0.5)),  # type: ignore[arg-type]
            mad_sigma=float(raw.get("mad_sigma", 3.5)),  # type: ignore[arg-type]
            min_mad_scale=float(raw.get("min_mad_scale", 0.25)),  # type: ignore[arg-type]
            max_mean_severity=(
                None if raw.get("max_mean_severity") is None
                else float(raw["max_mean_severity"])  # type: ignore[arg-type]
            ),
        )


@dataclass(frozen=True, slots=True)
class AdmissionBasis:
    """One machine- and human-readable piece of evidence for the decision."""

    code: str
    message: str
    metrics: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {"code": self.code, "message": self.message, "metrics": dict(self.metrics)}

    @classmethod
    def from_dict(cls, raw: dict[str, object]) -> AdmissionBasis:
        return cls(
            code=str(raw["code"]),
            message=str(raw["message"]),
            metrics=dict(raw.get("metrics", {})),  # type: ignore[arg-type]
        )


@dataclass(frozen=True, slots=True)
class HousingAdmissionVerdict:
    """Per-housing booking verdict produced at the ledger entry."""

    housing_id: str
    sample_count: int
    mean_severity: float
    mean_flux_decay: float
    status: str
    fouling_source: str
    basis_codes: tuple[str, ...]

    @property
    def is_fouled(self) -> bool:
        return self.status == HousingVerdictStatus.QUARANTINED

    def to_dict(self) -> dict[str, object]:
        return {
            "housing_id": self.housing_id,
            "sample_count": self.sample_count,
            "mean_severity": self.mean_severity,
            "mean_flux_decay": self.mean_flux_decay,
            "status": self.status,
            "fouling_source": self.fouling_source,
            "basis_codes": list(self.basis_codes),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, object]) -> HousingAdmissionVerdict:
        return cls(
            housing_id=str(raw["housing_id"]),
            sample_count=int(raw["sample_count"]),  # type: ignore[arg-type]
            mean_severity=float(raw["mean_severity"]),  # type: ignore[arg-type]
            mean_flux_decay=float(raw["mean_flux_decay"]),  # type: ignore[arg-type]
            status=str(raw["status"]),
            fouling_source=str(raw["fouling_source"]),
            basis_codes=tuple(str(x) for x in raw.get("basis_codes", ())),  # type: ignore[union-attr]
        )


@dataclass(frozen=True, slots=True)
class HousingBatchDecision:
    """Result of the housing ledger-entry continue/stop adjudication."""

    action: str
    total_housings: int
    total_samples: int
    admitted_housing_ids: tuple[str, ...]
    excluded_housing_ids: tuple[str, ...]
    alarmed_housing_ids: tuple[str, ...]
    good_housing_count: int
    good_sample_count: int
    fouled_fraction: float
    alert_triggered: bool
    diagnostic_digest: str
    policy: AdmissionPolicy
    basis: tuple[AdmissionBasis, ...]
    verdicts: tuple[HousingAdmissionVerdict, ...]

    @property
    def continue_running(self) -> bool:
        return self.action == AdmissionAction.CONTINUE

    @property
    def should_stop(self) -> bool:
        return self.action == AdmissionAction.STOP_BATCH

    @property
    def reason_codes(self) -> tuple[str, ...]:
        return tuple(item.code for item in self.basis)

    @property
    def reasons(self) -> tuple[str, ...]:
        return tuple(item.message for item in self.basis)

    def admitted_id_set(self) -> frozenset[str]:
        return frozenset(self.admitted_housing_ids)

    def excluded_id_set(self) -> frozenset[str]:
        return frozenset(self.excluded_housing_ids)

    def to_dict(self) -> dict[str, object]:
        return {
            "action": self.action,
            "continue_running": self.continue_running,
            "total_housings": self.total_housings,
            "total_samples": self.total_samples,
            "admitted_housing_ids": list(self.admitted_housing_ids),
            "excluded_housing_ids": list(self.excluded_housing_ids),
            "alarmed_housing_ids": list(self.alarmed_housing_ids),
            "good_housing_count": self.good_housing_count,
            "good_sample_count": self.good_sample_count,
            "fouled_fraction": round(self.fouled_fraction, 12),
            "alert_triggered": self.alert_triggered,
            "diagnostic_digest": self.diagnostic_digest,
            "policy": self.policy.to_dict(),
            "basis": [item.to_dict() for item in self.basis],
            "reasons": list(self.reasons),
            "reason_codes": list(self.reason_codes),
            "housing_verdicts": [v.to_dict() for v in self.verdicts],
        }

    @classmethod
    def from_dict(cls, raw: dict[str, object]) -> HousingBatchDecision:
        return cls(
            action=str(raw["action"]),
            total_housings=int(raw["total_housings"]),  # type: ignore[arg-type]
            total_samples=int(raw["total_samples"]),  # type: ignore[arg-type]
            admitted_housing_ids=tuple(str(x) for x in raw["admitted_housing_ids"]),  # type: ignore[index]
            excluded_housing_ids=tuple(str(x) for x in raw["excluded_housing_ids"]),  # type: ignore[index]
            alarmed_housing_ids=tuple(str(x) for x in raw.get("alarmed_housing_ids", ())),  # type: ignore[union-attr]
            good_housing_count=int(raw["good_housing_count"]),  # type: ignore[arg-type]
            good_sample_count=int(raw["good_sample_count"]),  # type: ignore[arg-type]
            fouled_fraction=float(raw["fouled_fraction"]),  # type: ignore[arg-type]
            alert_triggered=bool(raw.get("alert_triggered", False)),
            diagnostic_digest=str(raw.get("diagnostic_digest", "")),
            policy=AdmissionPolicy.from_dict(dict(raw.get("policy", {}))),  # type: ignore[arg-type]
            basis=tuple(AdmissionBasis.from_dict(item) for item in raw.get("basis", ())),  # type: ignore[union-attr]
            verdicts=tuple(HousingAdmissionVerdict.from_dict(item) for item in raw.get("housing_verdicts", ())),  # type: ignore[union-attr]
        )
