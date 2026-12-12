"""Membrane-housing ledger entry: gel-fouling adjudication and continue/stop decision."""

from .contracts import (
    AdmissionAction,
    AdmissionBasis,
    AdmissionPolicy,
    FoulingSource,
    HousingAdmissionVerdict,
    HousingBatchDecision,
    HousingVerdictStatus,
)
from .service import (
    ZERO_WEIGHTS,
    BatchAdmissionDecision,
    HousingAdmissionController,
    HousingAdmissionGate,
    admit_telemetry,
    decide_housing_batch,
    filter_admitted_frames,
    normalize_alarm_ids,
    severity_map_from_summary,
)

__all__ = [
    "AdmissionAction",
    "AdmissionBasis",
    "AdmissionPolicy",
    "FoulingSource",
    "HousingAdmissionVerdict",
    "HousingBatchDecision",
    "HousingVerdictStatus",
    "HousingAdmissionController",
    "HousingAdmissionGate",
    "BatchAdmissionDecision",
    "ZERO_WEIGHTS",
    "admit_telemetry",
    "decide_housing_batch",
    "filter_admitted_frames",
    "normalize_alarm_ids",
    "severity_map_from_summary",
]
