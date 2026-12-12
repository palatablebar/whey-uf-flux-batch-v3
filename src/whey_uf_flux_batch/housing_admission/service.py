"""Housing ledger-entry adjudication service (膜壳入账入口).

This is the single decision seam used by the pipeline commit path and the
thousand-check membrane inspection:

1. Per-housing gel-fouling severity is read from an exact fixed-point
   ``MergedFluxSummary`` (or computed on demand with zero model weights, so the
   inspection is independent of the current decay weights).
2. MAD outlier screening (the gel-layer gate's robust rule) is combined with
   the plant alarm's explicitly flagged housing ids.
3. The remaining healthy-housing coverage is evaluated against
   ``AdmissionPolicy`` to emit ``continue`` (fouled housings excluded from the
   official decay weights) or ``stop_batch`` (coverage too weak / skid-wide
   gel event). Every decision carries structured basis evidence.
"""

from __future__ import annotations

from typing import Iterable, Sequence

from whey_uf_flux_batch.flux_decay_norm.service import FluxDecayNormalizer
from whey_uf_flux_batch.gel_layer_gate.service import screen_quarantine_housings
from whey_uf_flux_batch.module_shard_merge.contracts import MergedFluxSummary
from whey_uf_flux_batch.module_shard_merge.service import ModuleShardMerger
from whey_uf_flux_batch.permeate_lot_slice.contracts import PermeateFrame
from whey_uf_flux_batch.permeate_lot_slice.service import PermeateLotSlicer

from .contracts import (
    AdmissionAction,
    AdmissionBasis,
    AdmissionPolicy,
    FoulingSource,
    HousingAdmissionVerdict,
    HousingBatchDecision,
    HousingVerdictStatus,
)

ZERO_WEIGHTS: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)


def normalize_alarm_ids(alarmed_housing_ids: Iterable[str] | None) -> tuple[str, ...]:
    """Normalize alarm payload into a deterministic sorted tuple of housing ids."""
    if not alarmed_housing_ids:
        return ()
    cleaned = {
        str(hid).strip()
        for hid in alarmed_housing_ids
        if str(hid) is not None and str(hid).strip()
    }
    return tuple(sorted(cleaned))


def severity_map_from_summary(
    summary: MergedFluxSummary,
) -> tuple[dict[str, float], dict[str, float], dict[str, int]]:
    """Extract exact per-housing mean severity, mean flux decay, and counts."""
    severities: dict[str, float] = {}
    mean_decay: dict[str, float] = {}
    counts: dict[str, int] = {}
    for hp in sorted(summary.housing_partials, key=lambda h: h.housing_id):
        if hp.weight_units <= 0:
            continue
        severities[hp.housing_id] = hp.severity_sum_units / float(hp.weight_units)
        mean_decay[hp.housing_id] = hp.weighted_target_units / float(hp.weight_units)
        counts[hp.housing_id] = hp.sample_count
    return severities, mean_decay, counts


def filter_admitted_frames(
    frames: Sequence[PermeateFrame],
    decision: HousingBatchDecision,
) -> tuple[PermeateFrame, ...]:
    """Return the frames belonging to admitted (good) housings, preserving order."""
    admitted = decision.admitted_id_set()
    return tuple(frame for frame in frames if frame.housing_id in admitted)


class HousingAdmissionController:
    """Stateless adjudication at the membrane-housing ledger entry."""

    def __init__(self, policy: AdmissionPolicy | None = None) -> None:
        self._policy = policy if policy is not None else AdmissionPolicy()

    @property
    def policy(self) -> AdmissionPolicy:
        return self._policy

    def evaluate(
        self,
        frames: Sequence[PermeateFrame],
        summary: MergedFluxSummary,
        alarmed_housing_ids: Iterable[str] | None = None,
    ) -> HousingBatchDecision:
        """Adjudicate one canonical lot using its exact reduction summary."""
        policy = self._policy
        alarmed = normalize_alarm_ids(alarmed_housing_ids)
        alarm_set = set(alarmed)

        severities, mean_decay, counts = severity_map_from_summary(summary)
        housing_ids = tuple(sorted(severities))

        mad_quarantined, median_severity, robust_scale = screen_quarantine_housings(
            severities,
            sigma_limit=policy.mad_sigma,
            min_mad_scale=policy.min_mad_scale,
        )
        mad_set = set(mad_quarantined)

        threshold_flagged: set[str] = set()
        if policy.max_mean_severity is not None:
            threshold_flagged = {
                hid for hid, sev in severities.items() if sev > policy.max_mean_severity
            }

        # Alarms may name a housing that has no booked samples in this lot; keep
        # the alarm visible in the basis but only booked housings affect coverage.
        unknown_alarms = tuple(hid for hid in alarmed if hid not in severities)
        fouled_set = alarm_set.intersection(severities) | mad_set | threshold_flagged

        total_samples = sum(counts.values())
        verdicts: list[HousingAdmissionVerdict] = []
        basis: list[AdmissionBasis] = [
            AdmissionBasis(
                code="lot_population",
                message=(
                    f"Lot books {len(housing_ids)} membrane housing(s) across "
                    f"{total_samples} accepted sample(s)."
                ),
                metrics={
                    "total_housings": len(housing_ids),
                    "total_samples": total_samples,
                },
            ),
            AdmissionBasis(
                code="mad_screen",
                message=(
                    f"MAD robust screen median={median_severity:.4f}, "
                    f"robust_scale={robust_scale:.4f}, sigma={policy.mad_sigma}."
                ),
                metrics={
                    "median_severity": median_severity,
                    "robust_scale": robust_scale,
                    "mad_quarantined": list(mad_quarantined),
                },
            ),
        ]
        if alarmed:
            basis.append(
                AdmissionBasis(
                    code="plant_alarm",
                    message=f"Plant gel-fouling alarm explicitly flags housing(s): {list(alarmed)}.",
                    metrics={"alarmed_housing_ids": list(alarmed)},
                )
            )
        if unknown_alarms:
            basis.append(
                AdmissionBasis(
                    code="alarm_without_booked_samples",
                    message=(
                        "Alarm id(s) absent from this lot's booked housings and ignored "
                        f"for coverage: {list(unknown_alarms)}."
                    ),
                    metrics={"unknown_alarm_ids": list(unknown_alarms)},
                )
            )
        if threshold_flagged:
            basis.append(
                AdmissionBasis(
                    code="severity_threshold",
                    message=(
                        f"Mean severity exceeds cutoff {policy.max_mean_severity} for "
                        f"{sorted(threshold_flagged)}."
                    ),
                    metrics={
                        "max_mean_severity": policy.max_mean_severity,
                        "threshold_flagged": sorted(threshold_flagged),
                    },
                )
            )

        for hid in housing_ids:
            if hid in alarm_set and hid in mad_set:
                source = FoulingSource.ALARM_AND_MAD
            elif hid in alarm_set:
                source = FoulingSource.ALARM
            elif hid in mad_set:
                source = FoulingSource.MAD_OUTLIER
            elif hid in threshold_flagged:
                source = FoulingSource.SEVERITY_THRESHOLD
            else:
                source = FoulingSource.NONE
            if hid in fouled_set:
                status = HousingVerdictStatus.QUARANTINED
                codes = ("fouled_housing_excluded_from_official_weights",)
            else:
                status = HousingVerdictStatus.ADMITTED
                codes = ("housing_admitted",)
            verdicts.append(
                HousingAdmissionVerdict(
                    housing_id=hid,
                    sample_count=counts[hid],
                    mean_severity=float(severities[hid]),
                    mean_flux_decay=float(mean_decay.get(hid, 0.0)),
                    status=status,
                    fouling_source=source,
                    basis_codes=codes,
                )
            )

        admitted_ids = tuple(hid for hid in housing_ids if hid not in fouled_set)
        excluded_ids = tuple(hid for hid in housing_ids if hid in fouled_set)
        good_housing_count = len(admitted_ids)
        good_sample_count = sum(counts[hid] for hid in admitted_ids)
        fouled_fraction = (
            len(fouled_set) / len(housing_ids) if housing_ids else 0.0
        )

        coverage_checks = (
            (
                "good_housing_floor",
                good_housing_count >= policy.min_good_housings,
                f"Good housing count {good_housing_count} must be >= "
                f"min_good_housings={policy.min_good_housings} to keep decay weights stable.",
                {"good_housing_count": good_housing_count,
                 "min_good_housings": policy.min_good_housings},
            ),
            (
                "good_sample_floor",
                good_sample_count >= policy.min_good_samples,
                f"Good sample count {good_sample_count} must be >= "
                f"min_good_samples={policy.min_good_samples} to avoid gradient jitter.",
                {"good_sample_count": good_sample_count,
                 "min_good_samples": policy.min_good_samples},
            ),
            (
                "fouled_fraction_cap",
                fouled_fraction <= policy.max_fouled_fraction,
                f"Fouled housing fraction {fouled_fraction:.3f} must be <= "
                f"max_fouled_fraction={policy.max_fouled_fraction}; a skid-wide gel event stops the batch.",
                {"fouled_fraction": fouled_fraction,
                 "max_fouled_fraction": policy.max_fouled_fraction},
            ),
        )

        stop_codes: list[str] = []
        for code, ok, message, metrics in coverage_checks:
            if ok:
                basis.append(AdmissionBasis(code=f"check_{code}_passed", message="PASS: " + message, metrics=metrics))
            else:
                stop_codes.append(code)
                basis.append(AdmissionBasis(code=f"check_{code}_failed", message="FAIL: " + message, metrics=metrics))

        if excluded_ids:
            basis.append(
                AdmissionBasis(
                    code="fouled_housings_quarantined",
                    message=(
                        f"Fouled/quarantined housing(s) {list(excluded_ids)} are booked to the "
                        "audit ledger but excluded from the official decay-weight gradient."
                    ),
                    metrics={"excluded_housing_ids": list(excluded_ids)},
                )
            )

        if stop_codes:
            action = AdmissionAction.STOP_BATCH
            basis.append(
                AdmissionBasis(
                    code="decision_stop_batch",
                    message=(
                        "Insufficient healthy coverage (" + ", ".join(stop_codes) +
                        "); stop the skid batch and route to CIP/integrity review instead "
                        "of training on a shrinking good-only sample."
                    ),
                    metrics={"failed_checks": stop_codes},
                )
            )
        else:
            action = AdmissionAction.CONTINUE
            basis.append(
                AdmissionBasis(
                    code="decision_continue",
                    message=(
                        f"Healthy coverage is sufficient ({good_housing_count} good housings, "
                        f"{good_sample_count} good samples); continue the batch with fouled "
                        "housings excluded from official decay weights."
                    ),
                    metrics={
                        "good_housing_count": good_housing_count,
                        "good_sample_count": good_sample_count,
                        "excluded_housing_ids": list(excluded_ids),
                    },
                )
            )

        return HousingBatchDecision(
            action=action,
            total_housings=len(housing_ids),
            total_samples=total_samples,
            admitted_housing_ids=admitted_ids,
            excluded_housing_ids=excluded_ids,
            alarmed_housing_ids=alarmed,
            good_housing_count=good_housing_count,
            good_sample_count=good_sample_count,
            fouled_fraction=fouled_fraction,
            alert_triggered=bool(excluded_ids) or bool(alarm_set),
            diagnostic_digest=summary.reduction_digest,
            policy=policy,
            basis=tuple(basis),
            verdicts=tuple(verdicts),
        )


def admit_telemetry(
    frames: Iterable[PermeateFrame],
    cutoff_ts: int,
    alarmed_housing_ids: Iterable[str] | None = None,
    policy: AdmissionPolicy | None = None,
    num_shards: int = 4,
    micro_batch_revision: int = 0,
) -> tuple[HousingBatchDecision, tuple[PermeateFrame, ...], MergedFluxSummary]:
    """Slice a raw lot, build a zero-weight diagnostic summary, and adjudicate it.

    Returns the decision, the canonical accepted frames, and the diagnostic
    summary (whose exact integer partials back the per-housing evidence).
    """
    slicer = PermeateLotSlicer(num_shards=num_shards)
    sliced = slicer.slice_lot(frames, cutoff_ts=cutoff_ts)
    normalizer = FluxDecayNormalizer()
    profile = normalizer.fit_profile(sliced.frames, micro_batch_revision)
    scaled = normalizer.transform_frames(sliced.frames, profile=profile)
    summary = ModuleShardMerger().reduce_samples(
        scaled, ZERO_WEIGHTS, 0.0, micro_batch_revision
    )
    controller = HousingAdmissionController(policy)
    decision = controller.evaluate(sliced.frames, summary, alarmed_housing_ids)
    return decision, sliced.frames, summary


# Compatibility aliases for alternative naming of the same ledger-entry seam.
HousingAdmissionGate = HousingAdmissionController
BatchAdmissionDecision = HousingBatchDecision
decide_housing_batch = admit_telemetry
