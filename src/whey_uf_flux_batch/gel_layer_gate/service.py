"""Gel-layer drift monitor with shift-stabilized housing weights and quarantine."""

from __future__ import annotations

import math
from statistics import median
from typing import Mapping

from whey_uf_flux_batch.module_shard_merge.contracts import MergedFluxSummary

from .contracts import (
    DriftBaselineSnapshot,
    DriftDecision,
    GateConfig,
    GateRevisionError,
    HousingDriftMetric,
)


def stabilized_housing_weights(scores: Mapping[str, float]) -> dict[str, float]:
    """Compute overflow/underflow-safe normalized exponential weights across housings."""
    ordered_keys = sorted(scores.keys())
    if not ordered_keys:
        return {}

    finite_pairs: list[tuple[str, float]] = []
    for key in ordered_keys:
        val = float(scores[key])
        if not math.isfinite(val):
            raise ValueError(f"Non-finite housing severity for '{key}': {val}")
        finite_pairs.append((key, val))

    peak = max(val for _, val in finite_pairs)
    exps: list[tuple[str, float]] = []
    total = 0.0
    for key, val in finite_pairs:
        shifted = val - peak
        # Clamp deep negative exponents so exp never triggers spurious underflow warnings.
        exp_val = math.exp(shifted) if shifted > -700.0 else 0.0
        exps.append((key, exp_val))
        total += exp_val

    if total <= 0.0 or not math.isfinite(total):
        uniform = 1.0 / float(len(finite_pairs))
        return {key: uniform for key, _ in finite_pairs}

    return {key: exp_val / total for key, exp_val in exps}


def screen_quarantine_housings(
    severities: Mapping[str, float],
    sigma_limit: float = 3.5,
    min_mad_scale: float = 0.25,
) -> tuple[tuple[str, ...], float, float]:
    """Flag severely fouled outlier housings using median absolute deviation screening."""
    ordered_keys = sorted(severities.keys())
    if len(ordered_keys) < 3:
        center = median(severities.values()) if ordered_keys else 0.0
        return ((), float(center), 0.0)

    vals = [float(severities[k]) for k in ordered_keys]
    med = float(median(vals))
    abs_devs = [abs(v - med) for v in vals]
    mad = float(median(abs_devs))
    robust_scale = max(1.4826 * mad, min_mad_scale)
    cutoff = med + sigma_limit * robust_scale

    quarantined = tuple(
        key for key in ordered_keys if float(severities[key]) > cutoff
    )
    return (quarantined, med, robust_scale)


class GelLayerDriftGate:
    """Revision-fenced cross-batch gel-layer drift monitor and quarantine controller."""

    def __init__(self, config: GateConfig | None = None) -> None:
        cfg = config if config is not None else GateConfig()
        if cfg.quarantine_mad_sigma <= 0.0 or not math.isfinite(cfg.quarantine_mad_sigma):
            raise ValueError("quarantine_mad_sigma must be finite and positive")
        if cfg.drift_alert_threshold < 0.0 or not math.isfinite(cfg.drift_alert_threshold):
            raise ValueError("drift_alert_threshold must be finite and non-negative")
        if not (0.0 < cfg.baseline_ema_alpha <= 1.0):
            raise ValueError("baseline_ema_alpha must lie in (0, 1]")
        self._config = cfg
        self._membrane_revision: int = 0
        self._observed_batches: int = 0
        self._baseline_severity: float = 0.0
        self._quarantined: tuple[str, ...] = ()

    @property
    def membrane_revision(self) -> int:
        return self._membrane_revision

    def snapshot(self) -> DriftBaselineSnapshot:
        """Return serializable drift baseline snapshot for checkpointing."""
        return DriftBaselineSnapshot(
            membrane_revision=self._membrane_revision,
            observed_batches=self._observed_batches,
            baseline_severity=self._baseline_severity,
            quarantined_housings=self._quarantined,
        )

    def evaluate_summary(
        self,
        summary: MergedFluxSummary,
        next_revision: int,
    ) -> DriftDecision:
        """Evaluate housing fouling drift, quarantine outliers, and advance gate revision."""
        if summary.membrane_revision != self._membrane_revision:
            raise GateRevisionError(
                f"Drift gate revision mismatch: summary={summary.membrane_revision}, "
                f"active={self._membrane_revision}"
            )
        if next_revision <= self._membrane_revision:
            raise ValueError(
                f"next_revision ({next_revision}) must exceed active revision "
                f"({self._membrane_revision})"
            )

        from_rev = self._membrane_revision
        baseline_before = self._baseline_severity

        if not summary.housing_partials:
            self._membrane_revision = next_revision
            self._quarantined = ()
            return DriftDecision(
                from_revision=from_rev,
                to_revision=next_revision,
                weighted_severity=baseline_before,
                baseline_before=baseline_before,
                baseline_after=baseline_before,
                drift_delta=0.0,
                alert_triggered=False,
                quarantined_housings=(),
                housing_metrics=(),
            )

        raw_severities: dict[str, float] = {}
        sample_counts: dict[str, int] = {}
        for hp in sorted(summary.housing_partials, key=lambda h: h.housing_id):
            if hp.weight_units <= 0:
                continue
            raw_severities[hp.housing_id] = hp.severity_sum_units / float(hp.weight_units)
            sample_counts[hp.housing_id] = hp.sample_count

        quarantined, _, _ = screen_quarantine_housings(
            raw_severities,
            sigma_limit=self._config.quarantine_mad_sigma,
            min_mad_scale=self._config.min_mad_scale,
        )
        quarantined_set = set(quarantined)

        active_scores = {
            hid: sev
            for hid, sev in raw_severities.items()
            if hid not in quarantined_set
        }
        if not active_scores:
            active_scores = dict(raw_severities)

        weights = stabilized_housing_weights(active_scores)
        weighted_severity = sum(
            weights[hid] * active_scores[hid] for hid in sorted(active_scores)
        )

        if self._observed_batches == 0:
            drift_delta = 0.0
            baseline_after = weighted_severity
            alert = False
        else:
            drift_delta = abs(weighted_severity - baseline_before)
            alert = drift_delta > self._config.drift_alert_threshold
            alpha = self._config.baseline_ema_alpha
            baseline_after = (1.0 - alpha) * baseline_before + alpha * weighted_severity

        metrics = tuple(
            HousingDriftMetric(
                housing_id=hid,
                sample_count=sample_counts[hid],
                mean_severity=raw_severities[hid],
                normalized_weight=weights.get(hid, 0.0),
                is_quarantined=(hid in quarantined_set),
            )
            for hid in sorted(raw_severities)
        )

        self._observed_batches += 1
        self._baseline_severity = baseline_after
        self._quarantined = quarantined
        self._membrane_revision = next_revision

        return DriftDecision(
            from_revision=from_rev,
            to_revision=next_revision,
            weighted_severity=weighted_severity,
            baseline_before=baseline_before,
            baseline_after=baseline_after,
            drift_delta=drift_delta,
            alert_triggered=alert,
            quarantined_housings=quarantined,
            housing_metrics=metrics,
        )

    def restore_baseline(
        self,
        snapshot: DriftBaselineSnapshot,
        fence_revision: int,
    ) -> None:
        """Atomically restore drift baseline and quarantine set on revision rollback."""
        self._observed_batches = snapshot.observed_batches
        self._baseline_severity = snapshot.baseline_severity
        self._quarantined = snapshot.quarantined_housings
        self._membrane_revision = fence_revision
