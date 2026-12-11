"""Unit tests for gel_layer_gate extreme weighting, quarantine, and revision fencing."""

from __future__ import annotations

import math
import unittest

from whey_uf_flux_batch.gel_layer_gate import (
    GateConfig,
    GateRevisionError,
    GelLayerDriftGate,
    screen_quarantine_housings,
    stabilized_housing_weights,
)
from whey_uf_flux_batch.module_shard_merge import (
    MICRO_FLUX_SCALE,
    HousingPartialSum,
    MergedFluxSummary,
)


def _summary_from_severities(
    rev: int,
    severities: dict[str, float],
) -> MergedFluxSummary:
    partials = []
    for hid in sorted(severities):
        partials.append(
            HousingPartialSum(
                housing_id=hid,
                sample_count=2,
                weight_units=2 * MICRO_FLUX_SCALE,
                weighted_target_units=0,
                feature_sum_units=(0, 0, 0, 0),
                grad_weight_units=(0, 0, 0, 0),
                grad_bias_units=0,
                squared_error_units=0,
                severity_sum_units=int(round(2.0 * severities[hid] * MICRO_FLUX_SCALE)),
            )
        )
    return MergedFluxSummary(
        membrane_revision=rev,
        sample_count=2 * len(partials),
        weight_units=2 * len(partials) * MICRO_FLUX_SCALE,
        weighted_target_units=0,
        feature_sum_units=(0, 0, 0, 0),
        grad_weight_units=(0, 0, 0, 0),
        grad_bias_units=0,
        squared_error_units=0,
        housing_partials=tuple(partials),
        reduction_digest="gate-digest",
    )


class TestGelLayerGate(unittest.TestCase):
    def test_extreme_positive_and_negative_scores_avoid_overflow_and_underflow(self) -> None:
        high = stabilized_housing_weights({"H-01": 1000.0, "H-02": 1001.0, "H-03": 999.0})
        low = stabilized_housing_weights({"H-01": -1000.0, "H-02": -999.0, "H-03": -1001.0})
        self.assertAlmostEqual(sum(high.values()), 1.0, places=12)
        self.assertAlmostEqual(sum(low.values()), 1.0, places=12)
        self.assertTrue(all(math.isfinite(v) for v in high.values()))
        for key in high:
            self.assertAlmostEqual(high[key], low[key], places=12)

    def test_fouled_outlier_housing_quarantined_before_drift_aggregation(self) -> None:
        gate = GelLayerDriftGate(
            GateConfig(quarantine_mad_sigma=3.0, drift_alert_threshold=0.5)
        )
        s0 = _summary_from_severities(
            0, {"H-01": 1.0, "H-02": 1.05, "H-03": 0.95, "H-04": 1.02}
        )
        gate.evaluate_summary(s0, next_revision=1)

        s1 = _summary_from_severities(
            1, {"H-01": 1.01, "H-02": 1.03, "H-03": 0.98, "H-04": 45.0}
        )
        decision = gate.evaluate_summary(s1, next_revision=2)
        self.assertEqual(decision.quarantined_housings, ("H-04",))
        self.assertFalse(decision.alert_triggered)
        self.assertLess(decision.weighted_severity, 2.0)

    def test_sustained_global_drift_triggers_alert(self) -> None:
        gate = GelLayerDriftGate(GateConfig(drift_alert_threshold=0.3))
        gate.evaluate_summary(
            _summary_from_severities(0, {"H-01": 1.0, "H-02": 1.1, "H-03": 0.9}),
            next_revision=1,
        )
        decision = gate.evaluate_summary(
            _summary_from_severities(1, {"H-01": 2.2, "H-02": 2.3, "H-03": 2.1}),
            next_revision=2,
        )
        self.assertTrue(decision.alert_triggered)
        self.assertGreater(decision.drift_delta, 0.3)

    def test_stale_revision_summary_raises_gate_revision_error(self) -> None:
        gate = GelLayerDriftGate()
        gate.evaluate_summary(_summary_from_severities(0, {"H-01": 1.0}), next_revision=1)
        with self.assertRaises(GateRevisionError):
            gate.evaluate_summary(_summary_from_severities(0, {"H-01": 1.2}), next_revision=2)

    def test_rollback_restores_baseline_and_clears_quarantine_set(self) -> None:
        gate = GelLayerDriftGate(GateConfig(quarantine_mad_sigma=3.0))
        snap0 = gate.snapshot()
        gate.evaluate_summary(
            _summary_from_severities(0, {"H-01": 1.0, "H-02": 1.0, "H-03": 1.0, "H-04": 30.0}),
            next_revision=1,
        )
        self.assertEqual(gate.snapshot().quarantined_housings, ("H-04",))
        gate.restore_baseline(snap0, fence_revision=2)
        self.assertEqual(gate.membrane_revision, 2)
        self.assertEqual(gate.snapshot().quarantined_housings, ())
        self.assertEqual(gate.snapshot().observed_batches, 0)

    def test_nonfinite_score_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            stabilized_housing_weights({"H-01": math.nan})
        self.assertEqual(stabilized_housing_weights({}), {})

    def test_small_housing_group_skips_quarantine_and_empty_summary_safe(self) -> None:
        quarantined, _, _ = screen_quarantine_housings({"H-01": 1.0, "H-02": 99.0})
        self.assertEqual(quarantined, ())
        gate = GelLayerDriftGate()
        decision = gate.evaluate_summary(_summary_from_severities(0, {}), next_revision=1)
        self.assertEqual(decision.drift_delta, 0.0)
        self.assertFalse(decision.alert_triggered)


if __name__ == "__main__":
    unittest.main()
