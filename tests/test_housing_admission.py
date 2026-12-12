"""Tests for the membrane-housing ledger entry: fouling adjudication and continue/stop decision."""

from __future__ import annotations

import unittest

from whey_uf_flux_batch.housing_admission import (
    AdmissionAction,
    AdmissionPolicy,
    HousingAdmissionController,
    HousingBatchDecision,
    admit_telemetry,
    filter_admitted_frames,
    normalize_alarm_ids,
)
from whey_uf_flux_batch.membrane_inspection.service import (
    generate_adversarial_parity_lot,
    generate_gel_fouled_lot,
)
from whey_uf_flux_batch.permeate_lot_slice.contracts import PermeateFrame


class TestAdmissionPolicy(unittest.TestCase):
    def test_policy_validation(self) -> None:
        with self.assertRaises(ValueError):
            AdmissionPolicy(min_good_housings=0)
        with self.assertRaises(ValueError):
            AdmissionPolicy(min_good_samples=0)
        with self.assertRaises(ValueError):
            AdmissionPolicy(max_fouled_fraction=0.0)
        with self.assertRaises(ValueError):
            AdmissionPolicy(mad_sigma=0.0)
        policy = AdmissionPolicy()
        self.assertEqual(policy.to_dict(), AdmissionPolicy.from_dict(policy.to_dict()).to_dict())


class TestHousingAdmissionDecision(unittest.TestCase):
    def test_alarmed_single_fouled_housing_continues_with_exclusion_and_basis(self) -> None:
        lot = generate_gel_fouled_lot(seed=1, count=16, fouled_housing_ids=("H-04",))
        cutoff = max(f.cip_cycle_ts for f in lot)
        decision, frames, summary = admit_telemetry(
            lot, cutoff_ts=cutoff, alarmed_housing_ids=("H-04",)
        )
        self.assertIsInstance(decision, HousingBatchDecision)
        self.assertEqual(decision.action, AdmissionAction.CONTINUE)
        self.assertTrue(decision.continue_running)
        self.assertEqual(decision.excluded_housing_ids, ("H-04",))
        self.assertEqual(decision.admitted_housing_ids, ("H-01", "H-02", "H-03"))
        self.assertEqual(decision.good_housing_count, 3)
        self.assertGreaterEqual(decision.good_sample_count, 12)
        self.assertAlmostEqual(decision.fouled_fraction, 0.25, places=9)
        self.assertTrue(decision.alert_triggered)
        # Basis must carry explicit, auditable evidence with thresholds.
        codes = set(decision.reason_codes)
        self.assertIn("plant_alarm", codes)
        self.assertIn("check_good_housing_floor_passed", codes)
        self.assertIn("check_good_sample_floor_passed", codes)
        self.assertIn("check_fouled_fraction_cap_passed", codes)
        self.assertIn("decision_continue", codes)
        self.assertTrue(all(item.message for item in decision.basis))
        verdicts = {v.housing_id: v for v in decision.verdicts}
        self.assertEqual(verdicts["H-04"].status, "quarantined")
        self.assertIn("alarm", verdicts["H-04"].fouling_source)
        self.assertEqual(verdicts["H-01"].status, "admitted")
        # The diagnostic summary backs the decision with an exact digest.
        self.assertEqual(decision.diagnostic_digest, summary.reduction_digest)
        admitted = filter_admitted_frames(frames, decision)
        self.assertTrue(all(f.housing_id != "H-04" for f in admitted))
        self.assertEqual(len(admitted), len(frames) - verdicts["H-04"].sample_count)

    def test_mad_outlier_detected_without_alarm(self) -> None:
        lot = generate_gel_fouled_lot(
            seed=2, count=16, fouled_housing_ids=("H-04",), constant_temp_c=25.0
        )
        cutoff = max(f.cip_cycle_ts for f in lot)
        decision, _, _ = admit_telemetry(lot, cutoff, alarmed_housing_ids=())
        self.assertEqual(decision.action, AdmissionAction.CONTINUE)
        self.assertEqual(decision.excluded_housing_ids, ("H-04",))
        verdict = next(v for v in decision.verdicts if v.housing_id == "H-04")
        self.assertEqual(verdict.status, "quarantined")
        self.assertEqual(verdict.fouling_source, "mad_outlier")

    def test_skid_wide_fouling_stops_batch_with_failed_checks(self) -> None:
        lot = generate_gel_fouled_lot(
            seed=3, count=12, fouled_housing_ids=("H-02", "H-03", "H-04")
        )
        cutoff = max(f.cip_cycle_ts for f in lot)
        policy = AdmissionPolicy(min_good_housings=2, min_good_samples=6, max_fouled_fraction=0.5)
        decision, _, _ = admit_telemetry(
            lot, cutoff, alarmed_housing_ids=("H-02", "H-03", "H-04"), policy=policy
        )
        self.assertEqual(decision.action, AdmissionAction.STOP_BATCH)
        self.assertTrue(decision.should_stop)
        self.assertEqual(
            decision.excluded_housing_ids, ("H-02", "H-03", "H-04")
        )
        self.assertEqual(decision.admitted_housing_ids, ("H-01",))
        codes = set(decision.reason_codes)
        self.assertIn("check_good_housing_floor_failed", codes)
        self.assertIn("check_good_sample_floor_failed", codes)
        self.assertIn("check_fouled_fraction_cap_failed", codes)
        self.assertIn("decision_stop_batch", codes)
        stop_basis = next(b for b in decision.basis if b.code == "decision_stop_batch")
        self.assertIn("stop the skid batch", stop_basis.message)

    def test_stop_when_good_sample_floor_not_met(self) -> None:
        lot = generate_gel_fouled_lot(seed=4, count=8, fouled_housing_ids=("H-04",))
        cutoff = max(f.cip_cycle_ts for f in lot)
        # Four housings, two samples each; H-04 fouled -> 6 good samples, which
        # meets the default floor of 6; raise the floor to force a stop.
        policy = AdmissionPolicy(min_good_housings=2, min_good_samples=7)
        decision, _, _ = admit_telemetry(
            lot, cutoff, alarmed_housing_ids=("H-04",), policy=policy
        )
        self.assertEqual(decision.action, AdmissionAction.STOP_BATCH)
        self.assertIn("check_good_sample_floor_failed", decision.reason_codes)

    def test_unknown_alarm_id_is_reported_but_does_not_break_decision(self) -> None:
        lot = generate_gel_fouled_lot(seed=5, count=12, fouled_housing_ids=("H-04",))
        cutoff = max(f.cip_cycle_ts for f in lot)
        decision, _, _ = admit_telemetry(
            lot, cutoff, alarmed_housing_ids=("H-04", "H-99", "  "),
        )
        self.assertEqual(decision.action, AdmissionAction.CONTINUE)
        self.assertIn("H-99", decision.alarmed_housing_ids)
        self.assertIn("alarm_without_booked_samples", decision.reason_codes)

    def test_constant_temperature_and_large_pressure_offset_adjudicate_fine(self) -> None:
        lot = generate_adversarial_parity_lot(seed=6, count=16, tmp_offset=1e9)
        cutoff = max(f.cip_cycle_ts for f in lot)
        decision, frames, summary = admit_telemetry(lot, cutoff)
        self.assertEqual(decision.action, AdmissionAction.CONTINUE)
        self.assertTrue(all(v.mean_severity == v.mean_severity for v in decision.verdicts))
        self.assertEqual(len(frames), 16)
        self.assertTrue(summary.reduction_digest)

    def test_decision_dict_roundtrip_is_stable(self) -> None:
        lot = generate_gel_fouled_lot(seed=7, count=12, fouled_housing_ids=("H-04",))
        cutoff = max(f.cip_cycle_ts for f in lot)
        decision, _, _ = admit_telemetry(lot, cutoff, alarmed_housing_ids=("H-04",))
        restored = HousingBatchDecision.from_dict(decision.to_dict())
        self.assertEqual(restored.action, decision.action)
        self.assertEqual(restored.excluded_housing_ids, decision.excluded_housing_ids)
        self.assertEqual(restored.reason_codes, decision.reason_codes)
        self.assertEqual(restored.policy.to_dict(), decision.policy.to_dict())
        self.assertEqual(len(restored.verdicts), len(decision.verdicts))

    def test_normalize_alarm_ids_deterministic_and_cleaned(self) -> None:
        self.assertEqual(
            normalize_alarm_ids(["H-02", " H-01 ", "H-02", ""]),
            ("H-01", "H-02"),
        )
        self.assertEqual(normalize_alarm_ids(None), ())
        self.assertEqual(normalize_alarm_ids(()), ())

    def test_controller_accepts_explicit_summary(self) -> None:
        lot = generate_gel_fouled_lot(seed=8, count=12)
        cutoff = max(f.cip_cycle_ts for f in lot)
        from whey_uf_flux_batch.permeate_lot_slice.service import PermeateLotSlicer
        from whey_uf_flux_batch.flux_decay_norm.service import FluxDecayNormalizer
        from whey_uf_flux_batch.module_shard_merge.service import ModuleShardMerger

        sliced = PermeateLotSlicer(4).slice_lot(lot, cutoff)
        profile = FluxDecayNormalizer().fit_profile(sliced.frames, 0)
        scaled = FluxDecayNormalizer().transform_frames(sliced.frames, profile=profile)
        summary = ModuleShardMerger().reduce_samples(scaled, (0.0, 0.0, 0.0, 0.0), 0.0, 0)
        decision = HousingAdmissionController(AdmissionPolicy()).evaluate(
            sliced.frames, summary, ("H-04",)
        )
        self.assertEqual(decision.excluded_housing_ids, ("H-04",))


if __name__ == "__main__":
    unittest.main()
