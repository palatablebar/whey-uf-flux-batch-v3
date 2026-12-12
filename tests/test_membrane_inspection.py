"""Tests for the thousand-check membrane inspection, CLI/HTTP surface, and pipeline admission."""

from __future__ import annotations

import json
import unittest

from whey_uf_flux_batch.cli import run_cli
from whey_uf_flux_batch.flux_parity_audit import FluxParityAuditor
from whey_uf_flux_batch.housing_admission import AdmissionPolicy
from whey_uf_flux_batch.http_api import MembraneApiDispatcher
from whey_uf_flux_batch.membrane_inspection import (
    MembraneInspector,
    canonical_full_vs_chunked,
    generate_adversarial_parity_lot,
    generate_gel_fouled_lot,
)
from whey_uf_flux_batch.pipeline import PipelineConfig, WheyUfFluxPipeline


class TestGeneratorsAndParity(unittest.TestCase):
    def test_fouled_lot_has_flux_collapse_and_pressure_rise(self) -> None:
        lot = generate_gel_fouled_lot(seed=11, count=16, fouled_housing_ids=("H-04",))
        fouled = [f for f in lot if f.housing_id == "H-04"]
        good = [f for f in lot if f.housing_id != "H-04"]
        self.assertTrue(fouled)
        self.assertGreater(min(f.flux_decay_lmh for f in fouled), max(f.flux_decay_lmh for f in good) + 3.0)
        self.assertGreater(min(f.tmp_bar for f in fouled), max(f.tmp_bar for f in good) + 1.0)

    def test_constant_temperature_huge_offset_chunk_equivalence_is_bit_exact(self) -> None:
        lot = generate_adversarial_parity_lot(seed=12, count=24, tmp_offset=1e9)
        self.assertTrue(all(f.feed_temp_c == 25.0 for f in lot))
        self.assertGreater(min(f.tmp_bar for f in lot), 1e9)
        cutoff = max(f.cip_cycle_ts for f in lot)
        result = canonical_full_vs_chunked(lot, cutoff, micro_batch_size=3)
        self.assertTrue(result.digest_equal)
        self.assertTrue(result.weights_exact_equal)
        self.assertEqual(result.max_abs_weight_diff, 0.0)

    def test_chunk_equivalence_holds_for_fouled_lot_and_small_partitions(self) -> None:
        lot = generate_gel_fouled_lot(seed=13, count=16)
        cutoff = max(f.cip_cycle_ts for f in lot)
        for mbs in (1, 2, 4, 7):
            result = canonical_full_vs_chunked(lot, cutoff, micro_batch_size=mbs)
            self.assertTrue(result.digest_equal, msg=f"mbs={mbs} digest")
            self.assertEqual(result.max_abs_weight_diff, 0.0, msg=f"mbs={mbs} diff")

    def test_inspect_lot_once_matches_scenario_adjudication(self) -> None:
        inspector = MembraneInspector()
        lot = generate_gel_fouled_lot(seed=14, count=12)
        cutoff = max(f.cip_cycle_ts for f in lot)
        decision, parity = inspector.inspect_lot_once(
            lot, cutoff, alarmed_housing_ids=("H-04",), micro_batch_size=3
        )
        self.assertEqual(decision.action, "continue")
        self.assertEqual(decision.excluded_housing_ids, ("H-04",))
        self.assertTrue(parity.digest_equal)
        self.assertEqual(parity.max_abs_weight_diff, 0.0)


class TestThousandCheckSweep(unittest.TestCase):
    def test_small_sweep_reports_all_checks_and_bounded_memory(self) -> None:
        report = MembraneInspector().run_checks(iterations=24)
        self.assertTrue(report.passed)
        self.assertEqual(report.checks_passed, 24)
        self.assertEqual(report.checks_failed, 0)
        self.assertEqual(report.failures, ())
        self.assertEqual(report.max_abs_diff, 0.0)
        self.assertGreater(report.peak_memory_kib, 0.0)
        self.assertGreater(report.checks_per_sec, 0.0)
        self.assertTrue(report.rollback_reconciled)
        self.assertTrue(report.pipeline_chunk_parity_passed)
        self.assertTrue(report.adversarial_const_temp_offset_passed)
        # 24 iterations -> each scenario exactly 6 times.
        self.assertEqual((report.continue_decisions, report.stop_decisions), (18, 6))

    def test_thousand_checks_keep_time_and_peak_memory_at_existing_levels(self) -> None:
        report = MembraneInspector().run_checks(iterations=1000)
        self.assertTrue(report.passed, msg=report.failures)
        self.assertEqual(report.iterations, 1000)
        self.assertEqual(report.checks_passed, 1000)
        self.assertEqual(report.checks_failed, 0)
        self.assertEqual(report.max_abs_diff, 0.0)
        self.assertEqual((report.continue_decisions, report.stop_decisions), (750, 250))
        # Absolute resource ceilings consistent with the stdlib bench profile:
        # ~4s of pure-Python deterministic work and well under 2 MiB traced heap.
        self.assertLess(report.elapsed_ms, 30_000.0)
        self.assertLess(report.peak_memory_kib, 2048.0)
        self.assertTrue(report.rollback_reconciled)
        self.assertTrue(report.pipeline_chunk_parity_passed)
        self.assertTrue(report.adversarial_const_temp_offset_passed)
        for key in (
            "weights_match_clean_baseline",
            "scale_profile_matches_clean_baseline",
            "reconcile_before_rollback",
            "rollback_reconciled",
            "weights_reset_to_genesis",
            "stop_blocked_without_revision",
            "reconcile_after_stop",
            "chunk_parity_adversarial",
            "chunk_parity_with_admission",
        ):
            self.assertTrue(report.details[key], msg=key)

    def test_auditor_delegates_membrane_checks(self) -> None:
        report = FluxParityAuditor().run_membrane_checks(iterations=8)
        self.assertTrue(report.passed)
        self.assertEqual(report.iterations, 8)

    def test_rejects_non_positive_iterations(self) -> None:
        with self.assertRaises(ValueError):
            MembraneInspector().run_checks(iterations=0)


class TestMembraneCheckCliAndHttp(unittest.TestCase):
    def test_cli_membrane_check_subcommand(self) -> None:
        code, payload = run_cli(["membrane-check", "--iterations", "16"])
        self.assertEqual(code, 0)
        self.assertEqual(payload["command"], "membrane-check")
        self.assertTrue(payload["passed"])
        self.assertEqual(payload["checks_passed"], 16)
        self.assertEqual(payload["max_abs_diff"], 0.0)
        self.assertIn("peak_memory_kib", payload)

    def test_cli_membrane_check_underscore_alias(self) -> None:
        code, payload = run_cli(["membrane_check", "--iterations", "4"])
        self.assertEqual(code, 0)
        self.assertTrue(payload["passed"])

    def test_http_admit_check_and_reconcile(self) -> None:
        pipe = WheyUfFluxPipeline(PipelineConfig(db_path=":memory:"))
        try:
            disp = MembraneApiDispatcher(pipe)
            lot = generate_gel_fouled_lot(seed=21, count=16)
            cutoff = max(f.cip_cycle_ts for f in lot)
            admit_body = json.dumps(
                {
                    "cutoff_ts": cutoff,
                    "alarm_housing_ids": ["H-04"],
                    "frames": [f.to_dict() for f in lot],
                }
            ).encode("utf-8")
            status, decision = disp.dispatch("POST", "/api/v1/membranes/admit", admit_body)
            self.assertEqual(status, 200)
            self.assertEqual(decision["action"], "continue")
            self.assertEqual(decision["excluded_housing_ids"], ["H-04"])
            self.assertTrue(decision["basis"])

            check_body = json.dumps({"iterations": 6}).encode("utf-8")
            status_c, report = disp.dispatch(
                "POST", "/api/v1/membranes/membrane-check", check_body
            )
            self.assertEqual(status_c, 200)
            self.assertTrue(report["passed"])

            status_r, reconcile = disp.dispatch("GET", "/api/v1/membranes/reconcile", b"")
            self.assertEqual(status_r, 200)
            self.assertTrue(reconcile["matched"])

            routes_status, routes = disp.dispatch("GET", "/routes")
            self.assertEqual(routes_status, 200)
            paths = {r["path"] for r in routes["routes"]}  # type: ignore[index]
            self.assertIn("/api/v1/membranes/admit", paths)
            self.assertIn("/api/v1/membranes/reconcile", paths)
            self.assertIn("/api/v1/membranes/membrane-check", paths)
        finally:
            pipe.close()


class TestPipelineAdmissionInvariants(unittest.TestCase):
    def test_fouled_housing_excluded_weights_match_clean_only_baseline(self) -> None:
        lot = generate_gel_fouled_lot(seed=31, count=16, fouled_housing_ids=("H-04",))
        cutoff = max(f.cip_cycle_ts for f in lot)
        # The clean reference commits the good frames with MAD screening effectively
        # disabled so its admission set is exactly the three good housings; the
        # fouled pipeline adjudicates the full four-housing lot once and excludes
        # only the alarmed H-04. Both must derive identical official weights.
        permissive = AdmissionPolicy(mad_sigma=1e9)
        fouled_pipe = WheyUfFluxPipeline(PipelineConfig(db_path=":memory:"))
        clean_pipe = WheyUfFluxPipeline(PipelineConfig(db_path=":memory:"))
        try:
            fouled = fouled_pipe.commit_lot(
                "fouled-lot", lot, cutoff, expected_revision=0, cip_stage=1,
                alarm_housing_ids=("H-04",), admission_policy=permissive,
            )
            clean_frames = tuple(f for f in lot if f.housing_id != "H-04")
            clean = clean_pipe.commit_lot(
                "clean-lot", clean_frames, cutoff, expected_revision=0, cip_stage=1,
                admission_policy=permissive,
            )
            self.assertEqual(fouled["admission"]["action"], "continue")
            self.assertEqual(fouled["admission"]["excluded_housing_ids"], ["H-04"])
            self.assertEqual(clean["admission"]["excluded_housing_ids"], [])
            # The fouled housing must not move the official decay weights at all.
            self.assertEqual(fouled["active_weights"], clean["active_weights"])
            self.assertEqual(fouled["polyak_weights"], clean["polyak_weights"])
            fouled_state = fouled_pipe.state_snapshot()
            clean_state = clean_pipe.state_snapshot()
            self.assertEqual(
                fouled_state["scale_profile"]["means"], clean_state["scale_profile"]["means"]
            )
            self.assertEqual(
                fouled_state["scale_profile"]["stds"], clean_state["scale_profile"]["stds"]
            )
            self.assertTrue(fouled_pipe.reconcile()["matched"])
        finally:
            fouled_pipe.close()
            clean_pipe.close()

    def test_stop_decision_advances_no_revision_and_is_idempotent(self) -> None:
        pipe = WheyUfFluxPipeline(PipelineConfig(db_path=":memory:"))
        try:
            lot = generate_gel_fouled_lot(
                seed=32, count=12, fouled_housing_ids=("H-02", "H-03", "H-04")
            )
            cutoff = max(f.cip_cycle_ts for f in lot)
            first = pipe.commit_lot(
                "stop-lot", lot, cutoff, expected_revision=0, cip_stage=1,
                alarm_housing_ids=("H-02", "H-03", "H-04"),
            )
            self.assertEqual(first["status"], "BATCH_STOPPED")
            self.assertEqual(first["revision_id"], 0)
            self.assertEqual(pipe.active_revision, 0)
            self.assertEqual(
                pipe.state_snapshot()["scheduler"]["active_weights"], [0.0, 0.0, 0.0, 0.0]
            )
            second = pipe.commit_lot(
                "stop-lot", lot, cutoff, expected_revision=0, cip_stage=1,
                alarm_housing_ids=("H-02", "H-03", "H-04"),
            )
            self.assertTrue(second["replayed"])
            self.assertEqual(second["admission"]["action"], "stop_batch")
            self.assertEqual(pipe.state_snapshot()["ledger"]["admission_records"], 1)
            self.assertTrue(pipe.reconcile()["matched"])
        finally:
            pipe.close()

    def test_rollback_reconciliation_matches_ledger_snapshot(self) -> None:
        pipe = WheyUfFluxPipeline(PipelineConfig(db_path=":memory:"))
        try:
            lot = generate_gel_fouled_lot(seed=33, count=16)
            cutoff = max(f.cip_cycle_ts for f in lot)
            pipe.commit_lot(
                "rb-lot", lot, cutoff, expected_revision=0, cip_stage=1,
                alarm_housing_ids=("H-04",),
            )
            self.assertTrue(pipe.reconcile()["matched"])
            rb = pipe.rollback(target_revision=0, reason="integrity_review")
            self.assertEqual(rb["fence_revision"], 2)
            reconcile = pipe.reconcile()
            self.assertTrue(reconcile["matched"], msg=reconcile["mismatches"])
            state = pipe.state_snapshot()
            self.assertEqual(state["active_revision"], 2)
            self.assertEqual(
                state["scheduler"]["active_weights"], [0.0, 0.0, 0.0, 0.0]
            )
            self.assertEqual(state["ledger"]["rolled_back_batches"], 1)
        finally:
            pipe.close()

    def test_chunked_commit_matches_full_commit_under_adversarial_conditions(self) -> None:
        adv = generate_adversarial_parity_lot(seed=34, count=24, tmp_offset=1e9)
        cutoff = max(f.cip_cycle_ts for f in adv)
        full_pipe = WheyUfFluxPipeline(PipelineConfig(db_path=":memory:"))
        chunk_pipe = WheyUfFluxPipeline(PipelineConfig(db_path=":memory:"))
        try:
            full = full_pipe.commit_lot("adv-full", adv, cutoff, expected_revision=0, cip_stage=1)
            chunk = chunk_pipe.commit_lot_chunked(
                "adv-chunk", adv, cutoff, expected_revision=0, cip_stage=1, micro_batch_size=3
            )
            self.assertEqual(chunk["mode"], "micro")
            self.assertEqual(full["reduction_digest"], chunk["reduction_digest"])
            self.assertEqual(full["active_weights"], chunk["active_weights"])
            self.assertEqual(full["polyak_weights"], chunk["polyak_weights"])
            self.assertEqual(full["admission"], chunk["admission"])
        finally:
            full_pipe.close()
            chunk_pipe.close()

    def test_chunked_commit_with_admission_matches_full_admission_commit(self) -> None:
        lot = generate_gel_fouled_lot(seed=35, count=16, fouled_housing_ids=("H-04",))
        cutoff = max(f.cip_cycle_ts for f in lot)
        full_pipe = WheyUfFluxPipeline(PipelineConfig(db_path=":memory:"))
        chunk_pipe = WheyUfFluxPipeline(PipelineConfig(db_path=":memory:"))
        try:
            common = dict(
                raw_frames=lot, cutoff_ts=cutoff, expected_revision=0, cip_stage=1,
                alarm_housing_ids=("H-04",),
            )
            full = full_pipe.commit_lot("foul-full", **common)
            chunk = chunk_pipe.commit_lot_chunked(
                "foul-chunk", micro_batch_size=4, **common
            )
            self.assertEqual(full["reduction_digest"], chunk["reduction_digest"])
            self.assertEqual(full["active_weights"], chunk["active_weights"])
            self.assertEqual(full["polyak_weights"], chunk["polyak_weights"])
            self.assertEqual(
                full["admission"]["excluded_housing_ids"],
                chunk["admission"]["excluded_housing_ids"],
            )
        finally:
            full_pipe.close()
            chunk_pipe.close()


if __name__ == "__main__":
    unittest.main()
