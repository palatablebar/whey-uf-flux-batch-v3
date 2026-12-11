"""Unit tests for flux_parity_audit six-mode parity, fault replay, and benchmarks."""

from __future__ import annotations

import unittest

from whey_uf_flux_batch.flux_parity_audit import (
    FluxParityAuditor,
    generate_synthetic_uf_lot,
)
from whey_uf_flux_batch.pipeline import PipelineConfig, WheyUfFluxPipeline


class TestFluxParityAudit(unittest.TestCase):
    def test_six_mode_parity_exact_match_on_standard_lot(self) -> None:
        auditor = FluxParityAuditor()
        lot = generate_synthetic_uf_lot(count=18, seed=1514)
        cutoff = max(f.cip_cycle_ts for f in lot)
        report = auditor.run_six_mode_parity(lot, cutoff_ts=cutoff, micro_batch_size=3)
        self.assertTrue(report.passed)
        self.assertTrue(report.exact_digest_match)
        self.assertEqual(report.max_abs_diff, 0.0)
        self.assertEqual(len(report.outcomes), 6)

    def test_six_mode_parity_under_high_pressure_offset(self) -> None:
        auditor = FluxParityAuditor()
        lot = generate_synthetic_uf_lot(count=16, seed=42, offset_shift=1e9)
        cutoff = max(f.cip_cycle_ts for f in lot)
        report = auditor.run_six_mode_parity(lot, cutoff_ts=cutoff, micro_batch_size=4)
        self.assertTrue(report.passed)
        self.assertEqual(report.max_abs_diff, 0.0)

    def test_fault_replay_passes_all_invariants(self) -> None:
        auditor = FluxParityAuditor()
        report = auditor.run_fault_replay()
        self.assertTrue(report.passed)
        self.assertTrue(report.six_mode_parity_passed)
        self.assertTrue(report.rollback_buffer_discarded)
        self.assertTrue(report.stale_revision_rejected)
        self.assertTrue(report.withdrawal_retraction_exact)
        self.assertTrue(report.idempotency_verified)

    def test_benchmark_reports_bounded_linear_memory_profile(self) -> None:
        auditor = FluxParityAuditor()
        report = auditor.run_benchmark(items=80, batches=4)
        self.assertEqual(report.items, 80)
        self.assertGreater(report.throughput_items_per_sec, 0.0)
        self.assertGreaterEqual(report.p95_latency_ms, 0.0)
        self.assertGreater(report.peak_memory_kib, 0.0)
        self.assertLess(report.memory_growth_ratio, 4.0)

    def test_benchmark_rejects_non_positive_arguments(self) -> None:
        auditor = FluxParityAuditor()
        with self.assertRaises(ValueError):
            auditor.run_benchmark(items=0, batches=4)
        with self.assertRaises(ValueError):
            auditor.run_benchmark(items=10, batches=0)

    def test_pipeline_end_to_end_rollback_fences_all_downstream_modules(self) -> None:
        pipe = WheyUfFluxPipeline(PipelineConfig(db_path=":memory:"))
        try:
            lot = generate_synthetic_uf_lot(count=16, seed=77)
            cutoff = max(f.cip_cycle_ts for f in lot)
            pipe.commit_lot("b1", lot[:8], cutoff, expected_revision=0, cip_stage=0)
            state_r1 = pipe.state_snapshot()
            pipe.commit_lot("b2", lot[8:], cutoff, expected_revision=1, cip_stage=1)
            pipe.stage_micro_batch(lot[:4], cutoff)
            self.assertEqual(pipe.state_snapshot()["staged_batches"], 1)

            rb = pipe.rollback(target_revision=1, reason="integrity_fail")
            self.assertEqual(rb["fence_revision"], 3)
            self.assertEqual(rb["dropped_staged_batches"], 1)

            after = pipe.state_snapshot()
            self.assertEqual(after["staged_batches"], 0)
            self.assertEqual(
                after["scheduler"]["active_weights"],
                state_r1["scheduler"]["active_weights"],
            )
            self.assertEqual(
                after["scale_profile"]["means"],
                state_r1["scale_profile"]["means"],
            )
            self.assertEqual(
                after["drift_gate"]["baseline_severity"],
                state_r1["drift_gate"]["baseline_severity"],
            )
        finally:
            pipe.close()

    def test_pipeline_withdrawal_updates_ledger_and_revision(self) -> None:
        pipe = WheyUfFluxPipeline(PipelineConfig(db_path=":memory:"))
        try:
            lot = generate_synthetic_uf_lot(count=12, seed=88)
            cutoff = max(f.cip_cycle_ts for f in lot)
            pipe.commit_lot("b-wd", lot, cutoff, expected_revision=0)
            wd = pipe.withdraw_housing("wd-h02", "b-wd", "H-02", expected_revision=1)
            self.assertEqual(wd["revision_id"], 2)
            self.assertNotEqual(wd["before_digest"], wd["after_digest"])
            self.assertEqual(pipe.state_snapshot()["ledger"]["withdrawn_modules"], 1)
        finally:
            pipe.close()


if __name__ == "__main__":
    unittest.main()
