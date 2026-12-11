"""Unit tests for fouling_grad_sched Polyak updates, clipping, and rollback fencing."""

from __future__ import annotations

import unittest

from whey_uf_flux_batch.fouling_grad_sched import (
    FoulingGradScheduler,
    SchedulerConfig,
    StaleRevisionError,
    clip_gradient_vector,
    compute_cip_learning_rate,
)
from whey_uf_flux_batch.module_shard_merge import (
    MICRO_FLUX_SCALE,
    HousingPartialSum,
    MergedFluxSummary,
)


def _summary(
    rev: int,
    grad_w: tuple[float, float, float, float],
    grad_b: float,
    weight: float = 2.0,
    samples: int = 2,
) -> MergedFluxSummary:
    w_u = int(round(weight * MICRO_FLUX_SCALE))
    gw_u = tuple(int(round(g * weight * MICRO_FLUX_SCALE)) for g in grad_w)
    gb_u = int(round(grad_b * weight * MICRO_FLUX_SCALE))
    hp = HousingPartialSum(
        housing_id="H-01",
        sample_count=samples,
        weight_units=w_u,
        weighted_target_units=0,
        feature_sum_units=(0, 0, 0, 0),
        grad_weight_units=gw_u,  # type: ignore[arg-type]
        grad_bias_units=gb_u,
        squared_error_units=0,
        severity_sum_units=0,
    )
    return MergedFluxSummary(
        membrane_revision=rev,
        sample_count=samples,
        weight_units=w_u,
        weighted_target_units=0,
        feature_sum_units=(0, 0, 0, 0),
        grad_weight_units=gw_u,  # type: ignore[arg-type]
        grad_bias_units=gb_u,
        squared_error_units=0,
        housing_partials=(hp,),
        reduction_digest="test-digest",
    )


class TestFoulingGradSched(unittest.TestCase):
    def test_cip_learning_rate_decays_monotonically(self) -> None:
        lr0 = compute_cip_learning_rate(0.1, 0.2, 0)
        lr2 = compute_cip_learning_rate(0.1, 0.2, 2)
        lr5 = compute_cip_learning_rate(0.1, 0.2, 5)
        self.assertGreater(lr0, lr2)
        self.assertGreater(lr2, lr5)
        self.assertAlmostEqual(lr5, 0.05)

    def test_gradient_norm_clipping_caps_extreme_gradients(self) -> None:
        cw, cb, raw_norm, clip_norm, was_clipped = clip_gradient_vector(
            (30.0, 40.0, 0.0, 0.0), 0.0, max_norm=5.0
        )
        self.assertTrue(was_clipped)
        self.assertAlmostEqual(raw_norm, 50.0)
        self.assertAlmostEqual(clip_norm, 5.0)
        self.assertAlmostEqual(cw[0], 3.0)
        self.assertAlmostEqual(cw[1], 4.0)
        self.assertEqual(cb, 0.0)

    def test_staged_micro_batches_equal_single_combined_step(self) -> None:
        cfg = SchedulerConfig(base_learning_rate=0.05, max_grad_norm=10.0, polyak_window=8)
        sched_a = FoulingGradScheduler(cfg)
        sched_b = FoulingGradScheduler(cfg)

        s1 = _summary(0, (0.4, -0.2, 0.1, 0.3), -0.5, weight=2.0, samples=2)
        s2 = _summary(0, (0.8, 0.2, 0.5, -0.1), 0.1, weight=2.0, samples=2)
        sched_a.stage_summary(s1)
        sched_a.stage_summary(s2)
        res_a = sched_a.commit_step(next_revision=1, cip_stage=1)

        combined = _summary(0, (0.6, 0.0, 0.3, 0.1), -0.2, weight=4.0, samples=4)
        sched_b.stage_summary(combined)
        res_b = sched_b.commit_step(next_revision=1, cip_stage=1)

        self.assertEqual(res_a.snapshot.active_weights, res_b.snapshot.active_weights)
        self.assertEqual(res_a.snapshot.polyak_weights, res_b.snapshot.polyak_weights)
        self.assertEqual(res_a.snapshot.active_bias, res_b.snapshot.active_bias)

    def test_polyak_averaging_tracks_running_weight_mean(self) -> None:
        sched = FoulingGradScheduler(
            SchedulerConfig(base_learning_rate=0.1, cip_decay_rate=0.0, max_grad_norm=10.0)
        )
        sched.stage_summary(_summary(0, (-1.0, 0.0, 0.0, 0.0), 0.0))
        r1 = sched.commit_step(next_revision=1)
        sched.stage_summary(_summary(1, (-1.0, 0.0, 0.0, 0.0), 0.0))
        r2 = sched.commit_step(next_revision=2)
        self.assertAlmostEqual(r1.snapshot.active_weights[0], 0.1)
        self.assertAlmostEqual(r2.snapshot.active_weights[0], 0.2)
        self.assertAlmostEqual(r2.snapshot.polyak_weights[0], 0.15)

    def test_stale_revision_summary_raises_error(self) -> None:
        sched = FoulingGradScheduler()
        sched.stage_summary(_summary(0, (0.1, 0.0, 0.0, 0.0), 0.0))
        sched.commit_step(next_revision=1)
        with self.assertRaises(StaleRevisionError):
            sched.stage_summary(_summary(0, (0.2, 0.0, 0.0, 0.0), 0.0))

    def test_rollback_discards_uncommitted_staged_buffer_and_fences_revision(self) -> None:
        sched = FoulingGradScheduler()
        snap0 = sched.snapshot()
        sched.stage_summary(_summary(0, (0.5, 0.0, 0.0, 0.0), 0.0))
        sched.commit_step(next_revision=1)
        sched.stage_summary(_summary(1, (9.0, 9.0, 9.0, 9.0), 9.0))
        self.assertFalse(sched.staged_buffer().is_empty())

        dropped = sched.rollback_to(snap0, fence_revision=2)
        self.assertEqual(dropped, 1)
        self.assertTrue(sched.staged_buffer().is_empty())
        self.assertEqual(sched.membrane_revision, 2)
        self.assertEqual(sched.snapshot().active_weights, (0.0, 0.0, 0.0, 0.0))
        with self.assertRaises(StaleRevisionError):
            sched.stage_summary(_summary(1, (0.1, 0.0, 0.0, 0.0), 0.0))

    def test_empty_staged_commit_advances_revision_safely(self) -> None:
        sched = FoulingGradScheduler()
        receipt = sched.commit_step(next_revision=1)
        self.assertEqual(receipt.samples_consumed, 0)
        self.assertEqual(receipt.to_revision, 1)
        self.assertEqual(receipt.step_count, 0)


if __name__ == "__main__":
    unittest.main()
