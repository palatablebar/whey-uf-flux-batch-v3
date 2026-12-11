"""Unit tests for module_shard_merge fixed-point integer reduction and retraction."""

from __future__ import annotations

import math
import random
import unittest

from whey_uf_flux_batch.flux_decay_norm import ScaledFluxSample
from whey_uf_flux_batch.module_shard_merge import (
    MICRO_FLUX_SCALE,
    ModuleShardMerger,
    apply_housing_retraction,
    merge_summaries,
    to_micro_flux,
)


def _sample(tick: int, housing: str, rev: int = 0) -> ScaledFluxSample:
    return ScaledFluxSample(
        skid_bank="SKID-A",
        housing_id=housing,
        tick_id=tick,
        cip_cycle_ts=1000 + tick,
        membrane_revision=rev,
        scaled_features=(0.2 * tick - 0.5, -0.1 * tick + 0.3, 0.15 * tick, -0.05 * tick),
        flux_decay_lmh=0.8 + 0.07 * tick,
        housing_weight=1.0 + 0.1 * (tick % 3),
        raw_tmp_bar=2.5 + 0.1 * tick,
        raw_solids_pct=10.0 + 0.5 * tick,
    )


class TestModuleShardMerge(unittest.TestCase):
    def test_fixed_point_scale_and_quantization(self) -> None:
        self.assertEqual(MICRO_FLUX_SCALE, 10**12)
        self.assertEqual(to_micro_flux(1.5), 1_500_000_000_000)
        with self.assertRaises(ValueError):
            to_micro_flux(math.nan)

    def test_exact_equivalence_across_single_micro_full_and_shuffled(self) -> None:
        merger = ModuleShardMerger()
        weights = (0.12, -0.08, 0.05, 0.03)
        bias = 0.25
        samples = [_sample(i, f"H-0{(i % 4) + 1}") for i in range(1, 13)]

        full_sum = merger.reduce_samples(samples, weights, bias, membrane_revision=0)
        single_sums = [
            merger.reduce_samples([s], weights, bias, membrane_revision=0) for s in samples
        ]
        merged_single = merge_summaries(single_sums, membrane_revision=0)

        rng = random.Random(77)
        shuffled = list(samples)
        rng.shuffle(shuffled)
        micro_sums = [
            merger.reduce_samples(shuffled[i : i + 3], weights, bias, membrane_revision=0)
            for i in range(0, len(shuffled), 3)
        ]
        merged_shuffled = merge_summaries(micro_sums, membrane_revision=0)

        self.assertEqual(full_sum.reduction_digest, merged_single.reduction_digest)
        self.assertEqual(full_sum.reduction_digest, merged_shuffled.reduction_digest)
        self.assertEqual(full_sum.grad_weight_units, merged_shuffled.grad_weight_units)
        self.assertEqual(full_sum.grad_bias_units, merged_shuffled.grad_bias_units)

    def test_late_housing_retraction_matches_clean_baseline(self) -> None:
        merger = ModuleShardMerger()
        samples = [_sample(i, f"H-0{(i % 4) + 1}") for i in range(1, 13)]
        full = merger.reduce_samples(samples, (0.1, 0.0, 0.0, 0.0), 0.0, membrane_revision=0)
        target_hp = next(hp for hp in full.housing_partials if hp.housing_id == "H-04")
        retracted, delta = apply_housing_retraction(full, target_hp)

        kept = [s for s in samples if s.housing_id != "H-04"]
        clean = merger.reduce_samples(kept, (0.1, 0.0, 0.0, 0.0), 0.0, membrane_revision=0)
        self.assertEqual(retracted.reduction_digest, clean.reduction_digest)
        self.assertEqual(delta.removed_samples, target_hp.sample_count)
        self.assertNotEqual(delta.before_digest, delta.after_digest)

    def test_retraction_of_unknown_housing_raises_key_error(self) -> None:
        merger = ModuleShardMerger()
        full = merger.reduce_samples([_sample(1, "H-01")], (0.0, 0.0, 0.0, 0.0), 0.0, 0)
        other = merger.reduce_samples([_sample(2, "H-99")], (0.0, 0.0, 0.0, 0.0), 0.0, 0)
        with self.assertRaises(KeyError):
            apply_housing_retraction(full, other.housing_partials[0])

    def test_revision_mismatch_rejected_during_reduce_and_merge(self) -> None:
        merger = ModuleShardMerger()
        with self.assertRaises(ValueError):
            merger.reduce_samples([_sample(1, "H-01", rev=2)], (0.0, 0.0, 0.0, 0.0), 0.0, 1)
        s0 = merger.reduce_samples([_sample(1, "H-01", rev=0)], (0.0, 0.0, 0.0, 0.0), 0.0, 0)
        with self.assertRaises(ValueError):
            merge_summaries([s0], membrane_revision=1)

    def test_empty_sample_reduction_produces_zero_metrics(self) -> None:
        merger = ModuleShardMerger()
        empty = merger.reduce_samples([], (0.0, 0.0, 0.0, 0.0), 0.0, membrane_revision=0)
        self.assertEqual(empty.sample_count, 0)
        self.assertEqual(empty.mean_squared_error(), 0.0)
        self.assertEqual(empty.mean_flux_decay(), 0.0)

    def test_housing_partial_serialization_roundtrip(self) -> None:
        merger = ModuleShardMerger()
        summary = merger.reduce_samples(
            [_sample(1, "H-01"), _sample(2, "H-02")], (0.0, 0.0, 0.0, 0.0), 0.0, 0
        )
        as_dict = summary.to_dict()
        self.assertEqual(as_dict["sample_count"], 2)
        self.assertEqual(len(as_dict["housing_partials"]), 2)


if __name__ == "__main__":
    unittest.main()
