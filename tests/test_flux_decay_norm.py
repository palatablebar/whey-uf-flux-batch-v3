"""Unit tests for flux_decay_norm shift invariance, exact merges, and edge guards."""

from __future__ import annotations

import math
import unittest

from whey_uf_flux_batch.flux_decay_norm import (
    FluxDecayNormalizer,
    HousingScaleProfile,
    merge_scale_profiles,
)
from whey_uf_flux_batch.permeate_lot_slice import PermeateFrame


def _frame(tick: int, tmp: float, vel: float, solids: float, temp: float, pad: bool = False) -> PermeateFrame:
    return PermeateFrame(
        skid_bank="SKID-A",
        housing_id=f"H-0{(tick % 3) + 1}",
        tick_id=tick,
        cip_cycle_ts=1000 + tick,
        tmp_bar=tmp,
        crossflow_ms=vel,
        protein_solids_pct=solids,
        feed_temp_c=temp,
        flux_decay_lmh=1.25,
        is_flush_pad=pad,
    )


class TestFluxDecayNorm(unittest.TestCase):
    def test_large_constant_offset_shift_invariance(self) -> None:
        norm = FluxDecayNormalizer()
        base = [
            _frame(1, 2.0, 0.5, 10.0, 20.0),
            _frame(2, 3.0, 0.7, 14.0, 25.0),
            _frame(3, 4.0, 0.9, 18.0, 30.0),
        ]
        shifted = [
            _frame(1, 1e9 + 2.0, 0.5, 10.0, 1e8 + 20.0),
            _frame(2, 1e9 + 3.0, 0.7, 14.0, 1e8 + 25.0),
            _frame(3, 1e9 + 4.0, 0.9, 18.0, 1e8 + 30.0),
        ]
        p_base = norm.fit_profile(base, membrane_revision=0)
        p_shift = norm.fit_profile(shifted, membrane_revision=0)
        self.assertEqual(p_base.stds, p_shift.stds)
        s_base = norm.transform_frames(base, p_base)
        s_shift = norm.transform_frames(shifted, p_shift)
        for a, b in zip(s_base, s_shift, strict=True):
            self.assertEqual(a.scaled_features, b.scaled_features)

    def test_associative_profile_merge_matches_full_batch(self) -> None:
        norm = FluxDecayNormalizer()
        frames = [
            _frame(i, 2.1 + 0.3 * i, 0.4 + 0.05 * i, 8.0 + 1.1 * i, 15.0 + 2.0 * i)
            for i in range(9)
        ]
        full_prof = norm.fit_profile(frames, membrane_revision=1)
        merged = HousingScaleProfile.empty(membrane_revision=1)
        for idx in range(0, len(frames), 3):
            part = norm.fit_profile(frames[idx : idx + 3], membrane_revision=1)
            merged = merge_scale_profiles(merged, part, membrane_revision=1)
        self.assertEqual(full_prof.means, merged.means)
        self.assertEqual(full_prof.stds, merged.stds)
        self.assertEqual(full_prof.channels, merged.channels)

    def test_zero_variance_channel_guarded_without_nan(self) -> None:
        norm = FluxDecayNormalizer()
        frames = [
            _frame(1, 3.0, 0.6, 12.0, 22.0),
            _frame(2, 3.0, 0.8, 12.0, 26.0),
            _frame(3, 3.0, 1.0, 12.0, 30.0),
        ]
        prof = norm.fit_profile(frames, membrane_revision=0)
        self.assertIn("tmp_bar", prof.zero_variance_channels)
        self.assertIn("protein_solids_pct", prof.zero_variance_channels)
        self.assertEqual(prof.stds[0], 1.0)
        scaled = norm.transform_frames(frames, prof)
        for sample in scaled:
            self.assertEqual(sample.scaled_features[0], 0.0)
            self.assertEqual(sample.scaled_features[2], 0.0)
            self.assertTrue(all(math.isfinite(v) for v in sample.scaled_features))

    def test_empty_housing_batch_returns_safe_profile(self) -> None:
        norm = FluxDecayNormalizer()
        prof = norm.fit_profile([], membrane_revision=2)
        self.assertEqual(prof.membrane_revision, 2)
        self.assertEqual(prof.means, (0.0, 0.0, 0.0, 0.0))
        self.assertEqual(prof.stds, (1.0, 1.0, 1.0, 1.0))
        self.assertEqual(norm.transform_frames([], prof), ())

    def test_padding_rows_ignored_during_fit_and_transform(self) -> None:
        norm = FluxDecayNormalizer()
        valid = [_frame(1, 2.0, 0.5, 10.0, 20.0), _frame(2, 4.0, 0.9, 16.0, 28.0)]
        padded = [*valid, _frame(3, 99999.0, 99999.0, 99999.0, 99999.0, pad=True)]
        p1 = norm.fit_profile(valid, membrane_revision=0)
        p2 = norm.fit_profile(padded, membrane_revision=0)
        self.assertEqual(p1, p2)
        self.assertEqual(len(norm.transform_frames(padded, p2)), 2)

    def test_profile_serialization_and_restore_roundtrip(self) -> None:
        norm = FluxDecayNormalizer()
        frames = [_frame(1, 2.2, 0.5, 11.0, 19.0), _frame(2, 3.8, 0.9, 17.0, 31.0)]
        prof = norm.update_profile(frames, membrane_revision=3)
        restored = norm.profile_from_dict(prof.to_dict())
        self.assertEqual(prof, restored)
        empty = HousingScaleProfile.empty(membrane_revision=0)
        norm.restore_profile(empty)
        self.assertEqual(norm.active_profile.membrane_revision, 0)

    def test_single_sample_profile_yields_zero_centered_output(self) -> None:
        norm = FluxDecayNormalizer()
        single = [_frame(1, 2.75, 0.65, 13.5, 25.0)]
        prof = norm.fit_profile(single, membrane_revision=0)
        scaled = norm.transform_frames(single, prof)
        self.assertEqual(scaled[0].scaled_features, (0.0, 0.0, 0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
