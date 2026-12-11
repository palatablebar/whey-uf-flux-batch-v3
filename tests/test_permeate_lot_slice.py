"""Unit tests for permeate_lot_slice causal filtering, masking, and sharding."""

from __future__ import annotations

import math
import unittest

from whey_uf_flux_batch.permeate_lot_slice import (
    PermeateFrame,
    PermeateLotSlicer,
    assign_shard_index,
    frame_from_mapping,
)


def _make_frame(
    skid: str = "SKID-A",
    housing: str = "H-01",
    tick: int = 1,
    ts: int = 1000,
    tmp: float = 2.8,
    vel: float = 0.7,
    solids: float = 12.5,
    temp: float = 24.0,
    decay: float = 1.1,
    pad: bool = False,
    weight: float = 1.0,
) -> PermeateFrame:
    return PermeateFrame(
        skid_bank=skid,
        housing_id=housing,
        tick_id=tick,
        cip_cycle_ts=ts,
        tmp_bar=tmp,
        crossflow_ms=vel,
        protein_solids_pct=solids,
        feed_temp_c=temp,
        flux_decay_lmh=decay,
        is_flush_pad=pad,
        housing_weight=weight,
    )


class TestPermeateLotSlice(unittest.TestCase):
    def test_causal_cip_cutoff_excludes_future_cycles(self) -> None:
        slicer = PermeateLotSlicer(num_shards=4)
        frames = [
            _make_frame(tick=1, ts=1000),
            _make_frame(tick=2, ts=1050),
            _make_frame(tick=3, ts=1051),
            _make_frame(tick=4, ts=1200),
        ]
        res = slicer.slice_lot(frames, cutoff_ts=1050)
        self.assertEqual(res.audit.accepted, 2)
        self.assertEqual(res.audit.dropped_future_cip, 2)
        self.assertEqual([f.tick_id for f in res.frames], [1, 2])

    def test_flush_pad_and_nonfinite_rows_rejected(self) -> None:
        slicer = PermeateLotSlicer(num_shards=4)
        frames = [
            _make_frame(tick=1, ts=1000),
            _make_frame(tick=2, ts=1000, pad=True, tmp=math.nan),
            _make_frame(tick=3, ts=1000, tmp=math.nan),
            _make_frame(tick=4, ts=1000, temp=math.inf),
            _make_frame(tick=5, ts=1000, weight=0.0),
            _make_frame(tick=6, ts=1000, weight=-1.5),
        ]
        res = slicer.slice_lot(frames, cutoff_ts=1000)
        self.assertEqual(res.audit.accepted, 1)
        self.assertEqual(res.audit.dropped_flush_pad, 1)
        self.assertEqual(res.audit.dropped_nonfinite, 4)

    def test_canonical_order_and_digest_invariant_to_shuffle(self) -> None:
        slicer = PermeateLotSlicer(num_shards=4)
        ordered = [
            _make_frame(skid="SKID-B", housing="H-02", tick=5),
            _make_frame(skid="SKID-A", housing="H-01", tick=2),
            _make_frame(skid="SKID-A", housing="H-01", tick=1),
            _make_frame(skid="SKID-A", housing="H-03", tick=0),
        ]
        res_a = slicer.slice_lot(ordered, cutoff_ts=2000)
        res_b = slicer.slice_lot(list(reversed(ordered)), cutoff_ts=2000)
        self.assertEqual(res_a.frames, res_b.frames)
        self.assertEqual(res_a.payload_digest, res_b.payload_digest)

    def test_duplicate_canonical_keys_deduplicated(self) -> None:
        slicer = PermeateLotSlicer(num_shards=4)
        f1 = _make_frame(skid="SKID-A", housing="H-01", tick=7)
        res = slicer.slice_lot([f1, f1, _make_frame(tick=8)], cutoff_ts=2000)
        self.assertEqual(res.audit.accepted, 2)
        self.assertEqual(res.audit.dropped_duplicate, 1)

    def test_deterministic_shard_assignment_across_calls(self) -> None:
        idx1 = assign_shard_index("SKID-A", "H-04", 42, 4)
        idx2 = assign_shard_index("SKID-A", "H-04", 42, 4)
        self.assertEqual(idx1, idx2)
        self.assertGreaterEqual(idx1, 0)
        self.assertLess(idx1, 4)
        with self.assertRaises(ValueError):
            assign_shard_index("SKID-A", "H-04", 42, 0)

    def test_invalid_metadata_dropped_cleanly(self) -> None:
        slicer = PermeateLotSlicer(num_shards=3)
        frames = [
            _make_frame(skid="", housing="H-01", tick=1),
            _make_frame(skid="SKID-A", housing="  ", tick=2),
            _make_frame(skid="SKID-A", housing="H-01", tick=-1),
            _make_frame(skid="SKID-A", housing="H-01", tick=3),
        ]
        res = slicer.slice_lot(frames, cutoff_ts=2000)
        self.assertEqual(res.audit.dropped_invalid_meta, 3)
        self.assertEqual(res.audit.accepted, 1)

    def test_frame_from_mapping_and_micro_batch_slicing(self) -> None:
        raw = _make_frame(tick=11).to_dict()
        parsed = frame_from_mapping(raw)
        self.assertEqual(parsed.tick_id, 11)
        slicer = PermeateLotSlicer(num_shards=2)
        batch = tuple(_make_frame(tick=i) for i in range(7))
        chunks = slicer.slice_micro_batches(batch, batch_size=3)
        self.assertEqual([len(c) for c in chunks], [3, 3, 1])


if __name__ == "__main__":
    unittest.main()
