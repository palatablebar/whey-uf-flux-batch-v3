"""Six-mode numerical parity, fault-replay fencing, and tracemalloc benchmark service."""

from __future__ import annotations

import math
import random
import time
import tracemalloc
from typing import Iterable

from whey_uf_flux_batch.flux_decay_norm.contracts import HousingScaleProfile
from whey_uf_flux_batch.flux_decay_norm.service import FluxDecayNormalizer, merge_scale_profiles
from whey_uf_flux_batch.fouling_grad_sched.contracts import SchedulerConfig, StaleRevisionError
from whey_uf_flux_batch.fouling_grad_sched.service import FoulingGradScheduler
from whey_uf_flux_batch.gel_layer_gate.contracts import GateConfig, GateRevisionError
from whey_uf_flux_batch.gel_layer_gate.service import GelLayerDriftGate
from whey_uf_flux_batch.membrane_wal_store.contracts import (
    IdempotencyConflictError,
    RevisionConflictError,
)
from whey_uf_flux_batch.membrane_wal_store.service import MembraneWalStore
from whey_uf_flux_batch.module_shard_merge.service import (
    ModuleShardMerger,
    apply_housing_retraction,
    merge_summaries,
)
from whey_uf_flux_batch.permeate_lot_slice.contracts import PermeateFrame
from whey_uf_flux_batch.permeate_lot_slice.service import PermeateLotSlicer

from .contracts import BenchmarkReport, FaultReplayReport, ModeOutcome, SixModeParityReport


def generate_synthetic_uf_lot(
    count: int = 24,
    seed: int = 1514,
    base_ts: int = 1_700_000_000,
    offset_shift: float = 0.0,
) -> tuple[PermeateFrame, ...]:
    """Generate deterministic whey protein UF membrane telemetry frames."""
    rng = random.Random(seed)
    skids, housings = ("SKID-A", "SKID-B"), ("H-01", "H-02", "H-03", "H-04")
    frames: list[PermeateFrame] = []
    for idx in range(count):
        tmp = round(2.2 + rng.uniform(0.0, 1.8), 4) + offset_shift
        vel = round(0.45 + rng.uniform(0.0, 0.65), 4)
        solids = round(8.0 + rng.uniform(0.0, 14.0), 4)
        temp = round(14.0 + rng.uniform(0.0, 32.0), 4)
        decay = round(0.35 * (tmp - offset_shift) - 0.55 * vel + 0.08 * solids + 0.015 * temp, 5)
        frames.append(
            PermeateFrame(
                skids[idx % 2], housings[idx % 4], idx, base_ts + idx * 10,
                tmp, vel, solids, temp, decay, False, round(0.85 + 0.1 * (idx % 4), 2),
            )
        )
    return tuple(frames)


def _run_chunked_mode(
    mode_name: str,
    chunks: tuple[tuple[PermeateFrame, ...], ...],
    cutoff_ts: int,
    num_shards: int,
) -> ModeOutcome:
    slicer = PermeateLotSlicer(num_shards=num_shards)
    norm, merger = FluxDecayNormalizer(), ModuleShardMerger()
    sched, gate = FoulingGradScheduler(SchedulerConfig()), GelLayerDriftGate(GateConfig())
    clean_chunks: list[tuple[PermeateFrame, ...]] = []
    merged_prof = HousingScaleProfile.empty(membrane_revision=0)
    for chunk in chunks:
        sliced = slicer.slice_lot(chunk, cutoff_ts=cutoff_ts)
        if not sliced.frames:
            continue
        clean_chunks.append(sliced.frames)
        merged_prof = merge_scale_profiles(merged_prof, norm.fit_profile(sliced.frames, 0), 0)
    norm.restore_profile(merged_prof)
    snap = sched.snapshot()
    partials = []
    for frames in clean_chunks:
        summary = merger.reduce_samples(
            norm.transform_frames(frames, profile=merged_prof),
            snap.active_weights, snap.active_bias, 0,
        )
        partials.append(summary)
        sched.stage_summary(summary)
    combined = merge_summaries(partials, membrane_revision=0)
    step = sched.commit_step(next_revision=1, cip_stage=1)
    decision = gate.evaluate_summary(combined, next_revision=1)
    return ModeOutcome(
        mode_name, combined.reduction_digest, combined.sample_count,
        step.snapshot.active_weights, step.snapshot.polyak_weights,
        step.snapshot.active_bias, decision.weighted_severity,
    )


def _outcome_max_diff(a: ModeOutcome, b: ModeOutcome) -> float:
    diffs = [abs(a.active_bias - b.active_bias), abs(a.weighted_severity - b.weighted_severity)]
    diffs.extend(abs(x - y) for x, y in zip(a.active_weights, b.active_weights, strict=True))
    diffs.extend(abs(x - y) for x, y in zip(a.polyak_weights, b.polyak_weights, strict=True))
    return max(diffs)


class FluxParityAuditor:
    """Runs six-mode parity checks, fault-replay suites, and memory-bounded benchmarks."""

    def run_six_mode_parity(
        self,
        raw_frames: Iterable[PermeateFrame],
        cutoff_ts: int,
        micro_batch_size: int = 3,
        num_shards: int = 4,
    ) -> SixModeParityReport:
        """Verify bit-exact equivalence across single, micro, full, shuffled, sharded, padded."""
        frame_tuple = tuple(raw_frames)
        slicer = PermeateLotSlicer(num_shards=num_shards)
        shuffled = list(frame_tuple)
        random.Random(2026).shuffle(shuffled)
        padded: list[PermeateFrame] = []
        for idx, frame in enumerate(frame_tuple):
            padded.append(frame)
            if idx % 2 == 0:
                padded.append(
                    PermeateFrame("PAD", "PAD-0", 999_000 + idx, cutoff_ts,
                                  math.nan, 9999.0, -500.0, math.inf, 999.0, True, 0.0)
                )
        mode_specs = (
            ("single", tuple((f,) for f in frame_tuple)),
            ("micro", slicer.slice_micro_batches(frame_tuple, micro_batch_size)),
            ("full", (frame_tuple,)),
            ("shuffled", slicer.slice_micro_batches(tuple(shuffled), micro_batch_size)),
            ("sharded", tuple(s.frames for s in slicer.partition_shards(frame_tuple) if s.frames)),
            ("padded", slicer.slice_micro_batches(tuple(padded), micro_batch_size + 1)),
        )
        outcomes = tuple(_run_chunked_mode(m, ch, cutoff_ts, num_shards) for m, ch in mode_specs)
        ref = outcomes[0]
        exact_digest = all(o.reduction_digest == ref.reduction_digest for o in outcomes[1:])
        max_diff = max(_outcome_max_diff(ref, o) for o in outcomes[1:])
        return SixModeParityReport(exact_digest and max_diff == 0.0, exact_digest, max_diff, ref.reduction_digest, outcomes)

    def run_fault_replay(self) -> FaultReplayReport:
        """Execute parity, rollback fencing, late housing withdrawal, and idempotency checks."""
        lot = generate_synthetic_uf_lot(count=20, seed=1514, offset_shift=1e7)
        cutoff = max(f.cip_cycle_ts for f in lot)
        parity = self.run_six_mode_parity(lot, cutoff_ts=cutoff)
        slicer, norm, merger = PermeateLotSlicer(4), FluxDecayNormalizer(), ModuleShardMerger()
        sched, gate = FoulingGradScheduler(SchedulerConfig()), GelLayerDriftGate(GateConfig())
        store = MembraneWalStore(
            ":memory:", sched.snapshot().to_dict(), norm.active_profile.to_dict(), gate.snapshot().to_dict()
        )
        try:
            s1 = slicer.slice_lot(lot[:10], cutoff)
            p1 = norm.update_profile(s1.frames, 0)
            sum1 = merger.reduce_samples(norm.transform_frames(s1.frames, p1), sched.snapshot().active_weights, 0.0, 0)
            sched.stage_summary(sum1)
            st1 = sched.commit_step(1, cip_stage=1)
            gate.evaluate_summary(sum1, 1)
            r1 = store.commit_batch("lot-fault-1", 0, s1.payload_digest, sum1.sample_count, sum1.to_dict(), st1.snapshot.to_dict(), p1.to_dict(), gate.snapshot().to_dict(), cutoff)
            r2 = store.commit_batch("lot-fault-1", 0, s1.payload_digest, sum1.sample_count, sum1.to_dict(), st1.snapshot.to_dict(), p1.to_dict(), gate.snapshot().to_dict(), cutoff)
            conflict_ok = False
            try:
                store.commit_batch("lot-fault-1", 1, "bad-digest", 1, {}, {}, {}, {}, cutoff)
            except IdempotencyConflictError:
                conflict_ok = True
            idempotency_ok = (not r1.replayed) and r2.replayed and conflict_ok

            s2 = slicer.slice_lot(lot[10:], cutoff)
            sum2 = merger.reduce_samples(norm.transform_frames(s2.frames, norm.fit_profile(s2.frames, 1)), sched.snapshot().active_weights, sched.snapshot().active_bias, 1)
            sched.stage_summary(sum2)
            rb = store.rollback_to_revision(0, "fault_replay", cutoff)
            dropped = sched.rollback_to(sched.snapshot().from_dict(rb.restored_snapshot.scheduler_state), rb.fence_revision)
            norm.restore_profile(norm.profile_from_dict(rb.restored_snapshot.profile_state))
            gate.restore_baseline(gate.snapshot().from_dict(rb.restored_snapshot.drift_state), rb.fence_revision)
            buffer_discarded = dropped == 1 and sched.staged_buffer().is_empty()

            stale_rejected = True
            for fn in (
                lambda: sched.stage_summary(sum2),
                lambda: gate.evaluate_summary(sum2, rb.fence_revision + 1),
                lambda: store.commit_batch("stale", 1, "abc", 1, {}, {}, {}, {}, cutoff),
            ):
                try:
                    fn()
                    stale_rejected = False
                except (StaleRevisionError, GateRevisionError, RevisionConflictError):
                    pass

            clean_all = norm.transform_frames(s1.frames, norm.fit_profile(s1.frames, 0))
            full_sum = merger.reduce_samples(clean_all, (0.0, 0.0, 0.0, 0.0), 0.0, 0)
            target_hp = full_sum.housing_partials[-1]
            retracted, _ = apply_housing_retraction(full_sum, target_hp)
            baseline = merger.reduce_samples([x for x in clean_all if x.housing_id != target_hp.housing_id], (0.0, 0.0, 0.0, 0.0), 0.0, 0)
            retraction_exact = retracted.reduction_digest == baseline.reduction_digest
        finally:
            store.close()
        ok = all((parity.passed, buffer_discarded, stale_rejected, retraction_exact, idempotency_ok))
        return FaultReplayReport(
            ok, parity.passed, buffer_discarded, stale_rejected, retraction_exact, idempotency_ok,
            {"parity_digest": parity.reference_digest, "parity_max_abs_diff": parity.max_abs_diff, "fence_revision": rb.fence_revision},
        )

    def run_membrane_checks(
        self,
        iterations: int = 1000,
        micro_batch_size: int = 3,
        lot_size: int = 12,
    ):
        """Run the thousand-check membrane inspection sweep via the dedicated inspector."""
        from whey_uf_flux_batch.membrane_inspection.service import MembraneInspector

        return MembraneInspector().run_checks(
            iterations=iterations,
            micro_batch_size=micro_batch_size,
            lot_size=lot_size,
        )

    def run_benchmark(self, items: int = 240, batches: int = 8) -> BenchmarkReport:
        """Benchmark throughput, P95 batch latency, and tracemalloc O(N) peak heap."""
        if items <= 0 or batches <= 0:
            raise ValueError("items and batches must be positive")

        def _measure(n_items: int) -> tuple[float, list[float], float]:
            lot = generate_synthetic_uf_lot(count=n_items, seed=9001)
            cutoff = max(f.cip_cycle_ts for f in lot)
            slicer, norm, merger, sched = PermeateLotSlicer(4), FluxDecayNormalizer(), ModuleShardMerger(), FoulingGradScheduler()
            tracemalloc.start()
            t0, lats, rev = time.perf_counter(), [], 0
            for chunk in slicer.slice_micro_batches(lot, max(1, (n_items + batches - 1) // batches)):
                bt0 = time.perf_counter()
                sl = slicer.slice_lot(chunk, cutoff)
                prof = norm.update_profile(sl.frames, rev)
                summ = merger.reduce_samples(norm.transform_frames(sl.frames, prof), sched.snapshot().active_weights, sched.snapshot().active_bias, rev)
                sched.stage_summary(summ)
                sched.commit_step(rev + 1)
                rev += 1
                lats.append((time.perf_counter() - bt0) * 1000.0)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            _, peak_b = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            return (elapsed_ms, lats, peak_b / 1024.0)

        elapsed_ms, lats, peak_kib = _measure(items)
        _, _, peak_2n = _measure(items * 2)
        s_lats = sorted(lats)
        p95 = s_lats[min(len(s_lats) - 1, max(0, math.ceil(0.95 * len(s_lats)) - 1))]
        return BenchmarkReport(
            items, batches, elapsed_ms, items / max(elapsed_ms / 1000.0, 1e-9),
            p95, peak_kib, peak_2n, peak_2n / max(peak_kib, 1e-6),
        )
