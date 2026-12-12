"""Deterministic thousand-run membrane inspection: admission, parity, and reconciliation.

Every inspection iteration builds a small deterministic gel-fouled or
offset/constant-temperature lot, runs the housing ledger-entry adjudication,
and proves full-batch vs canonical micro-batch numerical equivalence with exact
fixed-point digests and bit-identical scheduler weights. The sweep is
streaming: only counters and capped failure messages survive the loop, so
tracemalloc peak stays at the same O(lot) working-set level as the bundled
``bench`` workflow regardless of iteration count.

A separate single end-to-end scenario drives the real
``WheyUfFluxPipeline`` (SQLite WAL + rollback fence) to verify that fouled
housings never move the official weights and that post-rollback reconciliation
matches the ledger snapshots.
"""

from __future__ import annotations

import random
import time
import tracemalloc
from typing import Sequence

from whey_uf_flux_batch.fouling_grad_sched.contracts import SchedulerConfig
from whey_uf_flux_batch.fouling_grad_sched.service import FoulingGradScheduler
from whey_uf_flux_batch.flux_decay_norm.contracts import HousingScaleProfile
from whey_uf_flux_batch.flux_decay_norm.service import (
    FluxDecayNormalizer,
    merge_scale_profiles,
)
from whey_uf_flux_batch.housing_admission.contracts import AdmissionAction, AdmissionPolicy
from whey_uf_flux_batch.housing_admission.service import (
    ZERO_WEIGHTS,
    HousingAdmissionController,
)
from whey_uf_flux_batch.module_shard_merge.service import (
    ModuleShardMerger,
    merge_summaries,
)
from whey_uf_flux_batch.permeate_lot_slice.contracts import PermeateFrame
from whey_uf_flux_batch.permeate_lot_slice.service import PermeateLotSlicer

from .contracts import ChunkParityResult, MembraneCheckConfig, MembraneCheckReport


def generate_gel_fouled_lot(
    seed: int = 2611,
    count: int = 16,
    fouled_housing_ids: Sequence[str] = ("H-04",),
    n_housings: int = 4,
    base_ts: int = 1_700_000_000,
    constant_temp_c: float | None = None,
    tmp_offset: float = 0.0,
) -> tuple[PermeateFrame, ...]:
    """Generate a deterministic skid lot where selected housings are gel-fouled.

    Fouled housings show the signature described in the incident: permeate
    decay rate collapses (sharply elevated ``flux_decay_lmh``) while
    transmembrane pressure drifts upward from gel-layer resistance.
    """
    rng = random.Random(seed)
    fouled_set = set(fouled_housing_ids)
    frames: list[PermeateFrame] = []
    for i in range(count):
        housing_id = f"H-0{(i % n_housings) + 1}"
        tmp = round(2.2 + rng.uniform(0.0, 1.8), 4) + tmp_offset
        crossflow = round(0.45 + rng.uniform(0.0, 0.65), 4)
        solids = round(8.0 + rng.uniform(0.0, 14.0), 4)
        temp = (
            constant_temp_c
            if constant_temp_c is not None
            else round(14.0 + rng.uniform(0.0, 32.0), 4)
        )
        clean_decay = (
            0.35 * (tmp - tmp_offset)
            - 0.55 * crossflow
            + 0.08 * solids
            + 0.015 * temp
        )
        if housing_id in fouled_set:
            decay = round(clean_decay + 6.0 + rng.uniform(0.0, 1.5), 5)
            tmp = round(tmp + 2.5 + rng.uniform(0.0, 0.8), 4)
        else:
            decay = round(clean_decay + rng.uniform(-0.1, 0.1), 5)
        frames.append(
            PermeateFrame(
                skid_bank="SKID-A",
                housing_id=housing_id,
                tick_id=i,
                cip_cycle_ts=base_ts + i * 10,
                tmp_bar=tmp,
                crossflow_ms=crossflow,
                protein_solids_pct=solids,
                feed_temp_c=temp,
                flux_decay_lmh=decay,
                is_flush_pad=False,
                housing_weight=round(0.85 + 0.1 * (i % 4), 2),
            )
        )
    return tuple(frames)


def generate_adversarial_parity_lot(
    seed: int = 4242,
    count: int = 24,
    tmp_offset: float = 1e9,
    constant_temp_c: float = 25.0,
    temp_offset: float = 0.0,
    n_housings: int = 4,
    base_ts: int = 1_700_000_000,
) -> tuple[PermeateFrame, ...]:
    """Generate the parity-adversarial lot: constant feed temperature + huge TMP offset."""
    rng = random.Random(seed)
    temp = constant_temp_c + temp_offset
    frames: list[PermeateFrame] = []
    for i in range(count):
        tmp_base = round(2.2 + rng.uniform(0.0, 1.8), 4)
        tmp = tmp_base + tmp_offset
        crossflow = round(0.45 + rng.uniform(0.0, 0.65), 4)
        solids = round(8.0 + rng.uniform(0.0, 14.0), 4)
        decay = round(
            0.35 * tmp_base - 0.55 * crossflow + 0.08 * solids + 0.015 * temp,
            5,
        )
        frames.append(
            PermeateFrame(
                skid_bank="SKID-A",
                housing_id=f"H-0{(i % n_housings) + 1}",
                tick_id=i,
                cip_cycle_ts=base_ts + i * 10,
                tmp_bar=tmp,
                crossflow_ms=crossflow,
                protein_solids_pct=solids,
                feed_temp_c=temp,
                flux_decay_lmh=decay,
                is_flush_pad=False,
                housing_weight=round(0.85 + 0.1 * (i % 4), 2),
            )
        )
    return tuple(frames)


def _retag(profile: HousingScaleProfile, revision: int) -> HousingScaleProfile:
    return HousingScaleProfile(
        revision, profile.channels, profile.means, profile.stds, profile.zero_variance_channels
    )


def canonical_full_vs_chunked(
    frames: Sequence[PermeateFrame],
    cutoff_ts: int,
    micro_batch_size: int = 3,
    weights: tuple[float, float, float, float] = (0.12, -0.08, 0.05, 0.03),
    bias: float = 0.25,
    cip_stage: int = 1,
) -> ChunkParityResult:
    """Compare one full reduction against canonical two-pass micro-batch reduction.

    Both paths first build the identical global midrange-anchored profile (the
    chunk path merges per-chunk exact integer moments), transform with that
    shared profile, reduce exact fixed-point partials, and apply one scheduler
    step from the accumulated integer gradients. The result must be digest- and
    weight-bit identical regardless of the temperature/offset edge conditions.
    """
    slicer = PermeateLotSlicer(num_shards=4)
    sliced = slicer.slice_lot(frames, cutoff_ts=cutoff_ts)
    merger = ModuleShardMerger()

    full_norm = FluxDecayNormalizer()
    full_profile = merge_scale_profiles(
        HousingScaleProfile.empty(membrane_revision=0),
        full_norm.fit_profile(sliced.frames, 0),
        1,
        1e-12,
    )
    full_scaled = full_norm.transform_frames(
        sliced.frames, profile=_retag(full_profile, 0)
    )
    full_summary = merger.reduce_samples(full_scaled, weights, bias, 0)
    sched_full = FoulingGradScheduler(
        SchedulerConfig(base_learning_rate=0.05, max_grad_norm=1000.0, polyak_window=16)
    )
    sched_full.stage_summary(full_summary)
    step_full = sched_full.commit_step(1, cip_stage=cip_stage)

    chunks = slicer.slice_micro_batches(sliced.frames, micro_batch_size)
    chunk_norm = FluxDecayNormalizer()
    merged_profile = HousingScaleProfile.empty(membrane_revision=0)
    chunk_frames: list[tuple[PermeateFrame, ...]] = []
    for chunk in chunks:
        chunk_slice = slicer.slice_lot(chunk, cutoff_ts=cutoff_ts)
        chunk_frames.append(chunk_slice.frames)
        merged_profile = merge_scale_profiles(
            merged_profile, chunk_norm.fit_profile(chunk_slice.frames, 0), 1, 1e-12
        )
    merged_tagged = _retag(merged_profile, 0)

    sched_chunk = FoulingGradScheduler(
        SchedulerConfig(base_learning_rate=0.05, max_grad_norm=1000.0, polyak_window=16)
    )
    chunk_summaries = []
    for chunk_frames_tuple in chunk_frames:
        scaled = chunk_norm.transform_frames(chunk_frames_tuple, profile=merged_tagged)
        summary = merger.reduce_samples(scaled, weights, bias, 0)
        chunk_summaries.append(summary)
        sched_chunk.stage_summary(summary)
    combined = merge_summaries(chunk_summaries, membrane_revision=0)
    step_chunk = sched_chunk.commit_step(1, cip_stage=cip_stage)

    snapshot_a = step_full.snapshot
    snapshot_b = step_chunk.snapshot
    diffs = [
        abs(a - b)
        for a, b in zip(snapshot_a.active_weights, snapshot_b.active_weights, strict=True)
    ]
    diffs.extend(
        abs(a - b)
        for a, b in zip(snapshot_a.polyak_weights, snapshot_b.polyak_weights, strict=True)
    )
    diffs.append(abs(snapshot_a.active_bias - snapshot_b.active_bias))
    diffs.append(abs(snapshot_a.polyak_bias - snapshot_b.polyak_bias))
    max_diff = max(diffs)
    digest_equal = full_summary.reduction_digest == combined.reduction_digest
    weights_exact = max_diff == 0.0
    return ChunkParityResult(
        full_digest=full_summary.reduction_digest,
        chunk_digest=combined.reduction_digest,
        digest_equal=digest_equal,
        max_abs_weight_diff=max_diff,
        weights_exact_equal=weights_exact,
    )


class MembraneInspector:
    """Runs the thousand-check admission/parity sweep and end-to-end ledger replay."""

    def __init__(self, policy: AdmissionPolicy | None = None) -> None:
        self._controller = HousingAdmissionController(policy)

    @property
    def policy(self) -> AdmissionPolicy:
        return self._controller.policy

    def inspect_lot_once(
        self,
        frames: Sequence[PermeateFrame],
        cutoff_ts: int,
        alarmed_housing_ids: Sequence[str] = (),
        micro_batch_size: int = 3,
    ) -> tuple[object, ChunkParityResult]:
        """Run one streaming inspection: admission decision plus full/chunk parity.

        A single canonical two-pass profile backs both the admission diagnostic
        summary (zero model weights, so severity is a pure fouling signal) and
        the full-vs-micro equivalence comparison. All intermediates are local so
        the thousand-iteration sweep keeps a bounded per-lot working set.
        """
        controller = self._controller
        slicer = PermeateLotSlicer(num_shards=4)
        sliced = slicer.slice_lot(frames, cutoff_ts=cutoff_ts)
        canonical_frames = sliced.frames
        chunks = slicer.slice_micro_batches(canonical_frames, micro_batch_size)

        normalizer = FluxDecayNormalizer()
        merger = ModuleShardMerger()
        merged_profile = HousingScaleProfile.empty(membrane_revision=0)
        for chunk in chunks:
            merged_profile = merge_scale_profiles(
                merged_profile,
                normalizer.fit_profile(chunk, 0),
                1,
                1e-12,
            )
        tagged_profile = _retag(merged_profile, 0)

        full_scaled = normalizer.transform_frames(
            canonical_frames, profile=tagged_profile
        )
        full_summary = merger.reduce_samples(full_scaled, ZERO_WEIGHTS, 0.0, 0)
        decision = controller.evaluate(
            canonical_frames, full_summary, alarmed_housing_ids
        )

        sched_full = FoulingGradScheduler(
            SchedulerConfig(base_learning_rate=0.05, max_grad_norm=1000.0, polyak_window=16)
        )
        sched_full.stage_summary(full_summary)
        step_full = sched_full.commit_step(1, cip_stage=1)

        sched_chunk = FoulingGradScheduler(
            SchedulerConfig(base_learning_rate=0.05, max_grad_norm=1000.0, polyak_window=16)
        )
        chunk_summaries = []
        for chunk in chunks:
            chunk_scaled = normalizer.transform_frames(chunk, profile=tagged_profile)
            chunk_summary = merger.reduce_samples(
                chunk_scaled, ZERO_WEIGHTS, 0.0, 0
            )
            chunk_summaries.append(chunk_summary)
            sched_chunk.stage_summary(chunk_summary)
        combined = merge_summaries(chunk_summaries, membrane_revision=0)
        step_chunk = sched_chunk.commit_step(1, cip_stage=1)

        snapshot_a = step_full.snapshot
        snapshot_b = step_chunk.snapshot
        diffs = [
            abs(a - b)
            for a, b in zip(snapshot_a.active_weights, snapshot_b.active_weights, strict=True)
        ]
        diffs.extend(
            abs(a - b)
            for a, b in zip(snapshot_a.polyak_weights, snapshot_b.polyak_weights, strict=True)
        )
        diffs.append(abs(snapshot_a.active_bias - snapshot_b.active_bias))
        diffs.append(abs(snapshot_a.polyak_bias - snapshot_b.polyak_bias))
        max_diff = max(diffs)
        digest_equal = full_summary.reduction_digest == combined.reduction_digest
        parity = ChunkParityResult(
            full_digest=full_summary.reduction_digest,
            chunk_digest=combined.reduction_digest,
            digest_equal=digest_equal,
            max_abs_weight_diff=max_diff,
            weights_exact_equal=max_diff == 0.0,
        )
        return decision, parity

    def run_end_to_end_scenarios(self) -> dict[str, object]:
        """Drive the real pipeline for exclusion, chunk parity, and rollback reconciliation."""
        from whey_uf_flux_batch.pipeline import PipelineConfig, WheyUfFluxPipeline

        details: dict[str, object] = {}

        # --- Scenario 1: single alarmed fouled housing -> continue, weights equal clean-only ---
        fouled_lot = generate_gel_fouled_lot(
            seed=4242, count=16, fouled_housing_ids=("H-04",)
        )
        fouled_cutoff = max(f.cip_cycle_ts for f in fouled_lot)
        pipeline = WheyUfFluxPipeline(PipelineConfig(db_path=":memory:"))
        clean_pipeline = WheyUfFluxPipeline(PipelineConfig(db_path=":memory:"))
        try:
            fouled_result = pipeline.commit_lot(
                batch_key="membrane-check-fouled",
                raw_frames=fouled_lot,
                cutoff_ts=fouled_cutoff,
                expected_revision=0,
                cip_stage=1,
                alarm_housing_ids=("H-04",),
            )
            decision = fouled_result["admission"]
            assert isinstance(decision, dict)
            clean_frames = tuple(f for f in fouled_lot if f.housing_id != "H-04")
            clean_result = clean_pipeline.commit_lot(
                batch_key="membrane-check-clean",
                raw_frames=clean_frames,
                cutoff_ts=fouled_cutoff,
                expected_revision=0,
                cip_stage=1,
            )
            clean_state = clean_pipeline.state_snapshot()
            details["fouled_action"] = decision["action"]
            details["excluded_housing_ids"] = decision["excluded_housing_ids"]
            details["weights_match_clean_baseline"] = (
                fouled_result["active_weights"] == clean_result["active_weights"]
                and fouled_result["polyak_weights"] == clean_result["polyak_weights"]
            )
            details["scale_profile_matches_clean_baseline"] = (
                pipeline.state_snapshot()["scale_profile"]["means"]
                == clean_state["scale_profile"]["means"]
                and pipeline.state_snapshot()["scale_profile"]["stds"]
                == clean_state["scale_profile"]["stds"]
            )

            reconcile_before = pipeline.reconcile()
            details["reconcile_before_rollback"] = bool(reconcile_before["matched"])
            details["reconcile_before_mismatches"] = reconcile_before["mismatches"]

            rollback = pipeline.rollback(
                target_revision=0, reason="membrane_check_reconcile"
            )
            reconcile_after = pipeline.reconcile()
            after_state = pipeline.state_snapshot()
            details["rollback_fence_revision"] = rollback["fence_revision"]
            details["rollback_reconciled"] = bool(reconcile_after["matched"])
            details["rollback_mismatches"] = reconcile_after["mismatches"]
            details["weights_reset_to_genesis"] = all(
                abs(float(w)) == 0.0
                for w in after_state["scheduler"]["active_weights"]
            )

            # --- Scenario 2: skid-wide fouling -> stop at the entry, no revision advance ---
            stop_lot = generate_gel_fouled_lot(
                seed=4243,
                count=12,
                fouled_housing_ids=("H-02", "H-03", "H-04"),
            )
            stop_cutoff = max(f.cip_cycle_ts for f in stop_lot)
            head_before_stop = pipeline.active_revision
            stop_result = pipeline.commit_lot(
                batch_key="membrane-check-stop",
                raw_frames=stop_lot,
                cutoff_ts=stop_cutoff,
                expected_revision=head_before_stop,
                cip_stage=1,
                alarm_housing_ids=("H-02", "H-03", "H-04"),
            )
            stop_decision = stop_result["admission"]
            assert isinstance(stop_decision, dict)
            details["stop_action"] = stop_decision["action"]
            details["stop_status"] = stop_result["status"]
            details["stop_blocked_without_revision"] = (
                stop_result["status"] == "BATCH_STOPPED"
                and stop_decision["action"] == AdmissionAction.STOP_BATCH
                and pipeline.active_revision == head_before_stop
            )
            details["reconcile_after_stop"] = bool(pipeline.reconcile()["matched"])
        finally:
            clean_pipeline.close()
            pipeline.close()

        # --- Scenario 3: real pipeline full vs chunked parity on adversarial lot ---
        adv_lot = generate_adversarial_parity_lot(seed=777, count=24)
        adv_cutoff = max(f.cip_cycle_ts for f in adv_lot)
        full_pipe = WheyUfFluxPipeline(PipelineConfig(db_path=":memory:"))
        chunk_pipe = WheyUfFluxPipeline(PipelineConfig(db_path=":memory:"))
        try:
            full_result = full_pipe.commit_lot(
                "membrane-check-adv-full", adv_lot, adv_cutoff,
                expected_revision=0, cip_stage=1,
            )
            chunk_result = chunk_pipe.commit_lot_chunked(
                "membrane-check-adv-chunk", adv_lot, adv_cutoff,
                expected_revision=0, cip_stage=1, micro_batch_size=3,
            )
            details["chunk_parity_adversarial"] = (
                full_result["reduction_digest"] == chunk_result["reduction_digest"]
                and full_result["active_weights"] == chunk_result["active_weights"]
                and full_result["polyak_weights"] == chunk_result["polyak_weights"]
            )
        finally:
            full_pipe.close()
            chunk_pipe.close()

        # --- Scenario 4: full vs chunked parity WITH admission exclusion ---
        foul_lot2 = generate_gel_fouled_lot(
            seed=778, count=16, fouled_housing_ids=("H-04",)
        )
        foul_cutoff2 = max(f.cip_cycle_ts for f in foul_lot2)
        full_pipe2 = WheyUfFluxPipeline(PipelineConfig(db_path=":memory:"))
        chunk_pipe2 = WheyUfFluxPipeline(PipelineConfig(db_path=":memory:"))
        try:
            full_result2 = full_pipe2.commit_lot(
                "membrane-check-foul-full", foul_lot2, foul_cutoff2,
                expected_revision=0, cip_stage=1, alarm_housing_ids=("H-04",),
            )
            chunk_result2 = chunk_pipe2.commit_lot_chunked(
                "membrane-check-foul-chunk", foul_lot2, foul_cutoff2,
                expected_revision=0, cip_stage=1, micro_batch_size=3,
                alarm_housing_ids=("H-04",),
            )
            details["chunk_parity_with_admission"] = (
                full_result2["reduction_digest"] == chunk_result2["reduction_digest"]
                and full_result2["active_weights"] == chunk_result2["active_weights"]
                and full_result2["polyak_weights"] == chunk_result2["polyak_weights"]
                and full_result2["admission"]["excluded_housing_ids"]
                == chunk_result2["admission"]["excluded_housing_ids"]
            )
        finally:
            full_pipe2.close()
            chunk_pipe2.close()

        return details

    def run_checks(
        self,
        iterations: int = 1000,
        micro_batch_size: int = 3,
        lot_size: int = 12,
        times: int | None = None,
    ) -> MembraneCheckReport:
        """Run ``iterations`` deterministic membrane inspections with bounded memory."""
        if times is not None:
            iterations = times
        config = MembraneCheckConfig(
            iterations=iterations,
            micro_batch_size=micro_batch_size,
            lot_size=lot_size,
        )
        trace_started_here = not tracemalloc.is_tracing()
        if trace_started_here:
            tracemalloc.start()
        started = time.perf_counter()
        checks_passed = 0
        failures: list[str] = []
        max_abs_diff = 0.0
        continue_decisions = 0
        stop_decisions = 0
        adversarial_exact = True
        loop_parity_exact = True

        try:
            for i in range(config.iterations):
                scenario = i % 4
                try:
                    if scenario == 0:
                        lot = generate_gel_fouled_lot(
                            seed=config.seed_base + i,
                            count=config.lot_size,
                            fouled_housing_ids=("H-04",),
                        )
                        alarm: tuple[str, ...] = ("H-04",)
                        expected_action = AdmissionAction.CONTINUE
                        expected_excluded = ("H-04",)
                    elif scenario == 1:
                        # Constant feed temperature + 1e9 bar TMP offset: the
                        # numerical-parity adversary. Random telemetry can itself
                        # produce one MAD outlier housing; the invariant here is
                        # exact chunk/full equivalence, not a clean admission set.
                        lot = generate_adversarial_parity_lot(
                            seed=config.seed_base + 10_000 + i,
                            count=config.lot_size + 4,
                        )
                        alarm = ()
                        expected_action = AdmissionAction.CONTINUE
                        expected_excluded = None
                    elif scenario == 2:
                        lot = generate_gel_fouled_lot(
                            seed=config.seed_base + 20_000 + i,
                            count=config.lot_size,
                            fouled_housing_ids=("H-02", "H-03", "H-04"),
                        )
                        alarm = ("H-02", "H-03", "H-04")
                        expected_action = AdmissionAction.STOP_BATCH
                        expected_excluded = ("H-02", "H-03", "H-04")
                    else:
                        lot = generate_gel_fouled_lot(
                            seed=config.seed_base + 30_000 + i,
                            count=config.lot_size,
                            fouled_housing_ids=("H-04",),
                            constant_temp_c=25.0,
                        )
                        alarm = ()
                        expected_action = AdmissionAction.CONTINUE
                        expected_excluded = ("H-04",)

                    cutoff_ts = max(frame.cip_cycle_ts for frame in lot)
                    decision, parity = self.inspect_lot_once(
                        lot,
                        cutoff_ts=cutoff_ts,
                        alarmed_housing_ids=alarm,
                        micro_batch_size=config.micro_batch_size,
                    )
                    max_abs_diff = max(max_abs_diff, parity.max_abs_weight_diff)
                    if not parity.digest_equal or not parity.weights_exact_equal:
                        raise AssertionError(
                            f"full/chunk parity broken: digest_equal={parity.digest_equal}, "
                            f"max_abs_diff={parity.max_abs_weight_diff}"
                        )
                    if decision.action != expected_action:
                        raise AssertionError(
                            f"scenario={scenario} expected action {expected_action}, "
                            f"got {decision.action}; codes={decision.reason_codes}"
                        )
                    if expected_excluded is not None and decision.excluded_housing_ids != expected_excluded:
                        raise AssertionError(
                            f"scenario={scenario} excluded={decision.excluded_housing_ids}, "
                            f"expected {expected_excluded}"
                        )
                    if scenario == 1 and len(decision.excluded_housing_ids) > 1:
                        raise AssertionError(
                            f"adversarial scenario flagged {decision.excluded_housing_ids}; "
                            "expected at most one statistical outlier"
                        )
                    if scenario == 1:
                        adversarial_exact = adversarial_exact and (
                            parity.digest_equal and parity.max_abs_weight_diff == 0.0
                        )

                    if decision.action == AdmissionAction.CONTINUE:
                        continue_decisions += 1
                    else:
                        stop_decisions += 1
                    checks_passed += 1
                except Exception as exc:  # noqa: BLE001 - collect capped diagnostics for report
                    loop_parity_exact = False
                    if len(failures) < config.max_recorded_failures:
                        failures.append(
                            f"iter={i} scenario={scenario} {type(exc).__name__}: {exc}"
                        )
        finally:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            _current, peak_traced = tracemalloc.get_traced_memory()
            if trace_started_here:
                tracemalloc.stop()

        e2e = self.run_end_to_end_scenarios()
        e2e_ok = all(
            bool(value)
            for key, value in e2e.items()
            if key
            in {
                "weights_match_clean_baseline",
                "scale_profile_matches_clean_baseline",
                "reconcile_before_rollback",
                "rollback_reconciled",
                "weights_reset_to_genesis",
                "stop_blocked_without_revision",
                "reconcile_after_stop",
                "chunk_parity_adversarial",
                "chunk_parity_with_admission",
            }
        )
        rollback_reconciled = bool(e2e.get("rollback_reconciled")) and bool(
            e2e.get("reconcile_before_rollback")
        )
        pipeline_chunk_parity_passed = bool(e2e.get("chunk_parity_adversarial")) and bool(
            e2e.get("chunk_parity_with_admission")
        )
        adversarial_passed = adversarial_exact and bool(e2e.get("chunk_parity_adversarial"))

        passed = (
            checks_passed == config.iterations
            and not failures
            and max_abs_diff == 0.0
            and loop_parity_exact
            and e2e_ok
            and rollback_reconciled
            and pipeline_chunk_parity_passed
            and adversarial_passed
        )
        return MembraneCheckReport(
            iterations=config.iterations,
            passed=passed,
            checks_passed=checks_passed,
            checks_failed=config.iterations - checks_passed,
            elapsed_ms=elapsed_ms,
            checks_per_sec=config.iterations / max(elapsed_ms / 1000.0, 1e-9),
            peak_memory_kib=peak_traced / 1024.0,
            max_abs_diff=max_abs_diff,
            continue_decisions=continue_decisions,
            stop_decisions=stop_decisions,
            parity_equivalent=(max_abs_diff == 0.0 and loop_parity_exact),
            rollback_reconciled=rollback_reconciled,
            pipeline_chunk_parity_passed=pipeline_chunk_parity_passed,
            adversarial_const_temp_offset_passed=adversarial_passed,
            failures=tuple(failures),
            details=e2e,
        )

    # Descriptive aliases for auditor/API/verifier consumers.
    def run_membrane_checks(
        self,
        iterations: int = 1000,
        micro_batch_size: int = 3,
        lot_size: int = 12,
        times: int | None = None,
    ) -> MembraneCheckReport:
        """Alias for :meth:`run_checks`."""
        return self.run_checks(
            iterations=iterations,
            micro_batch_size=micro_batch_size,
            lot_size=lot_size,
            times=times,
        )

    def run_membrane_inspection(
        self,
        iterations: int = 1000,
        micro_batch_size: int = 3,
        lot_size: int = 12,
    ) -> MembraneCheckReport:
        """Alias for :meth:`run_checks`."""
        return self.run_checks(
            iterations=iterations,
            micro_batch_size=micro_batch_size,
            lot_size=lot_size,
        )
