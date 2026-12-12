"""End-to-end UF flux-decay pipeline with WAL persistence, housing admission, and rollback fencing."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Iterable

from whey_uf_flux_batch.flux_decay_norm.contracts import HousingScaleProfile
from whey_uf_flux_batch.flux_decay_norm.service import FluxDecayNormalizer, merge_scale_profiles
from whey_uf_flux_batch.fouling_grad_sched.contracts import SchedulerConfig, SchedulerStateSnapshot
from whey_uf_flux_batch.fouling_grad_sched.service import FoulingGradScheduler
from whey_uf_flux_batch.gel_layer_gate.contracts import DriftBaselineSnapshot, GateConfig
from whey_uf_flux_batch.gel_layer_gate.service import GelLayerDriftGate
from whey_uf_flux_batch.housing_admission.contracts import AdmissionAction, AdmissionPolicy
from whey_uf_flux_batch.housing_admission.service import HousingAdmissionController
from whey_uf_flux_batch.membrane_wal_store.contracts import RevisionConflictError
from whey_uf_flux_batch.membrane_wal_store.service import MembraneWalStore
from whey_uf_flux_batch.module_shard_merge.contracts import HousingPartialSum, MergedFluxSummary
from whey_uf_flux_batch.module_shard_merge.service import ModuleShardMerger, apply_housing_retraction, merge_summaries
from whey_uf_flux_batch.permeate_lot_slice.contracts import PermeateFrame
from whey_uf_flux_batch.permeate_lot_slice.service import PermeateLotSlicer


@dataclass(frozen=True, slots=True)
class PipelineConfig:
    """Runtime configuration parameters for WheyUfFluxPipeline."""

    num_shards: int = 4
    micro_batch_size: int = 3
    min_variance_floor: float = 1e-12
    base_learning_rate: float = 0.05
    cip_decay_rate: float = 0.15
    max_grad_norm: float = 2.5
    polyak_window: int = 16
    quarantine_mad_sigma: float = 3.5
    drift_alert_threshold: float = 0.35
    db_path: str = ":memory:"
    admission_min_good_housings: int = 2
    admission_min_good_samples: int = 6
    admission_max_fouled_fraction: float = 0.5
    membrane_check_iterations: int = 1000


def load_default_config(config_path: Path | None = None) -> PipelineConfig:
    """Load default settings from `config/defaults.json` with environment overrides."""
    default_file = config_path or (Path(__file__).resolve().parents[2] / "config" / "defaults.json")
    raw: dict[str, object] = json.loads(default_file.read_text(encoding="utf-8")) if default_file.is_file() else {}
    return PipelineConfig(
        num_shards=int(raw.get("num_shards", 4)),  # type: ignore[arg-type]
        micro_batch_size=int(raw.get("micro_batch_size", 3)),  # type: ignore[arg-type]
        min_variance_floor=float(raw.get("min_variance_floor", 1e-12)),  # type: ignore[arg-type]
        base_learning_rate=float(raw.get("base_learning_rate", 0.05)),  # type: ignore[arg-type]
        cip_decay_rate=float(raw.get("cip_decay_rate", 0.15)),  # type: ignore[arg-type]
        max_grad_norm=float(raw.get("max_grad_norm", 2.5)),  # type: ignore[arg-type]
        polyak_window=int(raw.get("polyak_window", 16)),  # type: ignore[arg-type]
        quarantine_mad_sigma=float(raw.get("quarantine_mad_sigma", 3.5)),  # type: ignore[arg-type]
        drift_alert_threshold=float(raw.get("drift_alert_threshold", 0.35)),  # type: ignore[arg-type]
        db_path=os.environ.get("WHEY_UF_DB_PATH", str(raw.get("db_path", ":memory:"))),
        admission_min_good_housings=int(raw.get("admission_min_good_housings", 2)),  # type: ignore[arg-type]
        admission_min_good_samples=int(raw.get("admission_min_good_samples", 6)),  # type: ignore[arg-type]
        admission_max_fouled_fraction=float(raw.get("admission_max_fouled_fraction", 0.5)),  # type: ignore[arg-type]
        membrane_check_iterations=int(raw.get("membrane_check_iterations", 1000)),  # type: ignore[arg-type]
    )


def _retag_profile(prof: HousingScaleProfile, rev: int) -> HousingScaleProfile:
    return HousingScaleProfile(rev, prof.channels, prof.means, prof.stds, prof.zero_variance_channels)


class WheyUfFluxPipeline:
    """Coordinates intake, scaling, fixed-point merge, Polyak steps, gating, admission, and WAL."""

    def __init__(
        self,
        config: PipelineConfig | None = None,
        admission_policy: AdmissionPolicy | None = None,
    ) -> None:
        cfg = config if config is not None else PipelineConfig()
        self._config = cfg
        self._slicer = PermeateLotSlicer(num_shards=cfg.num_shards)
        self._normalizer = FluxDecayNormalizer(min_variance_floor=cfg.min_variance_floor)
        self._merger = ModuleShardMerger()
        self._scheduler = FoulingGradScheduler(
            SchedulerConfig(cfg.base_learning_rate, cfg.cip_decay_rate, cfg.max_grad_norm, cfg.polyak_window)
        )
        self._gate = GelLayerDriftGate(
            GateConfig(cfg.quarantine_mad_sigma, cfg.drift_alert_threshold)
        )
        gate_defaults = GateConfig()
        self._admission_policy = admission_policy or AdmissionPolicy(
            min_good_housings=cfg.admission_min_good_housings,
            min_good_samples=cfg.admission_min_good_samples,
            max_fouled_fraction=cfg.admission_max_fouled_fraction,
            mad_sigma=cfg.quarantine_mad_sigma,
            min_mad_scale=gate_defaults.min_mad_scale,
        )
        self._admission = HousingAdmissionController(self._admission_policy)
        self._store = MembraneWalStore(
            cfg.db_path,
            self._scheduler.snapshot().to_dict(),
            self._normalizer.active_profile.to_dict(),
            self._gate.snapshot().to_dict(),
        )
        self._sync_from_ledger_head()

    def _sync_from_ledger_head(self) -> None:
        head_rev = self._store.active_revision()
        snap = self._store.get_revision(head_rev)
        if snap.profile_state:
            self._normalizer.restore_profile(
                _retag_profile(self._normalizer.profile_from_dict(snap.profile_state), head_rev)
            )
        if snap.scheduler_state:
            self._scheduler.rollback_to(SchedulerStateSnapshot.from_dict(snap.scheduler_state), head_rev)
        if snap.drift_state:
            self._gate.restore_baseline(DriftBaselineSnapshot.from_dict(snap.drift_state), head_rev)

    def close(self) -> None:
        self._store.close()

    @property
    def active_revision(self) -> int:
        return self._store.active_revision()

    @property
    def admission_policy(self) -> AdmissionPolicy:
        return self._admission_policy

    def _controller_for(self, policy: AdmissionPolicy | None) -> HousingAdmissionController:
        return self._admission if policy is None else HousingAdmissionController(policy)

    def _build_profile_summary(
        self,
        frames: tuple[PermeateFrame, ...],
        prior_prof: HousingScaleProfile,
        weights: tuple[float, float, float, float],
        bias: float,
        prior_rev: int,
    ) -> tuple[HousingScaleProfile, MergedFluxSummary]:
        """Fit the batch profile, merge with the active profile, and reduce exact samples."""
        fit_profile = self._normalizer.fit_profile(frames, prior_rev)
        next_prof = merge_scale_profiles(
            prior_prof, fit_profile, prior_rev + 1, self._config.min_variance_floor
        )
        scaled = self._normalizer.transform_frames(frames, profile=_retag_profile(next_prof, prior_rev))
        summary = self._merger.reduce_samples(scaled, weights, bias, prior_rev)
        return next_prof, summary

    def _audit_counts(self, sliced: object) -> dict[str, int]:
        audit = sliced.audit  # type: ignore[attr-defined]
        return {
            "accepted_samples": audit.accepted,
            "dropped_future_cip": audit.dropped_future_cip,
            "dropped_flush_pad": audit.dropped_flush_pad,
            "dropped_nonfinite": audit.dropped_nonfinite,
        }

    def _stop_decision_result(
        self,
        *,
        batch_key: str,
        sliced: object,
        decision: object,
        diag_summary: MergedFluxSummary,
        prior_gate: DriftBaselineSnapshot,
        prior_rev: int,
        expected_revision: int,
        committed_ts: int,
        mode: str,
    ) -> dict[str, object]:
        """Record a stop_batch verdict without advancing any official model revision."""
        if expected_revision != prior_rev:
            raise RevisionConflictError(
                f"Expected revision {expected_revision}, ledger head is {prior_rev}"
            )
        # Evaluate the live gate once so the operator result carries the alarm
        # verdict, then restore the gate: a stopped batch fences no revision.
        gate_decision = self._gate.evaluate_summary(diag_summary, prior_rev + 1)
        self._gate.restore_baseline(prior_gate, prior_rev)
        receipt = self._store.record_housing_admission(
            batch_key,
            sliced.payload_digest,  # type: ignore[attr-defined]
            AdmissionAction.STOP_BATCH,
            decision.to_dict(),  # type: ignore[attr-defined]
            committed_ts,
        )
        return {
            "batch_key": batch_key,
            "revision_id": prior_rev,
            "replayed": receipt.replayed,
            "status": "BATCH_STOPPED",
            **self._audit_counts(sliced),
            "reduction_digest": diag_summary.reduction_digest,
            "active_weights": list(self._scheduler.snapshot().active_weights),
            "polyak_weights": list(self._scheduler.snapshot().polyak_weights),
            "drift_alert": gate_decision.alert_triggered,
            "quarantined_housings": list(gate_decision.quarantined_housings),
            "admission": decision.to_dict(),  # type: ignore[attr-defined]
            "mode": mode,
            "stop_reason_codes": list(decision.reason_codes),  # type: ignore[attr-defined]
        }

    def _persist_commit_result(
        self,
        *,
        batch_key: str,
        expected_revision: int,
        sliced: object,
        official_summary: MergedFluxSummary,
        next_prof: HousingScaleProfile,
        diag_summary: MergedFluxSummary,
        prior_prof: HousingScaleProfile,
        prior_sched: SchedulerStateSnapshot,
        prior_gate: DriftBaselineSnapshot,
        prior_rev: int,
        cip_stage: int,
        committed_ts: int,
        decision: object,
        mode: str,
        micro_batch_count: int | None = None,
    ) -> dict[str, object]:
        """Commit the already-staged official gradient step, gate, and WAL receipt."""
        try:
            step = self._scheduler.commit_step(prior_rev + 1, cip_stage=cip_stage)
            gate_decision = self._gate.evaluate_summary(diag_summary, prior_rev + 1)
            receipt = self._store.commit_batch(
                batch_key, expected_revision, sliced.payload_digest,  # type: ignore[attr-defined]
                official_summary.sample_count,
                official_summary.to_dict(), step.snapshot.to_dict(),
                next_prof.to_dict(), self._gate.snapshot().to_dict(), committed_ts,
                admission_state=decision.to_dict(),  # type: ignore[attr-defined]
            )
        except Exception:
            self._normalizer.restore_profile(prior_prof)
            self._scheduler.rollback_to(prior_sched, prior_rev)
            self._gate.restore_baseline(prior_gate, prior_rev)
            raise
        if receipt.replayed:
            self._normalizer.restore_profile(prior_prof)
            self._scheduler.rollback_to(prior_sched, prior_rev)
            self._gate.restore_baseline(prior_gate, prior_rev)
        else:
            self._normalizer.restore_profile(next_prof)
        result: dict[str, object] = {
            "batch_key": receipt.batch_key,
            "revision_id": receipt.revision_id,
            "replayed": receipt.replayed,
            "status": receipt.status,
            **self._audit_counts(sliced),
            "reduction_digest": official_summary.reduction_digest,
            "active_weights": list(self._scheduler.snapshot().active_weights),
            "polyak_weights": list(self._scheduler.snapshot().polyak_weights),
            "drift_alert": gate_decision.alert_triggered,
            "quarantined_housings": list(gate_decision.quarantined_housings),
            "admission": decision.to_dict(),  # type: ignore[attr-defined]
            "mode": mode,
        }
        if micro_batch_count is not None:
            result["micro_batch_count"] = micro_batch_count
        return result

    def evaluate_admission(
        self,
        raw_frames: Iterable[PermeateFrame],
        cutoff_ts: int,
        alarm_housing_ids: Iterable[str] | None = None,
        admission_policy: AdmissionPolicy | None = None,
    ) -> dict[str, object]:
        """Run the housing ledger-entry adjudication without mutating pipeline state."""
        sliced = self._slicer.slice_lot(raw_frames, cutoff_ts=cutoff_ts)
        prior_sched = self._scheduler.snapshot()
        _profile, summary = self._build_profile_summary(
            sliced.frames,
            self._normalizer.active_profile,
            prior_sched.active_weights,
            prior_sched.active_bias,
            self.active_revision,
        )
        decision = self._controller_for(admission_policy).evaluate(
            sliced.frames, summary, alarm_housing_ids
        )
        return decision.to_dict()

    def stage_micro_batch(self, raw_frames: Iterable[PermeateFrame], cutoff_ts: int) -> MergedFluxSummary:
        """Stage a micro-batch into the gradient accumulator under the active revision."""
        rev = self.active_revision
        sliced = self._slicer.slice_lot(raw_frames, cutoff_ts=cutoff_ts)
        merged_prof = merge_scale_profiles(
            self._normalizer.active_profile,
            self._normalizer.fit_profile(sliced.frames, rev),
            rev, self._config.min_variance_floor,
        )
        scaled = self._normalizer.transform_frames(sliced.frames, profile=merged_prof)
        snap = self._scheduler.snapshot()
        summary = self._merger.reduce_samples(scaled, snap.active_weights, snap.active_bias, rev)
        self._scheduler.stage_summary(summary)
        return summary

    def commit_lot(
        self,
        batch_key: str,
        raw_frames: Iterable[PermeateFrame],
        cutoff_ts: int,
        expected_revision: int,
        cip_stage: int = 0,
        committed_ts: int = 0,
        alarm_housing_ids: Iterable[str] | None = None,
        admission_policy: AdmissionPolicy | None = None,
    ) -> dict[str, object]:
        """Slice, adjudicate housing admission, then deterministically commit the clean lot.

        The housing ledger entry first builds a full-lot diagnostic reduction and
        decides ``continue`` vs ``stop_batch`` from the alarm/MAD fouling signal
        and remaining healthy coverage. On ``continue``, fouled housings are
        excluded from the profile fit and the official decay-weight gradient;
        the full diagnostic summary still drives the gel gate/alarm. On
        ``stop_batch`` no revision or weight step is advanced and the decision is
        persisted to the admission ledger.
        """
        sliced = self._slicer.slice_lot(raw_frames, cutoff_ts=cutoff_ts)
        prior_prof, prior_sched, prior_gate = (
            self._normalizer.active_profile, self._scheduler.snapshot(), self._gate.snapshot()
        )
        prior_rev = self.active_revision
        controller = self._controller_for(admission_policy)

        diag_prof, diag_summary = self._build_profile_summary(
            sliced.frames, prior_prof,
            prior_sched.active_weights, prior_sched.active_bias, prior_rev,
        )
        decision = controller.evaluate(sliced.frames, diag_summary, alarm_housing_ids)

        if decision.action == AdmissionAction.STOP_BATCH:
            return self._stop_decision_result(
                batch_key=batch_key, sliced=sliced, decision=decision,
                diag_summary=diag_summary, prior_gate=prior_gate, prior_rev=prior_rev,
                expected_revision=expected_revision, committed_ts=committed_ts, mode="full",
            )

        excluded = decision.excluded_id_set()
        if excluded:
            admitted_frames = tuple(f for f in sliced.frames if f.housing_id not in excluded)
            next_prof, official_summary = self._build_profile_summary(
                admitted_frames, prior_prof,
                prior_sched.active_weights, prior_sched.active_bias, prior_rev,
            )
        else:
            next_prof, official_summary = diag_prof, diag_summary

        self._scheduler.stage_summary(official_summary)
        return self._persist_commit_result(
            batch_key=batch_key, expected_revision=expected_revision, sliced=sliced,
            official_summary=official_summary, next_prof=next_prof, diag_summary=diag_summary,
            prior_prof=prior_prof, prior_sched=prior_sched, prior_gate=prior_gate,
            prior_rev=prior_rev, cip_stage=cip_stage, committed_ts=committed_ts,
            decision=decision, mode="full",
        )

    def commit_lot_chunked(
        self,
        batch_key: str,
        raw_frames: Iterable[PermeateFrame],
        cutoff_ts: int,
        expected_revision: int,
        cip_stage: int = 0,
        committed_ts: int = 0,
        alarm_housing_ids: Iterable[str] | None = None,
        admission_policy: AdmissionPolicy | None = None,
        micro_batch_size: int | None = None,
    ) -> dict[str, object]:
        """Commit a lot through canonical micro-batches with full-batch-equivalent values.

        The global scaling profile is merged from per-chunk exact integer moments
        before any transform, so constant-temperature channels and large sensor
        offsets cannot make chunked and whole-batch values diverge. Chunk
        summaries are associatively merged for the ledger digest while their
        integer gradients accumulate into the same single Polyak step.
        """
        mbs = int(micro_batch_size or self._config.micro_batch_size)
        if mbs <= 0:
            raise ValueError("micro_batch_size must be positive")
        sliced = self._slicer.slice_lot(raw_frames, cutoff_ts=cutoff_ts)
        prior_prof, prior_sched, prior_gate = (
            self._normalizer.active_profile, self._scheduler.snapshot(), self._gate.snapshot()
        )
        prior_rev = self.active_revision
        controller = self._controller_for(admission_policy)

        _diag_prof, diag_summary = self._build_profile_summary(
            sliced.frames, prior_prof,
            prior_sched.active_weights, prior_sched.active_bias, prior_rev,
        )
        decision = controller.evaluate(sliced.frames, diag_summary, alarm_housing_ids)
        if decision.action == AdmissionAction.STOP_BATCH:
            return self._stop_decision_result(
                batch_key=batch_key, sliced=sliced, decision=decision,
                diag_summary=diag_summary, prior_gate=prior_gate, prior_rev=prior_rev,
                expected_revision=expected_revision, committed_ts=committed_ts, mode="micro",
            )

        excluded = decision.excluded_id_set()
        admitted_frames = (
            tuple(f for f in sliced.frames if f.housing_id not in excluded)
            if excluded else sliced.frames
        )
        chunks = self._slicer.slice_micro_batches(admitted_frames, mbs)
        merged_prof = prior_prof
        chunk_frames: list[tuple[PermeateFrame, ...]] = []
        for chunk in chunks:
            chunk_slice = self._slicer.slice_lot(chunk, cutoff_ts=cutoff_ts)
            chunk_frames.append(chunk_slice.frames)
            merged_prof = merge_scale_profiles(
                merged_prof,
                self._normalizer.fit_profile(chunk_slice.frames, prior_rev),
                prior_rev + 1, self._config.min_variance_floor,
            )
        tagged_prof = _retag_profile(merged_prof, prior_rev)

        chunk_summaries: list[MergedFluxSummary] = []
        for frames in chunk_frames:
            scaled = self._normalizer.transform_frames(frames, profile=tagged_prof)
            summary = self._merger.reduce_samples(
                scaled, prior_sched.active_weights, prior_sched.active_bias, prior_rev
            )
            chunk_summaries.append(summary)
            self._scheduler.stage_summary(summary)
        official_summary = merge_summaries(chunk_summaries, membrane_revision=prior_rev)

        return self._persist_commit_result(
            batch_key=batch_key, expected_revision=expected_revision, sliced=sliced,
            official_summary=official_summary, next_prof=merged_prof, diag_summary=diag_summary,
            prior_prof=prior_prof, prior_sched=prior_sched, prior_gate=prior_gate,
            prior_rev=prior_rev, cip_stage=cip_stage, committed_ts=committed_ts,
            decision=decision, mode="micro", micro_batch_count=len(chunks),
        )

    def withdraw_housing(
        self,
        withdrawal_key: str,
        batch_key: str,
        housing_id: str,
        expected_revision: int,
        withdrawn_ts: int = 0,
    ) -> dict[str, object]:
        """Withdraw a faulty membrane housing from a committed batch via exact integer delta."""
        record = self._store.get_commit_summary(batch_key)
        if record is None:
            raise KeyError(f"Committed batch '{batch_key}' not found")
        raw_sum = record["summary"]
        partials = tuple(HousingPartialSum.from_dict(x) for x in raw_sum["housing_partials"])  # type: ignore[index]
        existing = MergedFluxSummary(
            int(raw_sum["membrane_revision"]), int(raw_sum["sample_count"]),  # type: ignore[index]
            int(raw_sum["weight_units"]), int(raw_sum["weighted_target_units"]),  # type: ignore[index]
            tuple(int(v) for v in raw_sum["feature_sum_units"]),  # type: ignore[index, arg-type]
            tuple(int(v) for v in raw_sum["grad_weight_units"]),  # type: ignore[index, arg-type]
            int(raw_sum["grad_bias_units"]), int(raw_sum["squared_error_units"]),  # type: ignore[index]
            partials, str(raw_sum["reduction_digest"]),  # type: ignore[index]
        )
        target_hp = next((p for p in partials if p.housing_id == housing_id), None)
        if target_hp is None:
            raise KeyError(f"Housing '{housing_id}' not found in batch '{batch_key}'")
        updated, delta = apply_housing_retraction(existing, target_hp)
        next_rev = expected_revision + 1
        sched_d = {**self._scheduler.snapshot().to_dict(), "membrane_revision": next_rev}
        prof_d = {**self._normalizer.active_profile.to_dict(), "membrane_revision": next_rev}
        drift_d = {**self._gate.snapshot().to_dict(), "membrane_revision": next_rev}
        receipt = self._store.record_withdrawal(
            withdrawal_key, batch_key, housing_id, expected_revision,
            {"housing_id": housing_id, "removed_samples": delta.removed_samples, "after_digest": delta.after_digest},
            updated.to_dict(), sched_d, prof_d, drift_d, withdrawn_ts,
        )
        if not receipt.replayed:
            self._sync_from_ledger_head()
        return {
            "withdrawal_key": receipt.withdrawal_key, "batch_key": receipt.batch_key,
            "housing_id": receipt.housing_id, "revision_id": receipt.revision_id,
            "replayed": receipt.replayed, "before_digest": delta.before_digest, "after_digest": delta.after_digest,
        }

    def rollback(
        self,
        target_revision: int,
        reason: str = "operator_rollback",
        rollback_ts: int = 0,
    ) -> dict[str, object]:
        """Atomically roll back ledger and fence scaling, gradient, and drift modules."""
        rb = self._store.rollback_to_revision(target_revision, reason=reason, rollback_ts=rollback_ts)
        restored_prof = self._normalizer.profile_from_dict(rb.restored_snapshot.profile_state)
        self._normalizer.restore_profile(_retag_profile(restored_prof, rb.fence_revision))
        dropped_staged = self._scheduler.rollback_to(
            SchedulerStateSnapshot.from_dict(rb.restored_snapshot.scheduler_state), rb.fence_revision
        )
        self._gate.restore_baseline(
            DriftBaselineSnapshot.from_dict(rb.restored_snapshot.drift_state), rb.fence_revision
        )
        return {
            "from_revision": rb.from_revision, "target_revision": rb.target_revision,
            "fence_revision": rb.fence_revision, "rolled_back_commits": rb.rolled_back_commits,
            "dropped_staged_batches": dropped_staged, "reason": rb.reason,
        }

    def reconcile(self) -> dict[str, object]:
        """Reconcile live scheduler/profile/gate state against the active WAL revision snapshot."""
        head_rev = self._store.active_revision()
        snap = self._store.get_revision(head_rev)
        mismatches: list[str] = []

        sched = self._scheduler.snapshot()
        ss = snap.scheduler_state or {}
        sched_checks: dict[str, bool] = {
            "active_weights": tuple(float(x) for x in ss.get("active_weights", ())) == sched.active_weights,  # type: ignore[arg-type]
            "active_bias": float(ss.get("active_bias", 0.0)) == sched.active_bias,
            "polyak_weights": tuple(float(x) for x in ss.get("polyak_weights", ())) == sched.polyak_weights,  # type: ignore[arg-type]
            "polyak_bias": float(ss.get("polyak_bias", 0.0)) == sched.polyak_bias,
            "step_count": int(ss.get("step_count", -1)) == sched.step_count,
            "cip_stage": int(ss.get("cip_stage", -1)) == sched.cip_stage,
        }
        for name, ok in sched_checks.items():
            if not ok:
                mismatches.append(f"scheduler.{name}")

        prof = self._normalizer.active_profile
        ps = snap.profile_state or {}
        profile_checks: dict[str, bool] = {
            "means": tuple(float(x) for x in ps.get("means", ())) == prof.means,  # type: ignore[arg-type]
            "stds": tuple(float(x) for x in ps.get("stds", ())) == prof.stds,  # type: ignore[arg-type]
            "zero_variance_channels": tuple(str(x) for x in ps.get("zero_variance_channels", ())) == prof.zero_variance_channels,  # type: ignore[arg-type]
            "channels": [channel.to_dict() for channel in prof.channels] == ps.get("channels", []),
        }
        for name, ok in profile_checks.items():
            if not ok:
                mismatches.append(f"scale_profile.{name}")

        gate = self._gate.snapshot()
        gs = snap.drift_state or {}
        gate_checks: dict[str, bool] = {
            "observed_batches": int(gs.get("observed_batches", -1)) == gate.observed_batches,
            "baseline_severity": float(gs.get("baseline_severity", -1.0)) == gate.baseline_severity,
            "quarantined_housings": tuple(str(x) for x in gs.get("quarantined_housings", ())) == gate.quarantined_housings,  # type: ignore[arg-type]
        }
        for name, ok in gate_checks.items():
            if not ok:
                mismatches.append(f"drift_gate.{name}")

        integrity = self._store.integrity_check()
        matched = not mismatches and bool(integrity["ok"])
        return {
            "matched": matched,
            "head_revision": head_rev,
            "source_revision": snap.source_revision,
            "revision_status": snap.status,
            "checks": {
                "scheduler": sched_checks,
                "scale_profile": profile_checks,
                "drift_gate": gate_checks,
            },
            "mismatches": mismatches,
            "ledger_integrity": integrity,
        }

    def state_snapshot(self) -> dict[str, object]:
        """Return full operational snapshot across ledger, scaling, scheduler, and drift gate."""
        ledger = self._store.stats()
        prof = self._normalizer.active_profile
        return {
            "active_revision": ledger.active_revision,
            "journal_mode": ledger.journal_mode,
            "ledger": {
                "total_revisions": ledger.total_revisions, "committed_batches": ledger.committed_batches,
                "rolled_back_batches": ledger.rolled_back_batches, "withdrawn_modules": ledger.withdrawn_modules,
                "admission_records": ledger.admission_records,
            },
            "admission_policy": self._admission_policy.to_dict(),
            "scheduler": self._scheduler.snapshot().to_dict(),
            "staged_batches": self._scheduler.staged_buffer().staged_batches,
            "scale_profile": {
                "membrane_revision": prof.membrane_revision,
                "means": list(prof.means), "stds": list(prof.stds),
                "zero_variance_channels": list(prof.zero_variance_channels),
            },
            "drift_gate": self._gate.snapshot().to_dict(),
        }
