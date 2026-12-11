"""End-to-end UF flux-decay pipeline with WAL persistence and atomic rollback fencing."""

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
from whey_uf_flux_batch.membrane_wal_store.service import MembraneWalStore
from whey_uf_flux_batch.module_shard_merge.contracts import HousingPartialSum, MergedFluxSummary
from whey_uf_flux_batch.module_shard_merge.service import ModuleShardMerger, apply_housing_retraction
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
    )


def _retag_profile(prof: HousingScaleProfile, rev: int) -> HousingScaleProfile:
    return HousingScaleProfile(rev, prof.channels, prof.means, prof.stds, prof.zero_variance_channels)


class WheyUfFluxPipeline:
    """Coordinates intake, scaling, fixed-point merge, Polyak steps, gating, and WAL."""

    def __init__(self, config: PipelineConfig | None = None) -> None:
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
    ) -> dict[str, object]:
        """Deterministically slice, scale, reduce, step, gate, and persist a telemetry lot."""
        sliced = self._slicer.slice_lot(raw_frames, cutoff_ts=cutoff_ts)
        prior_prof, prior_sched, prior_gate = (
            self._normalizer.active_profile, self._scheduler.snapshot(), self._gate.snapshot()
        )
        prior_rev = self.active_revision
        next_prof = merge_scale_profiles(
            prior_prof, self._normalizer.fit_profile(sliced.frames, prior_rev),
            prior_rev + 1, self._config.min_variance_floor,
        )
        scaled = self._normalizer.transform_frames(sliced.frames, profile=_retag_profile(next_prof, prior_rev))
        summary = self._merger.reduce_samples(scaled, prior_sched.active_weights, prior_sched.active_bias, prior_rev)
        try:
            self._scheduler.stage_summary(summary)
            step = self._scheduler.commit_step(prior_rev + 1, cip_stage=cip_stage)
            decision = self._gate.evaluate_summary(summary, prior_rev + 1)
            receipt = self._store.commit_batch(
                batch_key, expected_revision, sliced.payload_digest, summary.sample_count,
                summary.to_dict(), step.snapshot.to_dict(), next_prof.to_dict(),
                self._gate.snapshot().to_dict(), committed_ts,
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
        return {
            "batch_key": receipt.batch_key, "revision_id": receipt.revision_id,
            "replayed": receipt.replayed, "status": receipt.status,
            "accepted_samples": sliced.audit.accepted,
            "dropped_future_cip": sliced.audit.dropped_future_cip,
            "dropped_flush_pad": sliced.audit.dropped_flush_pad,
            "dropped_nonfinite": sliced.audit.dropped_nonfinite,
            "reduction_digest": summary.reduction_digest,
            "active_weights": list(self._scheduler.snapshot().active_weights),
            "polyak_weights": list(self._scheduler.snapshot().polyak_weights),
            "drift_alert": decision.alert_triggered,
            "quarantined_housings": list(decision.quarantined_housings),
        }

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
            },
            "scheduler": self._scheduler.snapshot().to_dict(),
            "staged_batches": self._scheduler.staged_buffer().staged_batches,
            "scale_profile": {
                "membrane_revision": prof.membrane_revision,
                "means": list(prof.means), "stds": list(prof.stds),
                "zero_variance_channels": list(prof.zero_variance_channels),
            },
            "drift_gate": self._gate.snapshot().to_dict(),
        }
