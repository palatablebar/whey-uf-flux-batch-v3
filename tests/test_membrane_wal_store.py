"""Unit tests for membrane_wal_store WAL mode, idempotency, concurrency, and rollback."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from whey_uf_flux_batch.membrane_wal_store import (
    IdempotencyConflictError,
    MembraneWalStore,
    RevisionConflictError,
    RevisionNotFoundError,
)


class TestMembraneWalStore(unittest.TestCase):
    def test_file_backed_sqlite_enables_wal_journal_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_file = Path(tmp) / "membrane_ledger.sqlite3"
            store = MembraneWalStore(db_file)
            try:
                stats = store.stats()
                self.assertEqual(stats.journal_mode, "wal")
                self.assertEqual(stats.active_revision, 0)
            finally:
                store.close()

    def test_idempotent_batch_replay_and_digest_conflict_detection(self) -> None:
        store = MembraneWalStore(":memory:")
        try:
            r1 = store.commit_batch(
                batch_key="lot-A",
                expected_revision=0,
                payload_digest="digest-111",
                sample_count=10,
                summary_state={"sample_count": 10},
                scheduler_state={"step_count": 1},
                profile_state={"membrane_revision": 1},
                drift_state={"observed_batches": 1},
                committed_ts=100,
            )
            r2 = store.commit_batch(
                batch_key="lot-A",
                expected_revision=0,
                payload_digest="digest-111",
                sample_count=10,
                summary_state={"sample_count": 10},
                scheduler_state={"step_count": 1},
                profile_state={"membrane_revision": 1},
                drift_state={"observed_batches": 1},
                committed_ts=100,
            )
            self.assertFalse(r1.replayed)
            self.assertTrue(r2.replayed)
            self.assertEqual(r2.revision_id, 1)
            self.assertEqual(store.active_revision(), 1)

            with self.assertRaises(IdempotencyConflictError):
                store.commit_batch(
                    batch_key="lot-A",
                    expected_revision=1,
                    payload_digest="digest-DIFFERENT",
                    sample_count=10,
                    summary_state={},
                    scheduler_state={},
                    profile_state={},
                    drift_state={},
                    committed_ts=101,
                )
        finally:
            store.close()

    def test_optimistic_revision_conflict_rejected(self) -> None:
        store = MembraneWalStore(":memory:")
        try:
            store.commit_batch("lot-1", 0, "d1", 5, {}, {}, {}, {}, 100)
            with self.assertRaises(RevisionConflictError):
                store.commit_batch("lot-2", 0, "d2", 5, {}, {}, {}, {}, 101)
        finally:
            store.close()

    def test_rollback_creates_monotonic_fence_and_marks_superseded_commits(self) -> None:
        store = MembraneWalStore(
            ":memory:",
            initial_scheduler={"step_count": 0},
            initial_profile={"membrane_revision": 0},
            initial_drift={"observed_batches": 0},
        )
        try:
            store.commit_batch("lot-1", 0, "d1", 5, {}, {"step_count": 1}, {}, {}, 100)
            store.commit_batch("lot-2", 1, "d2", 6, {}, {"step_count": 2}, {}, {}, 110)

            rb = store.rollback_to_revision(target_revision=1, reason="fouled_batch", rollback_ts=120)
            self.assertEqual(rb.from_revision, 2)
            self.assertEqual(rb.target_revision, 1)
            self.assertEqual(rb.fence_revision, 3)
            self.assertEqual(rb.rolled_back_commits, 1)
            self.assertEqual(rb.restored_snapshot.scheduler_state["step_count"], 1)
            self.assertEqual(store.active_revision(), 3)

            stats = store.stats()
            self.assertEqual(stats.committed_batches, 1)
            self.assertEqual(stats.rolled_back_batches, 1)
        finally:
            store.close()

    def test_rollback_unknown_revision_raises_not_found(self) -> None:
        store = MembraneWalStore(":memory:")
        try:
            with self.assertRaises(RevisionNotFoundError):
                store.rollback_to_revision(target_revision=99)
        finally:
            store.close()

    def test_late_housing_withdrawal_is_idempotent_and_tracks_delta(self) -> None:
        store = MembraneWalStore(":memory:")
        try:
            store.commit_batch("lot-1", 0, "d1", 8, {"housing_partials": []}, {}, {}, {}, 100)
            w1 = store.record_withdrawal(
                withdrawal_key="wd-1",
                batch_key="lot-1",
                housing_id="H-04",
                expected_revision=1,
                delta_state={"removed_samples": 2},
                updated_summary_state={"housing_partials": [], "sample_count": 6},
                scheduler_state={},
                profile_state={},
                drift_state={},
                withdrawn_ts=105,
            )
            w2 = store.record_withdrawal(
                withdrawal_key="wd-1",
                batch_key="lot-1",
                housing_id="H-04",
                expected_revision=1,
                delta_state={"removed_samples": 2},
                updated_summary_state={"housing_partials": [], "sample_count": 6},
                scheduler_state={},
                profile_state={},
                drift_state={},
                withdrawn_ts=105,
            )
            self.assertFalse(w1.replayed)
            self.assertTrue(w2.replayed)
            self.assertEqual(store.stats().withdrawn_modules, 1)
            commit_info = store.get_commit_summary("lot-1")
            self.assertIsNotNone(commit_info)
            assert commit_info is not None
            self.assertEqual(commit_info["status"], "PARTIALLY_WITHDRAWN")
        finally:
            store.close()

    def test_reopen_file_backed_store_preserves_revisions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_file = Path(tmp) / "persist.sqlite3"
            s1 = MembraneWalStore(db_file)
            s1.commit_batch("lot-persist", 0, "dig", 4, {}, {"step_count": 1}, {}, {}, 200)
            s1.close()

            s2 = MembraneWalStore(db_file)
            try:
                self.assertEqual(s2.active_revision(), 1)
                snap = s2.get_revision(1)
                self.assertEqual(snap.scheduler_state["step_count"], 1)
            finally:
                s2.close()


if __name__ == "__main__":
    unittest.main()
