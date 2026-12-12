"""SQLite WAL persistence ledger with BEGIN IMMEDIATE optimistic revision fencing."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import threading

from .contracts import (
    AdmissionRecordReceipt,
    CommitReceipt,
    IdempotencyConflictError,
    LedgerStats,
    RevisionConflictError,
    RevisionNotFoundError,
    RevisionSnapshot,
    RollbackReceipt,
    WithdrawalReceipt,
)

_SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS membrane_revisions (revision_id INTEGER PRIMARY KEY, "
    "parent_revision INTEGER NOT NULL, source_revision INTEGER NOT NULL, status TEXT NOT NULL, "
    "scheduler_json TEXT NOT NULL, profile_json TEXT NOT NULL, drift_json TEXT NOT NULL, created_ts INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS permeate_commits (batch_key TEXT PRIMARY KEY, "
    "revision_id INTEGER NOT NULL, payload_digest TEXT NOT NULL, sample_count INTEGER NOT NULL, "
    "status TEXT NOT NULL, summary_json TEXT NOT NULL, committed_ts INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS withdrawn_modules (withdrawal_key TEXT PRIMARY KEY, "
    "batch_key TEXT NOT NULL, housing_id TEXT NOT NULL, revision_id INTEGER NOT NULL, "
    "delta_json TEXT NOT NULL, withdrawn_ts INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS housing_admissions (batch_key TEXT PRIMARY KEY, "
    "payload_digest TEXT NOT NULL, action TEXT NOT NULL, decision_json TEXT NOT NULL, "
    "recorded_ts INTEGER NOT NULL)",
)


def _cjson(payload: dict[str, object]) -> str:
    return json.dumps(payload, separators=(",", ":"), sort_keys=True)


class MembraneWalStore:
    """Thread-safe SQLite WAL store for membrane revisions, commits, and withdrawals."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        initial_scheduler: dict[str, object] | None = None,
        initial_profile: dict[str, object] | None = None,
        initial_drift: dict[str, object] | None = None,
    ) -> None:
        self._db_path = str(db_path)
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self._db_path, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        mode_row = self._conn.execute("PRAGMA journal_mode=WAL;").fetchone()
        self._journal_mode = str(mode_row[0]).lower() if mode_row else "unknown"
        for pragma in ("PRAGMA synchronous=NORMAL;", "PRAGMA foreign_keys=ON;", "PRAGMA busy_timeout=5000;"):
            self._conn.execute(pragma)
        with self._lock:
            for ddl in _SCHEMA_SQL:
                self._conn.execute(ddl)
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                if int(self._conn.execute("SELECT COUNT(*) FROM membrane_revisions").fetchone()[0]) == 0:
                    self._conn.execute(
                        "INSERT INTO membrane_revisions VALUES (0, 0, 0, 'GENESIS', ?, ?, ?, 0)",
                        (_cjson(initial_scheduler or {}), _cjson(initial_profile or {}), _cjson(initial_drift or {})),
                    )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _row_to_snapshot(self, row: sqlite3.Row) -> RevisionSnapshot:
        return RevisionSnapshot(
            int(row["revision_id"]), int(row["parent_revision"]), int(row["source_revision"]),
            str(row["status"]), json.loads(str(row["scheduler_json"])),
            json.loads(str(row["profile_json"])), json.loads(str(row["drift_json"])), int(row["created_ts"]),
        )

    def _head_unlocked(self) -> int:
        row = self._conn.execute("SELECT COALESCE(MAX(revision_id), 0) AS rev FROM membrane_revisions").fetchone()
        return int(row["rev"]) if row is not None else 0

    def _insert_revision(
        self, rev_id: int, parent_rev: int, source_rev: int, status: str,
        sched_j: str, prof_j: str, drift_j: str, ts: int,
    ) -> None:
        self._conn.execute(
            "INSERT INTO membrane_revisions VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (rev_id, parent_rev, source_rev, status, sched_j, prof_j, drift_j, ts),
        )

    def active_revision(self) -> int:
        with self._lock:
            return self._head_unlocked()

    def get_revision(self, revision_id: int) -> RevisionSnapshot:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM membrane_revisions WHERE revision_id = ?", (revision_id,)
            ).fetchone()
            if row is None:
                raise RevisionNotFoundError(f"Membrane revision {revision_id} not found")
            return self._row_to_snapshot(row)

    def get_commit_summary(self, batch_key: str) -> dict[str, object] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT summary_json, status FROM permeate_commits WHERE batch_key = ?", (batch_key,)
            ).fetchone()
            return None if row is None else {"status": str(row["status"]), "summary": json.loads(str(row["summary_json"]))}

    def commit_batch(
        self, batch_key: str, expected_revision: int, payload_digest: str, sample_count: int,
        summary_state: dict[str, object], scheduler_state: dict[str, object],
        profile_state: dict[str, object], drift_state: dict[str, object], committed_ts: int,
        admission_state: dict[str, object] | None = None,
    ) -> CommitReceipt:
        """Atomically commit a batch with optimistic revision and idempotency checks."""
        if not batch_key or not batch_key.strip():
            raise ValueError("batch_key must be non-empty")
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute(
                    "SELECT * FROM permeate_commits WHERE batch_key = ?", (batch_key,)
                ).fetchone()
                if existing is not None:
                    if str(existing["payload_digest"]) != payload_digest:
                        raise IdempotencyConflictError(f"batch_key '{batch_key}' digest conflict")
                    self._conn.execute("COMMIT")
                    return CommitReceipt(
                        batch_key, int(existing["revision_id"]), payload_digest,
                        int(existing["sample_count"]), True, str(existing["status"]),
                    )
                cur_rev = self._head_unlocked()
                if cur_rev != expected_revision:
                    raise RevisionConflictError(f"Expected revision {expected_revision}, ledger head is {cur_rev}")
                next_rev = cur_rev + 1
                self._insert_revision(
                    next_rev, cur_rev, next_rev, "COMMITTED",
                    _cjson(scheduler_state), _cjson(profile_state), _cjson(drift_state), committed_ts,
                )
                self._conn.execute(
                    "INSERT INTO permeate_commits VALUES (?, ?, ?, ?, 'COMMITTED', ?, ?)",
                    (batch_key, next_rev, payload_digest, sample_count, _cjson(summary_state), committed_ts),
                )
                if admission_state is not None:
                    self._conn.execute(
                        "INSERT INTO housing_admissions VALUES (?, ?, ?, ?, ?)",
                        (
                            batch_key, payload_digest, str(admission_state.get("action", "continue")),
                            _cjson(admission_state), committed_ts,
                        ),
                    )
                self._conn.execute("COMMIT")
                return CommitReceipt(batch_key, next_rev, payload_digest, sample_count, False, "COMMITTED")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def record_housing_admission(
        self,
        batch_key: str,
        payload_digest: str,
        action: str,
        decision_state: dict[str, object],
        recorded_ts: int,
    ) -> AdmissionRecordReceipt:
        """Record a housing ledger-entry decision (including a blocking stop) idempotently."""
        if not batch_key or not batch_key.strip():
            raise ValueError("batch_key must be non-empty")
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute(
                    "SELECT * FROM housing_admissions WHERE batch_key = ?", (batch_key,)
                ).fetchone()
                if existing is not None:
                    if str(existing["payload_digest"]) != payload_digest:
                        raise IdempotencyConflictError(
                            f"admission batch_key '{batch_key}' digest conflict"
                        )
                    self._conn.execute("COMMIT")
                    return AdmissionRecordReceipt(
                        batch_key, str(existing["action"]), True
                    )
                self._conn.execute(
                    "INSERT INTO housing_admissions VALUES (?, ?, ?, ?, ?)",
                    (batch_key, payload_digest, action, _cjson(decision_state), recorded_ts),
                )
                self._conn.execute("COMMIT")
                return AdmissionRecordReceipt(batch_key, action, False)
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def get_housing_admission(self, batch_key: str) -> dict[str, object] | None:
        """Return the persisted admission decision for a batch, if any."""
        with self._lock:
            row = self._conn.execute(
                "SELECT action, decision_json FROM housing_admissions WHERE batch_key = ?",
                (batch_key,),
            ).fetchone()
            if row is None:
                return None
            return {"action": str(row["action"]), "decision": json.loads(str(row["decision_json"]))}

    def integrity_check(self) -> dict[str, object]:
        """Run SQLite integrity and orphan-reference checks for post-rollback reconciliation."""
        with self._lock:
            integrity_row = self._conn.execute("PRAGMA integrity_check").fetchone()
            pragma_ok = str(integrity_row[0]) == "ok" if integrity_row is not None else False
            orphan_commits = int(
                self._conn.execute(
                    "SELECT COUNT(*) FROM permeate_commits c "
                    "LEFT JOIN membrane_revisions r ON c.revision_id = r.revision_id "
                    "WHERE r.revision_id IS NULL"
                ).fetchone()[0]
            )
            orphan_admissions = int(
                self._conn.execute(
                    "SELECT COUNT(*) FROM housing_admissions a "
                    "LEFT JOIN permeate_commits c ON a.batch_key = c.batch_key "
                    "WHERE c.batch_key IS NULL AND a.action = 'continue'"
                ).fetchone()[0]
            )
            return {
                "ok": pragma_ok and orphan_commits == 0 and orphan_admissions == 0,
                "pragma_integrity": str(integrity_row[0]) if integrity_row is not None else "unknown",
                "orphan_commits": orphan_commits,
                "orphan_admission_commits": orphan_admissions,
            }

    def record_withdrawal(
        self, withdrawal_key: str, batch_key: str, housing_id: str, expected_revision: int,
        delta_state: dict[str, object], updated_summary_state: dict[str, object],
        scheduler_state: dict[str, object], profile_state: dict[str, object],
        drift_state: dict[str, object], withdrawn_ts: int,
    ) -> WithdrawalReceipt:
        """Atomically record a late housing withdrawal and advance revision fence."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute(
                    "SELECT * FROM withdrawn_modules WHERE withdrawal_key = ?", (withdrawal_key,)
                ).fetchone()
                if existing is not None:
                    self._conn.execute("COMMIT")
                    return WithdrawalReceipt(
                        withdrawal_key, str(existing["batch_key"]),
                        str(existing["housing_id"]), int(existing["revision_id"]), True,
                    )
                if not self._conn.execute("SELECT 1 FROM permeate_commits WHERE batch_key = ?", (batch_key,)).fetchone():
                    raise KeyError(f"batch_key '{batch_key}' not found for withdrawal")
                cur_rev = self._head_unlocked()
                if cur_rev != expected_revision:
                    raise RevisionConflictError(f"Expected revision {expected_revision}, ledger head is {cur_rev}")
                next_rev = cur_rev + 1
                self._insert_revision(
                    next_rev, cur_rev, next_rev, "WITHDRAWAL",
                    _cjson(scheduler_state), _cjson(profile_state), _cjson(drift_state), withdrawn_ts,
                )
                self._conn.execute(
                    "UPDATE permeate_commits SET summary_json = ?, status = 'PARTIALLY_WITHDRAWN' WHERE batch_key = ?",
                    (_cjson(updated_summary_state), batch_key),
                )
                self._conn.execute(
                    "INSERT INTO withdrawn_modules VALUES (?, ?, ?, ?, ?, ?)",
                    (withdrawal_key, batch_key, housing_id, next_rev, _cjson(delta_state), withdrawn_ts),
                )
                self._conn.execute("COMMIT")
                return WithdrawalReceipt(withdrawal_key, batch_key, housing_id, next_rev, False)
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def rollback_to_revision(
        self, target_revision: int, reason: str = "operator_rollback", rollback_ts: int = 0
    ) -> RollbackReceipt:
        """Roll back active state to `target_revision` under a monotonic fence revision."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                target = self._conn.execute(
                    "SELECT * FROM membrane_revisions WHERE revision_id = ?", (target_revision,)
                ).fetchone()
                if target is None:
                    raise RevisionNotFoundError(f"Target revision {target_revision} does not exist")
                from_rev = self._head_unlocked()
                cur = self._conn.execute(
                    "UPDATE permeate_commits SET status = 'ROLLED_BACK' WHERE revision_id > ? AND status != 'ROLLED_BACK'",
                    (target_revision,),
                )
                fence_rev = from_rev + 1
                self._insert_revision(
                    fence_rev, from_rev, target_revision, "ROLLED_BACK_FENCE",
                    str(target["scheduler_json"]), str(target["profile_json"]), str(target["drift_json"]), rollback_ts,
                )
                self._conn.execute("COMMIT")
                return RollbackReceipt(
                    from_rev, target_revision, fence_rev, int(cur.rowcount), reason, self._row_to_snapshot(target)
                )
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def stats(self) -> LedgerStats:
        """Return operational WAL statistics and revision/commit counts."""
        with self._lock:
            rev = self._conn.execute(
                "SELECT COUNT(*) AS cnt, COALESCE(MAX(revision_id), 0) AS head FROM membrane_revisions"
            ).fetchone()
            com = self._conn.execute(
                "SELECT SUM(CASE WHEN status IN ('COMMITTED','PARTIALLY_WITHDRAWN') THEN 1 ELSE 0 END) AS ok_cnt, "
                "SUM(CASE WHEN status='ROLLED_BACK' THEN 1 ELSE 0 END) AS rb_cnt FROM permeate_commits"
            ).fetchone()
            wd = self._conn.execute("SELECT COUNT(*) AS cnt FROM withdrawn_modules").fetchone()
            adm = self._conn.execute("SELECT COUNT(*) AS cnt FROM housing_admissions").fetchone()
            return LedgerStats(
                int(rev["head"]), self._journal_mode, int(rev["cnt"]),
                int(com["ok_cnt"] or 0), int(com["rb_cnt"] or 0), int(wd["cnt"]),
                int(adm["cnt"] or 0),
            )
