"""Data contracts and exception types for SQLite WAL membrane revision storage."""

from __future__ import annotations

from dataclasses import dataclass


class RevisionConflictError(RuntimeError):
    """Raised when optimistic expected_revision does not match active ledger head."""


class IdempotencyConflictError(RuntimeError):
    """Raised when a batch_key is reused with a different canonical payload_digest."""


class RevisionNotFoundError(KeyError):
    """Raised when a requested historical membrane revision does not exist."""


@dataclass(frozen=True, slots=True)
class RevisionSnapshot:
    """Persisted checkpoint row from `membrane_revisions`."""

    revision_id: int
    parent_revision: int
    source_revision: int
    status: str
    scheduler_state: dict[str, object]
    profile_state: dict[str, object]
    drift_state: dict[str, object]
    created_ts: int


@dataclass(frozen=True, slots=True)
class CommitReceipt:
    """Result of committing or idempotently replaying a permeate batch."""

    batch_key: str
    revision_id: int
    payload_digest: str
    sample_count: int
    replayed: bool
    status: str


@dataclass(frozen=True, slots=True)
class WithdrawalReceipt:
    """Result of recording a late membrane housing withdrawal."""

    withdrawal_key: str
    batch_key: str
    housing_id: str
    revision_id: int
    replayed: bool


@dataclass(frozen=True, slots=True)
class AdmissionRecordReceipt:
    """Result of recording a housing ledger-entry continue/stop adjudication."""

    batch_key: str
    action: str
    replayed: bool


@dataclass(frozen=True, slots=True)
class RollbackReceipt:
    """Result of rolling back ledger state to a historical target revision."""

    from_revision: int
    target_revision: int
    fence_revision: int
    rolled_back_commits: int
    reason: str
    restored_snapshot: RevisionSnapshot


@dataclass(frozen=True, slots=True)
class LedgerStats:
    """Summary counters for operational health and audit reporting."""

    active_revision: int
    journal_mode: str
    total_revisions: int
    committed_batches: int
    rolled_back_batches: int
    withdrawn_modules: int
    admission_records: int = 0
