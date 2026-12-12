# Technical Specification — Whey UF Flux Batch Engine

## 1. Telemetry & Feature Schema

Each incoming frame (`PermeateFrame`) represents one spiral-wound membrane housing reading:

| Field | Type | Constraints |
|---|---|---|
| `skid_bank` | `str` | Non-empty skid bank identifier (e.g., `SKID-A`) |
| `housing_id` | `str` | Non-empty pressure vessel identifier (e.g., `H-04`) |
| `tick_id` | `int` | Monotonic sample sequence identifier (`>= 0`) |
| `cip_cycle_ts` | `int` | Event timestamp in epoch seconds; filtered by `cip_cycle_ts <= cutoff_ts` |
| `tmp_bar` | `float` | Finite transmembrane pressure (bar) |
| `crossflow_ms` | `float` | Finite crossflow velocity (m/s) |
| `protein_solids_pct` | `float` | Finite whey protein solids concentration (%) |
| `feed_temp_c` | `float` | Finite retentate/feed temperature (°C) |
| `flux_decay_lmh` | `float` | Finite observed permeate flux decay rate |
| `is_flush_pad` | `bool` | `True` for flush-line or alignment padding rows (excluded from all math) |
| `housing_weight` | `float` | Finite positive weight (`> 0.0`) for valid rows |

## 2. Deterministic Fixed-Point Representation

- Unit scale: `SCALE_UNIT = 10**12` micro-flux units per floating-point unit.
- Quantization uses half-even integer rounding via exact `Decimal` conversion from finite Python floats.
- All batch reductions (`MergedFluxSummary`) compute a canonical SHA-256 `reduction_digest` over sorted housing IDs and integer accumulator fields.
- Parity contract: For any valid telemetry lot, executing in `single`, `micro`, `full`, `shuffled`, `sharded`, or `padded` modes MUST yield:
  - Identical `reduction_digest`
  - `max_abs_diff == 0.0` across active weights, Polyak weights, and normalized housing drift weights.

## 3. Revision & Rollback Fencing Contract

- Revisions start at `revision_id = 0` with zeroed weights and an unseeded scaling profile.
- Every commit requires `expected_revision == active_revision`; mismatch raises `RevisionConflictError` (HTTP `409`).
- Re-submitting an existing `batch_key` with the same canonical `payload_digest` returns `replayed=True` with no state mutation (HTTP `200`).
- Re-submitting an existing `batch_key` with a different `payload_digest` raises `IdempotencyConflictError` (HTTP `409`).
- `rollback(target_revision)` atomically:
  1. Persists a new monotonic ledger fence pointing to the restored snapshot of `target_revision` and marks superseded commits as `ROLLED_BACK`.
  2. Restores `flux_decay_norm` scaling profile to the target snapshot and fence revision.
  3. Discards any uncommitted staged gradient buffers in `fouling_grad_sched` and restores active/Polyak weights and step counter.
  4. Resets `gel_layer_gate` baseline and quarantine set to the target snapshot and fence revision.

### 3.1 Housing Ledger-Entry Admission (`housing_admission`)

Every lot crosses the membrane-housing ledger entry (`WheyUfFluxPipeline.commit_lot` / `evaluate_admission`, backed by `HousingAdmissionController`) before official weights are updated:

- Per-housing mean severity is read from the exact fixed-point diagnostic `MergedFluxSummary` (`severity_sum_units / weight_units`).
- Fouled set = union of normalized `alarm_housing_ids` present in the lot, MAD outlier screen (`quarantine_mad_sigma`, `min_mad_scale`), and optional `max_mean_severity` cutoff.
- `AdmissionPolicy` defaults: `min_good_housings=2`, `min_good_samples=6`, `max_fouled_fraction=0.5`, `mad_sigma=3.5`, `min_mad_scale=0.25`.
- Decision `continue`: at least `min_good_housings` admitted housings and `min_good_samples` admitted samples remain and the fouled fraction is at most `max_fouled_fraction`. Fouled housing frames are excluded from the admitted-lot scaling profile and the official gradient/Polyak step; the full diagnostic summary still feeds `gel_layer_gate` and the alarm. The decision and per-housing verdicts with structured `basis` codes are returned in the commit receipt and persisted in `housing_admissions` (same transaction as the commit for `continue`).
- Decision `stop_batch`: any coverage check fails. `commit_lot` returns `status="BATCH_STOPPED"` with `action="stop_batch"` and the basis; no `membrane_revisions` row is inserted, scheduler/profile/gate state is unchanged, and the verdict is recorded idempotently in `housing_admissions`.
- Invariant: for a continue decision, `active_weights`/`polyak_weights`/scale profile equal those of a pipeline run on exactly the admitted frames with a non-screening policy (bit-for-bit float equality under the deterministic path).
- `reconcile()` compares live scheduler, profile, and drift state against the active WAL revision snapshot and runs `PRAGMA integrity_check` plus orphan-commit/admission checks; `matched` must be `true` after commit and after rollback.

### 3.2 Batch-Invariant Chunked Commit

`WheyUfFluxPipeline.commit_lot_chunked` partitions the canonical accepted frames into contiguous micro-batches, merges per-chunk exact integer channel moments into one global midrange-anchored profile **before** transformation, reduces each chunk with that shared profile, and accumulates the integer gradients into a single Polyak step. It MUST yield the same `reduction_digest`, active/Polyak weights, bias, and admission decision as `commit_lot` for any partition size, including constant `feed_temp_c` channels and large constant `tmp_bar` offsets (verified at offset `1e9` and `1e15`).

## 4. HTTP Endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/healthz` | Service health and active revision metadata |
| `GET` | `/routes` | List all available HTTP routes |
| `POST` | `/api/v1/membranes/commit` | Submit a telemetry batch for deterministic commit (with `alarm_housing_ids` admission) |
| `POST` | `/api/v1/membranes/admit` | Adjudicate continue/stop at the housing ledger entry without mutation |
| `GET` | `/api/v1/membranes/state` | Query active weights, scale profile, drift status, admission policy, and ledger counts |
| `GET` | `/api/v1/membranes/reconcile` | Reconcile live state with the active WAL snapshot and ledger integrity |
| `POST` | `/api/v1/membranes/rollback` | Roll back pipeline and ledger state to a historical revision |
| `POST` | `/api/v1/membranes/parity` | Execute six-mode parity verification and return exact diff diagnostics |
| `POST` | `/api/v1/membranes/membrane-check` | Run the N-check membrane inspection sweep (default `iterations=1000`) |

## 5. CLI Interface

- `python3 -m whey_uf_flux_batch demo`: Runs a multi-lot commit, late withdrawal, and state inspection scenario, printing structured JSON. The demo uses a permissive admission policy so its scripted withdrawal always finds the housing.
- `python3 -m whey_uf_flux_batch bench --items 240 --batches 8`: Reports throughput (`items_per_sec`), P95 latency (`p95_ms`), and `tracemalloc` peak memory (`peak_kib`) at `N` and `2N` to verify bounded `O(N)` scaling.
- `python3 -m whey_uf_flux_batch fault-replay` (alias `fuzz`): Executes six-mode parity, rollback buffer discard fencing, late-housing retraction parity, and idempotency conflict verification.
- `python3 -m whey_uf_flux_batch membrane-check --iterations 1000` (aliases `membrane_check`, `membrane-inspect`, `mem-check`, `check`, `inspect`, `membrane`): Runs the deterministic thousand-check membrane inspection sweep and prints `passed`, per-scenario decision counts, `max_abs_diff`, `elapsed_ms`, `checks_per_sec`, `peak_memory_kib`, rollback reconciliation, and pipeline chunk-parity flags. Exit code `0` only when every check and end-to-end invariant passes.
- `python3 -m whey_uf_flux_batch serve --host 127.0.0.1 --port 8000`: Launches `ThreadingHTTPServer`.

## 6. Deferred Phase-2 Capabilities

- Multi-process SQLite replication and external object-store snapshots for multi-plant historians.
- Automated CIP detergent dosage optimization tied to irreversible gel-layer resistance trends.
- Streaming WebSocket telemetry ingestion alongside batch HTTP commits.
