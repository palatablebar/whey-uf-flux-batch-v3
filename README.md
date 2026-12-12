> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# Whey UF Flux Batch Engine (`whey_uf_flux_batch`)

Pure Python 3.11 standard-library numerical pipeline for whey protein spiral-wound ultrafiltration (UF) membrane permeate-flux decay modeling, deterministic micro-batch gradient accumulation, gel-layer drift gating, and SQLite WAL checkpoint auditing.

## Quickstart & Local Verification

Run the full unit test suite directly with Python 3.11 (no third-party packages or virtual environment required):

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

If `pytest` is installed in your local shell, it runs the same test suite:

```bash
PYTHONPATH=src pytest -q
```

Execute the bundled CLI workflows to inspect deterministic commits, memory-bounded benchmarks, and six-mode parity plus rollback fault replay:

```bash
PYTHONPATH=src python3 -m whey_uf_flux_batch demo
PYTHONPATH=src python3 -m whey_uf_flux_batch bench --items 240 --batches 8
PYTHONPATH=src python3 -m whey_uf_flux_batch fault-replay
PYTHONPATH=src python3 -m whey_uf_flux_batch membrane-check --iterations 1000
PYTHONPATH=src python3 -m whey_uf_flux_batch serve --host 127.0.0.1 --port 8000
```

`membrane-check` runs 1000 deterministic membrane inspections across four rotating scenarios (alarmed single-housing gel fouling; constant feed temperature plus a `1e9` bar TMP offset parity adversary; skid-wide fouling that must stop the batch; MAD-only quarantine), verifies full-vs-canonical-micro bit-exact equivalence, and drives the real WAL pipeline through fouled-housing weight exclusion and post-rollback reconciliation. It reports `elapsed_ms` and `tracemalloc` `peak_memory_kib`; the sweep is streaming with a bounded per-lot working set.

## Architecture & Domain Modules

The codebase is organized under `src/whey_uf_flux_batch/` as seven physically isolated domain subpackages plus top-level orchestration (`pipeline.py`, `http_api.py`, `cli.py`):

- `permeate_lot_slice`: Ingests UF spiral-wound telemetry (`tmp_bar`, `crossflow_ms`, `protein_solids_pct`, `feed_temp_c`, `flux_decay_lmh`), enforces causal CIP-cycle timestamp cutoffs, strips flush-line padding masks and non-finite sensor readings, and assigns canonical `(skid_bank, housing_id, tick_id)` shard order.
- `flux_decay_norm`: Performs midrange-anchored shift-invariant feature standardization using exact integer moment shifting to resist high-offset pressure/temperature bias, with zero-variance and empty-housing safe guards.
- `module_shard_merge`: Executes fixed-point integer (`10^12` micro-flux units) associative reduction for exact bit-level parity across single-item, micro-batch, full-batch, shuffled, sharded, and padded execution, plus exact late-housing retraction deltas.
- `fouling_grad_sched`: Accumulates staged micro-batch gradients into a Polyak-averaged linear flux-decay weight vector with L2 norm clipping, CIP-cycle learning-rate decay, revision fencing, and atomic staged-buffer discard upon rollback.
- `gel_layer_gate`: Monitors cross-batch concentration-polarization gel-layer drift with shift-stabilized exponential housing weighting, outlier-housing quarantine, and membrane-revision fencing.
- `housing_admission`: The membrane-housing ledger entry (膜壳入账入口). Combines the plant alarm ids with the gel gate's MAD outlier screen and per-housing severity to emit a structured `HousingBatchDecision` — `continue` (fouled housings quarantined and excluded from the official decay-weight gradient while remaining in the audit ledger) or `stop_batch` (insufficient good housings/samples or a fouled fraction over policy), each with machine-readable basis codes and measured thresholds.
- `membrane_wal_store`: Persists `membrane_revisions`, `permeate_commits`, `withdrawn_modules`, and `housing_admissions` in SQLite WAL mode with `BEGIN IMMEDIATE` optimistic revision checks, idempotent batch-key replay/conflict detection, late withdrawal, version rollback, and integrity/orphan reconciliation.
- `flux_parity_audit`: Verifies six-mode numerical equivalence, executes rollback and late-withdrawal fault replays, and benchmarks throughput, P95 latency, and `tracemalloc` peak heap growth.
- `membrane_inspection`: Runs the deterministic thousand-check membrane sweep (`membrane-check` CLI / `/api/v1/membranes/membrane-check`): per-iteration admission adjudication plus canonical full-vs-micro parity under constant-temperature and large-offset conditions, and one end-to-end pipeline scenario proving fouled weights equal the clean-only baseline, chunked and whole commits are bit-identical, and rollback reconciliation matches the WAL snapshots.

## HTTP API & Configuration

Runtime defaults live in `config/defaults.json` and can be overridden via CLI flags or environment variables (`WHEY_UF_DB_PATH`). The standard-library `ThreadingHTTPServer` exposes:

- `GET /healthz`: Liveness and active membrane revision check.
- `GET /routes`: Machine-readable list of registered endpoints.
- `POST /api/v1/membranes/commit`: Ingest a telemetry lot with `batch_key`, `cutoff_ts`, `expected_revision`, optional `alarm_housing_ids`, and `frames`. The response includes the `admission` decision; a blocking `stop_batch` returns `status: "BATCH_STOPPED"` without advancing the revision or official weights.
- `POST /api/v1/membranes/admit`: Run only the housing ledger-entry continue/stop adjudication on submitted frames and return the decision with its basis (no state mutation).
- `GET /api/v1/membranes/state`: Inspect active revision, Polyak weights, scaling profile, quarantine set, admission policy, and ledger counters.
- `GET /api/v1/membranes/reconcile`: Compare live scheduler/profile/drift state against the active WAL revision snapshot plus SQLite integrity/orphan checks (`matched`, `mismatches`).
- `POST /api/v1/membranes/rollback`: Roll back to a historical `target_revision` while atomically fencing downstream scaling, gradient, and drift state.
- `POST /api/v1/membranes/parity`: Run an on-demand six-mode parity verification against submitted or synthetic frames.
- `POST /api/v1/membranes/membrane-check`: Run the deterministic membrane inspection sweep (`{"iterations": 1000}`) and return pass/fail, timing, and peak-memory metrics.

See `docs/DESIGN.md` and `docs/SPEC.md` for data contracts, revision fencing invariants, and Phase-2 extension hooks.

## Optional Container Deployment

To run the HTTP service in an isolated container mapped to host port `18583`:

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18583/healthz
docker compose down
```
