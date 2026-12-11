# Architecture & Design — Whey UF Flux Batch Engine

## 1. System Overview

Whey protein concentrate (WPC) ultrafiltration skids operate multiple spiral-wound membrane housings in parallel across clean-in-place (CIP) production cycles. As whey solids concentrate on the feed spacer, concentration polarization builds a gel layer that depresses permeate flux (`L/(m^2*h)`) and raises transmembrane pressure (`tmp_bar`).

Training incremental flux-decay regressors from plant historians frequently breaks down when telemetry arrives out of order, spans unequal micro-batch partitions across skid shards, contains flush-line padding ticks, carries high constant transmitter offsets, or requires withdrawing a membrane housing after a delayed integrity test failure.

`whey_uf_flux_batch` solves these problems using a seven-module directed acyclic architecture built purely on Python 3.11 standard library primitives.

## 2. Module Dependency DAG

```text
permeate_lot_slice
   └──► flux_decay_norm
           └──► module_shard_merge
                   ├──► fouling_grad_sched
                   └──► gel_layer_gate

membrane_wal_store (independent persistence ledger)

flux_parity_audit ──► all six operational modules
pipeline          ──► coordinates operational modules + atomic rollback fencing
http_api / cli    ──► pipeline + flux_parity_audit
```

Every subpackage exposes typed frozen dataclasses in `contracts.py` and cohesive stateful/stateless operations in `service.py`, re-exported via `__init__.py`.

## 3. Core Numerical & Persistence Guarantees

1. **Causal & Mask Isolation (`permeate_lot_slice`)**: Every lot slice enforces `cip_cycle_ts <= cutoff_ts`, drops `is_flush_pad=True` records before any statistical accumulator sees them, and rejects `NaN`/`Inf` telemetry or non-positive housing weights. Canonical shard assignment depends strictly on `(skid_bank, housing_id, tick_id)`.
2. **Shift-Invariant Exact Standardization (`flux_decay_norm`)**: Feature sufficient statistics are tracked in fixed-point integer units (`10^12`) relative to a per-feature midrange anchor. Merging two shards with different anchors algebraically shifts their first and second integer moments to a shared midpoint anchor without precision loss. Adding a large constant sensor offset (`1e9`) cancels prior to squaring. Empty housings and zero-variance channels safely map to unit scale and zero normalized delta.
3. **Exact Fixed-Point Reduction (`module_shard_merge`)**: Per-sample feature totals, weighted targets, squared residuals, and gradient numerators are projected into exact `10^12` micro-flux integers. Because arbitrary-precision integer addition is strictly associative and commutative, single-item, micro-batch, full-batch, shuffled, sharded, and padded runs yield identical reduction digests and downstream weights. Late housing withdrawal subtracts the exact stored integer partial delta.
4. **Revision-Fenced Polyak Accumulation (`fouling_grad_sched`)**: Micro-batch summaries accumulate into a staged integer gradient buffer and commit via norm-clipped, CIP-decayed steps with Polyak weight averaging. Rolling back a membrane revision atomically discards uncommitted staged buffers and restores checkpoint weights.
5. **Stabilized Gel-Layer Drift Gate (`gel_layer_gate`)**: Housing fouling severities are converted to normalized weights by subtracting the maximum severity prior to exponentiation, preventing overflow on extreme fouled spikes and underflow on low-pressure runs. Median absolute deviation screening quarantines outlier housings before global drift aggregation.
6. **WAL Ledger & Optimistic Concurrency (`membrane_wal_store`)**: All commits, withdrawals, and rollbacks execute inside SQLite `BEGIN IMMEDIATE` transactions with WAL journaling enabled. Each commit checks `expected_revision` and verifies `(batch_key, payload_digest)` idempotency.

## 4. Phase-2 Evolution Roadmap

The current release establishes deterministic single-node batch parity and local WAL durability. Three clean extension seams are reserved for Phase-2 without altering existing module contracts:

- **Multi-Skid Distributed Transport**: Extend `module_shard_merge.contracts.HousingPartialSum` serialization over TLS/gRPC or message queues so remote plant skids ship exact integer partial sums to a central coordinator.
- **CIP Chemical-Cleaning Recovery Curves**: Add a dedicated cleaning-efficacy estimator alongside `fouling_grad_sched` to model irreversible versus reversible fouling resistance across caustic/enzyme wash cycles.
- **Adaptive TMP Setpoint Advisor**: Consume `gel_layer_gate.contracts.DriftDecision` outputs to recommend crossflow velocity and transmembrane pressure setpoints under plant safety interlocks.
