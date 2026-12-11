"""Command-line interface for demo, bench, fault-replay, and HTTP server workflows."""

from __future__ import annotations

import argparse
import json
from typing import Sequence

from whey_uf_flux_batch.flux_parity_audit.service import (
    FluxParityAuditor,
    generate_synthetic_uf_lot,
)
from whey_uf_flux_batch.http_api import create_http_server
from whey_uf_flux_batch.pipeline import (
    PipelineConfig,
    WheyUfFluxPipeline,
    load_default_config,
)


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for `python3 -m whey_uf_flux_batch`."""
    parser = argparse.ArgumentParser(
        prog="whey_uf_flux_batch",
        description="Whey UF membrane flux-decay micro-batch parity & WAL CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo_p = sub.add_parser("demo", help="Run end-to-end UF commit, withdrawal, and state demo")
    demo_p.add_argument("--count", type=int, default=24, help="Synthetic telemetry frame count")
    demo_p.add_argument("--db-path", type=str, default=":memory:", help="SQLite WAL path")

    bench_p = sub.add_parser("bench", help="Measure throughput, P95 latency, and tracemalloc heap")
    bench_p.add_argument("--items", type=int, default=240, help="Total items for N baseline")
    bench_p.add_argument("--batches", type=int, default=8, help="Number of micro-batches")

    sub.add_parser("fault-replay", help="Run six-mode parity, rollback fencing, and withdrawal replay")

    serve_p = sub.add_parser("serve", help="Start standard-library ThreadingHTTPServer")
    serve_p.add_argument("--host", type=str, default="127.0.0.1", help="Bind host")
    serve_p.add_argument("--port", type=int, default=8000, help="Bind port")
    serve_p.add_argument("--db-path", type=str, default=None, help="Override SQLite WAL path")

    return parser


def _cmd_demo(count: int, db_path: str) -> dict[str, object]:
    base_cfg = load_default_config()
    cfg = PipelineConfig(
        num_shards=base_cfg.num_shards,
        micro_batch_size=base_cfg.micro_batch_size,
        min_variance_floor=base_cfg.min_variance_floor,
        base_learning_rate=base_cfg.base_learning_rate,
        cip_decay_rate=base_cfg.cip_decay_rate,
        max_grad_norm=base_cfg.max_grad_norm,
        polyak_window=base_cfg.polyak_window,
        quarantine_mad_sigma=base_cfg.quarantine_mad_sigma,
        drift_alert_threshold=base_cfg.drift_alert_threshold,
        db_path=db_path,
    )
    pipeline = WheyUfFluxPipeline(cfg)
    try:
        lot = generate_synthetic_uf_lot(count=max(8, count), seed=1514)
        half = len(lot) // 2
        cutoff = max(f.cip_cycle_ts for f in lot)
        commit_1 = pipeline.commit_lot(
            batch_key="demo-lot-01",
            raw_frames=lot[:half],
            cutoff_ts=cutoff,
            expected_revision=0,
            cip_stage=0,
            committed_ts=cutoff,
        )
        commit_2 = pipeline.commit_lot(
            batch_key="demo-lot-02",
            raw_frames=lot[half:],
            cutoff_ts=cutoff,
            expected_revision=1,
            cip_stage=1,
            committed_ts=cutoff + 10,
        )
        withdrawal = pipeline.withdraw_housing(
            withdrawal_key="wd-demo-h04",
            batch_key="demo-lot-02",
            housing_id="H-04",
            expected_revision=2,
            withdrawn_ts=cutoff + 20,
        )
        return {
            "command": "demo",
            "commits": [commit_1, commit_2],
            "withdrawal": withdrawal,
            "state": pipeline.state_snapshot(),
        }
    finally:
        pipeline.close()


def run_cli(argv: Sequence[str] | None = None) -> tuple[int, dict[str, object]]:
    """Execute a CLI subcommand and return `(exit_code, structured_output)`."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    auditor = FluxParityAuditor()

    if args.command == "demo":
        return (0, _cmd_demo(count=args.count, db_path=args.db_path))

    if args.command == "bench":
        report = auditor.run_benchmark(items=args.items, batches=args.batches)
        return (0, {"command": "bench", **report.to_dict()})

    if args.command == "fault-replay":
        report = auditor.run_fault_replay()
        exit_code = 0 if report.passed else 1
        return (exit_code, {"command": "fault-replay", **report.to_dict()})

    if args.command == "serve":
        base_cfg = load_default_config()
        db_path = args.db_path if args.db_path is not None else base_cfg.db_path
        cfg = PipelineConfig(
            num_shards=base_cfg.num_shards,
            micro_batch_size=base_cfg.micro_batch_size,
            min_variance_floor=base_cfg.min_variance_floor,
            base_learning_rate=base_cfg.base_learning_rate,
            cip_decay_rate=base_cfg.cip_decay_rate,
            max_grad_norm=base_cfg.max_grad_norm,
            polyak_window=base_cfg.polyak_window,
            quarantine_mad_sigma=base_cfg.quarantine_mad_sigma,
            drift_alert_threshold=base_cfg.drift_alert_threshold,
            db_path=db_path,
        )
        pipeline = WheyUfFluxPipeline(cfg)
        server = create_http_server(args.host, args.port, pipeline)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            pipeline.close()
        return (0, {"command": "serve", "status": "stopped"})

    return (2, {"error": f"Unknown command: {args.command}"})


def main(argv: Sequence[str] | None = None) -> int:
    """CLI main entry point printing structured JSON to stdout."""
    exit_code, payload = run_cli(argv)
    print(json.dumps(payload, indent=2, sort_keys=True))
    return exit_code
