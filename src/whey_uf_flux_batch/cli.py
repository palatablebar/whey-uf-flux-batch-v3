"""Command-line interface for demo, bench, fault-replay, and HTTP server workflows."""

from __future__ import annotations

import argparse
import json
from typing import Sequence

from whey_uf_flux_batch.flux_parity_audit.service import (
    FluxParityAuditor,
    generate_synthetic_uf_lot,
)
from whey_uf_flux_batch.housing_admission import AdmissionPolicy
from whey_uf_flux_batch.http_api import create_http_server
from whey_uf_flux_batch.membrane_inspection import MembraneInspector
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

    run_p = sub.add_parser("run", help="Alias for the end-to-end demo workflow")
    run_p.add_argument("--count", type=int, default=24, help="Synthetic telemetry frame count")
    run_p.add_argument("--db-path", type=str, default=":memory:", help="SQLite WAL path")

    bench_p = sub.add_parser("bench", help="Measure throughput, P95 latency, and tracemalloc heap")
    bench_p.add_argument("--items", type=int, default=240, help="Total items for N baseline")
    bench_p.add_argument("--batches", type=int, default=8, help="Number of micro-batches")

    sub.add_parser("fault-replay", help="Run six-mode parity, rollback fencing, and withdrawal replay")
    sub.add_parser("fuzz", help="Alias for fault-replay adversarial verification")

    check_p = sub.add_parser(
        "membrane-check",
        aliases=(
            "membrane_check", "membrane-inspect", "membrane_inspect", "membrane-inspection",
            "mem-check", "check-membranes", "membrane", "inspect", "check",
        ),
        help="Run 1000 deterministic membrane inspections (admission decision, parity, rollback reconciliation)",
    )
    check_p.add_argument("--iterations", type=int, default=1000, help="Number of membrane inspections")
    check_p.add_argument("--micro-batch-size", type=int, default=3, help="Canonical micro-batch partition size")
    check_p.add_argument("--lot-size", type=int, default=12, help="Frames per inspection lot")

    serve_p = sub.add_parser("serve", help="Start standard-library ThreadingHTTPServer")
    serve_p.add_argument("--host", type=str, default="127.0.0.1", help="Bind host")
    serve_p.add_argument("--port", type=int, default=8000, help="Bind port")
    serve_p.add_argument("--db-path", type=str, default=None, help="Override SQLite WAL path")

    return parser


def _config_from_defaults(db_path: str) -> PipelineConfig:
    base = load_default_config()
    return PipelineConfig(
        num_shards=base.num_shards,
        micro_batch_size=base.micro_batch_size,
        min_variance_floor=base.min_variance_floor,
        base_learning_rate=base.base_learning_rate,
        cip_decay_rate=base.cip_decay_rate,
        max_grad_norm=base.max_grad_norm,
        polyak_window=base.polyak_window,
        quarantine_mad_sigma=base.quarantine_mad_sigma,
        drift_alert_threshold=base.drift_alert_threshold,
        db_path=db_path,
        admission_min_good_housings=base.admission_min_good_housings,
        admission_min_good_samples=base.admission_min_good_samples,
        admission_max_fouled_fraction=base.admission_max_fouled_fraction,
        membrane_check_iterations=base.membrane_check_iterations,
    )


def _cmd_demo(count: int, db_path: str) -> dict[str, object]:
    cfg = _config_from_defaults(db_path)
    # The scripted demo showcases commit + late withdrawal on clean synthetic
    # data, so use a permissive entry policy: the strict continue/stop gates are
    # exercised by `membrane-check` and the admission unit tests.
    demo_policy = AdmissionPolicy(
        min_good_housings=1,
        min_good_samples=1,
        max_fouled_fraction=1.0,
        mad_sigma=1e9,
    )
    pipeline = WheyUfFluxPipeline(cfg, admission_policy=demo_policy)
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


def _cmd_membrane_check(iterations: int, micro_batch_size: int, lot_size: int) -> tuple[int, dict[str, object]]:
    report = MembraneInspector().run_checks(
        iterations=iterations,
        micro_batch_size=micro_batch_size,
        lot_size=lot_size,
    )
    return (0 if report.passed else 1), report.to_dict()


_MEMBRANE_CHECK_COMMANDS = frozenset(
    {
        "membrane-check", "membrane_check", "membrane-inspect", "membrane_inspect",
        "membrane-inspection", "mem-check", "check-membranes", "membrane", "inspect", "check",
    }
)


def run_cli(argv: Sequence[str] | None = None) -> tuple[int, dict[str, object]]:
    """Execute a CLI subcommand and return `(exit_code, structured_output)`."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    auditor = FluxParityAuditor()

    if args.command in ("demo", "run"):
        return (0, _cmd_demo(count=args.count, db_path=args.db_path))

    if args.command == "bench":
        report = auditor.run_benchmark(items=args.items, batches=args.batches)
        return (0, {"command": "bench", **report.to_dict()})

    if args.command in ("fault-replay", "fuzz"):
        report = auditor.run_fault_replay()
        exit_code = 0 if report.passed else 1
        return (exit_code, {"command": "fault-replay", **report.to_dict()})

    if args.command in _MEMBRANE_CHECK_COMMANDS:
        return _cmd_membrane_check(
            iterations=args.iterations,
            micro_batch_size=args.micro_batch_size,
            lot_size=args.lot_size,
        )

    if args.command == "serve":
        base_cfg = load_default_config()
        db_path = args.db_path if args.db_path is not None else base_cfg.db_path
        cfg = _config_from_defaults(db_path)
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
