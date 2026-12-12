"""Standard-library ThreadingHTTPServer API and direct in-process request dispatcher."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any
from urllib.parse import urlsplit

from whey_uf_flux_batch.flux_parity_audit.service import (
    FluxParityAuditor,
    generate_synthetic_uf_lot,
)
from whey_uf_flux_batch.membrane_inspection import MembraneInspector
from whey_uf_flux_batch.membrane_wal_store.contracts import (
    IdempotencyConflictError,
    RevisionConflictError,
    RevisionNotFoundError,
)
from whey_uf_flux_batch.permeate_lot_slice.service import frame_from_mapping
from whey_uf_flux_batch.pipeline import WheyUfFluxPipeline

REGISTERED_ROUTES: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "description": "Service liveness and active revision"},
    {"method": "GET", "path": "/routes", "description": "Registered HTTP endpoint directory"},
    {"method": "GET", "path": "/api/v1/membranes/state", "description": "Active membrane pipeline state"},
    {"method": "POST", "path": "/api/v1/membranes/commit", "description": "Commit deterministic telemetry lot with housing admission decision"},
    {"method": "POST", "path": "/api/v1/membranes/admit", "description": "Adjudicate housing continue/stop decision at the ledger entry"},
    {"method": "POST", "path": "/api/v1/membranes/rollback", "description": "Rollback to historical revision"},
    {"method": "GET", "path": "/api/v1/membranes/reconcile", "description": "Reconcile live state against the active WAL revision snapshot"},
    {"method": "POST", "path": "/api/v1/membranes/parity", "description": "Run six-mode numerical parity check"},
    {"method": "POST", "path": "/api/v1/membranes/membrane-check", "description": "Run the 1000-check membrane inspection sweep"},
)


class MembraneApiDispatcher:
    """Socket-free JSON request dispatcher backing the HTTP handler."""

    def __init__(self, pipeline: WheyUfFluxPipeline) -> None:
        self._pipeline = pipeline
        self._auditor = FluxParityAuditor()
        self._inspector = MembraneInspector()

    def _parse_json_body(self, body: bytes) -> dict[str, Any]:
        if not body:
            return {}
        parsed = json.loads(body.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("JSON body must be an object")
        return parsed

    def dispatch(
        self,
        method: str,
        raw_path: str,
        body: bytes = b"",
    ) -> tuple[int, dict[str, object]]:
        """Dispatch an HTTP method/path/body tuple and return `(status_code, payload)`."""
        path = urlsplit(raw_path).path
        verb = method.upper()

        if verb == "GET" and path == "/healthz":
            snap = self._pipeline.state_snapshot()
            return (
                200,
                {
                    "status": "ok",
                    "active_revision": snap["active_revision"],
                    "journal_mode": snap["journal_mode"],
                },
            )

        if verb == "GET" and path == "/routes":
            return (200, {"routes": list(REGISTERED_ROUTES)})

        if verb == "GET" and path == "/api/v1/membranes/state":
            return (200, self._pipeline.state_snapshot())

        if verb == "POST" and path == "/api/v1/membranes/commit":
            return self._handle_commit(body)

        if verb == "POST" and path == "/api/v1/membranes/admit":
            return self._handle_admit(body)

        if verb == "POST" and path == "/api/v1/membranes/rollback":
            return self._handle_rollback(body)

        if verb == "GET" and path == "/api/v1/membranes/reconcile":
            return (200, self._pipeline.reconcile())

        if verb == "POST" and path == "/api/v1/membranes/parity":
            return self._handle_parity(body)

        if verb == "POST" and path == "/api/v1/membranes/membrane-check":
            return self._handle_membrane_check(body)

        return (404, {"error": "not_found", "path": path, "method": verb})

    def _handle_commit(self, body: bytes) -> tuple[int, dict[str, object]]:
        try:
            payload = self._parse_json_body(body)
            batch_key = str(payload["batch_key"])
            cutoff_ts = int(payload["cutoff_ts"])
            expected_revision = int(
                payload.get("expected_revision", self._pipeline.active_revision)
            )
            cip_stage = int(payload.get("cip_stage", 0))
            committed_ts = int(payload.get("committed_ts", cutoff_ts))
            raw_frames = payload.get("frames", [])
            if not isinstance(raw_frames, list):
                raise ValueError("'frames' must be a list of telemetry objects")
            alarm_raw = payload.get(
                "alarm_housing_ids", payload.get("alarmed_housing_ids", [])
            )
            if alarm_raw is None:
                alarm_raw = []
            if not isinstance(alarm_raw, list):
                raise ValueError("'alarm_housing_ids' must be a list of housing ids")
            frames = tuple(frame_from_mapping(item) for item in raw_frames)
            result = self._pipeline.commit_lot(
                batch_key=batch_key,
                raw_frames=frames,
                cutoff_ts=cutoff_ts,
                expected_revision=expected_revision,
                cip_stage=cip_stage,
                committed_ts=committed_ts,
                alarm_housing_ids=[str(item) for item in alarm_raw],
            )
            return (200, result)
        except (RevisionConflictError, IdempotencyConflictError) as exc:
            return (409, {"error": type(exc).__name__, "message": str(exc)})
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            return (400, {"error": "bad_request", "message": str(exc)})

    def _handle_admit(self, body: bytes) -> tuple[int, dict[str, object]]:
        try:
            payload = self._parse_json_body(body)
            cutoff_ts = int(payload["cutoff_ts"])
            raw_frames = payload.get("frames", [])
            if not isinstance(raw_frames, list):
                raise ValueError("'frames' must be a list of telemetry objects")
            alarm_raw = payload.get(
                "alarm_housing_ids", payload.get("alarmed_housing_ids", [])
            ) or []
            if not isinstance(alarm_raw, list):
                raise ValueError("'alarm_housing_ids' must be a list of housing ids")
            frames = tuple(frame_from_mapping(item) for item in raw_frames)
            decision = self._pipeline.evaluate_admission(
                frames,
                cutoff_ts=cutoff_ts,
                alarm_housing_ids=[str(item) for item in alarm_raw],
            )
            return (200, decision)
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            return (400, {"error": "bad_request", "message": str(exc)})

    def _handle_rollback(self, body: bytes) -> tuple[int, dict[str, object]]:
        try:
            payload = self._parse_json_body(body)
            target_revision = int(payload["target_revision"])
            reason = str(payload.get("reason", "http_rollback"))
            rollback_ts = int(payload.get("rollback_ts", 0))
            result = self._pipeline.rollback(
                target_revision=target_revision,
                reason=reason,
                rollback_ts=rollback_ts,
            )
            return (200, result)
        except RevisionNotFoundError as exc:
            return (404, {"error": "revision_not_found", "message": str(exc)})
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            return (400, {"error": "bad_request", "message": str(exc)})

    def _handle_parity(self, body: bytes) -> tuple[int, dict[str, object]]:
        try:
            payload = self._parse_json_body(body)
            raw_frames = payload.get("frames")
            if raw_frames is None:
                count = int(payload.get("count", 16))
                frames = generate_synthetic_uf_lot(count=count, seed=1514)
                cutoff_ts = max(f.cip_cycle_ts for f in frames)
            else:
                if not isinstance(raw_frames, list):
                    raise ValueError("'frames' must be a list")
                frames = tuple(frame_from_mapping(item) for item in raw_frames)
                cutoff_ts = int(payload.get("cutoff_ts", 2_000_000_000))
            report = self._auditor.run_six_mode_parity(
                frames,
                cutoff_ts=cutoff_ts,
                micro_batch_size=int(payload.get("micro_batch_size", 3)),
            )
            return (200, report.to_dict())
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            return (400, {"error": "bad_request", "message": str(exc)})

    def _handle_membrane_check(self, body: bytes) -> tuple[int, dict[str, object]]:
        try:
            payload = self._parse_json_body(body)
            iterations = int(payload.get("iterations", 1000))
            if iterations < 1 or iterations > 100_000:
                raise ValueError("iterations must lie in [1, 100000]")
            report = self._inspector.run_checks(
                iterations=iterations,
                micro_batch_size=int(payload.get("micro_batch_size", 3)),
                lot_size=int(payload.get("lot_size", 12)),
            )
            return (200 if report.passed else 500, report.to_dict())
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            return (400, {"error": "bad_request", "message": str(exc)})


def create_http_server(
    host: str,
    port: int,
    pipeline: WheyUfFluxPipeline,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer bound to `(host, port)` backed by `pipeline`."""
    dispatcher = MembraneApiDispatcher(pipeline)

    class _Handler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, payload: dict[str, object]) -> None:
            encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:  # noqa: N802
            status, payload = dispatcher.dispatch("GET", self.path)
            self._send_json(status, payload)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length > 0 else b""
            status, payload = dispatcher.dispatch("POST", self.path, body)
            self._send_json(status, payload)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

    return ThreadingHTTPServer((host, port), _Handler)
