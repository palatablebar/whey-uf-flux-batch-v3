"""Unit tests for direct HTTP dispatcher, ephemeral-port HTTP smoke, and CLI commands."""

from __future__ import annotations

import json
import threading
import unittest
from urllib.request import urlopen

from whey_uf_flux_batch.cli import run_cli
from whey_uf_flux_batch.flux_parity_audit import generate_synthetic_uf_lot
from whey_uf_flux_batch.http_api import MembraneApiDispatcher, create_http_server
from whey_uf_flux_batch.pipeline import PipelineConfig, WheyUfFluxPipeline


class TestApiAndCli(unittest.TestCase):
    def test_dispatcher_healthz_routes_and_state(self) -> None:
        pipe = WheyUfFluxPipeline(PipelineConfig(db_path=":memory:"))
        try:
            disp = MembraneApiDispatcher(pipe)
            status, health = disp.dispatch("GET", "/healthz")
            self.assertEqual(status, 200)
            self.assertEqual(health["status"], "ok")

            status_r, routes = disp.dispatch("GET", "/routes")
            self.assertEqual(status_r, 200)
            paths = {r["path"] for r in routes["routes"]}  # type: ignore[index]
            self.assertIn("/api/v1/membranes/commit", paths)
            self.assertIn("/api/v1/membranes/rollback", paths)

            status_s, state = disp.dispatch("GET", "/api/v1/membranes/state")
            self.assertEqual(status_s, 200)
            self.assertEqual(state["active_revision"], 0)
        finally:
            pipe.close()

    def test_dispatcher_commit_conflict_and_rollback(self) -> None:
        pipe = WheyUfFluxPipeline(PipelineConfig(db_path=":memory:"))
        try:
            disp = MembraneApiDispatcher(pipe)
            lot = generate_synthetic_uf_lot(count=8, seed=101)
            cutoff = max(f.cip_cycle_ts for f in lot)
            body = json.dumps(
                {
                    "batch_key": "http-lot-1",
                    "cutoff_ts": cutoff,
                    "expected_revision": 0,
                    "frames": [f.to_dict() for f in lot],
                }
            ).encode("utf-8")
            s1, res1 = disp.dispatch("POST", "/api/v1/membranes/commit", body)
            self.assertEqual(s1, 200)
            self.assertEqual(res1["revision_id"], 1)

            # Optimistic conflict with stale revision and new batch_key returns 409.
            stale_body = json.dumps(
                {
                    "batch_key": "http-lot-2",
                    "cutoff_ts": cutoff,
                    "expected_revision": 0,
                    "frames": [f.to_dict() for f in lot],
                }
            ).encode("utf-8")
            s_conf, _ = disp.dispatch("POST", "/api/v1/membranes/commit", stale_body)
            self.assertEqual(s_conf, 409)

            rb_body = json.dumps({"target_revision": 0, "reason": "api_test"}).encode("utf-8")
            s_rb, res_rb = disp.dispatch("POST", "/api/v1/membranes/rollback", rb_body)
            self.assertEqual(s_rb, 200)
            self.assertEqual(res_rb["fence_revision"], 2)
        finally:
            pipe.close()

    def test_dispatcher_parity_and_error_paths(self) -> None:
        pipe = WheyUfFluxPipeline(PipelineConfig(db_path=":memory:"))
        try:
            disp = MembraneApiDispatcher(pipe)
            s_ok, parity = disp.dispatch(
                "POST", "/api/v1/membranes/parity", json.dumps({"count": 12}).encode("utf-8")
            )
            self.assertEqual(s_ok, 200)
            self.assertTrue(parity["passed"])

            s_bad, _ = disp.dispatch("POST", "/api/v1/membranes/commit", b"{invalid")
            self.assertEqual(s_bad, 400)

            s_404, _ = disp.dispatch("GET", "/nonexistent")
            self.assertEqual(s_404, 404)
        finally:
            pipe.close()

    def test_ephemeral_port_http_smoke(self) -> None:
        pipe = WheyUfFluxPipeline(PipelineConfig(db_path=":memory:"))
        server = create_http_server("127.0.0.1", 0, pipe)
        port = server.server_address[1]
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
        )
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                payload = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(payload["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
            pipe.close()

    def test_cli_demo_subcommand(self) -> None:
        code, payload = run_cli(["demo", "--count", "12"])
        self.assertEqual(code, 0)
        self.assertEqual(payload["command"], "demo")
        self.assertEqual(len(payload["commits"]), 2)  # type: ignore[arg-type]

    def test_cli_bench_subcommand(self) -> None:
        code, payload = run_cli(["bench", "--items", "64", "--batches", "4"])
        self.assertEqual(code, 0)
        self.assertEqual(payload["command"], "bench")
        self.assertGreater(payload["throughput_items_per_sec"], 0.0)  # type: ignore[operator]

    def test_cli_fault_replay_subcommand(self) -> None:
        code, payload = run_cli(["fault-replay"])
        self.assertEqual(code, 0)
        self.assertTrue(payload["passed"])


if __name__ == "__main__":
    unittest.main()
