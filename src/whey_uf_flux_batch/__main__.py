"""Module entry point for `python3 -m whey_uf_flux_batch`."""

from __future__ import annotations

import sys

from whey_uf_flux_batch.cli import main


def _entrypoint() -> int:
    """Invoke CLI parser and propagate process exit code."""
    return int(main(sys.argv[1:]))


if __name__ == "__main__":
    raise SystemExit(_entrypoint())
