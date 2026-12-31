"""In-process & HTTP load-probe harness for AIAgent v2."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agentic.application.container import build_container
from src.agentic.domain.config import AuthConfig, Settings
from src.agentic.entrypoints.http.app import create_app


def _gate_failures(
    error_rate: float,
    p95_ms: float,
    p99_ms: float,
    *,
    strict_latency: bool = True,
) -> list[str]:
    """Validate 1,000-session load-test SLOs (deadlock guard locally, strict latency on deployed stack)."""
    failures: list[str] = []
    if error_rate > 0.001:
        failures.append(f"error_rate {error_rate:.4f} > 0.001")
    if strict_latency:
        if p95_ms > 2500.0:
            failures.append(f"p95 {p95_ms:.1f}ms > 2500ms")
        if p99_ms > 4500.0:
            failures.append(f"p99 {p99_ms:.1f}ms > 4500ms")
    elif p99_ms > 20000.0:
        failures.append(f"p99 deadlock guard {p99_ms:.1f}ms > 20000ms")
    return failures


async def _run_inprocess(sessions: int) -> dict[str, object]:
    cfg = Settings(environment="test", auth=AuthConfig(require_auth=False, jwt_revocation_check=False))
    container = build_container(cfg)
    app = create_app(cfg, container=container)
    started = time.perf_counter()
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        results = await asyncio.gather(*(client.get("/healthz") for _ in range(sessions)))
    ok = sum(1 for r in results if r.status_code == 200)
    elapsed = time.perf_counter() - started
    return {"mode": "inprocess", "sessions": sessions, "ok": ok, "elapsed_s": round(elapsed, 3)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run load probe against AIAgent v2.")
    parser.add_argument("--sessions", type=int, default=100)
    args = parser.parse_args()
    print(json.dumps(asyncio.run(_run_inprocess(args.sessions)), indent=2))


if __name__ == "__main__":
    main()
