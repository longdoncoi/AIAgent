"""In-process & HTTP 1,000-session load-probe harness for AIAgent v2."""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agentic.application.container import build_container
from src.agentic.domain.config import AuthConfig, Settings
from src.agentic.entrypoints.http.app import create_app


def _percentile(samples: list[float], pct: float) -> float:
    if not samples:
        return 0.0
    ordered = sorted(samples)
    rank = max(0, min(len(ordered) - 1, math.ceil(pct * len(ordered)) - 1))
    return ordered[rank]


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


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


async def _run_requests(
    *,
    client: httpx.AsyncClient,
    sessions: int,
    concurrency: int,
    path: str,
    method: str,
    payload: dict[str, object] | None,
) -> tuple[list[float], list[str]]:
    sem = asyncio.Semaphore(max(1, concurrency))
    latencies_ms: list[float] = []
    errors: list[str] = []

    async def _one(idx: int) -> None:
        async with sem:
            t0 = time.perf_counter()
            try:
                if method == "POST":
                    resp = await client.post(
                        path,
                        json={**(payload or {}), "thread_id": f"load-{idx}"},
                    )
                else:
                    resp = await client.get(path)
                if resp.status_code >= 400:
                    errors.append(f"session {idx}: HTTP {resp.status_code}")
            except Exception as exc:
                errors.append(f"session {idx}: {type(exc).__name__}: {exc}")
            finally:
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    await asyncio.gather(*(_one(i) for i in range(sessions)))
    return latencies_ms, errors


async def _execute(args: argparse.Namespace) -> dict[str, object]:
    started = time.perf_counter()
    if args.mode == "http":
        if not args.base_url or not args.token:
            raise SystemExit("--base-url and --token are required for --mode http")
        headers = {"Authorization": f"Bearer {args.token}"}
        async with httpx.AsyncClient(
            base_url=args.base_url.rstrip("/"),
            headers=headers,
            timeout=httpx.Timeout(60.0),
        ) as client:
            latencies, errors = await _run_requests(
                client=client,
                sessions=args.sessions,
                concurrency=args.concurrency,
                path="/api/v1/chat/stream",
                method="POST",
                payload={"query": "Xin chào, tóm tắt khả năng của nền tảng."},
            )
        strict_latency = True
        slo_profile = "release-http"
    else:
        cfg = Settings(environment="test", auth=AuthConfig(require_auth=False, jwt_revocation_check=False))
        container = build_container(cfg)
        app = create_app(cfg, container=container)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            latencies, errors = await _run_requests(
                client=client,
                sessions=args.sessions,
                concurrency=args.concurrency,
                path="/healthz",
                method="GET",
                payload=None,
            )
        strict_latency = False
        slo_profile = "local-concurrency"

    elapsed = max(1e-6, time.perf_counter() - started)
    error_ratio = len(errors) / max(1, args.sessions)
    p50 = _percentile(latencies, 0.50)
    p95 = _percentile(latencies, 0.95)
    p99 = _percentile(latencies, 0.99)
    failures = _gate_failures(error_ratio, p95, p99, strict_latency=strict_latency)
    report: dict[str, object] = {
        "schema_version": "1.0",
        "artifact_type": "load_test",
        "mode": args.mode,
        "slo_profile": slo_profile,
        "commit_sha": _git_sha(),
        "timestamp_utc": dt.datetime.now(dt.UTC).isoformat(),
        "sessions_requested": args.sessions,
        "concurrency": args.concurrency,
        "requests": args.sessions,
        "error_count": len(errors),
        "error_ratio": error_ratio,
        "errors": errors[:50],
        "elapsed_seconds": elapsed,
        "throughput_rps": args.sessions / elapsed,
        "latency_ms": {"p50": p50, "p95": p95, "p99": p99, "max": max(latencies, default=0.0)},
        "failures": failures,
        "passed": not failures,
    }
    if args.evidence:
        out_path = Path(args.evidence)
        await asyncio.to_thread(out_path.parent.mkdir, parents=True, exist_ok=True)
        await asyncio.to_thread(
            out_path.write_text,
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run load probe against AIAgent v2.")
    parser.add_argument("--mode", choices=("inprocess", "http"), default="inprocess")
    parser.add_argument("--sessions", type=int, default=100)
    parser.add_argument("--concurrency", type=int, default=100)
    parser.add_argument("--base-url", default="")
    parser.add_argument("--token", default="")
    parser.add_argument("--evidence", default="")
    args = parser.parse_args(argv)
    report = asyncio.run(_execute(args))
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
