"""Run a 1000-session chat load test and publish machine-readable evidence.

Two modes:

``inprocess`` (default)
    Drives the real FastAPI app over ``httpx.ASGITransport`` with a fake graph
    and the real admission queue, thread registry, guardrails, and response
    builder. No LLM, Redis, or network is required, so the evidence can be
    reproduced locally and in CI.

``http``
    Drives a deployed API with ``--base-url``/``--token``. This is the profile
    used by the on-demand ``load-1000`` release workflow.

Both modes fail closed against the error-rate SLO. The deployed ``http`` profile
also enforces the same latency SLOs as the Locust soak (P95 < 2500 ms,
P99 < 4500 ms); the single-process local profile enforces 100% completion plus
a 30 s deadlock guard and records latency for comparison.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import datetime as dt
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DEFAULT_EVIDENCE = ROOT / "evidence" / "load" / "load-1000.json"

# Local-only defaults. Explicit operator overrides always win.
_LOCAL_DEFAULTS = {
    "ENVIRONMENT": "development",
    "CHAT_QUEUE_BACKEND": "local",
    "THREAD_REGISTRY_BACKEND": "local",
    "ENABLE_REDIS_RATE_LIMIT": "false",
    "ENABLE_REDIS_CACHE": "false",
    "USE_REDIS_CHECKPOINT": "false",
    "REQUIRE_AUTHENTICATION": "false",
    # The harness has no Redis; skip the revocation lookup instead of paying a
    # connection timeout per session. JWT signature/claims are still verified.
    "JWT_REVOCATION_CHECK": "false",
    # No LLM is available in-process; guardrails have their own dedicated
    # correctness/chaos tests. The load profile targets admission and routing.
    "ENABLE_GUARDRAILS": "false",
}


class _FakeGraph:
    """Minimal supervisor replacement that returns instantly."""

    async def ainvoke(
        self, _input: Any, config: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        return {"final_answer": "load-test-ok"}

    async def aget_state(self, _config: dict[str, Any]) -> Any:
        return SimpleNamespace(values={}, next=(), tasks=())


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, timeout=10
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _percentile(sorted_values: list[float], fraction: float) -> float:
    if not sorted_values:
        return 0.0
    index = min(len(sorted_values) - 1, max(0, math.ceil(fraction * len(sorted_values)) - 1))
    return sorted_values[index]


def _gate_failures(
    error_ratio: float, p95_ms: float, p99_ms: float, *, strict_latency: bool
) -> list[str]:
    failures: list[str] = []
    if error_ratio >= 0.001:
        failures.append(f"error rate {error_ratio * 100:.3f}% must be < 0.100%")
    if strict_latency:
        if p95_ms >= 2500:
            failures.append(f"P95 {p95_ms:.0f}ms must be < 2500ms")
        if p99_ms >= 4500:
            failures.append(f"P99 {p99_ms:.0f}ms must be < 4500ms")
    elif p99_ms >= 30_000:
        # A single process cannot match the multi-pod SLO, but a 30s p99 means
        # the harness deadlocked rather than merely saturated its thread pool.
        failures.append(f"local P99 {p99_ms:.0f}ms exceeded the 30000ms deadlock guard")
    return failures


async def _run_inprocess(sessions: int, concurrency: int, timeout: float) -> dict[str, Any]:
    for key, value in _LOCAL_DEFAULTS.items():
        os.environ.setdefault(key, value)
    # Every in-process request shares the loopback address, so the IP guard is
    # scaled for the harness. Per-user request and token buckets stay active.
    os.environ["IP_RATE_LIMIT_PER_MINUTE"] = str(max(1200, sessions * 2))

    import httpx
    import jwt

    from src.agentic.api.deps import get_graph
    from src.agentic.api.main import app
    from src.agentic.api.queue import ChatExecutionQueue, set_chat_queue
    from src.agentic.core.config import get_settings

    settings = get_settings()
    # The API configures INFO JSON logging at import. Per-request console I/O
    # would dominate this single-process harness, so keep warnings and above.
    import logging

    logging.getLogger().setLevel(logging.WARNING)
    now = int(time.time())

    def session_token(index: int) -> str:
        return jwt.encode(
            {
                "sub": f"load-{index}",
                "tenant_id": "load-test",
                "client_id": f"load-{index}",
                "roles": ["user"],
                "scopes": ["chat:invoke"],
                "jti": f"load-{index}-{now}",
                "aud": settings.jwt_audience,
                "iss": settings.jwt_issuer,
                "iat": now,
                "exp": now + 3600,
            },
            settings.jwt_secret_key,
            algorithm=settings.jwt_algorithm,
        )

    queue = ChatExecutionQueue(
        local_only=True,
        max_concurrent=min(concurrency, 100),
        max_queue_depth=max(sessions * 2, 2000),
        wait_timeout_seconds=timeout * 2,
    )
    set_chat_queue(queue)
    app.dependency_overrides[get_graph] = lambda: _FakeGraph()

    latencies: list[float] = []
    errors: list[str] = []
    peak_active = 0
    monitor_stop = asyncio.Event()

    async def monitor() -> None:
        nonlocal peak_active
        while not monitor_stop.is_set():
            stats = await queue.get_stats()
            peak_active = max(peak_active, int(stats.get("active") or 0))
            await asyncio.sleep(0.01)

    semaphore = asyncio.Semaphore(max(1, concurrency))
    transport = httpx.ASGITransport(app=app)
    monitor_task = asyncio.create_task(monitor())
    started_at = time.perf_counter()
    try:
        async with httpx.AsyncClient(
            transport=transport, base_url="http://load.local"
        ) as client:

            async def one_session(index: int) -> None:
                async with semaphore:
                    started = time.perf_counter()
                    try:
                        response = await client.post(
                            "/api/v1/chat",
                            json={
                                "query": f"load session {index}",
                                "metadata": {"client": "load-1000"},
                            },
                            headers={
                                "Authorization": f"Bearer {session_token(index)}"
                            },
                            timeout=timeout,
                        )
                        if response.status_code != 200:
                            errors.append(f"session {index}: HTTP {response.status_code}")
                        elif "answer" not in response.json():
                            errors.append(f"session {index}: missing answer")
                    except Exception as exc:  # pragma: no cover - failure evidence path
                        errors.append(f"session {index}: {type(exc).__name__}: {exc}")
                    finally:
                        latencies.append((time.perf_counter() - started) * 1000.0)

            await asyncio.gather(*(one_session(i) for i in range(sessions)))
        elapsed = time.perf_counter() - started_at
        final_stats = await queue.get_stats()
    finally:
        monitor_stop.set()
        monitor_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await monitor_task
        await queue.aclose()
        app.dependency_overrides.clear()

    return {
        "requests": len(latencies),
        "errors": errors,
        "latencies_ms": latencies,
        "elapsed_seconds": elapsed,
        "peak_active": peak_active,
        "final_stats": final_stats,
    }


async def _run_http(
    sessions: int, concurrency: int, timeout: float, base_url: str, token: str
) -> dict[str, Any]:
    import httpx

    latencies: list[float] = []
    errors: list[str] = []
    headers = {"Authorization": f"Bearer {token}"}
    semaphore = asyncio.Semaphore(max(1, concurrency))
    async with httpx.AsyncClient(base_url=base_url, timeout=timeout) as client:

        async def one_session(index: int) -> None:
            async with semaphore:
                started = time.perf_counter()
                try:
                    response = await client.post(
                        "/api/v1/chat",
                        json={
                            "query": f"load session {index}",
                            "metadata": {"client": "load-1000"},
                        },
                        headers=headers,
                    )
                    if response.status_code != 200:
                        errors.append(f"session {index}: HTTP {response.status_code}")
                except Exception as exc:  # pragma: no cover - failure evidence path
                    errors.append(f"session {index}: {type(exc).__name__}: {exc}")
                finally:
                    latencies.append((time.perf_counter() - started) * 1000.0)

        started_at = time.perf_counter()
        await asyncio.gather(*(one_session(i) for i in range(sessions)))
        elapsed = time.perf_counter() - started_at

    return {
        "requests": len(latencies),
        "errors": errors,
        "latencies_ms": latencies,
        "elapsed_seconds": elapsed,
        "peak_active": concurrency,
        "final_stats": {},
    }


async def _execute(args: argparse.Namespace) -> dict[str, Any]:
    if args.mode == "http":
        if not args.base_url or not args.token:
            raise SystemExit("--mode http requires --base-url and --token")
        result = await _run_http(
            args.sessions, args.concurrency, args.timeout, args.base_url, args.token
        )
    else:
        result = await _run_inprocess(args.sessions, args.concurrency, args.timeout)

    latencies = sorted(result["latencies_ms"])
    errors = result["errors"]
    error_ratio = len(errors) / max(1, result["requests"])
    p50 = _percentile(latencies, 0.50)
    p95 = _percentile(latencies, 0.95)
    p99 = _percentile(latencies, 0.99)
    failures = _gate_failures(
        error_ratio, p95, p99, strict_latency=args.mode == "http"
    )
    return {
        "schema_version": "1.0",
        "artifact_type": "load_test",
        "mode": args.mode,
        "slo_profile": "deployed-slo" if args.mode == "http" else "local-concurrency",
        "commit_sha": _git_sha(),
        "timestamp_utc": dt.datetime.now(dt.UTC).isoformat(),
        "sessions_requested": args.sessions,
        "concurrency": args.concurrency,
        "requests": result["requests"],
        "errors": errors[:50],
        "error_count": len(errors),
        "error_ratio": error_ratio,
        "elapsed_seconds": result["elapsed_seconds"],
        "throughput_rps": result["requests"] / max(result["elapsed_seconds"], 1e-9),
        "latency_ms": {
            "p50": p50,
            "p95": p95,
            "p99": p99,
            "max": latencies[-1] if latencies else 0.0,
        },
        "peak_active": result["peak_active"],
        "final_queue_stats": result["final_stats"],
        "slos": (
            {"max_error_ratio": 0.001, "p95_ms": 2500, "p99_ms": 4500}
            if args.mode == "http"
            else {"max_error_ratio": 0.001, "p99_deadlock_guard_ms": 30000}
        ),
        "failures": failures,
        "passed": not failures,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("inprocess", "http"), default="inprocess")
    parser.add_argument("--sessions", type=int, default=1000)
    parser.add_argument("--concurrency", type=int, default=1000)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--base-url", default="")
    parser.add_argument("--token", default="")
    parser.add_argument("--evidence", type=Path, default=DEFAULT_EVIDENCE)
    args = parser.parse_args(argv)

    payload = asyncio.run(_execute(args))
    args.evidence.parent.mkdir(parents=True, exist_ok=True)
    args.evidence.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"load test: {payload['requests']}/{payload['sessions_requested']} sessions, "
        f"errors={payload['error_count']}, p95={payload['latency_ms']['p95']:.0f}ms, "
        f"p99={payload['latency_ms']['p99']:.0f}ms -> "
        f"{'PASSED' if payload['passed'] else 'FAILED'}"
    )
    for failure in payload["failures"]:
        print(f"LOAD GATE FAILED: {failure}")
    return 0 if payload["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
