"""Locust load testing suite aligned with AIAgent v2 API contract.

Release gate:
    locust -f tests/load/locustfile.py --headless -u 100 -r 10 --run-time 5m --host https://...
Requires ``LOCUST_AUTH_TOKEN`` (or ``LOCUST_JWT_SECRET`` in non-strict staging tests).
"""

import os
import random
import time
import uuid
from typing import Any, ClassVar

from locust import HttpUser, between, events, task

from tests.load.quality_gate import load_gate_failures


@events.quitting.add_listener
def _enforce_release_load_gate(environment: Any, **_kwargs: Any) -> None:
    """Make headless Locust fail closed when any declared SLO is missed."""
    failures = load_gate_failures(environment.stats.total)
    if not failures:
        return
    for failure in failures:
        print(f"LOAD GATE FAILED: {failure}")
    environment.process_exit_code = 1


def _resolve_bearer_token() -> str:
    explicit = os.environ.get("LOCUST_AUTH_TOKEN", "").strip()
    if explicit:
        return explicit
    jwt_secret = os.environ.get("LOCUST_JWT_SECRET", "").strip()
    if jwt_secret:
        import jwt

        now = int(time.time())
        return jwt.encode(
            {
                "sub": "locust-load-tester",
                "tenant_id": os.environ.get("LOCUST_TENANT_ID", "load-test"),
                "roles": ["user"],
                "department": "engineering",
                "aud": os.environ.get("JWT_AUDIENCE", "agentic-api"),
                "iss": os.environ.get("JWT_ISSUER", "agentic-platform"),
                "iat": now,
                "exp": now + 3600,
            },
            jwt_secret,
            algorithm="HS256",
        )
    raise RuntimeError("LOCUST_AUTH_TOKEN (or LOCUST_JWT_SECRET) is required; refusing default token.")


class AgenticUser(HttpUser):
    wait_time = between(1, 3)

    SAMPLE_QUERIES: ClassVar[list[str]] = [
        "Xin chào, hệ thống hỗ trợ được những tác vụ gì?",
        "Chính sách bảo mật thông tin nội bộ của công ty quy định thế nào?",
        "Hãy viết một script Python tính số Fibonacci với Memoization.",
        "Quy định về thời gian làm việc từ xa và chế độ đãi ngộ ra sao?",
        "Tạo file test_sample.py và chạy thử nghiệm trong sandbox.",
    ]

    def on_start(self) -> None:
        self.headers = {
            "Authorization": f"Bearer {_resolve_bearer_token()}",
            "Content-Type": "application/json",
        }

    @task(4)
    def test_sse_streaming(self) -> None:
        payload = {
            "query": random.choice(self.SAMPLE_QUERIES),
            "thread_id": f"locust-{uuid.uuid4().hex[:16]}",
        }
        with self.client.post(
            "/api/v1/chat/stream",
            json=payload,
            headers=self.headers,
            stream=True,
            catch_response=True,
        ) as resp:
            if resp.status_code == 200:
                saw_terminal = False
                for line in resp.iter_lines():
                    if not line:
                        continue
                    decoded = line.decode("utf-8", errors="replace")
                    if "event: error" in decoded:
                        resp.failure("SSE stream emitted error event")
                        return
                    if "event: final" in decoded or "event: hitl_required" in decoded:
                        saw_terminal = True
                        break
                if saw_terminal:
                    resp.success()
                else:
                    resp.failure("SSE stream closed without terminal event")
            elif resp.status_code == 429:
                resp.failure("Rate limited during the nominal release load profile")
            else:
                resp.failure(f"Stream failed with status: {resp.status_code}")

    @task(1)
    def test_health_check(self) -> None:
        self.client.get("/readyz")
