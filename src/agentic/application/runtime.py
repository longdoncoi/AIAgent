"""Shared runtime helpers (retention loop & lightweight health server) for all workers."""

from __future__ import annotations

import asyncio
import json
import logging
from contextlib import suppress

from src.agentic.application.container import AppContainer
from src.agentic.ports.queue import JobEnvelope

logger = logging.getLogger(__name__)


async def run_retention_loop(container: AppContainer, stop_event: asyncio.Event) -> None:
    """Periodically prune expired long-term memories across all worker modes."""
    interval = max(60, container.settings.db.retention_interval_seconds)
    while not stop_event.is_set():
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=float(interval))
            break
        except TimeoutError:
            pass
        if container.ltm is not None:
            with suppress(Exception):
                deleted = await container.ltm.prune_older_than(container.settings.db.ltm_retention_days)
                if deleted:
                    logger.info("Retention pruned %s expired LTM entries.", deleted)


async def run_outbox_relay(container: AppContainer, stop_event: asyncio.Event) -> None:
    """Relays pending Postgres outbox events into Redis Streams (at-least-once)."""
    if container.job_queue is None:
        return

    while not stop_event.is_set():
        try:
            pending = await container.outbox.fetch_pending(limit=25)
            for ev in pending:
                try:
                    await container.job_queue.enqueue(
                        JobEnvelope(
                            job_id=str(ev.payload.get("job_id", ev.event_id)),
                            job_type=ev.topic,
                            tenant_id=str(ev.payload.get("tenant_id", "default")),
                            owner_id=str(ev.payload.get("owner_id", "system")),
                            thread_id=str(ev.payload.get("thread_id", "")),
                            payload=ev.payload,
                        )
                    )
                    await container.outbox.mark_published(ev.event_id)
                except Exception as exc:
                    await container.outbox.mark_failed(ev.event_id, str(exc))
            await asyncio.wait_for(stop_event.wait(), timeout=1.0)
        except TimeoutError:
            continue
        except asyncio.CancelledError:
            break
        except Exception as exc:
            logger.warning("Outbox relay iteration failed: %s", exc)
            await asyncio.sleep(2.0)


async def serve_worker_health(container: AppContainer, *, port: int = 8088) -> asyncio.Server:
    """Shared lightweight TCP HTTP /healthz & /readyz server for non-API workers."""

    async def _handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            raw = await asyncio.wait_for(reader.read(1024), timeout=2.0)
            first_line = raw.decode("latin-1", errors="replace").split("\r\n", 1)[0]
            parts = first_line.split(" ")
            path = parts[1].split("?", 1)[0] if len(parts) >= 2 else "/"
            if path == "/healthz":
                code = "200 OK"
                payload: dict[str, object] = {"status": "ok"}
            elif path == "/readyz":
                snap = await container.health_snapshot()
                code = "200 OK" if snap.get("status") == "ok" else "503 Service Unavailable"
                payload = snap
            else:
                code = "404 Not Found"
                payload = {"status": "not_found"}
            body = json.dumps(payload).encode("utf-8")
            writer.write(
                f"HTTP/1.1 {code}\r\nContent-Type: application/json\r\n"
                f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode("ascii")
                + body
            )
            await writer.drain()
        finally:
            writer.close()
            with suppress(Exception):
                await writer.wait_closed()

    return await asyncio.start_server(_handle, host="0.0.0.0", port=port)
