"""Bounded execution helpers for long-running graph invocations.

LangGraph calls have no built-in wall-clock limit. Without one, a stalled
provider connection can pin a worker slot and the thread lease indefinitely,
and a worker whose lease was already taken over can still publish a result.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Awaitable


class ExecutionDeadlineExceeded(TimeoutError):
    """Raised when an execution exceeds its configured wall-clock budget."""


class ExecutionLeaseLost(RuntimeError):
    """Raised when the thread lease was lost before execution finished."""


async def run_with_deadline[T](
    awaitable: Awaitable[T],
    *,
    timeout: float,
    lease_lost: asyncio.Event | None = None,
    label: str = "graph execution",
) -> T:
    """Await ``awaitable`` with a hard timeout and optional lease-loss abort.

    The caller must treat both exceptions as terminal for the current attempt:
    the work may still be running elsewhere after a lease is lost.
    """
    if timeout <= 0:
        raise ValueError("timeout must be positive")
    task = asyncio.ensure_future(awaitable)
    lost_task = asyncio.ensure_future(lease_lost.wait()) if lease_lost is not None else None
    try:
        async with asyncio.timeout(timeout):
            done, _ = await asyncio.wait(
                {candidate for candidate in (task, lost_task) if candidate is not None},
                return_when=asyncio.FIRST_COMPLETED,
            )
    except TimeoutError as exc:
        task.cancel()
        with contextlib.suppress(BaseException):
            await task
        raise ExecutionDeadlineExceeded(
            f"{label} exceeded the {timeout:.0f}s wall-clock deadline."
        ) from exc
    except asyncio.CancelledError:
        # Caller cancellation (e.g. client disconnect) must not orphan the
        # graph task while the caller releases the thread lease.
        task.cancel()
        with contextlib.suppress(BaseException):
            await task
        raise
    finally:
        if lost_task is not None:
            lost_task.cancel()
            with contextlib.suppress(BaseException):
                await lost_task
    if task in done:
        return task.result()
    task.cancel()
    with contextlib.suppress(BaseException):
        await task
    raise ExecutionLeaseLost(
        f"{label} aborted: the thread lease was lost to another worker."
    )
