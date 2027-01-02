"""In-process AgentRunner executing LangGraph sub-agents with true live token streaming."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from typing import Any

from src.agentic.domain.context import ExecutionContext, bind_execution_context
from src.agentic.domain.errors import ApprovalRequiredError
from src.agentic.domain.models import AgentName
from src.agentic.infrastructure.observability.metrics import AGENT_REQUESTS_TOTAL
from src.agentic.ports.agents import AgentChunk, AgentResult


class InProcessAgentRunner:
    """Zero-hop AgentRunnerProtocol adapter (streams token-by-token straight from LangGraph)."""

    def __init__(self, graphs: dict[AgentName, Callable[[], Any]]) -> None:
        self._graphs = graphs

    async def stream_step(
        self,
        agent: AgentName,
        instruction: str,
        *,
        context: ExecutionContext,
        idempotency_key: str,
        timeout_seconds: float,
    ) -> AsyncIterator[AgentChunk]:
        graph = self._graphs[agent]()
        sub_ctx = ExecutionContext(
            principal=context.principal,
            request_id=context.request_id,
            turn_id=context.turn_id,
            thread_id=context.thread_id,
            agent_name=agent,
            deadline_monotonic=context.deadline_monotonic,
            retry_budget=context.retry_budget,
            approved_args_digests=context.approved_args_digests,
            approval_grant_token=context.approval_grant_token,
        )
        completed_tools: list[str] = []
        tool_outputs: list[str] = []
        parts: list[str] = []
        try:
            with bind_execution_context(sub_ctx):
                async for event in graph.astream_events(
                    {"messages": [{"role": "user", "content": instruction}]},
                    config={"configurable": {"thread_id": f"{context.thread_id}:{agent}:{idempotency_key[:12]}"}},
                    version="v2",
                ):
                    kind = event.get("event")
                    if kind == "on_chat_model_stream":
                        chunk = event.get("data", {}).get("chunk")
                        text = getattr(chunk, "content", "") if chunk is not None else ""
                        if isinstance(text, str) and text:
                            parts.append(text)
                            yield AgentChunk(kind="token", text=text)
                    elif kind == "on_tool_start":
                        name = str(event.get("name", ""))
                        yield AgentChunk(kind="tool_start", text=name)
                    elif kind == "on_tool_end":
                        name = str(event.get("name", ""))
                        out = str(event.get("data", {}).get("output", ""))
                        if name:
                            completed_tools.append(name)
                        if out:
                            tool_outputs.append(out)
                        yield AgentChunk(kind="tool_end", text=name, metadata={"output": out})
            AGENT_REQUESTS_TOTAL.labels(agent=agent, mode="inprocess", status="ok").inc()
            yield AgentChunk(
                kind="final",
                text="".join(parts),
                metadata={"completed_tool_calls": completed_tools, "tool_outputs": tool_outputs},
            )
        except ApprovalRequiredError as exc:
            AGENT_REQUESTS_TOTAL.labels(agent=agent, mode="inprocess", status="hitl").inc()
            yield AgentChunk(
                kind="approval_required",
                text=exc.message,
                metadata={
                    "tool_name": exc.tool_name,
                    "args": exc.tool_args,
                    "args_digest": exc.args_digest,
                    "reason": exc.reason,
                    "completed_tool_calls": completed_tools,
                },
            )
        except Exception:
            AGENT_REQUESTS_TOTAL.labels(agent=agent, mode="inprocess", status="error").inc()
            raise

    async def run_step(
        self,
        agent: AgentName,
        instruction: str,
        *,
        context: ExecutionContext,
        idempotency_key: str,
        timeout_seconds: float,
    ) -> AgentResult:
        output = ""
        completed_tools: list[str] = []
        tool_outputs: list[str] = []
        approval_req: dict[str, object] | None = None
        async for chunk in self.stream_step(
            agent,
            instruction,
            context=context,
            idempotency_key=idempotency_key,
            timeout_seconds=timeout_seconds,
        ):
            if chunk.kind == "final":
                output = chunk.text
                raw_tools = chunk.metadata.get("completed_tool_calls")
                raw_outs = chunk.metadata.get("tool_outputs")
                if isinstance(raw_tools, list):
                    completed_tools = [str(x) for x in raw_tools]
                if isinstance(raw_outs, list):
                    tool_outputs = [str(x) for x in raw_outs]
            elif chunk.kind == "approval_required":
                approval_req = dict(chunk.metadata)
                raw_tools = chunk.metadata.get("completed_tool_calls")
                if isinstance(raw_tools, list):
                    completed_tools = [str(x) for x in raw_tools]
        return AgentResult(
            agent=agent,
            output=output,
            completed_tool_calls=completed_tools,
            tool_outputs=tool_outputs,
            approval_required=approval_req,
        )

    async def aclose(self) -> None:
        return None
