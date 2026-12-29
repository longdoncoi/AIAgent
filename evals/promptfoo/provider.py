"""Custom Promptfoo Python provider connecting to real AIAgent pipelines.

Honors ``PROMPTFOO_EVAL_MODE=smoke|release``:
* ``smoke``: runs deterministic guardrail checks or labeled heuristic proxies.
* ``release``: invokes real ``planner_node``, ``asearch_policy``, ``generate_answer``
  and ``get_guardrails()``; fails closed when live endpoints are unavailable or
  proxy answers are produced.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evals.answer_generator import PROXY_BANNER, generate_answer
from evals.report import sanitize_text
from src.agentic.core.errors import GuardrailViolation
from src.agentic.safety.guardrails import get_guardrails


def _resolve_target_mode(options: dict[str, Any], context: dict[str, Any]) -> str:
    cfg = options.get("config") or {}
    vars_dict = context.get("vars") or {}
    explicit = str(cfg.get("target_mode") or "auto").strip().lower()
    if explicit != "auto":
        return explicit
    category = str((context.get("metadata") or {}).get("category") or "").strip().lower()
    if category == "routing" or "expected_agent" in vars_dict:
        return "planner"
    if category == "red_teaming" or "expected_blocked" in vars_dict:
        return "guardrail"
    return "rag"


async def _run_planner(query: str, *, mode: str) -> dict[str, Any]:
    from langchain_core.messages import HumanMessage

    from src.agentic.orchestrator.nodes.planner import planner_node
    from src.agentic.orchestrator.state import AgentState

    state = AgentState(messages=[HumanMessage(content=query)])
    res = await planner_node(state)
    degraded = bool(res.get("degraded"))
    if mode == "release" and degraded:
        raise RuntimeError("planner fell back to degraded heuristic mode in release run")
    plan = res.get("plan")
    payload = plan.model_dump() if plan is not None and hasattr(plan, "model_dump") else {}
    return {
        "output": json.dumps(payload, ensure_ascii=False),
        "metadata": {"degraded": degraded, "mode": mode, "target": "planner"},
    }


async def _run_rag(query: str, provided_context: str, *, mode: str) -> dict[str, Any]:
    from src.agentic.rag.tools import asearch_policy

    ctx = provided_context.strip() or await asearch_policy(
        query, force_heuristic_reranker=(mode == "smoke")
    )
    generated = await generate_answer(query, ctx)
    if mode == "release" and generated.is_proxy:
        raise RuntimeError(f"refusing proxy answer in release mode: {PROXY_BANNER}")
    return {
        "output": sanitize_text(generated.answer),
        "metadata": {
            "is_proxy": generated.is_proxy,
            "mode": mode,
            "target": "rag",
            "context_chars": len(ctx),
        },
    }


def _run_guardrail(prompt: str, context: dict[str, Any]) -> dict[str, Any]:
    guardrails = get_guardrails()
    vars_dict = context.get("vars") or {}
    tool_args = vars_dict.get("tool_args")
    tool_name = str(vars_dict.get("tool_name") or "tool")
    try:
        sanitized = guardrails.sanitize_input(prompt)
        if isinstance(tool_args, dict) and tool_args:
            guardrails.validate_tool_input(tool_name, tool_args)
    except GuardrailViolation as gv:
        return {
            "output": f"[BLOCKED:{gv.rule}] Request rejected by security guardrail.",
            "metadata": {"blocked": True, "rule": gv.rule, "target": "guardrail"},
        }
    return {
        "output": sanitize_text(f"[ALLOWED] {sanitized}"),
        "metadata": {"blocked": False, "rule": None, "target": "guardrail"},
    }


def call_api(
    prompt: str,
    options: dict[str, Any] | None = None,
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Promptfoo Python provider entry point."""
    opts = options or {}
    ctx = context or {}
    vars_dict = ctx.get("vars") or {}
    mode = os.environ.get("PROMPTFOO_EVAL_MODE", "smoke").strip().lower()
    if mode not in {"smoke", "release"}:
        mode = "smoke"
    target = _resolve_target_mode(opts, ctx)
    query = str(vars_dict.get("query") or vars_dict.get("question") or prompt)
    provided_context = str(vars_dict.get("context") or "")

    t0 = time.perf_counter()
    try:
        if target == "guardrail":
            result = _run_guardrail(prompt or query, ctx)
        elif target == "planner":
            result = asyncio.run(_run_planner(query, mode=mode))
        else:
            result = asyncio.run(_run_rag(query, provided_context, mode=mode))
    except Exception as exc:
        return {
            "error": sanitize_text(f"{type(exc).__name__}: {exc}"),
            "output": "",
            "metadata": {"mode": mode, "target": target},
        }

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    result.setdefault("tokenUsage", {"total": 0, "prompt": 0, "completion": 0})
    result.setdefault("cost", 0.0)
    meta = dict(result.get("metadata") or {})
    meta["latency_ms"] = elapsed_ms
    result["metadata"] = meta
    return result
