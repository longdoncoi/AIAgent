"""Regression tests for Group C technical debt remediations (2026-12-17)."""

from __future__ import annotations

import json
import random
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from llama_index.core.schema import NodeWithScore, TextNode

from src.agentic.a2a.executor import A2AAgentExecutor
from src.agentic.core.config import Settings
from src.agentic.orchestrator.hitl_state_machine import (
    HITLPhase,
    HITLStateMachine,
    HITLStepState,
    HITLTransitionError,
)
from src.agentic.orchestrator.state import AgentState, Plan, Step
from src.agentic.rag.reranker import CrossEncoderReranker
from src.agentic.rag.retriever import HybridRetriever
from src.agentic.safety.guardrails import GuardrailManager


def test_c1_guardrails_setting_helper_matches_canonical_settings_defaults() -> None:
    gm = GuardrailManager.__new__(GuardrailManager)
    gm.settings = SimpleNamespace()  # minimal stub without optional fields
    assert gm._setting("semantic_guardrail_timeout_seconds") == Settings.model_fields["semantic_guardrail_timeout_seconds"].default
    assert gm._setting("semantic_guardrail_timeout_seconds") == 8.0


def test_c1_retriever_keyword_score_calls_bm25_with_tenant_id() -> None:
    retriever = HybridRetriever.__new__(HybridRetriever)
    retriever.settings = SimpleNamespace(require_neural_reranker=False)
    node = TextNode(text="MFA policy", metadata={"tenant_id": "t1"})
    calls: list[str | None] = []

    def _fake_corpus(*, tenant_id: str | None = None):
        calls.append(tenant_id)
        return [node], [["mfa", "policy"]], SimpleNamespace(get_scores=lambda _t: [1.0])

    retriever._get_bm25_corpus = _fake_corpus  # type: ignore[method-assign]
    results = retriever.keyword_score("MFA policy", top_k=1, filters={"tenant_id": "t1"})
    assert calls == ["t1"]
    assert len(results) == 1


def test_c1_reranker_register_model_and_no_private_setter() -> None:
    assert CrossEncoderReranker._cross_encoder.fset is None
    mock_model = MagicMock()
    mock_model.predict.return_value = [0.9]
    CrossEncoderReranker.register_model("cross-encoder/test-c1", mock_model)
    try:
        r = CrossEncoderReranker(model_name="cross-encoder/test-c1", top_n=1)
        out = r.rerank("q", [NodeWithScore(node=TextNode(text="hello"), score=0.2)])
        assert out[0].score == 0.9
    finally:
        CrossEncoderReranker.register_model("cross-encoder/test-c1", None)


def test_c2_hitl_state_machine_property_based_invariants() -> None:
    """Seeded randomized property-based test over HITL state transitions."""
    rng = random.Random(20261217)
    for trial in range(150):
        step_id = f"step-{trial % 5}"
        step_state = HITLStepState(step_id=step_id)
        ever_rejected = False
        last_fp = ""

        for op_idx in range(25):
            action = rng.choice(
                [
                    "req_step",
                    "req_tool",
                    "approve_same",
                    "approve_modified",
                    "reject",
                    "check_dispatch",
                ]
            )
            fp = f"fp-{rng.randint(1, 3)}"
            if action == "req_step":
                if ever_rejected:
                    with pytest.raises(HITLTransitionError):
                        step_state.request_step_approval(fp)
                else:
                    step_state.request_step_approval(fp)
                    last_fp = fp
                    assert step_state.phase == HITLPhase.AWAITING_STEP_APPROVAL
            elif action == "req_tool":
                pending = {
                    "step_id": step_id,
                    "tool_name": "code_exec_python",
                    "arguments": {"code": "print(1)"},
                    "args_digest": f"dig-{op_idx}",
                }
                if ever_rejected:
                    with pytest.raises(HITLTransitionError):
                        step_state.request_tool_approval(pending, fp)
                else:
                    step_state.request_tool_approval(pending, fp)
                    last_fp = fp
                    assert step_state.phase == HITLPhase.AWAITING_TOOL_APPROVAL
            elif action in ("approve_same", "approve_modified"):
                modified = action == "approve_modified"
                if ever_rejected or step_state.phase == HITLPhase.IDLE:
                    with pytest.raises(HITLTransitionError):
                        step_state.approve(fp, input_modified=modified)
                else:
                    step_state.approve(fp, input_modified=modified)
                    last_fp = fp
                    assert step_state.pending_tool is None
                    if modified:
                        assert step_state.approved_tool_call is None
                        assert step_state.approved_tool_call_digests == []
            elif action == "reject":
                if step_state.phase == HITLPhase.IDLE:
                    with pytest.raises(HITLTransitionError):
                        step_state.reject()
                else:
                    step_state.reject()
                    ever_rejected = True
                    assert step_state.phase == HITLPhase.REJECTED
                    assert not step_state.can_dispatch(fp)
            else:
                probe_fp = fp
                allowed = step_state.can_dispatch(probe_fp)
                if ever_rejected:
                    assert not allowed
                elif step_state.phase in (HITLPhase.STEP_APPROVED, HITLPhase.TOOL_APPROVED):
                    assert allowed == (probe_fp == last_fp and bool(last_fp))
                else:
                    assert not allowed


def test_c2_hitl_state_machine_preserves_fanout_pending_approvals() -> None:
    plan = Plan(
        goal="fanout",
        steps=[
            Step(
                id="s1",
                description="write file",
                agent="coding",
                input_query="write",
                risk_level="high",
            ),
            Step(
                id="s2",
                description="exec code",
                agent="coding",
                input_query="exec",
                risk_level="high",
            ),
        ],
    )
    state = AgentState(
        plan=plan,
        pending_tool_approvals=[
            {"step_id": "s1", "tool_name": "repo_write_file", "args_digest": "d1"},
            {"step_id": "s2", "tool_name": "code_exec_python", "args_digest": "d2"},
        ],
    )
    machine = HITLStateMachine.from_agent_state(state)
    delta = machine.apply_decision(
        state,
        step=plan.steps[0],
        step_fp="fp-s1",
        pending_tool=state.pending_tool_approvals[0],
        approved=True,
        input_modified=False,
        updated_plan=plan,
    )
    assert delta["hitl_phase"] == HITLPhase.TOOL_APPROVED.value
    assert delta["approved_step_ids"] == ["s1"]
    assert len(delta["pending_tool_approvals"]) == 1
    assert delta["pending_tool_approvals"][0]["step_id"] == "s2"


def test_c3_a2a_executor_execute_matches_base_signature() -> None:
    import inspect

    base_sig = inspect.signature(AgentExecutor.execute)
    sub_sig = inspect.signature(A2AAgentExecutor.execute)
    assert list(sub_sig.parameters.keys()) == list(base_sig.parameters.keys())
    assert issubclass(A2AAgentExecutor, AgentExecutor)
    assert sub_sig.parameters["context"].annotation in (RequestContext, "RequestContext")
    assert sub_sig.parameters["event_queue"].annotation in (EventQueue, "EventQueue")
    assert hasattr(A2AAgentExecutor, "execute_task_request")


def test_c4_architecture_doc_updated_for_thread_id_and_qdrant() -> None:
    arch = Path("Architecture.md").read_text(encoding="utf-8")
    assert "{tenant_id}:{user_id}:{thread_id}" not in arch
    assert "thread:<digest>" in arch
    assert "FAISS" not in arch


def test_c5_temporal_worker_uses_json_logging() -> None:
    import importlib
    import logging

    import src.agentic.workflows.worker as worker_mod
    from src.agentic.observability.logging import JsonLogFormatter

    importlib.reload(worker_mod)

    root_handlers = logging.getLogger().handlers
    assert any(isinstance(h.formatter, JsonLogFormatter) for h in root_handlers)
    formatter = next(h.formatter for h in root_handlers if isinstance(h.formatter, JsonLogFormatter))
    record = worker_mod.logger.makeRecord(
        worker_mod.logger.name,
        logging.INFO,
        __file__,
        1,
        "worker-json-check",
        (),
        None,
    )
    parsed = json.loads(formatter.format(record))
    assert parsed["message"] == "worker-json-check"
    assert parsed["logger"] == "temporal-worker"
