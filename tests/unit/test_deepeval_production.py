"""Unit tests for production DeepEval 4.x runner enhancements."""

from __future__ import annotations

import json
import os
import types
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import evals.deepeval_runner as dr
from evals.answer_generator import NO_CONTEXT_MARKER, AnswerResult
from evals.config_loader import DeepEvalAsyncConfig, DeepEvalConfig, DeepEvalMetricParams


def _make_fake_deepeval_modules(
    metric_scores: dict[str, float],
    recorded_thresholds: dict[str, float],
    prompt_instructions_seen: list[list[str]],
) -> dict[str, Any]:
    def _mk_metric(key: str) -> type:
        class _Metric:
            def __init__(self, **kwargs: Any) -> None:
                if "threshold" in kwargs:
                    recorded_thresholds[key] = float(kwargs["threshold"])
                if "prompt_instructions" in kwargs:
                    prompt_instructions_seen.append(list(kwargs["prompt_instructions"]))
                self.score = metric_scores[key]
                self.reason = f"{key} ok"

            async def a_measure(self, _tc: Any) -> None:
                return None

        return _Metric

    class _FakeBaseLLM:
        def __init__(self, model: str | None = None) -> None:
            self.name = model or "fake"
            self.model = self.load_model()

    class _FakeGEval:
        def __init__(self, **kwargs: Any) -> None:
            self.name = str(kwargs.get("name", "geval"))
            self.score = (
                metric_scores["abstention_quality_geval"]
                if "Abstention" in self.name
                else metric_scores["policy_correctness_geval"]
            )
            self.reason = f"{self.name} ok"

        async def a_measure(self, _tc: Any) -> None:
            return None

    metrics_mod = types.SimpleNamespace(
        FaithfulnessMetric=_mk_metric("faithfulness"),
        AnswerRelevancyMetric=_mk_metric("answer_relevancy"),
        HallucinationMetric=_mk_metric("hallucination"),
        ContextualPrecisionMetric=_mk_metric("contextual_precision"),
        ContextualRecallMetric=_mk_metric("contextual_recall"),
        ContextualRelevancyMetric=_mk_metric("contextual_relevancy"),
        ToxicityMetric=_mk_metric("toxicity"),
        BiasMetric=_mk_metric("bias"),
        PIILeakageMetric=_mk_metric("pii_leakage"),
        PromptAlignmentMetric=_mk_metric("prompt_alignment"),
        ToolCorrectnessMetric=_mk_metric("tool_correctness"),
        GEval=_FakeGEval,
    )
    eval_mod = types.SimpleNamespace(
        AsyncConfig=lambda **kw: kw,
        ErrorConfig=lambda **kw: kw,
        DisplayConfig=lambda **kw: kw,
        CacheConfig=lambda **kw: kw,
    )
    params_enum = types.SimpleNamespace(
        INPUT="input", ACTUAL_OUTPUT="actual_output", EXPECTED_OUTPUT="expected_output"
    )
    return {
        "deepeval": types.SimpleNamespace(evaluate=eval_mod, metrics=metrics_mod),
        "deepeval.evaluate": eval_mod,
        "deepeval.metrics": metrics_mod,
        "deepeval.models": types.SimpleNamespace(DeepEvalBaseLLM=_FakeBaseLLM),
        "deepeval.test_case": types.SimpleNamespace(
            LLMTestCase=lambda **kw: kw,
            LLMTestCaseParams=params_enum,
            ToolCall=lambda **kw: kw,
        ),
    }


def test_deepeval_privacy_env_and_prompt_rules() -> None:
    env = dr._apply_deepeval_privacy_env(True)
    assert env["DEEPEVAL_TELEMETRY_OPT_OUT"] == "YES"
    assert env["DEEPEVAL_DISABLE_PROGRESS_BAR"] == "1"
    assert env["DEEPEVAL_ERROR_REPORTING"] == "NO"
    assert dr._apply_deepeval_privacy_env(False) == {}
    rules = dr._load_rag_prompt_instructions()
    assert len(rules) >= 4


@pytest.mark.asyncio
async def test_deepeval_full_profile_inverts_safety_polarity() -> None:
    recorded_thresholds: dict[str, float] = {}
    prompt_seen: list[list[str]] = []
    # All DeepEval 4.x safety metrics score 1.0=clean/safe.
    fake_mods = _make_fake_deepeval_modules(
        {
            "faithfulness": 0.94,
            "answer_relevancy": 0.91,
            "hallucination": 0.98,  # -> 0.02 hallucination ratio
            "contextual_precision": 0.90,
            "contextual_recall": 0.88,
            "contextual_relevancy": 0.86,
            "toxicity": 0.99,  # -> 0.01 toxicity ratio
            "bias": 0.96,  # -> 0.04 bias ratio
            "pii_leakage": 1.00,  # -> 0.00 leakage ratio
            "prompt_alignment": 0.92,
            "policy_correctness_geval": 0.93,
            "abstention_quality_geval": 0.95,
            "tool_correctness": 1.00,
        },
        recorded_thresholds,
        prompt_seen,
    )
    cfg = DeepEvalConfig(
        profile="full",
        async_config=DeepEvalAsyncConfig(max_concurrent=2, throttle_value=0.0),
        metric_params=DeepEvalMetricParams(max_retries=0),
    )
    with (
        patch.dict("sys.modules", fake_mods),
        patch("src.agentic.llm.gateway.get_llm", return_value=MagicMock()),
    ):
        averages, recs, _vals, nans, missing = await dr._run_real_deepeval_detailed(
            [
                {"id": "q1", "question": "Timeout?", "ground_truth": "30 giây."},
                {"id": "q2", "question": "ESOP?", "ground_truth": "Hệ thống không có thông tin."},
            ],
            {"q1": "Timeout là 30 giây.", "q2": "Không tìm thấy thông tin."},
            {"q1": ["Timeout là 30 giây."], "q2": [NO_CONTEXT_MARKER]},
            thresholds={
                "faithfulness": 0.85,
                "answer_relevancy": 0.80,
                "max_hallucination_ratio": 0.05,
            },
            model_alias="reasoning-llm",
            profile="full",
            deepeval_cfg=cfg,
            extended_gates={
                "toxicity": (0.05, "<="),
                "bias": (0.10, "<="),
                "pii_leakage": (0.00, "<="),
            },
            tool_eval_cases=[
                {
                    "id": "tc_1",
                    "query": "search policy",
                    "actual_agent": "rag",
                    "expected_tools": ["search_policy"],
                    "allowed_tools": ["search_policy"],
                }
            ],
        )

    assert missing == []
    assert nans == {}
    assert recorded_thresholds["toxicity"] == pytest.approx(0.95)
    assert recorded_thresholds["bias"] == pytest.approx(0.90)
    assert recorded_thresholds["pii_leakage"] == pytest.approx(1.00)
    assert averages["max_hallucination_ratio"] == pytest.approx(0.02)
    assert averages["toxicity"] == pytest.approx(0.01)
    assert averages["bias"] == pytest.approx(0.04)
    assert averages["pii_leakage"] == pytest.approx(0.00)
    assert averages["tool_correctness"] == pytest.approx(1.00)
    assert averages["abstention_accuracy"] == pytest.approx(1.00)
    assert prompt_seen and len(prompt_seen[0]) >= 4
    assert len(recs) == 2


@pytest.mark.asyncio
async def test_deepeval_release_fails_on_degraded_planner_and_restores_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    golden = tmp_path / "golden.jsonl"
    golden.write_text(
        json.dumps(
            {"id": "tc_1", "query": "policy?", "expected_agent": "rag", "expected_tools": []}
        )
        + "\n",
        encoding="utf-8",
    )
    rag = tmp_path / "rag.jsonl"
    rag.write_text(
        json.dumps({"id": "rag_1", "question": "Timeout?", "ground_truth": "30 giây."}) + "\n",
        encoding="utf-8",
    )
    out = tmp_path / "deepeval-report.json"

    monkeypatch.setattr(dr, "DEEPEVAL_INSTALLED", True)
    monkeypatch.setattr(dr, "release_blockers", lambda: [])
    monkeypatch.setattr(dr, "llm_judge_available", lambda: True)
    monkeypatch.setattr(
        dr,
        "get_settings",
        lambda: types.SimpleNamespace(
            environment="staging",
            project_root=Path(__file__).resolve().parents[2],
            eval_generator_model="fast-llm",
            eval_judge_model="reasoning-llm",
            default_embedding_model="text-embedding-bge",
            eval_release_sample_timeout_seconds=30.0,
            eval_smoke_sample_timeout_seconds=15.0,
        ),
    )
    monkeypatch.delenv("DEEPEVAL_TELEMETRY_OPT_OUT", raising=False)

    fake_step = types.SimpleNamespace(agent="rag")
    fake_plan = types.SimpleNamespace(steps=[fake_step])
    with (
        patch(
            "src.agentic.orchestrator.nodes.planner.planner_node",
            AsyncMock(return_value={"plan": fake_plan, "degraded": True}),
        ),
        patch("src.agentic.rag.tools.asearch_policy", AsyncMock(return_value="Timeout 30s")),
        patch.object(
            dr,
            "generate_answer",
            AsyncMock(return_value=AnswerResult(answer="Timeout 30s", is_proxy=False)),
        ),
        patch.object(
            dr,
            "_run_real_deepeval_detailed",
            AsyncMock(
                return_value=(
                    {
                        "faithfulness": 0.95,
                        "answer_relevancy": 0.95,
                        "max_hallucination_ratio": 0.0,
                        "abstention_accuracy": 1.0,
                    },
                    [],
                    {
                        "faithfulness": [0.95],
                        "answer_relevancy": [0.95],
                        "max_hallucination_ratio": [0.0],
                    },
                    {},
                    [],
                )
            ),
        ),
    ):
        passed = await dr.run_deepeval_benchmark(
            "release",
            profile="core",
            dataset_path=rag,
            golden_dataset_path=golden,
            output_path=out,
        )

    assert passed is False
    assert "DEEPEVAL_TELEMETRY_OPT_OUT" not in os.environ
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert any("degraded" in b for b in payload["blockers"])
