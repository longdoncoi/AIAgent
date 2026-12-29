"""Unit tests for production RAGAS 0.4.x runner enhancements."""

from __future__ import annotations

import json
import math
import types
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import evals.ragas_runner as rr
from evals.answer_generator import NO_CONTEXT_MARKER, AnswerResult
from evals.config_loader import RagasConfig
from src.agentic.core.config import Settings

ROOT = Path(__file__).resolve().parents[2]


def _make_fake_ragas_modules(
    scores_by_name: dict[str, float],
    *,
    client_holder: dict[str, Any],
    llm_model_seen: list[str],
) -> dict[str, Any]:
    class _FakeScore:
        def __init__(self, value: float, reason: str = "ok") -> None:
            self.value = value
            self.reason = reason

    def _mk_metric(metric_key: str) -> type:
        class _Metric:
            def __init__(self, **kwargs: Any) -> None:
                self.kwargs = kwargs

            async def ascore(self, **kwargs: Any) -> _FakeScore:
                return _FakeScore(scores_by_name[metric_key], f"{metric_key} verified")

        return _Metric

    class _FakeAsyncOpenAI:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs
            self.close = AsyncMock()
            client_holder["client"] = self

    def _fake_llm_factory(model: str, **kwargs: Any) -> MagicMock:
        llm_model_seen.append(model)
        return MagicMock(model=model, kwargs=kwargs)

    collections_mod = types.SimpleNamespace(
        Faithfulness=_mk_metric("faithfulness"),
        AnswerRelevancy=_mk_metric("answer_relevance"),
        ContextPrecision=_mk_metric("context_precision"),
        ContextRecall=_mk_metric("context_recall"),
        ContextEntityRecall=_mk_metric("context_entity_recall"),
        FactualCorrectness=_mk_metric("factual_correctness"),
        SemanticSimilarity=_mk_metric("semantic_similarity"),
        NoiseSensitivity=_mk_metric("noise_sensitivity_relevant"),
        AnswerAccuracy=_mk_metric("answer_accuracy"),
        NonLLMContextPrecisionWithReference=_mk_metric("non_llm_context_precision"),
        NonLLMContextRecall=_mk_metric("non_llm_context_recall"),
    )
    return {
        "openai": types.SimpleNamespace(AsyncOpenAI=_FakeAsyncOpenAI),
        "ragas": types.SimpleNamespace(RunConfig=lambda **kw: kw),
        "ragas.llms": types.SimpleNamespace(llm_factory=_fake_llm_factory),
        "ragas.embeddings": types.SimpleNamespace(),
        "ragas.embeddings.base": types.SimpleNamespace(
            BaseRagasEmbedding=object,
            embedding_factory=lambda *a, **kw: MagicMock(),
        ),
        "ragas.metrics": types.SimpleNamespace(collections=collections_mod),
        "ragas.metrics.collections": collections_mod,
    }


@pytest.mark.asyncio
async def test_ragas_detailed_uses_eval_judge_model_and_full_metrics() -> None:
    holder: dict[str, Any] = {}
    seen_models: list[str] = []
    fake_mods = _make_fake_ragas_modules(
        {
            "faithfulness": 0.94,
            "answer_relevance": 0.90,
            "context_precision": 0.88,
            "context_recall": 0.86,
            "context_entity_recall": 0.82,
            "factual_correctness": 0.87,
            "semantic_similarity": 0.91,
            "noise_sensitivity_relevant": 0.08,
            "answer_accuracy": 0.89,
            "non_llm_context_precision": 0.70,
            "non_llm_context_recall": 0.75,
        },
        client_holder=holder,
        llm_model_seen=seen_models,
    )
    settings = Settings(
        eval_generator_model="fast-llm",
        eval_judge_model="custom-judge-llm",
        default_reasoning_model="other-model",
        default_embedding_model="text-embedding-bge",
        litellm_base_url="http://localhost:4000/v1",
        litellm_api_key="test-key",
    )
    samples = [
        {"id": "rag_01", "question": "Timeout?", "ground_truth": "30 giây."},
        {
            "id": "rag_02",
            "question": "ESOP 2030?",
            "ground_truth": "Hệ thống không có thông tin.",
        },
    ]
    answers = {"rag_01": "Timeout là 30 giây.", "rag_02": "Không tìm thấy thông tin."}
    contexts = {"rag_01": ["Timeout là 30 giây."], "rag_02": [NO_CONTEXT_MARKER]}

    with patch.dict("sys.modules", fake_mods):
        averages, recs, values, nans, missing = await rr._run_real_ragas_detailed(
            samples,
            answers,
            contexts,
            settings,
            cfg=RagasConfig(max_concurrency=2, max_retries=0),
            profile="full",
        )

    assert seen_models == ["custom-judge-llm"]
    assert holder["client"].close.await_count == 1
    assert missing == []
    assert nans == {}
    assert averages["faithfulness"] == pytest.approx(0.94)
    assert averages["factual_correctness"] == pytest.approx(0.87)
    assert averages["abstention_accuracy"] == pytest.approx(1.0)
    assert "non_llm_context_precision" in values
    assert len(recs) == 2


@pytest.mark.asyncio
async def test_ragas_detailed_rejects_nan_fail_closed() -> None:
    holder: dict[str, Any] = {}
    fake_mods = _make_fake_ragas_modules(
        {
            "faithfulness": math.nan,
            "answer_relevance": 0.9,
            "context_precision": 0.9,
            "context_recall": 0.9,
        },
        client_holder=holder,
        llm_model_seen=[],
    )
    settings = Settings(
        eval_generator_model="fast-llm",
        eval_judge_model="reasoning-llm",
        litellm_base_url="http://localhost:4000/v1",
        litellm_api_key="test-key",
    )
    with patch.dict("sys.modules", fake_mods):
        with pytest.raises(RuntimeError, match="NaN"):
            await rr._run_real_ragas_detailed(
                [{"id": "q1", "question": "Q", "ground_truth": "A"}],
                {"q1": "A"},
                {"q1": ["A"]},
                settings,
                cfg=RagasConfig(max_retries=0),
                profile="core",
            )
    assert holder["client"].close.await_count == 1


@pytest.mark.asyncio
async def test_ragas_release_skips_local_evaluator_and_writes_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = tmp_path / "rag.jsonl"
    dataset.write_text(
        json.dumps({"id": "rag_01", "question": "Timeout?", "ground_truth": "30 giây."}) + "\n",
        encoding="utf-8",
    )
    out = tmp_path / "ragas-report.json"

    fake_settings = types.SimpleNamespace(
        environment="staging",
        project_root=ROOT,
        eval_generator_model="fast-llm",
        eval_judge_model="reasoning-llm",
        default_embedding_model="text-embedding-bge",
        ragas_faithfulness_threshold=0.80,
        ragas_answer_relevance_threshold=0.80,
        ragas_context_precision_threshold=0.75,
        ragas_context_recall_threshold=0.75,
    )
    monkeypatch.setattr(rr, "RAGAS_INSTALLED", True)
    monkeypatch.setattr(rr, "get_settings", lambda: fake_settings)
    monkeypatch.setattr(rr, "release_blockers", lambda: [])
    monkeypatch.setattr(rr, "llm_judge_available", lambda: True)
    monkeypatch.setattr(rr, "asearch_policy", AsyncMock(return_value="Timeout là 30 giây."))
    monkeypatch.setattr(
        rr,
        "generate_answer",
        AsyncMock(return_value=AnswerResult(answer="Timeout là 30 giây.", is_proxy=False)),
    )
    local_eval_spy = MagicMock()
    monkeypatch.setattr(rr.RagasLocalEvaluator, "evaluate_faithfulness", local_eval_spy)
    monkeypatch.setattr(
        rr,
        "_run_real_ragas_detailed",
        AsyncMock(
            return_value=(
                {
                    "faithfulness": 0.95,
                    "answer_relevance": 0.90,
                    "context_precision": 0.85,
                    "context_recall": 0.85,
                    "abstention_accuracy": 1.0,
                },
                [],
                {
                    "faithfulness": [0.95],
                    "answer_relevance": [0.90],
                    "context_precision": [0.85],
                    "context_recall": [0.85],
                },
                {},
                [],
            )
        ),
    )

    with patch("src.agentic.cache.rag_cache.get_rag_cache", return_value=MagicMock()):
        passed = await rr.run_ragas_benchmark(
            "release", profile="core", dataset_path=dataset, output_path=out
        )

    assert passed is True
    assert local_eval_spy.call_count == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["tool"] == "ragas"
    assert payload["mode"] == "release"
    assert payload["generator_judge_distinct"] is True
    assert payload["dataset_revisions"][0]["row_count"] == 1
    assert payload["passed"] is True
