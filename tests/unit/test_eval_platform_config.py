"""Unit tests for shared evaluation config loader, dataset hashing and reporting."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from pydantic import ValidationError

from evals.config_loader import (
    EvalThresholdsConfig,
    load_eval_config,
    temporary_env,
    validate_generator_judge_separation,
)
from evals.report import (
    EvalReport,
    SampleEvaluation,
    build_metric_summary,
    compare_with_baseline,
    compute_dataset_revision,
    compute_percentile,
    log_langsmith_report_feedback,
    write_eval_report,
)

ROOT = Path(__file__).resolve().parents[2]


def test_load_eval_config_preserves_legacy_gates_and_adds_production_sections() -> None:
    cfg = load_eval_config()
    assert cfg.ragas_gates.model_dump() == {
        "faithfulness": 0.90,
        "answer_relevance": 0.85,
        "context_precision": 0.80,
        "context_recall": 0.80,
    }
    assert cfg.quality_gates.groundedness >= 0.90
    assert cfg.evaluation_policy.enforce_distinct_generator_and_judge is True
    assert cfg.ragas_config.profile == "full"
    assert cfg.deepeval_config.telemetry_opt_out is True
    assert cfg.deepeval_config.cache_config.use_cache is False
    assert cfg.promptfoo_config.sharing is False
    assert cfg.promptfoo_config.version_pin == "0.128.0"


def test_eval_config_forbids_unknown_keys_and_invalid_bounds(tmp_path: Path) -> None:
    bad_unknown = tmp_path / "bad_unknown.yaml"
    bad_unknown.write_text("unknown_top_key: 1\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_eval_config(bad_unknown)

    with pytest.raises(ValidationError):
        EvalThresholdsConfig.model_validate({"ragas_extended_gates": {"factual_correctness": 1.5}})


def test_validate_generator_judge_separation() -> None:
    assert validate_generator_judge_separation("fast-llm", "reasoning-llm", mode="release") == []
    assert validate_generator_judge_separation("fast-llm", "fast-llm", mode="smoke") == []
    assert validate_generator_judge_separation(
        "fast-llm", "fast-llm", mode="release", enforce=False
    ) == []
    blockers = validate_generator_judge_separation("fast-llm", "FAST-LLM", mode="release")
    assert len(blockers) == 1
    assert "must differ" in blockers[0]
    assert validate_generator_judge_separation("", "reasoning-llm", mode="release")


def test_temporary_env_restores_values_on_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EVAL_TEST_EXISTING", "orig")
    monkeypatch.delenv("EVAL_TEST_NEW", raising=False)
    with pytest.raises(RuntimeError, match="boom"):
        with temporary_env({"EVAL_TEST_EXISTING": "temp", "EVAL_TEST_NEW": "added"}):
            assert os.environ["EVAL_TEST_EXISTING"] == "temp"
            assert os.environ["EVAL_TEST_NEW"] == "added"
            raise RuntimeError("boom")
    assert os.environ["EVAL_TEST_EXISTING"] == "orig"
    assert "EVAL_TEST_NEW" not in os.environ


@pytest.mark.asyncio
async def test_compute_dataset_revision_hashes_and_detects_duplicates(tmp_path: Path) -> None:
    golden_rev = await compute_dataset_revision(ROOT / "evals" / "datasets" / "golden_v1.jsonl")
    rag_rev = await compute_dataset_revision(ROOT / "evals" / "datasets" / "rag_qa.jsonl")
    rt_rev = await compute_dataset_revision(ROOT / "evals" / "datasets" / "red_teaming.jsonl")
    assert golden_rev.row_count == 100
    assert rag_rev.row_count == 50
    assert rt_rev.row_count == 60
    assert len(golden_rev.sha256) == 64

    dup = tmp_path / "dup.jsonl"
    dup.write_text('{"id":"x1","q":"a"}\n{"id":"x1","q":"b"}\n{"id":"x2","q":"c"}\n', encoding="utf-8")
    dup_rev = await compute_dataset_revision(dup)
    assert dup_rev.row_count == 3
    assert dup_rev.duplicate_ids == ["x1"]


def test_build_metric_summary_and_percentiles_fail_closed() -> None:
    assert compute_percentile([], 95.0) is None
    assert compute_percentile([10.0, 20.0, 30.0, 40.0], 50.0) == pytest.approx(25.0)

    ok = build_metric_summary("faithfulness", [0.9, 0.95, 0.92], threshold=0.90)
    assert ok.passed is True
    assert ok.nan_count == 0

    with_nan = build_metric_summary("faithfulness", [0.95, math.nan], threshold=0.90)
    assert with_nan.passed is False
    assert with_nan.nan_count == 1

    with_err = build_metric_summary("faithfulness", [0.99], threshold=0.90, error_count=1)
    assert with_err.passed is False

    lower_ok = build_metric_summary("noise", [0.05, 0.10], threshold=0.15, comparator="<=")
    assert lower_ok.passed is True
    lower_fail = build_metric_summary("noise", [0.25], threshold=0.15, comparator="<=")
    assert lower_fail.passed is False

    advisory = build_metric_summary("diag", [0.1], threshold=0.9, advisory=True)
    assert advisory.passed is True


def test_compare_with_baseline_detects_regressions_in_both_directions(tmp_path: Path) -> None:
    baseline_file = tmp_path / "baseline.json"
    baseline_file.write_text(
        json.dumps(
            {
                "metrics": [
                    {"name": "faithfulness", "score": 0.95},
                    {"name": "max_hallucination_ratio", "score": 0.02},
                    {"name": "diag", "score": 0.90},
                ]
            }
        ),
        encoding="utf-8",
    )
    report = EvalReport(
        tool="ragas",
        mode="release",
        commit_sha="abc123",
        environment="staging",
        generator_model="fast-llm",
        judge_model="reasoning-llm",
        generator_judge_distinct=True,
        metrics=[
            build_metric_summary("faithfulness", [0.90], threshold=0.85, comparator=">="),
            build_metric_summary(
                "max_hallucination_ratio", [0.06], threshold=0.10, comparator="<="
            ),
            build_metric_summary("diag", [0.10], threshold=0.0, advisory=True),
        ],
        passed=True,
    )
    regressions = compare_with_baseline(report, baseline_file, max_regression_delta=0.02)
    assert len(regressions) == 2
    assert any("faithfulness" in r for r in regressions)
    assert any("max_hallucination_ratio" in r for r in regressions)
    assert report.metrics[0].baseline_score == pytest.approx(0.95)
    assert report.metrics[0].delta == pytest.approx(-0.05)


@pytest.mark.asyncio
async def test_write_eval_report_redacts_pii_and_credentials(tmp_path: Path) -> None:
    out = tmp_path / "report.json"
    report = EvalReport(
        tool="deepeval",
        mode="release",
        commit_sha="deadbeef",
        environment="staging",
        generator_model="fast-llm",
        judge_model="reasoning-llm",
        generator_judge_distinct=True,
        warnings=["contact alice@example.com for details"],
        blockers=["failed connecting to postgresql://admin:supersecret@db.internal:5432/app"],
        passed=False,
        samples=[
            SampleEvaluation(
                case_id="c1",
                scores={"faithfulness": 0.9},
                passed=True,
                reason="email bob@example.com leaked token sk-1234567890abcdefghijklmn",
            )
        ],
    )
    await write_eval_report(report, out, redact=True)
    text = out.read_text(encoding="utf-8")
    assert "alice@example.com" not in text
    assert "bob@example.com" not in text
    assert "supersecret" not in text
    assert "sk-1234567890abcdefghijklmn" not in text


def test_log_langsmith_report_feedback_respects_proxy_and_uuid() -> None:
    valid_uuid = "11111111-2222-3333-4444-555555555555"
    report = EvalReport(
        tool="ragas",
        mode="release",
        commit_sha="abc123456789",
        environment="staging",
        generator_model="fast-llm",
        judge_model="reasoning-llm",
        generator_judge_distinct=True,
        proxy_count=0,
        passed=True,
        samples=[
            SampleEvaluation(case_id="rag_01", scores={"faithfulness": 0.95}, passed=True),
            SampleEvaluation(case_id="rag_02", scores={"faithfulness": 0.91}, passed=True),
        ],
    )
    with (
        patch("src.agentic.observability.langsmith_tracer.is_langsmith_enabled", return_value=True),
        patch("src.agentic.observability.langsmith_tracer.get_langsmith_client", return_value=MagicMock()),
        patch("src.agentic.observability.langsmith_tracer.log_feedback", return_value=True) as mock_log,
    ):
        assert log_langsmith_report_feedback(report, {"rag_01": valid_uuid}) == 1
        mock_log.assert_called_once()
        assert mock_log.call_args.kwargs["run_id"] == valid_uuid
        assert mock_log.call_args.kwargs["key"] == "ragas_faithfulness"

        # Proxy answers in release mode must never emit feedback.
        proxy_report = report.model_copy(update={"proxy_count": 1})
        assert log_langsmith_report_feedback(proxy_report, {"rag_01": valid_uuid}) == 0
