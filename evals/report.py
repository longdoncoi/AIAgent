"""Unified, PII-redacted reporting, dataset hashing and retry helpers for evals."""

from __future__ import annotations

import asyncio
import datetime as dt
import hashlib
import json
import logging
import math
import subprocess
import uuid
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from src.agentic.core.redaction import redact_credentials, redact_pii

logger = logging.getLogger(__name__)

Comparator = Literal[">=", "<="]
EvalTool = Literal["ragas", "deepeval", "promptfoo"]


class DatasetRevision(BaseModel):
    """Frozen content fingerprint for one evaluation JSONL dataset."""

    model_config = ConfigDict(extra="forbid")

    path: str
    sha256: str
    row_count: int = Field(ge=0)
    duplicate_ids: list[str] = Field(default_factory=list)


class MetricSummary(BaseModel):
    """Aggregated threshold, distribution, and regression delta for one metric."""

    model_config = ConfigDict(extra="forbid")

    name: str
    score: float
    threshold: float
    comparator: Comparator = ">="
    passed: bool
    sample_count: int = Field(ge=0)
    nan_count: int = Field(default=0, ge=0)
    error_count: int = Field(default=0, ge=0)
    min_score: float | None = None
    p05_score: float | None = None
    p50_score: float | None = None
    p95_score: float | None = None
    baseline_score: float | None = None
    delta: float | None = None
    advisory: bool = False


class SampleEvaluation(BaseModel):
    """Per-sample record persisted inside structured evaluation reports."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    category: str = "rag"
    scores: dict[str, float] = Field(default_factory=dict)
    passed: bool
    is_proxy: bool = False
    latency_ms: float | None = None
    tokens_in: int = Field(default=0, ge=0)
    tokens_out: int = Field(default=0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0.0)
    reason: str = ""
    error: str = ""


class EvalReport(BaseModel):
    """Machine-readable production evaluation report shared across all 3 tools."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "2.0"
    tool: EvalTool
    mode: Literal["smoke", "release"]
    profile: Literal["core", "full"] = "full"
    commit_sha: str
    timestamp_utc: str = Field(default_factory=lambda: dt.datetime.now(dt.UTC).isoformat())
    environment: str
    dataset_revisions: list[DatasetRevision] = Field(default_factory=list)
    generator_model: str
    judge_model: str
    embedding_model: str = ""
    generator_judge_distinct: bool
    runtime_settings: dict[str, Any] = Field(default_factory=dict)
    metrics: list[MetricSummary] = Field(default_factory=list)
    abstention_accuracy: float | None = None
    failing_case_ids: list[str] = Field(default_factory=list)
    proxy_count: int = Field(default=0, ge=0)
    missing_dependencies: list[str] = Field(default_factory=list)
    latency_p50_ms: float | None = None
    latency_p95_ms: float | None = None
    latency_p99_ms: float | None = None
    total_tokens: int = Field(default=0, ge=0)
    estimated_cost_usd: float = Field(default=0.0, ge=0.0)
    warnings: list[str] = Field(default_factory=list)
    blockers: list[str] = Field(default_factory=list)
    passed: bool
    samples: list[SampleEvaluation] = Field(default_factory=list)


def get_git_sha() -> str:
    """Return the checked-out commit SHA or ``unknown`` if git is unavailable."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def sanitize_text(text: str) -> str:
    """Redact credentials, DSNs, and PII before persisting report or log strings."""
    if not text:
        return ""
    return redact_pii(redact_credentials(text))


def _compute_dataset_revision_sync(path: Path) -> DatasetRevision:
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    seen: set[str] = set()
    duplicates: list[str] = []
    row_count = 0
    for line in raw.decode("utf-8").splitlines():
        if not line.strip():
            continue
        row_count += 1
        record = json.loads(line)
        if isinstance(record, dict) and "id" in record:
            cid = str(record["id"])
            if cid in seen and cid not in duplicates:
                duplicates.append(cid)
            seen.add(cid)
    return DatasetRevision(
        path=path.as_posix(),
        sha256=digest,
        row_count=row_count,
        duplicate_ids=duplicates,
    )


async def compute_dataset_revision(path: Path) -> DatasetRevision:
    """Compute SHA-256 fingerprint and duplicate-ID audit without blocking."""
    return await asyncio.to_thread(_compute_dataset_revision_sync, path)


def compute_percentile(values: Sequence[float], percentile: float) -> float | None:
    """Return nearest-rank percentile for finite values, or ``None`` if empty."""
    finite = sorted(v for v in values if isinstance(v, (int, float)) and math.isfinite(v))
    if not finite:
        return None
    if len(finite) == 1:
        return round(float(finite[0]), 4)
    rank = max(0.0, min(1.0, percentile / 100.0)) * (len(finite) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return round(float(finite[lo]), 4)
    weight = rank - lo
    return round(float(finite[lo] * (1.0 - weight) + finite[hi] * weight), 4)


def build_metric_summary(
    name: str,
    values: Sequence[float],
    *,
    threshold: float,
    comparator: Comparator = ">=",
    nan_count: int = 0,
    error_count: int = 0,
    advisory: bool = False,
) -> MetricSummary:
    """Build a fail-closed ``MetricSummary`` from per-sample measurements."""
    finite = [float(v) for v in values if math.isfinite(v)]
    extra_nan = sum(1 for v in values if math.isnan(v) or math.isinf(v))
    total_nan = nan_count + extra_nan
    if finite:
        mean_val = round(sum(finite) / len(finite), 4)
        min_val: float | None = round(min(finite), 4)
        p05 = compute_percentile(finite, 5.0)
        p50 = compute_percentile(finite, 50.0)
        p95 = compute_percentile(finite, 95.0)
    else:
        mean_val = 0.0
        min_val = p05 = p50 = p95 = None

    if total_nan > 0 or error_count > 0 or not finite:
        threshold_ok = False
    elif comparator == ">=":
        threshold_ok = mean_val >= threshold
    else:
        threshold_ok = mean_val <= threshold

    return MetricSummary(
        name=name,
        score=mean_val,
        threshold=threshold,
        comparator=comparator,
        passed=True if advisory else threshold_ok,
        sample_count=len(finite),
        nan_count=total_nan,
        error_count=error_count,
        min_score=min_val,
        p05_score=p05,
        p50_score=p50,
        p95_score=p95,
        advisory=advisory,
    )


def compare_with_baseline(
    report: EvalReport,
    baseline_path: Path,
    *,
    max_regression_delta: float,
) -> list[str]:
    """Attach baseline deltas to ``report.metrics`` and return regression failures."""
    if not baseline_path.exists():
        return [f"baseline report not found: {baseline_path}"]
    baseline_data = json.loads(baseline_path.read_text(encoding="utf-8"))
    base_metrics = {
        str(m["name"]): float(m["score"])
        for m in baseline_data.get("metrics", [])
        if isinstance(m, dict) and "name" in m and "score" in m
    }
    regressions: list[str] = []
    updated: list[MetricSummary] = []
    for metric in report.metrics:
        base_score = base_metrics.get(metric.name)
        if base_score is None:
            updated.append(metric)
            continue
        delta = round(metric.score - base_score, 4)
        updated.append(metric.model_copy(update={"baseline_score": base_score, "delta": delta}))
        if metric.advisory:
            continue
        if metric.comparator == ">=" and delta < -max_regression_delta:
            regressions.append(
                f"{metric.name} regressed by {delta:+.4f} vs baseline {base_score:.4f} "
                f"(allowed: -{max_regression_delta:.4f})"
            )
        elif metric.comparator == "<=" and delta > max_regression_delta:
            regressions.append(
                f"{metric.name} worsened by {delta:+.4f} vs baseline {base_score:.4f} "
                f"(allowed: +{max_regression_delta:.4f})"
            )
    report.metrics = updated
    return regressions


def _write_report_sync(report: EvalReport, output_path: Path, *, redact: bool) -> None:
    if redact:
        sanitized_samples = [
            s.model_copy(
                update={
                    "reason": sanitize_text(s.reason),
                    "error": sanitize_text(s.error),
                }
            )
            for s in report.samples
        ]
        report = report.model_copy(
            update={
                "samples": sanitized_samples,
                "warnings": [sanitize_text(w) for w in report.warnings],
                "blockers": [sanitize_text(b) for b in report.blockers],
            }
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


async def write_eval_report(
    report: EvalReport,
    output_path: Path,
    *,
    redact: bool = True,
) -> Path:
    """Persist a structured, PII-redacted JSON evaluation report off the event loop."""
    await asyncio.to_thread(_write_report_sync, report, output_path, redact=redact)
    return output_path


def _is_valid_uuid(value: str) -> bool:
    try:
        uuid.UUID(str(value))
        return True
    except (ValueError, TypeError, AttributeError):
        return False


def log_langsmith_report_feedback(
    report: EvalReport,
    run_ids_by_case: dict[str, str] | None = None,
) -> int:
    """Log PII-redacted official metric scores to LangSmith for valid UUID runs."""
    from src.agentic.observability.langsmith_tracer import (
        get_langsmith_client,
        is_langsmith_enabled,
        log_feedback,
    )

    if not is_langsmith_enabled() or get_langsmith_client() is None:
        return 0
    if report.mode == "release" and report.proxy_count > 0:
        return 0

    logged = 0
    mapping = run_ids_by_case or {}
    comment_prefix = sanitize_text(
        f"tool={report.tool} mode={report.mode} profile={report.profile} sha={report.commit_sha[:12]}"
    )
    for sample in report.samples:
        run_id = mapping.get(sample.case_id) or sample.case_id
        if not _is_valid_uuid(run_id):
            continue
        for key, value in sample.scores.items():
            if not math.isfinite(value):
                continue
            ok = log_feedback(
                run_id=run_id,
                key=f"{report.tool}_{key}",
                score=float(value),
                comment=comment_prefix,
            )
            if ok:
                logged += 1
    return logged


async def retry_with_backoff[T](
    operation: Callable[[], Awaitable[T]],
    *,
    max_retries: int = 3,
    base_delay_seconds: float = 1.5,
    label: str = "eval_call",
) -> T:
    """Execute an async evaluation call with bounded exponential backoff."""
    attempt = 0
    while True:
        try:
            return await operation()
        except Exception as exc:
            if attempt >= max_retries:
                raise
            delay = base_delay_seconds * (2**attempt)
            logger.debug(
                "%s failed (attempt %d/%d): %s; retrying in %.2fs",
                label,
                attempt + 1,
                max_retries + 1,
                type(exc).__name__,
                delay,
            )
            await asyncio.sleep(delay)
            attempt += 1
