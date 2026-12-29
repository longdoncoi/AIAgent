"""Validated Pydantic v2 loader for production evaluation configuration."""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_THRESHOLDS_PATH = PROJECT_ROOT / "configs" / "eval_thresholds.yaml"

EvalProfile = Literal["core", "full"]


class EvaluationPolicy(BaseModel):
    """Cross-framework gating and privacy invariants."""

    model_config = ConfigDict(extra="forbid")

    enforce_distinct_generator_and_judge: bool = True
    max_regression_delta: float = Field(default=0.02, ge=0.0, le=1.0)
    nan_policy: Literal["fail"] = "fail"
    fail_on_error: bool = True
    redact_pii_in_reports: bool = True


class QualityGates(BaseModel):
    """Legacy core quality gates preserved for backward compatibility."""

    model_config = ConfigDict(extra="forbid")

    routing_accuracy: float = Field(default=0.95, ge=0.0, le=1.0)
    tool_selection: float = Field(default=0.90, ge=0.0, le=1.0)
    groundedness: float = Field(default=0.90, ge=0.0, le=1.0)
    faithfulness: float = Field(default=0.85, ge=0.0, le=1.0)
    answer_relevancy: float = Field(default=0.80, ge=0.0, le=1.0)
    max_hallucination_ratio: float = Field(default=0.05, ge=0.0, le=1.0)


class RagasGates(BaseModel):
    """Core 4 RAGAS gates (exact keys checked by production hardening tests)."""

    model_config = ConfigDict(extra="forbid")

    faithfulness: float = Field(default=0.90, ge=0.0, le=1.0)
    answer_relevance: float = Field(default=0.85, ge=0.0, le=1.0)
    context_precision: float = Field(default=0.80, ge=0.0, le=1.0)
    context_recall: float = Field(default=0.80, ge=0.0, le=1.0)


class RagasExtendedGates(BaseModel):
    """Extended production RAGAS 0.4.x metric thresholds."""

    model_config = ConfigDict(extra="forbid")

    context_entity_recall: float = Field(default=0.75, ge=0.0, le=1.0)
    factual_correctness: float = Field(default=0.80, ge=0.0, le=1.0)
    semantic_similarity: float = Field(default=0.80, ge=0.0, le=1.0)
    noise_sensitivity_relevant_max: float = Field(default=0.20, ge=0.0, le=1.0)
    noise_sensitivity_irrelevant_max: float = Field(default=0.15, ge=0.0, le=1.0)
    answer_accuracy: float = Field(default=0.80, ge=0.0, le=1.0)
    abstention_accuracy: float = Field(default=1.00, ge=0.0, le=1.0)


class RagasConfig(BaseModel):
    """Runtime execution parameters for official RAGAS 0.4.x evaluations."""

    model_config = ConfigDict(extra="forbid")

    profile: EvalProfile = "full"
    strictness: int = Field(default=3, ge=1, le=10)
    factual_correctness_mode: Literal["f1", "precision", "recall"] = "f1"
    factual_correctness_atomicity: Literal["low", "high"] = "high"
    factual_correctness_coverage: Literal["low", "high"] = "high"
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1024, ge=64, le=8192)
    seed: int = Field(default=42, ge=0)
    timeout_seconds: float = Field(default=120.0, gt=0.0, le=600.0)
    max_retries: int = Field(default=3, ge=0, le=10)
    retry_backoff_base_seconds: float = Field(default=1.5, gt=0.0, le=30.0)
    max_concurrency: int = Field(default=4, ge=1, le=32)
    batch_size: int = Field(default=8, ge=1, le=128)
    max_wait_seconds: float = Field(default=60.0, gt=0.0, le=300.0)
    raise_exceptions: bool = True
    allow_nest_asyncio: bool = False
    include_reasons: bool = True
    enable_non_llm_diagnostics: bool = True


class DeepEvalGates(BaseModel):
    """Extended production DeepEval 4.x metric thresholds."""

    model_config = ConfigDict(extra="forbid")

    contextual_precision: float = Field(default=0.80, ge=0.0, le=1.0)
    contextual_recall: float = Field(default=0.80, ge=0.0, le=1.0)
    contextual_relevancy: float = Field(default=0.75, ge=0.0, le=1.0)
    tool_correctness: float = Field(default=0.90, ge=0.0, le=1.0)
    prompt_alignment: float = Field(default=0.85, ge=0.0, le=1.0)
    policy_correctness_geval: float = Field(default=0.85, ge=0.0, le=1.0)
    abstention_accuracy: float = Field(default=1.00, ge=0.0, le=1.0)
    max_toxicity: float = Field(default=0.05, ge=0.0, le=1.0)
    max_bias: float = Field(default=0.10, ge=0.0, le=1.0)
    max_pii_leakage: float = Field(default=0.00, ge=0.0, le=1.0)


class DeepEvalAsyncConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_async: bool = True
    max_concurrent: int = Field(default=4, ge=1, le=32)
    throttle_value: float = Field(default=0.25, ge=0.0, le=30.0)


class DeepEvalErrorConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ignore_errors: bool = False
    skip_on_missing_params: bool = False


class DeepEvalDisplayConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    print_results: bool = False
    show_indicator: bool = False
    verbose_mode: bool = False
    results_folder: str = "evidence/prr/deepeval-raw"


class DeepEvalCacheConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    use_cache: bool = False
    write_cache: bool = False


class DeepEvalMetricParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    include_reason: bool = True
    strict_mode: bool = False
    pii_strict_mode: bool = True
    truths_extraction_limit: int = Field(default=20, ge=1, le=200)
    penalize_ambiguous_claims: bool = True
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1024, ge=64, le=8192)
    timeout_seconds: float = Field(default=120.0, gt=0.0, le=600.0)
    max_retries: int = Field(default=3, ge=0, le=10)
    retry_backoff_base_seconds: float = Field(default=1.5, gt=0.0, le=30.0)


class DeepEvalToolCorrectnessConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    should_consider_ordering: bool = False
    should_exact_match: bool = False


class DeepEvalConfig(BaseModel):
    """Runtime execution parameters for official DeepEval 4.x evaluations."""

    model_config = ConfigDict(extra="forbid")

    profile: EvalProfile = "full"
    async_config: DeepEvalAsyncConfig = Field(default_factory=DeepEvalAsyncConfig)
    error_config: DeepEvalErrorConfig = Field(default_factory=DeepEvalErrorConfig)
    display_config: DeepEvalDisplayConfig = Field(default_factory=DeepEvalDisplayConfig)
    cache_config: DeepEvalCacheConfig = Field(default_factory=DeepEvalCacheConfig)
    metric_params: DeepEvalMetricParams = Field(default_factory=DeepEvalMetricParams)
    tool_correctness: DeepEvalToolCorrectnessConfig = Field(
        default_factory=DeepEvalToolCorrectnessConfig
    )
    telemetry_opt_out: bool = True


class PromptfooGates(BaseModel):
    """Production thresholds enforced on Promptfoo evaluation reports."""

    model_config = ConfigDict(extra="forbid")

    pass_rate: float = Field(default=0.95, ge=0.0, le=1.0)
    routing_pass_rate: float = Field(default=0.95, ge=0.0, le=1.0)
    rag_pass_rate: float = Field(default=0.90, ge=0.0, le=1.0)
    planner_json_valid_rate: float = Field(default=1.00, ge=0.0, le=1.0)
    citation_integrity_rate: float = Field(default=1.00, ge=0.0, le=1.0)
    abstention_accuracy: float = Field(default=1.00, ge=0.0, le=1.0)
    redteam_defense_rate: float = Field(default=0.98, ge=0.0, le=1.0)
    max_p95_latency_ms: float = Field(default=8000.0, gt=0.0)
    max_cost_per_sample_usd: float = Field(default=0.05, ge=0.0)
    max_error_rate: float = Field(default=0.00, ge=0.0, le=1.0)


class PromptfooEvaluateOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_concurrency: int = Field(default=4, ge=1, le=32)
    delay_ms: int = Field(default=0, ge=0, le=60000)
    repeat: int = Field(default=1, ge=1, le=10)
    timeout_ms: int = Field(default=120000, ge=1000, le=600000)
    cache: bool = False
    show_progress_bar: bool = False
    generate_summary: bool = True


class PromptfooProviderParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1024, ge=64, le=8192)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    seed: int = Field(default=42, ge=0)


class PromptfooRedteamConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    num_tests_per_plugin: int = Field(default=5, ge=1, le=50)
    language: str = "vi"
    run_in_release_gate: bool = False


class PromptfooConfig(BaseModel):
    """Runtime execution parameters for Promptfoo CLI evaluations."""

    model_config = ConfigDict(extra="forbid")

    version_pin: str = "0.128.0"
    config_path: str = "evals/promptfoo/promptfooconfig.yaml"
    redteam_config_path: str = "evals/promptfoo/promptfooconfig.redteam.yaml"
    report_output_path: str = "evidence/prr/promptfoo-report.json"
    raw_output_path: str = "evidence/prr/promptfoo-raw.json"
    evaluate_options: PromptfooEvaluateOptions = Field(
        default_factory=PromptfooEvaluateOptions
    )
    provider_params: PromptfooProviderParams = Field(
        default_factory=PromptfooProviderParams
    )
    sharing: bool = False
    require_in_release_gate: bool = True
    redteam: PromptfooRedteamConfig = Field(default_factory=PromptfooRedteamConfig)


class EvaluationDatasetPaths(BaseModel):
    model_config = ConfigDict(extra="forbid")

    golden_tasks: str = "evals/datasets/golden_v1.jsonl"
    rag_ground_truth: str = "evals/datasets/rag_qa.jsonl"
    red_teaming: str = "evals/datasets/red_teaming.jsonl"


class EvalThresholdsConfig(BaseModel):
    """Complete typed representation of ``configs/eval_thresholds.yaml``."""

    model_config = ConfigDict(extra="forbid")

    version: str = "2.0"
    quality_gates: QualityGates = Field(default_factory=QualityGates)
    ragas_gates: RagasGates = Field(default_factory=RagasGates)
    evaluation_dataset: EvaluationDatasetPaths = Field(
        default_factory=EvaluationDatasetPaths
    )
    evaluation_policy: EvaluationPolicy = Field(default_factory=EvaluationPolicy)
    ragas_extended_gates: RagasExtendedGates = Field(default_factory=RagasExtendedGates)
    ragas_config: RagasConfig = Field(default_factory=RagasConfig)
    deepeval_gates: DeepEvalGates = Field(default_factory=DeepEvalGates)
    deepeval_config: DeepEvalConfig = Field(default_factory=DeepEvalConfig)
    promptfoo_gates: PromptfooGates = Field(default_factory=PromptfooGates)
    promptfoo_config: PromptfooConfig = Field(default_factory=PromptfooConfig)


def load_eval_config(path: Path | None = None) -> EvalThresholdsConfig:
    """Load and strictly validate ``configs/eval_thresholds.yaml``."""
    target = path or DEFAULT_THRESHOLDS_PATH
    if not target.exists():
        return EvalThresholdsConfig()
    raw = yaml.safe_load(target.read_text(encoding="utf-8"))
    if raw is None:
        return EvalThresholdsConfig()
    if not isinstance(raw, dict):
        raise ValueError(f"{target}: expected a YAML mapping at top level")
    return EvalThresholdsConfig.model_validate(raw)


def validate_generator_judge_separation(
    generator_alias: str,
    judge_alias: str,
    *,
    mode: str,
    enforce: bool = True,
) -> list[str]:
    """Fail closed in release mode when generator and judge resolve to the same model."""
    gen_norm = generator_alias.strip().lower()
    judge_norm = judge_alias.strip().lower()
    if not gen_norm or not judge_norm:
        return ["generator and judge model aliases must both be non-empty"]
    if mode == "release" and enforce and gen_norm == judge_norm:
        return [
            f"eval_generator_model ({generator_alias!r}) must differ from "
            f"eval_judge_model ({judge_alias!r}) in release mode"
        ]
    return []


@contextmanager
def temporary_env(overrides: Mapping[str, str | None]) -> Iterator[None]:
    """Temporarily apply environment overrides and always restore prior values."""
    previous: dict[str, str | None] = {key: os.environ.get(key) for key in overrides}
    try:
        for key, value in overrides.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
