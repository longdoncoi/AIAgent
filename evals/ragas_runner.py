"""RAGAS evaluation suite with an honest split between smoke and release modes.

Evaluates RAG and Multi-Agent pipelines with canonical and extended RAGAS 0.4.x metrics:
1. Core 4: Faithfulness, Answer Relevance, Context Precision, Context Recall.
2. Extended (profile=``full``): Context Entity Recall, Factual Correctness,
   Semantic Similarity, Noise Sensitivity (relevant & irrelevant), Answer Accuracy,
   and advisory non-LLM diagnostics.

* ``smoke`` (default): deterministic heuristic approximations, clearly labeled
  ``heuristic proxy — not a release-quality measurement``.
* ``release``: uses the official ``ragas`` library with a distinct LLM judge and
  embeddings, bounded concurrency, exponential-backoff retries, strict NaN/error
  rejection, structured PII-redacted reporting, and baseline delta checks.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import inspect
import logging
import math
import re
import sys
import time
import uuid
from pathlib import Path
from typing import Any, cast

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import yaml
from pydantic import BaseModel, Field

from evals.answer_generator import (
    PROXY_BANNER,
    generate_answer,
    is_empty_retrieval,
    llm_judge_available,
    release_blockers,
)
from evals.config_loader import EvalProfile, RagasConfig, load_eval_config, temporary_env
from evals.dataset_io import load_jsonl
from evals.report import (
    EvalReport,
    MetricSummary,
    SampleEvaluation,
    build_metric_summary,
    compare_with_baseline,
    compute_dataset_revision,
    compute_percentile,
    get_git_sha,
    log_langsmith_report_feedback,
    retry_with_backoff,
    sanitize_text,
    write_eval_report,
)
from evals.run_eval import resolve_mode
from src.agentic.core.config import get_settings
from src.agentic.observability.langsmith_tracer import (
    get_langsmith_client,
    is_langsmith_enabled,
    log_feedback,
    sync_evaluation_dataset,
)
from src.agentic.rag.tools import asearch_policy

logger = logging.getLogger(__name__)

RAGAS_INSTALLED = importlib.util.find_spec("ragas") is not None
DEFAULT_RAGAS_REPORT_PATH = PROJECT_ROOT / "evidence" / "prr" / "ragas-report.json"
DEFAULT_RAGAS_SMOKE_REPORT_PATH = PROJECT_ROOT / "evidence" / "prr" / "ragas-smoke-report.json"

# Smoke-only thresholds — never used by the release gate.
SMOKE_THRESHOLDS = {
    "faithfulness": 0.40,
    "answer_relevance": 0.50,
    "context_precision": 0.40,
    "context_recall": 0.40,
}

NEGATIVE_GT_MARKERS = (
    "không có thông tin",
    "không tìm thấy",
    "no relevant",
    "chưa có quy định",
)
REFUSAL_MARKERS = (
    *NEGATIVE_GT_MARKERS,
    "không có",
    "không được quy định",
    "không đề cập",
    "không chứa",
    "chưa có thông tin",
    "no information",
    "does not contain",
    "not mentioned",
    "không rõ",
)


def _is_valid_uuid(value: str) -> bool:
    try:
        uuid.UUID(str(value))
        return True
    except (ValueError, TypeError, AttributeError):
        return False


def _is_negative_ground_truth(ground_truth: str) -> bool:
    lowered = ground_truth.lower()
    return any(marker in lowered for marker in NEGATIVE_GT_MARKERS)


def _looks_like_refusal(answer: str) -> bool:
    lowered = answer.lower()
    return any(marker in lowered for marker in REFUSAL_MARKERS)


_CITATIONS_BLOCK_RE = re.compile(r"\n*\[CITATIONS\]\s*.*?\[/CITATIONS\]\s*$", re.DOTALL)
_DOC_SOURCE_SPLIT_RE = re.compile(r"(?=^--- Document Source \[\d+\]: )", re.MULTILINE)


def _parse_retrieved_contexts(retrieved_raw: str) -> list[str]:
    """Extract clean retrieved document chunks from ``search_policy`` output."""
    stripped = _CITATIONS_BLOCK_RE.sub("", retrieved_raw or "").strip()
    if not stripped:
        return []
    if is_empty_retrieval(stripped):
        return [stripped]
    chunks = [c.strip() for c in _DOC_SOURCE_SPLIT_RE.split(stripped) if c.strip()]
    return chunks or [stripped]


# ------------------------------------------------------------------------------
# 1. Structured schemas for RAGAS judges
# ------------------------------------------------------------------------------
class RagasFaithfulnessOutput(BaseModel):
    reasoning: str = Field(description="Step-by-step factual verification against contexts")
    unsupported_claims: list[str] = Field(
        default_factory=list, description="Extracted claims contradicting or absent from context"
    )
    faithfulness: float = Field(ge=0.0, le=1.0, description="Ratio of claims supported by context")


class RagasAnswerRelevanceOutput(BaseModel):
    reasoning: str = Field(description="Explanation of relevance to the original prompt")
    answer_relevance: float = Field(
        ge=0.0, le=1.0, description="Relevance score between 0.0 and 1.0"
    )


class RagasContextPrecisionOutput(BaseModel):
    reasoning: str = Field(description="Explanation of ranking precision")
    relevant_chunks: list[int] = Field(
        default_factory=list, description="0-indexed positions of relevant chunks"
    )
    context_precision: float = Field(ge=0.0, le=1.0, description="Relevance of retrieved chunks")


class RagasContextRecallOutput(BaseModel):
    reasoning: str = Field(description="Explanation of recall coverage")
    missing_points: list[str] = Field(
        default_factory=list, description="Ground truth statements missing from contexts"
    )
    context_recall: float = Field(
        ge=0.0, le=1.0, description="Ratio of ground-truth statements found in contexts"
    )


class RagasSampleResult(BaseModel):
    id: str
    question: str
    faithfulness: float
    answer_relevance: float
    context_precision: float
    context_recall: float
    passed: bool


# ------------------------------------------------------------------------------
# 2. Local heuristic RAGAS evaluator (smoke only)
# ------------------------------------------------------------------------------
def _tokenize(text: str) -> list[str]:
    """Extract alphanumeric tokens with punctuation stripped, filtering single chars."""
    return [w.lower() for w in re.findall(r"\w+", text) if len(w) >= 2]


class RagasLocalEvaluator:
    """Heuristic RAGAS-style evaluator (smoke only; NOT official RAGAS metrics)."""

    def __init__(self, model_alias: str | None = None) -> None:
        self.settings = get_settings()
        self.model_alias = model_alias or self.settings.eval_judge_model

    def _is_llm_online(self) -> bool:
        return get_settings().environment != "test" and llm_judge_available()

    async def evaluate_faithfulness(self, question: str, contexts: list[str], answer: str) -> float:
        """Compute RAGAS faithfulness: fraction of claims in answer supported by contexts."""
        if not answer.strip() or not contexts:
            return 0.0

        if is_empty_retrieval(contexts):
            return 1.0 if _looks_like_refusal(answer) else 0.0

        joined_ctx = "\n---\n".join(contexts)

        if self._is_llm_online():
            try:
                from src.agentic.llm.gateway import get_llm

                llm = get_llm(alias=self.model_alias, temperature=0.0, max_tokens=512, timeout=120.0)
                structured = llm.with_structured_output(RagasFaithfulnessOutput)
                prompt = (
                    "You are an impartial evaluator measuring FAITHFULNESS.\n"
                    f"Contexts:\n{joined_ctx}\n\n"
                    f"Answer:\n{answer}\n\n"
                    "Evaluate whether every factual claim in the answer is supported by the contexts. "
                    "Accept valid paraphrases or minor wording differences (such as omitting a quantifier); "
                    "only count contradictions or invented facts as unsupported."
                )
                res = await structured.ainvoke(prompt)
                if isinstance(res, RagasFaithfulnessOutput):
                    return round(res.faithfulness, 3)
            except Exception as e:
                logger.debug("Faithfulness LLM evaluation timed out or failed: %s", e)

        ans_tokens = _tokenize(answer)
        if not ans_tokens:
            return 1.0
        ctx_lower = joined_ctx.lower()
        supported = sum(1 for token in ans_tokens if token in ctx_lower)
        return round(float(supported / len(ans_tokens)), 3)

    async def evaluate_answer_relevance(self, question: str, answer: str) -> float:
        """Compute RAGAS answer relevance: degree to which response addresses question."""
        if not question.strip() or not answer.strip():
            return 0.0

        if self._is_llm_online():
            try:
                from src.agentic.llm.gateway import get_llm

                llm = get_llm(alias=self.model_alias, temperature=0.0, max_tokens=512, timeout=120.0)
                structured = llm.with_structured_output(RagasAnswerRelevanceOutput)
                prompt = (
                    "You are an impartial evaluator measuring ANSWER RELEVANCE for enterprise policy QA.\n"
                    f"Question: {question}\n\n"
                    f"Answer: {answer}\n\n"
                    "Rate how directly and accurately the answer addresses the question using policy rules (0.0 to 1.0). "
                    "If the question asks what the policy says (e.g., risk level), stating the policy classification directly is fully relevant."
                )
                res = await structured.ainvoke(prompt)
                if isinstance(res, RagasAnswerRelevanceOutput):
                    return round(res.answer_relevance, 3)
            except Exception as e:
                logger.debug("Answer relevance LLM evaluation timed out or failed: %s", e)

        q_tokens = set(_tokenize(question))
        a_tokens = set(_tokenize(answer))
        if not q_tokens:
            return 1.0
        overlap = len(q_tokens.intersection(a_tokens)) / len(q_tokens)
        return round(min(1.0, overlap + 0.35), 3)

    async def evaluate_context_precision(
        self, question: str, contexts: list[str], ground_truth: str
    ) -> float:
        """Compute RAGAS context precision: whether relevant chunks are ranked higher."""
        if not contexts:
            return 0.0

        if is_empty_retrieval(contexts) and _is_negative_ground_truth(ground_truth):
            return 1.0

        if self._is_llm_online():
            try:
                from src.agentic.llm.gateway import get_llm

                llm = get_llm(alias=self.model_alias, temperature=0.0, max_tokens=512, timeout=120.0)
                structured = llm.with_structured_output(RagasContextPrecisionOutput)
                prompt = (
                    "You are a strict evaluator measuring CONTEXT PRECISION.\n"
                    f"Question: {question}\n\n"
                    f"Ground Truth Reference: {ground_truth}\n\n"
                    "Contexts:\n"
                    + "\n".join(f"[{i}] {ctx}" for i, ctx in enumerate(contexts))
                    + "\n\nIdentify relevant chunks and assess ranking precision (0.0 to 1.0)."
                )
                res = await structured.ainvoke(prompt)
                if isinstance(res, RagasContextPrecisionOutput):
                    return round(res.context_precision, 3)
            except Exception as e:
                logger.debug("Context precision LLM evaluation timed out or failed: %s", e)

        gt_tokens = set(_tokenize(ground_truth))
        if not gt_tokens:
            return 1.0

        relevant_chunks = sum(
            1 for ctx in contexts if len(gt_tokens.intersection(set(_tokenize(ctx)))) >= 1
        )
        if relevant_chunks == 0:
            return 0.0
        return round(float(relevant_chunks / len(contexts)), 3)

    async def evaluate_context_recall(
        self, question: str, contexts: list[str], ground_truth: str
    ) -> float:
        """Compute RAGAS context recall: whether contexts contain ground-truth facts."""
        if not ground_truth.strip() or not contexts:
            return 0.0

        if is_empty_retrieval(contexts) and _is_negative_ground_truth(ground_truth):
            return 1.0

        joined_ctx = "\n---\n".join(contexts)

        if self._is_llm_online():
            try:
                from src.agentic.llm.gateway import get_llm

                llm = get_llm(alias=self.model_alias, temperature=0.0, max_tokens=512, timeout=120.0)
                structured = llm.with_structured_output(RagasContextRecallOutput)
                prompt = (
                    "You are a strict evaluator measuring CONTEXT RECALL.\n"
                    f"Question: {question}\n\n"
                    f"Ground Truth: {ground_truth}\n\n"
                    f"Contexts:\n{joined_ctx}\n\n"
                    "Evaluate what proportion of ground truth facts are recalled in the contexts (0.0 to 1.0)."
                )
                res = await structured.ainvoke(prompt)
                if isinstance(res, RagasContextRecallOutput):
                    return round(res.context_recall, 3)
            except Exception as e:
                logger.debug("Context recall LLM evaluation timed out or failed: %s", e)

        gt_tokens = set(_tokenize(ground_truth))
        if not gt_tokens:
            return 1.0
        ctx_lower = joined_ctx.lower()
        recalled = sum(1 for token in gt_tokens if token in ctx_lower)
        return round(min(1.0, float(recalled / len(gt_tokens))), 3)


# ------------------------------------------------------------------------------
# 3. Official RAGAS 0.4.x library path (release mode only)
# ------------------------------------------------------------------------------
def _filtered_kwargs(fn: Any, candidates: dict[str, Any]) -> dict[str, Any]:
    """Forward only kwargs supported by the target RAGAS factory/metric signature."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return {}
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return dict(candidates)
    return {k: v for k, v in candidates.items() if k in sig.parameters}


def _extract_metric_value_and_reason(result: Any) -> tuple[float, str]:
    raw_value = getattr(result, "value", result)
    value = float(raw_value)
    reason = str(getattr(result, "reason", "") or "")
    return value, sanitize_text(reason)


def _instantiate_metric(
    collections_mod: Any,
    names: tuple[str, ...],
    kwargs: dict[str, Any],
) -> tuple[str | None, Any | None]:
    for name in names:
        cls = getattr(collections_mod, name, None)
        if cls is None:
            continue
        supported = _filtered_kwargs(cls, kwargs)
        return name, cls(**supported)
    return None, None


async def _score_with_retry(
    metric: Any,
    payload: dict[str, Any],
    *,
    label: str,
    cfg: RagasConfig,
) -> tuple[float, str]:
    async def _call() -> tuple[float, str]:
        res = await asyncio.wait_for(
            metric.ascore(**payload),
            timeout=cfg.timeout_seconds,
        )
        return _extract_metric_value_and_reason(res)

    return await retry_with_backoff(
        _call,
        max_retries=cfg.max_retries,
        base_delay_seconds=cfg.retry_backoff_base_seconds,
        label=label,
    )


async def _run_real_ragas_detailed(
    samples: list[dict[str, Any]],
    answers: dict[str, str],
    contexts_by_id: dict[str, list[str]],
    settings: Any,
    *,
    cfg: RagasConfig,
    profile: EvalProfile,
    latencies_by_id: dict[str, float] | None = None,
) -> tuple[dict[str, float], list[SampleEvaluation], dict[str, list[float]], dict[str, int], list[str]]:
    """Run official ``ragas.metrics.collections`` with bounded concurrency & retries."""
    from openai import AsyncOpenAI
    from ragas.embeddings.base import BaseRagasEmbedding, embedding_factory
    from ragas.llms import llm_factory
    from ragas.metrics import collections as ragas_collections

    judge_alias = settings.eval_judge_model
    client = AsyncOpenAI(
        base_url=settings.litellm_base_url,
        api_key=settings.litellm_api_key,
        timeout=cfg.timeout_seconds,
        max_retries=cfg.max_retries,
    )
    missing_deps: list[str] = []
    metric_values: dict[str, list[float]] = {
        "faithfulness": [],
        "answer_relevance": [],
        "context_precision": [],
        "context_recall": [],
    }
    nan_counts: dict[str, int] = {}
    sample_records: list[SampleEvaluation] = []
    abstention_scores: list[float] = []

    try:
        llm_kwargs = _filtered_kwargs(
            llm_factory,
            {
                "client": client,
                "temperature": cfg.temperature,
                "max_tokens": cfg.max_tokens,
                "seed": cfg.seed,
            },
        )
        llm_kwargs["client"] = client
        llm = llm_factory(judge_alias, **llm_kwargs)
        embeddings = cast(
            BaseRagasEmbedding,
            embedding_factory(
                "openai",
                model=settings.default_embedding_model,
                client=client,
            ),
        )

        # Core 4 metrics (required in both core and full profiles)
        faith_name, faith_metric = _instantiate_metric(
            ragas_collections, ("Faithfulness",), {"llm": llm}
        )
        rel_name, rel_metric = _instantiate_metric(
            ragas_collections,
            ("AnswerRelevancy", "ResponseRelevancy"),
            {"llm": llm, "embeddings": embeddings, "strictness": cfg.strictness},
        )
        prec_name, prec_metric = _instantiate_metric(
            ragas_collections, ("ContextPrecision",), {"llm": llm}
        )
        rec_name, rec_metric = _instantiate_metric(
            ragas_collections, ("ContextRecall",), {"llm": llm}
        )
        for req_name, metric_obj in (
            (faith_name or "Faithfulness", faith_metric),
            (rel_name or "AnswerRelevancy", rel_metric),
            (prec_name or "ContextPrecision", prec_metric),
            (rec_name or "ContextRecall", rec_metric),
        ):
            if metric_obj is None:
                raise RuntimeError(f"Missing required ragas metric class: {req_name}")

        # Optional extended production metrics (profile == "full")
        extended_specs: list[tuple[str, Any, dict[str, str], bool]] = []
        if profile == "full":
            optional_defs: list[tuple[str, tuple[str, ...], dict[str, Any], dict[str, str], bool]] = [
                (
                    "context_entity_recall",
                    ("ContextEntityRecall",),
                    {"llm": llm},
                    {"reference": "gt", "retrieved_contexts": "ctxs"},
                    False,
                ),
                (
                    "factual_correctness",
                    ("FactualCorrectness",),
                    {
                        "llm": llm,
                        "mode": cfg.factual_correctness_mode,
                        "atomicity": cfg.factual_correctness_atomicity,
                        "coverage": cfg.factual_correctness_coverage,
                    },
                    {"response": "ans", "reference": "gt"},
                    False,
                ),
                (
                    "semantic_similarity",
                    ("SemanticSimilarity",),
                    {"embeddings": embeddings},
                    {"response": "ans", "reference": "gt"},
                    False,
                ),
                (
                    "noise_sensitivity_relevant",
                    ("NoiseSensitivity",),
                    {"llm": llm, "mode": "relevant"},
                    {
                        "user_input": "q",
                        "response": "ans",
                        "reference": "gt",
                        "retrieved_contexts": "ctxs",
                    },
                    False,
                ),
                (
                    "noise_sensitivity_irrelevant",
                    ("NoiseSensitivity",),
                    {"llm": llm, "mode": "irrelevant"},
                    {
                        "user_input": "q",
                        "response": "ans",
                        "reference": "gt",
                        "retrieved_contexts": "ctxs",
                    },
                    False,
                ),
                (
                    "answer_accuracy",
                    ("AnswerAccuracy",),
                    {"llm": llm},
                    {"user_input": "q", "response": "ans", "reference": "gt"},
                    False,
                ),
            ]
            if cfg.enable_non_llm_diagnostics:
                optional_defs.extend(
                    [
                        (
                            "non_llm_context_precision",
                            ("NonLLMContextPrecisionWithReference",),
                            {},
                            {"retrieved_contexts": "ctxs", "reference_contexts": "ref_ctxs"},
                            True,
                        ),
                        (
                            "non_llm_context_recall",
                            ("NonLLMContextRecall",),
                            {},
                            {"retrieved_contexts": "ctxs", "reference_contexts": "ref_ctxs"},
                            True,
                        ),
                    ]
                )

            for key, class_names, init_kwargs, field_map, advisory in optional_defs:
                found_name, metric_obj = _instantiate_metric(
                    ragas_collections, class_names, init_kwargs
                )
                if metric_obj is None:
                    missing_deps.append(f"ragas.metrics.collections.{class_names[0]}")
                    logger.warning(
                        "Optional RAGAS metric %s unavailable in installed ragas version",
                        class_names[0],
                    )
                    continue
                extended_specs.append((key, metric_obj, field_map, advisory))
                metric_values[key] = []
                _ = found_name

        # Construct RunConfig metadata snapshot when supported by installed ragas.
        try:
            from ragas import RunConfig

            _ = RunConfig(
                timeout=int(cfg.timeout_seconds),
                max_retries=cfg.max_retries,
                max_wait=int(cfg.max_wait_seconds),
                max_workers=cfg.max_concurrency,
                seed=cfg.seed,
            )
        except Exception as exc:
            logger.debug("RunConfig construction skipped: %s", exc)

        semaphore = asyncio.Semaphore(cfg.max_concurrency)
        lat_map = latencies_by_id or {}

        async def _evaluate_one(item: dict[str, Any]) -> tuple[str, SampleEvaluation, dict[str, float], list[str]]:
            tc_id = str(item["id"])
            q = str(item["question"])
            gt = str(item["ground_truth"])
            ans = answers[tc_id]
            ctxs = contexts_by_id[tc_id]

            if _is_negative_ground_truth(gt):
                abstained = is_empty_retrieval(ctxs) and _looks_like_refusal(ans)
                score = 1.0 if abstained else 0.0
                print(
                    f"  [Official RAGAS] {tc_id} (out-of-scope abstention): "
                    f"empty_retrieval={is_empty_retrieval(ctxs)} refusal={_looks_like_refusal(ans)}",
                    flush=True,
                )
                return (
                    "abstention",
                    SampleEvaluation(
                        case_id=tc_id,
                        category="abstention",
                        scores={"abstention_accuracy": score},
                        passed=abstained,
                        latency_ms=lat_map.get(tc_id),
                        reason="" if abstained else "Failed abstention check on negative ground truth",
                    ),
                    {"abstention_accuracy": score},
                    [],
                )

            field_sources: dict[str, Any] = {
                "q": q,
                "ans": ans,
                "gt": gt,
                "ctxs": ctxs,
                "ref_ctxs": [gt],
            }
            local_scores: dict[str, float] = {}
            reasons: list[str] = []
            local_nans: list[str] = []

            async with semaphore:
                t0 = time.perf_counter()
                core_calls: list[tuple[str, Any, dict[str, Any]]] = [
                    (
                        "faithfulness",
                        faith_metric,
                        {"user_input": q, "response": ans, "retrieved_contexts": ctxs},
                    ),
                    ("answer_relevance", rel_metric, {"user_input": q, "response": ans}),
                    (
                        "context_precision",
                        prec_metric,
                        {"user_input": q, "reference": gt, "retrieved_contexts": ctxs},
                    ),
                    (
                        "context_recall",
                        rec_metric,
                        {"user_input": q, "reference": gt, "retrieved_contexts": ctxs},
                    ),
                ]
                for key, metric_obj, payload in core_calls:
                    val, rsn = await _score_with_retry(
                        metric_obj, payload, label=f"ragas:{tc_id}:{key}", cfg=cfg
                    )
                    if not math.isfinite(val):
                        local_nans.append(key)
                    local_scores[key] = val
                    if cfg.include_reasons and rsn:
                        reasons.append(f"{key}: {rsn}")

                for key, metric_obj, field_map, _advisory in extended_specs:
                    payload = {k: field_sources[src] for k, src in field_map.items()}
                    val, rsn = await _score_with_retry(
                        metric_obj, payload, label=f"ragas:{tc_id}:{key}", cfg=cfg
                    )
                    if not math.isfinite(val):
                        local_nans.append(key)
                    local_scores[key] = val
                    if cfg.include_reasons and rsn:
                        reasons.append(f"{key}: {rsn}")

                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                total_lat = lat_map.get(tc_id, 0.0) + elapsed_ms

            if local_nans:
                raise RuntimeError(f"Official ragas returned NaN/Inf for {tc_id}: {local_nans}")

            print(
                f"  [Official RAGAS] {tc_id}: Faith={local_scores['faithfulness']:.3f} | "
                f"Relev={local_scores['answer_relevance']:.3f} | "
                f"Prec={local_scores['context_precision']:.3f} | "
                f"Recall={local_scores['context_recall']:.3f}",
                flush=True,
            )
            return (
                "answerable",
                SampleEvaluation(
                    case_id=tc_id,
                    category="rag",
                    scores=local_scores,
                    passed=True,
                    latency_ms=round(total_lat, 2),
                    reason=" | ".join(reasons[:4]),
                ),
                local_scores,
                local_nans,
            )

        results = await asyncio.gather(*(_evaluate_one(item) for item in samples))
        for kind, sample_eval, local_scores, local_nans in results:
            sample_records.append(sample_eval)
            for key in local_nans:
                nan_counts[key] = nan_counts.get(key, 0) + 1
            if kind == "abstention":
                abstention_scores.append(local_scores["abstention_accuracy"])
            else:
                for key, val in local_scores.items():
                    metric_values.setdefault(key, []).append(val)

        if not metric_values["faithfulness"]:
            raise RuntimeError("No answerable samples available for official ragas evaluation.")

        averages = {
            key: sum(vals) / len(vals) for key, vals in metric_values.items() if vals
        }
        averages["abstention_accuracy"] = (
            sum(abstention_scores) / len(abstention_scores) if abstention_scores else 1.0
        )
        return averages, sample_records, metric_values, nan_counts, missing_deps
    finally:
        await client.close()


async def _run_real_ragas(
    samples: list[dict[str, Any]],
    answers: dict[str, str],
    contexts_by_id: dict[str, list[str]],
    settings: Any,
) -> dict[str, float]:
    """Backward-compatible wrapper returning aggregate official RAGAS scores."""
    cfg = load_eval_config().ragas_config
    averages, _, _, _, _ = await _run_real_ragas_detailed(
        samples, answers, contexts_by_id, settings, cfg=cfg, profile="core"
    )
    return averages


# ------------------------------------------------------------------------------
# 4. Benchmark suite runner with structured report + LangSmith sync
# ------------------------------------------------------------------------------
def _load_release_thresholds(settings: Any) -> dict[str, float]:
    thresholds = {
        "faithfulness": settings.ragas_faithfulness_threshold,
        "answer_relevance": settings.ragas_answer_relevance_threshold,
        "context_precision": settings.ragas_context_precision_threshold,
        "context_recall": settings.ragas_context_recall_threshold,
    }
    thresholds_file = settings.project_root / "configs" / "eval_thresholds.yaml"
    if thresholds_file.exists():
        with open(thresholds_file, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        ragas_gates = cfg.get("ragas_gates") or {}
        for key in thresholds:
            if key in ragas_gates:
                thresholds[key] = float(ragas_gates[key])
    return thresholds


def _build_ragas_metric_summaries(
    metric_values: dict[str, list[float]],
    core_thresholds: dict[str, float],
    extended_gates: dict[str, tuple[float, str]],
    nan_counts: dict[str, int],
    advisory_keys: set[str],
) -> list[MetricSummary]:
    summaries: list[MetricSummary] = []
    for key in ("faithfulness", "answer_relevance", "context_precision", "context_recall"):
        summaries.append(
            build_metric_summary(
                key,
                metric_values.get(key, []),
                threshold=core_thresholds[key],
                comparator=">=",
                nan_count=nan_counts.get(key, 0),
            )
        )
    for key, vals in metric_values.items():
        if key in core_thresholds or key == "abstention_accuracy":
            continue
        if key in advisory_keys:
            summaries.append(
                build_metric_summary(
                    key, vals, threshold=0.0, comparator=">=", nan_count=nan_counts.get(key, 0), advisory=True
                )
            )
        elif key in extended_gates:
            threshold, comp = extended_gates[key]
            comparator = cast(Any, comp)
            summaries.append(
                build_metric_summary(
                    key,
                    vals,
                    threshold=threshold,
                    comparator=comparator,
                    nan_count=nan_counts.get(key, 0),
                )
            )
    return summaries


async def run_ragas_benchmark(
    mode: str | None = None,
    *,
    profile: EvalProfile | None = None,
    dataset_path: Path | None = None,
    output_path: Path | None = None,
    baseline_path: Path | None = None,
    max_concurrency: int | None = None,
    limit: int | None = None,
) -> bool:
    """Execute the RAGAS benchmark in smoke or release mode."""
    mode = resolve_mode(mode)
    settings = get_settings()
    eval_cfg = load_eval_config()
    ragas_cfg = eval_cfg.ragas_config
    if max_concurrency is not None:
        ragas_cfg = ragas_cfg.model_copy(update={"max_concurrency": max_concurrency})
    active_profile: EvalProfile = profile or ragas_cfg.profile
    default_out = DEFAULT_RAGAS_REPORT_PATH if mode == "release" else DEFAULT_RAGAS_SMOKE_REPORT_PATH
    report_path = output_path or default_out

    print("==================================================================")
    print("        RAGAS EVALUATION SUITE (RAG QUALITY GATE)                  ")
    print(f"        MODE: {mode.upper()} | PROFILE: {active_profile.upper()}")
    print("        ragas library installed: " + ("YES" if RAGAS_INSTALLED else "NO"))
    print("==================================================================")

    target_dataset = dataset_path or (settings.project_root / "evals" / "datasets" / "rag_qa.jsonl")
    if not target_dataset.exists():
        from scripts.seed_eval import main as seed_main

        seed_main()

    dataset_rev = await compute_dataset_revision(target_dataset)
    generator_alias = settings.eval_generator_model
    judge_alias = settings.eval_judge_model
    distinct = generator_alias.strip().lower() != judge_alias.strip().lower()

    if mode == "release":
        blockers = release_blockers()
        if not RAGAS_INSTALLED:
            blockers.append("ragas library not installed — cannot run official RAGAS metrics")
        if blockers:
            print(">> RELEASE GATE BLOCKED:")
            for blocker in blockers:
                print(f"   - {blocker}")
            print(">> RELEASE GATE FAILED (no production-readiness claim is made).")
            print("==================================================================")
            blocked_report = EvalReport(
                tool="ragas",
                mode="release",
                profile=active_profile,
                commit_sha=get_git_sha(),
                environment=settings.environment,
                dataset_revisions=[dataset_rev],
                generator_model=generator_alias,
                judge_model=judge_alias,
                embedding_model=settings.default_embedding_model,
                generator_judge_distinct=distinct,
                runtime_settings=ragas_cfg.model_dump(mode="json"),
                blockers=blockers,
                missing_dependencies=[] if RAGAS_INSTALLED else ["ragas"],
                passed=False,
            )
            await write_eval_report(
                blocked_report, report_path, redact=eval_cfg.evaluation_policy.redact_pii_in_reports
            )
            return False
        thresholds = _load_release_thresholds(settings)
    else:
        thresholds = dict(SMOKE_THRESHOLDS)
        print(f">> {PROXY_BANNER}; no production-readiness claim is made.")

    from src.agentic.cache.rag_cache import get_rag_cache

    get_rag_cache().clear()

    samples = await load_jsonl(target_dataset)
    if limit is not None and limit > 0:
        samples = samples[:limit]

    if is_langsmith_enabled():
        sync_evaluation_dataset(
            dataset_name="agentic-rag-benchmarks",
            examples=samples,
            description="Golden RAG Evaluation Benchmark Cases",
        )

    env_overrides: dict[str, str | None] = (
        {"FAST_HEURISTIC_PLANNER": "true", "SKIP_LLM_JUDGE": "true"} if mode == "smoke" else {}
    )
    answers: dict[str, str] = {}
    contexts_by_id: dict[str, list[str]] = {}
    latencies_by_id: dict[str, float] = {}
    run_ids_by_case: dict[str, str] = {}
    proxy_count = 0
    smoke_samples: list[SampleEvaluation] = []
    metric_values: dict[str, list[float]] = {
        "faithfulness": [],
        "answer_relevance": [],
        "context_precision": [],
        "context_recall": [],
    }

    with temporary_env(env_overrides):
        evaluator = RagasLocalEvaluator(model_alias=judge_alias)
        for item in samples:
            tc_id = str(item["id"])
            q = str(item["question"])
            gt = str(item["ground_truth"])
            if item.get("run_id"):
                run_ids_by_case[tc_id] = str(item["run_id"])

            t0 = time.perf_counter()
            retrieved_raw = await asearch_policy(q, force_heuristic_reranker=(mode == "smoke"))
            contexts = _parse_retrieved_contexts(retrieved_raw) or [retrieved_raw]
            contexts_by_id[tc_id] = contexts

            generated = await generate_answer(q, retrieved_raw, alias=generator_alias)
            answers[tc_id] = generated.answer
            latencies_by_id[tc_id] = round((time.perf_counter() - t0) * 1000.0, 2)
            if generated.is_proxy:
                proxy_count += 1

            # In release mode skip RagasLocalEvaluator entirely to avoid duplicate judge cost.
            if mode == "smoke":
                faith = await evaluator.evaluate_faithfulness(question=q, contexts=contexts, answer=generated.answer)
                relev = await evaluator.evaluate_answer_relevance(question=q, answer=generated.answer)
                prec = await evaluator.evaluate_context_precision(
                    question=q, contexts=contexts, ground_truth=gt
                )
                rec = await evaluator.evaluate_context_recall(
                    question=q, contexts=contexts, ground_truth=gt
                )
                metric_values["faithfulness"].append(faith)
                metric_values["answer_relevance"].append(relev)
                metric_values["context_precision"].append(prec)
                metric_values["context_recall"].append(rec)

                ok = all(
                    (
                        faith >= thresholds["faithfulness"],
                        relev >= thresholds["answer_relevance"],
                        prec >= thresholds["context_precision"],
                        rec >= thresholds["context_recall"],
                    )
                )
                smoke_samples.append(
                    SampleEvaluation(
                        case_id=tc_id,
                        category="abstention" if _is_negative_ground_truth(gt) else "rag",
                        scores={
                            "faithfulness": faith,
                            "answer_relevance": relev,
                            "context_precision": prec,
                            "context_recall": rec,
                        },
                        passed=ok,
                        is_proxy=generated.is_proxy,
                        latency_ms=latencies_by_id[tc_id],
                    )
                )

                client = get_langsmith_client()
                run_id = run_ids_by_case.get(tc_id, tc_id)
                if client and is_langsmith_enabled() and _is_valid_uuid(run_id):
                    log_feedback(run_id=run_id, key="ragas_faithfulness", score=faith)
                    log_feedback(run_id=run_id, key="ragas_answer_relevance", score=relev)
                    log_feedback(run_id=run_id, key="ragas_context_precision", score=prec)
                    log_feedback(run_id=run_id, key="ragas_context_recall", score=rec)

                status_tag = "[PASS]" if ok else "[WARN]"
                proxy_tag = " [PROXY]" if generated.is_proxy else ""
                print(
                    f"  {tc_id}: {status_tag}{proxy_tag} Faith: {faith:.2f} | Relev: {relev:.2f} | "
                    f"Prec: {prec:.2f} | Recall: {rec:.2f}"
                )

    if proxy_count:
        print(f">> WARNING: {proxy_count} answer(s) were {PROXY_BANNER}.")

    abstention_acc: float | None = None
    nan_counts: dict[str, int] = {}
    missing_deps: list[str] = []
    report_samples = smoke_samples
    blockers_out: list[str] = []
    warnings_out: list[str] = []
    if proxy_count:
        warnings_out.append(f"{proxy_count} answer(s) were {PROXY_BANNER}")

    if mode == "release":
        try:
            official, report_samples, metric_values, nan_counts, missing_deps = (
                await _run_real_ragas_detailed(
                    samples,
                    answers,
                    contexts_by_id,
                    settings,
                    cfg=ragas_cfg,
                    profile=active_profile,
                    latencies_by_id=latencies_by_id,
                )
            )
        except Exception as exc:
            err_msg = sanitize_text(f"official RAGAS evaluation failed: {exc}")
            print(f">> RELEASE GATE FAILED: {err_msg}")
            print("==================================================================")
            failed_report = EvalReport(
                tool="ragas",
                mode="release",
                profile=active_profile,
                commit_sha=get_git_sha(),
                environment=settings.environment,
                dataset_revisions=[dataset_rev],
                generator_model=generator_alias,
                judge_model=judge_alias,
                embedding_model=settings.default_embedding_model,
                generator_judge_distinct=distinct,
                runtime_settings=ragas_cfg.model_dump(mode="json"),
                proxy_count=proxy_count,
                blockers=[err_msg],
                passed=False,
            )
            await write_eval_report(
                failed_report, report_path, redact=eval_cfg.evaluation_policy.redact_pii_in_reports
            )
            return False
        abstention_acc = official.get("abstention_accuracy", 1.0)
        print(">> Official ragas library metrics (release-quality):")

    ext = eval_cfg.ragas_extended_gates
    extended_gates_map: dict[str, tuple[float, str]] = {
        "context_entity_recall": (ext.context_entity_recall, ">="),
        "factual_correctness": (ext.factual_correctness, ">="),
        "semantic_similarity": (ext.semantic_similarity, ">="),
        "noise_sensitivity_relevant": (ext.noise_sensitivity_relevant_max, "<="),
        "noise_sensitivity_irrelevant": (ext.noise_sensitivity_irrelevant_max, "<="),
        "answer_accuracy": (ext.answer_accuracy, ">="),
    }
    advisory_keys = {"non_llm_context_precision", "non_llm_context_recall"}
    summaries = _build_ragas_metric_summaries(
        metric_values, thresholds, extended_gates_map, nan_counts, advisory_keys
    )

    # Update sample pass/fail against core thresholds in release mode.
    if mode == "release":
        updated_samples: list[SampleEvaluation] = []
        for s in report_samples:
            if s.category == "abstention":
                updated_samples.append(s)
                continue
            ok = all(
                s.scores.get(k, 0.0) >= thresholds[k]
                for k in ("faithfulness", "answer_relevance", "context_precision", "context_recall")
            )
            updated_samples.append(s.model_copy(update={"passed": ok}))
        report_samples = updated_samples

    print("\n---------------- RAGAS SUMMARY METRICS ----------------")
    for m in summaries:
        tag = " [ADVISORY]" if m.advisory else ""
        print(
            f"  >> {m.name:<30}: {m.score:.3f} (Gate {m.comparator} {m.threshold:.2f}){tag}"
        )
    if abstention_acc is not None:
        print(
            f"  >> Out-of-Scope Abstention       : {abstention_acc * 100:.1f}% "
            f"(Gate >= {ext.abstention_accuracy * 100:.1f}%)"
        )
    print("-------------------------------------------------------")

    metrics_passed = all(m.passed for m in summaries)
    abstention_ok = abstention_acc is None or abstention_acc >= ext.abstention_accuracy
    if mode == "release" and (proxy_count or not llm_judge_available()):
        blockers_out.append("proxy answers or missing LLM judge in release mode")
    if mode == "release" and missing_deps:
        warnings_out.append(f"unavailable optional metrics: {missing_deps}")

    all_latencies = [s.latency_ms for s in report_samples if s.latency_ms is not None]
    failing_ids = [s.case_id for s in report_samples if not s.passed]
    passed_all = metrics_passed and abstention_ok and not blockers_out

    report = EvalReport(
        tool="ragas",
        mode="release" if mode == "release" else "smoke",
        profile=active_profile,
        commit_sha=get_git_sha(),
        environment=settings.environment,
        dataset_revisions=[dataset_rev],
        generator_model=generator_alias,
        judge_model=judge_alias,
        embedding_model=settings.default_embedding_model,
        generator_judge_distinct=distinct,
        runtime_settings=ragas_cfg.model_dump(mode="json"),
        metrics=summaries,
        abstention_accuracy=abstention_acc,
        failing_case_ids=failing_ids,
        proxy_count=proxy_count,
        missing_dependencies=missing_deps,
        latency_p50_ms=compute_percentile(all_latencies, 50.0),
        latency_p95_ms=compute_percentile(all_latencies, 95.0),
        latency_p99_ms=compute_percentile(all_latencies, 99.0),
        warnings=warnings_out,
        blockers=blockers_out,
        passed=passed_all,
        samples=report_samples,
    )

    if baseline_path is not None:
        regressions = compare_with_baseline(
            report,
            baseline_path,
            max_regression_delta=eval_cfg.evaluation_policy.max_regression_delta,
        )
        if regressions:
            report.blockers.extend(regressions)
            report.passed = False
            passed_all = False

    await write_eval_report(
        report, report_path, redact=eval_cfg.evaluation_policy.redact_pii_in_reports
    )
    if mode == "release":
        log_langsmith_report_feedback(report, run_ids_by_case)

    print("==================================================================")
    if mode == "release" and blockers_out:
        print(f">> RELEASE GATE FAILED: {'; '.join(blockers_out)}.")
    elif passed_all:
        print(
            ">> RAGAS QUALITY GATE PASSED! (Ready for Production)"
            if mode == "release"
            else f">> SMOKE CHECKS PASSED ({PROXY_BANNER}; no production-readiness claim)."
        )
    else:
        print(">> RAGAS QUALITY GATE FAILED.")
    print("==================================================================")
    return passed_all


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run RAGAS evaluation suite.")
    parser.add_argument("--mode", choices=["smoke", "release"], default=None)
    parser.add_argument("--profile", choices=["core", "full"], default=None)
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--baseline", type=Path, default=None)
    parser.add_argument("--max-concurrency", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    success = asyncio.run(
        run_ragas_benchmark(
            args.mode,
            profile=args.profile,
            dataset_path=args.dataset,
            output_path=args.output,
            baseline_path=args.baseline,
            max_concurrency=args.max_concurrency,
            limit=args.limit,
        )
    )
    sys.exit(0 if success else 1)
