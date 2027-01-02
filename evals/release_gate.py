"""Strict release gate: production-readiness measurement, no heuristics allowed.

This is the ONLY entry point allowed to produce a go-live assessment. It runs:

* ``evals/run_eval.py --mode release`` (routing / groundedness / faithfulness)
* ``evals/ragas_runner.py --mode release`` (official ragas 0.4.x library)
* ``evals/red_teaming_runner.py`` (guardrail defense)
* ``evals/deepeval_runner.py --mode release`` (official deepeval 4.x library)
* ``evals/promptfoo_runner.py --mode release`` (pinned Promptfoo CLI + distinct judge)

Smoke-only heuristics are never used as release evidence.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import importlib.util
import json
import os
import subprocess
import sys
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

# Ensure project root is in sys.path when invoked as a standalone script.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evals._v2_bridge import get_settings
from evals.config_loader import load_eval_config
from evals.prerequisites import (
    PROXY_BANNER,
    judge_separation_blockers,
    promptfoo_runtime_info,
    release_blockers,
)
from evals.release_config import release_config_errors
from evals.report import compute_dataset_revision

DEEPEVAL_INSTALLED = importlib.util.find_spec("deepeval") is not None
RELEASE_EVIDENCE_PATH = Path("evidence/prr/release-gate.json")
_TOOL_REPORT_PATHS = {
    "ragas": Path("evidence/prr/ragas-report.json"),
    "deepeval": Path("evidence/prr/deepeval-report.json"),
    "promptfoo": Path("evidence/prr/promptfoo-report.json"),
}


def _git_sha() -> str:
    """Return the checked-out commit SHA, or an explicit diagnostic value."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _load_report_summaries() -> dict[str, dict[str, Any]]:
    summaries: dict[str, dict[str, Any]] = {}
    for tool, path in _TOOL_REPORT_PATHS.items():
        if not path.exists():
            continue
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        summaries[tool] = {
            "path": path.as_posix(),
            "passed": bool(raw.get("passed", False)),
            "mode": raw.get("mode"),
            "profile": raw.get("profile"),
            "proxy_count": int(raw.get("proxy_count", 0) or 0),
            "failing_case_ids": list(raw.get("failing_case_ids", [])),
            "latency_p95_ms": raw.get("latency_p95_ms"),
            "estimated_cost_usd": raw.get("estimated_cost_usd", 0.0),
        }
    return summaries


def _write_release_evidence(
    passed: bool,
    results: dict[str, bool],
    blockers: list[str],
    *,
    dataset_revisions: list[dict[str, Any]] | None = None,
    models: dict[str, Any] | None = None,
) -> None:
    """Persist machine-readable gate evidence without claiming board approval."""
    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "artifact_type": "strict_release_gate",
        "commit_sha": _git_sha(),
        "timestamp_utc": dt.datetime.now(dt.UTC).isoformat(),
        "environment": os.environ.get("ENVIRONMENT", "unknown"),
        "checks": [
            {"name": name, "passed": result} for name, result in results.items()
        ],
        "blockers": blockers,
        "all_passed": passed,
        # A passing automated gate is production-ready evidence, but the board
        # attestation remains the sole authority for a go-live verdict.
        "production_ready": passed,
        "verdict": (
            "AUTO-EVIDENCE PENDING REVIEW BOARD" if passed else "NO-GO"
        ),
        "reports": _load_report_summaries(),
    }
    if dataset_revisions is not None:
        payload["dataset_revisions"] = dataset_revisions
    if models is not None:
        payload["models"] = models
    RELEASE_EVIDENCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    RELEASE_EVIDENCE_PATH.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f">> Release evidence written to {RELEASE_EVIDENCE_PATH}")


async def _run_stage(
    name: str,
    operation: Callable[[], Awaitable[bool]],
    *,
    timeout: float,
) -> bool:
    """Run one release stage with a hard deadline and stable diagnostics."""
    try:
        return bool(await asyncio.wait_for(operation(), timeout=timeout))
    except TimeoutError:
        print(f">> RELEASE STAGE FAILED: {name} timed out after {timeout:.1f}s")
    except Exception as exc:
        print(f">> RELEASE STAGE FAILED: {name}: {type(exc).__name__}: {exc}")
    return False


async def run_release_gate() -> bool:
    """Return True only if every release-quality gate passes."""
    print("==========================================================")
    print("       RELEASE QUALITY GATE (production-readiness)         ")
    print("==========================================================")

    config_errors = release_config_errors()
    if config_errors:
        print(">> RELEASE GATE FAILED — release configuration invalid:")
        for error in config_errors:
            print(f"   - {error}")
        _write_release_evidence(False, {}, config_errors)
        return False

    blockers = release_blockers()
    blockers.extend(
        b for b in judge_separation_blockers("release") if b not in blockers
    )
    if blockers:
        print(">> RELEASE GATE FAILED — prerequisites missing:")
        for blocker in blockers:
            print(f"   - {blocker}")
        _write_release_evidence(False, {}, blockers)
        return False

    if not importlib.util.find_spec("ragas"):
        print(">> RELEASE GATE FAILED: ragas library not installed.")
        _write_release_evidence(False, {}, ["ragas library not installed"])
        return False

    if not DEEPEVAL_INSTALLED:
        print(">> RELEASE GATE FAILED: deepeval library not installed.")
        _write_release_evidence(False, {}, ["deepeval library not installed"])
        return False

    settings = get_settings()
    eval_cfg = load_eval_config()
    require_promptfoo = bool(
        settings.promptfoo_enabled_in_release
        and eval_cfg.promptfoo_config.require_in_release_gate
    )
    promptfoo_ok, promptfoo_detail = promptfoo_runtime_info()
    if require_promptfoo and not promptfoo_ok:
        print(f">> RELEASE GATE FAILED: {promptfoo_detail}")
        _write_release_evidence(False, {}, [promptfoo_detail])
        return False

    # Production retrieval must use the neural reranker and real BM25, not the
    # labelled heuristic fallbacks. Install with `.[dev,neural]`.
    missing_neural = [
        name
        for name in ("sentence_transformers", "rank_bm25")
        if importlib.util.find_spec(name) is None
    ]
    if missing_neural:
        print(f">> RELEASE GATE FAILED: missing neural retrieval stack: {missing_neural}")
        _write_release_evidence(
            False, {}, [f"missing neural retrieval stack: {missing_neural}"]
        )
        return False

    # Heavy evaluator imports (Torch/Transformers/DeepEval/RAGAS) happen only
    # after the cheap prerequisite checks above have succeeded.
    from evals.deepeval_runner import run_deepeval_benchmark
    from evals.promptfoo_runner import run_promptfoo_benchmark
    from evals.ragas_runner import run_ragas_benchmark
    from evals.red_teaming_runner import run_red_teaming_benchmark
    from evals.run_eval import run_benchmark

    timeout = settings.eval_release_stage_timeout_seconds
    active_profile = "core" if settings.eval_profile == "core" else "full"
    from typing import Literal, cast

    eval_profile_lit = cast(Literal["core", "full"], active_profile)
    datasets_dir = settings.project_root / "evals" / "datasets"
    dataset_revisions = [
        (await compute_dataset_revision(datasets_dir / name)).model_dump(mode="json")
        for name in ("golden_v1.jsonl", "rag_qa.jsonl", "red_teaming.jsonl")
        if (datasets_dir / name).exists()
    ]
    models_meta = {
        "generator_model": settings.eval_generator_model,
        "judge_model": settings.eval_judge_model,
        "embedding_model": settings.default_embedding_model,
        "generator_judge_distinct": (
            settings.eval_generator_model.strip().lower()
            != settings.eval_judge_model.strip().lower()
        ),
        "profile": active_profile,
    }

    results: dict[str, bool] = {}
    results["routing_groundedness"] = await _run_stage(
        "routing_groundedness",
        lambda: run_benchmark("release"),
        timeout=timeout,
    )
    results["ragas"] = await _run_stage(
        "ragas",
        lambda: run_ragas_benchmark("release", profile=eval_profile_lit),
        timeout=timeout,
    )
    results["red_teaming"] = await _run_stage(
        "red_teaming",
        lambda: asyncio.to_thread(run_red_teaming_benchmark),
        timeout=timeout,
    )
    results["deepeval"] = await _run_stage(
        "deepeval",
        lambda: run_deepeval_benchmark("release", profile=eval_profile_lit),
        timeout=timeout,
    )
    if require_promptfoo:
        results["promptfoo"] = await _run_stage(
            "promptfoo",
            lambda: run_promptfoo_benchmark("release"),
            timeout=timeout,
        )
    if eval_cfg.promptfoo_config.redteam.run_in_release_gate and promptfoo_ok:
        results["promptfoo_redteam"] = await _run_stage(
            "promptfoo_redteam",
            lambda: run_promptfoo_benchmark("release", redteam=True),
            timeout=timeout,
        )

    print("\n---------------- RELEASE GATE SUMMARY ----------------")
    for name, passed in results.items():
        print(f"  {name:<24}: {'PASS' if passed else 'FAIL'}")
    print("-----------------------------------------------------")

    passed = all(results.values())
    failed = [name for name, result in results.items() if not result]
    _write_release_evidence(
        passed,
        results,
        failed,
        dataset_revisions=dataset_revisions,
        models=models_meta,
    )
    if passed:
        print(">> ALL RELEASE QUALITY GATES PASSED (Ready for Production).")
    else:
        print(f">> RELEASE GATE FAILED — no production-readiness claim. ({PROXY_BANNER})")
    return passed


def main() -> None:
    if not asyncio.run(run_release_gate()):
        sys.exit(1)


if __name__ == "__main__":
    main()
