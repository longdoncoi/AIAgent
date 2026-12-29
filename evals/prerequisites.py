"""Lightweight, bounded prerequisite probes shared by evaluation entrypoints."""

from __future__ import annotations

import os
import shutil
import socket
from pathlib import Path
from urllib.parse import urlparse

from evals.config_loader import load_eval_config, validate_generator_judge_separation
from src.agentic.core.config import get_settings

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROXY_BANNER = "heuristic proxy — not a release-quality measurement"


def _tcp_reachable(host: str, port: int, timeout: float = 0.3) -> bool:
    """Return whether a host accepts a TCP connection within ``timeout``."""
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _url_endpoint_reachable(url: str, timeout: float = 0.3) -> bool:
    """Return whether an HTTP(S) endpoint accepts a bounded TCP connection."""
    parsed = urlparse(url)
    host = parsed.hostname or "localhost"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    return _tcp_reachable(host, port, timeout=timeout)


def gateway_reachable() -> bool:
    """Fast TCP probe of the configured LiteLLM gateway endpoint."""
    return _url_endpoint_reachable(get_settings().litellm_base_url)


def llm_judge_available() -> bool:
    """True only when a real LLM judge can be used."""
    return os.environ.get("SKIP_LLM_JUDGE") != "true" and gateway_reachable()


def heuristic_mode_active() -> bool:
    """True when the environment forces heuristic planners or judges."""
    return (
        os.environ.get("FAST_HEURISTIC_PLANNER") == "true"
        or os.environ.get("SKIP_LLM_JUDGE") == "true"
        or not gateway_reachable()
    )


def promptfoo_runtime_info() -> tuple[bool, str]:
    """Detect pinned Promptfoo CLI executable or configured digest-pinned image."""
    settings = get_settings()
    if settings.promptfoo_bin.strip():
        candidate = Path(settings.promptfoo_bin.strip())
        if candidate.exists():
            return True, str(candidate)
        found = shutil.which(settings.promptfoo_bin.strip())
        if found:
            return True, found
        return False, f"configured promptfoo_bin not found: {settings.promptfoo_bin}"

    local_bin_name = "promptfoo.cmd" if os.name == "nt" else "promptfoo"
    local_node_bin = PROJECT_ROOT / "node_modules" / ".bin" / local_bin_name
    if local_node_bin.exists():
        return True, str(local_node_bin)

    global_bin = shutil.which("promptfoo")
    if global_bin:
        return True, global_bin

    docker_image = settings.promptfoo_docker_image.strip()
    if docker_image:
        if "@sha256:" not in docker_image:
            return False, "promptfoo_docker_image must be digest-pinned with @sha256:"
        docker_bin = shutil.which("docker")
        if docker_bin:
            return True, f"docker:{docker_image}"
        return False, "promptfoo_docker_image configured but docker CLI not found"

    return False, "promptfoo CLI not installed (run `npm ci` or configure PROMPTFOO_DOCKER_IMAGE)"


def judge_separation_blockers(mode: str = "release") -> list[str]:
    """Verify generator and judge model aliases are distinct in release mode."""
    settings = get_settings()
    cfg = load_eval_config()
    enforce = bool(
        settings.eval_require_distinct_judge
        and cfg.evaluation_policy.enforce_distinct_generator_and_judge
    )
    return validate_generator_judge_separation(
        settings.eval_generator_model,
        settings.eval_judge_model,
        mode=mode,
        enforce=enforce,
    )


def release_blockers() -> list[str]:
    """List hard prerequisites for a release-quality evaluation run."""
    blockers: list[str] = []
    settings = get_settings()
    if not gateway_reachable():
        blockers.append("LLM gateway unreachable — no real generation or LLM judging possible")
    if settings.require_embedding_service and not _url_endpoint_reachable(
        settings.llama_embed_base_url
    ):
        blockers.append(
            "embedding service unreachable — production retrieval cannot be measured"
        )
    if settings.enable_qdrant and not _tcp_reachable(
        settings.qdrant_host,
        settings.qdrant_port,
    ):
        blockers.append("Qdrant unreachable — production vector retrieval cannot be measured")
    if os.environ.get("SKIP_LLM_JUDGE") == "true":
        blockers.append("SKIP_LLM_JUDGE=true — LLM judge explicitly disabled")
    if os.environ.get("FAST_HEURISTIC_PLANNER") == "true":
        blockers.append("FAST_HEURISTIC_PLANNER=true — planner routing is heuristic")
    if os.environ.get("ENVIRONMENT") == "test" or settings.environment == "test":
        blockers.append("ENVIRONMENT=test — release gate must run against production config")
    blockers.extend(judge_separation_blockers("release"))
    return blockers
