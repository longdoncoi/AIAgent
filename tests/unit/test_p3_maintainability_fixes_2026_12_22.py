"""Regression tests for P3 maintainability fixes (2026-12-22)."""

from pathlib import Path
from unittest.mock import patch

from src.agentic.core.config import Settings
from src.agentic.memory.redis_saver import RedisSaver


def test_nonstrict_jwks_strips_hs256_from_default_algorithms() -> None:
    """Default jwt_allowed_algorithms narrows to asymmetric when JWKS is set."""
    cfg = Settings(
        environment="test",
        jwt_jwks_url="https://auth.example.com/.well-known/jwks.json",
    )
    assert cfg.jwt_allowed_algorithms == ["RS256", "ES256"]
    assert "HS256" not in cfg.jwt_allowed_algorithms


def test_nonstrict_jwks_preserves_explicit_algorithm_override() -> None:
    """Explicit overrides are left untouched so decode_bearer_jwt still fails closed."""
    cfg = Settings(
        environment="test",
        jwt_jwks_url="https://auth.example.com/.well-known/jwks.json",
        jwt_allowed_algorithms=["HS256"],
    )
    assert cfg.jwt_allowed_algorithms == ["HS256"]


def test_redis_saver_retained_channel_versions_preserves_older_checkpoints() -> None:
    """Redis blob pruning retains versions referenced by all kept checkpoints."""
    with patch("src.agentic.memory.redis_saver.RedisSaver._init_redis"):
        saver = RedisSaver(redis_url=None)
    older_cp = saver.serde.dumps_typed({"channel_versions": {"messages": "1.0", "old": "2.0"}})
    newer_cp = saver.serde.dumps_typed({"channel_versions": {"messages": "3.0"}})
    saver.storage["t1"] = {
        "": {
            "cp-1": (older_cp, ("json", b"{}"), None),
            "cp-2": (newer_cp, ("json", b"{}"), "cp-1"),
        }
    }

    active = saver._retained_channel_versions("t1", "", {"messages": "3.0"})
    assert ("messages", "1.0") in active
    assert ("old", "2.0") in active
    assert ("messages", "3.0") in active

    raw_fields = [f'["ch{i}", "1.0"]' for i in range(70)] + [
        '["old", "2.0"]',
        '["messages", "3.0"]',
    ]
    stale = saver._stale_blob_fields(raw_fields, active)
    assert '["old", "2.0"]' not in stale
    assert '["messages", "3.0"]' not in stale
    assert len(stale) == 70


def test_no_isawaitable_seams_or_pure_reexport_shims() -> None:
    """Ensure removed test-double seams and pure re-export shims stay gone."""
    root = Path(__file__).resolve().parents[2]
    assert not (root / "src/agentic/cache/redaction.py").exists()
    assert not (root / "src/agentic/tools/execution_context.py").exists()
    for py_file in (root / "src/agentic").rglob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        assert "inspect.isawaitable" not in text, str(py_file)


def test_architecture_md_lists_key_modules() -> None:
    """Architecture.md tree matches actual codebase module layout."""
    arch = Path("Architecture.md").read_text(encoding="utf-8")
    assert arch.startswith("# Architecture.md")
    for expected in (
        "chat_runner.py",
        "queue_jobs.py",
        "queue_scripts.py",
        "queue_worker.py",
        "worker_main.py",
        "admin.py",
        "chat_jobs.py",
        "billing_ledger.py",
        "architecture_contract.py",
        "execution_context.py",
        "redaction.py",
        "redis_blob_mixin.py",
        "checkpoint_maintenance.py",
    ):
        assert expected in arch, f"Missing {expected} in Architecture.md"
    assert "src/agentic/cache/redaction.py" not in arch
