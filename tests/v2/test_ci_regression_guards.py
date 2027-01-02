"""Permanent regression guards preventing historical GitHub Actions CI failures from recurring.

Failure classes covered:
1. Standalone script / eval import-order bugs (``ModuleNotFoundError: No module named 'src'``).
2. CLI flag drift between scripts and CI / PRR / Makefile / K8s callers (e.g. ``--smoke``).
3. ``migrations/env.py`` failing on URL-encoded ``%`` characters in PostgreSQL URIs.
4. ``pip-audit`` ignore-list drift or omitting ``--extra neural`` shipped in ``Dockerfile.agent``.
5. Stale deleted paths inside ``scripts/check_coverage_thresholds.py::CRITICAL_COVERAGE_FLOORS``.
6. Container Dockerfile pinning, non-root execution, frozen sync, and launcher allowlist drift.
7. ``.githooks/pre-push`` / ``scripts/preflight_ci.py`` coverage of secret scan and guards.
"""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from scripts.audit_production_dependencies import PIP_AUDIT_IGNORES
from scripts.check_coverage_thresholds import CRITICAL_COVERAGE_FLOORS
from scripts.generate_prr_evidence import CHECKS as PRR_CHECKS
from src.agentic.entrypoints.launcher import _ALLOWLIST as LAUNCHER_ALLOWLIST

ROOT = Path(__file__).resolve().parents[2]


def _module_sys_path_guard_line(tree: ast.AST) -> int | None:
    """Return the earliest line number that modifies ``sys.path`` at module level."""
    if not isinstance(tree, ast.Module):
        return None
    for stmt in tree.body:
        for node in ast.walk(stmt):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in {"insert", "append"}
                and isinstance(node.func.value, ast.Attribute)
                and node.func.value.attr == "path"
                and isinstance(node.func.value.value, ast.Name)
                and node.func.value.value.id == "sys"
            ):
                return node.lineno
    return None


def _first_top_level_repo_import(tree: ast.AST, prefixes: tuple[str, ...]) -> tuple[int, str] | None:
    """Return ``(lineno, module)`` for the first module-level import matching ``prefixes``."""
    if not isinstance(tree, ast.Module):
        return None
    for stmt in tree.body:
        if isinstance(stmt, ast.ImportFrom) and stmt.level == 0 and stmt.module:
            if any(stmt.module == p or stmt.module.startswith(f"{p}.") for p in prefixes):
                return stmt.lineno, stmt.module
        elif isinstance(stmt, ast.Import):
            for alias in stmt.names:
                if any(alias.name == p or alias.name.startswith(f"{p}.") for p in prefixes):
                    return stmt.lineno, alias.name
    return None


def _argparse_long_flags(path: Path) -> set[str]:
    """Extract every ``--long-flag`` passed to ``add_argument`` in a Python file."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    flags: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_argument"
        ):
            for arg in node.args:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.startswith("--"):
                    flags.add(arg.value)
    return flags


def _has_main_guard(tree: ast.AST) -> bool:
    """Return True when the module defines an ``if __name__ == '__main__':`` entrypoint."""
    if not isinstance(tree, ast.Module):
        return False
    return any(
        isinstance(stmt, ast.If)
        and isinstance(stmt.test, ast.Compare)
        and isinstance(stmt.test.left, ast.Name)
        and stmt.test.left.id == "__name__"
        and any(isinstance(c, ast.Constant) and c.value == "__main__" for c in stmt.test.comparators)
        for stmt in tree.body
    )


def test_scripts_and_evals_guard_sys_path_before_repo_imports() -> None:
    offenders: list[str] = []
    for folder, prefixes, require_all in (
        ("scripts", ("src", "agentic", "scripts", "evals"), True),
        ("evals", ("src", "agentic", "evals"), False),
    ):
        for path in sorted((ROOT / folder).glob("*.py")):
            if path.name.startswith("__"):
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"))
            if not require_all and not _has_main_guard(tree) and path.name != "_v2_bridge.py":
                continue
            first_imp = _first_top_level_repo_import(tree, prefixes)
            if first_imp is None:
                continue
            guard_line = _module_sys_path_guard_line(tree)
            if guard_line is None or first_imp[0] < guard_line:
                offenders.append(
                    f"{path.relative_to(ROOT).as_posix()}: imports '{first_imp[1]}' at line "
                    f"{first_imp[0]} before sys.path guard (line {guard_line})"
                )
    assert not offenders, f"Missing/late sys.path guard(s): {offenders}"


def test_migrate_db_and_restore_drill_run_without_pythonpath() -> None:
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)

    migrate_proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "migrate_db.py"), "--help"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert migrate_proc.returncode == 0, migrate_proc.stderr or migrate_proc.stdout

    restore_proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "restore_drill.py"), "--smoke"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert restore_proc.returncode == 0, restore_proc.stderr or restore_proc.stdout
    payload = json.loads(restore_proc.stdout)
    assert payload["mode"] == "smoke"
    assert payload["checksum_verified"] is True
    assert payload["audit_valid"] is True
    assert payload["records"] == 1


def test_prr_and_ci_script_invocations_match_target_cli_flags() -> None:
    invocations: list[tuple[str, str, list[str]]] = []

    for name, cmd in PRR_CHECKS:
        if len(cmd) >= 2 and cmd[1].startswith(("scripts/", "evals/")) and cmd[1].endswith(".py"):
            flags = [token for token in cmd[2:] if token.startswith("--")]
            invocations.append((f"generate_prr_evidence:{name}", cmd[1], flags))

    ci_text = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    for line in ci_text.splitlines():
        match = re.search(r"python\s+((?:scripts|evals)/[A-Za-z0-9_.-]+\.py)([^\n]*)", line)
        if not match:
            continue
        script_rel, rest = match.group(1), match.group(2)
        flags = re.findall(r"--[a-zA-Z0-9-]+", rest)
        invocations.append(("ci.yml", script_rel, flags))

    live_text = (ROOT / ".github" / "workflows" / "live-e2e.yml").read_text(encoding="utf-8")
    for match in re.finditer(
        r"python[ \t]+((?:scripts|evals)/[A-Za-z0-9_.-]+\.py)((?:[ \t]*\\\r?\n[^\r\n]*|[ \t]+[^\r\n]*)*)",
        live_text,
    ):
        script_rel = match.group(1)
        joined = re.sub(r"\\\r?\n", " ", match.group(2))
        flags = re.findall(r"--[a-zA-Z0-9-]+", joined)
        invocations.append(("live-e2e.yml", script_rel, flags))

    missing: list[str] = []
    for source, script_rel, flags in invocations:
        script_path = ROOT / script_rel
        if not script_path.is_file():
            missing.append(f"{source}: missing script {script_rel}")
            continue
        supported = _argparse_long_flags(script_path)
        for flag in flags:
            if flag not in supported:
                missing.append(f"{source}: {script_rel} does not accept {flag} (supported: {sorted(supported)})")
    assert not missing, f"CLI flag drift detected: {missing}"


def test_alembic_env_handles_percent_encoded_database_uri() -> None:
    env_text = (ROOT / "migrations" / "env.py").read_text(encoding="utf-8")
    assert 'pg_uri.replace("%", "%%")' in env_text

    env = dict(os.environ)
    env["POSTGRES_URI"] = "postgresql://agentic_user:p%40ss%2Fword@localhost:5432/agentic_db"
    code = (
        "from alembic import command; "
        "from alembic.config import Config; "
        "command.upgrade(Config('alembic.ini'), 'head', sql=True)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    assert "CREATE TABLE outbox_events" in proc.stdout


def test_pip_audit_ignores_and_neural_extra_stay_in_sync() -> None:
    ci_text = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    audit_step = ci_text.split("pip-audit)", maxsplit=1)[1].split("test-and-eval:", maxsplit=1)[0]

    for required in ("--frozen", "--no-dev", "--extra neural", "--no-deps", "--disable-pip"):
        assert required in audit_step, f"ci.yml pip-audit step missing {required!r}"

    ci_ignores = tuple(sorted(re.findall(r"--ignore-vuln\s+([A-Z0-9-]+)", audit_step)))
    assert ci_ignores == tuple(sorted(PIP_AUDIT_IGNORES)), (
        f"pip-audit ignore drift: ci.yml={ci_ignores} vs audit_production_dependencies.py={PIP_AUDIT_IGNORES}"
    )


def test_critical_coverage_floors_only_reference_existing_v2_files() -> None:
    assert len(CRITICAL_COVERAGE_FLOORS) >= 10
    missing: list[str] = []
    invalid: list[str] = []
    for rel_path, (line_min, branch_min) in CRITICAL_COVERAGE_FLOORS.items():
        if not rel_path.startswith("src/agentic/") or not (ROOT / rel_path).is_file():
            missing.append(rel_path)
        if not (0.0 < line_min <= 100.0 and 0.0 < branch_min <= 100.0):
            invalid.append(f"{rel_path}: ({line_min}, {branch_min})")
    assert not missing, f"Stale/missing paths in CRITICAL_COVERAGE_FLOORS: {missing}"
    assert not invalid, f"Invalid coverage floor bounds: {invalid}"


def test_dockerfiles_pin_digests_run_non_root_and_use_allowlisted_launcher() -> None:
    dockerfiles = sorted((ROOT / "deploy" / "docker").glob("Dockerfile.*"))
    assert dockerfiles, "expected deploy/docker/Dockerfile.* files"
    for df in dockerfiles:
        text = df.read_text(encoding="utf-8")
        for arg in ("PYTHON_BUILD", "PYTHON_RUNTIME", "UV_VERSION"):
            assert re.search(rf"ARG\s+{arg}=\S+@sha256:[0-9a-f]{{64}}", text), (
                f"{df.name}: {arg} is not pinned by sha256 digest"
            )
        # Prevent regressing back to Debian bookworm (90 unfixed OS HIGH/CRITICAL CVEs under Trivy ignore-unfixed=false).
        assert "slim-bookworm" not in text, (
            f"{df.name}: must not use python:*-slim-bookworm (use pinned distroless Chainguard)"
        )
        assert "cgr.dev/chainguard/python:" in text, (
            f"{df.name}: must use digest-pinned distroless Chainguard Python base image"
        )
        assert "USER 65532:65532" in text, f"{df.name}: must run as non-root 65532:65532"
        assert "uv sync --frozen --no-dev" in text, f"{df.name}: must install frozen --no-dev lockfile"
        cmd_match = re.search(
            r'CMD\s+\["python",\s*"-m",\s*"src\.agentic\.entrypoints\.launcher",\s*"([^"]+)"\]',
            text,
        )
        assert cmd_match is not None, f"{df.name}: must launch via src.agentic.entrypoints.launcher"
        assert cmd_match.group(1) in LAUNCHER_ALLOWLIST, (
            f"{df.name}: launcher mode {cmd_match.group(1)!r} not in _ALLOWLIST"
        )


def test_pre_push_hook_runs_preflight_with_gitleaks_and_ci_guards() -> None:
    hook_text = (ROOT / ".githooks" / "pre-push").read_text(encoding="utf-8")
    assert "scripts/preflight_ci.py" in hook_text

    preflight_text = (ROOT / "scripts" / "preflight_ci.py").read_text(encoding="utf-8")
    for required in (
        "gitleaks",
        "uv",
        "ruff",
        "mypy",
        "check_architecture.py",
        "bandit",
        "test_quality_budgets.py",
        "test_ci_regression_guards.py",
        "restore_drill.py",
        "PIP_AUDIT_IGNORES",
    ):
        assert required in preflight_text, f"scripts/preflight_ci.py missing {required!r}"
