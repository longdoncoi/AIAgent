"""Local CI preflight mirroring GitHub Actions lint, secret, budget, and manifest gates."""

from __future__ import annotations

import argparse
import glob
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.audit_production_dependencies import (  # noqa: E402
    PIP_AUDIT_IGNORES,
    build_audit_command,
    build_export_command,
)

REQUIRED_K8S_RESOURCES = (
    "namespace.yaml",
    "ingress.yaml",
    "network-policy.yaml",
    "otel-collector.yaml",
    "tempo.yaml",
    "loki.yaml",
    "prometheus.yaml",
    "grafana.yaml",
    "observability-configmaps.yaml",
    "monitoring.yaml",
    "external-secret.yaml",
    "backup.yaml",
)


def _run(label: str, cmd: list[str]) -> bool:
    print(f"[preflight] {label}...", flush=True)
    result = subprocess.run(cmd, cwd=ROOT, check=False)
    if result.returncode != 0:
        print(f"[preflight] FAILED: {label} (exit {result.returncode})", flush=True)
        return False
    return True


def _check_deploy_yaml_and_invariants() -> bool:
    print("[preflight] Parsing deployment and workflow YAML...", flush=True)
    yaml_files = sorted(
        glob.glob(str(ROOT / "deploy" / "**" / "*.yaml"), recursive=True)
        + glob.glob(str(ROOT / ".github" / "workflows" / "*.yml"))
    )
    deploy_docs: list[tuple[str, dict[str, object]]] = []
    for raw_path in yaml_files:
        path = Path(raw_path)
        rel = str(path.relative_to(ROOT)).replace("\\", "/")
        try:
            loaded = list(yaml.safe_load_all(path.read_text(encoding="utf-8")))
        except yaml.YAMLError as exc:
            print(f"[preflight] FAILED: invalid YAML in {rel}: {exc}", flush=True)
            return False
        if rel.startswith("deploy/"):
            for doc in loaded:
                if isinstance(doc, dict):
                    deploy_docs.append((rel, doc))

    errors: list[str] = []
    for rel, doc in deploy_docs:
        if re.search(r"image:\s*\S+:latest\b", yaml.safe_dump(doc)):
            errors.append(f"{rel}: mutable :latest image reference")

    kust_path = ROOT / "deploy" / "k8s" / "kustomization.yaml"
    kust = yaml.safe_load(kust_path.read_text(encoding="utf-8"))
    resources = set(kust.get("resources", [])) if isinstance(kust, dict) else set()
    for required in REQUIRED_K8S_RESOURCES:
        if required not in resources:
            errors.append(f"deploy/k8s/kustomization.yaml is missing {required}")

    if errors:
        print("[preflight] FAILED: deployment invariant errors:", flush=True)
        for err in errors:
            print(f"  - {err}", flush=True)
        return False
    return True


def _run_pip_audit() -> bool:
    with tempfile.TemporaryDirectory(prefix="agentic-preflight-audit-") as tmp_dir:
        req_file = Path(tmp_dir) / "production-requirements.txt"
        if not _run(
            "uv export (production + neural)",
            build_export_command(req_file, include_neural=True),
        ):
            return False
        return _run(
            "pip-audit (production + neural)",
            build_audit_command(req_file, ignores=PIP_AUDIT_IGNORES),
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--full",
        action="store_true",
        help=(
            "Also run pip-audit (+ neural), kustomize renders, smoke evals, "
            "and full pytest suite with coverage thresholds."
        ),
    )
    args = parser.parse_args()

    gitleaks = shutil.which("gitleaks")
    if gitleaks is None:
        print(
            "[preflight] FAILED: gitleaks not found in PATH. Install gitleaks >= 8.30.1 "
            "so secret scans run locally before push.",
            flush=True,
        )
        return 1

    checks: list[tuple[str, list[str]]] = [
        (
            "Secret scan (gitleaks, full history)",
            [
                gitleaks,
                "git",
                ".",
                "--config",
                ".gitleaks.toml",
                "--gitleaks-ignore-path",
                ".gitleaksignore",
                "--redact=100",
                "--no-banner",
            ],
        ),
        ("Lockfile sync (uv lock --check)", ["uv", "lock", "--check"]),
        (
            "Lint (ruff)",
            ["uv", "run", "--no-sync", "ruff", "check", "src/", "evals/", "tests/", "scripts/"],
        ),
        (
            "Type check (mypy)",
            ["uv", "run", "--no-sync", "mypy", "src/", "evals/", "scripts/"],
        ),
        (
            "Architecture contract",
            ["uv", "run", "--no-sync", "python", "scripts/check_architecture.py", "--strict-v2"],
        ),
        (
            "Static security scan (bandit)",
            ["uv", "run", "--no-sync", "bandit", "-r", "src/", "-lll", "-q"],
        ),
        (
            "Quality budgets & CI regression guards",
            [
                "uv",
                "run",
                "--no-sync",
                "pytest",
                "tests/unit/test_quality_budgets.py",
                "tests/unit/test_deploy_hardening_v3.py",
                "tests/unit/test_source_readiness_v12.py",
                "tests/v2/test_ci_regression_guards.py",
                "tests/v2/test_deploy_invariants.py",
                "-q",
                "--no-cov",
            ],
        ),
        (
            "Restore drill smoke check",
            ["uv", "run", "--no-sync", "python", "scripts/restore_drill.py", "--smoke"],
        ),
    ]

    for label, cmd in checks:
        if not _run(label, cmd):
            return 1

    if not _check_deploy_yaml_and_invariants():
        return 1

    if args.full:
        if not _run_pip_audit():
            return 1
        kubectl = shutil.which("kubectl")
        if kubectl is not None:
            for overlay in ("production", "production-ha"):
                overlay_path = ROOT / "deploy" / "overlays" / overlay
                if not _run(
                    f"kubectl kustomize ({overlay})",
                    [kubectl, "kustomize", str(overlay_path)],
                ):
                    return 1
        full_checks: list[tuple[str, list[str]]] = [
            (
                "Full pytest suite (line & branch coverage)",
                [
                    "uv",
                    "run",
                    "--no-sync",
                    "python",
                    "-m",
                    "pytest",
                    "tests/",
                    "-n",
                    "auto",
                    "-q",
                    "--cov=src",
                    "--cov-branch",
                    "--cov-report=term-missing",
                    "--cov-report=json:coverage.json",
                    "--cov-fail-under=85",
                ],
            ),
            (
                "Coverage thresholds",
                ["uv", "run", "--no-sync", "python", "scripts/check_coverage_thresholds.py", "coverage.json"],
            ),
            (
                "Smoke benchmark (evals/run_eval.py)",
                ["uv", "run", "--no-sync", "python", "evals/run_eval.py", "--mode", "smoke"],
            ),
            (
                "Promptfoo smoke check",
                ["uv", "run", "--no-sync", "python", "evals/promptfoo_runner.py", "--mode", "smoke"],
            ),
            (
                "Red-teaming defense benchmark",
                ["uv", "run", "--no-sync", "python", "evals/red_teaming_runner.py"],
            ),
        ]
        for label, cmd in full_checks:
            if not _run(label, cmd):
                return 1

    print("[preflight] ALL CHECKS PASSED", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
