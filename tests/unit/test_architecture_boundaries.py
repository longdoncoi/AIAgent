"""Regression tests for the executable architecture contract.

These tests fail when a module-level import introduces an unreviewed layer
dependency, when ``core`` starts depending on an outer layer, or when the
layer graph stops being acyclic.
"""

from pathlib import Path

import pytest

from src.agentic.core import architecture_contract as contract
from src.agentic.core.architecture_contract import (
    ALLOWED_EDGES,
    _target_layer,
    check,
    find_cycles,
    find_violations,
    iter_layer_edges,
)


def test_no_unapproved_cross_layer_imports() -> None:
    violations = find_violations(iter_layer_edges())
    assert not violations, "\n".join(violations)


def test_core_has_no_outgoing_layer_dependencies() -> None:
    outgoing = {(source, target) for source, target, _ in iter_layer_edges() if source == "core"}
    assert not outgoing, f"core must stay dependency-free, found: {sorted(outgoing)}"


def test_layer_graph_is_acyclic() -> None:
    cycles = find_cycles(iter_layer_edges())
    assert not cycles, "layer dependency cycles: " + "; ".join(" -> ".join(c) for c in cycles)


def test_contract_has_no_stale_edges() -> None:
    observed = {(source, target) for source, target, _ in iter_layer_edges()}
    stale = ALLOWED_EDGES - observed
    assert not stale, f"contract lists edges that no longer exist: {sorted(stale)}"


def test_check_reports_no_problems() -> None:
    assert check() == []


def test_target_layer_accepts_src_and_bare_package_prefixes() -> None:
    layers = {"api", "core"}
    assert _target_layer("src.agentic.api.deps", layers) == "api"
    assert _target_layer("agentic.api.deps", layers) == "api"
    assert _target_layer("src.agentic", layers) is None
    assert _target_layer("os.path", layers) is None
    assert _target_layer("agentic.unknown.deps", layers) is None


def test_iter_layer_edges_handles_relative_imports_and_non_layers(tmp_path: Path) -> None:
    (tmp_path / "core").mkdir()
    (tmp_path / "api").mkdir()
    (tmp_path / "core" / "a.py").write_text(
        "import os\n"
        "from . import sibling\n"
        "from src.agentic.api.deps import thing\n"
        "import agentic.api.client\n",
        encoding="utf-8",
    )
    (tmp_path / "top.py").write_text("from src.agentic.api import x\n", encoding="utf-8")
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__" / "ignored.py").write_text(
        "from src.agentic.api import x\n", encoding="utf-8"
    )

    edges = iter_layer_edges(tmp_path)
    assert [(source, target) for source, target, _ in edges] == [("core", "api")]


def test_find_violations_reports_unapproved_edges() -> None:
    problems = find_violations([("core", "api", "src/agentic/core/x.py")])
    assert problems == [
        "src/agentic/core/x.py: core -> api is not an approved layer edge"
    ]


def test_find_cycles_detects_cycle_and_ignores_dag_nodes() -> None:
    cycles = find_cycles(
        [
            ("a", "b", "f"),
            ("b", "c", "f"),
            ("c", "a", "f"),
            ("c", "d", "f"),
            ("d", "d", "f"),
        ]
    )
    assert cycles
    assert set(cycles[0]) == {"a", "b", "c"}
    assert any(cycle == ("d", "d") for cycle in cycles)


def test_check_reports_cycles(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        contract,
        "iter_layer_edges",
        lambda root=contract.ROOT: [("a", "b", "f"), ("b", "a", "f")],
    )
    problems = check()
    assert any(problem.startswith("layer dependency cycle:") for problem in problems)


def test_main_prints_pass_and_fail(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(contract, "check", lambda: [])
    assert contract.main() == 0
    assert "PASSED" in capsys.readouterr().out

    monkeypatch.setattr(contract, "check", lambda: ["bad edge"])
    assert contract.main() == 1
    output = capsys.readouterr().out
    assert "FAILED" in output
    assert "bad edge" in output
