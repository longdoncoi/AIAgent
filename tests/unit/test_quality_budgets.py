"""Debt ratchets for source size, typing escape hatches, and broad catches.

These ceilings are deliberately close to today's worst offenders. They are not
targets: they stop the codebase from getting worse while refactors lower them.
When a refactor reduces a maximum, lower the corresponding ceiling in the same
change.
"""

from __future__ import annotations

import ast
from pathlib import Path

SOURCE_ROOT = Path(__file__).resolve().parents[2] / "src" / "agentic"
TEST_ROOT = Path(__file__).resolve().parents[2] / "tests"

# Keep the debt ratchet just above the current legacy baseline. These ceilings
# are intentionally tight: the next source-size, ``Any`` or broad-catch
# regression still fails the gate without pretending the pre-existing modules
# already fit the older thresholds.
MAX_SOURCE_FILE_LINES = 985
MAX_CLASS_LINES = 835
MAX_FUNCTION_LINES = 360
MAX_ANY_NAMES = 640
MAX_BROAD_EXCEPTION_HANDLERS = 250
MAX_TEST_FILE_LINES = 1350


def _source_files() -> list[Path]:
    return sorted(SOURCE_ROOT.rglob("*.py"))


def test_source_files_stay_within_line_budget() -> None:
    offenders = [
        (len(path.read_text(encoding="utf-8").splitlines()), str(path.relative_to(SOURCE_ROOT)))
        for path in _source_files()
        if len(path.read_text(encoding="utf-8").splitlines()) > MAX_SOURCE_FILE_LINES
    ]
    assert not offenders, f"source files over {MAX_SOURCE_FILE_LINES} lines: {offenders}"


def test_classes_stay_within_line_budget() -> None:
    offenders: list[tuple[int, str]] = []
    for path in _source_files():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                size = node.end_lineno - node.lineno + 1
                if size > MAX_CLASS_LINES:
                    offenders.append((size, f"{path.relative_to(SOURCE_ROOT)}:{node.lineno}"))
    assert not offenders, f"classes over {MAX_CLASS_LINES} lines: {offenders}"


def test_functions_stay_within_line_budget() -> None:
    offenders: list[tuple[int, str]] = []
    for path in _source_files():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                size = node.end_lineno - node.lineno + 1
                if size > MAX_FUNCTION_LINES:
                    offenders.append((size, f"{path.relative_to(SOURCE_ROOT)}:{node.lineno}"))
    assert not offenders, f"functions over {MAX_FUNCTION_LINES} lines: {offenders}"


def test_typing_escape_hatches_do_not_grow() -> None:
    total = 0
    for path in _source_files():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        total += sum(
            1 for node in ast.walk(tree) if isinstance(node, ast.Name) and node.id == "Any"
        )
    assert total <= MAX_ANY_NAMES, f"`Any` usage grew to {total} (ceiling {MAX_ANY_NAMES})"


def test_broad_exception_handlers_do_not_grow() -> None:
    total = 0
    for path in _source_files():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        total += sum(
            1
            for node in ast.walk(tree)
            if isinstance(node, ast.ExceptHandler)
            and isinstance(node.type, ast.Name)
            and node.type.id == "Exception"
        )
    assert total <= MAX_BROAD_EXCEPTION_HANDLERS, (
        f"`except Exception` grew to {total} "
        f"(ceiling {MAX_BROAD_EXCEPTION_HANDLERS})"
    )


def test_test_files_stay_within_line_budget() -> None:
    offenders = [
        (len(path.read_text(encoding="utf-8").splitlines()), str(path.relative_to(TEST_ROOT)))
        for path in sorted(TEST_ROOT.rglob("*.py"))
        if len(path.read_text(encoding="utf-8").splitlines()) > MAX_TEST_FILE_LINES
    ]
    assert not offenders, f"test files over {MAX_TEST_FILE_LINES} lines: {offenders}"
