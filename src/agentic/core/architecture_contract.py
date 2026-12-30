"""Executable architecture contract for the ``agentic`` package.

The contract is intentionally dependency-free (standard library only) so it
can run in the lint job before the application is imported. It analyses
module-level imports only; deliberately lazy imports inside functions are not
part of the import-time dependency graph, but they still show up in review.

Run directly with::

    uv run --no-sync python -m src.agentic.core.architecture_contract
"""

from __future__ import annotations

import ast
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Reviewed, intentional cross-layer edges. Adding a new module-level import
# between layers requires updating this set in the same change. Cross-cutting
# modules (core, observability, safety, cache) are deliberately narrow.
ALLOWED_EDGES: frozenset[tuple[str, str]] = frozenset(
    {
        ("a2a", "core"),
        ("a2a", "observability"),
        ("a2a", "safety"),
        ("agents", "a2a"),
        ("agents", "cache"),
        ("agents", "core"),
        ("agents", "llm"),
        ("agents", "rag"),
        ("agents", "tools"),
        ("api", "a2a"),
        ("api", "agents"),
        ("api", "cache"),
        ("api", "core"),
        ("api", "llm"),
        ("api", "memory"),
        ("api", "notifications"),
        ("api", "observability"),
        ("api", "orchestrator"),
        ("api", "rag"),
        ("api", "safety"),
        ("api", "tools"),
        ("api", "workflows"),
        ("cache", "core"),
        ("cache", "observability"),
        ("llm", "cache"),
        ("llm", "core"),
        ("llm", "observability"),
        ("memory", "core"),
        ("memory", "observability"),
        ("notifications", "core"),
        ("notifications", "observability"),
        ("observability", "core"),
        ("orchestrator", "a2a"),
        ("orchestrator", "cache"),
        ("orchestrator", "core"),
        ("orchestrator", "llm"),
        ("orchestrator", "memory"),
        ("orchestrator", "observability"),
        ("orchestrator", "rag"),
        ("orchestrator", "safety"),
        ("orchestrator", "workflows"),
        ("rag", "cache"),
        ("rag", "core"),
        ("rag", "llm"),
        ("rag", "observability"),
        ("safety", "core"),
        ("safety", "llm"),
        ("safety", "observability"),
        ("tools", "core"),
        ("tools", "observability"),
        ("tools", "safety"),
        ("workflows", "a2a"),
        ("workflows", "cache"),
        ("workflows", "core"),
        ("workflows", "observability"),
        ("workflows", "rag"),
    }
)


def _layers(root: Path = ROOT) -> set[str]:
    return {
        path.name
        for path in root.iterdir()
        if path.is_dir() and not path.name.startswith("__") and path.name != "__pycache__"
    }


def _target_layer(module: str, layers: set[str]) -> str | None:
    parts = module.split(".")
    if parts[:2] == ["src", "agentic"] and len(parts) > 2:
        candidate = parts[2]
    elif parts[0] == "agentic" and len(parts) > 1:
        candidate = parts[1]
    else:
        return None
    return candidate if candidate in layers else None


def _docstring_constant_ids(tree: ast.AST) -> set[int]:
    ids: set[int] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
            and node.body
            and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
            and isinstance(node.body[0].value.value, str)
        ):
            ids.add(id(node.body[0].value))
    return ids


def _is_dynamic_import_call(node: ast.Call) -> bool:
    func = node.func
    return (
        isinstance(func, ast.Attribute)
        and func.attr == "import_module"
        and isinstance(func.value, ast.Name)
        and func.value.id == "importlib"
    ) or (isinstance(func, ast.Name) and func.id in {"import_module", "__import__"})


def iter_layer_edges(root: Path = ROOT, *, include_nested: bool = True) -> list[tuple[str, str, str]]:
    """Return ``(source_layer, target_layer, source_file)`` for imports."""
    layers = _layers(root)
    edges: list[tuple[str, str, str]] = []
    for path in sorted(root.rglob("*.py")):
        relative = path.relative_to(root)
        if len(relative.parts) < 2:
            continue
        source_layer = relative.parts[0]
        if source_layer not in layers:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        nodes = list(ast.walk(tree)) if include_nested else list(tree.body)
        docstring_ids = _docstring_constant_ids(tree)
        has_dynamic_non_literal = False
        for node in nodes:
            modules: list[str] = []
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                modules = [node.module]
            elif isinstance(node, ast.Call) and node.args and _is_dynamic_import_call(node):
                if isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                    modules = [node.args[0].value]
                else:
                    has_dynamic_non_literal = True
            for module in modules:
                target_layer = _target_layer(module, layers)
                if target_layer is not None and target_layer != source_layer:
                    edges.append((source_layer, target_layer, str(path.relative_to(root.parent))))
        if has_dynamic_non_literal:
            scan_nodes = ast.walk(tree) if include_nested else (
                n for stmt in tree.body for n in ast.walk(stmt)
            )
            for node in scan_nodes:
                if (
                    isinstance(node, ast.Constant)
                    and isinstance(node.value, str)
                    and id(node) not in docstring_ids
                ):
                    target_layer = _target_layer(node.value, layers)
                    if target_layer is not None and target_layer != source_layer:
                        edges.append(
                            (source_layer, target_layer, str(path.relative_to(root.parent)))
                        )
    return sorted(set(edges))


def find_violations(edges: Iterable[tuple[str, str, str]]) -> list[str]:
    """Return human-readable messages for every edge missing from the contract."""
    violations: list[str] = []
    for source, target, path in sorted(set(edges)):
        if (source, target) not in ALLOWED_EDGES:
            violations.append(f"{path}: {source} -> {target} is not an approved layer edge")
    return violations


def find_cycles(edges: Iterable[tuple[str, str, str]]) -> list[tuple[str, ...]]:
    """Return every cycle in the layer graph (empty when the graph is a DAG)."""
    graph: dict[str, set[str]] = defaultdict(set)
    for source, target, _ in edges:
        graph[source].add(target)

    cycles: list[tuple[str, ...]] = []
    visiting: list[str] = []
    visited: set[str] = set()

    def visit(node: str) -> None:
        if node in visiting:
            start = visiting.index(node)
            cycles.append((*visiting[start:], node))
            return
        if node in visited:
            return
        visiting.append(node)
        for neighbour in sorted(graph.get(node, ())):
            visit(neighbour)
        visiting.pop()
        visited.add(node)

    for node in sorted(graph):
        visit(node)
    return cycles


def check(root: Path = ROOT) -> list[str]:
    """Return every architecture violation, including import-time cycles."""
    try:
        edges = iter_layer_edges(root, include_nested=True)
        module_edges = iter_layer_edges(root, include_nested=False)
    except TypeError:
        edges = iter_layer_edges(root)
        module_edges = edges
    problems = find_violations(edges)
    for cycle in find_cycles(module_edges):
        problems.append("layer dependency cycle: " + " -> ".join(cycle))
    return problems


def main() -> int:
    problems = check()
    if problems:
        print("Architecture contract FAILED:")
        for problem in problems:
            print(f"  - {problem}")
        return 1
    print("Architecture contract PASSED")
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised via the CLI/Makefile
    raise SystemExit(main())
