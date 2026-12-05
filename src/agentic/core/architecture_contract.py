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
        ("a2a", "rag"),
        ("a2a", "safety"),
        ("a2a", "tools"),
        ("agents", "a2a"),
        ("agents", "core"),
        ("agents", "llm"),
        ("agents", "rag"),
        ("agents", "tools"),
        ("api", "cache"),
        ("api", "core"),
        ("api", "llm"),
        ("api", "memory"),
        ("api", "observability"),
        ("api", "orchestrator"),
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
        ("memory", "safety"),
        ("observability", "core"),
        ("orchestrator", "a2a"),
        ("orchestrator", "cache"),
        ("orchestrator", "core"),
        ("orchestrator", "llm"),
        ("orchestrator", "memory"),
        ("orchestrator", "observability"),
        ("orchestrator", "rag"),
        ("orchestrator", "safety"),
        ("rag", "cache"),
        ("rag", "core"),
        ("rag", "observability"),
        ("safety", "core"),
        ("safety", "observability"),
        ("tools", "core"),
        ("tools", "observability"),
        ("tools", "safety"),
        ("workflows", "core"),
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


def iter_layer_edges(root: Path = ROOT) -> list[tuple[str, str, str]]:
    """Return ``(source_layer, target_layer, source_file)`` for module-level imports."""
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
        for node in tree.body:
            modules: list[str] = []
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                modules = [node.module]
            for module in modules:
                target_layer = _target_layer(module, layers)
                if target_layer is not None and target_layer != source_layer:
                    edges.append((source_layer, target_layer, str(path.relative_to(root.parent))))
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
    """Return every architecture violation, including cycles."""
    edges = iter_layer_edges(root)
    problems = find_violations(edges)
    for cycle in find_cycles(edges):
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
