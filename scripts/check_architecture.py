"""Strict executable architecture contract for AIAgent v2 (Hexagonal DAG).

Dependency-free (stdlib only) so CI runs it before installing runtime extras.
Checks BOTH module-level AND nested/lazy imports so cycles or layer bypasses
cannot hide inside function bodies.

Run:
    uv run --no-sync python scripts/check_architecture.py
    uv run --no-sync python scripts/check_architecture.py --strict-v2
"""

from __future__ import annotations

import argparse
import ast
import sys
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
AGENTIC_ROOT = REPO_ROOT / "src" / "agentic"
MIGRATIONS_ROOT = REPO_ROOT / "migrations"

V2_LAYERS: frozenset[str] = frozenset(
    {"domain", "ports", "orchestration", "infrastructure", "application", "entrypoints"}
)

# Standalone microservice packages explicitly approved under src/agentic/.
# They are isolated from the 6-layer Hexagonal DAG (v2 layers may not import them),
# and are still checked for forbidden insecure runtime imports.
STANDALONE_MICROSERVICE_DIRS: frozenset[str] = frozenset({"PEFT"})

# Strict Hexagonal DAG rules.
# application/container.py is the sole composition root permitted to wire
# infrastructure adapters into ports.
ALLOWED_LAYER_EDGES: dict[str, frozenset[str]] = {
    "domain": frozenset(),
    "ports": frozenset({"domain"}),
    "orchestration": frozenset({"domain", "ports"}),
    "infrastructure": frozenset({"domain", "ports"}),
    "application": frozenset({"domain", "ports", "orchestration"}),
    "entrypoints": frozenset({"domain", "ports", "application", "infrastructure", "orchestration"}),
}

# Only this file may import infrastructure from application/.
COMPOSITION_ROOT_REL = Path("src/agentic/application/container.py")

# Disallowed imports inside runtime v2 code (security & cleanliness).
FORBIDDEN_RUNTIME_IMPORTS: frozenset[str] = frozenset({"pickle", "cPickle", "marshal", "shelve"})
# Explicit study-only allowlist: HMAC-verified pickle comparison in dev/test
# (strict staging/production rejects pickle payloads at runtime).
ALLOWLISTED_PICKLE_FILES: frozenset[Path] = frozenset(
    {Path("src/agentic/infrastructure/persistence/checkpointer_redis.py")}
)


def _extract_target_layer(module: str) -> str | None:
    parts = module.split(".")
    if parts[:2] == ["src", "agentic"] and len(parts) > 2 and parts[2] in V2_LAYERS:
        return parts[2]
    if parts[0] == "agentic" and len(parts) > 1 and parts[1] in V2_LAYERS:
        return parts[1]
    return None


def _is_dynamic_import(node: ast.Call) -> bool:
    func = node.func
    return (
        isinstance(func, ast.Attribute)
        and func.attr == "import_module"
        and isinstance(func.value, ast.Name)
        and func.value.id == "importlib"
    ) or (isinstance(func, ast.Name) and func.id in {"import_module", "__import__"})


def _iter_imported_modules(tree: ast.AST) -> Iterable[str]:
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            yield node.module
        elif (
            isinstance(node, ast.Call)
            and node.args
            and _is_dynamic_import(node)
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            yield node.args[0].value


def _find_cycles(graph: dict[str, set[str]]) -> list[tuple[str, ...]]:
    cycles: list[tuple[str, ...]] = []
    visiting: list[str] = []
    visited: set[str] = set()

    def dfs(node: str) -> None:
        if node in visiting:
            start = visiting.index(node)
            cycles.append((*visiting[start:], node))
            return
        if node in visited:
            return
        visiting.append(node)
        for nxt in sorted(graph.get(node, ())):
            dfs(nxt)
        visiting.pop()
        visited.add(node)

    for node in sorted(graph):
        dfs(node)
    return cycles


def _check_domain_purity(path: Path, rel: Path, tree: ast.AST) -> list[str]:
    allowed_roots = frozenset(sys.stdlib_module_names) | {"pydantic", "pydantic_settings", "src", "agentic"}
    violations: list[str] = []
    for mod in _iter_imported_modules(tree):
        root = mod.split(".")[0]
        if root not in allowed_roots:
            violations.append(f"{rel.as_posix()}: domain layer must not import third-party '{mod}'")
    return violations


def _check_migrations(migrations_root: Path) -> list[str]:
    if not migrations_root.exists():
        return []
    violations: list[str] = []
    for path in sorted(migrations_root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        rel = path.relative_to(REPO_ROOT)
        for mod in _iter_imported_modules(tree):
            if mod.startswith(("src.agentic", "agentic")):
                violations.append(f"{rel.as_posix()}: migration must not import app code '{mod}'")
    return violations


def check_architecture(
    *,
    agentic_root: Path = AGENTIC_ROOT,
    migrations_root: Path = MIGRATIONS_ROOT,
    strict_v2: bool = False,
) -> list[str]:
    """Return every architecture violation found in the v2 package tree."""
    violations: list[str] = []
    graph: dict[str, set[str]] = defaultdict(set)

    if strict_v2 and agentic_root.exists():
        for entry in sorted(agentic_root.iterdir()):
            if (
                entry.is_dir()
                and not entry.name.startswith("__")
                and entry.name not in V2_LAYERS
                and entry.name not in STANDALONE_MICROSERVICE_DIRS
            ):
                violations.append(f"src/agentic/{entry.name}: legacy v1 package remains under --strict-v2")

    if not agentic_root.exists():
        return violations

    for service_dir_name in sorted(STANDALONE_MICROSERVICE_DIRS):
        service_dir = agentic_root / service_dir_name
        if not service_dir.exists():
            continue
        for path in sorted(service_dir.rglob("*.py")):
            rel = path.relative_to(REPO_ROOT) if path.is_relative_to(REPO_ROOT) else path.relative_to(agentic_root)
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for mod in _iter_imported_modules(tree):
                top = mod.split(".")[0]
                if top in FORBIDDEN_RUNTIME_IMPORTS:
                    violations.append(f"{rel.as_posix()}: forbidden insecure import '{mod}'")
                target = _extract_target_layer(mod)
                if target is not None:
                    violations.append(
                        f"{rel.as_posix()}: standalone microservice must not import v2 layer '{target}' ('{mod}')"
                    )

    for layer in sorted(V2_LAYERS):
        layer_dir = agentic_root / layer
        if not layer_dir.exists():
            continue
        for path in sorted(layer_dir.rglob("*.py")):
            rel = path.relative_to(REPO_ROOT)
            tree = ast.parse(path.read_text(encoding="utf-8"))

            if layer == "domain":
                violations.extend(_check_domain_purity(path, rel, tree))

            for mod in _iter_imported_modules(tree):
                top = mod.split(".")[0]
                if top in FORBIDDEN_RUNTIME_IMPORTS and not (
                    top == "pickle" and rel in ALLOWLISTED_PICKLE_FILES
                ):
                    violations.append(f"{rel.as_posix()}: forbidden insecure import '{mod}'")

                target = _extract_target_layer(mod)
                if target is None or target == layer:
                    if strict_v2 and mod.startswith("src.agentic."):
                        parts = mod.split(".")
                        if len(parts) > 2 and parts[2] not in V2_LAYERS and parts[2] != "__init__":
                            violations.append(f"{rel.as_posix()}: imports legacy v1 module '{mod}'")
                    continue

                is_composition_wire = rel == COMPOSITION_ROOT_REL and target == "infrastructure"
                if target not in ALLOWED_LAYER_EDGES[layer] and not is_composition_wire:
                    violations.append(
                        f"{rel.as_posix()}: forbidden edge {layer} -> {target} ('{mod}')"
                    )
                if not is_composition_wire:
                    graph[layer].add(target)

    for cycle in _find_cycles(graph):
        violations.append("layer dependency cycle: " + " -> ".join(cycle))

    if strict_v2:
        violations.extend(_check_migrations(migrations_root))

    return sorted(set(violations))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify AIAgent v2 Hexagonal architecture DAG.")
    parser.add_argument(
        "--strict-v2",
        action="store_true",
        help="Fail if legacy v1 packages remain or migrations import app code.",
    )
    args = parser.parse_args(argv)
    violations = check_architecture(strict_v2=args.strict_v2)
    if violations:
        print("Architecture contract FAILED:")
        for item in violations:
            print(f"  - {item}")
        return 1
    mode = "strict-v2" if args.strict_v2 else "v2-layers"
    print(f"Architecture contract PASSED ({mode})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
