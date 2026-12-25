"""Idea #35: Pure-stdlib Python AST test-impact graph resolver.

Maps changed files to the exact minimal transitively affected test set using
AST import extraction and reverse-dependency BFS closure. Fails closed to ALL
tests on syntax errors, dynamic imports, non-Python/config changes, conftest.py,
or unknown files so false-skip rate stays strictly 0%.
"""

from __future__ import annotations

import ast
from collections import deque
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any

MODULE_META: dict[str, Any] = {
    "id": "f35_ast_test_impact_graph",
    "name": "AST Test-Impact Dependency Closure Resolver",
    "category": "Distributed Agent Fleet & Governance",
    "summary": (
        "Builds a pure-stdlib Python AST import graph and resolves the minimal "
        "affected test closure with conservative fail-closed fallback (zero "
        "false skips)."
    ),
    "status": "VERIFIED",
}

_DYNAMIC_CALL_NAMES = frozenset({"__import__", "eval", "exec"})
_DYNAMIC_MODULES = frozenset({"importlib", "pkgutil", "runpy"})


@dataclass(frozen=True)
class DependencyGraph:
    """Directed forward and reverse import adjacency maps for a Python repo."""

    files: frozenset[str]
    test_files: frozenset[str]
    forward_deps: dict[str, frozenset[str]]
    reverse_deps: dict[str, frozenset[str]]
    parse_errors: dict[str, str]
    dynamic_risk_files: frozenset[str]


def _normalize_path(path: str) -> str:
    norm = PurePosixPath(path.replace("\\", "/")).as_posix()
    while norm.startswith("./"):
        norm = norm[2:]
    return norm.lstrip("/")


def _is_test_file(norm_path: str) -> bool:
    p = PurePosixPath(norm_path)
    if p.suffix != ".py":
        return False
    name = p.name
    return name.startswith("test_") or name.endswith("_test.py")


def _module_name_map(files: list[str]) -> dict[str, str]:
    """Map dotted Python module names to canonical POSIX file paths."""
    mapping: dict[str, str] = {}
    for f in sorted(files):
        p = PurePosixPath(f)
        if p.suffix != ".py":
            continue
        if p.name == "__init__.py":
            parts = p.parts[:-1]
            if parts:
                mapping[".".join(parts)] = f
        else:
            parts = (*p.parts[:-1], p.stem)
            mapping[".".join(parts)] = f
    return mapping


def _resolve_module_path(
    importer_path: str,
    level: int,
    module: str | None,
    mod_to_file: dict[str, str],
) -> str | None:
    if level == 0:
        if not module:
            return None
        candidate = module
    else:
        p = PurePosixPath(importer_path)
        pkg_parts = list(p.parts[:-1])
        up = level - 1
        if up > len(pkg_parts):
            return None
        base = pkg_parts[: len(pkg_parts) - up]
        if module:
            candidate = ".".join([*base, *module.split(".")])
        else:
            candidate = ".".join(base)

    # Exact match or nearest parent package.
    if candidate in mod_to_file:
        return mod_to_file[candidate]
    parts = candidate.split(".")
    while len(parts) > 1:
        parts.pop()
        parent = ".".join(parts)
        if parent in mod_to_file:
            return mod_to_file[parent]
    return None


def _ancestor_init_files(file_path: str, mod_to_file: dict[str, str]) -> set[str]:
    """Return all ancestor package __init__.py files executed when importing `file_path`."""
    p = PurePosixPath(file_path)
    parts = p.parts[:-1]
    inits: set[str] = set()
    for depth in range(1, len(parts) + 1):
        pkg_name = ".".join(parts[:depth])
        init_path = mod_to_file.get(pkg_name)
        if init_path and init_path != file_path and PurePosixPath(init_path).name == "__init__.py":
            inits.add(init_path)
    return inits


def _add_dep_with_ancestors(
    deps: set[str],
    file_path: str,
    resolved: str | None,
    mod_to_file: dict[str, str],
) -> None:
    if not resolved:
        return
    if resolved != file_path:
        deps.add(resolved)
    for anc in _ancestor_init_files(resolved, mod_to_file):
        if anc != file_path:
            deps.add(anc)


def _extract_imports(
    source: str,
    file_path: str,
    mod_to_file: dict[str, str],
) -> tuple[set[str], bool]:
    tree = ast.parse(source, filename=file_path)
    deps: set[str] = set()
    dynamic_risk = False
    dynamic_aliases: set[str] = set()

    # Importing any module inside a package also executes its own ancestor __init__.py files.
    deps |= _ancestor_init_files(file_path, mod_to_file)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in _DYNAMIC_MODULES:
                    dynamic_risk = True
                    dynamic_aliases.add(alias.asname or root)
                resolved = _resolve_module_path(file_path, 0, alias.name, mod_to_file)
                _add_dep_with_ancestors(deps, file_path, resolved, mod_to_file)
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.module.split(".")[0] in _DYNAMIC_MODULES:
                dynamic_risk = True
            resolved = _resolve_module_path(file_path, node.level, node.module, mod_to_file)
            _add_dep_with_ancestors(deps, file_path, resolved, mod_to_file)
            # Also handle `from pkg import submod` where pkg/submod.py is a module file.
            for alias in node.names:
                if alias.name == "*":
                    continue
                sub_mod = f"{node.module}.{alias.name}" if node.module else alias.name
                sub_resolved = _resolve_module_path(file_path, node.level, sub_mod, mod_to_file)
                _add_dep_with_ancestors(deps, file_path, sub_resolved, mod_to_file)
        elif isinstance(node, ast.Call) and (
            (isinstance(node.func, ast.Name) and node.func.id in _DYNAMIC_CALL_NAMES)
            or (
                isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id in dynamic_aliases
            )
        ):
            dynamic_risk = True
    return deps, dynamic_risk


def build_dependency_graph(sources: dict[str, str]) -> DependencyGraph:
    """Build forward and reverse AST dependency graph from an in-memory repo."""
    norm_sources = {_normalize_path(k): v for k, v in sources.items()}
    py_files = sorted(f for f in norm_sources if f.endswith(".py"))
    mod_to_file = _module_name_map(py_files)

    forward: dict[str, set[str]] = {f: set() for f in norm_sources}
    reverse: dict[str, set[str]] = {f: set() for f in norm_sources}
    parse_errors: dict[str, str] = {}
    dynamic_risk_files: set[str] = set()

    for f in py_files:
        try:
            deps, is_dynamic = _extract_imports(norm_sources[f], f, mod_to_file)
        except (SyntaxError, ValueError) as exc:
            lineno = getattr(exc, "lineno", None)
            parse_errors[f] = f"{type(exc).__name__}:{lineno}"
            continue
        if is_dynamic:
            dynamic_risk_files.add(f)
        forward[f] = deps
        for target in deps:
            reverse.setdefault(target, set()).add(f)

    # Implicit pytest conftest.py scoping: tests under a conftest directory depend on it.
    conftest_files = [f for f in py_files if PurePosixPath(f).name == "conftest.py"]
    test_files = [f for f in py_files if _is_test_file(f)]
    for cf in conftest_files:
        cf_dir = PurePosixPath(cf).parent
        for tf in test_files:
            tf_parents = PurePosixPath(tf).parents
            if cf_dir == PurePosixPath(".") or cf_dir in tf_parents:
                forward[tf].add(cf)
                reverse.setdefault(cf, set()).add(tf)

    return DependencyGraph(
        files=frozenset(norm_sources),
        test_files=frozenset(test_files),
        forward_deps={k: frozenset(v) for k, v in forward.items()},
        reverse_deps={k: frozenset(v) for k, v in reverse.items()},
        parse_errors=parse_errors,
        dynamic_risk_files=frozenset(dynamic_risk_files),
    )


def resolve_impacted_tests(
    graph: DependencyGraph,
    changed_files: list[str],
    *,
    global_triggers: frozenset[str] = frozenset({"conftest.py", "pyproject.toml", "setup.cfg"}),
) -> dict[str, Any]:
    """Compute exact minimal affected test closure with fail-closed fallback."""
    all_tests = sorted(graph.test_files)
    normalized_changed = sorted({_normalize_path(f) for f in changed_files})
    fallback_reasons: list[str] = []

    # Any parse error in the repo makes static reverse-BFS incomplete -> fail closed.
    if graph.parse_errors:
        for bad_file in sorted(graph.parse_errors):
            fallback_reasons.append(f"PARSE_ERROR:{bad_file}:{graph.parse_errors[bad_file]}")

    for f in normalized_changed:
        base_name = PurePosixPath(f).name
        if base_name in global_triggers:
            fallback_reasons.append(f"GLOBAL_TRIGGER:{f}")
        elif not f.endswith(".py"):
            fallback_reasons.append(f"NON_PYTHON_CHANGE:{f}")
        elif f not in graph.files:
            fallback_reasons.append(f"UNKNOWN_OR_DELETED_FILE:{f}")
        elif f in graph.dynamic_risk_files:
            fallback_reasons.append(f"DYNAMIC_IMPORT_RISK:{f}")

    # Any test (or file transitively imported by a test) using dynamic imports could load
    # any changed Python module without a static AST edge -> fail closed when changes exist.
    if normalized_changed and not fallback_reasons and graph.dynamic_risk_files:
        for dyn_file in sorted(graph.dynamic_risk_files):
            seen_dyn: set[str] = {dyn_file}
            q_dyn: deque[str] = deque([dyn_file])
            reaches_test = dyn_file in graph.test_files
            while q_dyn and not reaches_test:
                cur = q_dyn.popleft()
                for dep in graph.reverse_deps.get(cur, frozenset()):
                    if dep in graph.test_files:
                        reaches_test = True
                        break
                    if dep not in seen_dyn:
                        seen_dyn.add(dep)
                        q_dyn.append(dep)
            if reaches_test:
                fallback_reasons.append(f"TEST_DYNAMIC_IMPORT_RISK:{dyn_file}")

    if fallback_reasons:
        return {
            "affected_tests": all_tests,
            "skipped_tests": [],
            "fail_closed": True,
            "fallback_reasons": fallback_reasons,
            "witness_paths": {},
            "changed_files": normalized_changed,
        }

    # Reverse-dependency BFS tracking shortest witness path from a changed file.
    visited: dict[str, list[str]] = {f: [f] for f in normalized_changed}
    queue: deque[str] = deque(normalized_changed)

    while queue:
        current = queue.popleft()
        if current in graph.dynamic_risk_files:
            fallback_reasons.append(f"TRANSITIVE_DYNAMIC_IMPORT_RISK:{current}")
        for dependent in sorted(graph.reverse_deps.get(current, frozenset())):
            if dependent not in visited:
                visited[dependent] = [*visited[current], dependent]
                queue.append(dependent)

    if fallback_reasons:
        return {
            "affected_tests": all_tests,
            "skipped_tests": [],
            "fail_closed": True,
            "fallback_reasons": sorted(set(fallback_reasons)),
            "witness_paths": {},
            "changed_files": normalized_changed,
        }

    affected = sorted(f for f in visited if f in graph.test_files)
    skipped = sorted(graph.test_files - set(affected))
    witness_paths = {t: visited[t] for t in affected}

    return {
        "affected_tests": affected,
        "skipped_tests": skipped,
        "fail_closed": False,
        "fallback_reasons": [],
        "witness_paths": witness_paths,
        "changed_files": normalized_changed,
    }


def run_demo() -> dict[str, Any]:
    """Run deterministic offline AST impact closure demo."""
    repo = {
        "pkg/__init__.py": "",
        "pkg/math_core.py": "def add(a, b):\n    return a + b\n",
        "pkg/billing.py": "from .math_core import add\n",
        "pkg/ui.py": "def render():\n    return 'ok'\n",
        "pkg/plugin_loader.py": "import importlib\ndef load(n):\n    return importlib.import_module(n)\n",
        "tests/test_billing.py": "from pkg.billing import add\n",
        "tests/test_ui.py": "from pkg.ui import render\n",
        "tests/test_math.py": "import pkg.math_core\n",
    }
    graph = build_dependency_graph(repo)
    minimal = resolve_impacted_tests(graph, ["pkg/math_core.py"])
    fallback_dynamic = resolve_impacted_tests(graph, ["pkg/plugin_loader.py"])
    fallback_config = resolve_impacted_tests(graph, ["pyproject.toml"])
    return {
        "module": MODULE_META["id"],
        "offline": True,
        "mode": "OFFLINE_SYNTHETIC",
        "math_core_change": minimal,
        "dynamic_import_fallback": fallback_dynamic,
        "config_change_fallback": fallback_config,
    }
