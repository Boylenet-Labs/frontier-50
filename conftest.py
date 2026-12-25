"""Root pytest hooks isolating bare suite_registry imports across all 5 suites."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

_ROOT = Path(__file__).resolve().parent
_SUITE_DIRS = frozenset(
    {
        "suite_01_silicon",
        "suite_02_power",
        "suite_03_net_storage",
        "suite_04_fleet_ci",
        "suite_05_bd_obs",
    }
)


class _SuiteIsolatedModule(pytest.Module):
    """Isolate top-level `suite_registry` and sibling imports per suite test file."""

    def _getobj(self) -> Any:
        suite_dir = str(self.path.parent.parent)
        orig_path = list(sys.path)
        sys.modules.pop("suite_registry", None)
        cleaned = [p for p in sys.path if p != suite_dir]
        sys.path[:] = [suite_dir, *cleaned]
        try:
            return super()._getobj()
        finally:
            sys.path[:] = orig_path
            sys.modules.pop("suite_registry", None)


def pytest_pycollect_makemodule(module_path: Path, parent: pytest.Collector) -> pytest.Module | None:
    """Use suite-scoped import isolation when collecting tests inside `suite_0X_*/tests`."""
    try:
        rel = module_path.resolve().relative_to(_ROOT)
    except ValueError:
        return None
    if len(rel.parts) >= 3 and rel.parts[0] in _SUITE_DIRS and rel.parts[1] == "tests":
        return _SuiteIsolatedModule.from_parent(parent, path=module_path)
    return None
