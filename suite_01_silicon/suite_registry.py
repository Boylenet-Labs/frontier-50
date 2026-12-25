"""Unified registry for Boylenet Frontier Suite 1: Silicon, Thermal & Microarchitecture."""

from __future__ import annotations

import importlib
import json
from types import ModuleType
from typing import Any

_MODULE_NAMES: tuple[str, ...] = (
    "f01_arrowlake_topology",
    "f02_llc_thrash_predictor",
    "f03_sm75_roofline",
    "f04_kv_cache_paged_sim",
    "f05_speculative_gamma_solver",
    "f06_heterogeneous_dag_partitioner",
    "f07_rapl_edp_pareto",
    "f08_prochot_derivative_filter",
    "f09_numa_pcie_affinity",
    "f10_silicon_wall_attribution",
)


def _load_module(name: str) -> ModuleType:
    if __package__:
        return importlib.import_module(f"{__package__}.{name}")
    return importlib.import_module(name)


MODULES: tuple[ModuleType, ...] = tuple(_load_module(name) for name in _MODULE_NAMES)

SUITE_META: dict[str, Any] = {
    "suite_id": "suite_01_silicon",
    "suite_name": "Boylenet Frontier Suite 1: Silicon, Thermal & Microarchitecture",
    "idea_range": "1-10",
    "module_count": len(MODULES),
    "mode": "OFFLINE_ANALYTICAL",
    "status": "VERIFIED",
}


def run_all() -> dict[str, Any]:
    """Execute run_demo() across all 10 suite modules and verify JSON-serializability."""
    results: dict[str, dict[str, Any]] = {}
    catalog: list[dict[str, str]] = []
    for mod in MODULES:
        meta = dict(mod.MODULE_META)
        output = mod.run_demo()
        # Confirm pure JSON-serializability with strict deterministic representation.
        json.dumps(output, allow_nan=False, sort_keys=True)
        catalog.append(meta)
        results[meta["id"]] = {
            "meta": meta,
            "output": output,
        }
    return {
        "suite": dict(SUITE_META),
        "modules": catalog,
        "results": results,
    }
