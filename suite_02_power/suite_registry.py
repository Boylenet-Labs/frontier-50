"""Registry for Boylenet Frontier Suite 2: Electrical, Power & Energy Economics."""

from __future__ import annotations

import importlib
from types import ModuleType
from typing import Any

_MODULE_NAMES: tuple[str, ...] = (
    "f11_breaker_trip_montecarlo",
    "f12_peukert_ups_soh",
    "f13_ups_lag_correlator",
    "f14_psu_efficiency_balancer",
    "f15_thermal_load_shedder",
    "f16_tou_carbon_shifter",
    "f17_idle_vampire_detector",
    "f18_cold_boot_stagger_planner",
    "f19_sensor_fault_cusum",
    "f20_energy_per_pr_accountant",
)


def _load_module(name: str) -> ModuleType:
    if __package__:
        return importlib.import_module(f"{__package__}.{name}")
    return importlib.import_module(name)


MODULES: tuple[ModuleType, ...] = tuple(_load_module(name) for name in _MODULE_NAMES)


def run_all() -> dict[str, Any]:
    """Execute deterministic offline demos for all 10 suite modules."""
    results: dict[str, Any] = {}
    meta_list: list[dict[str, Any]] = []
    for mod in MODULES:
        meta = dict(mod.MODULE_META)
        meta_list.append(meta)
        results[meta["id"]] = mod.run_demo()
    return {
        "suite": "suite_02_power",
        "idea_range": [11, 20],
        "offline": True,
        "module_count": len(MODULES),
        "modules": meta_list,
        "results": results,
    }


__all__ = ["MODULES", "run_all"]
