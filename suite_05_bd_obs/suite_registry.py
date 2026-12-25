"""Unified registry for Boylenet Frontier Suite 5: BulkDownloader, Observatory, Verification & DX."""

from __future__ import annotations

import importlib
import json
from types import ModuleType
from typing import Any

_MODULE_NAMES: tuple[str, ...] = (
    "f41_sqlite_wal_fts5_forensics",
    "f42_adaptive_domain_rate_limiter",
    "f43_url_dedup_bloom_simhash",
    "f44_wacz_merkle_verifier",
    "f45_lttb_spike_downsampler",
    "f46_evidence_receipt_chain",
    "f47_schema_evolution_matrix",
    "f48_svg_telemetry_chart_engine",
    "f49_runbook_drift_analyzer",
)


def _load_module(name: str) -> ModuleType:
    if __package__:
        return importlib.import_module(f"{__package__}.{name}")
    return importlib.import_module(name)


MODULES: tuple[ModuleType, ...] = tuple(_load_module(name) for name in _MODULE_NAMES)

SUITE_META: dict[str, Any] = {
    "suite_id": "suite_05_bd_obs",
    "suite_name": "Boylenet Frontier Suite 5: BulkDownloader, Observatory, Verification & DX",
    "idea_range": "41-49",
    "module_count": len(MODULES),
    "mode": "OFFLINE_SIMULATION",
    "offline": True,
    "status": "VERIFIED",
}


def get_module(module_id: str) -> ModuleType:
    """Look up a registered module by its `MODULE_META['id']`."""
    for mod in MODULES:
        if mod.MODULE_META["id"] == module_id:
            return mod
    raise KeyError(f"Unknown module_id in suite_05_bd_obs: {module_id!r}")


def run_all() -> dict[str, Any]:
    """Execute `run_demo()` across all 9 suite modules and verify strict JSON serializability."""
    results: dict[str, dict[str, Any]] = {}
    catalog: list[dict[str, str]] = []
    for mod in MODULES:
        meta = dict(mod.MODULE_META)
        output = mod.run_demo()
        # Verify strict deterministic JSON serializability (rejects NaN/Inf).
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
