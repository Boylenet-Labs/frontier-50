"""Suite registry for Boylenet Frontier Suite 4 (#31-#40)."""

from __future__ import annotations

import importlib
from types import ModuleType
from typing import Any

_MODULE_NAMES: tuple[str, ...] = (
    "f31_multipool_quota_router",
    "f32_context_cliff_forecaster",
    "f33_review_consensus_scorer",
    "f34_variance_aware_lpt_packer",
    "f35_ast_test_impact_graph",
    "f36_flaky_bayesian_classifier",
    "f37_role_claim_model_checker",
    "f38_chaos_fault_grammar",
    "f39_opsec_redaction_fuzzer",
    "f40_release_gate_blast_radius",
)


def _load_module(name: str) -> ModuleType:
    if __package__:
        return importlib.import_module(f"{__package__}.{name}")
    return importlib.import_module(name)


MODULES: tuple[ModuleType, ...] = tuple(_load_module(name) for name in _MODULE_NAMES)


def run_all() -> dict[str, Any]:
    """Execute deterministic offline demos for all 10 Suite 4 modules."""
    results: dict[str, dict[str, Any]] = {}
    metadata: list[dict[str, Any]] = []
    for mod in MODULES:
        meta = dict(mod.MODULE_META)
        metadata.append(meta)
        results[meta["id"]] = mod.run_demo()
    return {
        "suite": "suite_04_fleet_ci",
        "offline": True,
        "mode": "OFFLINE_SYNTHETIC",
        "module_count": len(MODULES),
        "all_verified": all(m["status"] == "VERIFIED" for m in metadata),
        "metadata": metadata,
        "results": results,
    }


__all__ = ["MODULES", "run_all"]
