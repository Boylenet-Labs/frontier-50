"""Registry for Boylenet Frontier Suite 3: Networking, USB-C Ring & Storage (#21-#30)."""

from __future__ import annotations

import importlib
from types import ModuleType
from typing import Any

_MODULE_NAMES: tuple[str, ...] = (
    "f21_usbc_ring_resilience",
    "f22_ring_safe_reboot_planner",
    "f23_mptcp_hol_simulator",
    "f24_ospf_bfd_jitter_margin",
    "f25_p2p_mtu_matrix_validator",
    "f26_nfs_boot_dag_verifier",
    "f27_garage_quorum_availability",
    "f28_vsan_spindle_qd_pacer",
    "f29_cache_eviction_simulator",
    "f30_split_brain_fencing_prover",
)


def _load_module(name: str) -> ModuleType:
    if __package__:
        return importlib.import_module(f"{__package__}.{name}")
    return importlib.import_module(name)


MODULES: list[ModuleType] = [_load_module(name) for name in _MODULE_NAMES]


def run_all() -> dict[str, Any]:
    """Run deterministic offline demos for all 10 modules in Suite 3."""
    results: dict[str, dict[str, Any]] = {}
    metadata: list[dict[str, Any]] = []
    for mod in MODULES:
        meta = dict(mod.MODULE_META)
        metadata.append(meta)
        results[meta["id"]] = mod.run_demo()
    return {
        "suite": "suite_03_net_storage",
        "mode": "offline_simulation",
        "offline": True,
        "module_count": len(MODULES),
        "all_verified": all(m.get("status") == "VERIFIED" for m in metadata),
        "metadata": metadata,
        "results": results,
    }
