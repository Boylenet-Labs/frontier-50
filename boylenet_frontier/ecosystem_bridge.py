"""Optional Boylenet Ecosystem integration bridge (pure stdlib, zero required peers).

Emits strictly schema-conformant `boylenet.ecosystem.capability.v1` and
`boylenet.ecosystem.receipt.v1` documents and discovers optional ecosystem peers.
Operates identically whether `boylenet-ecosystem` is installed or absent (even
when blocked via `sys.meta_path`), always resolving missing peers honestly to
`COULD_NOT_LOOK` without fabricating peer data or triggering live mutations.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import math
from collections.abc import Iterable, Mapping
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any, Final

from boylenet_frontier import f50_frontier_catalog as catalog

CAPABILITY_SCHEMA_VERSION: Final[str] = "boylenet.ecosystem.capability.v1"
RECEIPT_SCHEMA_VERSION: Final[str] = "boylenet.ecosystem.receipt.v1"
ENTRY_POINT_GROUP: Final[str] = "boylenet.ecosystem.v1"
PROJECT_ID: Final[str] = "boylenet-frontier"
PACKAGE_VERSION: Final[str] = "0.1.0"
PEER_STATUS_DISCOVERED: Final[str] = "DISCOVERED"
PEER_STATUS_COULD_NOT_LOOK: Final[str] = "COULD_NOT_LOOK"
PEER_STATUS_REJECTED: Final[str] = "REJECTED"

_JCS_INT_FLOAT_LIMIT: Final[float] = 1e21

DEFAULT_ECOSYSTEM_PEERS: Final[tuple[str, ...]] = (
    "boylenet-atlas",
    "boylenet-grid",
    "boylenet-bench",
    "boylenet-observatory-pub",
    "fabric",
    "triad",
    "boylenet-multipath",
    "boylenet-turing",
    "bulk-downloader",
)


def _jcs_normalize(value: Any) -> Any:
    """RFC 8785-compatible float normalization matching boylenet-ecosystem strict_json."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite float rejected: {value!r}")
        if value == 0.0:
            return 0
        if value.is_integer() and abs(value) < _JCS_INT_FLOAT_LIMIT:
            return int(value)
        return value
    if isinstance(value, (list, tuple)):
        return [_jcs_normalize(item) for item in value]
    if isinstance(value, Mapping):
        return {str(k): _jcs_normalize(v) for k, v in value.items()}
    raise TypeError(f"Unsupported value for canonical JSON: {type(value).__name__}")


def canonical_ecosystem_sha256(obj: Mapping[str, Any]) -> str:
    """Compute canonical RFC 8785-normalized SHA-256 hex digest matching boylenet-ecosystem."""
    normalized = _jcs_normalize(obj)
    encoded = json.dumps(
        normalized,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def probe_ecosystem_runtime() -> dict[str, Any]:
    """Check whether optional `boylenet_ecosystem` package is importable without requiring it."""
    try:
        eco_mod = importlib.import_module("boylenet_ecosystem")
    except (ImportError, ModuleNotFoundError):
        return {
            "package": "boylenet_ecosystem",
            "installed": False,
            "status": PEER_STATUS_COULD_NOT_LOOK,
            "version": None,
            "reason": "optional_package_not_installed",
        }
    return {
        "package": "boylenet_ecosystem",
        "installed": True,
        "status": "AVAILABLE",
        "version": str(getattr(eco_mod, "__version__", "unknown")),
        "reason": "ok",
    }


def get_capability_manifest() -> dict[str, Any]:
    """Build a strict `boylenet.ecosystem.capability.v1` manifest for `boylenet-frontier`."""
    capability: dict[str, Any] = {
        "schema_version": CAPABILITY_SCHEMA_VERSION,
        "project_id": PROJECT_ID,
        "version": PACKAGE_VERSION,
        "role": "benchmark_verifier",
        "execution_mode": "simulation_only",
        "side_effects": {
            "network_egress": False,
            "live_hardware_mutation": False,
            "subprocess_execution": False,
        },
        "consumes_schemas": [CAPABILITY_SCHEMA_VERSION],
        "produces_schemas": [
            catalog.MANIFEST_SCHEMA_VERSION,
            RECEIPT_SCHEMA_VERSION,
        ],
        "power_meter_sources": [],
        "legacy_adapted": False,
        "source_schema": catalog.MANIFEST_SCHEMA_VERSION,
        "notes": (
            "Offline analytical and simulation-only catalog of 50 pure-stdlib Boylenet "
            "Frontier modules (f01-f50) sealed with RFC 6962 SHA-256 Merkle provenance."
        ),
    }
    _cross_validate_with_optional_ecosystem("validate_capability", capability)
    return capability


def build_ecosystem_receipt(
    manifest: Mapping[str, Any] | None = None,
    *,
    timestamp_utc: str | None = None,
) -> dict[str, Any]:
    """Build a canonical `boylenet.ecosystem.receipt.v1` document from a Frontier manifest."""
    data = catalog.run_all_50(include_outputs=False) if manifest is None else manifest
    merkle_root = str(data["merkle_root"])
    raw_modules = data.get("modules", [])
    modules_seq = raw_modules if isinstance(raw_modules, (list, tuple)) else []
    executed_ids = [
        str(m.get("short_id") or m.get("module_id"))
        for m in modules_seq
        if isinstance(m, Mapping) and (m.get("short_id") or m.get("module_id"))
    ]
    total_modules = int(
        data.get("total_modules", data.get("selected_count", len(modules_seq)))
    )
    succeeded_count = int(data.get("succeeded_count", total_modules))
    proofs_verified = int(data.get("inclusion_proofs_verified", 0))
    if "suite_summary" in data and isinstance(data["suite_summary"], (list, tuple)):
        suite_count = len(data["suite_summary"])
    elif modules_seq:
        suite_ids = {
            str(m["suite_id"])
            for m in modules_seq
            if isinstance(m, Mapping) and m.get("suite_id")
        }
        suite_count = len(suite_ids) if suite_ids else 1
    else:
        suite_count = 0

    is_full_all_50 = (
        total_modules == catalog.EXPECTED_MODULE_COUNT
        and (not executed_ids or len(executed_ids) == catalog.EXPECTED_MODULE_COUNT)
        and str(data.get("target", "all")).strip().lower() == "all"
    )
    if is_full_all_50:
        workload_id = "frontier:all-50:offline-catalog"
        executed_label = "f01..f50"
        notes = (
            "Deterministic OFFLINE_ANALYTICAL / SIMULATION_ONLY receipt sealing all 50 "
            "Boylenet Frontier modules (f01-f50) with zero live host or hardware mutations."
        )
    else:
        raw_target = str(data.get("target", "")).strip().lower()
        if raw_target:
            target_slug = raw_target
        elif len(executed_ids) == 1:
            target_slug = executed_ids[0]
        else:
            target_slug = f"subset-{total_modules}"
        unit = "module" if total_modules == 1 else "modules"
        workload_id = f"frontier:selected:{target_slug}:{total_modules}-{unit}"
        if len(executed_ids) <= 10:
            executed_label = ",".join(executed_ids) if executed_ids else target_slug
        else:
            executed_label = f"{executed_ids[0]}..{executed_ids[-1]}"
        notes = (
            f"Deterministic OFFLINE_ANALYTICAL / SIMULATION_ONLY receipt sealing {total_modules} "
            f"selected Boylenet Frontier module(s) ({executed_label}) with zero live host or "
            "hardware mutations."
        )

    body: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "receipt_id": f"frontier-manifest-{merkle_root[:16]}",
        "producer": PROJECT_ID,
        "workload_id": workload_id,
        "source_schema": str(data.get("schema_version", catalog.MANIFEST_SCHEMA_VERSION)),
        "schema_generation": "current_v1",
        "legacy_adapted": False,
        "status": "simulated",
        "synthetic": True,
        "execution_mode": "simulation_only",
        "timestamp_utc": timestamp_utc,
        "metrics": {
            "executed_module_count": len(executed_ids) if executed_ids else total_modules,
            "executed_modules": executed_label,
            "inclusion_proofs_verified": proofs_verified,
            "merkle_engine": str(data.get("merkle_engine", "f44_wacz_merkle_verifier")),
            "merkle_root": merkle_root,
            "offline_only": True,
            "pure_stdlib_modules": total_modules,
            "selection_scope": "all_50" if is_full_all_50 else "subset",
            "succeeded_modules": succeeded_count,
            "suite_count": suite_count,
            "total_modules": total_modules,
        },
        "power_provenance": [],
        "notes": notes,
    }
    payload_sha256 = canonical_ecosystem_sha256(body)
    receipt = {**body, "payload_sha256": payload_sha256}
    _cross_validate_with_optional_ecosystem("validate_receipt", receipt)
    return receipt


def _cross_validate_with_optional_ecosystem(fn_name: str, payload: Mapping[str, Any]) -> bool:
    """Validate against `boylenet_ecosystem.contracts` when installed; no-op when absent."""
    try:
        contracts_mod = importlib.import_module("boylenet_ecosystem.contracts")
    except (ImportError, ModuleNotFoundError):
        return False
    validator = getattr(contracts_mod, fn_name, None)
    if callable(validator):
        validator(payload)
        return True
    return False


def _validate_peer_capability_minimal(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, Mapping):
        return None
    if raw.get("schema_version") != CAPABILITY_SCHEMA_VERSION:
        return None
    project_id = raw.get("project_id")
    if not isinstance(project_id, str) or not project_id.strip():
        return None
    blob = json.dumps(dict(raw), sort_keys=True, ensure_ascii=True, allow_nan=False)
    if catalog.scan_opsec_text(blob):
        return None
    return dict(raw)


def discover_optional_peers(
    *,
    expected_peers: Iterable[str] = DEFAULT_ECOSYSTEM_PEERS,
    manifest_dir: str | Path | None = None,
    entry_point_group: str = ENTRY_POINT_GROUP,
) -> list[dict[str, Any]]:
    """Discover optional Boylenet ecosystem peers; missing peers resolve to COULD_NOT_LOOK."""
    try:
        disc_mod = importlib.import_module("boylenet_ecosystem.discovery")
    except (ImportError, ModuleNotFoundError):
        disc_mod = None

    if disc_mod is not None and callable(getattr(disc_mod, "discover_capabilities", None)):
        raw_records = disc_mod.discover_capabilities(
            expected_peers=tuple(expected_peers),
            manifest_dir=manifest_dir,
            entry_point_group=entry_point_group,
        )
        return [rec.to_dict() for rec in raw_records]

    records: dict[str, dict[str, Any]] = {}
    ep_error = ""
    try:
        entries = list(importlib_metadata.entry_points(group=entry_point_group))
    except Exception as exc:
        entries = []
        ep_error = f"entry_point_enumeration_failed:{type(exc).__name__}"

    for ep in entries:
        ep_name = str(getattr(ep, "name", "unknown"))
        if ep_name == PROJECT_ID:
            continue
        try:
            loaded = ep.load()
            raw = loaded() if callable(loaded) else loaded
            valid_cap = _validate_peer_capability_minimal(raw)
        except (ImportError, ModuleNotFoundError) as exc:
            records[ep_name] = {
                "project_id": ep_name,
                "status": PEER_STATUS_COULD_NOT_LOOK,
                "source": "entry_point",
                "capability": None,
                "reason": f"optional_import_unavailable:{type(exc).__name__}",
            }
            continue
        except Exception as exc:
            records[ep_name] = {
                "project_id": ep_name,
                "status": PEER_STATUS_REJECTED,
                "source": "entry_point",
                "capability": None,
                "reason": f"entry_point_load_failed:{type(exc).__name__}",
            }
            continue

        if valid_cap is None:
            records[ep_name] = {
                "project_id": ep_name,
                "status": PEER_STATUS_REJECTED,
                "source": "entry_point",
                "capability": None,
                "reason": "capability_schema_or_opsec_rejected",
            }
        else:
            pid = str(valid_cap["project_id"])
            records[pid] = {
                "project_id": pid,
                "status": PEER_STATUS_DISCOVERED,
                "source": "entry_point",
                "capability": valid_cap,
                "reason": "ok",
            }

    if manifest_dir is not None:
        mpath = Path(manifest_dir)
        if mpath.is_dir():
            for json_file in sorted(mpath.glob("*.json")):
                stem = json_file.stem
                try:
                    raw = json.loads(json_file.read_text(encoding="utf-8"))
                    valid_cap = _validate_peer_capability_minimal(raw)
                except (OSError, ValueError, TypeError) as exc:
                    if stem not in records:
                        records[stem] = {
                            "project_id": stem,
                            "status": PEER_STATUS_REJECTED,
                            "source": "manifest_dir",
                            "capability": None,
                            "reason": f"manifest_read_failed:{type(exc).__name__}",
                        }
                    continue
                if valid_cap is None:
                    if stem not in records:
                        records[stem] = {
                            "project_id": stem,
                            "status": PEER_STATUS_REJECTED,
                            "source": "manifest_dir",
                            "capability": None,
                            "reason": "manifest_validation_failed",
                        }
                else:
                    pid = str(valid_cap["project_id"])
                    if pid not in records:
                        records[pid] = {
                            "project_id": pid,
                            "status": PEER_STATUS_DISCOVERED,
                            "source": "manifest_dir",
                            "capability": valid_cap,
                            "reason": "ok",
                        }

    for peer in expected_peers:
        if peer not in records:
            records[peer] = {
                "project_id": peer,
                "status": PEER_STATUS_COULD_NOT_LOOK,
                "source": "absent",
                "capability": None,
                "reason": ep_error or "peer_not_installed_or_manifest_absent",
            }

    return [records[key] for key in sorted(records)]


def emit_ecosystem_bundle(
    manifest: Mapping[str, Any] | None = None,
    *,
    expected_peers: Iterable[str] = DEFAULT_ECOSYSTEM_PEERS,
    manifest_dir: str | Path | None = None,
    timestamp_utc: str | None = None,
) -> dict[str, Any]:
    """Emit unified capability.v1 + receipt.v1 + honest optional peer discovery report."""
    capability = get_capability_manifest()
    receipt = build_ecosystem_receipt(manifest, timestamp_utc=timestamp_utc)
    runtime = probe_ecosystem_runtime()
    peers = discover_optional_peers(
        expected_peers=expected_peers,
        manifest_dir=manifest_dir,
    )
    return {
        "schema_version": "boylenet.frontier.ecosystem_bundle.v1",
        "mode": "OFFLINE_ANALYTICAL",
        "execution_mode": "simulation_only",
        "offline": True,
        "ecosystem_runtime": runtime,
        "capability": capability,
        "receipt": receipt,
        "peer_discovery": peers,
        "peer_summary": {
            "total": len(peers),
            "discovered": sum(1 for p in peers if p["status"] == PEER_STATUS_DISCOVERED),
            "could_not_look": sum(1 for p in peers if p["status"] == PEER_STATUS_COULD_NOT_LOOK),
            "rejected": sum(1 for p in peers if p["status"] == PEER_STATUS_REJECTED),
        },
    }
