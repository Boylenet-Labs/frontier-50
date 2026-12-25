"""F17: Fleet idle-tax & vampire-watt detector with Tesla T4 Always-ON P8 guard.

Pure Python stdlib, offline analysis only. Ranks reversible standby candidates
using strictly provided standby power (zero speculative watt credit when
standby_draw_w is unmeasured) and unconditionally EXCLUDES Tesla T4 VMs under
the Always-ON P8 guard policy (thermal policy assumption: unmanaged T4 P0
states risk thermal excursions up to ~96C).
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

MODULE_META: dict[str, Any] = {
    "id": "f17_idle_vampire_detector",
    "idea_number": 17,
    "name": "Fleet Idle-Tax & Vampire-Watt Detector (T4 P8 Guarded)",
    "category": "energy_economics",
    "summary": (
        "Detects idle vampire watts and ranks reversible standby candidates "
        "with zero speculative credit while unconditionally excluding Tesla T4 "
        "VMs (Always-ON P8 guard — policy assumption: unmanaged P0 risks ~96C)."
    ),
    "status": "VERIFIED",
    "offline": True,
}

_T4_TOKEN_RE = re.compile(
    r"(?<![a-z0-9])(tesla[_\s\-./:]*t4|t4(?:[_\s\-./:]*(?:vm|gpu))?|p8[_\s\-./:]*guard)(?![a-z0-9])",
    re.IGNORECASE,
)

PROTECTED_ROLES: frozenset[str] = frozenset(
    {"router", "firewall", "storage", "quorum", "ups_monitor", "critical", "gateway"}
)


@dataclass(frozen=True)
class FleetNodeSample:
    """Observed utilization and power metrics for one fleet node."""

    node_id: str
    role: str
    avg_power_w: float
    cpu_util_pct: float
    gpu_util_pct: float = 0.0
    active_jobs: int = 0
    hours_observed: float = 24.0
    standby_draw_w: float | None = None
    has_tesla_t4: bool = False
    gpu_model: str | None = None
    tags: tuple[str, ...] = ()

    def validate(self) -> None:
        if not self.node_id:
            raise ValueError("node_id must be non-empty")
        if self.avg_power_w < 0 or not math.isfinite(self.avg_power_w):
            raise ValueError("avg_power_w must be finite and >= 0")
        if not math.isfinite(self.cpu_util_pct) or not (0.0 <= self.cpu_util_pct <= 100.0):
            raise ValueError("cpu_util_pct must be finite and in [0, 100]")
        if not math.isfinite(self.gpu_util_pct) or not (0.0 <= self.gpu_util_pct <= 100.0):
            raise ValueError("gpu_util_pct must be finite and in [0, 100]")
        if self.active_jobs < 0:
            raise ValueError("active_jobs must be >= 0")
        if self.hours_observed <= 0 or not math.isfinite(self.hours_observed):
            raise ValueError("hours_observed must be finite and > 0")
        if self.standby_draw_w is not None and (
            self.standby_draw_w < 0 or not math.isfinite(self.standby_draw_w)
        ):
            raise ValueError("standby_draw_w must be finite and >= 0")


def _is_tesla_t4_guarded(node: FleetNodeSample) -> bool:
    if node.has_tesla_t4:
        return True
    fields = [node.role, node.node_id, node.gpu_model or "", *node.tags]
    return any(_T4_TOKEN_RE.search(field) for field in fields)


def detect_idle_vampires(
    nodes: Sequence[FleetNodeSample],
    *,
    idle_util_threshold_pct: float = 5.0,
    tariff_usd_per_kwh: float = 0.22,
    synthetic: bool = False,
    input_provenance: str | None = None,
) -> dict[str, Any]:
    """Classify nodes into standby candidates, excluded (incl. T4 guard), and active."""
    if not math.isfinite(idle_util_threshold_pct) or not (0.0 <= idle_util_threshold_pct <= 100.0):
        raise ValueError("idle_util_threshold_pct must be finite and in [0, 100]")
    if tariff_usd_per_kwh < 0 or not math.isfinite(tariff_usd_per_kwh):
        raise ValueError("tariff_usd_per_kwh must be finite and >= 0")

    provenance = input_provenance or (
        "synthetic_fixture" if synthetic else "caller_supplied_samples"
    )
    reversible_status = (
        "SIMULATED_REVERSIBLE_STANDBY" if synthetic else "MEASURED_REVERSIBLE_STANDBY"
    )

    seen: set[str] = set()
    standby_candidates: list[dict[str, Any]] = []
    excluded_nodes: list[dict[str, Any]] = []
    active_nodes: list[dict[str, Any]] = []

    reversible_savings_total_w = 0.0
    unmeasured_candidate_count = 0

    for node in nodes:
        node.validate()
        if node.node_id in seen:
            raise ValueError(f"duplicate node_id: {node.node_id}")
        seen.add(node.node_id)

        # Hard Tesla T4 Always-ON P8 guard checked FIRST — never overridable.
        if _is_tesla_t4_guarded(node):
            excluded_nodes.append(
                {
                    "node_id": node.node_id,
                    "role": node.role,
                    "avg_power_w": round(node.avg_power_w, 2),
                    "reason": (
                        "EXCLUDED_TESLA_T4_P8_GUARD: T4 VM must stay Always-ON in "
                        "P8 (policy assumption: unmanaged P0 risks thermal excursions up to ~96C)"
                    ),
                }
            )
            continue

        if node.role.lower() in PROTECTED_ROLES or "always_on" in {
            t.lower() for t in node.tags
        }:
            excluded_nodes.append(
                {
                    "node_id": node.node_id,
                    "role": node.role,
                    "avg_power_w": round(node.avg_power_w, 2),
                    "reason": "EXCLUDED_CRITICAL_INFRASTRUCTURE",
                }
            )
            continue

        is_idle = (
            node.active_jobs == 0
            and node.cpu_util_pct <= idle_util_threshold_pct
            and node.gpu_util_pct <= idle_util_threshold_pct
        )
        if not is_idle:
            active_nodes.append(
                {
                    "node_id": node.node_id,
                    "role": node.role,
                    "avg_power_w": round(node.avg_power_w, 2),
                    "cpu_util_pct": node.cpu_util_pct,
                    "gpu_util_pct": node.gpu_util_pct,
                    "active_jobs": node.active_jobs,
                }
            )
            continue

        observed_wh = node.avg_power_w * node.hours_observed
        if node.standby_draw_w is None:
            unmeasured_candidate_count += 1
            standby_candidates.append(
                {
                    "node_id": node.node_id,
                    "role": node.role,
                    "avg_power_w": round(node.avg_power_w, 2),
                    "standby_draw_w": "UNKNOWN",
                    "observed_idle_wh": round(observed_wh, 2),
                    "estimated_net_savings_w": "UNKNOWN",
                    "annual_kwh_saved_est": "UNKNOWN",
                    "annual_usd_saved_est": "UNKNOWN",
                    "savings_status": "UNMEASURED_STANDBY_NO_CREDIT",
                    "synthetic": synthetic,
                    "input_provenance": provenance,
                }
            )
        else:
            net_savings_w = max(0.0, node.avg_power_w - node.standby_draw_w)
            reversible_savings_total_w += net_savings_w
            annual_kwh = (net_savings_w * 8760.0) / 1000.0
            standby_candidates.append(
                {
                    "node_id": node.node_id,
                    "role": node.role,
                    "avg_power_w": round(node.avg_power_w, 2),
                    "standby_draw_w": round(node.standby_draw_w, 2),
                    "observed_idle_wh": round(observed_wh, 2),
                    "estimated_net_savings_w": round(net_savings_w, 2),
                    "annual_kwh_saved_est": round(annual_kwh, 2),
                    "annual_usd_saved_est": round(annual_kwh * tariff_usd_per_kwh, 2),
                    "savings_status": reversible_status,
                    "synthetic": synthetic,
                    "input_provenance": provenance,
                }
            )

    standby_candidates.sort(
        key=lambda c: (
            0 if isinstance(c["estimated_net_savings_w"], (int, float)) else 1,
            -(c["estimated_net_savings_w"] if isinstance(c["estimated_net_savings_w"], (int, float)) else 0.0),
            -c["avg_power_w"],
            c["node_id"],
        )
    )

    savings_summary_key = (
        "simulated_reversible_savings_w" if synthetic else "measured_reversible_savings_w"
    )
    return {
        "module": MODULE_META["id"],
        "mode": "OFFLINE_SYNTHETIC_DEMO" if synthetic else "OFFLINE_ANALYSIS",
        "offline": True,
        "synthetic": synthetic,
        "input_provenance": provenance,
        "idle_util_threshold_pct": idle_util_threshold_pct,
        "tariff_usd_per_kwh": tariff_usd_per_kwh,
        "standby_candidates": standby_candidates,
        "excluded_nodes": excluded_nodes,
        "active_nodes": active_nodes,
        "fleet_idle_summary": {
            savings_summary_key: round(reversible_savings_total_w, 2),
            "unmeasured_candidate_count": unmeasured_candidate_count,
            "excluded_count": len(excluded_nodes),
            "active_count": len(active_nodes),
            "tesla_t4_guarded_ids": [
                e["node_id"]
                for e in excluded_nodes
                if "EXCLUDED_TESLA_T4_P8_GUARD" in e["reason"]
            ],
        },
    }


def run_demo() -> dict[str, Any]:
    """Deterministic offline synthetic fleet demo enforcing Tesla T4 P8 guard."""
    nodes = [
        FleetNodeSample(
            "worker_spare_01", "batch_worker", avg_power_w=78.0, cpu_util_pct=1.2, standby_draw_w=4.5
        ),
        FleetNodeSample(
            "worker_spare_02", "batch_worker", avg_power_w=64.0, cpu_util_pct=0.8, standby_draw_w=None
        ),
        FleetNodeSample(
            "gpu_vm_inference",
            "gpu_worker",
            avg_power_w=92.0,
            cpu_util_pct=0.5,
            gpu_util_pct=0.0,
            standby_draw_w=5.0,
            has_tesla_t4=True,
            gpu_model="Tesla T4",
        ),
        FleetNodeSample(
            "core_nas_01", "storage", avg_power_w=110.0, cpu_util_pct=2.0, standby_draw_w=12.0
        ),
        FleetNodeSample(
            "ci_runner_01", "ci_worker", avg_power_w=145.0, cpu_util_pct=68.0, active_jobs=2
        ),
    ]
    return detect_idle_vampires(
        nodes,
        idle_util_threshold_pct=5.0,
        tariff_usd_per_kwh=0.22,
        synthetic=True,
        input_provenance="synthetic_fixture",
    )
