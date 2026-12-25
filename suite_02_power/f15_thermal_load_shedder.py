"""F15: Knapsack & priority-auction thermal/electrical load-shedder.

Pure Python stdlib, offline optimization only. Maximizes useful jobs/value per
watt while strictly protecting critical services and NEVER weakening hard
electrical or thermal caps.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

MODULE_META: dict[str, Any] = {
    "id": "f15_thermal_load_shedder",
    "idea_number": 15,
    "name": "Knapsack & Priority-Auction Thermal Load-Shedder",
    "category": "load_shedding",
    "summary": (
        "Exact 0/1 knapsack and priority-auction load-shedder maximizing "
        "useful jobs/W while protecting critical services and strictly "
        "enforcing hard electrical and thermal caps."
    ),
    "status": "VERIFIED",
    "offline": True,
}

TIER_MULTIPLIERS: dict[str, float] = {
    "CRITICAL": 100.0,
    "HIGH": 4.0,
    "NORMAL": 1.5,
    "DEFERRABLE": 1.0,
}


@dataclass(frozen=True)
class Workload:
    """Candidate workload for electrical/thermal load shedding."""

    id: str
    watts: float
    utility: float
    priority_tier: str = "NORMAL"
    sheddable: bool = True

    def validate(self) -> None:
        if not self.id:
            raise ValueError("workload id must be non-empty")
        if self.watts <= 0 or not math.isfinite(self.watts):
            raise ValueError("workload watts must be finite and > 0")
        if self.utility < 0 or not math.isfinite(self.utility):
            raise ValueError("workload utility must be finite and >= 0")
        if self.priority_tier not in TIER_MULTIPLIERS:
            raise ValueError(f"unknown priority_tier: {self.priority_tier}")

    @property
    def is_protected(self) -> bool:
        return (self.priority_tier == "CRITICAL") or (not self.sheddable)


def _effective_caps(
    requested_budget_w: float,
    hard_power_cap_w: float,
    ambient_c: float | None,
    max_temp_c: float | None,
    thermal_resistance_c_per_w: float | None,
) -> tuple[float, float | None, bool]:
    if requested_budget_w < 0 or not math.isfinite(requested_budget_w):
        raise ValueError("requested_budget_w must be finite and >= 0")
    if hard_power_cap_w <= 0 or not math.isfinite(hard_power_cap_w):
        raise ValueError("hard_power_cap_w must be finite and > 0")

    thermal_cap_w: float | None = None
    if (
        ambient_c is not None
        or max_temp_c is not None
        or thermal_resistance_c_per_w is not None
    ):
        if ambient_c is None or max_temp_c is None or thermal_resistance_c_per_w is None:
            raise ValueError(
                "ambient_c, max_temp_c, and thermal_resistance_c_per_w must all be provided together"
            )
        if (
            not math.isfinite(ambient_c)
            or not math.isfinite(max_temp_c)
            or not math.isfinite(thermal_resistance_c_per_w)
        ):
            raise ValueError("ambient_c, max_temp_c, and thermal_resistance_c_per_w must be finite")
        if thermal_resistance_c_per_w <= 0:
            raise ValueError("thermal_resistance_c_per_w must be > 0")
        thermal_cap_w = max(0.0, (max_temp_c - ambient_c) / thermal_resistance_c_per_w)

    cap_clamped = requested_budget_w > hard_power_cap_w + 1e-9
    effective = min(requested_budget_w, hard_power_cap_w)
    if thermal_cap_w is not None:
        effective = min(effective, thermal_cap_w)
    return effective, thermal_cap_w, cap_clamped


def _solve_knapsack_exact(
    items: Sequence[Workload], budget_w: float, quantum_w: float = 1.0
) -> list[Workload]:
    if not items or budget_w <= 0.0:
        return []
    if not math.isfinite(quantum_w) or quantum_w <= 0:
        raise ValueError("quantum_w must be finite and > 0")

    cap = math.floor(budget_w / quantum_w + 1e-12)
    weights = [math.ceil(w.watts / quantum_w - 1e-12) for w in items]

    # Classic 0/1 knapsack DP with exact floating-point weight guard preventing cap overshoot.
    dp = [-1.0] * (cap + 1)
    exact_w = [math.inf] * (cap + 1)
    dp[0] = 0.0
    exact_w[0] = 0.0
    choice: list[list[bool]] = [[False] * (cap + 1) for _ in items]

    for i, (item, wt) in enumerate(zip(items, weights)):
        if wt > cap or item.watts > budget_w + 1e-12:
            continue
        for c in range(cap, wt - 1, -1):
            if dp[c - wt] < 0.0:
                continue
            cand_w = exact_w[c - wt] + item.watts
            if cand_w > budget_w + 1e-12:
                continue
            cand = dp[c - wt] + item.utility
            if cand > dp[c] + 1e-12 or (abs(cand - dp[c]) <= 1e-12 and cand_w < exact_w[c]):
                dp[c] = cand
                exact_w[c] = cand_w
                choice[i][c] = True

    best_c = max(range(cap + 1), key=lambda c: dp[c])
    selected: list[Workload] = []
    c = best_c
    for i in range(len(items) - 1, -1, -1):
        if choice[i][c]:
            selected.append(items[i])
            c -= weights[i]
    selected.reverse()
    return selected


def _solve_priority_auction(
    items: Sequence[Workload], budget_w: float
) -> tuple[list[Workload], float]:
    remaining = budget_w
    ranked = sorted(
        items,
        key=lambda w: (
            (w.utility * TIER_MULTIPLIERS[w.priority_tier]) / w.watts,
            w.utility / w.watts,
            w.id,
        ),
        reverse=True,
    )
    selected: list[Workload] = []
    clearing_bid = 0.0
    for item in ranked:
        bid = (item.utility * TIER_MULTIPLIERS[item.priority_tier]) / item.watts
        if item.watts <= remaining + 1e-9:
            selected.append(item)
            remaining -= item.watts
            clearing_bid = bid
    return selected, clearing_bid


def plan_load_shed(
    workloads: Sequence[Workload],
    *,
    requested_budget_w: float,
    hard_power_cap_w: float,
    method: str = "knapsack",
    quantum_w: float = 1.0,
    ambient_c: float | None = None,
    max_temp_c: float | None = None,
    thermal_resistance_c_per_w: float | None = None,
) -> dict[str, Any]:
    """Select workloads maximizing useful jobs/W under unbreakable hard caps."""
    if method not in ("knapsack", "priority_auction"):
        raise ValueError("method must be 'knapsack' or 'priority_auction'")
    seen_ids: set[str] = set()
    for w in workloads:
        w.validate()
        if w.id in seen_ids:
            raise ValueError(f"duplicate workload id: {w.id}")
        seen_ids.add(w.id)

    effective_cap_w, thermal_cap_w, cap_clamped = _effective_caps(
        requested_budget_w,
        hard_power_cap_w,
        ambient_c,
        max_temp_c,
        thermal_resistance_c_per_w,
    )

    protected = [w for w in workloads if w.is_protected]
    optional = [w for w in workloads if not w.is_protected]
    protected_w = sum(w.watts for w in protected)

    if protected_w > effective_cap_w + 1e-9:
        pred_temp = (
            ambient_c + protected_w * thermal_resistance_c_per_w
            if ambient_c is not None and thermal_resistance_c_per_w is not None
            else None
        )
        return {
            "module": MODULE_META["id"],
            "mode": "OFFLINE_OPTIMIZATION",
            "offline": True,
            "method": method,
            "status": "CRITICAL_OVERBUDGET",
            "cap_enforced": False,
            "requested_budget_w": round(requested_budget_w, 2),
            "hard_power_cap_w": round(hard_power_cap_w, 2),
            "thermal_cap_w": round(thermal_cap_w, 2) if thermal_cap_w is not None else None,
            "effective_cap_w": round(effective_cap_w, 2),
            "requested_cap_clamped": cap_clamped,
            "protected_watts": round(protected_w, 2),
            "deficit_w": round(protected_w - effective_cap_w, 2),
            "predicted_temp_c": round(pred_temp, 2) if pred_temp is not None else None,
            "kept_ids": [w.id for w in protected],
            "shed_ids": [w.id for w in optional],
            "action": "OPERATOR_ESCALATION_REQUIRED_DO_NOT_WEAKEN_HARD_CAP",
        }

    remaining_w = effective_cap_w - protected_w
    clearing_bid: float | None = None
    if method == "knapsack":
        chosen_optional = _solve_knapsack_exact(optional, remaining_w, quantum_w=quantum_w)
    else:
        chosen_optional, clearing_bid = _solve_priority_auction(optional, remaining_w)

    kept = protected + chosen_optional
    kept_ids = {w.id for w in kept}
    shed = [w for w in workloads if w.id not in kept_ids]

    total_w = sum(w.watts for w in kept)
    total_utility = sum(w.utility for w in kept)
    pred_temp = (
        ambient_c + total_w * thermal_resistance_c_per_w
        if ambient_c is not None and thermal_resistance_c_per_w is not None
        else None
    )

    return {
        "module": MODULE_META["id"],
        "mode": "OFFLINE_OPTIMIZATION",
        "offline": True,
        "method": method,
        "status": "OK",
        "cap_enforced": total_w <= effective_cap_w + 1e-9,
        "requested_budget_w": round(requested_budget_w, 2),
        "hard_power_cap_w": round(hard_power_cap_w, 2),
        "thermal_cap_w": round(thermal_cap_w, 2) if thermal_cap_w is not None else None,
        "effective_cap_w": round(effective_cap_w, 2),
        "requested_cap_clamped": cap_clamped,
        "total_kept_watts": round(total_w, 2),
        "headroom_w": round(max(0.0, effective_cap_w - total_w), 2),
        "total_shed_watts": round(sum(w.watts for w in shed), 2),
        "total_utility": round(total_utility, 3),
        "jobs_per_watt": round(total_utility / total_w, 5) if total_w > 0 else 0.0,
        "clearing_bid_per_watt": (
            round(clearing_bid, 5) if clearing_bid is not None else None
        ),
        "predicted_temp_c": round(pred_temp, 2) if pred_temp is not None else None,
        "kept_ids": [w.id for w in kept],
        "shed_ids": [w.id for w in shed],
    }


def run_demo() -> dict[str, Any]:
    """Deterministic offline demo comparing exact knapsack vs priority auction."""
    workloads = [
        Workload("core_storage", 180.0, 50.0, priority_tier="CRITICAL", sheddable=False),
        Workload("ci_fast_lane", 120.0, 48.0, priority_tier="HIGH"),
        Workload("eval_batch_a", 150.0, 45.0, priority_tier="NORMAL"),
        Workload("eval_batch_b", 150.0, 45.0, priority_tier="NORMAL"),
        Workload("speculative_sweep", 200.0, 52.0, priority_tier="DEFERRABLE"),
        Workload("night_reindex", 90.0, 26.0, priority_tier="DEFERRABLE"),
    ]
    knap = plan_load_shed(
        workloads,
        requested_budget_w=700.0,
        hard_power_cap_w=520.0,
        method="knapsack",
        ambient_c=23.0,
        max_temp_c=40.0,
        thermal_resistance_c_per_w=0.033,
    )
    auction = plan_load_shed(
        workloads,
        requested_budget_w=700.0,
        hard_power_cap_w=520.0,
        method="priority_auction",
        ambient_c=23.0,
        max_temp_c=40.0,
        thermal_resistance_c_per_w=0.033,
    )
    return {
        "module": MODULE_META["id"],
        "mode": "OFFLINE_OPTIMIZATION",
        "offline": True,
        "knapsack": knap,
        "priority_auction": auction,
    }
