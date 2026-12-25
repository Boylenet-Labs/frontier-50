"""Idea #31: Multi-pool quota & pacing frontier router.

Enforces hard-stop quota policies offline:
- Weekly utilization >= 99.5% -> CLOSED (hard stop).
- Short-window (5-hour) capped pool utilization >= 90.0% -> CLOSED (hard stop).
- status == "UNKNOWN" or unrecognized or missing/non-finite telemetry -> CLOSED.
- status == "LIMITED" -> allowed only for models listed in allowed_models.
- operator_hold == True -> CLOSED.

Solves exact minimum-cost task-to-pool-slot matching via the Kuhn-Munkres
(Hungarian) algorithm so batches stay globally optimal without violating any
hard stop.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

MODULE_META: dict[str, Any] = {
    "id": "f31_multipool_quota_router",
    "name": "Multi-Pool Quota & Pacing Frontier Router",
    "category": "Distributed Agent Fleet & Governance",
    "summary": (
        "Enforces quota hard stops (99.5% weekly, 90% 5h short-window cap, UNKNOWN "
        "fail-closed, LIMITED model-scoped exceptions, operator holds) and computes "
        "optimal task-to-pool assignment via exact Hungarian matching."
    ),
    "status": "VERIFIED",
}

WEEKLY_HARD_STOP_PCT = 99.5
SHORT_WINDOW_HARD_STOP_PCT = 90.0
_VALID_STATUSES = frozenset({"OK", "LIMITED", "BLOCKED", "UNKNOWN"})
_UNASSIGNED_PENALTY = 1_000_000.0


@dataclass(frozen=True)
class PoolSnapshot:
    """Immutable telemetry snapshot for a single model pool."""

    pool_id: str
    family: str
    status: str
    weekly_used_pct: float | None
    elapsed_weekly_fraction: float | None = 0.5
    five_hour_used_pct: float | None = None
    short_window_capped: bool = False
    operator_hold: bool = False
    limited_allowed_models: frozenset[str] = field(default_factory=frozenset)
    supported_models: frozenset[str] = field(default_factory=frozenset)
    quality_score: float = 0.8
    max_concurrent: int = 1
    cost_weight: float = 1.0


@dataclass(frozen=True)
class RoutingTask:
    """Task requesting dispatch onto an eligible model pool."""

    task_id: str
    model: str
    min_quality: float = 0.0
    urgency: float = 1.0
    preferred_family: str | None = None


@dataclass(frozen=True)
class PoolGateDecision:
    """Eligibility and pacing metrics for one pool (optionally for a model)."""

    pool_id: str
    eligible: bool
    reasons: tuple[str, ...]
    weekly_headroom_pct: float
    five_hour_headroom_pct: float | None
    pacing_ratio: float | None
    pacing_margin: float


def _is_finite_number(value: float | None) -> bool:
    return value is not None and math.isfinite(value)


def evaluate_pool_gate(pool: PoolSnapshot, model: str | None = None) -> PoolGateDecision:
    """Evaluate quota hard stops and pacing metrics for a pool snapshot."""
    reasons: list[str] = []

    if pool.operator_hold:
        reasons.append("OPERATOR_HOLD")

    if pool.status not in _VALID_STATUSES:
        reasons.append(f"UNKNOWN_STATUS:{pool.status}")
    elif pool.status == "UNKNOWN":
        reasons.append("STATUS_UNKNOWN_FAIL_CLOSED")
    elif pool.status == "BLOCKED":
        reasons.append("STATUS_BLOCKED")
    elif pool.status == "LIMITED":
        if model is None:
            reasons.append("LIMITED_REQUIRES_MODEL_SCOPE")
        elif model not in pool.limited_allowed_models:
            reasons.append(f"LIMITED_MODEL_EXCLUDED:{model}")

    if not _is_finite_number(pool.weekly_used_pct):
        reasons.append("WEEKLY_TELEMETRY_MISSING_OR_INVALID")
        weekly_headroom = 0.0
    else:
        assert pool.weekly_used_pct is not None
        if pool.weekly_used_pct < 0.0:
            reasons.append("WEEKLY_TELEMETRY_NEGATIVE")
            weekly_headroom = 0.0
        else:
            weekly_headroom = max(0.0, 100.0 - pool.weekly_used_pct)
            if pool.weekly_used_pct >= WEEKLY_HARD_STOP_PCT:
                reasons.append(
                    f"WEEKLY_HARD_STOP:{pool.weekly_used_pct:.2f}>={WEEKLY_HARD_STOP_PCT}"
                )

    five_hour_headroom: float | None = None
    if pool.short_window_capped:
        if not _is_finite_number(pool.five_hour_used_pct):
            reasons.append("SHORT_WINDOW_5H_TELEMETRY_MISSING_OR_INVALID")
            five_hour_headroom = 0.0
        else:
            assert pool.five_hour_used_pct is not None
            if pool.five_hour_used_pct < 0.0:
                reasons.append("SHORT_WINDOW_5H_TELEMETRY_NEGATIVE")
                five_hour_headroom = 0.0
            else:
                five_hour_headroom = max(0.0, 100.0 - pool.five_hour_used_pct)
                if pool.five_hour_used_pct >= SHORT_WINDOW_HARD_STOP_PCT:
                    reasons.append(
                        f"SHORT_WINDOW_5H_HARD_STOP:{pool.five_hour_used_pct:.2f}>={SHORT_WINDOW_HARD_STOP_PCT}"
                    )
    elif pool.five_hour_used_pct is not None:
        if not _is_finite_number(pool.five_hour_used_pct):
            reasons.append("FIVE_HOUR_TELEMETRY_INVALID")
            five_hour_headroom = 0.0
        elif pool.five_hour_used_pct < 0.0:
            reasons.append("FIVE_HOUR_TELEMETRY_NEGATIVE")
            five_hour_headroom = 0.0
        else:
            five_hour_headroom = max(0.0, 100.0 - pool.five_hour_used_pct)

    if pool.elapsed_weekly_fraction is not None and (
        not _is_finite_number(pool.elapsed_weekly_fraction)
        or pool.elapsed_weekly_fraction <= 0.0
        or pool.elapsed_weekly_fraction > 1.0
    ):
        reasons.append("ELAPSED_WEEKLY_FRACTION_INVALID")

    if not _is_finite_number(pool.quality_score) or pool.quality_score < 0.0:
        reasons.append("QUALITY_SCORE_INVALID")

    if not _is_finite_number(pool.cost_weight) or pool.cost_weight < 0.0:
        reasons.append("COST_WEIGHT_INVALID")

    if model is not None and pool.supported_models and model not in pool.supported_models:
        reasons.append(f"MODEL_UNSUPPORTED:{model}")

    if pool.max_concurrent <= 0:
        reasons.append("ZERO_CAPACITY")

    pacing_ratio: float | None = None
    pacing_margin = 0.0
    if (
        _is_finite_number(pool.weekly_used_pct)
        and pool.weekly_used_pct is not None
        and pool.weekly_used_pct >= 0.0
        and _is_finite_number(pool.elapsed_weekly_fraction)
        and pool.elapsed_weekly_fraction is not None
        and 0.0 < pool.elapsed_weekly_fraction <= 1.0
    ):
        elapsed = max(0.01, min(1.0, pool.elapsed_weekly_fraction))
        used_frac = max(0.0, pool.weekly_used_pct) / 100.0
        pacing_ratio = round(used_frac / elapsed, 4)
        pacing_margin = round(elapsed - used_frac, 4)

    return PoolGateDecision(
        pool_id=pool.pool_id,
        eligible=len(reasons) == 0,
        reasons=tuple(reasons),
        weekly_headroom_pct=round(weekly_headroom, 4),
        five_hour_headroom_pct=(
            round(five_hour_headroom, 4) if five_hour_headroom is not None else None
        ),
        pacing_ratio=pacing_ratio,
        pacing_margin=pacing_margin,
    )


def compute_pareto_frontier(pools: list[PoolSnapshot]) -> list[str]:
    """Return pool IDs on the eligible (headroom, pacing_margin, quality) Pareto frontier."""
    seen_ids: set[str] = set()
    metrics: list[tuple[str, tuple[float, float, float]]] = []
    for pool in pools:
        if pool.pool_id in seen_ids:
            raise ValueError(f"Duplicate pool_id: {pool.pool_id!r}")
        seen_ids.add(pool.pool_id)
        probe_model = (
            min(pool.limited_allowed_models)
            if pool.status == "LIMITED" and pool.limited_allowed_models
            else None
        )
        gate = evaluate_pool_gate(pool, model=probe_model)
        if not gate.eligible:
            continue
        metrics.append(
            (
                pool.pool_id,
                (gate.weekly_headroom_pct, gate.pacing_margin, pool.quality_score),
            )
        )

    frontier: list[str] = []
    for pid, vals in metrics:
        dominated = False
        for other_id, other_vals in metrics:
            if other_id == pid:
                continue
            if all(o >= v for o, v in zip(other_vals, vals, strict=True)) and any(
                o > v for o, v in zip(other_vals, vals, strict=True)
            ):
                dominated = True
                break
        if not dominated:
            frontier.append(pid)
    return sorted(frontier)


def _pair_cost(task: RoutingTask, pool: PoolSnapshot, gate: PoolGateDecision) -> float | None:
    """Compute assignment cost (lower is better) or None if pool does not meet task quality."""
    if not _is_finite_number(task.min_quality) or not _is_finite_number(pool.quality_score):
        return None
    if pool.quality_score < task.min_quality:
        return None
    burn_penalty = 0.0
    if gate.pacing_ratio is not None:
        burn_penalty = max(0.0, gate.pacing_ratio - 1.0) * 15.0
    headroom_reward = gate.weekly_headroom_pct * 0.25
    short_window_buffer_penalty = 0.0
    if pool.short_window_capped and gate.five_hour_headroom_pct is not None:
        # Extra pressure as 5h utilization approaches the 90% hard stop (10% headroom left).
        slack_to_stop = max(0.0, gate.five_hour_headroom_pct - (100.0 - SHORT_WINDOW_HARD_STOP_PCT))
        short_window_buffer_penalty = max(0.0, 20.0 - slack_to_stop) * 0.6
    quality_bonus = pool.quality_score * 8.0 * task.urgency
    affinity_bonus = 3.0 if (task.preferred_family and pool.family == task.preferred_family) else 0.0
    limited_bonus = 1.0 if pool.status == "LIMITED" else 0.0
    return (
        50.0
        + pool.cost_weight * 10.0
        + burn_penalty
        + short_window_buffer_penalty
        - headroom_reward
        - quality_bonus
        - affinity_bonus
        - limited_bonus
    )


def _hungarian_min_cost(cost_matrix: list[list[float]]) -> list[int]:
    """Exact Kuhn-Munkres assignment for rectangular matrix with rows <= cols.

    Returns list of length n_rows where result[r] is assigned column index.
    """
    n_rows = len(cost_matrix)
    if n_rows == 0:
        return []
    n_cols = len(cost_matrix[0])
    if n_cols < n_rows:
        raise ValueError("Hungarian solver requires n_cols >= n_rows")
    for row in cost_matrix:
        if len(row) != n_cols:
            raise ValueError("Hungarian solver requires a rectangular cost_matrix")
        if any(not math.isfinite(val) for val in row):
            raise ValueError("Hungarian solver requires finite cost_matrix entries")

    u = [0.0] * (n_rows + 1)
    v = [0.0] * (n_cols + 1)
    p = [0] * (n_cols + 1)
    way = [0] * (n_cols + 1)

    for i in range(1, n_rows + 1):
        p[0] = i
        j0 = 0
        minv = [math.inf] * (n_cols + 1)
        used = [False] * (n_cols + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = math.inf
            j1 = 0
            row_costs = cost_matrix[i0 - 1]
            for j in range(1, n_cols + 1):
                if not used[j]:
                    cur = row_costs[j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n_cols + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    assignment = [-1] * n_rows
    for j in range(1, n_cols + 1):
        if p[j] != 0:
            assignment[p[j] - 1] = j - 1
    return assignment


def route_tasks(
    pools: list[PoolSnapshot],
    tasks: list[RoutingTask],
) -> dict[str, Any]:
    """Compute globally optimal hard-stop-compliant task-to-pool assignments."""
    seen_pools: set[str] = set()
    for pool in pools:
        if pool.pool_id in seen_pools:
            raise ValueError(f"Duplicate pool_id: {pool.pool_id!r}")
        seen_pools.add(pool.pool_id)

    seen_tasks: set[str] = set()
    for task in tasks:
        if task.task_id in seen_tasks:
            raise ValueError(f"Duplicate task_id: {task.task_id!r}")
        seen_tasks.add(task.task_id)
        if not math.isfinite(task.min_quality) or task.min_quality < 0.0:
            raise ValueError(f"Invalid task.min_quality on {task.task_id!r}")
        if not math.isfinite(task.urgency) or task.urgency < 0.0:
            raise ValueError(f"Invalid task.urgency on {task.task_id!r}")

    ordered_pools = sorted(pools, key=lambda x: x.pool_id)
    ordered_tasks = sorted(tasks, key=lambda x: x.task_id)

    # Expand eligible capacity into explicit slots (deterministic order).
    slots: list[PoolSnapshot] = []
    for pool in ordered_pools:
        for _ in range(max(0, pool.max_concurrent)):
            slots.append(pool)

    # Compute feasible pair costs first so unassigned penalty strictly dominates any valid cost.
    n_slots = len(slots)
    n_tasks = len(ordered_tasks)
    raw_costs: list[list[float | None]] = []
    max_valid_cost = 0.0

    gate_cache: dict[tuple[str, str], PoolGateDecision] = {}
    for task in ordered_tasks:
        row_raw: list[float | None] = []
        for pool in slots:
            key = (pool.pool_id, task.model)
            if key not in gate_cache:
                gate_cache[key] = evaluate_pool_gate(pool, model=task.model)
            gate = gate_cache[key]
            if not gate.eligible:
                row_raw.append(None)
            else:
                c = _pair_cost(task, pool, gate)
                row_raw.append(c)
                if c is not None and abs(c) > max_valid_cost:
                    max_valid_cost = abs(c)
        raw_costs.append(row_raw)

    unassigned_cost = max(_UNASSIGNED_PENALTY, (max_valid_cost + 1000.0) * max(1, n_tasks + 1))
    forbidden_cost = unassigned_cost * 2.0
    cost_matrix: list[list[float]] = []
    for row_raw in raw_costs:
        row = [forbidden_cost if c is None else c for c in row_raw]
        row.extend([unassigned_cost] * n_tasks)
        cost_matrix.append(row)

    col_choice = _hungarian_min_cost(cost_matrix)

    assignments: dict[str, str | None] = {}
    blocked_tasks: dict[str, list[str]] = {}
    total_cost = 0.0

    for row_idx, (task, col_idx) in enumerate(zip(ordered_tasks, col_choice, strict=True)):
        if col_idx >= n_slots or raw_costs[row_idx][col_idx] is None:
            assignments[task.task_id] = None
            reasons_set: set[str] = set()
            for p in ordered_pools:
                g = evaluate_pool_gate(p, task.model)
                if g.reasons:
                    reasons_set.add(f"{p.pool_id}:{'+'.join(g.reasons)}")
                elif p.quality_score < task.min_quality:
                    reasons_set.add(f"{p.pool_id}:QUALITY_BELOW_MIN")
                else:
                    reasons_set.add(f"{p.pool_id}:CAPACITY_EXHAUSTED")
            blocked_tasks[task.task_id] = sorted(reasons_set)
        else:
            chosen = slots[col_idx]
            assignments[task.task_id] = chosen.pool_id
            chosen_cost = raw_costs[row_idx][col_idx]
            assert chosen_cost is not None
            total_cost += chosen_cost

    pool_gates = {
        pool.pool_id: {
            "eligible_generic": evaluate_pool_gate(pool).eligible,
            "reasons": list(evaluate_pool_gate(pool).reasons),
            "weekly_headroom_pct": evaluate_pool_gate(pool).weekly_headroom_pct,
            "five_hour_headroom_pct": evaluate_pool_gate(pool).five_hour_headroom_pct,
            "pacing_ratio": evaluate_pool_gate(pool).pacing_ratio,
        }
        for pool in ordered_pools
    }

    return {
        "assignments": assignments,
        "blocked_tasks": blocked_tasks,
        "total_cost": round(total_cost, 4),
        "assigned_count": sum(1 for v in assignments.values() if v is not None),
        "blocked_count": sum(1 for v in assignments.values() if v is None),
        "pareto_frontier": compute_pareto_frontier(ordered_pools),
        "pool_gates": pool_gates,
    }


def run_demo() -> dict[str, Any]:
    """Run deterministic offline demo of quota-gated multi-pool routing."""
    pools = [
        PoolSnapshot(
            pool_id="pool_alpha_wk_open",
            family="alpha",
            status="OK",
            weekly_used_pct=42.0,
            elapsed_weekly_fraction=0.60,
            quality_score=0.92,
            max_concurrent=2,
            cost_weight=1.0,
        ),
        PoolSnapshot(
            pool_id="pool_beta_hot",
            family="beta",
            status="OK",
            weekly_used_pct=55.0,
            elapsed_weekly_fraction=0.50,
            five_hour_used_pct=91.5,
            short_window_capped=True,
            quality_score=0.95,
            max_concurrent=2,
        ),
        PoolSnapshot(
            pool_id="pool_beta_ok",
            family="beta",
            status="OK",
            weekly_used_pct=38.0,
            elapsed_weekly_fraction=0.55,
            five_hour_used_pct=62.0,
            short_window_capped=True,
            quality_score=0.89,
            max_concurrent=1,
        ),
        PoolSnapshot(
            pool_id="pool_wk_capped",
            family="gamma",
            status="OK",
            weekly_used_pct=99.6,
            elapsed_weekly_fraction=0.90,
            quality_score=0.99,
            max_concurrent=2,
        ),
        PoolSnapshot(
            pool_id="pool_limited_flash",
            family="gamma",
            status="LIMITED",
            weekly_used_pct=20.0,
            elapsed_weekly_fraction=0.50,
            limited_allowed_models=frozenset({"synth-fast-v1"}),
            quality_score=0.75,
            max_concurrent=1,
            cost_weight=0.4,
        ),
        PoolSnapshot(
            pool_id="pool_unknown",
            family="delta",
            status="UNKNOWN",
            weekly_used_pct=10.0,
            quality_score=0.99,
            max_concurrent=2,
        ),
        PoolSnapshot(
            pool_id="pool_hold",
            family="alpha",
            status="OK",
            weekly_used_pct=5.0,
            operator_hold=True,
            quality_score=0.99,
            max_concurrent=2,
        ),
    ]
    tasks = [
        RoutingTask("t1_arch", model="synth-pro-v1", min_quality=0.9, urgency=1.5),
        RoutingTask("t2_review", model="synth-pro-v1", min_quality=0.85, preferred_family="beta"),
        RoutingTask("t3_triage", model="synth-fast-v1", min_quality=0.7, urgency=0.8),
        RoutingTask("t4_unmatched", model="synth-exclusive-x", min_quality=0.99),
    ]
    result = route_tasks(pools, tasks)
    return {
        "module": MODULE_META["id"],
        "offline": True,
        "mode": "OFFLINE_SYNTHETIC",
        **result,
    }
