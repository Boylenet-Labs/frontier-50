"""f01: Arrow Lake P/E/LPE core topology and thermal/L2-cluster interference scorer.

Pure-stdlib analytical model for workload-to-core pinning across hybrid Intel Arrow
Lake topologies (SMT-less Lion Cove P-cores, clustered Skymont E-cores, and off-ring
LPE island cores).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal, TypedDict

CoreClass = Literal["P", "E", "LPE"]
WorkloadKind = Literal["latency_critical", "throughput", "background"]


class AssignmentScore(TypedDict):
    """Typed breakdown returned by score_assignment()."""

    total_score: float
    unary_cost: float
    l2_contention: float
    thermal_coupling: float
    ring_contention: float
    pair_interference: list[dict[str, Any]]

MODULE_META: dict[str, str] = {
    "id": "f01_arrowlake_topology",
    "name": "Arrow Lake Topology & Interference Scorer",
    "category": "silicon_topology",
    "summary": (
        "Scores hybrid P/E/LPE core pinning under L2-cluster contention, "
        "exponential die-distance thermal coupling, and ring-tile latency."
    ),
    "status": "VERIFIED",
}

DEFAULT_TJ_MAX_C = 85.0
DEFAULT_THERMAL_LAMBDA_MM = 6.0


@dataclass(frozen=True)
class CoreDescriptor:
    """Physical and microarchitectural attributes of a logical core."""

    core_id: int
    core_class: CoreClass
    l2_cluster_id: int
    ring_tile_id: int
    die_x_mm: float
    die_y_mm: float
    base_ghz: float
    turbo_ghz: float
    l2_kb: int
    temp_c: float = 48.0


@dataclass(frozen=True)
class WorkloadSpec:
    """Workload characteristics driving pinning preference and interference."""

    workload_id: str
    kind: WorkloadKind
    cache_intensity: float  # [0.0, 1.0]
    tdp_w: float
    ipc_weight: float = 1.0


def default_arrowlake_topology() -> list[CoreDescriptor]:
    """Build a representative 16-core Arrow Lake-like topology (6P + 8E + 2LPE)."""
    cores: list[CoreDescriptor] = []
    # 6 SMT-less P-cores on ring tile 0, dedicated L2 each.
    for idx in range(6):
        cores.append(
            CoreDescriptor(
                core_id=idx,
                core_class="P",
                l2_cluster_id=idx,
                ring_tile_id=0,
                die_x_mm=float(idx) * 3.2,
                die_y_mm=0.0,
                base_ghz=2.9,
                turbo_ghz=5.4,
                l2_kb=3072,
                temp_c=52.0 + 1.2 * idx,
            )
        )
    # 8 E-cores in two 4-core L2 clusters on ring tile 1.
    for idx in range(8):
        cluster = 10 + (idx // 4)
        cores.append(
            CoreDescriptor(
                core_id=6 + idx,
                core_class="E",
                l2_cluster_id=cluster,
                ring_tile_id=1,
                die_x_mm=float(idx % 4) * 2.0 + (cluster - 10) * 10.0,
                die_y_mm=5.5,
                base_ghz=2.2,
                turbo_ghz=4.3,
                l2_kb=4096,
                temp_c=47.0 + 0.6 * (idx % 4),
            )
        )
    # 2 LPE cores on separate SoC tile (ring_tile_id=2), shared L2 cluster 20.
    for idx in range(2):
        cores.append(
            CoreDescriptor(
                core_id=14 + idx,
                core_class="LPE",
                l2_cluster_id=20,
                ring_tile_id=2,
                die_x_mm=1.8 * idx,
                die_y_mm=14.0,
                base_ghz=1.0,
                turbo_ghz=2.5,
                l2_kb=2048,
                temp_c=41.0,
            )
        )
    return cores


def _validate_core(core: CoreDescriptor) -> None:
    if core.core_class not in ("P", "E", "LPE"):
        raise ValueError(f"unsupported core_class: {core.core_class}")
    if (
        not math.isfinite(core.die_x_mm)
        or not math.isfinite(core.die_y_mm)
        or not math.isfinite(core.base_ghz)
        or not math.isfinite(core.turbo_ghz)
        or not math.isfinite(core.temp_c)
    ):
        raise ValueError(f"non-finite physical parameter on core {core.core_id}")
    if core.turbo_ghz < core.base_ghz or core.base_ghz <= 0.0:
        raise ValueError(f"invalid frequency bounds on core {core.core_id}")


def _validate_workload(wl: WorkloadSpec) -> None:
    if not math.isfinite(wl.cache_intensity) or not 0.0 <= wl.cache_intensity <= 1.0:
        raise ValueError(f"cache_intensity out of [0, 1] for {wl.workload_id}")
    if not math.isfinite(wl.tdp_w) or wl.tdp_w < 0.0:
        raise ValueError(f"tdp_w must be finite and non-negative for {wl.workload_id}")
    if not math.isfinite(wl.ipc_weight) or wl.ipc_weight <= 0.0:
        raise ValueError(f"ipc_weight must be finite and positive for {wl.workload_id}")


def _validate_inputs(
    cores: list[CoreDescriptor],
    workloads: list[WorkloadSpec],
    tj_max_c: float,
    thermal_lambda_mm: float,
) -> None:
    if not cores:
        raise ValueError("cores must be non-empty")
    if len(workloads) > len(cores):
        raise ValueError(
            f"cannot pin {len(workloads)} workloads onto {len(cores)} cores without oversubscription"
        )
    if not math.isfinite(thermal_lambda_mm) or thermal_lambda_mm <= 0.0:
        raise ValueError("thermal_lambda_mm must be finite and positive")
    if not math.isfinite(tj_max_c) or tj_max_c <= 0.0:
        raise ValueError("tj_max_c must be finite and positive")
    seen_ids: set[int] = set()
    for core in cores:
        if core.core_id in seen_ids:
            raise ValueError(f"duplicate core_id: {core.core_id}")
        seen_ids.add(core.core_id)
        _validate_core(core)
    seen_wl: set[str] = set()
    for wl in workloads:
        if wl.workload_id in seen_wl:
            raise ValueError(f"duplicate workload_id: {wl.workload_id}")
        seen_wl.add(wl.workload_id)
        _validate_workload(wl)


def spatial_distance_mm(a: CoreDescriptor, b: CoreDescriptor) -> float:
    """Euclidean distance between two cores on the die in millimeters."""
    if not (
        math.isfinite(a.die_x_mm)
        and math.isfinite(a.die_y_mm)
        and math.isfinite(b.die_x_mm)
        and math.isfinite(b.die_y_mm)
    ):
        raise ValueError("core die coordinates must be finite")
    return math.hypot(a.die_x_mm - b.die_x_mm, a.die_y_mm - b.die_y_mm)


def unary_placement_cost(
    workload: WorkloadSpec,
    core: CoreDescriptor,
    tj_max_c: float = DEFAULT_TJ_MAX_C,
) -> float:
    """Cost of placing one workload on one core (lower is better)."""
    _validate_workload(workload)
    _validate_core(core)
    if not math.isfinite(tj_max_c) or tj_max_c <= 0.0:
        raise ValueError("tj_max_c must be finite and positive")
    # Class mismatch penalties reflect Arrow Lake microarchitecture roles.
    mismatch_table: dict[WorkloadKind, dict[CoreClass, float]] = {
        "latency_critical": {"P": 0.0, "E": 9.0, "LPE": 22.0},
        "throughput": {"P": 1.2, "E": 0.0, "LPE": 8.0},
        "background": {"P": 10.0, "E": 2.5, "LPE": 0.0},
    }
    mismatch = mismatch_table[workload.kind][core.core_class] * workload.ipc_weight

    # Off-ring penalty for LPE island on latency-sensitive traffic.
    ring_penalty = 0.0
    if core.ring_tile_id == 2 and workload.kind == "latency_critical":
        ring_penalty = 6.0

    # Thermal headroom risk rises sharply approaching tj_max_c.
    headroom_c = max(0.5, tj_max_c - core.temp_c)
    thermal_pressure = (workload.tdp_w / headroom_c) * 12.0
    if core.temp_c >= tj_max_c:
        thermal_pressure += 100.0

    return mismatch + ring_penalty + thermal_pressure


def pairwise_interference_cost(
    wl_a: WorkloadSpec,
    core_a: CoreDescriptor,
    wl_b: WorkloadSpec,
    core_b: CoreDescriptor,
    thermal_lambda_mm: float = DEFAULT_THERMAL_LAMBDA_MM,
) -> dict[str, float]:
    """Compute L2-cluster, thermal-coupling, and ring-tile interference for a pair."""
    _validate_workload(wl_a)
    _validate_workload(wl_b)
    _validate_core(core_a)
    _validate_core(core_b)
    if not math.isfinite(thermal_lambda_mm) or thermal_lambda_mm <= 0.0:
        raise ValueError("thermal_lambda_mm must be finite and positive")
    dist_mm = spatial_distance_mm(core_a, core_b)
    # Exponential thermal coupling kernel decays with die separation.
    kernel = math.exp(-dist_mm / thermal_lambda_mm)
    thermal_coupling = kernel * (wl_a.tdp_w * wl_b.tdp_w) * 0.05

    l2_contention = 0.0
    if core_a.l2_cluster_id == core_b.l2_cluster_id:
        # Shared L2 cluster contention grows with joint cache intensity.
        l2_contention = 12.0 * (wl_a.cache_intensity + wl_b.cache_intensity) * (
            0.5 + 0.5 * wl_a.cache_intensity * wl_b.cache_intensity
        )

    ring_contention = 0.0
    if core_a.ring_tile_id == core_b.ring_tile_id:
        ring_contention = 1.2 * wl_a.cache_intensity * wl_b.cache_intensity

    total = thermal_coupling + l2_contention + ring_contention
    return {
        "distance_mm": round(dist_mm, 4),
        "thermal_coupling": round(thermal_coupling, 6),
        "l2_contention": round(l2_contention, 6),
        "ring_contention": round(ring_contention, 6),
        "total": round(total, 6),
    }


def score_assignment(
    workloads: list[WorkloadSpec],
    cores_by_id: dict[int, CoreDescriptor],
    assignment: dict[str, int],
    tj_max_c: float = DEFAULT_TJ_MAX_C,
    thermal_lambda_mm: float = DEFAULT_THERMAL_LAMBDA_MM,
) -> AssignmentScore:
    """Evaluate total placement score and interference breakdown for a pinning map."""
    if not math.isfinite(tj_max_c) or tj_max_c <= 0.0:
        raise ValueError("tj_max_c must be finite and positive")
    if not math.isfinite(thermal_lambda_mm) or thermal_lambda_mm <= 0.0:
        raise ValueError("thermal_lambda_mm must be finite and positive")
    if len(set(assignment.values())) != len(assignment):
        raise ValueError("multiple workloads assigned to the same core")
    unary_total = 0.0
    l2_total = 0.0
    thermal_total = 0.0
    ring_total = 0.0
    pair_details: list[dict[str, Any]] = []

    for wl in workloads:
        core = cores_by_id[assignment[wl.workload_id]]
        unary_total += unary_placement_cost(wl, core, tj_max_c=tj_max_c)

    for i in range(len(workloads)):
        for j in range(i + 1, len(workloads)):
            wl_a, wl_b = workloads[i], workloads[j]
            core_a = cores_by_id[assignment[wl_a.workload_id]]
            core_b = cores_by_id[assignment[wl_b.workload_id]]
            pair = pairwise_interference_cost(
                wl_a, core_a, wl_b, core_b, thermal_lambda_mm=thermal_lambda_mm
            )
            l2_total += pair["l2_contention"]
            thermal_total += pair["thermal_coupling"]
            ring_total += pair["ring_contention"]
            pair_details.append(
                {
                    "pair": [wl_a.workload_id, wl_b.workload_id],
                    "cores": [core_a.core_id, core_b.core_id],
                    **pair,
                }
            )

    total = unary_total + l2_total + thermal_total + ring_total
    return {
        "total_score": round(total, 6),
        "unary_cost": round(unary_total, 6),
        "l2_contention": round(l2_total, 6),
        "thermal_coupling": round(thermal_total, 6),
        "ring_contention": round(ring_total, 6),
        "pair_interference": pair_details,
    }


def optimize_pinning(
    cores: list[CoreDescriptor],
    workloads: list[WorkloadSpec],
    tj_max_c: float = DEFAULT_TJ_MAX_C,
    thermal_lambda_mm: float = DEFAULT_THERMAL_LAMBDA_MM,
) -> dict[str, Any]:
    """Find a low-interference 1-to-1 pinning via exact search or greedy+2-opt."""
    _validate_inputs(cores, workloads, tj_max_c, thermal_lambda_mm)
    if not workloads:
        return {
            "solver": "trivial_empty",
            "assignment": {},
            "score": score_assignment([], {c.core_id: c for c in cores}, {}),
        }

    cores_sorted = sorted(cores, key=lambda c: c.core_id)
    cores_by_id = {c.core_id: c for c in cores_sorted}
    # Deterministic ordering: place heaviest / most latency-sensitive first.
    kind_rank = {"latency_critical": 0, "throughput": 1, "background": 2}
    ordered = sorted(
        workloads,
        key=lambda w: (kind_rank[w.kind], -w.tdp_w, -w.cache_intensity, w.workload_id),
    )

    # Exact branch-and-bound when permutation count is small (<= 2500).
    perm_est = 1
    for k in range(len(ordered)):
        perm_est *= len(cores_sorted) - k
        if perm_est > 2500:
            break

    if perm_est <= 2500:
        best_score = math.inf
        best_assign: dict[str, int] = {}
        used: set[int] = set()
        current: dict[str, int] = {}

        def _dfs(idx: int, partial: float) -> None:
            nonlocal best_score, best_assign
            if partial >= best_score:
                return
            if idx == len(ordered):
                best_score = partial
                best_assign = dict(current)
                return
            wl = ordered[idx]
            for core in cores_sorted:
                if core.core_id in used:
                    continue
                delta = unary_placement_cost(wl, core, tj_max_c=tj_max_c)
                for prev_idx in range(idx):
                    pwl = ordered[prev_idx]
                    pcore = cores_by_id[current[pwl.workload_id]]
                    delta += pairwise_interference_cost(
                        pwl, pcore, wl, core, thermal_lambda_mm=thermal_lambda_mm
                    )["total"]
                used.add(core.core_id)
                current[wl.workload_id] = core.core_id
                _dfs(idx + 1, partial + delta)
                del current[wl.workload_id]
                used.remove(core.core_id)

        _dfs(0, 0.0)
        solver = "exact_branch_and_bound"
        assignment = best_assign
    else:
        used_ids: set[int] = set()
        assignment = {}
        placed: list[WorkloadSpec] = []
        for wl in ordered:
            best_c = min(
                (c for c in cores_sorted if c.core_id not in used_ids),
                key=lambda c: (
                    unary_placement_cost(wl, c, tj_max_c=tj_max_c)
                    + sum(
                        pairwise_interference_cost(
                            p, cores_by_id[assignment[p.workload_id]], wl, c, thermal_lambda_mm
                        )["total"]
                        for p in placed
                    ),
                    c.core_id,
                ),
            )
            assignment[wl.workload_id] = best_c.core_id
            used_ids.add(best_c.core_id)
            placed.append(wl)

        # Deterministic 1-relocate + 2-swap local search refinement.
        def _total(assign_map: dict[str, int]) -> float:
            return score_assignment(
                ordered, cores_by_id, assign_map, tj_max_c, thermal_lambda_mm
            )["total_score"]

        best_val = _total(assignment)
        improved = True
        while improved:
            improved = False
            occupied = set(assignment.values())
            for wl in ordered:
                for cand in cores_sorted:
                    if cand.core_id in occupied:
                        continue
                    trial = dict(assignment)
                    trial[wl.workload_id] = cand.core_id
                    val = _total(trial)
                    if val + 1e-9 < best_val:
                        assignment = trial
                        occupied = set(assignment.values())
                        best_val = val
                        improved = True
                        break
                if improved:
                    break
            if improved:
                continue
            for i in range(len(ordered)):
                for j in range(i + 1, len(ordered)):
                    wa, wb = ordered[i].workload_id, ordered[j].workload_id
                    trial = dict(assignment)
                    trial[wa], trial[wb] = trial[wb], trial[wa]
                    val = _total(trial)
                    if val + 1e-9 < best_val:
                        assignment = trial
                        best_val = val
                        improved = True
                        break
                if improved:
                    break
        solver = "greedy_plus_local_search"

    score = score_assignment(ordered, cores_by_id, assignment, tj_max_c, thermal_lambda_mm)
    return {
        "solver": solver,
        "assignment": {k: assignment[k] for k in sorted(assignment)},
        "core_classes": {
            k: cores_by_id[assignment[k]].core_class for k in sorted(assignment)
        },
        "score": score,
    }


def run_demo() -> dict[str, Any]:
    """Run deterministic Arrow Lake pinning demonstration."""
    cores = default_arrowlake_topology()
    workloads = [
        WorkloadSpec("llm_scheduler", "latency_critical", cache_intensity=0.8, tdp_w=12.0),
        WorkloadSpec("kv_quant_worker", "throughput", cache_intensity=0.9, tdp_w=7.5),
        WorkloadSpec("embedding_batch", "throughput", cache_intensity=0.85, tdp_w=7.0),
        WorkloadSpec("telemetry_flush", "background", cache_intensity=0.15, tdp_w=1.8),
        WorkloadSpec("log_compressor", "background", cache_intensity=0.2, tdp_w=1.5),
    ]
    result = optimize_pinning(cores, workloads)
    return {
        "mode": "OFFLINE_ANALYTICAL",
        "module_id": MODULE_META["id"],
        "core_count": len(cores),
        "tj_max_c": DEFAULT_TJ_MAX_C,
        **result,
    }
