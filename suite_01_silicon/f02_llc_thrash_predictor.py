"""f02: L3/LLC cache footprint and eviction/thrash contention predictor.

Models set-associative conflict pressure via exact Poisson overflow probabilities,
cyclic-scan LRU cliff detection, and CAT-style way-partitioning allocation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

AccessPattern = Literal["uniform_random", "cyclic_scan", "zipf_hot"]

MODULE_META: dict[str, str] = {
    "id": "f02_llc_thrash_predictor",
    "name": "LLC Footprint & Thrash Contention Predictor",
    "category": "cache_hierarchy",
    "summary": (
        "Predicts set-associative LLC eviction probability, cyclic-scan LRU cliffs, "
        "pairwise worker interference, and optimal CAT way partitions."
    ),
    "status": "VERIFIED",
}


@dataclass(frozen=True)
class LLCSpec:
    """Geometry of a shared set-associative Last-Level Cache."""

    size_bytes: int
    ways: int
    line_size_bytes: int = 64

    @property
    def num_sets(self) -> int:
        return self.size_bytes // (self.ways * self.line_size_bytes)

    @property
    def bytes_per_way(self) -> int:
        return self.size_bytes // self.ways


@dataclass(frozen=True)
class CacheWorker:
    """Working-set characterization for a co-scheduled worker."""

    worker_id: str
    working_set_bytes: int
    access_pattern: AccessPattern = "uniform_random"
    access_rate_weight: float = 1.0
    compulsory_miss_rate: float = 0.01


def _validate_llc(llc: LLCSpec) -> None:
    if llc.size_bytes <= 0 or llc.ways <= 0 or llc.line_size_bytes <= 0:
        raise ValueError("LLC dimensions must be positive")
    if llc.size_bytes % (llc.ways * llc.line_size_bytes) != 0:
        raise ValueError("size_bytes must be divisible by ways * line_size_bytes")


_VALID_ACCESS_PATTERNS: frozenset[str] = frozenset({"uniform_random", "cyclic_scan", "zipf_hot"})


def _validate_workers(workers: list[CacheWorker]) -> None:
    seen: set[str] = set()
    for worker in workers:
        if worker.worker_id in seen:
            raise ValueError(f"duplicate worker_id: {worker.worker_id}")
        seen.add(worker.worker_id)
        if worker.working_set_bytes < 0:
            raise ValueError(f"negative working_set_bytes for {worker.worker_id}")
        if worker.access_pattern not in _VALID_ACCESS_PATTERNS:
            raise ValueError(
                f"invalid access_pattern {worker.access_pattern!r} for {worker.worker_id}"
            )
        if not math.isfinite(worker.access_rate_weight) or worker.access_rate_weight <= 0.0:
            raise ValueError(f"access_rate_weight must be finite positive for {worker.worker_id}")
        if (
            not math.isfinite(worker.compulsory_miss_rate)
            or not 0.0 <= worker.compulsory_miss_rate <= 1.0
        ):
            raise ValueError(f"compulsory_miss_rate out of [0, 1] for {worker.worker_id}")


def poisson_overflow_probability(lam: float, ways: int) -> float:
    """Exact P(X >= ways) for X ~ Poisson(lam), modeling set-associativity eviction."""
    if not math.isfinite(lam) or lam < 0.0:
        raise ValueError("lam must be finite and non-negative")
    if ways <= 0:
        return 1.0
    if lam == 0.0:
        return 0.0
    # Compute stably in log-space for any finite lam via lgamma(k + 1).
    log_lam = math.log(lam)
    if ways <= lam:
        cdf_below = 0.0
        for k in range(ways - 1, -1, -1):
            log_p = -lam + k * log_lam - math.lgamma(k + 1)
            if log_p < -745.0:
                break
            p = math.exp(log_p)
            cdf_below += p
            if cdf_below > 0.0 and p < 1e-16 * cdf_below:
                break
        return min(1.0, max(0.0, 1.0 - cdf_below))

    upper = 0.0
    k = ways
    while True:
        log_p = -lam + k * log_lam - math.lgamma(k + 1)
        if log_p < -745.0:
            break
        p = math.exp(log_p)
        upper += p
        if upper > 0.0 and p < 1e-16 * upper:
            break
        k += 1
    return min(1.0, max(0.0, upper))


def worker_miss_rate(
    worker: CacheWorker,
    effective_capacity_bytes: float,
    line_size_bytes: int = 64,
) -> float:
    """Estimate miss rate for a worker given its effective LLC share."""
    if not math.isfinite(effective_capacity_bytes):
        raise ValueError("effective_capacity_bytes must be finite")
    if line_size_bytes <= 0:
        raise ValueError("line_size_bytes must be positive")
    if worker.access_pattern not in _VALID_ACCESS_PATTERNS:
        raise ValueError(f"invalid access_pattern: {worker.access_pattern!r}")
    if (
        not math.isfinite(worker.compulsory_miss_rate)
        or not 0.0 <= worker.compulsory_miss_rate <= 1.0
    ):
        raise ValueError("compulsory_miss_rate must be finite and in [0, 1]")
    ws = float(worker.working_set_bytes)
    cap = max(0.0, effective_capacity_bytes)
    if ws <= 0.0:
        return 0.0
    if cap <= 0.0:
        return 1.0

    floor_miss = worker.compulsory_miss_rate
    if worker.access_pattern == "cyclic_scan":
        # Classic LRU cyclic thrash cliff once working set exceeds cache share.
        if ws <= cap:
            return floor_miss
        excess_lines = (ws - cap) / line_size_bytes
        cliff = 1.0 - math.exp(-max(0.2, excess_lines) * 0.5)
        return min(1.0, max(floor_miss, cliff * (1.0 - floor_miss) + floor_miss))
    if worker.access_pattern == "zipf_hot":
        # Skewed reuse retains hot subset: hit fraction scales as (cap / ws)^0.35.
        if ws <= cap:
            return floor_miss
        miss = 1.0 - (cap / ws) ** 0.35
        return min(1.0, max(floor_miss, miss * (1.0 - floor_miss) + floor_miss))
    # Uniform random access: hit fraction proportional to min(1, cap / ws).
    hit_prob = min(1.0, cap / ws)
    miss = 1.0 - hit_prob
    return min(1.0, max(floor_miss, miss * (1.0 - floor_miss) + floor_miss))


def allocate_cat_ways(llc: LLCSpec, workers: list[CacheWorker]) -> dict[str, int]:
    """Allocate Intel CAT-style LLC ways minimizing weighted total miss rate via exact DP."""
    _validate_llc(llc)
    _validate_workers(workers)
    if not workers:
        return {}
    if len(workers) > llc.ways:
        raise ValueError("cannot assign at least 1 dedicated CAT way per worker")

    ordered = sorted(workers, key=lambda w: w.worker_id)
    n = len(ordered)
    total_ways = llc.ways
    bpw = float(llc.bytes_per_way)
    max_per_worker = total_ways - (n - 1)

    # Precompute weighted miss cost[i][c] for giving worker i exactly c ways (1 <= c <= max).
    costs: list[list[float]] = []
    for worker in ordered:
        row = [math.inf] * (max_per_worker + 1)
        for c in range(1, max_per_worker + 1):
            row[c] = worker.access_rate_weight * worker_miss_rate(
                worker, c * bpw, llc.line_size_bytes
            )
        costs.append(row)

    # Exact DP: dp[i][u] = minimum total weighted miss for first i workers using u ways.
    dp = [[math.inf] * (total_ways + 1) for _ in range(n + 1)]
    choice = [[0] * (total_ways + 1) for _ in range(n + 1)]
    dp[0][0] = 0.0

    for i in range(1, n + 1):
        min_u = i
        max_u = total_ways - (n - i)
        for u in range(min_u, max_u + 1):
            best_val = math.inf
            best_c = 1
            c_max = min(max_per_worker, u - (i - 1))
            for c in range(1, c_max + 1):
                cand = dp[i - 1][u - c] + costs[i - 1][c]
                if cand < best_val - 1e-12:
                    best_val = cand
                    best_c = c
            dp[i][u] = best_val
            choice[i][u] = best_c

    ways_map: dict[str, int] = {}
    rem = total_ways
    for i in range(n, 0, -1):
        c = choice[i][rem]
        ways_map[ordered[i - 1].worker_id] = c
        rem -= c
    return {w.worker_id: ways_map[w.worker_id] for w in ordered}


def predict_thrash(llc: LLCSpec, workers: list[CacheWorker]) -> dict[str, Any]:
    """Analyze aggregate LLC overflow, pairwise collision, and CAT mitigation."""
    _validate_llc(llc)
    _validate_workers(workers)
    if not workers:
        return {
            "total_working_set_bytes": 0,
            "oversubscription_ratio": 0.0,
            "set_overflow_probability": 0.0,
            "thrash_risk": "LOW",
            "worker_reports": [],
            "pairwise_collision": [],
            "cat_way_allocation": {},
        }

    total_ws = sum(w.working_set_bytes for w in workers)
    total_weight = sum(w.access_rate_weight for w in workers)
    lam_total = total_ws / float(llc.num_sets * llc.line_size_bytes)
    overflow_prob = poisson_overflow_probability(lam_total, llc.ways)
    ratio = total_ws / float(llc.size_bytes)

    if ratio <= 0.75 and overflow_prob < 0.05:
        risk = "LOW"
    elif ratio <= 1.0 and overflow_prob < 0.35:
        risk = "MODERATE"
    elif ratio <= 1.5 and overflow_prob < 0.85:
        risk = "HIGH"
    else:
        risk = "CRITICAL"

    worker_reports: list[dict[str, Any]] = []
    for worker in workers:
        share = llc.size_bytes * (worker.access_rate_weight / total_weight)
        miss_shared = worker_miss_rate(worker, share, llc.line_size_bytes)
        miss_solo = worker_miss_rate(worker, float(llc.size_bytes), llc.line_size_bytes)
        worker_reports.append(
            {
                "worker_id": worker.worker_id,
                "working_set_mb": round(worker.working_set_bytes / (1024 * 1024), 3),
                "access_pattern": worker.access_pattern,
                "effective_share_mb": round(share / (1024 * 1024), 3),
                "solo_miss_rate": round(miss_solo, 5),
                "shared_miss_rate": round(miss_shared, 5),
                "contention_penalty": round(max(0.0, miss_shared - miss_solo), 5),
            }
        )

    pairwise: list[dict[str, Any]] = []
    for i in range(len(workers)):
        for j in range(i + 1, len(workers)):
            wa, wb = workers[i], workers[j]
            lam_pair = (wa.working_set_bytes + wb.working_set_bytes) / float(
                llc.num_sets * llc.line_size_bytes
            )
            pairwise.append(
                {
                    "pair": [wa.worker_id, wb.worker_id],
                    "combined_ratio": round(
                        (wa.working_set_bytes + wb.working_set_bytes) / float(llc.size_bytes), 4
                    ),
                    "overflow_probability": round(
                        poisson_overflow_probability(lam_pair, llc.ways), 6
                    ),
                }
            )

    cat_ways = allocate_cat_ways(llc, workers) if len(workers) <= llc.ways else {}
    cat_weighted_miss = 0.0
    if cat_ways:
        for worker in workers:
            cat_weighted_miss += worker.access_rate_weight * worker_miss_rate(
                worker, cat_ways[worker.worker_id] * llc.bytes_per_way, llc.line_size_bytes
            )
        cat_weighted_miss /= total_weight
    shared_weighted_miss = sum(
        w.access_rate_weight
        * worker_miss_rate(
            w, llc.size_bytes * (w.access_rate_weight / total_weight), llc.line_size_bytes
        )
        for w in workers
    ) / total_weight

    return {
        "llc_size_mb": round(llc.size_bytes / (1024 * 1024), 3),
        "llc_ways": llc.ways,
        "num_sets": llc.num_sets,
        "total_working_set_bytes": total_ws,
        "oversubscription_ratio": round(ratio, 4),
        "lambda_lines_per_set": round(lam_total, 4),
        "set_overflow_probability": round(overflow_prob, 6),
        "thrash_risk": risk,
        "weighted_miss_shared": round(shared_weighted_miss, 5),
        "weighted_miss_cat": round(cat_weighted_miss, 5) if cat_ways else None,
        "worker_reports": worker_reports,
        "pairwise_collision": pairwise,
        "cat_way_allocation": cat_ways,
    }


def run_demo() -> dict[str, Any]:
    """Run deterministic 36 MiB 12-way LLC contention demonstration."""
    mib = 1024 * 1024
    llc = LLCSpec(size_bytes=36 * mib, ways=12, line_size_bytes=64)
    workers = [
        CacheWorker("kv_attn_decode", 14 * mib, "zipf_hot", access_rate_weight=2.0),
        CacheWorker("weight_stream", 24 * mib, "cyclic_scan", access_rate_weight=1.0),
        CacheWorker("indexer_hash", 10 * mib, "uniform_random", access_rate_weight=1.2),
    ]
    return {
        "mode": "OFFLINE_ANALYTICAL",
        "module_id": MODULE_META["id"],
        **predict_thrash(llc, workers),
    }
