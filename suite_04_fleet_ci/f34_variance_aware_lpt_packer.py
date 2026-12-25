"""Idea #34: Variance-aware mean+lambda*sigma LPT CI shard bin-packer.

Packs CI tests onto K shards to minimize risk-adjusted tail makespan (p95/p99)
while enforcing exact bijection (zero missing or duplicate tests). Compares
risk-aware LPT (+ local search refinement) against naive mean-only LPT via both
analytic independent-variance tail bounds and seeded Monte Carlo simulation.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any

MODULE_META: dict[str, Any] = {
    "id": "f34_variance_aware_lpt_packer",
    "name": "Variance-Aware LPT CI Shard Bin-Packer",
    "category": "Distributed Agent Fleet & Governance",
    "summary": (
        "Risk-adjusted mean+lambda*sigma LPT shard packer with variance-aware "
        "local-search refinement minimizing p95/p99 tail makespan with verified "
        "zero missing tests."
    ),
    "status": "VERIFIED",
}

_Z_95 = 1.6448536269514722
_Z_99 = 2.3263478740408408


@dataclass(frozen=True)
class TestTiming:
    """Estimated runtime distribution for a single CI test."""

    test_id: str
    mean_s: float
    std_s: float

    @classmethod
    def from_samples(cls, test_id: str, samples: list[float]) -> TestTiming:
        if not samples:
            raise ValueError(f"Test {test_id} has no timing samples")
        if any(s < 0.0 or not math.isfinite(s) for s in samples):
            raise ValueError(f"Test {test_id} contains invalid runtime sample")
        mean_v = sum(samples) / len(samples)
        if len(samples) < 2:
            return cls(test_id=test_id, mean_s=mean_v, std_s=0.0)
        var_v = sum((s - mean_v) ** 2 for s in samples) / (len(samples) - 1)
        return cls(test_id=test_id, mean_s=mean_v, std_s=math.sqrt(var_v))


def _shard_tail_makespan(
    shards: list[list[TestTiming]],
    z: float = _Z_95,
) -> float:
    worst = 0.0
    for shard in shards:
        mu = sum(t.mean_s for t in shard)
        var = sum(t.std_s**2 for t in shard)
        bound = mu + z * math.sqrt(var)
        worst = max(worst, bound)
    return worst


def verify_partition(tests: list[TestTiming], shards: list[list[TestTiming]]) -> dict[str, Any]:
    """Verify exact bijection: zero missing, zero duplicate tests."""
    expected = [t.test_id for t in tests]
    expected_set = set(expected)
    if len(expected_set) != len(expected):
        raise ValueError("Input tests contain duplicate test_ids")

    seen: list[str] = []
    for shard in shards:
        for item in shard:
            seen.append(item.test_id)
    seen_set = set(seen)
    missing = sorted(expected_set - seen_set)
    extra = sorted(seen_set - expected_set)
    duplicates = len(seen) - len(seen_set)
    ok = (not missing) and (not extra) and (duplicates == 0)
    return {
        "valid": ok,
        "expected_count": len(expected),
        "packed_count": len(seen),
        "missing": missing,
        "extra": extra,
        "duplicate_count": duplicates,
    }


def _refine_shards(
    shards: list[list[TestTiming]],
    z: float,
    max_iters: int = 50,
) -> None:
    """Apply deterministic 1-move and 1-swap local search minimizing analytic tail makespan."""
    def _bound(items: list[TestTiming]) -> float:
        return sum(t.mean_s for t in items) + z * math.sqrt(sum(t.std_s**2 for t in items))

    for _ in range(max_iters):
        shard_loads = [_bound(s) for s in shards]
        current = max(shard_loads)
        heaviest_idx = max(range(len(shards)), key=lambda i: (shard_loads[i], -i))

        best_move: tuple[float, int, int, int | None] | None = None
        for item_idx, item in enumerate(shards[heaviest_idx]):
            for dst_idx in range(len(shards)):
                if dst_idx == heaviest_idx:
                    continue
                other_max = max(
                    (
                        shard_loads[i]
                        for i in range(len(shards))
                        if i not in (heaviest_idx, dst_idx)
                    ),
                    default=0.0,
                )
                # 1-move candidate.
                src_after = [t for idx, t in enumerate(shards[heaviest_idx]) if idx != item_idx]
                dst_after = [*shards[dst_idx], item]
                new_worst = max(_bound(src_after), _bound(dst_after), other_max)
                if new_worst < current - 1e-9:
                    move_candidate: tuple[float, int, int, int | None] = (
                        new_worst,
                        item_idx,
                        dst_idx,
                        None,
                    )
                    if best_move is None or move_candidate[0] < best_move[0]:
                        best_move = move_candidate
                # 1-for-1 swap candidate.
                for dst_item_idx, dst_item in enumerate(shards[dst_idx]):
                    src_swapped = [*src_after, dst_item]
                    dst_swapped = [
                        item if idx == dst_item_idx else t
                        for idx, t in enumerate(shards[dst_idx])
                    ]
                    swap_worst = max(_bound(src_swapped), _bound(dst_swapped), other_max)
                    if swap_worst < current - 1e-9:
                        swap_candidate: tuple[float, int, int, int | None] = (
                            swap_worst,
                            item_idx,
                            dst_idx,
                            dst_item_idx,
                        )
                        if best_move is None or swap_candidate[0] < best_move[0]:
                            best_move = swap_candidate

        if best_move is None:
            break
        _, best_item_idx, best_dst_idx, best_dst_item_idx = best_move
        if best_dst_item_idx is None:
            moved = shards[heaviest_idx].pop(best_item_idx)
            shards[best_dst_idx].append(moved)
        else:
            shards[heaviest_idx][best_item_idx], shards[best_dst_idx][best_dst_item_idx] = (
                shards[best_dst_idx][best_dst_item_idx],
                shards[heaviest_idx][best_item_idx],
            )


def pack_shards(
    tests: list[TestTiming],
    num_shards: int,
    *,
    risk_lambda: float = 1.645,
    refine: bool = True,
) -> list[list[TestTiming]]:
    """Pack tests using risk-adjusted mean + lambda * sigma LPT scheduling."""
    if num_shards <= 0:
        raise ValueError("num_shards must be >= 1")
    if risk_lambda < 0.0 or not math.isfinite(risk_lambda):
        raise ValueError("risk_lambda must be finite and non-negative")
    for t in tests:
        if t.mean_s < 0.0 or t.std_s < 0.0 or not math.isfinite(t.mean_s) or not math.isfinite(t.std_s):
            raise ValueError(f"Invalid timing for test {t.test_id}")
    if len({t.test_id for t in tests}) != len(tests):
        raise ValueError("Duplicate test_id detected")

    ordered = sorted(
        tests,
        key=lambda t: (-(t.mean_s + risk_lambda * t.std_s), -t.std_s, t.test_id),
    )
    shards: list[list[TestTiming]] = [[] for _ in range(num_shards)]
    weights = [0.0] * num_shards

    for item in ordered:
        eff_weight = item.mean_s + risk_lambda * item.std_s
        target = min(range(num_shards), key=lambda i: (weights[i], i))
        shards[target].append(item)
        weights[target] += eff_weight

    if refine and num_shards > 1 and len(tests) > 1:
        _refine_shards(shards, z=max(risk_lambda, _Z_95))

    return shards


def simulate_makespan_percentiles(
    shards: list[list[TestTiming]],
    *,
    trials: int = 1000,
    seed: int = 20261225,
) -> dict[str, float]:
    """Run deterministic Monte Carlo using clamped-normal per-test draws."""
    if trials <= 0:
        raise ValueError("trials must be positive")
    rng = random.Random(seed)
    makespans: list[float] = []
    for _ in range(trials):
        worst = 0.0
        for shard in shards:
            total = 0.0
            for t in shard:
                draw = rng.gauss(t.mean_s, t.std_s) if t.std_s > 0 else t.mean_s
                total += max(0.0, draw)
            worst = max(worst, total)
        makespans.append(worst)
    makespans.sort()

    def _pct(q: float) -> float:
        idx = min(len(makespans) - 1, max(0, math.ceil(q * len(makespans)) - 1))
        return round(makespans[idx], 3)

    return {
        "p50_s": _pct(0.50),
        "p95_s": _pct(0.95),
        "p99_s": _pct(0.99),
        "mean_s": round(sum(makespans) / len(makespans), 3),
        "analytic_p95_s": round(_shard_tail_makespan(shards, z=_Z_95), 3),
        "analytic_p99_s": round(_shard_tail_makespan(shards, z=_Z_99), 3),
    }


def run_demo() -> dict[str, Any]:
    """Compare variance-aware LPT vs naive mean-only LPT on skewed CI tests."""
    tests = [
        TestTiming("test_det_auth_matrix", mean_s=20.0, std_s=0.4),
        TestTiming("test_det_schema_suite", mean_s=19.8, std_s=0.3),
        TestTiming("test_det_billing_core", mean_s=19.6, std_s=0.5),
        TestTiming("test_e2e_cluster_failover", mean_s=15.0, std_s=12.0),
        TestTiming("test_e2e_storage_resync", mean_s=14.8, std_s=11.5),
        TestTiming("test_e2e_upgrade_canary", mean_s=14.6, std_s=11.0),
        TestTiming("test_int_scheduler", mean_s=12.0, std_s=9.0),
        TestTiming("test_int_bus_replay", mean_s=11.8, std_s=8.5),
        TestTiming("test_det_indexer", mean_s=12.5, std_s=0.4),
        TestTiming("test_det_metrics", mean_s=12.4, std_s=0.3),
        TestTiming("test_unit_parser", mean_s=6.0, std_s=0.2),
        TestTiming("test_unit_matcher", mean_s=5.8, std_s=0.2),
    ]
    naive = pack_shards(tests, num_shards=3, risk_lambda=0.0, refine=False)
    aware = pack_shards(tests, num_shards=3, risk_lambda=1.645, refine=True)

    naive_sim = simulate_makespan_percentiles(naive, trials=4000, seed=42)
    aware_sim = simulate_makespan_percentiles(aware, trials=4000, seed=42)
    return {
        "module": MODULE_META["id"],
        "offline": True,
        "mode": "OFFLINE_SYNTHETIC",
        "num_shards": 3,
        "verification": verify_partition(tests, aware),
        "naive_mean_only": naive_sim,
        "variance_aware_lpt": aware_sim,
        "p95_delta_s": round(naive_sim["p95_s"] - aware_sim["p95_s"], 3),
        "p99_delta_s": round(naive_sim["p99_s"] - aware_sim["p99_s"], 3),
        "shards": [[t.test_id for t in shard] for shard in aware],
    }
