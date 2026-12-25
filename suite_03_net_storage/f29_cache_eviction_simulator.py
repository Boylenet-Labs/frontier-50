"""Idea #29: Content-addressed Garage L2 venv cache eviction simulator.

Compares four byte-bounded cache eviction algorithms on deterministic Zipf + CI
scan-burst content-addressed wheel traces:
- `LRU`
- `LFU` (exact frequency with LRU tie-break)
- `S3-FIFO` (Small 15% FIFO + Main 85% FIFO + Ghost queue, Yang et al. SOSP 2023)
- `W-TinyLFU` (5% Window LRU + Count-Min Sketch + 20%/80% SLRU, Einziger et al. 2017)

Measures object hit rate, byte hit rate, evictions, bytes fetched from origin, and
scan pollution ratio.
"""

from __future__ import annotations

import hashlib
import math
import random
from collections import OrderedDict, deque
from dataclasses import dataclass
from typing import Any, Literal

MODULE_META: dict[str, Any] = {
    "id": "f29_cache_eviction_simulator",
    "name": "Garage L2 Cache Eviction Simulator",
    "category": "storage_caching",
    "summary": (
        "Byte-bounded content-addressed Garage L2 venv cache simulator comparing "
        "LRU, LFU, S3-FIFO, and W-TinyLFU on Zipf + CI scan-burst traces."
    ),
    "status": "VERIFIED",
}

PolicyName = Literal["LRU", "LFU", "S3-FIFO", "W-TinyLFU"]


@dataclass(frozen=True)
class CacheRequest:
    """Content-addressed artifact request."""

    digest: str
    size_bytes: int
    kind: str = "wheel"


def generate_zipf_ci_trace(
    *,
    num_requests: int = 3000,
    unique_hot_items: int = 120,
    zipf_exponent: float = 1.1,
    scan_burst_prob: float = 0.28,
    seed: int = 20261225,
) -> list[CacheRequest]:
    """Generate a deterministic realistic CI/venv wheel trace with one-hit scan bursts."""
    rng = random.Random(seed)
    weights = [1.0 / ((i + 1) ** zipf_exponent) for i in range(unique_hot_items)]
    total_w = sum(weights)
    cdf: list[float] = []
    acc = 0.0
    for w in weights:
        acc += w / total_w
        cdf.append(acc)

    hot_items: list[tuple[str, int]] = []
    for i in range(unique_hot_items):
        dig = hashlib.sha256(f"hot-wheel-{i}".encode()).hexdigest()[:16]
        # Realistic venv wheels: small pure-py (64KB-512KB) to medium native (2MB-8MB)
        size = rng.choice([64, 128, 256, 512, 1024, 2048, 4096, 8192]) * 1024
        hot_items.append((dig, size))

    trace: list[CacheRequest] = []
    scan_counter = 0
    for _ in range(num_requests):
        if rng.random() < scan_burst_prob:
            scan_counter += 1
            dig = hashlib.sha256(f"ephemeral-ci-{scan_counter}".encode()).hexdigest()[:16]
            size = rng.choice([1024, 2048, 4096, 6144]) * 1024
            trace.append(CacheRequest(digest=dig, size_bytes=size, kind="ci_scan"))
        else:
            u = rng.random()
            lo, hi = 0, unique_hot_items - 1
            while lo < hi:
                mid = (lo + hi) // 2
                if cdf[mid] < u:
                    lo = mid + 1
                else:
                    hi = mid
            dig, size = hot_items[lo]
            trace.append(CacheRequest(digest=dig, size_bytes=size, kind="hot_wheel"))
    return trace


class _CountMinSketch:
    """Compact deterministic 4-row Count-Min Sketch with periodic halving (TinyLFU)."""

    def __init__(self, width: int = 512, reset_threshold: int = 4096) -> None:
        self.width = max(32, width)
        self.reset_threshold = max(64, reset_threshold)
        self.rows: list[list[int]] = [[0] * self.width for _ in range(4)]
        self.salts = (b"s0", b"s1", b"s2", b"s3")
        self.ops = 0

    def _indices(self, key: str) -> list[int]:
        raw = key.encode()
        out: list[int] = []
        for s in self.salts:
            h = int.from_bytes(hashlib.blake2b(s + raw, digest_size=4).digest(), "big")
            out.append(h % self.width)
        return out

    def add(self, key: str) -> None:
        for r, idx in enumerate(self._indices(key)):
            self.rows[r][idx] = min(15, self.rows[r][idx] + 1)
        self.ops += 1
        if self.ops >= self.reset_threshold:
            self.ops = 0
            for r in range(4):
                for i in range(self.width):
                    self.rows[r][i] >>= 1

    def estimate(self, key: str) -> int:
        return min(self.rows[r][idx] for r, idx in enumerate(self._indices(key)))


def _simulate_lru(trace: list[CacheRequest], cap_bytes: int) -> dict[str, Any]:
    cache: OrderedDict[str, tuple[int, bool]] = OrderedDict()
    used = 0
    hits = misses = evictions = zero_hit_evictions = 0
    hit_bytes = miss_bytes = 0
    for req in trace:
        if req.size_bytes > cap_bytes:
            misses += 1
            miss_bytes += req.size_bytes
            continue
        if req.digest in cache:
            hits += 1
            hit_bytes += req.size_bytes
            sz, _ = cache[req.digest]
            cache[req.digest] = (sz, True)
            cache.move_to_end(req.digest)
        else:
            misses += 1
            miss_bytes += req.size_bytes
            while used + req.size_bytes > cap_bytes and cache:
                _, (esz, was_hit) = cache.popitem(last=False)
                used -= esz
                evictions += 1
                if not was_hit:
                    zero_hit_evictions += 1
            cache[req.digest] = (req.size_bytes, False)
            used += req.size_bytes
    return _pack_stats("LRU", hits, misses, hit_bytes, miss_bytes, evictions, zero_hit_evictions)


def _simulate_lfu(trace: list[CacheRequest], cap_bytes: int) -> dict[str, Any]:
    cache: dict[str, tuple[int, int, int, bool]] = {}  # key -> (size, freq, last_ts, was_hit)
    used = 0
    hits = misses = evictions = zero_hit_evictions = 0
    hit_bytes = miss_bytes = 0
    ts = 0
    for req in trace:
        ts += 1
        if req.size_bytes > cap_bytes:
            misses += 1
            miss_bytes += req.size_bytes
            continue
        if req.digest in cache:
            hits += 1
            hit_bytes += req.size_bytes
            sz, freq, _, _ = cache[req.digest]
            cache[req.digest] = (sz, freq + 1, ts, True)
        else:
            misses += 1
            miss_bytes += req.size_bytes
            while used + req.size_bytes > cap_bytes and cache:
                victim = min(cache, key=lambda k: (cache[k][1], cache[k][2]))
                esz, _, _, was_hit = cache.pop(victim)
                used -= esz
                evictions += 1
                if not was_hit:
                    zero_hit_evictions += 1
            cache[req.digest] = (req.size_bytes, 1, ts, False)
            used += req.size_bytes
    return _pack_stats("LFU", hits, misses, hit_bytes, miss_bytes, evictions, zero_hit_evictions)


def _simulate_s3fifo(trace: list[CacheRequest], cap_bytes: int) -> dict[str, Any]:
    small_cap = max(0, int(cap_bytes * 0.15))
    main_cap = cap_bytes - small_cap
    ghost_max = 512
    small_q: deque[str] = deque()
    main_q: deque[str] = deque()
    ghost_q: deque[str] = deque()
    ghost_set: set[str] = set()
    # key -> [size, freq(0..3), queue_tag('S'|'M'), was_hit]
    meta: dict[str, list[Any]] = {}
    small_used = 0
    main_used = 0
    hits = misses = evictions = zero_hit_evictions = 0
    hit_bytes = miss_bytes = 0

    def add_ghost(key: str) -> None:
        if key in ghost_set:
            return
        ghost_q.append(key)
        ghost_set.add(key)
        while len(ghost_q) > ghost_max:
            old = ghost_q.popleft()
            ghost_set.discard(old)

    def evict_main() -> None:
        nonlocal main_used, evictions, zero_hit_evictions
        while main_q:
            k = main_q.popleft()
            entry = meta.get(k)
            if entry is None or entry[2] != "M":
                continue
            if entry[1] > 0:
                entry[1] -= 1
                main_q.append(k)
            else:
                main_used -= entry[0]
                if not entry[3]:
                    zero_hit_evictions += 1
                del meta[k]
                evictions += 1
                return

    def evict_small() -> None:
        nonlocal small_used, main_used, evictions, zero_hit_evictions
        while small_q:
            k = small_q.popleft()
            entry = meta.get(k)
            if entry is None or entry[2] != "S":
                continue
            if entry[1] > 0:
                small_used -= entry[0]
                if entry[0] > main_cap:
                    if not entry[3]:
                        zero_hit_evictions += 1
                    del meta[k]
                    evictions += 1
                    return
                while main_used + entry[0] > main_cap and main_q:
                    evict_main()
                entry[1] = 0
                entry[2] = "M"
                main_q.append(k)
                main_used += entry[0]
            else:
                small_used -= entry[0]
                if not entry[3]:
                    zero_hit_evictions += 1
                del meta[k]
                add_ghost(k)
                evictions += 1
                return

    for req in trace:
        if req.size_bytes > cap_bytes:
            misses += 1
            miss_bytes += req.size_bytes
            continue
        if req.digest in meta:
            hits += 1
            hit_bytes += req.size_bytes
            meta[req.digest][1] = min(3, meta[req.digest][1] + 1)
            meta[req.digest][3] = True
            continue

        misses += 1
        miss_bytes += req.size_bytes
        if req.digest in ghost_set or small_cap < req.size_bytes:
            # Promote ghost hits directly into Main and remove from ghost set
            ghost_set.discard(req.digest)
            if req.size_bytes > main_cap:
                continue
            while main_used + req.size_bytes > main_cap and main_q:
                evict_main()
            meta[req.digest] = [req.size_bytes, 0, "M", False]
            main_q.append(req.digest)
            main_used += req.size_bytes
        else:
            while small_used + req.size_bytes > small_cap and small_q:
                evict_small()
            meta[req.digest] = [req.size_bytes, 0, "S", False]
            small_q.append(req.digest)
            small_used += req.size_bytes
    return _pack_stats("S3-FIFO", hits, misses, hit_bytes, miss_bytes, evictions, zero_hit_evictions)


def _simulate_wtinylfu(trace: list[CacheRequest], cap_bytes: int) -> dict[str, Any]:
    window_cap = max(0, int(cap_bytes * 0.05))
    main_cap = cap_bytes - window_cap
    protected_cap = int(main_cap * 0.8)
    probation_cap = main_cap - protected_cap

    window: OrderedDict[str, tuple[int, bool]] = OrderedDict()
    probation: OrderedDict[str, tuple[int, bool]] = OrderedDict()
    protected: OrderedDict[str, tuple[int, bool]] = OrderedDict()
    cms = _CountMinSketch()
    w_used = p_used = pr_used = 0
    hits = misses = evictions = zero_hit_evictions = 0
    hit_bytes = miss_bytes = 0

    def admit_to_probation(cand_key: str, cand_sz: int, cand_hit: bool) -> None:
        nonlocal p_used, pr_used, evictions, zero_hit_evictions
        if cand_sz > main_cap:
            evictions += 1
            if not cand_hit:
                zero_hit_evictions += 1
            return
        while (p_used + pr_used + cand_sz > main_cap or p_used + cand_sz > probation_cap) and (
            probation or (p_used + pr_used + cand_sz > main_cap and protected)
        ):
            if probation:
                vic_key, (vic_sz, vic_hit) = next(iter(probation.items()))
                if cms.estimate(cand_key) >= cms.estimate(vic_key):
                    probation.popitem(last=False)
                    p_used -= vic_sz
                    evictions += 1
                    if not vic_hit:
                        zero_hit_evictions += 1
                else:
                    # Reject newcomer in favor of hotter probation victim
                    evictions += 1
                    if not cand_hit:
                        zero_hit_evictions += 1
                    return
            elif p_used + pr_used + cand_sz > main_cap and protected:
                vic_key, (vic_sz, vic_hit) = next(iter(protected.items()))
                if cms.estimate(cand_key) >= cms.estimate(vic_key):
                    protected.popitem(last=False)
                    pr_used -= vic_sz
                    evictions += 1
                    if not vic_hit:
                        zero_hit_evictions += 1
                else:
                    evictions += 1
                    if not cand_hit:
                        zero_hit_evictions += 1
                    return
            else:
                break
        if p_used + pr_used + cand_sz <= main_cap:
            probation[cand_key] = (cand_sz, cand_hit)
            p_used += cand_sz
        else:
            evictions += 1
            if not cand_hit:
                zero_hit_evictions += 1

    for req in trace:
        cms.add(req.digest)
        if req.size_bytes > cap_bytes:
            misses += 1
            miss_bytes += req.size_bytes
            continue
        if req.digest in window:
            hits += 1
            hit_bytes += req.size_bytes
            sz, _ = window[req.digest]
            window[req.digest] = (sz, True)
            window.move_to_end(req.digest)
            continue
        if req.digest in protected:
            hits += 1
            hit_bytes += req.size_bytes
            sz, _ = protected[req.digest]
            protected[req.digest] = (sz, True)
            protected.move_to_end(req.digest)
            continue
        if req.digest in probation:
            hits += 1
            hit_bytes += req.size_bytes
            sz, _ = probation.pop(req.digest)
            p_used -= sz
            if sz <= protected_cap:
                while pr_used + sz > protected_cap and protected:
                    dem_k, (dem_sz, dem_hit) = protected.popitem(last=False)
                    pr_used -= dem_sz
                    probation[dem_k] = (dem_sz, dem_hit)
                    p_used += dem_sz
                protected[req.digest] = (sz, True)
                pr_used += sz
            else:
                probation[req.digest] = (sz, True)
                p_used += sz
            continue

        misses += 1
        miss_bytes += req.size_bytes
        if req.size_bytes > window_cap:
            admit_to_probation(req.digest, req.size_bytes, False)
        else:
            while w_used + req.size_bytes > window_cap and window:
                ek, (esz, ehit) = window.popitem(last=False)
                w_used -= esz
                admit_to_probation(ek, esz, ehit)
            window[req.digest] = (req.size_bytes, False)
            w_used += req.size_bytes
    return _pack_stats("W-TinyLFU", hits, misses, hit_bytes, miss_bytes, evictions, zero_hit_evictions)


def _pack_stats(
    policy: str,
    hits: int,
    misses: int,
    hit_bytes: int,
    miss_bytes: int,
    evictions: int,
    zero_hit_evictions: int,
) -> dict[str, Any]:
    total_reqs = hits + misses
    total_bytes = hit_bytes + miss_bytes
    return {
        "policy": policy,
        "hits": hits,
        "misses": misses,
        "object_hit_rate": round(hits / total_reqs, 4) if total_reqs else 0.0,
        "byte_hit_rate": round(hit_bytes / total_bytes, 4) if total_bytes else 0.0,
        "bytes_served_from_cache": hit_bytes,
        "bytes_fetched_from_origin": miss_bytes,
        "evictions": evictions,
        "scan_pollution_ratio": (
            round(zero_hit_evictions / evictions, 4) if evictions else 0.0
        ),
    }


def simulate_cache(
    policy: PolicyName,
    trace: list[CacheRequest],
    capacity_bytes: int,
) -> dict[str, Any]:
    """Run one cache eviction policy over a content-addressed trace."""
    if capacity_bytes < 0:
        raise ValueError("capacity_bytes cannot be negative.")
    for req in trace:
        if req.size_bytes <= 0:
            raise ValueError(f"CacheRequest.size_bytes must be positive: {req}")
    if capacity_bytes == 0 or not trace:
        miss_bytes = sum(r.size_bytes for r in trace)
        return _pack_stats(policy, 0, len(trace), 0, miss_bytes, 0, 0)
    if policy == "LRU":
        return _simulate_lru(trace, capacity_bytes)
    if policy == "LFU":
        return _simulate_lfu(trace, capacity_bytes)
    if policy == "S3-FIFO":
        return _simulate_s3fifo(trace, capacity_bytes)
    if policy == "W-TinyLFU":
        return _simulate_wtinylfu(trace, capacity_bytes)
    raise ValueError(f"Unknown cache policy: {policy}")


def run_demo() -> dict[str, Any]:
    """Deterministic offline benchmark comparing LRU, LFU, S3-FIFO, and W-TinyLFU."""
    trace = generate_zipf_ci_trace(num_requests=3000, unique_hot_items=120, scan_burst_prob=0.28)
    capacity_bytes = 64 * 1024 * 1024  # 64 MiB L2 slice
    policies: tuple[PolicyName, ...] = ("LRU", "LFU", "S3-FIFO", "W-TinyLFU")
    results = {p: simulate_cache(p, trace, capacity_bytes) for p in policies}
    best_obj = max(policies, key=lambda p: results[p]["object_hit_rate"])
    best_byte = max(policies, key=lambda p: results[p]["byte_hit_rate"])
    lowest_pollution = min(policies, key=lambda p: results[p]["scan_pollution_ratio"])
    total_mb = round(sum(r.size_bytes for r in trace) / (1024 * 1024), 2)
    return {
        "module_id": MODULE_META["id"],
        "mode": "offline_simulation",
        "offline": True,
        "trace_requests": len(trace),
        "trace_total_mib": total_mb,
        "capacity_mib": round(capacity_bytes / (1024 * 1024), 2),
        "results": results,
        "best_object_hit_policy": best_obj,
        "best_byte_hit_policy": best_byte,
        "lowest_scan_pollution_policy": lowest_pollution,
        "entropy_unique_items": len({r.digest for r in trace}),
        "log2_requests": round(math.log2(len(trace)), 2),
    }
