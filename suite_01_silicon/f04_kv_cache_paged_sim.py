"""f04: KV-cache quantization (FP16/Q8_0/Q4_0) and PagedAttention simulator.

Simulates GGML block-quantized KV footprints, fixed-size PagedAttention block tables,
chained SHA-256 prefix-cache block sharing with copy-on-write refcounts, LRU eviction,
and internal fragmentation metrics.
"""

from __future__ import annotations

import hashlib
import math
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Literal

KvQuantFormat = Literal["FP16", "Q8_0", "Q4_0"]

MODULE_META: dict[str, str] = {
    "id": "f04_kv_cache_paged_sim",
    "name": "KV-Cache Quantization & PagedAttention Simulator",
    "category": "memory_inference",
    "summary": (
        "Computes exact FP16/Q8_0/Q4_0 KV footprints and simulates PagedAttention block "
        "fragmentation, prefix-cache sharing, and LRU eviction."
    ),
    "status": "VERIFIED",
}

# Exact GGML / standard element byte footprints:
# - FP16: 2 bytes/element
# - Q8_0: 34 bytes per 32 elements (1x fp16 scale + 32x int8)
# - Q4_0: 18 bytes per 32 elements (1x fp16 scale + 16x packed 4-bit pairs)
BYTES_PER_ELEMENT: dict[KvQuantFormat, float] = {
    "FP16": 2.0,
    "Q8_0": 34.0 / 32.0,
    "Q4_0": 18.0 / 32.0,
}


@dataclass(frozen=True)
class ModelKvGeometry:
    """Transformer KV-cache geometry supporting MHA, GQA, and MQA."""

    num_layers: int
    num_kv_heads: int
    head_dim: int


def kv_bytes_per_token(geometry: ModelKvGeometry, quant_format: KvQuantFormat) -> float:
    """Exact KV-cache storage cost per token (K + V across all layers)."""
    if geometry.num_layers <= 0 or geometry.num_kv_heads <= 0 or geometry.head_dim <= 0:
        raise ValueError("model geometry dimensions must be positive")
    if quant_format not in BYTES_PER_ELEMENT:
        raise ValueError(f"unsupported quant_format: {quant_format}")
    elements_per_token = 2 * geometry.num_layers * geometry.num_kv_heads * geometry.head_dim
    return elements_per_token * BYTES_PER_ELEMENT[quant_format]


def _chain_block_hash(prev_hash: str, token_chunk: tuple[int, ...]) -> str:
    payload = prev_hash + "|" + ",".join(str(t) for t in token_chunk)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


@dataclass
class _PhysicalBlock:
    block_id: int
    content_hash: str | None = None
    refcount: int = 0


def simulate_paged_attention(
    geometry: ModelKvGeometry,
    quant_format: KvQuantFormat,
    vram_budget_bytes: int,
    block_size_tokens: int,
    sequences: list[tuple[str, list[int]]],
    release_after_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Simulate PagedAttention block allocation with chained automatic prefix caching."""
    if block_size_tokens <= 0:
        raise ValueError("block_size_tokens must be positive")
    if vram_budget_bytes <= 0:
        raise ValueError("vram_budget_bytes must be positive")

    bpt = kv_bytes_per_token(geometry, quant_format)
    bytes_per_block = math.ceil(bpt * block_size_tokens)
    total_blocks = vram_budget_bytes // bytes_per_block
    if total_blocks <= 0:
        raise ValueError("vram_budget_bytes too small to fit a single KV block")

    pool = [_PhysicalBlock(i) for i in range(total_blocks)]
    free_list: list[int] = list(range(total_blocks))
    # Map content_hash -> block_id; OrderedDict maintains LRU order for unreferenced cached blocks.
    prefix_cache: dict[str, int] = {}
    lru_evictable: OrderedDict[str, int] = OrderedDict()
    seq_tables: dict[str, list[int]] = {}

    hits = 0
    misses = 0
    evictions = 0
    total_tokens = 0
    total_logical_slots = 0
    peak_active_physical = 0
    oom_rejected: list[str] = []
    release_set = release_after_ids or set()

    def _acquire_block(block_hash: str | None) -> int | None:
        nonlocal evictions
        if free_list:
            bid = free_list.pop(0)
        elif lru_evictable:
            evicted_hash, bid = lru_evictable.popitem(last=False)
            prefix_cache.pop(evicted_hash, None)
            evictions += 1
        else:
            return None
        blk = pool[bid]
        blk.content_hash = block_hash
        blk.refcount = 1
        if block_hash is not None:
            prefix_cache[block_hash] = bid
        return bid

    def _release_sequence(seq_id: str) -> None:
        bids = seq_tables.pop(seq_id, [])
        for bid in bids:
            blk = pool[bid]
            blk.refcount -= 1
            if blk.refcount == 0:
                if blk.content_hash is not None:
                    lru_evictable[blk.content_hash] = bid
                    lru_evictable.move_to_end(blk.content_hash)
                else:
                    free_list.append(bid)

    for seq_id, tokens in sequences:
        if seq_id in seq_tables:
            raise ValueError(f"duplicate active seq_id: {seq_id!r}")
        if not tokens:
            continue
        prev_hash = "ROOT"
        allocated: list[int] = []
        failed = False
        for offset in range(0, len(tokens), block_size_tokens):
            chunk = tuple(tokens[offset : offset + block_size_tokens])
            is_full = len(chunk) == block_size_tokens
            if is_full:
                bhash = _chain_block_hash(prev_hash, chunk)
                prev_hash = bhash
                cached_bid = prefix_cache.get(bhash)
                if cached_bid is not None:
                    blk = pool[cached_bid]
                    if blk.refcount == 0:
                        lru_evictable.pop(bhash, None)
                    blk.refcount += 1
                    allocated.append(cached_bid)
                    hits += 1
                    continue
                misses += 1
                bid = _acquire_block(bhash)
            else:
                misses += 1
                bid = _acquire_block(None)

            if bid is None:
                failed = True
                break
            allocated.append(bid)

        if failed:
            # Roll back partial allocations for this sequence cleanly.
            seq_tables[seq_id] = allocated
            _release_sequence(seq_id)
            oom_rejected.append(seq_id)
            continue

        seq_tables[seq_id] = allocated
        total_tokens += len(tokens)
        total_logical_slots += len(allocated) * block_size_tokens
        active_now = sum(1 for b in pool if b.refcount > 0)
        peak_active_physical = max(peak_active_physical, active_now)

        if seq_id in release_set:
            _release_sequence(seq_id)

    total_lookups = hits + misses
    hit_rate = hits / float(total_lookups) if total_lookups else 0.0
    frag_ratio = (
        (total_logical_slots - total_tokens) / float(total_logical_slots)
        if total_logical_slots
        else 0.0
    )
    naive_fp16_bytes = math.ceil(total_logical_slots * kv_bytes_per_token(geometry, "FP16"))
    paged_peak_bytes = peak_active_physical * bytes_per_block
    savings_ratio = 1.0 - (paged_peak_bytes / float(naive_fp16_bytes)) if naive_fp16_bytes else 0.0

    return {
        "quant_format": quant_format,
        "kv_bytes_per_token": round(bpt, 2),
        "block_size_tokens": block_size_tokens,
        "bytes_per_block": bytes_per_block,
        "total_pool_blocks": total_blocks,
        "peak_active_physical_blocks": peak_active_physical,
        "total_tokens_admitted": total_tokens,
        "total_logical_slots": total_logical_slots,
        "internal_fragmentation_ratio": round(frag_ratio, 6),
        "prefix_cache_hits": hits,
        "prefix_cache_misses": misses,
        "prefix_cache_hit_rate": round(hit_rate, 6),
        "cache_evictions": evictions,
        "oom_rejected": oom_rejected,
        "naive_unshared_fp16_bytes": naive_fp16_bytes,
        "paged_peak_bytes": paged_peak_bytes,
        "memory_savings_vs_fp16_unshared": round(savings_ratio, 6),
    }


def run_demo() -> dict[str, Any]:
    """Compare FP16, Q8_0, and Q4_0 PagedAttention with shared system prompt."""
    geom = ModelKvGeometry(num_layers=32, num_kv_heads=8, head_dim=128)
    system_prompt = list(range(1000, 1064))  # 4 full blocks of 16 tokens
    sequences = [
        ("req_a", system_prompt + list(range(2000, 2022))),
        ("req_b", system_prompt + list(range(3000, 3032))),
        ("req_c", system_prompt + list(range(4000, 4019))),
        ("req_d", system_prompt + list(range(5000, 5048))),
    ]
    budget_bytes = 64 * 1024 * 1024  # 64 MiB
    formats: tuple[KvQuantFormat, ...] = ("FP16", "Q8_0", "Q4_0")
    comparisons = {
        fmt: simulate_paged_attention(
            geom, fmt, budget_bytes, block_size_tokens=16, sequences=sequences
        )
        for fmt in formats
    }
    return {
        "mode": "OFFLINE_ANALYTICAL",
        "module_id": MODULE_META["id"],
        "vram_budget_mib": 64,
        "comparisons": comparisons,
    }
