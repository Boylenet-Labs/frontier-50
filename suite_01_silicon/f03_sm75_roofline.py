"""f03: Turing SM75 (Tesla T4) Tensor Core / CUDA occupancy and roofline analyzer.

Models exact SM 7.5 register/shared-memory/thread/block occupancy limiters and
arithmetic-intensity rooflines across FP32, FP16, INT8, and Q4_K_M workloads.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

PrecisionMode = Literal["FP32", "FP16", "INT8", "Q4_K_M"]

MODULE_META: dict[str, str] = {
    "id": "f03_sm75_roofline",
    "name": "Turing SM75 (T4) Occupancy & Roofline Analyzer",
    "category": "gpu_microarchitecture",
    "summary": (
        "Computes exact Turing SM75 occupancy limits (registers, shared memory, warps, blocks) "
        "and roofline throughput across FP32, FP16, INT8, and Q4_K_M."
    ),
    "status": "VERIFIED",
}

# Public NVIDIA Tesla T4 (Turing TU104 / SM 7.5) specifications.
SM75_SM_COUNT = 40
SM75_MAX_THREADS_PER_SM = 1024
SM75_WARP_SIZE = 32
SM75_MAX_WARPS_PER_SM = SM75_MAX_THREADS_PER_SM // SM75_WARP_SIZE  # 32
SM75_MAX_BLOCKS_PER_SM = 16
SM75_SUBPARTITIONS_PER_SM = 4
SM75_REGS_PER_SM = 65536
SM75_REGS_PER_SUBPARTITION = SM75_REGS_PER_SM // SM75_SUBPARTITIONS_PER_SM  # 16384
SM75_REG_ALLOC_UNIT_PER_WARP = 256
SM75_MAX_SHMEM_PER_SM_BYTES = 65536
SM75_SHMEM_ALLOC_UNIT_BYTES = 256
T4_PEAK_BW_GBPS = 320.0

# Peak compute in GOP/s or GFLOP/s (T4 70W datasheet figures).
# Q4_K_M stores ~4.85 bits/weight on average and dequantizes to FP16 on Turing.
PEAK_THROUGHPUT_GOPS: dict[PrecisionMode, float] = {
    "FP32": 8_100.0,
    "FP16": 65_000.0,
    "INT8": 130_000.0,
    "Q4_K_M": 65_000.0,
}

WEIGHT_BYTES_PER_PARAM: dict[PrecisionMode, float] = {
    "FP32": 4.0,
    "FP16": 2.0,
    "INT8": 1.0,
    "Q4_K_M": 4.85 / 8.0,  # ~0.60625 bytes/weight effective average for Q4_K_M mix
}


@dataclass(frozen=True)
class KernelLaunchConfig:
    """CUDA kernel launch resource footprint on SM75."""

    threads_per_block: int
    regs_per_thread: int
    shared_mem_per_block_bytes: int = 0
    shmem_carveout_bytes: int = SM75_MAX_SHMEM_PER_SM_BYTES


def _round_up(value: int, unit: int) -> int:
    return ((value + unit - 1) // unit) * unit


def compute_sm75_occupancy(config: KernelLaunchConfig) -> dict[str, Any]:
    """Calculate exact theoretical SM75 occupancy and active-block limiter."""
    if not 1 <= config.threads_per_block <= SM75_MAX_THREADS_PER_SM:
        raise ValueError(f"threads_per_block must be in [1, {SM75_MAX_THREADS_PER_SM}]")
    if not 0 <= config.regs_per_thread <= 255:
        raise ValueError("regs_per_thread must be in [0, 255]")
    if config.shared_mem_per_block_bytes < 0:
        raise ValueError("shared_mem_per_block_bytes must be non-negative")
    if not 0 <= config.shmem_carveout_bytes <= SM75_MAX_SHMEM_PER_SM_BYTES:
        raise ValueError(f"shmem_carveout_bytes must be in [0, {SM75_MAX_SHMEM_PER_SM_BYTES}]")

    warps_per_block = math.ceil(config.threads_per_block / SM75_WARP_SIZE)
    aligned_threads = warps_per_block * SM75_WARP_SIZE

    blocks_by_threads = SM75_MAX_THREADS_PER_SM // aligned_threads
    blocks_by_blocks = SM75_MAX_BLOCKS_PER_SM

    if config.regs_per_thread == 0:
        blocks_by_regs = SM75_MAX_BLOCKS_PER_SM
        regs_per_warp = 0
    else:
        regs_per_warp = _round_up(
            config.regs_per_thread * SM75_WARP_SIZE, SM75_REG_ALLOC_UNIT_PER_WARP
        )
        max_warps_per_subpart = SM75_REGS_PER_SUBPARTITION // regs_per_warp
        max_warps_from_regs = max_warps_per_subpart * SM75_SUBPARTITIONS_PER_SM
        blocks_by_regs = max_warps_from_regs // warps_per_block

    if config.shared_mem_per_block_bytes == 0:
        blocks_by_shmem = SM75_MAX_BLOCKS_PER_SM
        aligned_shmem = 0
    else:
        aligned_shmem = _round_up(config.shared_mem_per_block_bytes, SM75_SHMEM_ALLOC_UNIT_BYTES)
        blocks_by_shmem = config.shmem_carveout_bytes // aligned_shmem

    limits = {
        "threads": blocks_by_threads,
        "blocks": blocks_by_blocks,
        "registers": blocks_by_regs,
        "shared_memory": blocks_by_shmem,
    }
    active_blocks = min(limits.values())
    active_warps = active_blocks * warps_per_block
    occupancy = active_warps / float(SM75_MAX_WARPS_PER_SM)
    limiters = sorted(k for k, v in limits.items() if v == active_blocks)

    return {
        "warps_per_block": warps_per_block,
        "regs_per_warp_aligned": regs_per_warp,
        "shmem_per_block_aligned_bytes": aligned_shmem,
        "blocks_limit": limits,
        "active_blocks_per_sm": active_blocks,
        "active_warps_per_sm": active_warps,
        "max_warps_per_sm": SM75_MAX_WARPS_PER_SM,
        "occupancy": round(occupancy, 6),
        "limiting_factors": limiters,
        "primary_limiter": limiters[0],
        "launchable": active_blocks > 0,
    }


def analyze_roofline(
    precision: PrecisionMode,
    arithmetic_intensity: float,
    dequant_efficiency: float = 1.0,
    peak_bw_gbps: float = T4_PEAK_BW_GBPS,
) -> dict[str, Any]:
    """Evaluate SM75 roofline bound for a given precision and arithmetic intensity."""
    if precision not in PEAK_THROUGHPUT_GOPS:
        raise ValueError(f"unsupported precision: {precision}")
    if not math.isfinite(arithmetic_intensity) or arithmetic_intensity < 0.0:
        raise ValueError("arithmetic_intensity must be finite and non-negative")
    if not math.isfinite(dequant_efficiency) or not 0.0 < dequant_efficiency <= 1.0:
        raise ValueError("dequant_efficiency must be finite and in (0, 1]")
    if not math.isfinite(peak_bw_gbps) or peak_bw_gbps <= 0.0:
        raise ValueError("peak_bw_gbps must be finite and positive")

    raw_peak_gops = PEAK_THROUGHPUT_GOPS[precision]
    eff_peak_gops = raw_peak_gops * (dequant_efficiency if precision == "Q4_K_M" else 1.0)
    ridge_point = eff_peak_gops / peak_bw_gbps
    bw_bound_gops = arithmetic_intensity * peak_bw_gbps
    achieved_gops = min(eff_peak_gops, bw_bound_gops)

    rel_diff = abs(bw_bound_gops - eff_peak_gops) / max(eff_peak_gops, 1e-12)
    if rel_diff <= 0.01:
        regime = "balanced"
    elif bw_bound_gops < eff_peak_gops:
        regime = "memory_bound"
    else:
        regime = "compute_bound"

    return {
        "precision": precision,
        "arithmetic_intensity_ops_per_byte": round(arithmetic_intensity, 4),
        "peak_compute_gops": round(eff_peak_gops, 3),
        "peak_bw_gbps": round(peak_bw_gbps, 3),
        "ridge_point_ops_per_byte": round(ridge_point, 4),
        "bw_bound_gops": round(bw_bound_gops, 3),
        "achieved_gops": round(achieved_gops, 3),
        "compute_utilization": round(achieved_gops / eff_peak_gops, 6),
        "bw_utilization": round(min(1.0, achieved_gops / max(bw_bound_gops, 1e-12)) if bw_bound_gops > 0 else 0.0, 6),
        "regime": regime,
    }


def linear_layer_arithmetic_intensity(
    batch_tokens: int,
    in_features: int,
    out_features: int,
    precision: PrecisionMode,
    activation_bytes: float = 2.0,
) -> float:
    """Exact AI = 2*B*M*K / (bytes_weights + bytes_in + bytes_out) for a linear projection."""
    if precision not in WEIGHT_BYTES_PER_PARAM:
        raise ValueError(f"unsupported precision: {precision}")
    if batch_tokens <= 0 or in_features <= 0 or out_features <= 0:
        raise ValueError("matrix dimensions must be positive")
    if not math.isfinite(activation_bytes) or activation_bytes <= 0.0:
        raise ValueError("activation_bytes must be finite and positive")
    w_bytes = in_features * out_features * WEIGHT_BYTES_PER_PARAM[precision]
    io_bytes = batch_tokens * (in_features + out_features) * activation_bytes
    ops = 2.0 * batch_tokens * in_features * out_features
    return ops / (w_bytes + io_bytes)


def run_demo() -> dict[str, Any]:
    """Run deterministic SM75 occupancy and FP16/INT8/Q4_K_M roofline demo."""
    occ_balanced = compute_sm75_occupancy(
        KernelLaunchConfig(threads_per_block=256, regs_per_thread=64, shared_mem_per_block_bytes=16384)
    )
    occ_reg_limited = compute_sm75_occupancy(
        KernelLaunchConfig(threads_per_block=256, regs_per_thread=96, shared_mem_per_block_bytes=8192)
    )
    occ_shmem_limited = compute_sm75_occupancy(
        KernelLaunchConfig(threads_per_block=256, regs_per_thread=32, shared_mem_per_block_bytes=32768)
    )

    rooflines = []
    for prec in ("FP16", "INT8", "Q4_K_M"):
        for batch in (1, 32, 256):
            ai = linear_layer_arithmetic_intensity(
                batch_tokens=batch, in_features=4096, out_features=4096, precision=prec
            )
            eff = 0.72 if prec == "Q4_K_M" else 1.0
            entry = analyze_roofline(prec, ai, dequant_efficiency=eff)
            entry["batch_tokens"] = batch
            rooflines.append(entry)

    return {
        "mode": "OFFLINE_ANALYTICAL",
        "module_id": MODULE_META["id"],
        "gpu_arch": "Turing SM75 (Tesla T4)",
        "sm_count": SM75_SM_COUNT,
        "peak_bw_gbps": T4_PEAK_BW_GBPS,
        "occupancy_profiles": {
            "balanced_256t_64r_16k": occ_balanced,
            "reg_limited_256t_96r_8k": occ_reg_limited,
            "shmem_limited_256t_32r_32k": occ_shmem_limited,
        },
        "rooflines": rooflines,
    }
