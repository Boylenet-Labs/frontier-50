"""Idea #28: vSAN OSA single-actuator 1-stream-per-spindle resync pacer (QD <= 25).

Models single-actuator HDD seek contention, Pollaczek-Khinchine (M/G/1) foreground
latency inflation, and diurnal rebuild ETA across three resync strategies:
- `unpaced_multistream` (violates 1-stream and QD<=25)
- `fixed_1stream_static` (1 stream, fixed resync QD)
- `adaptive_paced_qd25` (strict 1 stream per spindle, dynamic QD budget enforcing QD<=25)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

MODULE_META: dict[str, Any] = {
    "id": "f28_vsan_spindle_qd_pacer",
    "name": "vSAN Spindle QD Pacer",
    "category": "storage_performance",
    "summary": (
        "Enforces 1-stream-per-spindle and QD <= 25 for vSAN OSA HDD resyncs while "
        "modeling rebuild ETA vs Pollaczek-Khinchine foreground IOPS latency inflation."
    ),
    "status": "VERIFIED",
}

PacerPolicy = Literal["unpaced_multistream", "fixed_1stream_static", "adaptive_paced_qd25"]
MAX_SPINDLE_QD = 25


@dataclass(frozen=True)
class SpindleSpec:
    """Single-actuator HDD spindle physical characteristics."""

    rpm: int = 7200
    avg_seek_ms: float = 8.5
    sequential_bw_mbs: float = 180.0
    resync_block_mb: float = 1.0  # sequential resync chunk size
    fg_io_size_kb: float = 8.0
    max_qd: int = MAX_SPINDLE_QD

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if isinstance(self.rpm, bool) or self.rpm <= 0:
            raise ValueError("spec.rpm must be positive.")
        if not math.isfinite(self.avg_seek_ms) or self.avg_seek_ms < 0.0:
            raise ValueError("spec.avg_seek_ms must be finite and non-negative.")
        if not math.isfinite(self.sequential_bw_mbs) or self.sequential_bw_mbs <= 0.0:
            raise ValueError("spec.sequential_bw_mbs must be finite and positive.")
        if not math.isfinite(self.resync_block_mb) or self.resync_block_mb <= 0.0:
            raise ValueError("spec.resync_block_mb must be finite and positive.")
        if not math.isfinite(self.fg_io_size_kb) or self.fg_io_size_kb <= 0.0:
            raise ValueError("spec.fg_io_size_kb must be finite and positive.")
        if isinstance(self.max_qd, bool) or self.max_qd < 1:
            raise ValueError("spec.max_qd must be positive.")

    @property
    def avg_rotational_ms(self) -> float:
        return 30000.0 / self.rpm  # half rotation in ms

    @property
    def base_fg_service_ms(self) -> float:
        xfer_ms = (self.fg_io_size_kb / 1024.0) / self.sequential_bw_mbs * 1000.0
        return self.avg_seek_ms + self.avg_rotational_ms + xfer_ms


def _mg1_mean_latency_ms(arrival_iops: float, service_ms: float, cv_squared: float) -> float:
    """Pollaczek-Khinchine mean response time in ms for M/G/1 queue."""
    if (
        not math.isfinite(arrival_iops)
        or not math.isfinite(service_ms)
        or not math.isfinite(cv_squared)
        or service_ms < 0.0
        or cv_squared < 0.0
    ):
        raise ValueError("M/G/1 queue inputs must be finite and non-negative.")
    if arrival_iops <= 0:
        return service_ms
    # Capped saturation estimate to reflect queueing collapse
    rho = min(0.98, arrival_iops * (service_ms / 1000.0))
    waiting_ms = (rho / (1.0 - rho)) * ((1.0 + cv_squared) / 2.0) * service_ms
    return service_ms + waiting_ms


def compute_resync_step(
    policy: PacerPolicy,
    spec: SpindleSpec,
    fg_iops: float,
    *,
    static_resync_qd: int = 8,
    unpaced_streams: int = 4,
    unpaced_resync_qd: int = 28,
) -> dict[str, Any]:
    """Compute one hour's instantaneous spindle QD, throughput, and latency metrics."""
    spec.validate()
    if not math.isfinite(fg_iops) or fg_iops < 0.0:
        raise ValueError("fg_iops must be finite and non-negative.")
    if static_resync_qd < 0 or unpaced_streams < 1 or unpaced_resync_qd < 0:
        raise ValueError("resync queue depth and stream counts must be valid.")

    fg_base_ms = spec.base_fg_service_ms
    fg_util = fg_iops * (fg_base_ms / 1000.0)
    fg_qd_est = max(0, math.ceil(fg_util))

    if policy == "unpaced_multistream":
        streams = max(2, unpaced_streams)
        resync_qd = unpaced_resync_qd
    elif policy == "fixed_1stream_static":
        streams = 1
        resync_qd = static_resync_qd
    elif policy == "adaptive_paced_qd25":
        streams = 1
        headroom = max(0, spec.max_qd - fg_qd_est)
        # Yield resync completely during foreground saturation bursts
        if fg_util >= 0.85 or headroom == 0:
            resync_qd = 0
        elif fg_iops >= 55.0:
            resync_qd = min(headroom, 1)
        elif fg_iops >= 35.0:
            resync_qd = min(headroom, 4)
        else:
            resync_qd = min(headroom, 16)
    else:
        raise ValueError(f"Unknown pacer policy: {policy}")

    total_qd = fg_qd_est + resync_qd

    # Actuator thrashing penalty: extra concurrent streams force seek per chunk!
    extra_stream_penalty_ms = (streams - 1) * (spec.avg_seek_ms + spec.avg_rotational_ms)
    chunk_xfer_ms = (spec.resync_block_mb / spec.sequential_bw_mbs) * 1000.0
    # Effective resync throughput slows when contending with foreground seeks & multi-stream seeks
    fg_busy_frac = min(0.85, fg_iops * (fg_base_ms / 1000.0))
    resync_bw_capacity = spec.sequential_bw_mbs * (1.0 - fg_busy_frac * 0.85)
    stream_efficiency = chunk_xfer_ms / (chunk_xfer_ms + extra_stream_penalty_ms)
    qd_ramp = 0.0 if resync_qd == 0 else min(1.0, 0.35 + 0.65 * (resync_qd / 12.0))
    resync_bw_mbs = max(0.0, resync_bw_capacity * stream_efficiency * qd_ramp)

    # Foreground latency inflation from interleaved resync chunks & extra seeks
    resync_iops = resync_bw_mbs / max(0.1, spec.resync_block_mb)
    fg_inflated_service_ms = fg_base_ms + (
        0.0 if resync_qd == 0 else (resync_iops * 0.045) * (chunk_xfer_ms + 0.6 * extra_stream_penalty_ms)
    )
    if total_qd > spec.max_qd:
        # Beyond spindle QD ceiling, queue wait variance jumps nonlinearly
        fg_inflated_service_ms *= 1.0 + 0.08 * (total_qd - spec.max_qd)

    base_lat_ms = _mg1_mean_latency_ms(fg_iops, fg_base_ms, cv_squared=1.2)
    cv_sq = 1.2 + 0.25 * (streams - 1) + (0.15 if total_qd > spec.max_qd else 0.0)
    inflated_lat_ms = _mg1_mean_latency_ms(fg_iops, fg_inflated_service_ms, cv_squared=cv_sq)
    inflation_ratio = inflated_lat_ms / max(0.001, base_lat_ms)

    return {
        "streams": streams,
        "fg_qd": fg_qd_est,
        "resync_qd": resync_qd,
        "total_qd": total_qd,
        "qd_ceiling_violated": total_qd > spec.max_qd,
        "stream_invariant_violated": streams != 1,
        "resync_bw_mbs": round(resync_bw_mbs, 2),
        "fg_base_latency_ms": round(base_lat_ms, 2),
        "fg_latency_ms": round(inflated_lat_ms, 2),
        "latency_inflation_ratio": round(inflation_ratio, 3),
    }


def simulate_rebuild(
    policy: PacerPolicy,
    *,
    rebuild_gb: float = 1800.0,
    spec: SpindleSpec | None = None,
    hourly_fg_iops: tuple[float, ...] = (
        12, 10, 8, 8, 10, 18, 35, 52, 60, 58, 55, 48,
        50, 56, 62, 58, 45, 38, 30, 26, 22, 18, 15, 13,
    ),
    max_hours: int = 168,
) -> dict[str, Any]:
    """Simulate a full HDD resync over a repeating 24-hour foreground IOPS profile."""
    if not math.isfinite(rebuild_gb) or rebuild_gb <= 0.0:
        raise ValueError("rebuild_gb must be finite and positive.")
    if not hourly_fg_iops:
        raise ValueError("hourly_fg_iops profile cannot be empty.")
    if any(not math.isfinite(v) or v < 0.0 for v in hourly_fg_iops):
        raise ValueError("hourly_fg_iops entries must be finite and non-negative.")
    if max_hours <= 0:
        raise ValueError("max_hours must be positive.")
    sp = spec if spec is not None else SpindleSpec()
    sp.validate()
    remaining_mb = rebuild_gb * 1024.0
    hour = 0
    eta_hours: float | None = None
    max_qd_seen = 0
    qd_violations = 0
    stream_violations = 0
    max_fg_latency_ms = 0.0
    lat_ratios: list[float] = []
    bw_samples: list[float] = []

    while remaining_mb > 0.0 and hour < max_hours:
        fg_iops = hourly_fg_iops[hour % len(hourly_fg_iops)]
        step = compute_resync_step(policy, sp, fg_iops)
        moved_mb = step["resync_bw_mbs"] * 3600.0
        if moved_mb >= remaining_mb and step["resync_bw_mbs"] > 0:
            frac = remaining_mb / moved_mb
            eta_hours = round(hour + frac, 2)
            remaining_mb = 0.0
        else:
            remaining_mb -= moved_mb
            eta_hours = float(hour + 1)
        max_qd_seen = max(max_qd_seen, step["total_qd"])
        if step["qd_ceiling_violated"]:
            qd_violations += 1
        if step["stream_invariant_violated"]:
            stream_violations += 1
        max_fg_latency_ms = max(max_fg_latency_ms, step["fg_latency_ms"])
        lat_ratios.append(step["latency_inflation_ratio"])
        bw_samples.append(step["resync_bw_mbs"])
        hour += 1
        if remaining_mb == 0.0:
            break

    completed = remaining_mb == 0.0
    return {
        "policy": policy,
        "completed": completed,
        "rebuild_eta_hours": eta_hours if completed else None,
        "avg_resync_bw_mbs": round(sum(bw_samples) / len(bw_samples), 2) if bw_samples else 0.0,
        "max_qd_seen": max_qd_seen,
        "qd_ceiling": sp.max_qd,
        "qd_violation_hours": qd_violations,
        "stream_violation_hours": stream_violations,
        "max_fg_latency_ms": round(max_fg_latency_ms, 2),
        "mean_latency_inflation_ratio": (
            round(sum(lat_ratios) / len(lat_ratios), 3) if lat_ratios else 1.0
        ),
        "invariant_compliant": qd_violations == 0 and stream_violations == 0,
    }


def run_demo() -> dict[str, Any]:
    """Deterministic offline comparison of vSAN OSA resync pacing policies."""
    policies: tuple[PacerPolicy, ...] = (
        "unpaced_multistream",
        "fixed_1stream_static",
        "adaptive_paced_qd25",
    )
    results = {p: simulate_rebuild(p, rebuild_gb=1800.0) for p in policies}
    return {
        "module_id": MODULE_META["id"],
        "mode": "offline_simulation",
        "offline": True,
        "rebuild_gb": 1800.0,
        "policies": results,
        "recommended_policy": "adaptive_paced_qd25",
    }
