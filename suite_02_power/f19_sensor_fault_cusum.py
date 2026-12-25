"""F19: CUSUM + flatline-entropy + physical-bounds sensor fault detector.

Pure Python stdlib, offline diagnostics only. Automatically flags:
  - Non-finite readings (NaN/Inf/None) and empty sensor streams
  - Physical-bounds faults (e.g., negative sub-ambient inlet thermistor failure)
  - Stuck flatlines (e.g., constant repeated reading) and low Shannon entropy
  - Abrupt slew-rate spikes
  - Two-sided Page's CUSUM drift alerts
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from typing import Any

MODULE_META: dict[str, Any] = {
    "id": "f19_sensor_fault_cusum",
    "idea_number": 19,
    "name": "CUSUM + Flatline-Entropy + Bounds Sensor Fault Detector",
    "category": "sensor_integrity",
    "summary": (
        "Detects out-of-bounds thermistors, stuck flatlines, "
        "low-entropy freezeouts, slew spikes, and gradual CUSUM drift."
    ),
    "status": "VERIFIED",
    "offline": True,
}


def shannon_entropy_bits(values: Sequence[float], *, decimals: int = 3) -> float:
    """Compute quantized Shannon entropy (bits) of finite numeric samples."""
    if not values:
        return 0.0
    buckets = [round(v, decimals) for v in values]
    counts = Counter(buckets)
    total = len(buckets)
    entropy = 0.0
    for count in counts.values():
        p = count / total
        if p > 0.0:
            entropy -= p * math.log2(p)
    return max(0.0, entropy)


def analyze_sensor(
    sensor_id: str,
    readings: Sequence[float | None],
    *,
    min_bound: float = 5.0,
    max_bound: float = 95.0,
    flatline_window: int = 10,
    flatline_tol: float = 1e-4,
    entropy_min_bits: float = 0.65,
    entropy_decimals: int = 2,
    baseline_mu: float | None = None,
    baseline_sigma: float | None = None,
    baseline_samples: int = 15,
    sigma_floor: float = 0.25,
    cusum_k: float = 0.5,
    cusum_h: float = 5.0,
    max_slew_per_step: float | None = 12.0,
) -> dict[str, Any]:
    """Run bounds, flatline/entropy, slew-rate, and two-sided CUSUM checks."""
    if not sensor_id:
        raise ValueError("sensor_id must be non-empty")
    if not math.isfinite(min_bound) or not math.isfinite(max_bound) or min_bound >= max_bound:
        raise ValueError("min_bound and max_bound must be finite with min_bound < max_bound")
    if flatline_window < 2:
        raise ValueError("flatline_window must be >= 2")
    if not math.isfinite(flatline_tol) or flatline_tol < 0:
        raise ValueError("flatline_tol must be finite and >= 0")
    if not math.isfinite(entropy_min_bits) or entropy_min_bits < 0:
        raise ValueError("entropy_min_bits must be finite and >= 0")
    if baseline_samples < 1:
        raise ValueError("baseline_samples must be >= 1")
    if baseline_mu is not None and not math.isfinite(baseline_mu):
        raise ValueError("baseline_mu must be finite")
    if baseline_sigma is not None and (not math.isfinite(baseline_sigma) or baseline_sigma <= 0):
        raise ValueError("baseline_sigma must be finite and > 0")
    if not math.isfinite(sigma_floor) or sigma_floor <= 0:
        raise ValueError("sigma_floor must be finite and > 0")
    if (
        not math.isfinite(cusum_k)
        or not math.isfinite(cusum_h)
        or cusum_k < 0
        or cusum_h <= 0
    ):
        raise ValueError("cusum_k must be finite >= 0 and cusum_h must be finite > 0")
    if max_slew_per_step is not None and (
        not math.isfinite(max_slew_per_step) or max_slew_per_step < 0
    ):
        raise ValueError("max_slew_per_step must be finite and >= 0")

    fault_codes: set[str] = set()
    first_fault_idx: int | None = None

    def mark_fault(code: str, idx: int) -> None:
        nonlocal first_fault_idx
        fault_codes.add(code)
        if first_fault_idx is None or idx < first_fault_idx:
            first_fault_idx = idx

    if not readings:
        fault_codes.add("EMPTY_STREAM")

    non_finite_indices: list[int] = []
    bounds_low_indices: list[int] = []
    bounds_high_indices: list[int] = []
    slew_indices: list[int] = []
    clean_finite: list[tuple[int, float]] = []

    prev_val: float | None = None
    for idx, val in enumerate(readings):
        if (
            val is None
            or isinstance(val, bool)
            or not isinstance(val, (int, float))
            or not math.isfinite(val)
        ):
            non_finite_indices.append(idx)
            mark_fault("NON_FINITE_READING", idx)
            prev_val = None
            continue
        fval = float(val)
        clean_finite.append((idx, fval))
        if fval < min_bound:
            bounds_low_indices.append(idx)
            mark_fault("PHYSICAL_BOUNDS_LOW", idx)
        elif fval > max_bound:
            bounds_high_indices.append(idx)
            mark_fault("PHYSICAL_BOUNDS_HIGH", idx)
        if (
            max_slew_per_step is not None
            and prev_val is not None
            and abs(fval - prev_val) > max_slew_per_step
        ):
            slew_indices.append(idx)
            mark_fault("SLEW_RATE_SPIKE", idx)
        prev_val = fval

    # Flatline run and sliding-window entropy checks (contiguous spans only).
    max_flat_run = 1 if clean_finite else 0
    cur_run = 1 if clean_finite else 0
    for i in range(1, len(clean_finite)):
        prev_i, pv = clean_finite[i - 1]
        cur_i, cv = clean_finite[i]
        if cur_i == prev_i + 1 and abs(cv - pv) <= flatline_tol:
            cur_run += 1
            max_flat_run = max(max_flat_run, cur_run)
        else:
            cur_run = 1

    min_entropy_bits: float | None = None
    if len(clean_finite) >= flatline_window:
        for pos in range(len(clean_finite) - flatline_window + 1):
            start_idx = clean_finite[pos][0]
            end_idx = clean_finite[pos + flatline_window - 1][0]
            if end_idx - start_idx != flatline_window - 1:
                continue
            window = [v for _, v in clean_finite[pos : pos + flatline_window]]
            if max(window) - min(window) <= flatline_tol:
                mark_fault("FLATLINE_STUCK", start_idx)
            ent = shannon_entropy_bits(window, decimals=entropy_decimals)
            if min_entropy_bits is None or ent < min_entropy_bits:
                min_entropy_bits = ent
            if ent < entropy_min_bits:
                mark_fault("LOW_ENTROPY", start_idx)

    # Two-sided Page's CUSUM drift detector on valid in-bounds samples.
    in_bounds = [
        (idx, v)
        for idx, v in clean_finite
        if min_bound <= v <= max_bound
    ]
    cusum_pos = 0.0
    cusum_neg = 0.0
    max_cusum_pos = 0.0
    max_cusum_neg = 0.0
    mu = baseline_mu
    sigma = baseline_sigma

    if in_bounds:
        if mu is None or sigma is None:
            ref = [v for _, v in in_bounds[: min(baseline_samples, len(in_bounds))]]
            if mu is None:
                mu = sum(ref) / len(ref)
            if sigma is None:
                if len(ref) >= 2:
                    var = sum((x - mu) ** 2 for x in ref) / (len(ref) - 1)
                    sigma = max(sigma_floor, math.sqrt(var))
                else:
                    sigma = sigma_floor
        else:
            sigma = max(sigma_floor, sigma)

        for idx, val in in_bounds:
            z = (val - mu) / sigma
            cusum_pos = max(0.0, cusum_pos + z - cusum_k)
            cusum_neg = max(0.0, cusum_neg - z - cusum_k)
            max_cusum_pos = max(max_cusum_pos, cusum_pos)
            max_cusum_neg = max(max_cusum_neg, cusum_neg)
            if cusum_pos > cusum_h:
                mark_fault("CUSUM_DRIFT_HIGH", idx)
            if cusum_neg > cusum_h:
                mark_fault("CUSUM_DRIFT_LOW", idx)

    return {
        "sensor_id": sensor_id,
        "sample_count": len(readings),
        "healthy": len(fault_codes) == 0,
        "fault_codes": sorted(fault_codes),
        "first_fault_index": first_fault_idx,
        "non_finite_indices": non_finite_indices,
        "bounds_low_indices": bounds_low_indices,
        "bounds_high_indices": bounds_high_indices,
        "slew_indices": slew_indices,
        "max_flatline_run": max_flat_run,
        "min_window_entropy_bits": (
            round(min_entropy_bits, 4) if min_entropy_bits is not None else None
        ),
        "cusum_baseline_mu": round(mu, 4) if mu is not None else None,
        "cusum_baseline_sigma": round(sigma, 4) if sigma is not None else None,
        "max_cusum_pos": round(max_cusum_pos, 4),
        "max_cusum_neg": round(max_cusum_neg, 4),
    }


def run_demo() -> dict[str, Any]:
    """Deterministic offline demo catching stuck flatline, sub-ambient inlet, and drift."""
    healthy = [
        23.0 + 0.35 * math.sin(i * 0.7) + 0.18 * math.cos(i * 1.9)
        for i in range(40)
    ]
    stuck_flat = [45.0] * 30
    host01_inlet = [22.1, 22.3, 22.0, 22.4, -1.5, -1.5, 22.2, 22.5, 22.1, 22.3, 22.0, 22.4]
    drifting = [
        (35.0 + 0.25 * math.sin(i * 1.1)) + (0.0 if i < 15 else 0.35 * (i - 14))
        for i in range(45)
    ]

    reports = {
        "inlet_healthy": analyze_sensor("inlet_healthy", healthy, min_bound=5.0, max_bound=55.0),
        "sensor_stuck_flatline": analyze_sensor(
            "sensor_stuck_flatline", stuck_flat, min_bound=5.0, max_bound=85.0
        ),
        "host01_inlet": analyze_sensor(
            "host01_inlet", host01_inlet, min_bound=5.0, max_bound=55.0
        ),
        "exhaust_drift": analyze_sensor(
            "exhaust_drift", drifting, min_bound=10.0, max_bound=95.0
        ),
    }
    return {
        "module": MODULE_META["id"],
        "mode": "OFFLINE_DIAGNOSTICS",
        "offline": True,
        "sensors": reports,
    }
