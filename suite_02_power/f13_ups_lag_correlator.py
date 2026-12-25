"""F13: Cross-correlation phase-lag aligner for RAPL and dual-UPS telemetry.

Pure Python stdlib, offline signal analysis only. Aligns fast RAPL CPU/package
power spikes against fast UPS voltage sag (negative polarity) and slow-polled
UPS wattage telemetry using normalized cross-correlation with parabolic
sub-sample peak refinement.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Sequence
from typing import Any

MODULE_META: dict[str, Any] = {
    "id": "f13_ups_lag_correlator",
    "idea_number": 13,
    "name": "Multi-Source UPS Telemetry Lag Correlator",
    "category": "telemetry_alignment",
    "summary": (
        "Normalized cross-correlation phase-lag aligner detecting delay "
        "between fast RAPL spikes, fast-sampled UPS voltage sag, and "
        "slow-polled UPS power telemetry."
    ),
    "status": "VERIFIED",
    "offline": True,
}


def resample_linear(
    samples: Sequence[tuple[float, float]], grid_times: Sequence[float]
) -> list[float]:
    """Linearly interpolate sorted (timestamp_s, value) samples onto grid_times."""
    if not samples:
        raise ValueError("samples must be non-empty")
    if not grid_times:
        raise ValueError("grid_times must be non-empty")
    times: list[float] = []
    for idx, (ts, val) in enumerate(samples):
        if not math.isfinite(ts) or not math.isfinite(val):
            raise ValueError("samples must contain finite timestamps and values")
        if idx > 0 and ts < samples[idx - 1][0]:
            raise ValueError("samples must be sorted by ascending timestamp_s")
        times.append(ts)

    out: list[float] = []
    for t in grid_times:
        if not math.isfinite(t):
            raise ValueError("grid_times must contain finite timestamps")
        if t <= times[0]:
            out.append(samples[0][1])
            continue
        if t >= times[-1]:
            out.append(samples[-1][1])
            continue
        pos = bisect.bisect_right(times, t) - 1
        t0, v0 = samples[pos]
        t1, v1 = samples[pos + 1]
        if t1 == t0:
            out.append(v1)
        else:
            frac = (t - t0) / (t1 - t0)
            out.append(v0 + frac * (v1 - v0))
    return out


def _pearson(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    n = len(xs)
    if n < 3:
        return None
    if not all(math.isfinite(x) for x in xs) or not all(math.isfinite(y) for y in ys):
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = 0.0
    syy = 0.0
    sxy = 0.0
    for x, y in zip(xs, ys):
        dx = x - mx
        dy = y - my
        sxx += dx * dx
        syy += dy * dy
        sxy += dx * dy
    denom = math.sqrt(sxx * syy)
    if not math.isfinite(denom) or not math.isfinite(sxy) or denom <= 1e-12:
        return None
    return max(-1.0, min(1.0, sxy / denom))


def _parabolic_offset(r_left: float, r_mid: float, r_right: float) -> float:
    denom = r_left - 2.0 * r_mid + r_right
    if abs(denom) <= 1e-12:
        return 0.0
    delta = 0.5 * (r_left - r_right) / denom
    return max(-0.5, min(0.5, delta))


def estimate_lag(
    ref_values: Sequence[float],
    target_values: Sequence[float],
    *,
    dt_s: float = 1.0,
    max_lag_s: float = 90.0,
    min_overlap: int = 20,
    expect_sign: str = "positive",
    min_abs_corr: float = 0.25,
) -> dict[str, Any]:
    """Estimate lag (seconds) where target(t + lag) correlates with ref(t).

    Positive lag_s means target lags behind ref by lag_s seconds.
    """
    if dt_s <= 0 or not math.isfinite(dt_s):
        raise ValueError("dt_s must be finite and > 0")
    if max_lag_s < 0 or not math.isfinite(max_lag_s):
        raise ValueError("max_lag_s must be finite and >= 0")
    if expect_sign not in ("positive", "negative", "auto"):
        raise ValueError("expect_sign must be 'positive', 'negative', or 'auto'")
    if len(ref_values) != len(target_values):
        raise ValueError("ref_values and target_values must have equal length")
    if min_overlap < 3:
        raise ValueError("min_overlap must be >= 3")
    if not math.isfinite(min_abs_corr) or not (0.0 <= min_abs_corr <= 1.0):
        raise ValueError("min_abs_corr must be finite and in [0, 1]")
    if not all(math.isfinite(v) for v in ref_values) or not all(
        math.isfinite(v) for v in target_values
    ):
        raise ValueError("ref_values and target_values must contain finite values only")

    n = len(ref_values)
    max_lag = min(round(max_lag_s / dt_s), max(0, n - min_overlap))
    if n < min_overlap:
        return {
            "status": "INSUFFICIENT_SAMPLES",
            "lag_s": None,
            "lag_samples": None,
            "correlation": None,
            "overlap_samples": n,
        }

    corr_by_lag: dict[int, float] = {}
    overlap_by_lag: dict[int, int] = {}
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            x_slice = ref_values[: n - lag]
            y_slice = target_values[lag:]
        else:
            x_slice = ref_values[-lag:]
            y_slice = target_values[: n + lag]
        if len(x_slice) < min_overlap:
            continue
        r = _pearson(x_slice, y_slice)
        if r is not None:
            corr_by_lag[lag] = r
            overlap_by_lag[lag] = len(x_slice)

    if not corr_by_lag:
        return {
            "status": "INSUFFICIENT_VARIANCE",
            "lag_s": None,
            "lag_samples": None,
            "correlation": None,
            "overlap_samples": n,
        }

    def score(lag: int) -> float:
        r = corr_by_lag[lag]
        if expect_sign == "positive":
            return r
        if expect_sign == "negative":
            return -r
        return abs(r)

    best_lag = max(corr_by_lag, key=score)
    best_r = corr_by_lag[best_lag]

    sub_offset = 0.0
    if (best_lag - 1) in corr_by_lag and (best_lag + 1) in corr_by_lag:
        sub_offset = _parabolic_offset(
            score(best_lag - 1), score(best_lag), score(best_lag + 1)
        )

    refined_lag_samples = best_lag + sub_offset
    refined_lag_s = refined_lag_samples * dt_s
    overlap = overlap_by_lag[best_lag]

    if abs(best_r) >= 1.0 - 1e-12:
        t_stat = math.inf
    else:
        t_stat = abs(best_r) * math.sqrt((overlap - 2) / (1.0 - best_r * best_r))

    polarity_ok = (
        (expect_sign == "positive" and best_r > 0)
        or (expect_sign == "negative" and best_r < 0)
        or (expect_sign == "auto")
    )
    status = "OK" if (polarity_ok and abs(best_r) >= min_abs_corr) else "LOW_CONFIDENCE"

    return {
        "status": status,
        "lag_s": round(refined_lag_s, 3),
        "lag_samples": round(refined_lag_samples, 3),
        "discrete_lag_samples": best_lag,
        "correlation": round(best_r, 5),
        "t_stat": round(t_stat, 3) if math.isfinite(t_stat) else "INF",
        "overlap_samples": overlap,
        "expect_sign": expect_sign,
    }


def align_timestamps(
    samples: Sequence[tuple[float, float]], lag_s: float
) -> list[tuple[float, float]]:
    """Shift target sample timestamps by -lag_s to align with reference clock."""
    if not math.isfinite(lag_s):
        raise ValueError("lag_s must be finite")
    return [(t - lag_s, v) for t, v in samples]


def detect_multi_channel_lags(
    rapl_w: Sequence[float],
    ups_fast_v: Sequence[float],
    ups_slow_w: Sequence[float],
    *,
    dt_s: float = 1.0,
    max_lag_s: float = 90.0,
    slow_ups_expected_band_s: tuple[float, float] = (40.0, 55.0),
) -> dict[str, Any]:
    """Correlate fast UPS voltage sag and slow-polled UPS watts against fast RAPL."""
    lo, hi = slow_ups_expected_band_s
    if not math.isfinite(lo) or not math.isfinite(hi) or lo > hi:
        raise ValueError("slow_ups_expected_band_s must be finite with lo <= hi")
    fast_res = estimate_lag(
        rapl_w, ups_fast_v, dt_s=dt_s, max_lag_s=max_lag_s, expect_sign="negative"
    )
    slow_res = estimate_lag(
        rapl_w, ups_slow_w, dt_s=dt_s, max_lag_s=max_lag_s, expect_sign="positive"
    )
    in_band = (
        slow_res["lag_s"] is not None
        and slow_res["status"] == "OK"
        and lo <= slow_res["lag_s"] <= hi
    )
    return {
        "ups_fast_voltage_vs_rapl": fast_res,
        "ups_slow_power_vs_rapl": slow_res,
        "ups_slow_expected_lag_band_s": [lo, hi],
        "ups_slow_in_expected_band": in_band,
    }


def run_demo() -> dict[str, Any]:
    """Deterministic offline demo with synthetic RAPL, fast UPS sag, and slow UPS lag."""
    n = 360
    rapl: list[float] = []
    for t in range(n):
        base = 110.0 + 4.0 * math.sin(t / 35.0)
        if 40 <= t < 75:
            base += 140.0
        if 140 <= t < 165:
            base += 190.0
        if 220 <= t < 260:
            base += 120.0
        rapl.append(base)

    def sample_delayed(src: Sequence[float], lag: int) -> list[float]:
        return [src[max(0, min(n - 1, t - lag))] for t in range(n)]

    fast_src = sample_delayed(rapl, 2)
    ups_fast_v = [120.0 - 0.018 * (w - 110.0) for w in fast_src]

    # Slow-polled UPS lags by 48s (inside 40-55s band) with 6s ZOH polling hold.
    slow_src = sample_delayed(rapl, 48)
    ups_slow_w = [slow_src[(t // 6) * 6] * 1.18 + 32.0 for t in range(n)]

    result = detect_multi_channel_lags(rapl, ups_fast_v, ups_slow_w, dt_s=1.0, max_lag_s=90.0)
    return {
        "module": MODULE_META["id"],
        "mode": "OFFLINE_ANALYSIS",
        "offline": True,
        "injected_lags_s": {
            "ups_fast_voltage": 2.0,
            "ups_slow_power_transport": 48.0,
            "ups_slow_zoh_poll_s": 6.0,
            "ups_slow_effective_mean_lag_s": 50.5,
        },
        "detected": result,
    }
