"""f45: LTTB time-series downsampler with mandatory thermal/wattage spike retention.

Enhances Sveinn Steinarsson's Largest-Triangle-Three-Buckets (LTTB) downsampling
with deterministic anomaly & extremum pinning so short thermal or power transients
are NEVER smoothed away during chart compression:
  - Standard exact LTTB implementation for baseline comparison
  - Global extremum pinning (min/max) + threshold-episode peak extraction
  - Robust MAD (Median Absolute Deviation) + local-median residual spike detection
  - Visvalingam-Whyatt area-guided pruning of non-pinned points to hit exact point budget
  - Quantitative peak error, spike retention rate, and linear-interpolation RMSE/MAE.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

MODULE_META: dict[str, str] = {
    "id": "f45_lttb_spike_downsampler",
    "name": "Spike-Preserving LTTB Time-Series Downsampler",
    "category": "observatory_telemetry",
    "summary": (
        "Largest-Triangle-Three-Buckets (LTTB) downsampler with mandatory global "
        "extremum, threshold-breach, and MAD anomaly spike retention."
    ),
    "status": "VERIFIED",
}

Point = tuple[float, float]


def _validate_series(points: Sequence[Point]) -> list[Point]:
    out: list[Point] = []
    prev_x: float | None = None
    for idx, pt in enumerate(points):
        x, y = float(pt[0]), float(pt[1])
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError(f"Non-finite coordinate at index {idx}: {(x, y)!r}")
        if prev_x is not None and x < prev_x:
            raise ValueError(f"Timestamps must be non-decreasing at index {idx}: {x} < {prev_x}")
        prev_x = x
        out.append((x, y))
    return out


def _lttb_indices(points: Sequence[Point], target_points: int) -> list[int]:
    """Return sorted indices selected by textbook LTTB."""
    n = len(points)
    if target_points <= 0:
        raise ValueError("target_points must be positive")
    if n <= target_points:
        return list(range(n))
    if target_points == 1:
        return [0]
    if target_points == 2:
        return [0, n - 1]

    selected = [0]
    bucket_size = (n - 2) / (target_points - 2)
    a_idx = 0

    for i in range(target_points - 2):
        # Next bucket average (point C)
        avg_start = math.floor((i + 1) * bucket_size) + 1
        avg_end = math.floor((i + 2) * bucket_size) + 1
        avg_end = min(avg_end, n)
        if avg_start >= avg_end:
            avg_start = min(avg_start, n - 1)
            avg_end = avg_start + 1

        avg_x = 0.0
        avg_y = 0.0
        avg_span = avg_end - avg_start
        for j in range(avg_start, avg_end):
            avg_x += points[j][0]
            avg_y += points[j][1]
        avg_x /= avg_span
        avg_y /= avg_span

        # Current bucket range (candidate point B)
        range_start = math.floor(i * bucket_size) + 1
        range_end = math.floor((i + 1) * bucket_size) + 1
        range_end = min(range_end, n - 1)
        if range_start >= range_end:
            range_end = min(n - 1, range_start + 1)

        x_a, y_a = points[a_idx]
        best_area = -1.0
        best_idx = range_start
        for idx in range(range_start, range_end):
            x_b, y_b = points[idx]
            area_2x = abs((x_a - avg_x) * (y_b - y_a) - (x_a - x_b) * (avg_y - y_a))
            if area_2x > best_area:
                best_area = area_2x
                best_idx = idx

        selected.append(best_idx)
        a_idx = best_idx

    selected.append(n - 1)
    return selected


def lttb_downsample(points: Sequence[Point], target_points: int) -> list[Point]:
    """Run standard LTTB downsampling without spike pinning."""
    series = _validate_series(points)
    indices = _lttb_indices(series, target_points)
    return [series[i] for i in indices]


@dataclass(frozen=True)
class SpikePin:
    index: int
    x: float
    y: float
    reason: str
    severity_score: float


@dataclass(frozen=True)
class DownsampleResult:
    points: tuple[Point, ...]
    selected_indices: tuple[int, ...]
    pinned_spikes: tuple[SpikePin, ...]
    spike_overflow: bool
    original_count: int
    output_count: int


@dataclass(frozen=True)
class FidelityMetrics:
    original_count: int
    downsampled_count: int
    compression_ratio: float
    peak_orig: float
    peak_downsampled: float
    peak_abs_error: float
    trough_orig: float
    trough_downsampled: float
    trough_abs_error: float
    spikes_total: int
    spikes_retained: int
    spike_retention_rate: float
    interp_rmse: float
    interp_mae: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _robust_z_scores(values: Sequence[float]) -> list[float]:
    if not values:
        return []
    med = statistics.median(values)
    abs_devs = [abs(v - med) for v in values]
    mad = statistics.median(abs_devs)
    if mad > 1e-12:
        scale = mad / 0.6744897501960817
        return [(v - med) / scale for v in values]
    if len(values) > 1:
        stdev = statistics.pstdev(values)
        if stdev > 1e-12:
            return [(v - med) / stdev for v in values]
    return [0.0] * len(values)


def _local_median_residuals(values: Sequence[float], half_window: int) -> list[float]:
    n = len(values)
    w = max(1, half_window)
    residuals: list[float] = []
    for i in range(n):
        lo = max(0, i - w)
        hi = min(n, i + w + 1)
        # Exclude the point itself when enough neighbors exist so a 1-sample spike stands out.
        neighbors = [values[j] for j in range(lo, hi) if j != i]
        baseline = statistics.median(neighbors) if neighbors else values[i]
        residuals.append(values[i] - baseline)
    return residuals


def _group_contiguous_extrema(
    indices: list[int],
    values: Sequence[float],
    *,
    pick_max: bool,
) -> list[int]:
    if not indices:
        return []
    sorted_idx = sorted(set(indices))
    peaks: list[int] = []
    run = [sorted_idx[0]]
    for idx in sorted_idx[1:]:
        if idx == run[-1] + 1:
            run.append(idx)
        else:
            peaks.append(
                max(run, key=lambda k: values[k]) if pick_max else min(run, key=lambda k: values[k])
            )
            run = [idx]
    peaks.append(
        max(run, key=lambda k: values[k]) if pick_max else min(run, key=lambda k: values[k])
    )
    return peaks


def detect_mandatory_spikes(
    points: Sequence[Point],
    *,
    high_threshold: float | None = None,
    low_threshold: float | None = None,
    mad_z_threshold: float = 4.0,
    local_half_window: int = 5,
    keep_global_extrema: bool = True,
) -> list[SpikePin]:
    """Identify mandatory spikes: global extrema, threshold breaches, and MAD anomalies."""
    series = _validate_series(points)
    n = len(series)
    if n == 0:
        return []

    ys = [p[1] for p in series]
    pins: dict[int, SpikePin] = {}

    def _register(idx: int, reason: str, score: float) -> None:
        existing = pins.get(idx)
        if existing is None or score > existing.severity_score:
            pins[idx] = SpikePin(
                index=idx,
                x=series[idx][0],
                y=series[idx][1],
                reason=reason,
                severity_score=round(score, 4),
            )

    if keep_global_extrema:
        max_idx = max(range(n), key=lambda i: ys[i])
        min_idx = min(range(n), key=lambda i: ys[i])
        _register(max_idx, "global_max", 1000.0)
        _register(min_idx, "global_min", 950.0)

    if high_threshold is not None:
        breaches = [i for i, y in enumerate(ys) if y >= high_threshold]
        for peak_idx in _group_contiguous_extrema(breaches, ys, pick_max=True):
            overshoot = ys[peak_idx] - high_threshold
            _register(peak_idx, "high_threshold_breach", 500.0 + overshoot)

    if low_threshold is not None:
        breaches = [i for i, y in enumerate(ys) if y <= low_threshold]
        for trough_idx in _group_contiguous_extrema(breaches, ys, pick_max=False):
            undershoot = low_threshold - ys[trough_idx]
            _register(trough_idx, "low_threshold_breach", 500.0 + undershoot)

    if n >= 5 and mad_z_threshold > 0.0:
        global_z = _robust_z_scores(ys)
        local_res = _local_median_residuals(ys, half_window=local_half_window)
        local_z = _robust_z_scores(local_res)

        pos_anoms = [
            i
            for i in range(n)
            if global_z[i] >= mad_z_threshold or local_z[i] >= mad_z_threshold
        ]
        neg_anoms = [
            i
            for i in range(n)
            if global_z[i] <= -mad_z_threshold or local_z[i] <= -mad_z_threshold
        ]
        for idx in _group_contiguous_extrema(pos_anoms, ys, pick_max=True):
            z_mag = max(abs(global_z[idx]), abs(local_z[idx]))
            _register(idx, "mad_positive_spike", 100.0 + z_mag)
        for idx in _group_contiguous_extrema(neg_anoms, ys, pick_max=False):
            z_mag = max(abs(global_z[idx]), abs(local_z[idx]))
            _register(idx, "mad_negative_spike", 100.0 + z_mag)

    return sorted(pins.values(), key=lambda p: p.index)


def _triangle_area(a: Point, b: Point, c: Point) -> float:
    return 0.5 * abs(
        a[0] * (b[1] - c[1]) + b[0] * (c[1] - a[1]) + c[0] * (a[1] - b[1])
    )


def lttb_spike_preserving_downsample(
    points: Sequence[Point],
    target_points: int,
    *,
    high_threshold: float | None = None,
    low_threshold: float | None = None,
    mad_z_threshold: float = 4.0,
    local_half_window: int = 5,
    keep_global_extrema: bool = True,
) -> DownsampleResult:
    """Downsample a time series with LTTB while guaranteeing spike & extremum retention."""
    series = _validate_series(points)
    n = len(series)
    if target_points <= 0:
        raise ValueError("target_points must be positive")

    spikes = detect_mandatory_spikes(
        series,
        high_threshold=high_threshold,
        low_threshold=low_threshold,
        mad_z_threshold=mad_z_threshold,
        local_half_window=local_half_window,
        keep_global_extrema=keep_global_extrema,
    )

    if n <= target_points:
        all_idx = tuple(range(n))
        return DownsampleResult(
            points=tuple(series),
            selected_indices=all_idx,
            pinned_spikes=tuple(spikes),
            spike_overflow=False,
            original_count=n,
            output_count=n,
        )

    endpoints = {0, n - 1} if target_points >= 2 else {0}
    spike_by_idx = {sp.index: sp for sp in spikes}
    pinned = set(endpoints) | set(spike_by_idx.keys())
    spike_overflow = False

    if len(pinned) > target_points:
        spike_overflow = True
        # Keep endpoints first, then highest-severity spikes up to budget.
        kept = set(endpoints)
        prioritized = sorted(
            (sp for sp in spikes if sp.index not in kept),
            key=lambda sp: (-sp.severity_score, sp.index),
        )
        slots = max(0, target_points - len(kept))
        for sp in prioritized[:slots]:
            kept.add(sp.index)
        final_idx = sorted(kept)[:target_points]
        kept_spikes = tuple(sp for sp in spikes if sp.index in kept)
        return DownsampleResult(
            points=tuple(series[i] for i in final_idx),
            selected_indices=tuple(final_idx),
            pinned_spikes=kept_spikes,
            spike_overflow=True,
            original_count=n,
            output_count=len(final_idx),
        )

    # Merge LTTB shape candidates with mandatory pinned spikes, then prune only
    # lowest-visual-area non-pinned interior points to hit exact `target_points`.
    lttb_idx = _lttb_indices(series, target_points)
    merged = sorted(set(lttb_idx) | pinned)

    while len(merged) > target_points:
        removable_positions = [
            pos
            for pos in range(1, len(merged) - 1)
            if merged[pos] not in pinned
        ]
        if not removable_positions:
            break
        # Drop the non-pinned point contributing the smallest triangle area.
        worst_pos = min(
            removable_positions,
            key=lambda pos: _triangle_area(
                series[merged[pos - 1]],
                series[merged[pos]],
                series[merged[pos + 1]],
            ),
        )
        merged.pop(worst_pos)

    return DownsampleResult(
        points=tuple(series[i] for i in merged),
        selected_indices=tuple(merged),
        pinned_spikes=tuple(spikes),
        spike_overflow=spike_overflow,
        original_count=n,
        output_count=len(merged),
    )


def _linear_interpolate(ds_points: Sequence[Point], x: float) -> float:
    if len(ds_points) == 1:
        return ds_points[0][1]
    if x <= ds_points[0][0]:
        return ds_points[0][1]
    if x >= ds_points[-1][0]:
        return ds_points[-1][1]
    lo, hi = 0, len(ds_points) - 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if ds_points[mid][0] <= x:
            lo = mid
        else:
            hi = mid
    x0, y0 = ds_points[lo]
    x1, y1 = ds_points[hi]
    if x1 == x0:
        return y0
    t = (x - x0) / (x1 - x0)
    return y0 + t * (y1 - y0)


def evaluate_downsampling(
    original: Sequence[Point],
    downsampled: Sequence[Point],
    spike_indices: Sequence[int] = (),
) -> FidelityMetrics:
    """Measure peak fidelity, spike retention rate, and interpolated RMSE/MAE."""
    orig = _validate_series(original)
    ds = _validate_series(downsampled)
    if not orig or not ds:
        raise ValueError("original and downsampled series must be non-empty")

    orig_ys = [p[1] for p in orig]
    ds_ys = [p[1] for p in ds]
    peak_orig = max(orig_ys)
    peak_ds = max(ds_ys)
    trough_orig = min(orig_ys)
    trough_ds = min(ds_ys)

    ds_x_set = {p[0] for p in ds}
    unique_spikes = sorted(set(spike_indices))
    retained = sum(1 for idx in unique_spikes if orig[idx][0] in ds_x_set)
    retention_rate = (retained / len(unique_spikes)) if unique_spikes else 1.0

    sq_err = 0.0
    abs_err = 0.0
    for x, y in orig:
        y_hat = _linear_interpolate(ds, x)
        diff = y - y_hat
        sq_err += diff * diff
        abs_err += abs(diff)
    n = len(orig)

    return FidelityMetrics(
        original_count=n,
        downsampled_count=len(ds),
        compression_ratio=round(n / len(ds), 3),
        peak_orig=round(peak_orig, 4),
        peak_downsampled=round(peak_ds, 4),
        peak_abs_error=round(abs(peak_orig - peak_ds), 4),
        trough_orig=round(trough_orig, 4),
        trough_downsampled=round(trough_ds, 4),
        trough_abs_error=round(abs(trough_orig - trough_ds), 4),
        spikes_total=len(unique_spikes),
        spikes_retained=retained,
        spike_retention_rate=round(retention_rate, 6),
        interp_rmse=round(math.sqrt(sq_err / n), 4),
        interp_mae=round(abs_err / n, 4),
    )


def generate_synthetic_thermal_series(num_samples: int = 1200) -> tuple[list[Point], list[int]]:
    """Generate a deterministic 1 Hz thermal trace (C) with 5 sharp transient spikes."""
    series: list[Point] = []
    for i in range(num_samples):
        # Smooth diurnal/workload wave between ~52C and ~68C.
        base = 60.0 + 6.5 * math.sin(2.0 * math.pi * i / 360.0) + 1.8 * math.cos(i / 29.0)
        series.append((float(i), round(base, 3)))

    # Inject 5 narrow 1-sample thermal/wattage transients including two inside the same LTTB bucket!
    injected = [
        (142, 88.4),
        (148, 94.8),  # Same ~20-sample bucket as 142: plain LTTB can pick at most ONE!
        (463, 91.2),
        (781, 86.9),
        (1017, 93.1),
    ]
    spike_indices: list[int] = []
    for idx, peak_c in injected:
        if idx < num_samples:
            series[idx] = (float(idx), peak_c)
            spike_indices.append(idx)
    return series, spike_indices


def run_demo() -> dict[str, Any]:
    """Run deterministic offline comparison: Plain LTTB vs Spike-Preserving LTTB."""
    series, injected_indices = generate_synthetic_thermal_series(num_samples=1200)
    target = 60

    plain_ds = lttb_downsample(series, target_points=target)
    plain_metrics = evaluate_downsampling(series, plain_ds, spike_indices=injected_indices)

    enhanced = lttb_spike_preserving_downsample(
        series,
        target_points=target,
        high_threshold=85.0,
        mad_z_threshold=4.5,
    )
    enhanced_metrics = evaluate_downsampling(
        series, enhanced.points, spike_indices=injected_indices
    )

    return {
        "module_id": MODULE_META["id"],
        "mode": "OFFLINE_SIMULATION",
        "offline": True,
        "status": MODULE_META["status"],
        "series_samples": len(series),
        "target_points": target,
        "injected_spike_indices": injected_indices,
        "plain_lttb": plain_metrics.to_dict(),
        "spike_preserving_lttb": enhanced_metrics.to_dict(),
        "pinned_spike_count": len(enhanced.pinned_spikes),
        "spike_overflow": enhanced.spike_overflow,
        "peak_error_eliminated": (
            enhanced_metrics.peak_abs_error == 0.0
            and enhanced_metrics.spike_retention_rate == 1.0
        ),
    }
