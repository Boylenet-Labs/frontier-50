"""f08: Savitzky-Golay smoothed dT/dt and d^2T/dt^2 runaway & PROCHOT predictor.

Derives exact Savitzky-Golay convolution kernels via pure-stdlib Vandermonde normal
equations and Gauss-Jordan inversion. Strictly preserves the immutable 85.0 C thermal
hard-stop safety ceiling.
"""

from __future__ import annotations

import math
from typing import Any

MODULE_META: dict[str, str] = {
    "id": "f08_prochot_derivative_filter",
    "name": "Savitzky-Golay Thermal Runaway & PROCHOT Predictor",
    "category": "thermal_safety",
    "summary": (
        "Applies exact Savitzky-Golay smoothing and 1st/2nd derivatives to detect thermal "
        "acceleration and time-to-threshold while strictly preserving the 85.0 C hard stop."
    ),
    "status": "VERIFIED",
}

HARD_STOP_TEMP_C = 85.0
DEFAULT_WARN_TEMP_C = 78.0
DEFAULT_PROCHOT_TEMP_C = 100.0


def _invert_matrix(matrix: list[list[float]]) -> list[list[float]]:
    """Invert a small square matrix using Gauss-Jordan elimination with partial pivoting."""
    n = len(matrix)
    aug = [row[:] + [1.0 if i == j else 0.0 for j in range(n)] for i, row in enumerate(matrix)]

    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot_row][col]) < 1e-14:
            raise ValueError("singular matrix in Savitzky-Golay derivation")
        aug[col], aug[pivot_row] = aug[pivot_row], aug[col]
        pivot = aug[col][col]
        aug[col] = [val / pivot for val in aug[col]]
        for r in range(n):
            if r != col:
                factor = aug[r][col]
                if factor != 0.0:
                    aug[r] = [aug[r][c] - factor * aug[col][c] for c in range(2 * n)]

    return [row[n:] for row in aug]


def savitzky_golay_coeffs(
    window: int,
    poly_order: int,
    deriv: int = 0,
    dt_s: float = 1.0,
    eval_offset: int = 0,
) -> list[float]:
    """Compute exact Savitzky-Golay FIR coefficients for derivative order `deriv` at `eval_offset`."""
    if window < 3 or window % 2 == 0:
        raise ValueError("window must be an odd integer >= 3")
    if poly_order < 0 or poly_order >= window:
        raise ValueError("poly_order must satisfy 0 <= poly_order < window")
    if deriv < 0 or deriv > poly_order:
        raise ValueError("deriv must satisfy 0 <= deriv <= poly_order")
    if not math.isfinite(dt_s) or dt_s <= 0.0:
        raise ValueError("dt_s must be finite and positive")

    half = window // 2
    if not -half <= eval_offset <= half:
        raise ValueError(f"eval_offset must be in [{-half}, {half}]")
    cols = poly_order + 1
    # Vandermonde matrix A (window x cols) with centered coordinates z = -half..+half.
    a_mat = [[float(z**j) for j in range(cols)] for z in range(-half, half + 1)]
    # Normal matrix G = A^T A (cols x cols).
    gram = [
        [sum(a_mat[r][i] * a_mat[r][j] for r in range(window)) for j in range(cols)]
        for i in range(cols)
    ]
    gram_inv = _invert_matrix(gram)
    inv_dt = 1.0 / (dt_s**deriv)
    # Evaluate p^(deriv)(eval_offset) = sum_{j=deriv..poly_order} (j! / (j-deriv)!) * c_j * offset^(j-deriv)
    poly_eval_weights = [
        (
            0.0
            if j < deriv
            else (math.factorial(j) / math.factorial(j - deriv))
            * (float(eval_offset) ** (j - deriv))
            * inv_dt
        )
        for j in range(cols)
    ]
    # Coefficient vector c = G^-1 A^T y; combine linearly with poly_eval_weights.
    return [
        sum(
            poly_eval_weights[j] * sum(gram_inv[j][k] * a_mat[r][k] for k in range(cols))
            for j in range(deriv, cols)
        )
        for r in range(window)
    ]


def apply_sg_filter(
    samples: list[float],
    window: int = 7,
    poly_order: int = 3,
    deriv: int = 0,
    dt_s: float = 1.0,
) -> list[float]:
    """Convolve samples with centered Savitzky-Golay weights (valid interior points)."""
    if len(samples) < window:
        raise ValueError(f"need at least {window} samples for window={window}")
    if not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in samples):
        raise ValueError("all samples must be finite numbers")
    coeffs = savitzky_golay_coeffs(window=window, poly_order=poly_order, deriv=deriv, dt_s=dt_s)
    out: list[float] = []
    for start in range(len(samples) - window + 1):
        out.append(sum(c * samples[start + i] for i, c in enumerate(coeffs)))
    return out


def time_to_threshold_s(
    temp_c: float,
    velocity_c_per_s: float,
    accel_c_per_s2: float,
    threshold_c: float,
) -> float | None:
    """Exact kinematic time-to-threshold solving T + v*t + 0.5*a*t^2 = threshold_c."""
    if not all(math.isfinite(v) for v in (temp_c, velocity_c_per_s, accel_c_per_s2, threshold_c)):
        raise ValueError("kinematic parameters must be finite")
    gap = threshold_c - temp_c
    if gap <= 0.0:
        return 0.0
    if abs(accel_c_per_s2) < 1e-12:
        if velocity_c_per_s <= 0.0:
            return None
        return gap / velocity_c_per_s

    # 0.5 * a * t^2 + v * t - gap = 0
    disc = velocity_c_per_s * velocity_c_per_s + 2.0 * accel_c_per_s2 * gap
    if disc < 0.0:
        return None
    sqrt_disc = math.sqrt(disc)
    roots = [
        (-velocity_c_per_s - sqrt_disc) / accel_c_per_s2,
        (-velocity_c_per_s + sqrt_disc) / accel_c_per_s2,
    ]
    positive = [r for r in roots if r >= 0.0]
    return min(positive) if positive else None


def evaluate_thermal_state(
    samples_c: list[float],
    dt_s: float = 0.5,
    window: int = 7,
    poly_order: int = 3,
    hard_stop_c: float = HARD_STOP_TEMP_C,
    warn_c: float = DEFAULT_WARN_TEMP_C,
    prochot_c: float = DEFAULT_PROCHOT_TEMP_C,
    runaway_horizon_s: float = 30.0,
) -> dict[str, Any]:
    """Predict thermal runaway risk while strictly enforcing the 85.0 C hard stop."""
    if not all(
        math.isfinite(v) for v in (dt_s, hard_stop_c, warn_c, prochot_c, runaway_horizon_s)
    ):
        raise ValueError("thermal thresholds, dt_s, and runaway_horizon_s must be finite")
    if dt_s <= 0.0:
        raise ValueError("dt_s must be positive")
    if hard_stop_c <= 0.0:
        raise ValueError("hard_stop_c must be positive")
    if hard_stop_c > HARD_STOP_TEMP_C:
        raise ValueError(
            f"hard_stop_c ({hard_stop_c} C) cannot exceed immutable safety ceiling {HARD_STOP_TEMP_C} C"
        )
    if warn_c > hard_stop_c:
        raise ValueError("warn_c must be <= hard_stop_c")
    if prochot_c < hard_stop_c:
        raise ValueError("prochot_c must be >= hard_stop_c")
    if runaway_horizon_s <= 0.0:
        raise ValueError("runaway_horizon_s must be positive")
    if len(samples_c) < window:
        raise ValueError(f"need at least {window} samples for window={window}")
    if not all(
        isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
        for x in samples_c
    ):
        raise ValueError("all temperature samples must be finite numbers")

    # Evaluate causal right-endpoint Savitzky-Golay fit at t_latest (zero center-lag bias).
    half = window // 2
    tail = samples_c[-window:]
    c0 = savitzky_golay_coeffs(window=window, poly_order=poly_order, deriv=0, dt_s=dt_s, eval_offset=half)
    c1 = savitzky_golay_coeffs(window=window, poly_order=poly_order, deriv=1, dt_s=dt_s, eval_offset=half)
    c2 = savitzky_golay_coeffs(window=window, poly_order=poly_order, deriv=2, dt_s=dt_s, eval_offset=half)

    raw_latest = float(samples_c[-1])
    smooth_latest = sum(c * float(x) for c, x in zip(c0, tail, strict=True))
    v_latest = sum(c * float(x) for c, x in zip(c1, tail, strict=True))
    a_latest = sum(c * float(x) for c, x in zip(c2, tail, strict=True))
    # Use the conservative max of raw tail and smoothed latest so sudden spikes cannot hide.
    conservative_temp = max(raw_latest, smooth_latest)

    ttt_hard_kin = time_to_threshold_s(conservative_temp, v_latest, a_latest, hard_stop_c)
    ttt_hard_lin = time_to_threshold_s(conservative_temp, v_latest, 0.0, hard_stop_c)
    ttt_prochot = time_to_threshold_s(conservative_temp, v_latest, a_latest, prochot_c)

    if max(samples_c) >= hard_stop_c or smooth_latest >= hard_stop_c:
        state = "HARD_STOP_BREACH"
        action = "EMERGENCY_HALT_85C"
    elif (ttt_hard_kin is not None and ttt_hard_kin <= runaway_horizon_s) or (
        v_latest > 0.25 and a_latest > 0.02
    ):
        state = "RUNAWAY_RISK"
        action = "PREEMPTIVE_THROTTLE"
    elif conservative_temp >= warn_c or (ttt_hard_lin is not None and ttt_hard_lin <= 60.0):
        state = "ELEVATED"
        action = "CLAMP_PL1"
    else:
        state = "NOMINAL"
        action = "HOLD"

    return {
        "hard_stop_c": hard_stop_c,
        "warn_c": warn_c,
        "prochot_c": prochot_c,
        "raw_latest_c": round(raw_latest, 3),
        "smoothed_latest_c": round(smooth_latest, 3),
        "dT_dt_c_per_s": round(v_latest, 5),
        "d2T_dt2_c_per_s2": round(a_latest, 6),
        "ttt_hard_stop_kinematic_s": round(ttt_hard_kin, 3) if ttt_hard_kin is not None else None,
        "ttt_hard_stop_linear_s": round(ttt_hard_lin, 3) if ttt_hard_lin is not None else None,
        "ttt_prochot_kinematic_s": round(ttt_prochot, 3) if ttt_prochot is not None else None,
        "state": state,
        "throttle_action": action,
        "sample_count": len(samples_c),
        "window": window,
    }


def run_demo() -> dict[str, Any]:
    """Run deterministic thermal ramp scenarios verifying early warning and 85 C hard stop."""
    dt_s = 0.5
    # Accelerating ramp approaching 85 C with small deterministic ripple.
    ramp = [
        round(56.0 + 0.55 * (i * dt_s) + 0.08 * ((i * dt_s) ** 2) + 0.12 * math.sin(i * 1.9), 4)
        for i in range(18)
    ]
    steady = [
        round(52.0 + 0.08 * math.sin(i * 1.3), 4)
        for i in range(18)
    ]
    breach = [round(79.0 + 0.9 * i, 4) for i in range(10)]
    return {
        "mode": "OFFLINE_ANALYTICAL",
        "module_id": MODULE_META["id"],
        "hard_stop_ceiling_c": HARD_STOP_TEMP_C,
        "scenarios": {
            "accelerating_ramp": evaluate_thermal_state(ramp, dt_s=dt_s),
            "steady_cruise": evaluate_thermal_state(steady, dt_s=dt_s),
            "hard_stop_breach": evaluate_thermal_state(breach, dt_s=dt_s),
        },
    }
