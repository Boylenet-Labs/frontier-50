"""F14: 80+ Platinum PSU efficiency curve & redundant-pair load balancer.

Pure Python stdlib, offline optimization only. Explicitly distinguishes each
PSU's 500W continuous nameplate limit from the 550W HPE redundant threshold:
loads in (500W, 550W] are NEVER granted speculative N+1 redundancy credit.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Any

MODULE_META: dict[str, Any] = {
    "id": "f14_psu_efficiency_balancer",
    "idea_number": 14,
    "name": "80+ Platinum PSU Efficiency & Redundant-Pair Balancer",
    "category": "psu_efficiency",
    "summary": (
        "Optimizes AC draw across dual 80+ Platinum PSUs while strictly "
        "enforcing the 500W single-PSU nameplate vs 550W HPE redundant "
        "threshold gap with zero speculative watt credit."
    ),
    "status": "VERIFIED",
    "offline": True,
}

# 80+ Platinum 115V/120V AC efficiency anchor points (load_fraction, efficiency).
# Official 80+ Platinum 115V mins at 20%/50%/100% are 90%/92%/89%.
PLATINUM_115V_CURVE: tuple[tuple[float, float], ...] = (
    (0.02, 0.68),
    (0.05, 0.78),
    (0.10, 0.85),
    (0.20, 0.90),
    (0.50, 0.92),
    (0.75, 0.91),
    (1.00, 0.89),
)


@dataclass(frozen=True)
class PSUSpec:
    """Power supply specification for redundant-pair balancing."""

    nameplate_w: float = 500.0
    hpe_redundant_threshold_w: float = 550.0
    standby_w: float = 4.5
    curve: tuple[tuple[float, float], ...] = PLATINUM_115V_CURVE

    def validate(self) -> None:
        if self.nameplate_w <= 0 or not math.isfinite(self.nameplate_w):
            raise ValueError("nameplate_w must be finite and > 0")
        if self.hpe_redundant_threshold_w <= 0 or not math.isfinite(
            self.hpe_redundant_threshold_w
        ):
            raise ValueError("hpe_redundant_threshold_w must be finite and > 0")
        if self.standby_w < 0 or not math.isfinite(self.standby_w):
            raise ValueError("standby_w must be finite and >= 0")
        if len(self.curve) < 2:
            raise ValueError("curve must contain at least 2 anchor points")
        prev_u = -1.0
        for u, eff in self.curve:
            if not (0.0 < u <= 1.0) or not (0.0 < eff <= 1.0):
                raise ValueError("curve points must have load_frac, eff in (0, 1]")
            if u <= prev_u:
                raise ValueError("curve load_frac points must be strictly ascending")
            prev_u = u


def efficiency_at_fraction(
    load_frac: float, curve: tuple[tuple[float, float], ...] = PLATINUM_115V_CURVE
) -> float:
    """Piecewise-linear 80+ Platinum efficiency lookup for load fraction in (0, 1]."""
    if not (0.0 < load_frac <= 1.0):
        raise ValueError("load_frac must be in (0, 1]")
    if load_frac <= curve[0][0]:
        return curve[0][1]
    if load_frac >= curve[-1][0]:
        return curve[-1][1]
    for (u0, e0), (u1, e1) in itertools.pairwise(curve):
        if u0 <= load_frac <= u1:
            t = (load_frac - u0) / (u1 - u0)
            return e0 + t * (e1 - e0)
    return curve[-1][1]


def single_psu_ac_watts(dc_watts: float, spec: PSUSpec, *, active: bool = True) -> float:
    """Compute AC input watts for one PSU (conservation enforced: AC >= DC)."""
    spec.validate()
    if dc_watts < 0 or not math.isfinite(dc_watts):
        raise ValueError("dc_watts must be finite and >= 0")
    if dc_watts > spec.nameplate_w + 1e-9:
        raise ValueError(
            f"dc_watts ({dc_watts}) exceeds PSU nameplate ({spec.nameplate_w}W)"
        )
    if dc_watts == 0.0:
        return spec.standby_w if not active else max(spec.standby_w, 0.0)
    eff = efficiency_at_fraction(min(1.0, dc_watts / spec.nameplate_w), spec.curve)
    return max(dc_watts, dc_watts / eff)


def evaluate_pair_split(
    load_a_w: float, load_b_w: float, spec: PSUSpec
) -> dict[str, Any]:
    """Evaluate AC draw, losses, and honest N+1 redundancy for a pair split."""
    spec.validate()
    total_dc = load_a_w + load_b_w
    ac_a = single_psu_ac_watts(load_a_w, spec, active=load_a_w > 0.0)
    ac_b = single_psu_ac_watts(load_b_w, spec, active=load_b_w > 0.0)
    total_ac = ac_a + ac_b
    loss_w = total_ac - total_dc
    overall_eff = (total_dc / total_ac) if total_ac > 0.0 else 0.0

    # Honest N+1 check: surviving PSU must carry entire DC load within nameplate.
    n_plus_1_safe = total_dc <= spec.nameplate_w + 1e-9
    within_hpe_threshold = total_dc <= spec.hpe_redundant_threshold_w + 1e-9
    false_redundancy_gap = (not n_plus_1_safe) and within_hpe_threshold

    warnings: list[str] = []
    if false_redundancy_gap:
        warnings.append(
            f"FALSE_REDUNDANCY_GAP: {total_dc:.1f}W exceeds 1x {spec.nameplate_w:.0f}W "
            f"nameplate despite being <= {spec.hpe_redundant_threshold_w:.0f}W HPE "
            "redundant threshold"
        )
    elif not n_plus_1_safe:
        warnings.append(
            f"NO_N_PLUS_1: {total_dc:.1f}W exceeds single-PSU nameplate "
            f"({spec.nameplate_w:.0f}W)"
        )

    return {
        "load_a_w": round(load_a_w, 2),
        "load_b_w": round(load_b_w, 2),
        "total_dc_w": round(total_dc, 2),
        "ac_a_w": round(ac_a, 2),
        "ac_b_w": round(ac_b, 2),
        "total_ac_w": round(total_ac, 2),
        "loss_w": round(loss_w, 2),
        "efficiency": round(overall_eff, 5),
        "n_plus_1_safe": n_plus_1_safe,
        "within_hpe_threshold": within_hpe_threshold,
        "false_redundancy_gap": false_redundancy_gap,
        "warnings": warnings,
    }


def optimize_redundant_pair(
    total_dc_w: float,
    spec: PSUSpec | None = None,
    *,
    allow_single_active: bool = False,
    step_w: float = 5.0,
) -> dict[str, Any]:
    """Optimize DC load split across two redundant PSUs."""
    psu = spec or PSUSpec()
    psu.validate()
    if total_dc_w < 0 or not math.isfinite(total_dc_w):
        raise ValueError("total_dc_w must be finite and >= 0")
    if step_w <= 0 or not math.isfinite(step_w):
        raise ValueError("step_w must be finite and > 0")

    pair_capacity_w = 2.0 * psu.nameplate_w
    if total_dc_w > pair_capacity_w + 1e-9:
        return {
            "module": MODULE_META["id"],
            "feasible": False,
            "reason": "EXCEEDS_PAIR_NAMEPLATE_CAPACITY",
            "total_dc_w": round(total_dc_w, 2),
            "pair_capacity_w": round(pair_capacity_w, 2),
            "n_plus_1_safe": False,
            "false_redundancy_gap": False,
        }

    balanced = evaluate_pair_split(total_dc_w / 2.0, total_dc_w / 2.0, psu)

    min_a = max(0.0, total_dc_w - psu.nameplate_w)
    max_a = total_dc_w / 2.0
    if not allow_single_active and total_dc_w > 0.0:
        min_active = max(min_a, min(max_a, max(0.01 * psu.nameplate_w, step_w)))
    else:
        min_active = min_a

    candidates: list[float] = [min_active, max_a]
    if allow_single_active and min_a == 0.0:
        candidates.append(0.0)
    cur = min_active
    while cur < max_a:
        candidates.append(cur)
        cur += step_w

    best: dict[str, Any] | None = None
    for a in sorted({round(c, 6) for c in candidates}):
        b = total_dc_w - a
        if a < -1e-9 or b < -1e-9 or a > psu.nameplate_w + 1e-9 or b > psu.nameplate_w + 1e-9:
            continue
        ev = evaluate_pair_split(max(0.0, a), max(0.0, b), psu)
        if best is None or ev["total_ac_w"] < best["total_ac_w"]:
            best = ev

    assert best is not None
    savings = balanced["total_ac_w"] - best["total_ac_w"]
    return {
        "module": MODULE_META["id"],
        "mode": "OFFLINE_OPTIMIZATION",
        "offline": True,
        "feasible": True,
        "nameplate_w": psu.nameplate_w,
        "hpe_redundant_threshold_w": psu.hpe_redundant_threshold_w,
        "honest_n_plus_1_limit_w": psu.nameplate_w,
        "allow_single_active": allow_single_active,
        "balanced_50_50": balanced,
        "optimal": best,
        "savings_vs_balanced_w": round(max(0.0, savings), 2),
        "n_plus_1_safe": best["n_plus_1_safe"],
        "false_redundancy_gap": best["false_redundancy_gap"],
    }


def run_demo() -> dict[str, Any]:
    """Deterministic offline demo across safe, gap (525W), and high-load points."""
    psu = PSUSpec(nameplate_w=500.0, hpe_redundant_threshold_w=550.0, standby_w=4.5)
    return {
        "module": MODULE_META["id"],
        "mode": "OFFLINE_OPTIMIZATION",
        "offline": True,
        "cases": {
            "light_120w_single_allowed": optimize_redundant_pair(
                120.0, psu, allow_single_active=True
            ),
            "nominal_420w_safe": optimize_redundant_pair(
                420.0, psu, allow_single_active=False
            ),
            "gap_525w_honest_warning": optimize_redundant_pair(
                525.0, psu, allow_single_active=False
            ),
            "heavy_720w_non_redundant": optimize_redundant_pair(
                720.0, psu, allow_single_active=False
            ),
        },
    }
