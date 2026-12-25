"""f07: RAPL power-cap (PL1/PL2) Pareto frontier and EDP / ED^2P optimizer.

Computes exact 2D (energy, delay) Pareto frontiers, knee points, and DVFS-coupled
Energy-Delay Product (EDP) and ED^2P optima under PL1/PL2 RAPL constraints.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

MODULE_META: dict[str, str] = {
    "id": "f07_rapl_edp_pareto",
    "name": "RAPL Power-Cap Pareto & EDP/ED2P Optimizer",
    "category": "power_efficiency",
    "summary": (
        "Derives exact (Energy, Delay) Pareto frontiers across PL1/PL2 RAPL caps "
        "and identifies minimum Energy, Delay, EDP, ED^2P, and knee operating points."
    ),
    "status": "VERIFIED",
}


@dataclass(frozen=True)
class RaplOperatingPoint:
    """Single RAPL PL1/PL2 configuration evaluated over a normalized unit of work."""

    label: str
    pl1_w: float
    pl2_w: float
    avg_power_w: float
    delay_s: float

    @property
    def energy_j(self) -> float:
        return self.avg_power_w * self.delay_s

    @property
    def edp_js(self) -> float:
        return self.energy_j * self.delay_s

    @property
    def ed2p_js2(self) -> float:
        return self.energy_j * (self.delay_s**2)

    def as_dict(self) -> dict[str, float | str]:
        return {
            "label": self.label,
            "pl1_w": round(self.pl1_w, 3),
            "pl2_w": round(self.pl2_w, 3),
            "avg_power_w": round(self.avg_power_w, 4),
            "delay_s": round(self.delay_s, 6),
            "energy_j": round(self.energy_j, 4),
            "edp_js": round(self.edp_js, 4),
            "ed2p_js2": round(self.ed2p_js2, 4),
        }


def model_dvfs_point(
    pl1_w: float,
    pl2_w: float,
    static_power_w: float = 8.0,
    dyn_coeff: float = 2.0,
    dvfs_exponent: float = 3.0,
    work_units: float = 100.0,
    burst_window_s: float = 4.0,
    label: str | None = None,
) -> RaplOperatingPoint:
    """Model a RAPL PL1/PL2 point from P(f) = P_static + dyn_coeff * f^dvfs_exponent."""
    if pl1_w <= 0.0 or pl2_w <= 0.0:
        raise ValueError("PL1 and PL2 must be positive")
    if pl2_w < pl1_w:
        raise ValueError(f"PL2 ({pl2_w} W) must be >= PL1 ({pl1_w} W)")
    if static_power_w < 0.0 or dyn_coeff <= 0.0 or dvfs_exponent <= 0.0 or work_units <= 0.0:
        raise ValueError("invalid DVFS model parameters")
    if burst_window_s < 0.0:
        raise ValueError("burst_window_s must be non-negative")
    if pl1_w <= static_power_w:
        raise ValueError(f"PL1 ({pl1_w} W) must exceed static_power_w ({static_power_w} W)")

    f_pl1 = ((pl1_w - static_power_w) / dyn_coeff) ** (1.0 / dvfs_exponent)
    f_pl2 = ((pl2_w - static_power_w) / dyn_coeff) ** (1.0 / dvfs_exponent)

    work_during_burst = f_pl2 * burst_window_s
    if work_during_burst >= work_units:
        delay_s = work_units / f_pl2
        avg_power_w = pl2_w
    else:
        rem_work = work_units - work_during_burst
        steady_s = rem_work / f_pl1
        delay_s = burst_window_s + steady_s
        avg_power_w = (pl2_w * burst_window_s + pl1_w * steady_s) / delay_s

    return RaplOperatingPoint(
        label=label or f"PL1_{round(pl1_w)}W_PL2_{round(pl2_w)}W",
        pl1_w=pl1_w,
        pl2_w=pl2_w,
        avg_power_w=avg_power_w,
        delay_s=delay_s,
    )


def compute_pareto_frontier(points: list[RaplOperatingPoint]) -> list[RaplOperatingPoint]:
    """Return exact non-dominated frontier minimizing (energy_j, delay_s)."""
    if not points:
        raise ValueError("points must be non-empty")
    for p in points:
        if p.pl1_w <= 0.0 or p.pl2_w < p.pl1_w:
            raise ValueError(f"invalid PL1/PL2 bounds on {p.label}")
        if p.avg_power_w <= 0.0 or p.delay_s <= 0.0:
            raise ValueError(f"avg_power_w and delay_s must be positive on {p.label}")

    ordered = sorted(points, key=lambda p: (p.energy_j, p.delay_s, p.label))
    frontier: list[RaplOperatingPoint] = []
    best_delay = math.inf
    for pt in ordered:
        if pt.delay_s < best_delay - 1e-12:
            frontier.append(pt)
            best_delay = pt.delay_s
        elif (
            frontier
            and abs(pt.energy_j - frontier[-1].energy_j) <= 1e-12
            and abs(pt.delay_s - frontier[-1].delay_s) <= 1e-12
        ):
            # Tie on both objectives: skip duplicate point for minimal frontier.
            continue
    return frontier


def select_knee_point(frontier: list[RaplOperatingPoint]) -> RaplOperatingPoint:
    """Select utopia knee point maximizing perpendicular distance to extreme chord."""
    if not frontier:
        raise ValueError("frontier must be non-empty")
    if len(frontier) <= 2:
        return frontier[0]

    e_min = min(p.energy_j for p in frontier)
    e_max = max(p.energy_j for p in frontier)
    d_min = min(p.delay_s for p in frontier)
    d_max = max(p.delay_s for p in frontier)
    e_span = max(e_max - e_min, 1e-12)
    d_span = max(d_max - d_min, 1e-12)

    pts_norm = [((p.energy_j - e_min) / e_span, (p.delay_s - d_min) / d_span) for p in frontier]
    x1, y1 = pts_norm[0]
    x2, y2 = pts_norm[-1]
    denom = math.hypot(x2 - x1, y2 - y1)
    if denom <= 1e-12:
        return frontier[0]

    best_idx = 0
    best_dist = -1.0
    for idx, (x0, y0) in enumerate(pts_norm):
        dist = abs((y2 - y1) * x0 - (x2 - x1) * y0 + x2 * y1 - y2 * x1) / denom
        if dist > best_dist + 1e-12:
            best_dist = dist
            best_idx = idx
    return frontier[best_idx]


def optimize_edp(points: list[RaplOperatingPoint]) -> dict[str, Any]:
    """Compute Pareto frontier and optimal operating points across efficiency metrics."""
    frontier = compute_pareto_frontier(points)
    min_energy = min(frontier, key=lambda p: (p.energy_j, p.delay_s))
    min_delay = min(frontier, key=lambda p: (p.delay_s, p.energy_j))
    min_edp = min(frontier, key=lambda p: (p.edp_js, p.energy_j))
    min_ed2p = min(frontier, key=lambda p: (p.ed2p_js2, p.delay_s))
    knee = select_knee_point(frontier)

    return {
        "total_candidates": len(points),
        "frontier_count": len(frontier),
        "dominated_count": len(points) - len(frontier),
        "pareto_frontier": [p.as_dict() for p in frontier],
        "optima": {
            "min_energy": min_energy.as_dict(),
            "min_delay": min_delay.as_dict(),
            "min_edp": min_edp.as_dict(),
            "min_ed2p": min_ed2p.as_dict(),
            "knee_point": knee.as_dict(),
        },
    }


def analytical_edp_optimal_frequency(
    static_power_w: float,
    dyn_coeff: float,
    dvfs_exponent: float = 3.0,
    delay_exponent: float = 1.0,
) -> float:
    """Closed-form f* minimizing E * D^n = (P_s + c * f^a) / f^(n + 1).

    Derivative d/df [P_s * f^-(n+1) + c * f^(a-n-1)] = 0 yields:
      f* = ((n + 1) * P_s / ((a - n - 1) * c))^(1/a)   when a > n + 1.
    """
    if static_power_w <= 0.0 or dyn_coeff <= 0.0:
        raise ValueError("static_power_w and dyn_coeff must be positive")
    denom = dvfs_exponent - delay_exponent - 1.0
    if denom <= 0.0:
        raise ValueError("dvfs_exponent must exceed delay_exponent + 1 for finite interior minimum")
    return (((delay_exponent + 1.0) * static_power_w) / (denom * dyn_coeff)) ** (
        1.0 / dvfs_exponent
    )


def run_demo() -> dict[str, Any]:
    """Run deterministic RAPL PL1/PL2 Pareto sweep over Arrow Lake-like envelope."""
    candidates: list[RaplOperatingPoint] = []
    for pl1 in (15.0, 22.0, 30.0, 40.0, 50.0, 65.0):
        for boost_mult in (1.0, 1.35, 1.75):
            pl2 = round(pl1 * boost_mult, 1)
            candidates.append(
                model_dvfs_point(
                    pl1_w=pl1,
                    pl2_w=pl2,
                    static_power_w=8.0,
                    dyn_coeff=1.2,
                    dvfs_exponent=3.0,
                    work_units=120.0,
                    burst_window_s=6.0,
                )
            )
    return {
        "mode": "OFFLINE_ANALYTICAL",
        "module_id": MODULE_META["id"],
        **optimize_edp(candidates),
    }
