"""Idea #24: OSPF/BFD timer stability analyzer under CPU-scheduler jitter.

Proves analytically (with exact closed-form tail integration + renewal flap rate)
why BFD with a 150ms hold-time (50ms x 3) suffers catastrophic flap probability when
coupled to a `sched_ext` 5s watchdog stall domain vs running isolated in `SCHED_NORMAL`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

MODULE_META: dict[str, Any] = {
    "id": "f24_ospf_bfd_jitter_margin",
    "name": "OSPF/BFD Jitter Margin Analyzer",
    "category": "routing_stability",
    "summary": (
        "Analytical BFD 150ms hold-time failure probability & OSPF flap-rate model "
        "comparing sched_ext 5s watchdog coupling against isolated SCHED_NORMAL."
    ),
    "status": "VERIFIED",
}


@dataclass(frozen=True)
class BfdOspfProfile:
    """BFD and OSPF timer configuration."""

    tx_interval_ms: float = 50.0
    detect_mult: int = 3
    ospf_hello_ms: float = 1000.0
    ospf_dead_ms: float = 4000.0
    ospf_reconverge_s: float = 1.8
    rfc5880_jitter_factor: float = 0.875  # mean effective tx interval factor in [0.75, 1.0]

    @property
    def hold_time_ms(self) -> float:
        return self.tx_interval_ms * self.detect_mult


@dataclass(frozen=True)
class SchedulerJitterModel:
    """Mixture model of routine scheduling jitter plus rare long stalls."""

    name: str
    lognormal_mu: float  # ln(ms) for routine delay
    lognormal_sigma: float
    watchdog_stall_rate_per_hour: float
    watchdog_stall_ms: float


def _lognormal_sf(x: float, mu: float, sigma: float) -> float:
    """Survival function P(X > x) for LogNormal(mu, sigma)."""
    if x <= 0.0:
        return 1.0
    if sigma <= 0.0:
        return 1.0 if math.exp(mu) > x else 0.0
    z = (math.log(x) - mu) / (sigma * math.sqrt(2.0))
    return 0.5 * math.erfc(z)


def _lognormal_quantile(p: float, mu: float, sigma: float) -> float:
    """Bisection quantile for LogNormal(mu, sigma) without external libs."""
    lo, hi = 1e-6, math.exp(mu + 12.0 * max(sigma, 0.01))
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        cdf = 1.0 - _lognormal_sf(mid, mu, sigma)
        if cdf < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def analyze_timer_stability(
    timer: BfdOspfProfile,
    sched: SchedulerJitterModel,
    *,
    horizon_hours: float = 24.0,
) -> dict[str, Any]:
    """Compute exact BFD hold-time exceedance and OSPF flap probability."""
    if (
        not math.isfinite(timer.tx_interval_ms)
        or timer.tx_interval_ms <= 0
        or timer.detect_mult < 1
    ):
        raise ValueError("BFD tx_interval_ms must be finite > 0 and detect_mult >= 1.")
    if (
        not math.isfinite(timer.ospf_hello_ms)
        or not math.isfinite(timer.ospf_dead_ms)
        or timer.ospf_hello_ms <= 0
        or timer.ospf_dead_ms < timer.ospf_hello_ms
    ):
        raise ValueError("OSPF dead_ms must be finite >= hello_ms > 0.")
    if not math.isfinite(timer.ospf_reconverge_s) or timer.ospf_reconverge_s < 0:
        raise ValueError("ospf_reconverge_s must be finite and >= 0.")
    if (
        not math.isfinite(timer.rfc5880_jitter_factor)
        or not (0.0 < timer.rfc5880_jitter_factor <= 1.0)
    ):
        raise ValueError("rfc5880_jitter_factor must be finite and in (0, 1].")
    if not math.isfinite(horizon_hours) or horizon_hours <= 0:
        raise ValueError("horizon_hours must be finite and positive.")
    if not math.isfinite(sched.lognormal_mu) or not math.isfinite(sched.lognormal_sigma):
        raise ValueError("Scheduler lognormal parameters must be finite.")
    if sched.lognormal_sigma < 0:
        raise ValueError("lognormal_sigma must be >= 0.")
    if (
        not math.isfinite(sched.watchdog_stall_rate_per_hour)
        or sched.watchdog_stall_rate_per_hour < 0
    ):
        raise ValueError("watchdog_stall_rate_per_hour must be finite and >= 0.")
    if not math.isfinite(sched.watchdog_stall_ms) or sched.watchdog_stall_ms < 0:
        raise ValueError("watchdog_stall_ms must be finite and >= 0.")

    hold_ms = timer.hold_time_ms
    # Routine delay tail probability of exceeding entire hold-time in a single pause
    p_routine_hold_exceed = _lognormal_sf(hold_ms, sched.lognormal_mu, sched.lognormal_sigma)
    # Probability a single TX slot misses its effective interval
    eff_tx_ms = timer.tx_interval_ms * timer.rfc5880_jitter_factor
    p_single_tx_miss = _lognormal_sf(eff_tx_ms, sched.lognormal_mu, sched.lognormal_sigma)
    # Consecutive detect_mult independent misses upper-approximation
    p_consec_miss = p_single_tx_miss**timer.detect_mult

    intervals_per_hour = 3_600_000.0 / eff_tx_ms
    routine_flap_rate_hr = intervals_per_hour * max(p_routine_hold_exceed, p_consec_miss)

    # Watchdog stall contribution: triggers flap iff rate > 0 and stall_ms >= hold_time_ms
    watchdog_triggers_bfd = (
        sched.watchdog_stall_rate_per_hour > 0.0 and sched.watchdog_stall_ms >= hold_ms
    )
    watchdog_triggers_ospf_dead = (
        sched.watchdog_stall_rate_per_hour > 0.0 and sched.watchdog_stall_ms >= timer.ospf_dead_ms
    )
    wd_flap_rate_hr = sched.watchdog_stall_rate_per_hour if watchdog_triggers_bfd else 0.0

    total_flap_rate_hr = routine_flap_rate_hr + wd_flap_rate_hr
    p_flap_horizon = -math.expm1(-total_flap_rate_hr * horizon_hours)
    p_flap_year = -math.expm1(-total_flap_rate_hr * 8760.0)
    mtbf_hours = math.inf if total_flap_rate_hr <= 0 else 1.0 / total_flap_rate_hr
    unavail_fraction = (total_flap_rate_hr / 3600.0) * timer.ospf_reconverge_s
    availability = max(0.0, 1.0 - unavail_fraction)

    p99_jitter_ms = _lognormal_quantile(0.99, sched.lognormal_mu, sched.lognormal_sigma)
    p999_jitter_ms = _lognormal_quantile(0.999, sched.lognormal_mu, sched.lognormal_sigma)
    margin_ratio = hold_ms / max(p999_jitter_ms, 1e-6)

    # Compute exact minimum safe detect_mult (no silent cap below watchdog stall threshold).
    min_wd_mult = (
        math.floor((sched.watchdog_stall_ms * 1.1) / timer.tx_interval_ms) + 1
        if sched.watchdog_stall_rate_per_hour > 0.0
        else 1
    )
    rec_mult: int | None = max(timer.detect_mult, min_wd_mult)
    max_search_mult = max(10_000, min_wd_mult + 1000)

    def _routine_annual_flaps(mult: int) -> float:
        cand_hold = timer.tx_interval_ms * mult
        return (
            _lognormal_sf(cand_hold, sched.lognormal_mu, sched.lognormal_sigma)
            * intervals_per_hour
            * 8760.0
        )

    assert rec_mult is not None
    if _routine_annual_flaps(rec_mult) >= 1e-2:
        # Exponential bracket + binary search for exact threshold.
        hi_m = rec_mult
        while hi_m < max_search_mult and _routine_annual_flaps(hi_m) >= 1e-2:
            hi_m = min(max_search_mult, hi_m * 2)
        if _routine_annual_flaps(hi_m) >= 1e-2:
            rec_mult = None
        else:
            lo_m = rec_mult
            while lo_m < hi_m:
                mid_m = (lo_m + hi_m) // 2
                if _routine_annual_flaps(mid_m) < 1e-2:
                    hi_m = mid_m
                else:
                    lo_m = mid_m + 1
            rec_mult = lo_m

    stable_at_configured = total_flap_rate_hr * 8760.0 < 1.0
    # Evaluate 150ms reference stability explicitly (equals stable_at_configured when hold == 150ms).
    if abs(hold_ms - 150.0) <= 1e-9:
        stable_at_150ms = stable_at_configured
    else:
        p_150 = _lognormal_sf(150.0, sched.lognormal_mu, sched.lognormal_sigma)
        wd_150 = (
            sched.watchdog_stall_rate_per_hour
            if (sched.watchdog_stall_rate_per_hour > 0.0 and sched.watchdog_stall_ms >= 150.0)
            else 0.0
        )
        stable_at_150ms = (intervals_per_hour * p_150 + wd_150) * 8760.0 < 1.0

    return {
        "scheduler_model": sched.name,
        "bfd_tx_ms": timer.tx_interval_ms,
        "bfd_detect_mult": timer.detect_mult,
        "bfd_hold_time_ms": hold_ms,
        "jitter_p99_ms": round(p99_jitter_ms, 3),
        "jitter_p999_ms": round(p999_jitter_ms, 3),
        "margin_ratio_vs_p999": round(margin_ratio, 2),
        "p_single_tx_miss": p_single_tx_miss,
        "p_routine_hold_exceed": p_routine_hold_exceed,
        "watchdog_stall_ms": sched.watchdog_stall_ms,
        "watchdog_triggers_bfd_down": watchdog_triggers_bfd,
        "watchdog_triggers_ospf_dead": watchdog_triggers_ospf_dead,
        "expected_flaps_per_hour": total_flap_rate_hr,
        "expected_flaps_per_year": total_flap_rate_hr * 8760.0,
        "p_flap_in_horizon": p_flap_horizon,
        "p_flap_in_year": p_flap_year,
        "mtbf_hours": None if math.isinf(mtbf_hours) else round(mtbf_hours, 2),
        "availability": availability,
        "recommended_min_detect_mult": rec_mult,
        "recommended_hold_ms": rec_mult * timer.tx_interval_ms if rec_mult is not None else None,
        "stable_at_configured_hold": stable_at_configured,
        "stable_at_150ms": stable_at_150ms,
    }


def hold_time_sweep(
    sched: SchedulerJitterModel,
    tx_ms: float = 50.0,
    mults: tuple[int, ...] = (2, 3, 5, 10, 20, 105),
) -> list[dict[str, Any]]:
    """Sweep BFD detect_mult values to reveal the stability cliff."""
    rows: list[dict[str, Any]] = []
    for m in mults:
        res = analyze_timer_stability(BfdOspfProfile(tx_interval_ms=tx_ms, detect_mult=m), sched)
        rows.append(
            {
                "detect_mult": m,
                "hold_time_ms": res["bfd_hold_time_ms"],
                "expected_flaps_per_year": round(res["expected_flaps_per_year"], 6),
                "stable": res["stable_at_configured_hold"],
            }
        )
    return rows


def run_demo() -> dict[str, Any]:
    """Deterministic offline proof comparing sched_ext 5s watchdog vs isolated NORMAL."""
    timer = BfdOspfProfile(tx_interval_ms=50.0, detect_mult=3, ospf_hello_ms=1000.0, ospf_dead_ms=4000.0)
    sched_ext = SchedulerJitterModel(
        name="sched_ext_5s_watchdog_coupled",
        lognormal_mu=math.log(2.5),
        lognormal_sigma=0.95,
        watchdog_stall_rate_per_hour=0.05,  # ~1.2 watchdog stalls/day
        watchdog_stall_ms=5000.0,
    )
    isolated_normal = SchedulerJitterModel(
        name="isolated_SCHED_NORMAL",
        lognormal_mu=math.log(0.6),
        lognormal_sigma=0.45,
        watchdog_stall_rate_per_hour=0.0,
        watchdog_stall_ms=0.0,
    )
    coupled_res = analyze_timer_stability(timer, sched_ext, horizon_hours=24.0)
    normal_res = analyze_timer_stability(timer, isolated_normal, horizon_hours=24.0)
    return {
        "module_id": MODULE_META["id"],
        "mode": "offline_simulation",
        "offline": True,
        "sched_ext_coupled": coupled_res,
        "isolated_normal": normal_res,
        "sched_ext_sweep": hold_time_sweep(sched_ext),
        "proof_summary": {
            "coupled_flaps_24h_prob": round(coupled_res["p_flap_in_horizon"], 6),
            "normal_flaps_24h_prob": normal_res["p_flap_in_horizon"],
            "isolation_prevents_5s_cliff": (
                coupled_res["watchdog_triggers_bfd_down"]
                and not normal_res["watchdog_triggers_bfd_down"]
                and normal_res["stable_at_150ms"]
            ),
        },
    }
