"""Idea #32: Context-window cliff turn predictor & KV prefix-cache estimator.

Predicts the turn index where accumulated prompt + tool + output tokens cross
the effective degradation/compaction cliff and computes exact cold-spawn vs
warm-seed KV prefix-cache cost, hit rate, savings percentage, and break-even
turn count.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

MODULE_META: dict[str, Any] = {
    "id": "f32_context_cliff_forecaster",
    "name": "Context-Window Cliff & KV Cache Savings Forecaster",
    "category": "Distributed Agent Fleet & Governance",
    "summary": (
        "Predicts context-cliff turn with OLS/residual confidence bounds and "
        "models warm-seed KV prefix-cache hit rate, cost savings, and break-even "
        "horizon vs cold-spawn."
    ),
    "status": "VERIFIED",
}


@dataclass(frozen=True)
class TurnObservation:
    """Observed token usage for one conversation turn."""

    turn: int
    prompt_delta_tokens: int
    tool_payload_tokens: int
    output_tokens: int

    @property
    def total_delta(self) -> int:
        return self.prompt_delta_tokens + self.tool_payload_tokens + self.output_tokens


@dataclass(frozen=True)
class PricingModel:
    """Per-million-token pricing multipliers for cold vs cached KV reads/writes."""

    input_usd_per_m: float = 3.0
    output_usd_per_m: float = 15.0
    cache_read_multiplier: float = 0.10
    cache_write_multiplier: float = 1.25


def _ols_linear_fit(xs: list[float], ys: list[float]) -> tuple[float, float, float]:
    """Return (intercept, slope, residual_std) via ordinary least squares."""
    n = len(xs)
    if n == 0:
        return (0.0, 0.0, 0.0)
    if n == 1:
        return (ys[0], 0.0, 0.0)
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    sxx = sum((x - mean_x) ** 2 for x in xs)
    if sxx == 0.0:
        return (mean_y, 0.0, 0.0)
    sxy = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=True))
    slope = sxy / sxx
    intercept = mean_y - slope * mean_x
    if n <= 2:
        return (intercept, slope, 0.0)
    sse = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys, strict=True))
    residual_std = math.sqrt(max(0.0, sse / (n - 2)))
    return (intercept, slope, residual_std)


def _solve_turn_crossing(
    start_turn: int,
    start_tokens: float,
    slope: float,
    threshold: float,
) -> int | None:
    """Return integer turn index crossing threshold, or None if non-increasing."""
    if start_tokens >= threshold:
        return start_turn
    if slope <= 1e-9:
        return None
    remaining = threshold - start_tokens
    return start_turn + math.ceil(remaining / slope)


def forecast_context_cliff(
    observations: list[TurnObservation],
    *,
    system_prefix_tokens: int,
    max_context_tokens: int,
    cliff_utilization: float = 0.78,
    handoff_buffer_turns: int = 2,
    ewma_alpha: float = 0.45,
) -> dict[str, Any]:
    """Forecast when the session crosses the context degradation cliff."""
    if max_context_tokens <= 0:
        raise ValueError("max_context_tokens must be positive")
    if not (0.0 < cliff_utilization <= 1.0):
        raise ValueError("cliff_utilization must be in (0, 1]")
    if system_prefix_tokens < 0:
        raise ValueError("system_prefix_tokens must be non-negative")

    cliff_tokens = int(max_context_tokens * cliff_utilization)
    ordered = sorted(observations, key=lambda t: t.turn)

    if not ordered:
        already_past = system_prefix_tokens >= cliff_tokens
        return {
            "observed_turns": 0,
            "current_tokens": system_prefix_tokens,
            "cliff_tokens": cliff_tokens,
            "hard_limit_tokens": max_context_tokens,
            "ols_growth_per_turn": 0.0,
            "ewma_growth_per_turn": 0.0,
            "blended_growth_per_turn": 0.0,
            "growth_accelerating": False,
            "cliff_turn": 0 if already_past else None,
            "cliff_turn_low": 0 if already_past else None,
            "cliff_turn_high": 0 if already_past else None,
            "hard_limit_turn": 0 if system_prefix_tokens >= max_context_tokens else None,
            "recommended_handoff_turn": 0 if already_past else None,
        }

    xs: list[float] = []
    ys: list[float] = []
    deltas: list[float] = []
    running = float(system_prefix_tokens)
    for obs in ordered:
        delta = max(0, obs.total_delta)
        running += delta
        xs.append(float(obs.turn))
        ys.append(running)
        deltas.append(float(delta))

    _, ols_slope, residual_std = _ols_linear_fit(xs, ys)

    # Exponentially weighted moving average of per-turn token growth.
    ewma = deltas[0]
    for d in deltas[1:]:
        ewma = ewma_alpha * d + (1.0 - ewma_alpha) * ewma

    # Detect acceleration by comparing second-half mean delta vs first-half mean delta.
    mid = max(1, len(deltas) // 2)
    first_half = sum(deltas[:mid]) / mid
    second_half = sum(deltas[mid:]) / max(1, len(deltas) - mid)
    growth_accelerating = len(deltas) >= 4 and second_half > first_half * 1.25

    blended_slope = max(0.0, 0.55 * max(0.0, ols_slope) + 0.45 * ewma)
    delta_mean = sum(deltas) / len(deltas)
    delta_std = (
        math.sqrt(sum((d - delta_mean) ** 2 for d in deltas) / (len(deltas) - 1))
        if len(deltas) >= 2
        else 0.0
    )
    last_turn = ordered[-1].turn
    slope_high = blended_slope + 1.645 * (delta_std / math.sqrt(len(deltas)))
    slope_low = max(0.0, blended_slope - 1.645 * (delta_std / math.sqrt(len(deltas))))

    cliff_turn = _solve_turn_crossing(last_turn, running, blended_slope, cliff_tokens)
    cliff_turn_low = _solve_turn_crossing(last_turn, running, slope_high, cliff_tokens)
    cliff_turn_high = _solve_turn_crossing(last_turn, running, slope_low, cliff_tokens)
    hard_limit_turn = _solve_turn_crossing(last_turn, running, blended_slope, max_context_tokens)

    handoff_turn = (
        max(last_turn, cliff_turn - handoff_buffer_turns)
        if cliff_turn is not None
        else None
    )

    return {
        "observed_turns": len(ordered),
        "current_tokens": round(running),
        "cliff_tokens": cliff_tokens,
        "hard_limit_tokens": max_context_tokens,
        "ols_growth_per_turn": round(ols_slope, 2),
        "ewma_growth_per_turn": round(ewma, 2),
        "blended_growth_per_turn": round(blended_slope, 2),
        "residual_std_tokens": round(residual_std, 2),
        "growth_accelerating": growth_accelerating,
        "cliff_turn": cliff_turn,
        "cliff_turn_low": cliff_turn_low,
        "cliff_turn_high": cliff_turn_high,
        "hard_limit_turn": hard_limit_turn,
        "recommended_handoff_turn": handoff_turn,
    }


def estimate_kv_cache_savings(
    *,
    turns: int,
    shared_prefix_tokens: int,
    avg_turn_delta_tokens: int,
    avg_output_tokens: int,
    prefix_cache_ttl_turns: int = 20,
    prefix_hit_probability: float = 0.92,
    pricing: PricingModel | None = None,
) -> dict[str, Any]:
    """Estimate warm-seed KV prefix-cache hit rate and cost savings vs cold-spawn."""
    if turns < 0:
        raise ValueError("turns must be non-negative")
    if not (0.0 <= prefix_hit_probability <= 1.0):
        raise ValueError("prefix_hit_probability must be in [0, 1]")
    if prefix_cache_ttl_turns <= 0:
        raise ValueError("prefix_cache_ttl_turns must be positive")
    price = pricing or PricingModel()

    if turns == 0:
        return {
            "turns": 0,
            "cold_input_tokens": 0,
            "cold_total_cost_usd": 0.0,
            "warm_total_cost_usd": 0.0,
            "effective_cache_hit_rate": 0.0,
            "savings_usd": 0.0,
            "savings_pct": 0.0,
            "break_even_turns": None,
            "recommend_warm_seed": False,
        }

    def _run_costs(n_turns: int) -> tuple[float, float, int, int, int]:
        cold_in = 0
        warm_read_cached = 0
        warm_write_cached = 0
        warm_uncached = 0
        total_out = n_turns * avg_output_tokens
        cold_cost = 0.0
        warm_cost = 0.0
        for t in range(n_turns):
            prior_history = t * (avg_turn_delta_tokens + avg_output_tokens)
            total_prompt = shared_prefix_tokens + prior_history + avg_turn_delta_tokens
            cold_in += total_prompt
            cold_cost += total_prompt * price.input_usd_per_m / 1_000_000.0

            # Warm seed: prefix + prior completed turns are cacheable within TTL window.
            ttl_refresh = (t % prefix_cache_ttl_turns) == 0
            cacheable_tokens = shared_prefix_tokens + prior_history
            if t == 0 or ttl_refresh:
                warm_write_cached += cacheable_tokens
                warm_uncached += avg_turn_delta_tokens
                turn_in_cost = (
                    cacheable_tokens * price.cache_write_multiplier + avg_turn_delta_tokens
                )
            else:
                expected_hit_tokens = cacheable_tokens * prefix_hit_probability
                expected_miss_tokens = cacheable_tokens * (1.0 - prefix_hit_probability)
                warm_read_cached += round(expected_hit_tokens)
                warm_write_cached += round(expected_miss_tokens)
                warm_uncached += avg_turn_delta_tokens
                turn_in_cost = (
                    expected_hit_tokens * price.cache_read_multiplier
                    + expected_miss_tokens * price.cache_write_multiplier
                    + avg_turn_delta_tokens
                )
            warm_cost += turn_in_cost * price.input_usd_per_m / 1_000_000.0

        out_cost = total_out * price.output_usd_per_m / 1_000_000.0
        return (
            cold_cost + out_cost,
            warm_cost + out_cost,
            cold_in,
            warm_read_cached,
            warm_write_cached + warm_uncached,
        )

    cold_usd, warm_usd, cold_in, read_cached, _ = _run_costs(turns)
    savings_usd = cold_usd - warm_usd
    savings_pct = (savings_usd / cold_usd * 100.0) if cold_usd > 0 else 0.0
    effective_hit_rate = (read_cached / cold_in) if cold_in > 0 else 0.0

    break_even: int | None = None
    for k in range(1, max(turns, 12) + 1):
        ck, wk, _, _, _ = _run_costs(k)
        if wk < ck:
            break_even = k
            break

    return {
        "turns": turns,
        "cold_input_tokens": cold_in,
        "warm_cached_read_tokens": read_cached,
        "cold_total_cost_usd": round(cold_usd, 6),
        "warm_total_cost_usd": round(warm_usd, 6),
        "effective_cache_hit_rate": round(effective_hit_rate, 4),
        "savings_usd": round(savings_usd, 6),
        "savings_pct": round(savings_pct, 2),
        "break_even_turns": break_even,
        "recommend_warm_seed": savings_usd > 0.0,
    }


def run_demo() -> dict[str, Any]:
    """Run deterministic offline context-cliff and KV cache savings demo."""
    observations = [
        TurnObservation(1, prompt_delta_tokens=900, tool_payload_tokens=2200, output_tokens=650),
        TurnObservation(2, prompt_delta_tokens=700, tool_payload_tokens=3400, output_tokens=800),
        TurnObservation(3, prompt_delta_tokens=850, tool_payload_tokens=4100, output_tokens=720),
        TurnObservation(4, prompt_delta_tokens=950, tool_payload_tokens=5600, output_tokens=900),
        TurnObservation(5, prompt_delta_tokens=1100, tool_payload_tokens=6200, output_tokens=950),
    ]
    cliff = forecast_context_cliff(
        observations,
        system_prefix_tokens=18_000,
        max_context_tokens=200_000,
        cliff_utilization=0.78,
    )
    savings = estimate_kv_cache_savings(
        turns=16,
        shared_prefix_tokens=18_000,
        avg_turn_delta_tokens=4_500,
        avg_output_tokens=800,
        prefix_cache_ttl_turns=20,
        prefix_hit_probability=0.92,
    )
    return {
        "module": MODULE_META["id"],
        "offline": True,
        "mode": "OFFLINE_SYNTHETIC",
        "cliff_forecast": cliff,
        "kv_cache_savings": savings,
    }
