"""f05: Exact Markov expected-tokens-per-step and optimal draft-length gamma* solver.

Implements exact closed-form Leviathan et al. geometric expectation, general 2-state
Markov acceptance DP, asymptotic speedup ceiling, and analytical breakeven alpha.
"""

from __future__ import annotations

import math
from typing import Any

MODULE_META: dict[str, str] = {
    "id": "f05_speculative_gamma_solver",
    "name": "Exact Markov Speculative Decoding Gamma Solver",
    "category": "inference_algorithms",
    "summary": (
        "Solves exact expected tokens per verification step, Markov-correlated acceptance, "
        "breakeven alpha, and optimal speculative draft length gamma*."
    ),
    "status": "VERIFIED",
}


def expected_tokens_geometric(gamma: int, alpha: float) -> float:
    """Exact E[tokens emitted per step] = (1 - alpha^(gamma+1)) / (1 - alpha)."""
    if gamma < 0:
        raise ValueError("gamma must be non-negative")
    if not math.isfinite(alpha) or not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be finite and in [0, 1]")
    if gamma == 0:
        return 1.0
    if alpha == 1.0:
        return float(gamma + 1)
    if alpha == 0.0:
        return 1.0
    return (1.0 - alpha ** (gamma + 1)) / (1.0 - alpha)


def expected_tokens_markov(
    gamma: int,
    p_init_accept: float,
    p_accept_given_accept: float,
) -> float:
    """Exact expected tokens under a 2-state Markov chain (stops at first rejection).

    Because drafting halts on the first rejected token, the survival probability of
    accepting at least k tokens is:
      P(K >= 0) = 1
      P(K >= k) = p_init_accept * p_accept_given_accept^(k - 1)   for k >= 1
    So E[K + 1] = 1 + sum_{k=1}^{gamma} P(K >= k).
    """
    if gamma < 0:
        raise ValueError("gamma must be non-negative")
    if (
        not math.isfinite(p_init_accept)
        or not math.isfinite(p_accept_given_accept)
        or not 0.0 <= p_init_accept <= 1.0
        or not 0.0 <= p_accept_given_accept <= 1.0
    ):
        raise ValueError("probabilities must be finite and in [0, 1]")
    total = 1.0
    survival = p_init_accept
    for _ in range(gamma):
        total += survival
        survival *= p_accept_given_accept
    return total


def acceptance_pmf(gamma: int, alpha: float) -> list[float]:
    """Discrete probability mass function P(accepted == k) for k in 0..gamma."""
    if gamma < 0:
        raise ValueError("gamma must be non-negative")
    if not math.isfinite(alpha) or not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be finite and in [0, 1]")
    probs = [(alpha**k) * (1.0 - alpha) for k in range(gamma)]
    probs.append(alpha**gamma)
    return probs


def breakeven_alpha(
    draft_ms: float,
    target_ms: float,
    verify_slope_ms: float = 0.0,
) -> float:
    """Minimum alpha where gamma=1 yields strictly higher throughput than gamma=0."""
    if (
        not math.isfinite(draft_ms)
        or not math.isfinite(target_ms)
        or not math.isfinite(verify_slope_ms)
        or draft_ms <= 0.0
        or target_ms <= 0.0
        or verify_slope_ms < 0.0
    ):
        raise ValueError(
            "draft_ms and target_ms must be finite and positive; verify_slope_ms finite and non-negative"
        )
    ratio = (draft_ms + verify_slope_ms) / target_ms
    if not math.isfinite(ratio):
        raise ValueError("breakeven alpha overflowed to non-finite value")
    return ratio


def solve_optimal_gamma(
    draft_ms: float,
    target_ms: float,
    alpha: float,
    max_gamma: int = 16,
    verify_slope_ms: float = 0.0,
    p_accept_given_accept: float | None = None,
) -> dict[str, Any]:
    """Sweep gamma in [0, max_gamma] and return exact optimal draft length gamma*."""
    if (
        not math.isfinite(draft_ms)
        or not math.isfinite(target_ms)
        or draft_ms <= 0.0
        or target_ms <= 0.0
    ):
        raise ValueError("draft_ms and target_ms must be finite and positive")
    if not math.isfinite(verify_slope_ms) or verify_slope_ms < 0.0:
        raise ValueError("verify_slope_ms must be finite and non-negative")
    if max_gamma < 0:
        raise ValueError("max_gamma must be non-negative")
    if not math.isfinite(alpha) or not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be finite and in [0, 1]")
    if p_accept_given_accept is not None and (
        not math.isfinite(p_accept_given_accept) or not 0.0 <= p_accept_given_accept <= 1.0
    ):
        raise ValueError("p_accept_given_accept must be finite and in [0, 1]")

    baseline_tps = 1000.0 / target_ms
    if not math.isfinite(baseline_tps) or baseline_tps <= 0.0:
        raise ValueError("target_ms underflow produces non-finite baseline throughput")
    curve: list[dict[str, float | int]] = []
    best_gamma = 0
    best_speedup = -math.inf

    for gamma in range(max_gamma + 1):
        if p_accept_given_accept is None:
            e_tok = expected_tokens_geometric(gamma, alpha)
        else:
            e_tok = expected_tokens_markov(gamma, alpha, p_accept_given_accept)
        step_ms = target_ms + gamma * (draft_ms + verify_slope_ms)
        tps = 1000.0 * e_tok / step_ms
        speedup = tps / baseline_tps
        curve.append(
            {
                "gamma": gamma,
                "expected_tokens": round(e_tok, 6),
                "step_ms": round(step_ms, 4),
                "tokens_per_s": round(tps, 4),
                "speedup": round(speedup, 6),
            }
        )
        # Strict improvement favors smaller gamma on ties (lower variance / waste).
        if speedup > best_speedup + 1e-12:
            best_speedup = speedup
            best_gamma = gamma

    p_next = alpha if p_accept_given_accept is None else p_accept_given_accept
    if p_next < 1.0:
        max_possible_tokens = 1.0 + alpha / (1.0 - p_next)
    else:
        max_possible_tokens = math.inf

    return {
        "optimal_gamma": best_gamma,
        "optimal_expected_tokens": curve[best_gamma]["expected_tokens"],
        "optimal_step_ms": curve[best_gamma]["step_ms"],
        "optimal_tokens_per_s": curve[best_gamma]["tokens_per_s"],
        "optimal_speedup": curve[best_gamma]["speedup"],
        "baseline_tokens_per_s": round(baseline_tps, 4),
        "breakeven_alpha": round(breakeven_alpha(draft_ms, target_ms, verify_slope_ms), 6),
        "asymptotic_expected_tokens": (
            round(max_possible_tokens, 6) if math.isfinite(max_possible_tokens) else None
        ),
        "model": "markov_2state" if p_accept_given_accept is not None else "iid_geometric",
        "curve": curve,
    }


def run_demo() -> dict[str, Any]:
    """Run deterministic speculative decoding gamma* sweeps."""
    scenarios = {
        "t4_draft_fast_alpha_075": solve_optimal_gamma(
            draft_ms=3.5, target_ms=28.0, alpha=0.75, verify_slope_ms=0.5, max_gamma=12
        ),
        "low_alpha_no_spec": solve_optimal_gamma(
            draft_ms=5.0, target_ms=20.0, alpha=0.20, max_gamma=10
        ),
        "markov_bursty_alpha": solve_optimal_gamma(
            draft_ms=3.5,
            target_ms=28.0,
            alpha=0.70,
            p_accept_given_accept=0.85,
            verify_slope_ms=0.5,
            max_gamma=12,
        ),
    }
    return {
        "mode": "OFFLINE_ANALYTICAL",
        "module_id": MODULE_META["id"],
        "scenarios": scenarios,
    }
