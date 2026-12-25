"""Idea #36: Beta-Binomial Bayesian flaky-vs-regression classifier.

Computes exact conjugate Beta(alpha0 + f, beta0 + n - f) posteriors using
pure-stdlib regularized incomplete beta (Lentz's continued fraction + lgamma),
equal-tailed credible intervals via bisection, disjoint class probabilities
(STABLE_PASS / INTERMITTENT_FLAKE / DETERMINISTIC_REGRESSION), and exact
Beta-Binomial Bayes factor changepoint detection between baseline and recent
windows.
"""

from __future__ import annotations

import math
from typing import Any

MODULE_META: dict[str, Any] = {
    "id": "f36_flaky_bayesian_classifier",
    "name": "Beta-Binomial Bayesian Flaky Test Classifier",
    "category": "Distributed Agent Fleet & Governance",
    "summary": (
        "Separates deterministic regressions from intermittent flakes using "
        "exact Beta-Binomial posteriors, credible intervals, and baseline-vs-recent "
        "Bayes factor changepoint detection."
    ),
    "status": "VERIFIED",
}


def _betacf(a: float, b: float, x: float) -> float:
    """Evaluate continued fraction for incomplete beta via modified Lentz method."""
    max_iter = 200
    eps = 3.0e-12
    fpmin = 1.0e-300

    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d

    for m in range(1, max_iter + 1):
        m2 = 2 * m
        # Even step.
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        # Odd step.
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def regularized_incomplete_beta(x: float, a: float, b: float) -> float:
    """Exact CDF I_x(a, b) of the Beta(a, b) distribution."""
    if not math.isfinite(x):
        raise ValueError("x must be finite")
    if not math.isfinite(a) or not math.isfinite(b) or a <= 0.0 or b <= 0.0:
        raise ValueError("Beta parameters a and b must be finite and positive")
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0

    ln_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    bt = math.exp(ln_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return max(0.0, min(1.0, bt * _betacf(a, b, x) / a))
    return max(0.0, min(1.0, 1.0 - bt * _betacf(b, a, 1.0 - x) / b))


def beta_ppf(q: float, a: float, b: float, *, tol: float = 1e-9) -> float:
    """Inverse CDF (quantile) of Beta(a, b) via monotone bisection."""
    if not math.isfinite(q) or not (0.0 <= q <= 1.0):
        raise ValueError("Quantile q must be finite and in [0, 1]")
    if not math.isfinite(a) or not math.isfinite(b) or a <= 0.0 or b <= 0.0:
        raise ValueError("Beta parameters a and b must be finite and positive")
    if not math.isfinite(tol) or tol <= 0.0:
        raise ValueError("tol must be finite and positive")
    if q == 0.0:
        return 0.0
    if q == 1.0:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if regularized_incomplete_beta(mid, a, b) < q:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)


def _log_beta_fn(a: float, b: float) -> float:
    return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)


def changepoint_bayes_factor(
    baseline_failures: int,
    baseline_trials: int,
    recent_failures: int,
    recent_trials: int,
    *,
    prior_alpha: float = 1.0,
    prior_beta: float = 1.0,
) -> float:
    """Compute exact Bayes factor BF_10 = P(data|step change) / P(data|stationary)."""
    if (
        not math.isfinite(prior_alpha)
        or not math.isfinite(prior_beta)
        or prior_alpha <= 0.0
        or prior_beta <= 0.0
    ):
        raise ValueError("prior_alpha and prior_beta must be finite and positive")
    if baseline_trials < 0 or recent_trials < 0:
        raise ValueError("Trial counts must be non-negative")
    if not (0 <= baseline_failures <= baseline_trials):
        raise ValueError("baseline_failures out of range")
    if not (0 <= recent_failures <= recent_trials):
        raise ValueError("recent_failures out of range")
    if baseline_trials == 0 or recent_trials == 0:
        return 1.0

    # Marginal likelihood under H0 (single shared p).
    f_tot = baseline_failures + recent_failures
    n_tot = baseline_trials + recent_trials
    log_m0 = _log_beta_fn(prior_alpha + f_tot, prior_beta + n_tot - f_tot) - _log_beta_fn(
        prior_alpha, prior_beta
    )

    # Marginal likelihood under H1 (independent p_base, p_recent).
    log_m1_base = _log_beta_fn(
        prior_alpha + baseline_failures, prior_beta + baseline_trials - baseline_failures
    ) - _log_beta_fn(prior_alpha, prior_beta)
    log_m1_rec = _log_beta_fn(
        prior_alpha + recent_failures, prior_beta + recent_trials - recent_failures
    ) - _log_beta_fn(prior_alpha, prior_beta)

    log_bf = (log_m1_base + log_m1_rec) - log_m0
    # Guard math.exp overflow for extreme deterministic shifts.
    return math.exp(min(log_bf, 50.0))


def classify_test_failure_mode(
    test_id: str,
    failures: int,
    trials: int,
    *,
    prior_alpha: float = 1.0,
    prior_beta: float = 1.0,
    pass_threshold: float = 0.05,
    regression_threshold: float = 0.85,
    credible_level: float = 0.95,
    baseline_failures: int | None = None,
    baseline_trials: int | None = None,
    bf_shift_threshold: float = 10.0,
) -> dict[str, Any]:
    """Classify a test into STABLE_PASS, INTERMITTENT_FLAKE, or DETERMINISTIC_REGRESSION."""
    if trials < 0 or failures < 0 or failures > trials:
        raise ValueError("Invalid (failures, trials) counts")
    if (
        not math.isfinite(prior_alpha)
        or not math.isfinite(prior_beta)
        or prior_alpha <= 0.0
        or prior_beta <= 0.0
    ):
        raise ValueError("prior_alpha and prior_beta must be finite and positive")
    if (
        not math.isfinite(pass_threshold)
        or not math.isfinite(regression_threshold)
        or not (0.0 < pass_threshold < regression_threshold < 1.0)
    ):
        raise ValueError("Thresholds must be finite and satisfy 0 < pass < regression < 1")
    if not math.isfinite(credible_level) or not (0.0 < credible_level < 1.0):
        raise ValueError("credible_level must be finite and in (0, 1)")
    if not math.isfinite(bf_shift_threshold) or bf_shift_threshold <= 0.0:
        raise ValueError("bf_shift_threshold must be finite and positive")

    bf_shift = 1.0
    use_recent_only = False
    if baseline_failures is not None and baseline_trials is not None:
        bf_shift = changepoint_bayes_factor(
            baseline_failures,
            baseline_trials,
            failures,
            trials,
            prior_alpha=prior_alpha,
            prior_beta=prior_beta,
        )
        # If evidence strongly favors a regime change, score the recent window directly.
        if bf_shift >= bf_shift_threshold:
            use_recent_only = True
            post_a = prior_alpha + failures
            post_b = prior_beta + (trials - failures)
        else:
            post_a = prior_alpha + baseline_failures + failures
            post_b = prior_beta + (baseline_trials + trials - baseline_failures - failures)
    else:
        post_a = prior_alpha + failures
        post_b = prior_beta + (trials - failures)

    post_mean = post_a / (post_a + post_b)
    tail = 0.5 * (1.0 - credible_level)
    ci_low = beta_ppf(tail, post_a, post_b)
    ci_high = beta_ppf(1.0 - tail, post_a, post_b)

    p_stable = regularized_incomplete_beta(pass_threshold, post_a, post_b)
    p_below_reg = regularized_incomplete_beta(regression_threshold, post_a, post_b)
    p_flake = max(0.0, p_below_reg - p_stable)
    p_reg = max(0.0, 1.0 - p_below_reg)

    probs = {
        "STABLE_PASS": p_stable,
        "INTERMITTENT_FLAKE": p_flake,
        "DETERMINISTIC_REGRESSION": p_reg,
    }
    label = max(probs, key=lambda k: probs[k])
    if use_recent_only and trials >= 3 and failures == trials:
        label = "DETERMINISTIC_REGRESSION"

    return {
        "test_id": test_id,
        "label": label,
        "posterior_alpha": round(post_a, 3),
        "posterior_beta": round(post_b, 3),
        "posterior_mean": round(post_mean, 4),
        "credible_interval": [round(ci_low, 4), round(ci_high, 4)],
        "probabilities": {k: round(v, 4) for k, v in probs.items()},
        "changepoint_bayes_factor": round(bf_shift, 4),
        "regime_shift_detected": use_recent_only,
    }


def run_demo() -> dict[str, Any]:
    """Run deterministic offline classification of four canonical test histories."""
    cases = [
        classify_test_failure_mode("test_healthy", failures=0, trials=60),
        classify_test_failure_mode("test_intermittent_net", failures=9, trials=40),
        classify_test_failure_mode("test_hard_break", failures=25, trials=25),
        classify_test_failure_mode(
            "test_fresh_regression",
            failures=6,
            trials=6,
            baseline_failures=0,
            baseline_trials=50,
        ),
    ]
    return {
        "module": MODULE_META["id"],
        "offline": True,
        "mode": "OFFLINE_SYNTHETIC",
        "classifications": cases,
    }
