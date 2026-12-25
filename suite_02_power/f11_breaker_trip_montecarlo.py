"""F11: Dual-circuit thermal-magnetic I^2*t breaker-trip Monte Carlo simulator.

Pure Python stdlib, offline simulation only. Models 15A (1440W continuous /
1800W rated) and 20A (1920W continuous / 2400W rated) 120V AC branch circuits
with first-order thermal-magnetic inverse-time trip integration, seeded RNG,
and exact mixture-coupled correlated burst arrivals across circuits.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any

MODULE_META: dict[str, Any] = {
    "id": "f11_breaker_trip_montecarlo",
    "idea_number": 11,
    "name": "Dual-Circuit I^2*t Breaker-Trip Risk Monte Carlo",
    "category": "electrical_safety",
    "summary": (
        "Seeded Monte Carlo simulator for 15A (1440W/1800W) and 20A "
        "(1920W/2400W) thermal-magnetic I^2*t breaker trips with correlated "
        "cross-circuit burst arrivals."
    ),
    "status": "VERIFIED",
    "offline": True,
}


@dataclass(frozen=True)
class CircuitSpec:
    """Electrical and thermal-magnetic parameters for a branch circuit."""

    name: str
    rated_amps: float
    voltage_v: float = 120.0
    continuous_derate: float = 0.80
    power_factor: float = 1.0
    base_watts: float = 0.0
    noise_std_watts: float = 0.0
    burst_watts_mean: float = 0.0
    burst_watts_std: float = 0.0
    burst_duration_steps: int = 1
    thermal_tau_s: float = 600.0
    thermal_trip_threshold: float = 1.21
    magnetic_trip_mult: float = 5.0

    @property
    def continuous_limit_w(self) -> float:
        return self.rated_amps * self.voltage_v * self.continuous_derate * self.power_factor

    @property
    def rated_limit_w(self) -> float:
        return self.rated_amps * self.voltage_v * self.power_factor

    def validate(self) -> None:
        if not self.name:
            raise ValueError("circuit name must be non-empty")
        if not math.isfinite(self.rated_amps) or self.rated_amps <= 0:
            raise ValueError("rated_amps must be finite and > 0")
        if not math.isfinite(self.voltage_v) or self.voltage_v <= 0:
            raise ValueError("voltage_v must be finite and > 0")
        if not math.isfinite(self.continuous_derate) or not (0.0 < self.continuous_derate <= 1.0):
            raise ValueError("continuous_derate must be finite and in (0, 1]")
        if not math.isfinite(self.power_factor) or not (0.0 < self.power_factor <= 1.0):
            raise ValueError("power_factor must be finite and in (0, 1]")
        if (
            not math.isfinite(self.base_watts)
            or not math.isfinite(self.noise_std_watts)
            or self.base_watts < 0
            or self.noise_std_watts < 0
        ):
            raise ValueError("base_watts and noise_std_watts must be finite and >= 0")
        if (
            not math.isfinite(self.burst_watts_mean)
            or not math.isfinite(self.burst_watts_std)
            or self.burst_watts_mean < 0
            or self.burst_watts_std < 0
        ):
            raise ValueError("burst watts parameters must be finite and >= 0")
        if self.burst_duration_steps < 1:
            raise ValueError("burst_duration_steps must be >= 1")
        if not math.isfinite(self.thermal_tau_s) or self.thermal_tau_s <= 0:
            raise ValueError("thermal_tau_s must be finite and > 0")
        if not math.isfinite(self.thermal_trip_threshold) or self.thermal_trip_threshold <= 1.0:
            raise ValueError("thermal_trip_threshold must be finite and > 1.0")
        if not math.isfinite(self.magnetic_trip_mult) or self.magnetic_trip_mult <= 1.0:
            raise ValueError("magnetic_trip_mult must be finite and > 1.0")


def standard_15a_circuit(**overrides: Any) -> CircuitSpec:
    """Return a standard 15A / 120V circuit (1440W continuous, 1800W rated)."""
    params: dict[str, Any] = {"name": "circuit_15a", "rated_amps": 15.0}
    params.update(overrides)
    return CircuitSpec(**params)


def standard_20a_circuit(**overrides: Any) -> CircuitSpec:
    """Return a standard 20A / 120V circuit (1920W continuous, 2400W rated)."""
    params: dict[str, Any] = {"name": "circuit_20a", "rated_amps": 20.0}
    params.update(overrides)
    return CircuitSpec(**params)


def wilson_ci_95(successes: int, total: int) -> tuple[float, float]:
    """Compute the 95% Wilson score confidence interval for a proportion."""
    if total < 0:
        raise ValueError("total must be >= 0")
    if total == 0:
        return (0.0, 0.0)
    if not (0 <= successes <= total):
        raise ValueError("successes must be in [0, total]")
    z = 1.959963984540054
    p_hat = successes / total
    denom = 1.0 + (z * z) / total
    center = (p_hat + (z * z) / (2.0 * total)) / denom
    half = (
        z
        * math.sqrt(
            (p_hat * (1.0 - p_hat) / total) + (z * z) / (4.0 * total * total)
        )
        / denom
    )
    return (max(0.0, center - half), min(1.0, center + half))


def _percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = q * (len(sorted_vals) - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def analytic_thermal_trip_time_s(
    current_a: float,
    spec: CircuitSpec,
    initial_thermal_state: float = 0.0,
) -> float | None:
    """Closed-form time to thermal trip at constant current, or None if safe.

    Uses the first-order bimetal ODE:
        tau * d(theta)/dt = (I / I_rated)^2 - theta
    with trip when theta >= thermal_trip_threshold.
    """
    spec.validate()
    if current_a < 0 or not math.isfinite(current_a):
        raise ValueError("current_a must be finite and >= 0")
    if initial_thermal_state < 0 or not math.isfinite(initial_thermal_state):
        raise ValueError("initial_thermal_state must be finite and >= 0")
    if initial_thermal_state >= spec.thermal_trip_threshold:
        return 0.0
    if current_a >= spec.magnetic_trip_mult * spec.rated_amps:
        return 0.0
    ratio_sq = (current_a / spec.rated_amps) ** 2
    if ratio_sq <= spec.thermal_trip_threshold:
        return None
    numerator = ratio_sq - spec.thermal_trip_threshold
    denominator = ratio_sq - initial_thermal_state
    return -spec.thermal_tau_s * math.log(numerator / denominator)


def _sample_correlated_pair(
    rng: random.Random, prob: float, rho: float
) -> tuple[bool, bool]:
    """Exact mixture coupling: marginal=prob, Pearson corr=rho in [0, 1]."""
    if prob <= 0.0:
        return (False, False)
    if prob >= 1.0:
        return (True, True)
    if rng.random() < rho:
        shared = rng.random() < prob
        return (shared, shared)
    return (rng.random() < prob, rng.random() < prob)


def simulate_dual_circuit(
    circuit_a: CircuitSpec,
    circuit_b: CircuitSpec,
    *,
    trials: int = 1000,
    steps: int = 360,
    dt_s: float = 10.0,
    burst_prob_per_step: float = 0.01,
    correlation_rho: float = 0.35,
    seed: int = 20261225,
    preload_steady_state: bool = True,
) -> dict[str, Any]:
    """Run a seeded dual-circuit thermal-magnetic I^2*t Monte Carlo simulation."""
    circuit_a.validate()
    circuit_b.validate()
    if circuit_a.name == circuit_b.name:
        raise ValueError(f"duplicate circuit name: {circuit_a.name}")
    if trials < 1:
        raise ValueError("trials must be >= 1")
    if steps < 1:
        raise ValueError("steps must be >= 1")
    if not math.isfinite(dt_s) or dt_s <= 0:
        raise ValueError("dt_s must be finite and > 0")
    if not math.isfinite(burst_prob_per_step) or not (0.0 <= burst_prob_per_step <= 1.0):
        raise ValueError("burst_prob_per_step must be finite and in [0, 1]")
    if not math.isfinite(correlation_rho) or not (0.0 <= correlation_rho <= 1.0):
        raise ValueError("correlation_rho must be finite and in [0, 1]")

    rng = random.Random(seed)
    specs = (circuit_a, circuit_b)
    decays = tuple(math.exp(-dt_s / s.thermal_tau_s) for s in specs)

    trip_counts = [0, 0]
    thermal_trips = [0, 0]
    magnetic_trips = [0, 0]
    over_cont_counts = [0, 0]
    over_rated_counts = [0, 0]
    any_trip_count = 0
    both_trip_count = 0
    max_watts_samples: list[list[float]] = [[], []]
    i2t_excess_samples: list[list[float]] = [[], []]
    trip_times: list[list[float]] = [[], []]
    observed_joint_bursts = 0
    observed_burst_a = 0
    observed_burst_b = 0

    for _ in range(trials):
        theta = [0.0, 0.0]
        if preload_steady_state:
            for idx, spec in enumerate(specs):
                i_base = spec.base_watts / (spec.voltage_v * spec.power_factor)
                theta[idx] = (i_base / spec.rated_amps) ** 2

        active_bursts: list[list[list[float]]] = [[], []]  # [remaining_steps, watts]
        tripped = [False, False]
        hit_cont = [False, False]
        hit_rated = [False, False]
        max_w = [0.0, 0.0]
        i2t_excess = [0.0, 0.0]

        for step_idx in range(steps):
            trig_a, trig_b = _sample_correlated_pair(
                rng, burst_prob_per_step, correlation_rho
            )
            if trig_a:
                observed_burst_a += 1
            if trig_b:
                observed_burst_b += 1
            if trig_a and trig_b:
                observed_joint_bursts += 1

            for idx, (spec, triggered) in enumerate(zip(specs, (trig_a, trig_b))):
                if triggered and spec.burst_watts_mean > 0.0:
                    amp = max(
                        0.0,
                        rng.gauss(spec.burst_watts_mean, spec.burst_watts_std)
                        if spec.burst_watts_std > 0.0
                        else spec.burst_watts_mean,
                    )
                    active_bursts[idx].append([float(spec.burst_duration_steps), amp])

                burst_sum = 0.0
                next_bursts: list[list[float]] = []
                for entry in active_bursts[idx]:
                    burst_sum += entry[1]
                    entry[0] -= 1.0
                    if entry[0] > 0.0:
                        next_bursts.append(entry)
                active_bursts[idx] = next_bursts

                noise = (
                    rng.gauss(0.0, spec.noise_std_watts)
                    if spec.noise_std_watts > 0.0
                    else 0.0
                )
                watts = max(0.0, spec.base_watts + noise + burst_sum)
                max_w[idx] = max(max_w[idx], watts)
                if watts > spec.continuous_limit_w:
                    hit_cont[idx] = True
                if watts > spec.rated_limit_w:
                    hit_rated[idx] = True

                current_a = watts / (spec.voltage_v * spec.power_factor)
                excess_i2 = current_a * current_a - spec.rated_amps * spec.rated_amps
                if excess_i2 > 0.0:
                    i2t_excess[idx] += excess_i2 * dt_s

                if not tripped[idx]:
                    if current_a >= spec.magnetic_trip_mult * spec.rated_amps:
                        tripped[idx] = True
                        magnetic_trips[idx] += 1
                        trip_times[idx].append((step_idx + 1) * dt_s)
                    else:
                        ratio_sq = (current_a / spec.rated_amps) ** 2
                        decay = decays[idx]
                        theta[idx] = theta[idx] * decay + ratio_sq * (1.0 - decay)
                        if theta[idx] >= spec.thermal_trip_threshold:
                            tripped[idx] = True
                            thermal_trips[idx] += 1
                            trip_times[idx].append((step_idx + 1) * dt_s)

        for idx in (0, 1):
            if tripped[idx]:
                trip_counts[idx] += 1
            if hit_cont[idx]:
                over_cont_counts[idx] += 1
            if hit_rated[idx]:
                over_rated_counts[idx] += 1
            max_watts_samples[idx].append(max_w[idx])
            i2t_excess_samples[idx].append(i2t_excess[idx])

        if tripped[0] or tripped[1]:
            any_trip_count += 1
        if tripped[0] and tripped[1]:
            both_trip_count += 1

    total_steps = trials * steps
    p_a = observed_burst_a / total_steps
    p_b = observed_burst_b / total_steps
    p_ab = observed_joint_bursts / total_steps
    denom = math.sqrt(max(0.0, p_a * (1.0 - p_a) * p_b * (1.0 - p_b)))
    empirical_corr = (p_ab - p_a * p_b) / denom if denom > 0.0 else 0.0

    circuit_results: dict[str, dict[str, Any]] = {}
    for idx, spec in enumerate(specs):
        sorted_max = sorted(max_watts_samples[idx])
        mean_ttt = (
            sum(trip_times[idx]) / len(trip_times[idx])
            if trip_times[idx]
            else None
        )
        circuit_results[spec.name] = {
            "rated_amps": spec.rated_amps,
            "continuous_limit_w": round(spec.continuous_limit_w, 2),
            "rated_limit_w": round(spec.rated_limit_w, 2),
            "p_trip": round(trip_counts[idx] / trials, 6),
            "p_trip_ci95": [round(x, 6) for x in wilson_ci_95(trip_counts[idx], trials)],
            "p_thermal_trip": round(thermal_trips[idx] / trials, 6),
            "p_magnetic_trip": round(magnetic_trips[idx] / trials, 6),
            "p_over_continuous": round(over_cont_counts[idx] / trials, 6),
            "p_over_rated": round(over_rated_counts[idx] / trials, 6),
            "max_watts_p95": round(_percentile(sorted_max, 0.95), 2),
            "max_watts_p99": round(_percentile(sorted_max, 0.99), 2),
            "mean_i2t_excess_a2s": round(sum(i2t_excess_samples[idx]) / trials, 2),
            "mean_time_to_trip_s": round(mean_ttt, 2) if mean_ttt is not None else None,
        }

    return {
        "module": MODULE_META["id"],
        "mode": "OFFLINE_SIMULATION",
        "offline": True,
        "seed": seed,
        "trials": trials,
        "horizon_s": round(steps * dt_s, 2),
        "dt_s": dt_s,
        "burst_prob_per_step": burst_prob_per_step,
        "correlation_rho": correlation_rho,
        "empirical_burst_correlation": round(empirical_corr, 4),
        "p_any_circuit_trip": round(any_trip_count / trials, 6),
        "p_any_circuit_trip_ci95": [
            round(x, 6) for x in wilson_ci_95(any_trip_count, trials)
        ],
        "p_both_circuits_trip": round(both_trip_count / trials, 6),
        "circuits": circuit_results,
    }


def run_demo() -> dict[str, Any]:
    """Deterministic offline demo comparing a loaded 15A and 20A branch pair."""
    c15 = standard_15a_circuit(
        name="rack_a_15a",
        base_watts=1260.0,
        noise_std_watts=55.0,
        burst_watts_mean=980.0,
        burst_watts_std=140.0,
        burst_duration_steps=18,
        power_factor=0.97,
    )
    c20 = standard_20a_circuit(
        name="rack_b_20a",
        base_watts=1560.0,
        noise_std_watts=70.0,
        burst_watts_mean=1150.0,
        burst_watts_std=160.0,
        burst_duration_steps=16,
        power_factor=0.97,
    )
    return simulate_dual_circuit(
        c15,
        c20,
        trials=400,
        steps=180,
        dt_s=10.0,
        burst_prob_per_step=0.025,
        correlation_rho=0.45,
        seed=20261225,
    )
