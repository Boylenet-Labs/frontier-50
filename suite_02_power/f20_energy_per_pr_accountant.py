"""F20: Energy-per-PR (Wh/PR) & Joules-per-passing-test (J/test) accountant.

Pure Python stdlib, offline accounting only. Integrates measured power traces
over CI run windows using exact trapezoidal quadrature within contiguous
measured spans only. Unmeasured intervals (gaps > max_gap_s or outside trace
bounds) are explicitly labeled UNKNOWN with zero speculative watt credit.
"""

from __future__ import annotations

import itertools
import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

MODULE_META: dict[str, Any] = {
    "id": "f20_energy_per_pr_accountant",
    "idea_number": 20,
    "name": "Energy-per-PR & Joules-per-Passing-Test Accountant",
    "category": "energy_economics",
    "summary": (
        "Joins CI run windows with measured power traces to report Wh/PR and "
        "J/passing-test while strictly labeling unmeasured gaps UNKNOWN with "
        "zero speculative watt credit."
    ),
    "status": "VERIFIED",
    "offline": True,
}


@dataclass(frozen=True)
class PowerSample:
    """Single measured host power sample."""

    timestamp_s: float
    watts: float

    def validate(self) -> None:
        if not math.isfinite(self.timestamp_s):
            raise ValueError("timestamp_s must be finite")
        if self.watts < 0 or not math.isfinite(self.watts):
            raise ValueError("watts must be finite and >= 0")


@dataclass(frozen=True)
class CIRun:
    """CI execution interval linked to a PR and host power stream."""

    run_id: str
    pr_id: str
    host_id: str
    start_s: float
    end_s: float
    tests_passed: int
    tests_total: int

    def validate(self) -> None:
        if not self.run_id or not self.pr_id or not self.host_id:
            raise ValueError("run_id, pr_id, and host_id must be non-empty")
        if not math.isfinite(self.start_s) or not math.isfinite(self.end_s):
            raise ValueError("start_s and end_s must be finite")
        if self.end_s <= self.start_s:
            raise ValueError("end_s must be > start_s")
        if self.tests_passed < 0 or self.tests_total < self.tests_passed:
            raise ValueError("tests_passed/tests_total counts are invalid")


def _integrate_window_strict(
    samples: Sequence[PowerSample],
    start_s: float,
    end_s: float,
    max_gap_s: float,
) -> tuple[float, float]:
    """Integrate Joules strictly inside measured contiguous spans (dt <= max_gap_s).

    Returns (measured_joules, measured_seconds).
    """
    if len(samples) < 2:
        return (0.0, 0.0)
    joules = 0.0
    measured_s = 0.0
    for s0, s1 in itertools.pairwise(samples):
        dt = s1.timestamp_s - s0.timestamp_s
        if dt <= 0.0 or dt > max_gap_s + 1e-12:
            # Unmeasured gap: never interpolate across or grant speculative watts.
            continue
        ov_start = max(start_s, s0.timestamp_s)
        ov_end = min(end_s, s1.timestamp_s)
        if ov_end <= ov_start:
            continue
        f0 = (ov_start - s0.timestamp_s) / dt
        f1 = (ov_end - s0.timestamp_s) / dt
        p0 = s0.watts + f0 * (s1.watts - s0.watts)
        p1 = s0.watts + f1 * (s1.watts - s0.watts)
        seg_dt = ov_end - ov_start
        joules += 0.5 * (p0 + p1) * seg_dt
        measured_s += seg_dt
    return (joules, measured_s)


def account_energy_per_pr(
    runs: Sequence[CIRun],
    power_traces: dict[str, Sequence[PowerSample]],
    *,
    max_gap_s: float = 15.0,
    tariff_usd_per_kwh: float = 0.22,
    coverage_eps_s: float = 1e-6,
    synthetic: bool = False,
    input_provenance: str | None = None,
) -> dict[str, Any]:
    """Compute Wh/PR and J/passing-test with explicit UNKNOWN gap handling."""
    if max_gap_s <= 0 or not math.isfinite(max_gap_s):
        raise ValueError("max_gap_s must be finite and > 0")
    if tariff_usd_per_kwh < 0 or not math.isfinite(tariff_usd_per_kwh):
        raise ValueError("tariff_usd_per_kwh must be finite and >= 0")
    if not math.isfinite(coverage_eps_s) or not (0.0 <= coverage_eps_s <= 1.0):
        raise ValueError("coverage_eps_s must be finite and in [0, 1]")

    provenance = input_provenance or (
        "synthetic_fixture" if synthetic else "caller_supplied_trace"
    )
    full_status = "SIMULATED_SYNTHETIC_DEMO" if synthetic else "MEASURED"
    s_key = "simulated_s" if synthetic else "measured_s"
    j_key = "simulated_joules" if synthetic else "measured_joules"
    wh_key = "simulated_wh" if synthetic else "measured_wh"
    lb_wh_key = "simulated_lower_bound_wh" if synthetic else "measured_lower_bound_wh"

    sorted_traces: dict[str, list[PowerSample]] = {}
    for host_id, raw in power_traces.items():
        validated = list(raw)
        for sample in validated:
            sample.validate()
        validated.sort(key=lambda s: s.timestamp_s)
        sorted_traces[host_id] = validated

    seen_runs: set[str] = set()
    run_reports: list[dict[str, Any]] = []
    runs_by_pr: dict[str, list[dict[str, Any]]] = {}

    for run in runs:
        run.validate()
        if run.run_id in seen_runs:
            raise ValueError(f"duplicate run_id: {run.run_id}")
        seen_runs.add(run.run_id)

        duration_s = run.end_s - run.start_s
        trace = sorted_traces.get(run.host_id, [])
        integrated_j, covered_s = _integrate_window_strict(
            trace, run.start_s, run.end_s, max_gap_s
        )
        integrated_wh = integrated_j / 3600.0
        unmeasured_s = max(0.0, duration_s - covered_s)
        coverage = min(1.0, covered_s / duration_s)

        if covered_s > 0.0 and unmeasured_s <= min(coverage_eps_s, duration_s * 1e-3):
            status = full_status
            total_wh: float | str = round(integrated_wh, 6)
            j_per_test: float | str = (
                round(integrated_j / run.tests_passed, 3)
                if run.tests_passed > 0
                else "UNKNOWN"
            )
        elif covered_s > 0.0:
            status = "PARTIAL_UNKNOWN"
            total_wh = "UNKNOWN"
            j_per_test = "UNKNOWN"
        else:
            status = "UNKNOWN"
            total_wh = "UNKNOWN"
            j_per_test = "UNKNOWN"

        rec: dict[str, Any] = {
            "run_id": run.run_id,
            "pr_id": run.pr_id,
            "host_id": run.host_id,
            "duration_s": round(duration_s, 3),
            s_key: round(covered_s, 3),
            "unmeasured_s": round(unmeasured_s, 3),
            "coverage_ratio": round(coverage, 5),
            "tests_passed": run.tests_passed,
            "tests_total": run.tests_total,
            "measurement_status": status,
            "synthetic": synthetic,
            "input_provenance": provenance,
            j_key: round(integrated_j, 3),
            wh_key: round(integrated_wh, 6),
            "total_wh": total_wh,
            "j_per_passing_test": j_per_test,
        }
        run_reports.append(rec)
        runs_by_pr.setdefault(run.pr_id, []).append(rec)

    pr_reports: dict[str, dict[str, Any]] = {}
    covered_pr_wh_values: list[float] = []
    covered_total_j_for_tests = 0.0
    covered_total_passed_tests = 0
    unknown_pr_ids: list[str] = []

    for pr_id in sorted(runs_by_pr):
        pr_runs = runs_by_pr[pr_id]
        all_covered = all(r["measurement_status"] == full_status for r in pr_runs)
        sum_j = sum(r[j_key] for r in pr_runs)
        sum_wh = sum_j / 3600.0
        sum_passed = sum(r["tests_passed"] for r in pr_runs)
        sum_dur = sum(r["duration_s"] for r in pr_runs)
        sum_cov_s = sum(r[s_key] for r in pr_runs)

        if all_covered:
            wh_per_pr: float | str = round(sum_wh, 6)
            j_per_pr_test: float | str = (
                round(sum_j / sum_passed, 3) if sum_passed > 0 else "UNKNOWN"
            )
            cost_usd: float | str = round((sum_wh / 1000.0) * tariff_usd_per_kwh, 6)
            pr_status = full_status
            covered_pr_wh_values.append(sum_wh)
            if sum_passed > 0:
                covered_total_j_for_tests += sum_j
                covered_total_passed_tests += sum_passed
        else:
            wh_per_pr = "UNKNOWN"
            j_per_pr_test = "UNKNOWN"
            cost_usd = "UNKNOWN"
            pr_status = "UNKNOWN"
            unknown_pr_ids.append(pr_id)

        pr_reports[pr_id] = {
            "pr_id": pr_id,
            "run_count": len(pr_runs),
            "measurement_status": pr_status,
            "synthetic": synthetic,
            "input_provenance": provenance,
            "coverage_ratio": round(sum_cov_s / sum_dur, 5) if sum_dur > 0 else 0.0,
            "tests_passed": sum_passed,
            lb_wh_key: round(sum_wh, 6),
            "wh_per_pr": wh_per_pr,
            "j_per_passing_test": j_per_pr_test,
            "energy_cost_usd": cost_usd,
        }

    if synthetic:
        summary: dict[str, Any] = {
            "synthetic": True,
            "input_provenance": provenance,
            "simulated_pr_count": len(covered_pr_wh_values),
            "unknown_pr_count": len(unknown_pr_ids),
            "unknown_pr_ids": unknown_pr_ids,
            "mean_wh_per_simulated_pr": (
                round(statistics.fmean(covered_pr_wh_values), 6)
                if covered_pr_wh_values
                else "UNKNOWN"
            ),
            "median_wh_per_simulated_pr": (
                round(statistics.median(covered_pr_wh_values), 6)
                if covered_pr_wh_values
                else "UNKNOWN"
            ),
            "weighted_j_per_passing_test_simulated_only": (
                round(covered_total_j_for_tests / covered_total_passed_tests, 3)
                if covered_total_passed_tests > 0
                else "UNKNOWN"
            ),
            "speculative_watt_credit_wh": 0.0,
        }
    else:
        summary = {
            "synthetic": False,
            "input_provenance": provenance,
            "measured_pr_count": len(covered_pr_wh_values),
            "unknown_pr_count": len(unknown_pr_ids),
            "unknown_pr_ids": unknown_pr_ids,
            "mean_wh_per_measured_pr": (
                round(statistics.fmean(covered_pr_wh_values), 6)
                if covered_pr_wh_values
                else "UNKNOWN"
            ),
            "median_wh_per_measured_pr": (
                round(statistics.median(covered_pr_wh_values), 6)
                if covered_pr_wh_values
                else "UNKNOWN"
            ),
            "weighted_j_per_passing_test_measured_only": (
                round(covered_total_j_for_tests / covered_total_passed_tests, 3)
                if covered_total_passed_tests > 0
                else "UNKNOWN"
            ),
            "speculative_watt_credit_wh": 0.0,
        }

    return {
        "module": MODULE_META["id"],
        "mode": "OFFLINE_SYNTHETIC_DEMO" if synthetic else "OFFLINE_ACCOUNTING",
        "offline": True,
        "synthetic": synthetic,
        "input_provenance": provenance,
        "max_gap_s": max_gap_s,
        "tariff_usd_per_kwh": tariff_usd_per_kwh,
        "runs": run_reports,
        "prs": pr_reports,
        "summary": summary,
    }


def run_demo() -> dict[str, Any]:
    """Deterministic offline synthetic demo using analytical sin/cos fixture traces."""
    # Synthetic Host A fixture: continuous 5s polling from t=0..240s with a gap in 140..190s.
    trace_a = [
        PowerSample(float(t), 180.0 + 25.0 * math.sin(t / 30.0))
        for t in range(0, 145, 5)
    ] + [
        PowerSample(float(t), 175.0 + 10.0 * math.cos(t / 25.0))
        for t in range(190, 245, 5)
    ]
    # Synthetic Host B fixture: continuous 5s polling from t=0..120s.
    trace_b = [PowerSample(float(t), 220.0) for t in range(0, 125, 5)]

    runs = [
        CIRun("run_101", "PR-101", "host_a", 10.0, 130.0, tests_passed=120, tests_total=120),
        CIRun("run_102", "PR-102", "host_b", 20.0, 80.0, tests_passed=60, tests_total=60),
        CIRun("run_103", "PR-103", "host_a", 120.0, 210.0, tests_passed=90, tests_total=90),
        CIRun("run_104", "PR-104", "host_unmetered", 0.0, 60.0, tests_passed=40, tests_total=40),
    ]
    return account_energy_per_pr(
        runs,
        {"host_a": trace_a, "host_b": trace_b},
        max_gap_s=15.0,
        synthetic=True,
        input_provenance="synthetic_fixture",
    )
