"""Comprehensive test suite for Boylenet Frontier Suite 2 (Ideas #11-#20)."""

from __future__ import annotations

import ast
import json
import math
import pathlib
import sys

import pytest

from suite_02_power import (
    f11_breaker_trip_montecarlo as f11,
)
from suite_02_power import (
    f12_peukert_ups_soh as f12,
)
from suite_02_power import (
    f13_ups_lag_correlator as f13,
)
from suite_02_power import (
    f14_psu_efficiency_balancer as f14,
)
from suite_02_power import (
    f15_thermal_load_shedder as f15,
)
from suite_02_power import (
    f16_tou_carbon_shifter as f16,
)
from suite_02_power import (
    f17_idle_vampire_detector as f17,
)
from suite_02_power import (
    f18_cold_boot_stagger_planner as f18,
)
from suite_02_power import (
    f19_sensor_fault_cusum as f19,
)
from suite_02_power import (
    f20_energy_per_pr_accountant as f20,
)
from suite_02_power import (
    suite_registry,
)

# --- Suite registry & metadata contract ---


def test_registry_exports_ten_verified_modules() -> None:
    assert len(suite_registry.MODULES) == 10
    seen_ids: set[str] = set()
    for mod in suite_registry.MODULES:
        meta = mod.MODULE_META
        for key in ("id", "name", "category", "summary", "status"):
            assert meta.get(key)
        assert meta["status"] == "VERIFIED"
        assert meta["id"] not in seen_ids
        seen_ids.add(meta["id"])


def test_run_all_deterministic_offline_and_json_serializable() -> None:
    out1 = suite_registry.run_all()
    out2 = suite_registry.run_all()
    assert out1 == out2
    assert out1["suite"] == "suite_02_power"
    assert out1["offline"] is True
    assert out1["module_count"] == 10
    assert len(out1["results"]) == 10
    for result in out1["results"].values():
        assert result["offline"] is True
    # Must serialize cleanly to strict JSON (no NaN/Inf).
    json.dumps(out1, allow_nan=False)


def test_modules_use_pure_stdlib_only() -> None:
    stdlib = set(sys.stdlib_module_names)
    suite_dir = pathlib.Path(__file__).resolve().parent.parent
    local_mods = {p.stem for p in suite_dir.glob("*.py")} | {"suite_02_power"}
    for py_file in sorted(suite_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=py_file.name)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    assert top in stdlib or top in local_mods, (
                        f"{py_file.name} imports non-stdlib {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                top = node.module.split(".", 1)[0]
                assert top in stdlib or top in local_mods, (
                    f"{py_file.name} imports non-stdlib {node.module}"
                )


# --- F11: Dual-circuit I^2*t breaker-trip Monte Carlo ---


def test_f11_standard_circuit_limits_and_analytic_trip_times() -> None:
    c15 = f11.standard_15a_circuit()
    c20 = f11.standard_20a_circuit()
    assert c15.continuous_limit_w == pytest.approx(1440.0)
    assert c15.rated_limit_w == pytest.approx(1800.0)
    assert c20.continuous_limit_w == pytest.approx(1920.0)
    assert c20.rated_limit_w == pytest.approx(2400.0)

    # Steady 1.0x rated current must never trip thermally.
    assert f11.analytic_thermal_trip_time_s(15.0, c15) is None
    # Steady 1.35x rated current matches exact closed-form ODE solution.
    expected = -c15.thermal_tau_s * math.log(
        (1.35**2 - c15.thermal_trip_threshold) / (1.35**2)
    )
    assert f11.analytic_thermal_trip_time_s(15.0 * 1.35, c15) == pytest.approx(expected)
    # Magnetic instantaneous trip -> 0.0s.
    assert f11.analytic_thermal_trip_time_s(15.0 * 5.0, c15) == 0.0


def test_f11_seeded_determinism_and_correlation_response() -> None:
    c15 = f11.standard_15a_circuit(
        base_watts=1000.0, burst_watts_mean=600.0, burst_duration_steps=4
    )
    c20 = f11.standard_20a_circuit(
        base_watts=1300.0, burst_watts_mean=750.0, burst_duration_steps=4
    )
    uncorr = f11.simulate_dual_circuit(
        c15, c20, trials=250, steps=120, burst_prob_per_step=0.05, correlation_rho=0.0, seed=42
    )
    corr = f11.simulate_dual_circuit(
        c15, c20, trials=250, steps=120, burst_prob_per_step=0.05, correlation_rho=0.85, seed=42
    )
    uncorr_repeat = f11.simulate_dual_circuit(
        c15, c20, trials=250, steps=120, burst_prob_per_step=0.05, correlation_rho=0.0, seed=42
    )
    assert uncorr == uncorr_repeat
    assert corr["empirical_burst_correlation"] > uncorr["empirical_burst_correlation"] + 0.65


def test_f11_validation_rejects_invalid_inputs() -> None:
    bad_spec = f11.standard_15a_circuit(power_factor=0.0)
    with pytest.raises(ValueError):
        bad_spec.validate()
    c15 = f11.standard_15a_circuit()
    c20 = f11.standard_20a_circuit()
    with pytest.raises(ValueError):
        f11.simulate_dual_circuit(c15, c20, correlation_rho=1.5)


def test_f11_idle_circuits_never_trip() -> None:
    c15 = f11.standard_15a_circuit(base_watts=600.0)
    c20 = f11.standard_20a_circuit(base_watts=800.0)
    res = f11.simulate_dual_circuit(c15, c20, trials=100, steps=60, burst_prob_per_step=0.0)
    assert res["p_any_circuit_trip"] == 0.0
    assert res["p_both_circuits_trip"] == 0.0


# --- F12: Peukert UPS runtime, sag & SoH ---


def test_f12_peukert_exact_formula_and_soh_inversion() -> None:
    # k=1.0 reduces strictly to linear C/I.
    assert f12.peukert_runtime_hours(10.0, 5.0, 1.0, 20.0) == pytest.approx(2.0)
    # k>1.0 at high rate is strictly shorter than linear.
    t_peuk = f12.peukert_runtime_hours(9.0, 18.0, 1.25, 20.0)
    assert t_peuk < (9.0 / 18.0)

    bank = f12.BatteryBankSpec("bank", 24.0, 9.0, peukert_exponent=1.25, reference_hours=20.0)
    soh_true = 0.77
    meas_h = f12.peukert_runtime_hours(9.0 * soh_true, 20.0, 1.25, 20.0)
    assert f12.estimate_soh_from_discharge(bank, meas_h, 20.0, start_soc=1.0) == pytest.approx(
        soh_true
    )


def test_f12_voltage_collapse_sag_cutoff_and_depleted_edge_cases() -> None:
    bank = f12.BatteryBankSpec(
        "aged", 24.0, 9.0, base_internal_resistance_ohm=0.25, cutoff_voltage_v=21.0
    )
    # Extreme load triggers quadratic discriminant < 0 voltage collapse.
    collapse = f12.evaluate_ups_runtime(bank, load_ac_watts=1200.0, soh=1.0, soc=1.0)
    assert collapse["status"] == "VOLTAGE_COLLAPSE"
    assert collapse["voltage_collapse"] is True
    assert collapse["peukert_runtime_min"] == 0.0

    # Moderate load with high measured R_int trips low-voltage sag cutoff.
    sag = f12.evaluate_ups_runtime(
        bank, load_ac_watts=300.0, soh=0.9, soc=0.5, measured_resistance_ohm=0.35
    )
    assert sag["status"] == "SAG_CUTOFF"
    assert sag["sag_cutoff"] is True
    assert sag["peukert_runtime_min"] == 0.0

    # Depleted bank reports 0 runtime and positive recharge time.
    depleted = f12.evaluate_ups_runtime(bank, load_ac_watts=200.0, soh=0.9, soc=0.0)
    assert depleted["status"] == "DEPLETED"
    assert depleted["recharge_to_full"]["total_recharge_hours"] > 0.0


def test_f12_internal_resistance_and_invalid_inputs() -> None:
    assert f12.estimate_internal_resistance_ohm(25.2, 23.7, 15.0) == pytest.approx(0.1)
    with pytest.raises(ValueError):
        f12.estimate_internal_resistance_ohm(24.0, 25.0, 10.0)
    with pytest.raises(ValueError):
        f12.peukert_runtime_hours(9.0, 10.0, 0.8)


# --- F13: Multi-source UPS telemetry lag correlator ---


def test_f13_detects_fast_ups_sag_and_slow_ups_lag_in_band() -> None:
    demo = f13.run_demo()
    det = demo["detected"]
    fast_u = det["ups_fast_voltage_vs_rapl"]
    slow_u = det["ups_slow_power_vs_rapl"]
    assert fast_u["status"] == "OK"
    assert fast_u["correlation"] < -0.9
    assert abs(fast_u["lag_s"] - 2.0) <= 0.75
    assert slow_u["status"] == "OK"
    assert slow_u["correlation"] > 0.9
    # 48s transport lag + 6s ZOH polling hold => 50.5s effective group delay.
    assert abs(slow_u["lag_s"] - 50.5) <= 1.0
    assert det["ups_slow_in_expected_band"] is True

    # Pure 45.0s lag without ZOH hold recovers exact 45.0s.
    rapl = [100.0 + (150.0 if 40 <= t < 70 else 0.0) + (180.0 if 150 <= t < 180 else 0.0) for t in range(320)]
    delayed = [rapl[max(0, t - 45)] for t in range(320)]
    exact = f13.estimate_lag(rapl, delayed, dt_s=1.0, max_lag_s=90.0, expect_sign="positive")
    assert exact["status"] == "OK"
    assert abs(exact["lag_s"] - 45.0) <= 0.25


def test_f13_flat_signal_and_short_series_edge_cases() -> None:
    flat = [100.0] * 100
    ramp = [float(i) for i in range(100)]
    res_flat = f13.estimate_lag(flat, ramp, dt_s=1.0, max_lag_s=20.0)
    assert res_flat["status"] == "INSUFFICIENT_VARIANCE"
    assert res_flat["lag_s"] is None

    res_short = f13.estimate_lag([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], min_overlap=10)
    assert res_short["status"] == "INSUFFICIENT_SAMPLES"
    assert res_short["lag_s"] is None


def test_f13_resample_linear_and_align_timestamps() -> None:
    samples = [(0.0, 10.0), (10.0, 30.0), (20.0, 30.0)]
    assert f13.resample_linear(samples, [-1.0, 5.0, 15.0, 25.0]) == [10.0, 20.0, 30.0, 30.0]
    aligned = f13.align_timestamps([(60.0, 150.0), (65.0, 160.0)], lag_s=54.0)
    assert aligned == [(6.0, 150.0), (11.0, 160.0)]
    with pytest.raises(ValueError):
        f13.resample_linear([(10.0, 1.0), (5.0, 2.0)], [6.0])


# --- F14: 80+ Platinum PSU efficiency & redundant-pair balancer ---


def test_f14_curve_anchors_and_energy_conservation() -> None:
    assert f14.efficiency_at_fraction(0.20) == pytest.approx(0.90)
    assert f14.efficiency_at_fraction(0.50) == pytest.approx(0.92)
    assert f14.efficiency_at_fraction(1.00) == pytest.approx(0.89)
    psu = f14.PSUSpec()
    for dc in (0.0, 15.0, 100.0, 250.0, 420.0, 500.0):
        ac = f14.single_psu_ac_watts(dc, psu)
        assert ac >= dc


def test_f14_honest_500w_nameplate_vs_550w_hpe_gap() -> None:
    psu = f14.PSUSpec(nameplate_w=500.0, hpe_redundant_threshold_w=550.0)
    exact_500 = f14.optimize_redundant_pair(500.0, psu)
    assert exact_500["n_plus_1_safe"] is True
    assert exact_500["false_redundancy_gap"] is False

    gap_525 = f14.optimize_redundant_pair(525.0, psu)
    assert gap_525["n_plus_1_safe"] is False
    assert gap_525["false_redundancy_gap"] is True
    assert any("FALSE_REDUNDANCY_GAP" in w for w in gap_525["optimal"]["warnings"])

    infeasible = f14.optimize_redundant_pair(1050.0, psu)
    assert infeasible["feasible"] is False


def test_f14_single_active_saves_ac_at_light_load() -> None:
    psu = f14.PSUSpec(nameplate_w=500.0, standby_w=4.5)
    res = f14.optimize_redundant_pair(100.0, psu, allow_single_active=True)
    assert res["savings_vs_balanced_w"] > 0.0
    assert res["optimal"]["total_ac_w"] < res["balanced_50_50"]["total_ac_w"]
    assert res["n_plus_1_safe"] is True


# --- F15: Knapsack & priority-auction load-shedder ---


def test_f15_knapsack_dominates_greedy_and_enforces_hard_cap() -> None:
    # Classic 0/1 knapsack trap: greedy picks high density A(60W, 65) leaving 40W unused;
    # exact DP picks B(50W, 50) + C(50W, 50) = 100 utility!
    workloads = [
        f15.Workload("A", 60.0, 65.0, "NORMAL"),
        f15.Workload("B", 50.0, 50.0, "NORMAL"),
        f15.Workload("C", 50.0, 50.0, "NORMAL"),
    ]
    knap = f15.plan_load_shed(
        workloads, requested_budget_w=200.0, hard_power_cap_w=100.0, method="knapsack"
    )
    greedy = f15.plan_load_shed(
        workloads, requested_budget_w=200.0, hard_power_cap_w=100.0, method="priority_auction"
    )
    assert knap["requested_cap_clamped"] is True
    assert knap["total_kept_watts"] <= 100.0
    assert knap["total_utility"] == pytest.approx(100.0)
    assert greedy["total_utility"] == pytest.approx(65.0)


def test_f15_thermal_cap_and_critical_overbudget() -> None:
    workloads = [
        f15.Workload("crit", 150.0, 10.0, "CRITICAL", sheddable=False),
        f15.Workload("opt", 100.0, 50.0, "NORMAL"),
    ]
    # Thermal cap = (30 - 20) / 0.05 = 200W < hard cap 500W.
    res = f15.plan_load_shed(
        workloads,
        requested_budget_w=500.0,
        hard_power_cap_w=500.0,
        ambient_c=20.0,
        max_temp_c=30.0,
        thermal_resistance_c_per_w=0.05,
    )
    assert res["status"] == "OK"
    assert res["effective_cap_w"] == pytest.approx(200.0)
    assert res["kept_ids"] == ["crit"]
    assert res["predicted_temp_c"] <= 30.0

    # Critical exceeds hard cap -> refuses to weaken cap!
    over = f15.plan_load_shed(
        workloads, requested_budget_w=500.0, hard_power_cap_w=120.0
    )
    assert over["status"] == "CRITICAL_OVERBUDGET"
    assert over["deficit_w"] == pytest.approx(30.0)
    assert "DO_NOT_WEAKEN_HARD_CAP" in over["action"]


# --- F16: TOU, carbon & ambient-temperature batch shifter ---


def test_f16_shifts_jobs_off_peak_and_preserves_pinned() -> None:
    demo = f16.run_demo()
    assert demo["status"] == "OK"
    assert demo["cost_savings_usd"] > 0.0
    assert demo["cost_savings_pct"] > 30.0
    assert demo["optimized"]["cap_violations"] == []
    assert demo["optimized"]["starts"]["always_on_core"] == 0


def test_f16_infeasible_cases_and_monotonic_pue() -> None:
    assert f16.ambient_pue(30.0) > f16.ambient_pue(20.0) > f16.ambient_pue(15.0)
    assert f16.ambient_pue(10.0) == f16.ambient_pue(15.0)

    slots = [f16.TimeSlot(0, 0.2, 300.0, 20.0, slot_power_cap_w=100.0)]
    pinned_over = [
        f16.DeferrableJob("big", 150.0, 1, 0, 1, baseline_start_slot=0, deferrable=False)
    ]
    assert f16.shift_jobs(pinned_over, slots)["status"] == "INFEASIBLE_PINNED_OVER_CAP"

    defer_over = [
        f16.DeferrableJob("big", 150.0, 1, 0, 1, baseline_start_slot=0, deferrable=True)
    ]
    assert f16.shift_jobs(defer_over, slots)["status"] == "INFEASIBLE_NO_CAPACITY"


# --- F17: Idle-tax & vampire-watt detector (T4 P8 guard) ---


def test_f17_unconditionally_excludes_tesla_t4_variants_not_t4000() -> None:
    nodes = [
        f17.FleetNodeSample("vm_bool", "gpu", 90.0, 0.1, standby_draw_w=4.0, has_tesla_t4=True),
        f17.FleetNodeSample("vm_model", "gpu", 85.0, 0.2, standby_draw_w=4.0, gpu_model="NVIDIA Tesla T4"),
        f17.FleetNodeSample("vm_tag", "worker", 70.0, 0.0, standby_draw_w=3.0, tags=("p8_guard",)),
        f17.FleetNodeSample("host_t4000", "worker", 60.0, 1.0, standby_draw_w=5.0, gpu_model="Quadro T4000"),
    ]
    res = f17.detect_idle_vampires(nodes)
    guarded = set(res["fleet_idle_summary"]["tesla_t4_guarded_ids"])
    assert guarded == {"vm_bool", "vm_model", "vm_tag"}
    cand_ids = {c["node_id"] for c in res["standby_candidates"]}
    assert cand_ids == {"host_t4000"}
    assert "96C" in res["excluded_nodes"][0]["reason"]


def test_f17_unmeasured_standby_gets_zero_speculative_credit() -> None:
    nodes = [
        f17.FleetNodeSample("measured_a", "batch", 80.0, 1.0, standby_draw_w=5.0),
        f17.FleetNodeSample("unmeasured_b", "batch", 120.0, 0.5, standby_draw_w=None),
        f17.FleetNodeSample("core_router", "router", 40.0, 0.5, standby_draw_w=2.0),
        f17.FleetNodeSample("busy_worker", "batch", 150.0, 55.0, active_jobs=1, standby_draw_w=5.0),
    ]
    res = f17.detect_idle_vampires(nodes)
    assert res["fleet_idle_summary"]["measured_reversible_savings_w"] == pytest.approx(75.0)
    assert res["fleet_idle_summary"]["unmeasured_candidate_count"] == 1
    by_id = {c["node_id"]: c for c in res["standby_candidates"]}
    assert by_id["unmeasured_b"]["estimated_net_savings_w"] == "UNKNOWN"
    assert by_id["unmeasured_b"]["annual_usd_saved_est"] == "UNKNOWN"
    assert res["standby_candidates"][0]["node_id"] == "measured_a"


def test_f17_demo_labels_synthetic_provenance_honestly() -> None:
    demo = f17.run_demo()
    assert demo["synthetic"] is True
    assert demo["input_provenance"] == "synthetic_fixture"
    assert demo["mode"] == "OFFLINE_SYNTHETIC_DEMO"
    assert "simulated_reversible_savings_w" in demo["fleet_idle_summary"]
    by_id = {c["node_id"]: c for c in demo["standby_candidates"]}
    assert by_id["worker_spare_01"]["savings_status"] == "SIMULATED_REVERSIBLE_STANDBY"
    assert by_id["worker_spare_01"]["synthetic"] is True
    assert by_id["worker_spare_02"]["savings_status"] == "UNMEASURED_STANDBY_NO_CREDIT"
    serialized = json.dumps(demo)
    assert "MEASURED_REVERSIBLE_STANDBY" not in serialized
    assert "measured_reversible_savings_w" not in serialized
    assert '"MEASURED"' not in serialized


# --- F18: Cold-boot stagger & USB-C ring planner ---


def test_f18_demo_plan_passes_all_constraints() -> None:
    demo = f18.run_demo()
    assert demo["status"] == "OK"
    ver = demo["verification"]
    assert ver["valid"] is True
    assert ver["violations"] == []
    assert ver["peak_instantaneous_w"]["C15A"] <= 1800.0
    assert ver["peak_instantaneous_w"]["C20A"] <= 2400.0

    start_map = {row["device_id"]: row["start_s"] for row in demo["timeline"]}
    assert start_map["nas_array"] >= start_map["core_switch"] + 10.0
    assert start_map["ring_node_1"] >= start_map["ring_node_0"] + 8.0
    assert start_map["ring_node_2"] >= start_map["ring_node_1"] + 8.0


def test_f18_detects_cycles_overloads_and_tampered_plans() -> None:
    circuits = [f18.BootCircuit("C15A", 1440.0, 1800.0)]
    cyclic = [
        f18.BootDevice("a", "C15A", 100.0, 200.0, 2.0, depends_on=("b",)),
        f18.BootDevice("b", "C15A", 100.0, 200.0, 2.0, depends_on=("a",)),
    ]
    with pytest.raises(ValueError, match="cycle"):
        f18.plan_cold_boot(cyclic, circuits)

    missing_dep = [f18.BootDevice("a", "C15A", 100.0, 200.0, 2.0, depends_on=("ghost",))]
    with pytest.raises(ValueError, match="unknown"):
        f18.plan_cold_boot(missing_dep, circuits)

    over_steady = [
        f18.BootDevice("x", "C15A", 900.0, 1000.0, 2.0),
        f18.BootDevice("y", "C15A", 600.0, 700.0, 2.0),
    ]
    assert f18.plan_cold_boot(over_steady, circuits)["status"] == "STEADY_OVER_CONTINUOUS_LIMIT"

    over_inrush = [f18.BootDevice("z", "C15A", 500.0, 1950.0, 2.0)]
    assert (
        f18.plan_cold_boot(over_inrush, circuits)["status"]
        == "SINGLE_DEVICE_INRUSH_EXCEEDS_CIRCUIT"
    )

    # Tampered simultaneous boot must fail independent verifier.
    pair = [
        f18.BootDevice("p1", "C15A", 300.0, 1100.0, 5.0),
        f18.BootDevice("p2", "C15A", 300.0, 1100.0, 5.0),
    ]
    bad = f18.verify_boot_plan(pair, circuits, {"p1": 0.0, "p2": 0.0})
    assert bad["valid"] is False
    assert any("SURGE_VIOLATION" in v for v in bad["violations"])


# --- F19: CUSUM + flatline-entropy + physical-bounds fault detector ---


def test_f19_demo_catches_flatline_subambient_inlet_and_drift() -> None:
    demo = f19.run_demo()
    sensors = demo["sensors"]
    assert sensors["inlet_healthy"]["healthy"] is True
    assert sensors["inlet_healthy"]["fault_codes"] == []

    stuck = sensors["sensor_stuck_flatline"]
    assert stuck["healthy"] is False
    assert "FLATLINE_STUCK" in stuck["fault_codes"]
    assert "LOW_ENTROPY" in stuck["fault_codes"]
    assert stuck["min_window_entropy_bits"] == 0.0

    inlet = sensors["host01_inlet"]
    assert inlet["healthy"] is False
    assert "PHYSICAL_BOUNDS_LOW" in inlet["fault_codes"]
    assert inlet["bounds_low_indices"] == [4, 5]

    drift = sensors["exhaust_drift"]
    assert drift["healthy"] is False
    assert "CUSUM_DRIFT_HIGH" in drift["fault_codes"]


def test_f19_non_finite_slew_and_entropy_helper() -> None:
    assert f19.shannon_entropy_bits([45.0] * 10) == 0.0
    assert f19.shannon_entropy_bits([1.0, 2.0]) == pytest.approx(1.0)
    res = f19.analyze_sensor(
        "noisy",
        [20.0, 20.5, float("nan"), None, 20.2, 45.0, 20.3],
        min_bound=5.0,
        max_bound=55.0,
        max_slew_per_step=10.0,
    )
    assert "NON_FINITE_READING" in res["fault_codes"]
    assert "SLEW_RATE_SPIKE" in res["fault_codes"]
    assert res["non_finite_indices"] == [2, 3]


# --- F20: Energy-per-PR & Joules-per-passing-test accountant ---


def test_f20_exact_trapezoidal_integration_and_gap_unknown_policy() -> None:
    # Exact constant 100W over 60s = 6000J = 1.666667 Wh = 100 J/test for 60 passing tests.
    trace = [f20.PowerSample(float(t), 100.0) for t in range(0, 65, 5)]
    runs = [f20.CIRun("r1", "PR-1", "h1", 0.0, 60.0, tests_passed=60, tests_total=60)]
    res = f20.account_energy_per_pr(runs, {"h1": trace}, max_gap_s=15.0)
    r1 = res["runs"][0]
    assert r1["measurement_status"] == "MEASURED"
    assert r1["measured_joules"] == pytest.approx(6000.0)
    assert r1["total_wh"] == pytest.approx(6000.0 / 3600.0, rel=1e-5)
    assert r1["j_per_passing_test"] == pytest.approx(100.0)
    assert res["summary"]["speculative_watt_credit_wh"] == 0.0


def test_f20_partial_gap_and_unmetered_never_speculate() -> None:
    demo = f20.run_demo()
    assert demo["synthetic"] is True
    assert demo["input_provenance"] == "synthetic_fixture"
    assert demo["mode"] == "OFFLINE_SYNTHETIC_DEMO"
    prs = demo["prs"]
    assert prs["PR-101"]["measurement_status"] == "SIMULATED_SYNTHETIC_DEMO"
    assert prs["PR-102"]["measurement_status"] == "SIMULATED_SYNTHETIC_DEMO"
    assert prs["PR-103"]["measurement_status"] == "UNKNOWN"
    assert prs["PR-103"]["wh_per_pr"] == "UNKNOWN"
    assert prs["PR-103"]["j_per_passing_test"] == "UNKNOWN"
    assert prs["PR-103"]["simulated_lower_bound_wh"] > 0.0
    assert prs["PR-104"]["measurement_status"] == "UNKNOWN"
    assert prs["PR-104"]["simulated_lower_bound_wh"] == 0.0
    assert demo["summary"]["simulated_pr_count"] == 2
    assert demo["summary"]["unknown_pr_count"] == 2
    assert demo["summary"]["speculative_watt_credit_wh"] == 0.0
    serialized = json.dumps(demo)
    assert "MEASURED" not in serialized
    assert "measured_joules" not in serialized


def test_f20_mixed_pr_and_zero_passing_tests_and_validation() -> None:
    trace = [f20.PowerSample(float(t), 120.0) for t in range(0, 65, 5)]
    runs = [
        f20.CIRun("r1", "PR-MIX", "h1", 0.0, 30.0, tests_passed=10, tests_total=10),
        f20.CIRun("r2", "PR-MIX", "missing", 0.0, 30.0, tests_passed=10, tests_total=10),
        f20.CIRun("r3", "PR-ZERO", "h1", 0.0, 30.0, tests_passed=0, tests_total=5),
    ]
    res = f20.account_energy_per_pr(runs, {"h1": trace})
    assert res["prs"]["PR-MIX"]["measurement_status"] == "UNKNOWN"
    assert res["prs"]["PR-ZERO"]["measurement_status"] == "MEASURED"
    assert res["prs"]["PR-ZERO"]["j_per_passing_test"] == "UNKNOWN"

    with pytest.raises(ValueError):
        f20.account_energy_per_pr(
            runs[:1], {"h1": [f20.PowerSample(0.0, -5.0)]}
        )


# --- Additional edge-case controls (>=30 tests total) ---


def test_f11_demo_has_valid_bounds_and_wilson_ci() -> None:
    demo = f11.run_demo()
    assert demo["offline"] is True
    assert 0.0 <= demo["p_any_circuit_trip"] <= 1.0
    lo, hi = demo["p_any_circuit_trip_ci95"]
    assert 0.0 <= lo <= demo["p_any_circuit_trip"] <= hi <= 1.0
    assert "rack_a_15a" in demo["circuits"] and "rack_b_20a" in demo["circuits"]


def test_f12_recharge_cc_cv_splits_bulk_and_absorption() -> None:
    bank = f12.BatteryBankSpec("ups", 24.0, 10.0)
    rec = f12.estimate_recharge_hours(
        bank, start_soc=0.2, target_soc=1.0, soh=1.0, max_charge_current_a=2.0
    )
    assert rec["ah_to_restore"] == pytest.approx(8.0)
    assert rec["bulk_hours"] > 0.0
    assert rec["absorption_hours"] > 0.0
    assert rec["total_recharge_hours"] == pytest.approx(
        rec["bulk_hours"] + rec["absorption_hours"], abs=1e-2
    )
    with pytest.raises(ValueError):
        f12.estimate_recharge_hours(bank, start_soc=0.9, target_soc=0.5)


def test_f15_duplicate_id_and_partial_thermal_args_rejected() -> None:
    w = f15.Workload("dup", 50.0, 10.0)
    with pytest.raises(ValueError, match="duplicate"):
        f15.plan_load_shed([w, w], requested_budget_w=200.0, hard_power_cap_w=200.0)
    with pytest.raises(ValueError, match="together"):
        f15.plan_load_shed(
            [w], requested_budget_w=200.0, hard_power_cap_w=200.0, ambient_c=22.0
        )


def test_f18_verifier_catches_usb_c_ring_gap_and_pd_surge() -> None:
    circuits = [f18.BootCircuit("C20A", 1920.0, 2400.0)]
    ring_pair = [
        f18.BootDevice(
            "r0", "C20A", 65.0, 140.0, 4.0, usb_c_ring_node=True, usb_c_ring_order=0, usb_c_pd_w=100.0
        ),
        f18.BootDevice(
            "r1", "C20A", 65.0, 140.0, 4.0, usb_c_ring_node=True, usb_c_ring_order=1, usb_c_pd_w=100.0
        ),
    ]
    bad = f18.verify_boot_plan(
        ring_pair, circuits, {"r0": 0.0, "r1": 1.0}, usb_c_min_gap_s=8.0, usb_c_ring_surge_cap_w=150.0
    )
    assert bad["valid"] is False
    assert any("USB_C_RING_GAP_VIOLATION" in v for v in bad["violations"])
    assert any("USB_C_RING_SURGE" in v for v in bad["violations"])


def test_f19_catches_cusum_drift_low_and_bounds_high() -> None:
    series = [30.0 + 0.1 * math.sin(i) for i in range(15)] + [
        30.0 - 0.5 * (i + 1) for i in range(25)
    ]
    low = f19.analyze_sensor("cool_drop", series, min_bound=5.0, max_bound=90.0)
    assert "CUSUM_DRIFT_LOW" in low["fault_codes"]

    hot = f19.analyze_sensor("overheat", [40.0, 41.0, 102.5, 42.0], min_bound=5.0, max_bound=95.0)
    assert "PHYSICAL_BOUNDS_HIGH" in hot["fault_codes"]
    assert hot["bounds_high_indices"] == [2]


def test_f14_invalid_curve_and_over_nameplate_rejected() -> None:
    psu = f14.PSUSpec(nameplate_w=500.0)
    with pytest.raises(ValueError, match="nameplate"):
        f14.single_psu_ac_watts(550.0, psu)
    with pytest.raises(ValueError):
        f14.PSUSpec(curve=((0.5, 0.9), (0.2, 0.8))).validate()


def test_suite_02_fail_closed_and_algorithmic_regressions() -> None:
    # f11: power_factor reflected in watt limits, NaN rejected, duplicate circuit names rejected
    c_pf = f11.standard_15a_circuit(name="pf_half", power_factor=0.5)
    assert c_pf.continuous_limit_w == pytest.approx(720.0)
    assert c_pf.rated_limit_w == pytest.approx(900.0)
    with pytest.raises(ValueError):
        f11.standard_15a_circuit(thermal_trip_threshold=math.nan).validate()
    with pytest.raises(ValueError, match="duplicate"):
        f11.simulate_dual_circuit(
            f11.standard_15a_circuit(name="same"),
            f11.standard_20a_circuit(name="same"),
        )

    # f13: NaN telemetry rejected; unsorted grid_times accurately interpolated
    with pytest.raises(ValueError):
        f13.estimate_lag([1.0, 2.0, math.nan] * 10, [1.0, 2.0, 3.0] * 10)
    assert f13.resample_linear([(0.0, 0.0), (5.0, 5.0), (10.0, 100.0)], [8.0, 1.0]) == pytest.approx(
        [62.0, 1.0]
    )

    # f15: NaN thermal cap rejected, CRITICAL_OVERBUDGET cap_enforced=False, zero fractional overshoot
    w = f15.Workload("w", 50.0, 10.0)
    with pytest.raises(ValueError):
        f15.plan_load_shed(
            [w],
            requested_budget_w=100.0,
            hard_power_cap_w=100.0,
            ambient_c=20.0,
            max_temp_c=math.nan,
            thermal_resistance_c_per_w=0.05,
        )
    over = f15.plan_load_shed(
        [f15.Workload("crit", 150.0, 10.0, "CRITICAL", sheddable=False)],
        requested_budget_w=500.0,
        hard_power_cap_w=120.0,
    )
    assert over["cap_enforced"] is False
    frac_items = [f15.Workload(f"f{i}", 1.0 + 8e-10, 10.0, "NORMAL") for i in range(10)]
    frac_res = f15.plan_load_shed(
        frac_items, requested_budget_w=10.0, hard_power_cap_w=10.0, method="knapsack"
    )
    assert frac_res["cap_enforced"] is True
    assert frac_res["total_kept_watts"] <= 10.0
    overshoot_res = f15.plan_load_shed(
        [f15.Workload("over", 100.00000016, 10.0, "NORMAL")],
        requested_budget_w=100.0,
        hard_power_cap_w=100.0,
        method="knapsack",
        quantum_w=100.0,
    )
    assert overshoot_res["cap_enforced"] is True
    assert overshoot_res["kept_ids"] == []

    # f16: NaN weights rejected
    slots = [f16.TimeSlot(0, 0.2, 300.0, 20.0, slot_power_cap_w=100.0)]
    with pytest.raises(ValueError):
        f16.shift_jobs([], slots, weight_cost=math.nan)

    # f17: T4 guard catches punctuation delimiters and T4GPU without false-positiving on T4000
    t4_variants = [
        f17.FleetNodeSample("vm.t4.01", "worker", 70.0, 0.1, standby_draw_w=4.0),
        f17.FleetNodeSample("t4:0", "worker", 70.0, 0.1, standby_draw_w=4.0),
        f17.FleetNodeSample("n1", "worker", 70.0, 0.1, standby_draw_w=4.0, gpu_model="Tesla-T4,16GB"),
        f17.FleetNodeSample("n2", "worker", 70.0, 0.1, standby_draw_w=4.0, gpu_model="T4GPU"),
        f17.FleetNodeSample("vm(t4)", "worker", 70.0, 0.1, standby_draw_w=4.0),
        f17.FleetNodeSample("host_t4000", "worker", 70.0, 0.1, standby_draw_w=4.0, gpu_model="Quadro T4000"),
    ]
    t4_res = f17.detect_idle_vampires(t4_variants)
    assert set(t4_res["fleet_idle_summary"]["tesla_t4_guarded_ids"]) == {
        "vm.t4.01", "t4:0", "n1", "n2", "vm(t4)"
    }

    # f18: future inrush surge check, ring-vs-dep cycle detection, single-device PD cap, verifier NaN/unknown circuit
    c1 = [f18.BootCircuit("C1", 900.0, 1000.0)]
    future_inrush_devs = [
        f18.BootDevice("A", "C1", 200.0, 250.0, 2.0, ramp_settle_s=10.0, boot_priority=1),
        f18.BootDevice("B", "C1", 300.0, 750.0, 4.0, ramp_settle_s=2.0, boot_priority=2, depends_on=("A",)),
        f18.BootDevice("C", "C1", 200.0, 400.0, 4.0, ramp_settle_s=2.0, boot_priority=5),
    ]
    f18_plan = f18.plan_cold_boot(future_inrush_devs, c1)
    assert f18_plan["status"] == "OK"
    assert f18_plan["verification"]["valid"] is True

    ring_cycle = [
        f18.BootDevice("r0", "C1", 50.0, 100.0, 2.0, depends_on=("r1",), usb_c_ring_node=True, usb_c_ring_order=0),
        f18.BootDevice("r1", "C1", 50.0, 100.0, 2.0, usb_c_ring_node=True, usb_c_ring_order=1),
    ]
    with pytest.raises(ValueError, match="cycle"):
        f18.plan_cold_boot(ring_cycle, c1)

    pd_over = [
        f18.BootDevice("r0", "C1", 50.0, 100.0, 2.0, usb_c_ring_node=True, usb_c_ring_order=0, usb_c_pd_w=300.0),
    ]
    assert f18.plan_cold_boot(pd_over, c1, usb_c_ring_surge_cap_w=200.0)["status"] == (
        "SINGLE_DEVICE_USB_C_PD_EXCEEDS_RING_CAP"
    )

    bad_ver = f18.verify_boot_plan(
        [f18.BootDevice("x", "UNKNOWN_CIRC", 100.0, 200.0, 2.0)],
        c1,
        {"x": math.nan},
    )
    assert bad_ver["valid"] is False
    assert any("UNKNOWN_CIRCUIT" in v for v in bad_ver["violations"])
    assert any("INVALID_START" in v for v in bad_ver["violations"])

    # f19: empty stream fails closed, NaN bounds rejected, bool rejected, no cross-gap flatline
    empty_res = f19.analyze_sensor("dead", [])
    assert empty_res["healthy"] is False
    assert "EMPTY_STREAM" in empty_res["fault_codes"]
    with pytest.raises(ValueError):
        f19.analyze_sensor("s", [20.0], min_bound=math.nan)
    with pytest.raises(ValueError):
        f19.analyze_sensor("s", [20.0], baseline_samples=0)
    bool_res = f19.analyze_sensor("b", [True, False, 20.0])  # type: ignore[list-item]
    assert "NON_FINITE_READING" in bool_res["fault_codes"]
    gap_res = f19.analyze_sensor("gap", [45.0] * 5 + [None] + [45.0] * 5, flatline_window=10)
    assert "NON_FINITE_READING" in gap_res["fault_codes"]
    assert "FLATLINE_STUCK" not in gap_res["fault_codes"]

    # f12: non-finite v_oc, resistance, and absorption_tail_factor rejected fail-closed
    with pytest.raises(ValueError):
        f12.BatteryBankSpec("bad_voc", 24.0, 9.0, v_oc_full_v=math.nan).validate()
    with pytest.raises(ValueError):
        f12.BatteryBankSpec("bad_voc_zero", 24.0, 9.0, v_oc_empty_v=0.0).validate()
    with pytest.raises(ValueError):
        f12.estimate_internal_resistance_ohm(math.nan, 23.0, 10.0)
    with pytest.raises(ValueError):
        f12.estimate_internal_resistance_ohm(25.0, math.inf, 10.0)
    ok_bank = f12.BatteryBankSpec("ok", 24.0, 9.0)
    with pytest.raises(ValueError):
        ok_bank.effective_resistance_ohm(math.nan)
    with pytest.raises(ValueError):
        f12.estimate_recharge_hours(ok_bank, start_soc=0.5, absorption_tail_factor=math.nan)
    with pytest.raises(ValueError):
        f12.estimate_recharge_hours(ok_bank, start_soc=0.5, absorption_tail_factor=math.inf)

    # f20: unvalidated huge coverage_eps_s rejected
    with pytest.raises(ValueError):
        f20.account_energy_per_pr([], {}, coverage_eps_s=1e9)

