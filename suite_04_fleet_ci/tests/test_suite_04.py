"""Comprehensive pytest suite for Boylenet Frontier Suite 4 (#31-#40)."""

from __future__ import annotations

import math

import pytest

from suite_04_fleet_ci import (
    f31_multipool_quota_router as f31,
)
from suite_04_fleet_ci import (
    f32_context_cliff_forecaster as f32,
)
from suite_04_fleet_ci import (
    f33_review_consensus_scorer as f33,
)
from suite_04_fleet_ci import (
    f34_variance_aware_lpt_packer as f34,
)
from suite_04_fleet_ci import (
    f35_ast_test_impact_graph as f35,
)
from suite_04_fleet_ci import (
    f36_flaky_bayesian_classifier as f36,
)
from suite_04_fleet_ci import (
    f37_role_claim_model_checker as f37,
)
from suite_04_fleet_ci import (
    f38_chaos_fault_grammar as f38,
)
from suite_04_fleet_ci import (
    f39_opsec_redaction_fuzzer as f39,
)
from suite_04_fleet_ci import (
    f40_release_gate_blast_radius as f40,
)
from suite_04_fleet_ci import (
    suite_registry,
)

# ---------------------------------------------------------------------------
# Suite registry & contract checks
# ---------------------------------------------------------------------------


def test_registry_exports_all_ten_modules() -> None:
    assert len(suite_registry.MODULES) == 10
    ids = [m.MODULE_META["id"] for m in suite_registry.MODULES]
    assert len(set(ids)) == 10
    for mod in suite_registry.MODULES:
        meta = mod.MODULE_META
        for key in ("id", "name", "category", "summary", "status"):
            assert meta.get(key)
        assert meta["status"] == "VERIFIED"


def test_registry_run_all_deterministic_and_offline() -> None:
    first = suite_registry.run_all()
    second = suite_registry.run_all()
    assert first == second
    assert first["offline"] is True
    assert first["module_count"] == 10
    assert first["all_verified"] is True
    assert len(first["results"]) == 10
    for payload in first["results"].values():
        assert payload["offline"] is True


# ---------------------------------------------------------------------------
# #31 Multi-pool quota & pacing frontier router
# ---------------------------------------------------------------------------


def test_f31_hard_stops_weekly_short_window_unknown_and_hold() -> None:
    wk_stop = f31.PoolSnapshot("wk", "a", "OK", weekly_used_pct=99.5)
    assert not f31.evaluate_pool_gate(wk_stop).eligible
    assert any("WEEKLY_HARD_STOP" in r for r in f31.evaluate_pool_gate(wk_stop).reasons)

    wk_ok = f31.PoolSnapshot("wk_ok", "a", "OK", weekly_used_pct=99.49)
    assert f31.evaluate_pool_gate(wk_ok).eligible

    sw_stop = f31.PoolSnapshot(
        "sw", "b", "OK", weekly_used_pct=20.0, five_hour_used_pct=90.0, short_window_capped=True
    )
    assert not f31.evaluate_pool_gate(sw_stop).eligible
    assert any("SHORT_WINDOW_5H_HARD_STOP" in r for r in f31.evaluate_pool_gate(sw_stop).reasons)

    sw_missing = f31.PoolSnapshot(
        "sw_m", "b", "OK", weekly_used_pct=20.0, five_hour_used_pct=None, short_window_capped=True
    )
    assert not f31.evaluate_pool_gate(sw_missing).eligible

    unk = f31.PoolSnapshot("unk", "c", "UNKNOWN", weekly_used_pct=1.0)
    assert not f31.evaluate_pool_gate(unk).eligible

    nan_pool = f31.PoolSnapshot("nan", "c", "OK", weekly_used_pct=math.nan)
    assert not f31.evaluate_pool_gate(nan_pool).eligible

    hold = f31.PoolSnapshot("hold", "a", "OK", weekly_used_pct=0.0, operator_hold=True)
    assert not f31.evaluate_pool_gate(hold).eligible
    assert "OPERATOR_HOLD" in f31.evaluate_pool_gate(hold).reasons


def test_f31_limited_model_scoped_exception() -> None:
    pool = f31.PoolSnapshot(
        "lim",
        "g",
        "LIMITED",
        weekly_used_pct=30.0,
        limited_allowed_models=frozenset({"synth-flash"}),
    )
    assert f31.evaluate_pool_gate(pool, model="synth-flash").eligible
    assert not f31.evaluate_pool_gate(pool, model="synth-pro").eligible
    assert not f31.evaluate_pool_gate(pool, model=None).eligible


def test_f31_hungarian_matches_globally_and_blocks_infeasible() -> None:
    pools = [
        f31.PoolSnapshot("p1", "a", "OK", weekly_used_pct=20.0, quality_score=0.95, max_concurrent=1),
        f31.PoolSnapshot("p2", "b", "OK", weekly_used_pct=99.8, quality_score=0.99, max_concurrent=2),
        f31.PoolSnapshot("p3", "b", "OK", weekly_used_pct=50.0, quality_score=0.80, max_concurrent=1),
    ]
    tasks = [
        f31.RoutingTask("t1", model="m", min_quality=0.90, urgency=2.0),
        f31.RoutingTask("t2", model="m", min_quality=0.75, urgency=1.0),
        f31.RoutingTask("t3", model="m", min_quality=0.75, urgency=1.0),
    ]
    res = f31.route_tasks(pools, tasks)
    assert res["assignments"]["t1"] == "p1"
    assert res["assignments"]["t2"] == "p3"
    assert res["assignments"]["t3"] is None
    assert "t3" in res["blocked_tasks"]
    assert res["blocked_count"] == 1


def test_f31_pareto_frontier_excludes_dominated_and_blocked() -> None:
    pools = [
        f31.PoolSnapshot("best", "a", "OK", weekly_used_pct=10.0, elapsed_weekly_fraction=0.5, quality_score=0.95),
        f31.PoolSnapshot("dominated", "a", "OK", weekly_used_pct=40.0, elapsed_weekly_fraction=0.5, quality_score=0.80),
        f31.PoolSnapshot("blocked", "a", "UNKNOWN", weekly_used_pct=0.0, elapsed_weekly_fraction=0.5, quality_score=0.99),
    ]
    assert f31.compute_pareto_frontier(pools) == ["best"]


def test_f31_demo_never_dispatches_to_stopped_pools() -> None:
    demo = f31.run_demo()
    assigned_pools = set(demo["assignments"].values()) - {None}
    for forbidden in ("pool_beta_hot", "pool_wk_capped", "pool_unknown", "pool_hold"):
        assert forbidden not in assigned_pools


# ---------------------------------------------------------------------------
# #32 Context-window cliff forecaster & KV cache estimator
# ---------------------------------------------------------------------------


def test_f32_cliff_forecast_monotonic_and_handoff_before_cliff() -> None:
    obs = [f32.TurnObservation(i, 1000, 3000, 500) for i in range(1, 7)]
    res = f32.forecast_context_cliff(obs, system_prefix_tokens=10_000, max_context_tokens=100_000)
    assert res["cliff_turn"] is not None
    assert res["hard_limit_turn"] is not None
    assert res["recommended_handoff_turn"] <= res["cliff_turn"] <= res["hard_limit_turn"]
    assert res["cliff_turn_low"] <= res["cliff_turn"] <= res["cliff_turn_high"]


def test_f32_cliff_edge_cases_empty_zero_growth_and_already_past() -> None:
    empty = f32.forecast_context_cliff([], system_prefix_tokens=5_000, max_context_tokens=100_000)
    assert empty["cliff_turn"] is None

    past = f32.forecast_context_cliff([], system_prefix_tokens=90_000, max_context_tokens=100_000, cliff_utilization=0.78)
    assert past["cliff_turn"] == 0

    zero_growth = f32.forecast_context_cliff(
        [f32.TurnObservation(1, 0, 0, 0), f32.TurnObservation(2, 0, 0, 0)],
        system_prefix_tokens=5_000,
        max_context_tokens=100_000,
    )
    assert zero_growth["cliff_turn"] is None


def test_f32_kv_cache_savings_warm_beats_cold_multi_turn_not_single_turn() -> None:
    single = f32.estimate_kv_cache_savings(
        turns=1,
        shared_prefix_tokens=20_000,
        avg_turn_delta_tokens=2_000,
        avg_output_tokens=500,
    )
    assert single["savings_usd"] < 0.0
    assert single["recommend_warm_seed"] is False

    multi = f32.estimate_kv_cache_savings(
        turns=15,
        shared_prefix_tokens=20_000,
        avg_turn_delta_tokens=2_000,
        avg_output_tokens=500,
    )
    assert multi["savings_usd"] > 0.0
    assert multi["savings_pct"] > 30.0
    assert multi["effective_cache_hit_rate"] > 0.5
    assert multi["break_even_turns"] == 2
    assert multi["recommend_warm_seed"] is True


def test_f32_zero_turns_and_invalid_params() -> None:
    zero = f32.estimate_kv_cache_savings(
        turns=0,
        shared_prefix_tokens=1000,
        avg_turn_delta_tokens=100,
        avg_output_tokens=50,
    )
    assert zero["cold_total_cost_usd"] == 0.0
    assert zero["break_even_turns"] is None
    with pytest.raises(ValueError):
        f32.forecast_context_cliff([], system_prefix_tokens=1, max_context_tokens=0)


# ---------------------------------------------------------------------------
# #33 Cross-family review consensus & mutation-kill scorer
# ---------------------------------------------------------------------------


def test_f33_cohens_kappa_known_values_and_degenerate() -> None:
    perfect = f33.cohens_kappa(["PASS", "FAIL", "PASS", "FAIL"], ["PASS", "FAIL", "PASS", "FAIL"])
    assert perfect["kappa"] == 1.0

    opposite = f33.cohens_kappa(["PASS", "FAIL", "PASS", "FAIL"], ["FAIL", "PASS", "FAIL", "PASS"])
    assert opposite["kappa"] == -1.0

    degen = f33.cohens_kappa(["PASS", "PASS", "PASS"], ["PASS", "PASS", "PASS"])
    assert degen["prevalence_degenerate"] is True
    assert degen["kappa"] == 1.0

    with pytest.raises(ValueError):
        f33.cohens_kappa(["PASS"], ["PASS", "FAIL"])


def test_f33_fleiss_kappa_perfect_and_random_like() -> None:
    perfect = f33.fleiss_kappa([["A", "A", "A"], ["B", "B", "B"], ["A", "A", "A"]])
    assert perfect["kappa"] == 1.0

    split = f33.fleiss_kappa([["A", "B"], ["A", "B"], ["B", "A"], ["B", "A"]])
    assert split["kappa"] < 0.0

    with pytest.raises(ValueError):
        f33.fleiss_kappa([["A"], ["B"]])


def test_f33_blindspot_risk_and_unique_mutation_kills() -> None:
    blind = f33.score_cross_family_reviews(
        {"fam_a": ["PASS", "PASS", "PASS"], "fam_b": ["PASS", "PASS", "PASS"]},
        {"fam_a": {"m1"}, "fam_b": {"m1"}},
        total_mutants=10,
    )
    diverse = f33.score_cross_family_reviews(
        {"fam_a": ["PASS", "FAIL", "PASS"], "fam_b": ["FAIL", "FAIL", "PASS"]},
        {"fam_a": {"m1", "m2", "m3", "m4"}, "fam_b": {"m5", "m6", "m7", "m8"}},
        total_mutants=10,
    )
    assert blind["correlated_blindspot_risk"] > diverse["correlated_blindspot_risk"]
    assert diverse["per_family_mutation"]["fam_a"]["unique_kills"] == 4
    assert diverse["per_family_mutation"]["fam_b"]["marginal_ensemble_gain"] == 0.4
    assert diverse["mutation_jaccard_distance"]["fam_a__vs__fam_b"] == 1.0


# ---------------------------------------------------------------------------
# #34 Variance-aware LPT CI shard bin-packer
# ---------------------------------------------------------------------------


def test_f34_partition_invariant_zero_missing_or_duplicate() -> None:
    tests = [f34.TestTiming(f"t_{i}", mean_s=float(i + 1), std_s=float(i % 4)) for i in range(25)]
    shards = f34.pack_shards(tests, num_shards=4, risk_lambda=2.0, refine=True)
    check = f34.verify_partition(tests, shards)
    assert check["valid"] is True
    assert check["missing"] == []
    assert check["duplicate_count"] == 0
    assert check["packed_count"] == 25


def test_f34_variance_aware_improves_or_matches_tail_makespan() -> None:
    demo = f34.run_demo()
    assert demo["verification"]["valid"] is True
    assert (
        demo["variance_aware_lpt"]["analytic_p95_s"]
        <= demo["naive_mean_only"]["analytic_p95_s"]
    )
    assert demo["p95_delta_s"] >= 0.0


def test_f34_from_samples_and_invalid_inputs() -> None:
    tt = f34.TestTiming.from_samples("t_samp", [10.0, 12.0, 14.0])
    assert math.isclose(tt.mean_s, 12.0)
    assert math.isclose(tt.std_s, 2.0)
    single = f34.TestTiming.from_samples("t_one", [5.0])
    assert single.std_s == 0.0
    with pytest.raises(ValueError):
        f34.pack_shards([single], num_shards=0)
    with pytest.raises(ValueError):
        f34.pack_shards([single, single], num_shards=2)


# ---------------------------------------------------------------------------
# #35 AST test-impact dependency closure resolver
# ---------------------------------------------------------------------------


def test_f35_exact_transitive_closure_with_relative_imports() -> None:
    repo = {
        "pkg/__init__.py": "",
        "pkg/core.py": "X = 1\n",
        "pkg/mid.py": "from . import core\n",
        "pkg/unrelated.py": "Y = 2\n",
        "tests/test_mid.py": "from pkg.mid import core\n",
        "tests/test_unrelated.py": "import pkg.unrelated\n",
    }
    graph = f35.build_dependency_graph(repo)
    res = f35.resolve_impacted_tests(graph, ["pkg/core.py"])
    assert res["fail_closed"] is False
    assert res["affected_tests"] == ["tests/test_mid.py"]
    assert res["skipped_tests"] == ["tests/test_unrelated.py"]
    assert res["witness_paths"]["tests/test_mid.py"] == [
        "pkg/core.py",
        "pkg/mid.py",
        "tests/test_mid.py",
    ]


def test_f35_fail_closed_on_syntax_error_dynamic_config_and_unknown() -> None:
    repo = {
        "pkg/__init__.py": "",
        "pkg/dyn.py": "import importlib\nm = importlib.import_module('pkg.a')\n",
        "pkg/bad.py": "def broken(:\n",
        "pkg/a.py": "VALUE = 1\n",
        "tests/test_a.py": "import pkg.a\n",
        "tests/test_b.py": "x = 1\n",
    }
    graph = f35.build_dependency_graph(repo)
    all_tests = ["tests/test_a.py", "tests/test_b.py"]

    for changed in (
        ["pkg/dyn.py"],
        ["pkg/bad.py"],
        ["conftest.py"],
        ["pyproject.toml"],
        ["pkg/deleted_module.py"],
    ):
        res = f35.resolve_impacted_tests(graph, changed)
        assert res["fail_closed"] is True
        assert res["affected_tests"] == all_tests
        assert res["skipped_tests"] == []
        assert res["fallback_reasons"]


def test_f35_transitive_dynamic_import_triggers_fail_closed() -> None:
    repo = {
        "pkg/__init__.py": "",
        "pkg/leaf.py": "V = 1\n",
        "pkg/loader.py": "from . import leaf\nexec('x=1')\n",
        "tests/test_one.py": "import pkg.leaf\n",
        "tests/test_two.py": "x = 2\n",
    }
    graph = f35.build_dependency_graph(repo)
    res = f35.resolve_impacted_tests(graph, ["pkg/leaf.py"])
    assert res["fail_closed"] is True
    assert res["affected_tests"] == ["tests/test_one.py", "tests/test_two.py"]


# ---------------------------------------------------------------------------
# #36 Beta-Binomial Bayesian flaky test classifier
# ---------------------------------------------------------------------------


def test_f36_beta_cdf_and_ppf_roundtrip_and_symmetry() -> None:
    assert math.isclose(f36.regularized_incomplete_beta(0.5, 1.0, 1.0), 0.5, abs_tol=1e-7)
    assert math.isclose(f36.regularized_incomplete_beta(0.5, 4.0, 4.0), 0.5, abs_tol=1e-7)
    for q in (0.025, 0.25, 0.5, 0.75, 0.975):
        x = f36.beta_ppf(q, 5.0, 12.0)
        assert math.isclose(f36.regularized_incomplete_beta(x, 5.0, 12.0), q, abs_tol=1e-6)


def test_f36_separates_stable_flake_and_deterministic_regression() -> None:
    stable = f36.classify_test_failure_mode("s", failures=0, trials=60)
    flake = f36.classify_test_failure_mode("f", failures=10, trials=40)
    reg = f36.classify_test_failure_mode("r", failures=25, trials=25)
    assert stable["label"] == "STABLE_PASS"
    assert flake["label"] == "INTERMITTENT_FLAKE"
    assert reg["label"] == "DETERMINISTIC_REGRESSION"
    for item in (stable, flake, reg):
        lo, hi = item["credible_interval"]
        assert 0.0 <= lo <= item["posterior_mean"] <= hi <= 1.0
        assert math.isclose(sum(item["probabilities"].values()), 1.0, abs_tol=1e-3)


def test_f36_changepoint_detects_fresh_regression_after_stable_history() -> None:
    fresh = f36.classify_test_failure_mode(
        "fresh_break",
        failures=6,
        trials=6,
        baseline_failures=0,
        baseline_trials=50,
    )
    assert fresh["regime_shift_detected"] is True
    assert fresh["changepoint_bayes_factor"] > 100.0
    assert fresh["label"] == "DETERMINISTIC_REGRESSION"

    stationary = f36.classify_test_failure_mode(
        "still_flake",
        failures=2,
        trials=10,
        baseline_failures=8,
        baseline_trials=40,
    )
    assert stationary["regime_shift_detected"] is False
    assert stationary["label"] == "INTERMITTENT_FLAKE"


# ---------------------------------------------------------------------------
# #37 Role-claim protocol BFS finite-state model checker
# ---------------------------------------------------------------------------


def test_f37_clean_protocol_verified_mutex_epoch_and_deadlock_free() -> None:
    res = f37.model_check_role_protocol(agents=("A", "B", "C"), max_epoch=3, inject_bug=None)
    assert res["verified"] is True
    assert res["deadlock_states"] == 0
    assert res["violation_count"] == 0
    assert res["states_explored"] > 10


@pytest.mark.parametrize(
    ("bug_mode", "expected_token"),
    [
        ("split_brain_claim", "MUTEX_VIOLATION"),
        ("non_monotonic_epoch", "NON_MONOTONIC_EPOCH"),
        ("missing_reap", "NO_ENABLED_TRANSITIONS"),
        ("stale_handover_holder", "FENCING_VIOLATION"),
    ],
)
def test_f37_catches_all_injected_protocol_bugs(bug_mode: str, expected_token: str) -> None:
    res = f37.model_check_role_protocol(agents=("A", "B"), max_epoch=3, inject_bug=bug_mode)
    assert res["verified"] is False
    assert res["violation_count"] >= 1
    all_msgs = " ".join(
        msg for v in res["violations"] for msg in v["violations"]
    )
    assert expected_token in all_msgs
    assert res["violations"][0]["trace"]


# ---------------------------------------------------------------------------
# #38 Composable chaos fault-injection grammar & replay
# ---------------------------------------------------------------------------


def test_f38_dsl_parse_compile_and_bit_identical_replay_digest() -> None:
    dsl = (
        "timeout(500) >> partial_write(0.3) >> corrupt_json(flip_char) >> "
        "clock_skew(9000) >> repeat(2, lost_heartbeat(1)) >> (timeout(50) | prob(1.0, noop()))"
    )
    expr = f38.parse_fault_expr(dsl)
    r1 = f38.replay_offline(expr, seed=99)
    r2 = f38.replay_offline(expr, seed=99)
    r_diff = f38.replay_offline(expr, seed=100)
    assert r1 == r2
    assert r1["replay_digest_sha256"] == r2["replay_digest_sha256"]
    assert r1["replay_digest_sha256"] != r_diff["replay_digest_sha256"]
    assert r1["invariant_preserved"] is True
    assert r1["final_committed_state"]["version"] == 1
    assert r1["total_missed_heartbeats"] == 2


def test_f38_rejects_malformed_or_out_of_range_dsl() -> None:
    for bad in (
        "eval(1)",
        "partial_write(1.5)",
        "prob(-0.1, noop())",
        "corrupt_json(invalid_mode)",
        "timeout(100) >>",
    ):
        with pytest.raises(ValueError):
            f38.parse_fault_expr(bad)


def test_f38_partial_write_and_clock_skew_behaviors() -> None:
    res = f38.replay_offline(
        f38.parse_fault_expr("partial_write(1.0) >> clock_skew(1000) >> clock_skew(6000)"),
        seed=1,
    )
    assert res["final_committed_state"]["version"] == 2
    assert res["events_log"][1]["outcome"] == "ACCEPTED_WITHIN_SKEW_WINDOW"
    assert res["events_log"][2]["outcome"] == "LEASE_REJECTED_SKEW"


# ---------------------------------------------------------------------------
# #39 Seeded OPSEC redaction fuzzer
# ---------------------------------------------------------------------------


def test_f39_strict_scrubber_zero_leak_and_zero_false_positives() -> None:
    res = f39.fuzz_scrubber(f39.default_scrubber, seed=20261225, cases_per_category=40)
    assert res["total_cases"] == 240
    assert res["leaks"] == 0, f"Unexpected leaks: {res['by_category']}"
    assert res["leak_rate"] == 0.0
    assert res["false_positives"] == 0
    assert res["over_redaction_rate"] == 0.0


def test_f39_weak_scrubber_caught_by_fuzzer() -> None:
    res = f39.fuzz_scrubber(lambda s: s, seed=7, cases_per_category=5)
    assert res["leak_rate"] == 1.0
    assert all(info["leaks"] == 5 for info in res["by_category"].values())


def test_f39_second_seed_still_zero_leaks() -> None:
    res = f39.fuzz_scrubber(f39.default_scrubber, seed=987654321, cases_per_category=25)
    assert res["leaks"] == 0


# ---------------------------------------------------------------------------
# #40 Release-gate DAG & transitive blast-radius simulator
# ---------------------------------------------------------------------------


def test_f40_blast_radius_canary_order_and_wave_dependencies() -> None:
    nodes = [
        f40.ReleaseNode("db_base", traffic_weight=5.0, reversible=True, rollback_cost=30.0),
        f40.ReleaseNode("leaf_docs", traffic_weight=0.5, reversible=True, rollback_cost=1.0),
        f40.ReleaseNode("api", dependencies=("db_base",), traffic_weight=3.0, reversible=True, rollback_cost=10.0),
        f40.ReleaseNode("drop_col", dependencies=("api",), traffic_weight=2.0, reversible=False, rollback_cost=99.0),
    ]
    plan = f40.plan_canary_rollout(nodes)
    order = plan["rollout_order"]
    # Leaf canary goes before higher blast-radius root; irreversible node last.
    assert order[0] == "leaf_docs"
    assert order.index("db_base") < order.index("api") < order.index("drop_col")
    assert plan["blast_radius"]["db_base"]["transitive_dependents"] == ["api", "drop_col"]
    assert plan["blast_radius"]["db_base"]["blast_radius_score"] == 10.0
    assert plan["irreversible_nodes_deferred"] == ["drop_col"]


def test_f40_cycle_detection_and_unknown_dep_rejected() -> None:
    cyclic = [
        f40.ReleaseNode("a", dependencies=("c",)),
        f40.ReleaseNode("b", dependencies=("a",)),
        f40.ReleaseNode("c", dependencies=("b",)),
    ]
    cycle = f40.detect_cycle(cyclic)
    assert cycle is not None and cycle[0] == cycle[-1]
    with pytest.raises(ValueError, match="cycle"):
        f40.plan_canary_rollout(cyclic)

    missing_dep = [f40.ReleaseNode("a", dependencies=("nonexistent",))]
    with pytest.raises(ValueError, match="unknown dependency"):
        f40.plan_canary_rollout(missing_dep)


def test_f40_rollback_simulator_cascades_only_deployed_dependents() -> None:
    demo = f40.run_demo()
    # At billing_api failure, public_gateway isn't deployed yet -> only billing_api rolls back!
    probe = demo["rollback_probe_billing_api"]
    assert probe["fully_reversible"] is True
    assert probe["rollback_sequence"] == ["billing_api"]
    assert "leaf_canary_docs" in probe["unaffected_deployed"]

    irrev = demo["rollback_probe_irreversible"]
    assert irrev["fully_reversible"] is False
    assert irrev["irreversible_blockers"] == ["schema_drop_legacy"]


def test_suite_04_fail_closed_and_algorithmic_regressions() -> None:
    # f31: duplicate pool_id rejected, negative 5h / NaN rejected, Hungarian NaN fails closed, capacity reason accurate
    p_ok = f31.PoolSnapshot("dup", "a", "OK", weekly_used_pct=10.0, quality_score=0.9, max_concurrent=1)
    p_bad = f31.PoolSnapshot("dup", "a", "BLOCKED", weekly_used_pct=99.9, operator_hold=True, max_concurrent=1)
    with pytest.raises(ValueError, match="Duplicate pool_id"):
        f31.route_tasks([p_ok, p_bad], [f31.RoutingTask("t1", model="m")])
    assert not f31.evaluate_pool_gate(
        f31.PoolSnapshot("neg5h", "a", "OK", weekly_used_pct=10.0, five_hour_used_pct=-5.0)
    ).eligible
    assert not f31.evaluate_pool_gate(
        f31.PoolSnapshot("nan_q", "a", "OK", weekly_used_pct=10.0, quality_score=math.nan)
    ).eligible
    with pytest.raises(ValueError, match="finite"):
        f31._hungarian_min_cost([[math.nan]])
    cap_res = f31.route_tasks(
        [f31.PoolSnapshot("p1", "a", "OK", weekly_used_pct=10.0, quality_score=0.9, max_concurrent=1)],
        [f31.RoutingTask("t1", model="m", min_quality=0.5), f31.RoutingTask("t2", model="m", min_quality=0.5)],
    )
    blocked_id = next(tid for tid, pid in cap_res["assignments"].items() if pid is None)
    assert any("CAPACITY_EXHAUSTED" in r for r in cap_res["blocked_tasks"][blocked_id])

    # f33: unique killed mutants > total_mutants fails closed
    with pytest.raises(ValueError, match="exceeds total_mutants"):
        f33.score_cross_family_reviews(
            {"a": ["PASS"], "b": ["PASS"]},
            {"a": {"m1", "m2", "m3"}, "b": {"m4", "m5"}},
            total_mutants=3,
        )

    # f35: ancestor __init__.py, unchanged SyntaxError, unchanged conftest.py, unchanged dynamic test, dotfile paths
    repo_init = {
        "pkg/__init__.py": "INIT = 1\n",
        "pkg/billing.py": "X = 2\n",
        "tests/test_billing.py": "import pkg.billing\n",
    }
    g_init = f35.build_dependency_graph(repo_init)
    res_init = f35.resolve_impacted_tests(g_init, ["pkg/__init__.py"])
    assert "tests/test_billing.py" in res_init["affected_tests"]

    repo_bad = {
        "pkg/core.py": "X = 1\n",
        "pkg/billing.py": "from .core import X\ndef broken(:\n",
        "tests/test_billing.py": "import pkg.billing\n",
    }
    res_bad = f35.resolve_impacted_tests(f35.build_dependency_graph(repo_bad), ["pkg/core.py"])
    assert res_bad["fail_closed"] is True
    assert "tests/test_billing.py" in res_bad["affected_tests"]

    repo_cf = {
        "pkg/core.py": "X = 1\n",
        "tests/conftest.py": "import pkg.core\n",
        "tests/test_fixture_user.py": "def test_ok(fx): pass\n",
    }
    res_cf = f35.resolve_impacted_tests(f35.build_dependency_graph(repo_cf), ["pkg/core.py"])
    assert "tests/test_fixture_user.py" in res_cf["affected_tests"]

    repo_dyn_test = {
        "pkg/core.py": "X = 1\n",
        "tests/test_dyn.py": "import importlib\nm = importlib.import_module('pkg.core')\n",
    }
    res_dyn = f35.resolve_impacted_tests(f35.build_dependency_graph(repo_dyn_test), ["pkg/core.py"])
    assert res_dyn["fail_closed"] is True
    assert "tests/test_dyn.py" in res_dyn["affected_tests"]
    assert f35._normalize_path(".github/workflows/ci.yml") == ".github/workflows/ci.yml"

    # f37: MULTI cardinality genuinely explores multi-holder states; violation_count capped at 5
    single = f37.model_check_role_protocol(agents=("A", "B"), cardinality="SINGLE", max_epoch=2)
    multi = f37.model_check_role_protocol(agents=("A", "B"), cardinality="MULTI", max_epoch=2)
    assert multi["verified"] is True
    assert multi["states_explored"] > single["states_explored"]
    capped = f37.model_check_role_protocol(agents=("A", "B"), max_epoch=4, inject_bug="non_monotonic_epoch")
    assert capped["violation_count"] <= 5

    # f38: nested repeat bounded, partial_write preserves keys without KeyError, flip_char never escapes, negative rejected
    with pytest.raises(ValueError, match="max_events"):
        f38.compile_schedule(
            f38.parse_fault_expr("repeat(100, repeat(100, repeat(100, timeout(1))))"),
            max_events=500,
        )
    pw = f38.replay_offline(
        f38.parse_fault_expr("partial_write(1.0)"),
        initial_state={"owner": "node-z"},
    )
    assert pw["final_committed_state"]["owner"] == "node-z"
    assert pw["final_committed_state"]["version"] == 1
    fc = f38.replay_offline(
        f38.parse_fault_expr("corrupt_json(flip_char)"),
        initial_state={"version": 1, "status": "HEALTHY", "owner": "node-ab"},
    )
    assert fc["invariant_preserved"] is True
    with pytest.raises(ValueError):
        f38.parse_fault_expr("timeout(-10)")

    # f39: over-redaction oracle catches blanket redactors; multi-cookie & space-separated URL-encoded tags caught
    blanket = f39.fuzz_scrubber(lambda _: "***", seed=1, cases_per_category=3)
    assert blanket["over_redaction_rate"] == 1.0
    multi_cookie = "Cookie: a=1; sid=" + "S" * 28
    assert "S" * 28 not in f39.default_scrubber(multi_cookie)
    enc_tag = "service_tag: AB12%3345"
    assert "AB12345" not in f39.default_scrubber(enc_tag)
    assert "%33" not in f39.default_scrubber(enc_tag)

    # f40: cascading rollback on detected_at_node, wave 0 isolates irreversible roots, rollout_order validated
    nodes_40 = [
        f40.ReleaseNode("rev_leaf", traffic_weight=1.0, reversible=True, rollback_cost=2.0),
        f40.ReleaseNode("irrev_root", traffic_weight=5.0, reversible=False, rollback_cost=50.0),
        f40.ReleaseNode("child", dependencies=("rev_leaf",), traffic_weight=2.0, reversible=True, rollback_cost=5.0),
    ]
    plan_40 = f40.plan_canary_rollout(nodes_40)
    assert "irrev_root" not in plan_40["canary_waves"][0]
    casc = f40.simulate_failure_rollback(
        nodes_40,
        plan_40["rollout_order"],
        failing_node="rev_leaf",
        detected_at_node=plan_40["rollout_order"][-1],
    )
    assert casc["rollback_sequence"] == ["child", "rev_leaf"]
    with pytest.raises(ValueError):
        f40.simulate_failure_rollback(nodes_40, ["child", "rev_leaf", "irrev_root"], failing_node="rev_leaf")

    # f36: non-finite x, a, b, prior_alpha, prior_beta, bf_shift_threshold fail closed
    for bad in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError):
            f36.regularized_incomplete_beta(bad, 1.0, 1.0)
        with pytest.raises(ValueError):
            f36.regularized_incomplete_beta(0.5, bad, 1.0)
        with pytest.raises(ValueError):
            f36.regularized_incomplete_beta(0.5, 1.0, bad)
        with pytest.raises(ValueError):
            f36.beta_ppf(0.0, bad, 1.0)
        with pytest.raises(ValueError):
            f36.changepoint_bayes_factor(1, 5, 2, 5, prior_alpha=bad)
        with pytest.raises(ValueError):
            f36.classify_test_failure_mode("t", 1, 5, prior_beta=bad)
        with pytest.raises(ValueError):
            f36.classify_test_failure_mode("t", 1, 5, bf_shift_threshold=bad)
