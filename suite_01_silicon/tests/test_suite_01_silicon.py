"""Comprehensive tests for Boylenet Frontier Suite 1 (Ideas #1-#10).

Includes positive, negative, edge-case, analytical-ground-truth, registry,
determinism, and static OPSEC / pure-stdlib hygiene checks.
"""

from __future__ import annotations

import ast
import json
import math
import pathlib
import re

import pytest

from suite_01_silicon import (
    f01_arrowlake_topology as f01,
)
from suite_01_silicon import (
    f02_llc_thrash_predictor as f02,
)
from suite_01_silicon import (
    f03_sm75_roofline as f03,
)
from suite_01_silicon import (
    f04_kv_cache_paged_sim as f04,
)
from suite_01_silicon import (
    f05_speculative_gamma_solver as f05,
)
from suite_01_silicon import (
    f06_heterogeneous_dag_partitioner as f06,
)
from suite_01_silicon import (
    f07_rapl_edp_pareto as f07,
)
from suite_01_silicon import (
    f08_prochot_derivative_filter as f08,
)
from suite_01_silicon import (
    f09_numa_pcie_affinity as f09,
)
from suite_01_silicon import (
    f10_silicon_wall_attribution as f10,
)
from suite_01_silicon import (
    suite_registry,
)

SUITE_DIR = pathlib.Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# Suite registry, schema, determinism & pure-stdlib / OPSEC hygiene tests
# ---------------------------------------------------------------------------


def test_registry_exports_all_ten_modules() -> None:
    assert len(suite_registry.MODULES) == 10
    ids = [m.MODULE_META["id"] for m in suite_registry.MODULES]
    assert len(set(ids)) == 10
    for mod in suite_registry.MODULES:
        meta = mod.MODULE_META
        for key in ("id", "name", "category", "summary", "status"):
            assert key in meta and isinstance(meta[key], str) and meta[key]
        assert meta["status"] == "VERIFIED"


def test_run_all_is_deterministic_json_and_offline_tagged() -> None:
    first = suite_registry.run_all()
    second = suite_registry.run_all()
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)
    assert first["suite"]["module_count"] == 10
    for mod_id, entry in first["results"].items():
        assert entry["output"]["mode"] == "OFFLINE_ANALYTICAL", mod_id
        assert entry["output"]["module_id"] == mod_id


def test_pure_stdlib_and_no_live_host_mutations() -> None:
    forbidden_imports = {
        "numpy",
        "scipy",
        "torch",
        "pandas",
        "subprocess",
        "socket",
        "urllib",
        "requests",
        "ctypes",
        "multiprocessing",
    }
    forbidden_tokens = ["/sys/class", "/proc/", "nvidia-smi"]
    user_home_re = re.compile(r"(?i)/(?:home|Users)/[A-Za-z0-9._-]+")
    suite_py_files = sorted(SUITE_DIR.glob("*.py"))
    assert len(suite_py_files) == 12  # __init__, f01..f10, suite_registry
    for path in sorted(SUITE_DIR.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        assert user_home_re.search(text) is None, f"personal home path in {path.name}"
        if path in suite_py_files:
            for tok in forbidden_tokens:
                assert tok not in text, f"forbidden token {tok!r} in {path.name}"
            tree = ast.parse(text, filename=path.name)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert alias.name.split(".")[0] not in forbidden_imports
                elif isinstance(node, ast.ImportFrom) and node.module:
                    assert node.module.split(".")[0] not in forbidden_imports


# ---------------------------------------------------------------------------
# f01: Arrow Lake topology & interference scorer
# ---------------------------------------------------------------------------


def test_f01_prefers_separate_l2_clusters_and_class_roles() -> None:
    cores = f01.default_arrowlake_topology()
    workloads = [
        f01.WorkloadSpec("lat", "latency_critical", cache_intensity=0.8, tdp_w=10.0),
        f01.WorkloadSpec("bg", "background", cache_intensity=0.1, tdp_w=1.0),
        f01.WorkloadSpec("thr_a", "throughput", cache_intensity=0.95, tdp_w=6.0),
        f01.WorkloadSpec("thr_b", "throughput", cache_intensity=0.95, tdp_w=6.0),
    ]
    res = f01.optimize_pinning(cores, workloads)
    assert res["core_classes"]["lat"] == "P"
    assert res["core_classes"]["bg"] == "LPE"
    cmap = {c.core_id: c for c in cores}
    assert cmap[res["assignment"]["thr_a"]].l2_cluster_id != cmap[
        res["assignment"]["thr_b"]
    ].l2_cluster_id


def test_f01_thermal_coupling_exponential_decay_ground_truth() -> None:
    wa = f01.WorkloadSpec("a", "throughput", cache_intensity=0.0, tdp_w=10.0)
    wb = f01.WorkloadSpec("b", "throughput", cache_intensity=0.0, tdp_w=10.0)
    c0 = f01.CoreDescriptor(0, "P", 0, 0, 0.0, 0.0, 2.0, 4.0, 2048)
    c1 = f01.CoreDescriptor(1, "P", 1, 0, 6.0, 0.0, 2.0, 4.0, 2048)
    c2 = f01.CoreDescriptor(2, "P", 2, 0, 12.0, 0.0, 2.0, 4.0, 2048)
    near = f01.pairwise_interference_cost(wa, c0, wb, c1, thermal_lambda_mm=6.0)
    far = f01.pairwise_interference_cost(wa, c0, wb, c2, thermal_lambda_mm=6.0)
    assert near["thermal_coupling"] == pytest.approx(5.0 * math.exp(-1.0), abs=1e-5)
    assert far["thermal_coupling"] == pytest.approx(5.0 * math.exp(-2.0), abs=1e-5)
    assert near["thermal_coupling"] > far["thermal_coupling"]


def test_f01_local_search_branch_and_empty_and_oversubscribe() -> None:
    cores = f01.default_arrowlake_topology()
    assert f01.optimize_pinning(cores, [])["solver"] == "trivial_empty"
    many = [
        f01.WorkloadSpec(f"w{i}", "throughput", cache_intensity=0.5, tdp_w=2.0)
        for i in range(6)
    ]
    res = f01.optimize_pinning(cores, many)
    assert res["solver"] == "greedy_plus_local_search"
    assert len(set(res["assignment"].values())) == 6
    with pytest.raises(ValueError, match="oversubscription"):
        f01.optimize_pinning(cores[:2], many[:3])


def test_f01_rejects_invalid_workload_and_duplicate_pin() -> None:
    cores = f01.default_arrowlake_topology()[:2]
    bad = [f01.WorkloadSpec("bad", "throughput", cache_intensity=1.5, tdp_w=2.0)]
    with pytest.raises(ValueError, match="cache_intensity"):
        f01.optimize_pinning(cores, bad)
    wl = [
        f01.WorkloadSpec("a", "throughput", 0.5, 2.0),
        f01.WorkloadSpec("b", "throughput", 0.5, 2.0),
    ]
    with pytest.raises(ValueError, match="same core"):
        f01.score_assignment(wl, {c.core_id: c for c in cores}, {"a": 0, "b": 0})


# ---------------------------------------------------------------------------
# f02: LLC footprint & thrash contention predictor
# ---------------------------------------------------------------------------


def test_f02_poisson_overflow_exact_ground_truth() -> None:
    # For ways=2, P(X >= 2) = 1 - e^-lam * (1 + lam).
    lam = 1.5
    expected = 1.0 - math.exp(-lam) * (1.0 + lam)
    assert f02.poisson_overflow_probability(lam, ways=2) == pytest.approx(expected, rel=1e-9)
    assert f02.poisson_overflow_probability(0.0, ways=12) == 0.0
    assert f02.poisson_overflow_probability(1000.0, ways=12) == 1.0
    assert f02.poisson_overflow_probability(0.5, 12) < f02.poisson_overflow_probability(5.0, 12)
    with pytest.raises(ValueError):
        f02.poisson_overflow_probability(-0.1, ways=4)


def test_f02_cyclic_scan_lru_cliff() -> None:
    cap = 1024 * 1024
    fit = f02.CacheWorker("scan", cap, "cyclic_scan", compulsory_miss_rate=0.01)
    overflow = f02.CacheWorker("scan", cap + 640, "cyclic_scan", compulsory_miss_rate=0.01)
    miss_fit = f02.worker_miss_rate(fit, cap, line_size_bytes=64)
    miss_over = f02.worker_miss_rate(overflow, cap, line_size_bytes=64)
    assert miss_fit == pytest.approx(0.01)
    assert miss_over > 0.98


def test_f02_cat_way_allocation_and_validation() -> None:
    mib = 1024 * 1024
    llc = f02.LLCSpec(size_bytes=12 * mib, ways=12, line_size_bytes=64)
    workers = [
        f02.CacheWorker("hot", 6 * mib, "zipf_hot", access_rate_weight=3.0),
        f02.CacheWorker("mid", 4 * mib, "uniform_random", access_rate_weight=1.0),
        f02.CacheWorker("tiny", 1 * mib, "cyclic_scan", access_rate_weight=1.0),
    ]
    ways = f02.allocate_cat_ways(llc, workers)
    assert sum(ways.values()) == llc.ways
    assert all(w >= 1 for w in ways.values())
    with pytest.raises(ValueError, match="divisible"):
        f02.predict_thrash(f02.LLCSpec(size_bytes=1000, ways=12, line_size_bytes=64), workers)
    with pytest.raises(ValueError, match="dedicated CAT way"):
        f02.allocate_cat_ways(
            f02.LLCSpec(size_bytes=2 * 64 * 16, ways=2, line_size_bytes=64), workers
        )


def test_f02_empty_workers_and_critical_risk() -> None:
    mib = 1024 * 1024
    llc = f02.LLCSpec(size_bytes=12 * mib, ways=12, line_size_bytes=64)
    assert f02.predict_thrash(llc, [])["thrash_risk"] == "LOW"
    heavy = [
        f02.CacheWorker("a", 20 * mib, "cyclic_scan"),
        f02.CacheWorker("b", 20 * mib, "uniform_random"),
    ]
    assert f02.predict_thrash(llc, heavy)["thrash_risk"] == "CRITICAL"


# ---------------------------------------------------------------------------
# f03: Turing SM75 (T4) occupancy & roofline analyzer
# ---------------------------------------------------------------------------


def test_f03_sm75_occupancy_exact_subpartition_math() -> None:
    # 256 threads (8 warps), 64 regs/thread -> 2048 regs/warp -> 8 warps/subpart -> 32 warps/SM (100%).
    full = f03.compute_sm75_occupancy(f03.KernelLaunchConfig(256, 64, 16384))
    assert full["occupancy"] == pytest.approx(1.0)
    assert full["active_blocks_per_sm"] == 4

    # 65 regs/thread rounds up to 72 regs/thread -> 2304 regs/warp -> 7 warps/subpart -> 28 warps/SM.
    reg_step = f03.compute_sm75_occupancy(f03.KernelLaunchConfig(32, 65, 0))
    assert reg_step["regs_per_warp_aligned"] == 2304
    assert reg_step["blocks_limit"]["registers"] == 28
    assert reg_step["active_blocks_per_sm"] == 16  # capped by max_blocks_per_sm=16

    # 32 KiB shared memory per block -> 2 blocks/SM max out of 64 KiB carveout.
    shmem = f03.compute_sm75_occupancy(f03.KernelLaunchConfig(256, 32, 32768))
    assert shmem["active_blocks_per_sm"] == 2
    assert shmem["primary_limiter"] == "shared_memory"
    assert shmem["occupancy"] == pytest.approx(0.5)


def test_f03_sm75_roofline_ridge_point_and_regimes() -> None:
    # FP16 ridge = 65000 / 320 = 203.125 OP/byte.
    ridge = 65000.0 / 320.0
    bal = f03.analyze_roofline("FP16", arithmetic_intensity=ridge)
    assert bal["regime"] == "balanced"
    assert bal["ridge_point_ops_per_byte"] == pytest.approx(ridge)
    mem = f03.analyze_roofline("FP16", arithmetic_intensity=2.0)
    assert mem["regime"] == "memory_bound"
    assert mem["achieved_gops"] == pytest.approx(640.0)
    cmp_b = f03.analyze_roofline("INT8", arithmetic_intensity=1000.0)
    assert cmp_b["regime"] == "compute_bound"
    assert cmp_b["achieved_gops"] == pytest.approx(130000.0)

    # Batch=1 GEMV for Q4_K_M has higher AI than FP16 due to smaller weight footprint.
    ai_fp16 = f03.linear_layer_arithmetic_intensity(1, 4096, 4096, "FP16")
    ai_q4 = f03.linear_layer_arithmetic_intensity(1, 4096, 4096, "Q4_K_M")
    assert ai_q4 > ai_fp16


def test_f03_validation_errors() -> None:
    with pytest.raises(ValueError, match="threads_per_block"):
        f03.compute_sm75_occupancy(f03.KernelLaunchConfig(2048, 32))
    with pytest.raises(ValueError, match="regs_per_thread"):
        f03.compute_sm75_occupancy(f03.KernelLaunchConfig(128, 300))
    with pytest.raises(ValueError, match="dequant_efficiency"):
        f03.analyze_roofline("Q4_K_M", 10.0, dequant_efficiency=0.0)


# ---------------------------------------------------------------------------
# f04: KV-cache quantization & PagedAttention simulator
# ---------------------------------------------------------------------------


def test_f04_exact_ggml_kv_bytes_per_token() -> None:
    geom = f04.ModelKvGeometry(num_layers=32, num_kv_heads=8, head_dim=128)
    # 2 * 32 * 8 * 128 = 65,536 elements/token.
    assert f04.kv_bytes_per_token(geom, "FP16") == pytest.approx(131072.0)
    assert f04.kv_bytes_per_token(geom, "Q8_0") == pytest.approx(69632.0)
    assert f04.kv_bytes_per_token(geom, "Q4_0") == pytest.approx(36864.0)


def test_f04_prefix_cache_sharing_and_zero_fragmentation() -> None:
    geom = f04.ModelKvGeometry(num_layers=4, num_kv_heads=4, head_dim=64)
    prefix = list(range(32))  # 2 exact blocks of 16
    seqs = [
        ("s1", prefix + list(range(100, 116))),  # 3 full blocks -> 0 frag
        ("s2", prefix + list(range(200, 216))),  # 2 prefix hits, 1 miss
    ]
    res = f04.simulate_paged_attention(geom, "FP16", 16 * 1024 * 1024, 16, seqs)
    assert res["internal_fragmentation_ratio"] == 0.0
    assert res["prefix_cache_hits"] == 2
    assert res["prefix_cache_misses"] == 4
    assert res["peak_active_physical_blocks"] == 4
    assert res["prefix_cache_hit_rate"] == pytest.approx(2.0 / 6.0, abs=1e-6)


def test_f04_lru_eviction_and_oom_rejection() -> None:
    geom = f04.ModelKvGeometry(num_layers=1, num_kv_heads=1, head_dim=32)
    # 1 block of 16 tokens in FP16 = 2 * 1 * 1 * 32 * 2 * 16 = 2048 bytes.
    budget = 2048 * 3  # exactly 3 physical blocks
    seqs = [
        ("s1", list(range(32))),       # uses 2 blocks, released -> evictable
        ("s2", list(range(100, 132))), # uses 1 free + evicts 1 from s1
        ("s3", list(range(200, 264))), # needs 4 blocks > 3 pool -> OOM rejected
    ]
    res = f04.simulate_paged_attention(
        geom, "FP16", budget, 16, seqs, release_after_ids={"s1"}
    )
    assert res["cache_evictions"] >= 1
    assert res["oom_rejected"] == ["s3"]


def test_f04_invalid_geometry_and_tiny_budget() -> None:
    with pytest.raises(ValueError):
        f04.kv_bytes_per_token(f04.ModelKvGeometry(0, 8, 128), "FP16")
    with pytest.raises(ValueError, match="single KV block"):
        f04.simulate_paged_attention(f04.ModelKvGeometry(32, 8, 128), "FP16", 128, 16, [])


# ---------------------------------------------------------------------------
# f05: Speculative decoding Markov gamma* solver
# ---------------------------------------------------------------------------


def test_f05_geometric_matches_pmf_and_markov_reduction() -> None:
    for alpha in (0.0, 0.35, 0.72, 0.95, 1.0):
        for gamma in (0, 1, 4, 8):
            pmf = f05.acceptance_pmf(gamma, alpha)
            assert sum(pmf) == pytest.approx(1.0, abs=1e-12)
            e_pmf = sum((k + 1) * p for k, p in enumerate(pmf))
            e_closed = f05.expected_tokens_geometric(gamma, alpha)
            e_markov = f05.expected_tokens_markov(gamma, alpha, alpha)
            assert e_closed == pytest.approx(e_pmf, abs=1e-12)
            assert e_markov == pytest.approx(e_closed, abs=1e-12)


def test_f05_breakeven_alpha_and_edge_cases() -> None:
    # Breakeven alpha = (draft_ms + verify_slope_ms) / target_ms = 5 / 20 = 0.25.
    assert f05.breakeven_alpha(4.0, 20.0, 1.0) == pytest.approx(0.25)
    below = f05.solve_optimal_gamma(4.0, 20.0, alpha=0.24, verify_slope_ms=1.0, max_gamma=8)
    above = f05.solve_optimal_gamma(4.0, 20.0, alpha=0.26, verify_slope_ms=1.0, max_gamma=8)
    assert below["optimal_gamma"] == 0
    assert int(above["optimal_gamma"]) >= 1
    perfect = f05.solve_optimal_gamma(2.0, 20.0, alpha=1.0, max_gamma=7)
    assert perfect["optimal_gamma"] == 7
    assert perfect["asymptotic_expected_tokens"] is None
    zero = f05.solve_optimal_gamma(2.0, 20.0, alpha=0.0, max_gamma=7)
    assert zero["optimal_gamma"] == 0


def test_f05_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        f05.expected_tokens_geometric(-1, 0.5)
    with pytest.raises(ValueError):
        f05.expected_tokens_geometric(3, 1.2)
    with pytest.raises(ValueError):
        f05.solve_optimal_gamma(0.0, 20.0, 0.5)


# ---------------------------------------------------------------------------
# f06: Heterogeneous DAG partitioner (CPU + iGPU + NPU)
# ---------------------------------------------------------------------------


def test_f06_respects_tdp_and_dram_bw_envelopes_and_beats_cpu_only() -> None:
    devices = f06.default_arrowlake_devices()
    tasks = [
        f06.DagTask(
            "t1", (), 0,
            {"CPU": 10.0, "IGPU": 8.0, "NPU": 9.0},
            {"CPU": 30.0, "IGPU": 24.0, "NPU": 10.0},
            {"CPU": 50.0, "IGPU": 60.0, "NPU": 35.0},
        ),
        f06.DagTask(
            "t2", (), 0,
            {"CPU": 10.0, "IGPU": 8.0, "NPU": 9.0},
            {"CPU": 30.0, "IGPU": 24.0, "NPU": 10.0},
            {"CPU": 50.0, "IGPU": 60.0, "NPU": 35.0},
        ),
    ]
    res = f06.partition_dag(tasks, devices, package_tdp_w=35.0, dram_bw_gbps=100.0)
    assert res["peak_concurrent_power_w"] <= 35.0 + 1e-6
    assert res["peak_concurrent_bw_gbps"] <= 100.0 + 1e-6
    assert float(res["speedup_vs_cpu_only"]) > 1.0


def test_f06_bw_serialization_when_concurrent_exceeds_dram() -> None:
    devices = f06.default_arrowlake_devices()
    tasks = [
        f06.DagTask(
            "a", (), 0,
            {"CPU": 5.0, "IGPU": 5.0},
            {"CPU": 10.0, "IGPU": 10.0},
            {"CPU": 60.0, "IGPU": 60.0},
        ),
        f06.DagTask(
            "b", (), 0,
            {"CPU": 5.0, "IGPU": 5.0},
            {"CPU": 10.0, "IGPU": 10.0},
            {"CPU": 60.0, "IGPU": 60.0},
        ),
    ]
    # TDP allows concurrency, but 60+60 > 80 GB/s DRAM forces serialization.
    res = f06.partition_dag(tasks, devices, package_tdp_w=55.0, dram_bw_gbps=80.0)
    assert res["peak_concurrent_bw_gbps"] <= 80.0 + 1e-6
    assert res["makespan_ms"] == pytest.approx(10.0)


def test_f06_cycle_missing_dep_and_infeasible_task() -> None:
    devices = f06.default_arrowlake_devices()
    cyclic = [
        f06.DagTask("a", ("b",), 0, {"CPU": 1.0}, {"CPU": 5.0}, {"CPU": 5.0}),
        f06.DagTask("b", ("a",), 0, {"CPU": 1.0}, {"CPU": 5.0}, {"CPU": 5.0}),
    ]
    with pytest.raises(ValueError, match="cycle"):
        f06.partition_dag(cyclic, devices)
    missing = [f06.DagTask("a", ("ghost",), 0, {"CPU": 1.0}, {"CPU": 5.0}, {"CPU": 5.0})]
    with pytest.raises(ValueError, match="unknown task"):
        f06.partition_dag(missing, devices)
    too_hot = [f06.DagTask("a", (), 0, {"NPU": 1.0}, {"NPU": 20.0}, {"NPU": 5.0})]
    with pytest.raises(ValueError, match="exceeds TDP/bandwidth"):
        f06.partition_dag(too_hot, devices, package_tdp_w=55.0)


# ---------------------------------------------------------------------------
# f07: RAPL PL1/PL2 Pareto frontier & EDP / ED^2P optimizer
# ---------------------------------------------------------------------------


def test_f07_pareto_frontier_excludes_all_dominated_points() -> None:
    pts = [
        f07.RaplOperatingPoint("low_e", 15, 20, avg_power_w=15.0, delay_s=10.0),   # E=150, D=10
        f07.RaplOperatingPoint("mid", 30, 40, avg_power_w=30.0, delay_s=6.0),      # E=180, D=6
        f07.RaplOperatingPoint("fast", 50, 70, avg_power_w=50.0, delay_s=4.0),     # E=200, D=4
        f07.RaplOperatingPoint("dom1", 40, 50, avg_power_w=35.0, delay_s=6.5),     # dominated by mid
        f07.RaplOperatingPoint("dom2", 45, 55, avg_power_w=55.0, delay_s=4.0),     # dominated by fast
    ]
    frontier = f07.compute_pareto_frontier(pts)
    assert [p.label for p in frontier] == ["low_e", "mid", "fast"]
    res = f07.optimize_edp(pts)
    assert res["dominated_count"] == 2
    assert res["optima"]["min_energy"]["label"] == "low_e"
    assert res["optima"]["min_delay"]["label"] == "fast"


def test_f07_analytical_edp_calculus_minimum() -> None:
    # P(f) = 10 + 1.0 * f^3, work=1 -> E = (10+f^3)/f, EDP = (10+f^3)/f^2 -> f* = (20)^(1/3).
    p_s, c = 10.0, 1.0
    f_star = f07.analytical_edp_optimal_frequency(p_s, c, dvfs_exponent=3.0, delay_exponent=1.0)
    assert f_star == pytest.approx(20.0 ** (1.0 / 3.0), rel=1e-12)
    candidates = [
        f07.model_dvfs_point(
            pl1_w=p_s + c * (f**3),
            pl2_w=p_s + c * (f**3),
            static_power_w=p_s,
            dyn_coeff=c,
            dvfs_exponent=3.0,
            work_units=100.0,
            burst_window_s=0.0,
            label=f"f_{f:.3f}",
        )
        for f in [f_star * 0.7, f_star * 0.9, f_star, f_star * 1.1, f_star * 1.3]
    ]
    best = f07.optimize_edp(candidates)["optima"]["min_edp"]
    assert best["label"] == f"f_{f_star:.3f}"


def test_f07_invalid_pl2_lt_pl1_and_static_exceed() -> None:
    with pytest.raises(ValueError, match="PL2"):
        f07.model_dvfs_point(pl1_w=45.0, pl2_w=30.0)
    with pytest.raises(ValueError, match="static_power_w"):
        f07.model_dvfs_point(pl1_w=5.0, pl2_w=10.0, static_power_w=8.0)
    with pytest.raises(ValueError):
        f07.analytical_edp_optimal_frequency(10.0, 1.0, dvfs_exponent=2.0, delay_exponent=1.0)


# ---------------------------------------------------------------------------
# f08: Savitzky-Golay thermal runaway & PROCHOT predictor
# ---------------------------------------------------------------------------


def test_f08_sg_exact_derivatives_on_cubic_polynomial() -> None:
    # f(t) = 45 + 1.2*t + 0.35*t^2 - 0.04*t^3
    dt_s = 0.5
    samples = [
        45.0 + 1.2 * (i * dt_s) + 0.35 * (i * dt_s) ** 2 - 0.04 * (i * dt_s) ** 3
        for i in range(15)
    ]
    s0 = f08.apply_sg_filter(samples, window=7, poly_order=3, deriv=0, dt_s=dt_s)
    s1 = f08.apply_sg_filter(samples, window=7, poly_order=3, deriv=1, dt_s=dt_s)
    s2 = f08.apply_sg_filter(samples, window=7, poly_order=3, deriv=2, dt_s=dt_s)
    for idx, i in enumerate(range(3, 12)):
        t = i * dt_s
        assert s0[idx] == pytest.approx(45.0 + 1.2 * t + 0.35 * t**2 - 0.04 * t**3, abs=1e-9)
        assert s1[idx] == pytest.approx(1.2 + 0.70 * t - 0.12 * t**2, abs=1e-9)
        assert s2[idx] == pytest.approx(0.70 - 0.24 * t, abs=1e-9)


def test_f08_time_to_threshold_and_85c_hard_stop_inviolable() -> None:
    # T=65, v=0, a=2 -> 0.5*2*t^2 = 20 -> t = sqrt(20).
    assert f08.time_to_threshold_s(65.0, 0.0, 2.0, 85.0) == pytest.approx(math.sqrt(20.0))
    assert f08.time_to_threshold_s(65.0, 2.0, 0.0, 85.0) == pytest.approx(10.0)
    assert f08.time_to_threshold_s(65.0, -1.0, 0.0, 85.0) is None
    assert f08.time_to_threshold_s(85.0, -2.0, -1.0, 85.0) == 0.0

    # Cooling after breaching 85 C must still trigger HARD_STOP_BREACH.
    spike_then_cool = [80.0, 82.0, 85.5, 84.0, 83.0, 82.0, 81.0]
    res = f08.evaluate_thermal_state(spike_then_cool, dt_s=1.0, window=7, poly_order=2)
    assert res["state"] == "HARD_STOP_BREACH"
    assert res["throttle_action"] == "EMERGENCY_HALT_85C"

    # Raising hard_stop_c above 85.0 C must be rejected.
    with pytest.raises(ValueError, match="immutable safety ceiling"):
        f08.evaluate_thermal_state(spike_then_cool, hard_stop_c=90.0)


def test_f08_sg_invalid_window_and_short_series() -> None:
    with pytest.raises(ValueError, match="odd"):
        f08.savitzky_golay_coeffs(window=6, poly_order=2)
    with pytest.raises(ValueError, match="at least"):
        f08.apply_sg_filter([50.0, 51.0], window=5, poly_order=2)


# ---------------------------------------------------------------------------
# f09: NUMA & PCIe root-complex DMA affinity auditor
# ---------------------------------------------------------------------------


def test_f09_pcie_exact_encoding_bandwidth() -> None:
    # Gen3 x16 encoded = 16 * 128/130 GB/s = 15.753846 GB/s.
    g3 = f09.pcie_link_bandwidth_gbps(3, 16, tlp_efficiency=1.0)
    assert g3["encoded_gbps"] == pytest.approx(16.0 * 128.0 / 130.0, abs=1e-4)
    g4 = f09.pcie_link_bandwidth_gbps(4, 16, tlp_efficiency=1.0)
    assert g4["encoded_gbps"] == pytest.approx(2.0 * g3["encoded_gbps"], abs=1e-3)
    g1 = f09.pcie_link_bandwidth_gbps(1, 1, tlp_efficiency=1.0)
    assert g1["encoded_gbps"] == pytest.approx(0.25)


def test_f09_flags_all_numa_and_link_anomalies() -> None:
    dev = f09.PcieDevice("gpu_x", root_numa_node=1, current_gen=3, max_gen=4, current_width=8, max_width=16)
    bind = f09.DmaBinding("job_bad", cpu_numa_node=0, mem_numa_node=0, device_id="gpu_x", required_dma_gbps=10.0)
    res = f09.audit_dma_bindings([dev], [bind])
    finding = res["findings"][0]
    assert finding["status"] == "ACTION_REQUIRED"
    assert set(finding["issues"]) == {
        "CROSS_NUMA_CPU_DEVICE",
        "CROSS_NUMA_MEM_DEVICE",
        "PCIE_LINK_WIDTH_DOWNGRADE",
        "PCIE_LINK_SPEED_DOWNGRADE",
        "PCIE_BW_BOTTLENECK",
    }
    assert finding["recommended_pin"] == {"cpu_numa_node": 1, "mem_numa_node": 1}


def test_f09_optimal_binding_and_invalid_specs() -> None:
    dev = f09.PcieDevice("g0", 0, 4, 4, 16, 16)
    bind = f09.DmaBinding("ok", 0, 0, "g0", 8.0)
    res = f09.audit_dma_bindings([dev], [bind])
    assert res["flagged_bindings"] == 0
    assert res["findings"][0]["status"] == "OPTIMAL"
    with pytest.raises(ValueError, match="unsupported PCIe"):
        f09.pcie_link_bandwidth_gbps(9, 16)
    with pytest.raises(ValueError, match="unknown device"):
        f09.audit_dma_bindings([dev], [f09.DmaBinding("bad", 0, 0, "missing", 1.0)])


# ---------------------------------------------------------------------------
# f10: Silicon vs Wall power attribution & residual analyzer
# ---------------------------------------------------------------------------


def test_f10_psu_efficiency_peaks_at_half_load() -> None:
    eff_20 = f10.psu_efficiency(0.2, "TITANIUM")
    eff_50 = f10.psu_efficiency(0.5, "TITANIUM")
    eff_100 = f10.psu_efficiency(1.0, "TITANIUM")
    assert eff_50 == pytest.approx(0.96)
    assert eff_50 > eff_20
    assert eff_50 > eff_100
    assert f10.psu_efficiency(0.5, "GOLD") < f10.psu_efficiency(0.5, "PLATINUM") < eff_50


def test_f10_provenance_dedup_and_energy_conservation() -> None:
    samples = [
        f10.PowerSample("rapl", 100.0, "silicon", includes_wall_overhead=False),
        f10.PowerSample("nvml", 140.0, "silicon", includes_wall_overhead=False),
        f10.PowerSample("ilo", 310.0, "wall", includes_wall_overhead=True),
        f10.PowerSample("ups", 318.0, "wall", includes_wall_overhead=True),
    ]
    res = f10.attribute_power(samples, psu_rated_w=800.0, psu_rating="PLATINUM", known_aux_dc_w=30.0)
    assert res["authoritative_wall_source"] == "ups"
    assert res["ilo_vs_ups_delta_w"] == pytest.approx(8.0)
    assert "MULTI_WALL_METER_DEDUPLICATED" in res["flags"]
    assert res["conservation_error_w"] < 1e-6
    assert res["silicon_total_w"] == pytest.approx(240.0)


def test_f10_provenance_conflicts_and_negative_overhead_anomaly() -> None:
    bad_silicon = [
        f10.PowerSample("rapl_bad", 120.0, "silicon", includes_wall_overhead=True),
        f10.PowerSample("ups", 200.0, "wall", includes_wall_overhead=True),
    ]
    with pytest.raises(ValueError, match="cannot include wall overhead"):
        f10.attribute_power(bad_silicon, strict_provenance=True)

    # Wall sample marked includes_wall_overhead=False is demoted to chassis_dc in non-strict mode.
    demoted = [
        f10.PowerSample("rapl", 150.0, "silicon", includes_wall_overhead=False),
        f10.PowerSample("ilo_dc", 180.0, "wall", includes_wall_overhead=False),
    ]
    res = f10.attribute_power(demoted)
    assert "PROVENANCE_MISMATCH_TREATED_AS_DC:ilo_dc" in res["flags"]
    assert "WALL_ESTIMATED_FROM_CHASSIS_DC" in res["flags"]
    assert float(res["wall_w"]) > 180.0

    # Wall reading below silicon reading triggers NEGATIVE_OVERHEAD_ANOMALY.
    skewed = [
        f10.PowerSample("nvml", 250.0, "silicon", includes_wall_overhead=False),
        f10.PowerSample("ups", 210.0, "wall", includes_wall_overhead=True),
    ]
    res_skew = f10.attribute_power(skewed)
    assert "NEGATIVE_OVERHEAD_ANOMALY" in res_skew["flags"]


def test_suite_01_fail_closed_and_algorithmic_regressions() -> None:
    # f02: large lambda log-space Poisson tail + exact DP over non-convex cyclic_scan cliff
    assert f02.poisson_overflow_probability(800.0, ways=1000) < 1e-10
    with pytest.raises(ValueError):
        f02.poisson_overflow_probability(math.nan, ways=4)
    mib = 1024 * 1024
    llc = f02.LLCSpec(size_bytes=4 * mib, ways=4, line_size_bytes=64)
    workers = [
        f02.CacheWorker("cyclic", 3 * mib, "cyclic_scan", access_rate_weight=10.0),
        f02.CacheWorker("small", 1 * mib, "uniform_random", access_rate_weight=1.0),
    ]
    alloc = f02.allocate_cat_ways(llc, workers)
    assert alloc["cyclic"] == 3 and alloc["small"] == 1

    # f03: NaN fail-closed
    with pytest.raises(ValueError):
        f03.analyze_roofline("FP16", math.nan)
    with pytest.raises(ValueError):
        f03.linear_layer_arithmetic_intensity(1, 128, 128, "INVALID")  # type: ignore[arg-type]

    # f04: duplicate unreleased seq_id fails closed
    geom = f04.ModelKvGeometry(1, 1, 32)
    with pytest.raises(ValueError, match="duplicate active seq_id"):
        f04.simulate_paged_attention(
            geom, "FP16", 1024 * 1024, 16, [("s1", list(range(32))), ("s1", list(range(32)))]
        )

    # f08: NaN sample & NaN hard_stop_c fail closed; causal right-endpoint derivative has zero lag
    with pytest.raises(ValueError):
        f08.evaluate_thermal_state([60.0, 61.0, 62.0, 63.0, 64.0, 65.0, math.nan])
    with pytest.raises(ValueError):
        f08.evaluate_thermal_state([60.0] * 7, hard_stop_c=math.nan)
    dt_s = 0.5
    quad = [56.0 + 0.55 * (i * dt_s) + 0.08 * ((i * dt_s) ** 2) for i in range(18)]
    qres = f08.evaluate_thermal_state(quad, dt_s=dt_s)
    assert float(qres["dT_dt_c_per_s"]) == pytest.approx(0.55 + 0.16 * (17 * dt_s), abs=1e-4)

    # f09: NaN fail-closed
    dev = f09.PcieDevice("g0", 0, 4, 4, 16, 16)
    with pytest.raises(ValueError):
        f09.audit_dma_bindings([dev], [f09.DmaBinding("bad", 0, 0, "g0", math.nan)])

    # f10: strict_provenance rejects chassis_dc wall promotion; max-watts source attribution; NaN rejected
    with pytest.raises(ValueError, match="chassis_dc"):
        f10.attribute_power(
            [
                f10.PowerSample("rapl", 100.0, "silicon", includes_wall_overhead=False),
                f10.PowerSample("dc_bad", 150.0, "chassis_dc", includes_wall_overhead=True),
            ],
            strict_provenance=True,
        )
    res_dc = f10.attribute_power(
        [
            f10.PowerSample("rapl", 100.0, "silicon", includes_wall_overhead=False),
            f10.PowerSample("dc_low", 140.0, "chassis_dc", includes_wall_overhead=False),
            f10.PowerSample("dc_high", 200.0, "chassis_dc", includes_wall_overhead=False),
        ]
    )
    assert res_dc["authoritative_wall_source"] == "estimated_from:dc_high"
    with pytest.raises(ValueError):
        f10.attribute_power(
            [
                f10.PowerSample("rapl", math.nan, "silicon", includes_wall_overhead=False),
                f10.PowerSample("ups", 200.0, "wall", includes_wall_overhead=True),
            ]
        )


def test_suite_01_f01_f05_f06_nonfinite_and_zero_duration_guards() -> None:
    cores = f01.default_arrowlake_topology()[:2]
    # f01: tdp_w=inf/nan, ipc_weight=nan, tj_max_c=inf, thermal_lambda_mm=nan, core.temp_c=nan
    for bad_tdp in (math.inf, math.nan):
        with pytest.raises(ValueError):
            f01.optimize_pinning(
                cores, [f01.WorkloadSpec("w", "throughput", cache_intensity=0.5, tdp_w=bad_tdp)]
            )
    with pytest.raises(ValueError):
        f01.optimize_pinning(
            cores,
            [f01.WorkloadSpec("w", "throughput", cache_intensity=0.5, tdp_w=5.0, ipc_weight=math.nan)],
        )
    with pytest.raises(ValueError):
        f01.optimize_pinning(
            cores,
            [f01.WorkloadSpec("w", "throughput", cache_intensity=0.5, tdp_w=5.0)],
            tj_max_c=math.inf,
        )
    with pytest.raises(ValueError):
        f01.optimize_pinning(
            cores,
            [f01.WorkloadSpec("w", "throughput", cache_intensity=0.5, tdp_w=5.0)],
            thermal_lambda_mm=math.nan,
        )
    bad_core = f01.CoreDescriptor(0, "P", 0, 0, 0.0, 0.0, 2.0, 4.0, 2048, temp_c=math.nan)
    with pytest.raises(ValueError):
        f01.unary_placement_cost(
            f01.WorkloadSpec("w", "throughput", cache_intensity=0.5, tdp_w=5.0), bad_core
        )

    # f05: non-finite draft_ms, target_ms, verify_slope_ms, alpha rejected
    for bad_val in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError):
            f05.breakeven_alpha(bad_val, 20.0)
        with pytest.raises(ValueError):
            f05.breakeven_alpha(2.0, bad_val)
        with pytest.raises(ValueError):
            f05.solve_optimal_gamma(2.0, 20.0, alpha=0.5, verify_slope_ms=bad_val)
        with pytest.raises(ValueError):
            f05.expected_tokens_geometric(3, bad_val)

    # f06: zero-duration DAG yields finite JSON (speedup_vs_cpu_only=None, never inf)
    devs = f06.default_arrowlake_devices()
    zero_task = [
        f06.DagTask("z0", (), 0, {"CPU": 0.0}, {"CPU": 5.0}, {"CPU": 5.0}),
    ]
    zres = f06.partition_dag(zero_task, devs)
    assert zres["makespan_ms"] == 0.0
    assert zres["speedup_vs_cpu_only"] is None
    json.dumps(zres, allow_nan=False)

    # f06: non-finite transfer_bw_gbps, package_tdp_w, dram_bw_gbps, and task costs fail closed
    t_ok = [
        f06.DagTask("a", (), 1024, {"CPU": 1.0}, {"CPU": 5.0}, {"CPU": 5.0}),
        f06.DagTask("b", ("a",), 1024, {"IGPU": 1.0}, {"IGPU": 5.0}, {"IGPU": 5.0}),
    ]
    for bad_bw in (math.nan, math.inf, 0.0, -5.0):
        with pytest.raises(ValueError):
            f06.partition_dag(t_ok, devs, transfer_bw_gbps={("CPU", "IGPU"): bad_bw})
    with pytest.raises(ValueError):
        f06.partition_dag(t_ok, devs, package_tdp_w=math.nan)
    with pytest.raises(ValueError):
        f06.partition_dag(
            [f06.DagTask("bad", (), 0, {"CPU": math.inf}, {"CPU": 5.0}, {"CPU": 5.0})], devs
        )
