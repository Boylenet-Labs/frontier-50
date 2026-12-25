"""Comprehensive pytest suite for Boylenet Frontier Suite 3 (#21-#30)."""

from __future__ import annotations

import importlib
import math

import pytest

MODULE_IDS = (
    "f21_usbc_ring_resilience",
    "f22_ring_safe_reboot_planner",
    "f23_mptcp_hol_simulator",
    "f24_ospf_bfd_jitter_margin",
    "f25_p2p_mtu_matrix_validator",
    "f26_nfs_boot_dag_verifier",
    "f27_garage_quorum_availability",
    "f28_vsan_spindle_qd_pacer",
    "f29_cache_eviction_simulator",
    "f30_split_brain_fencing_prover",
)


def _imp(name: str):
    if __package__:
        pkg_root = __package__.rsplit(".", 1)[0]
        return importlib.import_module(f"{pkg_root}.{name}")
    return importlib.import_module(name)


suite_registry = _imp("suite_registry")
f21 = _imp("f21_usbc_ring_resilience")
f22 = _imp("f22_ring_safe_reboot_planner")
f23 = _imp("f23_mptcp_hol_simulator")
f24 = _imp("f24_ospf_bfd_jitter_margin")
f25 = _imp("f25_p2p_mtu_matrix_validator")
f26 = _imp("f26_nfs_boot_dag_verifier")
f27 = _imp("f27_garage_quorum_availability")
f28 = _imp("f28_vsan_spindle_qd_pacer")
f29 = _imp("f29_cache_eviction_simulator")
f30 = _imp("f30_split_brain_fencing_prover")


# ---- Suite Registry & Metadata Contract ----


def test_registry_exports_all_ten_modules():
    assert len(suite_registry.MODULES) == 10
    ids = tuple(m.MODULE_META["id"] for m in suite_registry.MODULES)
    assert ids == MODULE_IDS


def test_registry_run_all_deterministic_and_offline():
    first = suite_registry.run_all()
    second = suite_registry.run_all()
    assert first == second
    assert first["offline"] is True
    assert first["mode"] == "offline_simulation"
    assert first["module_count"] == 10
    assert first["all_verified"] is True
    assert set(first["results"].keys()) == set(MODULE_IDS)


@pytest.mark.parametrize("mod", suite_registry.MODULES)
def test_module_meta_and_demo_contract(mod):
    meta = mod.MODULE_META
    for key in ("id", "name", "category", "summary", "status"):
        assert meta.get(key)
    assert meta["status"] == "VERIFIED"
    out = mod.run_demo()
    assert isinstance(out, dict)
    assert out["offline"] is True
    assert out["module_id"] == meta["id"]


# ---- #21 f21_usbc_ring_resilience ----


def test_f21_pure_ring_6_exact_properties():
    g = f21.build_ring(6, mobius_chords=False)
    res = f21.analyze_resilience(g)
    assert res["edge_min_cut"] == 2
    assert res["bandwidth_min_cut_gbps"] == pytest.approx(20.0)
    assert res["vertex_connectivity"] == 2
    assert res["biconnectivity"]["is_biconnected"] is True
    assert res["biconnectivity"]["articulation_points"] == []
    assert res["biconnectivity"]["bridges"] == []
    assert res["baseline"]["diameter_hops"] == 3
    assert res["failures"]["link_1"]["survival_rate"] == 1.0
    assert res["failures"]["link_2"]["survival_rate"] == 0.0
    assert res["failures"]["node_1"]["survival_rate"] == 1.0
    assert res["failures"]["node_2"]["survival_rate"] < 1.0


def test_f21_mobius_ring_6_upgrade():
    g = f21.build_ring(6, mobius_chords=True)
    res = f21.analyze_resilience(g)
    assert res["edge_min_cut"] == 3
    assert res["bandwidth_min_cut_gbps"] == pytest.approx(30.0)
    assert res["vertex_connectivity"] == 3
    assert res["baseline"]["diameter_hops"] == 2
    assert res["failures"]["link_2"]["survival_rate"] == 1.0
    assert res["failures"]["node_2"]["survival_rate"] == 1.0
    assert res["failures"]["link_1"]["worst_hop_ratio"] >= 1.0


def test_f21_detects_bridge_and_articulation_point():
    # Two triangles linked by a single bridge edge
    edges = (
        f21.RingEdge("a", "b"),
        f21.RingEdge("b", "c"),
        f21.RingEdge("c", "a"),
        f21.RingEdge("c", "d"),
        f21.RingEdge("d", "e"),
        f21.RingEdge("e", "f"),
        f21.RingEdge("f", "d"),
    )
    g = f21.RingGraph(nodes=("a", "b", "c", "d", "e", "f"), edges=edges)
    res = f21.analyze_resilience(g)
    assert res["edge_min_cut"] == 1
    assert res["vertex_connectivity"] == 1
    assert res["biconnectivity"]["is_biconnected"] is False
    assert res["biconnectivity"]["bridges"] == [("c", "d")]
    assert res["biconnectivity"]["articulation_points"] == ["c", "d"]


def test_f21_edge_case_disconnected_and_validation():
    disc = f21.RingGraph(nodes=("a", "b", "c"), edges=(f21.RingEdge("a", "b"),))
    res = f21.analyze_resilience(disc)
    assert res["edge_min_cut"] == 0
    assert res["vertex_connectivity"] == 0
    assert res["baseline"]["connected"] is False
    assert res["baseline"]["diameter_hops"] is None
    with pytest.raises(ValueError):
        f21.build_ring(2)
    with pytest.raises(ValueError):
        f21.RingGraph(nodes=("a", "b"), edges=(f21.RingEdge("a", "a"),))


# ---- #22 f22_ring_safe_reboot_planner ----


def test_f22_golden_rule_pause_scope_and_units():
    members = tuple(f22.RingMember(f"n{i}", usb_power_share_enabled=True) for i in range(6))
    plan = f22.plan_safe_reboots(members, require_connected_survivors=False)
    assert plan["approved"] is True
    assert plan["wave_count"] == 2
    covered = sorted(n for w in plan["waves"] for n in w["targets"])
    assert covered == [f"n{i}" for i in range(6)]
    for wave in plan["waves"]:
        pause_step = next(s for s in wave["steps"] if s["phase"] == "golden_rule_pause")
        assert pause_step["units"] == ["usbc-ring-healer.timer", "usbc-mesh.service"]
        resume_step = next(s for s in wave["steps"] if s["phase"] == "golden_rule_resume")
        assert resume_step["units"] == ["usbc-mesh.service", "usbc-ring-healer.timer"]
        # Pause scope must include every target AND its downstream peer
        for t in wave["targets"]:
            idx = int(t[1:])
            downstream = f"n{(idx + 1) % 6}"
            assert t in pause_step["nodes"]
            assert downstream in pause_step["nodes"]


def test_f22_connected_survivor_enforcement():
    members = tuple(f22.RingMember(f"n{i}", usb_power_share_enabled=True) for i in range(6))
    pure = f22.plan_safe_reboots(members, require_connected_survivors=True)
    assert pure["approved"] is True
    # Removing any 2 non-adjacent nodes disconnects pure C_6, so 6 waves are strictly minimal
    assert pure["wave_count"] == 6
    assert all(w["survivors_connected"] for w in pure["waves"])
    mobius_edges = (("n0", "n3"), ("n1", "n4"), ("n2", "n5"))
    mobius = f22.plan_safe_reboots(
        members, extra_edges=mobius_edges, require_connected_survivors=True
    )
    assert mobius["approved"] is True
    assert mobius["wave_count"] == 3
    assert all(w["survivors_connected"] for w in mobius["waves"])


def test_f22_negative_power_share_and_quorum_block():
    members = (
        f22.RingMember("n0", usb_power_share_enabled=True),
        f22.RingMember("n1", usb_power_share_enabled=False, passes_downstream_power=True),
        f22.RingMember("n2", usb_power_share_enabled=True),
    )
    blocked = f22.plan_safe_reboots(members)
    assert blocked["approved"] is False
    assert blocked["power_share_violations"][0]["node"] == "n1"

    ok_members = tuple(f22.RingMember(f"n{i}", usb_power_share_enabled=True) for i in range(3))
    q_blocked = f22.plan_safe_reboots(ok_members, min_online_quorum=3)
    assert q_blocked["approved"] is False


def test_f22_edge_cases_single_and_empty_targets():
    one = (f22.RingMember("solo", usb_power_share_enabled=True),)
    assert f22.plan_safe_reboots(one, targets=())["wave_count"] == 0
    assert f22.plan_safe_reboots(one, min_online_quorum=0)["wave_count"] == 1
    with pytest.raises(ValueError):
        f22.plan_safe_reboots((), targets=())
    with pytest.raises(ValueError):
        f22.plan_safe_reboots(one, targets=("missing",))


# ---- #23 f23_mptcp_hol_simulator ----


def test_f23_all_schedulers_deliver_all_segments():
    comp = f23.compare_schedulers(num_segments=500, ofo_budget_segments=32)
    for sched, res in comp["results"].items():
        assert res["segments_delivered"] == 500, sched
        assert res["goodput_mbps"] > 0.0
        assert res["peak_ofo_utilization"] <= 1.0


def test_f23_smart_schedulers_reduce_hol_vs_default_under_asymmetry():
    comp = f23.compare_schedulers(num_segments=800, ofo_budget_segments=48)
    default_hol = comp["results"]["default"]["hol_stall_total_ms"]
    blest_v2_hol = comp["results"]["BLEST-v2"]["hol_stall_total_ms"]
    blest_hol = comp["results"]["BLEST"]["hol_stall_total_ms"]
    assert blest_v2_hol < default_hol
    assert blest_hol < default_hol
    assert comp["results"]["BLEST-v2"]["goodput_mbps"] >= comp["results"]["default"]["goodput_mbps"]


def test_f23_single_subflow_edge_case_and_invalid():
    solo = (f23.SubflowSpec("only", bandwidth_mbps=1000.0, base_rtt_ms=1.0, cwnd_segments=16),)
    res = f23.simulate_mptcp("BLEST-v2", solo, num_segments=100)
    assert res["segments_delivered"] == 100
    assert res["hol_stall_total_ms"] == 0.0
    with pytest.raises(ValueError):
        f23.simulate_mptcp("default", solo, num_segments=0)


# ---- #24 f24_ospf_bfd_jitter_margin ----


def test_f24_sched_ext_5s_watchdog_triggers_bfd_cliff():
    demo = f24.run_demo()
    coupled = demo["sched_ext_coupled"]
    normal = demo["isolated_normal"]
    assert coupled["bfd_hold_time_ms"] == 150.0
    assert coupled["watchdog_triggers_bfd_down"] is True
    assert coupled["watchdog_triggers_ospf_dead"] is True
    assert coupled["expected_flaps_per_year"] > 100.0
    assert coupled["stable_at_150ms"] is False
    assert normal["watchdog_triggers_bfd_down"] is False
    assert normal["stable_at_150ms"] is True
    assert normal["availability"] > coupled["availability"]


def test_f24_hold_time_sweep_monotonic_and_validation():
    sched_ext = f24.SchedulerJitterModel(
        name="wd",
        lognormal_mu=math.log(2.0),
        lognormal_sigma=0.8,
        watchdog_stall_rate_per_hour=0.1,
        watchdog_stall_ms=5000.0,
    )
    rows = f24.hold_time_sweep(sched_ext, tx_ms=50.0, mults=(3, 10, 105))
    assert rows[0]["stable"] is False
    assert rows[-1]["hold_time_ms"] == 5250.0
    assert rows[-1]["expected_flaps_per_year"] < rows[0]["expected_flaps_per_year"]
    with pytest.raises(ValueError):
        f24.analyze_timer_stability(f24.BfdOspfProfile(tx_interval_ms=0.0), sched_ext)


# ---- #25 f25_p2p_mtu_matrix_validator ----


def test_f25_flags_asymmetry_mss_and_pmtu_blackhole():
    demo = f25.run_demo()
    faulty = demo["faulty_audit"]
    codes = {f["code"] for f in faulty["findings"]}
    assert faulty["consistent"] is False
    assert "ASYMMETRIC_MTU" in codes
    assert "MSS_CLAMP_TOO_LARGE" in codes
    assert "MISSING_MSS_CLAMP" in codes
    assert "PMTU_BLACKHOLE" in codes
    assert faulty["has_pmtu_blackhole"] is True
    bh = faulty["blackholes"][0]
    assert bh["path_bottleneck_mtu"] == 1420
    assert bh["recommended_mss_clamp_ipv4"] == 1380


def test_f25_fixed_matrix_clean_and_encap_overflow():
    demo = f25.run_demo()
    assert demo["fixed_audit"]["consistent"] is True
    assert demo["fixed_audit"]["has_pmtu_blackhole"] is False
    tiny = (
        f25.P2PLink(
            "bad-tunnel",
            f25.LinkEndpoint("a", "eth0", mtu=1300, mss_clamp=1260),
            f25.LinkEndpoint("b", "eth0", mtu=1300, mss_clamp=1260),
            vlan_overhead_bytes=4,
            encap_overhead_bytes=60,
        ),
    )
    res = f25.validate_mtu_matrix(tiny)
    assert any(f["code"] == "SUB_MINIMUM_EFFECTIVE_MTU" for f in res["findings"])
    with pytest.raises(ValueError):
        f25.validate_mtu_matrix(())


# ---- #26 f26_nfs_boot_dag_verifier ----


def test_f26_tarjan_detects_multihop_and_self_cycles():
    units_cycle = (
        f26.UnitSpec("a", after=("c",)),
        f26.UnitSpec("b", after=("a",)),
        f26.UnitSpec("c", after=("b",)),
    )
    res = f26.verify_boot_dag(units_cycle)
    assert res["dag_valid"] is False
    assert res["cycle_count"] == 1
    assert res["cycles"] == [["a", "b", "c"]]

    self_loop = (f26.UnitSpec("solo", after=("solo",)),)
    res_self = f26.verify_boot_dag(self_loop)
    assert res_self["dag_valid"] is False
    assert res_self["cycles"] == [["solo"]]


def test_f26_clean_dag_and_nfsv42_recovery_model():
    demo = f26.run_demo()
    clean = demo["clean_dag"]
    assert clean["dag_valid"] is True
    assert clean["critical_path_s"] == pytest.approx(4.0)
    assert clean["warnings"] == []
    assert demo["cyclic_dag"]["dag_valid"] is False
    assert len(demo["cyclic_dag"]["warnings"]) >= 1

    soft = demo["nfs_recovery_comparison"]["soft_nconnect4_netdev"]
    hard = demo["nfs_recovery_comparison"]["hard_default"]
    assert soft["major_timeout_s"] == pytest.approx(12.0)  # 3.0s * (3 + 1)
    assert soft["returns_eio_on_outage"] is True
    assert soft["unbounded_hang_risk"] is False
    assert soft["boot_safe_netdev"] is True
    assert soft["nconnect_throughput_factor"] > 3.0
    assert hard["major_timeout_s"] is None
    assert hard["unbounded_hang_risk"] is True


def test_f26_udp_exponential_backoff_and_validation():
    udp = f26.model_nfs_recovery_latency("vers=4.0,proto=udp,soft,timeo=10,retrans=3")
    assert udp["retry_schedule_s"] == [1.0, 2.0, 4.0, 8.0]
    assert udp["major_timeout_s"] == pytest.approx(15.0)
    with pytest.raises(ValueError):
        f26.parse_nfs_options("timeo=0")
    with pytest.raises(ValueError):
        f26.parse_nfs_options("nconnect=32")


# ---- #27 f27_garage_quorum_availability ----


def test_f27_garage_4node_quorum_matrix():
    nodes = f27.default_garage_nodes()
    qm = f27.analyze_quorum_matrix(nodes, replication_factor=3, read_quorum=2, write_quorum=2)
    assert qm["strict_quorum_overlap"] is True
    assert qm["single_zone_loss_breaks_write"] is False
    assert qm["survival_by_failure_count"]["fail_0"]["write_survive_ratio"] == 1.0
    assert qm["survival_by_failure_count"]["fail_1"]["write_survive_ratio"] == 1.0
    assert qm["survival_by_failure_count"]["fail_2"]["write_survive_ratio"] == 0.0


def test_f27_shared_zone_negative_control_and_ctmc_ordering():
    colocated = (
        f27.GarageNode("node-a", zone="rack-1"),
        f27.GarageNode("node-b", zone="rack-1"),
        f27.GarageNode("node-c", zone="zone-c"),
        f27.GarageNode("node-d", zone="zone-d"),
    )
    qm = f27.analyze_quorum_matrix(colocated, replication_factor=3, read_quorum=2, write_quorum=2)
    assert qm["single_zone_loss_breaks_write"] is True

    demo = f27.run_demo()
    strict = demo["ctmc_policies"]["strict_quorum"]
    rebal = demo["ctmc_policies"]["auto_rebalance"]
    spare = demo["ctmc_policies"]["cold_spare"]
    assert 0.99 < strict["availability"] < rebal["availability"] < spare["availability"] < 1.0
    assert strict["mttf_hours"] < rebal["mttf_hours"]
    assert sum(strict["state_prob_by_failed_count"].values()) == pytest.approx(1.0, abs=1e-6)


# ---- #28 f28_vsan_spindle_qd_pacer ----


def test_f28_adaptive_pacer_enforces_qd25_and_1stream():
    demo = f28.run_demo()
    unpaced = demo["policies"]["unpaced_multistream"]
    static = demo["policies"]["fixed_1stream_static"]
    adaptive = demo["policies"]["adaptive_paced_qd25"]
    assert adaptive["invariant_compliant"] is True
    assert adaptive["max_qd_seen"] <= 25
    assert adaptive["qd_violation_hours"] == 0
    assert adaptive["stream_violation_hours"] == 0
    assert adaptive["completed"] is True
    assert unpaced["invariant_compliant"] is False
    assert unpaced["stream_violation_hours"] > 0
    assert unpaced["max_qd_seen"] > 25
    assert adaptive["max_fg_latency_ms"] < unpaced["max_fg_latency_ms"]
    assert static["stream_violation_hours"] == 0


def test_f28_peak_burst_edge_case():
    sp = f28.SpindleSpec(max_qd=25)
    step = f28.compute_resync_step("adaptive_paced_qd25", sp, fg_iops=1500.0)
    assert step["streams"] == 1
    assert step["resync_qd"] == 0
    assert step["resync_bw_mbs"] == 0.0
    with pytest.raises(ValueError):
        f28.compute_resync_step("adaptive_paced_qd25", sp, fg_iops=-1.0)


# ---- #29 f29_cache_eviction_simulator ----


def test_f29_scan_resistant_policies_beat_lru_on_zipf_ci():
    demo = f29.run_demo()
    res = demo["results"]
    assert res["S3-FIFO"]["object_hit_rate"] > res["LRU"]["object_hit_rate"]
    assert res["W-TinyLFU"]["object_hit_rate"] > res["LRU"]["object_hit_rate"]
    assert res["LFU"]["object_hit_rate"] > res["LRU"]["object_hit_rate"]
    for stats in res.values():
        assert 0.0 <= stats["object_hit_rate"] <= 1.0
        assert 0.0 <= stats["byte_hit_rate"] <= 1.0
        assert 0.0 <= stats["scan_pollution_ratio"] <= 1.0


def test_f29_edge_cases_empty_zero_cap_and_oversized():
    trace = [f29.CacheRequest("big", 1024), f29.CacheRequest("small", 128), f29.CacheRequest("small", 128)]
    for pol in ("LRU", "LFU", "S3-FIFO", "W-TinyLFU"):
        assert f29.simulate_cache(pol, [], 1024)["hits"] == 0
        assert f29.simulate_cache(pol, trace, 0)["misses"] == 3
        st = f29.simulate_cache(pol, trace, 256)
        assert st["hits"] == 1
        assert st["misses"] == 2
    with pytest.raises(ValueError):
        f29.simulate_cache("LRU", trace, -1)


# ---- #30 f30_split_brain_fencing_prover ----


def test_f30_exhaustive_4096_asymmetric_proof():
    demo = f30.run_demo()
    comp = demo["policy_comparison"]
    strict = comp["strict_fenced_quorum"]
    assert strict["total_matrices_checked"] == 4096
    assert strict["dual_primary_count"] == 0
    assert strict["safety_holds"] is True
    assert strict["liveness_matrices"] > 0

    for buggy in ("naive_unidirectional", "even_no_witness", "unbounded_stale_lease"):
        assert comp[buggy]["safety_holds"] is False
        assert comp[buggy]["dual_primary_count"] > 0
        assert len(comp[buggy]["counterexamples"]) >= 1

    five = demo["five_node_symmetric_proof"]
    assert five["symmetric_graphs_checked"] == 1024
    assert five["dual_primary_count"] == 0
    assert five["safety_holds"] is True


def test_f30_explicit_asymmetric_triangle_matrix():
    cluster = f30.default_asymmetric_cluster()
    # Asymmetric split: hub->all, node-a->(hub,node-b), node-b->(hub,node-a), witness silent
    reach = [
        [True, True, True, True],
        [False, True, False, False],
        [True, False, True, True],
        [True, False, True, True],
    ]
    strict_res = f30.check_custom_matrix(cluster, reach, policy="strict_fenced_quorum")
    naive_res = f30.check_custom_matrix(cluster, reach, policy="naive_unidirectional")
    assert strict_res["safe"] is True
    assert naive_res["safe"] is False
    assert naive_res["dual_primary"] is not None
    with pytest.raises(ValueError):
        f30.prove_partition_safety(cluster, max_exhaustive_nodes=3)


def test_suite_03_fail_closed_and_algorithmic_regressions():
    # f21: exact vertex connectivity for n=16 (two K_8 cliques bridged by 4 disjoint edges => kappa=4)
    nodes_16 = tuple(f"a{i}" for i in range(8)) + tuple(f"b{i}" for i in range(8))
    edges_16 = []
    for i in range(8):
        for j in range(i + 1, 8):
            edges_16.append(f21.RingEdge(f"a{i}", f"a{j}"))
            edges_16.append(f21.RingEdge(f"b{i}", f"b{j}"))
    for i in range(4):
        edges_16.append(f21.RingEdge(f"a{i}", f"b{i}"))
    g16 = f21.RingGraph(nodes=nodes_16, edges=tuple(edges_16))
    assert f21.exact_vertex_connectivity(g16) == 4
    with pytest.raises(ValueError):
        f21.RingGraph(nodes=("a", "b"), edges=(f21.RingEdge("a", "b", bandwidth_gbps=math.nan),))

    # f23: single lossless subflow has 0 receiver OFO usage; SubflowSpec validates inputs
    solo = (f23.SubflowSpec("only", bandwidth_mbps=1000.0, base_rtt_ms=1.0, cwnd_segments=32),)
    solo_res = f23.simulate_mptcp("default", solo, num_segments=100, ofo_budget_segments=16)
    assert solo_res["peak_ofo_bytes"] == 0
    assert solo_res["completed"] is True
    with pytest.raises(ValueError):
        f23.SubflowSpec("bad", bandwidth_mbps=-1.0, base_rtt_ms=1.0, cwnd_segments=4)
    with pytest.raises(ValueError):
        f23.SubflowSpec("bad", bandwidth_mbps=100.0, base_rtt_ms=1.0, cwnd_segments=0)

    # f24: no silent 200-cap below watchdog stall; rfc5880_jitter_factor validated
    big_wd = f24.SchedulerJitterModel(
        name="big_wd",
        lognormal_mu=math.log(1.0),
        lognormal_sigma=0.3,
        watchdog_stall_rate_per_hour=0.1,
        watchdog_stall_ms=20000.0,
    )
    f24_res = f24.analyze_timer_stability(f24.BfdOspfProfile(tx_interval_ms=50.0, detect_mult=3), big_wd)
    assert f24_res["recommended_hold_ms"] > 20000.0
    with pytest.raises(ValueError):
        f24.analyze_timer_stability(f24.BfdOspfProfile(rfc5880_jitter_factor=0.0), big_wd)

    # f25: asymmetric link widens no further than peer RX MTU, catching hub->edge-b & edge-a->edge-b blackholes; mss<=0 rejected
    demo_25 = f25.run_demo()["faulty_audit"]
    assert demo_25["widest_path_mtu"]["hub->edge-b"] == 1500
    assert demo_25["widest_path_mtu"]["edge-a->edge-b"] == 1500
    bh_pairs = {(b["src"], b["dst"]) for b in demo_25["blackholes"]}
    assert ("hub", "edge-b") in bh_pairs and ("edge-a", "edge-b") in bh_pairs
    zero_mss = (
        f25.P2PLink(
            "z",
            f25.LinkEndpoint("a", "eth0", mtu=9000, mss_clamp=0),
            f25.LinkEndpoint("b", "eth0", mtu=1500, mss_clamp=0),
            icmp_frag_needed_blocked=True,
        ),
    )
    z_res = f25.validate_mtu_matrix(zero_mss)
    assert z_res["has_pmtu_blackhole"] is True
    assert any(f["code"] == "INVALID_MSS_CLAMP" for f in z_res["findings"])

    # f27: unknown policy & invalid quorum/repair hours fail closed
    nodes = f27.default_garage_nodes()
    with pytest.raises(ValueError, match="Unknown failover policy"):
        f27.solve_ctmc_availability(nodes, policy="INVALID_POLICY")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        f27.solve_ctmc_availability(nodes, cold_spare_failover_hours=-5.0)
    with pytest.raises(ValueError):
        f27.solve_ctmc_availability(nodes, replication_factor=3, read_quorum=5)

    # f29: W-TinyLFU never exceeds capacity_bytes; non-positive request size rejected
    trace_cap = [f29.CacheRequest(f"p{i}", 190) for i in range(4)] * 2  # fill protected (760B)
    trace_cap += [f29.CacheRequest(f"q{i}", 190) for i in range(5)]  # exceed remaining 240B
    trace_cap += [f29.CacheRequest(f"p{i}", 190) for i in range(4)] + [f29.CacheRequest(f"q{i}", 190) for i in range(5)]
    wt_res = f29.simulate_cache("W-TinyLFU", trace_cap, capacity_bytes=1000)
    assert wt_res["evictions"] > 0
    with pytest.raises(ValueError):
        f29.simulate_cache("LRU", [f29.CacheRequest("neg", -10)], capacity_bytes=100)

    # f30: check_custom_matrix matches prove_partition_safety on unbounded_stale_lease; fenced_by_epoch=False fails safety; bogus policy fails closed
    cluster = f30.default_asymmetric_cluster()
    all_up = [[True] * 4 for _ in range(4)]
    assert f30.check_custom_matrix(cluster, all_up, policy="unbounded_stale_lease")["safe"] is True
    iso_3_1 = [
        [True, True, True, False],
        [True, True, True, False],
        [True, True, True, False],
        [False, False, False, True],
    ]
    assert f30.check_custom_matrix(cluster, iso_3_1, policy="unbounded_stale_lease")["safe"] is False
    unfenced = tuple(
        f30.ClusterParticipant(p.name, p.role, p.votes, p.can_be_primary, fenced_by_epoch=False)
        for p in cluster
    )
    assert f30.prove_partition_safety(unfenced, policy="strict_fenced_quorum")["safety_holds"] is False
    with pytest.raises(ValueError, match="Unknown policy"):
        f30.check_custom_matrix(cluster, all_up, policy="BOGUS_POLICY")  # type: ignore[arg-type]

    # f28: rpm=0, non-finite fg_iops, non-finite rebuild_gb, non-finite spec params fail closed
    for bad_kwargs in (
        {"rpm": 0},
        {"rpm": -7200},
        {"sequential_bw_mbs": 0.0},
        {"sequential_bw_mbs": math.nan},
        {"avg_seek_ms": math.nan},
        {"resync_block_mb": 0.0},
        {"fg_io_size_kb": math.inf},
        {"max_qd": 0},
    ):
        with pytest.raises(ValueError):
            f28.SpindleSpec(**bad_kwargs)
    good_sp = f28.SpindleSpec()
    for bad_iops in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError):
            f28.compute_resync_step("adaptive_paced_qd25", good_sp, fg_iops=bad_iops)
    for bad_gb in (math.nan, math.inf, 0.0, -10.0):
        with pytest.raises(ValueError):
            f28.simulate_rebuild("adaptive_paced_qd25", rebuild_gb=bad_gb)
    with pytest.raises(ValueError):
        f28.simulate_rebuild("adaptive_paced_qd25", hourly_fg_iops=(10.0, math.nan))
