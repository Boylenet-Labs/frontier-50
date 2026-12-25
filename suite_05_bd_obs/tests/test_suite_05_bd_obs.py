"""Comprehensive pytest suite for Boylenet Frontier Suite 5 (Ideas #41-#49)."""

from __future__ import annotations

import ast
import hashlib
import io
import json
import sys
from pathlib import Path

import pytest

from suite_05_bd_obs import (
    f41_sqlite_wal_fts5_forensics as f41,
)
from suite_05_bd_obs import (
    f42_adaptive_domain_rate_limiter as f42,
)
from suite_05_bd_obs import (
    f43_url_dedup_bloom_simhash as f43,
)
from suite_05_bd_obs import (
    f44_wacz_merkle_verifier as f44,
)
from suite_05_bd_obs import (
    f45_lttb_spike_downsampler as f45,
)
from suite_05_bd_obs import (
    f46_evidence_receipt_chain as f46,
)
from suite_05_bd_obs import (
    f47_schema_evolution_matrix as f47,
)
from suite_05_bd_obs import (
    f48_svg_telemetry_chart_engine as f48,
)
from suite_05_bd_obs import (
    f49_runbook_drift_analyzer as f49,
)
from suite_05_bd_obs import (
    suite_registry,
)

SUITE_DIR = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Registry, Determinism, Stdlib-Only & Offline Controls
# ---------------------------------------------------------------------------


def test_registry_exports_all_nine_modules_and_meta() -> None:
    assert len(suite_registry.MODULES) == 9
    assert suite_registry.SUITE_META["module_count"] == 9
    assert suite_registry.SUITE_META["status"] == "VERIFIED"
    seen_ids: set[str] = set()
    for mod in suite_registry.MODULES:
        meta = mod.MODULE_META
        for key in ("id", "name", "category", "summary", "status"):
            assert key in meta and isinstance(meta[key], str) and meta[key]
        assert meta["status"] == "VERIFIED"
        assert meta["id"] not in seen_ids
        seen_ids.add(meta["id"])
        assert callable(mod.run_demo)


def test_registry_run_all_is_deterministic_json_and_offline_labeled() -> None:
    first = suite_registry.run_all()
    second = suite_registry.run_all()
    assert first == second
    serialized = json.dumps(first, allow_nan=False, sort_keys=True)
    assert len(serialized) > 500
    assert len(first["results"]) == 9
    for mod_id, entry in first["results"].items():
        out = entry["output"]
        assert out["module_id"] == mod_id
        assert out["offline"] is True
        assert out["mode"] == "OFFLINE_SIMULATION"
        assert out["status"] == "VERIFIED"


def test_registry_get_module_positive_and_negative() -> None:
    mod = suite_registry.get_module("f44_wacz_merkle_verifier")
    assert mod is f44
    with pytest.raises(KeyError):
        suite_registry.get_module("f99_nonexistent")


def test_all_suite_modules_strictly_pure_stdlib() -> None:
    local_mods = {p.stem for p in SUITE_DIR.glob("*.py")}
    allowed = set(sys.stdlib_module_names) | local_mods
    for py_file in sorted(SUITE_DIR.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    assert top in allowed, f"{py_file.name} imports non-stdlib {top!r}"
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                top = node.module.split(".", 1)[0]
                assert top in allowed, f"{py_file.name} imports non-stdlib {top!r}"


def test_package_import_works_from_frontier_parent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(SUITE_DIR.parent))
    import importlib

    pkg = importlib.import_module("suite_05_bd_obs")
    assert len(pkg.MODULES) == 9
    assert pkg.SUITE_META["suite_id"] == "suite_05_bd_obs"


# ---------------------------------------------------------------------------
# f41: SQLite WAL & FTS5 Forensics
# ---------------------------------------------------------------------------


def test_f41_healthy_db_wal_and_fts5_parity(tmp_path: Path) -> None:
    db_path = f41.build_synthetic_forensic_db(
        tmp_path / "clean.db",
        num_docs=30,
        delete_for_freelist=4,
        keep_active_wal=True,
    )
    report = f41.analyze_sqlite_database(
        db_path,
        fts_specs=(("archive_docs", "archive_docs_fts", "id", ("title", "body")),),
        freelist_warn_ratio=0.5,
        min_fill_warn=0.05,
    )

    assert report.healthy is True
    assert report.severity == "OK"
    assert report.integrity_ok is True
    assert report.quick_check_ok is True
    assert report.storage.journal_mode == "wal"
    assert 0.0 < report.storage.btree_fill_density <= 1.0
    assert report.wal.present is True
    assert report.wal.healthy is True
    assert report.wal.active_valid_frames >= 1
    assert report.wal.commit_frames >= 1
    assert report.fts5_reports[0].healthy is True
    assert report.fts5_reports[0].token_parity_ratio == 1.0
    assert report.fts5_reports[0].native_integrity_ok is True


def test_f41_readonly_analysis_does_not_mutate_db_bytes(tmp_path: Path) -> None:
    db_path = f41.build_synthetic_forensic_db(
        tmp_path / "immutable.db", num_docs=16, delete_for_freelist=2
    )
    before_sha = hashlib.sha256(db_path.read_bytes()).hexdigest()
    f41.analyze_sqlite_database(
        db_path,
        fts_specs=(("archive_docs", "archive_docs_fts", "id", ("title", "body")),),
    )
    after_sha = hashlib.sha256(db_path.read_bytes()).hexdigest()
    assert before_sha == after_sha


def test_f41_detects_fts5_orphan_and_token_drift(tmp_path: Path) -> None:
    db_path = f41.build_synthetic_forensic_db(
        tmp_path / "drifted.db",
        num_docs=24,
        delete_for_freelist=4,
        induce_fts_drift=True,
        corrupt_wal_frame=False,
    )
    report = f41.analyze_sqlite_database(
        db_path,
        fts_specs=(("archive_docs", "archive_docs_fts", "id", ("title", "body")),),
    )
    fts = report.fts5_reports[0]
    assert report.healthy is False
    assert report.severity == "CRITICAL"
    assert fts.healthy is False
    assert 23 in fts.orphan_rowids
    assert 24 in fts.mismatched_token_rowids
    assert fts.native_integrity_ok is False


def test_f41_detects_single_bit_wal_corruption_and_truncated_wal(tmp_path: Path) -> None:
    db_path = f41.build_synthetic_forensic_db(
        tmp_path / "badwal.db",
        num_docs=20,
        delete_for_freelist=2,
        corrupt_wal_frame=True,
    )
    report = f41.analyze_sqlite_database(db_path)
    assert report.wal.healthy is False
    assert 0 in report.wal.corrupt_frame_indices
    assert report.severity == "CRITICAL"

    trunc_wal = tmp_path / "trunc.db-wal"
    trunc_wal.write_bytes(b"short_wal_hdr")
    trunc_rep = f41.inspect_wal_file(trunc_wal)
    assert trunc_rep.healthy is False
    assert trunc_rep.header_valid is False


def test_f41_missing_wal_is_healthy_and_unsafe_identifier_rejected(tmp_path: Path) -> None:
    absent_rep = f41.inspect_wal_file(tmp_path / "nope.db-wal")
    assert absent_rep.present is False
    assert absent_rep.healthy is True

    empty_wal = tmp_path / "empty.db-wal"
    empty_wal.write_bytes(b"")
    assert f41.inspect_wal_file(empty_wal).healthy is True

    db_path = f41.build_synthetic_forensic_db(tmp_path / "safe.db", num_docs=6, delete_for_freelist=0)
    with pytest.raises(ValueError, match="Unsafe SQL identifier"):
        f41.analyze_sqlite_database(
            db_path,
            fts_specs=(("archive_docs; DROP TABLE x", "archive_docs_fts", "id", ("body",)),),
        )


def test_f41_high_freelist_triggers_warn(tmp_path: Path) -> None:
    db_path = f41.build_synthetic_forensic_db(
        tmp_path / "frag.db", num_docs=40, delete_for_freelist=20
    )
    report = f41.analyze_sqlite_database(
        db_path,
        fts_specs=(("archive_docs", "archive_docs_fts", "id", ("title", "body")),),
        freelist_warn_ratio=0.05,
    )
    assert report.storage.freelist_count > 0
    assert report.healthy is True
    assert report.severity == "WARN"


# ---------------------------------------------------------------------------
# f42: Adaptive Per-Domain Rate Limiter & Storm Simulator
# ---------------------------------------------------------------------------


def test_f42_parse_retry_after_delta_http_date_and_invalid() -> None:
    assert f42.parse_retry_after("12") == 12.0
    assert f42.parse_retry_after("2.5") == 2.5
    assert f42.parse_retry_after(-5) == 0.0
    assert f42.parse_retry_after("not-a-date") is None
    assert f42.parse_retry_after("") is None
    assert f42.parse_retry_after(None) is None

    # Fixed epoch 2026-12-25T06:00:00Z + 45 seconds
    http_date = "Fri, 25 Dec 2026 06:00:45 GMT"
    parsed = f42.parse_retry_after(http_date, now_epoch=f42.DEMO_BASE_EPOCH)
    assert parsed == pytest.approx(45.0, abs=0.01)


def test_f42_aimd_decrease_and_additive_increase_bounds() -> None:
    policy = f42.DomainPolicy(
        initial_rps=8.0,
        min_rps=1.0,
        max_rps=10.0,
        additive_step=1.0,
        multiplicative_beta=0.5,
        successes_per_increase=2,
    )
    lim = f42.DomainRateLimiter("test.example.invalid", policy=policy, seed=7)
    ok, _ = lim.try_acquire(0.0)
    assert ok is True
    cooldown = lim.record_outcome(0.1, 429, retry_after="3.0")
    assert lim.current_rps == 4.0
    assert cooldown >= 3.0
    # Must refuse requests before retry_after deadline (0.1 + 3.0 = 3.1).
    ok_early, wait_s = lim.try_acquire(1.0)
    assert ok_early is False
    assert wait_s >= 2.0

    # Two consecutive 200s trigger +1.0 RPS additive increase.
    for t in (4.0, 5.0):
        assert lim.try_acquire(t)[0] is True
        lim.record_outcome(t + 0.05, 200)
    assert lim.current_rps == 5.0


@pytest.mark.parametrize("mode", ["full", "equal", "decorrelated"])
def test_f42_jitter_modes_deterministic_and_bounded(mode: str) -> None:
    policy = f42.DomainPolicy(base_backoff_s=0.5, max_backoff_s=8.0, jitter_mode=mode)  # type: ignore[arg-type]
    a = f42.DomainRateLimiter("a.invalid", policy=policy, seed=99)
    b = f42.DomainRateLimiter("a.invalid", policy=policy, seed=99)
    for step in range(4):
        wa = a.record_outcome(float(step * 10), 503)
        wb = b.record_outcome(float(step * 10), 503)
        assert wa == wb
        assert 0.0 <= wa <= 8.0


def test_f42_multi_domain_isolation() -> None:
    reg = f42.MultiDomainRateLimiter(f42.DomainPolicy(initial_rps=10.0, multiplicative_beta=0.5))
    lim_a = reg.for_domain("storm.example.invalid")
    lim_b = reg.for_domain("healthy.example.invalid")
    lim_a.record_outcome(0.0, 429, retry_after="5.0")
    assert lim_a.current_rps == 5.0
    assert lim_b.current_rps == 10.0
    assert lim_b.try_acquire(0.1)[0] is True


def test_f42_storm_simulator_adaptive_achieves_zero_violations_vs_naive() -> None:
    demo = f42.run_demo()
    adaptive = demo["adaptive_storm"]
    naive = demo["naive_storm"]
    assert adaptive["succeeded"] == 60
    assert adaptive["retry_after_violations"] == 0
    assert adaptive["polite_compliance_rate"] == 1.0
    assert naive["retry_after_violations"] > 0
    assert adaptive["wasted_attempt_ratio"] < naive["wasted_attempt_ratio"]


def test_f42_invalid_policy_raises() -> None:
    with pytest.raises(ValueError):
        f42.DomainPolicy(initial_rps=25.0, max_rps=10.0)
    with pytest.raises(ValueError):
        f42.DomainPolicy(multiplicative_beta=1.2)


# ---------------------------------------------------------------------------
# f43: URL Canonicalizer, Bloom Filter & 64-bit SimHash
# ---------------------------------------------------------------------------


def test_f43_rfc3986_canonicalization_edge_cases() -> None:
    u1 = "HTTP://Example.INVALID:80/a/b/c/./../../g/%7euser//file%2fname?z=9&utm_medium=cpc&a=1#frag"
    u2 = "http://example.invalid/a/g/~user/file%2Fname?a=1&z=9&gclid=abc"
    c1 = f43.canonicalize_url(u1)
    c2 = f43.canonicalize_url(u2)
    assert c1 == c2 == "http://example.invalid/a/g/~user/file%2Fname?a=1&z=9"

    # IPv6 + non-default port preserved, default port elided.
    assert f43.canonicalize_url("https://[2001:DB8::1]:443") == "https://[2001:db8::1]/"
    assert f43.canonicalize_url("https://[2001:DB8::1]:8443/v1") == "https://[2001:db8::1]:8443/v1"


def test_f43_bloom_filter_zero_fn_fp_calibration_union_and_serde() -> None:
    bf1 = f43.BloomFilter.from_capacity(expected_items=1500, target_fp_rate=0.01)
    keys1 = [f"https://a.invalid/{i}" for i in range(1000)]
    keys2 = [f"https://b.invalid/{i}" for i in range(500)]
    bf1.update(keys1)

    bf2 = f43.BloomFilter(num_bits=bf1.num_bits, num_hashes=bf1.num_hashes)
    bf2.update(keys2)

    merged = bf1.union(bf2)
    restored = f43.BloomFilter.from_bytes(merged.to_bytes())
    assert all(k in restored for k in keys1 + keys2)

    probes = [f"https://unseen.invalid/{j}" for j in range(4000)]
    _, _, emp_fp = f43.measure_empirical_fp_rate(restored, probes)
    theo_fp = restored.theoretical_fp_rate()
    assert abs(emp_fp - theo_fp) < 0.015
    assert restored.memory_bytes == (restored.num_bits + 7) // 8


def test_f43_bloom_invalid_params_raise() -> None:
    with pytest.raises(ValueError):
        f43.BloomFilter.from_capacity(0, 0.01)
    with pytest.raises(ValueError):
        f43.BloomFilter.from_capacity(100, 1.0)
    with pytest.raises(ValueError):
        f43.BloomFilter.from_bytes(b"short")


def test_f43_simhash64_near_vs_distinct_and_empty() -> None:
    assert f43.compute_simhash64("") == 0
    a = "sqlite wal forensics verifies checksums page fill density freelist and fts5 token parity across offline snapshots"
    b = "sqlite wal forensics verifies checksums page fill density freelist and fts5 token parity across offline archives"
    c = "orchestra symphony violin cello percussion brass harmonic acoustic concert hall stage performance"
    fp_a = f43.compute_simhash64(a)
    fp_b = f43.compute_simhash64(b)
    fp_c = f43.compute_simhash64(c)
    assert f43.hamming_distance64(fp_a, fp_b) < f43.hamming_distance64(fp_a, fp_c)
    assert f43.hamming_distance64(fp_a, fp_a) == 0

    demo = f43.run_demo()
    matches = demo["simhash64"]["near_matches_for_base"]
    assert len(matches) == 1
    assert matches[0]["doc_id"] == "doc_near"


def test_f43_simhash_banded_index_exact_match_vs_bruteforce() -> None:
    idx = f43.SimHashIndex(bands=4)
    base = 0x0123456789ABCDEF
    idx.add("base", base)
    idx.add("dist_1", base ^ (1 << 5))
    idx.add("dist_3", base ^ ((1 << 2) | (1 << 20) | (1 << 55)))
    idx.add("dist_4", base ^ ((1 << 1) | (1 << 17) | (1 << 33) | (1 << 49)))

    hits_3 = idx.query(base, max_distance=3, exclude_doc_id="base")
    assert [h.doc_id for h in hits_3] == ["dist_1", "dist_3"]
    # Fallback scan when max_distance >= bands catches dist_4 too.
    hits_4 = idx.query(base, max_distance=4, exclude_doc_id="base")
    assert [h.doc_id for h in hits_4] == ["dist_1", "dist_3", "dist_4"]


def test_f43_percent_encoding_malformed_escape_safe() -> None:
    assert f43.normalize_percent_encoding("100%20ok%2f%7e%ZZ") == "100%20ok%2F~%25ZZ"


# ---------------------------------------------------------------------------
# f44: WACZ Streaming SHA-256 Merkle Verifier
# ---------------------------------------------------------------------------


def test_f44_exhaustive_rfc6962_inclusion_proofs_sizes_1_to_16() -> None:
    for n in range(1, 17):
        records = [
            f44.build_entry_record(
                f"archive/chunk-{i:02d}.warc",
                100 + i,
                hashlib.sha256(f"payload-{i}".encode()).hexdigest(),
            )
            for i in range(n)
        ]
        tree = f44.MerkleTree.from_records(records)
        for i in range(n):
            proof = tree.inclusion_proof(i)
            assert f44.verify_inclusion_proof(
                records[i].leaf_hash, i, n, proof, tree.root_hex
            ) is True
            # Wrong leaf index must fail (for n > 1).
            if n > 1:
                assert (
                    f44.verify_inclusion_proof(
                        records[i].leaf_hash, (i + 1) % n, n, proof, tree.root_hex
                    )
                    is False
                )


def test_f44_exhaustive_rfc9162_consistency_proofs_all_pairs_1_to_16() -> None:
    all_records = [
        f44.build_entry_record(
            f"entry-{i:02d}.bin",
            64 + i,
            hashlib.sha256(f"leaf-{i}".encode()).hexdigest(),
        )
        for i in range(16)
    ]
    trees = {n: f44.MerkleTree.from_records(all_records[:n]) for n in range(1, 17)}
    for n in range(1, 17):
        for m in range(1, n + 1):
            proof = trees[n].consistency_proof(m)
            assert f44.verify_consistency_proof(
                m, n, trees[m].root_hex, trees[n].root_hex, proof
            ) is True
            # Tampered old root must fail consistency verification.
            bad_root = ("0" if trees[m].root_hex[0] != "0" else "1") + trees[m].root_hex[1:]
            assert f44.verify_consistency_proof(
                m, n, bad_root, trees[n].root_hex, proof
            ) is False


def test_f44_domain_separation_and_forged_proof_rejected() -> None:
    left = f44.hash_leaf(b"a")
    right = f44.hash_leaf(b"b")
    assert f44.hash_leaf(left + right) != f44.hash_children(left, right)

    tree = f44.MerkleTree([left, right])
    proof = tree.inclusion_proof(0)
    # Flip 1 hex char in sibling hash
    forged = [("f" if proof[0][0] != "f" else "0") + proof[0][1:]]
    assert f44.verify_inclusion_proof(left.hex(), 0, 2, forged, tree.root_hex) is False


def test_f44_wacz_archive_tamper_missing_extra_and_reorder() -> None:
    entries = [
        ("datapackage.json", b'{"v":1}'),
        ("archive/a.warc", b"warc-a"),
        ("archive/b.warc", b"warc-b"),
    ]
    clean_zip = f44.create_synthetic_wacz_bytes(entries)
    manifest, _ = f44.build_wacz_merkle_manifest(io.BytesIO(clean_zip))
    assert f44.verify_wacz_archive(io.BytesIO(clean_zip), manifest).valid is True

    # 1-byte content tamper
    tampered_zip = f44.create_synthetic_wacz_bytes(
        [entries[0], ("archive/a.warc", b"warc-A"), entries[2]]
    )
    res_t = f44.verify_wacz_archive(io.BytesIO(tampered_zip), manifest)
    assert res_t.valid is False
    assert res_t.tampered_entries == ("archive/a.warc",)

    # Missing entry
    missing_zip = f44.create_synthetic_wacz_bytes(entries[:2])
    res_m = f44.verify_wacz_archive(io.BytesIO(missing_zip), manifest)
    assert res_m.valid is False
    assert res_m.missing_entries == ("archive/b.warc",)

    # Unexpected extra entry
    extra_zip = f44.create_synthetic_wacz_bytes(entries + [("rogue.txt", b"x")])
    res_e = f44.verify_wacz_archive(io.BytesIO(extra_zip), manifest)
    assert res_e.valid is False
    assert res_e.unexpected_entries == ("rogue.txt",)

    # Reordered entries
    reordered_zip = f44.create_synthetic_wacz_bytes([entries[0], entries[2], entries[1]])
    res_r = f44.verify_wacz_archive(io.BytesIO(reordered_zip), manifest)
    assert res_r.valid is False
    assert res_r.order_mismatch is True


def test_f44_append_only_consistency_catches_retroactive_mutation() -> None:
    demo = f44.run_demo()
    assert demo["inclusion_proof"]["verified"] is True
    assert demo["consistency_proof_v1_to_v2"]["verified"] is True
    assert demo["tamper_controls"]["single_byte_archive_tamper_caught"] is True
    assert demo["tamper_controls"]["retroactive_history_consistency_rejected"] is True


def test_f44_empty_archive_edge_case() -> None:
    empty_zip = f44.create_synthetic_wacz_bytes([])
    manifest, tree = f44.build_wacz_merkle_manifest(io.BytesIO(empty_zip))
    assert manifest.tree_size == 0
    assert manifest.merkle_root == f44.empty_tree_root().hex()
    assert tree.consistency_proof(0) == []
    assert f44.verify_consistency_proof(0, 0, manifest.merkle_root, manifest.merkle_root, []) is True


# ---------------------------------------------------------------------------
# f45: Spike-Preserving LTTB Downsampler
# ---------------------------------------------------------------------------


def test_f45_spike_preserving_beats_plain_lttb_on_same_bucket_spikes() -> None:
    series, spikes = f45.generate_synthetic_thermal_series(1200)
    plain = f45.lttb_downsample(series, target_points=60)
    enhanced = f45.lttb_spike_preserving_downsample(
        series, target_points=60, high_threshold=85.0, mad_z_threshold=4.5
    )
    plain_m = f45.evaluate_downsampling(series, plain, spike_indices=spikes)
    enh_m = f45.evaluate_downsampling(series, enhanced.points, spike_indices=spikes)

    assert len(enhanced.points) == 60
    assert enh_m.spike_retention_rate == 1.0
    assert enh_m.peak_abs_error == 0.0
    assert enh_m.trough_abs_error == 0.0
    assert plain_m.spike_retention_rate < 1.0


def test_f45_global_extrema_retained_without_threshold() -> None:
    pts = [(float(i), 50.0 + (2.0 if i == 37 else (-3.0 if i == 88 else 0.1 * (i % 5)))) for i in range(200)]
    res = f45.lttb_spike_preserving_downsample(pts, target_points=20, mad_z_threshold=100.0)
    ys = [p[1] for p in res.points]
    assert max(ys) == 52.0
    assert min(ys) == 47.0
    assert res.output_count == 20


def test_f45_constant_flat_series_no_zero_division() -> None:
    flat = [(float(i), 42.0) for i in range(100)]
    res = f45.lttb_spike_preserving_downsample(flat, target_points=15)
    assert res.output_count == 15
    assert all(p[1] == 42.0 for p in res.points)


def test_f45_spike_overflow_prioritizes_global_max_and_respects_budget() -> None:
    pts = [(float(i), 50.0) for i in range(100)]
    for k, idx in enumerate(range(10, 90, 10)):
        pts[idx] = (float(idx), 80.0 + k * 2.0)  # 8 distinct spikes, peak 94.0 at idx=80
    res = f45.lttb_spike_preserving_downsample(pts, target_points=5, high_threshold=75.0)
    assert res.spike_overflow is True
    assert res.output_count == 5
    assert max(p[1] for p in res.points) == 94.0


def test_f45_short_series_passthrough() -> None:
    pts = [(0.0, 1.0), (1.0, 5.0), (2.0, 2.0)]
    res = f45.lttb_spike_preserving_downsample(pts, target_points=10)
    assert list(res.points) == pts


def test_f45_non_finite_or_unsorted_timestamps_rejected() -> None:
    with pytest.raises(ValueError, match="Non-finite"):
        f45.lttb_downsample([(0.0, float("nan")), (1.0, 2.0)], target_points=2)
    with pytest.raises(ValueError, match="non-decreasing"):
        f45.lttb_downsample([(2.0, 1.0), (1.0, 2.0)], target_points=2)


# ---------------------------------------------------------------------------
# f46: Evidence Receipt Chain & SHA256SUMS Verifier
# ---------------------------------------------------------------------------


def test_f46_clean_chain_hmac_ndjson_and_sha256sums_pass(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_bytes(b"artifact-alpha\n")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub/b.bin").write_bytes(b"\x00\x01\x02\x03")

    ephemeral_key = hashlib.sha256(b"test-only-ephemeral-session-key").digest()
    chain = f46.ReceiptChain()
    chain.append_file(
        tmp_path, "a.txt", timestamp_utc="2026-12-25T06:00:00Z", actor="ci", action="seal", hmac_key=ephemeral_key
    )
    chain.append_file(
        tmp_path, "sub/b.bin", timestamp_utc="2026-12-25T06:01:00Z", actor="ci", action="seal", hmac_key=ephemeral_key
    )

    reloaded = f46.ReceiptChain.from_ndjson(chain.to_ndjson())
    sums = f46.generate_sha256sums(tmp_path)
    audit = f46.verify_bundle_provenance(
        tmp_path, reloaded.receipts, sums, hmac_key=ephemeral_key
    )
    assert audit.valid is True
    assert audit.chain_report.receipt_count == 2
    assert audit.sums_report.verified_files == ("a.txt", "sub/b.bin")

    # Wrong HMAC key must fail.
    wrong_key = hashlib.sha256(b"wrong-ephemeral-key").digest()
    bad_hmac = f46.verify_receipt_chain(reloaded.receipts, base_dir=tmp_path, hmac_key=wrong_key)
    assert bad_hmac.valid is False
    assert all(v.code == "HMAC_MISMATCH" for v in bad_hmac.violations)


def test_f46_tamper_single_byte_receipt_edit_caught(tmp_path: Path) -> None:
    (tmp_path / "doc.json").write_bytes(b"{}")
    chain = f46.ReceiptChain()
    r0 = chain.append_file(
        tmp_path, "doc.json", timestamp_utc="2026-12-25T06:00:00Z", actor="ci", action="seal"
    )
    edited = f46.EvidenceReceipt(**{**r0.to_dict(), "actor": "cJ"})
    rep = f46.verify_receipt_chain([edited], base_dir=tmp_path)
    assert rep.valid is False
    assert any(v.code == "RECEIPT_HASH_MISMATCH" for v in rep.violations)


def test_f46_tamper_reorder_and_missing_receipt_caught(tmp_path: Path) -> None:
    chain = f46.ReceiptChain()
    for i in range(4):
        p = tmp_path / f"f{i}.txt"
        p.write_bytes(f"data-{i}".encode())
        chain.append_file(
            tmp_path, f"f{i}.txt", timestamp_utc=f"2026-12-25T06:0{i}:00Z", actor="ci", action="seal"
        )

    swapped = list(chain.receipts)
    swapped[1], swapped[2] = swapped[2], swapped[1]
    rep_swap = f46.verify_receipt_chain(swapped, base_dir=tmp_path)
    assert rep_swap.valid is False
    codes_swap = {v.code for v in rep_swap.violations}
    assert "PREV_HASH_MISMATCH" in codes_swap
    assert "REORDER_DETECTED" in codes_swap

    dropped = [chain.receipts[0], chain.receipts[2], chain.receipts[3]]
    rep_drop = f46.verify_receipt_chain(dropped, base_dir=tmp_path)
    assert rep_drop.valid is False
    codes_drop = {v.code for v in rep_drop.violations}
    assert "SEQ_GAP" in codes_drop
    assert "PREV_HASH_MISMATCH" in codes_drop


def test_f46_tamper_disk_single_byte_edit_caught(tmp_path: Path) -> None:
    p = tmp_path / "payload.txt"
    p.write_bytes(b"hello world")
    chain = f46.ReceiptChain()
    chain.append_file(tmp_path, "payload.txt", timestamp_utc="2026-12-25T06:00:00Z", actor="ci", action="seal")
    sums = f46.generate_sha256sums(tmp_path)

    p.write_bytes(b"hello worlD")  # 1-byte bit flip
    audit = f46.verify_bundle_provenance(tmp_path, chain.receipts, sums)
    assert audit.valid is False
    assert any(v.code == "ARTIFACT_HASH_MISMATCH" for v in audit.chain_report.violations)
    assert audit.sums_report.mismatched_files == ("payload.txt",)


def test_f46_sha256sums_missing_unexpected_malformed_and_duplicate(tmp_path: Path) -> None:
    (tmp_path / "ok.txt").write_bytes(b"ok")
    sums = f46.generate_sha256sums(tmp_path)
    (tmp_path / "untracked.txt").write_bytes(b"sneaky")

    rep_unexp = f46.verify_sha256sums(tmp_path, sums)
    assert rep_unexp.valid is False
    assert rep_unexp.unexpected_files == ("untracked.txt",)

    bad_sums = sums + sums + "not_a_valid_line\n" + ("a" * 64) + "  missing.txt\n"
    rep_bad = f46.verify_sha256sums(tmp_path, bad_sums, check_unexpected=False)
    assert rep_bad.valid is False
    assert rep_bad.missing_files == ("missing.txt",)
    assert len(rep_bad.malformed_lines) == 1
    assert rep_bad.duplicate_paths == ("ok.txt",)


def test_f46_path_traversal_blocked(tmp_path: Path) -> None:
    chain = f46.ReceiptChain()
    with pytest.raises(ValueError, match="Path traversal"):
        chain.append_file(
            tmp_path, "../escape.txt", timestamp_utc="2026-12-25T06:00:00Z", actor="ci", action="seal"
        )


# ---------------------------------------------------------------------------
# f47: JSON Schema Evolution Compatibility Matrix
# ---------------------------------------------------------------------------


def test_f47_additive_optional_field_is_full_compatible() -> None:
    v0 = {
        "type": "object",
        "required": ["id"],
        "properties": {"id": {"type": "string"}},
    }
    v1 = {
        "type": "object",
        "required": ["id"],
        "properties": {"id": {"type": "string"}, "note": {"type": "string"}},
    }
    rep = f47.compare_schemas(v0, v1, from_version="v0", to_version="v1")
    assert rep.compatibility == "FULL"
    assert rep.backward_compatible is True
    assert rep.forward_compatible is True
    assert f47.validate_instance({"id": "x"}, v1) == []


def test_f47_detects_field_drop_type_narrowing_enum_removal_and_required_add() -> None:
    demo = f47.run_demo()
    assert demo["v0_to_v1_compat"] == "FULL"
    assert demo["v1_to_v2_compat"] == "BREAKING"
    rules = set(demo["v1_to_v2_rule_ids"])
    assert "REQUIRED_FIELD_DROPPED" in rules
    assert "TYPE_NARROWED" in rules
    assert "ENUM_VALUE_REMOVED" in rules
    assert "REQUIRED_FIELD_ADDED" in rules
    assert demo["golden_v0_payload_valid_on_v1"] is True
    assert demo["golden_v0_payload_v2_error_count"] >= 3


def test_f47_type_subtyping_lattice_integer_number_and_disjoint() -> None:
    s_int = {"type": "integer"}
    s_num = {"type": "number"}
    s_str = {"type": "string"}

    widen = f47.compare_schemas(s_int, s_num)
    assert widen.compatibility == "BACKWARD_ONLY"
    assert widen.backward_compatible is True
    assert widen.forward_compatible is False

    narrow = f47.compare_schemas(s_num, s_int)
    assert narrow.compatibility == "FORWARD_ONLY"
    assert narrow.backward_compatible is False
    assert narrow.forward_compatible is True

    disjoint = f47.compare_schemas(s_str, s_int)
    assert disjoint.compatibility == "BREAKING"
    assert disjoint.changes[0].rule_id == "TYPE_INCOMPATIBLE"


def test_f47_union_nullable_and_enum_directions() -> None:
    s_str = {"type": "string"}
    s_nullable = {"type": ["string", "null"]}
    assert f47.compare_schemas(s_str, s_nullable).compatibility == "BACKWARD_ONLY"
    assert f47.compare_schemas(s_nullable, s_str).compatibility == "FORWARD_ONLY"

    e1 = {"type": "string", "enum": ["A", "B"]}
    e2 = {"type": "string", "enum": ["A", "B", "C"]}
    assert f47.compare_schemas(e1, e2).compatibility == "BACKWARD_ONLY"
    assert f47.compare_schemas(e2, e1).compatibility == "FORWARD_ONLY"


def test_f47_recursive_array_items_and_bounds() -> None:
    old = {
        "type": "object",
        "properties": {
            "nodes": {
                "type": "array",
                "minItems": 1,
                "items": {"type": "object", "properties": {"temp": {"type": "number", "maximum": 100}}},
            }
        },
    }
    new = {
        "type": "object",
        "properties": {
            "nodes": {
                "type": "array",
                "minItems": 2,
                "items": {"type": "object", "properties": {"temp": {"type": "integer", "maximum": 85}}},
            }
        },
    }
    rep = f47.compare_schemas(old, new)
    paths = {c.path for c in rep.changes}
    assert "$.nodes" in paths
    assert "$.nodes[*].temp" in paths
    assert rep.backward_compatible is False


def test_f47_validate_instance_bool_is_not_integer() -> None:
    schema = {"type": "integer", "minimum": 0}
    assert f47.validate_instance(1, schema) == []
    assert len(f47.validate_instance(True, schema)) == 1
    assert len(f47.validate_instance(-1, schema)) == 1


# ---------------------------------------------------------------------------
# f48: Pure-Stdlib SVG Telemetry Chart Engine
# ---------------------------------------------------------------------------


def test_f48_multi_series_line_chart_valid_xml_both_themes() -> None:
    pts = ((0.0, 50.0), (10.0, 72.5), (20.0, 89.0))
    for theme in ("dark", "light"):
        svg = f48.render_multi_series_line_chart(
            [f48.SeriesSpec("CPU", pts, color="#38bdf8", area_opacity=0.15, show_markers=True)],
            title="Thermal & Power",
            subtitle="Test Subtitle",
            threshold_bands=[f48.ThresholdBand("WARN", 75.0, 95.0)],
            reference_lines=[f48.ReferenceLine("Limit", 85.0)],
            theme=theme,  # type: ignore[arg-type]
        )
        check = f48.verify_svg_wellformed(svg)
        assert check["safe_static_svg"] is True
        assert "&amp;" in svg


def test_f48_gantt_timeline_renders_all_statuses_and_makespan() -> None:
    tasks = [
        f48.GanttTask("1", "build", "compile", 0.0, 3.0, "pass"),
        f48.GanttTask("2", "test", "unit", 3.0, 5.5, "fail"),
        f48.GanttTask("3", "lint", "ruff", 0.0, 1.2, "cached"),
        f48.GanttTask("4", "deploy", "stage", 8.5, 2.0, "skipped"),
        f48.GanttTask("5", "probe", "live", 8.5, 4.0, "running"),
    ]
    svg = f48.render_gantt_timeline(tasks, title="CI Gantt")
    assert f48.verify_svg_wellformed(svg)["safe_static_svg"] is True
    assert "Makespan: 12.5s" in svg


def test_f48_sparkline_single_point_and_flat_series() -> None:
    for values in ([42.0], [10.0, 10.0, 10.0], [1.0, 5.0, 2.0, 9.0]):
        svg = f48.render_sparkline(values, threshold=6.0)
        assert f48.verify_svg_wellformed(svg)["safe_static_svg"] is True


def test_f48_strict_xml_xss_and_color_injection_sanitization() -> None:
    hostile_title = '<script>alert("xss")</script> & \'quote\' \x00\x07'
    hostile_color = 'red" onload="alert(1)'
    svg = f48.render_sparkline([1.0, 2.0, 3.0], title=hostile_title, color=hostile_color)
    check = f48.verify_svg_wellformed(svg)
    assert check["safe_static_svg"] is True
    assert "<script>" not in svg
    assert "onload=" not in svg
    assert "&lt;script&gt;" in svg


def test_f48_non_finite_and_empty_inputs_rejected() -> None:
    with pytest.raises(ValueError):
        f48.render_sparkline([])
    with pytest.raises(ValueError):
        f48.render_sparkline([1.0, float("inf")])
    with pytest.raises(ValueError):
        f48.render_gantt_timeline([])
    with pytest.raises(ValueError):
        f48.render_multi_series_line_chart([])


# ---------------------------------------------------------------------------
# f49: Markdown Runbook Drift & Dead-Reference Analyzer
# ---------------------------------------------------------------------------


def test_f49_clean_runbook_passes_with_zero_drift(tmp_path: Path) -> None:
    (tmp_path / "scripts").mkdir()
    (tmp_path / "systemd").mkdir()
    (tmp_path / "docs").mkdir()
    (tmp_path / "scripts/run.py").write_text("print('ok')\n", encoding="utf-8")
    (tmp_path / "systemd/bd-worker@.service").write_text("[Unit]\n", encoding="utf-8")
    (tmp_path / "docs/GUIDE.md").write_text("# Guide\n\n## Recovery Steps\n", encoding="utf-8")
    (tmp_path / "docs/RUNBOOK.md").write_text(
        "# Ops\n\nWe run 3 ESXi hosts.\n"
        "See [Recovery](GUIDE.md#recovery-steps) and `scripts/run.py`.\n"
        "Use `application/json` over https://example.invalid/docs.\n"
        "```bash\nsystemctl status bd-worker@02.service multi-user.target\n```\n",
        encoding="utf-8",
    )

    rep = f49.analyze_runbooks(
        tmp_path,
        ["docs/RUNBOOK.md"],
        expected_host_counts={"esxi_hosts": 3},
        banned_patterns=[f49.BannedPattern("NO_FORCE", "git push --force")],
    )
    assert rep.passed is True
    assert rep.drift_score == 0
    assert rep.findings == ()


def test_f49_drifted_runbook_catches_all_five_drift_categories() -> None:
    demo = f49.run_demo()
    assert demo["clean_runbook"]["passed"] is True
    assert demo["clean_runbook"]["drift_score"] == 0
    stale = demo["stale_runbook"]
    assert stale["passed"] is False
    assert stale["dead_file_refs"] == 2
    assert stale["dead_anchor_refs"] == 1
    assert stale["unknown_systemd_units"] == 1
    assert stale["host_count_drifts"] == 2
    assert stale["banned_pattern_hits"] == 2
    assert set(stale["categories_triggered"]) == {
        "BANNED_PATTERN",
        "DEAD_ANCHOR_REF",
        "DEAD_FILE_REF",
        "HOST_COUNT_DRIFT",
        "UNKNOWN_SYSTEMD_UNIT",
    }


def test_f49_path_traversal_link_flagged_and_mime_not_false_positive(tmp_path: Path) -> None:
    (tmp_path / "RUNBOOK.md").write_text(
        "Read [Outside](../../../etc/hosts) and send `application/json` to `text/plain`.\n",
        encoding="utf-8",
    )
    rep = f49.analyze_runbooks(tmp_path, ["RUNBOOK.md"])
    assert rep.passed is False
    assert rep.dead_file_refs == 1
    assert rep.findings[0].reference == "../../../etc/hosts"


def test_f49_standard_os_targets_do_not_false_alarm(tmp_path: Path) -> None:
    (tmp_path / "RUNBOOK.md").write_text(
        "After=network-online.target\nWantedBy=multi-user.target\n",
        encoding="utf-8",
    )
    rep = f49.analyze_runbooks(tmp_path, ["RUNBOOK.md"])
    assert rep.passed is True
    assert rep.unknown_systemd_units == 0


def test_f49_missing_runbook_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        f49.analyze_runbooks(tmp_path, ["DOES_NOT_EXIST.md"])


def test_suite_05_fail_closed_and_security_regressions(tmp_path: Path) -> None:
    # f44: RFC 9162 empty-tree consistency proof rejects forged second_root when first==second==0
    empty_hex = f44.empty_tree_root().hex()
    assert f44.verify_consistency_proof(0, 0, empty_hex, empty_hex, []) is True
    assert f44.verify_consistency_proof(0, 0, empty_hex, "11" * 32, []) is False

    # f46: dotfiles (.gitignore, .github/ci.yml) round-trip cleanly in receipts & SHA256SUMS
    dot_dir = tmp_path / "dotrepo"
    (dot_dir / ".github").mkdir(parents=True)
    (dot_dir / ".gitignore").write_text("__pycache__/\n", encoding="utf-8")
    (dot_dir / ".github/ci.yml").write_text("name: ci\n", encoding="utf-8")
    chain = f46.ReceiptChain()
    chain.append_file(dot_dir, ".gitignore", timestamp_utc="2026-12-25T00:00:00Z", actor="t", action="a")
    chain.append_file(dot_dir, ".github/ci.yml", timestamp_utc="2026-12-25T00:01:00Z", actor="t", action="a")
    sums = f46.generate_sha256sums(dot_dir)
    audit = f46.verify_bundle_provenance(dot_dir, chain.receipts, sums)
    assert audit.valid is True
    assert ".gitignore" in audit.sums_report.verified_files
    assert ".github/ci.yml" in audit.sums_report.verified_files

    # f47: JSON Schema const distinguishes bool vs int
    assert len(f47.validate_instance(False, {"const": 0})) == 1
    assert f47.compare_schemas({"const": 0}, {"const": False}).compatibility != "FULL"

    # f48: verify_svg_wellformed rejects foreignObject/iframe/set/javascript: URI; Gantt rejects tiny width
    assert f48.verify_svg_wellformed('<svg><foreignObject><iframe/></foreignObject></svg>')["safe_static_svg"] is False
    assert f48.verify_svg_wellformed('<svg><a href="javascript:alert(1)">x</a></svg>')["safe_static_svg"] is False
    assert f48.verify_svg_wellformed('<svg><set attributeName="href" to="javascript:alert(1)"/></svg>')["safe_static_svg"] is False
    with pytest.raises(ValueError, match="width"):
        f48.render_gantt_timeline([f48.GanttTask("1", "a", "b", 0.0, 1.0, "pass")], width=100)

    # f49: dotdir references (.github/workflows/ci.yml) resolve cleanly without DEAD_FILE_REF
    rb_dir = tmp_path / "rbrepo"
    (rb_dir / ".github/workflows").mkdir(parents=True)
    (rb_dir / "docs").mkdir(parents=True)
    (rb_dir / ".github/workflows/ci.yml").write_text("name: ci\n", encoding="utf-8")
    (rb_dir / "docs/RUNBOOK.md").write_text("See `.github/workflows/ci.yml`.\n", encoding="utf-8")
    rb_rep = f49.analyze_runbooks(rb_dir, ["docs/RUNBOOK.md"])
    assert rb_rep.passed is True
    assert rb_rep.dead_file_refs == 0
