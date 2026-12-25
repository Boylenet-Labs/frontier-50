"""Comprehensive integration tests for Idea #50: Unified Boylenet Frontier (`boylenet-frontier`)."""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import re
import subprocess
import sys
from importlib.abc import MetaPathFinder
from pathlib import Path
from typing import Any

import pytest

from boylenet_frontier import (
    CAPABILITY_SCHEMA_VERSION,
    PEER_STATUS_COULD_NOT_LOOK,
    RECEIPT_SCHEMA_VERSION,
    cli,
    ecosystem_bridge,
    html_explorer,
)
from boylenet_frontier import f50_frontier_catalog as f50
from suite_05_bd_obs import f44_wacz_merkle_verifier as f44

REPO_ROOT = Path(__file__).resolve().parent.parent
PKG_DIR = REPO_ROOT / "boylenet_frontier"


class _BlockEcosystemFinder(MetaPathFinder):
    """Meta-path hook simulating absence of optional `boylenet_ecosystem` package."""

    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> None:
        if fullname == "boylenet_ecosystem" or fullname.startswith("boylenet_ecosystem."):
            raise ModuleNotFoundError(f"Blocked optional package in test: {fullname}")
        return None


# ---------------------------------------------------------------------------
# 1. Catalog Discovery, Schema, AST Stdlib & Determinism Tests
# ---------------------------------------------------------------------------


def test_f50_module_meta_contract() -> None:
    meta = f50.MODULE_META
    assert meta["id"] == "f50"
    assert meta["idea_number"] == 50
    assert meta["status"] == "VERIFIED"
    assert meta["offline"] is True
    for key in ("id", "name", "category", "summary", "status"):
        assert isinstance(meta[key], str) and meta[key].strip()


def test_discover_all_50_modules_contiguous_and_unique() -> None:
    modules = f50.discover_modules()
    assert len(modules) == 50
    short_ids = [m.short_id for m in modules]
    assert short_ids == [f"f{i:02d}" for i in range(1, 51)]
    assert len({m.module_id for m in modules}) == 50
    assert [m.idea_number for m in modules] == list(range(1, 51))
    assert modules[-1].short_id == "f50"
    assert modules[-1].module_id == "f50"
    assert modules[-1].suite_id == "boylenet_frontier"

    counts: dict[str, int] = {}
    for mod in modules:
        counts[mod.suite_id] = counts.get(mod.suite_id, 0) + 1
    assert counts == {
        "suite_01_silicon": 10,
        "suite_02_power": 10,
        "suite_03_net_storage": 10,
        "suite_04_fleet_ci": 10,
        "suite_05_bd_obs": 9,
        "boylenet_frontier": 1,
    }


def test_validate_catalog_passes_schema_ast_and_opsec() -> None:
    report = f50.validate_catalog()
    assert report.valid is True
    assert report.total_modules == 50
    assert report.contiguous_1_to_50 is True
    assert report.unique_short_ids is True
    assert report.unique_module_ids is True
    assert report.schema_valid_count == 50
    assert report.pure_stdlib_valid_count == 50
    assert report.opsec_clean is True
    assert report.errors == ()


def test_all_top_level_boylenet_frontier_modules_pure_stdlib_ast() -> None:
    py_files = sorted(PKG_DIR.glob("*.py"))
    assert len(py_files) >= 6
    for py_file in py_files:
        res = f50.check_pure_stdlib_ast(
            py_file.read_text(encoding="utf-8"),
            rel_path=f"boylenet_frontier/{py_file.name}",
        )
        assert res.compliant is True, f"{py_file.name} non-stdlib imports: {res.disallowed_imports}"


def test_pure_stdlib_ast_checker_rejects_third_party_imports() -> None:
    bad_src = "import json\nimport requests\nfrom numpy import array\n"
    res = f50.check_pure_stdlib_ast(bad_src, rel_path="synthetic_bad.py")
    assert res.compliant is False
    assert "requests" in res.disallowed_imports
    assert "numpy" in res.disallowed_imports


def test_f50_run_demo_deterministic_and_non_recursive() -> None:
    d1 = f50.run_demo()
    d2 = f50.run_demo()
    assert f50.canonical_json_bytes(d1) == f50.canonical_json_bytes(d2)
    assert d1["module_id"] == "f50"
    assert d1["idea_number"] == 50
    assert d1["status"] == "VERIFIED"
    assert d1["total_modules"] == 50
    assert d1["catalog_valid"] is True
    assert d1["self_inclusion_proof_verified"] is True
    assert len(d1["catalog_descriptor_merkle_root"]) == 64


def test_run_all_50_succeeds_and_merkle_root_byte_identical_across_runs() -> None:
    run1 = f50.run_all_50(include_outputs=True)
    run2 = f50.run_all_50(include_outputs=True)

    assert run1["total_modules"] == 50
    assert run1["succeeded_count"] == 50
    assert run1["failed_count"] == 0
    assert run1["all_verified"] is True
    assert run1["inclusion_proofs_verified"] == 50
    assert len(run1["merkle_root"]) == 64

    # Byte-identical Merkle root and full canonical JSON manifest across runs
    assert run1["merkle_root"] == run2["merkle_root"]
    assert f50.canonical_json_bytes(run1) == f50.canonical_json_bytes(run2)


def test_run_all_50_merkle_root_matches_independent_f44_recomputation() -> None:
    manifest = f50.run_all_50(include_outputs=True)
    records = []
    for row in manifest["modules"]:
        raw = f50.canonical_json_bytes(row["output"])
        digest = f50.sha256_hex(raw)
        assert digest == row["output_sha256"]
        rec = f44.build_entry_record(row["canonical_path"], len(raw), digest)
        assert rec.leaf_hash == row["leaf_hash"]
        records.append(rec)

    tree = f44.MerkleTree.from_records(records)
    assert tree.root_hex == manifest["merkle_root"]

    # Tamper negative control: mutating 1 leaf breaks Merkle root and inclusion verification
    tampered = list(records)
    tampered[0] = f44.build_entry_record(
        records[0].path, records[0].size_bytes, "0" * 64
    )
    tampered_tree = f44.MerkleTree.from_records(tampered)
    assert tampered_tree.root_hex != manifest["merkle_root"]
    proof_0 = tree.inclusion_proof(0)
    assert not f44.verify_inclusion_proof(
        tampered[0].leaf_hash, 0, tree.size, proof_0, manifest["merkle_root"]
    )


def test_verify_all_passes_full_determinism_and_opsec_gate() -> None:
    report = f50.verify_all(check_determinism=True)
    assert report["verified"] is True
    assert report["total_modules"] == 50
    assert report["succeeded_count"] == 50
    assert report["inclusion_proofs_verified"] == 50
    assert report["determinism_verified"] is True
    assert report["opsec_outputs_clean"] is True
    assert report["opsec_output_findings"] == {}
    assert len(report["merkle_root"]) == 64


def test_resolve_target_supports_aliases_suites_and_all() -> None:
    assert [m.short_id for m in f50.resolve_target("f01")] == ["f01"]
    assert [m.short_id for m in f50.resolve_target("f01_arrowlake_topology")] == ["f01"]
    assert [m.short_id for m in f50.resolve_target("f50")] == ["f50"]
    assert [m.short_id for m in f50.resolve_target("f50_frontier_catalog")] == ["f50"]
    assert len(f50.resolve_target("suite_03_net_storage")) == 10
    assert len(f50.resolve_target("suite_05_bd_obs")) == 9
    assert len(f50.resolve_target("boylenet_frontier")) == 1
    assert len(f50.resolve_target("all")) == 50


@pytest.mark.parametrize("bad_target", ["", "   ", "f00", "f51", "f99_unknown", "suite_99_bogus"])
def test_resolve_target_fails_closed_on_unknown_id(bad_target: str) -> None:
    with pytest.raises(f50.UnknownTargetError):
        f50.resolve_target(bad_target)


# ---------------------------------------------------------------------------
# 2. CLI Subcommand Tests (list, run, verify-all, emit-ecosystem-manifest, render-explorer)
# ---------------------------------------------------------------------------


def test_cli_list_text_and_json(capsys: pytest.CaptureFixture[str]) -> None:
    rc_txt = cli.main(["list"])
    assert rc_txt == 0
    txt_out = capsys.readouterr().out
    assert "f01" in txt_out and "f50" in txt_out
    assert "OFFLINE_ANALYTICAL" in txt_out

    rc_json = cli.main(["list", "--json"])
    assert rc_json == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["total_modules"] == 50
    assert [m["short_id"] for m in parsed["modules"]] == [f"f{i:02d}" for i in range(1, 51)]


def test_cli_list_suite_filter_and_unknown_suite_exit_2(
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc_ok = cli.main(["list", "--suite", "suite_05_bd_obs", "--json"])
    assert rc_ok == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["total_modules"] == 9

    rc_bad = cli.main(["list", "--suite", "suite_99_nonexistent"])
    assert rc_bad == 2
    assert "error:" in capsys.readouterr().err


def test_cli_run_single_suite_and_all(capsys: pytest.CaptureFixture[str]) -> None:
    for target, expected_count in (
        ("f01", 1),
        ("f50", 1),
        ("suite_01_silicon", 10),
        ("all", 50),
    ):
        rc = cli.main(["run", target, "--json"])
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["succeeded_count"] == expected_count
        assert len(payload["modules"]) == expected_count
        assert len(payload["merkle_root"]) == 64


def test_cli_run_unknown_id_fails_closed_exit_2_inproc_and_subprocess(
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc = cli.main(["run", "f99_unknown_module"])
    assert rc == 2
    assert "error:" in capsys.readouterr().err

    proc = subprocess.run(
        [sys.executable, "-m", "boylenet_frontier", "run", "f99_unknown_module"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2
    assert "error:" in proc.stderr


def test_cli_verify_all_json_exits_0(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli.main(["verify-all", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["verified"] is True
    assert payload["total_modules"] == 50
    assert payload["determinism_verified"] is True


def test_cli_emit_ecosystem_manifest_modes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc_bundle = cli.main(["emit-ecosystem-manifest"])
    assert rc_bundle == 0
    bundle = json.loads(capsys.readouterr().out)
    assert bundle["capability"]["schema_version"] == CAPABILITY_SCHEMA_VERSION
    assert bundle["receipt"]["schema_version"] == RECEIPT_SCHEMA_VERSION

    rc_cap = cli.main(["emit-ecosystem-manifest", "--capability-only"])
    assert rc_cap == 0
    cap = json.loads(capsys.readouterr().out)
    assert cap["schema_version"] == CAPABILITY_SCHEMA_VERSION

    out_file = tmp_path / "receipt.json"
    rc_rec = cli.main(["emit-ecosystem-manifest", "--receipt-only", "-o", str(out_file)])
    assert rc_rec == 0
    rec = json.loads(out_file.read_text(encoding="utf-8"))
    assert rec["schema_version"] == RECEIPT_SCHEMA_VERSION


def test_cli_render_explorer_writes_verified_html(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_html = tmp_path / "explorer.html"
    rc = cli.main(["render-explorer", "-o", str(out_html), "--json"])
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)
    assert out_html.is_file()
    assert summary["total_modules"] == 50
    assert summary["verification"]["valid"] is True


# ---------------------------------------------------------------------------
# 3. Optional Ecosystem Bridge & sys.meta_path Isolation Tests
# ---------------------------------------------------------------------------


def test_ecosystem_bridge_capability_and_receipt_contracts() -> None:
    cap = ecosystem_bridge.get_capability_manifest()
    assert cap["schema_version"] == CAPABILITY_SCHEMA_VERSION
    assert cap["project_id"] == "boylenet-frontier"
    assert cap["execution_mode"] == "simulation_only"
    assert cap["side_effects"] == {
        "network_egress": False,
        "live_hardware_mutation": False,
        "subprocess_execution": False,
    }

    receipt = ecosystem_bridge.build_ecosystem_receipt()
    assert receipt["schema_version"] == RECEIPT_SCHEMA_VERSION
    assert receipt["producer"] == "boylenet-frontier"
    assert receipt["execution_mode"] == "simulation_only"
    assert receipt["synthetic"] is True
    assert receipt["status"] == "simulated"
    assert receipt["metrics"]["total_modules"] == 50
    assert receipt["metrics"]["suite_count"] == 6
    assert receipt["metrics"]["selection_scope"] == "all_50"
    assert receipt["workload_id"] == "frontier:all-50:offline-catalog"
    body_without_digest = {k: v for k, v in receipt.items() if k != "payload_sha256"}
    assert receipt["payload_sha256"] == ecosystem_bridge.canonical_ecosystem_sha256(
        body_without_digest
    )


def test_ecosystem_bridge_subset_receipt_reports_exact_selected_modules() -> None:
    single_manifest = f50.run_selected("f50", include_outputs=False)
    single_receipt = ecosystem_bridge.build_ecosystem_receipt(single_manifest)
    assert "all-50" not in single_receipt["workload_id"]
    assert "all 50" not in single_receipt["notes"]
    assert "f50" in single_receipt["workload_id"]
    assert single_receipt["metrics"]["total_modules"] == 1
    assert single_receipt["metrics"]["executed_module_count"] == 1
    assert single_receipt["metrics"]["executed_modules"] == "f50"
    assert single_receipt["metrics"]["suite_count"] == 1
    assert single_receipt["metrics"]["selection_scope"] == "subset"
    single_body = {k: v for k, v in single_receipt.items() if k != "payload_sha256"}
    assert single_receipt["payload_sha256"] == ecosystem_bridge.canonical_ecosystem_sha256(
        single_body
    )

    suite_manifest = f50.run_selected("suite_01_silicon", include_outputs=False)
    suite_receipt = ecosystem_bridge.build_ecosystem_receipt(suite_manifest)
    assert "all-50" not in suite_receipt["workload_id"]
    assert "all 50" not in suite_receipt["notes"]
    assert suite_receipt["metrics"]["total_modules"] == 10
    assert suite_receipt["metrics"]["executed_module_count"] == 10
    assert suite_receipt["metrics"]["executed_modules"] == (
        "f01,f02,f03,f04,f05,f06,f07,f08,f09,f10"
    )
    assert suite_receipt["metrics"]["suite_count"] == 1
    assert suite_receipt["metrics"]["selection_scope"] == "subset"


def test_ecosystem_bridge_works_with_boylenet_ecosystem_blocked_via_sys_meta_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Snapshot baseline capability & receipt before blocking
    baseline_cap = ecosystem_bridge.get_capability_manifest()
    baseline_receipt = ecosystem_bridge.build_ecosystem_receipt()

    # Remove any cached boylenet_ecosystem modules and block via sys.meta_path
    for mod_name in list(sys.modules):
        if mod_name == "boylenet_ecosystem" or mod_name.startswith("boylenet_ecosystem."):
            monkeypatch.delitem(sys.modules, mod_name, raising=False)
    monkeypatch.setattr(sys, "meta_path", [_BlockEcosystemFinder(), *sys.meta_path])

    runtime = ecosystem_bridge.probe_ecosystem_runtime()
    assert runtime["installed"] is False
    assert runtime["status"] == PEER_STATUS_COULD_NOT_LOOK

    bundle = ecosystem_bridge.emit_ecosystem_bundle()
    assert bundle["capability"] == baseline_cap
    assert bundle["receipt"] == baseline_receipt
    assert bundle["ecosystem_runtime"]["status"] == PEER_STATUS_COULD_NOT_LOOK

    peers = bundle["peer_discovery"]
    assert len(peers) >= len(ecosystem_bridge.DEFAULT_ECOSYSTEM_PEERS)
    for peer in peers:
        assert peer["status"] == PEER_STATUS_COULD_NOT_LOOK
        assert peer["capability"] is None


def test_ecosystem_bridge_manifest_dir_discovers_clean_and_rejects_opsec_peer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "meta_path", [_BlockEcosystemFinder(), *sys.meta_path])

    good_peer = {
        "schema_version": CAPABILITY_SCHEMA_VERSION,
        "project_id": "boylenet-atlas",
        "version": "1.0.0",
        "role": "topology",
        "execution_mode": "offline_analysis",
        "side_effects": {
            "network_egress": False,
            "live_hardware_mutation": False,
            "subprocess_execution": False,
        },
        "consumes_schemas": [],
        "produces_schemas": ["atlas.v1"],
        "power_meter_sources": [],
        "legacy_adapted": False,
        "source_schema": "atlas.v1",
        "notes": "Clean test peer",
    }
    bad_peer = {
        **good_peer,
        "project_id": "boylenet-grid",
        "notes": "leaked=" + ".".join(["192", "168", "10", "5"]),
    }
    (tmp_path / "boylenet-atlas.json").write_text(json.dumps(good_peer), encoding="utf-8")
    (tmp_path / "boylenet-grid.json").write_text(json.dumps(bad_peer), encoding="utf-8")

    records = {
        rec["project_id"]: rec
        for rec in ecosystem_bridge.discover_optional_peers(manifest_dir=tmp_path)
    }
    assert records["boylenet-atlas"]["status"] == "DISCOVERED"
    assert records["boylenet-grid"]["status"] == "REJECTED"
    assert records["boylenet-bench"]["status"] == PEER_STATUS_COULD_NOT_LOOK


# ---------------------------------------------------------------------------
# 4. HTML Explorer, CSP, Zero-URL, XSS & OPSEC Hygiene Tests
# ---------------------------------------------------------------------------


def test_html_explorer_wellformed_csp_zero_urls_svgs_and_all_50_modules() -> None:
    manifest = f50.run_all_50(include_outputs=True)
    html_text = html_explorer.render_explorer_html(manifest)
    check = html_explorer.verify_html_document(html_text)

    assert check["valid"] is True, f"HTML verification failed: {check}"
    assert check["well_formed"] is True
    assert check["has_csp_default_none"] is True
    assert check["has_csp_base_none"] is True
    assert check["has_csp_form_none"] is True
    assert check["zero_external_urls"] is True
    assert check["zero_network_js"] is True
    assert check["zero_unsafe_dom_sinks"] is True
    assert check["opsec_clean"] is True
    assert check["missing_module_cards"] == []
    # 2 dual-theme hero charts (4 SVGs) + 6 per-suite sparklines = 10 SVGs
    assert check["embedded_svg_count"] >= 10

    assert "ht" + "tp://" not in html_text.lower()
    assert "ht" + "tps://" not in html_text.lower()
    assert "default-src 'none'" in html_text
    assert "base-uri 'none'" in html_text
    assert "form-action 'none'" in html_text
    assert "script-src 'sha256-" in html_text
    assert 'id="theme-toggle"' in html_text
    assert 'id="merkle-root-badge"' in html_text
    assert manifest["merkle_root"] in html_text
    assert "OFFLINE_ANALYTICAL / SIMULATION_ONLY" in html_text
    assert "Deterministic Offline Analytical/Simulated Output &amp; Merkle Leaf" in html_text
    assert "Inspect Measured Offline Output" not in html_text

    # Verify committed christmas_frontier_explorer.html matches fresh render byte-for-byte
    # and its CSP script-src sha256 matches the actual <script> body.
    committed_html = (REPO_ROOT / "christmas_frontier_explorer.html").read_text(encoding="utf-8")
    assert committed_html == html_text
    csp_match = re.search(r"script-src 'sha256-([^']+)'", committed_html)
    script_match = re.search(r"<script>(.*?)</script>", committed_html, re.DOTALL)
    assert csp_match is not None and script_match is not None
    expected_script_b64 = base64.b64encode(
        hashlib.sha256(script_match.group(1).encode("utf-8")).digest()
    ).decode("ascii")
    assert csp_match.group(1) == expected_script_b64

    light_html = html_explorer.render_explorer_html(manifest, default_theme="light")
    assert 'aria-pressed="true">Switch to Dark Mode</button>' in light_html


def test_html_explorer_xss_escaping_neutralizes_hostile_payloads() -> None:
    manifest = copy.deepcopy(f50.run_all_50(include_outputs=True))
    hostile = '<script>alert("xss")</script><img src=x onerror=alert(1)>'
    manifest["modules"][0]["name"] = f"Topology {hostile}"
    manifest["modules"][0]["summary"] = f"Summary {hostile}"
    manifest["modules"][0]["output"]["hostile_field"] = hostile

    html_text = html_explorer.render_explorer_html(manifest)
    check = html_explorer.verify_html_document(html_text)
    assert check["valid"] is True
    assert '<script>alert("xss")</script>' not in html_text
    assert "&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;" in html_text


def test_html_explorer_verifier_rejects_unsafe_html_controls() -> None:
    base = html_explorer.render_explorer_html()

    bad_url = base.replace("</footer>", " " + "ht" + "tps://cdn.invalid/x.js</footer>")
    assert html_explorer.verify_html_document(bad_url)["zero_external_urls"] is False

    bad_csp = base.replace("default-src 'none'", "default-src *")
    assert html_explorer.verify_html_document(bad_csp)["has_csp_default_none"] is False

    bad_ip = base.replace("</footer>", " " + ".".join(["10", "0", "0", "9"]) + "</footer>")
    assert html_explorer.verify_html_document(bad_ip)["opsec_clean"] is False

    bad_tag = base.replace("</html>", "<div>unclosed</html>")
    assert html_explorer.verify_html_document(bad_tag)["well_formed"] is False

    # Security-gate bypass controls: duplicate attr, self-closing forbidden tag, protocol-relative URL, meta refresh, missing base-uri
    dup_attr = base.replace("</footer>", '<a href="javascript:alert(1)" href="safe">x</a></footer>')
    assert html_explorer.verify_html_document(dup_attr)["valid"] is False

    self_embed = base.replace("</footer>", '<embed src="data:text/html,hi" /></footer>')
    assert html_explorer.verify_html_document(self_embed)["valid"] is False

    proto_rel = base.replace("</footer>", '<img src="//cdn.invalid/x.png"></footer>')
    assert html_explorer.verify_html_document(proto_rel)["valid"] is False

    meta_refresh = base.replace("</head>", '<meta http-equiv="refresh" content="0;url=/x"></head>')
    assert html_explorer.verify_html_document(meta_refresh)["valid"] is False

    no_base_uri = base.replace("base-uri 'none'; ", "")
    assert html_explorer.verify_html_document(no_base_uri)["valid"] is False


def test_cli_run_and_verify_all_fail_closed(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    # 1. Forced inclusion proof failure -> run exits 2
    monkeypatch.setattr(f44, "verify_inclusion_proof", lambda *a, **kw: False)
    rc_proof = cli.main(["run", "f01", "--json"])
    assert rc_proof == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["all_verified"] is False
    monkeypatch.undo()

    # 2. Forced catalog_valid=False on f50 -> run f50 exits 2
    orig_demo = f50.run_demo
    monkeypatch.setattr(f50, "run_demo", lambda: {**orig_demo(), "catalog_valid": False})
    rc_f50 = cli.main(["run", "f50", "--json"])
    assert rc_f50 == 2
    assert json.loads(capsys.readouterr().out)["all_verified"] is False
    monkeypatch.undo()

    # 3. Runtime FrontierCatalogError inside verify_all -> structured JSON + exit 2 (no traceback)
    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise f50.FrontierCatalogError("synthetic determinism failure")

    monkeypatch.setattr(f50, "run_all_50", _boom)
    rc_ver = cli.main(["verify-all", "--json"])
    assert rc_ver == 2
    v_payload = json.loads(capsys.readouterr().out)
    assert v_payload["verified"] is False
    assert "synthetic determinism failure" in v_payload["error"]


def test_license_is_verbatim_apache_2_0_and_notice_present() -> None:
    license_bytes = (REPO_ROOT / "LICENSE").read_bytes()
    assert len(license_bytes) == 11358
    assert license_bytes.count(b"\n") == 202
    assert (
        hashlib.sha256(license_bytes).hexdigest()
        == "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"
    )
    notice_text = (REPO_ROOT / "NOTICE").read_text(encoding="utf-8")
    assert "Boylenet Labs" in notice_text
    assert "Copyright 2026 Boylenet Labs" in notice_text


def test_opsec_clean_across_entire_repository_and_rendered_html() -> None:
    files_to_scan = [
        REPO_ROOT / "pyproject.toml",
        REPO_ROOT / "README.md",
        REPO_ROOT / "LICENSE",
        REPO_ROOT / "NOTICE",
        REPO_ROOT / ".gitignore",
        REPO_ROOT / "conftest.py",
        REPO_ROOT / "christmas_frontier_explorer.html",
        *sorted(PKG_DIR.glob("*.py")),
        *sorted((REPO_ROOT / "tests").glob("*.py")),
    ]
    for suite_spec in f50.SUITE_SPECS:
        if suite_spec.suite_id != "boylenet_frontier":
            suite_dir = REPO_ROOT / suite_spec.suite_id
            files_to_scan.extend(sorted(suite_dir.rglob("*.py")))

    for path in files_to_scan:
        text = path.read_text(encoding="utf-8")
        hits = f50.scan_opsec_text(text)
        assert hits == [], f"OPSEC findings in {path.relative_to(REPO_ROOT)}: {hits}"

    rendered = html_explorer.render_explorer_html()
    assert f50.scan_opsec_text(rendered) == []


@pytest.mark.parametrize(
    ("sample", "expected_code"),
    [
        ("addr=" + ".".join(["10", "20", "30", "40"]), "private_ipv4"),
        ("addr=" + ".".join(["172", "16", "1", "2"]), "private_ipv4"),
        ("addr=" + ".".join(["192", "168", "1", "5"]), "private_ipv4"),
        ("mail=" + "ops" + "@" + "example" + ".org", "email_address"),
        ("mail=" + "ops" + "@" + "mail.service.example" + ".org", "email_address"),
        ("dir=/" + "home" + "/alice/work", "user_home_path"),
        ("dir=/" + "Users" + "/alice/work", "user_home_path"),
        ("mac=" + ":".join(["aa", "bb", "cc", "dd", "ee", "ff"]), "mac_address"),
        ("key=-----BEGIN " + "PRIVATE KEY-----", "private_key_header"),
        ("tok=" + "gh" + "p_" + "Z" * 24, "token_github"),
        ("tok=" + "AK" + "IA" + "0" * 16, "token_aws"),
        ("service_tag=" + "7X" + "4M" + "9B" + "2", "labeled_serial"),
    ],
)
def test_opsec_scanner_detects_synthetic_leaks(sample: str, expected_code: str) -> None:
    findings = f50.scan_opsec_text(sample)
    assert expected_code in findings
