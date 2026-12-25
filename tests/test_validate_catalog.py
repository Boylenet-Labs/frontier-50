"""Pytest suite for validate_catalog.py and Frontier #51-#58 extension schema."""

from __future__ import annotations

import copy
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import validate_catalog as vc
from boylenet_frontier import f50_frontier_catalog as f50

REPO_ROOT = Path(__file__).resolve().parent.parent


def _digest(label: str) -> str:
    return hashlib.sha256(f"frontier-synthetic:{label}".encode("utf-8")).hexdigest()


def _make_measured_entry(idea_num: int = 51, slug: str = "kernel_latency_bench") -> dict[str, Any]:
    short_id = f"f{idea_num:02d}"
    entry: dict[str, Any] = {
        "short_id": short_id,
        "module_id": f"{short_id}_{slug}",
        "idea_number": idea_num,
        "name": f"Synthetic Measured Benchmark {idea_num}",
        "category": "benchmark_verification",
        "summary": "Reproducible offline benchmark fixture with pinned artifact digest.",
        "evidence_status": "MEASURED",
        "execution_mode": "OFFLINE_BENCHMARK",
        "offline": True,
        "synthetic": False,
        "reproducibility": {
            "method": "pinned_harness_replay",
            "command": "python3 validate_catalog.py --run-demos",
            "seed": 42,
            "python_version": "3.14",
        },
        "evidence": {
            "artifact_sha256": _digest(f"artifact-{idea_num}"),
            "sample_count": 30,
            "environment_class": "linux-x86_64-isolated-runner",
            "measured_at": "2026-12-25T12:00:00Z",
            "metrics": {
                "p50_ms": 1.25,
                "p99_ms": 2.40,
                "passed": True,
            },
            "claim_verified": True,
        },
        "claims": [
            {
                "statement": "Artifact replay produced stable median timing across 30 runs.",
                "status": "MEASURED",
                "evidence_ref": "evidence.metrics.p50_ms",
            }
        ],
        "depends_on": ["f44", "f50"],
        "tags": ["benchmark", "reproducibility"],
    }
    entry["entry_sha256"] = vc.compute_entry_sha256(entry)
    return entry


def _make_prototype_entry(idea_num: int = 52, slug: str = "ring_fault_model") -> dict[str, Any]:
    short_id = f"f{idea_num:02d}"
    entry: dict[str, Any] = {
        "short_id": short_id,
        "module_id": f"{short_id}_{slug}",
        "idea_number": idea_num,
        "name": f"Prototype Analytical Model {idea_num}",
        "category": "network_modeling",
        "summary": "Offline simulation prototype with synthetic inputs; unmeasured on hardware.",
        "evidence_status": "PROTOTYPE",
        "execution_mode": "SIMULATION_ONLY",
        "offline": True,
        "synthetic": True,
        "reproducibility": {
            "method": "deterministic_simulation",
            "command": "python3 -m pytest -q",
        },
        "evidence": {
            "module_path": "suite_03_net_storage/f21_usbc_ring_resilience.py",
            "artifact_sha256": _digest(f"proto-{idea_num}"),
            "simulated_metrics": {
                "recovery_steps": 3,
            },
        },
        "claims": [
            {
                "statement": "Simulation converges in 3 steps under synthetic link drop.",
                "status": "PROTOTYPE",
            }
        ],
        "depends_on": ["f21"],
    }
    entry["entry_sha256"] = vc.compute_entry_sha256(entry)
    return entry


def _make_theoretical_entry(
    idea_num: int = 53, slug: str = "optical_mesh_design"
) -> dict[str, Any]:
    short_id = f"f{idea_num:02d}"
    entry: dict[str, Any] = {
        "short_id": short_id,
        "module_id": f"{short_id}_{slug}",
        "idea_number": idea_num,
        "name": f"Theoretical Design {idea_num}",
        "category": "architecture_design",
        "summary": "Design-only architecture proposal; not yet measured on live systems.",
        "evidence_status": "THEORETICAL",
        "execution_mode": "DESIGN_ONLY",
        "offline": True,
        "synthetic": True,
        "design_assumptions": [
            "Symmetric bidirectional link latency under nominal load.",
            "Bounded clock skew across participating nodes.",
        ],
        "validation_plan": "Build isolated simulation prototype before collecting any measurements.",
        "evidence": {
            "spec_sha256": _digest(f"spec-{idea_num}"),
            "references": ["RFC 6962"],
        },
        "claims": [
            {
                "statement": "Design targets bounded recovery; pending measurement and prototype.",
                "status": "THEORETICAL",
            }
        ],
        "depends_on": ["f52"],
    }
    entry["entry_sha256"] = vc.compute_entry_sha256(entry)
    return entry


def _make_full_51_to_58_manifest() -> dict[str, Any]:
    entries = [
        _make_measured_entry(51, "replay_harness_bench"),
        _make_prototype_entry(52, "ring_fault_model"),
        _make_theoretical_entry(53, "optical_mesh_design"),
        _make_theoretical_entry(54, "thermal_horizon_model"),
        _make_prototype_entry(55, "cache_coherence_sim"),
        _make_theoretical_entry(56, "quorum_epoch_proof"),
        _make_prototype_entry(57, "ledger_diff_verifier"),
        _make_theoretical_entry(58, "frontier_scheduler_spec"),
    ]
    manifest: dict[str, Any] = {
        "schema_version": vc.EXTENSION_SCHEMA_VERSION,
        "catalog_name": "boylenet-frontier-extensions",
        "extension_range": [51, 58],
        "merkle_engine": vc.MERKLE_ENGINE_RFC6962,
        "entries": entries,
        "merkle_root": vc.compute_extension_merkle_root(entries),
        "notes": "Synthetic test manifest strictly separating MEASURED, PROTOTYPE, and THEORETICAL.",
    }
    manifest["manifest_sha256"] = f50.sha256_hex(f50.canonical_json_bytes(manifest))
    return manifest


def _error_codes(report: vc.CatalogIntegrityReport) -> set[str]:
    return {f.code for f in report.errors}


@pytest.fixture(scope="module")
def core_repro_report() -> vc.CatalogIntegrityReport:
    return vc.verify_catalog(check_reproducibility=True, scan_repo=True)


# ---------------------------------------------------------------------------
# 1. Verifier Self-Compliance & Core Catalog Integrity
# ---------------------------------------------------------------------------


def test_verifier_is_pure_stdlib_and_assert_free_for_python_dash_o() -> None:
    assert vc.check_verifier_is_pure_stdlib() is True
    src = (REPO_ROOT / "validate_catalog.py").read_text(encoding="utf-8")
    assert vc.has_assert_statements(src) is False
    assert f50.scan_opsec_text(src) == []
    assert vc.scan_opsec_deep(src) == []
    assert re.search(r"\bRule\s+\d+\b", src) is None


def test_extension_json_schema_file_matches_verifier_constants() -> None:
    schema_path = REPO_ROOT / "schemas" / "frontier_extension.v1.json"
    schema = vc.parse_strict_json(schema_path.read_text(encoding="utf-8"), source=schema_path.name)
    assert schema["properties"]["schema_version"]["const"] == vc.EXTENSION_SCHEMA_VERSION
    assert schema["$defs"]["claimItem"]["properties"]["status"]["enum"] == list(
        vc.ALLOWED_EVIDENCE_STATUSES
    )
    assert schema["$defs"]["extensionEntry"]["properties"]["idea_number"]["minimum"] == (
        vc.EXTENSION_IDEA_MIN
    )
    assert schema["$defs"]["extensionEntry"]["properties"]["idea_number"]["maximum"] == (
        vc.EXTENSION_IDEA_MAX
    )
    assert vc.scan_opsec_object(schema) == []


def test_core_catalog_passes_integrity_without_false_measured_inflation() -> None:
    report = vc.verify_catalog()
    assert report.valid is True
    assert report.core_count == 50
    assert report.extension_count == 0
    assert report.total_count == 50
    assert report.core_contiguous_1_to_50 is True
    assert report.deterministic_ids_ok is True
    assert report.status_discipline_ok is True
    assert report.opsec_clean is True
    assert report.status_counts == {"THEORETICAL": 0, "PROTOTYPE": 50, "MEASURED": 0}
    assert all(e.evidence_tier == vc.CORE_EVIDENCE_TIER for e in report.entries)
    assert len(report.merkle_root) == 64


def test_core_catalog_reproducibility_and_repo_opsec_pass(
    core_repro_report: vc.CatalogIntegrityReport,
) -> None:
    assert core_repro_report.valid is True
    assert core_repro_report.reproducibility_verified is True
    assert core_repro_report.opsec_clean is True
    assert core_repro_report.merkle_basis == "demo_outputs"
    assert core_repro_report.merkle_root == core_repro_report.core_merkle_root
    assert core_repro_report.merkle_root == f50.verify_all(check_determinism=False)["merkle_root"]


def test_core_catalog_fails_closed_if_module_claims_measured_or_leaks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mods = f50.discover_modules()
    target_mod = mods[0].module
    bad_meta = {**target_mod.MODULE_META, "status": "MEASURED", "offline": False}
    monkeypatch.setattr(target_mod, "MODULE_META", bad_meta)
    report = vc.verify_catalog()
    assert report.valid is False
    codes = _error_codes(report)
    assert "CORE_STATUS_DISCIPLINE" in codes
    assert "CORE_OFFLINE_FLAG" in codes


# ---------------------------------------------------------------------------
# 2. Extension Schema (#51-#58): Positive Control & Negative Controls
# ---------------------------------------------------------------------------


def test_full_51_to_58_extension_manifest_passes_strict_mode() -> None:
    manifest = _make_full_51_to_58_manifest()
    report = vc.verify_catalog(
        extensions_manifest=manifest,
        require_complete_extensions=True,
    )
    assert report.valid is True, f"unexpected findings: {report.findings}"
    assert report.core_count == 50
    assert report.extension_count == 8
    assert report.total_count == 58
    assert report.extension_contiguous_51_to_58 is True
    assert report.extension_schema_version == vc.EXTENSION_SCHEMA_VERSION
    assert report.deterministic_ids_ok is True
    assert report.status_discipline_ok is True
    assert report.opsec_clean is True
    assert report.status_counts == {"THEORETICAL": 4, "PROTOTYPE": 53, "MEASURED": 1}
    assert report.extension_merkle_root == manifest["merkle_root"]
    assert report.merkle_root != report.core_merkle_root


@pytest.mark.parametrize(
    ("bad_json", "expected_substr"),
    [
        ('{"a": 1, "a": 2}', "Duplicate JSON key"),
        ('{"x": NaN}', "Non-finite JSON"),
        ('{"x": Infinity}', "Non-finite JSON"),
        ("[1, 2, 3]", "Expected JSON object root"),
        ("{bad json", "Malformed JSON"),
    ],
)
def test_parse_strict_json_rejects_smuggling(bad_json: str, expected_substr: str) -> None:
    with pytest.raises(vc.CatalogIntegrityError, match=expected_substr):
        vc.parse_strict_json(bad_json)


def test_extension_rejects_bad_schema_unknown_keys_and_order() -> None:
    bad_schema = _make_full_51_to_58_manifest()
    bad_schema["schema_version"] = "boylenet.frontier.extension.v99"
    bad_schema["unexpected_top_key"] = True
    r1 = vc.verify_catalog(extensions_manifest=bad_schema)
    assert r1.valid is False
    assert "UNSUPPORTED_EXTENSION_SCHEMA" in _error_codes(r1)
    assert "UNKNOWN_MANIFEST_KEYS" in _error_codes(r1)

    unsorted = {
        "schema_version": vc.EXTENSION_SCHEMA_VERSION,
        "entries": [_make_theoretical_entry(53), _make_prototype_entry(52)],
    }
    r2 = vc.verify_catalog(extensions_manifest=unsorted, require_complete_extensions=True)
    assert r2.valid is False
    assert "NON_CANONICAL_ORDER" in _error_codes(r2)
    assert "INCOMPLETE_EXTENSION_RANGE" in _error_codes(r2)


def test_extension_deterministic_id_and_digest_tamper_controls() -> None:
    tampered = _make_full_51_to_58_manifest()
    tampered["entries"][0]["summary"] = "Altered summary after hashing."
    r_hash = vc.verify_catalog(extensions_manifest=tampered)
    assert r_hash.valid is False
    assert "ENTRY_SHA256_MISMATCH" in _error_codes(r_hash)
    assert "EXTENSION_MERKLE_MISMATCH" in _error_codes(r_hash)
    assert "MANIFEST_SHA256_MISMATCH" in _error_codes(r_hash)

    bad_ids = _make_prototype_entry(52, "bad-slug")
    bad_ids.pop("entry_sha256")
    bad_ids["short_id"] = "f51"
    bad_ids["module_id"] = "f51_wrong_prefix"
    dup = _make_prototype_entry(52, "dup_one")
    dup2 = _make_prototype_entry(52, "dup_two")
    out_of_range = _make_theoretical_entry(53)
    out_of_range.pop("entry_sha256")
    out_of_range["idea_number"] = 59
    bool_num = _make_theoretical_entry(54)
    bool_num.pop("entry_sha256")
    bool_num["idea_number"] = True
    manifest = {
        "schema_version": vc.EXTENSION_SCHEMA_VERSION,
        "entries": [bad_ids, dup, dup2, out_of_range, bool_num],
    }
    report = vc.verify_catalog(extensions_manifest=manifest)
    codes = _error_codes(report)
    assert "INVALID_SHORT_ID" in codes
    assert "INVALID_MODULE_ID" in codes
    assert "DUPLICATE_IDEA_NUMBER" in codes
    assert "INVALID_IDEA_NUMBER" in codes


def test_measured_entry_negative_controls() -> None:
    bad = copy.deepcopy(_make_measured_entry(51))
    bad.pop("entry_sha256")
    bad["execution_mode"] = "SIMULATION_ONLY"
    bad["synthetic"] = True
    bad["evidence"]["artifact_sha256"] = "0" * 64
    bad["evidence"]["sample_count"] = True
    bad["evidence"]["measured_at"] = "2026-02-30T00:00:00Z"
    bad["evidence"]["metrics"] = {"bad": float("nan")}
    report = vc.verify_catalog(
        extensions_manifest={"schema_version": vc.EXTENSION_SCHEMA_VERSION, "entries": [bad]}
    )
    codes = _error_codes(report)
    assert "STATUS_EXEC_MODE_MISMATCH" in codes
    assert "MEASURED_CANNOT_BE_SYNTHETIC" in codes
    assert "INVALID_ARTIFACT_SHA256" in codes
    assert "INVALID_SAMPLE_COUNT" in codes
    assert "INVALID_MEASURED_AT" in codes
    assert "INVALID_METRIC_VALUE" in codes


def test_prototype_entry_negative_controls() -> None:
    bad = copy.deepcopy(_make_prototype_entry(52))
    bad.pop("entry_sha256")
    bad["offline"] = False
    bad["synthetic"] = False
    bad["summary"] = "Production-measured speedup achieved on live hardware."
    bad["evidence"] = {
        "module_path": "../escape.py",
        "measured_at": "2026-12-25T00:00:00Z",
    }
    report = vc.verify_catalog(
        extensions_manifest={"schema_version": vc.EXTENSION_SCHEMA_VERSION, "entries": [bad]}
    )
    codes = _error_codes(report)
    assert "STATUS_OFFLINE_MISMATCH" in codes
    assert "SIMULATION_MUST_BE_SYNTHETIC" in codes
    assert "INVALID_MODULE_PATH" in codes
    assert "FORBIDDEN_PROTOTYPE_EVIDENCE_KEYS" in codes
    assert "CLAIM_TEXT_OVERCLAIM" in codes


def test_theoretical_entry_negative_and_negation_positive_controls() -> None:
    bad = copy.deepcopy(_make_theoretical_entry(53))
    bad.pop("entry_sha256")
    bad["execution_mode"] = "OFFLINE_ANALYTICAL"
    bad["offline"] = False
    bad["synthetic"] = False
    bad["design_assumptions"] = []
    bad["validation_plan"] = ""
    bad["summary"] = "Achieved 42% speedup and measured 12 ms latency on real hardware."
    bad["evidence"]["artifact_sha256"] = _digest("forbidden")
    bad["evidence"]["measured_at"] = "2026-12-25T00:00:00Z"
    report = vc.verify_catalog(
        extensions_manifest={"schema_version": vc.EXTENSION_SCHEMA_VERSION, "entries": [bad]}
    )
    codes = _error_codes(report)
    assert "STATUS_EXEC_MODE_MISMATCH" in codes
    assert "STATUS_OFFLINE_MISMATCH" in codes
    assert "THEORETICAL_MUST_BE_SYNTHETIC" in codes
    assert "MISSING_DESIGN_ASSUMPTIONS" in codes
    assert "MISSING_VALIDATION_PLAN" in codes
    assert "THEORETICAL_FORBIDS_MEASUREMENT_EVIDENCE" in codes
    assert "CLAIM_TEXT_OVERCLAIM" in codes

    # Positive control: honest negated phrasing stays allowed
    honest = (
        "Not yet measured on live hardware; zero live hardware measurements; "
        "pending measurement after prototype."
    )
    assert vc.check_claim_status_discipline(honest, "THEORETICAL") == []


def test_claims_escalation_and_depends_on_validation() -> None:
    entry = copy.deepcopy(_make_theoretical_entry(53))
    entry.pop("entry_sha256")
    entry["claims"] = [
        {"statement": "Already proven faster.", "status": "MEASURED"},
        {"statement": "Prototype complete.", "status": "PROTOTYPE"},
    ]
    entry["depends_on"] = ["f53", "f58"]
    report = vc.verify_catalog(
        extensions_manifest={"schema_version": vc.EXTENSION_SCHEMA_VERSION, "entries": [entry]}
    )
    codes = _error_codes(report)
    assert "CLAIM_STATUS_ESCALATION" in codes
    assert "UNRESOLVED_CLAIM_EVIDENCE_REF" in codes
    assert "SELF_DEPENDENCY" in codes
    assert "DANGLING_DEPENDENCY" in codes

    measured_bad = copy.deepcopy(_make_measured_entry(51))
    measured_bad.pop("entry_sha256")
    measured_bad["claims"][0]["evidence_ref"] = "evidence.metrics.nonexistent"
    r2 = vc.verify_catalog(
        extensions_manifest={
            "schema_version": vc.EXTENSION_SCHEMA_VERSION,
            "entries": [measured_bad],
        }
    )
    assert "UNRESOLVED_CLAIM_EVIDENCE_REF" in _error_codes(r2)


# ---------------------------------------------------------------------------
# 3. OPSEC Deep Scanner Tests (Dynamic Synthetic Fixtures, Zero Literal Leaks)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("sample", "expected_code"),
    [
        ("ip=" + ".".join(["10", "1", "2", "3"]), "private_ipv4"),
        ("ip=" + ".".join(["192", "168", "4", "5"]), "private_ipv4"),
        ("ip6=" + ":".join(["fd12", "3456", "", "1"]), "private_ipv6"),
        ("ip6=" + ":".join(["fe80", "", "1"]) + "%eth0", "private_ipv6"),
        ("ip6=" + ":" + ":1", "private_ipv6"),
        ("dir=/" + "home" + "/exampleuser/repo", "user_home_path"),
        ("dir=/" + "Users" + "/exampleuser/repo", "user_home_path"),
        ("unc=" + r"\\" + "filesrv" + "\\" + "share", "windows_unc_path"),
        ("uri=" + "ssh" + "://" + "alice" + "@" + "host.invalid", "ssh_uri"),
        ("mail=" + "alice" + "@" + "example" + ".org", "email_address"),
        ("mac=" + ":".join(["02", "11", "22", "33", "44", "55"]), "mac_address"),
        ("tok=" + "git" + "hub_pat_" + "A" * 24, "token_github_pat"),
        ("tok=" + "sk-" + "ant-" + "B" * 24, "token_anthropic"),
        ("tok=" + "xo" + "xb-" + "1234567890-abcdef", "token_slack"),
        (
            "Authorization: " + "Bea" + "rer " + "a" * 12 + "." + "b" * 12 + "." + "c" * 12,
            "token_bearer_jwt",
        ),
        ("asset_tag=" + "AB" + "CD" + "1234", "labeled_hardware_id"),
    ],
)
def test_opsec_deep_scanner_catches_synthetic_leaks(sample: str, expected_code: str) -> None:
    assert expected_code in vc.scan_opsec_deep(sample)


def test_opsec_deep_scanner_allows_public_safe_tokens() -> None:
    safe_samples = [
        "RFC 3849 doc address " + "2001:db8::1",
        "timestamp 12:34:56 UTC",
        "unit foo@bar.service",
        f"sha256={_digest('public-safe')}",
    ]
    for sample in safe_samples:
        assert vc.scan_opsec_deep(sample) == [], f"false positive on {sample!r}"


def test_opsec_finding_does_not_echo_secret_value() -> None:
    secret_value = "git" + "hub_pat_" + "SECRETVALUETEST99999999"
    entry = copy.deepcopy(_make_prototype_entry(52))
    entry.pop("entry_sha256")
    entry["notes"] = f"leaked {secret_value}"
    report = vc.verify_catalog(
        extensions_manifest={"schema_version": vc.EXTENSION_SCHEMA_VERSION, "entries": [entry]}
    )
    assert report.opsec_clean is False
    serialized = json.dumps(report.to_dict())
    assert secret_value not in serialized
    assert "OPSEC_LEAK" in _error_codes(report)


def test_opsec_mapping_keys_redacted_without_echo() -> None:
    secret_key = "git" + "hub_pat_" + "KEYSECRETVALUE9876543210XYZ"
    private_ip_key = ".".join(["10", "42", "7", "9"])
    plain_dyn_key = "custom_unlisted_metric_name_abc"
    nested_secret_val = "sk-" + "ant-" + "NESTEDVALTEST1234567890"
    secret_key_hash8 = hashlib.sha256(secret_key.encode("utf-8")).hexdigest()[:8]
    ip_key_hash8 = hashlib.sha256(private_ip_key.encode("utf-8")).hexdigest()[:8]
    dyn_key_hash8 = hashlib.sha256(plain_dyn_key.encode("utf-8")).hexdigest()[:8]

    entry = copy.deepcopy(_make_prototype_entry(52))
    entry.pop("entry_sha256")
    entry["evidence"]["simulated_metrics"] = {
        secret_key: nested_secret_val,
        private_ip_key: 1.5,
        plain_dyn_key: "ip=" + private_ip_key,
    }
    entry[secret_key] = float("nan")
    report = vc.verify_catalog(
        extensions_manifest={"schema_version": vc.EXTENSION_SCHEMA_VERSION, "entries": [entry]}
    )
    assert report.opsec_clean is False
    assert report.valid is False
    codes = _error_codes(report)
    assert "OPSEC_LEAK" in codes
    assert "UNKNOWN_ENTRY_KEYS" in codes
    assert "NON_CANONICAL_ENTRY_JSON" in codes
    assert "INVALID_METRIC_VALUE" not in codes  # finite str scalar; only OPSEC fails

    serialized = json.dumps(report.to_dict())
    assert secret_key not in serialized
    assert secret_key[:24] not in serialized
    assert private_ip_key not in serialized
    assert plain_dyn_key not in serialized
    assert nested_secret_val not in serialized
    assert f"<key[0]:{secret_key_hash8}>" in serialized
    assert f"<key[1]:{ip_key_hash8}>" in serialized
    assert f"<key[2]:{dyn_key_hash8}>" in serialized

    # Also verify _validate_metrics_map does not echo a secret key on non-finite value
    bad_metric = copy.deepcopy(_make_prototype_entry(52))
    bad_metric.pop("entry_sha256")
    bad_metric["evidence"]["simulated_metrics"] = {secret_key: float("nan")}
    r2 = vc.verify_catalog(
        extensions_manifest={"schema_version": vc.EXTENSION_SCHEMA_VERSION, "entries": [bad_metric]}
    )
    serialized2 = json.dumps(r2.to_dict())
    assert "INVALID_METRIC_VALUE" in _error_codes(r2)
    assert secret_key not in serialized2
    assert secret_key[:24] not in serialized2


def test_claim_discipline_offline_measured_and_synthetic_prototype_and_extra_fields() -> None:
    # MEASURED + OFFLINE_BENCHMARK (offline=True) must reject live-hardware claims
    offline_meas = copy.deepcopy(_make_measured_entry(51))
    offline_meas.pop("entry_sha256")
    offline_meas["summary"] = "Live hardware measured on real production cluster."
    offline_meas["claims"][0]["statement"] = "Verified on hardware; measured on a real cluster."
    offline_meas["evidence"]["notes"] = "Production-measured during live hardware run."
    r_meas = vc.verify_catalog(
        extensions_manifest={
            "schema_version": vc.EXTENSION_SCHEMA_VERSION,
            "entries": [offline_meas],
        }
    )
    assert r_meas.valid is False
    assert r_meas.status_discipline_ok is False
    meas_msgs = {f.message for f in r_meas.errors if f.code == "CLAIM_TEXT_OVERCLAIM"}
    assert any(m.startswith("summary:") for m in meas_msgs)
    assert any(m.startswith("claims[0]:") for m in meas_msgs)
    assert any(m.startswith("evidence.notes:") for m in meas_msgs)

    # Positive control: LIVE_MEASURED (offline=False) may use live-hardware phrasing
    live_meas = copy.deepcopy(_make_measured_entry(51))
    live_meas.pop("entry_sha256")
    live_meas["execution_mode"] = "LIVE_MEASURED"
    live_meas["offline"] = False
    live_meas["summary"] = "Live hardware measured on real production cluster."
    live_meas["claims"][0]["statement"] = "Verified on hardware; measured on a real cluster."
    live_meas["entry_sha256"] = vc.compute_entry_sha256(live_meas)
    r_live = vc.verify_catalog(
        extensions_manifest={"schema_version": vc.EXTENSION_SCHEMA_VERSION, "entries": [live_meas]}
    )
    assert r_live.valid is True, f"unexpected findings: {r_live.findings}"

    # PROTOTYPE + SIMULATION_ONLY (synthetic=True) must reject result/hardware claims
    proto = copy.deepcopy(_make_prototype_entry(52))
    proto.pop("entry_sha256")
    proto["summary"] = "Verified on hardware; achieved 42% speedup and measured 12 ms latency."
    proto["claims"][0]["statement"] = "Benchmarked at 1200 req/s on cluster."
    proto["design_assumptions"] = ["Hardware-verified timing holds across all hosts."]
    proto["validation_plan"] = "Already measured on real production cluster."
    proto["evidence"]["notes"] = "Non trivial hardware-verified result."
    r_proto = vc.verify_catalog(
        extensions_manifest={"schema_version": vc.EXTENSION_SCHEMA_VERSION, "entries": [proto]}
    )
    assert r_proto.valid is False
    proto_msgs = {f.message for f in r_proto.errors if f.code == "CLAIM_TEXT_OVERCLAIM"}
    assert any(m.startswith("summary:") for m in proto_msgs)
    assert any(m.startswith("claims[0]:") for m in proto_msgs)
    assert any(m.startswith("design_assumptions[0]:") for m in proto_msgs)
    assert any(m.startswith("validation_plan:") for m in proto_msgs)
    assert any(m.startswith("evidence.notes:") for m in proto_msgs)

    # _NEGATION_PREFIX_RE must NOT exempt non-negating prefixes
    for false_neg in (
        "Non trivial hardware-verified result.",
        "Non trivial live hardware measured run.",
        "Un related hardware-verified result.",
        "Not only measured on live hardware.",
        "No doubt achieved 42% speedup.",
    ):
        assert vc.check_claim_status_discipline(false_neg, "THEORETICAL") != [], false_neg

    # Genuine negations stay allowed
    for true_neg in (
        "Not yet measured on live hardware.",
        "Zero live hardware measurements performed.",
        "Pending measurement on real cluster.",
        "Non-hardware-verified simulation note.",
    ):
        assert vc.check_claim_status_discipline(true_neg, "THEORETICAL") == [], true_neg


def test_schema_and_verifier_parity_and_non_finite_manifest_guard() -> None:
    jsonschema = pytest.importorskip("jsonschema")
    schema_path = REPO_ROOT / "schemas" / "frontier_extension.v1.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    validator = jsonschema.Draft202012Validator(schema)

    def _both_reject(manifest: dict[str, Any]) -> None:
        schema_errors = list(validator.iter_errors(manifest))
        report = vc.verify_catalog(extensions_manifest=manifest)
        assert schema_errors, f"jsonschema unexpectedly accepted {manifest!r}"
        assert report.valid is False, f"verifier unexpectedly accepted {manifest!r}"

    # Positive control: valid full 51..58 manifest passes both
    valid_manifest = _make_full_51_to_58_manifest()
    assert list(validator.iter_errors(valid_manifest)) == []
    assert vc.verify_catalog(extensions_manifest=valid_manifest).valid is True

    # Execution-mode vs offline/synthetic invariants
    m_live_offline = copy.deepcopy(_make_measured_entry(51))
    m_live_offline.pop("entry_sha256")
    m_live_offline["execution_mode"] = "LIVE_MEASURED"
    m_live_offline["offline"] = True
    _both_reject({"schema_version": vc.EXTENSION_SCHEMA_VERSION, "entries": [m_live_offline]})

    m_bench_online = copy.deepcopy(_make_measured_entry(51))
    m_bench_online.pop("entry_sha256")
    m_bench_online["execution_mode"] = "OFFLINE_BENCHMARK"
    m_bench_online["offline"] = False
    _both_reject({"schema_version": vc.EXTENSION_SCHEMA_VERSION, "entries": [m_bench_online]})

    p_sim_nonsyn = copy.deepcopy(_make_prototype_entry(52))
    p_sim_nonsyn.pop("entry_sha256")
    p_sim_nonsyn["synthetic"] = False
    _both_reject({"schema_version": vc.EXTENSION_SCHEMA_VERSION, "entries": [p_sim_nonsyn]})

    # Optional typed fields across all three tiers + manifest
    theo_bad = copy.deepcopy(_make_theoretical_entry(53))
    theo_bad.pop("entry_sha256")
    theo_bad["reproducibility"] = "not-an-object"
    theo_bad["notes"] = 12345
    _both_reject({"schema_version": vc.EXTENSION_SCHEMA_VERSION, "entries": [theo_bad]})

    theo_null_ev = copy.deepcopy(_make_theoretical_entry(53))
    theo_null_ev.pop("entry_sha256")
    theo_null_ev["evidence"] = None
    _both_reject({"schema_version": vc.EXTENSION_SCHEMA_VERSION, "entries": [theo_null_ev]})

    meas_bad_opt = copy.deepcopy(_make_measured_entry(51))
    meas_bad_opt.pop("entry_sha256")
    meas_bad_opt["design_assumptions"] = 999
    meas_bad_opt["validation_plan"] = ""
    meas_bad_opt["reproducibility"]["notes"] = 789
    meas_bad_opt["evidence"]["command"] = ""
    meas_bad_opt["evidence"]["baseline_comparison"] = 123
    meas_bad_opt["evidence"]["notes"] = 456
    _both_reject({"schema_version": vc.EXTENSION_SCHEMA_VERSION, "entries": [meas_bad_opt]})

    proto_bad_opt = copy.deepcopy(_make_prototype_entry(52))
    proto_bad_opt.pop("entry_sha256")
    proto_bad_opt["evidence"]["environment_class"] = ""
    proto_bad_opt["evidence"]["notes"] = 42
    proto_bad_opt["claims"][0]["evidence_ref"] = ""
    _both_reject({"schema_version": vc.EXTENSION_SCHEMA_VERSION, "entries": [proto_bad_opt]})

    _both_reject(
        {
            "schema_version": vc.EXTENSION_SCHEMA_VERSION,
            "catalog_name": "",
            "extension_range": None,
            "notes": 123,
            "entries": [],
        }
    )

    claims_null = copy.deepcopy(_make_prototype_entry(52))
    claims_null.pop("entry_sha256")
    claims_null["claims"] = None
    _both_reject({"schema_version": vc.EXTENSION_SCHEMA_VERSION, "entries": [claims_null]})

    # Non-finite float with manifest_sha256 must fail closed (never uncaught FrontierCatalogError)
    nan_manifest = copy.deepcopy(valid_manifest)
    nan_manifest["entries"][0]["evidence"]["metrics"]["p50_ms"] = float("nan")
    nan_manifest["notes"] = float("inf")
    r_nan = vc.verify_catalog(extensions_manifest=nan_manifest)
    assert r_nan.valid is False
    assert r_nan.deterministic_ids_ok is False
    assert "NON_CANONICAL_MANIFEST_JSON" in _error_codes(r_nan)
    assert "NON_CANONICAL_ENTRY_JSON" in _error_codes(r_nan)


def test_verify_catalog_propagates_repo_root(tmp_path: Path) -> None:
    orig_sys_path = list(sys.path)

    # Non-repo directory (/tmp-like) must fail closed
    empty_dir = tmp_path / "empty_repo"
    empty_dir.mkdir()
    r_empty = vc.verify_catalog(repo_root=empty_dir)
    assert r_empty.valid is False
    assert r_empty.core_count == 0
    assert r_empty.core_contiguous_1_to_50 is False
    assert "CORE_SUITE_MISSING" in _error_codes(r_empty)

    # Missing directory must fail closed
    r_missing = vc.verify_catalog(repo_root=tmp_path / "does_not_exist")
    assert r_missing.valid is False
    assert r_missing.core_count == 0
    assert "CORE_REPO_ROOT_MISSING" in _error_codes(r_missing)

    # Valid copied repo passes and does not leak into sys.path
    copy_root = tmp_path / "frontier_copy"
    for pkg in (
        "suite_01_silicon",
        "suite_02_power",
        "suite_03_net_storage",
        "suite_04_fleet_ci",
        "suite_05_bd_obs",
        "boylenet_frontier",
    ):
        shutil.copytree(
            REPO_ROOT / pkg,
            copy_root / pkg,
            ignore=shutil.ignore_patterns("__pycache__", "tests"),
        )
    r_copy = vc.verify_catalog(repo_root=copy_root, check_reproducibility=True)
    assert r_copy.valid is True, f"unexpected findings: {r_copy.findings}"
    assert r_copy.core_count == 50
    assert r_copy.reproducibility_verified is True

    # Tampered module inside copied repo fails closed without affecting REPO_ROOT
    target_py = copy_root / "suite_01_silicon" / "f01_arrowlake_topology.py"
    target_py.write_text(
        target_py.read_text(encoding="utf-8").replace(
            '"status": "VERIFIED"', '"status": "MEASURED"', 1
        ),
        encoding="utf-8",
    )
    r_tampered = vc.verify_catalog(repo_root=copy_root)
    assert r_tampered.valid is False
    assert "CORE_STATUS_DISCIPLINE" in _error_codes(r_tampered)
    assert sys.path == orig_sys_path

    # Original REPO_ROOT remains unaffected
    r_orig = vc.verify_catalog()
    assert r_orig.valid is True
    assert r_orig.core_count == 50


# ---------------------------------------------------------------------------
# 4. CLI Tests (In-Process & Subprocess)
# ---------------------------------------------------------------------------


def test_cli_valid_and_invalid_exit_codes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest_path = tmp_path / "ext_51_58.json"
    manifest_path.write_text(
        json.dumps(_make_full_51_to_58_manifest(), sort_keys=True),
        encoding="utf-8",
    )

    rc_ok = vc.main(["--extensions", str(manifest_path), "--require-complete-extensions", "--json"])
    assert rc_ok == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["valid"] is True
    assert payload["total_count"] == 58
    assert payload["status_counts"] == {"THEORETICAL": 4, "PROTOTYPE": 53, "MEASURED": 1}

    # Wrong expected Merkle root fails closed with exit 2
    rc_bad_root = vc.main(
        ["--extensions", str(manifest_path), "--expected-merkle-root", "0" * 64, "--json"]
    )
    assert rc_bad_root == 2
    assert json.loads(capsys.readouterr().out)["valid"] is False

    # Missing extension file fails closed with exit 2
    rc_missing = vc.main(["--extensions", str(tmp_path / "missing.json"), "--json"])
    assert rc_missing == 2
    assert json.loads(capsys.readouterr().out)["valid"] is False

    # Subprocess smoke check from repo root
    proc = subprocess.run(
        [sys.executable, "validate_catalog.py", "--extensions", str(manifest_path), "--json"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert json.loads(proc.stdout)["total_count"] == 58


# ---------------------------------------------------------------------------
# 5. Redaction, fullmatch, and Malformed-Input Hardening Regressions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "field", ["short_id", "module_id", "execution_mode", "evidence_status", "schema_version"]
)
@pytest.mark.parametrize("canary_kind", ["github_token", "private_ipv4", "unlisted"])
def test_cli_redacts_untrusted_canaries_across_all_fields(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    field: str,
    canary_kind: str,
) -> None:
    if canary_kind == "github_token":
        canary = "gh" + "p_" + "FAKECANARYTOKEN9876543210"
        expect_opsec = True
    elif canary_kind == "private_ipv4":
        canary = ".".join(["10", "9", "8", "7"])
        expect_opsec = True
    else:
        canary = "FAKE_CANARY_UNLISTED_42"
        expect_opsec = False

    expected_code_by_field = {
        "short_id": "INVALID_SHORT_ID",
        "module_id": "INVALID_MODULE_ID",
        "execution_mode": "STATUS_EXEC_MODE_MISMATCH",
        "evidence_status": "INVALID_EVIDENCE_STATUS",
        "schema_version": "UNSUPPORTED_EXTENSION_SCHEMA",
    }

    entry = copy.deepcopy(_make_prototype_entry(52))
    entry.pop("entry_sha256")
    manifest: dict[str, Any] = {
        "schema_version": vc.EXTENSION_SCHEMA_VERSION,
        "entries": [entry],
    }
    if field == "schema_version":
        manifest["schema_version"] = canary
    else:
        entry[field] = canary

    manifest_path = tmp_path / f"canary_{field}_{canary_kind}.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    # JSON mode
    rc_json = vc.main(["--extensions", str(manifest_path), "--json"])
    cap_json = capsys.readouterr()
    assert rc_json == 2
    payload = json.loads(cap_json.out)
    assert payload["valid"] is False
    codes = {f["code"] for f in payload["findings"] if f["severity"] == "ERROR"}
    assert expected_code_by_field[field] in codes
    if expect_opsec:
        assert "OPSEC_LEAK" in codes
    assert canary not in cap_json.out
    assert canary not in cap_json.err
    assert "<redacted:" in cap_json.out

    # Human-readable text mode
    rc_txt = vc.main(["--extensions", str(manifest_path)])
    cap_txt = capsys.readouterr()
    assert rc_txt == 2
    assert canary not in cap_txt.out
    assert canary not in cap_txt.err


@pytest.mark.parametrize("canary_kind", ["github_token", "private_ipv4", "unlisted"])
def test_cli_redacts_duplicate_json_key_canaries(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    canary_kind: str,
) -> None:
    if canary_kind == "github_token":
        canary = "gh" + "p_" + "DUPKEYCANARY9876543210ABC"
    elif canary_kind == "private_ipv4":
        canary = ".".join(["10", "20", "30", "40"])
    else:
        canary = "FAKE_CANARY_DUP_KEY_99"

    raw = (
        f'{{"schema_version": "{vc.EXTENSION_SCHEMA_VERSION}", "entries": [], '
        f'"{canary}": 1, "{canary}": 2}}'
    )
    manifest_path = tmp_path / f"dup_{canary_kind}.json"
    manifest_path.write_text(raw, encoding="utf-8")

    rc_json = vc.main(["--extensions", str(manifest_path), "--json"])
    cap_json = capsys.readouterr()
    assert rc_json == 2
    payload = json.loads(cap_json.out)
    assert payload["valid"] is False
    assert "Duplicate JSON key" in payload["error"]
    assert canary not in cap_json.out
    assert canary not in cap_json.err

    rc_txt = vc.main(["--extensions", str(manifest_path)])
    cap_txt = capsys.readouterr()
    assert rc_txt == 2
    assert canary not in cap_txt.out
    assert canary not in cap_txt.err


def test_core_catalog_redacts_canary_in_tampered_meta(monkeypatch: pytest.MonkeyPatch) -> None:
    canary_status = "gh" + "p_" + "COREMETASTATUS9876543210"
    canary_mode = ".".join(["192", "168", "99", "1"])
    mods = f50.discover_modules()
    target_mod = mods[0].module
    monkeypatch.setattr(
        target_mod,
        "MODULE_META",
        {**target_mod.MODULE_META, "status": canary_status, "mode": canary_mode},
    )
    report = vc.verify_catalog()
    assert report.valid is False
    codes = _error_codes(report)
    assert "CORE_STATUS_DISCIPLINE" in codes
    assert "CORE_EXECUTION_MODE" in codes
    serialized = json.dumps(report.to_dict())
    assert canary_status not in serialized
    assert canary_mode not in serialized


def test_fullmatch_rejects_trailing_newlines() -> None:
    proto = copy.deepcopy(_make_prototype_entry(52))
    proto.pop("entry_sha256")
    proto["short_id"] = "f52\n"
    proto["module_id"] = "f52_ring_fault_model\n"
    proto["evidence"]["module_path"] = "suite_03_net_storage/f21_usbc_ring_resilience.py\n"
    proto["evidence"]["artifact_sha256"] = _digest("proto-52") + "\n"
    proto["reproducibility"]["commit_sha"] = "abcdef1\n"
    proto["depends_on"] = ["f21\n"]

    meas = copy.deepcopy(_make_measured_entry(51))
    meas.pop("entry_sha256")
    meas["evidence"]["artifact_sha256"] = _digest("artifact-51") + "\n"
    meas["evidence"]["measured_at"] = "2026-12-25T12:00:00Z\n"

    theo = copy.deepcopy(_make_theoretical_entry(53))
    theo.pop("entry_sha256")
    theo["evidence"]["spec_sha256"] = _digest("spec-53") + "\n"

    report = vc.verify_catalog(
        extensions_manifest={
            "schema_version": vc.EXTENSION_SCHEMA_VERSION,
            "entries": [meas, proto, theo],
        }
    )
    assert report.valid is False
    codes = _error_codes(report)
    assert "INVALID_SHORT_ID" in codes
    assert "INVALID_MODULE_ID" in codes
    assert "INVALID_MODULE_PATH" in codes
    assert "INVALID_ARTIFACT_SHA256" in codes
    assert "INVALID_SPEC_SHA256" in codes
    assert "INVALID_MEASURED_AT" in codes
    assert "INVALID_COMMIT_SHA" in codes
    assert "INVALID_DEPENDS_ON" in codes


@pytest.mark.parametrize("bad_val", [["v1"], {"v": 1}])
def test_cli_handles_unhashable_types_without_traceback(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    bad_val: Any,
) -> None:
    meas = copy.deepcopy(_make_measured_entry(51))
    meas.pop("entry_sha256")
    meas["execution_mode"] = bad_val
    meas["claims"][0]["status"] = bad_val

    proto = copy.deepcopy(_make_prototype_entry(52))
    proto.pop("entry_sha256")
    proto["execution_mode"] = bad_val
    proto["evidence_status"] = bad_val

    theo = copy.deepcopy(_make_theoretical_entry(53))
    theo.pop("entry_sha256")
    theo["execution_mode"] = bad_val

    manifest = {"schema_version": bad_val, "entries": [meas, proto, theo]}
    manifest_path = tmp_path / "unhashable.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    rc = vc.main(["--extensions", str(manifest_path), "--json"])
    out = capsys.readouterr().out
    assert rc == 2
    payload = json.loads(out)
    assert payload["valid"] is False
    codes = {f["code"] for f in payload["findings"] if f["severity"] == "ERROR"}
    assert "UNSUPPORTED_EXTENSION_SCHEMA" in codes
    assert "STATUS_EXEC_MODE_MISMATCH" in codes
    assert "INVALID_CLAIM_STATUS" in codes
    assert "INVALID_EVIDENCE_STATUS" in codes


def test_cli_handles_non_utf8_deep_nesting_and_lone_surrogate_key(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # 1. Non-UTF-8 file
    bad_utf8 = tmp_path / "bad_utf8.json"
    bad_utf8.write_bytes(b"\xff\xfe\x00\x01")
    assert vc.main(["--extensions", str(bad_utf8), "--json"]) == 2
    payload_utf8 = json.loads(capsys.readouterr().out)
    assert payload_utf8["valid"] is False
    assert "UnicodeDecodeError" in payload_utf8["error"]

    # 2. Moderately deep nesting (exceeds MAX_JSON_DEPTH, below CPython recursion limit)
    deep_mid = tmp_path / "deep_mid.json"
    depth_mid = vc.MAX_JSON_DEPTH + 20
    deep_mid.write_text('{"a":' * depth_mid + "1" + "}" * depth_mid, encoding="utf-8")
    assert vc.main(["--extensions", str(deep_mid), "--json"]) == 2
    payload_mid = json.loads(capsys.readouterr().out)
    assert payload_mid["valid"] is False
    assert "nesting depth" in payload_mid["error"]

    # 3. Very deep nesting (triggers RecursionError inside json.loads)
    deep_huge = tmp_path / "deep_huge.json"
    depth_huge = 2000
    deep_huge.write_text('{"a":' * depth_huge + "1" + "}" * depth_huge, encoding="utf-8")
    assert vc.main(["--extensions", str(deep_huge), "--json"]) == 2
    payload_huge = json.loads(capsys.readouterr().out)
    assert payload_huge["valid"] is False
    assert "nesting depth" in payload_huge["error"]

    # Programmatic deep dict also fails closed with INVALID_NESTING_DEPTH
    deep_obj: dict[str, Any] = {"leaf": 1}
    for _ in range(vc.MAX_JSON_DEPTH + 10):
        deep_obj = {"nested": deep_obj}
    r_deep = vc.verify_catalog(extensions_manifest=deep_obj)
    assert r_deep.valid is False
    assert "INVALID_NESTING_DEPTH" in _error_codes(r_deep)

    # 4. Lone-surrogate metric key (escaped in valid UTF-8 JSON)
    entry = copy.deepcopy(_make_prototype_entry(52))
    entry.pop("entry_sha256")
    entry["evidence"]["simulated_metrics"] = {chr(0xD800): None, chr(0xD801): 1.0}
    entry_json = json.dumps(
        {"schema_version": vc.EXTENSION_SCHEMA_VERSION, "entries": [entry]},
        ensure_ascii=True,
    )
    surrogate_path = tmp_path / "surrogate_metric.json"
    surrogate_path.write_text(entry_json, encoding="utf-8")
    assert vc.main(["--extensions", str(surrogate_path), "--json"]) == 2
    payload_surr = json.loads(capsys.readouterr().out)
    assert payload_surr["valid"] is False
    codes_surr = {f["code"] for f in payload_surr["findings"] if f["severity"] == "ERROR"}
    assert "INVALID_METRIC_VALUE" in codes_surr

    # Duplicate lone-surrogate key
    dup_surr = tmp_path / "dup_surrogate.json"
    dup_surr.write_text('{"\\ud800": 1, "\\ud800": 2}', encoding="utf-8")
    assert vc.main(["--extensions", str(dup_surr), "--json"]) == 2
    payload_dup_surr = json.loads(capsys.readouterr().out)
    assert payload_dup_surr["valid"] is False
    assert "Duplicate JSON key" in payload_dup_surr["error"]


def test_core_module_id_redacts_opsec_and_underscore_tokens(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    orig_mods = f50.discover_modules()
    gh_tok = "gh" + "p_" + "CORECANARYTOKEN9876543210"
    gh_tok_lower = "gh" + "p_" + "lowercase_canary_9876543210"
    ip_val = ".".join(["10", "9", "8", "7"])
    ip_hash8 = hashlib.sha256(f"f01_{ip_val}".encode("utf-8")).hexdigest()[:8]

    cases = [
        (f"f01_x-{gh_tok}-{ip_val}", "<redacted:opsec>", True, True, [gh_tok, ip_val]),
        (f"f01_{gh_tok_lower}", "<redacted:opsec>", True, False, [gh_tok_lower]),
        (f"f01_{ip_val}", "<redacted:opsec>", True, True, [ip_val, ip_hash8]),
        (
            "f01_bad-slug",
            f"<redacted:str:{hashlib.sha256(b'f01_bad-slug').hexdigest()[:8]}>",
            False,
            True,
            ["f01_bad-slug"],
        ),
    ]
    for bad_id, expected_redacted, expect_opsec, expect_invalid_id, forbidden in cases:
        first = orig_mods[0]
        tampered = f50.CatalogModule(
            short_id=first.short_id,
            module_id=bad_id,
            idea_number=first.idea_number,
            suite_id=first.suite_id,
            suite_title=first.suite_title,
            import_path=first.import_path,
            rel_path=first.rel_path,
            name=first.name,
            category=first.category,
            summary=first.summary,
            status=first.status,
            execution_label=first.execution_label,
            module=first.module,
        )
        patched_mods = (tampered, *orig_mods[1:])
        monkeypatch.setattr(f50, "discover_modules", lambda _m=patched_mods: _m)
        rc = vc.main(["--json"])
        cap = capsys.readouterr()
        assert rc == 2
        payload = json.loads(cap.out)
        assert payload["valid"] is False
        assert payload["deterministic_ids_ok"] is (not expect_invalid_id)
        assert payload["entries"][0]["deterministic_id_ok"] is (not expect_invalid_id)
        assert payload["entries"][0]["module_id"] == expected_redacted
        assert payload["entries"][-1]["module_id"] == "f50"
        codes = {f["code"] for f in payload["findings"] if f["severity"] == "ERROR"}
        assert ("CORE_INVALID_MODULE_ID" in codes) is expect_invalid_id
        if expect_opsec:
            assert payload["opsec_clean"] is False
            assert "OPSEC_LEAK" in codes
        for item in forbidden:
            assert item not in cap.out
            assert item not in cap.err


def test_custom_core_load_exception_redacts_arbitrary_secret_text(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    copy_root = tmp_path / "frontier_bad_load"
    for pkg in (
        "suite_01_silicon",
        "suite_02_power",
        "suite_03_net_storage",
        "suite_04_fleet_ci",
        "suite_05_bd_obs",
        "boylenet_frontier",
    ):
        shutil.copytree(
            REPO_ROOT / pkg,
            copy_root / pkg,
            ignore=shutil.ignore_patterns("__pycache__", "tests"),
        )

    gh_tok = "gh" + "p_" + "LOADEXCCANARY9876543210AB"
    ip_val = ".".join(["192", "168", "12", "34"])
    unlisted_secret = "OPAQUE_CUSTOM_SECRET_XYZ_999"

    # Case 1: ImportError raised while loading suite module
    f01_path = copy_root / "suite_01_silicon" / "f01_arrowlake_topology.py"
    orig_f01 = f01_path.read_text(encoding="utf-8")
    f01_path.write_text(
        f'raise ImportError("boom {gh_tok} {ip_val} {unlisted_secret}")\n',
        encoding="utf-8",
    )
    rc1 = vc.main(["--repo-root", str(copy_root), "--json"])
    cap1 = capsys.readouterr()
    assert rc1 == 2
    p1 = json.loads(cap1.out)
    assert p1["valid"] is False
    msgs1 = [f["message"] for f in p1["findings"] if f["code"] == "CORE_CATALOG_DISCOVERY"]
    assert msgs1 == ["failed loading suite from repo_root (ImportError)"]
    for secret in (gh_tok, ip_val, unlisted_secret):
        assert secret not in cap1.out
        assert secret not in cap1.err

    # Case 2: FrontierCatalogError from invalid MODULE_META['id']
    f01_path.write_text(
        orig_f01 + f'\nMODULE_META = {{**MODULE_META, "id": "{gh_tok}-{ip_val}"}}\n',
        encoding="utf-8",
    )
    rc2 = vc.main(["--repo-root", str(copy_root), "--json"])
    cap2 = capsys.readouterr()
    assert rc2 == 2
    p2 = json.loads(cap2.out)
    assert p2["valid"] is False
    msgs2 = [f["message"] for f in p2["findings"] if f["code"] == "CORE_CATALOG_DISCOVERY"]
    assert msgs2 == ["failed loading suite from repo_root (FrontierCatalogError)"]
    for secret in (gh_tok, ip_val):
        assert secret not in cap2.out
        assert secret not in cap2.err

    # Case 3: Other exceptions raised while loading suite module
    for exc_name in ("ValueError", "RuntimeError", "TypeError", "KeyError"):
        shutil.rmtree(f01_path.parent / "__pycache__", ignore_errors=True)
        f01_path.write_text(
            f'raise {exc_name}("boom {gh_tok} {ip_val} {unlisted_secret}")\n',
            encoding="utf-8",
        )
        rc3 = vc.main(["--repo-root", str(copy_root), "--json"])
        cap3 = capsys.readouterr()
        assert rc3 == 2
        p3 = json.loads(cap3.out)
        assert p3["valid"] is False
        msgs3 = [f["message"] for f in p3["findings"] if f["code"] == "CORE_CATALOG_DISCOVERY"]
        assert msgs3 == [f"failed loading suite from repo_root ({exc_name})"]
        for secret in (gh_tok, ip_val, unlisted_secret):
            assert secret not in cap3.out
            assert secret not in cap3.err


def test_default_root_discover_modules_exception_returns_exit_2_without_echo(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    gh_tok = "gh" + "p_" + "DISCOVERERRCANARY98765432"
    ip_val = ".".join(["10", "77", "88", "99"])

    def _boom() -> tuple[f50.CatalogModule, ...]:
        raise f50.FrontierCatalogError(f"bad id {gh_tok} {ip_val}")

    monkeypatch.setattr(f50, "discover_modules", _boom)
    rc = vc.main(["--json"])
    cap = capsys.readouterr()
    assert rc == 2
    payload = json.loads(cap.out)
    assert payload["valid"] is False
    assert payload["core_count"] == 0
    assert payload["core_contiguous_1_to_50"] is False
    msgs = [f["message"] for f in payload["findings"] if f["code"] == "CORE_CATALOG_DISCOVERY"]
    assert msgs == ["failed discovering core catalog (FrontierCatalogError)"]
    assert gh_tok not in cap.out
    assert gh_tok not in cap.err
    assert ip_val not in cap.out
    assert ip_val not in cap.err


def test_redact_untrusted_omits_hash_for_opsec_and_scan_repo_redacts_filename(
    tmp_path: Path,
) -> None:
    ip_val = ".".join(["10", "9", "8", "7"])
    gh_tok = "gh" + "p_" + "FILENAMEUNDERSCORETOKEN123"
    assert vc._redact_untrusted(ip_val) == "<redacted:opsec>"
    assert vc._redact_untrusted([ip_val]) == "<redacted:opsec>"
    assert vc._redact_untrusted(f"prefix_{gh_tok}.txt") == "<redacted:opsec>"
    assert vc._redact_untrusted("unlisted_non_secret").startswith("<redacted:str:")
    assert vc._safe_source_label(f"prefix_{gh_tok}.txt") == "<source:redacted:opsec>"
    assert vc._sanitize_core_error(f"bad {ip_val}") == (
        "core catalog validation error (<redacted:opsec>)"
    )

    leak_file = tmp_path / f"prefix_{gh_tok}.txt"
    leak_file.write_text(f"ip={ip_val}\n", encoding="utf-8")
    findings = vc.scan_repo_opsec(tmp_path)
    assert len(findings) == 1
    assert findings[0].code == "REPO_OPSEC_LEAK"
    assert findings[0].entry_id == "<source:redacted:opsec>"
    assert gh_tok not in findings[0].entry_id
    assert gh_tok not in findings[0].message
    assert ip_val not in findings[0].message


def test_extra_token_patterns_catch_underscore_and_avoid_plain_word_false_positives() -> None:
    gh_tok = "gh" + "p_" + "UNDERSCORETOKEN9876543210"
    gh_pat = "git" + "hub_pat_" + "UNDERSCOREPAT9876543210AB"
    oai_tok = "s" + "k-" + "UNDERSCOREOAI9876543210AB"
    ant_tok = "sk-" + "ant-" + "UNDERSCOREANT9876543210AB"
    slk_tok = "xo" + "xb-" + "1234567890-abcdef"
    aws_tok = "AK" + "IA" + "0123456789ABCDEF"

    for sample, expected in (
        (f"f01_{gh_tok}", "token_github"),
        (f"prefix_{gh_pat}.json", "token_github_pat"),
        (f"f01_{oai_tok}", "token_openai"),
        (f"f01_{ant_tok}", "token_anthropic"),
        (f"f01_{slk_tok}", "token_slack"),
        (f"f01_{aws_tok}", "token_aws"),
    ):
        assert expected in vc.scan_opsec_deep(sample), f"missed {expected} in {sample!r}"

    for safe in (
        "disk-controller-benchmark-profile-v2",
        "task-scheduler-deterministic-replay",
        "f01_arrowlake_topology",
    ):
        assert vc.scan_opsec_deep(safe) == [], f"false positive on {safe!r}"


def test_default_root_demo_exceptions_return_exit_2_without_leak(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from suite_01_silicon import f01_arrowlake_topology as m

    canary = "DEMO_CANARY"
    for exc_type in (ValueError, RuntimeError, TypeError, KeyError):

        def _boom(_exc_type: type[Exception] = exc_type) -> dict[str, object]:
            raise _exc_type(canary)

        monkeypatch.setattr(m, "run_demo", _boom)
        rc = vc.main(["--json", "--run-demos"])
        cap = capsys.readouterr()
        assert rc == 2
        payload = json.loads(cap.out)
        assert payload["valid"] is False
        assert payload["reproducibility_verified"] is False
        msgs = [
            f["message"] for f in payload["findings"] if f["code"] == "CORE_REPRODUCIBILITY_FAILURE"
        ]
        assert msgs == [f"core reproducibility execution failed ({exc_type.__name__})"]
        assert canary not in cap.out
        assert canary not in cap.err


def test_custom_root_demo_exceptions_return_exit_2_without_leak(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    copy_root = tmp_path / "frontier_bad_demo"
    for pkg in (
        "suite_01_silicon",
        "suite_02_power",
        "suite_03_net_storage",
        "suite_04_fleet_ci",
        "suite_05_bd_obs",
        "boylenet_frontier",
    ):
        shutil.copytree(
            REPO_ROOT / pkg,
            copy_root / pkg,
            ignore=shutil.ignore_patterns("__pycache__", "tests"),
        )

    canary = "DEMO_CANARY"
    f01_path = copy_root / "suite_01_silicon" / "f01_arrowlake_topology.py"
    orig_f01 = f01_path.read_text(encoding="utf-8")

    for exc_name in ("ValueError", "RuntimeError", "TypeError", "KeyError"):
        shutil.rmtree(f01_path.parent / "__pycache__", ignore_errors=True)
        f01_path.write_text(
            orig_f01 + f'\ndef run_demo():\n    raise {exc_name}("{canary}")\n',
            encoding="utf-8",
        )
        rc = vc.main(["--repo-root", str(copy_root), "--json", "--run-demos"])
        cap = capsys.readouterr()
        assert rc == 2
        payload = json.loads(cap.out)
        assert payload["valid"] is False
        assert payload["reproducibility_verified"] is False
        msgs = [
            f["message"] for f in payload["findings"] if f["code"] == "CORE_REPRODUCIBILITY_FAILURE"
        ]
        assert msgs == [f"core reproducibility execution failed ({exc_name})"]
        assert canary not in cap.out
        assert canary not in cap.err


def test_default_root_status_canary_redacted_with_run_demos(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from suite_01_silicon import f01_arrowlake_topology as m

    canary = "DEMO_CANARY"
    monkeypatch.setitem(m.MODULE_META, "status", canary)
    rc = vc.main(["--json", "--run-demos"])
    cap = capsys.readouterr()
    assert rc == 2
    payload = json.loads(cap.out)
    assert payload["valid"] is False
    assert payload["reproducibility_verified"] is False
    assert payload["status_discipline_ok"] is False
    msgs = [
        f["message"] for f in payload["findings"] if f["code"] == "CORE_REPRODUCIBILITY_FAILURE"
    ]
    assert msgs == ["core reproducibility execution failed (FrontierCatalogError)"]
    assert canary not in cap.out
    assert canary not in cap.err


def test_default_root_noncanonical_module_id_rejected(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from suite_01_silicon import f01_arrowlake_topology as m

    bad_id = "f01_bad-slug"
    monkeypatch.setitem(m.MODULE_META, "id", bad_id)
    rc = vc.main(["--json"])
    cap = capsys.readouterr()
    assert rc == 2
    payload = json.loads(cap.out)
    assert payload["valid"] is False
    assert payload["deterministic_ids_ok"] is False
    assert payload["entries"][0]["deterministic_id_ok"] is False
    codes = {f["code"] for f in payload["findings"] if f["severity"] == "ERROR"}
    assert "CORE_INVALID_MODULE_ID" in codes
    assert bad_id not in cap.out
    assert bad_id not in cap.err
