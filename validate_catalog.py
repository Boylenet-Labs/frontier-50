#!/usr/bin/env python3
"""Zero-dependency Catalog Integrity & Reproducibility Verifier for Boylenet Frontier.

Validates the core 50-module catalog (`f01`-`f50`) and optional versioned extension
manifests (`boylenet.frontier.extension.v1`, Frontier `#51`-`#58`) using pure Python
stdlib only (zero runtime third-party dependencies, zero network egress, zero live
hardware mutations, safe under `python3 -O`).

Checks enforced:
  1. Deterministic IDs: exact contiguous numbering, canonical `fNN` / `fNN_<slug>` IDs,
     no duplicates or core/extension collisions, canonical ascending order, optional
     SHA-256 entry digests, and RFC 6962 SHA-256 Merkle root provenance via `f44`.
  2. Claim-vs-evidence status discipline: strictly separates `MEASURED`, `PROTOTYPE`,
     and `THEORETICAL` evidence tiers. Core `f01`-`f50` modules with legacy
     `status="VERIFIED"` map explicitly to `PROTOTYPE` / `OFFLINE_SYNTHETIC_VERIFIED`
     (never `MEASURED`). Extension `#51`-`#58` entries must satisfy strict per-tier
     schema, execution-mode, reproducibility, and claim-rank invariants.
  3. Zero OPSEC leakage: recursive scan across metadata, extension fields,
     optional demo outputs, and repository files without echoing matched values.
  4. Pure-stdlib AST compliance and optional 2-pass byte-identical reproducibility.
"""

from __future__ import annotations

import argparse
import ast
import importlib
import ipaddress
import json
import math
import pkgutil
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final

REPO_ROOT: Final[Path] = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from boylenet_frontier import f50_frontier_catalog as f50  # noqa: E402
from suite_05_bd_obs import f44_wacz_merkle_verifier as f44  # noqa: E402

VERIFIER_SCHEMA_VERSION: Final[str] = "boylenet.frontier.catalog_verification.v1"
EXTENSION_SCHEMA_VERSION: Final[str] = "boylenet.frontier.extension.v1"
SUPPORTED_EXTENSION_SCHEMA_VERSIONS: Final[frozenset[str]] = frozenset({EXTENSION_SCHEMA_VERSION})

CORE_IDEA_MIN: Final[int] = 1
CORE_IDEA_MAX: Final[int] = 50
CORE_EXPECTED_COUNT: Final[int] = 50

EXTENSION_IDEA_MIN: Final[int] = 51
EXTENSION_IDEA_MAX: Final[int] = 58
EXTENSION_EXPECTED_COUNT: Final[int] = EXTENSION_IDEA_MAX - EXTENSION_IDEA_MIN + 1
EXTENSION_SUITE_ID: Final[str] = "frontier_extensions"

EVIDENCE_STATUS_THEORETICAL: Final[str] = "THEORETICAL"
EVIDENCE_STATUS_PROTOTYPE: Final[str] = "PROTOTYPE"
EVIDENCE_STATUS_MEASURED: Final[str] = "MEASURED"
ALLOWED_EVIDENCE_STATUSES: Final[tuple[str, ...]] = (
    EVIDENCE_STATUS_THEORETICAL,
    EVIDENCE_STATUS_PROTOTYPE,
    EVIDENCE_STATUS_MEASURED,
)
EVIDENCE_STATUS_RANK: Final[dict[str, int]] = {
    EVIDENCE_STATUS_THEORETICAL: 0,
    EVIDENCE_STATUS_PROTOTYPE: 1,
    EVIDENCE_STATUS_MEASURED: 2,
}

CORE_LEGACY_STATUS: Final[str] = "VERIFIED"
CORE_EVIDENCE_TIER: Final[str] = "OFFLINE_SYNTHETIC_VERIFIED"
CORE_ALLOWED_EXECUTION_LABELS: Final[frozenset[str]] = frozenset(
    {"OFFLINE_ANALYTICAL", "SIMULATION_ONLY"}
)

ALLOWED_EXECUTION_MODES: Final[frozenset[str]] = frozenset(
    {
        "DESIGN_ONLY",
        "SIMULATION_ONLY",
        "OFFLINE_ANALYTICAL",
        "OFFLINE_BENCHMARK",
        "LIVE_MEASURED",
    }
)
MEASURED_EXECUTION_MODES: Final[frozenset[str]] = frozenset({"LIVE_MEASURED", "OFFLINE_BENCHMARK"})
PROTOTYPE_EXECUTION_MODES: Final[frozenset[str]] = frozenset(
    {"OFFLINE_ANALYTICAL", "SIMULATION_ONLY", "OFFLINE_BENCHMARK"}
)

MERKLE_ENGINE_RFC6962: Final[str] = "sha256-rfc6962"
MAX_JSON_DEPTH: Final[int] = 64

_HEX64_RE: Final[re.Pattern[str]] = re.compile(r"^[0-9a-f]{64}$")
_COMMIT_SHA_RE: Final[re.Pattern[str]] = re.compile(r"^[0-9a-f]{7,40}$")
_CORE_MODULE_ID_RE: Final[re.Pattern[str]] = re.compile(
    r"^f(0[1-9]|[1-4][0-9]|50)_[a-z0-9]+(?:_[a-z0-9]+)*$"
)
_EXT_SHORT_ID_RE: Final[re.Pattern[str]] = re.compile(r"^f(5[1-8])$")
_EXT_MODULE_ID_RE: Final[re.Pattern[str]] = re.compile(r"^f(5[1-8])_[a-z0-9]+(?:_[a-z0-9]+)*$")
_ANY_SHORT_ID_RE: Final[re.Pattern[str]] = re.compile(r"^f(0[1-9]|[1-4][0-9]|5[0-8])$")
_SAFE_REL_PATH_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9_./-]+$")
_ISO_UTC_RE: Final[re.Pattern[str]] = re.compile(
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|\+00:00)$"
)
_CLOCK_TIME_RE: Final[re.Pattern[str]] = re.compile(r"^\d{1,2}:\d{2}:\d{2}$")
_CORE_STATUS_ERR_RE: Final[re.Pattern[str]] = re.compile(
    r"^(f\d{2}): status is .*, expected 'VERIFIED'$", re.DOTALL
)

_ALLOWED_MANIFEST_KEYS: Final[frozenset[str]] = frozenset(
    {
        "schema_version",
        "catalog_name",
        "extension_range",
        "entries",
        "merkle_engine",
        "merkle_root",
        "manifest_sha256",
        "notes",
    }
)
_ALLOWED_ENTRY_KEYS: Final[frozenset[str]] = frozenset(
    {
        "short_id",
        "module_id",
        "idea_number",
        "name",
        "category",
        "summary",
        "evidence_status",
        "execution_mode",
        "offline",
        "synthetic",
        "reproducibility",
        "evidence",
        "design_assumptions",
        "validation_plan",
        "claims",
        "depends_on",
        "spec_sha256",
        "entry_sha256",
        "tags",
        "notes",
    }
)
_ALLOWED_REPRO_KEYS: Final[frozenset[str]] = frozenset(
    {"method", "command", "seed", "python_version", "commit_sha", "notes"}
)
_ALLOWED_MEASURED_EVIDENCE_KEYS: Final[frozenset[str]] = frozenset(
    {
        "artifact_sha256",
        "sample_count",
        "environment_class",
        "measured_at",
        "metrics",
        "command",
        "baseline_comparison",
        "module_path",
        "claim_verified",
        "notes",
    }
)
_ALLOWED_PROTOTYPE_EVIDENCE_KEYS: Final[frozenset[str]] = frozenset(
    {
        "module_path",
        "artifact_sha256",
        "simulated_metrics",
        "environment_class",
        "notes",
    }
)
_ALLOWED_THEORETICAL_EVIDENCE_KEYS: Final[frozenset[str]] = frozenset(
    {"spec_sha256", "references", "notes"}
)
_ALLOWED_CLAIM_KEYS: Final[frozenset[str]] = frozenset({"statement", "status", "evidence_ref"})
_ALL_SAFE_SCHEMA_KEYS: Final[frozenset[str]] = (
    _ALLOWED_MANIFEST_KEYS
    | _ALLOWED_ENTRY_KEYS
    | _ALLOWED_REPRO_KEYS
    | _ALLOWED_MEASURED_EVIDENCE_KEYS
    | _ALLOWED_PROTOTYPE_EVIDENCE_KEYS
    | _ALLOWED_THEORETICAL_EVIDENCE_KEYS
    | _ALLOWED_CLAIM_KEYS
)

# RFC 3849 IPv6 documentation prefix (permitted in public specs/docs).
_DOC_IPV6_NET: Final[ipaddress.IPv6Network] = ipaddress.IPv6Network("2001:db8::/32")
_IPV6_CANDIDATE_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<![A-Za-z0-9_:])"
    r"(?:[0-9A-Fa-f]{0,4}:){2,7}[0-9A-Fa-f]{0,4}"
    r"(?:%[A-Za-z0-9._-]+)?"
    r"(?![A-Za-z0-9_:])"
)

# Construct sensitive token prefixes dynamically so static secret scanners stay clean.
_PREFIX_GH_CLASSIC_ALT: Final[str] = (
    "(?:" + "|".join(("gh" + "p", "gh" + "o", "gh" + "u", "gh" + "s", "gh" + "r")) + ")_"
)
_PREFIX_GH_PAT: Final[str] = "git" + "hub" + "_" + "pat" + "_"
_PREFIX_OPENAI: Final[str] = "s" + "k-"
_PREFIX_ANTHROPIC: Final[str] = "sk-" + "ant" + "-"
_PREFIX_SLACK: Final[str] = "xo" + "x"
_PREFIX_AWS_AKIA: Final[str] = "AK" + "IA"
_BEARER_TOKEN_WORD: Final[str] = "Bea" + "rer"

_EXTRA_OPSEC_PATTERNS: Final[tuple[tuple[str, re.Pattern[str]], ...]] = (
    (
        "token_github",
        re.compile(rf"(?<![A-Za-z0-9]){_PREFIX_GH_CLASSIC_ALT}[A-Za-z0-9_]{{20,}}(?![A-Za-z0-9])"),
    ),
    (
        "token_github_pat",
        re.compile(rf"(?<![A-Za-z0-9]){_PREFIX_GH_PAT}[A-Za-z0-9_]{{20,}}(?![A-Za-z0-9])"),
    ),
    (
        "token_openai",
        re.compile(rf"(?<![A-Za-z0-9]){_PREFIX_OPENAI}[A-Za-z0-9_-]{{20,}}(?![A-Za-z0-9])"),
    ),
    (
        "token_anthropic",
        re.compile(rf"(?<![A-Za-z0-9]){_PREFIX_ANTHROPIC}[A-Za-z0-9_-]{{20,}}(?![A-Za-z0-9])"),
    ),
    (
        "token_slack",
        re.compile(rf"(?<![A-Za-z0-9]){_PREFIX_SLACK}[baprs]-[A-Za-z0-9-]{{10,}}(?![A-Za-z0-9])"),
    ),
    (
        "token_aws",
        re.compile(rf"(?<![A-Za-z0-9]){_PREFIX_AWS_AKIA}[0-9A-Z]{{16}}(?![A-Za-z0-9])"),
    ),
    (
        "token_bearer_jwt",
        re.compile(
            rf"(?i)\b{_BEARER_TOKEN_WORD}\s+"
            r"[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"
        ),
    ),
    (
        "windows_unc_path",
        re.compile(r"\\\\[A-Za-z0-9._-]+\\[A-Za-z0-9._$-]+"),
    ),
    (
        "ssh_uri",
        re.compile(r"(?i)\bssh://[A-Za-z0-9._:@-]+"),
    ),
    (
        "labeled_hardware_id",
        re.compile(
            r"(?i)\b(?:service[_ -]?tag|serial[_ -]?number|asset[_ -]?tag|"
            r"chassis[_ -]?id|bmc[_ -]?serial)\s*[:=]\s*[\"']?[A-Z0-9][A-Z0-9-]{5,}"
        ),
    ),
)

# Live-hardware / production measurement phrases disallowed whenever offline=True or non-MEASURED.
_LIVE_HARDWARE_CLAIM_PATTERNS: Final[tuple[tuple[str, re.Pattern[str]], ...]] = (
    (
        "live_hardware_measured_claim",
        re.compile(r"(?i)\blive[\s-]+(?:hardware|cluster|system|host)[\s-]+measur\w*\b"),
    ),
    (
        "measured_on_live_claim",
        re.compile(
            r"(?i)\bmeasur(?:ed|ement)s?\s+(?:on|in)\s+(?:(?:a|the)\s+)?"
            r"(?:live|production|real[\s-]+(?:production[\s-]+)?(?:hardware|cluster|system|host))\b"
        ),
    ),
    (
        "production_measured_claim",
        re.compile(r"(?i)\bproduction[\s-]+(?:measured|verified|benchmarked)\b"),
    ),
    (
        "hardware_verified_claim",
        re.compile(r"(?i)\bhardware[\s-]+(?:measured|verified|benchmarked)\b"),
    ),
    (
        "real_cluster_benchmark_claim",
        re.compile(r"(?i)\breal[\s-]+(?:cluster|hardware)[\s-]+benchmark\w*\b"),
    ),
)

_OFFLINE_HARDWARE_VERIFIED_PATTERNS: Final[tuple[tuple[str, re.Pattern[str]], ...]] = (
    (
        "verified_on_hardware_claim",
        re.compile(
            r"(?i)\bverified\s+(?:on|by)\s+(?:(?:a|the)\s+)?"
            r"(?:(?:live|real|production)[\s-]+)*(?:hardware|cluster)\b"
        ),
    ),
)

# Full live/empirical measurement phrases disallowed on non-MEASURED entries.
_LIVE_MEASUREMENT_CLAIM_PATTERNS: Final[tuple[tuple[str, re.Pattern[str]], ...]] = (
    *_LIVE_HARDWARE_CLAIM_PATTERNS,
    (
        "empirically_measured_claim",
        re.compile(r"(?i)\bempirically[\s-]+measur(?:ed|ement)\b"),
    ),
)

# Additional phrases disallowed on THEORETICAL (DESIGN_ONLY) and synthetic PROTOTYPE entries.
_THEORETICAL_RESULT_CLAIM_PATTERNS: Final[tuple[tuple[str, re.Pattern[str]], ...]] = (
    (
        "benchmarked_result_claim",
        re.compile(r"(?i)\bbenchmarked\s+(?:at|to|with)\s+\d"),
    ),
    (
        "achieved_metric_claim",
        re.compile(r"(?i)\bachieved\s+\d+(?:\.\d+)?\s*(?:%|x|ms|s|w|j|tok/s|gb/s|mb/s)(?!\w)"),
    ),
    (
        "measured_result_claim",
        re.compile(
            r"(?i)\bmeasured\s+(?:\d+(?:\.\d+)?\s*(?:%|x|ms|s|w|j|gb|mb|fps)|speedup|latency|throughput|reduction)(?!\w)"
        ),
    ),
    (
        "verified_in_run_claim",
        re.compile(
            r"(?i)\bverified\s+(?:on|by)\s+(?:(?:a|the)\s+)?"
            r"(?:(?:live|real|production)[\s-]+)*(?:hardware|cluster|benchmark|experiment)\b"
        ),
    ),
)

_NEGATION_PREFIX_RE: Final[re.Pattern[str]] = re.compile(
    r"(?i)(?:"
    r"\b(?:not|never)(?:\s+(?:yet|been|actually|currently|directly|empirically|a|an))?\s+"
    r"|\b(?:no|zero|without)(?:\s+(?:any|actual|real))?\s+"
    r"|\b(?:pending|awaiting)(?:\s+future)?\s+"
    r"|\b(?:yet\s+to\s+be|to\s+be|cannot\s+be|must\s+not\s+claim|forbids?)(?:\s+yet)?\s+"
    r"|\b(?:non|un)-"
    r")$"
)

_SKIP_REPO_DIRS: Final[frozenset[str]] = frozenset(
    {".git", "__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache", "build", "dist"}
)
_TEXT_REPO_SUFFIXES: Final[frozenset[str]] = frozenset(
    {
        ".py",
        ".md",
        ".txt",
        ".json",
        ".toml",
        ".yaml",
        ".yml",
        ".html",
        ".css",
        ".js",
        ".cfg",
        ".ini",
    }
)


class CatalogIntegrityError(ValueError):
    """Raised on malformed extension manifests or unrecoverable verifier inputs."""


@dataclass(frozen=True, slots=True)
class IntegrityFinding:
    """Single machine-readable integrity, status-discipline, or OPSEC finding."""

    code: str
    severity: str
    entry_id: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return {
            "code": self.code,
            "severity": self.severity,
            "entry_id": self.entry_id,
            "message": self.message,
        }


@dataclass(frozen=True, slots=True)
class EntryVerificationRecord:
    """Per-entry verification outcome across core (`f01`-`f50`) and extension (`f51`-`f58`)."""

    short_id: str
    module_id: str
    idea_number: int
    origin: str
    suite_id: str
    declared_status: str
    evidence_status: str
    evidence_tier: str
    execution_mode: str
    canonical_entry_sha256: str
    deterministic_id_ok: bool
    status_discipline_ok: bool
    opsec_clean: bool
    reproducible_ok: bool | None
    findings: tuple[IntegrityFinding, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "short_id": self.short_id,
            "module_id": self.module_id,
            "idea_number": self.idea_number,
            "origin": self.origin,
            "suite_id": self.suite_id,
            "declared_status": self.declared_status,
            "evidence_status": self.evidence_status,
            "evidence_tier": self.evidence_tier,
            "execution_mode": self.execution_mode,
            "canonical_entry_sha256": self.canonical_entry_sha256,
            "deterministic_id_ok": self.deterministic_id_ok,
            "status_discipline_ok": self.status_discipline_ok,
            "opsec_clean": self.opsec_clean,
            "reproducible_ok": self.reproducible_ok,
            "findings": [f.to_dict() for f in self.findings],
        }


@dataclass(frozen=True, slots=True)
class CatalogIntegrityReport:
    """Aggregate catalog integrity and reproducibility verification report."""

    schema_version: str
    valid: bool
    core_count: int
    extension_count: int
    total_count: int
    core_contiguous_1_to_50: bool
    extension_contiguous_51_to_58: bool | None
    extension_schema_version: str | None
    deterministic_ids_ok: bool
    status_discipline_ok: bool
    opsec_clean: bool
    reproducibility_verified: bool | None
    merkle_basis: str
    status_counts: dict[str, int]
    core_merkle_root: str
    extension_merkle_root: str | None
    merkle_root: str
    entries: tuple[EntryVerificationRecord, ...]
    findings: tuple[IntegrityFinding, ...]

    @property
    def errors(self) -> tuple[IntegrityFinding, ...]:
        return tuple(f for f in self.findings if f.severity == "ERROR")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "valid": self.valid,
            "core_count": self.core_count,
            "extension_count": self.extension_count,
            "total_count": self.total_count,
            "core_contiguous_1_to_50": self.core_contiguous_1_to_50,
            "extension_contiguous_51_to_58": self.extension_contiguous_51_to_58,
            "extension_schema_version": self.extension_schema_version,
            "deterministic_ids_ok": self.deterministic_ids_ok,
            "status_discipline_ok": self.status_discipline_ok,
            "opsec_clean": self.opsec_clean,
            "reproducibility_verified": self.reproducibility_verified,
            "merkle_basis": self.merkle_basis,
            "status_counts": dict(self.status_counts),
            "core_merkle_root": self.core_merkle_root,
            "extension_merkle_root": self.extension_merkle_root,
            "merkle_root": self.merkle_root,
            "error_count": len(self.errors),
            "findings": [f.to_dict() for f in self.findings],
            "entries": [e.to_dict() for e in self.entries],
        }


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_nonempty_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_nontrivial_sha256(value: Any) -> bool:
    if not isinstance(value, str) or _HEX64_RE.fullmatch(value) is None:
        return False
    return len(set(value)) > 2


def _is_valid_iso_utc(value: Any) -> bool:
    if not isinstance(value, str) or _ISO_UTC_RE.fullmatch(value) is None:
        return False
    normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError:
        return False
    return parsed.tzinfo == timezone.utc


def _is_safe_relative_path(value: Any) -> bool:
    if not _is_nonempty_str(value):
        return False
    if value.startswith("/") or value.startswith("\\") or "\\" in value:
        return False
    if _SAFE_REL_PATH_RE.fullmatch(value) is None:
        return False
    parts = value.split("/")
    return all(part not in ("", ".", "..") for part in parts)


def _is_finite_scalar(value: Any) -> bool:
    if isinstance(value, (bool, str, int)):
        return True
    if isinstance(value, float):
        return math.isfinite(value)
    return False


def _has_private_ipv6(text: str) -> bool:
    for match in _IPV6_CANDIDATE_RE.finditer(text):
        token = match.group(0)
        if _CLOCK_TIME_RE.fullmatch(token):
            continue
        bare = token.split("%", 1)[0]
        if bare == "::":
            continue
        if ":" not in bare or ("::" not in bare and bare.count(":") < 3):
            continue
        try:
            addr = ipaddress.IPv6Address(bare)
        except ipaddress.AddressValueError:
            continue
        if addr in _DOC_IPV6_NET:
            continue
        if addr.is_link_local or addr.is_loopback:
            return True
        if addr.is_private and not addr.is_global:
            return True
    return False


def scan_opsec_deep(text: str) -> list[str]:
    """Return sorted unique OPSEC violation codes found in `text` (never echoes values)."""
    findings = set(f50.scan_opsec_text(text))
    if _has_private_ipv6(text):
        findings.add("private_ipv6")
    for code, pattern in _EXTRA_OPSEC_PATTERNS:
        if pattern.search(text):
            findings.add(code)
    return sorted(findings)


def _safe_hash8(value: Any) -> str:
    try:
        text = value if isinstance(value, str) else repr(value)
    except RecursionError:
        return "maxdepth"
    raw = text.encode("utf-8", errors="surrogatepass")
    return f50.sha256_hex(raw)[:8]


def _redact_untrusted(
    value: Any,
    *,
    allow_safe_set: frozenset[str] | set[str] | tuple[str, ...] | None = None,
) -> str:
    """Return a safe diagnostic token without echoing secrets or untrusted values."""
    if isinstance(value, str):
        if allow_safe_set is not None and value in allow_safe_set and not scan_opsec_deep(value):
            return repr(value)
        if scan_opsec_deep(value):
            return "<redacted:opsec>"
        return f"<redacted:str:{_safe_hash8(value)}>"
    try:
        rendered = repr(value)
    except RecursionError:
        return f"<redacted:{type(value).__name__}:maxdepth>"
    if scan_opsec_deep(rendered):
        return "<redacted:opsec>"
    return f"<redacted:{type(value).__name__}:{_safe_hash8(value)}>"


def _safe_source_label(source: str) -> str:
    if scan_opsec_deep(source):
        return "<source:redacted:opsec>"
    return source


def _sanitize_core_error(err_msg: str) -> str:
    match = _CORE_STATUS_ERR_RE.fullmatch(err_msg)
    if match is not None:
        return f"{match.group(1)}: status is <redacted>, expected 'VERIFIED'"
    if scan_opsec_deep(err_msg):
        return "core catalog validation error (<redacted:opsec>)"
    return err_msg


def _exceeds_json_depth(root: Any, max_depth: int = MAX_JSON_DEPTH) -> bool:
    """Iteratively return True if nested mappings/sequences exceed `max_depth`."""
    stack: list[tuple[Any, int]] = [(root, 0)]
    while stack:
        node, depth = stack.pop()
        if depth > max_depth:
            return True
        if isinstance(node, Mapping):
            for val in node.values():
                if isinstance(val, (Mapping, list, tuple)):
                    stack.append((val, depth + 1))
        elif isinstance(node, (list, tuple)):
            for val in node:
                if isinstance(val, (Mapping, list, tuple)):
                    stack.append((val, depth + 1))
    return False


def _redacted_key_label(key: Any, idx: int) -> str:
    return f"<key[{idx}]:{_safe_hash8(key)}>"


def _format_key_names(keys: Sequence[Any]) -> list[str]:
    formatted: list[str] = []
    for idx, key in enumerate(keys):
        if isinstance(key, str) and key in _ALL_SAFE_SCHEMA_KEYS and not scan_opsec_deep(key):
            formatted.append(key)
        else:
            formatted.append(_redacted_key_label(key, idx))
    return formatted


def scan_opsec_object(obj: Any, *, path: str = "$") -> list[tuple[str, list[str]]]:
    """Recursively scan JSON-like keys and string values for OPSEC violations."""
    results: list[tuple[str, list[str]]] = []
    if isinstance(obj, str):
        hits = scan_opsec_deep(obj)
        if hits:
            results.append((path, hits))
    elif isinstance(obj, Mapping):
        for idx, (key, value) in enumerate(obj.items()):
            key_str = str(key)
            key_hits = scan_opsec_deep(key_str)
            if key_hits:
                redacted = _redacted_key_label(key_str, idx)
                results.append((f"{path}.{redacted}", key_hits))
                child_path = f"{path}.{redacted}"
            elif key_str in _ALL_SAFE_SCHEMA_KEYS:
                child_path = f"{path}.{key_str}"
            else:
                child_path = f"{path}.{_redacted_key_label(key_str, idx)}"
            results.extend(scan_opsec_object(value, path=child_path))
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            results.extend(scan_opsec_object(item, path=f"{path}[{idx}]"))
    return results


def _is_negated(text: str, start_idx: int) -> bool:
    window = text[max(0, start_idx - 40) : start_idx]
    return _NEGATION_PREFIX_RE.search(window) is not None


def _collect_claim_violations(
    text: str,
    patterns: Sequence[tuple[str, re.Pattern[str]]],
    context: str,
    violations: set[str],
) -> None:
    for code, pattern in patterns:
        for match in pattern.finditer(text):
            if not _is_negated(text, match.start()):
                violations.add(f"{context}:{code}")
                break


def check_claim_status_discipline(
    text: str,
    evidence_status: str,
    *,
    context: str = "summary",
    offline: bool | None = None,
    synthetic: bool | None = None,
    execution_mode: str | None = None,
) -> list[str]:
    """Return claim-vs-evidence violation codes when prose overclaims `evidence_status`."""
    violations: set[str] = set()
    if evidence_status == EVIDENCE_STATUS_MEASURED:
        if offline is True or execution_mode == "OFFLINE_BENCHMARK":
            _collect_claim_violations(
                text,
                (*_LIVE_HARDWARE_CLAIM_PATTERNS, *_OFFLINE_HARDWARE_VERIFIED_PATTERNS),
                context,
                violations,
            )
        return sorted(violations)

    _collect_claim_violations(text, _LIVE_MEASUREMENT_CLAIM_PATTERNS, context, violations)
    if evidence_status == EVIDENCE_STATUS_THEORETICAL:
        _collect_claim_violations(text, _THEORETICAL_RESULT_CLAIM_PATTERNS, context, violations)
    elif evidence_status == EVIDENCE_STATUS_PROTOTYPE:
        if synthetic is True or execution_mode == "SIMULATION_ONLY":
            _collect_claim_violations(text, _THEORETICAL_RESULT_CLAIM_PATTERNS, context, violations)
        elif offline is not False:
            _collect_claim_violations(
                text, _OFFLINE_HARDWARE_VERIFIED_PATTERNS, context, violations
            )
    return sorted(violations)


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for idx, (key, value) in enumerate(pairs):
        if key in obj:
            if key in _ALL_SAFE_SCHEMA_KEYS and not scan_opsec_deep(key):
                label = repr(key)
            else:
                label = _redacted_key_label(key, idx)
            raise CatalogIntegrityError(f"Duplicate JSON key rejected: {label}")
        obj[key] = value
    return obj


def _reject_non_finite_constant(token: str) -> Any:
    raise CatalogIntegrityError(f"Non-finite JSON constant rejected: {token!r}")


def parse_strict_json(text: str, *, source: str = "<string>") -> dict[str, Any]:
    """Parse JSON object rejecting duplicate keys, non-finite constants, and deep nesting."""
    safe_source = _safe_source_label(source)
    try:
        parsed = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_non_finite_constant,
        )
    except CatalogIntegrityError:
        raise
    except json.JSONDecodeError as exc:
        raise CatalogIntegrityError(
            f"Malformed JSON in {safe_source}: {exc.msg} (line {exc.lineno}, column {exc.colno})"
        ) from exc
    except RecursionError as exc:
        raise CatalogIntegrityError(
            f"Malformed JSON in {safe_source}: maximum nesting depth exceeded"
        ) from exc
    except ValueError as exc:
        raise CatalogIntegrityError(
            f"Malformed JSON in {safe_source}: {type(exc).__name__}"
        ) from exc
    if not isinstance(parsed, dict):
        raise CatalogIntegrityError(
            f"Expected JSON object root in {safe_source}, got {type(parsed).__name__}"
        )
    if _exceeds_json_depth(parsed, MAX_JSON_DEPTH):
        raise CatalogIntegrityError(
            f"Malformed JSON in {safe_source}: nesting depth exceeds maximum ({MAX_JSON_DEPTH})"
        )
    return parsed


def load_extension_manifest(path: Path) -> dict[str, Any]:
    """Load and strictly parse a versioned extension manifest JSON file."""
    safe_name = _safe_source_label(path.name)
    if not path.is_file():
        raise CatalogIntegrityError(f"Extension manifest file not found: {safe_name}")
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise CatalogIntegrityError(
            f"Unable to read extension manifest {safe_name}: {type(exc).__name__}"
        ) from exc
    return parse_strict_json(text, source=safe_name)


def compute_entry_sha256(entry: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 hex digest of an extension entry excluding `entry_sha256`."""
    body = {k: v for k, v in entry.items() if k != "entry_sha256"}
    return f50.sha256_hex(f50.canonical_json_bytes(body))


def _build_merkle_tree_from_records(
    records: Sequence[f44.ArchiveEntryRecord],
) -> tuple[f44.MerkleTree | None, str]:
    if not records:
        return None, f44.empty_tree_root().hex()
    tree = f44.MerkleTree.from_records(list(records))
    return tree, tree.root_hex


def compute_extension_merkle_root(entries: Sequence[Mapping[str, Any]]) -> str:
    """Compute RFC 6962 SHA-256 Merkle root over extension entries sorted by `idea_number`."""
    ordered = sorted(
        entries,
        key=lambda item: item["idea_number"] if _is_strict_int(item.get("idea_number")) else 0,
    )
    records: list[f44.ArchiveEntryRecord] = []
    for entry in ordered:
        body = {k: v for k, v in entry.items() if k != "entry_sha256"}
        raw = f50.canonical_json_bytes(body)
        digest = f50.sha256_hex(raw)
        short_id = str(entry.get("short_id", "unknown"))
        records.append(
            f44.build_entry_record(
                f"{EXTENSION_SUITE_ID}/{short_id}.json",
                len(raw),
                digest,
            )
        )
    _, root_hex = _build_merkle_tree_from_records(records)
    return root_hex


def _err(code: str, entry_id: str, message: str) -> IntegrityFinding:
    return IntegrityFinding(code=code, severity="ERROR", entry_id=entry_id, message=message)


def _validate_reproducibility_block(
    repro: Any,
    entry_id: str,
) -> list[IntegrityFinding]:
    findings: list[IntegrityFinding] = []
    if not isinstance(repro, Mapping):
        findings.append(
            _err("MISSING_REPRODUCIBILITY", entry_id, "reproducibility must be a mapping")
        )
        return findings
    unknown = sorted(set(repro.keys()) - _ALLOWED_REPRO_KEYS)
    if unknown:
        findings.append(
            _err(
                "UNKNOWN_REPRO_KEYS",
                entry_id,
                f"unknown reproducibility keys: {_format_key_names(unknown)}",
            )
        )
    if not _is_nonempty_str(repro.get("method")):
        findings.append(
            _err("INVALID_REPRO_METHOD", entry_id, "reproducibility.method must be non-empty str")
        )
    if not _is_nonempty_str(repro.get("command")):
        findings.append(
            _err("INVALID_REPRO_COMMAND", entry_id, "reproducibility.command must be non-empty str")
        )
    if "seed" in repro and repro["seed"] is not None and not _is_strict_int(repro["seed"]):
        findings.append(
            _err("INVALID_REPRO_SEED", entry_id, "reproducibility.seed must be an int or null")
        )
    if "python_version" in repro and not _is_nonempty_str(repro["python_version"]):
        findings.append(
            _err(
                "INVALID_PYTHON_VERSION",
                entry_id,
                "reproducibility.python_version must be non-empty str",
            )
        )
    if "commit_sha" in repro:
        sha = repro["commit_sha"]
        if not isinstance(sha, str) or _COMMIT_SHA_RE.fullmatch(sha) is None:
            findings.append(
                _err(
                    "INVALID_COMMIT_SHA",
                    entry_id,
                    "reproducibility.commit_sha must be 7-40 lowercase hex chars",
                )
            )
    if "notes" in repro and not isinstance(repro["notes"], str):
        findings.append(_err("INVALID_NOTES", entry_id, "reproducibility.notes must be a string"))
    return findings


def _validate_metrics_map(
    metrics: Any,
    entry_id: str,
    field_name: str,
) -> list[IntegrityFinding]:
    findings: list[IntegrityFinding] = []
    if not isinstance(metrics, Mapping) or len(metrics) == 0:
        findings.append(
            _err(
                "INVALID_METRICS_MAP",
                entry_id,
                f"{field_name} must be a non-empty mapping of finite scalar values",
            )
        )
        return findings
    for idx, (key, val) in enumerate(metrics.items()):
        if not _is_nonempty_str(key) or not _is_finite_scalar(val):
            findings.append(
                _err(
                    "INVALID_METRIC_VALUE",
                    entry_id,
                    f"{field_name} contains invalid key or non-finite/non-scalar value at "
                    f"{_redacted_key_label(key, idx)}",
                )
            )
    return findings


def _validate_measured_entry(
    entry: Mapping[str, Any],
    entry_id: str,
) -> list[IntegrityFinding]:
    findings: list[IntegrityFinding] = []
    exec_mode = entry.get("execution_mode")
    offline = entry.get("offline")
    synthetic = entry.get("synthetic")

    if not isinstance(exec_mode, str) or exec_mode not in MEASURED_EXECUTION_MODES:
        findings.append(
            _err(
                "STATUS_EXEC_MODE_MISMATCH",
                entry_id,
                f"MEASURED entry requires execution_mode in {sorted(MEASURED_EXECUTION_MODES)}, "
                f"got {_redact_untrusted(exec_mode, allow_safe_set=ALLOWED_EXECUTION_MODES)}",
            )
        )
    elif exec_mode == "LIVE_MEASURED" and offline is not False:
        findings.append(
            _err(
                "STATUS_OFFLINE_MISMATCH",
                entry_id,
                "LIVE_MEASURED entry requires offline=false",
            )
        )
    elif exec_mode == "OFFLINE_BENCHMARK" and offline is not True:
        findings.append(
            _err(
                "STATUS_OFFLINE_MISMATCH",
                entry_id,
                "OFFLINE_BENCHMARK entry requires offline=true",
            )
        )

    if synthetic is not False:
        findings.append(
            _err(
                "MEASURED_CANNOT_BE_SYNTHETIC",
                entry_id,
                "MEASURED entry requires explicit synthetic=false",
            )
        )

    findings.extend(_validate_reproducibility_block(entry.get("reproducibility"), entry_id))

    evidence = entry.get("evidence")
    if not isinstance(evidence, Mapping):
        findings.append(
            _err("MISSING_MEASURED_EVIDENCE", entry_id, "MEASURED entry requires evidence mapping")
        )
        return findings

    unknown = sorted(set(evidence.keys()) - _ALLOWED_MEASURED_EVIDENCE_KEYS)
    if unknown:
        findings.append(
            _err(
                "UNKNOWN_EVIDENCE_KEYS",
                entry_id,
                f"unknown MEASURED evidence keys: {_format_key_names(unknown)}",
            )
        )
    if not _is_nontrivial_sha256(evidence.get("artifact_sha256")):
        findings.append(
            _err(
                "INVALID_ARTIFACT_SHA256",
                entry_id,
                "MEASURED evidence.artifact_sha256 must be a non-trivial 64-char lowercase hex",
            )
        )
    sample_count = evidence.get("sample_count")
    if not _is_strict_int(sample_count) or sample_count < 1:
        findings.append(
            _err(
                "INVALID_SAMPLE_COUNT",
                entry_id,
                "MEASURED evidence.sample_count must be an integer >= 1",
            )
        )
    if not _is_nonempty_str(evidence.get("environment_class")):
        findings.append(
            _err(
                "INVALID_ENVIRONMENT_CLASS",
                entry_id,
                "MEASURED evidence.environment_class must be a non-empty generic string",
            )
        )
    if not _is_valid_iso_utc(evidence.get("measured_at")):
        findings.append(
            _err(
                "INVALID_MEASURED_AT",
                entry_id,
                "MEASURED evidence.measured_at must be a valid ISO-8601 UTC timestamp",
            )
        )
    findings.extend(_validate_metrics_map(evidence.get("metrics"), entry_id, "evidence.metrics"))
    if "command" in evidence and not _is_nonempty_str(evidence["command"]):
        findings.append(
            _err(
                "INVALID_EVIDENCE_COMMAND",
                entry_id,
                "MEASURED evidence.command must be a non-empty string",
            )
        )
    if "baseline_comparison" in evidence and not isinstance(evidence["baseline_comparison"], str):
        findings.append(
            _err(
                "INVALID_BASELINE_COMPARISON",
                entry_id,
                "MEASURED evidence.baseline_comparison must be a string",
            )
        )
    if "notes" in evidence and not isinstance(evidence["notes"], str):
        findings.append(_err("INVALID_NOTES", entry_id, "evidence.notes must be a string"))
    if "module_path" in evidence and not _is_safe_relative_path(evidence["module_path"]):
        findings.append(
            _err("INVALID_MODULE_PATH", entry_id, "evidence.module_path must be a safe relpath")
        )
    if "claim_verified" in evidence and evidence["claim_verified"] is not True:
        findings.append(
            _err(
                "UNVERIFIED_MEASURED_CLAIM",
                entry_id,
                "MEASURED evidence.claim_verified cannot be false/non-bool",
            )
        )
    return findings


def _validate_prototype_entry(
    entry: Mapping[str, Any],
    entry_id: str,
) -> list[IntegrityFinding]:
    findings: list[IntegrityFinding] = []
    exec_mode = entry.get("execution_mode")
    offline = entry.get("offline")
    synthetic = entry.get("synthetic")

    if not isinstance(exec_mode, str) or exec_mode not in PROTOTYPE_EXECUTION_MODES:
        findings.append(
            _err(
                "STATUS_EXEC_MODE_MISMATCH",
                entry_id,
                f"PROTOTYPE entry requires execution_mode in {sorted(PROTOTYPE_EXECUTION_MODES)}, "
                f"got {_redact_untrusted(exec_mode, allow_safe_set=ALLOWED_EXECUTION_MODES)}",
            )
        )
    if offline is not True:
        findings.append(
            _err("STATUS_OFFLINE_MISMATCH", entry_id, "PROTOTYPE entry requires offline=true")
        )
    if not isinstance(synthetic, bool):
        findings.append(
            _err("INVALID_SYNTHETIC_FLAG", entry_id, "PROTOTYPE entry requires boolean synthetic")
        )
    elif exec_mode == "SIMULATION_ONLY" and synthetic is not True:
        findings.append(
            _err(
                "SIMULATION_MUST_BE_SYNTHETIC",
                entry_id,
                "SIMULATION_ONLY PROTOTYPE entry requires synthetic=true",
            )
        )

    findings.extend(_validate_reproducibility_block(entry.get("reproducibility"), entry_id))

    evidence = entry.get("evidence")
    if not isinstance(evidence, Mapping):
        findings.append(
            _err(
                "MISSING_PROTOTYPE_EVIDENCE",
                entry_id,
                "PROTOTYPE entry requires evidence mapping",
            )
        )
        return findings

    unknown = sorted(set(evidence.keys()) - _ALLOWED_PROTOTYPE_EVIDENCE_KEYS)
    if unknown:
        findings.append(
            _err(
                "FORBIDDEN_PROTOTYPE_EVIDENCE_KEYS",
                entry_id,
                f"PROTOTYPE evidence forbids keys: {_format_key_names(unknown)}",
            )
        )
    has_module_path = "module_path" in evidence
    has_artifact_sha = "artifact_sha256" in evidence
    if not has_module_path and not has_artifact_sha:
        findings.append(
            _err(
                "MISSING_PROTOTYPE_ARTIFACT",
                entry_id,
                "PROTOTYPE evidence requires module_path and/or artifact_sha256",
            )
        )
    if has_module_path and not _is_safe_relative_path(evidence["module_path"]):
        findings.append(
            _err("INVALID_MODULE_PATH", entry_id, "evidence.module_path must be a safe relpath")
        )
    if has_artifact_sha and not _is_nontrivial_sha256(evidence["artifact_sha256"]):
        findings.append(
            _err(
                "INVALID_ARTIFACT_SHA256",
                entry_id,
                "PROTOTYPE evidence.artifact_sha256 must be a non-trivial 64-char lowercase hex",
            )
        )
    if "simulated_metrics" in evidence:
        findings.extend(
            _validate_metrics_map(
                evidence["simulated_metrics"],
                entry_id,
                "evidence.simulated_metrics",
            )
        )
    if "environment_class" in evidence and not _is_nonempty_str(evidence["environment_class"]):
        findings.append(
            _err(
                "INVALID_ENVIRONMENT_CLASS",
                entry_id,
                "PROTOTYPE evidence.environment_class must be a non-empty string",
            )
        )
    if "notes" in evidence and not isinstance(evidence["notes"], str):
        findings.append(_err("INVALID_NOTES", entry_id, "evidence.notes must be a string"))
    return findings


def _validate_theoretical_entry(
    entry: Mapping[str, Any],
    entry_id: str,
) -> list[IntegrityFinding]:
    findings: list[IntegrityFinding] = []
    if entry.get("execution_mode") != "DESIGN_ONLY":
        findings.append(
            _err(
                "STATUS_EXEC_MODE_MISMATCH",
                entry_id,
                "THEORETICAL entry requires execution_mode='DESIGN_ONLY', "
                f"got {_redact_untrusted(entry.get('execution_mode'), allow_safe_set=ALLOWED_EXECUTION_MODES)}",
            )
        )
    if entry.get("offline") is not True:
        findings.append(
            _err("STATUS_OFFLINE_MISMATCH", entry_id, "THEORETICAL entry requires offline=true")
        )
    if entry.get("synthetic") is not True:
        findings.append(
            _err(
                "THEORETICAL_MUST_BE_SYNTHETIC",
                entry_id,
                "THEORETICAL entry requires synthetic=true",
            )
        )
    assumptions = entry.get("design_assumptions")
    if (
        not isinstance(assumptions, list)
        or len(assumptions) == 0
        or not all(_is_nonempty_str(a) for a in assumptions)
    ):
        findings.append(
            _err(
                "MISSING_DESIGN_ASSUMPTIONS",
                entry_id,
                "THEORETICAL entry requires non-empty design_assumptions list of strings",
            )
        )
    if not _is_nonempty_str(entry.get("validation_plan")):
        findings.append(
            _err(
                "MISSING_VALIDATION_PLAN",
                entry_id,
                "THEORETICAL entry requires non-empty validation_plan string",
            )
        )
    if "reproducibility" in entry:
        findings.extend(_validate_reproducibility_block(entry["reproducibility"], entry_id))
    if "evidence" in entry:
        evidence = entry["evidence"]
        if not isinstance(evidence, Mapping):
            findings.append(
                _err("INVALID_EVIDENCE_TYPE", entry_id, "evidence must be a mapping if provided")
            )
        else:
            forbidden = sorted(set(evidence.keys()) - _ALLOWED_THEORETICAL_EVIDENCE_KEYS)
            if forbidden:
                findings.append(
                    _err(
                        "THEORETICAL_FORBIDS_MEASUREMENT_EVIDENCE",
                        entry_id,
                        f"THEORETICAL evidence forbids keys: {_format_key_names(forbidden)}",
                    )
                )
            if "spec_sha256" in evidence and not _is_nontrivial_sha256(evidence["spec_sha256"]):
                findings.append(
                    _err(
                        "INVALID_SPEC_SHA256",
                        entry_id,
                        "evidence.spec_sha256 must be a non-trivial 64-char lowercase hex",
                    )
                )
            if "references" in evidence:
                refs = evidence["references"]
                if not isinstance(refs, list) or not all(_is_nonempty_str(r) for r in refs):
                    findings.append(
                        _err(
                            "INVALID_REFERENCES",
                            entry_id,
                            "evidence.references must be a list of non-empty strings",
                        )
                    )
            if "notes" in evidence and not isinstance(evidence["notes"], str):
                findings.append(_err("INVALID_NOTES", entry_id, "evidence.notes must be a string"))
    return findings


def _validate_claims(
    entry: Mapping[str, Any],
    entry_id: str,
    entry_status: str,
) -> list[IntegrityFinding]:
    findings: list[IntegrityFinding] = []
    if "claims" not in entry:
        return findings
    claims = entry["claims"]
    if not isinstance(claims, list) or len(claims) == 0:
        findings.append(
            _err("INVALID_CLAIMS", entry_id, "claims must be a non-empty list when provided")
        )
        return findings

    entry_rank = EVIDENCE_STATUS_RANK.get(entry_status, -1)
    evidence = entry.get("evidence")
    metrics = evidence.get("metrics") if isinstance(evidence, Mapping) else None

    for idx, claim in enumerate(claims):
        if not isinstance(claim, Mapping):
            findings.append(
                _err("INVALID_CLAIM_ITEM", entry_id, f"claims[{idx}] must be a mapping")
            )
            continue
        unknown = sorted(set(claim.keys()) - _ALLOWED_CLAIM_KEYS)
        if unknown:
            findings.append(
                _err(
                    "UNKNOWN_CLAIM_KEYS",
                    entry_id,
                    f"claims[{idx}] unknown keys: {_format_key_names(unknown)}",
                )
            )
        statement = claim.get("statement")
        c_status = claim.get("status")
        if not _is_nonempty_str(statement):
            findings.append(
                _err("INVALID_CLAIM_STATEMENT", entry_id, f"claims[{idx}].statement must be str")
            )
            continue
        if not isinstance(c_status, str) or c_status not in EVIDENCE_STATUS_RANK:
            findings.append(
                _err(
                    "INVALID_CLAIM_STATUS",
                    entry_id,
                    f"claims[{idx}].status must be one of {list(ALLOWED_EVIDENCE_STATUSES)}",
                )
            )
            continue
        if EVIDENCE_STATUS_RANK[c_status] > entry_rank:
            findings.append(
                _err(
                    "CLAIM_STATUS_ESCALATION",
                    entry_id,
                    f"claims[{idx}] status {c_status!r} exceeds entry status {entry_status!r}",
                )
            )
        if "evidence_ref" in claim and not _is_nonempty_str(claim["evidence_ref"]):
            findings.append(
                _err(
                    "INVALID_CLAIM_EVIDENCE_REF",
                    entry_id,
                    f"claims[{idx}].evidence_ref must be a non-empty string",
                )
            )
        if c_status == EVIDENCE_STATUS_MEASURED:
            ref = claim.get("evidence_ref")
            valid_ref = False
            if isinstance(ref, str):
                if ref == "evidence.artifact_sha256" and isinstance(evidence, Mapping):
                    valid_ref = _is_nontrivial_sha256(evidence.get("artifact_sha256"))
                elif ref.startswith("evidence.metrics.") and isinstance(metrics, Mapping):
                    metric_key = ref.split("evidence.metrics.", 1)[1]
                    valid_ref = metric_key in metrics
            if not valid_ref:
                findings.append(
                    _err(
                        "UNRESOLVED_CLAIM_EVIDENCE_REF",
                        entry_id,
                        f"claims[{idx}] MEASURED claim requires resolvable evidence_ref",
                    )
                )
        offline_flag = entry.get("offline") if isinstance(entry.get("offline"), bool) else None
        synthetic_flag = (
            entry.get("synthetic") if isinstance(entry.get("synthetic"), bool) else None
        )
        exec_mode_val = (
            entry.get("execution_mode") if isinstance(entry.get("execution_mode"), str) else None
        )
        for violation in check_claim_status_discipline(
            statement,
            c_status,
            context=f"claims[{idx}]",
            offline=offline_flag,
            synthetic=synthetic_flag,
            execution_mode=exec_mode_val,
        ):
            findings.append(_err("CLAIM_TEXT_OVERCLAIM", entry_id, violation))
    return findings


def validate_extension_manifest(
    manifest: Mapping[str, Any],
    *,
    core_ids: frozenset[str] = frozenset(),
    require_complete: bool = False,
) -> tuple[list[EntryVerificationRecord], list[IntegrityFinding], str]:
    """Validate a `boylenet.frontier.extension.v1` manifest for Frontier `#51`-`#58`."""
    findings: list[IntegrityFinding] = []
    records: list[EntryVerificationRecord] = []

    if _exceeds_json_depth(manifest, MAX_JSON_DEPTH):
        findings.append(
            _err(
                "INVALID_NESTING_DEPTH",
                EXTENSION_SUITE_ID,
                f"extension manifest nesting depth exceeds maximum ({MAX_JSON_DEPTH})",
            )
        )
        return [], findings, f44.empty_tree_root().hex()

    unknown_top = sorted(set(manifest.keys()) - _ALLOWED_MANIFEST_KEYS)
    if unknown_top:
        findings.append(
            _err(
                "UNKNOWN_MANIFEST_KEYS",
                EXTENSION_SUITE_ID,
                f"unknown extension manifest keys: {_format_key_names(unknown_top)}",
            )
        )

    schema_ver = manifest.get("schema_version")
    if not isinstance(schema_ver, str) or schema_ver not in SUPPORTED_EXTENSION_SCHEMA_VERSIONS:
        findings.append(
            _err(
                "UNSUPPORTED_EXTENSION_SCHEMA",
                EXTENSION_SUITE_ID,
                f"schema_version must be one of {sorted(SUPPORTED_EXTENSION_SCHEMA_VERSIONS)}, "
                f"got {_redact_untrusted(schema_ver, allow_safe_set=SUPPORTED_EXTENSION_SCHEMA_VERSIONS)}",
            )
        )

    if "catalog_name" in manifest and not _is_nonempty_str(manifest["catalog_name"]):
        findings.append(
            _err(
                "INVALID_CATALOG_NAME",
                EXTENSION_SUITE_ID,
                "catalog_name must be a non-empty string",
            )
        )

    if "extension_range" in manifest and manifest["extension_range"] != [
        EXTENSION_IDEA_MIN,
        EXTENSION_IDEA_MAX,
    ]:
        findings.append(
            _err(
                "INVALID_EXTENSION_RANGE",
                EXTENSION_SUITE_ID,
                f"extension_range must be [{EXTENSION_IDEA_MIN}, {EXTENSION_IDEA_MAX}]",
            )
        )

    if "notes" in manifest and not isinstance(manifest["notes"], str):
        findings.append(
            _err("INVALID_NOTES", EXTENSION_SUITE_ID, "manifest notes must be a string")
        )

    raw_entries = manifest.get("entries")
    if not isinstance(raw_entries, list):
        findings.append(
            _err("INVALID_ENTRIES_LIST", EXTENSION_SUITE_ID, "entries must be a JSON list")
        )
        return [], findings, f44.empty_tree_root().hex()

    # Check manifest-level OPSEC (excluding entries scanned individually below).
    top_only = {k: v for k, v in manifest.items() if k != "entries"}
    for loc, codes in scan_opsec_object(top_only, path="$"):
        findings.append(_err("OPSEC_LEAK", EXTENSION_SUITE_ID, f"OPSEC finding at {loc}: {codes}"))

    seen_short_ids: set[str] = set()
    seen_module_ids: set[str] = set()
    seen_idea_nums: set[int] = set()
    ordered_nums: list[int] = []
    valid_json_entries: list[dict[str, Any]] = []
    entry_depends: list[tuple[str, list[str]]] = []

    for idx, raw_entry in enumerate(raw_entries):
        fallback_id = f"ext[{idx}]"
        if not isinstance(raw_entry, Mapping):
            findings.append(
                _err("INVALID_ENTRY_TYPE", fallback_id, f"entries[{idx}] must be an object")
            )
            continue

        entry = dict(raw_entry)
        short_id = entry.get("short_id")
        entry_id = (
            short_id
            if isinstance(short_id, str) and _EXT_SHORT_ID_RE.fullmatch(short_id) is not None
            else fallback_id
        )
        entry_findings: list[IntegrityFinding] = []
        id_ok = True
        status_ok = True
        opsec_ok = True

        unknown_keys = sorted(set(entry.keys()) - _ALLOWED_ENTRY_KEYS)
        if unknown_keys:
            entry_findings.append(
                _err(
                    "UNKNOWN_ENTRY_KEYS",
                    entry_id,
                    f"unknown entry keys: {_format_key_names(unknown_keys)}",
                )
            )

        # 1. Deterministic IDs
        idea_num = entry.get("idea_number")
        module_id = entry.get("module_id")
        if not _is_strict_int(idea_num) or not (
            EXTENSION_IDEA_MIN <= idea_num <= EXTENSION_IDEA_MAX
        ):
            id_ok = False
            entry_findings.append(
                _err(
                    "INVALID_IDEA_NUMBER",
                    entry_id,
                    f"idea_number must be int in {EXTENSION_IDEA_MIN}..{EXTENSION_IDEA_MAX}",
                )
            )
            expected_short = ""
        else:
            expected_short = f"f{idea_num:02d}"
            ordered_nums.append(idea_num)
            if idea_num in seen_idea_nums:
                id_ok = False
                entry_findings.append(
                    _err("DUPLICATE_IDEA_NUMBER", entry_id, f"duplicate idea_number: {idea_num}")
                )
            seen_idea_nums.add(idea_num)

        if (
            not isinstance(short_id, str)
            or _EXT_SHORT_ID_RE.fullmatch(short_id) is None
            or (expected_short and short_id != expected_short)
        ):
            id_ok = False
            entry_findings.append(
                _err(
                    "INVALID_SHORT_ID",
                    entry_id,
                    f"short_id must match {expected_short or 'f51..f58'!r}, "
                    f"got {_redact_untrusted(short_id)}",
                )
            )
        else:
            if short_id in seen_short_ids or short_id in core_ids:
                id_ok = False
                entry_findings.append(
                    _err("DUPLICATE_OR_COLLIDING_ID", entry_id, f"colliding short_id: {short_id}")
                )
            seen_short_ids.add(short_id)

        if (
            not isinstance(module_id, str)
            or _EXT_MODULE_ID_RE.fullmatch(module_id) is None
            or (expected_short and not module_id.startswith(f"{expected_short}_"))
        ):
            id_ok = False
            entry_findings.append(
                _err(
                    "INVALID_MODULE_ID",
                    entry_id,
                    f"module_id must match '{expected_short or 'f5N'}_<slug>', "
                    f"got {_redact_untrusted(module_id)}",
                )
            )
        else:
            if module_id in seen_module_ids or module_id in core_ids:
                id_ok = False
                module_label = (
                    module_id if not scan_opsec_deep(module_id) else _redact_untrusted(module_id)
                )
                entry_findings.append(
                    _err(
                        "DUPLICATE_OR_COLLIDING_ID",
                        entry_id,
                        f"colliding module_id: {module_label}",
                    )
                )
            seen_module_ids.add(module_id)

        for text_field in ("name", "category", "summary"):
            if not _is_nonempty_str(entry.get(text_field)):
                entry_findings.append(
                    _err(
                        "INVALID_REQUIRED_FIELD",
                        entry_id,
                        f"{text_field} must be a non-empty string",
                    )
                )

        if "spec_sha256" in entry and not _is_nontrivial_sha256(entry["spec_sha256"]):
            entry_findings.append(
                _err(
                    "INVALID_SPEC_SHA256",
                    entry_id,
                    "spec_sha256 must be a non-trivial 64-char lowercase hex digest",
                )
            )

        if "tags" in entry:
            tags = entry["tags"]
            if not isinstance(tags, list) or not all(_is_nonempty_str(t) for t in tags):
                entry_findings.append(
                    _err("INVALID_TAGS", entry_id, "tags must be a list of non-empty strings")
                )

        if "depends_on" in entry:
            deps = entry["depends_on"]
            if not isinstance(deps, list) or not all(
                isinstance(d, str) and _ANY_SHORT_ID_RE.fullmatch(d) is not None for d in deps
            ):
                entry_findings.append(
                    _err(
                        "INVALID_DEPENDS_ON",
                        entry_id,
                        "depends_on must list valid short IDs (f01..f58)",
                    )
                )
            else:
                entry_depends.append((entry_id, list(deps)))

        if "notes" in entry and not isinstance(entry["notes"], str):
            entry_findings.append(_err("INVALID_NOTES", entry_id, "notes must be a string"))

        # Deterministic canonical SHA-256 verification
        try:
            computed_sha = compute_entry_sha256(entry)
            valid_json_entries.append(entry)
        except (f50.FrontierCatalogError, RecursionError):
            computed_sha = ""
            id_ok = False
            entry_findings.append(
                _err(
                    "NON_CANONICAL_ENTRY_JSON",
                    entry_id,
                    "entry is not canonical RFC 8259 JSON "
                    "(non-finite float, non-string key, or unsupported type)",
                )
            )

        if "entry_sha256" in entry:
            declared_sha = entry["entry_sha256"]
            if not isinstance(declared_sha, str) or declared_sha != computed_sha:
                id_ok = False
                entry_findings.append(
                    _err(
                        "ENTRY_SHA256_MISMATCH",
                        entry_id,
                        "declared entry_sha256 does not match canonical entry digest",
                    )
                )

        # 2. Claim-vs-evidence status discipline
        raw_ev_status = entry.get("evidence_status")
        ev_status = raw_ev_status if isinstance(raw_ev_status, str) else ""
        if not isinstance(raw_ev_status, str) or ev_status not in ALLOWED_EVIDENCE_STATUSES:
            status_ok = False
            entry_findings.append(
                _err(
                    "INVALID_EVIDENCE_STATUS",
                    entry_id,
                    f"evidence_status must be one of {list(ALLOWED_EVIDENCE_STATUSES)}, "
                    f"got {_redact_untrusted(raw_ev_status)}",
                )
            )
        else:
            tier_findings: list[IntegrityFinding]
            if ev_status == EVIDENCE_STATUS_MEASURED:
                tier_findings = _validate_measured_entry(entry, entry_id)
            elif ev_status == EVIDENCE_STATUS_PROTOTYPE:
                tier_findings = _validate_prototype_entry(entry, entry_id)
            else:
                tier_findings = _validate_theoretical_entry(entry, entry_id)

            if ev_status != EVIDENCE_STATUS_THEORETICAL:
                if "design_assumptions" in entry:
                    assumptions = entry["design_assumptions"]
                    if (
                        not isinstance(assumptions, list)
                        or len(assumptions) == 0
                        or not all(_is_nonempty_str(a) for a in assumptions)
                    ):
                        tier_findings.append(
                            _err(
                                "INVALID_DESIGN_ASSUMPTIONS",
                                entry_id,
                                "design_assumptions must be a non-empty list of non-empty strings",
                            )
                        )
                if "validation_plan" in entry and not _is_nonempty_str(entry["validation_plan"]):
                    tier_findings.append(
                        _err(
                            "INVALID_VALIDATION_PLAN",
                            entry_id,
                            "validation_plan must be a non-empty string",
                        )
                    )

            offline_flag = entry.get("offline") if isinstance(entry.get("offline"), bool) else None
            synthetic_flag = (
                entry.get("synthetic") if isinstance(entry.get("synthetic"), bool) else None
            )
            exec_mode_val = (
                entry.get("execution_mode")
                if isinstance(entry.get("execution_mode"), str)
                else None
            )
            prose_fields: list[tuple[str, str]] = []
            for field_name in ("name", "summary", "notes", "validation_plan"):
                val = entry.get(field_name)
                if isinstance(val, str):
                    prose_fields.append((field_name, val))
            raw_assumptions = entry.get("design_assumptions")
            if isinstance(raw_assumptions, list):
                for a_idx, item in enumerate(raw_assumptions):
                    if isinstance(item, str):
                        prose_fields.append((f"design_assumptions[{a_idx}]", item))
            evidence_obj = entry.get("evidence")
            if isinstance(evidence_obj, Mapping) and isinstance(evidence_obj.get("notes"), str):
                prose_fields.append(("evidence.notes", evidence_obj["notes"]))

            for field_name, val in prose_fields:
                for code in check_claim_status_discipline(
                    val,
                    ev_status,
                    context=field_name,
                    offline=offline_flag,
                    synthetic=synthetic_flag,
                    execution_mode=exec_mode_val,
                ):
                    tier_findings.append(_err("CLAIM_TEXT_OVERCLAIM", entry_id, code))

            tier_findings.extend(_validate_claims(entry, entry_id, ev_status))
            if tier_findings:
                status_ok = False
                entry_findings.extend(tier_findings)

        # 3. Recursive OPSEC check (never echoes secret values)
        for loc, codes in scan_opsec_object(entry, path=f"$.entries[{idx}]"):
            opsec_ok = False
            entry_findings.append(_err("OPSEC_LEAK", entry_id, f"OPSEC finding at {loc}: {codes}"))

        safe_short_id = (
            short_id
            if isinstance(short_id, str)
            and _EXT_SHORT_ID_RE.fullmatch(short_id) is not None
            and not scan_opsec_deep(short_id)
            else fallback_id
        )
        if (
            isinstance(module_id, str)
            and _EXT_MODULE_ID_RE.fullmatch(module_id) is not None
            and not scan_opsec_deep(module_id)
        ):
            safe_module_id = module_id
        elif "module_id" not in entry or module_id is None:
            safe_module_id = ""
        else:
            safe_module_id = _redact_untrusted(module_id)

        if isinstance(raw_ev_status, str) and raw_ev_status in ALLOWED_EVIDENCE_STATUSES:
            safe_declared_status = raw_ev_status
        elif "evidence_status" not in entry or raw_ev_status is None:
            safe_declared_status = ""
        else:
            safe_declared_status = _redact_untrusted(raw_ev_status)

        raw_exec_mode = entry.get("execution_mode")
        if isinstance(raw_exec_mode, str) and raw_exec_mode in ALLOWED_EXECUTION_MODES:
            safe_exec_mode = raw_exec_mode
        elif "execution_mode" not in entry or raw_exec_mode is None:
            safe_exec_mode = ""
        else:
            safe_exec_mode = _redact_untrusted(raw_exec_mode)

        findings.extend(entry_findings)
        records.append(
            EntryVerificationRecord(
                short_id=safe_short_id,
                module_id=safe_module_id,
                idea_number=idea_num if _is_strict_int(idea_num) else -1,
                origin="extension",
                suite_id=EXTENSION_SUITE_ID,
                declared_status=safe_declared_status,
                evidence_status=ev_status if ev_status in ALLOWED_EVIDENCE_STATUSES else "INVALID",
                evidence_tier=(
                    f"EXTENSION_{ev_status}"
                    if ev_status in ALLOWED_EVIDENCE_STATUSES
                    else "INVALID"
                ),
                execution_mode=safe_exec_mode,
                canonical_entry_sha256=computed_sha,
                deterministic_id_ok=id_ok,
                status_discipline_ok=status_ok,
                opsec_clean=opsec_ok,
                reproducible_ok=None,
                findings=tuple(entry_findings),
            )
        )

    # Check canonical ascending order and optional full 51..58 completeness
    if ordered_nums != sorted(ordered_nums):
        findings.append(
            _err(
                "NON_CANONICAL_ORDER",
                EXTENSION_SUITE_ID,
                f"extension entries must be sorted by idea_number, got {ordered_nums}",
            )
        )
    if require_complete and sorted(seen_idea_nums) != list(
        range(EXTENSION_IDEA_MIN, EXTENSION_IDEA_MAX + 1)
    ):
        findings.append(
            _err(
                "INCOMPLETE_EXTENSION_RANGE",
                EXTENSION_SUITE_ID,
                f"expected complete extension range {EXTENSION_IDEA_MIN}..{EXTENSION_IDEA_MAX}, "
                f"got {sorted(seen_idea_nums)}",
            )
        )

    # Validate depends_on targets against combined core + extension IDs
    known_short_ids = set(core_ids) | seen_short_ids
    for entry_id, deps in entry_depends:
        for dep in deps:
            if dep == entry_id:
                findings.append(
                    _err("SELF_DEPENDENCY", entry_id, f"{entry_id} cannot depend on itself")
                )
            elif dep not in known_short_ids:
                findings.append(
                    _err(
                        "DANGLING_DEPENDENCY",
                        entry_id,
                        f"depends_on references unknown ID {dep!r}",
                    )
                )

    # Verify optional manifest-level Merkle root and manifest_sha256
    ext_root = compute_extension_merkle_root(valid_json_entries)
    if "merkle_engine" in manifest and manifest["merkle_engine"] != MERKLE_ENGINE_RFC6962:
        findings.append(
            _err(
                "UNSUPPORTED_MERKLE_ENGINE",
                EXTENSION_SUITE_ID,
                f"merkle_engine must be {MERKLE_ENGINE_RFC6962!r}",
            )
        )
    if "merkle_root" in manifest:
        declared_root = manifest["merkle_root"]
        if not isinstance(declared_root, str) or declared_root != ext_root:
            findings.append(
                _err(
                    "EXTENSION_MERKLE_MISMATCH",
                    EXTENSION_SUITE_ID,
                    "manifest merkle_root does not match recomputed RFC 6962 root",
                )
            )
    if "manifest_sha256" in manifest:
        body = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
        try:
            expected_manifest_sha = f50.sha256_hex(f50.canonical_json_bytes(body))
        except (f50.FrontierCatalogError, RecursionError):
            findings.append(
                _err(
                    "NON_CANONICAL_MANIFEST_JSON",
                    EXTENSION_SUITE_ID,
                    "manifest is not canonical RFC 8259 JSON "
                    "(non-finite float, non-string key, or unsupported type)",
                )
            )
        else:
            if (
                not isinstance(manifest["manifest_sha256"], str)
                or manifest["manifest_sha256"] != expected_manifest_sha
            ):
                findings.append(
                    _err(
                        "MANIFEST_SHA256_MISMATCH",
                        EXTENSION_SUITE_ID,
                        "manifest_sha256 does not match canonical manifest digest",
                    )
                )

    return records, findings, ext_root


def scan_repo_opsec(repo_root: Path = REPO_ROOT) -> list[IntegrityFinding]:
    """Scan repository text files for OPSEC leakage without echoing matched content."""
    findings: list[IntegrityFinding] = []
    for path in sorted(repo_root.rglob("*")):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(repo_root).parts
        if any(part in _SKIP_REPO_DIRS or part.endswith(".egg-info") for part in rel_parts):
            continue
        if path.suffix.lower() not in _TEXT_REPO_SUFFIXES and path.name not in {
            "LICENSE",
            "NOTICE",
            ".gitignore",
        }:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        hits = scan_opsec_deep(text)
        if hits:
            rel_path = path.relative_to(repo_root).as_posix()
            safe_rel = _safe_source_label(rel_path)
            findings.append(
                _err("REPO_OPSEC_LEAK", safe_rel, f"OPSEC findings in {safe_rel}: {hits}")
            )
    return findings


def _load_and_validate_custom_core(
    repo_root: Path,
    *,
    check_reproducibility: bool,
) -> tuple[
    tuple[f50.CatalogModule, ...],
    f50.CatalogValidationReport | None,
    dict[str, Any] | None,
    list[IntegrityFinding],
]:
    """Discover, validate, and optionally execute core modules from a custom `repo_root`."""
    findings: list[IntegrityFinding] = []
    if not repo_root.is_dir():
        findings.append(
            _err("CORE_REPO_ROOT_MISSING", "core_catalog", "repo_root directory does not exist")
        )
        return (), None, None, findings

    suite_ids = {spec.suite_id for spec in f50.SUITE_SPECS}
    missing_suites = [
        spec.suite_id for spec in f50.SUITE_SPECS if not (repo_root / spec.suite_id).is_dir()
    ]
    if missing_suites:
        for suite_id in missing_suites:
            findings.append(
                _err(
                    "CORE_SUITE_MISSING",
                    suite_id,
                    f"suite directory missing under repo_root: {suite_id}",
                )
            )
        return (), None, None, findings

    orig_sys_path = list(sys.path)
    saved_modules: dict[str, Any] = {
        name: mod
        for name, mod in sys.modules.items()
        if name in suite_ids or any(name.startswith(f"{sid}.") for sid in suite_ids)
    }
    for name in saved_modules:
        del sys.modules[name]
    sys.path[:] = [str(repo_root), *[p for p in orig_sys_path if p != str(repo_root)]]
    importlib.invalidate_caches()

    try:
        discovered: list[f50.CatalogModule] = []
        for spec in f50.SUITE_SPECS:
            suite_dir = repo_root / spec.suite_id
            if not (suite_dir / "__init__.py").is_file():
                findings.append(
                    _err(
                        "CORE_SUITE_MISSING",
                        spec.suite_id,
                        f"suite package missing __init__.py: {spec.suite_id}",
                    )
                )
                continue
            try:
                pkg = importlib.import_module(spec.suite_id)
                pkg_file = getattr(pkg, "__file__", None)
                if pkg_file is None or not Path(pkg_file).resolve().is_relative_to(repo_root):
                    findings.append(
                        _err(
                            "CORE_SUITE_PATH_MISMATCH",
                            spec.suite_id,
                            f"suite package {spec.suite_id!r} did not resolve under repo_root",
                        )
                    )
                    continue
                pkg_paths = getattr(pkg, "__path__", None)
                if not pkg_paths:
                    findings.append(
                        _err(
                            "CORE_SUITE_MISSING",
                            spec.suite_id,
                            f"suite package {spec.suite_id!r} has no __path__",
                        )
                    )
                    continue
                mod_names = sorted(
                    info.name
                    for info in pkgutil.iter_modules(pkg_paths)
                    if not info.ispkg and f50._MOD_NAME_RE.fullmatch(info.name)
                )
                if spec.suite_id != "boylenet_frontier":
                    reg_mod = importlib.import_module(f"{spec.suite_id}.suite_registry")
                    reg_file = getattr(reg_mod, "__file__", None)
                    if reg_file is None or not Path(reg_file).resolve().is_relative_to(repo_root):
                        findings.append(
                            _err(
                                "CORE_SUITE_PATH_MISMATCH",
                                spec.suite_id,
                                f"suite_registry for {spec.suite_id!r} did not resolve under repo_root",
                            )
                        )
                        continue
                    reg_names = sorted(m.__name__.rsplit(".", 1)[-1] for m in reg_mod.MODULES)
                    if reg_names != mod_names:
                        findings.append(
                            _err(
                                "CORE_CATALOG_DISCOVERY",
                                spec.suite_id,
                                f"discovery mismatch in {spec.suite_id}: "
                                f"pkgutil={mod_names} vs registry={reg_names}",
                            )
                        )
                        continue

                for mod_stem in mod_names:
                    import_path = f"{spec.suite_id}.{mod_stem}"
                    mod = importlib.import_module(import_path)
                    mod_file = getattr(mod, "__file__", None)
                    if mod_file is None or not Path(mod_file).resolve().is_relative_to(repo_root):
                        findings.append(
                            _err(
                                "CORE_SUITE_PATH_MISMATCH",
                                spec.suite_id,
                                f"module {import_path!r} did not resolve under repo_root",
                            )
                        )
                        continue
                    meta = getattr(mod, "MODULE_META", None)
                    if not isinstance(meta, Mapping):
                        findings.append(
                            _err(
                                "CORE_CATALOG_DISCOVERY",
                                spec.suite_id,
                                f"missing MODULE_META mapping on {import_path}",
                            )
                        )
                        continue
                    idea_num = f50._extract_idea_number(mod_stem, meta)
                    short_id = f"f{idea_num:02d}"
                    discovered.append(
                        f50.CatalogModule(
                            short_id=short_id,
                            module_id=str(meta.get("id", "")),
                            idea_number=idea_num,
                            suite_id=spec.suite_id,
                            suite_title=spec.title,
                            import_path=import_path,
                            rel_path=f"{spec.suite_id}/{mod_stem}.py",
                            name=str(meta.get("name", "")),
                            category=str(meta.get("category", "")),
                            summary=str(meta.get("summary", "")),
                            status=str(meta.get("status", "")),
                            execution_label=spec.execution_label,
                            module=mod,
                        )
                    )
            except Exception as exc:
                findings.append(
                    _err(
                        "CORE_CATALOG_DISCOVERY",
                        spec.suite_id,
                        f"failed loading suite from repo_root ({type(exc).__name__})",
                    )
                )

        discovered.sort(key=lambda item: item.idea_number)
        modules = tuple(discovered)
        validation = f50.validate_catalog(modules)
        run1: dict[str, Any] | None = None
        if check_reproducibility:
            if not validation.valid or findings:
                findings.append(
                    _err(
                        "CORE_REPRODUCIBILITY_FAILURE",
                        "core_catalog",
                        "cannot verify reproducibility on invalid core catalog",
                    )
                )
            else:
                try:
                    rows1, tree1, proofs1, failed1 = f50._execute_entries(
                        modules, include_outputs=True
                    )
                    rows2, tree2, proofs2, failed2 = f50._execute_entries(
                        modules, include_outputs=False
                    )
                    determinism_ok = (
                        proofs1 == CORE_EXPECTED_COUNT
                        and proofs2 == CORE_EXPECTED_COUNT
                        and failed1 == 0
                        and failed2 == 0
                        and tree1.root_hex == tree2.root_hex
                        and all(
                            r1["output_sha256"] == r2["output_sha256"]
                            for r1, r2 in zip(rows1, rows2, strict=True)
                        )
                    )
                    run1 = {"modules": rows1, "determinism_verified": determinism_ok}
                except Exception as exc:
                    findings.append(
                        _err(
                            "CORE_REPRODUCIBILITY_FAILURE",
                            "core_catalog",
                            f"core reproducibility execution failed ({type(exc).__name__})",
                        )
                    )
        return modules, validation, run1, findings
    finally:
        for name in list(sys.modules.keys()):
            if name in suite_ids or any(name.startswith(f"{sid}.") for sid in suite_ids):
                del sys.modules[name]
        sys.modules.update(saved_modules)
        sys.path[:] = orig_sys_path
        importlib.invalidate_caches()


def _verify_core_catalog(
    *,
    repo_root: Path = REPO_ROOT,
    check_reproducibility: bool,
) -> tuple[
    list[EntryVerificationRecord],
    list[IntegrityFinding],
    list[f44.ArchiveEntryRecord],
    bool,
    bool,
    bool | None,
]:
    findings: list[IntegrityFinding] = []
    records: list[EntryVerificationRecord] = []
    merkle_records: list[f44.ArchiveEntryRecord] = []

    resolved_root = repo_root.resolve()
    repro_by_id: dict[str, tuple[bool, str, int, bool]] = {}
    repro_verified: bool | None = None
    custom_run1: dict[str, Any] | None = None

    if resolved_root == REPO_ROOT.resolve():
        try:
            modules = f50.discover_modules()
        except Exception as exc:
            findings.append(
                _err(
                    "CORE_CATALOG_DISCOVERY",
                    "core_catalog",
                    f"failed discovering core catalog ({type(exc).__name__})",
                )
            )
            return (
                [],
                findings,
                [],
                False,
                False,
                False if check_reproducibility else None,
            )
        validation = f50.validate_catalog(modules)
        for err_msg in validation.errors:
            findings.append(
                _err("CORE_CATALOG_VALIDATION", "core_catalog", _sanitize_core_error(err_msg))
            )
    else:
        modules, maybe_validation, custom_run1, load_findings = _load_and_validate_custom_core(
            resolved_root, check_reproducibility=check_reproducibility
        )
        findings.extend(load_findings)
        if maybe_validation is None:
            return (
                [],
                findings,
                [],
                False,
                False,
                False if check_reproducibility else None,
            )
        validation = maybe_validation
        for err_msg in validation.errors:
            findings.append(
                _err("CORE_CATALOG_VALIDATION", "core_catalog", _sanitize_core_error(err_msg))
            )

    core_ast_by_path = {res.rel_path: res for res in validation.ast_results}

    if check_reproducibility:
        repro_verified = True
        try:
            if resolved_root == REPO_ROOT.resolve():
                run1 = f50.run_all_50(include_outputs=True, verify_determinism=True)
            elif custom_run1 is not None:
                run1 = custom_run1
            else:
                run1 = None
                repro_verified = False

            if run1 is not None:
                for row in run1["modules"]:
                    out_text = f50.canonical_json_bytes(row["output"]).decode("utf-8")
                    opsec_hits = scan_opsec_deep(out_text)
                    if opsec_hits:
                        repro_verified = False
                        findings.append(
                            _err(
                                "OPSEC_LEAK",
                                row["short_id"],
                                f"OPSEC finding in demo output: {opsec_hits}",
                            )
                        )
                    repro_by_id[row["short_id"]] = (
                        bool(row["inclusion_proof_verified"]),
                        str(row["output_sha256"]),
                        int(row["output_bytes"]),
                        len(opsec_hits) == 0,
                    )
                if run1.get("determinism_verified") is not True:
                    repro_verified = False
        except Exception as exc:
            repro_verified = False
            findings.append(
                _err(
                    "CORE_REPRODUCIBILITY_FAILURE",
                    "core_catalog",
                    f"core reproducibility execution failed ({type(exc).__name__})",
                )
            )

    seen_short: set[str] = set()
    seen_mod: set[str] = set()
    for mod in modules:
        entry_findings: list[IntegrityFinding] = []
        meta = getattr(mod.module, "MODULE_META", None)
        safe_short_id = (
            mod.short_id
            if _ANY_SHORT_ID_RE.fullmatch(mod.short_id) is not None
            and not scan_opsec_deep(mod.short_id)
            else _redact_untrusted(mod.short_id)
        )
        core_id_canonical = (mod.short_id == "f50" and mod.module_id == "f50") or (
            _CORE_MODULE_ID_RE.fullmatch(mod.module_id) is not None
            and mod.module_id.startswith(f"{mod.short_id}_")
        )
        safe_module_id = (
            mod.module_id
            if core_id_canonical and not scan_opsec_deep(mod.module_id)
            else _redact_untrusted(mod.module_id)
        )
        id_ok = (
            mod.short_id not in seen_short
            and mod.module_id not in seen_mod
            and _ANY_SHORT_ID_RE.fullmatch(mod.short_id) is not None
            and f"f{mod.idea_number:02d}" == mod.short_id
        )
        seen_short.add(mod.short_id)
        seen_mod.add(mod.module_id)
        if not id_ok:
            entry_findings.append(
                _err("CORE_INVALID_ID", safe_short_id, "core module ID uniqueness/format failed")
            )
        if not core_id_canonical:
            id_ok = False
            entry_findings.append(
                _err(
                    "CORE_INVALID_MODULE_ID",
                    safe_short_id,
                    f"core module ID must be canonical, got {safe_module_id}",
                )
            )

        status_ok = True
        declared_status = ""
        if not isinstance(meta, Mapping):
            status_ok = False
            entry_findings.append(
                _err("CORE_MISSING_META", safe_short_id, "missing MODULE_META mapping")
            )
        else:
            raw_core_status = meta.get("status")
            core_status_str = raw_core_status if isinstance(raw_core_status, str) else ""
            if core_status_str == CORE_LEGACY_STATUS:
                declared_status = CORE_LEGACY_STATUS
            elif "status" not in meta or raw_core_status is None:
                declared_status = ""
            else:
                declared_status = _redact_untrusted(raw_core_status)
            if not isinstance(raw_core_status, str) or core_status_str != CORE_LEGACY_STATUS:
                status_ok = False
                entry_findings.append(
                    _err(
                        "CORE_STATUS_DISCIPLINE",
                        safe_short_id,
                        f"core MODULE_META['status'] must be {CORE_LEGACY_STATUS!r}, "
                        f"got {_redact_untrusted(raw_core_status, allow_safe_set=frozenset({CORE_LEGACY_STATUS, *ALLOWED_EVIDENCE_STATUSES}))}",
                    )
                )
            if "offline" in meta and meta["offline"] is not True:
                status_ok = False
                entry_findings.append(
                    _err("CORE_OFFLINE_FLAG", safe_short_id, "core MODULE_META['offline'] != True")
                )
            if "mode" in meta and (
                not isinstance(meta["mode"], str)
                or meta["mode"] not in CORE_ALLOWED_EXECUTION_LABELS
            ):
                status_ok = False
                entry_findings.append(
                    _err(
                        "CORE_EXECUTION_MODE",
                        safe_short_id,
                        "core MODULE_META['mode'] must be offline/simulation, "
                        f"got {_redact_untrusted(meta['mode'], allow_safe_set=CORE_ALLOWED_EXECUTION_LABELS)}",
                    )
                )

        if mod.execution_label not in CORE_ALLOWED_EXECUTION_LABELS:
            status_ok = False
            entry_findings.append(
                _err(
                    "CORE_EXECUTION_LABEL",
                    safe_short_id,
                    "core execution_label must be offline/simulation, "
                    f"got {_redact_untrusted(mod.execution_label, allow_safe_set=CORE_ALLOWED_EXECUTION_LABELS)}",
                )
            )

        for field_name, text_val in (("name", mod.name), ("summary", mod.summary)):
            for code in check_claim_status_discipline(
                text_val,
                EVIDENCE_STATUS_PROTOTYPE,
                context=field_name,
                offline=True,
                synthetic=True,
                execution_mode=mod.execution_label,
            ):
                status_ok = False
                entry_findings.append(_err("CLAIM_TEXT_OVERCLAIM", safe_short_id, code))

        ast_res = core_ast_by_path.get(mod.rel_path)
        if ast_res is not None and not ast_res.compliant:
            entry_findings.append(
                _err(
                    "CORE_NON_STDLIB_IMPORT",
                    safe_short_id,
                    f"disallowed imports: {list(ast_res.disallowed_imports)}",
                )
            )

        meta_blob = f"{mod.module_id} {mod.name} {mod.category} {mod.summary} {mod.rel_path}"
        opsec_hits = scan_opsec_deep(meta_blob)
        opsec_ok = len(opsec_hits) == 0
        if not opsec_ok:
            entry_findings.append(
                _err("OPSEC_LEAK", safe_short_id, f"OPSEC finding in metadata: {opsec_hits}")
            )

        descriptor_bytes = f50.canonical_json_bytes(mod.to_dict())
        descriptor_sha = f50.sha256_hex(descriptor_bytes)
        if mod.short_id in repro_by_id:
            proof_ok, out_sha, out_bytes, out_opsec_ok = repro_by_id[mod.short_id]
            entry_repro_ok: bool | None = proof_ok
            opsec_ok = opsec_ok and out_opsec_ok
            merkle_records.append(
                f44.build_entry_record(
                    f"{mod.suite_id}/{mod.short_id}.json",
                    out_bytes,
                    out_sha,
                )
            )
        else:
            entry_repro_ok = None
            merkle_records.append(
                f44.build_entry_record(
                    mod.rel_path,
                    len(descriptor_bytes),
                    descriptor_sha,
                )
            )

        findings.extend(entry_findings)
        records.append(
            EntryVerificationRecord(
                short_id=safe_short_id,
                module_id=safe_module_id,
                idea_number=mod.idea_number,
                origin="core",
                suite_id=mod.suite_id,
                declared_status=declared_status,
                evidence_status=EVIDENCE_STATUS_PROTOTYPE,
                evidence_tier=CORE_EVIDENCE_TIER,
                execution_mode=mod.execution_label,
                canonical_entry_sha256=descriptor_sha,
                deterministic_id_ok=id_ok,
                status_discipline_ok=status_ok,
                opsec_clean=opsec_ok,
                reproducible_ok=entry_repro_ok,
                findings=tuple(entry_findings),
            )
        )

    core_valid = (
        validation.valid
        and len(modules) == CORE_EXPECTED_COUNT
        and not any(
            f.code in {"CORE_CATALOG_DISCOVERY", "CORE_SUITE_MISSING", "CORE_SUITE_PATH_MISMATCH"}
            for f in findings
        )
    )
    core_contiguous = validation.contiguous_1_to_50 and not any(
        f.code in {"CORE_CATALOG_DISCOVERY", "CORE_SUITE_MISSING", "CORE_SUITE_PATH_MISMATCH"}
        for f in findings
    )
    return (
        records,
        findings,
        merkle_records,
        core_contiguous,
        core_valid,
        repro_verified,
    )


def verify_catalog(
    *,
    repo_root: Path = REPO_ROOT,
    extensions_manifest: Mapping[str, Any] | None = None,
    require_complete_extensions: bool = False,
    check_reproducibility: bool = False,
    scan_repo: bool = False,
    expected_merkle_root: str | None = None,
) -> CatalogIntegrityReport:
    """Run full integrity, status-discipline, OPSEC, and reproducibility verification."""
    resolved_root = repo_root.resolve()
    (
        core_entries,
        all_findings,
        core_merkle_records,
        core_contiguous,
        _core_valid,
        repro_verified,
    ) = _verify_core_catalog(
        repo_root=resolved_root,
        check_reproducibility=check_reproducibility,
    )
    _, core_root = _build_merkle_tree_from_records(core_merkle_records)

    core_ids = frozenset(
        token for entry in core_entries for token in (entry.short_id, entry.module_id)
    )
    ext_entries: list[EntryVerificationRecord] = []
    ext_contiguous: bool | None = None
    ext_schema_ver: str | None = None
    ext_root: str | None = None
    combined_merkle_records = list(core_merkle_records)

    if extensions_manifest is not None:
        raw_ver = extensions_manifest.get("schema_version")
        if raw_ver is None:
            ext_schema_ver = None
        elif (
            isinstance(raw_ver, str)
            and raw_ver in SUPPORTED_EXTENSION_SCHEMA_VERSIONS
            and not scan_opsec_deep(raw_ver)
        ):
            ext_schema_ver = raw_ver
        else:
            ext_schema_ver = _redact_untrusted(raw_ver)
        ext_entries, ext_findings, ext_root = validate_extension_manifest(
            extensions_manifest,
            core_ids=core_ids,
            require_complete=require_complete_extensions,
        )
        all_findings.extend(ext_findings)
        ext_nums = sorted(e.idea_number for e in ext_entries if e.idea_number > 0)
        ext_contiguous = ext_nums == list(range(EXTENSION_IDEA_MIN, EXTENSION_IDEA_MAX + 1))

        raw_entries = extensions_manifest.get("entries")
        if isinstance(raw_entries, list):
            for raw_entry in sorted(
                (r for r in raw_entries if isinstance(r, Mapping)),
                key=lambda item: (
                    item["idea_number"] if _is_strict_int(item.get("idea_number")) else 0
                ),
            ):
                try:
                    body = {k: v for k, v in raw_entry.items() if k != "entry_sha256"}
                    raw_bytes = f50.canonical_json_bytes(body)
                    combined_merkle_records.append(
                        f44.build_entry_record(
                            f"{EXTENSION_SUITE_ID}/{raw_entry.get('short_id', 'unknown')}.json",
                            len(raw_bytes),
                            f50.sha256_hex(raw_bytes),
                        )
                    )
                except (f50.FrontierCatalogError, RecursionError):
                    continue

    if scan_repo:
        all_findings.extend(scan_repo_opsec(resolved_root))

    _, combined_root = _build_merkle_tree_from_records(combined_merkle_records)
    if expected_merkle_root is not None:
        if combined_root != expected_merkle_root.strip().lower():
            all_findings.append(
                _err(
                    "EXPECTED_MERKLE_MISMATCH",
                    "catalog",
                    "computed Merkle root does not match --expected-merkle-root",
                )
            )

    all_entries = tuple(core_entries + ext_entries)
    status_counts: dict[str, int] = {status: 0 for status in ALLOWED_EVIDENCE_STATUSES}
    for entry in all_entries:
        if entry.evidence_status in status_counts:
            status_counts[entry.evidence_status] += 1

    deterministic_ids_ok = (
        core_contiguous
        and all(e.deterministic_id_ok for e in all_entries)
        and not any(
            f.code
            in {
                "NON_CANONICAL_ORDER",
                "INCOMPLETE_EXTENSION_RANGE",
                "ENTRY_SHA256_MISMATCH",
                "EXTENSION_MERKLE_MISMATCH",
                "MANIFEST_SHA256_MISMATCH",
                "NON_CANONICAL_MANIFEST_JSON",
                "UNSUPPORTED_EXTENSION_SCHEMA",
                "EXPECTED_MERKLE_MISMATCH",
            }
            for f in all_findings
        )
    )
    status_discipline_ok = all(e.status_discipline_ok for e in all_entries)
    opsec_clean = all(e.opsec_clean for e in all_entries) and not any(
        f.code in {"OPSEC_LEAK", "REPO_OPSEC_LEAK"} for f in all_findings
    )
    has_errors = any(f.severity == "ERROR" for f in all_findings)
    valid = (
        not has_errors
        and core_contiguous
        and deterministic_ids_ok
        and status_discipline_ok
        and opsec_clean
        and (repro_verified is not False)
    )
    merkle_basis = "demo_outputs" if check_reproducibility else "canonical_descriptors"

    return CatalogIntegrityReport(
        schema_version=VERIFIER_SCHEMA_VERSION,
        valid=valid,
        core_count=len(core_entries),
        extension_count=len(ext_entries),
        total_count=len(all_entries),
        core_contiguous_1_to_50=core_contiguous,
        extension_contiguous_51_to_58=ext_contiguous,
        extension_schema_version=ext_schema_ver,
        deterministic_ids_ok=deterministic_ids_ok,
        status_discipline_ok=status_discipline_ok,
        opsec_clean=opsec_clean,
        reproducibility_verified=repro_verified,
        merkle_basis=merkle_basis,
        status_counts=status_counts,
        core_merkle_root=core_root,
        extension_merkle_root=ext_root,
        merkle_root=combined_root,
        entries=all_entries,
        findings=tuple(all_findings),
    )


def check_verifier_is_pure_stdlib() -> bool:
    """Confirm this verifier module itself imports only Python stdlib + local repo packages."""
    src = Path(__file__).read_text(encoding="utf-8")
    res = f50.check_pure_stdlib_ast(src, rel_path="validate_catalog.py")
    return res.compliant


def has_assert_statements(source_text: str) -> bool:
    """Return True if `source_text` contains any `assert` statement (unsafe under `-O`)."""
    tree = ast.parse(source_text)
    return any(isinstance(node, ast.Assert) for node in ast.walk(tree))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="validate_catalog.py",
        description=(
            "Zero-dependency Catalog Integrity & Reproducibility Verifier for Boylenet Frontier "
            "(core f01-f50 + versioned extension schema f51-f58)."
        ),
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=REPO_ROOT,
        help="Path to the frontier-50 repository root.",
    )
    parser.add_argument(
        "--extensions",
        type=Path,
        default=None,
        help="Optional path to a boylenet.frontier.extension.v1 JSON manifest (f51-f58).",
    )
    parser.add_argument(
        "--require-complete-extensions",
        action="store_true",
        help="Require all 8 extension entries (#51-#58) when --extensions is provided.",
    )
    parser.add_argument(
        "--run-demos",
        action="store_true",
        help="Execute all 50 core demos twice to verify byte-identical determinism and outputs.",
    )
    parser.add_argument(
        "--scan-repo",
        action="store_true",
        help="Scan repository text files for OPSEC leakage.",
    )
    parser.add_argument(
        "--expected-merkle-root",
        default=None,
        help="Optional expected RFC 6962 SHA-256 Merkle root hex string.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit strict canonical JSON report.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:
        code = exc.code
        return int(code) if isinstance(code, int) else 2

    extensions_manifest: dict[str, Any] | None = None
    if args.extensions is not None:
        try:
            extensions_manifest = load_extension_manifest(args.extensions)
        except CatalogIntegrityError as exc:
            err_payload = {
                "schema_version": VERIFIER_SCHEMA_VERSION,
                "valid": False,
                "error": str(exc),
            }
            if args.json:
                print(json.dumps(err_payload, indent=2, sort_keys=True, ensure_ascii=True))
            else:
                print(f"error: {exc}", file=sys.stderr)
            return 2

    report = verify_catalog(
        repo_root=args.repo_root.resolve(),
        extensions_manifest=extensions_manifest,
        require_complete_extensions=args.require_complete_extensions,
        check_reproducibility=args.run_demos,
        scan_repo=args.scan_repo,
        expected_merkle_root=args.expected_merkle_root,
    )

    if args.json:
        print(
            json.dumps(
                report.to_dict(),
                indent=2,
                sort_keys=True,
                ensure_ascii=True,
                allow_nan=False,
            )
        )
    else:
        status_word = "PASS" if report.valid else "FAIL"
        print(f"Boylenet Frontier Catalog Integrity: {status_word}")
        print(
            f"  Core Modules:          {report.core_count}/50 (contiguous={report.core_contiguous_1_to_50})"
        )
        print(
            f"  Extension Entries:     {report.extension_count} (schema={report.extension_schema_version or 'none'})"
        )
        print(f"  Evidence Status Mix:   {report.status_counts}")
        print(f"  Deterministic IDs OK:  {report.deterministic_ids_ok}")
        print(f"  Status Discipline OK:  {report.status_discipline_ok}")
        print(f"  OPSEC Clean:           {report.opsec_clean}")
        print(f"  Reproducibility Check: {report.reproducibility_verified}")
        print(f"  Merkle Root ({report.merkle_basis}): {report.merkle_root}")
        for err in report.errors:
            print(f"  ERROR [{err.code}] {err.entry_id}: {err.message}", file=sys.stderr)

    return 0 if report.valid else 2


if __name__ == "__main__":
    raise SystemExit(main())
