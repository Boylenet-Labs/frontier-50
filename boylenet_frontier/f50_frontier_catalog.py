"""f50: Unified Boylenet Frontier 50-module catalog, AST auditor, and RFC 6962 Merkle runner.

Auto-discovers and validates all 50 pure-stdlib Boylenet Frontier modules (f01-f50)
across Suites 1-5 plus this core integrator module:
  - Enforces exact module count (50), unique IDs (f01..f50), and contiguous numbering 1..50
  - Validates MODULE_META schemas and VERIFIED status across all 50 modules
  - Audits pure-stdlib AST compliance (zero third-party runtime imports)
  - Audits OPSEC hygiene across catalog metadata and outputs
  - Executes all 50 offline deterministic demos in canonical order and seals the manifest
    with per-module SHA-256 digests and an RFC 6962 Merkle root via f44_wacz_merkle_verifier.
"""

from __future__ import annotations

import ast
import hashlib
import importlib
import inspect
import json
import math
import pkgutil
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, Final

from suite_05_bd_obs import f44_wacz_merkle_verifier as f44

MODULE_META: dict[str, Any] = {
    "id": "f50",
    "idea_number": 50,
    "name": "Unified Boylenet Frontier Catalog, Merkle Verifier & Integrator",
    "category": "frontier_catalog",
    "summary": (
        "Auto-discovers, AST-verifies, and deterministically executes all 50 Boylenet "
        "Frontier modules (f01-f50) with RFC 6962 SHA-256 Merkle root provenance."
    ),
    "status": "VERIFIED",
    "offline": True,
    "mode": "OFFLINE_ANALYTICAL",
}

EXPECTED_MODULE_COUNT: Final[int] = 50
MANIFEST_SCHEMA_VERSION: Final[str] = "boylenet.frontier.manifest.v1"

_MOD_NAME_RE: Final[re.Pattern[str]] = re.compile(r"^f(\d{2})_[a-z0-9_]+$")
_SHORT_ID_RE: Final[re.Pattern[str]] = re.compile(r"^f(\d{2})(?:_|$)")

_IPV4_OCTET: Final[str] = r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
_IPV4_RE: Final[re.Pattern[str]] = re.compile(
    rf"(?<![\d.]){_IPV4_OCTET}\.{_IPV4_OCTET}\.{_IPV4_OCTET}\.{_IPV4_OCTET}(?!\d|\.\d)"
)
_PRIVATE_IPV4_RANGES: Final[tuple[tuple[int, int], ...]] = (
    (0x0A000000, 0x0AFFFFFF),  # RFC 1918 /8
    (0x64400000, 0x647FFFFF),  # RFC 6598 /10
    (0x7F000000, 0x7FFFFFFF),  # RFC 1122 loopback /8
    (0xA9FE0000, 0xA9FEFFFF),  # RFC 3927 link-local /16
    (0xAC100000, 0xAC1FFFFF),  # RFC 1918 /12
    (0xC0A80000, 0xC0A8FFFF),  # RFC 1918 /16
)

_OPSEC_PATTERNS: Final[tuple[tuple[str, re.Pattern[str]], ...]] = (
    ("user_home_path", re.compile(r"(?i)(?<![A-Za-z0-9_])/(?:home|Users)/[A-Za-z0-9._-]+")),
    (
        "root_home_path",
        re.compile(r"(?<![A-Za-z0-9_])/" + r"root" + r"/(?:[A-Za-z0-9._-]+)?"),
    ),
    ("windows_user_path", re.compile(r"(?i)[A-Z]:\\Users\\[A-Za-z0-9._-]+")),
    (
        "email_address",
        re.compile(
            r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@"
            r"(?![A-Za-z0-9.-]+\.(?:service|timer|socket|target|mount|slice|scope|path)(?![A-Za-z0-9.-]))"
            r"[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
        ),
    ),
    (
        "mac_address",
        re.compile(r"(?<![0-9A-Fa-f:])(?:[0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}(?![0-9A-Fa-f:])"),
    ),
    (
        "internal_dns_suffix",
        re.compile(r"(?i)\b[a-z0-9-]+\.(?:local|lan|home\.arpa|internal|corp)\b"),
    ),
    (
        "private_key_header",
        re.compile(r"-----BEGIN (?:RSA |OPENSSH |EC |DSA |ENCRYPTED )?PRIVATE KEY-----"),
    ),
    ("token_github", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b")),
    ("token_openai", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    ("token_aws", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    (
        "labeled_serial",
        re.compile(r'(?i)\b(?:service[_ -]?tag|serial[_ -]?number)\s*[:=]\s*["\']?[A-Z0-9]{6,}'),
    ),
)


class FrontierCatalogError(ValueError):
    """Raised when catalog discovery, validation, or deterministic execution fails."""


class UnknownTargetError(KeyError):
    """Raised when a CLI or API caller requests an unknown module ID or suite ID."""

    def __str__(self) -> str:
        return str(self.args[0]) if self.args else ""


@dataclass(frozen=True, slots=True)
class SuiteSpec:
    """Descriptor for one registered Boylenet Frontier suite package."""

    suite_id: str
    title: str
    short_title: str
    idea_start: int
    idea_end: int
    execution_label: str
    description: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "suite_id": self.suite_id,
            "title": self.title,
            "short_title": self.short_title,
            "idea_range": [self.idea_start, self.idea_end],
            "expected_count": self.idea_end - self.idea_start + 1,
            "execution_label": self.execution_label,
            "description": self.description,
        }


SUITE_SPECS: Final[tuple[SuiteSpec, ...]] = (
    SuiteSpec(
        suite_id="suite_01_silicon",
        title="Suite 1: Silicon, Thermal & Microarchitecture",
        short_title="Silicon & Thermal",
        idea_start=1,
        idea_end=10,
        execution_label="OFFLINE_ANALYTICAL",
        description="Heterogeneous topology, LLC thrash, SM75 roofline, KV-cache paging, RAPL EDP, and PROCHOT filters.",
    ),
    SuiteSpec(
        suite_id="suite_02_power",
        title="Suite 2: Electrical, Power & Energy Economics",
        short_title="Power & Energy",
        idea_start=11,
        idea_end=20,
        execution_label="OFFLINE_ANALYTICAL",
        description="Breaker Monte Carlo, Peukert UPS SoH, PSU efficiency balancing, thermal shedding, and energy accounting.",
    ),
    SuiteSpec(
        suite_id="suite_03_net_storage",
        title="Suite 3: Networking, USB-C Ring & Storage",
        short_title="Net & Storage",
        idea_start=21,
        idea_end=30,
        execution_label="SIMULATION_ONLY",
        description="USB-C ring resilience, safe reboot planning, MPTCP HoL, OSPF/BFD margins, Garage quorum, and fencing proofs.",
    ),
    SuiteSpec(
        suite_id="suite_04_fleet_ci",
        title="Suite 4: Fleet Orchestration, CI & OPSEC",
        short_title="Fleet, CI & OPSEC",
        idea_start=31,
        idea_end=40,
        execution_label="SIMULATION_ONLY",
        description="Multi-pool quota routing, context cliff forecasting, LPT test packing, flaky Bayes, and OPSEC redaction fuzzing.",
    ),
    SuiteSpec(
        suite_id="suite_05_bd_obs",
        title="Suite 5: BulkDownloader, Observatory & Verification",
        short_title="BD & Observatory",
        idea_start=41,
        idea_end=49,
        execution_label="SIMULATION_ONLY",
        description="SQLite WAL/FTS5 forensics, adaptive rate limiters, Bloom+SimHash dedup, WACZ Merkle proofs, LTTB, and SVG charts.",
    ),
    SuiteSpec(
        suite_id="boylenet_frontier",
        title="Core Integrator: Unified Frontier Catalog & Explorer",
        short_title="Core Integrator",
        idea_start=50,
        idea_end=50,
        execution_label="OFFLINE_ANALYTICAL",
        description="Auto-discovery, AST pure-stdlib auditing, RFC 6962 Merkle sealing, optional ecosystem bridge, and HTML explorer.",
    ),
)

_SUITE_BY_ID: Final[dict[str, SuiteSpec]] = {spec.suite_id: spec for spec in SUITE_SPECS}
_KNOWN_INTERNAL_PACKAGES: Final[frozenset[str]] = frozenset(_SUITE_BY_ID.keys())


@dataclass(frozen=True, slots=True)
class CatalogModule:
    """Normalized metadata and runtime handle for a single Boylenet Frontier module."""

    short_id: str
    module_id: str
    idea_number: int
    suite_id: str
    suite_title: str
    import_path: str
    rel_path: str
    name: str
    category: str
    summary: str
    status: str
    execution_label: str
    module: ModuleType

    def to_dict(self) -> dict[str, Any]:
        return {
            "short_id": self.short_id,
            "module_id": self.module_id,
            "idea_number": self.idea_number,
            "suite_id": self.suite_id,
            "suite_title": self.suite_title,
            "import_path": self.import_path,
            "rel_path": self.rel_path,
            "name": self.name,
            "category": self.category,
            "summary": self.summary,
            "status": self.status,
            "execution_label": self.execution_label,
            "offline": True,
        }


@dataclass(frozen=True, slots=True)
class AstComplianceResult:
    """Result of static pure-stdlib AST inspection for one Python module."""

    rel_path: str
    compliant: bool
    disallowed_imports: tuple[str, ...]
    import_count: int


@dataclass(frozen=True, slots=True)
class CatalogValidationReport:
    """Aggregate validation result over all 50 discovered Boylenet Frontier modules."""

    valid: bool
    total_modules: int
    contiguous_1_to_50: bool
    unique_short_ids: bool
    unique_module_ids: bool
    schema_valid_count: int
    pure_stdlib_valid_count: int
    opsec_clean: bool
    errors: tuple[str, ...]
    suite_counts: dict[str, int]
    ast_results: tuple[AstComplianceResult, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "total_modules": self.total_modules,
            "contiguous_1_to_50": self.contiguous_1_to_50,
            "unique_short_ids": self.unique_short_ids,
            "unique_module_ids": self.unique_module_ids,
            "schema_valid_count": self.schema_valid_count,
            "pure_stdlib_valid_count": self.pure_stdlib_valid_count,
            "opsec_clean": self.opsec_clean,
            "errors": list(self.errors),
            "suite_counts": dict(self.suite_counts),
        }


def _ipv4_to_int(addr: str) -> int:
    a, b, c, d = (int(part) for part in addr.split("."))
    return (a << 24) | (b << 16) | (c << 8) | d


def scan_opsec_text(text: str) -> list[str]:
    """Return sorted unique OPSEC violation codes found in `text` (empty if clean)."""
    findings: set[str] = set()
    for match in _IPV4_RE.finditer(text):
        ip_int = _ipv4_to_int(match.group(0))
        if any(lo <= ip_int <= hi for lo, hi in _PRIVATE_IPV4_RANGES):
            findings.add("private_ipv4")
            break
    for code, pattern in _OPSEC_PATTERNS:
        if pattern.search(text):
            findings.add(code)
    return sorted(findings)


def _check_finite_json_tree(value: Any, *, path: str = "$") -> None:
    if value is None or isinstance(value, (bool, str, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise FrontierCatalogError(f"Non-finite float at {path}: {value!r}")
        return
    if isinstance(value, (list, tuple)):
        for idx, item in enumerate(value):
            _check_finite_json_tree(item, path=f"{path}[{idx}]")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise FrontierCatalogError(f"Non-string JSON key at {path}: {key!r}")
            _check_finite_json_tree(item, path=f"{path}.{key}")
        return
    raise FrontierCatalogError(f"Non-JSON-serializable type at {path}: {type(value).__name__}")


def canonical_json_bytes(obj: Any) -> bytes:
    """Serialize `obj` to strict RFC 8259 compact sorted-key UTF-8 JSON bytes."""
    _check_finite_json_tree(obj)
    text = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return text.encode("utf-8")


def sha256_hex(data: bytes) -> str:
    """Return lowercase 64-char SHA-256 hex digest of `data`."""
    return hashlib.sha256(data).hexdigest()


def check_pure_stdlib_ast(
    source_text: str,
    *,
    rel_path: str,
    allowed_local_modules: frozenset[str] = frozenset(),
) -> AstComplianceResult:
    """Verify via Python AST that a module only imports stdlib or approved internal packages."""
    tree = ast.parse(source_text, filename=rel_path)
    allowed = set(sys.stdlib_module_names) | set(_KNOWN_INTERNAL_PACKAGES) | set(allowed_local_modules)
    disallowed: list[str] = []
    import_count = 0

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                import_count += 1
                top = alias.name.split(".", 1)[0]
                if top not in allowed:
                    disallowed.append(top)
        elif isinstance(node, ast.ImportFrom):
            import_count += 1
            if node.level == 0 and node.module:
                top = node.module.split(".", 1)[0]
                if top not in allowed:
                    disallowed.append(top)
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "__import__"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            import_count += 1
            top = node.args[0].value.split(".", 1)[0]
            if top not in allowed:
                disallowed.append(top)

    unique_disallowed = tuple(sorted(set(disallowed)))
    return AstComplianceResult(
        rel_path=rel_path,
        compliant=len(unique_disallowed) == 0,
        disallowed_imports=unique_disallowed,
        import_count=import_count,
    )


def _extract_idea_number(mod_stem: str, meta: Mapping[str, Any]) -> int:
    match_file = _MOD_NAME_RE.match(mod_stem)
    if match_file is None:
        raise FrontierCatalogError(f"Module filename does not match fNN_<slug> convention: {mod_stem!r}")
    file_num = int(match_file.group(1))

    raw_meta_num = meta.get("idea_number")
    if raw_meta_num is not None:
        if isinstance(raw_meta_num, bool) or not isinstance(raw_meta_num, int):
            raise FrontierCatalogError(f"Invalid idea_number in {mod_stem}: {raw_meta_num!r}")
        if raw_meta_num != file_num:
            raise FrontierCatalogError(
                f"Mismatched idea_number ({raw_meta_num}) vs filename ({file_num}) in {mod_stem}"
            )

    raw_id = str(meta.get("id", ""))
    match_id = _SHORT_ID_RE.match(raw_id)
    if match_id is None:
        raise FrontierCatalogError(f"MODULE_META['id'] must start with fNN: {raw_id!r} in {mod_stem}")
    id_num = int(match_id.group(1))
    if id_num != file_num:
        raise FrontierCatalogError(
            f"Mismatched MODULE_META['id'] number ({id_num}) vs filename ({file_num}) in {mod_stem}"
        )
    return file_num


def _ensure_sibling_root_on_path() -> None:
    """Ensure the parent directory of `boylenet_frontier` is importable for sibling suites."""
    pkg_parent = str(Path(__file__).resolve().parent.parent)
    if pkg_parent not in sys.path:
        sys.path.insert(0, pkg_parent)


def _get_module_source(mod: ModuleType) -> str:
    mod_file = getattr(mod, "__file__", None)
    if mod_file:
        path = Path(mod_file)
        if path.is_file():
            return path.read_text(encoding="utf-8")
    return inspect.getsource(mod)


def _list_suite_local_stems(suite_pkg: ModuleType) -> frozenset[str]:
    pkg_paths = getattr(suite_pkg, "__path__", None)
    if not pkg_paths:
        return frozenset()
    stems = {info.name for info in pkgutil.iter_modules(pkg_paths)}
    return frozenset(stems)


def discover_modules() -> tuple[CatalogModule, ...]:
    """Auto-discover and register all 50 Boylenet Frontier modules (f01-f50) across suites + core."""
    _ensure_sibling_root_on_path()
    discovered: list[CatalogModule] = []

    for spec in SUITE_SPECS:
        pkg = importlib.import_module(spec.suite_id)
        pkg_paths = getattr(pkg, "__path__", None)
        if not pkg_paths:
            raise FrontierCatalogError(f"Suite package {spec.suite_id!r} has no __path__")

        mod_names = sorted(
            info.name
            for info in pkgutil.iter_modules(pkg_paths)
            if not info.ispkg and _MOD_NAME_RE.match(info.name)
        )

        # Cross-check against suite_registry.MODULES when present (Suites 1-5)
        if spec.suite_id != "boylenet_frontier":
            reg_mod = importlib.import_module(f"{spec.suite_id}.suite_registry")
            reg_names = sorted(m.__name__.rsplit(".", 1)[-1] for m in reg_mod.MODULES)
            if reg_names != mod_names:
                raise FrontierCatalogError(
                    f"Discovery mismatch in {spec.suite_id}: pkgutil={mod_names} vs registry={reg_names}"
                )

        for mod_stem in mod_names:
            import_path = f"{spec.suite_id}.{mod_stem}"
            mod = (
                sys.modules[__name__]
                if import_path == __name__
                else importlib.import_module(import_path)
            )
            meta = getattr(mod, "MODULE_META", None)
            if not isinstance(meta, Mapping):
                raise FrontierCatalogError(f"Missing MODULE_META mapping on {import_path}")

            idea_num = _extract_idea_number(mod_stem, meta)
            short_id = f"f{idea_num:02d}"
            discovered.append(
                CatalogModule(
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

    discovered.sort(key=lambda item: item.idea_number)
    return tuple(discovered)


def validate_catalog(modules: Sequence[CatalogModule] | None = None) -> CatalogValidationReport:
    """Validate count, unique IDs, 1..50 contiguity, MODULE_META schema, AST stdlib, and OPSEC."""
    mods = tuple(discover_modules() if modules is None else modules)
    errors: list[str] = []

    if len(mods) != EXPECTED_MODULE_COUNT:
        errors.append(f"Expected {EXPECTED_MODULE_COUNT} modules, discovered {len(mods)}")

    short_ids = [m.short_id for m in mods]
    module_ids = [m.module_id for m in mods]
    idea_nums = [m.idea_number for m in mods]

    unique_short = len(set(short_ids)) == len(short_ids)
    unique_mod = len(set(module_ids)) == len(module_ids)
    contiguous = idea_nums == list(range(1, EXPECTED_MODULE_COUNT + 1))

    if not unique_short:
        errors.append("Duplicate short_id values detected")
    if not unique_mod:
        errors.append("Duplicate MODULE_META['id'] values detected")
    if not contiguous:
        errors.append(f"Non-contiguous idea numbering detected: {idea_nums}")

    schema_valid = 0
    pure_stdlib_valid = 0
    opsec_clean = True
    suite_counts: dict[str, int] = {spec.suite_id: 0 for spec in SUITE_SPECS}
    ast_results: list[AstComplianceResult] = []
    local_stems_cache: dict[str, frozenset[str]] = {}

    for entry in mods:
        suite_counts[entry.suite_id] = suite_counts.get(entry.suite_id, 0) + 1
        meta = getattr(entry.module, "MODULE_META", None)
        entry_ok = True
        if not isinstance(meta, Mapping):
            errors.append(f"{entry.short_id}: missing MODULE_META")
            entry_ok = False
        else:
            for field in ("id", "name", "category", "summary", "status"):
                val = meta.get(field)
                if not isinstance(val, str) or not val.strip():
                    errors.append(f"{entry.short_id}: invalid or empty MODULE_META[{field!r}]")
                    entry_ok = False
            if meta.get("status") != "VERIFIED":
                errors.append(f"{entry.short_id}: status is {meta.get('status')!r}, expected 'VERIFIED'")
                entry_ok = False

        if not callable(getattr(entry.module, "run_demo", None)):
            errors.append(f"{entry.short_id}: missing callable run_demo()")
            entry_ok = False

        spec = _SUITE_BY_ID.get(entry.suite_id)
        if spec is None or not (spec.idea_start <= entry.idea_number <= spec.idea_end):
            errors.append(f"{entry.short_id}: idea_number {entry.idea_number} outside suite {entry.suite_id}")
            entry_ok = False

        if entry_ok:
            schema_valid += 1

        # OPSEC hygiene check over catalog metadata
        meta_blob = f"{entry.module_id} {entry.name} {entry.category} {entry.summary} {entry.rel_path}"
        opsec_hits = scan_opsec_text(meta_blob)
        if opsec_hits:
            opsec_clean = False
            errors.append(f"{entry.short_id}: OPSEC findings in metadata: {opsec_hits}")

        # Pure-stdlib AST compliance check
        if entry.suite_id not in local_stems_cache:
            suite_pkg = importlib.import_module(entry.suite_id)
            local_stems_cache[entry.suite_id] = _list_suite_local_stems(suite_pkg)

        source_text = _get_module_source(entry.module)
        ast_res = check_pure_stdlib_ast(
            source_text,
            rel_path=entry.rel_path,
            allowed_local_modules=local_stems_cache[entry.suite_id],
        )
        ast_results.append(ast_res)
        if ast_res.compliant:
            pure_stdlib_valid += 1
        else:
            errors.append(
                f"{entry.short_id}: non-stdlib imports detected: {list(ast_res.disallowed_imports)}"
            )

    valid = (
        len(errors) == 0
        and len(mods) == EXPECTED_MODULE_COUNT
        and contiguous
        and unique_short
        and unique_mod
        and schema_valid == EXPECTED_MODULE_COUNT
        and pure_stdlib_valid == EXPECTED_MODULE_COUNT
        and opsec_clean
    )
    return CatalogValidationReport(
        valid=valid,
        total_modules=len(mods),
        contiguous_1_to_50=contiguous,
        unique_short_ids=unique_short,
        unique_module_ids=unique_mod,
        schema_valid_count=schema_valid,
        pure_stdlib_valid_count=pure_stdlib_valid,
        opsec_clean=opsec_clean,
        errors=tuple(errors),
        suite_counts=suite_counts,
        ast_results=tuple(ast_results),
    )


def resolve_target(target: str, modules: Sequence[CatalogModule] | None = None) -> list[CatalogModule]:
    """Resolve a module ID (`f01`, `f01_arrowlake_topology`, `f50`), suite ID, or `all`."""
    mods = tuple(discover_modules() if modules is None else modules)
    cleaned = target.strip()
    if not cleaned:
        raise UnknownTargetError("Empty target")

    lowered = cleaned.lower()
    if lowered == "all":
        return list(mods)

    if lowered in _SUITE_BY_ID:
        return [m for m in mods if m.suite_id == lowered]

    for entry in mods:
        slug = entry.import_path.rsplit(".", 1)[-1].lower()
        if lowered in (entry.short_id.lower(), entry.module_id.lower(), slug):
            return [entry]

    raise UnknownTargetError(f"Unknown Boylenet Frontier module or suite target: {target!r}")


def _row_output_verified(output: Mapping[str, Any]) -> bool:
    if str(output.get("status", "")).upper() == "FAILED":
        return False
    if output.get("catalog_valid") is False:
        return False
    return True


def _execute_entries(
    entries: Sequence[CatalogModule],
    *,
    include_outputs: bool = True,
) -> tuple[list[dict[str, Any]], f44.MerkleTree, int, int]:
    """Execute `run_demo()` across `entries` and seal outputs into an RFC 6962 Merkle tree."""
    records: list[f44.ArchiveEntryRecord] = []
    staged: list[tuple[CatalogModule, dict[str, Any], bytes, str, f44.ArchiveEntryRecord]] = []

    for entry in entries:
        output = entry.module.run_demo()
        if not isinstance(output, Mapping):
            raise FrontierCatalogError(
                f"{entry.short_id}.run_demo() returned {type(output).__name__}, expected dict"
            )
        raw_bytes = canonical_json_bytes(output)
        digest = sha256_hex(raw_bytes)
        canonical_path = f"{entry.suite_id}/{entry.short_id}.json"
        rec = f44.build_entry_record(canonical_path, len(raw_bytes), digest)
        records.append(rec)
        staged.append((entry, dict(output), raw_bytes, digest, rec))

    tree = f44.MerkleTree.from_records(records)
    root_hex = tree.root_hex

    module_rows: list[dict[str, Any]] = []
    proofs_verified = 0
    failed_count = 0
    for idx, (entry, output, raw_bytes, digest, rec) in enumerate(staged):
        proof = tree.inclusion_proof(idx)
        verified = f44.verify_inclusion_proof(
            rec.leaf_hash, idx, tree.size, proof, root_hex
        )
        if verified:
            proofs_verified += 1
        row_ok = (
            verified
            and entry.status == "VERIFIED"
            and _row_output_verified(output)
        )
        if not row_ok:
            failed_count += 1
        row: dict[str, Any] = {
            **entry.to_dict(),
            "canonical_path": rec.path,
            "output_bytes": len(raw_bytes),
            "output_sha256": digest,
            "leaf_hash": rec.leaf_hash,
            "inclusion_proof_length": len(proof),
            "inclusion_proof_verified": verified,
        }
        if include_outputs:
            row["output"] = output
        module_rows.append(row)

    return module_rows, tree, proofs_verified, failed_count


def run_selected(target: str, *, include_outputs: bool = True) -> dict[str, Any]:
    """Execute one module, one suite, or all 50 modules and return a Merkle-sealed manifest."""
    if target.strip().lower() == "all":
        return run_all_50(include_outputs=include_outputs)

    selected = resolve_target(target)
    rows, tree, proofs_verified, failed_count = _execute_entries(
        selected, include_outputs=include_outputs
    )
    succeeded_count = len(rows) - failed_count
    all_verified = (
        failed_count == 0
        and proofs_verified == len(rows)
        and all(r["status"] == "VERIFIED" for r in rows)
    )
    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "target": target.strip(),
        "mode": "OFFLINE_ANALYTICAL",
        "execution_labels": ["OFFLINE_ANALYTICAL", "SIMULATION_ONLY"],
        "offline": True,
        "hash_algorithm": "sha256-rfc6962",
        "merkle_engine": f44.MODULE_META["id"],
        "selected_count": len(rows),
        "succeeded_count": succeeded_count,
        "failed_count": failed_count,
        "all_verified": all_verified,
        "inclusion_proofs_verified": proofs_verified,
        "merkle_root": tree.root_hex,
        "modules": rows,
    }


def run_all_50(
    *,
    include_outputs: bool = True,
    verify_determinism: bool = False,
) -> dict[str, Any]:
    """Execute all 50 Boylenet Frontier modules in order 1..50 with RFC 6962 Merkle root."""
    modules = discover_modules()
    validation = validate_catalog(modules)
    if not validation.valid:
        raise FrontierCatalogError(f"Catalog validation failed: {validation.errors}")

    rows, tree, proofs_verified, failed_count = _execute_entries(
        modules, include_outputs=include_outputs
    )
    if proofs_verified != EXPECTED_MODULE_COUNT:
        raise FrontierCatalogError(
            f"Expected {EXPECTED_MODULE_COUNT} verified inclusion proofs, got {proofs_verified}"
        )
    if failed_count != 0:
        raise FrontierCatalogError(f"{failed_count} module(s) failed runtime verification checks")

    determinism_ok = False
    if verify_determinism:
        rows_second, tree_second, proofs_second, failed_second = _execute_entries(
            modules, include_outputs=False
        )
        if (
            tree_second.root_hex != tree.root_hex
            or proofs_second != EXPECTED_MODULE_COUNT
            or failed_second != 0
        ):
            raise FrontierCatalogError(
                f"Non-deterministic Merkle root: pass1={tree.root_hex} vs pass2={tree_second.root_hex}"
            )
        for r1, r2 in zip(rows, rows_second, strict=True):
            if r1["output_sha256"] != r2["output_sha256"]:
                raise FrontierCatalogError(f"Non-deterministic output detected in {r1['short_id']}")
        determinism_ok = True

    suite_summary: list[dict[str, Any]] = []
    for spec in SUITE_SPECS:
        s_rows = [r for r in rows if r["suite_id"] == spec.suite_id]
        suite_summary.append(
            {
                **spec.to_dict(),
                "module_count": len(s_rows),
                "verified_count": sum(1 for r in s_rows if r["status"] == "VERIFIED"),
                "total_output_bytes": sum(int(r["output_bytes"]) for r in s_rows),
            }
        )

    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "mode": "OFFLINE_ANALYTICAL",
        "execution_labels": ["OFFLINE_ANALYTICAL", "SIMULATION_ONLY"],
        "offline": True,
        "hash_algorithm": "sha256-rfc6962",
        "merkle_engine": f44.MODULE_META["id"],
        "total_modules": len(rows),
        "succeeded_count": len(rows),
        "failed_count": 0,
        "all_verified": True,
        "inclusion_proofs_verified": proofs_verified,
        "determinism_verified": determinism_ok,
        "merkle_root": tree.root_hex,
        "suite_summary": suite_summary,
        "modules": rows,
    }


def verify_all(*, check_determinism: bool = True) -> dict[str, Any]:
    """Run complete catalog validation, AST audit, OPSEC check, and 50/50 Merkle verification."""
    modules = discover_modules()
    validation = validate_catalog(modules)
    if not validation.valid:
        return {
            "schema_version": "boylenet.frontier.verification.v1",
            "verified": False,
            "mode": "OFFLINE_ANALYTICAL",
            "offline": True,
            "validation": validation.to_dict(),
            "merkle_root": None,
            "determinism_verified": False,
            "opsec_outputs_clean": False,
        }

    try:
        manifest = run_all_50(include_outputs=True, verify_determinism=check_determinism)
    except FrontierCatalogError as exc:
        val_dict = validation.to_dict()
        val_dict["errors"] = [*val_dict["errors"], str(exc)]
        return {
            "schema_version": "boylenet.frontier.verification.v1",
            "verified": False,
            "mode": "OFFLINE_ANALYTICAL",
            "offline": True,
            "total_modules": validation.total_modules,
            "succeeded_count": 0,
            "inclusion_proofs_verified": 0,
            "validation": val_dict,
            "merkle_root": None,
            "determinism_verified": False,
            "opsec_outputs_clean": False,
            "error": str(exc),
        }

    # Scan all 50 module outputs for OPSEC violations
    output_opsec_findings: dict[str, list[str]] = {}
    for row in manifest["modules"]:
        out_text = canonical_json_bytes(row["output"]).decode("utf-8")
        hits = scan_opsec_text(out_text)
        if hits:
            output_opsec_findings[row["short_id"]] = hits

    opsec_outputs_clean = len(output_opsec_findings) == 0
    verified = (
        validation.valid
        and manifest["succeeded_count"] == EXPECTED_MODULE_COUNT
        and manifest["inclusion_proofs_verified"] == EXPECTED_MODULE_COUNT
        and (manifest["determinism_verified"] if check_determinism else True)
        and opsec_outputs_clean
    )

    return {
        "schema_version": "boylenet.frontier.verification.v1",
        "verified": verified,
        "mode": "OFFLINE_ANALYTICAL",
        "execution_labels": ["OFFLINE_ANALYTICAL", "SIMULATION_ONLY"],
        "offline": True,
        "total_modules": manifest["total_modules"],
        "succeeded_count": manifest["succeeded_count"],
        "inclusion_proofs_verified": manifest["inclusion_proofs_verified"],
        "determinism_verified": manifest["determinism_verified"],
        "merkle_engine": manifest["merkle_engine"],
        "merkle_root": manifest["merkle_root"],
        "opsec_outputs_clean": opsec_outputs_clean,
        "opsec_output_findings": output_opsec_findings,
        "validation": validation.to_dict(),
        "suite_summary": manifest["suite_summary"],
    }


def run_demo() -> dict[str, Any]:
    """Deterministic offline self-audit demo for Idea #50 (non-recursive)."""
    modules = discover_modules()
    validation = validate_catalog(modules)

    static_records: list[f44.ArchiveEntryRecord] = []
    for entry in modules:
        descriptor_bytes = canonical_json_bytes(entry.to_dict())
        static_records.append(
            f44.build_entry_record(
                entry.rel_path,
                len(descriptor_bytes),
                sha256_hex(descriptor_bytes),
            )
        )
    catalog_tree = f44.MerkleTree.from_records(static_records)
    sample_idx = len(static_records) - 1
    sample_proof = catalog_tree.inclusion_proof(sample_idx)
    sample_verified = f44.verify_inclusion_proof(
        static_records[sample_idx].leaf_hash,
        sample_idx,
        catalog_tree.size,
        sample_proof,
        catalog_tree.root_hex,
    )

    return {
        "module_id": MODULE_META["id"],
        "short_id": "f50",
        "idea_number": 50,
        "mode": "OFFLINE_ANALYTICAL",
        "offline": True,
        "status": MODULE_META["status"],
        "total_modules": validation.total_modules,
        "contiguous_1_to_50": validation.contiguous_1_to_50,
        "unique_short_ids": validation.unique_short_ids,
        "unique_module_ids": validation.unique_module_ids,
        "schema_valid_count": validation.schema_valid_count,
        "pure_stdlib_valid_count": validation.pure_stdlib_valid_count,
        "opsec_clean": validation.opsec_clean,
        "suite_counts": dict(validation.suite_counts),
        "catalog_descriptor_merkle_root": catalog_tree.root_hex,
        "self_inclusion_proof_verified": sample_verified,
        "catalog_valid": validation.valid,
    }
