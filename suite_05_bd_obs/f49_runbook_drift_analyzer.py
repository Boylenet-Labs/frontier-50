"""f49: Static Markdown runbook drift & dead-reference analyzer.

Statically audits Markdown runbooks against an offline repository tree with zero
live host or service queries:
  - Dead file path & broken Markdown heading-anchor reference detection
  - Systemd unit reference verification (including template unit `foo@.service` matching)
  - Natural-language host/node/cluster count claim drift checking against repo inventory
  - Configurable banned literal & regex pattern scanner (deprecated flags, legacy endpoints)
  - Exact `file:line` + section-heading diagnostics and weighted drift scoring.
"""

from __future__ import annotations

import json
import re
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

MODULE_META: dict[str, str] = {
    "id": "f49_runbook_drift_analyzer",
    "name": "Markdown Runbook Drift & Dead-Reference Analyzer",
    "category": "dx_documentation",
    "summary": (
        "Static Markdown runbook auditor validating file paths, heading anchors, "
        "systemd units, host count claims, and banned literal patterns against a repo tree."
    ),
    "status": "VERIFIED",
}

IGNORED_DIRS: frozenset[str] = frozenset(
    {".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".venv", "node_modules"}
)

SYSTEMD_SUFFIXES: tuple[str, ...] = (
    ".service",
    ".timer",
    ".socket",
    ".target",
    ".mount",
    ".path",
)

STANDARD_OS_UNITS: frozenset[str] = frozenset(
    {
        "multi-user.target",
        "network.target",
        "network-online.target",
        "graphical.target",
        "timers.target",
        "sockets.target",
        "local-fs.target",
        "basic.target",
        "sysinit.target",
        "default.target",
    }
)

_FENCE_RE = re.compile(r"^\s*(```|~~~)")
_HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$")
_MD_LINK_RE = re.compile(r"(?<!!)\[[^\]]+\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
_SYSTEMD_UNIT_RE = re.compile(
    r"(?<![A-Za-z0-9_/-])([A-Za-z0-9][A-Za-z0-9_.:@-]*\.(?:service|timer|socket|target|mount|path))\b"
)
_KNOWN_MIME_PREFIXES = (
    "application/",
    "text/",
    "image/",
    "audio/",
    "video/",
    "multipart/",
)
_LIKELY_PATH_RE = re.compile(
    r"^(?:\./)?(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+(?:\.[A-Za-z0-9]{1,10})?$"
)


def _slugify_heading(text: str) -> str:
    """GitHub-style Markdown heading slugifier for anchor cross-checking."""
    s = re.sub(r"`([^`]+)`", r"\1", text.strip().lower())
    s = re.sub(r"[^a-z0-9\s-]", "", s)
    s = re.sub(r"\s+", "-", s)
    return s.strip("-")


def extract_markdown_anchors(md_path: Path) -> set[str]:
    """Extract all GitHub-style heading anchors from a Markdown file."""
    anchors: set[str] = set()
    in_fence = False
    for line in md_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if _FENCE_RE.match(line):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        m = _HEADING_RE.match(line)
        if m:
            anchors.add(_slugify_heading(m.group(2)))
    return anchors


@dataclass(frozen=True)
class BannedPattern:
    rule_id: str
    pattern: str
    is_regex: bool = False
    case_sensitive: bool = True
    severity: str = "ERROR"
    message: str = ""


@dataclass(frozen=True)
class HostCountSpec:
    entity_key: str
    expected_count: int
    aliases: tuple[str, ...]


@dataclass(frozen=True)
class DriftFinding:
    file: str
    line: int
    section: str
    category: str
    severity: str
    reference: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RepoFacts:
    files: frozenset[str]
    dirs: frozenset[str]
    systemd_units: frozenset[str]


@dataclass(frozen=True)
class RunbookDriftReport:
    files_scanned: tuple[str, ...]
    references_checked: int
    dead_file_refs: int
    dead_anchor_refs: int
    unknown_systemd_units: int
    host_count_drifts: int
    banned_pattern_hits: int
    error_count: int
    warning_count: int
    drift_score: int
    passed: bool
    findings: tuple[DriftFinding, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "files_scanned": list(self.files_scanned),
            "references_checked": self.references_checked,
            "dead_file_refs": self.dead_file_refs,
            "dead_anchor_refs": self.dead_anchor_refs,
            "unknown_systemd_units": self.unknown_systemd_units,
            "host_count_drifts": self.host_count_drifts,
            "banned_pattern_hits": self.banned_pattern_hits,
            "error_count": self.error_count,
            "warning_count": self.warning_count,
            "drift_score": self.drift_score,
            "passed": self.passed,
            "findings": [f.to_dict() for f in self.findings],
        }


def discover_repo_facts(repo_root: Path) -> RepoFacts:
    """Walk `repo_root` offline and index files, directories, and systemd unit definitions."""
    root = repo_root.resolve()
    files: set[str] = set()
    dirs: set[str] = set()
    units: set[str] = set()

    for path in root.rglob("*"):
        rel_parts = path.relative_to(root).parts
        if any(part in IGNORED_DIRS for part in rel_parts):
            continue
        rel_posix = path.relative_to(root).as_posix()
        if path.is_dir():
            dirs.add(rel_posix)
        elif path.is_file():
            files.add(rel_posix)
            if path.name.endswith(SYSTEMD_SUFFIXES):
                units.add(path.name)

    return RepoFacts(
        files=frozenset(files),
        dirs=frozenset(dirs),
        systemd_units=frozenset(units),
    )


def _systemd_unit_known(unit_name: str, known_units: frozenset[str]) -> bool:
    if unit_name in known_units or unit_name in STANDARD_OS_UNITS:
        return True
    # Template instance check: `bd-worker@03.service` matches `bd-worker@.service`.
    if "@" in unit_name:
        prefix, rest = unit_name.split("@", 1)
        dot_idx = rest.rfind(".")
        if dot_idx != -1:
            template_name = f"{prefix}@{rest[dot_idx:]}"
            if template_name in known_units:
                return True
    return False


def _is_external_link(target: str) -> bool:
    low = target.lower()
    return (
        low.startswith(("http://", "https://", "mailto:", "ftp://", "data:", "tel:"))
        or target.startswith("#")
    )


def _looks_like_repo_path(token: str) -> bool:
    cleaned = token.strip()
    if not cleaned or " " in cleaned or cleaned.startswith(("/", "~", "http", "-")):
        return False
    low = cleaned.lower()
    if low.startswith(_KNOWN_MIME_PREFIXES):
        return False
    if any(ch in cleaned for ch in ("*", "?", "<", ">", "{", "}", "$", "=", ":")):
        return False
    return bool(_LIKELY_PATH_RE.match(cleaned))


def _compile_host_specs(
    host_counts: Mapping[str, int] | Sequence[HostCountSpec],
) -> list[tuple[HostCountSpec, re.Pattern[str]]]:
    specs: list[HostCountSpec] = []
    if isinstance(host_counts, Mapping):
        for key, expected in host_counts.items():
            # Derive natural-language aliases from snake_case key (e.g. esxi_hosts -> "esxi host(s)").
            phrase = key.replace("_", " ").strip()
            singular = phrase[:-1] if phrase.endswith("s") and len(phrase) > 2 else phrase
            specs.append(
                HostCountSpec(
                    entity_key=key,
                    expected_count=int(expected),
                    aliases=(phrase, singular),
                )
            )
    else:
        specs = list(host_counts)

    compiled: list[tuple[HostCountSpec, re.Pattern[str]]] = []
    for spec in specs:
        alias_alt = "|".join(
            re.escape(a).replace(r"\ ", r"[\s-]+")
            for a in sorted(spec.aliases, key=len, reverse=True)
        )
        pat = re.compile(
            rf"(?<![A-Za-z0-9._-])(\d{{1,4}})[\s-]+(?:{alias_alt})\b",
            re.IGNORECASE,
        )
        compiled.append((spec, pat))
    return compiled


def analyze_runbooks(
    repo_root: str | Path,
    runbook_paths: Sequence[str | Path],
    *,
    expected_host_counts: Mapping[str, int] | Sequence[HostCountSpec] = (),
    banned_patterns: Sequence[BannedPattern] = (),
    extra_known_systemd_units: Sequence[str] = (),
) -> RunbookDriftReport:
    """Audit one or more Markdown runbooks statically against `repo_root`."""
    root = Path(repo_root).resolve()
    facts = discover_repo_facts(root)
    known_units = facts.systemd_units | frozenset(extra_known_systemd_units)
    compiled_hosts = _compile_host_specs(expected_host_counts)
    compiled_banned: list[tuple[BannedPattern, re.Pattern[str] | None]] = []
    for bp in banned_patterns:
        if bp.is_regex:
            flags = 0 if bp.case_sensitive else re.IGNORECASE
            compiled_banned.append((bp, re.compile(bp.pattern, flags)))
        else:
            compiled_banned.append((bp, None))

    anchor_cache: dict[Path, set[str]] = {}
    findings: list[DriftFinding] = []
    scanned_labels: list[str] = []
    refs_checked = 0

    def _resolve_repo_target(md_file: Path, raw_target: str) -> tuple[Path | None, bool]:
        """Resolve link or code path against md_file's dir or repo root. Returns `(path, outside)`."""
        clean = raw_target.split("#", 1)[0].split("?", 1)[0].strip()
        if not clean:
            return None, False
        clean_rel = clean
        while clean_rel.startswith("./"):
            clean_rel = clean_rel[2:]
        clean_rel = clean_rel.lstrip("/")
        candidates = [(md_file.parent / clean).resolve(), (root / clean_rel).resolve()]
        for cand in candidates:
            if not cand.is_relative_to(root):
                continue
            rel = cand.relative_to(root).as_posix()
            if rel in facts.files or rel in facts.dirs or cand.exists():
                return cand, False
        # Check if all attempts escaped repo_root
        if not candidates[0].is_relative_to(root) and not candidates[1].is_relative_to(root):
            return None, True
        return None, False

    for rb in runbook_paths:
        rb_path = Path(rb)
        if not rb_path.is_absolute():
            rb_path = (root / rb_path).resolve()
        else:
            rb_path = rb_path.resolve()
        if not rb_path.is_file():
            raise FileNotFoundError(f"Runbook not found: {rb_path}")

        rel_label = (
            rb_path.relative_to(root).as_posix()
            if rb_path.is_relative_to(root)
            else rb_path.name
        )
        scanned_labels.append(rel_label)

        in_fence = False
        current_section = "(document top)"
        lines = rb_path.read_text(encoding="utf-8", errors="replace").splitlines()

        for line_no, line in enumerate(lines, start=1):
            if _FENCE_RE.match(line):
                in_fence = not in_fence
                continue

            if not in_fence:
                hm = _HEADING_RE.match(line)
                if hm:
                    current_section = hm.group(2).strip()

            # 1. Banned literal / regex patterns (checked across prose AND code blocks)
            for bp, rx in compiled_banned:
                matched_text: str | None = None
                if rx is not None:
                    m = rx.search(line)
                    if m:
                        matched_text = m.group(0)
                else:
                    haystack = line if bp.case_sensitive else line.lower()
                    needle = bp.pattern if bp.case_sensitive else bp.pattern.lower()
                    if needle in haystack:
                        matched_text = bp.pattern
                if matched_text is not None:
                    refs_checked += 1
                    findings.append(
                        DriftFinding(
                            file=rel_label,
                            line=line_no,
                            section=current_section,
                            category="BANNED_PATTERN",
                            severity=bp.severity,
                            reference=bp.rule_id,
                            detail=bp.message or f"Matched banned pattern {bp.rule_id!r}.",
                        )
                    )

            # 2. Systemd unit references (checked in prose and fenced shell commands)
            for um in _SYSTEMD_UNIT_RE.finditer(line):
                unit = um.group(1)
                refs_checked += 1
                if not _systemd_unit_known(unit, known_units):
                    findings.append(
                        DriftFinding(
                            file=rel_label,
                            line=line_no,
                            section=current_section,
                            category="UNKNOWN_SYSTEMD_UNIT",
                            severity="ERROR",
                            reference=unit,
                            detail=f"Systemd unit {unit!r} not found in repo unit definitions.",
                        )
                    )

            if in_fence:
                continue

            # 3. Markdown links: file paths + optional `#heading` anchors
            for lm in _MD_LINK_RE.finditer(line):
                target = lm.group(1)
                if _is_external_link(target):
                    continue
                refs_checked += 1
                file_part, _, anchor_part = target.partition("#")
                resolved, outside = _resolve_repo_target(rb_path, file_part)
                if outside:
                    findings.append(
                        DriftFinding(
                            file=rel_label,
                            line=line_no,
                            section=current_section,
                            category="DEAD_FILE_REF",
                            severity="ERROR",
                            reference=target,
                            detail=f"Link target {target!r} escapes repository root.",
                        )
                    )
                elif resolved is None:
                    findings.append(
                        DriftFinding(
                            file=rel_label,
                            line=line_no,
                            section=current_section,
                            category="DEAD_FILE_REF",
                            severity="ERROR",
                            reference=target,
                            detail=f"Referenced path {file_part!r} does not exist in repo.",
                        )
                    )
                elif anchor_part and resolved.is_file() and resolved.suffix.lower() == ".md":
                    if resolved not in anchor_cache:
                        anchor_cache[resolved] = extract_markdown_anchors(resolved)
                    if anchor_part.lower() not in anchor_cache[resolved]:
                        findings.append(
                            DriftFinding(
                                file=rel_label,
                                line=line_no,
                                section=current_section,
                                category="DEAD_ANCHOR_REF",
                                severity="WARN",
                                reference=target,
                                detail=(
                                    f"Anchor #{anchor_part} not found in "
                                    f"{resolved.relative_to(root).as_posix()}."
                                ),
                            )
                        )

            # 4. Inline backticked repo paths
            for cm in _INLINE_CODE_RE.finditer(line):
                token = cm.group(1).strip()
                if not _looks_like_repo_path(token):
                    continue
                refs_checked += 1
                resolved, outside = _resolve_repo_target(rb_path, token)
                if outside or resolved is None:
                    findings.append(
                        DriftFinding(
                            file=rel_label,
                            line=line_no,
                            section=current_section,
                            category="DEAD_FILE_REF",
                            severity="ERROR",
                            reference=token,
                            detail=f"Backticked repo path {token!r} not found in repo tree.",
                        )
                    )

            # 5. Host / fleet count claims
            for spec, pat in compiled_hosts:
                for hm in pat.finditer(line):
                    claimed = int(hm.group(1))
                    refs_checked += 1
                    if claimed != spec.expected_count:
                        findings.append(
                            DriftFinding(
                                file=rel_label,
                                line=line_no,
                                section=current_section,
                                category="HOST_COUNT_DRIFT",
                                severity="ERROR",
                                reference=hm.group(0),
                                detail=(
                                    f"Runbook claims {claimed} {spec.entity_key}, "
                                    f"but repo inventory expects {spec.expected_count}."
                                ),
                            )
                        )

    dead_files = sum(1 for f in findings if f.category == "DEAD_FILE_REF")
    dead_anchors = sum(1 for f in findings if f.category == "DEAD_ANCHOR_REF")
    unknown_units = sum(1 for f in findings if f.category == "UNKNOWN_SYSTEMD_UNIT")
    host_drifts = sum(1 for f in findings if f.category == "HOST_COUNT_DRIFT")
    banned_hits = sum(1 for f in findings if f.category == "BANNED_PATTERN")
    errors = sum(1 for f in findings if f.severity == "ERROR")
    warnings = sum(1 for f in findings if f.severity == "WARN")
    drift_score = errors * 10 + warnings * 3

    return RunbookDriftReport(
        files_scanned=tuple(scanned_labels),
        references_checked=refs_checked,
        dead_file_refs=dead_files,
        dead_anchor_refs=dead_anchors,
        unknown_systemd_units=unknown_units,
        host_count_drifts=host_drifts,
        banned_pattern_hits=banned_hits,
        error_count=errors,
        warning_count=warnings,
        drift_score=drift_score,
        passed=(errors == 0),
        findings=tuple(findings),
    )


def run_demo() -> dict[str, Any]:
    """Build a disposable synthetic repo tree and compare clean vs drifted runbooks."""
    with tempfile.TemporaryDirectory(prefix="f49_runbook_") as tmpdir:
        repo = Path(tmpdir)
        (repo / "scripts").mkdir(parents=True)
        (repo / "systemd").mkdir(parents=True)
        (repo / "docs").mkdir(parents=True)
        (repo / "configs").mkdir(parents=True)

        (repo / "scripts/verify_archive.py").write_text("# verifier\n", encoding="utf-8")
        (repo / "configs/inventory.json").write_text(
            json.dumps({"esxi_hosts": 3, "worker_nodes": 8}, indent=2),
            encoding="utf-8",
        )
        (repo / "systemd/bd-scheduler.service").write_text("[Unit]\nDescription=Scheduler\n", encoding="utf-8")
        (repo / "systemd/bd-worker@.service").write_text("[Unit]\nDescription=Worker\n", encoding="utf-8")
        (repo / "docs/ARCHITECTURE.md").write_text(
            "# Architecture\n\n## Storage Layer\n\nWAL + FTS5 design.\n",
            encoding="utf-8",
        )

        (repo / "docs/RUNBOOK_CLEAN.md").write_text(
            "# Clean Operations Runbook\n\n"
            "## Fleet Overview\n\n"
            "The cluster runs 3 ESXi hosts and 8 worker nodes.\n"
            "See [Storage Layer](ARCHITECTURE.md#storage-layer) and `scripts/verify_archive.py`.\n\n"
            "```bash\n"
            "systemctl status bd-scheduler.service bd-worker@01.service\n"
            "```\n",
            encoding="utf-8",
        )

        (repo / "docs/RUNBOOK_STALE.md").write_text(
            "# Stale Operations Runbook\n\n"
            "## Fleet Overview\n\n"
            "The cluster runs 5 ESXi hosts and 12 worker nodes.\n"
            "See [Missing Guide](ARCHITECTURE.md#nonexistent-section) and `scripts/old_sync.py`.\n"
            "Also check [Dead Script](../scripts/retired_tool.sh).\n\n"
            "```bash\n"
            "systemctl restart bd-legacy-poller.service\n"
            "git push --force origin main\n"
            "curl http://legacy-v0.example.invalid/ingest\n"
            "```\n",
            encoding="utf-8",
        )

        inventory = json.loads((repo / "configs/inventory.json").read_text(encoding="utf-8"))
        banned = [
            BannedPattern(
                rule_id="NO_FORCE_PUSH",
                pattern="git push --force",
                message="Force pushing to protected branches is prohibited.",
            ),
            BannedPattern(
                rule_id="RETIRED_V0_ENDPOINT",
                pattern=r"legacy-v0\.example\.invalid",
                is_regex=True,
                message="Retired v0 ingestion hostname referenced in runbook.",
            ),
        ]

        clean_report = analyze_runbooks(
            repo,
            ["docs/RUNBOOK_CLEAN.md"],
            expected_host_counts=inventory,
            banned_patterns=banned,
        )
        stale_report = analyze_runbooks(
            repo,
            ["docs/RUNBOOK_STALE.md"],
            expected_host_counts=inventory,
            banned_patterns=banned,
        )

    return {
        "module_id": MODULE_META["id"],
        "mode": "OFFLINE_SIMULATION",
        "offline": True,
        "status": MODULE_META["status"],
        "clean_runbook": {
            "passed": clean_report.passed,
            "drift_score": clean_report.drift_score,
            "references_checked": clean_report.references_checked,
            "findings_count": len(clean_report.findings),
        },
        "stale_runbook": {
            "passed": stale_report.passed,
            "drift_score": stale_report.drift_score,
            "references_checked": stale_report.references_checked,
            "dead_file_refs": stale_report.dead_file_refs,
            "dead_anchor_refs": stale_report.dead_anchor_refs,
            "unknown_systemd_units": stale_report.unknown_systemd_units,
            "host_count_drifts": stale_report.host_count_drifts,
            "banned_pattern_hits": stale_report.banned_pattern_hits,
            "categories_triggered": sorted({f.category for f in stale_report.findings}),
        },
    }
