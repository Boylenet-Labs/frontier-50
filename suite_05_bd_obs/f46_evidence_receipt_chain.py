"""f46: Cryptographic hash-linked evidence receipt chain & SHA256SUMS.txt provenance verifier.

Provides tamper-evident audit trails for build/capture/verification evidence bundles:
  - SHA-256 hash-linked EvidenceReceipt chain with monotonic sequence enforcement
  - Optional caller-supplied HMAC-SHA256 attestation seal (zero hardcoded secrets)
  - NDJSON serialization/deserialization
  - GNU coreutils SHA256SUMS.txt generator and strict parser/verifier
  - Cross-verification catching any 1-byte artifact/receipt edit, reorder, missing link,
    untracked file, or split-brain mismatch between receipts and SHA256SUMS.txt.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import tempfile
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

MODULE_META: dict[str, str] = {
    "id": "f46_evidence_receipt_chain",
    "name": "Evidence Receipt Chain & SHA256SUMS Verifier",
    "category": "verification_provenance",
    "summary": (
        "Hash-linked cryptographic evidence receipt chain and GNU SHA256SUMS.txt "
        "provenance verifier catching 1-byte edits, reorders, and missing receipts."
    ),
    "status": "VERIFIED",
}

GENESIS_HASH = "0" * 64
STREAM_CHUNK_BYTES = 65536
_SHA256SUM_LINE_RE = re.compile(r"^([0-9a-fA-F]{64}) [ *](.+)$")


def _strip_dot_slash(raw_path: str) -> str:
    """Strip leading `./` and `/` without corrupting dotfiles like `.gitignore`."""
    cleaned = raw_path
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned.lstrip("/")


def compute_file_sha256(path: Path) -> tuple[str, int]:
    """Stream-compute SHA-256 hex digest and byte length for a file."""
    h = hashlib.sha256()
    total = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(STREAM_CHUNK_BYTES)
            if not chunk:
                break
            h.update(chunk)
            total += len(chunk)
    return h.hexdigest(), total


def _canonical_receipt_body(
    *,
    seq: int,
    timestamp_utc: str,
    actor: str,
    action: str,
    artifact_path: str,
    artifact_sha256: str,
    artifact_bytes: int,
    metadata: dict[str, Any],
    prev_hash: str,
) -> bytes:
    payload = {
        "action": action,
        "actor": actor,
        "artifact_bytes": int(artifact_bytes),
        "artifact_path": artifact_path,
        "artifact_sha256": artifact_sha256.lower(),
        "metadata": metadata,
        "prev_hash": prev_hash.lower(),
        "seq": int(seq),
        "timestamp_utc": timestamp_utc,
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def compute_receipt_hash(
    *,
    seq: int,
    timestamp_utc: str,
    actor: str,
    action: str,
    artifact_path: str,
    artifact_sha256: str,
    artifact_bytes: int,
    metadata: dict[str, Any],
    prev_hash: str,
) -> str:
    body = _canonical_receipt_body(
        seq=seq,
        timestamp_utc=timestamp_utc,
        actor=actor,
        action=action,
        artifact_path=artifact_path,
        artifact_sha256=artifact_sha256,
        artifact_bytes=artifact_bytes,
        metadata=metadata,
        prev_hash=prev_hash,
    )
    return hashlib.sha256(body).hexdigest()


@dataclass(frozen=True)
class EvidenceReceipt:
    seq: int
    timestamp_utc: str
    actor: str
    action: str
    artifact_path: str
    artifact_sha256: str
    artifact_bytes: int
    metadata: dict[str, Any]
    prev_hash: str
    receipt_hash: str
    hmac_tag: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> EvidenceReceipt:
        return cls(
            seq=int(raw["seq"]),
            timestamp_utc=str(raw["timestamp_utc"]),
            actor=str(raw["actor"]),
            action=str(raw["action"]),
            artifact_path=str(raw["artifact_path"]),
            artifact_sha256=str(raw["artifact_sha256"]),
            artifact_bytes=int(raw["artifact_bytes"]),
            metadata=dict(raw.get("metadata") or {}),
            prev_hash=str(raw["prev_hash"]),
            receipt_hash=str(raw["receipt_hash"]),
            hmac_tag=str(raw["hmac_tag"]) if raw.get("hmac_tag") is not None else None,
        )


class ReceiptChain:
    """Append-only hash-linked cryptographic receipt chain."""

    def __init__(self, receipts: Sequence[EvidenceReceipt] = ()) -> None:
        self._receipts: list[EvidenceReceipt] = list(receipts)

    @property
    def receipts(self) -> tuple[EvidenceReceipt, ...]:
        return tuple(self._receipts)

    @property
    def head_hash(self) -> str:
        return self._receipts[-1].receipt_hash if self._receipts else GENESIS_HASH

    def __len__(self) -> int:
        return len(self._receipts)

    def append(
        self,
        *,
        timestamp_utc: str,
        actor: str,
        action: str,
        artifact_path: str,
        artifact_sha256: str,
        artifact_bytes: int,
        metadata: dict[str, Any] | None = None,
        hmac_key: bytes | None = None,
    ) -> EvidenceReceipt:
        seq = len(self._receipts)
        prev_hash = self.head_hash
        meta = dict(metadata or {})
        norm_path = _strip_dot_slash(Path(artifact_path).as_posix())
        r_hash = compute_receipt_hash(
            seq=seq,
            timestamp_utc=timestamp_utc,
            actor=actor,
            action=action,
            artifact_path=norm_path,
            artifact_sha256=artifact_sha256.lower(),
            artifact_bytes=artifact_bytes,
            metadata=meta,
            prev_hash=prev_hash,
        )
        tag: str | None = None
        if hmac_key is not None:
            tag = hmac.new(hmac_key, r_hash.encode("ascii"), hashlib.sha256).hexdigest()

        receipt = EvidenceReceipt(
            seq=seq,
            timestamp_utc=timestamp_utc,
            actor=actor,
            action=action,
            artifact_path=norm_path,
            artifact_sha256=artifact_sha256.lower(),
            artifact_bytes=int(artifact_bytes),
            metadata=meta,
            prev_hash=prev_hash,
            receipt_hash=r_hash,
            hmac_tag=tag,
        )
        self._receipts.append(receipt)
        return receipt

    def append_file(
        self,
        base_dir: Path,
        rel_path: str | Path,
        *,
        timestamp_utc: str,
        actor: str,
        action: str,
        metadata: dict[str, Any] | None = None,
        hmac_key: bytes | None = None,
    ) -> EvidenceReceipt:
        base_resolved = base_dir.resolve()
        target = (base_resolved / rel_path).resolve()
        if not target.is_relative_to(base_resolved):
            raise ValueError(f"Path traversal blocked: {rel_path!r}")
        digest, size = compute_file_sha256(target)
        rel_posix = target.relative_to(base_resolved).as_posix()
        return self.append(
            timestamp_utc=timestamp_utc,
            actor=actor,
            action=action,
            artifact_path=rel_posix,
            artifact_sha256=digest,
            artifact_bytes=size,
            metadata=metadata,
            hmac_key=hmac_key,
        )

    def to_ndjson(self) -> str:
        return "".join(
            json.dumps(r.to_dict(), sort_keys=True, separators=(",", ":")) + "\n"
            for r in self._receipts
        )

    @classmethod
    def from_ndjson(cls, text: str) -> ReceiptChain:
        items: list[EvidenceReceipt] = []
        for line in text.splitlines():
            stripped = line.strip()
            if stripped:
                items.append(EvidenceReceipt.from_dict(json.loads(stripped)))
        return cls(items)


@dataclass(frozen=True)
class ChainViolation:
    code: str
    seq: int
    detail: str


@dataclass(frozen=True)
class ChainVerificationReport:
    valid: bool
    receipt_count: int
    head_hash: str
    violations: tuple[ChainViolation, ...]


def verify_receipt_chain(
    receipts: Sequence[EvidenceReceipt],
    *,
    base_dir: Path | None = None,
    hmac_key: bytes | None = None,
    expected_count: int | None = None,
) -> ChainVerificationReport:
    """Verify sequence continuity, hash linkage, per-receipt SHA-256, HMAC, and disk artifacts."""
    violations: list[ChainViolation] = []
    base_resolved = base_dir.resolve() if base_dir is not None else None

    if expected_count is not None and len(receipts) != expected_count:
        violations.append(
            ChainViolation(
                code="COUNT_MISMATCH",
                seq=-1,
                detail=f"Expected {expected_count} receipts, found {len(receipts)}.",
            )
        )

    expected_prev = GENESIS_HASH
    for idx, rec in enumerate(receipts):
        if rec.seq != idx:
            code = "REORDER_DETECTED" if rec.seq < idx else "SEQ_GAP"
            violations.append(
                ChainViolation(
                    code=code,
                    seq=idx,
                    detail=f"Expected seq={idx}, found seq={rec.seq}.",
                )
            )

        if idx == 0 and rec.prev_hash.lower() != GENESIS_HASH:
            violations.append(
                ChainViolation(
                    code="GENESIS_INVALID",
                    seq=idx,
                    detail=f"Genesis receipt prev_hash={rec.prev_hash!r} != GENESIS_HASH.",
                )
            )
        elif idx > 0 and rec.prev_hash.lower() != expected_prev.lower():
            violations.append(
                ChainViolation(
                    code="PREV_HASH_MISMATCH",
                    seq=idx,
                    detail=(
                        f"Link broken at index {idx}: prev_hash={rec.prev_hash[:12]}... "
                        f"!= prior receipt_hash={expected_prev[:12]}..."
                    ),
                )
            )

        recomputed = compute_receipt_hash(
            seq=rec.seq,
            timestamp_utc=rec.timestamp_utc,
            actor=rec.actor,
            action=rec.action,
            artifact_path=rec.artifact_path,
            artifact_sha256=rec.artifact_sha256,
            artifact_bytes=rec.artifact_bytes,
            metadata=rec.metadata,
            prev_hash=rec.prev_hash,
        )
        if not hmac.compare_digest(recomputed, rec.receipt_hash.lower()):
            violations.append(
                ChainViolation(
                    code="RECEIPT_HASH_MISMATCH",
                    seq=idx,
                    detail=f"Receipt {idx} payload modified; hash mismatch.",
                )
            )

        if hmac_key is not None:
            if rec.hmac_tag is None:
                violations.append(
                    ChainViolation(
                        code="HMAC_MISSING",
                        seq=idx,
                        detail=f"Receipt {idx} missing required HMAC seal.",
                    )
                )
            else:
                expected_tag = hmac.new(
                    hmac_key, rec.receipt_hash.lower().encode("ascii"), hashlib.sha256
                ).hexdigest()
                if not hmac.compare_digest(expected_tag, rec.hmac_tag.lower()):
                    violations.append(
                        ChainViolation(
                            code="HMAC_MISMATCH",
                            seq=idx,
                            detail=f"Receipt {idx} HMAC verification failed.",
                        )
                    )

        if base_resolved is not None:
            target = (base_resolved / rec.artifact_path).resolve()
            if not target.is_relative_to(base_resolved):
                violations.append(
                    ChainViolation(
                        code="PATH_TRAVERSAL",
                        seq=idx,
                        detail=f"Artifact path escapes base_dir: {rec.artifact_path!r}",
                    )
                )
            elif not target.is_file():
                violations.append(
                    ChainViolation(
                        code="ARTIFACT_MISSING",
                        seq=idx,
                        detail=f"Referenced artifact missing: {rec.artifact_path!r}",
                    )
                )
            else:
                actual_sha, actual_size = compute_file_sha256(target)
                if actual_size != rec.artifact_bytes:
                    violations.append(
                        ChainViolation(
                            code="ARTIFACT_SIZE_MISMATCH",
                            seq=idx,
                            detail=(
                                f"{rec.artifact_path}: expected {rec.artifact_bytes}B, "
                                f"found {actual_size}B."
                            ),
                        )
                    )
                if not hmac.compare_digest(actual_sha, rec.artifact_sha256.lower()):
                    violations.append(
                        ChainViolation(
                            code="ARTIFACT_HASH_MISMATCH",
                            seq=idx,
                            detail=f"{rec.artifact_path}: SHA-256 mismatch on disk.",
                        )
                    )

        expected_prev = rec.receipt_hash

    head = receipts[-1].receipt_hash if receipts else GENESIS_HASH
    return ChainVerificationReport(
        valid=len(violations) == 0,
        receipt_count=len(receipts),
        head_hash=head,
        violations=tuple(violations),
    )


def generate_sha256sums(
    base_dir: Path,
    rel_paths: Sequence[str] | None = None,
    *,
    exclude_names: frozenset[str] = frozenset({"SHA256SUMS.txt", "receipts.ndjson"}),
) -> str:
    """Generate canonical GNU coreutils SHA256SUMS.txt content for a directory."""
    base = base_dir.resolve()
    if rel_paths is None:
        files = sorted(
            p.relative_to(base).as_posix()
            for p in base.rglob("*")
            if p.is_file() and p.name not in exclude_names
        )
    else:
        files = sorted(_strip_dot_slash(Path(p).as_posix()) for p in rel_paths)

    lines: list[str] = []
    for rel in files:
        target = (base / rel).resolve()
        if not target.is_relative_to(base):
            raise ValueError(f"Path traversal blocked: {rel!r}")
        digest, _ = compute_file_sha256(target)
        lines.append(f"{digest}  {rel}\n")
    return "".join(lines)


def parse_sha256sums(text: str) -> tuple[dict[str, str], list[str], list[str]]:
    """Parse SHA256SUMS.txt into `(path->sha256, malformed_lines, duplicate_paths)`."""
    entries: dict[str, str] = {}
    malformed: list[str] = []
    duplicates: list[str] = []
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        if not raw_line.strip():
            continue
        m = _SHA256SUM_LINE_RE.match(raw_line)
        if not m:
            malformed.append(f"line {line_no}: {raw_line!r}")
            continue
        digest = m.group(1).lower()
        rel_path = _strip_dot_slash(m.group(2).strip())
        if rel_path in entries:
            duplicates.append(rel_path)
        entries[rel_path] = digest
    return entries, malformed, duplicates


@dataclass(frozen=True)
class Sha256SumsReport:
    valid: bool
    verified_files: tuple[str, ...]
    mismatched_files: tuple[str, ...]
    missing_files: tuple[str, ...]
    unexpected_files: tuple[str, ...]
    malformed_lines: tuple[str, ...]
    duplicate_paths: tuple[str, ...]


def verify_sha256sums(
    base_dir: Path,
    sums_text: str,
    *,
    check_unexpected: bool = True,
    ignore_names: frozenset[str] = frozenset({"SHA256SUMS.txt", "receipts.ndjson"}),
) -> Sha256SumsReport:
    """Verify files in `base_dir` against a GNU SHA256SUMS.txt manifest."""
    base = base_dir.resolve()
    expected, malformed, duplicates = parse_sha256sums(sums_text)

    verified: list[str] = []
    mismatched: list[str] = []
    missing: list[str] = []

    for rel, exp_sha in sorted(expected.items()):
        target = (base / rel).resolve()
        if not target.is_relative_to(base) or not target.is_file():
            missing.append(rel)
            continue
        actual_sha, _ = compute_file_sha256(target)
        if hmac.compare_digest(actual_sha, exp_sha):
            verified.append(rel)
        else:
            mismatched.append(rel)

    unexpected: list[str] = []
    if check_unexpected:
        actual_all = {
            p.relative_to(base).as_posix()
            for p in base.rglob("*")
            if p.is_file() and p.name not in ignore_names
        }
        unexpected = sorted(actual_all - set(expected.keys()))

    valid = not (mismatched or missing or unexpected or malformed or duplicates)
    return Sha256SumsReport(
        valid=valid,
        verified_files=tuple(verified),
        mismatched_files=tuple(mismatched),
        missing_files=tuple(missing),
        unexpected_files=tuple(unexpected),
        malformed_lines=tuple(malformed),
        duplicate_paths=tuple(duplicates),
    )


@dataclass(frozen=True)
class ProvenanceAuditReport:
    valid: bool
    chain_report: ChainVerificationReport
    sums_report: Sha256SumsReport
    cross_check_mismatches: tuple[str, ...]


def verify_bundle_provenance(
    base_dir: Path,
    receipts: Sequence[EvidenceReceipt],
    sums_text: str,
    *,
    hmac_key: bytes | None = None,
) -> ProvenanceAuditReport:
    """Cross-verify receipt chain, disk artifacts, and SHA256SUMS.txt agreement."""
    chain_rep = verify_receipt_chain(receipts, base_dir=base_dir, hmac_key=hmac_key)
    sums_rep = verify_sha256sums(base_dir, sums_text)
    sums_map, _, _ = parse_sha256sums(sums_text)

    latest_by_path: dict[str, str] = {}
    for rec in receipts:
        latest_by_path[rec.artifact_path] = rec.artifact_sha256.lower()

    cross_mismatches: list[str] = []
    for path, rec_sha in sorted(latest_by_path.items()):
        sum_sha = sums_map.get(path)
        if sum_sha is None:
            cross_mismatches.append(f"{path}: present in receipt chain, missing in SHA256SUMS.txt")
        elif not hmac.compare_digest(rec_sha, sum_sha):
            cross_mismatches.append(f"{path}: receipt digest differs from SHA256SUMS.txt")

    valid = chain_rep.valid and sums_rep.valid and not cross_mismatches
    return ProvenanceAuditReport(
        valid=valid,
        chain_report=chain_rep,
        sums_report=sums_rep,
        cross_check_mismatches=tuple(cross_mismatches),
    )


def run_demo() -> dict[str, Any]:
    """Run deterministic offline receipt chain & SHA256SUMS tamper-detection suite."""
    with tempfile.TemporaryDirectory(prefix="f46_receipts_") as tmpdir:
        root = Path(tmpdir)
        artifacts = [
            ("reports/telemetry.json", b'{"host":"node-01","max_temp_c":74.2}\n'),
            ("reports/merkle_manifest.json", b'{"tree_size":9,"verified":true}\n'),
            ("logs/ci_gate.log", b"pytest: 48 passed in 0.42s\nruff: All checks passed!\n"),
            ("artifacts/chart.svg", b'<svg xmlns="http://www.w3.org/2000/svg"></svg>\n'),
            ("artifacts/schema_matrix.json", b'{"v0_to_v1":"FULL","v1_to_v2":"BREAKING"}\n'),
        ]
        chain = ReceiptChain()
        for idx, (rel, content) in enumerate(artifacts):
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(content)
            chain.append_file(
                root,
                rel,
                timestamp_utc=f"2026-12-25T06:0{idx}:00Z",
                actor="offline_verifier",
                action="seal_artifact",
                metadata={"stage": idx + 1},
            )

        sums_text = generate_sha256sums(root)
        ndjson = chain.to_ndjson()
        reloaded = ReceiptChain.from_ndjson(ndjson)

        clean_audit = verify_bundle_provenance(root, reloaded.receipts, sums_text)

        # Control 1: Single-byte edit inside receipt metadata
        tampered_meta = list(reloaded.receipts)
        orig_r = tampered_meta[2]
        tampered_meta[2] = EvidenceReceipt(
            seq=orig_r.seq,
            timestamp_utc=orig_r.timestamp_utc,
            actor=orig_r.actor,
            action=orig_r.action,
            artifact_path=orig_r.artifact_path,
            artifact_sha256=orig_r.artifact_sha256,
            artifact_bytes=orig_r.artifact_bytes,
            metadata={"stage": 999},
            prev_hash=orig_r.prev_hash,
            receipt_hash=orig_r.receipt_hash,
        )
        ctrl_meta = verify_receipt_chain(tampered_meta, base_dir=root)

        # Control 2: Swapped/reordered receipts
        swapped = list(reloaded.receipts)
        swapped[1], swapped[2] = swapped[2], swapped[1]
        ctrl_reorder = verify_receipt_chain(swapped, base_dir=root)

        # Control 3: Missing middle receipt
        dropped = [r for i, r in enumerate(reloaded.receipts) if i != 2]
        ctrl_missing = verify_receipt_chain(dropped, base_dir=root)

        # Control 4: Single-byte artifact edit on disk
        target_file = root / "reports/telemetry.json"
        orig_bytes = target_file.read_bytes()
        target_file.write_bytes(orig_bytes.replace(b"74.2", b"74.3"))
        ctrl_disk = verify_bundle_provenance(root, reloaded.receipts, sums_text)

    return {
        "module_id": MODULE_META["id"],
        "mode": "OFFLINE_SIMULATION",
        "offline": True,
        "status": MODULE_META["status"],
        "receipt_count": len(reloaded),
        "chain_head_hash": reloaded.head_hash,
        "clean_provenance_valid": clean_audit.valid,
        "tamper_controls": {
            "receipt_byte_edit_caught": not ctrl_meta.valid,
            "receipt_byte_edit_codes": sorted({v.code for v in ctrl_meta.violations}),
            "receipt_reorder_caught": not ctrl_reorder.valid,
            "receipt_reorder_codes": sorted({v.code for v in ctrl_reorder.violations}),
            "missing_receipt_caught": not ctrl_missing.valid,
            "missing_receipt_codes": sorted({v.code for v in ctrl_missing.violations}),
            "disk_single_byte_edit_caught": not ctrl_disk.valid,
            "disk_mismatched_files": list(ctrl_disk.sums_report.mismatched_files),
        },
    }
