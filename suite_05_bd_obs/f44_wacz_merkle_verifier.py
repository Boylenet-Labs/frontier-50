"""f44: Streaming SHA-256 Merkle-tree manifest builder & WACZ/archive verifier.

Implements RFC 6962 / RFC 9162 domain-separated binary Merkle trees for tamper-evident
WACZ and ZIP archive bundles:
  - Constant-memory streaming SHA-256 hashing over ZIP/WACZ entries (64 KiB chunks)
  - Domain-separated leaf (0x00) and internal node (0x01) hashes preventing second-preimage
    attacks and binding `(archive_path, byte_size, content_sha256)` into each leaf
  - O(log N) Merkle inclusion (audit) proofs for single archive members
  - O(log N) Merkle consistency proofs verifying append-only archive evolution (v1 -> v2)
  - Full archive verification detecting added, missing, renamed, or 1-byte tampered entries.
"""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import IO, Any

MODULE_META: dict[str, str] = {
    "id": "f44_wacz_merkle_verifier",
    "name": "WACZ Streaming Merkle Manifest & Proof Verifier",
    "category": "bulkdownloader_integrity",
    "summary": (
        "Streaming SHA-256 RFC 6962 Merkle-tree manifest builder with O(log N) "
        "inclusion and append-only consistency proof verification for WACZ archives."
    ),
    "status": "VERIFIED",
}

LEAF_PREFIX = b"\x00"
NODE_PREFIX = b"\x01"
STREAM_CHUNK_BYTES = 65536
MANIFEST_DEFAULT_NAME = "datapackage-merkle.json"


def _largest_power_of_two_less_than(n: int) -> int:
    if n <= 1:
        raise ValueError(f"Expected n > 1, got {n}")
    return 1 << ((n - 1).bit_length() - 1)


def hash_leaf(data: bytes) -> bytes:
    """RFC 6962 domain-separated leaf hash: SHA256(0x00 || data)."""
    return hashlib.sha256(LEAF_PREFIX + data).digest()


def hash_children(left: bytes, right: bytes) -> bytes:
    """RFC 6962 domain-separated internal node hash: SHA256(0x01 || left || right)."""
    return hashlib.sha256(NODE_PREFIX + left + right).digest()


def empty_tree_root() -> bytes:
    return hashlib.sha256(b"").digest()


@dataclass(frozen=True)
class ArchiveEntryRecord:
    """Canonical record for a single archived member bound into a Merkle leaf."""

    path: str
    size_bytes: int
    sha256: str
    leaf_hash: str

    def canonical_payload(self) -> bytes:
        obj = {
            "path": self.path,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
        }
        return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")


def build_entry_record(path: str, size_bytes: int, content_sha256: str) -> ArchiveEntryRecord:
    """Construct a canonical ArchiveEntryRecord and its domain-separated leaf hash."""
    norm_path = path.lstrip("/")
    payload = json.dumps(
        {"path": norm_path, "sha256": content_sha256.lower(), "size_bytes": int(size_bytes)},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    lh = hash_leaf(payload).hex()
    return ArchiveEntryRecord(
        path=norm_path,
        size_bytes=int(size_bytes),
        sha256=content_sha256.lower(),
        leaf_hash=lh,
    )


def stream_sha256(stream: IO[bytes], chunk_size: int = STREAM_CHUNK_BYTES) -> tuple[str, int]:
    """Hash a binary stream in bounded memory chunks, returning `(hex_sha256, byte_count)`."""
    h = hashlib.sha256()
    total = 0
    while True:
        chunk = stream.read(chunk_size)
        if not chunk:
            break
        h.update(chunk)
        total += len(chunk)
    return h.hexdigest(), total


class MerkleTree:
    """RFC 6962 / RFC 9162 Merkle tree over ordered domain-separated leaf hashes."""

    def __init__(self, leaf_hashes: list[bytes]) -> None:
        self._leaves = list(leaf_hashes)
        self._subtree_cache: dict[tuple[int, int], bytes] = {}

    @classmethod
    def from_records(cls, records: list[ArchiveEntryRecord]) -> MerkleTree:
        return cls([bytes.fromhex(rec.leaf_hash) for rec in records])

    @property
    def size(self) -> int:
        return len(self._leaves)

    def _mth(self, start: int, end: int) -> bytes:
        n = end - start
        if n == 0:
            return empty_tree_root()
        if n == 1:
            return self._leaves[start]
        key = (start, end)
        cached = self._subtree_cache.get(key)
        if cached is not None:
            return cached
        k = _largest_power_of_two_less_than(n)
        digest = hash_children(self._mth(start, start + k), self._mth(start + k, end))
        self._subtree_cache[key] = digest
        return digest

    @property
    def root(self) -> bytes:
        return self._mth(0, len(self._leaves))

    @property
    def root_hex(self) -> str:
        return self.root.hex()

    def inclusion_proof(self, leaf_index: int) -> list[str]:
        """Generate RFC 6962 O(log N) inclusion (audit) proof for `leaf_index`."""
        n = len(self._leaves)
        if not (0 <= leaf_index < n):
            raise IndexError(f"leaf_index {leaf_index} out of bounds for tree size {n}")

        def _path(m: int, start: int, end: int) -> list[bytes]:
            span = end - start
            if span == 1:
                return []
            k = _largest_power_of_two_less_than(span)
            if m < k:
                return _path(m, start, start + k) + [self._mth(start + k, end)]
            return _path(m - k, start + k, end) + [self._mth(start, start + k)]

        return [h.hex() for h in _path(leaf_index, 0, n)]

    def consistency_proof(self, first_size: int) -> list[str]:
        """Generate RFC 6962 O(log N) consistency proof from prefix `first_size` to `self.size`."""
        n = len(self._leaves)
        if not (0 <= first_size <= n):
            raise ValueError(f"first_size {first_size} must be in [0, {n}]")
        if first_size == 0 or first_size == n:
            return []

        def _subproof(m: int, start: int, end: int, complete: bool) -> list[bytes]:
            span = end - start
            if m == span:
                return [] if complete else [self._mth(start, end)]
            k = _largest_power_of_two_less_than(span)
            if m <= k:
                return _subproof(m, start, start + k, complete) + [
                    self._mth(start + k, end)
                ]
            return _subproof(m - k, start + k, end, False) + [
                self._mth(start, start + k)
            ]

        return [h.hex() for h in _subproof(first_size, 0, n, True)]


def verify_inclusion_proof(
    leaf_hash_hex: str,
    leaf_index: int,
    tree_size: int,
    proof_hex: list[str],
    expected_root_hex: str,
) -> bool:
    """Verify an RFC 6962 Merkle inclusion proof against `expected_root_hex`."""
    if tree_size <= 0 or not (0 <= leaf_index < tree_size):
        return False
    try:
        r = bytes.fromhex(leaf_hash_hex)
        expected_root = bytes.fromhex(expected_root_hex)
        proof = [bytes.fromhex(h) for h in proof_hex]
    except ValueError:
        return False

    if len(r) != 32 or len(expected_root) != 32 or any(len(p) != 32 for p in proof):
        return False

    fn = leaf_index
    sn = tree_size - 1
    for sibling in proof:
        if sn == 0:
            return False
        if (fn & 1) == 1 or fn == sn:
            r = hash_children(sibling, r)
            while (fn & 1) == 0 and fn != 0:
                fn >>= 1
                sn >>= 1
        else:
            r = hash_children(r, sibling)
        fn >>= 1
        sn >>= 1

    return sn == 0 and r == expected_root


def verify_consistency_proof(
    first_size: int,
    second_size: int,
    first_root_hex: str,
    second_root_hex: str,
    proof_hex: list[str],
) -> bool:
    """Verify an RFC 9162 §2.1.4.2 Merkle consistency proof between two tree sizes."""
    if first_size < 0 or second_size < 0 or first_size > second_size:
        return False
    try:
        first_root = bytes.fromhex(first_root_hex)
        second_root = bytes.fromhex(second_root_hex)
        proof = [bytes.fromhex(h) for h in proof_hex]
    except ValueError:
        return False

    if len(first_root) != 32 or len(second_root) != 32 or any(len(p) != 32 for p in proof):
        return False

    if first_size == second_size:
        if first_size == 0:
            return (
                len(proof) == 0
                and first_root == empty_tree_root()
                and second_root == empty_tree_root()
            )
        return len(proof) == 0 and first_root == second_root
    if first_size == 0:
        return len(proof) == 0 and first_root == empty_tree_root()
    if not proof:
        return False

    fn = first_size - 1
    sn = second_size - 1
    while (fn & 1) == 1:
        fn >>= 1
        sn >>= 1

    if fn == 0:
        fr = first_root
        sr = first_root
        start_idx = 0
    else:
        fr = proof[0]
        sr = proof[0]
        start_idx = 1

    for node in proof[start_idx:]:
        if sn == 0:
            return False
        if (fn & 1) == 1 or fn == sn:
            fr = hash_children(node, fr)
            sr = hash_children(node, sr)
            while (fn & 1) == 0 and fn != 0:
                fn >>= 1
                sn >>= 1
        else:
            sr = hash_children(sr, node)
        fn >>= 1
        sn >>= 1

    return sn == 0 and fr == first_root and sr == second_root


@dataclass(frozen=True)
class WaczMerkleManifest:
    schema_version: str
    hash_algorithm: str
    tree_size: int
    merkle_root: str
    entries: tuple[ArchiveEntryRecord, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "hash_algorithm": self.hash_algorithm,
            "tree_size": self.tree_size,
            "merkle_root": self.merkle_root,
            "entries": [asdict(e) for e in self.entries],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, indent=2)


@dataclass(frozen=True)
class WaczVerificationResult:
    valid: bool
    expected_root: str
    computed_root: str
    checked_entries: int
    missing_entries: tuple[str, ...]
    unexpected_entries: tuple[str, ...]
    tampered_entries: tuple[str, ...]
    order_mismatch: bool


def build_wacz_merkle_manifest(
    archive: str | Path | IO[bytes],
    *,
    preserve_archive_order: bool = True,
    exclude_paths: frozenset[str] = frozenset({MANIFEST_DEFAULT_NAME}),
) -> tuple[WaczMerkleManifest, MerkleTree]:
    """Stream-hash every non-directory member of a WACZ/ZIP bundle and build its Merkle manifest."""
    records: list[ArchiveEntryRecord] = []
    with zipfile.ZipFile(archive, "r") as zf:
        infos = [info for info in zf.infolist() if not info.is_dir()]
        if not preserve_archive_order:
            infos.sort(key=lambda info: info.filename)
        for info in infos:
            norm_name = info.filename.lstrip("/")
            if norm_name in exclude_paths:
                continue
            with zf.open(info, "r") as member_stream:
                digest_hex, size_bytes = stream_sha256(member_stream)
            records.append(build_entry_record(norm_name, size_bytes, digest_hex))

    tree = MerkleTree.from_records(records)
    manifest = WaczMerkleManifest(
        schema_version="wacz-merkle-v1",
        hash_algorithm="sha256-rfc6962",
        tree_size=tree.size,
        merkle_root=tree.root_hex,
        entries=tuple(records),
    )
    return manifest, tree


def verify_wacz_archive(
    archive: str | Path | IO[bytes],
    manifest: WaczMerkleManifest,
    *,
    preserve_archive_order: bool = True,
    exclude_paths: frozenset[str] = frozenset({MANIFEST_DEFAULT_NAME}),
) -> WaczVerificationResult:
    """Re-stream a WACZ/ZIP bundle and verify every entry and the Merkle root against `manifest`."""
    actual_manifest, _ = build_wacz_merkle_manifest(
        archive,
        preserve_archive_order=preserve_archive_order,
        exclude_paths=exclude_paths,
    )

    expected_by_path: dict[str, list[ArchiveEntryRecord]] = {}
    for e in manifest.entries:
        expected_by_path.setdefault(e.path, []).append(e)
    actual_by_path: dict[str, list[ArchiveEntryRecord]] = {}
    for e in actual_manifest.entries:
        actual_by_path.setdefault(e.path, []).append(e)

    missing = tuple(sorted(set(expected_by_path) - set(actual_by_path)))
    unexpected = tuple(sorted(set(actual_by_path) - set(expected_by_path)))
    tampered = tuple(
        sorted(
            path
            for path in (set(expected_by_path) & set(actual_by_path))
            if expected_by_path[path] != actual_by_path[path]
        )
    )
    expected_order = [e.path for e in manifest.entries]
    actual_order = [e.path for e in actual_manifest.entries]
    order_mismatch = (
        not missing and not unexpected and expected_order != actual_order
    )

    valid = (
        actual_manifest.merkle_root == manifest.merkle_root
        and actual_manifest.tree_size == manifest.tree_size
        and not missing
        and not unexpected
        and not tampered
        and not order_mismatch
    )
    return WaczVerificationResult(
        valid=valid,
        expected_root=manifest.merkle_root,
        computed_root=actual_manifest.merkle_root,
        checked_entries=len(actual_manifest.entries),
        missing_entries=missing,
        unexpected_entries=unexpected,
        tampered_entries=tampered,
        order_mismatch=order_mismatch,
    )


def create_synthetic_wacz_bytes(entries: list[tuple[str, bytes]]) -> bytes:
    """Create a deterministic in-memory WACZ-like ZIP archive for offline testing."""
    buf = io.BytesIO()
    fixed_dt = (2026, 12, 25, 6, 0, 0)
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path, payload in entries:
            zi = zipfile.ZipInfo(filename=path, date_time=fixed_dt)
            zf.writestr(zi, payload)
    return buf.getvalue()


def run_demo() -> dict[str, Any]:
    """Run deterministic offline WACZ Merkle manifest, inclusion, consistency, and tamper tests."""
    v1_entries = [
        ("datapackage.json", b'{"profile":"data-package","wacz_version":"1.1.1"}'),
        ("archive/capture-001.warc.gz", b"WARC/1.1 synthetic capture chunk 001\n" * 8),
        ("archive/capture-002.warc.gz", b"WARC/1.1 synthetic capture chunk 002\n" * 8),
        ("indexes/index.cdx", b"invalid,example)/ 20261225060000 {\"status\":\"200\"}\n"),
        ("pages/pages.jsonl", b'{"url":"https://example.invalid/","title":"Home"}\n'),
        ("pages/extraPages.jsonl", b'{"url":"https://example.invalid/about"}\n'),
    ]
    v2_entries = v1_entries + [
        ("archive/capture-003.warc.gz", b"WARC/1.1 synthetic capture chunk 003\n" * 8),
        ("indexes/index-002.cdx", b"invalid,example)/v2 20261225060500 {\"status\":\"200\"}\n"),
        ("pages/pages-002.jsonl", b'{"url":"https://example.invalid/v2","title":"V2"}\n'),
    ]

    v1_zip = create_synthetic_wacz_bytes(v1_entries)
    v2_zip = create_synthetic_wacz_bytes(v2_entries)

    manifest_v1, _tree_v1 = build_wacz_merkle_manifest(io.BytesIO(v1_zip))
    manifest_v2, tree_v2 = build_wacz_merkle_manifest(io.BytesIO(v2_zip))

    # 1. Clean full verification
    clean_v2_verify = verify_wacz_archive(io.BytesIO(v2_zip), manifest_v2)

    # 2. Inclusion proof for entry index 4 (pages/pages.jsonl)
    target_idx = 4
    inc_proof = tree_v2.inclusion_proof(target_idx)
    inc_valid = verify_inclusion_proof(
        manifest_v2.entries[target_idx].leaf_hash,
        target_idx,
        manifest_v2.tree_size,
        inc_proof,
        manifest_v2.merkle_root,
    )

    # 3. Append-only consistency proof (v1 size=6 -> v2 size=9)
    cons_proof = tree_v2.consistency_proof(manifest_v1.tree_size)
    cons_valid = verify_consistency_proof(
        manifest_v1.tree_size,
        manifest_v2.tree_size,
        manifest_v1.merkle_root,
        manifest_v2.merkle_root,
        cons_proof,
    )

    # 4. Tamper test A: 1-byte mutation in an existing archive entry
    tampered_v2_entries = list(v2_entries)
    orig_path, orig_data = tampered_v2_entries[2]
    tampered_v2_entries[2] = (orig_path, orig_data[:-1] + bytes([orig_data[-1] ^ 0x01]))
    tampered_v2_zip = create_synthetic_wacz_bytes(tampered_v2_entries)
    tampered_verify = verify_wacz_archive(io.BytesIO(tampered_v2_zip), manifest_v2)

    # 5. Tamper test B: Retroactive edit in v1 history breaks v1->v2 consistency
    tampered_manifest_v2, tampered_tree_v2 = build_wacz_merkle_manifest(
        io.BytesIO(tampered_v2_zip)
    )
    tampered_cons_proof = tampered_tree_v2.consistency_proof(manifest_v1.tree_size)
    tampered_cons_valid = verify_consistency_proof(
        manifest_v1.tree_size,
        tampered_manifest_v2.tree_size,
        manifest_v1.merkle_root,
        tampered_manifest_v2.merkle_root,
        tampered_cons_proof,
    )

    return {
        "module_id": MODULE_META["id"],
        "mode": "OFFLINE_SIMULATION",
        "offline": True,
        "status": MODULE_META["status"],
        "v1_snapshot": {
            "tree_size": manifest_v1.tree_size,
            "merkle_root": manifest_v1.merkle_root,
        },
        "v2_snapshot": {
            "tree_size": manifest_v2.tree_size,
            "merkle_root": manifest_v2.merkle_root,
            "full_verification_valid": clean_v2_verify.valid,
        },
        "inclusion_proof": {
            "entry_path": manifest_v2.entries[target_idx].path,
            "leaf_index": target_idx,
            "proof_length": len(inc_proof),
            "verified": inc_valid,
        },
        "consistency_proof_v1_to_v2": {
            "first_size": manifest_v1.tree_size,
            "second_size": manifest_v2.tree_size,
            "proof_length": len(cons_proof),
            "verified": cons_valid,
        },
        "tamper_controls": {
            "single_byte_archive_tamper_caught": not tampered_verify.valid,
            "tampered_entries_detected": list(tampered_verify.tampered_entries),
            "retroactive_history_consistency_rejected": not tampered_cons_valid,
        },
    }
