"""f41: Offline disposable-SQLite WAL & FTS5 forensics analyzer.

Performs read-only forensic inspection of SQLite databases without touching any
production database or mutating target files:
  - PRAGMA integrity_check & quick_check
  - Freelist accounting and raw B-tree page fill density (plus dbstat cross-check)
  - Binary WAL header & cumulative frame checksum validation (RFC/SQLite WAL spec)
  - FTS5 content-table rowid & per-token parity via read-only temp fts5vocab
    plus in-memory cloned FTS5 native integrity-check.
"""

from __future__ import annotations

import os
import re
import sqlite3
import struct
import tempfile
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote

MODULE_META: dict[str, str] = {
    "id": "f41_sqlite_wal_fts5_forensics",
    "name": "SQLite WAL & FTS5 Forensics Analyzer",
    "category": "bulkdownloader_storage",
    "summary": (
        "Offline read-only SQLite forensics verifying PRAGMA integrity_check, "
        "freelist/B-tree page fill density, binary WAL frame checksums, and "
        "FTS5 content-table row/token parity."
    ),
    "status": "VERIFIED",
}

SQLITE_HEADER_MAGIC = b"SQLite format 3\x00"
WAL_MAGIC_LE = 0x377F0682
WAL_MAGIC_BE = 0x377F0683
WAL_HEADER_SIZE = 32
WAL_FRAME_HEADER_SIZE = 24
BTREE_PAGE_TYPES = frozenset({0x02, 0x05, 0x0A, 0x0D})
_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_FTS_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)


def _validate_identifier(name: str) -> str:
    """Ensure a SQL identifier contains only safe ASCII identifier characters."""
    if not _IDENT_RE.match(name):
        raise ValueError(f"Unsafe SQL identifier: {name!r}")
    return name


def tokenize_fts5_unicode61(text: str) -> list[str]:
    """Tokenize text matching SQLite FTS5 default unicode61 tokenizer semantics."""
    if not text:
        return []
    return _FTS_TOKEN_RE.findall(text.lower())


def wal_checksum(
    data: bytes,
    s0: int = 0,
    s1: int = 0,
    big_endian: bool = False,
) -> tuple[int, int]:
    """Compute SQLite WAL cumulative checksum over an 8-byte-aligned byte buffer."""
    if len(data) % 8 != 0:
        raise ValueError(f"WAL checksum buffer must be 8-byte aligned, got {len(data)}")
    endian = ">" if big_endian else "<"
    mask = 0xFFFFFFFF
    for offset in range(0, len(data), 8):
        x0, x1 = struct.unpack_from(f"{endian}II", data, offset)
        s0 = (s0 + x0 + s1) & mask
        s1 = (s1 + x1 + s0) & mask
    return s0, s1


@dataclass(frozen=True)
class StorageMetrics:
    page_size: int
    page_count: int
    freelist_count: int
    freelist_ratio: float
    db_file_bytes: int
    btree_pages: int
    btree_fill_density: float
    dbstat_fill_density: float | None
    journal_mode: str


@dataclass(frozen=True)
class WalForensics:
    present: bool
    wal_bytes: int
    header_valid: bool
    big_endian_checksum: bool
    page_size: int
    checkpoint_seq: int
    total_raw_frames: int
    active_valid_frames: int
    commit_frames: int
    uncommitted_tail_frames: int
    stale_post_checkpoint_frames: int
    corrupt_frame_indices: tuple[int, ...]
    truncated_tail_bytes: int
    healthy: bool
    notes: tuple[str, ...]


@dataclass(frozen=True)
class Fts5ParityReport:
    content_table: str
    fts_table: str
    content_row_count: int
    content_tokenized_row_count: int
    fts_indexed_doc_count: int
    missing_rowids: tuple[int, ...]
    orphan_rowids: tuple[int, ...]
    mismatched_token_rowids: tuple[int, ...]
    content_total_tokens: int
    fts_total_tokens: int
    token_parity_ratio: float
    native_integrity_ok: bool
    native_integrity_error: str | None
    healthy: bool


@dataclass(frozen=True)
class SqliteForensicReport:
    label: str
    integrity_ok: bool
    integrity_messages: tuple[str, ...]
    quick_check_ok: bool
    storage: StorageMetrics
    wal: WalForensics
    fts5_reports: tuple[Fts5ParityReport, ...]
    severity: str
    healthy: bool
    findings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _open_readonly(db_path: Path) -> sqlite3.Connection:
    """Open a SQLite file strictly read-only via URI mode=ro."""
    resolved = db_path.resolve()
    encoded = quote(resolved.as_posix(), safe="/:")
    return sqlite3.connect(f"file:{encoded}?mode=ro", uri=True)


def inspect_btree_fill_density(db_path: Path) -> tuple[int, float]:
    """Parse raw SQLite B-tree page headers to compute true byte fill density."""
    raw = db_path.read_bytes()
    if len(raw) < 100 or raw[:16] != SQLITE_HEADER_MAGIC:
        return 0, 0.0

    raw_ps = struct.unpack_from(">H", raw, 16)[0]
    page_size = 65536 if raw_ps == 1 else raw_ps
    if page_size < 512 or len(raw) < page_size:
        return 0, 0.0

    total_pages = len(raw) // page_size
    btree_pages = 0
    total_capacity = 0
    total_used = 0

    for page_idx in range(total_pages):
        base = page_idx * page_size
        hdr_off = base + (100 if page_idx == 0 else 0)
        page_type = raw[hdr_off]
        if page_type not in BTREE_PAGE_TYPES:
            continue

        is_interior = page_type in (0x02, 0x05)
        hdr_size = 12 if is_interior else 8
        first_freeblock, cell_count, cell_area_start, frag_free = struct.unpack_from(
            ">HHHB", raw, hdr_off + 1
        )
        if cell_area_start == 0:
            cell_area_start = 65536

        # Sum linked freeblocks with cycle guard.
        freeblock_bytes = 0
        fb_ptr = first_freeblock
        visited: set[int] = set()
        while fb_ptr != 0 and fb_ptr not in visited and fb_ptr + 4 <= page_size:
            visited.add(fb_ptr)
            next_fb, fb_size = struct.unpack_from(">HH", raw, base + fb_ptr)
            freeblock_bytes += fb_size
            fb_ptr = next_fb

        usable_start = (100 if page_idx == 0 else 0) + hdr_size
        cell_ptr_array_bytes = cell_count * 2
        header_and_ptrs_end = usable_start + cell_ptr_array_bytes
        unallocated_gap = max(0, min(cell_area_start, page_size) - header_and_ptrs_end)
        unused_bytes = min(page_size, unallocated_gap + freeblock_bytes + frag_free)
        used_bytes = max(0, page_size - unused_bytes)

        btree_pages += 1
        total_capacity += page_size
        total_used += used_bytes

    if total_capacity == 0:
        return 0, 0.0
    return btree_pages, round(total_used / total_capacity, 6)


def inspect_wal_file(wal_path: Path) -> WalForensics:
    """Validate SQLite binary WAL header, frame salts, and cumulative checksums."""
    if not wal_path.exists():
        return WalForensics(
            present=False,
            wal_bytes=0,
            header_valid=True,
            big_endian_checksum=False,
            page_size=0,
            checkpoint_seq=0,
            total_raw_frames=0,
            active_valid_frames=0,
            commit_frames=0,
            uncommitted_tail_frames=0,
            stale_post_checkpoint_frames=0,
            corrupt_frame_indices=(),
            truncated_tail_bytes=0,
            healthy=True,
            notes=("No -wal sidecar present.",),
        )

    data = wal_path.read_bytes()
    wal_bytes = len(data)
    if wal_bytes == 0:
        return WalForensics(
            present=True,
            wal_bytes=0,
            header_valid=True,
            big_endian_checksum=False,
            page_size=0,
            checkpoint_seq=0,
            total_raw_frames=0,
            active_valid_frames=0,
            commit_frames=0,
            uncommitted_tail_frames=0,
            stale_post_checkpoint_frames=0,
            corrupt_frame_indices=(),
            truncated_tail_bytes=0,
            healthy=True,
            notes=("Empty 0-byte -wal file (fully checkpointed/truncated).",),
        )

    if wal_bytes < WAL_HEADER_SIZE:
        return WalForensics(
            present=True,
            wal_bytes=wal_bytes,
            header_valid=False,
            big_endian_checksum=False,
            page_size=0,
            checkpoint_seq=0,
            total_raw_frames=0,
            active_valid_frames=0,
            commit_frames=0,
            uncommitted_tail_frames=0,
            stale_post_checkpoint_frames=0,
            corrupt_frame_indices=(),
            truncated_tail_bytes=wal_bytes,
            healthy=False,
            notes=(f"Truncated WAL header: {wal_bytes} bytes < 32.",),
        )

    (
        magic,
        fmt_ver,
        page_size,
        checkpoint_seq,
        salt1,
        salt2,
        hdr_ck0,
        hdr_ck1,
    ) = struct.unpack_from(">IIIIIIII", data, 0)

    notes: list[str] = []
    if magic == WAL_MAGIC_LE:
        big_endian = False
    elif magic == WAL_MAGIC_BE:
        big_endian = True
    else:
        return WalForensics(
            present=True,
            wal_bytes=wal_bytes,
            header_valid=False,
            big_endian_checksum=False,
            page_size=page_size,
            checkpoint_seq=checkpoint_seq,
            total_raw_frames=0,
            active_valid_frames=0,
            commit_frames=0,
            uncommitted_tail_frames=0,
            stale_post_checkpoint_frames=0,
            corrupt_frame_indices=(),
            truncated_tail_bytes=0,
            healthy=False,
            notes=(f"Invalid WAL magic: 0x{magic:08x}",),
        )

    calc_ck0, calc_ck1 = wal_checksum(data[:24], 0, 0, big_endian=big_endian)
    header_valid = (
        fmt_ver == 3007000
        and page_size >= 512
        and (page_size & (page_size - 1)) == 0
        and (calc_ck0, calc_ck1) == (hdr_ck0, hdr_ck1)
    )
    if not header_valid:
        notes.append(
            f"WAL header invalid (fmt={fmt_ver}, page_size={page_size}, "
            f"checksum_match={(calc_ck0, calc_ck1) == (hdr_ck0, hdr_ck1)})."
        )
        return WalForensics(
            present=True,
            wal_bytes=wal_bytes,
            header_valid=False,
            big_endian_checksum=big_endian,
            page_size=page_size,
            checkpoint_seq=checkpoint_seq,
            total_raw_frames=0,
            active_valid_frames=0,
            commit_frames=0,
            uncommitted_tail_frames=0,
            stale_post_checkpoint_frames=0,
            corrupt_frame_indices=(),
            truncated_tail_bytes=0,
            healthy=False,
            notes=tuple(notes),
        )

    frame_size = WAL_FRAME_HEADER_SIZE + page_size
    payload_bytes = wal_bytes - WAL_HEADER_SIZE
    total_raw_frames = payload_bytes // frame_size
    truncated_tail = payload_bytes % frame_size

    s0, s1 = calc_ck0, calc_ck1
    active_valid = 0
    commit_frames = 0
    frames_since_commit = 0
    stale_frames = 0
    corrupt_indices: list[int] = []
    stale_started = False

    for idx in range(total_raw_frames):
        off = WAL_HEADER_SIZE + idx * frame_size
        f_hdr = data[off : off + WAL_FRAME_HEADER_SIZE]
        f_payload = data[off + WAL_FRAME_HEADER_SIZE : off + frame_size]
        (
            _page_no,
            db_size_after_commit,
            f_salt1,
            f_salt2,
            f_ck0,
            f_ck1,
        ) = struct.unpack_from(">IIIIII", f_hdr, 0)

        if stale_started or (f_salt1, f_salt2) != (salt1, salt2):
            stale_started = True
            stale_frames += 1
            continue

        s0, s1 = wal_checksum(f_hdr[:8], s0, s1, big_endian=big_endian)
        s0, s1 = wal_checksum(f_payload, s0, s1, big_endian=big_endian)
        if (s0, s1) != (f_ck0, f_ck1):
            corrupt_indices.append(idx)
            # Subsequent cumulative checksums are invalidated; stop chaining from corrupt state
            # while continuing to flag any remaining same-salt frames as checksum-invalid.
            continue

        active_valid += 1
        if db_size_after_commit > 0:
            commit_frames += 1
            frames_since_commit = 0
        else:
            frames_since_commit += 1

    if truncated_tail:
        notes.append(f"Truncated WAL tail: {truncated_tail} trailing bytes.")
    if corrupt_indices:
        notes.append(
            f"WAL cumulative checksum mismatch starting at frame {corrupt_indices[0]} "
            f"({len(corrupt_indices)} affected active frame(s))."
        )
    if frames_since_commit > 0:
        notes.append(f"{frames_since_commit} uncommitted frame(s) after last WAL commit.")
    if stale_frames > 0:
        notes.append(f"{stale_frames} stale frame(s) from prior checkpoint salt.")

    healthy = header_valid and not corrupt_indices and truncated_tail == 0
    return WalForensics(
        present=True,
        wal_bytes=wal_bytes,
        header_valid=header_valid,
        big_endian_checksum=big_endian,
        page_size=page_size,
        checkpoint_seq=checkpoint_seq,
        total_raw_frames=total_raw_frames,
        active_valid_frames=active_valid,
        commit_frames=commit_frames,
        uncommitted_tail_frames=frames_since_commit,
        stale_post_checkpoint_frames=stale_frames,
        corrupt_frame_indices=tuple(corrupt_indices),
        truncated_tail_bytes=truncated_tail,
        healthy=healthy,
        notes=tuple(notes),
    )


def _run_native_fts5_integrity_in_memory(
    source_conn: sqlite3.Connection,
    fts_table: str,
) -> tuple[bool, str | None]:
    """Clone DB into RAM via SQLite backup API and run native FTS5 integrity-check."""
    fts_ident = _validate_identifier(fts_table)
    mem_conn = sqlite3.connect(":memory:")
    try:
        source_conn.backup(mem_conn)
        # Passing rank=1 instructs SQLite FTS5 to verify inverted-index parity
        # against the external content table in addition to B-tree structure.
        mem_conn.execute(
            f'INSERT INTO "{fts_ident}"("{fts_ident}", rank) VALUES(\'integrity-check\', 1)'
        )
        return True, None
    except sqlite3.DatabaseError as exc:
        return False, str(exc)
    finally:
        mem_conn.close()


def inspect_fts5_parity(
    conn: sqlite3.Connection,
    content_table: str,
    fts_table: str,
    id_column: str,
    text_columns: tuple[str, ...],
) -> Fts5ParityReport:
    """Verify rowid and per-document token parity between content table and FTS5 index."""
    c_tbl = _validate_identifier(content_table)
    f_tbl = _validate_identifier(fts_table)
    id_col = _validate_identifier(id_column)
    cols = tuple(_validate_identifier(col) for col in text_columns)
    if not cols:
        raise ValueError("text_columns must contain at least one column name")

    col_sql = ", ".join(f'"{c}"' for c in cols)
    content_rows = conn.execute(
        f'SELECT "{id_col}", {col_sql} FROM "{c_tbl}" ORDER BY "{id_col}"'
    ).fetchall()

    content_tokens_by_doc: dict[int, Counter[str]] = {}
    all_content_ids: set[int] = set()
    content_total_tokens = 0
    for row in content_rows:
        rowid = int(row[0])
        all_content_ids.add(rowid)
        doc_counter: Counter[str] = Counter()
        for val in row[1:]:
            if val is not None:
                doc_counter.update(tokenize_fts5_unicode61(str(val)))
        content_total_tokens += sum(doc_counter.values())
        if doc_counter:
            content_tokens_by_doc[rowid] = doc_counter

    # Read actual inverted index postings directly from FTS5 via temp fts5vocab.
    vocab_tbl = f"_forensics_vocab_{f_tbl}"
    conn.execute(f'DROP TABLE IF EXISTS temp."{vocab_tbl}"')
    conn.execute(
        f'CREATE VIRTUAL TABLE temp."{vocab_tbl}" '
        f'USING fts5vocab(main, "{f_tbl}", instance)'
    )
    fts_tokens_by_doc: dict[int, Counter[str]] = {}
    fts_total_tokens = 0
    for term, doc_id in conn.execute(f'SELECT term, doc FROM temp."{vocab_tbl}"'):
        doc_int = int(doc_id)
        if doc_int not in fts_tokens_by_doc:
            fts_tokens_by_doc[doc_int] = Counter()
        fts_tokens_by_doc[doc_int][str(term)] += 1
        fts_total_tokens += 1
    conn.execute(f'DROP TABLE IF EXISTS temp."{vocab_tbl}"')

    expected_indexed_ids = set(content_tokens_by_doc.keys())
    actual_indexed_ids = set(fts_tokens_by_doc.keys())

    missing_rowids = tuple(sorted(expected_indexed_ids - actual_indexed_ids))
    orphan_rowids = tuple(sorted(actual_indexed_ids - all_content_ids))
    common_ids = expected_indexed_ids & actual_indexed_ids
    mismatched_token_rowids = tuple(
        sorted(
            doc_id
            for doc_id in common_ids
            if content_tokens_by_doc[doc_id] != fts_tokens_by_doc[doc_id]
        )
    )
    # Also detect rows that exist in content with 0 tokens but still carry stale FTS5 tokens.
    stale_empty_ids = tuple(
        sorted(
            doc_id
            for doc_id in (actual_indexed_ids & all_content_ids) - expected_indexed_ids
        )
    )
    if stale_empty_ids:
        mismatched_token_rowids = tuple(
            sorted(set(mismatched_token_rowids) | set(stale_empty_ids))
        )

    if content_total_tokens == 0 and fts_total_tokens == 0:
        token_parity_ratio = 1.0
    elif content_total_tokens == 0:
        token_parity_ratio = 0.0
    else:
        token_parity_ratio = round(fts_total_tokens / content_total_tokens, 6)

    native_ok, native_err = _run_native_fts5_integrity_in_memory(conn, f_tbl)

    healthy = (
        native_ok
        and not missing_rowids
        and not orphan_rowids
        and not mismatched_token_rowids
        and content_total_tokens == fts_total_tokens
    )
    return Fts5ParityReport(
        content_table=c_tbl,
        fts_table=f_tbl,
        content_row_count=len(all_content_ids),
        content_tokenized_row_count=len(expected_indexed_ids),
        fts_indexed_doc_count=len(actual_indexed_ids),
        missing_rowids=missing_rowids,
        orphan_rowids=orphan_rowids,
        mismatched_token_rowids=mismatched_token_rowids,
        content_total_tokens=content_total_tokens,
        fts_total_tokens=fts_total_tokens,
        token_parity_ratio=token_parity_ratio,
        native_integrity_ok=native_ok,
        native_integrity_error=native_err,
        healthy=healthy,
    )


def analyze_sqlite_database(
    db_path: str | Path,
    fts_specs: tuple[tuple[str, str, str, tuple[str, ...]], ...] = (),
    *,
    label: str | None = None,
    freelist_warn_ratio: float = 0.15,
    min_fill_warn: float = 0.45,
) -> SqliteForensicReport:
    """Run full read-only forensic inspection on a disposable SQLite database."""
    path = Path(db_path)
    if not path.exists():
        raise FileNotFoundError(f"SQLite file not found: {path}")

    report_label = label or path.name
    wal_path = Path(f"{path}-wal")
    wal_report = inspect_wal_file(wal_path)
    btree_pages, btree_fill = inspect_btree_fill_density(path)

    findings: list[str] = []
    fts_reports: list[Fts5ParityReport] = []

    conn = _open_readonly(path)
    try:
        integrity_rows = [str(r[0]) for r in conn.execute("PRAGMA integrity_check").fetchall()]
        integrity_ok = integrity_rows == ["ok"]
        quick_rows = [str(r[0]) for r in conn.execute("PRAGMA quick_check").fetchall()]
        quick_ok = quick_rows == ["ok"]

        page_size = int(conn.execute("PRAGMA page_size").fetchone()[0])
        page_count = int(conn.execute("PRAGMA page_count").fetchone()[0])
        freelist_count = int(conn.execute("PRAGMA freelist_count").fetchone()[0])
        journal_mode = str(conn.execute("PRAGMA journal_mode").fetchone()[0]).lower()

        dbstat_fill: float | None = None
        try:
            ds_row = conn.execute(
                "SELECT SUM(pgsize), SUM(unused) FROM dbstat"
            ).fetchone()
            if ds_row and ds_row[0]:
                total_pg = int(ds_row[0])
                total_unused = int(ds_row[1] or 0)
                dbstat_fill = round((total_pg - total_unused) / total_pg, 6)
        except sqlite3.OperationalError:
            dbstat_fill = None

        for content_table, fts_table, id_col, text_cols in fts_specs:
            fts_reports.append(
                inspect_fts5_parity(conn, content_table, fts_table, id_col, text_cols)
            )
    finally:
        conn.close()

    freelist_ratio = round(freelist_count / page_count, 6) if page_count > 0 else 0.0
    storage = StorageMetrics(
        page_size=page_size,
        page_count=page_count,
        freelist_count=freelist_count,
        freelist_ratio=freelist_ratio,
        db_file_bytes=os.path.getsize(path),
        btree_pages=btree_pages,
        btree_fill_density=btree_fill,
        dbstat_fill_density=dbstat_fill,
        journal_mode=journal_mode,
    )

    critical = False
    warn = False

    if not integrity_ok or not quick_ok:
        critical = True
        findings.append(f"SQLite integrity failure: {integrity_rows}")
    if not wal_report.healthy:
        critical = True
        findings.extend(wal_report.notes)
    for fts in fts_reports:
        if not fts.healthy:
            critical = True
            findings.append(
                f"FTS5 parity drift on {fts.fts_table}: "
                f"missing={list(fts.missing_rowids)}, "
                f"orphan={list(fts.orphan_rowids)}, "
                f"mismatched={list(fts.mismatched_token_rowids)}, "
                f"native_ok={fts.native_integrity_ok}"
            )
    if freelist_ratio >= freelist_warn_ratio:
        warn = True
        findings.append(
            f"High freelist fragmentation: {freelist_count}/{page_count} "
            f"({freelist_ratio:.1%}); offline VACUUM recommended."
        )
    if btree_pages > 0 and btree_fill < min_fill_warn:
        warn = True
        findings.append(f"Low B-tree page fill density: {btree_fill:.1%}.")

    severity = "CRITICAL" if critical else ("WARN" if warn else "OK")
    healthy = not critical
    return SqliteForensicReport(
        label=report_label,
        integrity_ok=integrity_ok,
        integrity_messages=tuple(integrity_rows),
        quick_check_ok=quick_ok,
        storage=storage,
        wal=wal_report,
        fts5_reports=tuple(fts_reports),
        severity=severity,
        healthy=healthy,
        findings=tuple(findings),
    )


def build_synthetic_forensic_db(
    db_path: Path,
    *,
    num_docs: int = 40,
    delete_for_freelist: int = 12,
    induce_fts_drift: bool = False,
    keep_active_wal: bool = False,
    corrupt_wal_frame: bool = False,
) -> Path:
    """Create a disposable synthetic WAL+FTS5 SQLite DB for offline verification."""
    conn = sqlite3.connect(db_path)
    snapshot_db: bytes | None = None
    snapshot_wal: bytes | None = None
    try:
        conn.execute("PRAGMA page_size = 4096")
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA wal_autocheckpoint = 0")
        conn.execute(
            "CREATE TABLE archive_docs ("
            "id INTEGER PRIMARY KEY, "
            "url TEXT NOT NULL, "
            "title TEXT NOT NULL, "
            "body TEXT NOT NULL)"
        )
        conn.execute(
            "CREATE VIRTUAL TABLE archive_docs_fts USING fts5("
            "title, body, content='archive_docs', content_rowid='id')"
        )
        conn.execute(
            "CREATE TRIGGER archive_docs_ai AFTER INSERT ON archive_docs BEGIN "
            "INSERT INTO archive_docs_fts(rowid, title, body) "
            "VALUES (new.id, new.title, new.body); END;"
        )
        conn.execute(
            "CREATE TRIGGER archive_docs_ad AFTER DELETE ON archive_docs BEGIN "
            "INSERT INTO archive_docs_fts(archive_docs_fts, rowid, title, body) "
            "VALUES ('delete', old.id, old.title, old.body); END;"
        )
        conn.execute(
            "CREATE TRIGGER archive_docs_au AFTER UPDATE ON archive_docs BEGIN "
            "INSERT INTO archive_docs_fts(archive_docs_fts, rowid, title, body) "
            "VALUES ('delete', old.id, old.title, old.body); "
            "INSERT INTO archive_docs_fts(rowid, title, body) "
            "VALUES (new.id, new.title, new.body); END;"
        )

        # Populate enough payload to allocate multiple pages and exercise freelist.
        padding = " telemetry archive merkle ledger wal checkpoint fts5 token parity" * 12
        for i in range(1, num_docs + 1):
            conn.execute(
                "INSERT INTO archive_docs(id, url, title, body) VALUES (?, ?, ?, ?)",
                (
                    i,
                    f"https://archive.example.invalid/doc/{i}",
                    f"Capture Snapshot {i}",
                    f"Synthetic document {i} shard {i % 7}{padding}",
                ),
            )
        conn.commit()
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")

        # Delete a slice of rows to create real freelist pages & active WAL frames.
        if delete_for_freelist > 0:
            conn.execute(
                "DELETE FROM archive_docs WHERE id <= ?",
                (min(delete_for_freelist, num_docs // 2),),
            )
            conn.commit()

        if induce_fts_drift:
            # Drop triggers temporarily to simulate out-of-band content mutation drift.
            conn.execute("DROP TRIGGER archive_docs_au")
            conn.execute("DROP TRIGGER archive_docs_ad")
            target_id = num_docs
            conn.execute(
                "UPDATE archive_docs SET body = 'completely drifted body content' WHERE id = ?",
                (target_id,),
            )
            conn.execute("DELETE FROM archive_docs WHERE id = ?", (num_docs - 1,))
            conn.commit()
            # Persist FTS5 drift to main DB before any separate WAL tamper test.
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")

        if keep_active_wal or corrupt_wal_frame:
            conn.execute(
                "UPDATE archive_docs SET title = title || ' rev2' WHERE id = ?",
                (max(1, delete_for_freelist + 1),),
            )
            conn.commit()
            # Snapshot main DB + uncheckpointed WAL before close() auto-checkpoints.
            wal_path = Path(f"{db_path}-wal")
            snapshot_db = db_path.read_bytes()
            if wal_path.exists():
                snapshot_wal = wal_path.read_bytes()
    finally:
        conn.close()

    if snapshot_db is not None and snapshot_wal is not None:
        wal_path = Path(f"{db_path}-wal")
        if corrupt_wal_frame and len(snapshot_wal) > WAL_HEADER_SIZE + WAL_FRAME_HEADER_SIZE + 16:
            mutated = bytearray(snapshot_wal)
            flip_pos = WAL_HEADER_SIZE + WAL_FRAME_HEADER_SIZE + 16
            mutated[flip_pos] ^= 0x01
            snapshot_wal = bytes(mutated)
        db_path.write_bytes(snapshot_db)
        wal_path.write_bytes(snapshot_wal)

    return db_path


def run_demo() -> dict[str, Any]:
    """Run deterministic offline SQLite WAL & FTS5 forensic scenarios in a temp dir."""
    fts_spec = (("archive_docs", "archive_docs_fts", "id", ("title", "body")),)
    with tempfile.TemporaryDirectory(prefix="f41_forensics_") as tmpdir:
        tmp = Path(tmpdir)

        # Scenario 1: Healthy WAL + FTS5 DB with active uncheckpointed WAL frames.
        healthy_db = build_synthetic_forensic_db(
            tmp / "healthy.db",
            num_docs=36,
            delete_for_freelist=10,
            induce_fts_drift=False,
            keep_active_wal=True,
            corrupt_wal_frame=False,
        )
        healthy_report = analyze_sqlite_database(
            healthy_db, fts_specs=fts_spec, label="synthetic_healthy.db"
        )

        # Scenario 2: Degraded DB with FTS5 content drift + single-bit WAL corruption.
        degraded_db = build_synthetic_forensic_db(
            tmp / "degraded.db",
            num_docs=36,
            delete_for_freelist=10,
            induce_fts_drift=True,
            corrupt_wal_frame=True,
        )
        degraded_report = analyze_sqlite_database(
            degraded_db, fts_specs=fts_spec, label="synthetic_degraded.db"
        )

    return {
        "module_id": MODULE_META["id"],
        "mode": "OFFLINE_SIMULATION",
        "offline": True,
        "status": MODULE_META["status"],
        "healthy_scenario": {
            "label": healthy_report.label,
            "severity": healthy_report.severity,
            "healthy": healthy_report.healthy,
            "integrity_ok": healthy_report.integrity_ok,
            "page_count": healthy_report.storage.page_count,
            "freelist_count": healthy_report.storage.freelist_count,
            "btree_fill_density": healthy_report.storage.btree_fill_density,
            "wal_active_valid_frames": healthy_report.wal.active_valid_frames,
            "wal_commit_frames": healthy_report.wal.commit_frames,
            "wal_healthy": healthy_report.wal.healthy,
            "fts5_healthy": healthy_report.fts5_reports[0].healthy,
            "fts5_token_parity": healthy_report.fts5_reports[0].token_parity_ratio,
        },
        "degraded_scenario": {
            "label": degraded_report.label,
            "severity": degraded_report.severity,
            "healthy": degraded_report.healthy,
            "wal_corrupt_frames": list(degraded_report.wal.corrupt_frame_indices),
            "fts5_orphan_rowids": list(degraded_report.fts5_reports[0].orphan_rowids),
            "fts5_mismatched_rowids": list(degraded_report.fts5_reports[0].mismatched_token_rowids),
            "fts5_native_integrity_ok": degraded_report.fts5_reports[0].native_integrity_ok,
            "findings_count": len(degraded_report.findings),
        },
    }
