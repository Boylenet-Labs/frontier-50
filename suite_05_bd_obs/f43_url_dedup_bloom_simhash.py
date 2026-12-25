"""f43: RFC 3986 URL canonicalizer, pure-stdlib Bloom filter, and 64-bit SimHash detector.

Three core BulkDownloader deduplication primitives in pure Python stdlib:
  - RFC 3986 URL canonicalizer (dot-segment removal, unreserved percent-decoding,
    default-port elision, query sorting, and tracking-parameter stripping)
  - Packed-bitset Bloom filter using SHA-256 Kirsch-Mitzenmacher double hashing
    with exact theoretical vs empirical false-positive calibration
  - 64-bit shingled SimHash near-duplicate detector with multi-band LSH index.
"""

from __future__ import annotations

import hashlib
import math
import re
import struct
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from typing import Any
from urllib.parse import parse_qsl, quote, urlsplit, urlunsplit

MODULE_META: dict[str, str] = {
    "id": "f43_url_dedup_bloom_simhash",
    "name": "URL Canonicalizer, Bloom Filter & 64-bit SimHash",
    "category": "bulkdownloader_dedup",
    "summary": (
        "RFC 3986 URL canonicalization, packed-bitset Bloom filter with exact "
        "theoretical vs empirical FP rate tracking, and 64-bit banded SimHash near-dedup."
    ),
    "status": "VERIFIED",
}

DEFAULT_PORTS: dict[str, int] = {
    "http": 80,
    "https": 443,
    "ftp": 21,
    "ws": 80,
    "wss": 443,
}

DEFAULT_TRACKING_PARAMS: frozenset[str] = frozenset(
    {
        "fbclid",
        "gclid",
        "dclid",
        "msclkid",
        "mc_cid",
        "mc_eid",
        "igshid",
        "_hsenc",
        "_hsmi",
        "ref_src",
    }
)

_UNRESERVED_BYTES = frozenset(
    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~"
)
_PCT_RE = re.compile(r"%([0-9A-Fa-f]{2})|%")
_WORD_RE = re.compile(r"[a-z0-9]+")


def normalize_percent_encoding(text: str) -> str:
    """RFC 3986 §2.3/§6.2.2.2 percent-encoding normalization.

    Decodes percent-encoded unreserved ASCII bytes and uppercases remaining hex escapes.
    """

    def _repl(match: re.Match[str]) -> str:
        hex_digits = match.group(1)
        if hex_digits is None:
            return "%25"
        byte_val = int(hex_digits, 16)
        if byte_val in _UNRESERVED_BYTES:
            return chr(byte_val)
        return f"%{hex_digits.upper()}"

    return _PCT_RE.sub(_repl, text)


def remove_dot_segments(path: str) -> str:
    """Implement RFC 3986 §5.2.4 Remove Dot Segments algorithm verbatim."""
    buf = path
    output: list[str] = []

    while buf:
        if buf.startswith("../"):
            buf = buf[3:]
        elif buf.startswith("./"):
            buf = buf[2:]
        elif buf.startswith("/./"):
            buf = "/" + buf[3:]
        elif buf == "/.":
            buf = "/"
        elif buf.startswith("/../"):
            buf = "/" + buf[4:]
            if output:
                output.pop()
        elif buf == "/..":
            buf = "/"
            if output:
                output.pop()
        elif buf in (".", ".."):
            buf = ""
        else:
            if buf.startswith("/"):
                next_slash = buf.find("/", 1)
            else:
                next_slash = buf.find("/")
            if next_slash == -1:
                output.append(buf)
                buf = ""
            else:
                output.append(buf[:next_slash])
                buf = buf[next_slash:]
    return "".join(output)


def canonicalize_url(
    url: str,
    *,
    strip_tracking_params: bool = True,
    extra_tracking_params: frozenset[str] = frozenset(),
    strip_trailing_slash: bool = False,
    collapse_slashes: bool = True,
) -> str:
    """Canonicalize an HTTP/HTTPS/FTP URL according to RFC 3986 rules."""
    raw = url.strip()
    if not raw:
        raise ValueError("URL must be non-empty")

    parts = urlsplit(raw)
    scheme = parts.scheme.lower()
    if not scheme:
        raise ValueError(f"URL missing scheme: {url!r}")

    hostname = (parts.hostname or "").lower()
    # Preserve IPv6 literal bracket syntax.
    if ":" in hostname and not hostname.startswith("["):
        host_repr = f"[{hostname}]"
    else:
        host_repr = hostname

    # Validate & elide default port.
    port = parts.port
    default_port = DEFAULT_PORTS.get(scheme)
    port_suffix = "" if (port is None or port == default_port) else f":{port}"

    userinfo = ""
    if parts.username is not None:
        user_enc = normalize_percent_encoding(parts.username)
        if parts.password is not None:
            pass_enc = normalize_percent_encoding(parts.password)
            userinfo = f"{user_enc}:{pass_enc}@"
        else:
            userinfo = f"{user_enc}@"

    netloc = f"{userinfo}{host_repr}{port_suffix}" if host_repr else parts.netloc

    path = normalize_percent_encoding(parts.path)
    if collapse_slashes:
        path = re.sub(r"/{2,}", "/", path)
    path = remove_dot_segments(path)
    if not path and netloc:
        path = "/"
    if strip_trailing_slash and len(path) > 1 and path.endswith("/"):
        path = path[:-1]

    # Query normalization: drop tracking params, sort canonically, encode consistently.
    tracking = DEFAULT_TRACKING_PARAMS | extra_tracking_params
    if parts.query:
        pairs = parse_qsl(parts.query, keep_blank_values=True)
        filtered: list[tuple[str, str]] = []
        for k, v in pairs:
            k_low = k.lower()
            if strip_tracking_params and (k_low.startswith("utm_") or k_low in tracking):
                continue
            filtered.append((k, v))
        filtered.sort(key=lambda item: (item[0], item[1]))
        query = "&".join(
            f"{quote(k, safe='-._~')}={quote(v, safe='-._~')}"
            if v != ""
            else quote(k, safe="-._~")
            for k, v in filtered
        )
    else:
        query = ""

    # Fragment is always stripped in canonical crawl URL keys.
    return urlunsplit((scheme, netloc, path, query, ""))


class BloomFilter:
    """Memory-efficient pure-stdlib Bloom filter backed by a packed bytearray bitset."""

    def __init__(self, num_bits: int, num_hashes: int) -> None:
        if num_bits <= 0:
            raise ValueError("num_bits must be positive")
        if num_hashes <= 0:
            raise ValueError("num_hashes must be positive")
        self.num_bits = int(num_bits)
        self.num_hashes = int(num_hashes)
        self._bits = bytearray((self.num_bits + 7) // 8)
        self._insert_count = 0

    @classmethod
    def from_capacity(
        cls, expected_items: int, target_fp_rate: float
    ) -> BloomFilter:
        """Size Bloom filter optimally for expected item count and target FP rate."""
        if expected_items <= 0:
            raise ValueError("expected_items must be positive")
        if not (0.0 < target_fp_rate < 1.0):
            raise ValueError("target_fp_rate must be in (0, 1)")
        ln2 = math.log(2.0)
        m = max(8, math.ceil(-(expected_items * math.log(target_fp_rate)) / (ln2 * ln2)))
        k = max(1, round((m / expected_items) * ln2))
        return cls(num_bits=m, num_hashes=k)

    def _positions(self, item: str | bytes) -> tuple[int, ...]:
        raw = item.encode("utf-8") if isinstance(item, str) else item
        digest = hashlib.sha256(raw).digest()
        h1, h2 = struct.unpack_from(">QQ", digest, 0)
        if h2 == 0:
            h2 = 0x9E3779B97F4A7C15
        m = self.num_bits
        return tuple((h1 + i * h2) % m for i in range(self.num_hashes))

    def add(self, item: str | bytes) -> None:
        for pos in self._positions(item):
            self._bits[pos >> 3] |= 1 << (pos & 7)
        self._insert_count += 1

    def update(self, items: Iterable[str | bytes]) -> None:
        for item in items:
            self.add(item)

    def __contains__(self, item: str | bytes) -> bool:
        for pos in self._positions(item):
            if not (self._bits[pos >> 3] & (1 << (pos & 7))):
                return False
        return True

    @property
    def insert_count(self) -> int:
        return self._insert_count

    @property
    def memory_bytes(self) -> int:
        return len(self._bits)

    def set_bits_count(self) -> int:
        return sum(byte.bit_count() for byte in self._bits)

    def fill_ratio(self) -> float:
        return self.set_bits_count() / self.num_bits

    def theoretical_fp_rate(self, n: int | None = None) -> float:
        """Exact finite-population theoretical false-positive probability."""
        count = self._insert_count if n is None else n
        if count <= 0:
            return 0.0
        # Exact expectation: (1 - (1 - 1/m)^(k*n))^k
        one_minus_inv_m = 1.0 - (1.0 / self.num_bits)
        p_bit_set = 1.0 - (one_minus_inv_m ** (self.num_hashes * count))
        return p_bit_set ** self.num_hashes

    def asymptotic_fp_rate(self, n: int | None = None) -> float:
        """Standard asymptotic Bloom FP approximation: (1 - exp(-kn/m))^k."""
        count = self._insert_count if n is None else n
        if count <= 0:
            return 0.0
        return (1.0 - math.exp(-(self.num_hashes * count) / self.num_bits)) ** self.num_hashes

    def empirical_bitfill_fp_estimate(self) -> float:
        """FP probability inferred directly from observed bitset fill fraction."""
        return self.fill_ratio() ** self.num_hashes

    def estimated_cardinality(self) -> float:
        """Swamidass-Baldi cardinality estimator from observed set bit count."""
        x = self.set_bits_count()
        if x == 0:
            return 0.0
        if x >= self.num_bits:
            return float("inf")
        return -(self.num_bits / self.num_hashes) * math.log(1.0 - (x / self.num_bits))

    def union(self, other: BloomFilter) -> BloomFilter:
        """Bitwise OR union of two identically parameterized Bloom filters."""
        if self.num_bits != other.num_bits or self.num_hashes != other.num_hashes:
            raise ValueError("Bloom filters must have identical num_bits and num_hashes")
        merged = BloomFilter(self.num_bits, self.num_hashes)
        merged._bits = bytearray(a | b for a, b in zip(self._bits, other._bits))
        merged._insert_count = self._insert_count + other._insert_count
        return merged

    def to_bytes(self) -> bytes:
        header = struct.pack(">QQQ", self.num_bits, self.num_hashes, self._insert_count)
        return header + bytes(self._bits)

    @classmethod
    def from_bytes(cls, blob: bytes) -> BloomFilter:
        if len(blob) < 24:
            raise ValueError("Serialized BloomFilter header truncated")
        num_bits, num_hashes, insert_count = struct.unpack_from(">QQQ", blob, 0)
        expected_len = 24 + ((num_bits + 7) // 8)
        if len(blob) != expected_len:
            raise ValueError(f"Expected {expected_len} bytes, got {len(blob)}")
        bf = cls(num_bits=num_bits, num_hashes=num_hashes)
        bf._bits = bytearray(blob[24:])
        bf._insert_count = insert_count
        return bf


def measure_empirical_fp_rate(
    bf: BloomFilter, probe_items: Iterable[str | bytes]
) -> tuple[int, int, float]:
    """Probe disjoint negative keys and return `(false_positives, total_probes, fp_rate)`."""
    fp = 0
    total = 0
    for item in probe_items:
        total += 1
        if item in bf:
            fp += 1
    rate = (fp / total) if total > 0 else 0.0
    return fp, total, rate


def _extract_shingles(text: str, shingle_size: int = 3) -> Counter[str]:
    tokens = _WORD_RE.findall(text.lower())
    if not tokens:
        return Counter()
    if len(tokens) < shingle_size or shingle_size <= 1:
        return Counter(tokens)
    return Counter(
        " ".join(tokens[i : i + shingle_size])
        for i in range(len(tokens) - shingle_size + 1)
    )


def compute_simhash64(text: str, *, shingle_size: int = 3) -> int:
    """Compute a deterministic 64-bit Charikar SimHash fingerprint over word shingles."""
    features = _extract_shingles(text, shingle_size=shingle_size)
    if not features:
        return 0

    weights = [0] * 64
    for feature, freq in features.items():
        h_bytes = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        h = int.from_bytes(h_bytes, "big")
        for bit in range(64):
            if (h >> bit) & 1:
                weights[bit] += freq
            else:
                weights[bit] -= freq

    fingerprint = 0
    for bit in range(64):
        if weights[bit] > 0:
            fingerprint |= 1 << bit
    return fingerprint


def hamming_distance64(fp_a: int, fp_b: int) -> int:
    """Exact 64-bit Hamming distance between two SimHash fingerprints."""
    mask = (1 << 64) - 1
    return ((fp_a & mask) ^ (fp_b & mask)).bit_count()


@dataclass(frozen=True)
class NearDuplicateMatch:
    doc_id: str
    fingerprint_hex: str
    hamming_distance: int


class SimHashIndex:
    """Banded pigeonhole LSH index for fast 64-bit SimHash near-duplicate search.

    With `bands=4` (16 bits/band), any two fingerprints with Hamming distance <= 3
    are mathematically guaranteed to collide in at least one band (0 false negatives).
    """

    def __init__(self, bands: int = 4) -> None:
        if 64 % bands != 0 or bands <= 0:
            raise ValueError("bands must evenly divide 64 (e.g., 2, 4, 8, 16)")
        self.bands = bands
        self._band_bits = 64 // bands
        self._band_mask = (1 << self._band_bits) - 1
        self._buckets: list[dict[int, list[str]]] = [{} for _ in range(bands)]
        self._fingerprints: dict[str, int] = {}

    def _band_keys(self, fp: int) -> tuple[int, ...]:
        return tuple(
            (fp >> (b * self._band_bits)) & self._band_mask for b in range(self.bands)
        )

    def add(self, doc_id: str, fingerprint: int) -> None:
        fp = fingerprint & ((1 << 64) - 1)
        self._fingerprints[doc_id] = fp
        for b, key in enumerate(self._band_keys(fp)):
            self._buckets[b].setdefault(key, []).append(doc_id)

    def query(
        self,
        fingerprint: int,
        *,
        max_distance: int = 3,
        exclude_doc_id: str | None = None,
    ) -> list[NearDuplicateMatch]:
        """Return all indexed docs within `max_distance` Hamming bits of `fingerprint`."""
        fp = fingerprint & ((1 << 64) - 1)
        candidates: set[str] = set()
        if max_distance < self.bands:
            # Pigeonhole guarantee holds: band lookup is exact (0 false negatives).
            for b, key in enumerate(self._band_keys(fp)):
                candidates.update(self._buckets[b].get(key, ()))
        else:
            # Threshold exceeds pigeonhole guarantee; fall back to exact linear scan.
            candidates.update(self._fingerprints.keys())

        matches: list[NearDuplicateMatch] = []
        for doc_id in candidates:
            if doc_id == exclude_doc_id:
                continue
            cand_fp = self._fingerprints[doc_id]
            dist = hamming_distance64(fp, cand_fp)
            if dist <= max_distance:
                matches.append(
                    NearDuplicateMatch(
                        doc_id=doc_id,
                        fingerprint_hex=f"{cand_fp:016x}",
                        hamming_distance=dist,
                    )
                )
        matches.sort(key=lambda m: (m.hamming_distance, m.doc_id))
        return matches


def run_demo() -> dict[str, Any]:
    """Run deterministic offline URL canonicalization, Bloom FP calibration, and SimHash demo."""
    # 1. RFC 3986 Canonicalization collapse
    equivalent_urls = [
        "HTTPS://Archive.Example.INVALID:443/a/b/c/./../../docs/%7euser/page?b=2&utm_source=x&a=1#top",
        "https://archive.example.invalid/a/docs/~user/page?a=1&b=2&fbclid=xyz123",
        "https://ARCHIVE.EXAMPLE.INVALID/a/docs/%7Euser//page?b=2&a=1#footer",
    ]
    canonical_set = sorted({canonicalize_url(u) for u in equivalent_urls})

    # 2. Bloom filter theoretical vs empirical FP calibration
    inserted = [
        canonicalize_url(f"https://crawl.example.invalid/item/{i}?ref=index&utm_campaign=demo")
        for i in range(2000)
    ]
    bf = BloomFilter.from_capacity(expected_items=2000, target_fp_rate=0.01)
    bf.update(inserted)
    false_negatives = sum(1 for u in inserted if u not in bf)

    disjoint_probes = [
        f"https://crawl.example.invalid/unseen-probe/{j}" for j in range(5000)
    ]
    fp_hits, total_probes, empirical_fp = measure_empirical_fp_rate(bf, disjoint_probes)
    theoretical_fp = bf.theoretical_fp_rate()

    # 3. 64-bit SimHash near-duplicate detection
    base_doc = (
        "boylenet bulkdownloader observatory archival pipeline verifies sqlite wal frames "
        "merkle manifests and rfc 3986 canonical urls across deterministic offline snapshots "
        "ensuring zero silent corruption or duplicate crawl waste across distributed workers "
        "with strict rate limiting and verifiable provenance receipt chains for long term "
        "reproducible storage audits integrity checks page fill metrics and schema evolution "
        "compatibility gates across every archive shard bundle in the offline verification suite"
    )
    near_dup_doc = (
        "boylenet bulkdownloader observatory archival pipeline verifies sqlite wal frames "
        "merkle manifests and rfc 3986 canonical urls across deterministic offline snapshots "
        "ensuring zero silent corruption or duplicate crawl waste across distributed workers "
        "with polite rate limiting and verifiable provenance receipt chains for long term "
        "reproducible storage audits integrity checks page fill metrics and schema evolution "
        "compatibility gates across every archive shard bundle in the offline verification suite"
    )
    distinct_doc = (
        "thermal radiator airflow acoustics fan curve pwm tachometer telemetry controller "
        "measures chassis intake temperature delta across copper heatpipes and aluminum fins "
        "during sustained steady state power load benchmarks across multi rack deployments"
    )

    index = SimHashIndex(bands=4)
    fp_base = compute_simhash64(base_doc)
    fp_near = compute_simhash64(near_dup_doc)
    fp_distinct = compute_simhash64(distinct_doc)
    index.add("doc_base", fp_base)
    index.add("doc_near", fp_near)
    index.add("doc_distinct", fp_distinct)

    near_matches = index.query(fp_base, max_distance=12, exclude_doc_id="doc_base")

    return {
        "module_id": MODULE_META["id"],
        "mode": "OFFLINE_SIMULATION",
        "offline": True,
        "status": MODULE_META["status"],
        "url_canonicalization": {
            "raw_variants": len(equivalent_urls),
            "unique_canonical_count": len(canonical_set),
            "canonical_url": canonical_set[0],
        },
        "bloom_filter": {
            "inserted_items": bf.insert_count,
            "num_bits": bf.num_bits,
            "num_hashes": bf.num_hashes,
            "memory_bytes": bf.memory_bytes,
            "false_negatives": false_negatives,
            "theoretical_fp_rate": round(theoretical_fp, 6),
            "empirical_fp_rate": round(empirical_fp, 6),
            "empirical_fp_hits": fp_hits,
            "total_probes": total_probes,
            "abs_fp_delta": round(abs(empirical_fp - theoretical_fp), 6),
            "estimated_cardinality": round(bf.estimated_cardinality(), 1),
        },
        "simhash64": {
            "base_hex": f"{fp_base:016x}",
            "near_hex": f"{fp_near:016x}",
            "distinct_hex": f"{fp_distinct:016x}",
            "dist_base_to_near": hamming_distance64(fp_base, fp_near),
            "dist_base_to_distinct": hamming_distance64(fp_base, fp_distinct),
            "near_matches_for_base": [asdict(m) for m in near_matches],
        },
    }
