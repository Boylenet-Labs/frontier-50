"""Idea #25: P2P jumbo-frame MTU & TCP MSS clamping consistency validator.

Validates link symmetry, encapsulation headroom (VLAN/VXLAN/WireGuard),
TCP MSS clamping correctness, and computes all-pairs bottleneck Path MTU
(widest-path algorithm) to pinpoint PMTU blackholes and exact remediation clamps.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

MODULE_META: dict[str, Any] = {
    "id": "f25_p2p_mtu_matrix_validator",
    "name": "P2P MTU & MSS Matrix Validator",
    "category": "networking_validation",
    "summary": (
        "Flags asymmetric P2P link MTUs, encap headroom overflows, invalid TCP MSS "
        "clamps, and all-pairs bottleneck PMTU blackholes with remediation clamps."
    ),
    "status": "VERIFIED",
}


@dataclass(frozen=True)
class LinkEndpoint:
    """One side of a point-to-point link."""

    node: str
    iface: str
    mtu: int
    mss_clamp: int | None = None
    ip_tcp_header_bytes: int = 40  # 40 for IPv4+TCP, 60 for IPv6+TCP


@dataclass(frozen=True)
class P2PLink:
    """Point-to-point network link with optional encapsulation overhead."""

    link_id: str
    a: LinkEndpoint
    b: LinkEndpoint
    vlan_overhead_bytes: int = 0
    encap_overhead_bytes: int = 0
    icmp_frag_needed_blocked: bool = False

    @property
    def total_overhead(self) -> int:
        return self.vlan_overhead_bytes + self.encap_overhead_bytes

    @property
    def effective_mtu_a_to_b(self) -> int:
        return self.a.mtu - self.total_overhead

    @property
    def effective_mtu_b_to_a(self) -> int:
        return self.b.mtu - self.total_overhead

    @property
    def bottleneck_mtu(self) -> int:
        return min(self.effective_mtu_a_to_b, self.effective_mtu_b_to_a)


def _compute_widest_paths(
    nodes: list[str],
    links: tuple[P2PLink, ...],
) -> tuple[dict[tuple[str, str], int], dict[tuple[str, str], list[str]]]:
    """Floyd-Warshall max-min bottleneck MTU and link_id trace for all node pairs."""
    dist: dict[tuple[str, str], int] = {}
    path_links: dict[tuple[str, str], list[str]] = {}
    for u in nodes:
        dist[(u, u)] = 65535
        path_links[(u, u)] = []

    for link in links:
        # Both directions must fit the receiver's RX MTU and sender's TX MTU minus overhead.
        bneck = link.bottleneck_mtu
        prev_ab = dist.get((link.a.node, link.b.node))
        if prev_ab is None or bneck > prev_ab:
            dist[(link.a.node, link.b.node)] = bneck
            path_links[(link.a.node, link.b.node)] = [link.link_id]
        prev_ba = dist.get((link.b.node, link.a.node))
        if prev_ba is None or bneck > prev_ba:
            dist[(link.b.node, link.a.node)] = bneck
            path_links[(link.b.node, link.a.node)] = [link.link_id]

    for k in nodes:
        for i in nodes:
            ik = dist.get((i, k))
            if ik is None:
                continue
            for j in nodes:
                kj = dist.get((k, j))
                if kj is None:
                    continue
                cand = min(ik, kj)
                prev_ij = dist.get((i, j))
                if prev_ij is None or cand > prev_ij:
                    dist[(i, j)] = cand
                    path_links[(i, j)] = path_links[(i, k)] + path_links[(k, j)]
    return dist, path_links


def validate_mtu_matrix(
    links: tuple[P2PLink, ...],
    *,
    host_send_mtu: dict[str, int] | None = None,
    ipv6_min_mtu: int = 1280,
) -> dict[str, Any]:
    """Validate P2P links for asymmetry, encap overflow, MSS clamping, and PMTU blackholes."""
    if not links:
        raise ValueError("At least one P2P link is required.")
    link_map = {lnk.link_id: lnk for lnk in links}
    if len(link_map) != len(links):
        raise ValueError("Duplicate link_id detected.")

    nodes = sorted({lnk.a.node for lnk in links} | {lnk.b.node for lnk in links})
    findings: list[dict[str, Any]] = []
    node_max_egress: dict[str, int] = {n: 0 for n in nodes}

    for lnk in links:
        if lnk.a.mtu <= 0 or lnk.b.mtu <= 0:
            raise ValueError(f"Link {lnk.link_id} MTU must be positive.")
        if lnk.vlan_overhead_bytes < 0 or lnk.encap_overhead_bytes < 0:
            raise ValueError(f"Link {lnk.link_id} overheads cannot be negative.")
        node_max_egress[lnk.a.node] = max(node_max_egress[lnk.a.node], lnk.a.mtu)
        node_max_egress[lnk.b.node] = max(node_max_egress[lnk.b.node], lnk.b.mtu)

        if lnk.a.mtu != lnk.b.mtu:
            findings.append(
                {
                    "severity": "ERROR",
                    "code": "ASYMMETRIC_MTU",
                    "link_id": lnk.link_id,
                    "detail": (
                        f"{lnk.a.node}:{lnk.a.iface} MTU {lnk.a.mtu} != "
                        f"{lnk.b.node}:{lnk.b.iface} MTU {lnk.b.mtu}"
                    ),
                    "recommended_mtu": min(lnk.a.mtu, lnk.b.mtu),
                }
            )

        bneck = lnk.bottleneck_mtu
        if bneck < ipv6_min_mtu:
            findings.append(
                {
                    "severity": "CRITICAL",
                    "code": "SUB_MINIMUM_EFFECTIVE_MTU",
                    "link_id": lnk.link_id,
                    "detail": f"Effective MTU {bneck} after overhead {lnk.total_overhead} < {ipv6_min_mtu}",
                    "recommended_underlay_mtu": ipv6_min_mtu + lnk.total_overhead,
                }
            )

        for ep in (lnk.a, lnk.b):
            expected_mss = bneck - ep.ip_tcp_header_bytes
            if expected_mss <= 0:
                findings.append(
                    {
                        "severity": "CRITICAL",
                        "code": "INVALID_MSS_CEILING",
                        "link_id": lnk.link_id,
                        "node": ep.node,
                        "detail": f"Computed max MSS {expected_mss} is non-positive.",
                    }
                )
            elif ep.mss_clamp is not None and ep.mss_clamp <= 0:
                findings.append(
                    {
                        "severity": "ERROR",
                        "code": "INVALID_MSS_CLAMP",
                        "link_id": lnk.link_id,
                        "node": ep.node,
                        "configured_mss": ep.mss_clamp,
                        "expected_max_mss": expected_mss,
                        "detail": (
                            f"{ep.node}:{ep.iface} MSS clamp {ep.mss_clamp} must be positive."
                        ),
                    }
                )
            elif ep.mss_clamp is not None and ep.mss_clamp > expected_mss:
                findings.append(
                    {
                        "severity": "ERROR",
                        "code": "MSS_CLAMP_TOO_LARGE",
                        "link_id": lnk.link_id,
                        "node": ep.node,
                        "configured_mss": ep.mss_clamp,
                        "expected_max_mss": expected_mss,
                        "detail": (
                            f"{ep.node}:{ep.iface} MSS clamp {ep.mss_clamp} exceeds "
                            f"safe ceiling {expected_mss}."
                        ),
                    }
                )
            elif ep.mss_clamp is not None and ep.mss_clamp < expected_mss - 200:
                findings.append(
                    {
                        "severity": "WARN",
                        "code": "MSS_CLAMP_SUBOPTIMAL",
                        "link_id": lnk.link_id,
                        "node": ep.node,
                        "configured_mss": ep.mss_clamp,
                        "expected_max_mss": expected_mss,
                        "detail": f"{ep.node}:{ep.iface} over-clamped by {expected_mss - ep.mss_clamp} B.",
                    }
                )
            elif ep.mss_clamp is None and (lnk.encap_overhead_bytes > 0 or lnk.a.mtu != lnk.b.mtu):
                findings.append(
                    {
                        "severity": "WARN",
                        "code": "MISSING_MSS_CLAMP",
                        "link_id": lnk.link_id,
                        "node": ep.node,
                        "expected_max_mss": expected_mss,
                        "detail": (
                            f"Encap/asymmetric link {lnk.link_id} lacks MSS clamp; "
                            f"recommend {expected_mss}."
                        ),
                    }
                )

    send_mtus = {n: host_send_mtu.get(n, node_max_egress[n]) for n in nodes} if host_send_mtu else node_max_egress
    widest, trace = _compute_widest_paths(nodes, links)
    blackholes: list[dict[str, Any]] = []

    for src in nodes:
        for dst in nodes:
            if src == dst or (src, dst) not in widest:
                continue
            path_mtu = widest[(src, dst)]
            if send_mtus[src] <= path_mtu:
                continue
            hops = trace[(src, dst)]
            narrow_links = [lid for lid in hops if link_map[lid].bottleneck_mtu < send_mtus[src]]
            icmp_blocked = any(link_map[lid].icmp_frag_needed_blocked for lid in hops)
            clamped_on_narrow = bool(narrow_links) and all(
                ep.mss_clamp is not None
                and 0 < ep.mss_clamp <= path_mtu - ep.ip_tcp_header_bytes
                for lid in narrow_links
                for ep in (link_map[lid].a, link_map[lid].b)
            )
            if icmp_blocked and not clamped_on_narrow:
                rec_mss_v4 = path_mtu - 40
                rec_mss_v6 = path_mtu - 60
                bh = {
                    "src": src,
                    "dst": dst,
                    "src_mtu": send_mtus[src],
                    "path_bottleneck_mtu": path_mtu,
                    "blackhole_range_bytes": [path_mtu + 1, send_mtus[src]],
                    "path_links": hops,
                    "recommended_mss_clamp_ipv4": rec_mss_v4,
                    "recommended_mss_clamp_ipv6": rec_mss_v6,
                }
                blackholes.append(bh)
                findings.append(
                    {
                        "severity": "CRITICAL",
                        "code": "PMTU_BLACKHOLE",
                        "detail": (
                            f"{src}->{dst} sends {send_mtus[src]}B across {path_mtu}B bottleneck "
                            f"with ICMP Frag-Needed blocked and inadequate MSS clamp."
                        ),
                        **bh,
                    }
                )

    blackholes.sort(key=lambda b: (b["path_bottleneck_mtu"], b["src"], b["dst"]))

    severity_counts = {"CRITICAL": 0, "ERROR": 0, "WARN": 0}
    for f in findings:
        severity_counts[f["severity"]] = severity_counts.get(f["severity"], 0) + 1

    return {
        "nodes": nodes,
        "link_count": len(links),
        "consistent": len(findings) == 0,
        "has_pmtu_blackhole": len(blackholes) > 0,
        "severity_counts": severity_counts,
        "blackholes": blackholes,
        "findings": findings,
        "widest_path_mtu": {f"{u}->{v}": m for (u, v), m in sorted(widest.items()) if u != v},
    }


def run_demo() -> dict[str, Any]:
    """Deterministic offline check on a faulty jumbo/WG topology vs fixed matrix."""
    faulty = (
        P2PLink(
            link_id="usbc-core",
            a=LinkEndpoint("hub", "usbc0", mtu=9000, mss_clamp=8960),
            b=LinkEndpoint("edge-a", "usbc0", mtu=9000, mss_clamp=8960),
        ),
        P2PLink(
            link_id="p2p-asym",
            a=LinkEndpoint("edge-a", "enp1s0", mtu=9000, mss_clamp=None),
            b=LinkEndpoint("edge-b", "enp1s0", mtu=1500, mss_clamp=1460),
            icmp_frag_needed_blocked=True,
        ),
        P2PLink(
            link_id="wg-overlay",
            a=LinkEndpoint("edge-b", "wg0", mtu=1420, mss_clamp=1420),
            b=LinkEndpoint("remote", "wg0", mtu=1420, mss_clamp=1380),
            encap_overhead_bytes=0,
        ),
    )
    fixed = (
        P2PLink(
            link_id="usbc-core",
            a=LinkEndpoint("hub", "usbc0", mtu=9000, mss_clamp=8960),
            b=LinkEndpoint("edge-a", "usbc0", mtu=9000, mss_clamp=8960),
        ),
        P2PLink(
            link_id="p2p-sym",
            a=LinkEndpoint("edge-a", "enp1s0", mtu=1500, mss_clamp=1380),
            b=LinkEndpoint("edge-b", "enp1s0", mtu=1500, mss_clamp=1380),
            icmp_frag_needed_blocked=True,
        ),
        P2PLink(
            link_id="wg-overlay",
            a=LinkEndpoint("edge-b", "wg0", mtu=1420, mss_clamp=1380),
            b=LinkEndpoint("remote", "wg0", mtu=1420, mss_clamp=1380),
        ),
    )
    return {
        "module_id": MODULE_META["id"],
        "mode": "offline_simulation",
        "offline": True,
        "faulty_audit": validate_mtu_matrix(faulty),
        "fixed_audit": validate_mtu_matrix(fixed),
    }
