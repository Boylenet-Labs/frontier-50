"""Idea #21: 10G USB-C ring graph-theoretic resilience analyzer.

Computes exact edge min-cut (Stoer-Wagner), biconnectivity / articulation points /
bridges (Tarjan), exact vertex connectivity (for moderate graphs), diameter, and
exhaustive 1- and 2-link/node failure OSPF reroute hop inflation, including
comparisons between pure rings and Mobius-chord rings.
"""

from __future__ import annotations

import heapq
import itertools
import math
from dataclasses import dataclass
from typing import Any

MODULE_META: dict[str, Any] = {
    "id": "f21_usbc_ring_resilience",
    "name": "USB-C Ring Resilience Analyzer",
    "category": "networking_topology",
    "summary": (
        "Exact Stoer-Wagner min-cut, Tarjan biconnectivity, vertex connectivity, "
        "diameter, and exhaustive 1/2-link and 1/2-node failure OSPF reroute "
        "inflation for 10G USB-C rings with optional Mobius chords."
    ),
    "status": "VERIFIED",
}


@dataclass(frozen=True)
class RingEdge:
    """Undirected link in a USB-C ring topology."""

    u: str
    v: str
    cost: int = 1
    bandwidth_gbps: float = 10.0
    kind: str = "ring"

    def normalized(self) -> tuple[str, str]:
        return (self.u, self.v) if self.u <= self.v else (self.v, self.u)


@dataclass(frozen=True)
class RingGraph:
    """Validated undirected graph representation."""

    nodes: tuple[str, ...]
    edges: tuple[RingEdge, ...]

    def __post_init__(self) -> None:
        node_set = set(self.nodes)
        if len(node_set) != len(self.nodes):
            raise ValueError("Duplicate node names are not allowed.")
        seen: set[tuple[str, str]] = set()
        for edge in self.edges:
            if edge.u not in node_set or edge.v not in node_set:
                raise ValueError(f"Edge references unknown node: {edge}")
            if edge.u == edge.v:
                raise ValueError(f"Self-loop is not supported: {edge}")
            if edge.cost <= 0:
                raise ValueError(f"Edge cost must be positive: {edge}")
            if not math.isfinite(edge.bandwidth_gbps) or edge.bandwidth_gbps <= 0:
                raise ValueError(f"Edge bandwidth must be finite and positive: {edge}")
            pair = edge.normalized()
            if pair in seen:
                raise ValueError(f"Duplicate parallel edge between {pair}")
            seen.add(pair)

    def adjacency(
        self,
        excluded_nodes: frozenset[str] = frozenset(),
        excluded_edges: frozenset[tuple[str, str]] = frozenset(),
    ) -> dict[str, list[tuple[str, int, float]]]:
        adj: dict[str, list[tuple[str, int, float]]] = {
            n: [] for n in self.nodes if n not in excluded_nodes
        }
        for e in self.edges:
            if e.u in excluded_nodes or e.v in excluded_nodes:
                continue
            if e.normalized() in excluded_edges:
                continue
            adj[e.u].append((e.v, e.cost, e.bandwidth_gbps))
            adj[e.v].append((e.u, e.cost, e.bandwidth_gbps))
        return adj


def build_ring(
    node_count: int,
    *,
    mobius_chords: bool = False,
    prefix: str = "r",
    bandwidth_gbps: float = 10.0,
) -> RingGraph:
    """Build a pure ring C_n or a ring augmented with Mobius antipodal chords."""
    if node_count < 3:
        raise ValueError("Ring topology requires at least 3 nodes.")
    nodes = tuple(f"{prefix}{i}" for i in range(node_count))
    edges: list[RingEdge] = []
    seen: set[tuple[str, str]] = set()
    for i in range(node_count):
        u = nodes[i]
        v = nodes[(i + 1) % node_count]
        pair = (u, v) if u <= v else (v, u)
        if pair not in seen:
            edges.append(RingEdge(u=u, v=v, cost=1, bandwidth_gbps=bandwidth_gbps, kind="ring"))
            seen.add(pair)
    if mobius_chords:
        step = node_count // 2
        for i in range(node_count):
            u = nodes[i]
            v = nodes[(i + step) % node_count]
            pair = (u, v) if u <= v else (v, u)
            if u != v and pair not in seen:
                edges.append(
                    RingEdge(u=u, v=v, cost=1, bandwidth_gbps=bandwidth_gbps, kind="mobius_chord")
                )
                seen.add(pair)
    return RingGraph(nodes=nodes, edges=tuple(edges))


def connected_components(adj: dict[str, list[tuple[str, int, float]]]) -> list[list[str]]:
    """Return sorted connected components of an adjacency dict."""
    visited: set[str] = set()
    comps: list[list[str]] = []
    for start in sorted(adj):
        if start in visited:
            continue
        stack = [start]
        visited.add(start)
        comp: list[str] = []
        while stack:
            node = stack.pop()
            comp.append(node)
            for nbr, _, _ in adj[node]:
                if nbr not in visited:
                    visited.add(nbr)
                    stack.append(nbr)
        comps.append(sorted(comp))
    return comps


def stoer_wagner_min_cut(graph: RingGraph, *, use_bandwidth: bool = False) -> float:
    """Compute exact global minimum cut using the Stoer-Wagner algorithm."""
    n = len(graph.nodes)
    if n <= 1:
        return 0.0
    adj_check = graph.adjacency()
    if len(connected_components(adj_check)) > 1:
        return 0.0

    idx_of = {node: i for i, node in enumerate(graph.nodes)}
    weights: list[list[float]] = [[0.0] * n for _ in range(n)]
    for e in graph.edges:
        w = e.bandwidth_gbps if use_bandwidth else 1.0
        i, j = idx_of[e.u], idx_of[e.v]
        weights[i][j] += w
        weights[j][i] += w

    active = list(range(n))
    best = math.inf
    while len(active) > 1:
        added = [False] * n
        dist = [0.0] * n
        prev = -1
        last = -1
        for _ in range(len(active)):
            sel = -1
            sel_w = -1.0
            for v in active:
                if not added[v] and dist[v] > sel_w:
                    sel_w = dist[v]
                    sel = v
            prev = last
            last = sel
            added[last] = True
            for v in active:
                if not added[v]:
                    dist[v] += weights[last][v]
        best = min(best, dist[last])
        # Contract `last` into `prev`
        for v in active:
            if v != prev and v != last:
                weights[prev][v] += weights[last][v]
                weights[v][prev] = weights[prev][v]
        active.remove(last)
    return 0.0 if math.isinf(best) else round(best, 6)


def tarjan_biconnectivity(graph: RingGraph) -> dict[str, Any]:
    """Find articulation points, bridges, and biconnected components via Tarjan."""
    adj = graph.adjacency()
    disc: dict[str, int] = {}
    low: dict[str, int] = {}
    parent: dict[str, str | None] = {}
    timer = 0
    articulation: set[str] = set()
    bridges: list[tuple[str, str]] = []
    edge_stack: list[tuple[str, str]] = []
    bccs: list[list[str]] = []

    def dfs(u: str) -> None:
        nonlocal timer
        timer += 1
        disc[u] = low[u] = timer
        child_count = 0
        for v, _, _ in sorted(adj[u]):
            pair = (u, v) if u <= v else (v, u)
            if v not in disc:
                parent[v] = u
                child_count += 1
                edge_stack.append(pair)
                dfs(v)
                low[u] = min(low[u], low[v])
                if parent[u] is None and child_count > 1:
                    articulation.add(u)
                if parent[u] is not None and low[v] >= disc[u]:
                    articulation.add(u)
                if low[v] > disc[u]:
                    bridges.append(pair)
                if low[v] >= disc[u]:
                    comp_nodes: set[str] = set()
                    while edge_stack:
                        e_top = edge_stack.pop()
                        comp_nodes.add(e_top[0])
                        comp_nodes.add(e_top[1])
                        if e_top == pair:
                            break
                    bccs.append(sorted(comp_nodes))
            elif v != parent[u] and disc[v] < disc[u]:
                edge_stack.append(pair)
                low[u] = min(low[u], disc[v])

    for node in sorted(adj):
        if node not in disc:
            parent[node] = None
            dfs(node)

    is_connected = len(connected_components(adj)) == 1
    is_biconnected = (
        is_connected and len(graph.nodes) >= 3 and len(articulation) == 0 and len(bridges) == 0
    )
    return {
        "is_connected": is_connected,
        "is_biconnected": is_biconnected,
        "articulation_points": sorted(articulation),
        "bridges": sorted(bridges),
        "biconnected_components": sorted(bccs),
    }


def _unit_vertex_max_flow(
    n: int,
    adj_idx: list[list[int]],
    src: int,
    dst: int,
) -> int:
    """Compute exact vertex-disjoint s-t paths via vertex-split Edmonds-Karp max-flow."""
    # Vertex i splits into in=2*i, out=2*i+1 with unit capacity (in -> out).
    # Flow runs from src_out (2*src + 1) to dst_in (2*dst).
    total_v = 2 * n
    s_node = 2 * src + 1
    t_node = 2 * dst
    cap: list[dict[int, int]] = [{} for _ in range(total_v)]

    def add_edge(u: int, v: int, c: int) -> None:
        cap[u][v] = cap[u].get(v, 0) + c
        cap[v].setdefault(u, 0)

    inf_cap = n + 1
    for i in range(n):
        add_edge(2 * i, 2 * i + 1, 1)
    for u in range(n):
        for v in adj_idx[u]:
            add_edge(2 * u + 1, 2 * v, inf_cap)

    flow = 0
    while True:
        parent = [-1] * total_v
        parent[s_node] = s_node
        queue = [s_node]
        head = 0
        while head < len(queue) and parent[t_node] == -1:
            u = queue[head]
            head += 1
            for v, c in cap[u].items():
                if c > 0 and parent[v] == -1:
                    parent[v] = u
                    queue.append(v)
                    if v == t_node:
                        break
        if parent[t_node] == -1:
            break
        # Bottleneck is always 1 for internal unit-capacity vertices, compute generally.
        push = inf_cap
        cur = t_node
        while cur != s_node:
            prev = parent[cur]
            push = min(push, cap[prev][cur])
            cur = prev
        cur = t_node
        while cur != s_node:
            prev = parent[cur]
            cap[prev][cur] -= push
            cap[cur][prev] += push
            cur = prev
        flow += push
    return flow


def exact_vertex_connectivity(graph: RingGraph) -> int:
    """Compute exact vertex connectivity kappa(G) for any undirected graph via Menger max-flow."""
    n = len(graph.nodes)
    if n <= 1:
        return 0
    adj = graph.adjacency()
    if len(connected_components(adj)) > 1:
        return 0
    edge_set = {e.normalized() for e in graph.edges}
    if len(edge_set) == n * (n - 1) // 2:
        return n - 1

    idx_of = {node: i for i, node in enumerate(graph.nodes)}
    adj_idx: list[list[int]] = [[] for _ in range(n)]
    adj_sets: list[set[int]] = [set() for _ in range(n)]
    for e in graph.edges:
        u, v = idx_of[e.u], idx_of[e.v]
        adj_idx[u].append(v)
        adj_idx[v].append(u)
        adj_sets[u].add(v)
        adj_sets[v].add(u)

    # Esfahanian-Hakimi / Even exact reduction: pick min-degree vertex u0.
    # Every minimum vertex cut either separates u0 from a non-neighbor, or separates
    # two non-adjacent neighbors of u0 (since u0's neighborhood itself has size delta).
    u0 = min(range(n), key=lambda i: len(adj_idx[i]))
    kappa = len(adj_idx[u0])

    for v in range(n):
        if v != u0 and v not in adj_sets[u0]:
            kappa = min(kappa, _unit_vertex_max_flow(n, adj_idx, u0, v))
            if kappa <= 1:
                return kappa

    nbrs = sorted(adj_sets[u0])
    for i, x in enumerate(nbrs):
        for y in nbrs[i + 1 :]:
            if y not in adj_sets[x]:
                kappa = min(kappa, _unit_vertex_max_flow(n, adj_idx, x, y))
                if kappa <= 1:
                    return kappa
    return kappa


def all_pairs_shortest_paths(
    adj: dict[str, list[tuple[str, int, float]]],
) -> dict[tuple[str, str], tuple[int, int]]:
    """Return {(u, v): (cost, hops)} for all ordered reachable pairs u < v."""
    nodes = sorted(adj)
    results: dict[tuple[str, str], tuple[int, int]] = {}
    for src in nodes:
        dist: dict[str, tuple[int, int]] = {src: (0, 0)}
        pq: list[tuple[int, int, str]] = [(0, 0, src)]
        while pq:
            cost, hops, u = heapq.heappop(pq)
            if (cost, hops) > dist[u]:
                continue
            for v, e_cost, _ in adj[u]:
                cand = (cost + e_cost, hops + 1)
                if v not in dist or cand < dist[v]:
                    dist[v] = cand
                    heapq.heappush(pq, (cand[0], cand[1], v))
        for dst in nodes:
            if dst > src and dst in dist:
                results[(src, dst)] = dist[dst]
    return results


def _hop_metrics(graph: RingGraph, adj: dict[str, list[tuple[str, int, float]]]) -> dict[str, Any]:
    comps = connected_components(adj)
    is_connected = len(comps) == 1 and len(adj) > 0
    if not is_connected:
        return {
            "connected": False,
            "component_count": len(comps),
            "diameter_hops": None,
            "avg_hops": None,
            "pair_hops": {},
        }
    apsp = all_pairs_shortest_paths(adj)
    hops_list = [h for _, h in apsp.values()]
    return {
        "connected": True,
        "component_count": 1,
        "diameter_hops": max(hops_list) if hops_list else 0,
        "avg_hops": round(sum(hops_list) / len(hops_list), 4) if hops_list else 0.0,
        "pair_hops": {pair: h for pair, (_, h) in apsp.items()},
    }


def _evaluate_failure_class(
    graph: RingGraph,
    base_pair_hops: dict[tuple[str, str], int],
    *,
    mode: str,
    count: int,
) -> dict[str, Any]:
    total = 0
    surviving = 0
    partitioned = 0
    worst_delta = 0
    worst_ratio = 1.0
    max_surviving_diameter = 0
    ratio_samples: list[float] = []
    worst_case: dict[str, Any] | None = None

    items: list[Any]
    if mode == "link":
        items = [e.normalized() for e in graph.edges]
    else:
        items = list(graph.nodes)

    for combo in itertools.combinations(items, count):
        total += 1
        if mode == "link":
            adj = graph.adjacency(excluded_edges=frozenset(combo))
        else:
            adj = graph.adjacency(excluded_nodes=frozenset(combo))
        metrics = _hop_metrics(graph, adj)
        if not metrics["connected"]:
            partitioned += 1
            continue
        surviving += 1
        diam = metrics["diameter_hops"] or 0
        max_surviving_diameter = max(max_surviving_diameter, diam)
        pair_hops: dict[tuple[str, str], int] = metrics["pair_hops"]
        case_worst_delta = 0
        case_worst_ratio = 1.0
        for pair, new_h in pair_hops.items():
            base_h = base_pair_hops.get(pair)
            if base_h is None or base_h <= 0:
                continue
            delta = new_h - base_h
            ratio = new_h / base_h
            ratio_samples.append(ratio)
            case_worst_delta = max(case_worst_delta, delta)
            case_worst_ratio = max(case_worst_ratio, ratio)
        if case_worst_ratio > worst_ratio or (
            case_worst_ratio == worst_ratio and case_worst_delta > worst_delta
        ):
            worst_ratio = case_worst_ratio
            worst_delta = case_worst_delta
            worst_case = {
                "failed": [list(x) if isinstance(x, tuple) else x for x in combo],
                "diameter_hops": diam,
                "max_hop_delta": case_worst_delta,
                "max_hop_ratio": round(case_worst_ratio, 4),
            }

    return {
        "total_scenarios": total,
        "surviving_scenarios": surviving,
        "partitioned_scenarios": partitioned,
        "survival_rate": round(surviving / total, 4) if total else 1.0,
        "max_surviving_diameter": max_surviving_diameter if surviving else None,
        "worst_hop_delta": worst_delta if surviving else None,
        "worst_hop_ratio": round(worst_ratio, 4) if surviving else None,
        "mean_hop_ratio": (
            round(sum(ratio_samples) / len(ratio_samples), 4) if ratio_samples else None
        ),
        "worst_case": worst_case,
    }


def analyze_resilience(graph: RingGraph) -> dict[str, Any]:
    """Run complete graph-theoretic resilience analysis on a RingGraph."""
    base_adj = graph.adjacency()
    base_metrics = _hop_metrics(graph, base_adj)
    base_pair_hops: dict[tuple[str, str], int] = base_metrics["pair_hops"]
    biconn = tarjan_biconnectivity(graph)
    edge_min_cut = round(stoer_wagner_min_cut(graph, use_bandwidth=False))
    bw_min_cut = stoer_wagner_min_cut(graph, use_bandwidth=True)
    kappa = exact_vertex_connectivity(graph)

    link_1 = _evaluate_failure_class(graph, base_pair_hops, mode="link", count=1)
    link_2 = _evaluate_failure_class(graph, base_pair_hops, mode="link", count=2)
    node_1 = _evaluate_failure_class(graph, base_pair_hops, mode="node", count=1)
    node_2 = _evaluate_failure_class(graph, base_pair_hops, mode="node", count=2)

    return {
        "node_count": len(graph.nodes),
        "edge_count": len(graph.edges),
        "edge_min_cut": edge_min_cut,
        "bandwidth_min_cut_gbps": bw_min_cut,
        "vertex_connectivity": kappa,
        "biconnectivity": biconn,
        "baseline": {
            "connected": base_metrics["connected"],
            "diameter_hops": base_metrics["diameter_hops"],
            "avg_hops": base_metrics["avg_hops"],
        },
        "failures": {
            "link_1": link_1,
            "link_2": link_2,
            "node_1": node_1,
            "node_2": node_2,
        },
    }


def run_demo() -> dict[str, Any]:
    """Deterministic offline comparison of pure 6-node ring vs Mobius-chord ring."""
    pure_ring = build_ring(6, mobius_chords=False, prefix="usbc")
    mobius_ring = build_ring(6, mobius_chords=True, prefix="usbc")
    pure_res = analyze_resilience(pure_ring)
    mobius_res = analyze_resilience(mobius_ring)
    return {
        "module_id": MODULE_META["id"],
        "mode": "offline_simulation",
        "offline": True,
        "pure_ring_6": pure_res,
        "mobius_ring_6": mobius_res,
        "mobius_advantage": {
            "min_cut_gain": mobius_res["edge_min_cut"] - pure_res["edge_min_cut"],
            "bandwidth_cut_gain_gbps": (
                mobius_res["bandwidth_min_cut_gbps"] - pure_res["bandwidth_min_cut_gbps"]
            ),
            "diameter_reduction": (
                pure_res["baseline"]["diameter_hops"] - mobius_res["baseline"]["diameter_hops"]
            ),
            "link_2_survival_gain": round(
                mobius_res["failures"]["link_2"]["survival_rate"]
                - pure_res["failures"]["link_2"]["survival_rate"],
                4,
            ),
            "node_2_survival_gain": round(
                mobius_res["failures"]["node_2"]["survival_rate"]
                - pure_res["failures"]["node_2"]["survival_rate"],
                4,
            ),
        },
    }
