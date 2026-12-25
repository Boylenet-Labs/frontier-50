"""Idea #40: Release-gate dependency DAG & transitive blast-radius simulator.

Validates acyclicity (with explicit cycle witness), computes transitive
downstream blast radius per node, derives the minimum-risk reversible canary
rollout order and wave grouping via priority-queue Kahn's algorithm, and
simulates rollback feasibility and cascading rollback cost at any failure point.
"""

from __future__ import annotations

import heapq
import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any

MODULE_META: dict[str, Any] = {
    "id": "f40_release_gate_blast_radius",
    "name": "Release-Gate DAG & Transitive Blast-Radius Simulator",
    "category": "Distributed Agent Fleet & Governance",
    "summary": (
        "Validates release-gate DAGs, computes transitive blast radius, "
        "produces minimum-risk reversible canary rollout waves, and simulates "
        "cascading rollback feasibility and cost."
    ),
    "status": "VERIFIED",
}


@dataclass(frozen=True)
class ReleaseNode:
    """Service or release gate node inside a deployment dependency DAG."""

    node_id: str
    dependencies: tuple[str, ...] = ()
    gates: tuple[str, ...] = ()
    traffic_weight: float = 1.0
    reversible: bool = True
    rollback_cost: float = 10.0
    failure_prob: float = 0.05
    migration_type: str = "stateless"
    metadata: dict[str, Any] = field(default_factory=dict)


def _build_adj(nodes: list[ReleaseNode]) -> tuple[dict[str, ReleaseNode], dict[str, set[str]], dict[str, set[str]]]:
    by_id: dict[str, ReleaseNode] = {}
    for n in nodes:
        if not n.node_id:
            raise ValueError("ReleaseNode.node_id must be non-empty")
        if not math.isfinite(n.traffic_weight) or n.traffic_weight < 0.0:
            raise ValueError(f"Invalid traffic_weight on {n.node_id!r}")
        if not math.isfinite(n.rollback_cost) or n.rollback_cost < 0.0:
            raise ValueError(f"Invalid rollback_cost on {n.node_id!r}")
        if not math.isfinite(n.failure_prob) or not (0.0 <= n.failure_prob <= 1.0):
            raise ValueError(f"Invalid failure_prob on {n.node_id!r}")
        if n.node_id in by_id:
            raise ValueError(f"Duplicate node_id: {n.node_id}")
        by_id[n.node_id] = n
    upstream: dict[str, set[str]] = {nid: set() for nid in by_id}
    downstream: dict[str, set[str]] = {nid: set() for nid in by_id}
    for n in nodes:
        for dep in n.dependencies:
            if dep not in by_id:
                raise ValueError(f"Node {n.node_id} references unknown dependency {dep}")
            upstream[n.node_id].add(dep)
            downstream[dep].add(n.node_id)
    return by_id, upstream, downstream


def detect_cycle(nodes: list[ReleaseNode]) -> list[str] | None:
    """Return a cycle witness path if cyclic, else None."""
    _, upstream, _ = _build_adj(nodes)
    # 0=unvisited, 1=visiting, 2=done
    state: dict[str, int] = {nid: 0 for nid in sorted(upstream)}
    stack: list[str] = []

    def _dfs(nid: str) -> list[str] | None:
        state[nid] = 1
        stack.append(nid)
        for dep in sorted(upstream[nid]):
            if state[dep] == 1:
                idx = stack.index(dep)
                return [*stack[idx:], dep]
            if state[dep] == 0:
                found = _dfs(dep)
                if found is not None:
                    return found
        stack.pop()
        state[nid] = 2
        return None

    for nid in sorted(upstream):
        if state[nid] == 0:
            found = _dfs(nid)
            if found is not None:
                return found
    return None


def compute_blast_radius(nodes: list[ReleaseNode]) -> dict[str, dict[str, Any]]:
    """Compute transitive downstream impacted set and weighted blast radius per node."""
    cycle = detect_cycle(nodes)
    if cycle is not None:
        raise ValueError(f"Release DAG contains cycle: {' -> '.join(cycle)}")

    by_id, _, downstream = _build_adj(nodes)
    results: dict[str, dict[str, Any]] = {}
    for nid in sorted(by_id):
        visited: set[str] = set()
        queue: deque[str] = deque(sorted(downstream[nid]))
        while queue:
            cur = queue.popleft()
            if cur in visited:
                continue
            visited.add(cur)
            for nxt in sorted(downstream[cur]):
                if nxt not in visited:
                    queue.append(nxt)
        impacted_sorted = sorted(visited)
        total_weight = by_id[nid].traffic_weight + sum(by_id[m].traffic_weight for m in impacted_sorted)
        results[nid] = {
            "transitive_dependents": impacted_sorted,
            "dependent_count": len(impacted_sorted),
            "blast_radius_score": round(total_weight, 4),
            "has_irreversible_self": not by_id[nid].reversible,
        }
    return results


def plan_canary_rollout(nodes: list[ReleaseNode]) -> dict[str, Any]:
    """Compute minimum-risk reversible canary rollout order and sequential waves."""
    cycle = detect_cycle(nodes)
    if cycle is not None:
        raise ValueError(f"Release DAG contains cycle: {' -> '.join(cycle)}")

    by_id, upstream, downstream = _build_adj(nodes)
    blast = compute_blast_radius(nodes)
    indegree = {nid: len(upstream[nid]) for nid in by_id}

    def _priority(nid: str) -> tuple[int, float, float, str]:
        node = by_id[nid]
        return (
            0 if node.reversible else 1,
            blast[nid]["blast_radius_score"],
            node.rollback_cost,
            nid,
        )

    heap: list[tuple[tuple[int, float, float, str], str]] = []
    for nid, deg in indegree.items():
        if deg == 0:
            heapq.heappush(heap, (_priority(nid), nid))

    order: list[str] = []
    while heap:
        _, nid = heapq.heappop(heap)
        order.append(nid)
        for nxt in sorted(downstream[nid]):
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                heapq.heappush(heap, (_priority(nxt), nxt))

    # Build parallelizable wave layers isolating irreversible nodes from reversible canary waves.
    depth: dict[str, int] = {}
    for nid in order:
        if not upstream[nid]:
            depth[nid] = 0
        else:
            depth[nid] = 1 + max(depth[d] for d in upstream[nid])
    max_depth = max(depth.values(), default=-1)
    waves: list[list[str]] = []
    for d in range(max_depth + 1):
        rev_wave = [nid for nid in order if depth[nid] == d and by_id[nid].reversible]
        irrev_wave = [nid for nid in order if depth[nid] == d and not by_id[nid].reversible]
        if rev_wave:
            waves.append(rev_wave)
        if irrev_wave:
            waves.append(irrev_wave)

    # Expected cascading risk cost evaluates latent failure detection at full rollout completion.
    expected_risk_cost = 0.0
    final_node = order[-1] if order else None
    for nid in order:
        sim = simulate_failure_rollback(
            nodes, order, failing_node=nid, detected_at_node=final_node
        )
        expected_risk_cost += by_id[nid].failure_prob * sim["total_rollback_cost"]

    return {
        "rollout_order": order,
        "canary_waves": waves,
        "blast_radius": blast,
        "expected_risk_cost": round(expected_risk_cost, 4),
        "irreversible_nodes_deferred": [nid for nid in order if not by_id[nid].reversible],
    }


def simulate_failure_rollback(
    nodes: list[ReleaseNode],
    rollout_order: list[str],
    failing_node: str,
    *,
    detected_at_node: str | None = None,
) -> dict[str, Any]:
    """Simulate cascading rollback when failing_node triggers a halt during or after rollout."""
    by_id, upstream, _ = _build_adj(nodes)
    if len(set(rollout_order)) != len(rollout_order):
        raise ValueError("rollout_order contains duplicate node IDs")
    pos_map: dict[str, int] = {}
    for idx, nid in enumerate(rollout_order):
        if nid not in by_id:
            raise ValueError(f"rollout_order contains unknown node: {nid!r}")
        pos_map[nid] = idx
    for nid, idx in pos_map.items():
        for dep in upstream[nid]:
            if dep not in pos_map or pos_map[dep] > idx:
                raise ValueError(
                    f"rollout_order violates topological dependency: {nid!r} requires {dep!r}"
                )
    if failing_node not in pos_map:
        raise ValueError(f"failing_node {failing_node} not in rollout_order")
    fail_idx = pos_map[failing_node]
    if detected_at_node is None:
        det_idx = fail_idx
    else:
        if detected_at_node not in pos_map:
            raise ValueError(f"detected_at_node {detected_at_node} not in rollout_order")
        det_idx = pos_map[detected_at_node]
        if det_idx < fail_idx:
            raise ValueError("detected_at_node cannot precede failing_node in rollout_order")

    blast = compute_blast_radius(nodes)
    deployed_so_far = rollout_order[: det_idx + 1]
    deployed_set = set(deployed_so_far)

    # All deployed nodes downstream of failing_node (plus failing_node) must roll back in reverse order.
    must_rollback = [
        nid
        for nid in reversed(deployed_so_far)
        if nid == failing_node or nid in blast[failing_node]["transitive_dependents"]
    ]
    irreversible_blockers = sorted(nid for nid in must_rollback if not by_id[nid].reversible)
    rollback_cost = sum(by_id[nid].rollback_cost for nid in must_rollback)
    unaffected_deployed = sorted(deployed_set - set(must_rollback))

    return {
        "failing_node": failing_node,
        "detected_at_node": rollout_order[det_idx],
        "deployed_count": len(deployed_so_far),
        "rollback_sequence": must_rollback,
        "unaffected_deployed": unaffected_deployed,
        "fully_reversible": len(irreversible_blockers) == 0,
        "irreversible_blockers": irreversible_blockers,
        "total_rollback_cost": round(rollback_cost, 4),
    }


def run_demo() -> dict[str, Any]:
    """Run deterministic offline release-gate DAG & blast-radius simulation."""
    nodes = [
        ReleaseNode(
            "schema_additive",
            gates=("lint", "migration_dryrun"),
            traffic_weight=2.0,
            reversible=True,
            rollback_cost=8.0,
            failure_prob=0.03,
            migration_type="additive_schema",
        ),
        ReleaseNode(
            "leaf_canary_docs",
            gates=("smoke",),
            traffic_weight=0.5,
            reversible=True,
            rollback_cost=2.0,
            failure_prob=0.02,
        ),
        ReleaseNode(
            "auth_core",
            dependencies=("schema_additive",),
            gates=("security_gate", "canary_5pct"),
            traffic_weight=5.0,
            reversible=True,
            rollback_cost=25.0,
            failure_prob=0.04,
        ),
        ReleaseNode(
            "billing_api",
            dependencies=("auth_core",),
            gates=("integration", "canary_10pct"),
            traffic_weight=4.0,
            reversible=True,
            rollback_cost=20.0,
            failure_prob=0.06,
        ),
        ReleaseNode(
            "public_gateway",
            dependencies=("auth_core", "billing_api"),
            gates=("synthetic_probe", "slo_check"),
            traffic_weight=6.0,
            reversible=True,
            rollback_cost=15.0,
            failure_prob=0.03,
        ),
        ReleaseNode(
            "schema_drop_legacy",
            dependencies=("public_gateway",),
            gates=("manual_approval", "backup_verified"),
            traffic_weight=3.0,
            reversible=False,
            rollback_cost=120.0,
            failure_prob=0.02,
            migration_type="irreversible_drop",
        ),
    ]
    plan = plan_canary_rollout(nodes)
    rollback_probe = simulate_failure_rollback(
        nodes, plan["rollout_order"], failing_node="billing_api"
    )
    irrev_probe = simulate_failure_rollback(
        nodes, plan["rollout_order"], failing_node="schema_drop_legacy"
    )
    return {
        "module": MODULE_META["id"],
        "offline": True,
        "mode": "OFFLINE_SYNTHETIC",
        **plan,
        "rollback_probe_billing_api": rollback_probe,
        "rollback_probe_irreversible": irrev_probe,
    }
