"""Idea #22: USB-C ring safe-reboot dependency & drain-order planner.

Enforces the Golden Rule for rebooting nodes in a daisy-chained USB-C ring:
1. Pause both `usbc-ring-healer.timer` and `usbc-mesh.service` on the
   target node AND its downstream peer prior to drain/reboot (timer first,
   then mesh service; resume in reverse order: mesh first, then timer).
2. Verify `UsbPowerShare` is enabled on nodes providing USB-C power pass-through
   to downstream peers (rejecting unsafe plans unless disabled pass-through is absent).
3. Compute minimal conflict-free reboot waves via exact backtracking graph coloring
   (with greedy fallback for larger rings), respecting pause-lock disjointness,
   quorum floor, and optional surviving-subgraph connectivity.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

MODULE_META: dict[str, Any] = {
    "id": "f22_ring_safe_reboot_planner",
    "name": "USB-C Ring Safe-Reboot Planner",
    "category": "operations_safety",
    "summary": (
        "Generates minimal conflict-free reboot waves enforcing the Golden Rule "
        "(pause usbc-ring-healer.timer + usbc-mesh.service on target and "
        "downstream peer), UsbPowerShare verification, and survivor connectivity."
    ),
    "status": "VERIFIED",
}

GOLDEN_UNITS: tuple[str, ...] = (
    "usbc-ring-healer.timer",
    "usbc-mesh.service",
)


@dataclass(frozen=True)
class RingMember:
    """Node participating in a directed USB-C ring."""

    name: str
    usb_power_share_enabled: bool = True
    passes_downstream_power: bool = True


def _downstream_map(ring_order: tuple[str, ...]) -> dict[str, str]:
    n = len(ring_order)
    return {ring_order[i]: ring_order[(i + 1) % n] for i in range(n)}


def _is_subgraph_connected(
    all_nodes: tuple[str, ...],
    extra_edges: tuple[tuple[str, str], ...],
    offline: set[str],
) -> bool:
    survivors = [n for n in all_nodes if n not in offline]
    if len(survivors) <= 1:
        return True
    surv_set = set(survivors)
    adj: dict[str, list[str]] = {n: [] for n in survivors}
    n_total = len(all_nodes)
    for i in range(n_total):
        u = all_nodes[i]
        v = all_nodes[(i + 1) % n_total]
        if u in surv_set and v in surv_set:
            adj[u].append(v)
            adj[v].append(u)
    for u, v in extra_edges:
        if u in surv_set and v in surv_set and u != v:
            adj[u].append(v)
            adj[v].append(u)
    seen: set[str] = {survivors[0]}
    stack = [survivors[0]]
    while stack:
        cur = stack.pop()
        for nbr in adj[cur]:
            if nbr not in seen:
                seen.add(nbr)
                stack.append(nbr)
    return len(seen) == len(survivors)


def _conflict_matrix(
    ring_order: tuple[str, ...],
    targets: tuple[str, ...],
    downstream: dict[str, str],
) -> dict[str, set[str]]:
    """Build pause-lock conflict graph: two targets conflict if pause sets intersect."""
    pause_sets = {t: {t, downstream[t]} for t in targets}
    conflicts: dict[str, set[str]] = {t: set() for t in targets}
    for i, a in enumerate(targets):
        for b in targets[i + 1 :]:
            if pause_sets[a] & pause_sets[b]:
                conflicts[a].add(b)
                conflicts[b].add(a)
    # Also forbid simultaneously rebooting two nodes when ring has only 2 nodes
    if len(ring_order) <= 2:
        for i, a in enumerate(targets):
            for b in targets[i + 1 :]:
                conflicts[a].add(b)
                conflicts[b].add(a)
    return conflicts


def _wave_valid(
    candidate_wave: list[str],
    all_nodes: tuple[str, ...],
    extra_edges: tuple[tuple[str, str], ...],
    conflicts: dict[str, set[str]],
    min_online_quorum: int,
    require_connected_survivors: bool,
) -> bool:
    for i, a in enumerate(candidate_wave):
        for b in candidate_wave[i + 1 :]:
            if b in conflicts[a]:
                return False
    if len(all_nodes) - len(candidate_wave) < min_online_quorum:
        return False
    return not (
        require_connected_survivors
        and not _is_subgraph_connected(all_nodes, extra_edges, set(candidate_wave))
    )


def _solve_minimal_waves(
    targets: tuple[str, ...],
    all_nodes: tuple[str, ...],
    extra_edges: tuple[tuple[str, str], ...],
    conflicts: dict[str, set[str]],
    min_online_quorum: int,
    require_connected_survivors: bool,
) -> list[list[str]]:
    """Find minimal number of valid reboot waves via iterative-deepening backtracking."""
    if not targets:
        return []
    ordered = sorted(targets, key=lambda t: (-len(conflicts[t]), t))

    def can_pack(num_waves: int) -> list[list[str]] | None:
        waves: list[list[str]] = [[] for _ in range(num_waves)]

        def backtrack(idx: int) -> bool:
            if idx == len(ordered):
                return True
            node = ordered[idx]
            tried_empty = False
            for wave in waves:
                if not wave:
                    if tried_empty:
                        continue
                    tried_empty = True
                candidate = [*wave, node]
                if _wave_valid(
                    candidate,
                    all_nodes,
                    extra_edges,
                    conflicts,
                    min_online_quorum,
                    require_connected_survivors,
                ):
                    wave.append(node)
                    if backtrack(idx + 1):
                        return True
                    wave.pop()
            return False

        if backtrack(0):
            return [sorted(w) for w in waves if w]
        return None

    if len(ordered) <= 12:
        for k in range(1, len(ordered) + 1):
            sol = can_pack(k)
            if sol is not None:
                return sol

    # Deterministic DSATUR-style greedy fallback for larger rings
    waves_greedy: list[list[str]] = []
    for node in ordered:
        placed = False
        for wave in waves_greedy:
            if _wave_valid(
                [*wave, node],
                all_nodes,
                extra_edges,
                conflicts,
                min_online_quorum,
                require_connected_survivors,
            ):
                wave.append(node)
                placed = True
                break
        if not placed:
            waves_greedy.append([node])
    return [sorted(w) for w in waves_greedy]


def plan_safe_reboots(
    members: tuple[RingMember, ...],
    targets: tuple[str, ...] | None = None,
    *,
    extra_edges: tuple[tuple[str, str], ...] = (),
    min_online_quorum: int = 1,
    require_connected_survivors: bool = False,
) -> dict[str, Any]:
    """Generate a Golden-Rule safe reboot plan for a USB-C ring."""
    if not members:
        raise ValueError("Ring must contain at least one member.")
    ring_order = tuple(m.name for m in members)
    if len(set(ring_order)) != len(ring_order):
        raise ValueError("Duplicate member names in ring.")
    member_map = {m.name: m for m in members}
    target_tuple = ring_order if targets is None else tuple(dict.fromkeys(targets))
    for t in target_tuple:
        if t not in member_map:
            raise ValueError(f"Unknown reboot target: {t}")
    for u, v in extra_edges:
        if u not in member_map or v not in member_map:
            raise ValueError(f"extra_edges references unknown member: {(u, v)!r}")
    if min_online_quorum < 0 or min_online_quorum > len(ring_order):
        raise ValueError("min_online_quorum out of range.")
    if target_tuple and len(ring_order) - 1 < min_online_quorum:
        return {
            "approved": False,
            "reason": (
                f"Cannot reboot any node while maintaining min_online_quorum={min_online_quorum} "
                f"with {len(ring_order)} nodes."
            ),
            "power_share_violations": [],
            "waves": [],
        }

    downstream = _downstream_map(ring_order)
    power_violations: list[dict[str, str]] = []
    for t in target_tuple:
        m = member_map[t]
        if m.passes_downstream_power and not m.usb_power_share_enabled:
            power_violations.append(
                {
                    "node": t,
                    "downstream_peer": downstream[t],
                    "issue": "UsbPowerShare is disabled on a power pass-through node.",
                }
            )
    if power_violations:
        return {
            "approved": False,
            "reason": "Golden Rule violation: UsbPowerShare check failed.",
            "power_share_violations": power_violations,
            "waves": [],
        }

    conflicts = _conflict_matrix(ring_order, target_tuple, downstream)
    raw_waves = _solve_minimal_waves(
        target_tuple,
        ring_order,
        extra_edges,
        conflicts,
        min_online_quorum,
        require_connected_survivors,
    )

    plan_waves: list[dict[str, Any]] = []
    for idx, wave_nodes in enumerate(raw_waves, start=1):
        downstream_peers = sorted({downstream[n] for n in wave_nodes})
        pause_scope = sorted(set(wave_nodes) | set(downstream_peers))
        steps: list[dict[str, Any]] = [
            {
                "phase": "preflight_power_share",
                "nodes": list(wave_nodes),
                "action": "verify UsbPowerShare=enabled",
            },
            {
                "phase": "golden_rule_pause",
                "nodes": pause_scope,
                "units": list(GOLDEN_UNITS),
                "action": "systemctl stop/pause mesh & ring-healer on targets and downstream peers",
            },
            {
                "phase": "drain_and_reboot",
                "nodes": list(wave_nodes),
                "action": "drain traffic, reboot sequentially/in-wave, wait SSH + ring link up",
            },
            {
                "phase": "golden_rule_resume",
                "nodes": list(reversed(pause_scope)),
                "units": list(reversed(GOLDEN_UNITS)),
                "action": "resume usbc-mesh.service and usbc-ring-healer.timer",
            },
        ]
        survivors_connected = _is_subgraph_connected(ring_order, extra_edges, set(wave_nodes))
        plan_waves.append(
            {
                "wave": idx,
                "targets": wave_nodes,
                "downstream_peers": downstream_peers,
                "pause_scope": pause_scope,
                "online_survivors": len(ring_order) - len(wave_nodes),
                "survivors_connected": survivors_connected,
                "steps": steps,
            }
        )

    return {
        "approved": True,
        "reason": "All Golden Rule pause-scope, UsbPowerShare, and wave invariants satisfied.",
        "ring_size": len(ring_order),
        "target_count": len(target_tuple),
        "wave_count": len(plan_waves),
        "golden_units": list(GOLDEN_UNITS),
        "power_share_violations": [],
        "require_connected_survivors": require_connected_survivors,
        "min_online_quorum": min_online_quorum,
        "waves": plan_waves,
    }


def run_demo() -> dict[str, Any]:
    """Deterministic offline demo comparing pure ring, Mobius ring, and blocked unsafe case."""
    members = tuple(RingMember(name=f"node-{i}", usb_power_share_enabled=True) for i in range(6))
    pure_plan = plan_safe_reboots(members, require_connected_survivors=True)
    relaxed_plan = plan_safe_reboots(members, require_connected_survivors=False)
    mobius_edges = (("node-0", "node-3"), ("node-1", "node-4"), ("node-2", "node-5"))
    mobius_plan = plan_safe_reboots(
        members, extra_edges=mobius_edges, require_connected_survivors=True
    )

    unsafe_members = (
        RingMember("node-0", usb_power_share_enabled=True),
        RingMember("node-1", usb_power_share_enabled=False),
        RingMember("node-2", usb_power_share_enabled=True),
        RingMember("node-3", usb_power_share_enabled=True),
    )
    unsafe_plan = plan_safe_reboots(unsafe_members)

    return {
        "module_id": MODULE_META["id"],
        "mode": "offline_simulation",
        "offline": True,
        "pure_ring_connected_waves": pure_plan["wave_count"],
        "pure_ring_relaxed_waves": relaxed_plan["wave_count"],
        "mobius_ring_connected_waves": mobius_plan["wave_count"],
        "pure_ring_plan": pure_plan,
        "mobius_ring_plan": mobius_plan,
        "blocked_unsafe_demo": {
            "approved": unsafe_plan["approved"],
            "violations": unsafe_plan["power_share_violations"],
        },
    }
