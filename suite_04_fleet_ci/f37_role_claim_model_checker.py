"""Idea #37: Exhaustive BFS finite-state model checker for role claims.

Proves mutual exclusion (<=1 active SINGLE holder), monotonic epoch safety,
fencing soundness (no stale zombie holders), handover validity, and
deadlock-freedom across claim / initiate_handover / complete_handover /
abort_handover / lease_expire / reap transitions.

Includes injectable protocol bugs so negative tests verify counterexample
trace generation.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

MODULE_META: dict[str, Any] = {
    "id": "f37_role_claim_model_checker",
    "name": "Role-Claim Protocol BFS Model Checker",
    "category": "Distributed Agent Fleet & Governance",
    "summary": (
        "Exhaustively model-checks role claim/handover/reap/lease-expire "
        "transitions via BFS, proving SINGLE mutex, fencing soundness, "
        "monotonic epochs, and deadlock-freedom with shortest counterexamples."
    ),
    "status": "VERIFIED",
}

_VALID_BUGS = frozenset(
    {None, "split_brain_claim", "non_monotonic_epoch", "missing_reap", "stale_handover_holder"}
)


@dataclass(frozen=True)
class ProtocolState:
    """Canonical hashable finite state of a distributed role-claim protocol."""

    epoch: int
    holders: tuple[tuple[str, int], ...]  # sorted (agent, holder_epoch)
    pending_handover: tuple[str, str, int] | None  # (from_agent, to_agent, target_epoch)
    expired_agents: frozenset[str]

    def holder_agents(self) -> tuple[str, ...]:
        return tuple(agent for agent, _ in self.holders)


def _successors(
    state: ProtocolState,
    agents: tuple[str, ...],
    max_epoch: int,
    *,
    cardinality: str = "SINGLE",
    ignore_epoch_cap: bool = False,
    inject_bug: str | None = None,
) -> list[tuple[str, ProtocolState]]:
    """Enumerate all legal transitions from state."""
    out: list[tuple[str, ProtocolState]] = []
    holder_map = dict(state.holders)
    can_bump = ignore_epoch_cap or (state.epoch < max_epoch)

    # 1. claim(agent)
    for agent in agents:
        is_vacant = len(state.holders) == 0 and state.pending_handover is None
        multi_join = (
            cardinality == "MULTI"
            and agent not in holder_map
            and state.pending_handover is None
            and not any(h in state.expired_agents for h in holder_map)
        )
        buggy_allow = (
            inject_bug == "split_brain_claim"
            and agent not in holder_map
            and len(state.holders) == 1
        )
        if (is_vacant or multi_join or buggy_allow) and can_bump:
            next_epoch = (
                state.epoch
                if inject_bug == "non_monotonic_epoch" and state.epoch > 0
                else state.epoch + 1
            )
            if buggy_allow:
                new_holders = tuple(sorted([*state.holders, (agent, next_epoch)]))
            elif multi_join and state.holders:
                # Synchronized group epoch advance keeps all active co-holders fenced at next_epoch.
                refreshed = [(a, next_epoch) for a, _ in state.holders]
                refreshed.append((agent, next_epoch))
                new_holders = tuple(sorted(refreshed))
            else:
                new_holders = ((agent, next_epoch),)
            out.append(
                (
                    f"claim({agent})->e{next_epoch}",
                    ProtocolState(
                        epoch=next_epoch,
                        holders=new_holders,
                        pending_handover=state.pending_handover,
                        expired_agents=state.expired_agents - {agent},
                    ),
                )
            )

    # 2. initiate_handover(from_agent, to_agent)
    if (
        ((cardinality == "SINGLE" and len(state.holders) == 1) or (cardinality == "MULTI" and len(state.holders) >= 1))
        and state.pending_handover is None
        and can_bump
    ):
        for from_agent, _ in state.holders:
            if from_agent in state.expired_agents:
                continue
            for to_agent in agents:
                if to_agent == from_agent or to_agent in holder_map:
                    continue
                out.append(
                    (
                        f"initiate_handover({from_agent}->{to_agent})",
                        ProtocolState(
                            epoch=state.epoch,
                            holders=state.holders,
                            pending_handover=(from_agent, to_agent, state.epoch + 1),
                            expired_agents=state.expired_agents,
                        ),
                    )
                )

    # 3. complete_handover & abort_handover
    if state.pending_handover is not None:
        from_agent, to_agent, target_epoch = state.pending_handover
        if from_agent in holder_map and from_agent not in state.expired_agents and can_bump:
            next_epoch = max(state.epoch + 1, target_epoch)
            if inject_bug == "stale_handover_holder":
                new_holders = tuple(sorted([(from_agent, holder_map[from_agent]), (to_agent, next_epoch)]))
            elif cardinality == "MULTI":
                remaining = [(a, next_epoch) for a, _ in state.holders if a != from_agent]
                remaining.append((to_agent, next_epoch))
                new_holders = tuple(sorted(remaining))
            else:
                new_holders = ((to_agent, next_epoch),)
            out.append(
                (
                    f"complete_handover({from_agent}->{to_agent})->e{next_epoch}",
                    ProtocolState(
                        epoch=next_epoch,
                        holders=new_holders,
                        pending_handover=None,
                        expired_agents=state.expired_agents - {to_agent},
                    ),
                )
            )
        # Abort safely preserves existing active holder (or clears if expired/missing).
        out.append(
            (
                f"abort_handover({from_agent}->{to_agent})",
                ProtocolState(
                    epoch=state.epoch,
                    holders=state.holders,
                    pending_handover=None,
                    expired_agents=state.expired_agents,
                ),
            )
        )

    # 4. lease_expire(agent)
    for agent, _ in state.holders:
        if agent not in state.expired_agents:
            out.append(
                (
                    f"lease_expire({agent})",
                    ProtocolState(
                        epoch=state.epoch,
                        holders=state.holders,
                        pending_handover=state.pending_handover,
                        expired_agents=state.expired_agents | {agent},
                    ),
                )
            )

    # 5. reap(agent) — cleans expired holder and cancels any pending handover from it.
    if inject_bug != "missing_reap":
        for agent in sorted(state.expired_agents):
            if agent in holder_map:
                new_holders = tuple(sorted((a, e) for a, e in state.holders if a != agent))
                new_handover = (
                    None
                    if (state.pending_handover is not None and state.pending_handover[0] == agent)
                    else state.pending_handover
                )
                out.append(
                    (
                        f"reap({agent})",
                        ProtocolState(
                            epoch=state.epoch,
                            holders=new_holders,
                            pending_handover=new_handover,
                            expired_agents=state.expired_agents - {agent},
                        ),
                    )
                )

    return out


def _check_state_invariants(state: ProtocolState, cardinality: str) -> list[str]:
    violations: list[str] = []
    if cardinality == "SINGLE" and len(state.holders) > 1:
        violations.append(f"MUTEX_VIOLATION:holders={state.holder_agents()}")
    for agent, h_epoch in state.holders:
        if h_epoch != state.epoch:
            violations.append(
                f"FENCING_VIOLATION:agent={agent},holder_epoch={h_epoch},epoch={state.epoch}"
            )
    if state.pending_handover is not None:
        from_agent, to_agent, _ = state.pending_handover
        if from_agent == to_agent:
            violations.append("HANDOVER_SELF_TARGET")
        if from_agent not in dict(state.holders):
            violations.append(f"HANDOVER_ORPHAN_FROM:{from_agent}")
    return violations


def model_check_role_protocol(
    agents: tuple[str, ...] = ("A", "B", "C"),
    *,
    cardinality: str = "SINGLE",
    max_epoch: int = 3,
    inject_bug: str | None = None,
) -> dict[str, Any]:
    """Run exhaustive BFS safety & deadlock verification over the finite state space."""
    if not agents:
        raise ValueError("agents must be non-empty")
    if len(set(agents)) != len(agents):
        raise ValueError("duplicate agent names are not allowed")
    if cardinality not in {"SINGLE", "MULTI"}:
        raise ValueError("cardinality must be SINGLE or MULTI")
    if max_epoch < 1:
        raise ValueError("max_epoch must be >= 1")
    if inject_bug not in _VALID_BUGS:
        raise ValueError(f"Unknown inject_bug mode: {inject_bug}")

    init = ProtocolState(
        epoch=0,
        holders=(),
        pending_handover=None,
        expired_agents=frozenset(),
    )
    visited: set[ProtocolState] = {init}
    parent: dict[ProtocolState, tuple[ProtocolState | None, str | None]] = {init: (None, None)}
    queue: deque[ProtocolState] = deque([init])

    transitions_explored = 0
    invariant_violations: list[dict[str, Any]] = []
    deadlock_states = 0

    def _trace_to(target: ProtocolState) -> list[str]:
        steps: list[str] = []
        curr: ProtocolState | None = target
        while curr is not None:
            prev, action = parent[curr]
            if action is not None:
                steps.append(action)
            curr = prev
        steps.reverse()
        return steps

    while queue:
        curr = queue.popleft()
        state_viol = _check_state_invariants(curr, cardinality)
        if state_viol:
            invariant_violations.append(
                {
                    "kind": "STATE_INVARIANT",
                    "violations": state_viol,
                    "trace": _trace_to(curr),
                }
            )
            if len(invariant_violations) >= 5:
                break

        logical_succs = _successors(
            curr,
            agents,
            max_epoch,
            cardinality=cardinality,
            ignore_epoch_cap=True,
            inject_bug=inject_bug,
        )
        if not logical_succs:
            deadlock_states += 1
            invariant_violations.append(
                {
                    "kind": "DEADLOCK",
                    "violations": ["NO_ENABLED_TRANSITIONS"],
                    "trace": _trace_to(curr),
                }
            )
            if len(invariant_violations) >= 5:
                break

        bounded_succs = _successors(
            curr,
            agents,
            max_epoch,
            cardinality=cardinality,
            ignore_epoch_cap=False,
            inject_bug=inject_bug,
        )
        hit_cap = False
        for action, nxt in bounded_succs:
            transitions_explored += 1
            ownership_changed = (nxt.holder_agents() != curr.holder_agents()) and action.startswith(
                ("claim(", "complete_handover(")
            )
            if nxt.epoch < curr.epoch or (ownership_changed and nxt.epoch <= curr.epoch):
                invariant_violations.append(
                    {
                        "kind": "TRANSITION_EPOCH_MONOTONICITY",
                        "violations": [
                            f"NON_MONOTONIC_EPOCH:{curr.epoch}->{nxt.epoch} on {action}"
                        ],
                        "trace": [*_trace_to(curr), action],
                    }
                )
                if len(invariant_violations) >= 5:
                    hit_cap = True
                    break
            if nxt not in visited:
                visited.add(nxt)
                parent[nxt] = (curr, action)
                queue.append(nxt)
        if hit_cap:
            break

    return {
        "verified": len(invariant_violations) == 0,
        "agents": list(agents),
        "cardinality": cardinality,
        "max_epoch": max_epoch,
        "inject_bug": inject_bug,
        "states_explored": len(visited),
        "transitions_explored": transitions_explored,
        "deadlock_states": deadlock_states,
        "violation_count": len(invariant_violations),
        "violations": invariant_violations,
    }


def run_demo() -> dict[str, Any]:
    """Verify clean protocol and demonstrate counterexample detection on a bug."""
    clean = model_check_role_protocol(agents=("A", "B", "C"), max_epoch=3, inject_bug=None)
    buggy = model_check_role_protocol(
        agents=("A", "B"), max_epoch=2, inject_bug="split_brain_claim"
    )
    return {
        "module": MODULE_META["id"],
        "offline": True,
        "mode": "OFFLINE_SYNTHETIC",
        "clean_verification": clean,
        "bug_detection_probe": buggy,
    }
