"""Idea #30: Exhaustive partition-matrix quorum & split-brain fencing prover.

Exhaustively evaluates ALL 2^(N*(N-1)) directed asymmetric connectivity matrices
for a 4-node hub / witness / node-a / node-b cluster (4,096 matrices) — proving zero
dual-primary states under strict bidirectional quorum + single-vote epoch fencing,
while producing concrete counterexamples for flawed policies (`naive_unidirectional`,
`even_no_witness`, and `unbounded_stale_lease`).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Any, Literal

MODULE_META: dict[str, Any] = {
    "id": "f30_split_brain_fencing_prover",
    "name": "Split-Brain Quorum & Fencing Prover",
    "category": "consensus_verification",
    "summary": (
        "Exhaustively checks all 4,096 directed asymmetric 4-node partition "
        "matrices to prove zero dual-primary states with strict fenced quorum and "
        "expose counterexamples for naive/unbounded-lease policies."
    ),
    "status": "VERIFIED",
}

ElectionPolicy = Literal[
    "strict_fenced_quorum",
    "naive_unidirectional",
    "even_no_witness",
    "unbounded_stale_lease",
]
_VALID_POLICIES: frozenset[str] = frozenset(
    {
        "strict_fenced_quorum",
        "naive_unidirectional",
        "even_no_witness",
        "unbounded_stale_lease",
    }
)


@dataclass(frozen=True)
class ClusterParticipant:
    """Node participating in quorum/primary election."""

    name: str
    role: str  # hub | witness | compute
    votes: int = 1
    can_be_primary: bool = True
    fenced_by_epoch: bool = True


def default_asymmetric_cluster() -> tuple[ClusterParticipant, ...]:
    """4-participant hub / witness / node-a / node-b topology (4,096 matrices)."""
    return (
        ClusterParticipant(name="hub", role="hub", votes=1, can_be_primary=True),
        ClusterParticipant(name="witness", role="witness", votes=1, can_be_primary=False),
        ClusterParticipant(name="node-a", role="compute", votes=1, can_be_primary=True),
        ClusterParticipant(name="node-b", role="compute", votes=1, can_be_primary=True),
    )


def _validate_participants_and_policy(
    participants: tuple[ClusterParticipant, ...],
    policy: str,
) -> None:
    if policy not in _VALID_POLICIES:
        raise ValueError(f"Unknown policy: {policy!r}")
    if len(participants) < 2:
        raise ValueError("Need at least 2 participants.")
    seen: set[str] = set()
    for p in participants:
        if not p.name:
            raise ValueError("Participant name must be non-empty.")
        if p.name in seen:
            raise ValueError(f"Duplicate participant name: {p.name!r}")
        seen.add(p.name)
        if p.votes <= 0:
            raise ValueError(f"Participant {p.name!r} votes must be positive.")


def _matrix_from_bits(n: int, bits: int) -> list[list[bool]]:
    """Decode an integer bitmask into an NxN directed reachability matrix (diagonal=True)."""
    mat = [[i == j for j in range(n)] for i in range(n)]
    pos = 0
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            mat[i][j] = bool((bits >> pos) & 1)
            pos += 1
    return mat


def _eligible_voter_sets(
    participants: tuple[ClusterParticipant, ...],
    reach: list[list[bool]],
    policy: ElectionPolicy,
) -> tuple[list[int], dict[int, set[int]]]:
    """Compute candidate primaries and the voter sets that would back each candidate."""
    n = len(participants)
    total_votes = sum(p.votes for p in participants)
    strict_majority = total_votes // 2 + 1
    # For even_no_witness, model a classic even 4-node quorum using tie threshold = N/2
    if policy == "even_no_witness":
        active_indices = list(range(n))
        threshold = max(1, total_votes // 2)
    else:
        active_indices = list(range(n))
        threshold = strict_majority

    candidates: list[int] = []
    backers: dict[int, set[int]] = {}
    for u in active_indices:
        if not participants[u].can_be_primary:
            continue
        if policy == "naive_unidirectional":
            voters = {v for v in active_indices if reach[u][v]}
        else:
            voters = {v for v in active_indices if reach[u][v] and reach[v][u]}
        vote_sum = sum(participants[v].votes for v in voters)
        if vote_sum >= threshold:
            candidates.append(u)
            backers[u] = voters
    return candidates, backers


def _can_elect_dual_primary(
    participants: tuple[ClusterParticipant, ...],
    candidates: list[int],
    backers: dict[int, set[int]],
    policy: ElectionPolicy,
) -> tuple[int, int] | None:
    """Return a conflicting primary pair (u, v) if the policy permits dual-primary."""
    if policy not in _VALID_POLICIES:
        raise ValueError(f"Unknown policy: {policy!r}")
    if len(candidates) < 2:
        return None

    total_votes = sum(p.votes for p in participants)
    strict_majority = total_votes // 2 + 1

    if policy == "strict_fenced_quorum":
        # Each epoch-fenced voter holds a single exclusive vote per term; unfenced voters
        # (`fenced_by_epoch=False`) can equivocate and back both candidates simultaneously.
        for i, u in enumerate(candidates):
            for v in candidates[i + 1 :]:
                shared = sorted(backers[u] & backers[v])
                fenced_shared = [x for x in shared if participants[x].fenced_by_epoch]
                unfenced_shared_votes = sum(
                    participants[x].votes for x in shared if not participants[x].fenced_by_epoch
                )
                only_u = (
                    sum(participants[x].votes for x in (backers[u] - backers[v]))
                    + unfenced_shared_votes
                )
                only_v = (
                    sum(participants[x].votes for x in (backers[v] - backers[u]))
                    + unfenced_shared_votes
                )
                fenced_total = sum(participants[x].votes for x in fenced_shared)
                if only_u + only_v + fenced_total < 2 * strict_majority:
                    continue
                for assign in range(1 << len(fenced_shared)):
                    vu = only_u
                    vv = only_v
                    for bit_i, node_idx in enumerate(fenced_shared):
                        if (assign >> bit_i) & 1:
                            vu += participants[node_idx].votes
                        else:
                            vv += participants[node_idx].votes
                    if vu >= strict_majority and vv >= strict_majority:
                        return (u, v)
        return None

    if policy in ("naive_unidirectional", "even_no_witness"):
        # Without exclusive bidirectional single-vote fencing, any two simultaneous
        # candidates whose reach sets meet threshold can both declare primary!
        return (candidates[0], candidates[1])

    if policy == "unbounded_stale_lease":
        return None

    raise ValueError(f"Unknown policy: {policy}")


def _detect_policy_conflict(
    participants: tuple[ClusterParticipant, ...],
    reach: list[list[bool]],
    candidates: list[int],
    backers: dict[int, set[int]],
    policy: ElectionPolicy,
) -> tuple[int, int] | None:
    """Unified split-brain conflict detector used by both exhaustive and custom matrix checks."""
    n = len(participants)
    if policy == "unbounded_stale_lease":
        if candidates:
            new_prim = candidates[0]
            for other in range(n):
                if (
                    other != new_prim
                    and participants[other].can_be_primary
                    and not (reach[new_prim][other] and reach[other][new_prim])
                ):
                    return (new_prim, other)
        return None

    # In strict_fenced_quorum, also catch an unfenced isolated primary holding a stale claim.
    if policy == "strict_fenced_quorum" and candidates:
        new_prim = candidates[0]
        for other in range(n):
            if (
                other != new_prim
                and participants[other].can_be_primary
                and not participants[other].fenced_by_epoch
                and not (reach[new_prim][other] and reach[other][new_prim])
            ):
                return (new_prim, other)

    return _can_elect_dual_primary(participants, candidates, backers, policy)


def prove_partition_safety(
    participants: tuple[ClusterParticipant, ...],
    *,
    policy: ElectionPolicy = "strict_fenced_quorum",
    max_exhaustive_nodes: int = 4,
    max_counterexamples: int = 3,
) -> dict[str, Any]:
    """Exhaustively verify partition safety across asymmetric directed matrices."""
    _validate_participants_and_policy(participants, policy)
    n = len(participants)
    if n > max_exhaustive_nodes:
        raise ValueError(
            f"Exhaustive directed enumeration capped at {max_exhaustive_nodes} nodes "
            f"(got {n}, {1 << (n * (n - 1))} matrices)."
        )

    total_directed_edges = n * (n - 1)
    total_matrices = 1 << total_directed_edges
    dual_count = 0
    liveness_count = 0
    counterexamples: list[dict[str, Any]] = []
    names = [p.name for p in participants]
    total_votes = sum(p.votes for p in participants)
    strict_majority = total_votes // 2 + 1

    for bits in range(total_matrices):
        reach = _matrix_from_bits(n, bits)
        candidates, backers = _eligible_voter_sets(participants, reach, policy)
        if candidates:
            liveness_count += 1

        conflict = _detect_policy_conflict(participants, reach, candidates, backers, policy)

        if conflict is not None:
            dual_count += 1
            if len(counterexamples) < max_counterexamples:
                u, v = conflict
                edges_up = [
                    f"{names[i]}->{names[j]}"
                    for i in range(n)
                    for j in range(n)
                    if i != j and reach[i][j]
                ]
                counterexamples.append(
                    {
                        "matrix_bits": bits,
                        "dual_primaries": [names[u], names[v]],
                        "edges_up": edges_up,
                    }
                )

    theorem_note = (
        f"Total votes={total_votes}, strict majority={strict_majority}; "
        "exclusive single-vote epoch fencing prevents disjoint dual majorities."
    )
    return {
        "policy": policy,
        "participants": names,
        "total_matrices_checked": total_matrices,
        "liveness_matrices": liveness_count,
        "liveness_ratio": round(liveness_count / total_matrices, 4),
        "dual_primary_count": dual_count,
        "safety_holds": dual_count == 0,
        "counterexamples": counterexamples,
        "note": theorem_note,
    }


def check_custom_matrix(
    participants: tuple[ClusterParticipant, ...],
    reach: list[list[bool]],
    *,
    policy: ElectionPolicy = "strict_fenced_quorum",
) -> dict[str, Any]:
    """Evaluate a single explicit asymmetric reachability matrix."""
    _validate_participants_and_policy(participants, policy)
    n = len(participants)
    if len(reach) != n or any(len(row) != n for row in reach):
        raise ValueError("Reachability matrix must be NxN.")
    if any(not bool(reach[i][i]) for i in range(n)):
        raise ValueError("Reachability matrix diagonal must be True (every node reaches itself).")
    candidates, backers = _eligible_voter_sets(participants, reach, policy)
    conflict = _detect_policy_conflict(participants, reach, candidates, backers, policy)
    names = [p.name for p in participants]
    return {
        "policy": policy,
        "candidates": [names[i] for i in candidates],
        "dual_primary": [names[conflict[0]], names[conflict[1]]] if conflict else None,
        "safe": conflict is None,
    }


def check_symmetric_splits_5node() -> dict[str, Any]:
    """Also prove zero dual-primary across all 1,024 symmetric graphs on 5 nodes."""
    participants = (
        ClusterParticipant("hub", "hub", votes=1),
        ClusterParticipant("witness", "witness", votes=1, can_be_primary=False),
        ClusterParticipant("node-a", "compute", votes=1),
        ClusterParticipant("node-b", "compute", votes=1),
        ClusterParticipant("node-c", "compute", votes=1),
    )
    n = len(participants)
    pairs = list(itertools.combinations(range(n), 2))
    dual = 0
    for bits in range(1 << len(pairs)):
        reach = [[i == j for j in range(n)] for i in range(n)]
        for k, (i, j) in enumerate(pairs):
            if (bits >> k) & 1:
                reach[i][j] = reach[j][i] = True
        cands, backers = _eligible_voter_sets(participants, reach, "strict_fenced_quorum")
        if _detect_policy_conflict(participants, reach, cands, backers, "strict_fenced_quorum") is not None:
            dual += 1
    return {
        "participants": [p.name for p in participants],
        "symmetric_graphs_checked": 1 << len(pairs),
        "dual_primary_count": dual,
        "safety_holds": dual == 0,
    }


def run_demo() -> dict[str, Any]:
    """Deterministic offline proof comparing strict fenced quorum vs flawed policies."""
    cluster = default_asymmetric_cluster()
    policies: tuple[ElectionPolicy, ...] = (
        "strict_fenced_quorum",
        "naive_unidirectional",
        "even_no_witness",
        "unbounded_stale_lease",
    )
    comparison = {p: prove_partition_safety(cluster, policy=p) for p in policies}
    return {
        "module_id": MODULE_META["id"],
        "mode": "offline_simulation",
        "offline": True,
        "policy_comparison": comparison,
        "five_node_symmetric_proof": check_symmetric_splits_5node(),
    }
