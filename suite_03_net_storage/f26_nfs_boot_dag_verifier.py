"""Idea #26: Offline systemd boot-ordering DAG cycle detector & NFSv4.2 latency modeler.

Implements Tarjan's Strongly Connected Components (SCC) to detect all ordering cycles
(including self-loops and multi-hop cycles), Kahn's topological sort for critical path
and parallel boot waves, systemd mount anti-pattern checks (missing `_netdev`), and an
NFSv4.2 RPC recovery latency model for `soft,timeo=30,retrans=3,nconnect=4,_netdev` vs
`hard` mounts.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

MODULE_META: dict[str, Any] = {
    "id": "f26_nfs_boot_dag_verifier",
    "name": "NFSv4.2 Boot DAG Verifier",
    "category": "storage_boot",
    "summary": (
        "Tarjan SCC systemd boot-ordering cycle detector, boot-wave planner, "
        "_netdev mount auditor, and NFSv4.2 RPC recovery latency modeler."
    ),
    "status": "VERIFIED",
}


@dataclass(frozen=True)
class UnitSpec:
    """Offline model of a systemd unit and its ordering/mount metadata."""

    name: str
    unit_type: str = "service"  # service | mount | target | timer
    after: tuple[str, ...] = ()
    before: tuple[str, ...] = ()
    requires: tuple[str, ...] = ()
    wants: tuple[str, ...] = ()
    est_start_s: float = 0.2
    mount_options: str = ""
    fstype: str = ""


def parse_nfs_options(options: str) -> dict[str, Any]:
    """Parse comma-separated NFS mount options into typed fields."""
    opts: dict[str, Any] = {
        "mode": "hard",  # Linux default if neither soft nor hard is specified
        "timeo_ds": 600,  # Linux NFSv4 default: 600 deciseconds (60.0s)
        "retrans": 2,  # Linux NFSv4 default
        "nconnect": 1,
        "proto": "tcp",
        "vers": "4.2",
        "netdev": False,
        "nofail": False,
        "automount": False,
        "systemd_mount_timeout_s": None,
        "raw_tokens": [],
    }
    tokens = [t.strip() for t in options.split(",") if t.strip()]
    opts["raw_tokens"] = tokens
    for tok in tokens:
        if tok == "soft":
            opts["mode"] = "soft"
        elif tok == "hard":
            opts["mode"] = "hard"
        elif tok == "_netdev":
            opts["netdev"] = True
        elif tok == "nofail":
            opts["nofail"] = True
        elif tok == "x-systemd.automount":
            opts["automount"] = True
        elif tok.startswith("timeo="):
            opts["timeo_ds"] = int(tok.split("=", 1)[1])
        elif tok.startswith("retrans="):
            opts["retrans"] = int(tok.split("=", 1)[1])
        elif tok.startswith("nconnect="):
            opts["nconnect"] = int(tok.split("=", 1)[1])
        elif tok.startswith("proto="):
            opts["proto"] = tok.split("=", 1)[1].lower()
        elif tok.startswith(("vers=", "nfsvers=")):
            opts["vers"] = tok.split("=", 1)[1]
        elif tok.startswith("x-systemd.mount-timeout="):
            val = tok.split("=", 1)[1].rstrip("s")
            opts["systemd_mount_timeout_s"] = float(val)
    if opts["timeo_ds"] <= 0:
        raise ValueError("NFS timeo must be > 0 deciseconds.")
    if opts["retrans"] < 0:
        raise ValueError("NFS retrans cannot be negative.")
    if opts["nconnect"] < 1 or opts["nconnect"] > 16:
        raise ValueError("NFS nconnect must be in [1, 16].")
    return opts


def model_nfs_recovery_latency(
    options: str,
    *,
    single_rpc_rtt_ms: float = 1.5,
    tcp_keepalive_detect_s: float = 2.0,
    server_outage_s: float = 15.0,
) -> dict[str, Any]:
    """Model NFSv4.2 RPC retry latency and failure behavior from mount options.

    Matches Linux `sunrpc` retry semantics:
    - TCP (`proto=tcp`): linear major timeout = `(retrans + 1) * (timeo / 10)` s.
    - UDP (`proto=udp`): exponential backoff = `(timeo / 10) * (2^(retrans + 1) - 1)` s.
    - `hard`: retries indefinitely until server returns (never returns EIO).
    - `soft`: returns EIO after major timeout (bounded D-state duration).
    """
    parsed = parse_nfs_options(options)
    timeo_s = parsed["timeo_ds"] / 10.0
    retrans = parsed["retrans"]
    attempts = retrans + 1

    if parsed["proto"] == "udp":
        schedule_s = [round(timeo_s * (2**i), 3) for i in range(attempts)]
    else:
        schedule_s = [round(timeo_s, 3) for _ in range(attempts)]
    major_timeout_s = round(sum(schedule_s), 3)

    is_soft = parsed["mode"] == "soft"
    effective_stall_s: float | None
    if is_soft:
        effective_stall_s = round(min(server_outage_s, major_timeout_s), 3)
        returns_eio = server_outage_s > major_timeout_s
    else:
        effective_stall_s = round(server_outage_s + tcp_keepalive_detect_s, 3)
        returns_eio = False

    # Parallel TCP channels improve steady-state fan-out and avoid single-socket HoL
    nconn = parsed["nconnect"]
    relative_throughput_factor = round(min(nconn, 1.0 + 0.85 * (nconn - 1)), 2)
    single_channel_blast_ratio = round(1.0 / nconn, 4)
    grace_period_s = 90.0 if parsed["vers"].startswith("4") else 0.0

    return {
        "parsed": {k: v for k, v in parsed.items() if k != "raw_tokens"},
        "timeo_s": round(timeo_s, 3),
        "attempts": attempts,
        "retry_schedule_s": schedule_s,
        "major_timeout_s": None if not is_soft else major_timeout_s,
        "unbounded_hang_risk": not is_soft,
        "returns_eio_on_outage": returns_eio,
        "expected_caller_stall_s": effective_stall_s,
        "normal_rpc_rtt_ms": single_rpc_rtt_ms,
        "nconnect_throughput_factor": relative_throughput_factor,
        "single_tcp_reset_blast_ratio": single_channel_blast_ratio,
        "nfsv4_grace_period_note_s": grace_period_s,
        "boot_safe_netdev": parsed["netdev"],
    }


def _build_ordering_graph(units: tuple[UnitSpec, ...]) -> tuple[dict[str, set[str]], list[str]]:
    names = {u.name for u in units}
    edges: dict[str, set[str]] = {u.name: set() for u in units}
    warnings: list[str] = []
    for u in units:
        if u.unit_type == "mount" and u.fstype.startswith("nfs"):
            parsed = parse_nfs_options(u.mount_options)
            if not parsed["netdev"]:
                warnings.append(
                    f"Unit {u.name}: NFS mount missing _netdev (risks ordering before local-fs.target)."
                )
            if "local-fs.target" in u.before and not parsed["netdev"]:
                warnings.append(
                    f"Unit {u.name}: NFS mount ordered Before=local-fs.target without _netdev."
                )
        for dep in u.after:
            if dep in names:
                edges[dep].add(u.name)  # dep starts before u
        for tgt in u.before:
            if tgt in names:
                edges[u.name].add(tgt)  # u starts before tgt
    return edges, warnings


def _tarjan_sccs(nodes: list[str], edges: dict[str, set[str]]) -> list[list[str]]:
    index_counter = 0
    index: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    on_stack: set[str] = set()
    stack: list[str] = []
    sccs: list[list[str]] = []

    def strongconnect(v: str) -> None:
        nonlocal index_counter
        index[v] = lowlink[v] = index_counter
        index_counter += 1
        stack.append(v)
        on_stack.add(v)
        for w in sorted(edges[v]):
            if w not in index:
                strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif w in on_stack:
                lowlink[v] = min(lowlink[v], index[w])
        if lowlink[v] == index[v]:
            comp: list[str] = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                comp.append(w)
                if w == v:
                    break
            sccs.append(sorted(comp))

    for n in sorted(nodes):
        if n not in index:
            strongconnect(n)
    return sccs


def verify_boot_dag(units: tuple[UnitSpec, ...]) -> dict[str, Any]:
    """Verify systemd boot ordering DAG is acyclic and compute waves & critical path."""
    if not units:
        raise ValueError("Unit list cannot be empty.")
    names = [u.name for u in units]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate unit names provided.")
    unit_map = {u.name: u for u in units}
    edges, warnings = _build_ordering_graph(units)

    sccs = _tarjan_sccs(names, edges)
    cycles = [
        comp for comp in sccs if len(comp) > 1 or (len(comp) == 1 and comp[0] in edges[comp[0]])
    ]

    if cycles:
        return {
            "dag_valid": False,
            "unit_count": len(units),
            "cycle_count": len(cycles),
            "cycles": sorted(cycles),
            "boot_waves": [],
            "critical_path_s": None,
            "critical_path": [],
            "warnings": warnings,
        }

    indegree = {n: 0 for n in names}
    for u, nbrs in edges.items():
        for v in nbrs:
            indegree[v] += 1

    # Boot waves (parallel layers) via Kahn's algorithm
    ready = sorted(n for n, d in indegree.items() if d == 0)
    waves: list[list[str]] = []
    topo: list[str] = []
    q_in = dict(indegree)
    while ready:
        waves.append(ready)
        topo.extend(ready)
        next_ready: list[str] = []
        for u in ready:
            for v in sorted(edges[u]):
                q_in[v] -= 1
                if q_in[v] == 0:
                    next_ready.append(v)
        ready = sorted(next_ready)

    # Longest path (critical path) in DAG
    dist: dict[str, float] = {n: unit_map[n].est_start_s for n in topo}
    prev: dict[str, str | None] = {n: None for n in topo}
    for u in topo:
        for v in sorted(edges[u]):
            cand = dist[u] + unit_map[v].est_start_s
            if cand > dist[v]:
                dist[v] = cand
                prev[v] = u

    end_node = max(topo, key=lambda n: dist[n])
    crit_path_dq: deque[str] = deque()
    cur: str | None = end_node
    while cur is not None:
        crit_path_dq.appendleft(cur)
        cur = prev[cur]

    return {
        "dag_valid": True,
        "unit_count": len(units),
        "cycle_count": 0,
        "cycles": [],
        "boot_waves": waves,
        "critical_path_s": round(dist[end_node], 3),
        "critical_path": list(crit_path_dq),
        "warnings": warnings,
    }


def run_demo() -> dict[str, Any]:
    """Deterministic offline verification of clean vs cyclic NFSv4.2 boot DAGs."""
    clean_units = (
        UnitSpec("local-fs.target", unit_type="target", est_start_s=0.5),
        UnitSpec("network-online.target", unit_type="target", after=("local-fs.target",), est_start_s=2.0),
        UnitSpec(
            "mnt-garage-cache.mount",
            unit_type="mount",
            after=("network-online.target",),
            before=("remote-fs.target",),
            est_start_s=0.8,
            fstype="nfs4",
            mount_options="vers=4.2,soft,timeo=30,retrans=3,nconnect=4,_netdev",
        ),
        UnitSpec("remote-fs.target", unit_type="target", after=("mnt-garage-cache.mount",), est_start_s=0.1),
        UnitSpec("ci-worker.service", unit_type="service", after=("remote-fs.target",), est_start_s=0.6),
    )
    cyclic_units = (
        UnitSpec("local-fs.target", unit_type="target", before=("network-online.target",), est_start_s=0.5),
        UnitSpec("network-online.target", unit_type="target", est_start_s=2.0),
        UnitSpec(
            "mnt-bad.mount",
            unit_type="mount",
            after=("network-online.target",),
            before=("local-fs.target",),
            est_start_s=0.8,
            fstype="nfs4",
            mount_options="vers=4.2,hard,timeo=600,retrans=2",
        ),
    )
    soft_model = model_nfs_recovery_latency("vers=4.2,soft,timeo=30,retrans=3,nconnect=4,_netdev")
    hard_model = model_nfs_recovery_latency("vers=4.2,hard,timeo=600,retrans=2,nconnect=1")
    return {
        "module_id": MODULE_META["id"],
        "mode": "offline_simulation",
        "offline": True,
        "clean_dag": verify_boot_dag(clean_units),
        "cyclic_dag": verify_boot_dag(cyclic_units),
        "nfs_recovery_comparison": {
            "soft_nconnect4_netdev": soft_model,
            "hard_default": hard_model,
        },
    }
