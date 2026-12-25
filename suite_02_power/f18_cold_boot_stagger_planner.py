"""F18: Inrush & staggered cold-boot sequence planner (15A/20A + USB-C ring).

Pure Python stdlib, offline planning only. Event-driven scheduler enforcing:
  1. Topological dependency ordering (detects cycles and missing deps).
  2. Per-circuit instantaneous inrush + steady-state surge ceiling.
  3. Per-circuit NEC 80% continuous steady-state limit.
  4. USB-C ring sequential PD negotiation gap and ring surge budget.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

MODULE_META: dict[str, Any] = {
    "id": "f18_cold_boot_stagger_planner",
    "idea_number": 18,
    "name": "Inrush & Staggered Cold-Boot Sequence Planner",
    "category": "electrical_safety",
    "summary": (
        "Plans event-driven staggered cold-boot sequences across 15A/20A "
        "branch circuits and USB-C ring topology to avoid simultaneous "
        "inrush surges and PD brownouts."
    ),
    "status": "VERIFIED",
    "offline": True,
}


@dataclass(frozen=True)
class BootCircuit:
    """Branch circuit capacity limits for cold-boot planning."""

    circuit_id: str
    continuous_cap_w: float
    surge_cap_w: float

    def validate(self) -> None:
        if not self.circuit_id:
            raise ValueError("circuit_id must be non-empty")
        if self.continuous_cap_w <= 0 or not math.isfinite(self.continuous_cap_w):
            raise ValueError("continuous_cap_w must be finite and > 0")
        if self.surge_cap_w < self.continuous_cap_w or not math.isfinite(self.surge_cap_w):
            raise ValueError("surge_cap_w must be finite and >= continuous_cap_w")


@dataclass(frozen=True)
class BootDevice:
    """Device power, inrush transient, dependency, and USB-C ring metadata."""

    id: str
    circuit_id: str
    steady_w: float
    inrush_peak_w: float
    inrush_duration_s: float
    ramp_settle_s: float = 10.0
    boot_priority: int = 10
    depends_on: tuple[str, ...] = ()
    usb_c_ring_node: bool = False
    usb_c_ring_order: int | None = None
    usb_c_pd_w: float = 0.0

    def validate(self) -> None:
        if not self.id:
            raise ValueError("device id must be non-empty")
        if self.steady_w < 0 or not math.isfinite(self.steady_w):
            raise ValueError("steady_w must be finite and >= 0")
        if self.inrush_peak_w < self.steady_w or not math.isfinite(self.inrush_peak_w):
            raise ValueError("inrush_peak_w must be finite and >= steady_w")
        if self.inrush_duration_s <= 0 or not math.isfinite(self.inrush_duration_s):
            raise ValueError("inrush_duration_s must be finite and > 0")
        if self.ramp_settle_s < 0 or not math.isfinite(self.ramp_settle_s):
            raise ValueError("ramp_settle_s must be finite and >= 0")
        if self.usb_c_pd_w < 0 or not math.isfinite(self.usb_c_pd_w):
            raise ValueError("usb_c_pd_w must be finite and >= 0")


def _power_of_device_at(dev: BootDevice, start_t: float, t: float) -> float:
    if t < start_t - 1e-12:
        return 0.0
    if t < start_t + dev.inrush_duration_s - 1e-12:
        return dev.inrush_peak_w
    return dev.steady_w


def _check_dependencies(devices: Sequence[BootDevice]) -> dict[str, BootDevice]:
    by_id: dict[str, BootDevice] = {}
    for d in devices:
        d.validate()
        if d.id in by_id:
            raise ValueError(f"duplicate device id: {d.id}")
        by_id[d.id] = d
    for d in devices:
        for dep in d.depends_on:
            if dep not in by_id:
                raise ValueError(f"device {d.id} depends on unknown device {dep}")

    # Build combined dependency adjacency including implicit USB-C ring ordering edges.
    edges: dict[str, list[str]] = {d.id: list(d.depends_on) for d in devices}
    ring_devices = sorted(
        (d for d in devices if d.usb_c_ring_node),
        key=lambda d: (d.usb_c_ring_order if d.usb_c_ring_order is not None else 0, d.id),
    )
    for prev, curr in itertools.pairwise(ring_devices):
        edges[curr.id].append(prev.id)

    # Cycle detection via 3-color DFS over combined explicit + ring order edges.
    color: dict[str, int] = {d.id: 0 for d in devices}

    def dfs(node_id: str) -> None:
        color[node_id] = 1
        for dep in edges[node_id]:
            if color[dep] == 1:
                raise ValueError(f"dependency cycle detected involving {node_id} -> {dep}")
            if color[dep] == 0:
                dfs(dep)
        color[node_id] = 2

    for d in devices:
        if color[d.id] == 0:
            dfs(d.id)
    return by_id


def verify_boot_plan(
    devices: Sequence[BootDevice],
    circuits: Sequence[BootCircuit],
    starts: dict[str, float],
    *,
    usb_c_min_gap_s: float = 8.0,
    usb_c_ring_surge_cap_w: float = 240.0,
) -> dict[str, Any]:
    """Independently verify every electrical, dependency, and USB-C ring constraint."""
    if not math.isfinite(usb_c_min_gap_s) or usb_c_min_gap_s < 0:
        raise ValueError("usb_c_min_gap_s must be finite and >= 0")
    if not math.isfinite(usb_c_ring_surge_cap_w) or usb_c_ring_surge_cap_w <= 0:
        raise ValueError("usb_c_ring_surge_cap_w must be finite and > 0")
    by_id = _check_dependencies(devices)
    circ_map: dict[str, BootCircuit] = {}
    for c in circuits:
        c.validate()
        if c.circuit_id in circ_map:
            raise ValueError(f"duplicate circuit_id: {c.circuit_id}")
        circ_map[c.circuit_id] = c

    violations: list[str] = []
    valid_starts: dict[str, float] = {}

    for d in devices:
        if d.circuit_id not in circ_map:
            violations.append(f"UNKNOWN_CIRCUIT:{d.id}:{d.circuit_id}")
        if d.id not in starts:
            violations.append(f"MISSING_START:{d.id}")
            continue
        t_s = starts[d.id]
        if (
            isinstance(t_s, bool)
            or not isinstance(t_s, (int, float))
            or not math.isfinite(t_s)
            or t_s < 0.0
        ):
            violations.append(f"INVALID_START:{d.id}:{t_s}")
            continue
        valid_starts[d.id] = float(t_s)

    for d in devices:
        if d.id not in valid_starts:
            continue
        t_s = valid_starts[d.id]
        for dep in d.depends_on:
            if dep in valid_starts:
                min_ready = valid_starts[dep] + by_id[dep].ramp_settle_s
                if t_s < min_ready - 1e-9:
                    violations.append(f"DEP_VIOLATION:{d.id}_before_{dep}")

    # Check exact event boundary instants for each circuit.
    critical_times = sorted(
        {
            t
            for d in devices
            if d.id in valid_starts
            for t in (valid_starts[d.id], valid_starts[d.id] + d.inrush_duration_s)
        }
    )
    peak_by_circuit: dict[str, float] = {c.circuit_id: 0.0 for c in circuits}
    for t in critical_times:
        for c in circuits:
            load = sum(
                _power_of_device_at(d, valid_starts[d.id], t)
                for d in devices
                if d.circuit_id == c.circuit_id and d.id in valid_starts
            )
            peak_by_circuit[c.circuit_id] = max(peak_by_circuit[c.circuit_id], load)
            if load > c.surge_cap_w + 1e-9:
                violations.append(
                    f"SURGE_VIOLATION:{c.circuit_id}@t={t:.2f}s:{load:.1f}W>{c.surge_cap_w:.1f}W"
                )

    steady_by_circuit: dict[str, float] = {}
    for c in circuits:
        steady = sum(d.steady_w for d in devices if d.circuit_id == c.circuit_id)
        steady_by_circuit[c.circuit_id] = round(steady, 2)
        if steady > c.continuous_cap_w + 1e-9:
            violations.append(
                f"STEADY_OVER_CONTINUOUS:{c.circuit_id}:{steady:.1f}W>{c.continuous_cap_w:.1f}W"
            )

    # Check USB-C ring sequential order and PD surge window.
    ring_nodes = [d for d in devices if d.usb_c_ring_node and d.id in valid_starts]
    ring_nodes.sort(key=lambda d: (d.usb_c_ring_order if d.usb_c_ring_order is not None else 0, d.id))
    for prev, curr in itertools.pairwise(ring_nodes):
        if valid_starts[curr.id] < valid_starts[prev.id] + usb_c_min_gap_s - 1e-9:
            violations.append(f"USB_C_RING_GAP_VIOLATION:{prev.id}->{curr.id}")
    for t in critical_times:
        pd_active = sum(
            d.usb_c_pd_w
            for d in ring_nodes
            if valid_starts[d.id] - 1e-12 <= t < valid_starts[d.id] + d.inrush_duration_s - 1e-12
        )
        if pd_active > usb_c_ring_surge_cap_w + 1e-9:
            violations.append(
                f"USB_C_RING_SURGE:{pd_active:.1f}W>{usb_c_ring_surge_cap_w:.1f}W@t={t:.2f}s"
            )

    return {
        "valid": len(violations) == 0,
        "violations": violations,
        "peak_instantaneous_w": {k: round(v, 2) for k, v in peak_by_circuit.items()},
        "steady_w": steady_by_circuit,
        "headroom_steady_w": {
            cid: round(circ_map[cid].continuous_cap_w - steady_by_circuit[cid], 2)
            for cid in circ_map
        },
    }


def plan_cold_boot(
    devices: Sequence[BootDevice],
    circuits: Sequence[BootCircuit],
    *,
    usb_c_min_gap_s: float = 8.0,
    usb_c_ring_surge_cap_w: float = 240.0,
) -> dict[str, Any]:
    """Generate an event-driven staggered cold-boot schedule."""
    if usb_c_min_gap_s < 0 or not math.isfinite(usb_c_min_gap_s):
        raise ValueError("usb_c_min_gap_s must be finite and >= 0")
    if usb_c_ring_surge_cap_w <= 0 or not math.isfinite(usb_c_ring_surge_cap_w):
        raise ValueError("usb_c_ring_surge_cap_w must be finite and > 0")
    if not circuits:
        raise ValueError("circuits must be non-empty")

    by_id = _check_dependencies(devices)
    circ_map: dict[str, BootCircuit] = {}
    for c in circuits:
        c.validate()
        if c.circuit_id in circ_map:
            raise ValueError(f"duplicate circuit_id: {c.circuit_id}")
        circ_map[c.circuit_id] = c

    for d in devices:
        if d.circuit_id not in circ_map:
            raise ValueError(f"device {d.id} references unknown circuit {d.circuit_id}")

    # Pre-check steady-state continuous limits honestly.
    for c in circuits:
        steady = sum(d.steady_w for d in devices if d.circuit_id == c.circuit_id)
        if steady > c.continuous_cap_w + 1e-9:
            return {
                "module": MODULE_META["id"],
                "mode": "OFFLINE_PLANNER",
                "offline": True,
                "status": "STEADY_OVER_CONTINUOUS_LIMIT",
                "circuit_id": c.circuit_id,
                "steady_w": round(steady, 2),
                "continuous_cap_w": round(c.continuous_cap_w, 2),
            }
    for d in devices:
        if d.inrush_peak_w > circ_map[d.circuit_id].surge_cap_w + 1e-9:
            return {
                "module": MODULE_META["id"],
                "mode": "OFFLINE_PLANNER",
                "offline": True,
                "status": "SINGLE_DEVICE_INRUSH_EXCEEDS_CIRCUIT",
                "device_id": d.id,
                "inrush_peak_w": round(d.inrush_peak_w, 2),
                "surge_cap_w": round(circ_map[d.circuit_id].surge_cap_w, 2),
            }
        if d.usb_c_ring_node and d.usb_c_pd_w > usb_c_ring_surge_cap_w + 1e-9:
            return {
                "module": MODULE_META["id"],
                "mode": "OFFLINE_PLANNER",
                "offline": True,
                "status": "SINGLE_DEVICE_USB_C_PD_EXCEEDS_RING_CAP",
                "device_id": d.id,
                "usb_c_pd_w": round(d.usb_c_pd_w, 2),
                "usb_c_ring_surge_cap_w": round(usb_c_ring_surge_cap_w, 2),
            }

    ring_order_map: dict[str, int] = {}
    ring_devices = sorted(
        (d for d in devices if d.usb_c_ring_node),
        key=lambda d: (d.usb_c_ring_order if d.usb_c_ring_order is not None else 0, d.id),
    )
    for idx, d in enumerate(ring_devices):
        ring_order_map[d.id] = idx

    remaining = set(by_id)
    starts: dict[str, float] = {}

    def circuit_feasible(dev: BootDevice, t_start: float) -> bool:
        c = circ_map[dev.circuit_id]
        check_times = {t_start, t_start + dev.inrush_duration_s}
        for other_id, other_start in starts.items():
            other = by_id[other_id]
            if other.circuit_id != dev.circuit_id:
                continue
            t_end = other_start + other.inrush_duration_s
            if other_start >= t_start - 1e-12:
                check_times.add(other_start)
            if t_end >= t_start - 1e-12:
                check_times.add(t_end)
        for t in check_times:
            existing = sum(
                _power_of_device_at(by_id[oid], starts[oid], t)
                for oid in starts
                if by_id[oid].circuit_id == dev.circuit_id
            )
            add = _power_of_device_at(dev, t_start, t)
            if existing + add > c.surge_cap_w + 1e-9:
                return False
        return True

    def ring_feasible(dev: BootDevice, t_start: float) -> bool:
        if not dev.usb_c_ring_node:
            return True
        check_times = {t_start}
        for other_id, other_start in starts.items():
            other = by_id[other_id]
            if not other.usb_c_ring_node:
                continue
            t_end = other_start + other.inrush_duration_s
            if t_start - 1e-12 <= other_start < t_start + dev.inrush_duration_s - 1e-12:
                check_times.add(other_start)
            if t_start < t_end < t_start + dev.inrush_duration_s:
                check_times.add(t_end)
        for t in check_times:
            active_pd = sum(
                by_id[oid].usb_c_pd_w
                for oid in starts
                if by_id[oid].usb_c_ring_node
                and starts[oid] - 1e-12 <= t < starts[oid] + by_id[oid].inrush_duration_s - 1e-12
            )
            if active_pd + dev.usb_c_pd_w > usb_c_ring_surge_cap_w + 1e-9:
                return False
        return True

    def earliest_start_for(dev: BootDevice) -> float:
        t_min = 0.0
        for dep in dev.depends_on:
            t_min = max(t_min, starts[dep] + by_id[dep].ramp_settle_s)
        if dev.usb_c_ring_node:
            idx = ring_order_map[dev.id]
            if idx > 0:
                prev_id = ring_devices[idx - 1].id
                t_min = max(t_min, starts[prev_id] + usb_c_min_gap_s)

        candidate_times = {t_min}
        for oid, ostart in starts.items():
            t_end = ostart + by_id[oid].inrush_duration_s
            if t_end > t_min:
                candidate_times.add(t_end)

        for cand in sorted(candidate_times):
            if circuit_feasible(dev, cand) and ring_feasible(dev, cand):
                return cand
        raise RuntimeError(f"unable to schedule device {dev.id}")

    while remaining:
        ready = [
            by_id[did]
            for did in remaining
            if all(dep in starts for dep in by_id[did].depends_on)
            and (
                not by_id[did].usb_c_ring_node
                or ring_order_map[did] == 0
                or ring_devices[ring_order_map[did] - 1].id in starts
            )
        ]
        ready.sort(
            key=lambda d: (
                d.boot_priority,
                earliest_start_for(d),
                -d.inrush_peak_w,
                d.id,
            )
        )
        chosen = ready[0]
        starts[chosen.id] = earliest_start_for(chosen)
        remaining.remove(chosen.id)

    timeline = [
        {
            "device_id": d.id,
            "circuit_id": d.circuit_id,
            "start_s": round(starts[d.id], 2),
            "inrush_end_s": round(starts[d.id] + d.inrush_duration_s, 2),
            "ready_s": round(starts[d.id] + d.ramp_settle_s, 2),
            "inrush_peak_w": d.inrush_peak_w,
            "steady_w": d.steady_w,
            "usb_c_ring_order": d.usb_c_ring_order,
        }
        for d in sorted(devices, key=lambda x: (starts[x.id], x.id))
    ]
    verification = verify_boot_plan(
        devices,
        circuits,
        starts,
        usb_c_min_gap_s=usb_c_min_gap_s,
        usb_c_ring_surge_cap_w=usb_c_ring_surge_cap_w,
    )
    makespan_s = max(
        (starts[d.id] + max(d.inrush_duration_s, d.ramp_settle_s) for d in devices),
        default=0.0,
    )

    return {
        "module": MODULE_META["id"],
        "mode": "OFFLINE_PLANNER",
        "offline": True,
        "status": "OK" if verification["valid"] else "VERIFICATION_FAILED",
        "makespan_s": round(makespan_s, 2),
        "timeline": timeline,
        "verification": verification,
    }


def run_demo() -> dict[str, Any]:
    """Deterministic offline cold-boot stagger demo (15A + 20A + USB-C ring)."""
    circuits = [
        BootCircuit("C15A", continuous_cap_w=1440.0, surge_cap_w=1800.0),
        BootCircuit("C20A", continuous_cap_w=1920.0, surge_cap_w=2400.0),
    ]
    devices = [
        BootDevice("core_switch", "C15A", 85.0, 180.0, 4.0, 10.0, boot_priority=1),
        BootDevice("nas_array", "C15A", 220.0, 680.0, 6.0, 15.0, boot_priority=2, depends_on=("core_switch",)),
        BootDevice("host_a", "C15A", 280.0, 650.0, 5.0, 12.0, boot_priority=3, depends_on=("nas_array",)),
        BootDevice("host_b", "C15A", 260.0, 620.0, 5.0, 12.0, boot_priority=3, depends_on=("nas_array",)),
        BootDevice("gpu_box", "C20A", 420.0, 1050.0, 6.0, 15.0, boot_priority=3, depends_on=("core_switch",)),
        BootDevice(
            "ring_node_0", "C20A", 65.0, 140.0, 4.0, 8.0,
            boot_priority=4, depends_on=("core_switch",),
            usb_c_ring_node=True, usb_c_ring_order=0, usb_c_pd_w=100.0,
        ),
        BootDevice(
            "ring_node_1", "C20A", 65.0, 140.0, 4.0, 8.0,
            boot_priority=4, depends_on=("core_switch",),
            usb_c_ring_node=True, usb_c_ring_order=1, usb_c_pd_w=100.0,
        ),
        BootDevice(
            "ring_node_2", "C20A", 65.0, 140.0, 4.0, 8.0,
            boot_priority=4, depends_on=("core_switch",),
            usb_c_ring_node=True, usb_c_ring_order=2, usb_c_pd_w=100.0,
        ),
    ]
    return plan_cold_boot(devices, circuits, usb_c_min_gap_s=8.0, usb_c_ring_surge_cap_w=200.0)
