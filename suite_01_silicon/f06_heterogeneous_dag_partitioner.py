"""f06: Arrow Lake CPU + iGPU + NPU heterogeneous DAG scheduler/partitioner.

Implements HEFT-style critical-path upward-rank scheduling across heterogeneous
Arrow Lake compute engines (CPU, Xe-LPG iGPU, AI Boost NPU) while strictly
enforcing package TDP and shared DRAM memory-bandwidth envelopes.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Any, TypedDict


class ScheduledTaskRecord(TypedDict):
    """Typed scheduled task entry produced by partition_dag()."""

    task_id: str
    device: str
    upward_rank_ms: float
    start_ms: float
    end_ms: float
    duration_ms: float
    power_w: float
    bw_gbps: float

MODULE_META: dict[str, str] = {
    "id": "f06_heterogeneous_dag_partitioner",
    "name": "Arrow Lake Heterogeneous DAG Partitioner",
    "category": "heterogeneous_scheduling",
    "summary": (
        "Partitions task DAGs across CPU, iGPU, and NPU using upward-rank HEFT scheduling "
        "under strict package TDP and shared DRAM bandwidth envelopes."
    ),
    "status": "VERIFIED",
}


@dataclass(frozen=True)
class DeviceProfile:
    """Compute engine profile within an Arrow Lake SoC package."""

    device_id: str
    max_power_w: float
    max_mem_bw_gbps: float


@dataclass(frozen=True)
class DagTask:
    """Operator node in a heterogeneous execution DAG."""

    task_id: str
    deps: tuple[str, ...]
    output_bytes: int
    compute_ms_by_device: dict[str, float]
    power_w_by_device: dict[str, float]
    bw_gbps_by_device: dict[str, float]


def default_arrowlake_devices() -> list[DeviceProfile]:
    """Representative Arrow Lake CPU/iGPU/NPU package engine profiles."""
    return [
        DeviceProfile("CPU", max_power_w=45.0, max_mem_bw_gbps=72.0),
        DeviceProfile("IGPU", max_power_w=28.0, max_mem_bw_gbps=85.0),
        DeviceProfile("NPU", max_power_w=12.0, max_mem_bw_gbps=48.0),
    ]


def _default_transfer_ms(
    src_dev: str, dst_dev: str, n_bytes: int, transfer_bw_gbps: dict[tuple[str, str], float]
) -> float:
    if src_dev == dst_dev or n_bytes <= 0:
        return 0.0
    bw = transfer_bw_gbps.get((src_dev, dst_dev), transfer_bw_gbps.get((dst_dev, src_dev), 40.0))
    if not math.isfinite(bw) or bw <= 0.0:
        raise ValueError(
            f"non-finite or non-positive transfer bandwidth between {src_dev} and {dst_dev}"
        )
    # bytes / (GB/s) -> nanoseconds; divide by 1e6 -> milliseconds. +0.05 ms coherency barrier.
    return (n_bytes / (bw * 1e6)) + 0.05


def _validate_and_topo_sort(
    tasks: list[DagTask],
    devices: list[DeviceProfile],
    package_tdp_w: float,
    dram_bw_gbps: float,
    transfer_bw_gbps: dict[tuple[str, str], float] | None = None,
) -> list[str]:
    if not devices:
        raise ValueError("devices must be non-empty")
    if (
        not math.isfinite(package_tdp_w)
        or not math.isfinite(dram_bw_gbps)
        or package_tdp_w <= 0.0
        or dram_bw_gbps <= 0.0
    ):
        raise ValueError("package_tdp_w and dram_bw_gbps must be finite and positive")
    dev_map = {d.device_id: d for d in devices}
    if len(dev_map) != len(devices):
        raise ValueError("duplicate device_id")
    for dev in devices:
        if (
            not math.isfinite(dev.max_power_w)
            or dev.max_power_w <= 0.0
            or not math.isfinite(dev.max_mem_bw_gbps)
            or dev.max_mem_bw_gbps <= 0.0
        ):
            raise ValueError(
                f"device {dev.device_id} max_power_w and max_mem_bw_gbps must be finite and positive"
            )
    if transfer_bw_gbps is not None:
        for edge, bw in transfer_bw_gbps.items():
            if not math.isfinite(bw) or bw <= 0.0:
                raise ValueError(
                    f"transfer_bw_gbps for {edge} must be finite and positive, got {bw!r}"
                )

    task_map: dict[str, DagTask] = {}
    for task in tasks:
        if task.task_id in task_map:
            raise ValueError(f"duplicate task_id: {task.task_id}")
        if task.output_bytes < 0:
            raise ValueError(f"negative output_bytes on {task.task_id}")
        if not task.compute_ms_by_device:
            raise ValueError(f"task {task.task_id} has no eligible devices")
        feasible_any = False
        for dev_id, dur in task.compute_ms_by_device.items():
            if dev_id not in dev_map:
                raise ValueError(f"task {task.task_id} references unknown device {dev_id}")
            if dev_id not in task.power_w_by_device or dev_id not in task.bw_gbps_by_device:
                raise ValueError(
                    f"task {task.task_id} missing power or bandwidth entry for device {dev_id}"
                )
            pwr = task.power_w_by_device[dev_id]
            bw = task.bw_gbps_by_device[dev_id]
            if (
                not math.isfinite(dur)
                or not math.isfinite(pwr)
                or not math.isfinite(bw)
                or dur < 0.0
                or pwr < 0.0
                or bw < 0.0
            ):
                raise ValueError(
                    f"non-finite or negative cost on task {task.task_id} device {dev_id}"
                )
            if (
                pwr <= min(package_tdp_w, dev_map[dev_id].max_power_w) + 1e-9
                and bw <= min(dram_bw_gbps, dev_map[dev_id].max_mem_bw_gbps) + 1e-9
            ):
                feasible_any = True
        if not feasible_any:
            raise ValueError(f"task {task.task_id} exceeds TDP/bandwidth envelope on all devices")
        task_map[task.task_id] = task

    indeg: dict[str, int] = {t.task_id: 0 for t in tasks}
    succ: dict[str, list[str]] = {t.task_id: [] for t in tasks}
    for task in tasks:
        for dep in task.deps:
            if dep not in task_map:
                raise ValueError(f"task {task.task_id} depends on unknown task {dep}")
            indeg[task.task_id] += 1
            succ[dep].append(task.task_id)

    queue: deque[str] = deque(sorted(tid for tid, d in indeg.items() if d == 0))
    order: list[str] = []
    while queue:
        cur = queue.popleft()
        order.append(cur)
        for nxt in sorted(succ[cur]):
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                queue.append(nxt)

    if len(order) != len(tasks):
        raise ValueError("DAG contains a cycle")
    return order


def _earliest_feasible_start(
    ready_ms: float,
    dur_ms: float,
    dev_id: str,
    power_w: float,
    bw_gbps: float,
    scheduled: list[ScheduledTaskRecord],
    package_tdp_w: float,
    dram_bw_gbps: float,
) -> float:
    """Find earliest start >= ready_ms respecting device exclusivity, TDP, and DRAM BW."""
    if dur_ms == 0.0:
        return ready_ms
    candidates = {ready_ms}
    for item in scheduled:
        end_ms = item["end_ms"]
        if end_ms > ready_ms:
            candidates.add(end_ms)

    for start in sorted(candidates):
        end = start + dur_ms
        # Check every overlapping interval boundary inside [start, end).
        conflict = False
        check_points = {start}
        for item in scheduled:
            s_i = item["start_ms"]
            e_i = item["end_ms"]
            if s_i < end and e_i > start:
                if item["device"] == dev_id:
                    conflict = True
                    break
                if start <= s_i < end:
                    check_points.add(s_i)
        if conflict:
            continue
        for pt in sorted(check_points):
            pwr_sum = power_w
            bw_sum = bw_gbps
            for item in scheduled:
                s_i = item["start_ms"]
                e_i = item["end_ms"]
                if s_i <= pt < e_i:
                    pwr_sum += item["power_w"]
                    bw_sum += item["bw_gbps"]
            if pwr_sum > package_tdp_w + 1e-9 or bw_sum > dram_bw_gbps + 1e-9:
                conflict = True
                break
        if not conflict:
            return start
    # Fallback strictly after latest scheduled end (guaranteed feasible by validation).
    return max([ready_ms] + [item["end_ms"] for item in scheduled])


def partition_dag(
    tasks: list[DagTask],
    devices: list[DeviceProfile],
    package_tdp_w: float = 55.0,
    dram_bw_gbps: float = 100.0,
    transfer_bw_gbps: dict[tuple[str, str], float] | None = None,
) -> dict[str, Any]:
    """Schedule a DAG onto heterogeneous devices via constrained HEFT upward ranks."""
    topo = _validate_and_topo_sort(
        tasks, devices, package_tdp_w, dram_bw_gbps, transfer_bw_gbps=transfer_bw_gbps
    )
    if not tasks:
        return {
            "makespan_ms": 0.0,
            "cpu_only_makespan_ms": None,
            "speedup_vs_cpu_only": None,
            "total_energy_j": 0.0,
            "peak_concurrent_power_w": 0.0,
            "peak_concurrent_bw_gbps": 0.0,
            "device_utilization": {d.device_id: 0.0 for d in devices},
            "schedule": [],
        }

    task_map = {t.task_id: t for t in tasks}
    dev_map = {d.device_id: d for d in devices}
    xfer_map = transfer_bw_gbps or {
        ("CPU", "IGPU"): 52.0,
        ("CPU", "NPU"): 36.0,
        ("IGPU", "NPU"): 32.0,
    }
    succ: dict[str, list[str]] = {t.task_id: [] for t in tasks}
    for task in tasks:
        for dep in task.deps:
            succ[dep].append(task.task_id)

    # Upward ranks computed in reverse topological order.
    rank_u: dict[str, float] = {}
    for tid in reversed(topo):
        task = task_map[tid]
        avg_exec = sum(task.compute_ms_by_device.values()) / len(task.compute_ms_by_device)
        best_succ = 0.0
        for sid in succ[tid]:
            stask = task_map[sid]
            comm_vals = [
                _default_transfer_ms(d1, d2, task.output_bytes, xfer_map)
                for d1 in task.compute_ms_by_device
                for d2 in stask.compute_ms_by_device
            ]
            avg_comm = sum(comm_vals) / len(comm_vals)
            best_succ = max(best_succ, avg_comm + rank_u[sid])
        rank_u[tid] = avg_exec + best_succ

    # Respect topological readiness while breaking ties by descending upward rank.
    scheduled_map: dict[str, ScheduledTaskRecord] = {}
    scheduled_list: list[ScheduledTaskRecord] = []
    remaining = set(topo)

    while remaining:
        ready_tasks = [
            tid for tid in remaining if all(dep in scheduled_map for dep in task_map[tid].deps)
        ]
        tid = max(ready_tasks, key=lambda x: (round(rank_u[x], 9), x))
        remaining.remove(tid)
        task = task_map[tid]

        best_choice: ScheduledTaskRecord | None = None
        for dev_id in sorted(task.compute_ms_by_device):
            dur = task.compute_ms_by_device[dev_id]
            pwr = task.power_w_by_device[dev_id]
            bw = task.bw_gbps_by_device[dev_id]
            dev = dev_map[dev_id]
            if (
                pwr > min(package_tdp_w, dev.max_power_w) + 1e-9
                or bw > min(dram_bw_gbps, dev.max_mem_bw_gbps) + 1e-9
            ):
                continue
            ready_ms = 0.0
            for dep in task.deps:
                p_item = scheduled_map[dep]
                xfer = _default_transfer_ms(
                    p_item["device"], dev_id, task_map[dep].output_bytes, xfer_map
                )
                ready_ms = max(ready_ms, p_item["end_ms"] + xfer)
            start_ms = _earliest_feasible_start(
                ready_ms, dur, dev_id, pwr, bw, scheduled_list, package_tdp_w, dram_bw_gbps
            )
            end_ms = start_ms + dur
            cand: ScheduledTaskRecord = {
                "task_id": tid,
                "device": dev_id,
                "upward_rank_ms": round(rank_u[tid], 4),
                "start_ms": round(start_ms, 6),
                "end_ms": round(end_ms, 6),
                "duration_ms": round(dur, 6),
                "power_w": pwr,
                "bw_gbps": bw,
            }
            if best_choice is None or (
                cand["end_ms"],
                pwr * dur,
                dev_id,
            ) < (
                best_choice["end_ms"],
                best_choice["power_w"] * best_choice["duration_ms"],
                best_choice["device"],
            ):
                best_choice = cand

        if best_choice is None:
            raise ValueError(f"no feasible placement found for task {tid}")
        scheduled_map[tid] = best_choice
        scheduled_list.append(best_choice)

    makespan_ms = max(item["end_ms"] for item in scheduled_list)
    total_energy_j = sum(
        item["power_w"] * (item["duration_ms"] / 1000.0) for item in scheduled_list
    )

    # Verify exact peak concurrent power and DRAM bandwidth across all event starts.
    event_times = sorted({item["start_ms"] for item in scheduled_list})
    peak_pwr = 0.0
    peak_bw = 0.0
    for t in event_times:
        pwr_sum = sum(
            i["power_w"]
            for i in scheduled_list
            if i["start_ms"] <= t < i["end_ms"]
        )
        bw_sum = sum(
            i["bw_gbps"]
            for i in scheduled_list
            if i["start_ms"] <= t < i["end_ms"]
        )
        peak_pwr = max(peak_pwr, pwr_sum)
        peak_bw = max(peak_bw, bw_sum)

    util = {
        d.device_id: round(
            sum(i["duration_ms"] for i in scheduled_list if i["device"] == d.device_id)
            / makespan_ms,
            4,
        )
        if makespan_ms > 0.0
        else 0.0
        for d in devices
    }

    # CPU-only baseline if every task supports CPU.
    cpu_makespan: float | None = None
    speedup: float | None = None
    if all("CPU" in t.compute_ms_by_device for t in tasks):
        cpu_makespan = round(sum(t.compute_ms_by_device["CPU"] for t in tasks), 6)
        speedup = round(cpu_makespan / makespan_ms, 4) if makespan_ms > 0.0 else None

    scheduled_sorted = sorted(scheduled_list, key=lambda x: (x["start_ms"], x["task_id"]))
    return {
        "package_tdp_w": package_tdp_w,
        "dram_bw_gbps": dram_bw_gbps,
        "makespan_ms": round(makespan_ms, 6),
        "cpu_only_makespan_ms": cpu_makespan,
        "speedup_vs_cpu_only": speedup,
        "total_energy_j": round(total_energy_j, 6),
        "peak_concurrent_power_w": round(peak_pwr, 4),
        "peak_concurrent_bw_gbps": round(peak_bw, 4),
        "device_utilization": util,
        "schedule": scheduled_sorted,
    }


def run_demo() -> dict[str, Any]:
    """Run deterministic CPU+iGPU+NPU RAG pipeline partitioning demo."""
    devices = default_arrowlake_devices()
    mb = 1024 * 1024
    tasks = [
        DagTask(
            "tokenize",
            (),
            1 * mb,
            {"CPU": 2.0, "IGPU": 5.5, "NPU": 6.5},
            {"CPU": 14.0, "IGPU": 10.0, "NPU": 5.0},
            {"CPU": 12.0, "IGPU": 8.0, "NPU": 6.0},
        ),
        DagTask(
            "embed_batch",
            ("tokenize",),
            8 * mb,
            {"CPU": 18.0, "IGPU": 7.0, "NPU": 5.5},
            {"CPU": 36.0, "IGPU": 20.0, "NPU": 7.0},
            {"CPU": 40.0, "IGPU": 48.0, "NPU": 30.0},
        ),
        DagTask(
            "bm25_sparse",
            ("tokenize",),
            2 * mb,
            {"CPU": 6.0, "IGPU": 12.0},
            {"CPU": 18.0, "IGPU": 16.0},
            {"CPU": 24.0, "IGPU": 28.0},
        ),
        DagTask(
            "vision_ocr",
            (),
            16 * mb,
            {"CPU": 26.0, "IGPU": 8.5, "NPU": 10.0},
            {"CPU": 40.0, "IGPU": 22.0, "NPU": 8.0},
            {"CPU": 45.0, "IGPU": 52.0, "NPU": 32.0},
        ),
        DagTask(
            "rerank_cross",
            ("embed_batch", "bm25_sparse", "vision_ocr"),
            4 * mb,
            {"CPU": 14.0, "IGPU": 6.0, "NPU": 6.8},
            {"CPU": 32.0, "IGPU": 18.0, "NPU": 7.5},
            {"CPU": 36.0, "IGPU": 44.0, "NPU": 26.0},
        ),
        DagTask(
            "format_json",
            ("rerank_cross",),
            1 * mb,
            {"CPU": 1.8, "IGPU": 6.0},
            {"CPU": 10.0, "IGPU": 12.0},
            {"CPU": 10.0, "IGPU": 10.0},
        ),
    ]
    return {
        "mode": "OFFLINE_ANALYTICAL",
        "module_id": MODULE_META["id"],
        **partition_dag(tasks, devices, package_tdp_w=55.0, dram_bw_gbps=100.0),
    }
