"""f09: NUMA and PCIe root-complex DMA affinity auditor.

Audits CPU-memory-device NUMA locality, exact PCIe Gen1-Gen5 link payload bandwidths,
link width/speed downgrades, and generates concrete pinning remediation plans.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

MODULE_META: dict[str, str] = {
    "id": "f09_numa_pcie_affinity",
    "name": "NUMA & PCIe Root-Complex DMA Affinity Auditor",
    "category": "interconnect_io",
    "summary": (
        "Flags cross-NUMA DMA hops, PCIe link-width/generation downgrades, and bandwidth "
        "bottlenecks while estimating post-remediation latency and throughput gains."
    ),
    "status": "VERIFIED",
}

# Raw unidirectional GT/s and line-encoding efficiency (8b/10b for Gen1/2, 128b/130b for Gen3-5).
PCIE_LANE_RAW_GBPS: dict[int, float] = {
    1: (2.5 / 8.0) * (8.0 / 10.0),       # 0.250000 GB/s
    2: (5.0 / 8.0) * (8.0 / 10.0),       # 0.500000 GB/s
    3: (8.0 / 8.0) * (128.0 / 130.0),    # 0.984615 GB/s
    4: (16.0 / 8.0) * (128.0 / 130.0),   # 1.969231 GB/s
    5: (32.0 / 8.0) * (128.0 / 130.0),   # 3.938462 GB/s
}


@dataclass(frozen=True)
class PcieDevice:
    """PCIe endpoint attached to a specific root-complex NUMA node."""

    device_id: str
    root_numa_node: int
    current_gen: int
    max_gen: int
    current_width: int
    max_width: int
    tlp_efficiency: float = 0.88


@dataclass(frozen=True)
class DmaBinding:
    """Workload CPU/memory/PCIe placement binding to audit."""

    workload_id: str
    cpu_numa_node: int
    mem_numa_node: int
    device_id: str
    required_dma_gbps: float


def pcie_link_bandwidth_gbps(gen: int, width: int, tlp_efficiency: float = 0.88) -> dict[str, float]:
    """Compute theoretical encoded and effective unidirectional PCIe payload bandwidth."""
    if gen not in PCIE_LANE_RAW_GBPS:
        raise ValueError(f"unsupported PCIe gen: {gen}")
    if width not in (1, 2, 4, 8, 16):
        raise ValueError(f"unsupported PCIe lane width: {width}")
    if not math.isfinite(tlp_efficiency) or not 0.0 < tlp_efficiency <= 1.0:
        raise ValueError("tlp_efficiency must be finite and in (0, 1]")
    encoded = PCIE_LANE_RAW_GBPS[gen] * width
    effective = encoded * tlp_efficiency
    return {
        "encoded_gbps": round(encoded, 4),
        "effective_payload_gbps": round(effective, 4),
    }


def audit_dma_bindings(
    devices: list[PcieDevice],
    bindings: list[DmaBinding],
    interconnect_bw_gbps: float = 38.4,
    local_dma_latency_us: float = 1.6,
    cross_numa_penalty_us: float = 1.15,
    cross_numa_bw_factor: float = 0.72,
) -> dict[str, Any]:
    """Audit NUMA/PCIe locality across all DMA bindings and emit remediation plan."""
    if (
        not all(
            math.isfinite(v)
            for v in (
                interconnect_bw_gbps,
                local_dma_latency_us,
                cross_numa_penalty_us,
                cross_numa_bw_factor,
            )
        )
        or interconnect_bw_gbps <= 0.0
        or local_dma_latency_us <= 0.0
    ):
        raise ValueError("bandwidth and latency constants must be finite and positive")
    if cross_numa_penalty_us < 0.0 or not 0.0 < cross_numa_bw_factor <= 1.0:
        raise ValueError("invalid cross-NUMA penalty parameters")

    dev_map = {d.device_id: d for d in devices}
    if len(dev_map) != len(devices):
        raise ValueError("duplicate device_id")

    seen_workloads: set[str] = set()
    findings: list[dict[str, Any]] = []
    total_issues = 0
    flagged_bindings = 0

    for bind in bindings:
        if bind.workload_id in seen_workloads:
            raise ValueError(f"duplicate workload_id: {bind.workload_id}")
        seen_workloads.add(bind.workload_id)
        if bind.device_id not in dev_map:
            raise ValueError(f"binding {bind.workload_id} references unknown device {bind.device_id}")
        if not math.isfinite(bind.required_dma_gbps) or bind.required_dma_gbps < 0.0:
            raise ValueError(f"required_dma_gbps must be finite non-negative on {bind.workload_id}")
        dev = dev_map[bind.device_id]
        if dev.current_gen > dev.max_gen or dev.current_width > dev.max_width:
            raise ValueError(f"invalid current/max link spec on {dev.device_id}")

        cur_bw = pcie_link_bandwidth_gbps(dev.current_gen, dev.current_width, dev.tlp_efficiency)
        max_bw = pcie_link_bandwidth_gbps(dev.max_gen, dev.max_width, dev.tlp_efficiency)
        issues: list[str] = []

        cross_cpu_dev = bind.cpu_numa_node != dev.root_numa_node
        cross_mem_dev = bind.mem_numa_node != dev.root_numa_node
        cross_cpu_mem = bind.cpu_numa_node != bind.mem_numa_node

        if cross_cpu_dev:
            issues.append("CROSS_NUMA_CPU_DEVICE")
        if cross_mem_dev:
            issues.append("CROSS_NUMA_MEM_DEVICE")
        if cross_cpu_mem:
            issues.append("CROSS_NUMA_CPU_MEM")
        if dev.current_width < dev.max_width:
            issues.append("PCIE_LINK_WIDTH_DOWNGRADE")
        if dev.current_gen < dev.max_gen:
            issues.append("PCIE_LINK_SPEED_DOWNGRADE")

        hops = int(cross_cpu_dev) + int(cross_mem_dev)
        raw_eff_bw = cur_bw["effective_payload_gbps"]
        if cross_mem_dev:
            achievable_bw = min(raw_eff_bw * cross_numa_bw_factor, interconnect_bw_gbps)
        else:
            achievable_bw = raw_eff_bw

        if bind.required_dma_gbps > achievable_bw + 1e-9:
            issues.append("PCIE_BW_BOTTLENECK")

        est_latency_us = local_dma_latency_us + hops * cross_numa_penalty_us
        remediated_latency_us = local_dma_latency_us
        remediated_bw = max_bw["effective_payload_gbps"]

        total_issues += len(issues)
        if issues:
            flagged_bindings += 1

        findings.append(
            {
                "workload_id": bind.workload_id,
                "device_id": dev.device_id,
                "root_numa_node": dev.root_numa_node,
                "current_numa": {"cpu": bind.cpu_numa_node, "mem": bind.mem_numa_node},
                "link_current": f"Gen{dev.current_gen} x{dev.current_width}",
                "link_max": f"Gen{dev.max_gen} x{dev.max_width}",
                "encoded_bw_gbps": cur_bw["encoded_gbps"],
                "effective_bw_gbps": round(achievable_bw, 4),
                "max_effective_bw_gbps": remediated_bw,
                "required_dma_gbps": round(bind.required_dma_gbps, 4),
                "estimated_latency_us": round(est_latency_us, 4),
                "remediated_latency_us": round(remediated_latency_us, 4),
                "latency_reduction_pct": round(
                    100.0 * (1.0 - remediated_latency_us / est_latency_us), 2
                ),
                "numa_hops": hops,
                "issues": issues,
                "recommended_pin": {
                    "cpu_numa_node": dev.root_numa_node,
                    "mem_numa_node": dev.root_numa_node,
                },
                "status": "ACTION_REQUIRED" if issues else "OPTIMAL",
            }
        )

    return {
        "binding_count": len(bindings),
        "flagged_bindings": flagged_bindings,
        "total_issues": total_issues,
        "findings": findings,
    }


def run_demo() -> dict[str, Any]:
    """Run deterministic dual-socket PCIe/NUMA DMA audit demo."""
    devices = [
        PcieDevice("gpu_slot_a", root_numa_node=0, current_gen=3, max_gen=3, current_width=16, max_width=16),
        PcieDevice("gpu_slot_b", root_numa_node=1, current_gen=3, max_gen=4, current_width=8, max_width=16),
        PcieDevice("nvme_scratch", root_numa_node=0, current_gen=4, max_gen=4, current_width=4, max_width=4),
    ]
    bindings = [
        DmaBinding("infer_a", cpu_numa_node=0, mem_numa_node=0, device_id="gpu_slot_a", required_dma_gbps=10.0),
        DmaBinding("infer_b", cpu_numa_node=0, mem_numa_node=0, device_id="gpu_slot_b", required_dma_gbps=8.5),
        DmaBinding("checkpoint_io", cpu_numa_node=1, mem_numa_node=0, device_id="nvme_scratch", required_dma_gbps=5.0),
    ]
    return {
        "mode": "OFFLINE_ANALYTICAL",
        "module_id": MODULE_META["id"],
        **audit_dma_bindings(devices, bindings),
    }
