"""F16: Offline Time-of-Use, carbon-intensity & ambient-temp batch job shifter.

Pure Python stdlib, offline scheduling only. Places deferrable CI and research
jobs across discrete time slots to minimize weighted electricity cost, grid
carbon intensity, and ambient-temperature cooling overhead (PUE model) while
strictly enforcing release times, deadlines, and per-slot power caps.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

MODULE_META: dict[str, Any] = {
    "id": "f16_tou_carbon_shifter",
    "idea_number": 16,
    "name": "TOU, Carbon & Ambient-Temperature Batch Job Shifter",
    "category": "energy_economics",
    "summary": (
        "Offline scheduler shifting deferrable CI and research jobs toward "
        "low-tariff, low-carbon, and cooler ambient slots with explicit "
        "PUE cooling overhead and hard slot power caps."
    ),
    "status": "VERIFIED",
    "offline": True,
}


@dataclass(frozen=True)
class TimeSlot:
    """Grid tariff, carbon, ambient temperature, and cap for one schedule slot."""

    index: int
    tou_usd_per_kwh: float
    carbon_g_per_kwh: float
    ambient_c: float
    slot_power_cap_w: float
    slot_hours: float = 1.0

    def validate(self) -> None:
        if self.tou_usd_per_kwh < 0 or not math.isfinite(self.tou_usd_per_kwh):
            raise ValueError("tou_usd_per_kwh must be finite and >= 0")
        if self.carbon_g_per_kwh < 0 or not math.isfinite(self.carbon_g_per_kwh):
            raise ValueError("carbon_g_per_kwh must be finite and >= 0")
        if not math.isfinite(self.ambient_c):
            raise ValueError("ambient_c must be finite")
        if self.slot_power_cap_w <= 0 or not math.isfinite(self.slot_power_cap_w):
            raise ValueError("slot_power_cap_w must be finite and > 0")
        if self.slot_hours <= 0 or not math.isfinite(self.slot_hours):
            raise ValueError("slot_hours must be finite and > 0")


@dataclass(frozen=True)
class DeferrableJob:
    """Contiguous CI or research job eligible for offline slot shifting."""

    id: str
    power_w: float
    duration_slots: int
    earliest_slot: int
    deadline_slot: int  # Exclusive end slot index (job runs in [start, start+dur)).
    baseline_start_slot: int
    deferrable: bool = True

    def validate(self, num_slots: int) -> None:
        if not self.id:
            raise ValueError("job id must be non-empty")
        if self.power_w <= 0 or not math.isfinite(self.power_w):
            raise ValueError("job power_w must be finite and > 0")
        if self.duration_slots < 1:
            raise ValueError("duration_slots must be >= 1")
        if self.earliest_slot < 0 or self.deadline_slot > num_slots:
            raise ValueError(f"job {self.id} window exceeds schedule bounds")
        if self.deadline_slot - self.earliest_slot < self.duration_slots:
            raise ValueError(f"job {self.id} window shorter than duration")
        if (
            self.baseline_start_slot < 0
            or self.baseline_start_slot + self.duration_slots > num_slots
        ):
            raise ValueError(f"job {self.id} baseline_start_slot out of bounds")


def ambient_pue(
    ambient_c: float,
    *,
    base_pue: float = 1.08,
    free_cooling_c: float = 18.0,
    cooling_slope_per_c: float = 0.012,
) -> float:
    """Simple monotonic ambient-temperature PUE model."""
    if not all(
        math.isfinite(v) for v in (ambient_c, base_pue, free_cooling_c, cooling_slope_per_c)
    ):
        raise ValueError("ambient_pue parameters must be finite")
    if base_pue < 1.0:
        raise ValueError("base_pue must be >= 1.0")
    if cooling_slope_per_c < 0:
        raise ValueError("cooling_slope_per_c must be >= 0")
    return base_pue + cooling_slope_per_c * max(0.0, ambient_c - free_cooling_c)


def _evaluate_schedule(
    jobs: Sequence[DeferrableJob],
    slots: Sequence[TimeSlot],
    starts: dict[str, int],
    *,
    base_pue: float,
    free_cooling_c: float,
    cooling_slope_per_c: float,
) -> dict[str, Any]:
    slot_load_w = [0.0] * len(slots)
    total_it_kwh = 0.0
    total_site_kwh = 0.0
    total_cost_usd = 0.0
    total_carbon_g = 0.0
    max_ambient_c = -math.inf

    for job in jobs:
        s = starts[job.id]
        for idx in range(s, s + job.duration_slots):
            slot = slots[idx]
            slot_load_w[idx] += job.power_w
            it_kwh = (job.power_w * slot.slot_hours) / 1000.0
            pue = ambient_pue(
                slot.ambient_c,
                base_pue=base_pue,
                free_cooling_c=free_cooling_c,
                cooling_slope_per_c=cooling_slope_per_c,
            )
            site_kwh = it_kwh * pue
            total_it_kwh += it_kwh
            total_site_kwh += site_kwh
            total_cost_usd += site_kwh * slot.tou_usd_per_kwh
            total_carbon_g += site_kwh * slot.carbon_g_per_kwh
            max_ambient_c = max(max_ambient_c, slot.ambient_c)

    cap_violations = [
        {
            "slot": slots[i].index,
            "load_w": round(slot_load_w[i], 2),
            "cap_w": round(slots[i].slot_power_cap_w, 2),
        }
        for i in range(len(slots))
        if slot_load_w[i] > slots[i].slot_power_cap_w + 1e-9
    ]

    return {
        "starts": dict(starts),
        "it_kwh": round(total_it_kwh, 4),
        "site_kwh": round(total_site_kwh, 4),
        "cost_usd": round(total_cost_usd, 4),
        "carbon_g": round(total_carbon_g, 2),
        "peak_slot_load_w": round(max(slot_load_w) if slot_load_w else 0.0, 2),
        "peak_ambient_c": round(max_ambient_c, 2) if jobs else None,
        "cap_violations": cap_violations,
    }


def shift_jobs(
    jobs: Sequence[DeferrableJob],
    slots: Sequence[TimeSlot],
    *,
    weight_cost: float = 1.0,
    weight_carbon: float = 0.25,
    weight_thermal: float = 0.015,
    base_pue: float = 1.08,
    free_cooling_c: float = 18.0,
    cooling_slope_per_c: float = 0.012,
) -> dict[str, Any]:
    """Shift deferrable jobs to minimize weighted TOU, carbon, and thermal cost."""
    if not slots:
        raise ValueError("slots must be non-empty")
    if not all(
        math.isfinite(v)
        for v in (
            weight_cost,
            weight_carbon,
            weight_thermal,
            base_pue,
            free_cooling_c,
            cooling_slope_per_c,
        )
    ):
        raise ValueError("weights and PUE parameters must be finite")
    if weight_cost < 0 or weight_carbon < 0 or weight_thermal < 0:
        raise ValueError("weights must be >= 0")
    if base_pue < 1.0 or cooling_slope_per_c < 0:
        raise ValueError("base_pue must be >= 1.0 and cooling_slope_per_c >= 0")
    for s in slots:
        s.validate()
    seen_ids: set[str] = set()
    for j in jobs:
        j.validate(len(slots))
        if j.id in seen_ids:
            raise ValueError(f"duplicate job id: {j.id}")
        seen_ids.add(j.id)

    baseline_starts = {j.id: j.baseline_start_slot for j in jobs}
    baseline = _evaluate_schedule(
        jobs,
        slots,
        baseline_starts,
        base_pue=base_pue,
        free_cooling_c=free_cooling_c,
        cooling_slope_per_c=cooling_slope_per_c,
    )

    slot_load_w = [0.0] * len(slots)
    opt_starts: dict[str, int] = {}

    pinned = [j for j in jobs if not j.deferrable]
    deferrable = [j for j in jobs if j.deferrable]

    for j in pinned:
        opt_starts[j.id] = j.baseline_start_slot
        for idx in range(j.baseline_start_slot, j.baseline_start_slot + j.duration_slots):
            slot_load_w[idx] += j.power_w
            if slot_load_w[idx] > slots[idx].slot_power_cap_w + 1e-9:
                return {
                    "module": MODULE_META["id"],
                    "mode": "OFFLINE_SCHEDULER",
                    "offline": True,
                    "status": "INFEASIBLE_PINNED_OVER_CAP",
                    "failed_job_id": j.id,
                    "baseline": baseline,
                }

    def placement_objective(job: DeferrableJob, start: int) -> float:
        score = 0.0
        for idx in range(start, start + job.duration_slots):
            slot = slots[idx]
            pue = ambient_pue(
                slot.ambient_c,
                base_pue=base_pue,
                free_cooling_c=free_cooling_c,
                cooling_slope_per_c=cooling_slope_per_c,
            )
            site_kwh = (job.power_w * slot.slot_hours / 1000.0) * pue
            cost = site_kwh * slot.tou_usd_per_kwh
            carbon_kg = site_kwh * (slot.carbon_g_per_kwh / 1000.0)
            thermal_pen = max(0.0, slot.ambient_c - free_cooling_c) * site_kwh
            score += weight_cost * cost + weight_carbon * carbon_kg + weight_thermal * thermal_pen
        return score

    # Place tightest/heaviest deferrable jobs first.
    ordered = sorted(
        deferrable,
        key=lambda j: (
            j.deadline_slot - j.earliest_slot - j.duration_slots,
            -j.power_w * j.duration_slots,
            j.id,
        ),
    )

    for j in ordered:
        best_start: int | None = None
        best_score = math.inf
        last_start = j.deadline_slot - j.duration_slots
        for start in range(j.earliest_slot, last_start + 1):
            if any(
                slot_load_w[idx] + j.power_w > slots[idx].slot_power_cap_w + 1e-9
                for idx in range(start, start + j.duration_slots)
            ):
                continue
            sc = placement_objective(j, start)
            if sc < best_score - 1e-12:
                best_score = sc
                best_start = start
        if best_start is None:
            return {
                "module": MODULE_META["id"],
                "mode": "OFFLINE_SCHEDULER",
                "offline": True,
                "status": "INFEASIBLE_NO_CAPACITY",
                "failed_job_id": j.id,
                "baseline": baseline,
            }
        opt_starts[j.id] = best_start
        for idx in range(best_start, best_start + j.duration_slots):
            slot_load_w[idx] += j.power_w

    optimized = _evaluate_schedule(
        jobs,
        slots,
        opt_starts,
        base_pue=base_pue,
        free_cooling_c=free_cooling_c,
        cooling_slope_per_c=cooling_slope_per_c,
    )

    base_cost = baseline["cost_usd"]
    base_carbon = baseline["carbon_g"]
    cost_savings_pct = (
        ((base_cost - optimized["cost_usd"]) / base_cost) * 100.0
        if base_cost > 0
        else 0.0
    )
    carbon_savings_pct = (
        ((base_carbon - optimized["carbon_g"]) / base_carbon) * 100.0
        if base_carbon > 0
        else 0.0
    )

    return {
        "module": MODULE_META["id"],
        "mode": "OFFLINE_SCHEDULER",
        "offline": True,
        "status": "OK",
        "baseline": baseline,
        "optimized": optimized,
        "cost_savings_usd": round(base_cost - optimized["cost_usd"], 4),
        "cost_savings_pct": round(cost_savings_pct, 2),
        "carbon_savings_g": round(base_carbon - optimized["carbon_g"], 2),
        "carbon_savings_pct": round(carbon_savings_pct, 2),
    }


def run_demo() -> dict[str, Any]:
    """Deterministic offline 24-hour demo shifting CI/eval runs off peak."""
    slots: list[TimeSlot] = []
    for h in range(24):
        if 16 <= h <= 20:
            tou, carbon = 0.42, 460.0
        elif 9 <= h <= 15:
            tou, carbon = 0.21, 190.0
        else:
            tou, carbon = 0.11, 270.0
        ambient = 19.0 + 7.5 * math.sin(math.pi * (h - 6) / 14.0) if 6 <= h <= 20 else 16.5
        slots.append(
            TimeSlot(
                index=h,
                tou_usd_per_kwh=tou,
                carbon_g_per_kwh=carbon,
                ambient_c=round(ambient, 2),
                slot_power_cap_w=1200.0,
            )
        )

    jobs = [
        DeferrableJob("ci_night_matrix", 450.0, 3, 0, 24, baseline_start_slot=17),
        DeferrableJob("research_sweep", 600.0, 2, 0, 24, baseline_start_slot=18),
        DeferrableJob("docs_mirror_sync", 220.0, 2, 8, 22, baseline_start_slot=16),
        DeferrableJob("always_on_core", 250.0, 24, 0, 24, baseline_start_slot=0, deferrable=False),
    ]
    return shift_jobs(jobs, slots)
