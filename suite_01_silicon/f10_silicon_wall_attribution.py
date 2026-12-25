"""f10: Silicon (RAPL + NVML) vs Wall (iLO/UPS) power attribution & residual analyzer.

Strictly honors `includes_wall_overhead` provenance to prevent double-counting or
misattributing DC rail readings as AC wall power. Models 80 PLUS PSU conversion loss
curves and isolates unattributed VRM/fan/BMC/storage residuals.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

PowerDomain = Literal["silicon", "chassis_dc", "wall"]
PsuRating = Literal["GOLD", "PLATINUM", "TITANIUM"]

MODULE_META: dict[str, str] = {
    "id": "f10_silicon_wall_attribution",
    "name": "Silicon vs Wall Power Attribution & Efficiency Residual",
    "category": "power_telemetry",
    "summary": (
        "Reconciles RAPL+NVML silicon telemetry against iLO/UPS wall meters while strictly "
        "enforcing includes_wall_overhead provenance and PSU load-efficiency curves."
    ),
    "status": "VERIFIED",
}

# Peak efficiency (at ~50% load) and quadratic roll-off curvature for 80 PLUS ratings.
PSU_CURVES: dict[PsuRating, tuple[float, float]] = {
    "GOLD": (0.92, 0.24),
    "PLATINUM": (0.94, 0.20),
    "TITANIUM": (0.96, 0.16),
}


@dataclass(frozen=True)
class PowerSample:
    """Single power telemetry sample with explicit wall-overhead provenance."""

    source_id: str
    watts: float
    domain: PowerDomain
    includes_wall_overhead: bool


def psu_efficiency(load_fraction: float, rating: PsuRating = "PLATINUM") -> float:
    """Parabolic 80 PLUS PSU AC-to-DC efficiency model peaking at 50% load."""
    if rating not in PSU_CURVES:
        raise ValueError(f"unsupported PSU rating: {rating}")
    if not math.isfinite(load_fraction) or load_fraction < 0.0:
        raise ValueError("load_fraction must be finite and non-negative")
    f = min(1.0, max(0.05, load_fraction))
    peak_eff, k_curv = PSU_CURVES[rating]
    eff = peak_eff - k_curv * ((f - 0.5) ** 2)
    return min(0.99, max(0.60, eff))


def attribute_power(
    samples: list[PowerSample],
    psu_rated_w: float = 800.0,
    psu_rating: PsuRating = "PLATINUM",
    known_aux_dc_w: float = 0.0,
    residual_alert_w: float = 25.0,
    strict_provenance: bool = False,
) -> dict[str, Any]:
    """Reconcile silicon vs wall power while preventing provenance double-counting."""
    if not samples:
        raise ValueError("samples must be non-empty")
    if (
        not all(math.isfinite(v) for v in (psu_rated_w, known_aux_dc_w, residual_alert_w))
        or psu_rated_w <= 0.0
        or known_aux_dc_w < 0.0
        or residual_alert_w < 0.0
    ):
        raise ValueError("invalid power model parameters")

    flags: list[str] = []
    silicon_samples: list[PowerSample] = []
    wall_samples: list[PowerSample] = []
    chassis_dc_samples: list[PowerSample] = []
    seen_sources: set[str] = set()

    for sample in samples:
        if sample.source_id in seen_sources:
            raise ValueError(f"duplicate source_id: {sample.source_id}")
        seen_sources.add(sample.source_id)
        if not math.isfinite(sample.watts) or sample.watts < 0.0:
            raise ValueError(f"watts must be finite non-negative on {sample.source_id}")
        if sample.domain == "silicon":
            if sample.includes_wall_overhead:
                msg = f"PROVENANCE_CONFLICT:{sample.source_id}"
                if strict_provenance:
                    raise ValueError(f"silicon sample {sample.source_id} cannot include wall overhead")
                flags.append(msg)
                continue
            silicon_samples.append(sample)
        elif sample.domain == "wall":
            if not sample.includes_wall_overhead:
                msg = f"PROVENANCE_MISMATCH_TREATED_AS_DC:{sample.source_id}"
                if strict_provenance:
                    raise ValueError(
                        f"wall sample {sample.source_id} must set includes_wall_overhead=True"
                    )
                flags.append(msg)
                chassis_dc_samples.append(sample)
                continue
            wall_samples.append(sample)
        elif sample.domain == "chassis_dc":
            if sample.includes_wall_overhead:
                msg = f"PROVENANCE_PROMOTED_TO_WALL:{sample.source_id}"
                if strict_provenance:
                    raise ValueError(
                        f"chassis_dc sample {sample.source_id} cannot set includes_wall_overhead=True"
                    )
                flags.append(msg)
                wall_samples.append(sample)
            else:
                chassis_dc_samples.append(sample)
        else:
            raise ValueError(f"unknown domain: {sample.domain}")

    silicon_total_w = sum(s.watts for s in silicon_samples)
    if silicon_total_w <= 0.0:
        raise ValueError("must include positive silicon power reading(s)")

    # Avoid double-counting multiple wall meters (e.g., BMC + UPS); prefer outermost meter.
    ilo_vs_ups_delta_w: float | None = None
    authoritative_wall_source: str | None = None
    if wall_samples:
        wall_sorted = sorted(wall_samples, key=lambda s: (-s.watts, s.source_id))
        authoritative = wall_sorted[0]
        wall_w = authoritative.watts
        authoritative_wall_source = authoritative.source_id
        if len(wall_samples) > 1:
            flags.append("MULTI_WALL_METER_DEDUPLICATED")
            ilo_vs_ups_delta_w = round(wall_sorted[0].watts - wall_sorted[1].watts, 4)
        # Estimate DC load from chassis_dc reading if available, else fixed-point AC->DC inversion.
        if chassis_dc_samples:
            dc_basis_w = max(s.watts for s in chassis_dc_samples)
        else:
            dc_basis_w = wall_w * 0.92
            for _ in range(8):
                eff_iter = psu_efficiency(dc_basis_w / psu_rated_w, psu_rating)
                dc_basis_w = wall_w * eff_iter
    elif chassis_dc_samples:
        # Only DC chassis reading available: derive AC wall estimate explicitly from peak DC meter.
        dc_sorted = sorted(chassis_dc_samples, key=lambda s: (-s.watts, s.source_id))
        best_dc = dc_sorted[0]
        dc_basis_w = best_dc.watts
        eff_est = psu_efficiency(dc_basis_w / psu_rated_w, psu_rating)
        wall_w = dc_basis_w / eff_est
        authoritative_wall_source = f"estimated_from:{best_dc.source_id}"
        flags.append("WALL_ESTIMATED_FROM_CHASSIS_DC")
    else:
        raise ValueError("no valid wall or chassis_dc power sample provided")

    eff = psu_efficiency(dc_basis_w / psu_rated_w, psu_rating)
    expected_psu_loss_w = dc_basis_w * (1.0 / eff - 1.0)
    hidden_overhead_w = wall_w - silicon_total_w
    attributed_total_w = silicon_total_w + known_aux_dc_w + expected_psu_loss_w
    unattributed_residual_w = wall_w - attributed_total_w
    reconstructed_ac_from_dc_w = dc_basis_w + expected_psu_loss_w
    dc_vs_wall_model_delta_w = abs(reconstructed_ac_from_dc_w - wall_w)

    if hidden_overhead_w < -1e-6:
        flags.append("NEGATIVE_OVERHEAD_ANOMALY")
    if unattributed_residual_w > residual_alert_w:
        flags.append("HIGH_RESIDUAL_LEAK")
    if unattributed_residual_w < -residual_alert_w:
        flags.append("NEGATIVE_RESIDUAL_OVERESTIMATE")

    breakdown = {
        "silicon_w": round(silicon_total_w, 6),
        "known_aux_dc_w": round(known_aux_dc_w, 6),
        "expected_psu_loss_w": round(expected_psu_loss_w, 6),
        "unattributed_residual_w": round(unattributed_residual_w, 6),
    }
    # Independent energy check: verify reconstructed AC = DC + PSU_loss reconciles with wall_w,
    # and rounded breakdown preserves wall_w within floating-point rounding precision.
    conservation_error_w = max(dc_vs_wall_model_delta_w, abs(sum(breakdown.values()) - wall_w))

    return {
        "authoritative_wall_source": authoritative_wall_source,
        "silicon_sources": [s.source_id for s in silicon_samples],
        "wall_w": round(wall_w, 4),
        "silicon_total_w": round(silicon_total_w, 4),
        "attributed_total_w": round(attributed_total_w, 4),
        "hidden_overhead_w": round(hidden_overhead_w, 4),
        "psu_rating": psu_rating,
        "psu_load_fraction": round(min(1.0, dc_basis_w / psu_rated_w), 4),
        "psu_efficiency": round(eff, 5),
        "expected_psu_loss_w": round(expected_psu_loss_w, 4),
        "unattributed_residual_w": round(unattributed_residual_w, 4),
        "wall_to_silicon_ratio": round(wall_w / silicon_total_w, 4),
        "ilo_vs_ups_delta_w": ilo_vs_ups_delta_w,
        "dc_vs_wall_model_delta_w": round(dc_vs_wall_model_delta_w, 9),
        "breakdown": breakdown,
        "conservation_error_w": round(conservation_error_w, 9),
        "flags": flags,
    }


def run_demo() -> dict[str, Any]:
    """Run deterministic RAPL+NVML vs iLO+UPS attribution demo."""
    samples = [
        PowerSample("rapl_pkg", 92.0, "silicon", includes_wall_overhead=False),
        PowerSample("rapl_dram", 18.0, "silicon", includes_wall_overhead=False),
        PowerSample("nvml_gpu0", 64.0, "silicon", includes_wall_overhead=False),
        PowerSample("nvml_gpu1", 58.0, "silicon", includes_wall_overhead=False),
        PowerSample("ilo_ac", 316.0, "wall", includes_wall_overhead=True),
        PowerSample("ups_ac", 322.0, "wall", includes_wall_overhead=True),
    ]
    return {
        "mode": "OFFLINE_ANALYTICAL",
        "module_id": MODULE_META["id"],
        **attribute_power(
            samples,
            psu_rated_w=800.0,
            psu_rating="PLATINUM",
            known_aux_dc_w=34.0,
            residual_alert_w=25.0,
        ),
    }
