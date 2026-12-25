"""F12: UPS battery Peukert nonlinear runtime, voltage sag, SoH & recharge estimator.

Pure Python stdlib, offline calculation only. Implements Peukert's law
t = H * (C_eff / (I * H))^k coupled with internal-resistance quadratic sag
solving, SoH inversion from a measured discharge test, and CC-CV recharge
duration estimation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

MODULE_META: dict[str, Any] = {
    "id": "f12_peukert_ups_soh",
    "idea_number": 12,
    "name": "UPS Peukert Nonlinear Runtime, Sag & SoH Estimator",
    "category": "ups_battery",
    "summary": (
        "Computes nonlinear Peukert runtime, internal-resistance voltage sag "
        "and collapse thresholds, SoH inversion from discharge data, and "
        "CC-CV recharge time estimates."
    ),
    "status": "VERIFIED",
    "offline": True,
}


@dataclass(frozen=True)
class BatteryBankSpec:
    """Parameters for an AGM/VRLA or LiFePO4 UPS battery string."""

    label: str
    nominal_voltage_v: float
    rated_capacity_ah: float
    peukert_exponent: float = 1.22
    reference_hours: float = 20.0
    base_internal_resistance_ohm: float = 0.045
    resistance_aging_alpha: float = 1.8
    inverter_efficiency: float = 0.90
    cutoff_voltage_v: float = 21.0
    v_oc_full_v: float | None = None
    v_oc_empty_v: float | None = None

    def open_circuit_voltage_v(self, soc: float) -> float:
        if not math.isfinite(soc) or not (0.0 <= soc <= 1.0):
            raise ValueError("soc must be finite and in [0, 1]")
        v_full = (
            self.v_oc_full_v
            if self.v_oc_full_v is not None
            else self.nominal_voltage_v * (12.8 / 12.0)
        )
        v_empty = (
            self.v_oc_empty_v
            if self.v_oc_empty_v is not None
            else self.nominal_voltage_v * (11.8 / 12.0)
        )
        if not math.isfinite(v_full) or v_full <= 0 or not math.isfinite(v_empty) or v_empty <= 0:
            raise ValueError("open-circuit voltages must be finite and > 0")
        return v_empty + (v_full - v_empty) * soc

    def effective_resistance_ohm(
        self, soh: float, measured_resistance_ohm: float | None = None
    ) -> float:
        if not math.isfinite(soh) or soh < 0.0:
            raise ValueError("soh must be finite and >= 0")
        if measured_resistance_ohm is not None:
            if measured_resistance_ohm < 0 or not math.isfinite(measured_resistance_ohm):
                raise ValueError("measured_resistance_ohm must be finite and >= 0")
            return measured_resistance_ohm
        aged_factor = 1.0 + self.resistance_aging_alpha * max(0.0, 1.0 - soh)
        return self.base_internal_resistance_ohm * aged_factor

    def validate(self) -> None:
        if self.nominal_voltage_v <= 0 or not math.isfinite(self.nominal_voltage_v):
            raise ValueError("nominal_voltage_v must be finite and > 0")
        if self.rated_capacity_ah <= 0 or not math.isfinite(self.rated_capacity_ah):
            raise ValueError("rated_capacity_ah must be finite and > 0")
        if self.peukert_exponent < 1.0 or not math.isfinite(self.peukert_exponent):
            raise ValueError("peukert_exponent must be finite and >= 1.0")
        if self.reference_hours <= 0 or not math.isfinite(self.reference_hours):
            raise ValueError("reference_hours must be finite and > 0")
        if self.base_internal_resistance_ohm < 0 or not math.isfinite(
            self.base_internal_resistance_ohm
        ):
            raise ValueError("base_internal_resistance_ohm must be finite and >= 0")
        if self.resistance_aging_alpha < 0 or not math.isfinite(self.resistance_aging_alpha):
            raise ValueError("resistance_aging_alpha must be finite and >= 0")
        if not math.isfinite(self.inverter_efficiency) or not (0.0 < self.inverter_efficiency <= 1.0):
            raise ValueError("inverter_efficiency must be finite and in (0, 1]")
        if self.cutoff_voltage_v <= 0 or not math.isfinite(self.cutoff_voltage_v):
            raise ValueError("cutoff_voltage_v must be finite and > 0")
        if self.v_oc_full_v is not None and (
            not math.isfinite(self.v_oc_full_v) or self.v_oc_full_v <= 0
        ):
            raise ValueError("v_oc_full_v must be finite and > 0")
        if self.v_oc_empty_v is not None and (
            not math.isfinite(self.v_oc_empty_v) or self.v_oc_empty_v <= 0
        ):
            raise ValueError("v_oc_empty_v must be finite and > 0")


def peukert_runtime_hours(
    capacity_ah: float,
    discharge_current_a: float,
    peukert_exponent: float,
    reference_hours: float = 20.0,
) -> float:
    """Exact Peukert discharge runtime: t = H * (C / (I * H))^k."""
    if capacity_ah < 0 or not math.isfinite(capacity_ah):
        raise ValueError("capacity_ah must be finite and >= 0")
    if discharge_current_a <= 0 or not math.isfinite(discharge_current_a):
        raise ValueError("discharge_current_a must be finite and > 0")
    if peukert_exponent < 1.0 or not math.isfinite(peukert_exponent):
        raise ValueError("peukert_exponent must be finite and >= 1.0")
    if reference_hours <= 0 or not math.isfinite(reference_hours):
        raise ValueError("reference_hours must be finite and > 0")
    if capacity_ah == 0.0:
        return 0.0
    return reference_hours * (
        (capacity_ah / (discharge_current_a * reference_hours)) ** peukert_exponent
    )


def estimate_internal_resistance_ohm(
    v_open_circuit_v: float, v_loaded_v: float, load_current_a: float
) -> float:
    """Estimate DC internal resistance R_int = (V_oc - V_loaded) / I."""
    if not math.isfinite(v_open_circuit_v) or not math.isfinite(v_loaded_v):
        raise ValueError("v_open_circuit_v and v_loaded_v must be finite")
    if load_current_a <= 0 or not math.isfinite(load_current_a):
        raise ValueError("load_current_a must be finite and > 0")
    if v_loaded_v > v_open_circuit_v:
        raise ValueError("v_loaded_v cannot exceed v_open_circuit_v during discharge")
    return (v_open_circuit_v - v_loaded_v) / load_current_a


def estimate_soh_from_discharge(
    spec: BatteryBankSpec,
    measured_runtime_hours: float,
    discharge_current_a: float,
    start_soc: float = 1.0,
) -> float:
    """Invert Peukert's law to estimate State-of-Health from a discharge test."""
    spec.validate()
    if measured_runtime_hours < 0 or not math.isfinite(measured_runtime_hours):
        raise ValueError("measured_runtime_hours must be finite and >= 0")
    if discharge_current_a <= 0 or not math.isfinite(discharge_current_a):
        raise ValueError("discharge_current_a must be finite and > 0")
    if not math.isfinite(start_soc) or not (0.0 < start_soc <= 1.0):
        raise ValueError("start_soc must be finite and in (0, 1]")
    if measured_runtime_hours == 0.0:
        return 0.0
    c_eff = (
        discharge_current_a
        * spec.reference_hours
        * ((measured_runtime_hours / spec.reference_hours) ** (1.0 / spec.peukert_exponent))
    )
    return c_eff / (spec.rated_capacity_ah * start_soc)


def estimate_recharge_hours(
    spec: BatteryBankSpec,
    *,
    start_soc: float,
    target_soc: float = 1.0,
    soh: float = 1.0,
    max_charge_current_a: float = 3.0,
    charge_efficiency: float = 0.85,
    bulk_threshold_soc: float = 0.80,
    absorption_tail_factor: float = 1.35,
) -> dict[str, float]:
    """Estimate CC-CV recharge duration (bulk + absorption taper)."""
    spec.validate()
    if (
        not math.isfinite(start_soc)
        or not math.isfinite(target_soc)
        or not (0.0 <= start_soc <= 1.0)
        or not (0.0 <= target_soc <= 1.0)
    ):
        raise ValueError("start_soc and target_soc must be finite and in [0, 1]")
    if target_soc < start_soc:
        raise ValueError("target_soc must be >= start_soc")
    if not math.isfinite(soh) or not (0.0 < soh <= 1.2):
        raise ValueError("soh must be finite and in (0, 1.2]")
    if max_charge_current_a <= 0 or not math.isfinite(max_charge_current_a):
        raise ValueError("max_charge_current_a must be finite and > 0")
    if not math.isfinite(charge_efficiency) or not (0.0 < charge_efficiency <= 1.0):
        raise ValueError("charge_efficiency must be finite and in (0, 1]")
    if not math.isfinite(bulk_threshold_soc) or not (0.0 < bulk_threshold_soc < 1.0):
        raise ValueError("bulk_threshold_soc must be finite and in (0, 1)")
    if not math.isfinite(absorption_tail_factor) or absorption_tail_factor < 1.0:
        raise ValueError("absorption_tail_factor must be finite and >= 1.0")

    usable_ah = spec.rated_capacity_ah * soh
    bulk_end = min(target_soc, max(start_soc, bulk_threshold_soc))
    bulk_ah = usable_ah * max(0.0, bulk_end - start_soc)
    abs_start = max(start_soc, bulk_threshold_soc)
    abs_ah = usable_ah * max(0.0, target_soc - abs_start)

    bulk_h = bulk_ah / (max_charge_current_a * charge_efficiency)
    # Taper stage draws lower average current than bulk CC limit.
    abs_h = (abs_ah * absorption_tail_factor) / (max_charge_current_a * charge_efficiency)
    return {
        "ah_to_restore": round(bulk_ah + abs_ah, 3),
        "bulk_hours": round(bulk_h, 3),
        "absorption_hours": round(abs_h, 3),
        "total_recharge_hours": round(bulk_h + abs_h, 3),
    }


def evaluate_ups_runtime(
    spec: BatteryBankSpec,
    load_ac_watts: float,
    *,
    soh: float = 1.0,
    soc: float = 1.0,
    measured_resistance_ohm: float | None = None,
    max_charge_current_a: float = 3.0,
) -> dict[str, Any]:
    """Evaluate Peukert runtime, DC sag, collapse/cutoff status, and recharge."""
    spec.validate()
    if load_ac_watts <= 0 or not math.isfinite(load_ac_watts):
        raise ValueError("load_ac_watts must be finite and > 0")
    if not math.isfinite(soh) or not (0.0 < soh <= 1.2):
        raise ValueError("soh must be finite and in (0, 1.2]")
    if not math.isfinite(soc) or not (0.0 <= soc <= 1.0):
        raise ValueError("soc must be finite and in [0, 1]")
    if max_charge_current_a <= 0 or not math.isfinite(max_charge_current_a):
        raise ValueError("max_charge_current_a must be finite and > 0")

    p_dc = load_ac_watts / spec.inverter_efficiency
    v_oc = spec.open_circuit_voltage_v(soc)
    r_int = spec.effective_resistance_ohm(soh, measured_resistance_ohm)
    c_eff = spec.rated_capacity_ah * soh * soc

    if soc == 0.0:
        return {
            "bank": spec.label,
            "load_ac_watts": round(load_ac_watts, 2),
            "load_dc_watts": round(p_dc, 2),
            "soh": round(soh, 4),
            "soc": round(soc, 4),
            "effective_capacity_ah": 0.0,
            "internal_resistance_ohm": round(r_int, 5),
            "v_oc_v": round(v_oc, 3),
            "v_terminal_v": round(v_oc, 3),
            "voltage_sag_v": 0.0,
            "dc_current_a": None,
            "voltage_collapse": False,
            "sag_cutoff": True,
            "linear_runtime_min": 0.0,
            "peukert_runtime_min": 0.0,
            "peukert_derating_ratio": 0.0,
            "status": "DEPLETED",
            "recharge_to_full": estimate_recharge_hours(
                spec,
                start_soc=0.0,
                target_soc=1.0,
                soh=soh,
                max_charge_current_a=max_charge_current_a,
            ),
        }

    if r_int > 0.0:
        disc = v_oc * v_oc - 4.0 * r_int * p_dc
        if disc < 0.0:
            max_dc_w = (v_oc * v_oc) / (4.0 * r_int)
            return {
                "bank": spec.label,
                "load_ac_watts": round(load_ac_watts, 2),
                "load_dc_watts": round(p_dc, 2),
                "soh": round(soh, 4),
                "soc": round(soc, 4),
                "effective_capacity_ah": round(c_eff, 3),
                "internal_resistance_ohm": round(r_int, 5),
                "v_oc_v": round(v_oc, 3),
                "v_terminal_v": 0.0,
                "voltage_sag_v": round(v_oc, 3),
                "dc_current_a": None,
                "max_deliverable_dc_watts": round(max_dc_w, 2),
                "voltage_collapse": True,
                "sag_cutoff": True,
                "linear_runtime_min": 0.0,
                "peukert_runtime_min": 0.0,
                "peukert_derating_ratio": 0.0,
                "status": "VOLTAGE_COLLAPSE",
                "recharge_to_full": estimate_recharge_hours(
                    spec,
                    start_soc=soc,
                    target_soc=1.0,
                    soh=soh,
                    max_charge_current_a=max_charge_current_a,
                ),
            }
        dc_current_a = (v_oc - math.sqrt(disc)) / (2.0 * r_int)
    else:
        dc_current_a = p_dc / v_oc

    v_sag = dc_current_a * r_int
    v_term = v_oc - v_sag
    sag_cutoff = v_term <= spec.cutoff_voltage_v

    linear_h = c_eff / dc_current_a
    peukert_h = peukert_runtime_hours(
        c_eff, dc_current_a, spec.peukert_exponent, spec.reference_hours
    )
    if sag_cutoff:
        effective_peukert_h = 0.0
        status = "SAG_CUTOFF"
    else:
        effective_peukert_h = peukert_h
        status = "OK" if soh >= 0.80 else "DEGRADED_SOH"

    return {
        "bank": spec.label,
        "load_ac_watts": round(load_ac_watts, 2),
        "load_dc_watts": round(p_dc, 2),
        "soh": round(soh, 4),
        "soc": round(soc, 4),
        "effective_capacity_ah": round(c_eff, 3),
        "internal_resistance_ohm": round(r_int, 5),
        "v_oc_v": round(v_oc, 3),
        "v_terminal_v": round(v_term, 3),
        "voltage_sag_v": round(v_sag, 3),
        "dc_current_a": round(dc_current_a, 3),
        "voltage_collapse": False,
        "sag_cutoff": sag_cutoff,
        "linear_runtime_min": round(linear_h * 60.0, 2),
        "peukert_runtime_min": round(effective_peukert_h * 60.0, 2),
        "peukert_derating_ratio": round(peukert_h / linear_h, 4) if linear_h > 0 else 0.0,
        "status": status,
        "recharge_to_full": estimate_recharge_hours(
            spec,
            start_soc=0.0 if not sag_cutoff else soc,
            target_soc=1.0,
            soh=soh,
            max_charge_current_a=max_charge_current_a,
        ),
    }


def run_demo() -> dict[str, Any]:
    """Deterministic offline demo comparing healthy vs aged 24V UPS banks."""
    bank = BatteryBankSpec(
        label="ups_bank_24v_9ah",
        nominal_voltage_v=24.0,
        rated_capacity_ah=9.0,
        peukert_exponent=1.25,
        reference_hours=20.0,
        base_internal_resistance_ohm=0.045,
        resistance_aging_alpha=2.2,
        inverter_efficiency=0.90,
        cutoff_voltage_v=21.0,
    )
    healthy = evaluate_ups_runtime(bank, load_ac_watts=450.0, soh=0.98, soc=1.0)
    aged = evaluate_ups_runtime(bank, load_ac_watts=450.0, soh=0.68, soc=1.0)
    inferred_soh = estimate_soh_from_discharge(
        bank, measured_runtime_hours=0.12, discharge_current_a=20.0, start_soc=1.0
    )
    return {
        "module": MODULE_META["id"],
        "mode": "OFFLINE_ANALYSIS",
        "offline": True,
        "healthy_bank": healthy,
        "aged_bank": aged,
        "inferred_soh_from_20a_test": round(inferred_soh, 4),
    }
