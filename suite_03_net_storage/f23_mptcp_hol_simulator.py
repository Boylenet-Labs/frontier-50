"""Idea #23: Asymmetric multi-path (1G/2.5G/10G) MPTCP subflow scheduler simulator.

Discrete-event packet-level simulator comparing four MPTCP schedulers:
- `default` (minRTT)
- `BLEST` (Blocking Estimation-based scheduler)
- `ECF` (Earliest Completion First)
- `BLEST-v2` (BLEST + queuing delay + RTT variance margin + OFO-budget guard)

Tracks Head-of-Line (HoL) blocking time, receiver out-of-order (OFO) buffer peak,
goodput (Mbps), p95 delivery delay, and per-subflow segment share.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

MODULE_META: dict[str, Any] = {
    "id": "f23_mptcp_hol_simulator",
    "name": "MPTCP Asymmetric HoL Simulator",
    "category": "transport_scheduling",
    "summary": (
        "Discrete-event simulator for asymmetric 1G/2.5G/10G MPTCP subflows comparing "
        "default (minRTT), BLEST, ECF, and BLEST-v2 on HoL blocking and goodput."
    ),
    "status": "VERIFIED",
}

SchedulerName = Literal["default", "BLEST", "ECF", "BLEST-v2"]


@dataclass(frozen=True)
class SubflowSpec:
    """Link characteristics of a single MPTCP subflow."""

    name: str
    bandwidth_mbps: float
    base_rtt_ms: float
    cwnd_segments: int
    jitter_ms: float = 0.0
    loss_every_n: int = 0  # deterministic periodic drop (0 = lossless)

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("SubflowSpec.name must be non-empty.")
        if not math.isfinite(self.bandwidth_mbps) or self.bandwidth_mbps <= 0.0:
            raise ValueError("SubflowSpec.bandwidth_mbps must be finite and > 0.")
        if not math.isfinite(self.base_rtt_ms) or self.base_rtt_ms <= 0.0:
            raise ValueError("SubflowSpec.base_rtt_ms must be finite and > 0.")
        if self.cwnd_segments < 1:
            raise ValueError("SubflowSpec.cwnd_segments must be >= 1.")
        if not math.isfinite(self.jitter_ms) or self.jitter_ms < 0.0:
            raise ValueError("SubflowSpec.jitter_ms must be finite and >= 0.")
        if self.loss_every_n < 0:
            raise ValueError("SubflowSpec.loss_every_n must be >= 0.")


@dataclass
class _SubflowState:
    spec: SubflowSpec
    next_tx_free_ms: float = 0.0
    inflight_acks_ms: list[float] | None = None
    sent_count: int = 0
    loss_count: int = 0
    srtt_ms: float = 0.0
    rttvar_ms: float = 0.0

    def __post_init__(self) -> None:
        if self.inflight_acks_ms is None:
            self.inflight_acks_ms = []
        self.srtt_ms = self.spec.base_rtt_ms
        self.rttvar_ms = max(0.05, self.spec.jitter_ms * 0.5)

    def prune_acks(self, now_ms: float) -> None:
        assert self.inflight_acks_ms is not None
        self.inflight_acks_ms = [t for t in self.inflight_acks_ms if t > now_ms]

    @property
    def inflight(self) -> int:
        assert self.inflight_acks_ms is not None
        return len(self.inflight_acks_ms)

    @property
    def available(self) -> bool:
        return self.inflight < self.spec.cwnd_segments

    def next_cwnd_slot_ms(self, now_ms: float) -> float:
        assert self.inflight_acks_ms is not None
        if self.available:
            return now_ms
        return min(self.inflight_acks_ms)

    def serialization_ms(self, seg_bytes: int) -> float:
        return (seg_bytes * 8.0) / (self.spec.bandwidth_mbps * 1000.0)


def _deterministic_jitter(seq: int, sf_idx: int, amp_ms: float) -> float:
    if amp_ms <= 0.0:
        return 0.0
    # Smooth deterministic wave in [0, amp_ms]
    phase = ((seq * 17 + sf_idx * 31) % 23) / 22.0
    return amp_ms * phase


def _choose_subflow(
    scheduler: SchedulerName,
    states: list[_SubflowState],
    now_ms: float,
    seg_bytes: int,
    ofo_used_bytes: int,
    ofo_budget_bytes: int,
    blest_lambda: float,
    pending_segments: int,
) -> tuple[int | None, float]:
    """Select subflow index or return (None, next_wake_ms) to wait for faster path."""
    available_idxs = [i for i, s in enumerate(states) if s.available]
    if not available_idxs:
        wake = min(s.next_cwnd_slot_ms(now_ms) for s in states)
        return None, wake

    best_avail = min(available_idxs, key=lambda i: (states[i].srtt_ms, -states[i].spec.bandwidth_mbps))
    fastest_any = min(range(len(states)), key=lambda i: (states[i].srtt_ms, -states[i].spec.bandwidth_mbps))

    if scheduler == "default" or best_avail == fastest_any:
        return best_avail, now_ms

    sf_s = states[best_avail]
    sf_f = states[fastest_any]
    rtt_s = sf_s.srtt_ms
    rtt_f = max(0.05, sf_f.srtt_ms)
    wait_f_ms = max(0.0, sf_f.next_cwnd_slot_ms(now_ms) - now_ms)
    ser_s = sf_s.serialization_ms(seg_bytes)
    ser_f = sf_f.serialization_ms(seg_bytes)

    if scheduler == "BLEST":
        # Estimate bytes fastest subflow could send during slow subflow's RTT
        cwnd_f = max(1, sf_f.spec.cwnd_segments)
        send_rate_f = cwnd_f * seg_bytes / rtt_f
        x_bytes = send_rate_f * rtt_s
        if x_bytes * blest_lambda > ofo_budget_bytes - ofo_used_bytes:
            return None, max(now_ms + 0.01, now_ms + wait_f_ms)
        # Also wait when fast path frees quickly and finishes much sooner
        if wait_f_ms + rtt_f * 0.5 < rtt_s * 0.5 * blest_lambda:
            return None, max(now_ms + 0.01, now_ms + wait_f_ms)
        return best_avail, now_ms

    if scheduler == "ECF":
        cwnd_f = max(1, sf_f.spec.cwnd_segments)
        n_rem = max(1, pending_segments)
        # Earliest completion estimate for remaining burst
        t_wait_f = wait_f_ms + (1.0 + max(0, n_rem - cwnd_f) / cwnd_f) * rtt_f
        t_send_s = rtt_s + ser_s
        beta = 0.25
        if (1.0 + beta) * (wait_f_ms + rtt_f * 0.5 + ser_f) < t_send_s and t_wait_f <= rtt_s * 1.5:
            return None, max(now_ms + 0.01, now_ms + wait_f_ms)
        return best_avail, now_ms

    if scheduler == "BLEST-v2":
        # Queue-aware, variance-aware, OFO-guarded BLEST
        queue_s = max(0.0, sf_s.next_tx_free_ms - now_ms)
        queue_f = max(0.0, sf_f.next_tx_free_ms - now_ms)
        eff_rtt_s = sf_s.srtt_ms + 2.0 * sf_s.rttvar_ms + queue_s + ser_s
        eff_rtt_f = sf_f.srtt_ms + 1.0 * sf_f.rttvar_ms + queue_f + ser_f
        x_bytes = (max(1, sf_f.spec.cwnd_segments) * seg_bytes / max(0.05, eff_rtt_f)) * eff_rtt_s
        projected_ofo = ofo_used_bytes + int(x_bytes)
        if projected_ofo > int(0.85 * ofo_budget_bytes):
            return None, max(now_ms + 0.01, now_ms + wait_f_ms)
        if wait_f_ms + eff_rtt_f * 0.55 < eff_rtt_s * 0.55:
            return None, max(now_ms + 0.01, now_ms + wait_f_ms)
        return best_avail, now_ms

    raise ValueError(f"Unknown scheduler: {scheduler}")


def default_asymmetric_subflows() -> tuple[SubflowSpec, ...]:
    """Boylenet-style asymmetric 10G / 2.5G / 1G path tuple."""
    return (
        SubflowSpec(name="10g_usbc", bandwidth_mbps=10000.0, base_rtt_ms=0.3, cwnd_segments=32, jitter_ms=0.05),
        SubflowSpec(name="2p5g_lan", bandwidth_mbps=2500.0, base_rtt_ms=1.4, cwnd_segments=16, jitter_ms=0.4),
        SubflowSpec(name="1g_backup", bandwidth_mbps=1000.0, base_rtt_ms=6.5, cwnd_segments=12, jitter_ms=1.8, loss_every_n=40),
    )


def simulate_mptcp(
    scheduler: SchedulerName,
    subflows: tuple[SubflowSpec, ...] | None = None,
    *,
    num_segments: int = 800,
    segment_bytes: int = 1460,
    ofo_budget_segments: int = 48,
) -> dict[str, Any]:
    """Simulate transferring `num_segments` in-order over asymmetric MPTCP subflows."""
    if num_segments <= 0:
        raise ValueError("num_segments must be positive.")
    if segment_bytes <= 0 or ofo_budget_segments <= 0:
        raise ValueError("segment_bytes and ofo_budget_segments must be positive.")
    specs = subflows if subflows is not None else default_asymmetric_subflows()
    if not specs:
        raise ValueError("At least one subflow is required.")
    if len({s.name for s in specs}) != len(specs):
        raise ValueError("Duplicate subflow names are not allowed.")

    states = [_SubflowState(spec=s) for s in specs]
    ofo_budget_bytes = ofo_budget_segments * segment_bytes
    arrivals: dict[int, float] = {}
    sent_time: dict[int, float] = {}
    delivered_time: dict[int, float] = {}
    next_send_seq = 0
    next_deliver_seq = 0
    now_ms = 0.0
    blest_lambda = 1.0
    peak_ofo_bytes = 0
    hol_stall_ms_total = 0.0
    hol_delays_ms: list[float] = []
    scheduler_waits = 0
    guard = 0
    max_iters = num_segments * 50

    while next_deliver_seq < num_segments and guard < max_iters:
        guard += 1
        for st in states:
            st.prune_acks(now_ms)

        # Deliver contiguous arrived segments
        while next_deliver_seq in arrivals and arrivals[next_deliver_seq] <= now_ms:
            arr_t = arrivals.pop(next_deliver_seq)
            delivered_time[next_deliver_seq] = now_ms
            stall = max(0.0, now_ms - arr_t)
            if stall > 0.0:
                hol_stall_ms_total += stall
            hol_delays_ms.append(stall)
            next_deliver_seq += 1

        # Count only segments that have actually arrived out-of-order at the receiver.
        ofo_used_bytes = (
            sum(1 for seq, t_arr in arrivals.items() if seq > next_deliver_seq and t_arr <= now_ms)
            * segment_bytes
        )
        peak_ofo_bytes = max(peak_ofo_bytes, ofo_used_bytes)

        if next_deliver_seq >= num_segments:
            break

        # Dispatch segment if available and receiver window (rwnd = ofo_budget) permits.
        sent_any = False
        outstanding_bytes = (next_send_seq - next_deliver_seq) * segment_bytes
        if (
            next_send_seq < num_segments
            and ofo_used_bytes < ofo_budget_bytes
            and outstanding_bytes < ofo_budget_bytes
        ):
            chosen, wake_ms = _choose_subflow(
                scheduler,
                states,
                now_ms,
                segment_bytes,
                ofo_used_bytes,
                ofo_budget_bytes,
                blest_lambda,
                num_segments - next_send_seq,
            )
            if chosen is not None:
                st = states[chosen]
                ser_ms = st.serialization_ms(segment_bytes)
                tx_start = max(now_ms, st.next_tx_free_ms)
                tx_end = tx_start + ser_ms
                st.next_tx_free_ms = tx_end
                st.sent_count += 1
                jitter = _deterministic_jitter(next_send_seq, chosen, st.spec.jitter_ms)
                sample_rtt = st.spec.base_rtt_ms + jitter
                is_lost = st.spec.loss_every_n > 0 and (st.sent_count % st.spec.loss_every_n == 0)
                if is_lost:
                    st.loss_count += 1
                    # RTO recovery modeled as 2.5 * SRTT
                    arr_t = tx_end + 0.5 * sample_rtt + 2.5 * st.srtt_ms
                    ack_t = max(tx_end + 3.0 * st.srtt_ms, arr_t + 0.5 * sample_rtt)
                    blest_lambda = min(2.0, blest_lambda + 0.15)
                else:
                    arr_t = tx_end + 0.5 * sample_rtt
                    ack_t = tx_end + sample_rtt
                    # EWMA SRTT / RTTVAR update
                    err = sample_rtt - st.srtt_ms
                    st.srtt_ms = max(0.05, st.srtt_ms + 0.125 * err)
                    st.rttvar_ms = max(0.02, 0.75 * st.rttvar_ms + 0.25 * abs(err))
                    blest_lambda = max(0.8, blest_lambda - 0.01)
                assert st.inflight_acks_ms is not None
                st.inflight_acks_ms.append(ack_t)
                sent_time[next_send_seq] = tx_start
                arrivals[next_send_seq] = arr_t
                next_send_seq += 1
                sent_any = True
            else:
                scheduler_waits += 1
                # Advance to wake time or next arrival, whichever is sooner
                next_arr = min(arrivals.values()) if arrivals else math.inf
                nxt = min(wake_ms, next_arr)
                if nxt > now_ms and not math.isinf(nxt):
                    now_ms = nxt
                    continue

        if not sent_any:
            events: list[float] = []
            if arrivals:
                events.extend(t for t in arrivals.values() if t > now_ms)
            for st in states:
                assert st.inflight_acks_ms is not None
                events.extend(t for t in st.inflight_acks_ms if t > now_ms)
            if not events:
                break
            now_ms = min(events)

    completed = next_deliver_seq == num_segments
    total_time_ms = max(0.001, max(delivered_time.values()) if delivered_time else now_ms)
    delivered_bits = next_deliver_seq * segment_bytes * 8.0
    goodput_mbps = (delivered_bits / (total_time_ms / 1000.0)) / 1_000_000.0
    sorted_hol = sorted(hol_delays_ms) if hol_delays_ms else [0.0]
    p95_idx = min(len(sorted_hol) - 1, int(0.95 * len(sorted_hol)))
    blocked_segs = sum(1 for h in hol_delays_ms if h > 0.01)

    return {
        "scheduler": scheduler,
        "completed": completed,
        "segments_delivered": next_deliver_seq,
        "total_time_ms": round(total_time_ms, 3),
        "goodput_mbps": round(goodput_mbps, 2),
        "hol_stall_total_ms": round(hol_stall_ms_total, 3),
        "hol_blocked_segments": blocked_segs,
        "hol_blocked_ratio": round(blocked_segs / next_deliver_seq, 4) if next_deliver_seq else 0.0,
        "hol_p95_ms": round(sorted_hol[p95_idx], 3),
        "peak_ofo_bytes": peak_ofo_bytes,
        "peak_ofo_utilization": round(peak_ofo_bytes / ofo_budget_bytes, 4),
        "scheduler_waits": scheduler_waits,
        "subflow_segments": {st.spec.name: st.sent_count for st in states},
        "subflow_losses": {st.spec.name: st.loss_count for st in states},
    }


def compare_schedulers(
    subflows: tuple[SubflowSpec, ...] | None = None,
    *,
    num_segments: int = 800,
    ofo_budget_segments: int = 48,
) -> dict[str, Any]:
    """Run all four MPTCP schedulers on identical topology and traffic."""
    schedulers: tuple[SchedulerName, ...] = ("default", "BLEST", "ECF", "BLEST-v2")
    results = {
        sched: simulate_mptcp(
            sched,
            subflows,
            num_segments=num_segments,
            ofo_budget_segments=ofo_budget_segments,
        )
        for sched in schedulers
    }
    best_goodput = max(schedulers, key=lambda s: results[s]["goodput_mbps"])
    lowest_hol = min(schedulers, key=lambda s: results[s]["hol_stall_total_ms"])
    return {
        "results": results,
        "best_goodput_scheduler": best_goodput,
        "lowest_hol_scheduler": lowest_hol,
    }


def run_demo() -> dict[str, Any]:
    """Deterministic offline benchmark across default, BLEST, ECF, and BLEST-v2."""
    comp = compare_schedulers(num_segments=800, ofo_budget_segments=48)
    return {
        "module_id": MODULE_META["id"],
        "mode": "offline_simulation",
        "offline": True,
        **comp,
    }
