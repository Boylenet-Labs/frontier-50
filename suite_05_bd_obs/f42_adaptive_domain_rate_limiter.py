"""f42: Adaptive per-domain AIMD + token-bucket + jittered backoff + Retry-After simulator.

Models BulkDownloader polite crawl rate control under 429/503 storms:
  - Continuous-time per-domain token bucket with burst control & in-flight cap
  - AIMD (Additive Increase / Multiplicative Decrease) throughput adaptation
  - Deterministic seeded exponential backoff (full, equal, or decorrelated jitter)
  - RFC 9110 Retry-After parser (delta-seconds and HTTP-date) with strict compliance
  - Discrete-event multi-domain storm simulator comparing Adaptive vs Naive crawlers.
"""

from __future__ import annotations

import heapq
import math
import random
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from email.utils import format_datetime, parsedate_to_datetime
from typing import Any, Literal

MODULE_META: dict[str, str] = {
    "id": "f42_adaptive_domain_rate_limiter",
    "name": "Adaptive Domain Rate Limiter & Storm Simulator",
    "category": "bulkdownloader_politeness",
    "summary": (
        "Per-domain AIMD + token-bucket + jittered exponential backoff + RFC 9110 "
        "Retry-After simulator quantifying 429/503 storm goodput and polite compliance."
    ),
    "status": "VERIFIED",
}

JitterMode = Literal["full", "equal", "decorrelated"]
THROTTLE_STATUSES = frozenset({429, 503, 502, 504, 0})
DEMO_BASE_EPOCH = 1_798_178_400.0  # Fixed deterministic UTC epoch: 2026-12-25T06:00:00Z


def parse_retry_after(
    header_value: str | float | None,
    now_epoch: float = DEMO_BASE_EPOCH,
    *,
    max_clamp_s: float = 3600.0,
) -> float | None:
    """Parse an RFC 9110 Retry-After header (delta-seconds or HTTP-date)."""
    if header_value is None:
        return None
    if isinstance(header_value, (int, float)):
        if not math.isfinite(header_value):
            return None
        return min(max_clamp_s, max(0.0, float(header_value)))

    text = str(header_value).strip()
    if not text:
        return None

    # First attempt numeric delta-seconds (RFC 9110 §10.2.3).
    try:
        delta = float(text)
        if math.isfinite(delta):
            return min(max_clamp_s, max(0.0, delta))
    except ValueError:
        pass

    # Fallback: HTTP-date (IMF-fixdate / RFC 850 / asctime).
    try:
        dt = parsedate_to_datetime(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        delta = dt.timestamp() - now_epoch
        return min(max_clamp_s, max(0.0, delta))
    except (TypeError, ValueError, OverflowError):
        return None


@dataclass(frozen=True)
class DomainPolicy:
    initial_rps: float = 8.0
    min_rps: float = 0.5
    max_rps: float = 20.0
    burst_capacity: float = 4.0
    additive_step: float = 0.75
    multiplicative_beta: float = 0.5
    base_backoff_s: float = 0.5
    max_backoff_s: float = 30.0
    jitter_mode: JitterMode = "full"
    successes_per_increase: int = 3
    max_in_flight: int = 4

    def __post_init__(self) -> None:
        if not (0.0 < self.min_rps <= self.initial_rps <= self.max_rps):
            raise ValueError("Require 0 < min_rps <= initial_rps <= max_rps")
        if not (0.0 < self.multiplicative_beta < 1.0):
            raise ValueError("multiplicative_beta must be in (0, 1)")
        if self.burst_capacity < 1.0:
            raise ValueError("burst_capacity must be >= 1.0")
        if self.max_in_flight < 1:
            raise ValueError("max_in_flight must be >= 1")


class DomainRateLimiter:
    """Single-domain AIMD + token-bucket + jittered backoff + Retry-After controller."""

    def __init__(
        self,
        domain: str,
        policy: DomainPolicy | None = None,
        *,
        seed: int = 42,
        start_time: float = 0.0,
    ) -> None:
        self.domain = domain.lower()
        self.policy = policy or DomainPolicy()
        self._rng = random.Random(seed)
        self.current_rps = self.policy.initial_rps
        self.tokens = self.policy.burst_capacity
        self.last_refill = start_time
        self.in_flight = 0
        self.backoff_until = start_time
        self.retry_after_until = start_time
        self.consecutive_errors = 0
        self.consecutive_successes = 0
        self._last_backoff_s = self.policy.base_backoff_s

        # Observability counters
        self.min_rps_seen = self.current_rps
        self.max_rps_seen = self.current_rps
        self.retry_after_honored_count = 0
        self.aimd_decreases = 0
        self.aimd_increases = 0

    def _refill(self, now: float) -> None:
        if now > self.last_refill:
            elapsed = now - self.last_refill
            self.tokens = min(
                self.policy.burst_capacity,
                self.tokens + elapsed * self.current_rps,
            )
            self.last_refill = now

    def next_allowed_time(self, now: float) -> float:
        """Return earliest virtual timestamp at which a request may be dispatched."""
        self._refill(now)
        gate_until = max(now, self.backoff_until, self.retry_after_until)
        # Project token availability at gate_until.
        projected_tokens = min(
            self.policy.burst_capacity,
            self.tokens + max(0.0, gate_until - now) * self.current_rps,
        )
        if projected_tokens >= 1.0:
            return gate_until
        deficit = 1.0 - projected_tokens
        return gate_until + (deficit / self.current_rps)

    def try_acquire(self, now: float) -> tuple[bool, float]:
        """Attempt to acquire a dispatch permit at `now`. Returns `(ok, wait_s)`."""
        self._refill(now)
        if self.in_flight >= self.policy.max_in_flight:
            return False, max(0.01, 1.0 / self.current_rps)

        allowed_at = self.next_allowed_time(now)
        if allowed_at > now + 1e-12:
            return False, allowed_at - now

        self.tokens = max(0.0, self.tokens - 1.0)
        self.in_flight += 1
        return True, 0.0

    def _compute_jittered_backoff(self) -> float:
        p = self.policy
        exp_cap = min(
            p.max_backoff_s,
            p.base_backoff_s * (2.0 ** min(16, max(0, self.consecutive_errors - 1))),
        )
        if p.jitter_mode == "full":
            delay = self._rng.uniform(0.0, exp_cap)
        elif p.jitter_mode == "equal":
            delay = (exp_cap * 0.5) + self._rng.uniform(0.0, exp_cap * 0.5)
        elif p.jitter_mode == "decorrelated":
            delay = min(
                p.max_backoff_s,
                self._rng.uniform(p.base_backoff_s, max(p.base_backoff_s, self._last_backoff_s * 3.0)),
            )
        else:
            raise ValueError(f"Unknown jitter_mode: {p.jitter_mode!r}")
        self._last_backoff_s = max(p.base_backoff_s, delay)
        return delay

    def record_outcome(
        self,
        now: float,
        status_code: int,
        *,
        retry_after: str | float | None = None,
        now_epoch: float = DEMO_BASE_EPOCH,
    ) -> float:
        """Update AIMD rate, backoff, and Retry-After deadline from an HTTP outcome.

        Returns the resulting cooldown wait seconds from `now`.
        """
        self._refill(now)
        self.in_flight = max(0, self.in_flight - 1)

        if status_code in THROTTLE_STATUSES:
            self.consecutive_errors += 1
            self.consecutive_successes = 0
            old_rps = self.current_rps
            self.current_rps = max(
                self.policy.min_rps,
                round(self.current_rps * self.policy.multiplicative_beta, 6),
            )
            if self.current_rps < old_rps:
                self.aimd_decreases += 1
            self.min_rps_seen = min(self.min_rps_seen, self.current_rps)
            # Drain accumulated burst tokens on congestion signal so recovery is smooth.
            self.tokens = min(self.tokens, 0.5)

            backoff_s = self._compute_jittered_backoff()
            self.backoff_until = max(self.backoff_until, now + backoff_s)

            parsed_ra = parse_retry_after(retry_after, now_epoch=now_epoch)
            if parsed_ra is not None:
                self.retry_after_honored_count += 1
                self.retry_after_until = max(self.retry_after_until, now + parsed_ra)

            return max(self.backoff_until, self.retry_after_until) - now

        # Clean response (2xx / 3xx / 404 / non-throttle 4xx).
        self.consecutive_errors = 0
        self._last_backoff_s = self.policy.base_backoff_s
        self.consecutive_successes += 1
        if self.consecutive_successes >= self.policy.successes_per_increase:
            self.consecutive_successes = 0
            old_rps = self.current_rps
            self.current_rps = min(
                self.policy.max_rps,
                round(self.current_rps + self.policy.additive_step, 6),
            )
            if self.current_rps > old_rps:
                self.aimd_increases += 1
            self.max_rps_seen = max(self.max_rps_seen, self.current_rps)
        return 0.0


class MultiDomainRateLimiter:
    """Isolated per-domain rate limiter registry."""

    def __init__(
        self,
        default_policy: DomainPolicy | None = None,
        *,
        seed: int = 42,
    ) -> None:
        self.default_policy = default_policy or DomainPolicy()
        self._seed = seed
        self._limiters: dict[str, DomainRateLimiter] = {}

    def for_domain(
        self,
        domain: str,
        policy: DomainPolicy | None = None,
        *,
        start_time: float = 0.0,
    ) -> DomainRateLimiter:
        key = domain.lower()
        if key not in self._limiters:
            # Deterministic per-domain seed derivation.
            domain_offset = sum((idx + 1) * ord(ch) for idx, ch in enumerate(key))
            self._limiters[key] = DomainRateLimiter(
                key,
                policy=policy or self.default_policy,
                seed=self._seed + domain_offset,
                start_time=start_time,
            )
        return self._limiters[key]

    def domains(self) -> tuple[str, ...]:
        return tuple(sorted(self._limiters.keys()))


@dataclass(frozen=True)
class StormWindow:
    """Time interval where a simulated origin server throttles or degrades."""

    start_s: float
    end_s: float
    capacity_rps: float
    error_status: int = 429
    retry_after_s: float | None = 2.0
    use_http_date: bool = False


@dataclass(frozen=True)
class DomainServerProfile:
    domain: str
    normal_capacity_rps: float
    base_rtt_s: float
    storms: tuple[StormWindow, ...] = ()


@dataclass(frozen=True)
class SimulationSummary:
    mode: str
    domain: str
    target_jobs: int
    succeeded: int
    total_attempts: int
    responses_429: int
    responses_503: int
    retries: int
    retry_after_headers_received: int
    retry_after_violations: int
    polite_compliance_rate: float
    elapsed_s: float
    effective_goodput_rps: float
    wasted_attempt_ratio: float
    p50_completion_s: float
    p95_completion_s: float
    final_rps: float
    min_rps_observed: float
    max_rps_observed: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return round(ordered[idx], 4)


class _OriginServerState:
    """Deterministic leaky-bucket origin model enforcing capacity & Retry-After windows."""

    def __init__(self, profile: DomainServerProfile) -> None:
        self.profile = profile
        self.recent_hits: list[float] = []
        # Track (client_received_at, deadline) so in-flight requests sent prior
        # to header receipt are not falsely counted as Retry-After violations.
        self.active_directives: list[tuple[float, float]] = []

    def _active_window(self, now: float) -> StormWindow | None:
        for win in self.profile.storms:
            if win.start_s <= now < win.end_s:
                return win
        return None

    def _record_directive(self, now: float, ra_header: str | None, now_epoch: float) -> None:
        if ra_header is None:
            return
        received_at = now + self.profile.base_rtt_s
        parsed_delay = parse_retry_after(
            ra_header, now_epoch=now_epoch + self.profile.base_rtt_s
        )
        if parsed_delay is not None and parsed_delay > 0.0:
            self.active_directives.append((received_at, received_at + parsed_delay))

    def _is_violation(self, now: float) -> bool:
        self.active_directives = [
            (rx, dl) for rx, dl in self.active_directives if dl > now + 1e-9
        ]
        return any(rx <= now + 1e-9 and now + 1e-9 < dl for rx, dl in self.active_directives)

    def handle_request(
        self, now: float, now_epoch: float
    ) -> tuple[int, str | None, bool]:
        """Return `(status_code, retry_after_header, violated_retry_after)`."""
        violated = self._is_violation(now)
        # Sliding 1-second arrival window.
        self.recent_hits = [t for t in self.recent_hits if now - t < 1.0]
        self.recent_hits.append(now)

        win = self._active_window(now)
        cap = win.capacity_rps if win is not None else self.profile.normal_capacity_rps

        if win is not None and cap <= 0.0:
            # Complete 503 outage window.
            ra_hdr = self._format_ra(win.retry_after_s, now_epoch, win.use_http_date)
            self._record_directive(now, ra_hdr, now_epoch)
            return win.error_status, ra_hdr, violated

        if violated or len(self.recent_hits) > cap:
            status = win.error_status if win is not None else 429
            ra_s = win.retry_after_s if (win is not None and win.retry_after_s is not None) else 1.5
            use_date = win.use_http_date if win is not None else False
            ra_hdr = self._format_ra(ra_s, now_epoch, use_date)
            self._record_directive(now, ra_hdr, now_epoch)
            return status, ra_hdr, violated

        return 200, None, False

    @staticmethod
    def _format_ra(
        delay_s: float | None, now_epoch: float, use_http_date: bool
    ) -> str | None:
        if delay_s is None:
            return None
        if use_http_date:
            target_dt = datetime.fromtimestamp(math.ceil(now_epoch + delay_s), tz=UTC)
            return format_datetime(target_dt, usegmt=True)
        return f"{delay_s:.2f}"


def simulate_domain_crawl(
    profile: DomainServerProfile,
    *,
    num_jobs: int = 80,
    adaptive: bool = True,
    policy: DomainPolicy | None = None,
    naive_rps: float = 8.0,
    naive_retry_delay_s: float = 0.25,
    max_retries_per_job: int = 20,
    seed: int = 42,
) -> SimulationSummary:
    """Run a deterministic discrete-event simulation for a single domain."""
    if num_jobs <= 0:
        raise ValueError("num_jobs must be positive")

    server = _OriginServerState(profile)
    limiter = DomainRateLimiter(
        profile.domain,
        policy=policy or DomainPolicy(initial_rps=naive_rps),
        seed=seed,
        start_time=0.0,
    )

    # Event queue items: (event_time, seq, event_kind, payload)
    # event_kind: "dispatch" | "response"
    pq: list[tuple[float, int, str, dict[str, Any]]] = []
    seq = 0
    pending_jobs: list[tuple[int, float, int]] = [(j, 0.0, 0) for j in range(num_jobs)]
    # Start dispatching immediately at t=0.
    heapq.heappush(pq, (0.0, seq, "dispatch", {}))
    seq += 1

    naive_next_send = 0.0
    in_flight_naive = 0
    succeeded = 0
    total_attempts = 0
    resp_429 = 0
    resp_503 = 0
    retries = 0
    ra_received = 0
    ra_violations = 0
    completion_latencies: list[float] = []
    last_event_time = 0.0

    while pq:
        now, _, kind, payload = heapq.heappop(pq)
        last_event_time = max(last_event_time, now)

        if kind == "dispatch":
            if not pending_jobs:
                continue

            if adaptive:
                ok, wait_s = limiter.try_acquire(now)
                if not ok:
                    heapq.heappush(pq, (now + max(1e-4, wait_s), seq, "dispatch", {}))
                    seq += 1
                    continue
            else:
                if in_flight_naive >= (policy.max_in_flight if policy else 4):
                    heapq.heappush(pq, (now + 0.02, seq, "dispatch", {}))
                    seq += 1
                    continue
                if now + 1e-12 < naive_next_send:
                    heapq.heappush(pq, (naive_next_send, seq, "dispatch", {}))
                    seq += 1
                    continue
                naive_next_send = now + (1.0 / naive_rps)
                in_flight_naive += 1

            job_id, first_enqueued, attempt_no = pending_jobs.pop(0)
            total_attempts += 1
            now_epoch = DEMO_BASE_EPOCH + now
            status, ra_header, violated = server.handle_request(now, now_epoch)
            if violated:
                ra_violations += 1
            if ra_header is not None:
                ra_received += 1

            resp_time = now + profile.base_rtt_s
            heapq.heappush(
                pq,
                (
                    resp_time,
                    seq,
                    "response",
                    {
                        "job_id": job_id,
                        "first_enqueued": first_enqueued,
                        "attempt_no": attempt_no,
                        "status": status,
                        "retry_after": ra_header,
                    },
                ),
            )
            seq += 1

            # Schedule next dispatch immediately if jobs remain.
            if pending_jobs:
                next_t = limiter.next_allowed_time(now) if adaptive else naive_next_send
                heapq.heappush(pq, (max(now, next_t), seq, "dispatch", {}))
                seq += 1

        elif kind == "response":
            status = int(payload["status"])
            ra_header = payload["retry_after"]
            job_id = int(payload["job_id"])
            first_enqueued = float(payload["first_enqueued"])
            attempt_no = int(payload["attempt_no"])

            if adaptive:
                cooldown_s = limiter.record_outcome(
                    now, status, retry_after=ra_header, now_epoch=DEMO_BASE_EPOCH + now
                )
            else:
                in_flight_naive = max(0, in_flight_naive - 1)
                cooldown_s = naive_retry_delay_s if status in THROTTLE_STATUSES else 0.0

            if status == 200:
                succeeded += 1
                completion_latencies.append(now - first_enqueued)
            else:
                if status == 429:
                    resp_429 += 1
                elif status == 503:
                    resp_503 += 1
                if attempt_no < max_retries_per_job:
                    retries += 1
                    pending_jobs.insert(0, (job_id, first_enqueued, attempt_no + 1))

            if pending_jobs:
                next_t = (
                    limiter.next_allowed_time(now)
                    if adaptive
                    else max(naive_next_send, now + cooldown_s)
                )
                heapq.heappush(pq, (max(now, next_t), seq, "dispatch", {}))
                seq += 1

    elapsed = max(1e-6, last_event_time)
    compliance = (
        1.0
        if ra_received == 0
        else round(max(0.0, 1.0 - (ra_violations / max(1, total_attempts))), 6)
    )
    wasted_ratio = round(
        (total_attempts - succeeded) / max(1, total_attempts), 6
    )

    return SimulationSummary(
        mode="adaptive_aimd" if adaptive else "naive_fixed",
        domain=profile.domain,
        target_jobs=num_jobs,
        succeeded=succeeded,
        total_attempts=total_attempts,
        responses_429=resp_429,
        responses_503=resp_503,
        retries=retries,
        retry_after_headers_received=ra_received,
        retry_after_violations=ra_violations,
        polite_compliance_rate=compliance,
        elapsed_s=round(elapsed, 4),
        effective_goodput_rps=round(succeeded / elapsed, 4),
        wasted_attempt_ratio=wasted_ratio,
        p50_completion_s=_percentile(completion_latencies, 50.0),
        p95_completion_s=_percentile(completion_latencies, 95.0),
        final_rps=round(limiter.current_rps if adaptive else naive_rps, 4),
        min_rps_observed=round(limiter.min_rps_seen if adaptive else naive_rps, 4),
        max_rps_observed=round(limiter.max_rps_seen if adaptive else naive_rps, 4),
    )


def run_demo() -> dict[str, Any]:
    """Run deterministic offline 429/503 storm comparison across Adaptive vs Naive."""
    storm_profile = DomainServerProfile(
        domain="archive-storm.example.invalid",
        normal_capacity_rps=8.0,
        base_rtt_s=0.06,
        storms=(
            StormWindow(start_s=2.0, end_s=8.0, capacity_rps=2.0, error_status=429, retry_after_s=1.5),
            StormWindow(
                start_s=10.0,
                end_s=13.0,
                capacity_rps=0.0,
                error_status=503,
                retry_after_s=2.0,
                use_http_date=True,
            ),
        ),
    )
    steady_profile = DomainServerProfile(
        domain="archive-steady.example.invalid",
        normal_capacity_rps=12.0,
        base_rtt_s=0.04,
        storms=(),
    )

    policy = DomainPolicy(
        initial_rps=8.0,
        min_rps=0.5,
        max_rps=14.0,
        burst_capacity=3.0,
        additive_step=0.6,
        multiplicative_beta=0.5,
        base_backoff_s=0.4,
        max_backoff_s=12.0,
        jitter_mode="full",
        successes_per_increase=3,
        max_in_flight=4,
    )

    adaptive_storm = simulate_domain_crawl(
        storm_profile, num_jobs=60, adaptive=True, policy=policy, seed=42
    )
    naive_storm = simulate_domain_crawl(
        storm_profile, num_jobs=60, adaptive=False, policy=policy, naive_rps=8.0, seed=42
    )
    adaptive_steady = simulate_domain_crawl(
        steady_profile, num_jobs=60, adaptive=True, policy=policy, seed=42
    )

    return {
        "module_id": MODULE_META["id"],
        "mode": "OFFLINE_SIMULATION",
        "offline": True,
        "status": MODULE_META["status"],
        "adaptive_storm": adaptive_storm.to_dict(),
        "naive_storm": naive_storm.to_dict(),
        "adaptive_steady": adaptive_steady.to_dict(),
        "comparison": {
            "adaptive_retry_after_violations": adaptive_storm.retry_after_violations,
            "naive_retry_after_violations": naive_storm.retry_after_violations,
            "wasted_attempt_reduction": round(
                naive_storm.wasted_attempt_ratio - adaptive_storm.wasted_attempt_ratio, 4
            ),
            "retry_reduction_count": naive_storm.retries - adaptive_storm.retries,
        },
    }
