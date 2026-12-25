"""Idea #38: Composable deterministic chaos fault-injection grammar & replay.

Provides a safe recursive-descent DSL parser (no eval), algebraic fault AST
combinators (timeout, partial_write, corrupt_json, clock_skew, lost_heartbeat,
seq, choice, repeat, prob), and an offline in-memory replay engine producing
bit-identical SHA-256 replay digests for a given seed.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import dataclass
from typing import Any

MODULE_META: dict[str, Any] = {
    "id": "f38_chaos_fault_grammar",
    "name": "Composable Chaos Fault-Injection Grammar & Replay",
    "category": "Distributed Agent Fleet & Governance",
    "summary": (
        "Parses and evaluates a composable fault DSL (timeouts, partial writes, "
        "corrupt JSON, clock skew, lost heartbeats) against an offline in-memory "
        "simulator with deterministic SHA-256 replay digests."
    ),
    "status": "VERIFIED",
}


class FaultExpr:
    """Base class for composable chaos fault AST nodes."""


@dataclass(frozen=True)
class NoOpFault(FaultExpr):
    pass


@dataclass(frozen=True)
class TimeoutFault(FaultExpr):
    delay_ms: int
    target: str = "rpc"


@dataclass(frozen=True)
class PartialWriteFault(FaultExpr):
    keep_ratio: float
    target: str = "wal"


@dataclass(frozen=True)
class CorruptJsonFault(FaultExpr):
    mode: str = "truncate"
    target: str = "payload"


@dataclass(frozen=True)
class ClockSkewFault(FaultExpr):
    offset_ms: int
    target: str = "clock"


@dataclass(frozen=True)
class LostHeartbeatFault(FaultExpr):
    drop_count: int
    target: str = "hb"


@dataclass(frozen=True)
class Seq(FaultExpr):
    steps: tuple[FaultExpr, ...]


@dataclass(frozen=True)
class Choice(FaultExpr):
    options: tuple[FaultExpr, ...]


@dataclass(frozen=True)
class Repeat(FaultExpr):
    count: int
    expr: FaultExpr


@dataclass(frozen=True)
class Prob(FaultExpr):
    probability: float
    expr: FaultExpr


@dataclass(frozen=True)
class FaultEvent:
    """Concrete emitted fault event from compiling a grammar with a seed."""

    step: int
    kind: str
    target: str
    params: dict[str, Any]


_TOKEN_RE = re.compile(
    r"\s*(>>|\||\(|\)|,|[-+]?\d+\.\d+|[-+]?\d+|[A-Za-z_][A-Za-z0-9_-]*)"
)


_MAX_PARSE_DEPTH = 32
_DEFAULT_MAX_EVENTS = 10_000


class _Parser:
    def __init__(self, source: str, *, max_depth: int = _MAX_PARSE_DEPTH) -> None:
        self.tokens: list[str] = []
        self.max_depth = max_depth
        self.depth = 0
        pos = 0
        while pos < len(source):
            m = _TOKEN_RE.match(source, pos)
            if not m:
                if source[pos:].strip() == "":
                    break
                raise ValueError(f"Unexpected character in fault DSL at pos {pos}: {source[pos:]!r}")
            self.tokens.append(m.group(1))
            pos = m.end()
        self.idx = 0

    def peek(self) -> str | None:
        return self.tokens[self.idx] if self.idx < len(self.tokens) else None

    def eat(self, expected: str | None = None) -> str:
        tok = self.peek()
        if tok is None:
            raise ValueError(f"Unexpected end of fault DSL (expected {expected})")
        if expected is not None and tok != expected:
            raise ValueError(f"Expected {expected!r}, got {tok!r}")
        self.idx += 1
        return tok

    def parse(self) -> FaultExpr:
        if not self.tokens:
            return NoOpFault()
        expr = self.parse_choice()
        if self.peek() is not None:
            raise ValueError(f"Trailing token in fault DSL: {self.peek()!r}")
        return expr

    def parse_choice(self) -> FaultExpr:
        items = [self.parse_seq()]
        while self.peek() == "|":
            self.eat("|")
            items.append(self.parse_seq())
        return items[0] if len(items) == 1 else Choice(tuple(items))

    def parse_seq(self) -> FaultExpr:
        items = [self.parse_atom()]
        while self.peek() == ">>":
            self.eat(">>")
            items.append(self.parse_atom())
        return items[0] if len(items) == 1 else Seq(tuple(items))

    def parse_atom(self) -> FaultExpr:
        self.depth += 1
        if self.depth > self.max_depth:
            raise ValueError(f"Fault DSL nesting depth exceeds limit ({self.max_depth})")
        try:
            return self._parse_atom_inner()
        finally:
            self.depth -= 1

    def _parse_atom_inner(self) -> FaultExpr:
        if self.peek() == "(":
            self.eat("(")
            inner = self.parse_choice()
            self.eat(")")
            return inner
        name = self.eat()
        self.eat("(")
        if name == "noop":
            self.eat(")")
            return NoOpFault()
        if name == "timeout":
            delay = int(self.eat())
            if delay < 0:
                raise ValueError("timeout delay_ms must be >= 0")
            target = "rpc"
            if self.peek() == ",":
                self.eat(",")
                target = self.eat()
            self.eat(")")
            return TimeoutFault(delay_ms=delay, target=target)
        if name == "partial_write":
            ratio = float(self.eat())
            if not (0.0 <= ratio <= 1.0):
                raise ValueError("partial_write keep_ratio must be in [0, 1]")
            target = "wal"
            if self.peek() == ",":
                self.eat(",")
                target = self.eat()
            self.eat(")")
            return PartialWriteFault(keep_ratio=ratio, target=target)
        if name == "corrupt_json":
            mode = self.eat()
            if mode not in {"truncate", "flip_char", "trailing_garbage"}:
                raise ValueError(f"Unsupported corrupt_json mode: {mode}")
            target = "payload"
            if self.peek() == ",":
                self.eat(",")
                target = self.eat()
            self.eat(")")
            return CorruptJsonFault(mode=mode, target=target)
        if name == "clock_skew":
            offset = int(self.eat())
            target = "clock"
            if self.peek() == ",":
                self.eat(",")
                target = self.eat()
            self.eat(")")
            return ClockSkewFault(offset_ms=offset, target=target)
        if name == "lost_heartbeat":
            drops = int(self.eat())
            if drops < 0:
                raise ValueError("lost_heartbeat drop_count must be >= 0")
            target = "hb"
            if self.peek() == ",":
                self.eat(",")
                target = self.eat()
            self.eat(")")
            return LostHeartbeatFault(drop_count=drops, target=target)
        if name == "repeat":
            count = int(self.eat())
            if count < 0 or count > 100:
                raise ValueError("repeat count must be in [0, 100]")
            self.eat(",")
            sub = self.parse_choice()
            self.eat(")")
            return Repeat(count=count, expr=sub)
        if name == "prob":
            p = float(self.eat())
            if not (0.0 <= p <= 1.0):
                raise ValueError("prob probability must be in [0, 1]")
            self.eat(",")
            sub = self.parse_choice()
            self.eat(")")
            return Prob(probability=p, expr=sub)
        raise ValueError(f"Unknown fault primitive/combinator: {name!r}")


def parse_fault_expr(source: str) -> FaultExpr:
    """Safely parse a chaos fault DSL expression into a FaultExpr AST."""
    return _Parser(source).parse()


def compile_schedule(
    expr: FaultExpr,
    *,
    seed: int = 1337,
    max_events: int = _DEFAULT_MAX_EVENTS,
) -> list[FaultEvent]:
    """Deterministically compile a FaultExpr into a concrete bounded list of FaultEvents."""
    if max_events <= 0:
        raise ValueError("max_events must be positive")
    rng = random.Random(seed)
    events: list[FaultEvent] = []
    steps_taken = 0
    step_budget = max_events * 8

    def _append_event(kind: str, target: str, params: dict[str, Any]) -> None:
        if len(events) >= max_events:
            raise ValueError(f"Compiled fault schedule exceeds max_events={max_events}")
        events.append(FaultEvent(len(events), kind, target, params))

    def _emit(node: FaultExpr) -> None:
        nonlocal steps_taken
        steps_taken += 1
        if steps_taken > step_budget:
            raise ValueError(f"Fault schedule expansion exceeds safety budget (max_events={max_events})")
        if isinstance(node, NoOpFault):
            return
        if isinstance(node, TimeoutFault):
            _append_event("timeout", node.target, {"delay_ms": node.delay_ms})
        elif isinstance(node, PartialWriteFault):
            _append_event("partial_write", node.target, {"keep_ratio": node.keep_ratio})
        elif isinstance(node, CorruptJsonFault):
            _append_event("corrupt_json", node.target, {"mode": node.mode})
        elif isinstance(node, ClockSkewFault):
            _append_event("clock_skew", node.target, {"offset_ms": node.offset_ms})
        elif isinstance(node, LostHeartbeatFault):
            _append_event("lost_heartbeat", node.target, {"drop_count": node.drop_count})
        elif isinstance(node, Seq):
            for step in node.steps:
                _emit(step)
        elif isinstance(node, Choice):
            if node.options:
                _emit(rng.choice(node.options))
        elif isinstance(node, Repeat):
            if node.count < 0:
                raise ValueError("Repeat.count must be >= 0")
            for _ in range(node.count):
                _emit(node.expr)
        elif isinstance(node, Prob):
            if rng.random() < node.probability:
                _emit(node.expr)
        else:
            raise TypeError(f"Unsupported FaultExpr node: {type(node).__name__}")

    _emit(expr)
    return events


def _apply_corrupt_json(raw: str, mode: str) -> str:
    if not raw:
        return "{"
    if mode == "truncate":
        return raw[: max(1, len(raw) // 2)]
    if mode == "flip_char":
        # Corrupt a structural JSON delimiter nearest midpoint so valid-JSON string flips cannot escape.
        mid = len(raw) // 2
        structural = [i for i, ch in enumerate(raw) if ch in '{}[]:,"']
        pos = min(structural, key=lambda i: abs(i - mid)) if structural else mid
        return raw[:pos] + "!" + raw[pos + 1 :]
    if mode == "trailing_garbage":
        return raw + "<<<CORRUPT"
    raise ValueError(f"Unknown corruption mode: {mode}")


def replay_offline(
    expr: FaultExpr,
    *,
    seed: int = 1337,
    initial_state: dict[str, Any] | None = None,
    rpc_timeout_ms: int = 250,
    max_clock_skew_ms: int = 5_000,
    hb_miss_threshold: int = 2,
) -> dict[str, Any]:
    """Replay compiled faults against a pure in-memory resilient service model."""
    schedule = compile_schedule(expr, seed=seed)
    committed = dict(initial_state or {"version": 1, "status": "HEALTHY", "owner": "node-a"})
    clock_offset_ms = 0
    missed_hb = 0
    log: list[dict[str, Any]] = []
    invariant_ok = True

    for ev in schedule:
        if ev.kind == "timeout":
            delay = int(ev.params["delay_ms"])
            timed_out = delay > rpc_timeout_ms
            log.append(
                {
                    "step": ev.step,
                    "kind": ev.kind,
                    "outcome": "RETRY_AFTER_TIMEOUT" if timed_out else "COMPLETED_WITHIN_BUDGET",
                }
            )
        elif ev.kind == "partial_write":
            next_state = {
                **committed,
                "version": int(committed.get("version", 0)) + 1,
                "status": "UPDATED",
            }
            raw = json.dumps(next_state, sort_keys=True)
            keep = max(1, int(len(raw) * float(ev.params["keep_ratio"])))
            staged = raw[:keep]
            try:
                parsed = json.loads(staged)
                committed = parsed
                outcome = "COMMITTED"
            except json.JSONDecodeError:
                # Atomic staging protects committed state from partial writes.
                outcome = "ATOMIC_ROLLBACK_PRESERVED_STATE"
            log.append({"step": ev.step, "kind": ev.kind, "bytes_kept": keep, "outcome": outcome})
        elif ev.kind == "corrupt_json":
            raw = json.dumps(committed, sort_keys=True)
            corrupted = _apply_corrupt_json(raw, str(ev.params["mode"]))
            try:
                json.loads(corrupted)
                invariant_ok = False
                outcome = "CORRUPTION_ESCAPED"
            except json.JSONDecodeError:
                outcome = "REJECTED_CORRUPT_PAYLOAD"
            log.append({"step": ev.step, "kind": ev.kind, "outcome": outcome})
        elif ev.kind == "clock_skew":
            clock_offset_ms += int(ev.params["offset_ms"])
            rejected = abs(clock_offset_ms) > max_clock_skew_ms
            log.append(
                {
                    "step": ev.step,
                    "kind": ev.kind,
                    "clock_offset_ms": clock_offset_ms,
                    "outcome": "LEASE_REJECTED_SKEW" if rejected else "ACCEPTED_WITHIN_SKEW_WINDOW",
                }
            )
        elif ev.kind == "lost_heartbeat":
            missed_hb += int(ev.params["drop_count"])
            outcome = "FAILOVER_TRIGGERED" if missed_hb >= hb_miss_threshold else "DEGRADED_WARN"
            log.append(
                {
                    "step": ev.step,
                    "kind": ev.kind,
                    "missed_heartbeats": missed_hb,
                    "outcome": outcome,
                }
            )

    canonical_payload = json.dumps(
        {
            "seed": seed,
            "events": [
                {"step": e.step, "kind": e.kind, "target": e.target, "params": e.params}
                for e in schedule
            ],
            "log": log,
            "committed": committed,
        },
        sort_keys=True,
    )
    digest = hashlib.sha256(canonical_payload.encode("utf-8")).hexdigest()

    return {
        "seed": seed,
        "event_count": len(schedule),
        "replay_digest_sha256": digest,
        "invariant_preserved": invariant_ok,
        "final_committed_state": committed,
        "final_clock_offset_ms": clock_offset_ms,
        "total_missed_heartbeats": missed_hb,
        "events_log": log,
    }


def run_demo() -> dict[str, Any]:
    """Run deterministic offline chaos grammar parse and replay demo."""
    dsl = (
        "timeout(400) >> partial_write(0.45) >> corrupt_json(truncate) >> "
        "clock_skew(-12000) >> repeat(2, lost_heartbeat(1)) >> "
        "prob(0.75, corrupt_json(trailing_garbage))"
    )
    expr = parse_fault_expr(dsl)
    replay = replay_offline(expr, seed=20261225)
    return {
        "module": MODULE_META["id"],
        "offline": True,
        "mode": "OFFLINE_SYNTHETIC",
        "dsl": dsl,
        **replay,
    }
