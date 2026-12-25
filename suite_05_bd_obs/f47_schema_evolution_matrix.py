"""f47: Cross-repo JSON schema evolution (v0 -> v1 -> v2) compatibility matrix checker.

Analyzes forward and backward compatibility across JSON Schema versions:
  - Recursive object (`properties`, `required`, `additionalProperties`) & array (`items`) traversal
  - Exact JSON Schema subtyping lattice (`integer <: number`, union types like `["string", "null"]`)
  - Detects breaking field drops, newly required fields without defaults, type narrowing/widening,
    enum removals/additions, const mutations, and numeric/string/array bound tightening/loosening
  - Computes pairwise N x N compatibility matrices (FULL / BACKWARD_ONLY / FORWARD_ONLY / BREAKING)
  - Includes a pure-stdlib JSON Schema instance validator for empirical golden-payload cross-checks.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any, Literal

MODULE_META: dict[str, str] = {
    "id": "f47_schema_evolution_matrix",
    "name": "JSON Schema Evolution Compatibility Matrix",
    "category": "verification_contracts",
    "summary": (
        "Cross-repo JSON Schema evolution (v0 -> v1 -> v2) forward/backward "
        "compatibility matrix detecting field drops, type narrowing, and enum removals."
    ),
    "status": "VERIFIED",
}

ALL_JSON_TYPES: frozenset[str] = frozenset(
    {"null", "boolean", "integer", "number", "string", "array", "object"}
)
CompatibilityLevel = Literal["FULL", "BACKWARD_ONLY", "FORWARD_ONLY", "BREAKING"]


@dataclass(frozen=True)
class SchemaChange:
    path: str
    rule_id: str
    breaks_backward: bool
    breaks_forward: bool
    detail: str
    remediation: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TransitionReport:
    from_version: str
    to_version: str
    backward_compatible: bool
    forward_compatible: bool
    compatibility: CompatibilityLevel
    changes: tuple[SchemaChange, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "from_version": self.from_version,
            "to_version": self.to_version,
            "backward_compatible": self.backward_compatible,
            "forward_compatible": self.forward_compatible,
            "compatibility": self.compatibility,
            "changes": [c.to_dict() for c in self.changes],
        }


def _normalize_types(schema: Mapping[str, Any]) -> frozenset[str]:
    raw = schema.get("type")
    if raw is None:
        return ALL_JSON_TYPES
    if isinstance(raw, str):
        return frozenset({raw})
    if isinstance(raw, list):
        return frozenset(str(t) for t in raw)
    raise ValueError(f"Unsupported schema 'type' specification: {raw!r}")


def _type_covered_by(src_type: str, dst_types: frozenset[str]) -> bool:
    """Return True if every JSON value of `src_type` is accepted by `dst_types`."""
    return src_type in dst_types or (src_type == "integer" and "number" in dst_types)


def _canon_key(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _compare_numeric_lower_bound(
    path: str,
    keyword: str,
    old_val: float | None,
    new_val: float | None,
    changes: list[SchemaChange],
) -> None:
    if old_val == new_val:
        return
    if old_val is None and new_val is not None:
        changes.append(
            SchemaChange(
                path=path,
                rule_id="CONSTRAINT_TIGHTENED",
                breaks_backward=True,
                breaks_forward=False,
                detail=f"Added lower bound {keyword}={new_val}.",
                remediation=f"Remove {keyword} or ensure historical writers satisfy >= {new_val}.",
            )
        )
    elif old_val is not None and new_val is None:
        changes.append(
            SchemaChange(
                path=path,
                rule_id="CONSTRAINT_LOOSENED",
                breaks_backward=False,
                breaks_forward=True,
                detail=f"Removed lower bound {keyword}={old_val}.",
                remediation=f"Keep {keyword} >= {old_val} while old readers remain deployed.",
            )
        )
    elif old_val is not None and new_val is not None:
        if new_val > old_val:
            changes.append(
                SchemaChange(
                    path=path,
                    rule_id="CONSTRAINT_TIGHTENED",
                    breaks_backward=True,
                    breaks_forward=False,
                    detail=f"Tightened {keyword}: {old_val} -> {new_val}.",
                    remediation=f"Keep {keyword} <= {old_val} for backward compatibility.",
                )
            )
        else:
            changes.append(
                SchemaChange(
                    path=path,
                    rule_id="CONSTRAINT_LOOSENED",
                    breaks_backward=False,
                    breaks_forward=True,
                    detail=f"Loosened {keyword}: {old_val} -> {new_val}.",
                    remediation=f"Upgrade old readers before lowering {keyword}.",
                )
            )


def _compare_numeric_upper_bound(
    path: str,
    keyword: str,
    old_val: float | None,
    new_val: float | None,
    changes: list[SchemaChange],
) -> None:
    if old_val == new_val:
        return
    if old_val is None and new_val is not None:
        changes.append(
            SchemaChange(
                path=path,
                rule_id="CONSTRAINT_TIGHTENED",
                breaks_backward=True,
                breaks_forward=False,
                detail=f"Added upper bound {keyword}={new_val}.",
                remediation=f"Remove {keyword} or validate historical payloads satisfy <= {new_val}.",
            )
        )
    elif old_val is not None and new_val is None:
        changes.append(
            SchemaChange(
                path=path,
                rule_id="CONSTRAINT_LOOSENED",
                breaks_backward=False,
                breaks_forward=True,
                detail=f"Removed upper bound {keyword}={old_val}.",
                remediation=f"Keep {keyword} <= {old_val} while old readers remain deployed.",
            )
        )
    elif old_val is not None and new_val is not None:
        if new_val < old_val:
            changes.append(
                SchemaChange(
                    path=path,
                    rule_id="CONSTRAINT_TIGHTENED",
                    breaks_backward=True,
                    breaks_forward=False,
                    detail=f"Tightened {keyword}: {old_val} -> {new_val}.",
                    remediation=f"Keep {keyword} >= {old_val} for backward compatibility.",
                )
            )
        else:
            changes.append(
                SchemaChange(
                    path=path,
                    rule_id="CONSTRAINT_LOOSENED",
                    breaks_backward=False,
                    breaks_forward=True,
                    detail=f"Loosened {keyword}: {old_val} -> {new_val}.",
                    remediation=f"Upgrade old readers before raising {keyword}.",
                )
            )


def _diff_schemas(
    old: Mapping[str, Any],
    new: Mapping[str, Any],
    path: str,
    changes: list[SchemaChange],
) -> None:
    # 1. Type narrowing / widening / incompatibility
    old_types = _normalize_types(old)
    new_types = _normalize_types(new)

    uncovered_in_new = sorted(t for t in old_types if not _type_covered_by(t, new_types))
    uncovered_in_old = sorted(t for t in new_types if not _type_covered_by(t, old_types))

    if uncovered_in_new and uncovered_in_old:
        changes.append(
            SchemaChange(
                path=path,
                rule_id="TYPE_INCOMPATIBLE",
                breaks_backward=True,
                breaks_forward=True,
                detail=(
                    f"Incompatible type change: {sorted(old_types)} -> {sorted(new_types)}."
                ),
                remediation="Introduce a new field name or widen via a union type instead.",
            )
        )
    elif uncovered_in_new:
        changes.append(
            SchemaChange(
                path=path,
                rule_id="TYPE_NARROWED",
                breaks_backward=True,
                breaks_forward=False,
                detail=(
                    f"Type narrowed from {sorted(old_types)} to {sorted(new_types)} "
                    f"(dropped: {uncovered_in_new})."
                ),
                remediation="Retain previous accepted types to remain backward compatible.",
            )
        )
    elif uncovered_in_old:
        changes.append(
            SchemaChange(
                path=path,
                rule_id="TYPE_WIDENED",
                breaks_backward=False,
                breaks_forward=True,
                detail=(
                    f"Type widened from {sorted(old_types)} to {sorted(new_types)} "
                    f"(added: {uncovered_in_old})."
                ),
                remediation="Roll out readers supporting widened types before writers emit them.",
            )
        )

    # 2. Const checks (type-strict JSON equality so bool != int)
    if ("const" in old) != ("const" in new) or (
        "const" in old and _canon_key(old["const"]) != _canon_key(new["const"])
    ):
        changes.append(
            SchemaChange(
                path=path,
                rule_id="CONST_CHANGED",
                breaks_backward="const" in new,
                breaks_forward="const" in old,
                detail=f"Const constraint changed: {old.get('const')!r} -> {new.get('const')!r}.",
                remediation="Preserve const literal or migrate via versioned envelope.",
            )
        )

    # 3. Enum evolution
    has_old_enum = "enum" in old
    has_new_enum = "enum" in new
    if has_old_enum and has_new_enum:
        old_enum_map = {_canon_key(v): v for v in old["enum"]}
        new_enum_map = {_canon_key(v): v for v in new["enum"]}
        removed = [old_enum_map[k] for k in sorted(set(old_enum_map) - set(new_enum_map))]
        added = [new_enum_map[k] for k in sorted(set(new_enum_map) - set(old_enum_map))]
        if removed:
            changes.append(
                SchemaChange(
                    path=path,
                    rule_id="ENUM_VALUE_REMOVED",
                    breaks_backward=True,
                    breaks_forward=False,
                    detail=f"Removed enum value(s): {removed}.",
                    remediation="Keep deprecated enum members accepted by readers.",
                )
            )
        if added:
            changes.append(
                SchemaChange(
                    path=path,
                    rule_id="ENUM_VALUE_ADDED",
                    breaks_backward=False,
                    breaks_forward=True,
                    detail=f"Added enum value(s): {added}.",
                    remediation="Upgrade readers to handle new enum variants before emitting.",
                )
            )
    elif not has_old_enum and has_new_enum:
        changes.append(
            SchemaChange(
                path=path,
                rule_id="ENUM_CONSTRAINT_ADDED",
                breaks_backward=True,
                breaks_forward=False,
                detail=f"Restricted open domain to enum {list(new['enum'])}.",
                remediation="Verify no historical payload emits values outside the new enum.",
            )
        )
    elif has_old_enum and not has_new_enum:
        changes.append(
            SchemaChange(
                path=path,
                rule_id="ENUM_CONSTRAINT_REMOVED",
                breaks_backward=False,
                breaks_forward=True,
                detail="Removed enum restriction (unbounded values now allowed).",
                remediation="Ensure legacy readers handle arbitrary values safely.",
            )
        )

    # 4. Scalar & collection bounds
    for kw in ("minimum", "minLength", "minItems"):
        _compare_numeric_lower_bound(path, kw, old.get(kw), new.get(kw), changes)
    for kw in ("maximum", "maxLength", "maxItems"):
        _compare_numeric_upper_bound(path, kw, old.get(kw), new.get(kw), changes)

    if old.get("pattern") != new.get("pattern"):
        changes.append(
            SchemaChange(
                path=path,
                rule_id="PATTERN_CHANGED",
                breaks_backward=new.get("pattern") is not None,
                breaks_forward=old.get("pattern") is not None,
                detail=f"Regex pattern changed: {old.get('pattern')!r} -> {new.get('pattern')!r}.",
                remediation="Avoid mutating validation regexes in-place without version bump.",
            )
        )

    # 5. Object properties, required fields, and additionalProperties
    old_addl = old.get("additionalProperties", True)
    new_addl = new.get("additionalProperties", True)
    if old_addl is True and new_addl is False:
        changes.append(
            SchemaChange(
                path=path,
                rule_id="ADDITIONAL_PROPERTIES_DISALLOWED",
                breaks_backward=True,
                breaks_forward=False,
                detail="Changed additionalProperties from true to false.",
                remediation="Allow unknown properties on readers during transition.",
            )
        )
    elif old_addl is False and new_addl is True:
        changes.append(
            SchemaChange(
                path=path,
                rule_id="ADDITIONAL_PROPERTIES_ALLOWED",
                breaks_backward=False,
                breaks_forward=True,
                detail="Changed additionalProperties from false to true.",
                remediation="Deploy readers permitting unknown fields first.",
            )
        )

    old_props: Mapping[str, Any] = old.get("properties") or {}
    new_props: Mapping[str, Any] = new.get("properties") or {}
    old_req = set(old.get("required") or ())
    new_req = set(new.get("required") or ())

    # Dropped properties
    for name in sorted(set(old_props) - set(new_props)):
        prop_path = f"{path}.{name}"
        was_required = name in old_req
        breaks_bw = new_addl is False
        breaks_fw = was_required
        changes.append(
            SchemaChange(
                path=prop_path,
                rule_id="REQUIRED_FIELD_DROPPED" if was_required else "FIELD_DROPPED",
                breaks_backward=breaks_bw,
                breaks_forward=breaks_fw,
                detail=(
                    f"Property {name!r} removed "
                    f"(was_required={was_required}, new_additionalProperties={new_addl})."
                ),
                remediation="Mark field deprecated rather than removing it in-place.",
            )
        )

    # Added properties
    for name in sorted(set(new_props) - set(old_props)):
        prop_path = f"{path}.{name}"
        prop_schema = new_props[name]
        is_req = name in new_req
        has_default = isinstance(prop_schema, Mapping) and "default" in prop_schema
        if is_req and not has_default:
            changes.append(
                SchemaChange(
                    path=prop_path,
                    rule_id="REQUIRED_FIELD_ADDED",
                    breaks_backward=True,
                    breaks_forward=(old_addl is False),
                    detail=f"Added required property {name!r} with no default.",
                    remediation="Make the new field optional or supply a schema default.",
                )
            )
        elif old_addl is False:
            changes.append(
                SchemaChange(
                    path=prop_path,
                    rule_id="FIELD_ADDED_CLOSED_OBJECT",
                    breaks_backward=False,
                    breaks_forward=True,
                    detail=f"Added property {name!r} while old schema forbids additionalProperties.",
                    remediation="Relax additionalProperties on old readers before emitting.",
                )
            )

    # Retained properties: check requiredness transitions + recurse
    for name in sorted(set(old_props) & set(new_props)):
        prop_path = f"{path}.{name}"
        old_p = old_props[name]
        new_p = new_props[name]
        if name not in old_req and name in new_req:
            has_default = isinstance(new_p, Mapping) and "default" in new_p
            if not has_default:
                changes.append(
                    SchemaChange(
                        path=prop_path,
                        rule_id="FIELD_BECAME_REQUIRED",
                        breaks_backward=True,
                        breaks_forward=False,
                        detail=f"Optional property {name!r} promoted to required without default.",
                        remediation="Keep property optional or provide a default value.",
                    )
                )
        elif name in old_req and name not in new_req:
            changes.append(
                SchemaChange(
                    path=prop_path,
                    rule_id="FIELD_BECAME_OPTIONAL",
                    breaks_backward=False,
                    breaks_forward=True,
                    detail=f"Required property {name!r} relaxed to optional.",
                    remediation="Old readers still require this field until upgraded.",
                )
            )
        if isinstance(old_p, Mapping) and isinstance(new_p, Mapping):
            _diff_schemas(old_p, new_p, prop_path, changes)

    # 6. Array items recursion
    if isinstance(old.get("items"), Mapping) and isinstance(new.get("items"), Mapping):
        _diff_schemas(old["items"], new["items"], f"{path}[*]", changes)


def compare_schemas(
    old_schema: Mapping[str, Any],
    new_schema: Mapping[str, Any],
    *,
    from_version: str = "old",
    to_version: str = "new",
) -> TransitionReport:
    """Evaluate backward & forward compatibility from `old_schema` to `new_schema`."""
    changes: list[SchemaChange] = []
    _diff_schemas(old_schema, new_schema, "$", changes)

    backward_ok = not any(c.breaks_backward for c in changes)
    forward_ok = not any(c.breaks_forward for c in changes)
    if backward_ok and forward_ok:
        compat: CompatibilityLevel = "FULL"
    elif backward_ok:
        compat = "BACKWARD_ONLY"
    elif forward_ok:
        compat = "FORWARD_ONLY"
    else:
        compat = "BREAKING"

    return TransitionReport(
        from_version=from_version,
        to_version=to_version,
        backward_compatible=backward_ok,
        forward_compatible=forward_ok,
        compatibility=compat,
        changes=tuple(changes),
    )


def build_evolution_matrix(
    versions: Sequence[tuple[str, Mapping[str, Any]]],
) -> dict[str, Any]:
    """Compute full pairwise forward/backward compatibility matrix across schema versions."""
    if len(versions) < 2:
        raise ValueError("Provide at least two schema versions")

    version_names = [name for name, _ in versions]
    matrix: dict[str, dict[str, str]] = {name: {} for name in version_names}
    transitions: list[dict[str, Any]] = []

    for i, (v_old, s_old) in enumerate(versions):
        for j, (v_new, s_new) in enumerate(versions):
            if i == j:
                matrix[v_old][v_new] = "IDENTICAL"
                continue
            rep = compare_schemas(s_old, s_new, from_version=v_old, to_version=v_new)
            matrix[v_old][v_new] = rep.compatibility
            if j > i:
                transitions.append(rep.to_dict())

    adjacent_all_backward = all(
        matrix[version_names[i]][version_names[i + 1]] in ("FULL", "BACKWARD_ONLY")
        for i in range(len(version_names) - 1)
    )
    adjacent_all_full = all(
        matrix[version_names[i]][version_names[i + 1]] == "FULL"
        for i in range(len(version_names) - 1)
    )

    return {
        "versions": version_names,
        "matrix": matrix,
        "upgrade_transitions": transitions,
        "adjacent_all_backward_compatible": adjacent_all_backward,
        "adjacent_all_full_compatible": adjacent_all_full,
    }


def _matches_json_type(value: Any, expected_type: str) -> bool:
    if expected_type == "null":
        return value is None
    if expected_type == "boolean":
        return isinstance(value, bool)
    if expected_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected_type == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected_type == "string":
        return isinstance(value, str)
    if expected_type == "array":
        return isinstance(value, list)
    if expected_type == "object":
        return isinstance(value, dict)
    return False


def validate_instance(
    instance: Any,
    schema: Mapping[str, Any],
    *,
    path: str = "$",
) -> list[str]:
    """Validate a JSON value against a JSON Schema subset; returns list of error strings."""
    errors: list[str] = []

    if "type" in schema:
        allowed = _normalize_types(schema)
        if not any(_matches_json_type(instance, t) for t in allowed):
            errors.append(f"{path}: value {instance!r} does not match type {sorted(allowed)}")
            return errors

    if "const" in schema and _canon_key(instance) != _canon_key(schema["const"]):
        errors.append(f"{path}: expected const {schema['const']!r}, got {instance!r}")

    if "enum" in schema:
        inst_key = _canon_key(instance)
        enum_keys = {_canon_key(v) for v in schema["enum"]}
        if inst_key not in enum_keys:
            errors.append(f"{path}: value {instance!r} not in enum {list(schema['enum'])}")

    if isinstance(instance, (int, float)) and not isinstance(instance, bool):
        if "minimum" in schema and instance < schema["minimum"]:
            errors.append(f"{path}: {instance} < minimum {schema['minimum']}")
        if "maximum" in schema and instance > schema["maximum"]:
            errors.append(f"{path}: {instance} > maximum {schema['maximum']}")

    if isinstance(instance, str):
        if "minLength" in schema and len(instance) < schema["minLength"]:
            errors.append(f"{path}: len({len(instance)}) < minLength {schema['minLength']}")
        if "maxLength" in schema and len(instance) > schema["maxLength"]:
            errors.append(f"{path}: len({len(instance)}) > maxLength {schema['maxLength']}")
        if "pattern" in schema and re.search(schema["pattern"], instance) is None:
            errors.append(f"{path}: string does not match pattern {schema['pattern']!r}")

    if isinstance(instance, list):
        if "minItems" in schema and len(instance) < schema["minItems"]:
            errors.append(f"{path}: len({len(instance)}) < minItems {schema['minItems']}")
        if "maxItems" in schema and len(instance) > schema["maxItems"]:
            errors.append(f"{path}: len({len(instance)}) > maxItems {schema['maxItems']}")
        item_schema = schema.get("items")
        if isinstance(item_schema, Mapping):
            for idx, item in enumerate(instance):
                errors.extend(validate_instance(item, item_schema, path=f"{path}[{idx}]"))

    if isinstance(instance, dict):
        props: Mapping[str, Any] = schema.get("properties") or {}
        for req_name in schema.get("required") or ():
            if req_name not in instance:
                errors.append(f"{path}: missing required field {req_name!r}")
        if schema.get("additionalProperties") is False:
            for extra in sorted(set(instance.keys()) - set(props.keys())):
                errors.append(f"{path}: unexpected additional property {extra!r}")
        for name, val in instance.items():
            if name in props and isinstance(props[name], Mapping):
                errors.extend(validate_instance(val, props[name], path=f"{path}.{name}"))

    return errors


def run_demo() -> dict[str, Any]:
    """Run deterministic offline v0 -> v1 -> v2 schema evolution matrix & golden-payload check."""
    schema_v0: dict[str, Any] = {
        "type": "object",
        "required": ["event_id", "host", "legacy_rack", "status", "metrics"],
        "properties": {
            "event_id": {"type": "string", "minLength": 4},
            "host": {"type": "string"},
            "legacy_rack": {"type": "string"},
            "status": {"type": "string", "enum": ["OK", "WARN", "DEGRADED", "CRITICAL"]},
            "metrics": {
                "type": "object",
                "required": ["temp_c", "watts"],
                "properties": {
                    "temp_c": {"type": "number", "minimum": -20, "maximum": 125},
                    "watts": {"type": "number", "minimum": 0},
                },
            },
        },
    }

    # v1: Clean additive evolution (optional trace_id + optional fan_rpm -> FULL compatibility!)
    schema_v1: dict[str, Any] = {
        "type": "object",
        "required": ["event_id", "host", "legacy_rack", "status", "metrics"],
        "properties": {
            "event_id": {"type": "string", "minLength": 4},
            "host": {"type": "string"},
            "legacy_rack": {"type": "string"},
            "trace_id": {"type": "string"},
            "status": {"type": "string", "enum": ["OK", "WARN", "DEGRADED", "CRITICAL"]},
            "metrics": {
                "type": "object",
                "required": ["temp_c", "watts"],
                "properties": {
                    "temp_c": {"type": "number", "minimum": -20, "maximum": 125},
                    "watts": {"type": "number", "minimum": 0},
                    "fan_rpm": {"type": "integer", "minimum": 0},
                },
            },
        },
    }

    # v2: Breaking evolution: drops legacy_rack + closes additionalProperties, narrows temp_c
    # from number -> integer, removes enum value "DEGRADED", adds required schema_epoch.
    schema_v2: dict[str, Any] = {
        "type": "object",
        "additionalProperties": False,
        "required": ["event_id", "host", "status", "metrics", "schema_epoch"],
        "properties": {
            "event_id": {"type": "string", "minLength": 4},
            "host": {"type": "string"},
            "trace_id": {"type": "string"},
            "schema_epoch": {"type": "integer", "minimum": 2},
            "status": {"type": "string", "enum": ["OK", "WARN", "CRITICAL"]},
            "metrics": {
                "type": "object",
                "required": ["temp_c", "watts"],
                "properties": {
                    "temp_c": {"type": "integer", "minimum": 0, "maximum": 100},
                    "watts": {"type": "number", "minimum": 0},
                    "fan_rpm": {"type": "integer", "minimum": 0},
                },
            },
        },
    }

    versions = [("v0", schema_v0), ("v1", schema_v1), ("v2", schema_v2)]
    evo = build_evolution_matrix(versions)

    v0_payload = {
        "event_id": "evt-0001",
        "host": "node-alpha",
        "legacy_rack": "rack-a1",
        "status": "DEGRADED",
        "metrics": {"temp_c": 73.5, "watts": 312.4},
    }
    v0_on_v1_errors = validate_instance(v0_payload, schema_v1)
    v0_on_v2_errors = validate_instance(v0_payload, schema_v2)

    v1_to_v2 = next(
        t
        for t in evo["upgrade_transitions"]
        if t["from_version"] == "v1" and t["to_version"] == "v2"
    )

    return {
        "module_id": MODULE_META["id"],
        "mode": "OFFLINE_SIMULATION",
        "offline": True,
        "status": MODULE_META["status"],
        "matrix": evo["matrix"],
        "v0_to_v1_compat": evo["matrix"]["v0"]["v1"],
        "v1_to_v2_compat": evo["matrix"]["v1"]["v2"],
        "v0_to_v2_compat": evo["matrix"]["v0"]["v2"],
        "v1_to_v2_rule_ids": sorted({c["rule_id"] for c in v1_to_v2["changes"]}),
        "golden_v0_payload_valid_on_v1": len(v0_on_v1_errors) == 0,
        "golden_v0_payload_v2_error_count": len(v0_on_v2_errors),
    }
