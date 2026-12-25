"""Unified CLI for Boylenet Frontier (`boylenet-frontier`, Ideas #1-#50)."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from boylenet_frontier import ecosystem_bridge, html_explorer
from boylenet_frontier import f50_frontier_catalog as catalog


def _dump_json(obj: Any) -> str:
    return json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False)


def _cmd_list(args: argparse.Namespace) -> int:
    modules = catalog.discover_modules()
    if args.suite:
        try:
            selected = catalog.resolve_target(args.suite, modules)
        except catalog.UnknownTargetError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        if args.suite.strip().lower() != "all" and all(
            m.suite_id != args.suite.strip().lower() for m in selected
        ):
            print(f"error: unknown suite_id: {args.suite!r}", file=sys.stderr)
            return 2
    else:
        selected = list(modules)

    payload = {
        "schema_version": "boylenet.frontier.catalog_list.v1",
        "mode": "OFFLINE_ANALYTICAL",
        "offline": True,
        "total_modules": len(selected),
        "modules": [m.to_dict() for m in selected],
    }
    if args.json:
        print(_dump_json(payload))
        return 0

    print(f"Boylenet Frontier Catalog — {len(selected)} modules (OFFLINE_ANALYTICAL / SIMULATION_ONLY)")
    print(f"{'ID':<5} {'SUITE':<22} {'STATUS':<9} {'MODE':<19} NAME")
    print("-" * 96)
    for m in selected:
        print(f"{m.short_id:<5} {m.suite_id:<22} {m.status:<9} {m.execution_label:<19} {m.name}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    try:
        result = catalog.run_selected(args.target, include_outputs=True)
    except (catalog.UnknownTargetError, catalog.FrontierCatalogError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    all_ok = bool(result.get("all_verified", False)) and int(result.get("failed_count", 0)) == 0
    if args.json:
        print(_dump_json(result))
        return 0 if all_ok else 2

    count = result.get("total_modules", result.get("selected_count", len(result["modules"])))
    print(
        f"Executed {result['succeeded_count']}/{count} Boylenet Frontier module(s) "
        f"[OFFLINE_ANALYTICAL / SIMULATION_ONLY]"
    )
    print(f"Merkle Root ({result['merkle_engine']}): {result['merkle_root']}")
    for row in result["modules"]:
        print(
            f"  {row['short_id']:<4} {row['status']:<8} "
            f"sha256:{row['output_sha256'][:16]}  "
            f"{row['output_bytes']:>6} B  {row['name']}"
        )
    if not all_ok:
        print("error: one or more modules failed verification", file=sys.stderr)
        return 2
    return 0


def _cmd_verify_all(args: argparse.Namespace) -> int:
    report = catalog.verify_all(check_determinism=not args.no_determinism)
    if args.json:
        print(_dump_json(report))
    else:
        status_word = "PASS" if report["verified"] else "FAIL"
        print(f"Boylenet Frontier Verification: {status_word}")
        print(f"  Modules Verified:       {report.get('succeeded_count', 0)}/{report.get('total_modules', 0)}")
        print(f"  Pure-Stdlib AST Clean:  {report['validation']['pure_stdlib_valid_count']}/50")
        print(f"  Inclusion Proofs Valid: {report.get('inclusion_proofs_verified', 0)}/50")
        print(f"  Determinism Verified:   {report.get('determinism_verified', False)}")
        print(f"  OPSEC Outputs Clean:    {report.get('opsec_outputs_clean', False)}")
        print(f"  RFC 6962 Merkle Root:   {report.get('merkle_root')}")
        if report["validation"]["errors"]:
            for err in report["validation"]["errors"]:
                print(f"  ERROR: {err}", file=sys.stderr)
    return 0 if report["verified"] else 2


def _cmd_emit_ecosystem_manifest(args: argparse.Namespace) -> int:
    try:
        bundle = ecosystem_bridge.emit_ecosystem_bundle(
            manifest_dir=args.manifest_dir,
        )
        if args.capability_only:
            output_obj: Any = bundle["capability"]
        elif args.receipt_only:
            output_obj = bundle["receipt"]
        else:
            output_obj = bundle

        rendered = _dump_json(output_obj)
        if args.output:
            out_path = Path(args.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(rendered + "\n", encoding="utf-8")
        else:
            print(rendered)
    except (catalog.FrontierCatalogError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


def _cmd_render_explorer(args: argparse.Namespace) -> int:
    try:
        summary = html_explorer.write_explorer_html(
            args.output,
            default_theme=args.theme,
        )
    except (catalog.FrontierCatalogError, html_explorer.HtmlExplorerError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(_dump_json(summary))
    else:
        print(
            f"Rendered Boylenet Christmas Frontier Explorer -> {summary['output_path']} "
            f"({summary['bytes_written']:,} bytes, {summary['total_modules']}/50 modules verified)"
        )
        print(f"  HTML SHA-256:         {summary['html_sha256']}")
        print(f"  RFC 6962 Merkle Root: {summary['merkle_root']}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="boylenet-frontier",
        description=(
            "Unified Boylenet Frontier 50-module pure-stdlib catalog, RFC 6962 Merkle verifier, "
            "optional ecosystem bridge, and offline Christmas Frontier HTML explorer."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="List all 50 discovered Boylenet Frontier modules.")
    p_list.add_argument("--suite", default=None, help="Optional suite_id filter.")
    p_list.add_argument("--json", action="store_true", help="Emit canonical JSON output.")
    p_list.set_defaults(func=_cmd_list)

    p_run = sub.add_parser("run", help="Run a module ID (f01-f50), suite ID, or 'all'.")
    p_run.add_argument("target", help="Module ID (e.g. f01, f50), suite ID, or 'all'.")
    p_run.add_argument("--json", action="store_true", help="Emit canonical JSON output.")
    p_run.set_defaults(func=_cmd_run)

    p_verify = sub.add_parser(
        "verify-all",
        help="Validate all 50 modules, AST pure-stdlib compliance, OPSEC, and Merkle determinism.",
    )
    p_verify.add_argument(
        "--no-determinism",
        action="store_true",
        help="Skip second-pass byte-identity determinism check.",
    )
    p_verify.add_argument("--json", action="store_true", help="Emit canonical JSON output.")
    p_verify.set_defaults(func=_cmd_verify_all)

    p_eco = sub.add_parser(
        "emit-ecosystem-manifest",
        help="Emit boylenet.ecosystem capability.v1 + receipt.v1 JSON bundle.",
    )
    eco_mode = p_eco.add_mutually_exclusive_group()
    eco_mode.add_argument(
        "--capability-only",
        action="store_true",
        help="Emit only the boylenet.ecosystem.capability.v1 document.",
    )
    eco_mode.add_argument(
        "--receipt-only",
        action="store_true",
        help="Emit only the boylenet.ecosystem.receipt.v1 document.",
    )
    p_eco.add_argument(
        "--manifest-dir",
        default=None,
        help="Optional directory containing peer capability JSON manifests.",
    )
    p_eco.add_argument("-o", "--output", default=None, help="Optional file path to write JSON.")
    p_eco.set_defaults(func=_cmd_emit_ecosystem_manifest)

    p_html = sub.add_parser(
        "render-explorer",
        help="Render the zero-network CSP-locked Christmas Frontier HTML Explorer.",
    )
    p_html.add_argument(
        "-o",
        "--output",
        required=True,
        help="Destination path for rendered HTML explorer.",
    )
    p_html.add_argument(
        "--theme",
        choices=("dark", "light"),
        default="dark",
        help="Initial theme (toggleable interactively in browser).",
    )
    p_html.add_argument("--json", action="store_true", help="Emit render summary as JSON.")
    p_html.set_defaults(func=_cmd_render_explorer)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning process exit status (0 on success, 2 on error)."""
    parser = build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:
        code = exc.code
        return int(code) if isinstance(code, int) else 2
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
