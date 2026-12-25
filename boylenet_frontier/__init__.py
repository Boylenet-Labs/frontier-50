"""Boylenet Frontier: Unified 50-module pure-stdlib analytical catalog & explorer."""

from __future__ import annotations

from boylenet_frontier.cli import main
from boylenet_frontier.ecosystem_bridge import (
    CAPABILITY_SCHEMA_VERSION,
    PEER_STATUS_COULD_NOT_LOOK,
    RECEIPT_SCHEMA_VERSION,
    build_ecosystem_receipt,
    discover_optional_peers,
    emit_ecosystem_bundle,
    get_capability_manifest,
    probe_ecosystem_runtime,
)
from boylenet_frontier.f50_frontier_catalog import (
    EXPECTED_MODULE_COUNT,
    MODULE_META,
    SUITE_SPECS,
    CatalogModule,
    CatalogValidationReport,
    FrontierCatalogError,
    UnknownTargetError,
    check_pure_stdlib_ast,
    discover_modules,
    resolve_target,
    run_all_50,
    run_demo,
    run_selected,
    scan_opsec_text,
    validate_catalog,
    verify_all,
)
from boylenet_frontier.html_explorer import (
    HtmlExplorerError,
    render_explorer_html,
    verify_html_document,
    write_explorer_html,
)

__version__ = "0.1.0"

__all__ = [
    "CAPABILITY_SCHEMA_VERSION",
    "EXPECTED_MODULE_COUNT",
    "MODULE_META",
    "PEER_STATUS_COULD_NOT_LOOK",
    "RECEIPT_SCHEMA_VERSION",
    "SUITE_SPECS",
    "CatalogModule",
    "CatalogValidationReport",
    "FrontierCatalogError",
    "HtmlExplorerError",
    "UnknownTargetError",
    "__version__",
    "build_ecosystem_receipt",
    "check_pure_stdlib_ast",
    "discover_modules",
    "discover_optional_peers",
    "emit_ecosystem_bundle",
    "get_capability_manifest",
    "main",
    "probe_ecosystem_runtime",
    "render_explorer_html",
    "resolve_target",
    "run_all_50",
    "run_demo",
    "run_selected",
    "scan_opsec_text",
    "validate_catalog",
    "verify_all",
    "verify_html_document",
    "write_explorer_html",
]
