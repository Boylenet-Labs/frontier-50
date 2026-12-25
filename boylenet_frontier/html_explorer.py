"""Zero-network, CSP-locked, dark/light Boylenet Christmas Frontier HTML Explorer.

Renders all 50 verified Boylenet Frontier modules (f01-f50) with:
  - Strict Content-Security-Policy (`default-src 'none'`) and zero external URLs
  - Embedded pure-SVG dual-theme charts and sparklines from f48_svg_telemetry_chart_engine
  - RFC 6962 Merkle root provenance badge from f44_wacz_merkle_verifier
  - Deterministic Offline Analytical/Simulated Output & Merkle Leaf digests and inclusion proof badges
  - Optional Ecosystem Bridge capability.v1 / receipt.v1 & COULD_NOT_LOOK peer honesty panel
  - Explicit OFFLINE_ANALYTICAL / SIMULATION_ONLY safety badges throughout.
"""

from __future__ import annotations

import base64
import hashlib
import html
import json
import re
from collections.abc import Mapping, Sequence
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Final

from boylenet_frontier import ecosystem_bridge
from boylenet_frontier import f50_frontier_catalog as catalog
from suite_05_bd_obs import f48_svg_telemetry_chart_engine as f48

_HTTP_URL_RE: Final[re.Pattern[str]] = re.compile(r"https?://", re.IGNORECASE)
_PROTO_REL_URL_RE: Final[re.Pattern[str]] = re.compile(
    r"""(?:src|href|action|formaction|xlink:href)\s*=\s*["']\s*//""",
    re.IGNORECASE,
)
_FORBIDDEN_HTML_TAGS: Final[frozenset[str]] = frozenset(
    {"iframe", "object", "embed", "applet", "base", "form"}
)
_PEER_CLASS_RE: Final[re.Pattern[str]] = re.compile(r"[^a-z0-9_-]")
_SVG_XMLNS_ATTR: Final[str] = ' xmlns="http://www.w3.org/2000/svg"'
_VOID_ELEMENTS: Final[frozenset[str]] = frozenset(
    {
        "area",
        "base",
        "br",
        "col",
        "embed",
        "hr",
        "img",
        "input",
        "link",
        "meta",
        "param",
        "source",
        "track",
        "wbr",
    }
)
_SUITE_ACCENTS: Final[dict[str, str]] = {
    "suite_01_silicon": "#38bdf8",
    "suite_02_power": "#f97316",
    "suite_03_net_storage": "#22c55e",
    "suite_04_fleet_ci": "#e879f9",
    "suite_05_bd_obs": "#facc15",
    "boylenet_frontier": "#fb7185",
}


class HtmlExplorerError(ValueError):
    """Raised when generated explorer HTML fails safety, OPSEC, or well-formedness gates."""


def _esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _defang_urls_for_offline_display(value: Any) -> Any:
    """Defang synthetic URL schemes in display-only previews to uphold zero-URL HTML invariant."""
    if isinstance(value, str):
        return _HTTP_URL_RE.sub(
            lambda m: "hxxps://" if m.group(0).lower().startswith("https") else "hxxp://",
            value,
        )
    if isinstance(value, list):
        return [_defang_urls_for_offline_display(item) for item in value]
    if isinstance(value, tuple):
        return [_defang_urls_for_offline_display(item) for item in value]
    if isinstance(value, Mapping):
        return {str(k): _defang_urls_for_offline_display(v) for k, v in value.items()}
    return value


def _embed_verified_f48_svg(svg_text: str, *, clip_suffix: str) -> str:
    """Verify SVG well-formedness via f48, namespace-uniquify clipPath IDs, and strip XMLNS URL."""
    check = f48.verify_svg_wellformed(svg_text)
    if not check.get("safe_static_svg", False):
        raise HtmlExplorerError(f"Embedded SVG failed f48 static safety check: {check}")
    cleaned = svg_text.replace(_SVG_XMLNS_ATTR, "")
    cleaned = cleaned.replace('id="plot-clip"', f'id="plot-clip-{clip_suffix}"')
    cleaned = cleaned.replace("url(#plot-clip)", f"url(#plot-clip-{clip_suffix})")
    return cleaned


def _extract_highlight_metrics(output: Mapping[str, Any]) -> list[tuple[str, str]]:
    """Extract up to 4 concise scalar metrics from a module's demo output for card display."""
    skip_keys = {"module_id", "short_id", "status", "offline", "mode", "idea_number"}
    highlights: list[tuple[str, str]] = []

    def _collect(obj: Mapping[str, Any], prefix: str = "") -> None:
        for key in sorted(obj.keys()):
            if len(highlights) >= 4:
                return
            if key in skip_keys and not prefix:
                continue
            val = obj[key]
            label = f"{prefix}{key}" if prefix else key
            if isinstance(val, (bool, int, float)):
                formatted = f"{val:.4g}" if isinstance(val, float) else str(val)
                highlights.append((label, formatted))
            elif isinstance(val, str) and len(val) <= 28:
                highlights.append((label, str(_defang_urls_for_offline_display(val))))

    _collect(output)
    if len(highlights) < 4:
        for key in sorted(output.keys()):
            if len(highlights) >= 4:
                break
            val = output[key]
            if isinstance(val, Mapping):
                _collect(val, prefix=f"{key}.")
    return highlights[:4]


def _build_f48_hero_charts(
    modules: Sequence[Mapping[str, Any]],
    suite_summary: Sequence[Mapping[str, Any]],
) -> dict[str, str]:
    """Generate dual-theme hero line & Gantt SVGs using f48_svg_telemetry_chart_engine."""
    byte_points = tuple((float(m["idea_number"]), float(m["output_bytes"])) for m in modules)
    metric_counts = tuple(
        (
            float(m["idea_number"]),
            float(len(m.get("output", {})) * 120.0),
        )
        for m in modules
    )
    all_bytes = sorted(int(m["output_bytes"]) for m in modules)
    median_bytes = float(all_bytes[len(all_bytes) // 2]) if all_bytes else 0.0
    max_bytes = float(max(all_bytes)) if all_bytes else 1000.0
    band_hi = max(median_bytes * 1.6, max_bytes * 0.9)

    line_dark = f48.render_multi_series_line_chart(
        [
            f48.SeriesSpec(
                "Canonical Output (bytes)",
                byte_points,
                color="#38bdf8",
                stroke_width=2.1,
                show_markers=True,
                area_opacity=0.14,
            ),
            f48.SeriesSpec(
                "Top-Level Keys x120",
                metric_counts,
                color="#f97316",
                stroke_width=1.6,
            ),
        ],
        title="Boylenet Frontier 50-Module Canonical Payload Profile (f01-f50)",
        subtitle="Deterministic offline RFC 8259 canonical JSON footprint per verified module",
        x_label="Frontier Idea Number (1..50)",
        y_label="Bytes / Scaled Keys",
        width=820,
        height=340,
        threshold_bands=[
            f48.ThresholdBand(
                "Rich Telemetry Envelope",
                median_bytes,
                band_hi,
                color="#22c55e",
                opacity=0.10,
            )
        ],
        reference_lines=[
            f48.ReferenceLine(
                f"Median {int(median_bytes)} B",
                median_bytes,
                color="#facc15",
                dashed=True,
            )
        ],
        theme="dark",
    )
    line_light = f48.render_multi_series_line_chart(
        [
            f48.SeriesSpec(
                "Canonical Output (bytes)",
                byte_points,
                color="#0284c7",
                stroke_width=2.1,
                show_markers=True,
                area_opacity=0.12,
            ),
            f48.SeriesSpec(
                "Top-Level Keys x120",
                metric_counts,
                color="#ea580c",
                stroke_width=1.6,
            ),
        ],
        title="Boylenet Frontier 50-Module Canonical Payload Profile (f01-f50)",
        subtitle="Deterministic offline RFC 8259 canonical JSON footprint per verified module",
        x_label="Frontier Idea Number (1..50)",
        y_label="Bytes / Scaled Keys",
        width=820,
        height=340,
        threshold_bands=[
            f48.ThresholdBand(
                "Rich Telemetry Envelope",
                median_bytes,
                band_hi,
                color="#16a34a",
                opacity=0.10,
            )
        ],
        reference_lines=[
            f48.ReferenceLine(
                f"Median {int(median_bytes)} B",
                median_bytes,
                color="#ca8a04",
                dashed=True,
            )
        ],
        theme="light",
    )

    gantt_tasks: list[f48.GanttTask] = []
    cursor = 0.0
    for idx, suite in enumerate(suite_summary):
        s_id = str(suite["suite_id"])
        mod_count = int(suite["module_count"])
        duration = float(max(1, mod_count))
        gantt_tasks.append(
            f48.GanttTask(
                task_id=f"lane-{idx}",
                lane=str(suite["short_title"]),
                label=f"{s_id} ({mod_count} mods)",
                start_s=cursor,
                duration_s=duration,
                status="pass",
            )
        )
        cursor += duration

    gantt_dark = f48.render_gantt_timeline(
        gantt_tasks,
        title="Frontier 6-Suite Deterministic Verification Sequence (50 Modules)",
        width=820,
        row_height=34,
        theme="dark",
    )
    gantt_light = f48.render_gantt_timeline(
        gantt_tasks,
        title="Frontier 6-Suite Deterministic Verification Sequence (50 Modules)",
        width=820,
        row_height=34,
        theme="light",
    )

    return {
        "line_dark": _embed_verified_f48_svg(line_dark, clip_suffix="line-dark"),
        "line_light": _embed_verified_f48_svg(line_light, clip_suffix="line-light"),
        "gantt_dark": _embed_verified_f48_svg(gantt_dark, clip_suffix="gantt-dark"),
        "gantt_light": _embed_verified_f48_svg(gantt_light, clip_suffix="gantt-light"),
    }


def _build_suite_sparklines(
    modules: Sequence[Mapping[str, Any]],
    suite_summary: Sequence[Mapping[str, Any]],
) -> dict[str, str]:
    sparklines: dict[str, str] = {}
    for idx, suite in enumerate(suite_summary):
        s_id = str(suite["suite_id"])
        vals = [float(m["output_bytes"]) for m in modules if m["suite_id"] == s_id]
        if not vals:
            vals = [0.0]
        raw_svg = f48.render_sparkline(
            vals,
            title=f"{suite['short_title']} payload bytes",
            width=168,
            height=34,
            color=_SUITE_ACCENTS.get(s_id, "#38bdf8"),
        )
        sparklines[s_id] = _embed_verified_f48_svg(raw_svg, clip_suffix=f"spark-{idx}")
    return sparklines


class _TagBalanceParser(HTMLParser):
    """Strict HTML5/SVG tag balance verifier using Python stdlib html.parser."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.stack: list[str] = []
        self.errors: list[str] = []
        self.csp_values: list[str] = []
        self.svg_count: int = 0
        self.script_count: int = 0
        self.forbidden_tags: list[str] = []

    def _inspect_tag_attrs(self, low: str, attrs: list[tuple[str, str | None]]) -> None:
        if low == "svg":
            self.svg_count += 1
        if low == "script":
            self.script_count += 1
        if low in _FORBIDDEN_HTML_TAGS:
            self.forbidden_tags.append(low)

        seen_http_equiv = False
        is_csp_meta = False
        is_refresh_meta = False
        first_content: str | None = None

        for raw_name, raw_val in attrs:
            attr_name = raw_name.lower()
            attr_val = raw_val or ""
            attr_val_stripped = attr_val.strip().lower()
            if attr_name.startswith("on"):
                self.errors.append(f"Inline event handler attribute forbidden: {attr_name}")
            if "javascript:" in attr_val_stripped:
                self.errors.append(f"javascript: URI forbidden in {attr_name}")
            if attr_name in {"src", "href", "xlink:href", "action", "formaction"}:
                if attr_val_stripped.startswith("//") or attr_val_stripped.startswith("data:text/html"):
                    self.errors.append(f"Unsafe URI forbidden in {attr_name}: {attr_val[:32]!r}")
            if low == "meta":
                if attr_name == "http-equiv" and not seen_http_equiv:
                    seen_http_equiv = True
                    if attr_val_stripped == "content-security-policy":
                        is_csp_meta = True
                    elif attr_val_stripped == "refresh":
                        is_refresh_meta = True
                elif attr_name == "content" and first_content is None:
                    first_content = attr_val

        if low == "meta":
            if is_refresh_meta:
                self.errors.append("Meta refresh redirect forbidden")
            if is_csp_meta and first_content is not None:
                self.csp_values.append(first_content)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        low = tag.lower()
        self._inspect_tag_attrs(low, attrs)
        if low not in _VOID_ELEMENTS:
            self.stack.append(low)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        low = tag.lower()
        self._inspect_tag_attrs(low, attrs)

    def handle_endtag(self, tag: str) -> None:
        low = tag.lower()
        if low in _VOID_ELEMENTS:
            return
        if not self.stack:
            self.errors.append(f"Unexpected closing tag </{low}> with empty stack")
            return
        top = self.stack.pop()
        if top != low:
            self.errors.append(f"Mismatched closing tag </{low}>, expected </{top}>")


def _parse_csp_directives(policy: str) -> dict[str, tuple[str, ...]]:
    directives: dict[str, tuple[str, ...]] = {}
    for raw_part in policy.split(";"):
        tokens = raw_part.strip().split()
        if not tokens:
            continue
        name = tokens[0].lower()
        if name not in directives:
            directives[name] = tuple(t.lower() for t in tokens[1:])
    return directives


def verify_html_document(html_text: str) -> dict[str, Any]:
    """Verify HTML well-formedness, CSP lock, zero external URLs, XSS safety, and OPSEC."""
    parser = _TagBalanceParser()
    parser.feed(html_text)
    parser.close()

    unclosed = list(parser.stack)
    parsed_csps = [_parse_csp_directives(c) for c in parser.csp_values]
    has_csp_none = any(d.get("default-src") == ("'none'",) for d in parsed_csps)
    has_csp_base_none = any(d.get("base-uri") == ("'none'",) for d in parsed_csps)
    has_csp_form_none = any(d.get("form-action") == ("'none'",) for d in parsed_csps)
    has_csp_lock = has_csp_none and has_csp_base_none and has_csp_form_none
    has_http_url = bool(_HTTP_URL_RE.search(html_text) or _PROTO_REL_URL_RE.search(html_text))
    opsec_findings = catalog.scan_opsec_text(html_text)
    has_network_js = any(
        marker in html_text
        for marker in ("fetch(", "XMLHttpRequest", "WebSocket(", "EventSource(", "sendBeacon(")
    )
    has_unsafe_dom_sink = any(
        marker in html_text
        for marker in (
            "innerHTML",
            "outerHTML",
            "insertAdjacentHTML",
            "document.write(",
            "eval(",
            "new Function(",
        )
    )
    extra_scripts = parser.script_count > 1
    missing_short_ids = [
        f"f{i:02d}" for i in range(1, 51) if f'data-short-id="f{i:02d}"' not in html_text
    ]

    ok = (
        len(parser.errors) == 0
        and len(unclosed) == 0
        and len(parser.forbidden_tags) == 0
        and has_csp_lock
        and not has_http_url
        and not opsec_findings
        and not has_network_js
        and not has_unsafe_dom_sink
        and not extra_scripts
        and parser.svg_count >= 4
        and len(missing_short_ids) == 0
    )
    return {
        "valid": ok,
        "well_formed": len(parser.errors) == 0 and len(unclosed) == 0,
        "parse_errors": parser.errors,
        "unclosed_tags": unclosed,
        "forbidden_tags": parser.forbidden_tags,
        "has_csp_default_none": has_csp_none,
        "has_csp_base_none": has_csp_base_none,
        "has_csp_form_none": has_csp_form_none,
        "zero_external_urls": not has_http_url,
        "zero_network_js": not has_network_js,
        "zero_unsafe_dom_sinks": not has_unsafe_dom_sink,
        "script_count": parser.script_count,
        "opsec_clean": len(opsec_findings) == 0,
        "opsec_findings": opsec_findings,
        "embedded_svg_count": parser.svg_count,
        "missing_module_cards": missing_short_ids,
    }


def render_explorer_html(
    manifest: Mapping[str, Any] | None = None,
    ecosystem_bundle: Mapping[str, Any] | None = None,
    *,
    default_theme: str = "dark",
) -> str:
    """Render the self-contained Boylenet Christmas Frontier HTML Explorer."""
    theme = "light" if default_theme == "light" else "dark"
    data = catalog.run_all_50(include_outputs=True) if manifest is None else manifest
    eco = (
        ecosystem_bridge.emit_ecosystem_bundle(data)
        if ecosystem_bundle is None
        else ecosystem_bundle
    )

    modules: Sequence[Mapping[str, Any]] = data["modules"]
    suite_summary: Sequence[Mapping[str, Any]] = data["suite_summary"]
    merkle_root = str(data["merkle_root"])
    merkle_engine = str(data.get("merkle_engine", "f44_wacz_merkle_verifier"))
    total_modules = int(data["total_modules"])
    succeeded = int(data["succeeded_count"])
    proofs_verified = int(data["inclusion_proofs_verified"])
    total_output_bytes = sum(int(m["output_bytes"]) for m in modules)

    hero_charts = _build_f48_hero_charts(modules, suite_summary)
    sparklines = _build_suite_sparklines(modules, suite_summary)

    # Suite overview cards
    suite_cards_html: list[str] = []
    filter_buttons_html: list[str] = [
        f'<button type="button" class="filter-btn active" data-suite="all">All Suites ({total_modules})</button>'
    ]
    for suite in suite_summary:
        s_id = str(suite["suite_id"])
        s_short = str(suite["short_title"])
        s_count = int(suite["module_count"])
        s_bytes = int(suite["total_output_bytes"])
        s_range = suite["idea_range"]
        range_label = (
            f"#{s_range[0]}" if s_range[0] == s_range[1] else f"#{s_range[0]}-#{s_range[1]}"
        )
        accent = _SUITE_ACCENTS.get(s_id, "#38bdf8")
        filter_buttons_html.append(
            f'<button type="button" class="filter-btn" data-suite="{_esc(s_id)}">'
            f"{_esc(s_short)} ({s_count})</button>"
        )
        suite_cards_html.append(
            f'<article class="suite-card" data-suite-card="{_esc(s_id)}" '
            f'style="border-top: 3px solid {_esc(accent)}">'
            f'<div class="suite-card-head">'
            f'<span class="suite-range">{_esc(range_label)}</span>'
            f'<span class="mode-pill">{_esc(suite["execution_label"])}</span>'
            f"</div>"
            f"<h3>{_esc(suite['title'])}</h3>"
            f'<p class="suite-desc">{_esc(suite["description"])}</p>'
            f'<div class="suite-spark">{sparklines[s_id]}</div>'
            f'<div class="suite-foot">'
            f"<span>{s_count}/{s_count} VERIFIED</span>"
            f"<span>{s_bytes:,} B canonical</span>"
            f"</div>"
            f"</article>"
        )

    # 50 module cards
    module_cards_html: list[str] = []
    for mod in modules:
        short_id = str(mod["short_id"])
        mod_id = str(mod["module_id"])
        s_id = str(mod["suite_id"])
        name = str(mod["name"])
        category = str(mod["category"])
        summary = str(mod["summary"])
        status = str(mod["status"])
        exec_label = str(mod["execution_label"])
        out_sha = str(mod["output_sha256"])
        leaf_hash = str(mod["leaf_hash"])
        out_bytes = int(mod["output_bytes"])
        proof_len = int(mod["inclusion_proof_length"])
        accent = _SUITE_ACCENTS.get(s_id, "#38bdf8")

        raw_output = mod.get("output", {})
        highlights = _extract_highlight_metrics(raw_output) if isinstance(raw_output, Mapping) else []
        highlights_html = "".join(
            f'<div class="metric-chip"><span class="metric-k">{_esc(k)}</span>'
            f'<span class="metric-v">{_esc(v)}</span></div>'
            for k, v in highlights
        )

        safe_preview = _defang_urls_for_offline_display(raw_output)
        pretty_json = json.dumps(safe_preview, indent=2, sort_keys=True, ensure_ascii=True)
        search_corpus = " ".join(
            [short_id, mod_id, s_id, name, category, summary, exec_label, f"#{mod['idea_number']}"]
        ).lower()

        module_cards_html.append(
            f'<article class="module-card" data-short-id="{_esc(short_id)}" '
            f'data-suite="{_esc(s_id)}" data-search="{_esc(search_corpus)}" '
            f'style="border-left: 4px solid {_esc(accent)}">'
            f'<div class="card-top">'
            f'<div class="id-group">'
            f'<span class="short-id">{_esc(short_id.upper())}</span>'
            f'<span class="idea-num">Idea #{int(mod["idea_number"])}</span>'
            f'<span class="cat-badge">{_esc(category)}</span>'
            f"</div>"
            f'<div class="status-group">'
            f'<span class="mode-pill">{_esc(exec_label)}</span>'
            f'<span class="status-pill">{_esc(status)}</span>'
            f"</div>"
            f"</div>"
            f'<h3 class="mod-title">{_esc(name)}</h3>'
            f'<p class="mod-summary">{_esc(summary)}</p>'
            f'<div class="metric-grid">{highlights_html}</div>'
            f'<div class="provenance-row">'
            f'<span><code>sha256:{_esc(out_sha[:16])}</code></span>'
            f"<span>{out_bytes:,} B</span>"
            f"<span>RFC 6962 proof depth {proof_len}</span>"
            f"</div>"
            f'<details class="output-details">'
            f"<summary>Deterministic Offline Analytical/Simulated Output &amp; Merkle Leaf ({_esc(mod_id)})</summary>"
            f'<div class="leaf-meta">'
            f"<div><strong>Canonical Path:</strong> <code>{_esc(mod['canonical_path'])}</code></div>"
            f"<div><strong>Output SHA-256:</strong> <code>{_esc(out_sha)}</code></div>"
            f"<div><strong>RFC 6962 Leaf:</strong> <code>{_esc(leaf_hash)}</code></div>"
            f"</div>"
            f'<pre class="json-pre"><code>{_esc(pretty_json)}</code></pre>'
            f"</details>"
            f"</article>"
        )

    # Ecosystem bridge peer table
    eco_cap = eco["capability"]
    eco_receipt = eco["receipt"]
    eco_peers = eco["peer_discovery"]
    eco_runtime = eco["ecosystem_runtime"]
    peer_rows_html = "".join(
        f"<tr>"
        f"<td><code>{_esc(p['project_id'])}</code></td>"
        f'<td><span class="peer-badge peer-{_PEER_CLASS_RE.sub("", str(p["status"]).lower())}">{_esc(p["status"])}</span></td>'
        f"<td>{_esc(p['source'])}</td>"
        f"<td>{_esc(p['reason'])}</td>"
        f"</tr>"
        for p in eco_peers
    )

    css = """
:root {
  --bg: #0b1220;
  --surface: #111a2e;
  --surface-2: #17233d;
  --border: #263656;
  --text: #e2e8f0;
  --muted: #94a3b8;
  --accent: #38bdf8;
  --ok: #22c55e;
  --warn: #f59e0b;
  --code-bg: #080e1a;
  --shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
}
html[data-theme="light"] {
  --bg: #f1f5f9;
  --surface: #ffffff;
  --surface-2: #f8fafc;
  --border: #cbd5e1;
  --text: #0f172a;
  --muted: #475569;
  --accent: #0284c7;
  --ok: #15803d;
  --warn: #b45309;
  --code-bg: #f1f5f9;
  --shadow: 0 6px 18px rgba(15, 23, 42, 0.08);
}
* { box-sizing: border-box; }
body {
  margin: 0;
  font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
  background: var(--bg);
  color: var(--text);
  line-height: 1.5;
}
code, pre { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
.wrap { max-width: 1320px; margin: 0 auto; padding: 24px 20px 64px; }
.hero {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 16px;
  padding: 24px 28px;
  box-shadow: var(--shadow);
  margin-bottom: 24px;
}
.hero-top {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: flex-start;
  gap: 16px;
}
.hero h1 { margin: 6px 0 8px; font-size: 1.85rem; letter-spacing: -0.02em; }
.hero-sub { margin: 0; color: var(--muted); max-width: 780px; }
.eyebrow-row { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
.safety-banner {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 4px 10px;
  border-radius: 999px;
  font-size: 0.74rem;
  font-weight: 700;
  letter-spacing: 0.04em;
  background: rgba(245, 158, 11, 0.16);
  color: var(--warn);
  border: 1px solid rgba(245, 158, 11, 0.4);
}
.verified-banner {
  display: inline-flex;
  padding: 4px 10px;
  border-radius: 999px;
  font-size: 0.74rem;
  font-weight: 700;
  background: rgba(34, 197, 94, 0.16);
  color: var(--ok);
  border: 1px solid rgba(34, 197, 94, 0.4);
}
.theme-btn {
  background: var(--surface-2);
  color: var(--text);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 9px 14px;
  font-weight: 600;
  cursor: pointer;
}
.theme-btn:hover { border-color: var(--accent); }
.merkle-box {
  margin-top: 18px;
  background: var(--code-bg);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 14px 16px;
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
}
.merkle-label { font-size: 0.75rem; text-transform: uppercase; color: var(--muted); font-weight: 700; }
.merkle-hash { font-size: 0.86rem; word-break: break-all; color: var(--accent); display: block; margin-top: 2px; }
.kpi-row {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
  gap: 12px;
  margin-top: 18px;
}
.kpi {
  background: var(--surface-2);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 12px 14px;
}
.kpi-val { font-size: 1.35rem; font-weight: 800; }
.kpi-lbl { font-size: 0.78rem; color: var(--muted); }
.section-title { margin: 28px 0 12px; font-size: 1.2rem; display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 8px; }
.section-note { font-size: 0.82rem; color: var(--muted); font-weight: 400; }
.charts-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 16px; }
.chart-panel {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 14px;
  overflow-x: auto;
}
.chart-panel svg { width: 100%; height: auto; display: block; }
html[data-theme="light"] .svg-dark { display: none; }
html[data-theme="dark"] .svg-light { display: none; }
.suite-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(290px, 1fr)); gap: 14px; }
.suite-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 14px 16px;
}
.suite-card h3 { margin: 8px 0 6px; font-size: 0.98rem; }
.suite-desc { margin: 0 0 10px; color: var(--muted); font-size: 0.84rem; }
.suite-card-head, .suite-foot { display: flex; justify-content: space-between; align-items: center; gap: 8px; font-size: 0.76rem; color: var(--muted); }
.suite-range { font-weight: 700; color: var(--text); }
.suite-spark { margin: 8px 0 10px; }
.controls {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 16px;
  margin: 24px 0 16px;
  display: flex;
  flex-direction: column;
  gap: 12px;
}
.search-row { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
.search-input {
  flex: 1 1 280px;
  background: var(--code-bg);
  color: var(--text);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 10px 14px;
  font-size: 0.94rem;
}
.action-btn, .filter-btn {
  background: var(--surface-2);
  color: var(--text);
  border: 1px solid var(--border);
  border-radius: 999px;
  padding: 6px 13px;
  font-size: 0.82rem;
  font-weight: 600;
  cursor: pointer;
}
.filter-btn.active { background: var(--accent); color: #08111f; border-color: var(--accent); }
.filter-bar { display: flex; flex-wrap: wrap; gap: 8px; }
.count-readout { font-size: 0.85rem; color: var(--muted); font-weight: 600; }
.modules-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(380px, 1fr)); gap: 14px; }
.module-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 14px 16px;
  display: flex;
  flex-direction: column;
  gap: 10px;
}
.module-card.hidden { display: none; }
.card-top { display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; }
.id-group, .status-group { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
.short-id { font-weight: 800; font-size: 0.88rem; color: var(--accent); }
.idea-num, .cat-badge {
  font-size: 0.72rem;
  padding: 2px 7px;
  border-radius: 6px;
  background: var(--surface-2);
  border: 1px solid var(--border);
  color: var(--muted);
}
.mode-pill {
  font-size: 0.68rem;
  font-weight: 700;
  padding: 2px 7px;
  border-radius: 6px;
  background: rgba(245, 158, 11, 0.14);
  color: var(--warn);
}
.status-pill {
  font-size: 0.68rem;
  font-weight: 700;
  padding: 2px 7px;
  border-radius: 6px;
  background: rgba(34, 197, 94, 0.15);
  color: var(--ok);
}
.mod-title { margin: 0; font-size: 1rem; }
.mod-summary { margin: 0; color: var(--muted); font-size: 0.84rem; }
.metric-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 6px; }
.metric-chip {
  background: var(--surface-2);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 6px 8px;
  display: flex;
  flex-direction: column;
}
.metric-k { font-size: 0.69rem; color: var(--muted); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.metric-v { font-size: 0.84rem; font-weight: 700; font-family: ui-monospace, monospace; }
.provenance-row {
  display: flex;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 8px;
  font-size: 0.74rem;
  color: var(--muted);
  border-top: 1px solid var(--border);
  padding-top: 8px;
}
.output-details summary { cursor: pointer; font-size: 0.8rem; font-weight: 600; color: var(--accent); }
.leaf-meta { margin: 8px 0; font-size: 0.74rem; color: var(--muted); word-break: break-all; display: grid; gap: 3px; }
.json-pre {
  margin: 8px 0 0;
  padding: 10px;
  border-radius: 8px;
  background: var(--code-bg);
  border: 1px solid var(--border);
  font-size: 0.74rem;
  max-height: 280px;
  overflow: auto;
}
.eco-panel {
  margin-top: 28px;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 18px 20px;
}
.eco-meta { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 10px; margin-bottom: 14px; font-size: 0.82rem; }
.eco-table { width: 100%; border-collapse: collapse; font-size: 0.82rem; }
.eco-table th, .eco-table td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); }
.peer-badge { padding: 2px 8px; border-radius: 999px; font-size: 0.72rem; font-weight: 700; }
.peer-could_not_look { background: rgba(148, 163, 184, 0.2); color: var(--muted); }
.peer-discovered { background: rgba(34, 197, 94, 0.2); color: var(--ok); }
.peer-rejected { background: rgba(239, 68, 68, 0.2); color: #ef4444; }
footer { margin-top: 32px; font-size: 0.78rem; color: var(--muted); text-align: center; }
@media (max-width: 560px) {
  .charts-grid, .modules-grid { grid-template-columns: 1fr; }
}
""".strip()

    js = """
(function () {
  "use strict";
  var root = document.documentElement;
  var themeBtn = document.getElementById("theme-toggle");
  var searchInput = document.getElementById("search-input");
  var filterBtns = Array.prototype.slice.call(document.querySelectorAll(".filter-btn"));
  var cards = Array.prototype.slice.call(document.querySelectorAll(".module-card"));
  var countEl = document.getElementById("visible-count");
  var expandBtn = document.getElementById("btn-expand-all");
  var collapseBtn = document.getElementById("btn-collapse-all");
  var resetBtn = document.getElementById("btn-reset-filters");
  var activeSuite = "all";

  function syncThemeLabel() {
    var current = root.getAttribute("data-theme") || "dark";
    themeBtn.textContent = current === "dark" ? "Switch to Light Mode" : "Switch to Dark Mode";
    themeBtn.setAttribute("aria-pressed", current === "light" ? "true" : "false");
  }

  themeBtn.addEventListener("click", function () {
    var next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
    root.setAttribute("data-theme", next);
    syncThemeLabel();
  });

  function applyFilters() {
    var query = (searchInput.value || "").trim().toLowerCase();
    var visible = 0;
    for (var i = 0; i < cards.length; i++) {
      var card = cards[i];
      var suite = card.getAttribute("data-suite") || "";
      var corpus = card.getAttribute("data-search") || "";
      var suiteMatch = activeSuite === "all" || suite === activeSuite;
      var queryMatch = !query || corpus.indexOf(query) !== -1;
      if (suiteMatch && queryMatch) {
        card.classList.remove("hidden");
        visible += 1;
      } else {
        card.classList.add("hidden");
      }
    }
    countEl.textContent = "Showing " + visible + " / " + cards.length + " verified modules";
  }

  for (var j = 0; j < filterBtns.length; j++) {
    filterBtns[j].addEventListener("click", function (ev) {
      var btn = ev.currentTarget;
      activeSuite = btn.getAttribute("data-suite") || "all";
      for (var k = 0; k < filterBtns.length; k++) {
        filterBtns[k].classList.toggle("active", filterBtns[k] === btn);
      }
      applyFilters();
    });
  }

  searchInput.addEventListener("input", applyFilters);

  expandBtn.addEventListener("click", function () {
    for (var i = 0; i < cards.length; i++) {
      if (!cards[i].classList.contains("hidden")) {
        var det = cards[i].querySelector("details");
        if (det) { det.open = true; }
      }
    }
  });

  collapseBtn.addEventListener("click", function () {
    for (var i = 0; i < cards.length; i++) {
      var det = cards[i].querySelector("details");
      if (det) { det.open = false; }
    }
  });

  resetBtn.addEventListener("click", function () {
    activeSuite = "all";
    searchInput.value = "";
    for (var k = 0; k < filterBtns.length; k++) {
      filterBtns[k].classList.toggle("active", filterBtns[k].getAttribute("data-suite") === "all");
    }
    applyFilters();
  });

  syncThemeLabel();
  applyFilters();
})();
""".strip()

    script_sha256 = base64.b64encode(hashlib.sha256(js.encode("utf-8")).digest()).decode("ascii")
    csp_policy = (
        f"default-src 'none'; style-src 'unsafe-inline'; script-src 'sha256-{script_sha256}'; "
        "img-src data:; base-uri 'none'; form-action 'none'"
    )
    theme_btn_label = "Switch to Dark Mode" if theme == "light" else "Switch to Light Mode"
    theme_btn_pressed = "true" if theme == "light" else "false"

    doc = "\n".join(
        [
            "<!DOCTYPE html>",
            f'<html lang="en" data-theme="{_esc(theme)}">',
            "<head>",
            '<meta charset="utf-8">',
            '<meta name="viewport" content="width=device-width, initial-scale=1">',
            f'<meta http-equiv="Content-Security-Policy" content="{csp_policy}">',
            "<title>Boylenet Christmas Frontier Explorer — 50 Verified Modules</title>",
            f"<style>{css}</style>",
            "</head>",
            "<body>",
            '<div class="wrap">',
            '<header class="hero">',
            '<div class="hero-top">',
            "<div>",
            '<div class="eyebrow-row">',
            '<span class="safety-banner">OFFLINE_ANALYTICAL / SIMULATION_ONLY — ZERO LIVE HOST MUTATIONS</span>',
            f'<span class="verified-banner">{succeeded}/{total_modules} VERIFIED MODULES</span>',
            "</div>",
            "<h1>Boylenet Christmas Frontier Explorer</h1>",
            '<p class="hero-sub">Self-contained, zero-network, pure-stdlib catalog of all 50 Boylenet Frontier analytical &amp; simulation modules (f01-f50), sealed with RFC 6962 SHA-256 Merkle provenance and rendered with f48 pure-SVG charts.</p>',
            "</div>",
            f'<button type="button" id="theme-toggle" class="theme-btn" aria-pressed="{theme_btn_pressed}">{theme_btn_label}</button>',
            "</div>",
            '<div class="merkle-box" id="merkle-root-badge">',
            "<div>",
            f'<span class="merkle-label">Aggregate RFC 6962 Merkle Root ({_esc(merkle_engine)})</span>',
            f'<code class="merkle-hash">{_esc(merkle_root)}</code>',
            "</div>",
            f'<span class="verified-banner">{proofs_verified}/{total_modules} Inclusion Proofs Valid</span>',
            "</div>",
            '<div class="kpi-row">',
            f'<div class="kpi"><div class="kpi-val">{succeeded}/{total_modules}</div><div class="kpi-lbl">Verified Modules (f01-f50)</div></div>',
            f'<div class="kpi"><div class="kpi-val">{len(suite_summary)}</div><div class="kpi-lbl">Registered Suites + Core</div></div>',
            f'<div class="kpi"><div class="kpi-val">{total_output_bytes:,} B</div><div class="kpi-lbl">Canonical JSON Output</div></div>',
            '<div class="kpi"><div class="kpi-val">0 Deps</div><div class="kpi-lbl">Pure Python Stdlib Runtime</div></div>',
            '<div class="kpi"><div class="kpi-val">0 Network</div><div class="kpi-lbl">CSP default-src &#x27;none&#x27;</div></div>',
            "</div>",
            "</header>",
            "<main>",
            '<h2 class="section-title">Embedded Telemetry &amp; Verification Charts <span class="section-note">Rendered offline by f48_svg_telemetry_chart_engine (dual dark/light SVG)</span></h2>',
            '<section class="charts-grid">',
            f'<div class="chart-panel"><div class="svg-dark">{hero_charts["line_dark"]}</div><div class="svg-light">{hero_charts["line_light"]}</div></div>',
            f'<div class="chart-panel"><div class="svg-dark">{hero_charts["gantt_dark"]}</div><div class="svg-light">{hero_charts["gantt_light"]}</div></div>',
            "</section>",
            '<h2 class="section-title">Frontier Suite Architecture <span class="section-note">Sparklines reflect deterministic canonical JSON byte footprint per module</span></h2>',
            f'<section class="suite-grid">{"".join(suite_cards_html)}</section>',
            '<section class="controls" aria-label="Module filters">',
            '<div class="search-row">',
            '<input type="search" id="search-input" class="search-input" placeholder="Filter 50 modules by ID (f01-f50), suite, category, or keyword...">',
            '<button type="button" id="btn-expand-all" class="action-btn">Expand Visible</button>',
            '<button type="button" id="btn-collapse-all" class="action-btn">Collapse All</button>',
            '<button type="button" id="btn-reset-filters" class="action-btn">Reset Filters</button>',
            "</div>",
            f'<div class="filter-bar">{"".join(filter_buttons_html)}</div>',
            f'<div id="visible-count" class="count-readout">Showing {total_modules} / {total_modules} verified modules</div>',
            "</section>",
            f'<section class="modules-grid" id="modules-grid">{"".join(module_cards_html)}</section>',
            '<section class="eco-panel" id="ecosystem-bridge-panel">',
            '<h2 class="section-title">Optional Ecosystem Bridge Provenance <span class="section-note">Zero required peers — absent siblings resolve honestly to COULD_NOT_LOOK</span></h2>',
            '<div class="eco-meta">',
            f'<div><strong>Capability Schema:</strong> <code>{_esc(eco_cap["schema_version"])}</code> ({_esc(eco_cap["execution_mode"])})</div>',
            f'<div><strong>Receipt Schema:</strong> <code>{_esc(eco_receipt["schema_version"])}</code> ({_esc(eco_receipt["status"])})</div>',
            f'<div><strong>Receipt SHA-256:</strong> <code>{_esc(eco_receipt["payload_sha256"][:24])}...</code></div>',
            f'<div><strong>Optional Runtime:</strong> <code>{_esc(eco_runtime["package"])}</code> &rarr; <strong>{_esc(eco_runtime["status"])}</strong></div>',
            "</div>",
            '<table class="eco-table">',
            "<thead><tr><th>Peer Project</th><th>Discovery Status</th><th>Source</th><th>Reason</th></tr></thead>",
            f"<tbody>{peer_rows_html}</tbody>",
            "</table>",
            "</section>",
            "</main>",
            "<footer>",
            "Boylenet Frontier (f01-f50) &middot; OFFLINE_ANALYTICAL / SIMULATION_ONLY &middot; Synthetic URL schemes in output previews are defanged to uphold strict zero-URL offline HTML invariants while SHA-256 digests and the RFC 6962 Merkle root seal exact canonical outputs.",
            "</footer>",
            "</div>",
            f"<script>{js}</script>",
            "</body>",
            "</html>",
            "",
        ]
    )

    verification = verify_html_document(doc)
    if not verification["valid"]:
        raise HtmlExplorerError(f"Generated HTML failed safety/integrity gate: {verification}")
    return doc


def write_explorer_html(
    output_path: str | Path,
    manifest: Mapping[str, Any] | None = None,
    ecosystem_bundle: Mapping[str, Any] | None = None,
    *,
    default_theme: str = "dark",
) -> dict[str, Any]:
    """Render and write the Boylenet Christmas Frontier HTML Explorer to `output_path`."""
    data = catalog.run_all_50(include_outputs=True) if manifest is None else manifest
    eco = (
        ecosystem_bridge.emit_ecosystem_bundle(data)
        if ecosystem_bundle is None
        else ecosystem_bundle
    )
    html_text = render_explorer_html(data, eco, default_theme=default_theme)
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(html_text, encoding="utf-8")
    encoded = html_text.encode("utf-8")
    return {
        "output_path": str(target),
        "bytes_written": len(encoded),
        "html_sha256": catalog.sha256_hex(encoded),
        "merkle_root": data["merkle_root"],
        "total_modules": data["total_modules"],
        "verification": verify_html_document(html_text),
    }
