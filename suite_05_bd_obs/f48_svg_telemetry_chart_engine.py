"""f48: Pure-stdlib zero-network SVG telemetry chart engine.

Generates strictly XML-escaped, self-contained vector charts with zero external
dependencies or network fetches:
  - Multi-series thermal/power line plots with Heckbert nice ticks, shaded threshold
    bands, dashed reference lines, optional area fills, and legends
  - CI/pipeline Gantt timelines grouped by lane with status coloring and makespan line
  - Compact embeddable inline sparklines with peak & latest-point markers
  - Strict XML/attribute/color sanitization + ElementTree well-formedness verifier.
"""

from __future__ import annotations

import hashlib
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal
from xml.sax.saxutils import escape as _sax_escape

MODULE_META: dict[str, str] = {
    "id": "f48_svg_telemetry_chart_engine",
    "name": "Pure-Stdlib SVG Telemetry Chart Engine",
    "category": "observatory_visualization",
    "summary": (
        "Zero-network pure-stdlib SVG renderer for multi-series thermal/power plots, "
        "threshold bands, CI Gantt timelines, and inline sparklines with strict XML escaping."
    ),
    "status": "VERIFIED",
}

ThemeName = Literal["dark", "light"]
GanttStatus = Literal["pass", "fail", "running", "skipped", "cached"]

_XML_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_SAFE_HEX_RE = re.compile(r"^#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})$")
_SAFE_NAMED_COLOR_RE = re.compile(r"^[a-zA-Z]{3,20}$")

THEMES: dict[str, dict[str, str]] = {
    "dark": {
        "bg": "#0f172a",
        "panel": "#111c33",
        "grid": "#24344d",
        "axis": "#64748b",
        "text": "#e2e8f0",
        "muted": "#94a3b8",
        "border": "#334155",
    },
    "light": {
        "bg": "#ffffff",
        "panel": "#f8fafc",
        "grid": "#e2e8f0",
        "axis": "#475569",
        "text": "#0f172a",
        "muted": "#64748b",
        "border": "#cbd5e1",
    },
}

GANTT_STATUS_COLORS: dict[str, str] = {
    "pass": "#22c55e",
    "fail": "#ef4444",
    "running": "#3b82f6",
    "skipped": "#94a3b8",
    "cached": "#a855f7",
}

DEFAULT_PALETTE: tuple[str, ...] = (
    "#38bdf8",
    "#f97316",
    "#22c55e",
    "#e879f9",
    "#facc15",
    "#fb7185",
)


def xml_escape(text: str) -> str:
    """Strip illegal XML 1.0 control chars and escape &, <, >, quotes, and apostrophes."""
    cleaned = _XML_CTRL_RE.sub("", str(text))
    return _sax_escape(cleaned, {'"': "&quot;", "'": "&#x27;"})


def safe_color(color: str, fallback: str = "#38bdf8") -> str:
    """Validate a CSS color literal against injection characters."""
    c = str(color).strip()
    if _SAFE_HEX_RE.match(c) or _SAFE_NAMED_COLOR_RE.match(c):
        return c
    return fallback


def _finite(val: float, name: str = "value") -> float:
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {val!r}")
    return f


def _fmt_num(val: float) -> str:
    if abs(val) >= 1000 or (0 < abs(val) < 0.01):
        return f"{val:.2g}"
    if abs(val - round(val)) < 1e-6:
        return str(round(val))
    return f"{val:.2f}".rstrip("0").rstrip(".")


def compute_nice_ticks(
    vmin: float, vmax: float, target_ticks: int = 5
) -> tuple[float, float, list[float]]:
    """Heckbert nice-number axis range and tick generator."""
    lo = _finite(vmin, "vmin")
    hi = _finite(vmax, "vmax")
    if lo > hi:
        lo, hi = hi, lo
    if hi - lo < 1e-9:
        pad = max(1.0, abs(lo) * 0.1)
        lo -= pad
        hi += pad

    span = hi - lo
    raw_step = span / max(2, target_ticks - 1)
    mag = 10.0 ** math.floor(math.log10(raw_step))
    norm = raw_step / mag
    if norm <= 1.5:
        nice_step = 1.0 * mag
    elif norm <= 3.0:
        nice_step = 2.0 * mag
    elif norm <= 7.0:
        nice_step = 5.0 * mag
    else:
        nice_step = 10.0 * mag

    nice_min = math.floor(lo / nice_step) * nice_step
    nice_max = math.ceil(hi / nice_step) * nice_step
    ticks: list[float] = []
    cur = nice_min
    guard = 0
    while cur <= nice_max + (nice_step * 1e-6) and guard < 64:
        ticks.append(round(cur, 9))
        cur += nice_step
        guard += 1
    return nice_min, nice_max, ticks


@dataclass(frozen=True)
class SeriesSpec:
    name: str
    points: tuple[tuple[float, float], ...]
    color: str = "#38bdf8"
    stroke_width: float = 2.0
    show_markers: bool = False
    area_opacity: float = 0.0


@dataclass(frozen=True)
class ThresholdBand:
    label: str
    y_min: float
    y_max: float
    color: str = "#f59e0b"
    opacity: float = 0.14


@dataclass(frozen=True)
class ReferenceLine:
    label: str
    y_value: float
    color: str = "#ef4444"
    dashed: bool = True


@dataclass(frozen=True)
class GanttTask:
    task_id: str
    lane: str
    label: str
    start_s: float
    duration_s: float
    status: GanttStatus = "pass"


def render_multi_series_line_chart(
    series_list: Sequence[SeriesSpec],
    *,
    title: str = "Telemetry Time Series",
    subtitle: str = "",
    x_label: str = "Elapsed (s)",
    y_label: str = "Value",
    width: int = 760,
    height: int = 380,
    threshold_bands: Sequence[ThresholdBand] = (),
    reference_lines: Sequence[ReferenceLine] = (),
    theme: ThemeName = "dark",
) -> str:
    """Render a multi-series telemetry line chart with threshold bands into pure SVG."""
    if not series_list or not any(s.points for s in series_list):
        raise ValueError("At least one non-empty SeriesSpec is required")
    if width < 240 or height < 160:
        raise ValueError("Chart dimensions must be >= 240x160")

    pal = THEMES[theme]
    margin_left = 68.0
    margin_right = 24.0
    margin_top = 56.0 if subtitle else 44.0
    margin_bottom = 66.0
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom

    all_x: list[float] = []
    all_y: list[float] = []
    for s in series_list:
        for x, y in s.points:
            all_x.append(_finite(x, "x"))
            all_y.append(_finite(y, "y"))
    for band in threshold_bands:
        all_y.extend([_finite(band.y_min, "band.y_min"), _finite(band.y_max, "band.y_max")])
    for ref in reference_lines:
        all_y.append(_finite(ref.y_value, "ref.y_value"))

    x_min, x_max, x_ticks = compute_nice_ticks(min(all_x), max(all_x), target_ticks=6)
    y_min, y_max, y_ticks = compute_nice_ticks(min(all_y), max(all_y), target_ticks=6)

    def sx(x: float) -> float:
        return margin_left + ((x - x_min) / max(1e-9, x_max - x_min)) * plot_w

    def sy(y: float) -> float:
        return margin_top + plot_h - ((y - y_min) / max(1e-9, y_max - y_min)) * plot_h

    parts: list[str] = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
            f'width="{width}" height="{height}" role="img">'
        ),
        f"<title>{xml_escape(title)}</title>",
        "<defs>",
        (
            f'<clipPath id="plot-clip"><rect x="{margin_left:.1f}" y="{margin_top:.1f}" '
            f'width="{plot_w:.1f}" height="{plot_h:.1f}"/></clipPath>'
        ),
        "</defs>",
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="8" fill="{pal["bg"]}"/>',
        (
            f'<rect x="{margin_left:.1f}" y="{margin_top:.1f}" width="{plot_w:.1f}" '
            f'height="{plot_h:.1f}" fill="{pal["panel"]}" stroke="{pal["border"]}" stroke-width="1"/>'
        ),
        (
            f'<text x="{margin_left:.1f}" y="26" fill="{pal["text"]}" '
            f'font-family="monospace,sans-serif" font-size="15" font-weight="bold">'
            f"{xml_escape(title)}</text>"
        ),
    ]
    if subtitle:
        parts.append(
            f'<text x="{margin_left:.1f}" y="44" fill="{pal["muted"]}" '
            f'font-family="monospace,sans-serif" font-size="11">{xml_escape(subtitle)}</text>'
        )

    # Gridlines & tick labels
    for yt in y_ticks:
        py = sy(yt)
        parts.append(
            f'<line x1="{margin_left:.1f}" y1="{py:.1f}" x2="{margin_left + plot_w:.1f}" '
            f'y2="{py:.1f}" stroke="{pal["grid"]}" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{margin_left - 8:.1f}" y="{py + 4:.1f}" text-anchor="end" '
            f'fill="{pal["muted"]}" font-family="monospace,sans-serif" font-size="10">'
            f"{xml_escape(_fmt_num(yt))}</text>"
        )
    for xt in x_ticks:
        px = sx(xt)
        parts.append(
            f'<line x1="{px:.1f}" y1="{margin_top:.1f}" x2="{px:.1f}" '
            f'y2="{margin_top + plot_h:.1f}" stroke="{pal["grid"]}" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{px:.1f}" y="{margin_top + plot_h + 16:.1f}" text-anchor="middle" '
            f'fill="{pal["muted"]}" font-family="monospace,sans-serif" font-size="10">'
            f"{xml_escape(_fmt_num(xt))}</text>"
        )

    # Clipped plot area: threshold bands, reference lines, series paths
    parts.append('<g clip-path="url(#plot-clip)">')
    for band in threshold_bands:
        b_lo = max(y_min, min(band.y_min, band.y_max))
        b_hi = min(y_max, max(band.y_min, band.y_max))
        if b_hi > b_lo:
            y_top = sy(b_hi)
            b_h = sy(b_lo) - y_top
            col = safe_color(band.color, "#f59e0b")
            op = max(0.0, min(1.0, _finite(band.opacity, "band.opacity")))
            parts.append(
                f'<rect x="{margin_left:.1f}" y="{y_top:.1f}" width="{plot_w:.1f}" '
                f'height="{b_h:.1f}" fill="{col}" fill-opacity="{op:.2f}"/>'
            )
            parts.append(
                f'<text x="{margin_left + plot_w - 6:.1f}" y="{y_top + 13:.1f}" '
                f'text-anchor="end" fill="{col}" font-family="monospace,sans-serif" '
                f'font-size="10">{xml_escape(band.label)}</text>'
            )

    for ref in reference_lines:
        ry = sy(ref.y_value)
        col = safe_color(ref.color, "#ef4444")
        dash = ' stroke-dasharray="6,4"' if ref.dashed else ""
        parts.append(
            f'<line x1="{margin_left:.1f}" y1="{ry:.1f}" x2="{margin_left + plot_w:.1f}" '
            f'y2="{ry:.1f}" stroke="{col}" stroke-width="1.5"{dash}/>'
        )
        parts.append(
            f'<text x="{margin_left + 6:.1f}" y="{ry - 4:.1f}" fill="{col}" '
            f'font-family="monospace,sans-serif" font-size="10">'
            f"{xml_escape(ref.label)}</text>"
        )

    for idx, series in enumerate(series_list):
        if not series.points:
            continue
        col = safe_color(series.color, DEFAULT_PALETTE[idx % len(DEFAULT_PALETTE)])
        coords = [(sx(x), sy(y)) for x, y in series.points]
        d_line = " ".join(
            f"{'M' if i == 0 else 'L'}{px:.2f},{py:.2f}"
            for i, (px, py) in enumerate(coords)
        )
        if series.area_opacity > 0.0 and len(coords) >= 2:
            op = max(0.0, min(1.0, _finite(series.area_opacity, "area_opacity")))
            base_y = sy(y_min)
            d_area = f"{d_line} L{coords[-1][0]:.2f},{base_y:.2f} L{coords[0][0]:.2f},{base_y:.2f} Z"
            parts.append(f'<path d="{d_area}" fill="{col}" fill-opacity="{op:.2f}" stroke="none"/>')

        sw = max(0.5, _finite(series.stroke_width, "stroke_width"))
        parts.append(
            f'<path d="{d_line}" fill="none" stroke="{col}" '
            f'stroke-width="{sw:.2f}" stroke-linejoin="round" stroke-linecap="round"/>'
        )
        if series.show_markers:
            for px, py in coords:
                parts.append(f'<circle cx="{px:.2f}" cy="{py:.2f}" r="2.5" fill="{col}"/>')

    parts.append("</g>")

    # Axis labels
    parts.append(
        f'<text x="{margin_left + plot_w / 2:.1f}" y="{height - 32:.1f}" '
        f'text-anchor="middle" fill="{pal["text"]}" font-family="monospace,sans-serif" '
        f'font-size="11">{xml_escape(x_label)}</text>'
    )
    parts.append(
        f'<text x="16" y="{margin_top + plot_h / 2:.1f}" text-anchor="middle" '
        f'transform="rotate(-90 16 {margin_top + plot_h / 2:.1f})" fill="{pal["text"]}" '
        f'font-family="monospace,sans-serif" font-size="11">{xml_escape(y_label)}</text>'
    )

    # Bottom Legend
    lx = margin_left
    ly = height - 12.0
    for idx, series in enumerate(series_list):
        col = safe_color(series.color, DEFAULT_PALETTE[idx % len(DEFAULT_PALETTE)])
        parts.append(
            f'<rect x="{lx:.1f}" y="{ly - 8:.1f}" width="12" height="4" rx="2" fill="{col}"/>'
        )
        parts.append(
            f'<text x="{lx + 16:.1f}" y="{ly - 2:.1f}" fill="{pal["text"]}" '
            f'font-family="monospace,sans-serif" font-size="10">{xml_escape(series.name)}</text>'
        )
        lx += max(96.0, 28.0 + len(series.name) * 6.5)

    parts.append("</svg>")
    return "\n".join(parts)


def render_gantt_timeline(
    tasks: Sequence[GanttTask],
    *,
    title: str = "CI Pipeline Timeline",
    width: int = 760,
    row_height: int = 32,
    theme: ThemeName = "dark",
) -> str:
    """Render a multi-lane CI/pipeline Gantt chart with makespan line into pure SVG."""
    if not tasks:
        raise ValueError("At least one GanttTask is required")
    if width < 240:
        raise ValueError("Gantt chart width must be >= 240")
    if row_height <= 0:
        raise ValueError("Gantt chart row_height must be > 0")

    pal = THEMES[theme]
    lanes: list[str] = []
    for t in tasks:
        if t.lane not in lanes:
            lanes.append(t.lane)
        _finite(t.start_s, "start_s")
        _finite(t.duration_s, "duration_s")
        if t.start_s < 0 or t.duration_s < 0:
            raise ValueError("GanttTask start_s and duration_s must be non-negative")

    makespan = max(t.start_s + t.duration_s for t in tasks)
    x_min, x_max, x_ticks = compute_nice_ticks(0.0, max(1.0, makespan), target_ticks=6)

    margin_left = 136.0
    margin_right = 28.0
    margin_top = 48.0
    margin_bottom = 52.0
    plot_w = width - margin_left - margin_right
    plot_h = max(row_height, len(lanes) * row_height)
    height = int(margin_top + plot_h + margin_bottom)

    def sx(sec: float) -> float:
        return margin_left + ((sec - x_min) / max(1e-9, x_max - x_min)) * plot_w

    lane_idx = {lane: i for i, lane in enumerate(lanes)}
    parts: list[str] = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
            f'width="{width}" height="{height}" role="img">'
        ),
        f"<title>{xml_escape(title)}</title>",
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="8" fill="{pal["bg"]}"/>',
        (
            f'<rect x="{margin_left:.1f}" y="{margin_top:.1f}" width="{plot_w:.1f}" '
            f'height="{plot_h:.1f}" fill="{pal["panel"]}" stroke="{pal["border"]}" stroke-width="1"/>'
        ),
        (
            f'<text x="16" y="28" fill="{pal["text"]}" font-family="monospace,sans-serif" '
            f'font-size="15" font-weight="bold">{xml_escape(title)}</text>'
        ),
        (
            f'<text x="{width - margin_right:.1f}" y="28" text-anchor="end" '
            f'fill="{pal["muted"]}" font-family="monospace,sans-serif" font-size="11">'
            f"Makespan: {_fmt_num(makespan)}s</text>"
        ),
    ]

    # Vertical time gridlines
    for xt in x_ticks:
        px = sx(xt)
        parts.append(
            f'<line x1="{px:.1f}" y1="{margin_top:.1f}" x2="{px:.1f}" '
            f'y2="{margin_top + plot_h:.1f}" stroke="{pal["grid"]}" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{px:.1f}" y="{margin_top + plot_h + 16:.1f}" text-anchor="middle" '
            f'fill="{pal["muted"]}" font-family="monospace,sans-serif" font-size="10">'
            f"{xml_escape(_fmt_num(xt))}s</text>"
        )

    # Horizontal lane separators & lane labels
    for i, lane in enumerate(lanes):
        ry = margin_top + i * row_height
        if i > 0:
            parts.append(
                f'<line x1="{margin_left:.1f}" y1="{ry:.1f}" x2="{margin_left + plot_w:.1f}" '
                f'y2="{ry:.1f}" stroke="{pal["grid"]}" stroke-width="1"/>'
            )
        parts.append(
            f'<text x="{margin_left - 10:.1f}" y="{ry + row_height * 0.62:.1f}" '
            f'text-anchor="end" fill="{pal["text"]}" font-family="monospace,sans-serif" '
            f'font-size="11">{xml_escape(lane)}</text>'
        )

    # Task bars
    bar_pad = 5.0
    bar_h = max(10.0, row_height - 2 * bar_pad)
    for task in tasks:
        row = lane_idx[task.lane]
        bx = sx(task.start_s)
        bw = max(3.0, sx(task.start_s + task.duration_s) - bx)
        by = margin_top + row * row_height + bar_pad
        col = safe_color(GANTT_STATUS_COLORS.get(task.status, "#38bdf8"))
        parts.append(
            f'<g><title>{xml_escape(task.label)} ({xml_escape(task.status)}, '
            f"{_fmt_num(task.duration_s)}s)</title>"
            f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bar_h:.1f}" '
            f'rx="4" fill="{col}" fill-opacity="0.88"/>'
        )
        if bw >= 42.0:
            lbl = f"{task.label} ({_fmt_num(task.duration_s)}s)"
            parts.append(
                f'<text x="{bx + 6:.1f}" y="{by + bar_h * 0.68:.1f}" fill="#0f172a" '
                f'font-family="monospace,sans-serif" font-size="10" font-weight="bold">'
                f"{xml_escape(lbl[: max(6, int(bw / 6.5))])}</text>"
            )
        parts.append("</g>")

    # Makespan marker line
    mx = sx(makespan)
    parts.append(
        f'<line x1="{mx:.1f}" y1="{margin_top:.1f}" x2="{mx:.1f}" '
        f'y2="{margin_top + plot_h:.1f}" stroke="#facc15" stroke-width="1.5" '
        f'stroke-dasharray="4,3"/>'
    )

    # Status legend
    lx = margin_left
    ly = height - 14.0
    for status, col in GANTT_STATUS_COLORS.items():
        parts.append(f'<rect x="{lx:.1f}" y="{ly - 8:.1f}" width="10" height="8" rx="2" fill="{col}"/>')
        parts.append(
            f'<text x="{lx + 14:.1f}" y="{ly:.1f}" fill="{pal["muted"]}" '
            f'font-family="monospace,sans-serif" font-size="10">{xml_escape(status)}</text>'
        )
        lx += 78.0

    parts.append("</svg>")
    return "\n".join(parts)


def render_sparkline(
    values: Sequence[float],
    *,
    title: str = "Sparkline",
    width: int = 160,
    height: int = 36,
    color: str = "#38bdf8",
    threshold: float | None = None,
    threshold_color: str = "#ef4444",
    fill_opacity: float = 0.18,
) -> str:
    """Render a compact embeddable inline SVG sparkline with peak & latest markers."""
    if not values:
        raise ValueError("Sparkline requires at least one value")
    ys = [_finite(v, "sparkline_value") for v in values]
    pad = 4.0
    w = max(40, int(width))
    h = max(16, int(height))

    vmin = min(ys)
    vmax = max(ys)
    if threshold is not None:
        t_val = _finite(threshold, "threshold")
        vmin = min(vmin, t_val)
        vmax = max(vmax, t_val)
    if vmax - vmin < 1e-9:
        vmin -= 1.0
        vmax += 1.0

    n = len(ys)

    def sx(idx: int) -> float:
        if n == 1:
            return w / 2.0
        return pad + (idx / (n - 1)) * (w - 2 * pad)

    def sy(val: float) -> float:
        return pad + (1.0 - ((val - vmin) / (vmax - vmin))) * (h - 2 * pad)

    col = safe_color(color, "#38bdf8")
    coords = [(sx(i), sy(y)) for i, y in enumerate(ys)]
    poly_pts = " ".join(f"{px:.2f},{py:.2f}" for px, py in coords)
    max_idx = max(range(n), key=lambda i: ys[i])

    parts = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
            f'width="{w}" height="{h}" role="img">'
        ),
        (
            f"<title>{xml_escape(title)} (min={_fmt_num(min(ys))}, max={_fmt_num(max(ys))}, "
            f"last={_fmt_num(ys[-1])})</title>"
        ),
    ]

    if threshold is not None:
        ty = sy(threshold)
        tcol = safe_color(threshold_color, "#ef4444")
        parts.append(
            f'<rect x="{pad:.1f}" y="{pad:.1f}" width="{w - 2 * pad:.1f}" '
            f'height="{max(0.0, ty - pad):.1f}" fill="{tcol}" fill-opacity="0.12"/>'
        )
        parts.append(
            f'<line x1="{pad:.1f}" y1="{ty:.1f}" x2="{w - pad:.1f}" y2="{ty:.1f}" '
            f'stroke="{tcol}" stroke-width="1" stroke-dasharray="3,2"/>'
        )

    if len(coords) >= 2 and fill_opacity > 0.0:
        op = max(0.0, min(1.0, _finite(fill_opacity, "fill_opacity")))
        area_pts = f"{poly_pts} {coords[-1][0]:.2f},{h - pad:.2f} {coords[0][0]:.2f},{h - pad:.2f}"
        parts.append(f'<polygon points="{area_pts}" fill="{col}" fill-opacity="{op:.2f}"/>')

    parts.append(
        f'<polyline points="{poly_pts}" fill="none" stroke="{col}" '
        f'stroke-width="1.6" stroke-linejoin="round" stroke-linecap="round"/>'
    )
    # Peak marker (amber) & latest marker (line color)
    parts.append(
        f'<circle cx="{coords[max_idx][0]:.2f}" cy="{coords[max_idx][1]:.2f}" '
        f'r="2.4" fill="#f59e0b"/>'
    )
    parts.append(
        f'<circle cx="{coords[-1][0]:.2f}" cy="{coords[-1][1]:.2f}" r="2.2" fill="{col}"/>'
    )
    parts.append("</svg>")
    return "\n".join(parts)


_FORBIDDEN_SVG_TAGS: frozenset[str] = frozenset(
    {
        "script",
        "foreignobject",
        "iframe",
        "object",
        "embed",
        "applet",
        "animate",
        "set",
        "animatetransform",
        "animatemotion",
    }
)


def verify_svg_wellformed(svg_text: str) -> dict[str, Any]:
    """Parse SVG with ElementTree and verify well-formed XML + zero active script/XSS payloads."""
    root = ET.fromstring(svg_text)
    tag_local = root.tag.split("}", 1)[-1]
    elem_count = 0
    has_script = False
    has_forbidden_element = False
    has_event_attr = False
    has_unsafe_uri = False
    for elem in root.iter():
        elem_count += 1
        local = elem.tag.split("}", 1)[-1].lower()
        if local == "script":
            has_script = True
        if local in _FORBIDDEN_SVG_TAGS:
            has_forbidden_element = True
        for attr, val in elem.attrib.items():
            attr_local = attr.split("}", 1)[-1].lower()
            if attr_local.startswith("on"):
                has_event_attr = True
            val_low = (val or "").strip().lower()
            if (
                "javascript:" in val_low
                or "vbscript:" in val_low
                or val_low.startswith("data:text/html")
            ):
                has_unsafe_uri = True

    return {
        "well_formed_xml": tag_local == "svg",
        "root_tag": tag_local,
        "element_count": elem_count,
        "has_script_element": has_script,
        "has_forbidden_element": has_forbidden_element,
        "has_event_attribute": has_event_attr,
        "has_unsafe_uri": has_unsafe_uri,
        "safe_static_svg": (
            tag_local == "svg"
            and not has_script
            and not has_forbidden_element
            and not has_event_attr
            and not has_unsafe_uri
        ),
    }


def run_demo() -> dict[str, Any]:
    """Generate deterministic multi-series line, CI Gantt, sparkline, and XSS-escape test SVGs."""
    cpu_pts = tuple(
        (float(t * 5), round(58.0 + 11.0 * math.sin(t / 4.0) + (24.0 if t == 14 else 0.0), 2))
        for t in range(25)
    )
    gpu_pts = tuple(
        (float(t * 5), round(52.0 + 9.0 * math.cos(t / 5.0) + (18.0 if t == 14 else 0.0), 2))
        for t in range(25)
    )
    line_svg = render_multi_series_line_chart(
        [
            SeriesSpec("CPU Pkg (C)", cpu_pts, color="#38bdf8", area_opacity=0.12),
            SeriesSpec("GPU Core (C)", gpu_pts, color="#f97316", show_markers=True),
        ],
        title="Chassis Thermal Profile & Threshold Bands",
        subtitle="Offline Synthetic Telemetry (120s window)",
        x_label="Time (s)",
        y_label="Temperature (C)",
        threshold_bands=[
            ThresholdBand("WARN 75-85C", 75.0, 85.0, color="#f59e0b", opacity=0.14),
            ThresholdBand("CRIT 85-100C", 85.0, 100.0, color="#ef4444", opacity=0.16),
        ],
        reference_lines=[ReferenceLine("Tj_target 85C", 85.0, color="#ef4444")],
    )

    gantt_svg = render_gantt_timeline(
        [
            GanttTask("t1", "lint", "ruff check", 0.0, 2.4, "pass"),
            GanttTask("t2", "typecheck", "mypy strict", 0.0, 6.2, "cached"),
            GanttTask("t3", "unit", "pytest suite_05", 2.4, 8.8, "pass"),
            GanttTask("t4", "forensics", "wal+fts5 gate", 2.4, 5.1, "pass"),
            GanttTask("t5", "merkle", "wacz proof", 7.5, 4.9, "pass"),
            GanttTask("t6", "packaging", "receipt seal", 12.4, 2.6, "pass"),
        ],
        title="Boylenet CI Verification Timeline",
    )

    spark_svg = render_sparkline(
        [48.2, 51.0, 54.6, 60.1, 88.4, 62.0, 57.3, 55.8, 56.2],
        title="Rack Power Spike",
        threshold=80.0,
    )

    # Hostile XML/XSS escaping control
    hostile_title = '<script>alert("xss")</script> & \'quoted\' > test'
    escaped_svg = render_sparkline([10.0, 20.0, 15.0], title=hostile_title)

    line_check = verify_svg_wellformed(line_svg)
    gantt_check = verify_svg_wellformed(gantt_svg)
    spark_check = verify_svg_wellformed(spark_svg)
    escaped_check = verify_svg_wellformed(escaped_svg)

    return {
        "module_id": MODULE_META["id"],
        "mode": "OFFLINE_SIMULATION",
        "offline": True,
        "status": MODULE_META["status"],
        "line_chart": {
            "bytes": len(line_svg.encode("utf-8")),
            "sha256": hashlib.sha256(line_svg.encode("utf-8")).hexdigest()[:16],
            **line_check,
        },
        "gantt_timeline": {
            "bytes": len(gantt_svg.encode("utf-8")),
            "sha256": hashlib.sha256(gantt_svg.encode("utf-8")).hexdigest()[:16],
            **gantt_check,
        },
        "sparkline": {
            "bytes": len(spark_svg.encode("utf-8")),
            "sha256": hashlib.sha256(spark_svg.encode("utf-8")).hexdigest()[:16],
            **spark_check,
        },
        "xss_escape_control": {
            **escaped_check,
            "raw_script_tag_absent": "<script>" not in escaped_svg,
            "escaped_script_present": "&lt;script&gt;" in escaped_svg,
        },
    }
