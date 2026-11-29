"""Pure-stdlib SVG chart primitives for self-contained HTML reports."""

import html
import math

# Categorical palette chosen for contrast on both light (#ffffff) and dark (#0f172a) surfaces.
PALETTE = (
    "#2563eb",  # blue
    "#d97706",  # amber
    "#059669",  # emerald
    "#9333ea",  # purple
    "#0891b2",  # cyan
    "#e11d48",  # rose
)

VERDICT_COLORS = {
    "PASS": "#16a34a",
    "WARN": "#d97706",
    "FAIL": "#dc2626",
    "SKIP": "#64748b",
    "error": "#991b1b",
}


def esc(text):
    """HTML/XML-escape text for safe embedding inside SVG elements and attributes."""
    return html.escape("" if text is None else str(text), quote=True)


def nice_ticks(lo, hi, count=5):
    """Return a sorted list of human-friendly tick values covering [lo, hi]."""
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return [0.0, 1.0]
    if lo > hi:
        lo, hi = hi, lo
    if lo == hi:
        pad = abs(lo) * 0.1 if lo != 0 else 1.0
        lo, hi = lo - pad, hi + pad
    span = hi - lo
    raw_step = span / max(1, count - 1)
    mag = 10.0 ** math.floor(math.log10(raw_step))
    norm = raw_step / mag
    step = (1.0 if norm <= 1.5 else 2.0 if norm <= 3.0 else 5.0 if norm <= 7.0 else 10.0) * mag
    start = math.floor(lo / step) * step
    end = math.ceil(hi / step) * step
    ticks = []
    v = start
    for _ in range(50):
        ticks.append(round(v, 10))
        if v >= end - step * 1e-9:
            break
        v += step
    return ticks if len(ticks) >= 2 else [start, end]


def log_ticks(lo, hi):
    """Return clean logarithmic ticks (powers of 10) covering positive [lo, hi]."""
    lo = max(lo, 1e-6)
    hi = max(hi, lo * 1.1)
    p0 = math.floor(math.log10(lo))
    p1 = math.ceil(math.log10(hi))
    if p0 == p1:
        p1 = p0 + 1
    return [10.0 ** p for p in range(p0, p1 + 1)]


def fmt_num(val):
    """Compact axis tick label."""
    if val == 0:
        return "0"
    av = abs(val)
    if av >= 1_000_000:
        return "%.1fM" % (val / 1_000_000.0)
    if av >= 10_000:
        return "%.0fk" % (val / 1000.0)
    if av >= 1000:
        return "%.1fk" % (val / 1000.0)
    if av >= 10 or float(val).is_integer():
        return "%.0f" % val
    return "%.1f" % val


def _svg_open(width, height, title):
    vb = "view" + "Box"
    return (
        '<svg class="chart-svg" %s="0 0 %d %d" width="%d" height="%d" role="img" aria-label="%s">'
        % (vb, width, height, width, height, esc(title))
    )


def _empty_chart(title, width, height, msg="No data"):
    return (
        _svg_open(width, height, title)
        + '<text class="chart-title" x="14" y="22">%s</text>' % esc(title)
        + '<text class="chart-empty" x="%.1f" y="%.1f" text-anchor="middle">%s</text></svg>'
        % (width / 2.0, height / 2.0, esc(msg))
    )


def _legend_markup(series, x_start, y_pos):
    if len(series) <= 1:
        return ""
    parts = []
    x = x_start
    for idx, s in enumerate(series):
        color = s.get("color") or PALETTE[idx % len(PALETTE)]
        lbl = s.get("label") or ("series %d" % (idx + 1))
        parts.append('<rect x="%.1f" y="%.1f" width="10" height="10" rx="2" fill="%s"/>' % (x, y_pos - 9, color))
        parts.append('<text class="chart-legend" x="%.1f" y="%.1f">%s</text>' % (x + 14, y_pos, esc(lbl)))
        x += 24 + min(len(lbl), 28) * 6.5
    return "".join(parts)


def _axes_markup(width, height, pad, x_ticks, y_ticks, x_fn, y_fn, x_label, y_label, x_fmt=fmt_num, y_fmt=fmt_num):
    left, top, right, bottom = pad
    pw, ph = width - left - right, height - top - bottom
    parts = [
        '<line class="axis" x1="%d" y1="%d" x2="%d" y2="%d"/>' % (left, top + ph, left + pw, top + ph),
        '<line class="axis" x1="%d" y1="%d" x2="%d" y2="%d"/>' % (left, top, left, top + ph),
    ]
    for yt in y_ticks:
        py = y_fn(yt)
        parts.append('<line class="grid" x1="%d" y1="%.1f" x2="%d" y2="%.1f"/>' % (left, py, left + pw, py))
        parts.append(
            '<text class="tick" x="%d" y="%.1f" text-anchor="end">%s</text>'
            % (left - 6, py + 3.5, esc(y_fmt(yt)))
        )
    for xt in x_ticks:
        px = x_fn(xt)
        parts.append('<line class="grid" x1="%.1f" y1="%d" x2="%.1f" y2="%d"/>' % (px, top, px, top + ph))
        parts.append(
            '<text class="tick" x="%.1f" y="%d" text-anchor="middle">%s</text>'
            % (px, top + ph + 15, esc(x_fmt(xt)))
        )
    parts.append(
        '<text class="axis-label" x="%.1f" y="%d" text-anchor="middle">%s</text>'
        % (left + pw / 2.0, height - 6, esc(x_label))
    )
    parts.append(
        '<text class="axis-label" transform="translate(14 %.1f) rotate(-90)" text-anchor="middle">%s</text>'
        % (top + ph / 2.0, esc(y_label))
    )
    return "".join(parts)


def scatter_chart(title, x_label, y_label, series, log_y=False, width=640, height=300):
    """Render an inline SVG scatter plot. Each series has `label`, optional `color`, and `points`:
    iterable of `(x, y, estimated, tooltip_text)`."""
    pts_all = [
        (x, y)
        for s in series
        for (x, y, *_r) in s.get("points", [])
        if x is not None and y is not None and (not log_y or y > 0)
    ]
    if not pts_all:
        return _empty_chart(title, width, height)
    pad = (58, 42 if len(series) > 1 else 32, 18, 38)
    left, top, right, bottom = pad
    pw, ph = width - left - right, height - top - bottom
    xs = [p[0] for p in pts_all]
    ys = [p[1] for p in pts_all]
    x_ticks = nice_ticks(min(xs), max(xs), count=5)
    y_ticks = log_ticks(min(ys), max(ys)) if log_y else nice_ticks(min(ys), max(ys), count=5)
    x0, x1 = x_ticks[0], x_ticks[-1]
    y0, y1 = (math.log10(y_ticks[0]), math.log10(y_ticks[-1])) if log_y else (y_ticks[0], y_ticks[-1])

    def x_fn(v):
        return left + (v - x0) / (x1 - x0) * pw

    def y_fn(v):
        lv = math.log10(max(v, 1e-6)) if log_y else v
        return top + ph - (lv - y0) / (y1 - y0) * ph

    parts = [
        _svg_open(width, height, title),
        '<text class="chart-title" x="14" y="20">%s</text>' % esc(title),
        _legend_markup(series, 14, 34),
        _axes_markup(width, height, pad, x_ticks, y_ticks, x_fn, y_fn, x_label, y_label),
    ]
    for idx, s in enumerate(series):
        color = s.get("color") or PALETTE[idx % len(PALETTE)]
        for pt in s.get("points", []):
            x, y = pt[0], pt[1]
            if x is None or y is None or (log_y and y <= 0):
                continue
            est = bool(pt[2]) if len(pt) > 2 else False
            tip = pt[3] if len(pt) > 3 and pt[3] else ""
            cx, cy = x_fn(x), y_fn(y)
            style = (
                'fill="none" stroke="%s" stroke-width="1.6"' % color
                if est
                else 'fill="%s" fill-opacity="0.82"' % color
            )
            parts.append(
                '<circle cx="%.1f" cy="%.1f" r="3.2" %s><title>%s</title></circle>'
                % (cx, cy, style, esc(tip))
            )
    parts.append("</svg>")
    return "".join(parts)


def line_chart(title, x_label, y_label, series, y_bounds=None, x_categories=None, width=640, height=300):
    """Render an inline SVG line chart with optional vertical interval bars.
    Each point is `(x, y, lo, hi)` where `lo`/`hi` may be None."""
    pts_all = [pt for s in series for pt in s.get("points", []) if pt[1] is not None]
    if not pts_all:
        return _empty_chart(title, width, height)
    pad = (58, 42 if len(series) > 1 else 32, 18, 40)
    left, top, right, bottom = pad
    pw, ph = width - left - right, height - top - bottom
    xs = [pt[0] for pt in pts_all]
    ys = [
        v
        for pt in pts_all
        for v in (pt[1], pt[2] if len(pt) > 2 else None, pt[3] if len(pt) > 3 else None)
        if v is not None
    ]
    if x_categories:
        x_ticks = list(range(len(x_categories)))
        x0, x1 = (0, max(1, len(x_categories) - 1))

        def x_fmt(i):
            return x_categories[int(i)] if 0 <= int(i) < len(x_categories) else ""
    else:
        x_ticks = nice_ticks(min(xs), max(xs), count=5)
        x0, x1 = x_ticks[0], x_ticks[-1]
        x_fmt = fmt_num
    y_lo, y_hi = y_bounds if y_bounds is not None else (min(ys), max(ys))
    y_ticks = nice_ticks(y_lo, y_hi, count=5)
    y0, y1 = y_ticks[0], y_ticks[-1]

    def x_fn(v):
        return left + (0.5 if x1 == x0 else (v - x0) / (x1 - x0)) * pw

    def y_fn(v):
        return top + ph - (v - y0) / (y1 - y0) * ph

    parts = [
        _svg_open(width, height, title),
        '<text class="chart-title" x="14" y="20">%s</text>' % esc(title),
        _legend_markup(series, 14, 34),
        _axes_markup(width, height, pad, x_ticks, y_ticks, x_fn, y_fn, x_label, y_label, x_fmt=x_fmt),
    ]
    for idx, s in enumerate(series):
        color = s.get("color") or PALETTE[idx % len(PALETTE)]
        valid = [pt for pt in s.get("points", []) if pt[1] is not None]
        if len(valid) >= 2:
            d = " ".join(
                "%s%.1f,%.1f" % ("M" if i == 0 else "L", x_fn(pt[0]), y_fn(pt[1]))
                for i, pt in enumerate(valid)
            )
            parts.append('<path d="%s" fill="none" stroke="%s" stroke-width="2"/>' % (d, color))
        for pt in valid:
            px, py = x_fn(pt[0]), y_fn(pt[1])
            lo = pt[2] if len(pt) > 2 else None
            hi = pt[3] if len(pt) > 3 else None
            if lo is not None and hi is not None:
                parts.append(
                    '<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="%s" stroke-width="1.4" opacity="0.7"/>'
                    % (px, y_fn(lo), px, y_fn(hi), color)
                )
            tip = "%s: %.1f" % (s.get("label") or "", pt[1])
            parts.append(
                '<circle cx="%.1f" cy="%.1f" r="3.5" fill="%s"><title>%s</title></circle>'
                % (px, py, color, esc(tip))
            )
    parts.append("</svg>")
    return "".join(parts)


def step_chart(title, x_label, y_label, series, markers=None, highlights=None, width=640, height=260):
    """Render an inline SVG step-line chart (e.g., cache hit % in run order) with optional vertical markers
    (stream switches) and highlighted points (cache misses)."""
    pts_all = [pt for s in series for pt in s.get("points", []) if pt[1] is not None]
    if not pts_all:
        return _empty_chart(title, width, height)
    pad = (58, 42 if len(series) > 1 else 32, 18, 38)
    left, top, right, bottom = pad
    pw, ph = width - left - right, height - top - bottom
    xs = [pt[0] for pt in pts_all]
    x_ticks = nice_ticks(min(xs), max(xs), count=6)
    y_ticks = [0.0, 25.0, 50.0, 75.0, 100.0]
    x0, x1 = x_ticks[0], x_ticks[-1]

    def x_fn(v):
        return left + (0.5 if x1 == x0 else (v - x0) / (x1 - x0)) * pw

    def y_fn(v):
        return top + ph - max(0.0, min(100.0, v)) / 100.0 * ph

    parts = [
        _svg_open(width, height, title),
        '<text class="chart-title" x="14" y="20">%s</text>' % esc(title),
        _legend_markup(series, 14, 34),
        _axes_markup(width, height, pad, x_ticks, y_ticks, x_fn, y_fn, x_label, y_label),
    ]
    for mx, mlbl in (markers or ()):
        px = x_fn(mx)
        parts.append('<line class="marker" x1="%.1f" y1="%d" x2="%.1f" y2="%d"><title>%s</title></line>'
                     % (px, top, px, top + ph, esc(mlbl)))
    for idx, s in enumerate(series):
        color = s.get("color") or PALETTE[idx % len(PALETTE)]
        valid = [pt for pt in s.get("points", []) if pt[1] is not None]
        if len(valid) >= 2:
            segs = ["M%.1f,%.1f" % (x_fn(valid[0][0]), y_fn(valid[0][1]))]
            for cur in valid[1:]:
                segs.append("H%.1f V%.1f" % (x_fn(cur[0]), y_fn(cur[1])))
            parts.append('<path d="%s" fill="none" stroke="%s" stroke-width="1.8"/>' % (" ".join(segs), color))
        elif len(valid) == 1:
            parts.append(
                '<circle cx="%.1f" cy="%.1f" r="3" fill="%s"/>'
                % (x_fn(valid[0][0]), y_fn(valid[0][1]), color)
            )
    for hx, hy, htip in (highlights or ()):
        parts.append(
            '<circle cx="%.1f" cy="%.1f" r="4" fill="#dc2626" stroke="#ffffff" stroke-width="1">'
            '<title>%s</title></circle>'
            % (x_fn(hx), y_fn(hy), esc(htip))
        )
    parts.append("</svg>")
    return "".join(parts)


def verdict_strip(title, items, width=960, height=120):
    """Render a compact verdict strip: one thin cell per request in run order colored by verdict,
    with a context-size line above it. Each item is `(id, stream, verdict, reason, prompt_tokens)`."""
    if not items:
        return _empty_chart(title, width, height)
    left, right, top = 14, 14, 28
    pw = width - left - right
    ctx_h, strip_y, strip_h = 38, 72, 26
    n = len(items)
    cell_w = max(1.0, pw / n)
    max_ctx = max((it[4] or 0) for it in items) or 1
    parts = [
        _svg_open(width, height, title),
        '<text class="chart-title" x="14" y="19">%s</text>' % esc(title),
    ]
    ctx_pts = []
    prev_stream = None
    for i, (cid, stream, verdict, reason, ptok) in enumerate(items):
        x = left + i * pw / n
        if prev_stream is not None and stream != prev_stream:
            parts.append('<line class="marker" x1="%.1f" y1="%d" x2="%.1f" y2="%d"/>' % (x, top, x, strip_y + strip_h))
        prev_stream = stream
        color = VERDICT_COLORS.get(verdict, "#64748b")
        tip = "%s · %s%s" % (cid, verdict, (" · " + reason) if reason else "")
        parts.append('<rect x="%.1f" y="%d" width="%.1f" height="%d" fill="%s"><title>%s</title></rect>'
                     % (x, strip_y, max(cell_w - 0.3, 0.8), strip_h, color, esc(tip)))
        cy = top + ctx_h - (ptok or 0) / max_ctx * ctx_h
        ctx_pts.append((x + cell_w / 2.0, cy))
    if len(ctx_pts) >= 2:
        d = " ".join("%s%.1f,%.1f" % ("M" if i == 0 else "L", px, py) for i, (px, py) in enumerate(ctx_pts))
        parts.append('<path d="%s" fill="none" stroke="%s" stroke-width="1.5"/>' % (d, PALETTE[0]))
    parts.append('<text class="tick" x="%d" y="%d">0</text>' % (left, strip_y + strip_h + 14))
    parts.append('<text class="tick" x="%d" y="%d" text-anchor="end">%d requests · max %s ctx</text>'
                 % (width - right, strip_y + strip_h + 14, n, esc(fmt_num(max_ctx))))
    parts.append("</svg>")
    return "".join(parts)
