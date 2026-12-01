"""Self-contained HTML report (`--report-format html` and `--html FILE`) rendered from the JSON report document."""

import os

from . import compare, svg
from .svg import esc
from .utils import UserError

_CSS = """
:root {
  --bg: #ffffff; --surface: #f8fafc; --border: #e2e8f0; --text: #0f172a; --muted: #475569;
  --grid: #e2e8f0; --axis: #94a3b8; --good: #15803d; --bad: #b91c1c; --warn: #b45309;
  --pass-bg: #dcfce7; --warn-bg: #fef3c7; --fail-bg: #fee2e2; --skip-bg: #f1f5f9;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --bg: #0f172a; --surface: #1e293b; --border: #334155; --text: #f1f5f9; --muted: #94a3b8;
    --grid: #1e293b; --axis: #64748b; --good: #4ade80; --bad: #f87171; --warn: #fbbf24;
    --pass-bg: #14532d; --warn-bg: #78350f; --fail-bg: #7f1d1d; --skip-bg: #334155;
  }
}
:root[data-theme="dark"] {
  --bg: #0f172a; --surface: #1e293b; --border: #334155; --text: #f1f5f9; --muted: #94a3b8;
  --grid: #1e293b; --axis: #64748b; --good: #4ade80; --bad: #f87171; --warn: #fbbf24;
  --pass-bg: #14532d; --warn-bg: #78350f; --fail-bg: #7f1d1d; --skip-bg: #334155;
}
* { box-sizing: border-box; }
body { margin: 0; padding: 20px 24px 48px; background: var(--bg); color: var(--text);
       font: 14px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
.wrap { max-width: 1180px; margin: 0 auto; }
header { display: flex; justify-content: space-between; align-items: flex-start; gap: 16px;
         border-bottom: 1px solid var(--border); padding-bottom: 14px; margin-bottom: 18px; }
h1 { margin: 0 0 6px; font: 650 20px/1.3 inherit; }
h2 { margin: 24px 0 10px; font: 600 16px/1.3 inherit; border-bottom: 1px solid var(--border); padding-bottom: 4px; }
h3 { margin: 16px 0 8px; font: 600 14px/1.3 inherit; color: var(--muted); }
.meta { display: flex; flex-wrap: wrap; gap: 6px 14px; font: 12.5px/1.4 inherit; color: var(--muted); }
.meta b { color: var(--text); font-weight: 600; }
.theme-btn { background: var(--surface); color: var(--text); border: 1px solid var(--border);
             border-radius: 6px; padding: 5px 10px; font: 12px/1.2 inherit; cursor: pointer; white-space: nowrap; }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(145px, 1fr)); gap: 10px; margin: 14px 0 18px; }
.tile { background: var(--surface); border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; }
.tile-lbl { font: 11.5px/1.3 inherit; color: var(--muted); text-transform: uppercase; letter-spacing: 0.03em; }
.tile-val { font: 650 18px/1.3 inherit; margin-top: 2px; font-variant-numeric: tabular-nums; }
.tile-sub { font: 11.5px/1.3 inherit; color: var(--muted); margin-top: 2px; }
.delta-good { color: var(--good); font-weight: 600; }
.delta-bad { color: var(--bad); font-weight: 600; }
.delta-dim { color: var(--muted); }
.charts { display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 14px; margin: 12px 0; }
.chart-card { background: var(--surface); border: 1px solid var(--border); border-radius: 8px; padding: 8px;
              overflow-x: auto; }
.chart-card.wide { grid-column: 1 / -1; }
.chart-svg { display: block; width: 100%; height: auto; }
.chart-title { fill: var(--text); font: 600 13px/1.2 sans-serif; }
.chart-legend { fill: var(--text); font: 11px/1.2 sans-serif; }
.chart-empty { fill: var(--muted); font: 12px/1.2 sans-serif; }
.axis { stroke: var(--axis); stroke-width: 1; }
.grid { stroke: var(--grid); stroke-width: 1; }
.marker { stroke: var(--axis); stroke-width: 1; stroke-dasharray: 3,3; opacity: 0.7; }
.tick { fill: var(--muted); font: 10.5px/1.2 sans-serif; font-variant-numeric: tabular-nums; }
.axis-label { fill: var(--muted); font: 11px/1.2 sans-serif; }
table { width: 100%; border-collapse: collapse; font: 12.5px/1.4 inherit; margin: 8px 0 16px;
        font-variant-numeric: tabular-nums; }
th, td { padding: 6px 8px; border-bottom: 1px solid var(--border); text-align: left; }
th { background: var(--surface); color: var(--muted); font-weight: 600; position: sticky; top: 0; }
td.num, th.num { text-align: right; }
.badge { display: inline-block; padding: 1px 6px; border-radius: 4px; font: 600 11px/1.3 inherit; }
.b-PASS { background: var(--pass-bg); color: var(--good); }
.b-WARN { background: var(--warn-bg); color: var(--warn); }
.b-FAIL, .b-error { background: var(--fail-bg); color: var(--bad); }
.b-SKIP { background: var(--skip-bg); color: var(--muted); }
details { background: var(--surface); border: 1px solid var(--border); border-radius: 8px; padding: 8px 12px;
          margin-top: 12px; }
summary { cursor: pointer; font-weight: 600; padding: 4px 0; }
.foot { margin-top: 28px; font: 11.5px/1.4 inherit; color: var(--muted); border-top: 1px solid var(--border);
        padding-top: 10px; }
"""

_JS = """
(function(){
  var b = document.getElementById('theme-toggle');
  if (!b) return;
  b.addEventListener('click', function(){
    var r = document.documentElement;
    var cur = r.getAttribute('data-theme');
    var dark = cur ? cur === 'dark' : window.matchMedia('(prefers-color-scheme: dark)').matches;
    r.setAttribute('data-theme', dark ? 'light' : 'dark');
  });
})();
"""


def _fmt_f(val, unit="", digits=1):
    if val is None:
        return "—"
    return ("%." + str(digits) + "f%s") % (val, unit)


def _fmt_pct(val):
    return "—" if val is None else "%.1f%%" % val


def _fmt_delta(pct, higher_better=True, significant=False):
    """A relative change; coloured only when it is significant (the rule `compare` applies to the Markdown table)."""
    if pct is None:
        return ""
    good = (pct > 0) if higher_better else (pct < 0)
    cls = ("delta-good" if good else ("delta-bad" if pct != 0 else "")) if significant else "delta-dim"
    sign = "+" if pct > 0 else ""
    return '<span class="%s">%s%.1f%%%s</span>' % (cls, sign, pct, "*" if significant else "")


def _run_label(run_obj):
    r = run_obj.get("run") or {}
    name = r.get("model") or "run"
    mi = r.get("model_info") or {}
    q = mi.get("quant")
    return ("%s (%s)" % (name, q)) if (q and q not in name) else name


def _server_label(srv):
    if not isinstance(srv, dict):
        return None
    name = (srv.get("details") or {}).get("server") or srv.get("kind")
    ver = srv.get("version")
    if name and ver:
        return "%s %s" % (name, ver)
    return name or ver


def _header_html(runs):
    first = runs[0].get("run") or {} if runs else {}
    title = _run_label(runs[0]) if len(runs) == 1 else ("%d runs" % len(runs))
    suite = first.get("suite") or "benchmark"
    fx_obj = first.get("fixture") or {}
    fx = fx_obj.get("file") or fx_obj.get("name")
    heading = "%s · %s%s" % (title, suite, (" · " + fx) if fx else "")
    items = []
    for k, v in (
        ("Server", _server_label(first.get("server"))),
        ("Device", first.get("device")),
        ("Context", svg.fmt_num(first["n_ctx"]) if first.get("n_ctx") else None),
        ("Preset", first.get("preset")),
        ("Note", first.get("note")),
        ("Started", first.get("started_at")),
        ("State", first.get("state_file")),
    ):
        if v:
            items.append("<span><b>%s:</b> %s</span>" % (esc(k), esc(v)))
    req = first.get("request") or {}
    samp = [
        ("%s=%s" % (k, req[k]))
        for k in ("temperature", "thinking", "reasoning_effort", "seed")
        if req.get(k) is not None
    ]
    if samp:
        items.append("<span><b>Sampling:</b> %s</span>" % esc(", ".join(samp)))
    return (
        '<header><div><h1>%s</h1><div class="meta">%s</div></div>'
        '<button type="button" id="theme-toggle" class="theme-btn">Light / Dark</button></header>'
        % (esc(heading), "".join(items))
    )


def _tile(label, value, sub=""):
    return '<div class="tile"><div class="tile-lbl">%s</div><div class="tile-val">%s</div>%s</div>' % (
        esc(label), value, ('<div class="tile-sub">%s</div>' % sub) if sub else "",
    )


def _delta_span(entry, higher_better=True, base=None):
    """The change against the baseline, with its interval and the baseline's value; neutral unless the comparison
    marked it significant (`entry["significant"]`, computed by `compare.metric_deltas`, the Markdown rule)."""
    if not isinstance(entry, dict):
        return ""
    sig = bool(entry.get("significant"))
    if entry.get("pct") is not None:
        out = _fmt_delta(entry["pct"], higher_better, sig)
    elif entry.get("pt") is not None:
        pt = entry["pt"]
        good = (pt > 0) if higher_better else (pt < 0)
        cls = ("delta-good" if good else ("delta-bad" if pt != 0 else "")) if sig else "delta-dim"
        text = "+0.0 pt" if abs(pt) < 0.05 else "%+.1f pt" % pt
        out = '<span class="%s">%s%s</span>' % (cls, text, "*" if sig else "")
    else:
        return ""
    ci = entry.get("ci_pct")
    if ci:
        out += " (%s)" % esc(compare.fmt_ci_pct(1 + ci[0] / 100.0, 1 + ci[1] / 100.0).strip(" ()"))
    if base:
        out += " · base %s" % esc(base)
    return out


def _tiles_html(run_obj):
    s = run_obj.get("summary") or {}
    v = s.get("verdicts") or {}
    m = s.get("metrics") or {}
    tot = s.get("totals") or {}
    cmp_obj = run_obj.get("comparison") or {}
    deltas = cmp_obj.get("deltas") or {}
    bsum = ((cmp_obj.get("baseline") or {}).get("summary")) or {}
    bm, btot = bsum.get("metrics") or {}, bsum.get("totals") or {}
    pwf = "%d / %d / %d" % (v.get("PASS", 0), v.get("WARN", 0), v.get("FAIL", 0))
    tiles = [_tile("P / W / F", esc(pwf), "%d requests" % (s.get("requests") or 0))]
    if s.get("same_tools_pct") is not None:
        base = _fmt_pct(bsum["same_tools_pct"]) if bsum.get("same_tools_pct") is not None else None
        tiles.append(
            _tile("Same tools", esc(_fmt_pct(s.get("same_tools_pct"))),
                  _delta_span(deltas.get("same_tools_pct"), True, base))
        )
    il = s.get("in_line")
    if il:
        sub = "%d / %d" % (il.get("k", 0), il.get("n", 0))
        bil = bsum.get("in_line") or {}
        bil_txt = _fmt_pct(bil["pct"]) if bil.get("pct") is not None else None
        d_il = _delta_span(deltas.get("in_line_pct"), True, bil_txt)
        tiles.append(_tile("In line", esc(_fmt_pct(il.get("pct"))), (sub + " · " + d_il) if d_il else sub))
    dec = m.get("native_dec_p50") if m.get("native_dec_p50") is not None else tot.get("decode")
    pre = m.get("native_pre_p50") if m.get("native_pre_p50") is not None else tot.get("prefill")
    ttft = m.get("ttft_p50")
    cache_pct = m.get("cache") if m.get("cache") is not None else tot.get("cache")
    wall = m.get("wall_s") if m.get("wall_s") is not None else tot.get("time")
    bdec = bm.get("native_dec_p50") if bm.get("native_dec_p50") is not None else btot.get("decode")
    bpre = bm.get("native_pre_p50") if bm.get("native_pre_p50") is not None else btot.get("prefill")
    bcache = bm.get("cache") if bm.get("cache") is not None else btot.get("cache")
    bwall = bm.get("wall_s") if bm.get("wall_s") is not None else btot.get("time")
    for label, val, unit, key, hib, bval, fmt in (
        ("Decode p50", dec, " tok/s", "native_dec_p50", True, bdec, _fmt_f),
        ("Prefill p50", pre, " tok/s", "native_pre_p50", True, bpre, _fmt_f),
        ("TTFT p50", ttft, " s", "ttft_p50", False, bm.get("ttft_p50"), _fmt_f),
        ("Cache hit", cache_pct, "", "cache", True, bcache, None),
        ("Wall time", wall, " s", "wall_s", False, bwall, _fmt_f),
    ):
        shown = _fmt_pct(val) if fmt is None else fmt(val, unit)
        base = None if bval is None else (_fmt_pct(bval) if fmt is None else fmt(bval, unit))
        tiles.append(_tile(label, esc(shown), _delta_span(deltas.get(key), hib, base)))
    return '<div class="tiles">%s</div>' % "".join(tiles)


def _new_tokens(c):
    pt = c.get("prompt_tokens")
    ct = c.get("cached_tokens") or 0
    return max(0, pt - ct) if pt is not None else None


def _speed_charts_html(runs):
    dec_series, pre_series, ttft_series = [], [], []
    for idx, r in enumerate(runs):
        lbl = _run_label(r)
        color = svg.PALETTE[idx % len(svg.PALETTE)]
        d_pts, p_pts, t_pts = [], [], []
        for c in r.get("cases") or ():
            cid = c.get("id") or ""
            pt = c.get("prompt_tokens")
            nt = _new_tokens(c)
            if pt is not None and c.get("decode_tps") is not None:
                d_pts.append((
                    pt, c["decode_tps"], bool(c.get("decode_estimated")),
                    "%s · %.1f tok/s" % (cid, c["decode_tps"]),
                ))
            if nt is not None and nt > 0 and c.get("prefill_tps") is not None:
                p_pts.append((
                    nt, c["prefill_tps"], bool(c.get("prefill_estimated")),
                    "%s · %.0f tok/s" % (cid, c["prefill_tps"]),
                ))
            if nt is not None and nt > 0 and c.get("ttft_ms") is not None and c["ttft_ms"] > 0:
                t_pts.append((nt, c["ttft_ms"], False, "%s · %.0f ms" % (cid, c["ttft_ms"])))
        dec_series.append({"label": lbl, "color": color, "points": d_pts})
        pre_series.append({"label": lbl, "color": color, "points": p_pts})
        ttft_series.append({"label": lbl, "color": color, "points": t_pts})
    return (
        '<div class="charts">'
        '<div class="chart-card">%s</div>'
        '<div class="chart-card">%s</div>'
        '<div class="chart-card">%s</div>'
        '</div>'
        % (
            svg.scatter_chart("Decode speed vs context", "Prompt tokens", "Decode (tok/s)", dec_series),
            svg.scatter_chart("Prefill speed vs new tokens", "New tokens", "Prefill (tok/s)", pre_series),
            svg.scatter_chart("TTFT vs new tokens (log scale)", "New tokens", "TTFT (ms)", ttft_series, log_y=True),
        )
    )


def _agreement_chart_html(runs):
    bands = []
    for r in runs:
        for b in r.get("by_context") or ():
            lbl = b.get("band") or b.get("label")
            if lbl and lbl not in bands:
                bands.append(lbl)
    series = []
    for idx, r in enumerate(runs):
        by_b = {(b.get("band") or b.get("label")): b for b in (r.get("by_context") or ())}
        pts = []
        for bi, bname in enumerate(bands):
            row = by_b.get(bname) or {}
            il = row.get("in_line") if isinstance(row.get("in_line"), dict) else {}
            st = row.get("same_tools") if isinstance(row.get("same_tools"), dict) else {}
            share = il if il.get("pct") is not None else st
            val = share.get("pct")
            raw_ci = share.get("ci")
            ci = raw_ci if isinstance(raw_ci, (list, tuple)) and len(raw_ci) == 2 else (None, None)
            pts.append((bi, val, ci[0], ci[1]))
        series.append({"label": _run_label(r), "color": svg.PALETTE[idx % len(svg.PALETTE)], "points": pts})
    return '<div class="chart-card">%s</div>' % svg.line_chart(
        "Agreement vs context band", "Context band", "Share (%)", series,
        y_bounds=(0.0, 100.0), x_categories=bands or None,
    )


def _cache_chart_html(run_obj):
    cases = run_obj.get("cases") or ()
    pts, markers, highlights = [], [], []
    prev_stream = None
    cm = (run_obj.get("summary") or {}).get("cache_misses")
    miss_list = cm.get("cases") if isinstance(cm, dict) else cm
    miss_ids = {m.get("id") for m in (miss_list or ()) if isinstance(m, dict)}
    for i, c in enumerate(cases):
        st = c.get("stream")
        if prev_stream is not None and st != prev_stream:
            markers.append((i, "stream: %s" % (st or "")))
        prev_stream = st
        pt, ct = c.get("prompt_tokens"), c.get("cached_tokens")
        if pt and pt > 0 and ct is not None:
            pct = 100.0 * ct / pt
            pts.append((i, pct))
            if c.get("id") in miss_ids:
                highlights.append((i, pct, "%s cache miss (%.1f%%)" % (c.get("id") or "", pct)))
    return '<div class="chart-card">%s</div>' % svg.step_chart(
        "Prompt cache hit share (run order)", "Request index", "Cached (%)",
        [{"label": _run_label(run_obj), "color": svg.PALETTE[0], "points": pts}],
        markers=markers, highlights=highlights,
    )


def _metrics_table_html(run_obj):
    m = (run_obj.get("summary") or {}).get("metrics") or {}
    rows = []
    for label, val in (
        ("Decode speed (native p50)", _fmt_f(m.get("native_dec_p50"), " tok/s")),
        ("Decode speed (client)", _fmt_f(m.get("client_tps"), " tok/s")),
        ("End-to-end speed", _fmt_f(m.get("e2e_tps"), " tok/s")),
        ("Prefill speed (native p50)", _fmt_f(m.get("native_pre_p50"), " tok/s")),
        ("TTFT (p50 / p90)", "%s / %s" % (_fmt_f(m.get("ttft_p50"), " s"), _fmt_f(m.get("ttft_p90"), " s"))),
        ("Request time (p50 / p90)", "%s / %s" % (_fmt_f(m.get("e2e_p50"), " s"), _fmt_f(m.get("e2e_p90"), " s"))),
        ("Cache hit", _fmt_pct(m.get("cache"))),
        ("Wall time", _fmt_f(m.get("wall_s"), " s")),
    ):
        if val not in {"—", "— / —"}:
            rows.append('<tr><td>%s</td><td class="num">%s</td></tr>' % (esc(label), esc(val)))
    if not rows:
        return ""
    return (
        '<h3>Metrics</h3><table><thead><tr><th>Metric</th><th class="num">Value</th></tr></thead>'
        '<tbody>%s</tbody></table>' % "".join(rows)
    )


def _by_context_table_html(run_obj):
    bands = run_obj.get("by_context") or ()
    if not bands:
        return ""
    rows = []
    for b in bands:
        same_pct = (b.get("same_tools") or {}).get("pct") if isinstance(b.get("same_tools"), dict) else None
        in_line_pct = (b.get("in_line") or {}).get("pct") if isinstance(b.get("in_line"), dict) else None
        rows.append(
            '<tr><td>%s</td><td class="num">%s</td><td class="num">%s</td>'
            '<td class="num">%s</td><td class="num">%s</td><td class="num">%s</td></tr>'
            % (
                esc(b.get("band") or b.get("label") or ""),
                esc(b.get("requests") if b.get("requests") is not None else "—"),
                esc(_fmt_pct(same_pct)),
                esc(_fmt_pct(in_line_pct)),
                esc(_fmt_f(b.get("decode_tps_p50"), " tok/s")),
                esc(_fmt_f(b.get("prefill_tps_p50"), " tok/s")),
            )
        )
    return (
        '<h3>By context</h3><table><thead><tr><th>Band</th><th class="num">Requests</th>'
        '<th class="num">Same tools</th><th class="num">In line</th>'
        '<th class="num">Decode p50</th><th class="num">Prefill p50</th></tr></thead>'
        '<tbody>%s</tbody></table>' % "".join(rows)
    )


def _canary_table_html(run_obj):
    """The canary tier rows (`runs[].canary`) and the token summary (`runs[].token_ratio`); "" without rows."""
    rows_in = run_obj.get("canary") or ()
    if not rows_in:
        return ""
    ratio = run_obj.get("token_ratio")
    rows = []
    for r in rows_in:
        ci = ""
        if r.get("ci_low") is not None:
            ci = " (%.0f–%.0f%%)" % (r["ci_low"], r["ci_high"])
        cells = [esc(r.get("category") or ""), esc("%s/%s/%s" % (r.get("pass"), r.get("warn"), r.get("fail"))),
                 esc(_fmt_pct(r.get("pass_pct")) + ci), esc(_fmt_f(r.get("ttft_p50_ms"), " ms", 0)),
                 esc(_fmt_f(r.get("time_p50_ms"), " ms", 0))]
        if ratio:
            med = r.get("token_ratio_median")
            cells += [esc("—" if med is None else "%sx%.2f" % ("≥" if r.get("token_cut") else "", med)),
                      esc(r.get("over_1_5") if med is not None else "—")]
        rows.append("<tr><td>%s</td>%s</tr>" % (cells[0], "".join('<td class="num">%s</td>' % c for c in cells[1:])))
    head = ["P/W/F", "PASS %", "TTFT p50", "Time p50"] + (["Tok x", "&gt;1.5x"] if ratio else [])
    out = ('<h3>Canary</h3><table><thead><tr><th>Category</th>%s</tr></thead><tbody>%s</tbody></table>'
           % ("".join('<th class="num">%s</th>' % h for h in head), "".join(rows)))
    if ratio:
        b = ratio.get("baseline") or {}
        origin = "shipped, same family %s" % b.get("family") if b.get("shipped") else "--compare-state"
        cut = " (%d cut, counted at the cap)" % ratio["cut"] if ratio.get("cut") else ""
        out += "<p>%s</p>" % esc("baseline: %s (%s)" % ((b.get("model") or "").rsplit("/", 1)[-1], origin))
        for text in b.get("request_mismatch") or ():
            out += "<p>%s</p>" % esc("warning: baseline asked differently: " + text)
        out += "<p>%s</p>" % esc("tokens vs baseline: median x%.2f, p90 x%.2f, %d/%d cases over x1.5%s"
                                 % (ratio["median"], ratio["p90"], ratio["over_1_5"], ratio["pairs"], cut))
        if ratio.get("inflated"):
            out += "<p>%s</p>" % esc("token inflation: this run thinks much longer than its baseline (possible quant "
                                     "or kernel damage)")
    return out


def _anomalies_table_html(run_obj):
    kinds = (run_obj.get("summary") or {}).get("anomaly_kinds") or ()
    anoms = [c for c in (run_obj.get("cases") or ()) if c.get("verdict") in ("WARN", "FAIL", "error")]
    if not kinds and not anoms:
        return ""
    parts = ["<h3>Anomalies</h3>"]
    if kinds:
        krows = "".join(
            '<tr><td>%s</td><td>%s</td><td>%s</td><td class="num">%s</td></tr>'
            % (
                esc(k.get("code") or ""),
                esc(k.get("label") or ""),
                esc(k.get("verdict") or ""),
                esc(k.get("requests") or 0),
            )
            for k in kinds
        )
        parts.append(
            '<table><thead><tr><th>Kind</th><th>Description</th><th>Verdict</th>'
            '<th class="num">Requests</th></tr></thead><tbody>%s</tbody></table>' % krows
        )
    if anoms:
        arows = "".join(
            '<tr><td>%s</td><td><span class="badge b-%s">%s</span></td><td>%s</td></tr>'
            % (
                esc(c.get("id") or ""),
                esc(c.get("verdict") or ""),
                esc(c.get("verdict") or ""),
                esc(c.get("reason") or ""),
            )
            for c in anoms
        )
        parts.append(
            '<table><thead><tr><th>Case</th><th>Verdict</th><th>Reason</th></tr></thead>'
            '<tbody>%s</tbody></table>' % arows
        )
    return "".join(parts)


def _cases_details_html(run_obj):
    cases = run_obj.get("cases") or ()
    if not cases:
        return ""
    rows = []
    for c in cases:
        v = c.get("verdict") or ""
        rows.append(
            '<tr><td>%s</td><td>%s</td><td><span class="badge b-%s">%s</span></td>'
            '<td class="num">%s</td><td class="num">%s</td><td class="num">%s</td><td>%s</td></tr>'
            % (
                esc(c.get("id") or ""),
                esc(c.get("stream") or ""),
                esc(v),
                esc(v),
                esc(c.get("prompt_tokens") if c.get("prompt_tokens") is not None else "—"),
                esc(_fmt_f(c.get("decode_tps"), "", 1)),
                esc(_fmt_f(c.get("ttft_ms"), "", 0)),
                esc(c.get("reason") or ""),
            )
        )
    return (
        '<details><summary>Cases (%d)</summary>'
        '<table><thead><tr><th>ID</th><th>Stream</th><th>Verdict</th>'
        '<th class="num">Prompt</th><th class="num">Decode tok/s</th>'
        '<th class="num">TTFT ms</th><th>Reason</th></tr></thead>'
        '<tbody>%s</tbody></table></details>'
        % (len(cases), "".join(rows))
    )


def render(doc):
    """Render a JSON report document (`export.report_document`) into a self-contained HTML5 string."""
    runs = doc.get("runs") or []
    tool = doc.get("tool") or {}
    body = [_header_html(runs)]
    if runs:
        body.append(_tiles_html(runs[0]))
        for r in runs:
            items = [
                (
                    c.get("id") or "", c.get("stream") or "", c.get("verdict") or "",
                    c.get("reason") or "", c.get("prompt_tokens") or 0,
                )
                for c in (r.get("cases") or ())
            ]
            strip = svg.verdict_strip("Verdict strip · " + _run_label(r), items)
            body.append('<div class="chart-card wide">%s</div>' % strip)
        body.append("<h2>Speed vs context</h2>")
        body.append(_speed_charts_html(runs))
        body.append("<h2>Agreement &amp; Cache</h2>")
        body.append('<div class="charts">%s%s</div>' % (_agreement_chart_html(runs), _cache_chart_html(runs[0])))
        for r in runs:
            if len(runs) > 1:
                body.append("<h2>%s</h2>" % esc(_run_label(r)))
            body.append(_metrics_table_html(r))
            body.append(_canary_table_html(r))
            body.append(_by_context_table_html(r))
            body.append(_anomalies_table_html(r))
            body.append(_cases_details_html(r))
    ver = tool.get("version") or ""
    body.append('<footer class="foot">Generated by agent-replay-benchmark %s · HTML report</footer>' % esc(ver))
    title = _run_label(runs[0]) if runs else "agent-replay-benchmark report"
    return (
        '<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<title>%s</title><style>%s</style></head>'
        '<body><div class="wrap">%s</div><script>%s</script></body></html>\n'
        % (esc(title), _CSS, "".join(body), _JS)
    )


def write_html(path, doc):  # arb-allow: dup-func standalone HTML file writer with UserError
    """Write an HTML report for `doc` to `path`, overwriting any existing file."""
    dirname = os.path.dirname(path)
    try:
        if dirname:
            os.makedirs(dirname, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(render(doc))
    except OSError as e:
        raise UserError("cannot write HTML report %s: %s" % (path, e.strerror or e))
