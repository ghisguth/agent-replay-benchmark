"""Comparison summary of runs, printed to stdout (no files).

Rows are (endpoint, model) pairs compared against a baseline (the first), or one run against its --compare-state
baseline. Verdicts are counts (PASS, WARN, FAIL, SKIP), SKIP is left out of the numbers, wall time is the sum of the
requests, client tok/s is output tokens over (request time - TTFT).

Works on the results a run holds in memory or on saved state files, so it needs no server.
"""

import shutil
import subprocess
import sys

from . import backend, canary_block, noise, parallel, perf, report
from . import depth as depth_block
from . import fmt as F
from . import reference as ref
from . import results as R
from . import stats as S
from .cases import grading
from .report import Cell, Note, Table
from .state import decoded_model, model_label, own_compaction_flag, parallel_info, with_note


def entry(backend_label, name, results, label=None, suite=None, fixture_sha256=None, path=None, note=None, server=None,
          preset=None, model_info=None, recorded_context=None, noise_floor=None, repeat=None,
          cache_warm_start=False, accepted_ref_omitted=False, own_compaction=False, parallel=None, token_view=None,
          cache_salt=None):
    """One comparison row from a target's raw results dict ({case id: metrics}) or list of results; `note` is the run
    note, `server` the server's label (`Splash 1.6.0-m1`), `own_compaction` that it continued after the compaction on
    the summary the model wrote (`--own-compaction`), `token_view` its token_baseline.TokenView. The label is the
    model and its note; run_labels() makes labels of runs of one model differ by what differs."""
    if isinstance(results, list):
        res_dict = {r["id"]: r for r in results if isinstance(r, dict) and "id" in r}
    else:
        res_dict = {k: v for k, v in (results or {}).items() if isinstance(v, dict)}
    m_lbl = model_label(name, model_info)
    rep_lbl = R.pass_label(repeat)
    return {"label": label or with_note(m_lbl, note), "note": note, "backend": backend_label, "name": name,
            "server": server, "preset": preset, "model_info": model_info,
            "results": res_dict,
            "suite": suite, "fixture_sha256": fixture_sha256, "path": path,
            "recorded_context": recorded_context, "noise_floor": noise_floor,
            "repeat": repeat, "repeat_label": rep_lbl, "cache_warm_start": bool(cache_warm_start),
            "accepted_ref_omitted": bool(accepted_ref_omitted), "own_compaction": bool(own_compaction),
            "parallel": parallel, "token_view": token_view, "cache_salt": cache_salt}


def run_labels(entries):
    """Set each entry's label: the model and its run note; where several runs have the same model name, also what tells
    them apart (server and version, preset, note, pass, own compaction), and the host (`host:port`) only when nothing
    else differs."""
    groups = {}
    for e in entries:
        base_name = model_label(e["name"], e.get("model_info"))
        groups.setdefault(base_name, []).append(e)
    for name, group in groups.items():
        if len(group) == 1:
            continue
        fields = [k for k in ("server", "preset", "note", "repeat_label", "backend")
                  if len({e.get(k) for e in group}) > 1]
        if "backend" in fields and len(fields) > 1:
            fields.remove("backend")  # the host only when it is the only difference
        own_differs = len({bool(e.get("own_compaction")) for e in group}) > 1
        seen = {}
        for e in group:
            parts = [e.get(k) for k in fields if e.get(k)]
            if own_differs:  # --own-compaction is another condition than the recorded summary
                parts.append("own compaction" if e.get("own_compaction") else "recorded summary")
            e["label"] = " \u00b7 ".join([name] + parts)
            n = seen[e["label"]] = seen.get(e["label"], 0) + 1
            if n > 1:
                e["label"] += " #%d" % n
    return entries


def _entry_of_header(backend_label, name, results, h, **kw):
    """An entry for results run under the state header `h` (suite, fixture, note, preset, server come from it)."""
    h = h or {}
    fx = h.get("fixture")
    sha = fx.get("sha256") if isinstance(fx, dict) else None
    return entry(backend_label, name, results, suite=h.get("suite"), fixture_sha256=sha, note=h.get("note"),
                 preset=h.get("preset"), server=backend.label(h["server"]) if h.get("server") else None,
                 model_info=h.get("model_info"), repeat=h.get("repeat"),
                 cache_warm_start=bool(h.get("cache_warm_start")),
                 own_compaction=own_compaction_flag(h), parallel=parallel_info(h),
                 cache_salt=(h.get("request") or {}).get("cache_salt"), **kw)


def entries_from_run(ordered_targets, raw_results):
    """The entries of the models of one run, labelled so that runs of one model differ by what differs (run_labels)."""
    return run_labels([_entry_of_header(t["backend"], t["name"], raw_results.get(t["key"], {}), t.get("header"),
                                        recorded_context=t.get("recorded_context"),
                                        noise_floor=t.get("noise_floor"),
                                        token_view=t.get("token_view"),
                                        accepted_ref_omitted=bool(t.get("accepted_ref_omitted")))
                       for t in ordered_targets])


def baseline_entry(base_run, name=None):
    """The entry of a baseline.BaselineRun, labelled as the run says (`name`: the entry's model name, default the
    baseline's own); built with the same helper as the run's own."""
    h = base_run.header
    return _entry_of_header(h.get("backend", ""), name or h.get("model") or "", base_run.results, h, label=base_run.label,
                            path=base_run.path)


MIN_RECORDED_OUTPUT_REQS = 5


def long_answers(ran):
    """The requests whose output is >5x recorded and >2,000 tokens, worst first: `[{id, ratio, tokens, recorded}]`."""
    outliers = []
    for r in ran:
        tok = r.get("tokens") or 0
        rec = r.get("recorded_output_tokens") or 0
        if rec > 0 and tok > 5 * rec and tok > 2000:
            outliers.append({"id": str(r.get("id") or "?"), "ratio": tok / rec, "tokens": tok, "recorded": rec})
    return sorted(outliers, key=lambda o: (-o["ratio"], -o["tokens"], o["id"].split("_", 1)[0]))


def _long_answers_note(outliers):
    """One-line Note listing up to 5 of the `long_answers`, or None."""
    if not outliers:
        return None
    parts = ["%s \u00d7%d (%s vs %s)" % (o["id"].split("_", 1)[0], round(o["ratio"]), F.num(o["tokens"]),
                                         F.num(o["recorded"])) for o in outliers[:5]]
    tail = " (+%d more)" % (len(outliers) - 5) if len(outliers) > 5 else ""
    return "long answers: " + ", ".join(parts) + tail


def stats(results):
    """Client-side numbers from a list of per-request results."""
    ran = [r for r in results if r.get("eval_result") != "SKIP"]
    n = len(ran)
    count = lambda status: sum(1 for r in ran if r.get("eval_result") == status)
    s = {"requests": n, "pass": count("PASS"), "warn": count("WARN"), "fail": n - count("PASS") - count("WARN"),
         "skip": len(results) - n}
    ms = lambda r, k: r.get(k) or 0
    cl = perf.clock_ok(ran)  # client-clock figures leave out requests during which the server paused
    s["paused_note"] = perf.paused_note(ran)
    s["paused"] = perf.paused_requests(ran)
    s["wall_s"] = sum(ms(r, "total_ms") for r in cl) / 1000
    s["ttft_p50"], s["ttft_p90"] = (F.pct([ms(r, "ttft_ms") / 1000 for r in cl], q) for q in (0.5, 0.9))
    ttfa_vals = [r["ttfa_ms"] / 1000 for r in cl if r.get("ttfa_ms") is not None]
    s["ttfa_p50"], s["ttfa_p90"] = (F.pct(ttfa_vals, q) for q in (0.5, 0.9))
    s["ttfa_differs"] = any(r.get("ttfa_ms") is not None and r["ttfa_ms"] != (r.get("ttft_ms") or 0) for r in cl)
    s["e2e_p50"], s["e2e_p90"] = (F.pct([ms(r, "total_ms") / 1000 for r in cl], q) for q in (0.5, 0.9))
    gap_reqs = [r["gaps"] for r in cl if isinstance(r.get("gaps"), dict)]
    s["gap_p50_ms"] = F.pct([g.get("p50_ms") for g in gap_reqs], 0.5)
    s["gap_p99_ms"] = F.pct([g.get("p99_ms") for g in gap_reqs], 0.5)
    max_vals = [g["max_ms"] for g in gap_reqs if g.get("max_ms") is not None]
    s["gap_max_ms"] = max(max_vals) if max_vals else None
    s["gap_over_1s_reqs"] = sum(1 for g in gap_reqs if (g.get("over_1s") or 0) > 0) if gap_reqs else None
    s["stalled_note"] = perf.stalled_note(ran)
    s["stalled"] = perf.stalled_requests(ran)
    s["in"] = sum(ms(r, "prompt_tokens") for r in ran)
    reported = [r for r in ran if r.get("cached_tokens") is not None]
    cached_vals = [r["cached_tokens"] for r in reported]
    s["cached"] = sum(cached_vals) if cached_vals else None
    reported_in = sum(ms(r, "prompt_tokens") for r in reported)  # the share counts only requests with a cache count
    s["out"] = sum(ms(r, "tokens") for r in ran)
    s["cache"] = (100 * s["cached"] / reported_in) if (reported_in and s["cached"] is not None) else None
    s["cache_efficiency_pct"] = perf.cache_efficiency(ran)
    s["out_per_req"] = s["out"] / n if n else None
    gen_s = sum(max(ms(r, "total_ms") - ms(r, "ttft_ms"), 0) for r in cl) / 1000
    out_cl = sum(ms(r, "tokens") for r in cl)
    s["client_tps"] = out_cl / gen_s if gen_s else None  # output tokens over generation time, client clock
    s["e2e_tps"] = out_cl / s["wall_s"] if s["wall_s"] else None  # over the whole request time, prefill included
    s["drops"] = sum(1 for r in ran if r.get("eval_result") != "FAIL" and r.get("native_decode_tps") is None)
    s["native_dec_p25"], s["native_dec_p75"] = (
        F.pct([r.get("native_decode_tps") for r in ran], q) for q in (0.25, 0.75)
    )
    s["native_dec_p50"] = F.pct([r.get("native_decode_tps") for r in ran], 0.5)
    s["native_pre_p50"] = F.pct([R.server_prefill_tps(r) for r in ran], 0.5)  # cache hits have no prefill speed
    drafts = [d for d in map(R.draft_counts, ran) if d]
    s["draft_acc"] = 100 * sum(d[1] for d in drafts) / sum(d[0] for d in drafts) if drafts else None
    rs = R.reasoning_stats(ran)
    s["reasoning_share_pct"] = rs["share_pct"]
    s["reasoning_share_est"] = rs["est"]
    s["reasoning_tok_p50"] = rs["tok_p50"]
    s["reasoning_tok_p90"] = rs["tok_p90"]
    rec_out = [r for r in ran if r.get("tokens") is not None and (r.get("recorded_output_tokens") or 0) > 0]
    s["output_vs_recorded"] = (
        sum(r["tokens"] for r in rec_out) / sum(r["recorded_output_tokens"] for r in rec_out)
        if len(rec_out) >= MIN_RECORDED_OUTPUT_REQS else None
    )
    s["cut_by_thinking"] = sum(
        1 for r in ran if r.get("eval_result") == "FAIL" and r.get("cut_in") == "thinking"
    )
    comp_reqs = [
        r["compaction"] for r in ran
        if r.get("kind") == "compaction" and isinstance(r.get("compaction"), dict)
        and (r["compaction"].get("required") or 0) > 0
    ]
    if comp_reqs:
        cf_found = sum(c.get("found") or 0 for c in comp_reqs)
        cf_req = sum(c.get("required") or 0 for c in comp_reqs)
        s["compaction_facts_found"] = cf_found
        s["compaction_facts_required"] = cf_req
        s["compaction_facts_pct"] = (100.0 * cf_found / cf_req) if cf_req else None
        s["compaction_invented"] = sum(len(c.get("invented") or ()) for c in comp_reqs)
    else:
        s["compaction_facts_found"] = None
        s["compaction_facts_required"] = None
        s["compaction_facts_pct"] = None
        s["compaction_invented"] = None
    s["long_answers"] = long_answers(ran)
    s["long_answers_note"] = _long_answers_note(s["long_answers"])
    return s


def issues(results, status):
    """{test id: (count, [distinct reasons])} for one status (FAIL or WARN)."""
    out = {}
    for r in results or []:
        if r.get("eval_result") == status:
            n, reasons = out.get(r.get("id"), (0, []))
            reason = (r.get("fail_reason") or "").strip().replace("\n", " ")
            if reason and reason not in reasons:
                reasons.append(reason)
            out[r.get("id")] = (n + 1, reasons)
    return out


# -- formatting ---------------------------------------------------------------

fmt, secs, delta, pt_delta = F.flt, F.secs, F.signed_pct, F.signed_pt


def table(header, rows, dirs=None, aligns=None, dim_cols=()):
    """A report table (markdown or box-drawing, by the report format); see report.Table."""
    if rows and any(h in ("Δ", "\u0394") for h in header):
        keep = []
        for i, h in enumerate(header):
            if h in ("Δ", "\u0394") and all(str(r[i]).strip() in (F.DASH, "–", "-", "base", "") for r in rows):
                continue
            keep.append(i)
        if len(keep) < len(header):
            header = [header[i] for i in keep]
            aligns = [aligns[i] for i in keep] if aligns else None
            dirs = {new_i: dirs[old_i] for new_i, old_i in enumerate(keep) if dirs and old_i in dirs} if dirs else None
            rows = [[r[i] for i in keep] for r in rows]
    return Table(header, rows, dirs=dirs, aligns=aligns, dim_cols=dim_cols)


def labels(entries):
    """Short labels of the entries: the model names with their common prefix stripped (and the run note after), or the
    entries' own labels when two runs serve the same model name (run_labels)."""
    names = [decoded_model(e["name"], e.get("model_info")) for e in entries]
    if len(set(names)) != len(names):
        return [e["label"] for e in entries]
    return [with_note(n, e.get("note")) for n, e in zip(F.short_names(names), entries)]


def _pwf(s):
    """PASS/WARN/FAIL counts of one group in a cell: 1/5/0."""
    return "%d/%d/%d" % (s["pass"], s["warn"], s["fail"])


_REASONING_EST_KEYS = frozenset({"reasoning_share_pct", "reasoning_tok_p50", "reasoning_tok_p90"})


def client_cell(s, key, f):
    if key == "compaction_facts_pct":
        req = s.get("compaction_facts_required")
        if not req:
            return F.DASH
        found = s.get("compaction_facts_found") or 0
        return "%d/%d (%s)" % (found, req, F.pct(s.get("compaction_facts_pct")))
    est = bool(s.get("reasoning_share_est"))

    def one(k):
        val = s.get(k)
        text = f(val)
        return ("~" + text) if (est and k in _REASONING_EST_KEYS and val is not None) else text

    if isinstance(key, tuple):
        return " / ".join(one(k) for k in key)
    return one(key)


def _primary_key(key):
    """Return the primary metric key from a single key or tuple of keys."""
    if isinstance(key, tuple):
        return key[len(key) // 2] if len(key) == 3 else key[0]
    return key


def client_delta(s, b, key, kind):
    """The change of a metric against the baseline's: signed text in a Cell styled by whether it is a gain.
    kind: pct (neutral), pct+ (higher is better), pct- (lower is better), pt (points, neutral)."""
    if kind is None or not b:
        return ""
    k = _primary_key(key)
    val = s.get(k)
    base_val = b.get(k)
    approx = k in _REASONING_EST_KEYS and bool(s.get("reasoning_share_est")) != bool(b.get("reasoning_share_est"))
    if kind == "pt":
        return F.delta_cell(val, base_val, higher_is_better=None, unit="pt", approx=approx)
    better = "up" if kind == "pct+" else "down" if kind == "pct-" else None
    return F.delta_cell(val, base_val, higher_is_better=better, unit="%", approx=approx)


# Client metrics: (label, key, format, compare): compare shows the change against a baseline (see client_delta).
CLIENT_ROWS = [
    ("Requests", "requests", F.num, None),
    ("Wall time (sum of requests)", "wall_s", secs, "pct-"),
    ("TTFT p50 / p90", ("ttft_p50", "ttft_p90"), secs, "pct-"),
    ("Time to first answer p50 / p90", ("ttfa_p50", "ttfa_p90"), secs, "pct-"),
    ("Request time p50 / p90", ("e2e_p50", "e2e_p90"), secs, "pct-"),
    ("Prompt tokens", "in", F.num, "pct"),
    ("Cache hit (cached \u00f7 prompt)", "cache", lambda v: F.pct(v, ".1f"), "pt"),
    ("Cache efficiency (cached \u00f7 cacheable)", "cache_efficiency_pct", lambda v: F.pct(v, ".1f"), "pt"),
    ("Output tokens", "out", F.num, "pct"),
    ("Output per request", "out_per_req", F.num, "pct"),
    ("Output vs recorded", "output_vs_recorded", lambda v: ("\u00d7%.2f" % v) if v is not None else F.DASH, "pct"),
    ("Reasoning share of output", "reasoning_share_pct", lambda v: F.pct(v, ".1f"), "pt"),
    ("Reasoning tokens per request p50 / p90", ("reasoning_tok_p50", "reasoning_tok_p90"), F.num, "pct"),
    ("Answers cut by thinking", "cut_by_thinking", F.num, "pct-"),
    ("Compaction facts kept", "compaction_facts_pct", lambda v: F.pct(v, ".0f"), "pt"),
    ("Decode tok/s (client)", "client_tps", lambda v: fmt(v, ".1f"), "pct+"),
    ("End-to-end tok/s", "e2e_tps", lambda v: fmt(v, ".1f"), "pct+"),
    ("Chunk gap p50 / p99 (median over requests)", ("gap_p50_ms", "gap_p99_ms"), F.ms, "pct-"),
    ("Longest gap", "gap_max_ms", F.ms, "pct-"),
    ("Requests with a gap over 1 s", "gap_over_1s_reqs", F.num, "pct-"),
    ("Native decode tok/s p25 / p50 / p75", ("native_dec_p25", "native_dec_p50", "native_dec_p75"),
     lambda v: fmt(v, ".1f"), "pct+"),
    ("Native prefill tok/s p50", "native_pre_p50", lambda v: fmt(v, ".0f"), "pct+"),
    ("Draft acceptance", "draft_acc", lambda v: F.pct(v, ".1f"), "pt"),
]


# Optional rows shown only when at least one run has a non-None value for the gate key.
NATIVE_ROWS = {
    "Chunk gap p50 / p99 (median over requests)": "gap_over_1s_reqs",
    "Longest gap": "gap_over_1s_reqs",
    "Requests with a gap over 1 s": "gap_over_1s_reqs",
    "Native decode tok/s p25 / p50 / p75": "native_dec_p50",
    "Native prefill tok/s p50": "native_pre_p50",
    "Draft acceptance": "draft_acc",
}


def _client_rows(*runs):
    """CLIENT_ROWS without the native speed rows no run in `runs` has a value for (a server that reports none),
    and without conditional rows (Time to first answer, Output vs recorded, reasoning rows) when absent."""
    has_reasoning = any(r and (r.get("reasoning_share_pct") or 0) > 0 for r in runs)
    rows = []
    for row in CLIENT_ROWS:
        lbl = row[0]
        if lbl in NATIVE_ROWS and not any(r and r.get(NATIVE_ROWS[lbl]) is not None for r in runs):
            continue
        if lbl == "Time to first answer p50 / p90" and not any(r and r.get("ttfa_differs") for r in runs):
            continue
        if lbl == "Output vs recorded" and not any(r and r.get("output_vs_recorded") is not None for r in runs):
            continue
        if lbl in ("Reasoning share of output", "Reasoning tokens per request p50 / p90") and not has_reasoning:
            continue
        if lbl == "Answers cut by thinking" and not (
            has_reasoning or any(r and (r.get("cut_by_thinking") or 0) > 0 for r in runs)
        ):
            continue
        if lbl == "Compaction facts kept" and not any(r and r.get("compaction_facts_required") for r in runs):
            continue
        rows.append(row)
    return rows


def _label_cell(label):
    """A metric name; its parenthetical (the unit or definition) is italic in markdown."""
    if isinstance(label, Cell):
        return label
    head, sep, rest = label.partition(" (")
    return Cell(label, md=head + " *(" + rest + "*" if sep else None)


def _extra_rows(s):
    """Skipped requests, and requests whose server telemetry was dropped (not when the server gives none at all)."""
    drops = s["drops"] if s["drops"] < s["requests"] else 0
    return [(label, F.num(n)) for label, n in (("Skipped", s["skip"]), ("Telemetry drops", drops)) if n]


def _mcnemar_delta_data(t_pct, b_pct, b_disc, c_disc):
    """Return ``{"pt", "mcnemar_p", "significant"}`` for two paired shares."""
    if t_pct is None or b_pct is None:
        return {"pt": None, "mcnemar_p": None, "significant": False}
    diff = t_pct - b_pct
    p = S.mcnemar(b_disc, c_disc)
    sig = bool(p is not None and p < 0.05 and abs(diff) >= 0.05)
    return {"pt": diff, "mcnemar_p": p, "significant": sig}


def _share_delta_cell(d):
    """Format a ``_mcnemar_delta_data`` dict as a styled ``Cell`` (or ``""`` when undefined)."""
    if d["pt"] is None:
        return ""
    diff = d["pt"]
    text = "+0.0 pt" if abs(diff) < 0.05 else "%+.1f pt" % diff
    if not d["significant"]:
        return Cell(text, "dim")
    return Cell(text + "*", "good" if diff > 0 else "bad")


def _mcnemar_delta_cell(t_pct, b_pct, b_disc, c_disc):
    """Point change between two paired shares, marked and colored only when exact McNemar p < 0.05."""
    return _share_delta_cell(_mcnemar_delta_data(t_pct, b_pct, b_disc, c_disc))


def _ci_to_pct(ci):
    """Convert a ``(lo_ratio, hi_ratio)`` confidence interval into ``[lo_pct, hi_pct]``, or ``None``."""
    return [(ci[0] - 1.0) * 100.0, (ci[1] - 1.0) * 100.0] if ci is not None else None


def fmt_ci_pct(lo_ratio, hi_ratio):
    """Format a ratio bootstrap interval as signed percentage change (` (+16..+21)` or ` (+1.9..+2.1)`)."""
    lo, hi = _ci_to_pct((lo_ratio, hi_ratio))
    if abs(lo) < 10.0 and abs(hi) < 10.0:
        f = lambda x: "%+.1f" % (0.0 if abs(x) < 0.05 else x)
        return " (%s..%s)" % (f(lo), f(hi))
    f = lambda x: ("%+d" % round(x)) if round(x) else "0"
    return " (%s..%s)" % (f(lo), f(hi))


def _speed_delta_cell(old_delta, comp):
    """Attach a 95% bootstrap interval to `old_delta`; colored and marked `*` only when CI excludes 1.0."""
    if comp is None or str(old_delta) == F.DASH:
        return Cell(F.DASH, "dim")
    base_text = str(old_delta)
    tail = fmt_ci_pct(*comp["ci"]) if comp["ci"] is not None else ""
    if comp["significant"] and old_delta.style in ("good", "bad"):
        return Cell(base_text + "*", old_delta.style, tail=tail)
    return Cell(base_text, "dim", tail=tail)


def _unpaused(getter):
    """Wrap a getter to exclude requests during which the server paused."""
    return lambda r: (None, False) if perf.server_paused_ms(r) is not None else getter(r)


def _total_ms(r):
    """Request wall duration in ms on the client clock."""
    v = r.get("total_ms")
    return (float(v), False) if v and v > 0 else (None, False)


def _ttft_ms(r):
    """Time to first token in ms on the client clock."""
    v = r.get("ttft_ms")
    return (float(v), False) if v and v > 0 else (None, False)


def _client_decode_pair(r):
    """Client-clock (output tokens, generation seconds), reported as an estimate."""
    ttft, tot = r.get("ttft_ms"), r.get("total_ms")
    if ttft is not None and tot is not None and tot > 0:
        return (float(r.get("tokens") or 0), max(tot - ttft, 0) / 1000.0), True
    return None, True


def _e2e_pair(r):
    """Client-clock (output tokens, wall seconds), reported as an estimate."""
    tot = r.get("total_ms")
    if tot and tot > 0:
        return (float(r.get("tokens") or 0), tot / 1000.0), True
    return None, True


_SPEED_ROWS = {
    "Wall time (sum of requests)": ("wall time", _unpaused(_total_ms), S.ratio_of_sums),
    "TTFT p50 / p90": ("TTFT", _unpaused(_ttft_ms), S.ratio_of_medians),
    "Request time p50 / p90": ("request time", _unpaused(_total_ms), S.ratio_of_medians),
    "Decode tok/s (client)": ("client decode", _unpaused(_client_decode_pair), S.ratio_of_rates),
    "End-to-end tok/s": ("e2e tok/s", _unpaused(_e2e_pair), S.ratio_of_rates),
    "Native decode tok/s p25 / p50 / p75": ("native decode", R.request_decode_speed, S.ratio_of_medians),
    "Native prefill tok/s p50": ("native prefill", R.request_prefill_speed, S.ratio_of_medians),
}


def _speed_comparison_for(label, this_results, base_results):
    """Return ``(speed_comparison, excluded_count)`` for speed row ``label`` across paired requests."""
    _, getter, stat_fn = _SPEED_ROWS[label]
    pairs, excl = S.paired_values(this_results, base_results, getter)
    return S.speed_comparison(pairs, stat=stat_fn), excl


def client_table(s, b, name, base_name, shares=None, this_results=None, base_results=None):
    """Per-run vertical metrics view, against the baseline's numbers when there is one. `shares`: verdict, share,
    and --reference rows `[(label, baseline cell, this cell, change)]` inserted under Requests (with a baseline,
    columns 1-3; single run, column 2)."""
    extra = _extra_rows(s)
    if b:
        excluded_notes = []
        rows = []
        for label, key, f, kind in _client_rows(s, b):
            dcell = client_delta(s, b, key, kind)
            if label in _SPEED_ROWS and this_results is not None and base_results is not None:
                short_lbl = _SPEED_ROWS[label][0]
                comp, excl = _speed_comparison_for(label, this_results, base_results)
                if excl:
                    excluded_notes.append("%s %d" % (short_lbl, excl))
                dcell = _speed_delta_cell(dcell, comp)
            rows.append([_label_cell(label), client_cell(b, key, f), client_cell(s, key, f), dcell])
        rows[1:1] = [[_label_cell(label), bc, tc, d] for label, bc, tc, d in shares or []]
        rows += [[l, "", v, ""] for l, v in extra]
        head = R.clip(base_name, 32) if base_name else "Baseline"
        shrink = (("\u0394", report.col_no_tail(rows, 3, "\u0394")),
                  (name, report.col_no_tail(rows, 2, name)),
                  (head, report.col_no_tail(rows, 1, head)),
                  ("Metric", 10))
        n_common = (sum(1 for _ in S.common_pairs(this_results, base_results))
                    if this_results is not None and base_results is not None else s["requests"])
        ctx_tail = ("; context rows count calls, not requests: no paired test"
                    if any(label in _CONTEXT_LABELS for label, *_ in (shares or ())) else "")
        excl_tail = ("; left out of paired \u0394 (missing or mixed native/estimate): "
                     + ", ".join(excluded_notes)) if excluded_notes else ""
        sig_tui = (
            "\u0394 in color (*): significant at 95%% (paired by request, %d common requests); "
            "dim: within noise%s%s" % (n_common, ctx_tail, excl_tail)
        )
        sig_md = (
            "*\u0394 marked \\*: significant at 95%% (paired by request, %d common requests); "
            "unmarked: within noise%s%s*" % (n_common, ctx_tail, excl_tail.replace("*", "\\*"))
        )
        tbl = Table(["Metric", head, name, "\u0394"], rows, aligns=["l", "r", "r", "r"], shrink=shrink)
        sig_note = report.wider_terminals_note(tbl, sig_tui, md=sig_md)
        out = [tbl, Note("Baseline: %s." % base_name), sig_note]
        if s.get("stalled_note"):
            out.append(Note(s["stalled_note"]))
        if s.get("long_answers_note"):
            out.append(Note(s["long_answers_note"]))
        return out
    rows = [[_label_cell(label), client_cell(s, key, f)] for label, key, f, _ in _client_rows(s)]
    rows[1:1] = [[_label_cell(label), v] for label, _, v, _ in shares or []]
    rows += [[l, v] for l, v in extra]
    out = [Table(["Metric", "Value"], rows, aligns=["l", "r"],
                 shrink=(("Value", report.col_no_tail(rows, 1, "Value")), ("Metric", 10)))]
    if s.get("stalled_note"):
        out.append(Note(s["stalled_note"]))
    if s.get("long_answers_note"):
        out.append(Note(s["long_answers_note"]))
    return out


def _pred_not_fail(r):
    return None if r.get("eval_result") == "SKIP" else r.get("eval_result") != "FAIL"


_SHARE_SPECS = (
    ("PASS %", "pass_pct", R.pred_pass, True),
    ("Not FAIL %", "not_fail_pct", _pred_not_fail, False),
    ("Same tools as recorded %", "same_tools_pct", R.pred_same_tools, True),
    ("In line %", "in_line_pct", R.pred_in_line, True),
    ("Accepted tool %", "accepted_tool_pct", R.pred_accepted_tool, True),
    ("On target %", "on_target_pct", R.pred_on_target, True),
)
_OPTIONAL_SHARES = frozenset({"accepted_tool_pct", "on_target_pct"})


def _share_delta(this_results, base_results, pred):
    """Return ``(kb, nb, kt, nt, mcnemar_delta_dict)`` for paired share predicate ``pred``."""
    kb, nb = R.bool_counts(base_results, pred)
    kt, nt = R.bool_counts(this_results, pred)
    b_pct = 100.0 * kb / nb if nb else None
    t_pct = 100.0 * kt / nt if nt else None
    b_disc, c_disc = S.discordant(this_results, base_results, pred)
    return kb, nb, kt, nt, _mcnemar_delta_data(t_pct, b_pct, b_disc, c_disc)


def single_share_rows(results):
    """Share rows with 95% Wilson intervals for a single-run Metrics table (no P/W/F)."""
    rows = []
    for label, _, pred, in_single in _SHARE_SPECS:
        if not in_single:
            continue
        k, n = R.bool_counts(results, pred)
        if n:
            rows.append((label, "", R.share_cell(k, n), ""))
    return rows


def share_rows(this_results, base_results):
    """The Metrics rows only the verdicts can give: P/W/F, PASS %, Not FAIL %, same tools as recorded, in line;
    each share with its 95% Wilson interval and exact McNemar change in percentage points."""
    def pwf(rs):
        c = R.verdict_counts(rs)
        return "%d/%d/%d" % (c["PASS"], c["WARN"], c["FAIL"])
    rows = [("P/W/F", pwf(base_results), pwf(this_results), "")]
    for label, out_key, pred, _ in _SHARE_SPECS:
        kb, nb, kt, nt, delta_d = _share_delta(this_results, base_results, pred)
        if out_key in _OPTIONAL_SHARES and not nb and not nt:
            continue
        rows.append((label, R.share_cell(kb, nb), R.share_cell(kt, nt), _share_delta_cell(delta_d)))
    return rows


def _count_share_cell(k, n):
    """`k/n (pct%)` for a per-tool row, or dash when n == 0."""
    return "%d/%d (%s)" % (k, n, F.pct(100.0 * k / n)) if n else F.DASH


def _by_tool_rows(label, ref_key, this_results, base_results, t_groups, b_groups):
    """Heading row followed by indented per-tool sub-rows (top 5 by baseline count descending, rest in `other`)."""
    b_map = {tool: (k, n) for tool, k, n in (b_groups or [])}
    t_map = {tool: (k, n) for tool, k, n in (t_groups or [])}
    if base_results is not None:
        ordered = sorted(set(b_map) | set(t_map),
                         key=lambda tool: (-b_map.get(tool, (0, 0))[1], -t_map.get(tool, (0, 0))[1], tool))
    else:
        ordered = sorted(t_map, key=lambda tool: (-t_map[tool][1], tool))
    if not ordered:
        return []
    buckets = [(tool, {tool}) for tool in ordered[:5]]
    if len(ordered) > 5:
        buckets.append(("other", set(ordered[5:])))
    rows = [(label, "", "", "")]
    for name, tool_set in buckets:
        pred = lambda r, k=ref_key, ts=tool_set: (
            bool(r["ref"][k])
            if (r.get("ref") and r["ref"].get("ok") and (r["ref"].get("first") or grading.TEXT_ONLY) in ts)
            else None
        )
        kt, nt = R.bool_counts(this_results, pred)
        tcell = _count_share_cell(kt, nt)
        if base_results is not None:
            kb, nb = R.bool_counts(base_results, pred)
            bcell = _count_share_cell(kb, nb)
            b_pct = 100.0 * kb / nb if nb else None
            t_pct = 100.0 * kt / nt if nt else None
            b_disc, c_disc = S.discordant(this_results, base_results, pred)
            dcell = _mcnemar_delta_cell(t_pct, b_pct, b_disc, c_disc)
        else:
            bcell, dcell = "", ""
        rows.append((Cell("  " + name, md="\u21b3 " + name), bcell, tcell, dcell))
    return rows


def context_totals(results):
    """Sum reference-free context-check counts across finished non-SKIP/non-error results."""
    totals = {"checked": 0, "edits": 0, "edit_ok": 0, "edit_fuzzy": 0,
              "edit_no_match": 0, "edit_unseen_file": 0, "edit_noop": 0,
              "paths": 0, "path_ok": 0, "path_unknown": 0}
    for r in results or ():
        if r.get("eval_result") == "SKIP" or r.get("error"):
            continue
        ctx = r.get("context")
        if not isinstance(ctx, dict):
            continue
        for k in totals:
            totals[k] += ctx.get(k) or 0
    return totals


_CONTEXT_SPECS = (
    ("Edits that match seen text %", "edit_ok_pct", "edit_ok", "edits", "Edits that match seen text"),
    ("Paths known %", "path_ok_pct", "path_ok", "paths", "Paths known"),
)
_CONTEXT_LABELS = frozenset(spec[0] for spec in _CONTEXT_SPECS)


def share_data(results):
    """The shares of the Metrics rows as `R.share_dict`s (k, n, pct, 95% Wilson ci): `pass`, `not_fail`, `same_tools`,
    `in_line`, `accepted_tool`, `on_target`, then `edit_ok` and `path_ok` of the checked calls."""
    out = {key[:-len("_pct")]: R.share_dict(*R.bool_counts(results, pred)) for _, key, pred, _ in _SHARE_SPECS}
    ctx = context_totals(results)
    for _, key, ok_key, den_key, _ in _CONTEXT_SPECS:
        out[key[:-len("_pct")]] = R.share_dict(ctx[ok_key], ctx[den_key])
    return out


def reference_share_data(results):
    """The `vs reference` shares (`ref.ROWS` of kind pct: step, tools, targets, calls, text) as `R.share_dict`s, or
    None when no result was judged against a reference."""
    if ref.stats(results) is None:
        return None
    return {key: R.share_dict(*R.bool_counts(results, R.pred_ref(key))) for _, key, kind in ref.ROWS if kind == "pct"}


def _context_delta_pt(tk, tn, bk, bn):
    """Return percentage-point difference ``100 * tk/tn - 100 * bk/bn``, or ``None`` if either denominator is 0."""
    return (100.0 * tk / tn - 100.0 * bk / bn) if (tn and bn) else None


def context_rows(this_results, base_results=None):
    """Metrics rows for reference-free context checks (`Edits that match seen text %`, `Paths known %`),
    shown when any call was checked on either side."""
    t = context_totals(this_results)
    b = context_totals(base_results) if base_results is not None else None
    rows = []
    for label, _, ok_key, den_key, _ in _CONTEXT_SPECS:
        tn = t[den_key]
        bn = b[den_key] if b is not None else 0
        if not tn and not bn:
            continue
        tk = t[ok_key]
        tcell = R.share_cell(tk, tn, show_count=True)
        if b is not None:
            bk = b[ok_key]
            bcell = R.share_cell(bk, bn, show_count=True)
            diff = _context_delta_pt(tk, tn, bk, bn)
            dcell = Cell("%+.1f pt" % diff, "dim") if diff is not None else Cell(F.DASH, "dim")
        else:
            bcell, dcell = "", ""
        rows.append((label, bcell, tcell, dcell))
    return rows


def recorded_context_note(rec, shown_rows=None):
    """One-line yardstick note showing recorded rates for `shown_rows` (or all context rows if None), or None."""
    if not isinstance(rec, dict):
        return None
    shown = {row[0] for row in shown_rows} if shown_rows is not None else _CONTEXT_LABELS
    parts = []
    for label, _, ok_key, den_key, phrase in _CONTEXT_SPECS:
        if label not in shown or not rec.get(den_key):
            continue
        k, n = rec.get(ok_key) or 0, rec[den_key]
        head = phrase if not parts else phrase.lower()
        parts.append("%s \u2014 recorded: %d%% (%d/%d)" % (head, round(100.0 * k / n), k, n))
    return "; ".join(parts) + "." if parts else None


def own_summary_results(results):
    """The results of a --own-compaction run whose prompt carried the summary the model wrote at the compaction (the
    epoch the mode changes); everything else in the run is still the recorded history."""
    return [r for r in (results or ()) if isinstance(r, dict) and r.get("own_summary")]


def _share(triple):
    """A (k, n, pct) share triple as a dict, or None."""
    return None if triple is None else {"k": triple[0], "n": triple[1], "pct": triple[2]}


def _own_pair_share(this_results, base_results, pred):
    """This run's and the baseline's counts of one predicate over the paired requests, as a dict."""
    kb, nb = R.bool_counts(base_results, pred)
    kt, nt = R.bool_counts(this_results, pred)
    return {"this_k": kt, "this_n": nt, "base_k": kb, "base_n": nb}


def own_compaction_split(results, base_results=None):
    """The own-summary part of a run as data (the `own_compaction` object of `--report-format json`, and what the
    report's block draws its numbers from): None when nothing ran on the model's own summary. With `base_results`,
    the paired figures over the requests both sides have."""
    own = own_summary_results(results)
    if not own:
        return None
    il = R.in_line_share(own)
    ctx = context_totals(own)
    out = {
        "requests": len(own),
        "verdicts": R.verdict_counts(own),
        "same_tools_pct": R.tools_agreement(own),
        "in_line": _share(il),
        "skipped_after_failure": sum(1 for r in own if r.get("eval_result") == "SKIP"
                                     and "own compaction" in (r.get("fail_reason") or "")),
        "context": ctx if (ctx["edits"] or ctx["paths"]) else None,
    }
    if base_results is not None:
        base_ids = {r["id"] for r in own}
        bown_by_id = {r["id"]: r for r in (base_results or ()) if r.get("id") in base_ids}
        paired = [r for r in own if r["id"] in bown_by_id]
        if paired:
            bpaired = [bown_by_id[r["id"]] for r in paired]
            il_t, il_b = R.in_line_share(paired), R.in_line_share(bpaired)
            out["paired_requests"] = len(paired)
            out["paired"] = {
                "in_line": {"this": _share(il_t), "base": _share(il_b)},
                "not_fail": _own_pair_share(paired, bpaired, _pred_not_fail),
                "fail": _own_pair_share(paired, bpaired, R.pred_fail),
                "context": {"this": context_totals(paired), "base": context_totals(bpaired)},
            }
    return out


def _own_delta_row(label, pred, this_results, base_results):
    """One paired row: k/n (pct) on both sides and the exact McNemar change in points."""
    kb, nb, kt, nt, d = _share_delta(this_results, base_results, pred)
    return (label, R.share_cell(kb, nb, show_count=True), R.share_cell(kt, nt, show_count=True), _share_delta_cell(d))


def _own_halt_causes(every):
    """One clause per compaction of a `--own-compaction` run that left it without a summary to continue on: a
    compaction skipped before it was sent names its prompt and the server's context (its own SKIP reason), one the
    run could not go on from names its verdict, one that answered with nothing says so. A compaction that wrote a
    summary the requests after it were built on appears in none of them."""
    out = []
    for r in every or ():
        if r.get("kind") != "compaction":
            continue
        reason = r.get("fail_reason") or ""
        if reason.startswith("own compaction"):  # itself held back by an earlier compaction's halt
            continue
        if r.get("eval_result") == "SKIP":
            out.append("%s was skipped before it was sent (%s)" % (r.get("id"), reason or "it was never sent"))
        elif r.get("error") or r.get("eval_result") == "FAIL":
            out.append("%s %s (%s)" % (r.get("id"), r.get("eval_result") or "error",
                                       reason or r.get("error") or "a broken answer"))
        elif not ((r.get("content") or "") + (r.get("text") or "")).strip():
            out.append("%s answered with no summary" % r.get("id"))
    return out


def own_compaction_blocks(this_results, base_results=None, all_results=None):
    """The `### Own compaction` blocks of a --own-compaction run: its own counts line for the requests that ran on
    the summary the model wrote, the halt line when a compaction gave none, and with a baseline the paired
    difference restricted to exactly those turns. Empty for an ordinary run, so every other report is untouched.

    The count line counts the requests of the own subset that were really sent: a request the mode skipped, for
    whatever reason, never ran on the model's summary, and the subset skipped because a compaction failed is the
    Note's business below, not a number in the count line. When none of them ran the counts line names what stopped
    the mode, and the paired table is not shown at all: with nothing built on the model's own summary there is no
    own-vs-recorded difference to show, and a row of +0.0 pt would read as "its own summaries are indistinguishable
    from the recording's" — the one thing this mode must never say when it never ran."""
    own = own_summary_results(this_results)
    if not own:
        return []
    every = all_results if all_results is not None else this_results
    halted = [r for r in every if r.get("eval_result") == "SKIP" and "own compaction" in (r.get("fail_reason") or "")]
    ran = [r for r in own if r.get("eval_result") != "SKIP"]
    causes = _own_halt_causes(every) if not ran else []
    head = "%d of %d requests ran on the summary this model wrote at the compaction (--own-compaction)" % (
        len(ran), len(every))
    if ran:
        head += "; every other request is the recorded history."
    elif causes:
        head += (": %s, so the mode never ran and every request of this run carries the recorded summary."
                 % "; ".join(causes))
    elif any(r.get("kind") == "compaction" and r.get("eval_result") == "PASS"
             and ((r.get("content") or "") + (r.get("text") or "")).strip() for r in every):
        head += ": the mode produced no request of its own, so every request of this run carries the recorded summary."
    else:
        reasons = sorted({r.get("fail_reason") or "it was skipped" for r in own
                          if r.get("eval_result") == "SKIP"})
        first = reasons[0] if reasons else "it was skipped"
        head += (": none of the requests whose prompt would have carried it was sent (%s%s), so the mode never ran "
                 "and every request of this run carries the recorded summary."
                 % (first, " and %d other reason%s" % (len(reasons) - 1, "" if len(reasons) == 2 else "s")
                     if len(reasons) > 1 else ""))
    out = [report.Line(head),
           R.counts_line(R.verdict_counts(own), R.tools_agreement(own),
                         R.in_line_share(own), R.on_target_share(own))]
    if halted:
        out.append(Note("%d request%s whose prompt would have carried that summary %s skipped (%s): the session "
                        "could not have gone on as recorded."
                        % (len(halted), "" if len(halted) == 1 else "s",
                           "was" if len(halted) == 1 else "were", halted[0].get("fail_reason"))))
    if not ran:  # no paired difference of this mode exists to show, whatever the baseline holds
        if base_results is not None:
            out.append(Note("%sthe mode did not run, so pairing this run with the baseline says nothing about the "
                            "effect of the model's own summary: none of the requests it was going to build was sent."
                            % ("%s: " % "; ".join(causes) if causes else "")))
        return out
    bown_by_id = {r["id"]: r for r in (base_results or ()) if r.get("id") in {r["id"] for r in own}}
    if not bown_by_id:
        if base_results is not None:
            out.append(Note("the baseline has none of these requests, so there is nothing to pair."))
        return out
    paired = [r for r in own if r["id"] in bown_by_id]
    bpaired = [bown_by_id[r["id"]] for r in paired]  # the same requests, in this run's order: a paired difference
    both_own = bool(own_summary_results(bpaired))
    out.append(report.Line("own compaction vs %s: the difference below is over the %d requests both runs have, this "
                           "one built on the summary the model wrote, the baseline on %s."
                           % ("own compaction" if both_own else "teacher-forced", len(paired),
                              "its own summary" if both_own else "the recorded one")))
    rows = [_own_delta_row("In line with reference models", R.pred_in_line, paired, bpaired),
            _own_delta_row("Not FAIL", _pred_not_fail, paired, bpaired),
            _own_delta_row("FAIL", R.pred_fail, paired, bpaired)]
    rows += context_rows(paired, bpaired)
    out.append(Table(["Own epoch", "Baseline", "This run", "\u0394"], rows, aligns=["l", "r", "r", "r"]))
    return out


def _pred_stable_calls(floor):
    """Return a predicate selecting turns stable in ``floor`` and yielding whether ``calls`` matched."""
    return lambda r: (
        bool(r["ref"]["calls"])
        if (r.get("ref") and r["ref"].get("ok") and floor.is_stable(r.get("id"), "calls"))
        else None
    )


def reference_rows(this_results, base_results=None, floor=None):
    """The Metrics rows of the agreement with the --reference run, [(label, baseline cell, this cell, change)]; empty when
    the results were not judged against one."""
    t = ref.stats(this_results, floor=floor)
    if t is None:
        return []
    b = ref.stats(base_results, floor=floor) if base_results else None
    rows = []
    for label, key, kind in ref.ROWS:
        if kind == "pct":
            pred = R.pred_ref(key)
            floor_pct = floor.level_mean(key) if (floor is not None and key in noise.LEVELS) else None
            kt, nt = R.bool_counts(this_results, pred)
            t_extra = (noise.floor_share_text(100.0 * kt / nt, floor_pct, short=True) or "") if nt else ""
            tcell = R.share_cell(kt, nt, extra_tail=t_extra)
            if b:
                kb, nb = R.bool_counts(base_results, pred)
                b_extra = (noise.floor_share_text(100.0 * kb / nb, floor_pct, short=True) or "") if nb else ""
                bcell = R.share_cell(kb, nb, extra_tail=b_extra)
                b_disc, c_disc = S.discordant(this_results, base_results, pred)
                dcell = _mcnemar_delta_cell(t[key], b[key], b_disc, c_disc)
            else:
                bcell, dcell = "", ""
            rows.append((label, bcell, tcell, dcell))
            if floor is not None and key == "calls":
                spred = _pred_stable_calls(floor)
                skt, snt = R.bool_counts(this_results, spred)
                stcell = R.share_cell(skt, snt)
                if b:
                    skb, snb = R.bool_counts(base_results, spred)
                    sbcell = R.share_cell(skb, snb)
                    sb_disc, sc_disc = S.discordant(this_results, base_results, spred)
                    sdcell = _mcnemar_delta_cell(t.get("calls_stable"), b.get("calls_stable"), sb_disc, sc_disc)
                else:
                    sbcell, sdcell = "", ""
                rows.append(("Same calls on stable turns %", sbcell, stcell, sdcell))
        else:
            bv = b[key] if b else None
            rows.append((label, ref.value_text(bv, kind) if b else "", ref.value_text(t[key], kind),
                         Cell(ref.delta_text(t[key], bv, kind), "dim") if b else ""))
    for label, key, ref_key in ref.BY_TOOL_ROWS:
        rows.extend(_by_tool_rows(label, ref_key, this_results, base_results if b else None,
                                  t[key], b[key] if b else None))
    return rows


def metric_deltas(this_results, base_results, s=None, b=None, floor=None):
    """Compute per-metric comparison deltas and significance tests matching ``client_table``."""
    s = s if s is not None else stats(this_results)
    b = b if b is not None else stats(base_results)
    deltas = {}
    for label, key, _, kind in _client_rows(s, b):
        if kind is None:
            continue
        k = _primary_key(key)
        val, base_val = s.get(k), b.get(k)
        if kind == "pt":
            deltas[k] = {"pt": R.pt_diff(val, base_val)}
            continue
        entry_d = {"pct": R.rel_pct(val, base_val)}
        if label in _SPEED_ROWS:
            comp, excl = _speed_comparison_for(label, this_results, base_results)
            entry_d["ci_pct"] = _ci_to_pct(comp["ci"] if comp is not None else None)
            entry_d["significant"] = bool(comp["significant"]) if comp is not None else False
            entry_d["excluded"] = excl
        deltas[k] = entry_d

    for _, out_key, pred, _ in _SHARE_SPECS:
        deltas[out_key] = _share_delta(this_results, base_results, pred)[4]

    tc, bc = context_totals(this_results), context_totals(base_results)
    for _, out_key, ok_key, den_key, _ in _CONTEXT_SPECS:
        tn, bn = tc[den_key], bc[den_key]
        if tn or bn:
            deltas[out_key] = {"pt": _context_delta_pt(tc[ok_key], tn, bc[ok_key], bn)}

    rt = ref.stats(this_results, floor=floor)
    rb = ref.stats(base_results, floor=floor) if rt is not None else None
    if rt is not None and rb is not None:
        r_deltas = {}
        for _, key, kind in ref.ROWS:
            if kind == "pct":
                b_disc, c_disc = S.discordant(this_results, base_results, R.pred_ref(key))
                r_deltas[key] = _mcnemar_delta_data(rt[key], rb[key], b_disc, c_disc)
            else:
                r_deltas[key] = {"diff": R.pt_diff(rt[key], rb[key])}
        if floor is not None:
            sb_disc, sc_disc = S.discordant(this_results, base_results, _pred_stable_calls(floor))
            r_deltas["calls_stable"] = _mcnemar_delta_data(
                rt.get("calls_stable"), rb.get("calls_stable"), sb_disc, sc_disc
            )
        deltas["reference"] = r_deltas
    return deltas


def fail_lines(results, title):
    """`- <title><test> failed N\u00d7: reasons` for each test with a FAIL."""
    lines = []
    for test, (n, reasons) in issues(results, "FAIL").items():
        why = "; ".join(r[:110] + ("\u2026" if len(r) > 110 else "") for r in reasons) or "no reason given"
        lines.append(f"- {title}{test} failed {n}\u00d7: {why}")
    return lines


def _comparison_view(all_res, comparison):
    """`(results, baseline results, note)` a run is shown with: the common requests of a comparison, and a line when
    the baseline shares none or only some of the requests."""
    if comparison is None:
        return all_res, None, None
    if not comparison:
        note = report.Line("no common requests with the baseline %s (baseline %d, this run %d): nothing to compare"
                           % (comparison.base["label"], comparison.n_base, comparison.n_this))
        return all_res, None, note
    note = None
    if comparison.partial:
        note = report.Line("compared on %d common requests (baseline %d, this run %d)"
                           % (len(comparison.ids), comparison.n_base, comparison.n_this))
    return comparison.this_results, comparison.base_results, note


def _result_head_blocks(e, all_res, ref_stats, titles, interrupted):
    """The headings, the verdict counts, the reference line and the notes that open a run's report."""
    out = []
    if titles:
        title = decoded_model(e["name"], e.get("model_info"))
        if e.get("repeat_label"):
            title += " \u00b7 " + e["repeat_label"]
        out += ["## " + title, "### Results"]
    out.append(R.counts_line(R.verdict_counts(all_res), R.tools_agreement(all_res),
                             R.in_line_share(all_res), R.on_target_share(all_res)))
    if e.get("accepted_ref_omitted"):
        out.append(Note(
            "On-target and accepted-tool shares omitted: this file is one of the reference runs "
            "in the checks sidecar."
        ))
    floor = e.get("noise_floor")
    if ref_stats:
        out.append(report.Line(ref.line(ref_stats, floor=floor)))
        cov_note = ref.coverage_note(ref_stats)
        if cov_note:
            out.append(report.Note(cov_note))
    if e.get("cache_warm_start"):
        prefix = "Warm cache start (%s)" % e["repeat_label"] if e.get("repeat_label") else "Warm cache start"
        out.append(Note(
            "%s: the server's cache may still hold the previous pass, so the first request's "
            "C%% and prefill are not cold figures." % prefix
        ))
    if interrupted:
        out.append(R.interrupted_line(interrupted, len(all_res)))
    return out


def _case_blocks(cases, cmp_note):
    """The case table blocks, with the comparison note after a leading `compared with:` note or before the cases."""
    if cases is None:
        return [cmp_note] if cmp_note else []
    c_list = cases if isinstance(cases, list) else [cases]
    if not cmp_note:
        return list(c_list)
    if c_list and isinstance(c_list[0], report.Note) and "compared with:" in str(c_list[0]):
        return [c_list[0], cmp_note] + c_list[1:]
    return [cmp_note] + c_list


def _anomaly_blocks(res, bres):
    """The anomalies by kind (with their recurring problems) and the anomaly list."""
    out = []
    table = R.anomaly_kind_table(res, base_results=bres)
    # the kinds table summarizes the list, so the list keeps every FAIL and a few examples of each WARN kind
    only_examples = table is not None and not report.is_chat() and not report.all_anomalies()
    items, hidden = R.short_anomalies(res) if only_examples else (R.anomalies(res), None)
    if table is not None:
        # a column that does not fit leaves its counts out of the table without a trace, so name the ones that went
        out += ["### Anomalies by kind", table,
                report.dropped_columns_note(table, "band and stream columns")] + R.anomaly_detail_blocks(res)
    if items and report.is_chat():  # the transcript already showed each one under its turn: list only the FAILs
        warns = sum(1 for _, v, _ in items if v == "WARN")
        items = [it for it in items if it[1] != "WARN"]
        if warns:
            out += ["### Anomalies", Note("%d WARN shown under their turns above%s." % (
                warns, "; the FAILs follow" if items else ""))]
            if items:
                out.append(R.anomaly_block(items))
            return out
    if items:
        out += ["### Anomalies", R.anomaly_block(items)]
        more = R.anomaly_more_note(hidden) if hidden else None
        if more:
            out.append(more)
    return out


def _suite_blocks(suite, all_res, comparison, token_view=None):
    """The extra block of a suite that has one: the depth table, or the canary rows (domain and tier). The suite
    decides, so a smoke run never grows either. The canary rows carry the token view when the run has one."""
    base = comparison.base["results"] if comparison else None
    out = []
    if depth_block.is_depth_suite(suite):
        block = depth_block.block(all_res, base)
        if block:
            out += ["### Depth"] + block
    if canary_block.is_canary_suite(suite):
        block = canary_block.block(all_res, base, token_view)
        if block:
            out += ["### Canary"] + block
    return out


def run_blocks(e, comparison=None, cases=None, titles=True, interrupted=None):
    """Report blocks for one finished (endpoint, model): its heading and `### Results` (the verdict counts, then the
    case table when given), the context breakdown, `### Metrics` (with the baseline's column and the change when
    there is a baseline.Comparison), the context bands, the anomalies by kind with their recurring problems when the
    run has enough of them, and the anomaly list. titles=False leaves out the two headings (the live terminal table
    printed them already)."""
    all_res = list(e["results"].values())
    res, bres, cmp_note = _comparison_view(all_res, comparison)
    floor = e.get("noise_floor")
    ref_stats = ref.stats(all_res, floor=floor)
    out = _result_head_blocks(e, all_res, ref_stats, titles, interrupted)
    out += _case_blocks(cases, cmp_note)
    out += _suite_blocks(e.get("suite"), all_res, comparison, e.get("token_view"))
    own_block = own_compaction_blocks(res, bres, all_results=all_res)
    if own_block:  # --own-compaction: the epoch that ran on the model's own summary, shown apart
        out += ["### Own compaction"] + own_block
    elif bres and own_summary_results(bres):
        out.append(report.Line("this run is teacher-forced; the baseline ran after the compaction on its own summary "
                               "(--own-compaction), so the two runs differ from that request on."))
    if e.get("parallel"):
        out += ["### Load"] + parallel.load_blocks(all_res, e["parallel"], salted=bool(e.get("cache_salt")))
    if comparison and bool(e.get("parallel")) != bool(comparison.base.get("parallel")):
        out.append(Note("Parallel vs sequential comparison: per-request speeds reflect concurrent load rather than "
                        "single-stream latency."))
    bd = R.breakdown_table(all_res, base_results=bres)
    if bd is not None:
        out += ["### By context", bd, report.wider_terminals_note(bd)]
        trends = R.breakdown_trend_block(all_res, base_results=bres, table=bd)
        if trends is not None:
            out.append(trends)
    s = stats(res)
    b = stats(bres) if bres else None
    if b and not b["requests"]:
        b = None
    base_label = comparison.base["label"] if b else None
    ctx_rows = context_rows(res, bres)
    metric_shares = (
        (share_rows(res, bres) + ctx_rows + reference_rows(res, bres, floor=floor))
        if b else (single_share_rows(res) + ctx_rows + reference_rows(res, floor=floor))
    )
    out += ["### Metrics"] + client_table(s, b, "This run" if b else e["label"], base_label,
                                          metric_shares,
                                          this_results=res if b else None, base_results=bres if b else None)
    if floor is not None and ref_stats:
        out.append(Note(noise.floor_note(floor)))
    if ctx_rows:
        rec_note = recorded_context_note(e.get("recorded_context"), shown_rows=ctx_rows)
        if rec_note:
            out.append(Note(rec_note))
    if s["paused_note"]:
        out.append(Note(s["paused_note"]))
    changes = R.verdict_changes(res, bres) if bres else []
    if changes:
        out += ["### Verdict changes", R.changes_block(changes)]
    return out + _anomaly_blocks(res, bres)


def md_renderer():
    """The terminal markdown renderer's argv: `mdcat --full-width` if installed, else `glow` at the terminal width,
    else None."""
    if shutil.which("mdcat"):
        return ["mdcat", "--full-width"]
    if shutil.which("glow"):
        return ["glow", "-w", str(shutil.get_terminal_size((100, 24)).columns), "-"]
    return None


def mdcat_usable(mdcat):
    return bool(mdcat and sys.stdout.isatty() and md_renderer())


def render(text, mdcat):
    """Markdown to stdout: through mdcat (or glow) when asked, installed and stdout is a terminal, else as is."""
    argv = md_renderer() if mdcat and sys.stdout.isatty() else None
    if argv:
        sys.stdout.flush()
        # the renderer writes to our stdout itself, so it sees the terminal and its width.
        if subprocess.run(argv, input=text, text=True).returncode == 0:
            return
    print(text)


def emit(blocks, mdcat=False):
    """Print report blocks in the selected report format: box-drawing tables, or markdown (through mdcat on a
    terminal when asked). The chat formats print markdown through mdcat when it can be used, else box-drawing tables."""
    if report.is_markdown() or (report.is_chat() and mdcat_usable(mdcat)):
        render("\n" + report.blocks_markdown(blocks) + "\n", mdcat)
    else:
        print("\n" + report.blocks_tui(blocks) + "\n")


# -- whole-run summary --------------------------------------------------------

def _runs_table(entries, bi, columns, cells, dirs=None):
    """Table with one row per model: `columns` after Model; cells(s, b, is_base) for each."""
    st = [stats(list(e["results"].values())) for e in entries]
    names = labels(entries)
    rows = []
    for i, (n, s) in enumerate(zip(names, st)):
        rows.append([Cell(n + (" *" if i == bi else ""), "id")] + cells(s, st[bi], i == bi))
    return table(["Model"] + columns, rows, dirs=dirs, aligns=["l"] + ["r"] * len(columns))


def client_quality(entries, bi):
    def cells(c, bc, is_base):
        if not c["requests"]:
            return ["0"] + [F.DASH] * 3
        return [F.num(c["requests"]), F.num(c["pass"]), F.num(c["warn"]), Cell(F.num(c["fail"]), "fail" if c["fail"] else "")]
    return _runs_table(entries, bi, ["Requests", "PASS", "WARN", "FAIL"], cells)


def client_perf(entries, bi):
    def cells(c, bc, is_base):
        d = lambda k: "base" if is_base else delta(c[k], bc[k])
        return [secs(c["wall_s"]), d("wall_s"), f"{secs(c['ttft_p50'])} / {secs(c['ttft_p90'])}",
                f"{secs(c['e2e_p50'])} / {secs(c['e2e_p90'])}", F.num(c["out"]), d("out"),
                fmt(c["client_tps"], ".1f"), d("client_tps"), fmt(c["e2e_tps"], ".1f"), d("e2e_tps")]
    return _runs_table(entries, bi, ["Wall", "\u0394", "TTFT p50/p90", "Request p50/p90", "Out tok", "\u0394",
                                     "Client tok/s", "\u0394", "E2E tok/s", "\u0394"], cells,
                       dirs={2: "down", 8: "up", 10: "up"})


def bands_summary(entries, bi):
    """Per-band comparison across models (rows: band x model), deltas vs the baseline's same band; None when
    fewer than two bands have requests anywhere."""
    per = [dict(R.band_groups(list(e["results"].values()))) for e in entries]
    names = labels(entries)
    all_bands = {}
    for p in per:
        for lb in p:
            lo = int(lb.split("-")[0])
            all_bands[lo] = lb
    bands = [all_bands[lo] for lo in sorted(all_bands)]
    if len(bands) < 2:
        return None
    rows = []
    for lb in bands:
        bs = stats(per[bi][lb]) if lb in per[bi] else None
        for i, (n, p) in enumerate(zip(names, per)):
            if lb not in p:
                continue
            s = stats(p[lb])
            is_base = i == bi
            d = lambda k, better: "base" if is_base else (F.delta_cell(s[k], bs[k], better) if bs else Cell(F.DASH, "dim"))
            rows.append([lb, Cell(n + (" *" if is_base else ""), "id"), F.num(s["requests"]), _pwf(s),
                         secs(s["ttft_p50"]), d("ttft_p50", "down"), fmt(s["client_tps"], ".1f"), d("client_tps", "up"),
                         fmt(s["native_dec_p50"], ".1f"), d("native_dec_p50", "up"),
                         fmt(s["native_pre_p50"], ".0f"), d("native_pre_p50", "up")])
    return table(["Context", "Model", "Requests", "P/W/F", "TTFT p50", "\u0394", "Client tok/s", "\u0394",
                  "Native decode p50", "\u0394", "Native prefill p50", "\u0394"], rows,
                 dirs={5: "down", 7: "up", 9: "up", 11: "up"}, aligns=["l", "l"] + ["r"] * 10)


def summary_blocks(entries):
    """The comparison of several runs of one live run (or file) against the first, or None for fewer than two."""
    if len(entries) < 2:
        return None
    bi = 0
    base_e = entries[bi]
    def _count(e):
        res = e["results"]
        return len(res) if isinstance(res, dict) else len({r["id"] for r in res if isinstance(r, dict) and "id" in r})
    common = set.intersection(*(set(e["results"]) for e in entries))
    names = labels(entries)
    if len(entries) == 2:
        cmp_line = f"compared on {len(common)} common requests (baseline {_count(base_e)}, this run {_count(entries[1])})"
    else:
        parts = [f"baseline {_count(base_e)}"] + [f"{name} {_count(e)}" for name, e in zip(names[1:], entries[1:])]
        cmp_line = f"compared on {len(common)} common requests ({', '.join(parts)})"
    if not common:
        return [report.Line(cmp_line)]

    out = ["## Comparison"]
    if any(_count(e) != len(common) for e in entries):
        out.append(report.Line(cmp_line))
    common_entries = [dict(e, results={k: v for k, v in e["results"].items() if k in common}) for e in entries]
    names = labels(common_entries)
    out += [Note("Baseline: %s (marked *). SKIP is left out." % common_entries[bi]["label"]),
            "### Quality", client_quality(common_entries, bi),
            "### Performance (client side)", client_perf(common_entries, bi)]
    bt = bands_summary(common_entries, bi)
    if bt:
        out += ["### Per context band", bt]
    fails = []
    for e, n in zip(common_entries, names):
        fails += fail_lines(list(e["results"].values()), n + ": ")
    if fails:
        out += ["### Failures", "\n".join(fails)]
    return out


def print_summary(entries, mdcat=False):
    """Print the comparison to stdout; returns False when there was nothing to compare."""
    blocks = summary_blocks(entries)
    if blocks is None:
        return False
    emit(blocks, mdcat)
    return True


def print_perf(entries, mdcat=False):
    """Print the two perf tables (by context, prefill by append size) for all runs, the first being the baseline; deltas
    only with several runs. Returns False when there was nothing to show."""
    if len(entries) > 1:
        common = set.intersection(*(set(e["results"]) for e in entries))
        if not common:
            return False
        entries = [dict(e, results={k: v for k, v in e["results"].items() if k in common}) for e in entries]
    blocks = perf.perf_blocks(entries, 0)
    if not blocks:
        return False
    emit(blocks, mdcat)
    return True
