"""The pieces of a model's report that both formats share: the per-case row, the verdict counts line, the anomaly
list, the run header / "Run" section. Pure functions over result dicts (the runner's metrics, or those loaded from a
state) and report blocks; no printing here.
"""

import collections
import json
import os

from . import backend, report
from . import fmt as F
from . import stats as S
from .cases import depth as depth_cases
from .cases import grading
from .colors import Clr
from .report import Cell, Line, Note, Table

VERDICTS = ("PASS", "WARN", "FAIL", "SKIP")
MARKS = {"PASS": "✅ PASS", "WARN": "⚠️ WARN", "FAIL": "❌ FAIL", "SKIP": "⏭️ SKIP"}
REASON_MAX = 60


# -- cells ---------------------------------------------------------------------------------------------------

def verdict_cell(v):
    return Cell(MARKS.get(v, v or "?"), (v or "").lower())


def stream_label(m):
    """main/e0, a subagent's name, main/c0 for a compaction; '' for cases that are not replay requests."""
    stream = m.get("stream")
    if not stream:
        return ""
    if m.get("kind") == "compaction":
        return "%s/c%s" % (stream, m.get("epoch") or 0)
    return "%s/e%s" % (stream, m.get("epoch") or 0) if stream == "main" else str(stream)


def code_names(names):
    """Comma-separated tool names with each in inline code (markdown)."""
    parts = [n.strip() for n in names.split(",")]
    return ", ".join("`%s`" % n if n not in ("", "none") else n for n in parts)


def clip(text, n=REASON_MAX):
    text = " ".join(str(text or "").replace("`", "'").split())
    return text if len(text) <= n else text[:n - 1].rstrip() + "…"


def preview(m, limit=REASON_MAX):
    """One line of what the model answered: its prose, else the tool calls it made."""
    content = (m.get("content") or "").strip()
    if not content and not m.get("tool_calls"):
        content = (m.get("text") or "").strip()
        if content.startswith("[{"):
            try:
                calls = json.loads(content)
                names = [(c.get("function") or {}).get("name", "?") for c in calls]
                return "call " + ", ".join(names)
            except (ValueError, AttributeError):
                pass
    if content:
        return clip(content.replace("```json", "").replace("```", ""), limit)
    names = [(c.get("function") or {}).get("name", "?") for c in m.get("tool_calls") or []]
    return "call " + ", ".join(names) if names else ""


def _compaction_reason(m):
    """Return ``'compaction: K/N facts, M invented'`` when ``m['compaction']`` has required facts or invented ids."""
    comp = m.get("compaction")
    if not isinstance(comp, dict):
        return ""
    req = comp.get("required") or 0
    inv = comp.get("invented") or ()
    if not req and not inv:
        return ""
    if req:
        return "compaction: %d/%d facts, %d invented" % (comp.get("found") or 0, req, len(inv))
    return "compaction: %d invented" % len(inv)


def reason_cell(m, limit=REASON_MAX):
    """WARN, FAIL and SKIP: the reason; PASS: compaction summary stats or a one-line preview of the answer."""
    v, reason = m.get("eval_result"), m.get("fail_reason") or ""
    comp_str = _compaction_reason(m)
    if v in ("WARN", "FAIL", "SKIP"):
        if comp_str and "compaction:" not in reason:
            text = (comp_str + "; " + reason) if reason else comp_str
        else:
            text = reason
        return Cell(clip(text, limit), "dim" if v == "SKIP" else "")
    if comp_str:
        return Cell(clip(comp_str, limit), "dim")
    text = preview(m, limit)
    if text.startswith("call "):
        return Cell(clip(text, limit), md="call " + code_names(text[5:]))
    return Cell(clip(text, limit), "dim")


def live_line(m, label):
    """The stderr line of a finished case in the markdown format: `R004 main/e0 12.6k ctx · 0.57s · WARN siblings≠fdc`."""
    why = clip(m.get("fail_reason"), 50)
    return "%s %s %s ctx \u00b7 %s \u00b7 %s%s" % (str(m.get("id", "?")).split("_")[0], label, tokens_k(m.get("prompt_tokens")),
                                                  F.ms(m.get("ttft_ms")), m.get("eval_result") or "?",
                                                  " " + why if why else "")


def tokens_k(n):
    """A token count as 1536 -> '1.5k' (k = 1024, plain below 1024)."""
    n = n or 0
    return "%d" % n if n < 1024 else "%.1fk" % (n / 1024)


# -- the case table ----------------------------------------------------------------------------------------

def request_decode_speed(r):
    """(speed, is_estimate) for a result: native_decode_tps if present, else client-clock decode tok/s.
    Returns (None, False) if neither is available.
    """
    if r.get("native_decode_tps") is not None:
        return float(r["native_decode_tps"]), False
    out = r.get("tokens") or 0
    ttft = r.get("ttft_ms")
    total = r.get("total_ms")
    if out > 0 and ttft is not None and total is not None and total > ttft:
        gen_s = (total - ttft) / 1000.0
        return out / gen_s, True
    return None, False


MIN_NEW_TOKENS = 17  # "more than 16 new tokens": below it a prefill speed (and an append size) says nothing


def new_tokens(r):
    """New (uncached) prompt tokens of a result. With the server's cache count: prompt - cached. A server that reports
    none (LM Studio): prompt - the previous prompt of the same stream (`prev_prompt_tokens`, see fill_prev_prompts),
    clamped at 0; the whole prompt for a first request or when the previous prompt is larger."""
    prompt = r.get("prompt_tokens") or 0
    cached = r.get("cached_tokens")
    if cached is not None:
        return max(0, prompt - cached)
    prev = r.get("prev_prompt_tokens")
    if isinstance(prev, int) and 0 <= prev <= prompt:
        return prompt - prev
    return prompt


def estimates_new_tokens(r):
    """True when new_tokens(r) is the previous-prompt estimate (no cache reported, a previous prompt known)."""
    prev = r.get("prev_prompt_tokens")
    return r.get("cached_tokens") is None and isinstance(prev, int) and 0 <= prev <= (r.get("prompt_tokens") or 0)


def fill_prev_prompts(results):
    """Set `prev_prompt_tokens` on each result (in run order): the prompt of the previous request of its stream and
    epoch, absent for a first request and for a compaction (it expects no cache, as runner.note_finished). Computed
    again whenever a state is read, so old states get it too."""
    last = {}
    for r in results:
        r.pop("prev_prompt_tokens", None)
        prompt = r.get("prompt_tokens") or 0
        if r.get("error") or r.get("eval_result") == "SKIP" or prompt <= 0:
            continue
        if not r.get("stream"):
            continue  # smoke and sanity cases are independent requests, not one growing conversation
        key = (r.get("stream"), r.get("epoch"))
        if r.get("kind") == "compaction":
            continue
        if key in last:
            r["prev_prompt_tokens"] = last[key]
        last[key] = prompt
    return results


CACHE_MISS_MIN_EXPECTED = 4096
CACHE_MISS_RATIO = 0.5


def expected_cached(r):
    """Expected cached tokens of a completed request (previous prompt of its stream and epoch), or 0."""
    if r.get("eval_result") == "SKIP" or r.get("error") or (r.get("prompt_tokens") or 0) <= 0:
        return 0
    if r.get("kind") == "compaction":
        return 0
    prev = r.get("prev_prompt_tokens")
    return prev if isinstance(prev, int) and prev > 0 else 0


def is_cache_miss(r):
    """True when a completed request cached less than CACHE_MISS_RATIO of a >= CACHE_MISS_MIN_EXPECTED prefix."""
    expected = expected_cached(r)
    cached = r.get("cached_tokens")
    return expected >= CACHE_MISS_MIN_EXPECTED and cached is not None and cached < CACHE_MISS_RATIO * expected


def server_prefill_tps(r):
    """The server's own prefill tok/s of a result, or None. Also None under MIN_NEW_TOKENS new tokens, however exact
    the server's clock: over a handful of tokens (a cache hit) the figure times the request's fixed cost, not prefill.
    The state keeps what the server sent; this is the one place that decides whether it is a prefill speed."""
    tps = r.get("native_prefill_tps")
    return float(tps) if tps is not None and new_tokens(r) >= MIN_NEW_TOKENS else None


def has_prefill_to_time(r):
    """True when a result prefilled at least MIN_NEW_TOKENS new tokens, so a missing prefill speed is a gap."""
    return new_tokens(r) >= MIN_NEW_TOKENS


def request_prefill_speed(r):
    """(speed, is_estimate) for a result: the server's prefill speed if present, else client-clock prefill tok/s.
    (None, False) under MIN_NEW_TOKENS new tokens, from either source: a (nearly) fully cached request has no prefill
    to time."""
    if not has_prefill_to_time(r):
        return None, False
    if r.get("native_prefill_tps") is not None:
        return server_prefill_tps(r), False
    ttft = r.get("ttft_ms")
    if r.get("prompt_tokens") is not None and ttft is not None and ttft > 0:
        return (new_tokens(r) * 1000.0) / ttft, True
    return None, False


class CaseLayout:
    """Columns of the per-case table. The Model column only with several models, Stream only for replay requests,
    In / Out / C% / Prefill only when the server reported token counts."""

    def __init__(self, has_stats, multi=False, stream=False, reason_limit=REASON_MAX, base=False):
        self.has_stats, self.multi, self.stream, self.base = has_stats, multi, stream, base
        self.reason_limit = reason_limit
        h = ["Case"] + (["Model"] if multi else []) + (["Stream"] if stream else []) + ["TTFT", "Time"]
        h += ["In", "Out", "C%", "Decode", "Prefill"] if has_stats else ["Toks", "Decode"]
        # with a baseline: the per-request change right of the metrics, the baseline's verdict next to this one's
        self.delta_cols = (["\u0394Time", "\u0394Decode"] + (["\u0394Prefill"] if has_stats else [])) if base else []
        self.header = h + self.delta_cols + ["Verdict"] + (["Base"] if base else []) + ["Reason / Preview"]
        left = {"Case", "Model", "Stream", "Verdict", "Base", "Reason / Preview"}
        self.aligns = ["l" if c in left else "r" for c in self.header]
        self.dim_cols = [i for i, c in enumerate(self.header) if c in ("Model", "Time", "Out", "Toks")]
        self.rcol = len(self.header) - 1

    def cells(self, m, model="", suffix="", base=None):
        """The row of one result; `base`: the baseline's result of the same request (None: none), used with a baseline."""
        dec, dec_est = request_decode_speed(m)
        pre, pre_est = request_prefill_speed(m)
        verdict = m.get("eval_result")
        is_ok = verdict in ("PASS", "WARN")

        out = [Cell(str(m.get("id", "?")) + suffix, "dim" if suffix else "id")]
        if self.multi:
            out.append(model)
        if self.stream:
            out.append(Cell(stream_label(m), "code"))
        out += [F.ms(m.get("ttft_ms")), F.ms(m.get("total_ms"))]
        if self.has_stats:
            p = m.get("prompt_tokens") or 0
            c = m.get("cached_tokens")
            if c is None:
                c_cell = Cell(F.DASH, "dim")
            else:
                pc = c / p * 100 if p else 0
                if is_cache_miss(m):
                    c_cell = Cell(F.pct(pc) + "!", "bad")
                else:
                    c_cell = Cell(F.pct(pc), F.cache_style(pc))
            out += [F.num(p), F.num(m.get("tokens")), c_cell]
        else:
            out.append(F.num(m.get("tokens")))

        if dec is not None:
            dec_text = ("~" if dec_est else "") + F.flt(dec)
            out.append(Cell(dec_text, F.speed_style(dec, F.DECODE_TPS)))
        elif is_ok:
            out.append(Cell("⚠", "warn"))
        else:
            out.append(Cell(F.DASH, "dim"))

        if self.has_stats:
            if pre is not None:
                pre_text = ("~" if pre_est else "") + F.flt(pre)
                out.append(Cell(pre_text, F.speed_style(pre, F.PREFILL_TPS)))
            elif is_ok and has_prefill_to_time(m):  # a prefill to time, and no speed for it
                out.append(Cell("⚠", "warn"))
            else:  # failed, or (nearly) fully cached: nothing to time
                out.append(Cell(F.DASH, "dim"))

        if self.base:
            out += self.delta_cells(m, base)
        out.append(verdict_cell(m.get("eval_result")))
        if self.base:
            out.append(base_cell(m, base))
        return out + [reason_cell(m, self.reason_limit)]

    def delta_cells(self, m, b):
        """ΔTime, ΔDecode and (with token counts) ΔPrefill of one request against the baseline's, `-` without it."""
        if not b:
            return [Cell(F.DASH, "dim")] * len(self.delta_cols)
        d = request_deltas(m, b)
        out = [delta_cell(*d["time"][:2], "down", approx=d["time"][2]),
               delta_cell(*d["decode"][:2], "up", approx=d["decode"][2])]
        if self.has_stats:
            out.append(delta_cell(*d["prefill"][:2], "up", approx=d["prefill"][2]))
        return out

    def totals(self, label, t, note=""):
        """The row of a run's totals: TTFT and time and tokens summed, cache share, native or fallback p50 speeds, P/W/F."""
        out = [Cell(label, "bold")] + [""] * (self.multi + self.stream)
        out += [F.secs(t["ttft"]), F.secs(t["time"])]
        if self.has_stats:
            c_text = F.pct(t["cache"])
            c_style = F.cache_style(t["cache"]) if t["cache"] is not None else "dim"
            out += [F.num(t["in"]), F.num(t["out"]), Cell(c_text, c_style)]
        else:
            out.append(F.num(t["out"]))
        dec_str = (("~" if t.get("decode_est") else "") + F.flt(t["decode"])) if t["decode"] is not None else F.DASH
        out.append(Cell(dec_str, F.speed_style(t["decode"], F.DECODE_TPS)))
        if self.has_stats:
            pre_str = (("~" if t.get("prefill_est") else "") + F.flt(t["prefill"])) if t["prefill"] is not None else F.DASH
            out.append(Cell(pre_str, F.speed_style(t["prefill"], F.PREFILL_TPS)))
        out += [""] * len(self.delta_cols) + [Cell(t["pwf"], "bold")] + [""] * self.base
        return out + [Cell(clip(note, self.reason_limit), "dim") if note else ""]

    def delta_row(self, t, base):
        """The change of a run's totals against the baseline's: signed, never truncated (the widths leave room), the
        cache share in percentage points."""
        d = lambda k, better: delta_cell(t[k], base[k], better)
        pt = delta_cell(t["cache"], base["cache"], None, unit="pt")
        out = [Cell("\u0394", "bold")] + [""] * (self.multi + self.stream)
        out += [d("ttft", "down"), d("time", "down")]
        out += [d("in", None), d("out", None), pt] if self.has_stats else [d("out", None)]
        out.append(d("decode", "up"))
        if self.has_stats:
            out.append(d("prefill", "up"))
        return out + [""] * (len(self.delta_cols) + 1 + self.base + 1)

    # With a baseline the comparison columns outlive the metrics: the reason column shrinks further, then In/Out/C%,
    # Prefill and ΔPrefill go, Verdict, Base, ΔTime and ΔDecode last.
    SHRINK_WITH_BASE = (("Reason / Preview", 12), ("Stream", 10))
    DROP_WITH_BASE = ("Out", "Toks", "In", "C%", "Prefill", "Model", "\u0394Prefill", "Time", "Stream")

    def widths(self, ids, models, streams, term=None):
        """Fixed column widths for a table whose rows arrive one by one: the cases are known up front. `term`: the
        terminal's columns (None: no limit); the table is fitted to it (report.fit_columns), None marks a dropped column."""
        w = {"Case": max([len("Baseline")] + [len(i) + 1 for i in ids]), "Model": max([len("Model")] + [len(x) for x in models]),
             "Stream": max([len("Stream")] + [len(s) for s in streams]), "TTFT": 6, "Time": 6, "In": 10, "Out": 9,
             "Toks": 6, "C%": 4, "Decode": 6, "Prefill": 7, "Verdict": 7, "\u0394Time": 7, "\u0394Decode": 8,
             "\u0394Prefill": 9, "Base": 11}
        if self.base:  # the totals' change row holds signed deltas: +136.2%, -12.3 pt
            w.update({"TTFT": 8, "Time": 8, "Decode": 8, "Prefill": 8, "C%": 9})
        fixed = [w[c] for c in self.header[:-1]]
        # The reason column takes what the terminal has left (no cap: a wide terminal is filled); without a terminal
        # (a pipe) the table has its natural width, REASON_MAX for the reason.
        rest = term - sum(fixed) - 3 * len(self.header) - 1 if term else REASON_MAX
        w["Reason / Preview"] = max(24 if not self.base else 12, rest if term else REASON_MAX)
        shrink, drop = (self.SHRINK_WITH_BASE, self.DROP_WITH_BASE) if self.base else (Table.SHRINK, Table.DROP)
        fitted = report.fit_columns(self.header, [w[c] for c in self.header], term, shrink, drop, Table.LATE)
        if term and fitted[self.rcol]:
            self.reason_limit = fitted[self.rcol]  # the cells are clipped to the column they get
        return fitted


def pt_diff(value, baseline):
    """Return ``value - baseline`` in percentage points, or ``None`` when either side is missing."""
    return None if value is None or baseline is None else value - baseline


def rel_pct(value, baseline):
    """Return relative percentage change ``(value - baseline) / abs(baseline) * 100``, or ``None``."""
    if value is None or baseline is None or not baseline:
        return None
    return (value - baseline) / abs(baseline) * 100.0


def delta_cell(value, baseline, higher_is_better=None, unit="%", approx=False):
    """A signed change of `value` against `baseline` in a styled Cell.

    higher_is_better: True / 'up' (positive is good), False / 'down' (negative is good), None (neutral/dim).
    unit: '%' (relative change in percent, e.g. +12.3%) or 'pt' (percentage points, e.g. +2.0 pt).
    approx: one side is an estimate and the other a native figure: the change is shown dim with a `~` prefix, never
    as better or worse.
    """
    if unit == "pt":
        diff = pt_diff(value, baseline)
        if diff is None:
            return Cell(F.DASH, "dim")
        text = "+0.0 pt" if abs(diff) < 0.05 else "%+.1f pt" % diff
        if approx:
            return Cell("~" + text, "dim")
        if abs(diff) < 0.05 or higher_is_better is None:
            return Cell(text, "dim")
        good = (diff > 0) == (higher_is_better is True or higher_is_better == "up")
        return Cell(text, "good" if good else "bad")

    pct_val = rel_pct(value, baseline)
    if pct_val is None:
        return Cell(F.DASH, "dim")
    if abs(pct_val) < 0.05:
        return Cell("+0.0%", "dim")
    text = "%+.1f%%" % pct_val
    if approx:
        return Cell("~" + text, "dim")
    if higher_is_better is None:
        return Cell(text, "dim")
    good = (pct_val > 0) == (higher_is_better is True or higher_is_better == "up")
    return Cell(text, "good" if good else "bad")


def run_totals(results):
    """The numbers of the totals row of a set of results (SKIP and errors left out; requests during which the server
    paused are left out of the client-clock times, as in the Metrics table)."""
    from . import perf  # perf imports this module
    ran = [r for r in results if r.get("eval_result") != "SKIP" and not r.get("error")]
    cl = perf.clock_ok(ran)
    ttft = sum((r.get("ttft_ms") or 0) / 1000 for r in cl)  # time spent waiting for first tokens
    prompt = sum(r.get("prompt_tokens") or 0 for r in ran)

    dec_pairs = [request_decode_speed(r) for r in ran]
    dec_vals = [s for s, _ in dec_pairs if s is not None]
    dec_any_est = any(est for s, est in dec_pairs if s is not None)

    pre_pairs = [request_prefill_speed(r) for r in ran]
    pre_vals = [s for s, _ in pre_pairs if s is not None]
    pre_any_est = any(est for s, est in pre_pairs if s is not None)

    reported = [r for r in ran if r.get("cached_tokens") is not None]
    cached = sum(r["cached_tokens"] for r in reported)
    reported_prompt = sum(r.get("prompt_tokens") or 0 for r in reported)  # only requests that gave a cache count
    cache = (100 * cached / reported_prompt) if reported_prompt else (0.0 if reported else None)

    c = verdict_counts(results)
    return {
        "ttft": ttft,
        "time": sum(r.get("total_ms") or 0 for r in cl) / 1000,
        "in": prompt,
        "out": sum(r.get("tokens") or 0 for r in ran),
        "cache": cache,
        "decode": F.p50(dec_vals),
        "decode_est": dec_any_est,
        "prefill": F.p50(pre_vals),
        "prefill_est": pre_any_est,
        "pwf": "%d/%d/%d" % (c["PASS"], c["WARN"], c["FAIL"]),
    }


def totals_rows(layout, results, comparison=None, label=""):
    """Rows closing the case table: this run's totals, and with a baseline.Comparison its totals above and the change
    below, over the requests both have (the labels of the two runs in the last column)."""
    if not comparison:
        return [layout.totals("Total", run_totals(results))]
    b = run_totals(comparison.base_results)
    t = run_totals(comparison.this_results)
    return [layout.totals("Baseline", b, comparison.base["label"]), layout.totals("This run", t, label),
            layout.delta_row(t, b)]


GLYPHS = {"PASS": "\u2705", "WARN": "\u26a0", "FAIL": "\u2717", "SKIP": "\u23ed"}
BASE_STEP_MAX = 7


def first_step(m):
    """The name of a result's first step: its first tool call, else `text`; None when it has neither."""
    names = m.get("tool_names")
    if names:
        return str(names[0])
    return "text" if (m.get("content") or m.get("text") or "").strip() else None


def request_deltas(m, b):
    """One request against the baseline's: `{"time", "decode", "prefill"}`, each `(value, baseline, approx)` for
    `delta_cell`; `approx` when exactly one side's speed is an estimate."""
    m_dec, m_dec_est = request_decode_speed(m)
    b_dec, b_dec_est = request_decode_speed(b)
    m_pre, m_pre_est = request_prefill_speed(m)
    b_pre, b_pre_est = request_prefill_speed(b)
    return {"time": (m.get("total_ms"), b.get("total_ms"), False),
            "decode": (m_dec, b_dec, m_dec_est != b_dec_est),
            "prefill": (m_pre, b_pre, m_pre_est != b_pre_est)}


def base_same(m, b):
    """`(same, other_tools)` of a request against the baseline's result: `same` when it got the same verdict with the
    same tools, `other_tools` when both name tools and the sorted names differ."""
    bv, v = b.get("eval_result"), m.get("eval_result")
    bt, t = b.get("tool_names"), m.get("tool_names")
    other = bt is not None and t is not None and sorted(bt) != sorted(t)
    return bv == v and not other, other


def base_cell(m, b):
    """The Base column: `=` when the baseline got the same verdict with the same tools; else its verdict glyph, and its
    first step when it took other tools than this run (`\u2705 read` while this run called bash). `-` without a baseline
    result."""
    if not b:
        return Cell(F.DASH, "dim")
    same, other = base_same(m, b)
    if same:
        return Cell("=", "dim")
    bv = b.get("eval_result")
    text = GLYPHS.get(bv, "?")
    step = first_step(b) if other else None
    if step:
        text += " " + clip(step, BASE_STEP_MAX)
    return Cell(text, (bv or "").lower())


def compared_line(base_run, ids):
    """`compared with: <label> (<file>, N common requests)` under the run header; says so when nothing is common."""
    unique_ids = list(dict.fromkeys(ids))
    n = base_run.common(unique_ids)
    where = os.path.basename(base_run.path or "")
    n_base = len(base_run.results) if isinstance(base_run.results, dict) else len({r["id"] for r in base_run.results if isinstance(r, dict) and "id" in r})
    if not n:
        return "compared with: %s (%s): no common requests (baseline %d, this run %d), nothing to compare" % (
            base_run.label, where, n_base, len(unique_ids))
    return "compared with: %s (%s, %d common request%s)" % (base_run.label, where, n, "" if n == 1 else "s")


def verdict_changes(results, base_results):
    """[(case id, baseline verdict, verdict)] where they differ."""
    base = {r.get("id"): r.get("eval_result") for r in base_results or []}
    return [(r.get("id"), base[r.get("id")], r.get("eval_result")) for r in results
            if r.get("id") in base and base[r.get("id")] != r.get("eval_result")]


def changes_block(items):
    return Line("\n".join("  %s  %s \u2192 %s" % (i, a, b) for i, a, b in items),
                md="\n".join("- **%s** %s \u2192 %s" % (i, a, "**FAIL**" if b == "FAIL" else b) for i, a, b in items),
                tui="\n".join("  %s%s%s  %s \u2192 %s%s%s" % (Clr.WHT, i, Clr.RST, a, {"FAIL": Clr.BRED, "WARN": Clr.BYEL}.get(b, Clr.BGRN), b, Clr.RST)
                              for i, a, b in items))


def case_rows(layout, results, model="", base=None):
    """Rows of the table for finished results; `base`: the baseline's results by request id (with a baseline)."""
    base = base or {}
    return [layout.cells(m, model, base=base.get(m.get("id"))) for m in results]


# -- counts and anomalies --------------------------------------------------------------------------------------

def verdict_counts(results):
    out = {v: 0 for v in VERDICTS}
    for r in results:
        if r.get("eval_result") in out:
            out[r["eval_result"]] += 1
    return out


def bool_counts(results, pred):
    """``(k, n)`` over results where ``pred(r)`` returns True or False (``None`` excludes the result)."""
    k = n = 0
    for r in results or ():
        v = pred(r)
        if v is not None:
            n += 1
            if v:
                k += 1
    return k, n


def pred_same_tools(r):
    """True/False for whether a graded non-compaction turn matched recorded tools; ``None`` otherwise."""
    if (r.get("matches_recorded") is None or r.get("kind") == "compaction"
            or r.get("eval_result") == "SKIP" or r.get("error")):
        return None
    return bool(r["matches_recorded"])


def pred_in_line(r):
    """True/False for whether a graded non-compaction turn was in line with reference models; ``None`` otherwise."""
    if (r.get("in_line") is None or r.get("kind") == "compaction"
            or r.get("eval_result") == "SKIP" or r.get("error")):
        return None
    return bool(r["in_line"])


def pred_accepted_tool(r):
    """True/False for whether a graded non-compaction turn used an accepted first tool; ``None`` otherwise."""
    if (r.get("accepted_tool") is None or r.get("kind") == "compaction"
            or r.get("eval_result") == "SKIP" or r.get("error")):
        return None
    return bool(r["accepted_tool"])


def pred_on_target(r):
    """True/False for whether a graded non-compaction turn matched an accepted target; ``None`` otherwise."""
    if (r.get("on_target") is None or r.get("kind") == "compaction"
            or r.get("eval_result") == "SKIP" or r.get("error")):
        return None
    return bool(r["on_target"])


def pred_pass(r):
    """True/False for whether a non-SKIP result was PASS; ``None`` for SKIP."""
    return None if r.get("eval_result") == "SKIP" else r.get("eval_result") == "PASS"


def pred_fail(r):
    """True/False for whether a non-SKIP result was FAIL; ``None`` for SKIP."""
    return None if r.get("eval_result") == "SKIP" else r.get("eval_result") == "FAIL"


def _unjudged_turn(r):
    """True for a result the per-turn judgements skip: a compaction, a SKIP or an error."""
    return r.get("kind") == "compaction" or r.get("eval_result") == "SKIP" or bool(r.get("error"))


def pred_ref(key):
    """Return a predicate extracting boolean ``r['ref'][key]`` for valid non-compaction reference-judged turns."""
    def _pred(r):
        if _unjudged_turn(r):
            return None
        ref = r.get("ref")
        if not isinstance(ref, dict) or not ref.get("ok") or ref.get(key) is None:
            return None
        return bool(ref[key])
    return _pred


def pred_edit_no_match(r):
    """True/False for whether a turn with edit calls had an ``edit_no_match`` context failure; ``None`` otherwise."""
    if _unjudged_turn(r):
        return None
    ctx = r.get("context")
    if not isinstance(ctx, dict) or not (ctx.get("edits") or 0) > 0:
        return None
    return bool((ctx.get("edit_no_match") or 0) > 0)


def wilson_tail(k, n):
    """Formatted 95% Wilson interval tail ``' (low-high)'`` for ``k`` of ``n``, or ``''`` when undefined."""
    ci = S.wilson(k, n)
    return " (%d-%d)" % (round(ci[0]), round(ci[1])) if ci is not None else ""


def share_dict(k, n):
    """Return ``{"k": k, "n": n, "pct": pct_or_none, "ci": [lo, hi]_or_none}`` for ``k`` in ``n`` trials."""
    if not n:
        return {"k": k, "n": 0, "pct": None, "ci": None}
    ci = S.wilson(k, n)
    return {"k": k, "n": n, "pct": 100.0 * k / n, "ci": [ci[0], ci[1]] if ci is not None else None}


def share_cell(k, n, show_count=False, extra_tail=""):
    """Percentage ``Cell`` with 95% Wilson interval (and optional ``extra_tail`` and ``k/n``) in a
    droppable dim tail, or ``Cell('–')`` when ``n == 0``."""
    if not n:
        return Cell(F.DASH)
    pct_val = 100.0 * k / n
    pct_str = F.pct(pct_val)
    ci_str = wilson_tail(k, n).lstrip()
    tail = (" " + ci_str) if ci_str else ""
    extra = extra_tail or ""
    if extra:
        tail += " \u00b7 " + extra
    if show_count:
        tail += " \u00b7 %d/%d" % (k, n)
    parts = (pct_str, ci_str, extra, (str(k), str(n)) if show_count else None)
    return Cell(pct_str, tail=tail, parts=parts)


def tools_agreement(results):
    """Share (0-100) of the graded turns whose tool calls have the same tool names and counts (a multiset: any
    order, arguments ignored) as the recording's, or None without any. Compactions, SKIP and errors are left out;
    so are results without grade()'s `matches_recorded` (smoke cases)."""
    k, n = bool_counts(results, pred_same_tools)
    return 100 * k / n if n else None


def in_line_share(results):
    """(matching, graded, percent) of the graded turns whose first step is one the reference models took
    (grade()'s `in_line`; None where the id has no entry), or None without any. Same turns as
    tools_agreement."""
    k, n = bool_counts(results, pred_in_line)
    return (k, n, 100 * k / n) if n else None


def accepted_tool_share(results):
    """(matching, graded, percent) of the graded turns whose first tool is accepted (grade()'s `accepted_tool`),
    or None without any."""
    k, n = bool_counts(results, pred_accepted_tool)
    return (k, n, 100 * k / n) if n else None


def on_target_share(results):
    """(matching, graded, percent) of the graded turns whose first call matched an accepted target
    (grade()'s `on_target`), or None without any."""
    k, n = bool_counts(results, pred_on_target)
    return (k, n, 100 * k / n) if n else None


def counts_line(counts, agreement=None, in_line=None, on_target=None):
    """`1 PASS · 5 WARN · 0 FAIL · 0 SKIP` (a nonzero FAIL is bold in markdown; colored in the terminal), then
    `same tools as recorded 91%` when `agreement` (tools_agreement) is given, then `in line with reference models
    310/470 (66%)` when `in_line` is, then `on target 41/52 (79%)` when `on_target` is."""
    sep = " · "
    col = {"PASS": Clr.BGRN, "WARN": Clr.BYEL, "FAIL": Clr.BRED, "SKIP": Clr.DIM}
    plain = sep.join("%d %s" % (counts[v], v) for v in VERDICTS)
    md = sep.join(("**%d FAIL**" if v == "FAIL" and counts[v] else "%d %s") % ((counts[v],) if v == "FAIL" and counts[v]
                                                                                 else (counts[v], v)) for v in VERDICTS)
    tui = sep.join("%s%d %s%s" % (col[v] if counts[v] else Clr.DIM, counts[v], v, Clr.RST) for v in VERDICTS)
    if agreement is not None:
        tail = "%s%d%%" % ("same tools as recorded ", round(agreement))
        plain, md, tui = (x + sep + tail for x in (plain, md, tui))
    if in_line is not None:
        tail = "in line with reference models %d/%d (%d%%)" % (in_line[0], in_line[1], round(in_line[2]))
        plain, md, tui = (x + sep + tail for x in (plain, md, tui))
    if on_target is not None:
        tail = "on target %d/%d (%d%%)" % (on_target[0], on_target[1], round(on_target[2]))
        plain, md, tui = (x + sep + tail for x in (plain, md, tui))
    return Line(plain, md=md, tui=tui)


# -- per-stream and per-context-band breakdown ----------------------------------------------------------------

BAND_STEP = 32768  # 32 * 1024 (k = 1024, matching --max-context)


def band_label(prompt_tokens):
    """Context band label: '0-32k', '32-64k', '64-96k', ... (k = 1024, matching --max-context)."""
    pt = max(0, prompt_tokens or 0)
    b = pt // BAND_STEP
    return "%d-%dk" % (b * 32, (b + 1) * 32)


STREAM_GROUPS = ("main", "compaction", "subagent")
BREAKDOWN_SHRINK = (("Stream", 8),)


MIN_CYCLE_TOKENS = 50


def speculation(r):
    """(cycles, accepted_draft_tokens) from Splash's metrics.speculation, or None."""
    m = r.get("metrics")
    sp = m.get("speculation") if isinstance(m, dict) else None
    if not isinstance(sp, dict) or not sp.get("cycles"):
        return None
    return sp["cycles"], sp.get("accepted_draft_tokens") or 0


def speculation_stats(results):
    """Return ``{"tok_per_cycle", "cycles_per_s", "ms_per_cycle"}`` for non-SKIP, non-error results.

    `tok_per_cycle` = `1 + sum(accepted) / sum(cycles)` over all requests with speculation telemetry;
    `cycles_per_s` = `sum(cycles) / sum(decode_s)` over requests with `>= MIN_CYCLE_TOKENS` output tokens
    and positive decode time; `ms_per_cycle` = `1000 / cycles_per_s`.
    """
    dec_s = lambda r: max((r.get("total_ms") or 0) - (r.get("ttft_ms") or 0), 0) / 1000
    spec = [(r, speculation(r)) for r in results if not r.get("error") and r.get("eval_result") != "SKIP"]
    spec = [(r, s) for r, s in spec if s]
    cycles = sum(s[0] for _, s in spec)
    tok_per_cycle = 1 + sum(s[1] for _, s in spec) / cycles if cycles else None
    fast = [(r, s) for r, s in spec if (r.get("tokens") or 0) >= MIN_CYCLE_TOKENS and dec_s(r) > 0]
    fsecs = sum(dec_s(r) for r, _ in fast)
    cycles_per_s = sum(s[0] for _, s in fast) / fsecs if fsecs else None
    ms_per_cycle = 1000 / cycles_per_s if cycles_per_s else None
    return {"tok_per_cycle": tok_per_cycle, "cycles_per_s": cycles_per_s, "ms_per_cycle": ms_per_cycle}


def draft_counts(r):
    """(drafted_tokens, accepted_draft_tokens) of a result, or None without a drafted count.

    Read from metrics.speculation (Splash, LM Studio) first; else from timings.draft_n and draft_n_accepted
    (llama.cpp, MTPLX). Values that are not integers count as absent."""
    m = r.get("metrics")
    sp = m.get("speculation") if isinstance(m, dict) else None
    for src, drafted_key, accepted_key in ((sp, "drafted_tokens", "accepted_draft_tokens"),
                                           (r.get("timings"), "draft_n", "draft_n_accepted")):
        if not isinstance(src, dict):
            continue
        drafted, accepted = src.get(drafted_key), src.get(accepted_key)
        if isinstance(drafted, int) and not isinstance(drafted, bool) and drafted > 0:
            ok = isinstance(accepted, int) and not isinstance(accepted, bool)
            return drafted, accepted if ok else 0
    return None


def stream_group(r):
    """Return 'compaction', 'main', or 'subagent' for a result dict."""
    if r.get("kind") == "compaction":
        return "compaction"
    stream = r.get("stream")
    if not stream or stream == "main":
        return "main"
    return "subagent"


def prompt_tokens(r):
    """Prompt token count of a result: the live `prompt_tokens` when the request ran (else `recorded_prompt_tokens`,
    else 0). A SKIP sent nothing, so its live count is 0; it counts at the size it would have had: the recorded
    count of a replay case, the exact (`prompt_tokens_counted`) or estimated (`prompt_tokens_est`) count of a
    generated one, and for a depth SKIP from a state that stored neither, the estimate of its nominal size."""
    if r.get("eval_result") == "SKIP":
        return (r.get("recorded_prompt_tokens") or r.get("prompt_tokens_counted") or r.get("prompt_tokens_est")
                or _depth_skip_estimate(r.get("id")))
    pt = r.get("prompt_tokens")
    if pt is not None:
        return pt
    return r.get("recorded_prompt_tokens") or 0


def _depth_skip_estimate(tid):
    """The estimate of a depth case's nominal size, 0 for an id that is not a depth case."""
    parsed = depth_cases.parse_case_id(tid)
    return depth_cases.estimate_tokens(depth_cases.target_chars(parsed[0])) if parsed else 0


def _group_by_band(rs):
    """[(band_label, [subset_results])] for non-empty 32k bands using `prompt_tokens(r)`."""
    by_idx = {}
    for r in rs:
        by_idx.setdefault(max(0, prompt_tokens(r)) // BAND_STEP, []).append(r)
    return [(band_label(b * BAND_STEP), by_idx[b]) for b in sorted(by_idx)]


def band_groups(results, by_stream=False, include_skip=False):
    """Group results into 32k prompt-token bands using `prompt_tokens(r)` (falls back to `recorded_prompt_tokens`).

    Returns `[(band_label, [results])]` when `by_stream` is False, or `[(stream_group, band_label, [results])]`
    when `by_stream` is True. Drops SKIP results unless `include_skip` is True.
    """
    seq = list(results.values()) if isinstance(results, dict) else list(results or ())
    if not include_skip:
        seq = [r for r in seq if r.get("eval_result") != "SKIP"]
    if not by_stream:
        return _group_by_band(seq)
    out = []
    for sg in STREAM_GROUPS:
        sg_res = [r for r in seq if stream_group(r) == sg]
        for label, part in _group_by_band(sg_res):
            out.append((sg, label, part))
    return out


def breakdown_groups(results):
    """[(stream_group, band_label, [subset_results])] for combinations that have cases (including SKIP)."""
    return band_groups(results, by_stream=True, include_skip=True)


def _breakdown_spec(res_list, base_results=None):
    """Return ``(has_ref, show_step, show_edit_nm, has_base, has_spec)`` for the By context table."""
    has_ref = any(isinstance(r.get("ref"), dict) for r in res_list)
    show_step = has_ref and any(isinstance(r.get("ref"), dict) and r["ref"].get("match") == "step" for r in res_list)
    base_list = list(base_results.values()) if isinstance(base_results, dict) else (base_results or ())
    show_edit_nm = (any(pred_edit_no_match(r) for r in res_list)
                    or any(pred_edit_no_match(r) for r in base_list))
    return has_ref, show_step, show_edit_nm, base_results is not None, any(speculation(r) is not None for r in res_list)


def _breakdown_columns(has_ref, show_step, show_edit_nm, has_base, has_spec):
    """Return ``(header, aligns)`` for ``breakdown_table`` matching ``breakdown_rows`` cell order."""
    header = ["Stream", "Band", "Cases", "PASS", "WARN", "FAIL", "SKIP"]
    if has_ref:
        if show_step:
            header.append("Same step %")
        header += ["Same targets %", "Same calls %"]
    else:
        header += ["Same tools %", "In line %", "On target"]
    if show_edit_nm:
        header.append("Edit no-match")
    header.append("Ctx ok %")
    header.append("Reasoning share")
    header += ["Decode tok/s p50", "Δ", "Prefill tok/s p50", "Δ"] if has_base else [
        "Decode tok/s p50", "Prefill tok/s p50"
    ]
    if has_spec:
        header += ["Tok/cycle", "Cycles/s", "ms/cycle"]
    aligns = ["l", "l"] + ["r"] * (len(header) - 2)
    return header, aligns


def _median_native_speed(rs, key):
    """Return median of non-None ``r[key]`` across ``rs``, or ``None``."""
    return F.p50(sorted(r[key] for r in rs if r.get(key) is not None))


def median_server_prefill(rs):
    """Median of the server's prefill speeds over the results that prefilled enough to time (server_prefill_tps)."""
    return F.p50(sorted(v for v in map(server_prefill_tps, rs) if v is not None))


def reasoning_count(ran):
    """How many of `ran` carry reasoning: a positive reported `reasoning_tokens` or any `reasoning_chars`."""
    return sum(1 for r in ran if (r.get("reasoning_tokens") or 0) > 0 or (r.get("reasoning_chars") or 0) > 0)


def reasoning_stats(ran):
    """Return ``{"share_pct", "est", "tok_p50", "tok_p90"}`` over non-SKIP results ``ran``.

    Uses reported ``reasoning_tokens`` when any request reports a positive count, else falls back to
    ``reasoning_chars / 3.5`` (clamped to <= 100.0% share) with ``est=True``. Returns ``0.0`` metrics
    (``share_pct`` ``None`` when no output tokens) and ``est=False`` when ``ran`` is non-empty without reasoning,
    or all ``None`` when ``ran`` is empty.
    """
    if not ran:
        return {"share_pct": None, "est": False, "tok_p50": None, "tok_p90": None}
    if not reasoning_count(ran):
        sum_tok = sum(r.get("tokens") or 0 for r in ran)
        return {"share_pct": 0.0 if sum_tok > 0 else None, "est": False, "tok_p50": 0.0, "tok_p90": 0.0}
    if any((r.get("reasoning_tokens") or 0) > 0 for r in ran):
        reqs = [r for r in ran if r.get("reasoning_tokens") is not None]
        vals = [r["reasoning_tokens"] for r in reqs]
        tok_reqs = [r for r in reqs if (r.get("tokens") or 0) > 0]
        sum_rt = sum(r["reasoning_tokens"] for r in tok_reqs)
        sum_tok = sum(r["tokens"] for r in tok_reqs)
        share = (100.0 * sum_rt / sum_tok) if sum_tok > 0 else None
        est = False
    else:
        reqs = [r for r in ran if r.get("reasoning_chars") is not None]
        vals = [r["reasoning_chars"] / 3.5 for r in reqs]
        tok_reqs = [r for r in reqs if (r.get("tokens") or 0) > 0]
        sum_rt = sum(r["reasoning_chars"] / 3.5 for r in tok_reqs)
        sum_tok = sum(r["tokens"] for r in tok_reqs)
        share = min(100.0, 100.0 * sum_rt / sum_tok) if sum_tok > 0 else None
        est = True
    return {
        "share_pct": share,
        "est": est,
        "tok_p50": F.pct(vals, 0.5),
        "tok_p90": F.pct(vals, 0.9),
    }


def breakdown_data(results, base_results=None):
    """Compute per-(stream group, context band) metric dicts for ``results`` (and optional ``base_results``)."""
    res_list = list(results.values()) if isinstance(results, dict) else list(results or ())
    base_list = list(base_results.values()) if isinstance(base_results, dict) else (base_results or ())
    base_by_id = {r["id"]: r for r in base_list} if base_results is not None else {}
    has_ref, _, _, has_base, _ = _breakdown_spec(res_list, base_results)
    rows = []
    for sg, label, part in breakdown_groups(res_list):
        counts = verdict_counts(part)
        ran = [r for r in part if r.get("eval_result") != "SKIP"]
        p50_dec = _median_native_speed(ran, "native_decode_tps")
        p50_pre = median_server_prefill(ran)
        rs = reasoning_stats(ran)
        ctx_ok = sum((r["context"].get("edit_ok") or 0) + (r["context"].get("path_ok") or 0)
                     for r in ran if isinstance(r.get("context"), dict) and not r.get("error"))
        ctx_tot = sum((r["context"].get("edits") or 0) + (r["context"].get("paths") or 0)
                      for r in ran if isinstance(r.get("context"), dict) and not r.get("error"))
        sp = speculation_stats(part)

        entry = {
            "stream": sg,
            "band": label,
            "requests": len(part),
            "verdicts": counts,
            "same_tools": share_dict(*bool_counts(part, pred_same_tools)),
            "in_line": share_dict(*bool_counts(part, pred_in_line)),
            "accepted_tool": share_dict(*bool_counts(part, pred_accepted_tool)),
            "on_target": share_dict(*bool_counts(part, pred_on_target)),
            "edit_no_match": share_dict(*bool_counts(part, pred_edit_no_match)),
            "context_ok": share_dict(ctx_ok, ctx_tot),
            "reasoning_share_pct": rs["share_pct"],
            "reasoning_share_est": rs["est"],
            "decode_tps_p50": p50_dec,
            "prefill_tps_p50": p50_pre,
            "tok_per_cycle": sp["tok_per_cycle"],
            "cycles_per_s": sp["cycles_per_s"],
            "ms_per_cycle": sp["ms_per_cycle"],
            "ref": {
                "step": share_dict(*bool_counts(part, pred_ref("step"))),
                "targets": share_dict(*bool_counts(part, pred_ref("targets"))),
                "calls": share_dict(*bool_counts(part, pred_ref("calls"))),
            } if has_ref else None,
        }
        if has_base:
            base_part = [base_by_id[r["id"]] for r in part if r.get("id") in base_by_id]
            base_ran = [b for b in base_part if b.get("eval_result") != "SKIP"]
            entry["base_decode_tps_p50"] = _median_native_speed(base_ran, "native_decode_tps")
            entry["base_prefill_tps_p50"] = median_server_prefill(base_ran)
        rows.append(entry)
    return rows


def breakdown_rows(results, base_results=None):
    """Rows of the (stream group, context band) breakdown table."""
    res_list = list(results.values()) if isinstance(results, dict) else results
    has_ref, show_step, show_edit_nm, has_base, has_spec = _breakdown_spec(res_list, base_results)
    data = breakdown_data(res_list, base_results=base_results)
    any_reasoning = any((d["reasoning_share_pct"] or 0) > 0 for d in data)
    rows = []
    for d in data:
        counts = d["verdicts"]
        p50_dec, p50_pre = d["decode_tps_p50"], d["prefill_tps_p50"]
        row = [
            Cell(d["stream"], "code"),
            Cell(d["band"]),
            Cell(F.num(d["requests"])),
            Cell(F.num(counts["PASS"]), "pass" if counts["PASS"] else ""),
            Cell(F.num(counts["WARN"]), "warn" if counts["WARN"] else ""),
            Cell(F.num(counts["FAIL"]), "fail" if counts["FAIL"] else ""),
            Cell(F.num(counts["SKIP"]), "skip" if counts["SKIP"] else ""),
        ]
        if has_ref:
            if show_step:
                row.append(share_cell(d["ref"]["step"]["k"], d["ref"]["step"]["n"], show_count=True))
            row.append(share_cell(d["ref"]["targets"]["k"], d["ref"]["targets"]["n"], show_count=True))
            row.append(share_cell(d["ref"]["calls"]["k"], d["ref"]["calls"]["n"], show_count=True))
        else:
            row.append(share_cell(d["same_tools"]["k"], d["same_tools"]["n"], show_count=True))
            row.append(share_cell(d["in_line"]["k"], d["in_line"]["n"], show_count=True))
            row.append(share_cell(d["on_target"]["k"], d["on_target"]["n"], show_count=True))
        if show_edit_nm:
            row.append(share_cell(d["edit_no_match"]["k"], d["edit_no_match"]["n"], show_count=True))
        row.append(share_cell(d["context_ok"]["k"], d["context_ok"]["n"], show_count=True))
        r_pct = d["reasoning_share_pct"]
        if not any_reasoning or r_pct is None:
            row.append(Cell(F.DASH, "dim"))
        else:
            row.append(Cell(("~" if d["reasoning_share_est"] else "") + F.pct(r_pct, ".1f")))
        row.append(Cell(F.flt(p50_dec, ".1f") if p50_dec is not None else F.DASH, F.speed_style(p50_dec, F.DECODE_TPS)))
        if has_base:
            row.append(F.delta_cell(p50_dec, d["base_decode_tps_p50"], higher_is_better="up"))
        row.append(Cell(F.flt(p50_pre, ".1f") if p50_pre is not None else F.DASH, F.speed_style(p50_pre, F.PREFILL_TPS)))
        if has_base:
            row.append(F.delta_cell(p50_pre, d["base_prefill_tps_p50"], higher_is_better="up"))
        if has_spec:
            row.append(Cell(F.flt(d["tok_per_cycle"], ".2f") if d["tok_per_cycle"] is not None else F.DASH))
            row.append(Cell(F.flt(d["cycles_per_s"], ".2f") if d["cycles_per_s"] is not None else F.DASH))
            row.append(Cell(F.flt(d["ms_per_cycle"], ".1f") if d["ms_per_cycle"] is not None else F.DASH))
        rows.append(row)
    return rows


def breakdown_table(results, base_results=None):
    """Table broken down by stream group and context band, or None when fewer than 2 rows."""
    res_list = list(results.values()) if isinstance(results, dict) else results
    rows = breakdown_rows(res_list, base_results=base_results)
    if len(rows) < 2:
        return None
    drop_stream = len({str(r[0]) for r in rows}) <= 1
    base_header, base_aligns = _breakdown_columns(*_breakdown_spec(res_list, base_results))
    keep_indices = []
    for i in range(len(base_header)):
        if i == 0 and drop_stream:
            continue
        if all(str(r[i]).strip() in (F.DASH, "–", "-") for r in rows):
            continue
        keep_indices.append(i)

    header = [base_header[i] for i in keep_indices]
    aligns = [base_aligns[i] for i in keep_indices]
    filtered_rows = [[r[i] for i in keep_indices] for r in rows]
    shrink = tuple((col, w) for col, w in BREAKDOWN_SHRINK if col in header)
    tail_cols = ("Edit no-match", "Ctx ok %", "Same calls %", "Same targets %", "Same step %",
                 "On target", "In line %", "Same tools %")
    drop_order = (
        [c for c in ("Δ", "ms/cycle", "Cycles/s", "Tok/cycle") if c in header]
        + [(c, report.col_no_tail(filtered_rows, header.index(c), c)) for c in tail_cols if c in header]
        + [c for c in ("Edit no-match", "Ctx ok %", "Reasoning share", "Prefill tok/s p50", "Decode tok/s p50",
                       "On target", "In line %", "Same calls %", "Same targets %", "Same step %", "SKIP",
                       "Same tools %")
           if c in header]
    )
    dirs = {i: "up" for i, col in enumerate(header) if col == "Δ"}
    return Table(header, filtered_rows, aligns=aligns, shrink=shrink, drop=tuple(drop_order), dirs=dirs)


def _trend_eligible(results, main_only=True):
    """Filter results to non-compaction, non-SKIP, non-error turns (main stream only when ``main_only``)."""
    seq = list(results.values()) if isinstance(results, dict) else (results or ())
    return [r for r in seq
            if r.get("kind") != "compaction" and r.get("eval_result") != "SKIP" and not r.get("error")
            and (not main_only or stream_group(r) == "main")]


TREND_MIN_EVENTS = 5


def depth_trend(outcome_fn, results, main_only=True):
    """Fit logistic depth trend of ``outcome_fn(r)`` vs prompt tokens (in 32k units); ``None`` if < 2 turns."""
    xs, ys, raw_tokens = [], [], []
    for r in _trend_eligible(results, main_only=main_only):
        v = outcome_fn(r)
        if v is not None:
            tok = prompt_tokens(r)
            raw_tokens.append(tok)
            xs.append(tok / BAND_STEP)
            ys.append(1 if v else 0)
    n = len(xs)
    if n < 2:
        return None
    k = sum(ys)
    if 0 < k < n and len(set(xs)) >= 2 and min(k, n - k) < TREND_MIN_EVENTS:
        return {
            "k": k, "n": n, "constant": False, "single_x": False, "separated": False, "significant": False,
            "few_events": True, "min_tokens": min(raw_tokens), "max_tokens": max(raw_tokens),
            "main_only": bool(main_only),
        }
    fit = S.logistic_trend(xs, ys)
    if fit is None:
        return None
    fit["few_events"] = False
    fit["min_tokens"] = min(raw_tokens)
    fit["max_tokens"] = max(raw_tokens)
    fit["main_only"] = bool(main_only)
    return fit


def depth_trend_diff(outcome_fn, this_results, base_results, main_only=True):
    """Test whether the depth trend of ``outcome_fn`` differs between two runs paired by id; ``None`` if < 2 pairs."""
    xs_t, ys_t, xs_b, ys_b = [], [], [], []
    for t, b in S.common_pairs(this_results, base_results):
        if (t.get("kind") == "compaction" or b.get("kind") == "compaction"
                or t.get("error") or b.get("error")):
            continue
        if main_only and (stream_group(t) != "main" or stream_group(b) != "main"):
            continue
        vt, vb = outcome_fn(t), outcome_fn(b)
        if vt is None or vb is None:
            continue
        xs_t.append(prompt_tokens(t) / BAND_STEP)
        ys_t.append(1 if vt else 0)
        xs_b.append(prompt_tokens(b) / BAND_STEP)
        ys_b.append(1 if vb else 0)
    if (min(sum(ys_t), len(ys_t) - sum(ys_t)) < TREND_MIN_EVENTS
            or min(sum(ys_b), len(ys_b) - sum(ys_b)) < TREND_MIN_EVENTS):
        return None
    res = S.logistic_trend_diff(xs_t, ys_t, xs_b, ys_b)
    if res is None:
        return None
    res["n"] = len(xs_t)
    res["main_only"] = bool(main_only)
    return res


def _fmt_p(p):
    """Format a p-value concisely without rounding ``0.048`` into ``0.05``."""
    if p < 0.001:
        return "p < 0.001"
    if p < 0.0095 or 0.045 <= p < 0.055:
        return "p = %.3f" % p
    return "p = %.2f" % p


def _fmt_signed(v):
    """Format signed percentage-point figure to 1 decimal, clamping ``-0.0`` to ``+0.0``."""
    return "%+.1f" % (0.0 if abs(v) < 0.05 else v)


def _depth_k(tokens):
    """Format a prompt token count concisely for depth range labels ('18k', or raw below 1024)."""
    return F.ctx_k(tokens) if tokens >= 1024 else "%d" % round(tokens)


def _fmt_trend_body(t):
    """Format one ``logistic_trend`` dict into fitted endpoints + AME or null summary."""
    if t["constant"]:
        return "no trend (single depth)" if t["single_x"] else "no trend (%d/%d)" % (t["k"], t["n"])
    if t.get("few_events"):
        return "too few events to test (%d/%d)" % (t["k"], t["n"])
    if t["separated"]:
        if t["significant"]:
            verb = "rises" if t["direction"] > 0 else "falls"
            return "%s with depth (separated), %s" % (verb, _fmt_p(t["p"]))
        return "no trend (separated, %s)" % _fmt_p(t["p"])
    if t["significant"]:
        return "%s \u2192 %s (%s \u2192 %s), %s pt per 32k (95%% %s to %s), %s" % (
            F.pct(t["p_min"]), F.pct(t["p_max"]),
            _depth_k(t["min_tokens"]), _depth_k(t["max_tokens"]),
            _fmt_signed(t["slope"]), _fmt_signed(t["ci"][0]), _fmt_signed(t["ci"][1]), _fmt_p(t["p"]),
        )
    return "no trend (%s pt per 32k, %s)" % (_fmt_signed(t["slope"]), _fmt_p(t["p"]))


def trend_specs(res_list, base_results=None):
    """The `(label, table column, predicate)` of the depth trends the breakdown shows for these results."""
    has_ref, show_step, show_edit_nm, _, _ = _breakdown_spec(res_list, base_results)
    specs = []
    if has_ref:
        if show_step:
            specs.append(("same step", "Same step %", pred_ref("step")))
        specs.append(("same targets", "Same targets %", pred_ref("targets")))
        specs.append(("same calls", "Same calls %", pred_ref("calls")))
    else:
        specs.append(("same tools", "Same tools %", pred_same_tools))
        specs.append(("in line", "In line %", pred_in_line))
        specs.append(("on target", "On target", pred_on_target))
    if show_edit_nm:
        specs.append(("edit_no_match", "Edit no-match", pred_edit_no_match))
    return specs


def depth_trend_data(results, base_results=None, columns=None):
    """The depth trends of `trend_specs` that have a fit: `[{label, column, this, baseline, differs}]` with the
    `depth_trend` dicts of this run and of the baseline and the `depth_trend_diff` dict between them (None without a
    baseline or a fit). `columns` keeps only the specs whose column the breakdown table has."""
    res_list = list(results.values()) if isinstance(results, dict) else (results or ())
    out = []
    for label, column, pred in trend_specs(res_list, base_results):
        if columns is not None and column not in columns:
            continue
        t = depth_trend(pred, res_list, main_only=True)
        if t is None:
            continue
        has_base = base_results is not None
        out.append({
            "label": label, "column": column, "this": t,
            "baseline": depth_trend(pred, base_results, main_only=True) if has_base else None,
            "differs": depth_trend_diff(pred, res_list, base_results, main_only=True) if has_base else None,
        })
    return out


def breakdown_trend_block(results, base_results=None, table=None):
    """``Line`` summarizing per-request depth trends (and baseline interaction tests) below ``breakdown_table``."""
    plain_lines, md_lines = [], []
    for item in depth_trend_data(results, base_results, columns=set(table.header) if table is not None else None):
        t, b, diff = item["this"], item["baseline"], item["differs"]
        line = "%s vs depth: %s, %d main requests" % (item["label"], _fmt_trend_body(t), t["n"])
        plain_lines.append(line)
        md_lines.append("- " + line)
        if b is not None:
            bline = ("baseline: %s" % _fmt_trend_body(b) if b["n"] == t["n"]
                     else "baseline (%d main): %s" % (b["n"], _fmt_trend_body(b)))
            plain_lines.append("  " + bline)
            md_lines.append("  - " + bline)
        if diff is not None:
            verdict = "yes" if diff["differs"] else "no"
            extra = "" if diff["n"] == t["n"] else ", %d common main requests" % diff["n"]
            dline = "depth trend differs from baseline: %s (%s%s)" % (verdict, _fmt_p(diff["p"]), extra)
            plain_lines.append("  " + dline)
            md_lines.append("  - " + dline)
    if not plain_lines:
        return None
    return Line("\n".join(plain_lines), md="\n".join(md_lines))


def anomaly_block(items):
    """`- **id** WARN: reason` lines for [(case id, verdict, reason)]; the terminal form is aligned and colored."""
    width = max(len(i) for i, _, _ in items)
    md, tui = [], []
    for cid, v, reason in items:
        reason = " ".join(str(reason or "no reason given").split())
        md.append("- **%s** %s: %s" % (cid, "**FAIL**" if v == "FAIL" else v, reason.replace("`", "'")))
        col = Clr.BYEL if v == "WARN" else Clr.BRED
        tui.append("  %s%s%s  %s%-4s%s  %s%s%s" % (Clr.WHT, cid.ljust(width), Clr.RST, col, v, Clr.RST, Clr.DIM, reason, Clr.RST))
    return Line("\n".join("  %s  %s  %s" % (i.ljust(width), v, r) for i, v, r in items), md="\n".join(md), tui="\n".join(tui))


def anomalies(results):
    """[(case id, verdict, reason)] of the WARN and FAIL results, in order."""
    return [(r.get("id"), r["eval_result"], r.get("fail_reason")) for r in results
            if r.get("eval_result") in ("WARN", "FAIL")]


ANOMALY_KIND_MIN = 6      # WARN or FAIL requests at which the "Anomalies by kind" table shows
ANOMALY_KIND_SHOWN = 3    # requests of one WARN kind kept in the list when the table shows
ANOMALY_DETAIL_SHOWN = 8  # individual problems kept in the detail table


def _note_codes(r):
    """The distinct note codes of a result, in note order."""
    return list(dict.fromkeys(n.get("code") for n in grading.result_notes(r)))


def _anomaly_results(results):
    """The WARN and FAIL results, in run order."""
    return [r for r in results if r.get("eval_result") in ("WARN", "FAIL")]


def _note_kind_counts(results):
    """{(code, verdict): {"requests": n, "bands": {band label: n}, "streams": {stream group: n}, "first": case id}}
    of the WARN and FAIL results; a request counts once per kind it carries."""
    out = {}
    for r in _anomaly_results(results):
        verdict = r["eval_result"]
        for code in _note_codes(r):
            row = out.get((code, verdict))
            if row is None:
                row = out[(code, verdict)] = {"requests": 0, "bands": {}, "streams": {}, "first": r.get("id")}
            row["requests"] += 1
            band = band_label(prompt_tokens(r))
            row["bands"][band] = row["bands"].get(band, 0) + 1
            sg = stream_group(r)
            row["streams"][sg] = row["streams"].get(sg, 0) + 1
    return out


def anomaly_kinds(results, base_results=None):
    """The "Anomalies by kind" numbers: {"bands": the context bands with requests, "streams": the stream groups with
    requests, "ran": how many requests ran, "rows": one per (note code, verdict) of the WARN and FAIL requests, most
    frequent first with FAIL kinds before WARN kinds on ties and then by code, each {"code", "label", "verdict",
    "requests", "share_pct" (over the requests that ran), "bands" and "streams" (the run's columns, 0 where the kind
    did not appear), "first" (the case id of the first request with the kind), "base" (the baseline's count for the
    same kind and verdict) only when `base_results` is given}}. A request with two notes counts in both rows;
    `rows` is empty when no result carries a note."""
    ran = [r for r in results if r.get("eval_result") != "SKIP"]
    counts = _note_kind_counts(results)
    bands = [band_label(b * BAND_STEP) for b in sorted({prompt_tokens(r) // BAND_STEP for r in ran})]
    streams = [g for g in STREAM_GROUPS if any(stream_group(r) == g for r in ran)]
    base_counts = _note_kind_counts(base_results) if base_results is not None else None
    rows = []
    for (code, verdict), row in counts.items():
        out = {"code": code, "label": grading.CODES[code].label, "verdict": verdict, "requests": row["requests"],
               "share_pct": 100.0 * row["requests"] / len(ran) if ran else None,
               "bands": {b: row["bands"].get(b, 0) for b in bands},
               "streams": {g: row["streams"].get(g, 0) for g in streams}, "first": row["first"]}
        if base_counts is not None:
            base_row = base_counts.get((code, verdict))
            out["base"] = base_row["requests"] if base_row else 0
        rows.append(out)
    rows.sort(key=lambda row: (-row["requests"], row["verdict"] != "FAIL", row["code"]))
    return {"bands": bands, "streams": streams, "ran": len(ran), "rows": rows}


def anomaly_kind_table(results, base_results=None):
    """The "Anomalies by kind" table over `results` (and the `Base`/`Δ` columns of `base_results`, counted on the same
    paired requests), or None when fewer than ANOMALY_KIND_MIN requests are WARN or FAIL, so short runs stay short.
    A band or stream group gets a column only where an anomaly of the run falls, and `First seen` shows the case
    number (`R013`), not the full case id: a label cut to "schema problem in …" is worth more than a column of zeros or
    a long id. A narrow terminal narrows the label column only as far as it must, then drops the band columns right to
    left, then the stream columns, then the baseline and the first-seen id."""
    if len(_anomaly_results(results)) < ANOMALY_KIND_MIN:
        return None
    kinds = anomaly_kinds(results, base_results=base_results)
    if not kinds["rows"]:
        return None
    bands = [b for b in kinds["bands"] if any(row["bands"][b] for row in kinds["rows"])]
    streams = [g for g in kinds["streams"] if any(row["streams"][g] for row in kinds["rows"])]
    has_base = base_results is not None
    header = (["Kind", "Verdict", "Requests", "Share"] + bands + streams
              + (["Base", "\u0394"] if has_base else []) + ["First seen"])
    aligns = ["l", "l", "r", "r"] + ["r"] * (len(bands) + len(streams)) + (["r", "r"] if has_base else []) + ["l"]
    drop = (list(reversed(bands)) + list(reversed(streams)) + (["Base", "\u0394"] if has_base else []) + ["First seen"])
    rows = []
    for row in kinds["rows"]:
        cells = [row["label"], Cell(row["verdict"], "fail" if row["verdict"] == "FAIL" else "warn"),
                 F.num(row["requests"]), _share_text(row["share_pct"])]
        cells += [F.num(row["bands"][b]) for b in bands]
        cells += [F.num(row["streams"][g]) for g in streams]
        if has_base:
            cells += [F.num(row["base"]), "%+d" % (row["requests"] - row["base"])]
        cells.append(Cell((row["first"] or "").split("_", 1)[0] or F.DASH, "id"))
        rows.append(cells)
    dirs = {header.index("\u0394"): "down"} if has_base else {}
    return Table(header, rows, aligns=aligns, dirs=dirs, shrink=(("Kind", 14),), drop=tuple(drop), mid=("First seen",))


def _share_text(share_pct):
    """The `Share` column: `F.pct`, except a nonzero share below one percent shows as `<1%` so a kind of a couple of
    requests of a long run does not read as zero."""
    if share_pct is None or share_pct <= 0.0 or share_pct >= 1.0:
        return F.pct(share_pct)
    return "<1%"


def anomaly_problems(results):
    """Every individual problem behind the kinds: `[(note code, kind label, problem, requests)]` of a schema note's
    `items` and of the difference kind a ref_diff note carries, each counted over the distinct requests that name it,
    most frequent first."""
    by_problem = {}
    for r in _anomaly_results(results):
        for n in grading.result_notes(r):
            for item in n.get("items") or ():
                by_problem.setdefault((n["code"], item), set()).add(r.get("id"))
    return sorted(((code, grading.CODES[code].label, item, len(ids)) for (code, item), ids in by_problem.items()),
                  key=lambda p: (-p[3], p[1], p[2]))


def anomaly_details(results):
    """The individual problems behind the kinds: `[(kind label, problem, requests)]` of `anomaly_problems`. Returns
    `(rows, hidden)`: `rows` clipped to ANOMALY_DETAIL_SHOWN, `hidden` how many problem kinds were left out."""
    problems = [(label, item, n) for _, label, item, n in anomaly_problems(results)]
    return problems[:ANOMALY_DETAIL_SHOWN], len(problems) - min(ANOMALY_DETAIL_SHOWN, len(problems))


def anomaly_detail_blocks(results):
    """The blocks of the recurring problems behind the kinds (a schema note's `items`, the difference kind a ref_diff
    note carries): the clipped `anomaly_details` table, with a note saying how many problem kinds were left out.
    [] when no note carries any."""
    problems, hidden = anomaly_details(results)
    if not problems:
        return []
    rows = [[label, clip(problem, 60), F.num(n)] for label, problem, n in problems]
    out = [Table(["Kind", "Problem", "Requests"], rows, aligns=["l", "l", "r"])]
    if hidden:
        out.append(Note("%d more kinds of problem not shown." % hidden))
    return out


def short_anomalies(results):
    """The shortened anomaly list for the run `anomaly_kind_table` shows: every FAIL request and the first
    ANOMALY_KIND_SHOWN requests of each WARN kind (a request counts under every kind it carries, so a WARN stays
    visible while one of its kinds still has room; a WARN with no code, which a legacy `fail_reason` may leave, shows
    too). Returns `(items, hidden)`: items are the usual `[(case id, verdict, reason)]` in run order, and `hidden` the
    `(requests left out, [(code, requests of that kind left out)] most frequent first)` they are not shown for."""
    res = _anomaly_results(results)
    shown, hidden = collections.Counter(), collections.Counter()
    items = []
    for r in res:
        verdict = r["eval_result"]
        codes = _note_codes(r)
        if verdict == "FAIL" or not codes or any(shown[c] < ANOMALY_KIND_SHOWN for c in codes):
            items.append((r.get("id"), verdict, r.get("fail_reason")))
            if verdict == "WARN":
                shown.update(codes)
        else:
            hidden.update(codes)
    out = sorted(hidden.items(), key=lambda kv: (-kv[1], kv[0]))
    return items, (len(res) - len(items), out)


def anomaly_more_note(hidden):
    """The note that closes a shortened anomaly list: the requests left out and the kinds they carry
    (`… and 43 more (schema 24 · off_pattern 16)`; one kind names itself), or None when nothing was left out."""
    n, by_code = hidden
    if not n:
        return None
    what = by_code[0][0] if len(by_code) == 1 else " \u00b7 ".join("%s %d" % (code, k) for code, k in by_code)
    return Note("\u2026 and %d more (%s)" % (n, what))


def anomaly_kind_summary(results, limit=8):
    """One line of the per-kind counts for the triage output (`schema 31 · repeat_calls 6`), most frequent first, or
    None when no result carries a note. The `limit` most frequent kinds show, the rest fold into `+N more`."""
    counts = collections.Counter(c for r in _anomaly_results(results) for c in _note_codes(r))
    if not counts:
        return None
    pairs = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    parts = ["%s %d" % (code, n) for code, n in pairs[:limit]]
    if len(pairs) > limit:
        parts.append("+%d more" % (len(pairs) - limit))
    return " \u00b7 ".join(parts)


# -- run description -----------------------------------------------------------------------------------------

def run_info(mode, target, request=None, selection=None, summary=None, note=None, preset=None):
    """What one model's run was, for the header and the Run section: from a live target or from a state header."""
    h = target.get("header") or {}
    server = target.get("backend_info") or h.get("server")
    model_info = target.get("model_info") or h.get("model_info")
    return {"model": target["name"], "backend": target["backend"], "suite": h.get("suite") or mode,
            "server": backend.label(server) if server else None,
            "device": ((target.get("device") or h.get("device")) or {}).get("name"),
            "ctx": target.get("n_ctx") or h.get("n_ctx"), "request": request or h.get("request") or {},
            "selection": selection if selection is not None else h.get("selection"), "summary": summary,
            "note": note or h.get("note"), "preset": preset or h.get("preset"),
            "model_info": model_info,
            "repeat": target.get("repeat") or h.get("repeat"),
            "cache_warm_start": bool(target.get("cache_warm_start") or h.get("cache_warm_start"))}


def model_info_text(mi):
    """Format model_info for display: 'Q4_K_M (gguf, 27.3B)' or 'Q4_K_M'."""
    if not isinstance(mi, dict) or not mi:
        return None
    quant = mi.get("quant")
    details = [str(mi[k]) for k in ("format", "parameter_size", "runner", "mode") if mi.get(k)]
    if mi.get("drafter"):
        details.append("drafter %s" % mi["drafter"])
    if quant and details:
        return "%s (%s)" % (quant, ", ".join(details))
    if quant:
        return str(quant)
    if details:
        return ", ".join(details)
    return ", ".join("%s: %s" % (k, v) for k, v in mi.items() if v is not None and k not in ("digest", "label")) or None


def selection_text(sel):
    if not sel:
        return "full"
    parts = []
    if sel.get("max_context"):
        parts.append("max context %s" % F.ctx_k(sel["max_context"]))
    if sel.get("no_subagents"):
        parts.append("no subagents")
    if sel.get("turns"):
        parts.append("requests %s-%s" % tuple(sel["turns"]))
    if sel.get("depth_tier"):
        parts.append("depth tier %s" % sel["depth_tier"])
    if sel.get("own_compaction"):
        parts.append("own compaction summary")
    return ", ".join(parts) or "full"


def pass_label(repeat):
    """Return 'pass i/N' for a repeat dict {'index': i, 'of': N}, or None."""
    if isinstance(repeat, dict) and repeat.get("index"):
        return "pass %d/%d" % (repeat["index"], repeat["of"])
    return None


def sampling_text(req):
    req = req or {}
    t, e = req.get("temperature"), req.get("reasoning_effort")
    th, sd, salt = req.get("thinking"), req.get("seed"), req.get("cache_salt")
    return "temperature %s, reasoning effort %s%s%s%s" % (
        "server default" if t is None else t,
        "none sent" if e is None else e,
        "" if th is None else ", thinking %s" % th,
        "" if sd is None else ", seed %s" % sd,
        "" if not salt else ", cache isolated",
    )


def headline(infos, n_cases):
    """`Agent replay · suite judge (6 requests) · Splash 4b2dee69 · ctx 256k` (several models: `3 models`)."""
    suite = infos[0]["suite"] if infos else "?"
    parts = ["Agent replay", "suite %s (%s)" % (suite, ("%d requests" % n_cases) if n_cases != 1 else "1 request")]
    if len(infos) == 1:
        i = infos[0]
        mi_str = model_info_text(i.get("model_info"))
        note = i.get("note")
        if note and note == (i.get("model_info") or {}).get("mode"):
            note = None  # mlx-dspark: the default note is the mode, already in the model details
        parts += [p for p in (i["server"], mi_str, note, i.get("device"),
                              ("ctx %s" % F.ctx_k(i["ctx"])) if i["ctx"] else None) if p]
    elif infos:
        parts.append("%d models" % len(infos))
    return " · ".join(parts)


def run_blocks(infos, labels, n_cases):
    """The markdown document head: the title and the `## Run` section (a field table for one model, one row per model
    for several, named by `labels`, which carry the run notes)."""
    suite = infos[0]["suite"] if infos else "?"
    out = ["# Agent replay — suite %s" % suite, "## Run"]
    if len(infos) == 1:
        i = infos[0]
        mi = i.get("model_info")
        mi_str = model_info_text(mi) if mi else None
        rep = i.get("repeat") if isinstance(i.get("repeat"), dict) else None
        rep_text = pass_label(rep)
        if rep_text and i.get("cache_warm_start"):
            rep_text += " (warm cache start)"
        elif not rep_text and rep and rep.get("of"):
            rep_text = "%d passes" % rep["of"]
        rows = [("Server", i["server"]), ("Model", Cell((i.get("model_info") or {}).get("label") or i["model"], "code")),
                ("Model info", mi_str),
                ("Note", i.get("note")), ("Device", i.get("device")), ("Endpoint", i["backend"]),
                ("Context", ("%s tokens (%s)" % (F.num(i["ctx"]), F.ctx_k(i["ctx"]))) if i["ctx"] else None),
                ("Suite", "%s, %d requests" % (suite, n_cases)), ("Requests", i.get("summary")),
                ("Selection", selection_text(i["selection"])), ("Sampling", sampling_text(i["request"])),
                ("Repeat", rep_text)]
        out.append(Table(["Field", "Value"], [(k, v) for k, v in rows if v], aligns=["l", "l"]))
    else:
        rows = [[Cell(lb, "code"), i["server"] or F.DASH, ("%s" % F.ctx_k(i["ctx"])) if i["ctx"] else F.DASH,
                 selection_text(i["selection"]), sampling_text(i["request"])] for i, lb in zip(infos, labels)]
        out.append(Table(["Model", "Server", "Ctx", "Selection", "Sampling"], rows, aligns=["l"] * 5))
        out.append(report.Note("%s, %d requests per model" % (suite, n_cases)))
    return out


def interrupted_line(reason, n):
    text = "Interrupted (%s) after %d request%s." % (reason, n, "" if n == 1 else "s")
    return Line(text, md="**Interrupted** " + text[len("Interrupted "):], tui="%s%s%s" % (Clr.BYEL, text, Clr.RST))
