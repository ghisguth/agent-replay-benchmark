"""The depth report block (`--suite depth`): one row per nominal size, the needle found at each position, and the
cold prefill curve the suite exists to measure.

Rows are sizes, sorted ascending; the columns say whether the needle was found at 10%, 50% and 90%, what the server
reported as prompt tokens, the time to first token, and the cold prefill speed. With `--compare-state` the baseline's
prefill and the change per size are added; with `--depth-warm` the cached time to first token of the probe family is.

The sizes are nominal (cases/depth.py): the prompt column is what the server actually reported. A prefill figure
marked `~` is the client clock, not a number the server measured; one marked `!` came from a request the server
reported as a cache hit, which measures nothing (that case is a WARN with a `warm_prefill` note, and its found-at
mark stays what the answer earned). The warm probes (`DW_...`) never enter the found-at columns or the prefill
figures: they are the cached floor, on their own column — and a probe the server did not serve from cache
(a `cold_probe` WARN) is left out of that column, because it measured a second cold prefill."""

from . import fmt as F
from . import report
from . import results as R
from .cases import depth as cases
from .cases import grading
from .report import Cell, Table
from .utils import same_suite


def is_depth_suite(suite):
    """Whether a state header's or comparison entry's suite is the depth suite: the one test the report uses, so the
    block is a property of the run, never of an id that happens to look like a depth case."""
    return same_suite(suite, cases.SUITE)


def _results_of(x):
    """The results of a run as a list: a run's results dict, or a list of results, as both come out of compare."""
    return list(x.values()) if isinstance(x, dict) else list(x or ())


def _found(result):
    """The found-at cell of one case: every way the code fails to come back is a FAIL (or an error), so anything but
    a FAIL is a recall; a WARN is a found code with a flagged measurement. A SKIP or a case that never ran says
    nothing."""
    if result is None:
        return Cell(F.DASH, "dim")
    verdict = result.get("eval_result")
    if verdict in ("PASS", "WARN"):
        return Cell("\u2713", "good")
    if verdict == "SKIP":
        return Cell(F.DASH, "dim")
    return Cell("\u2717", "bad")


def _cold_group(results):
    """{size: {position: result}} of the cold family only, warm probes and other suites' cases left out."""
    out = {}
    for m in _results_of(results):
        parsed = cases.parse_case_id(m.get("id") or "")
        if parsed is None or parsed[2]:
            continue
        size, position, _ = parsed
        out.setdefault(size, {})[position] = m
    return out


def _cold_probe(result):
    """Whether a result carries the cold_probe note: the probe was a cold prefill the server did not serve from
    cache, so its time to first token is not a cached figure."""
    return any(n.get("code") == "cold_probe" for n in grading.result_notes(result))


def _warm_ttft(results):
    """({size: median cached time to first token}, dropped) over the warm probes: a probe carrying the cold_probe
    note measured a second cold prefill, so it is left out — its size keeps the key with no figure, so the report's
    column shows a dash for it — and `dropped` says whether any was."""
    by_size, dropped = {}, False
    for m in _results_of(results):
        parsed = cases.parse_case_id(m.get("id") or "")
        if parsed is None or not parsed[2] or m.get("eval_result") == "SKIP" or m.get("error"):
            continue
        if _cold_probe(m):
            dropped = True
            by_size.setdefault(parsed[0], [])
            continue
        ttft = m.get("ttft_ms")
        if ttft is not None:
            by_size.setdefault(parsed[0], []).append(ttft)
    return {size: F.p50(v) for size, v in by_size.items()}, dropped


def _p50(results, key):
    """The median of one metric over the results that carry it: a measured 0 counts, a missing value does not."""
    vals = [m[key] for m in results if m.get(key) is not None]
    return F.p50(vals) if vals else None


def _prefill(results):
    """(median tok/s, estimated?, cache-hit?) over the cold requests of a group: the speed is the server's own when
    it reports one, else the client clock (marked `~`), and `cache-hit` means a request the server reported as warm."""
    vals, est, hit = [], False, False
    for m in results:
        speed, is_est = R.request_prefill_speed(m)
        if speed is None:
            continue
        if cases.warm_prefill_hit(m):
            hit = True
        est = est or is_est
        vals.append(speed)
    return (F.p50(vals) if vals else None, est, hit)


def _ran(group):
    """The cases of one size that actually sent a request (SKIPs and errors measure nothing)."""
    return [m for _, m in sorted(group.items()) if m.get("eval_result") != "SKIP" and not m.get("error")]


def block(results, base_results=None):
    """The depth table and its note, or None when the results hold no depth case. `base_results` (the
    `--compare-state` baseline's, by case id) adds the baseline's prefill and the change per size."""
    cold = _cold_group(results)
    if not cold:
        return None
    warm, probes_cold = _warm_ttft(results)
    base = _cold_group(base_results or {})
    header = ["Size", "Found 10%", "Found 50%", "Found 90%", "Prompt", "TTFT p50", "Cold prefill tok/s"]
    aligns = ["l", "l", "l", "l", "r", "r", "r"]
    if warm:
        header.append("Cached TTFT p50")
        aligns.append("r")
    if base:
        header += ["Base prefill", "\u0394 prefill"]
        aligns += ["r", "r"]
    rows, flagged = [], []
    for size in sorted(cold):
        group = cold[size]
        ran = _ran(group)
        row = [Cell(cases.size_label(size), "id")]
        for position in cases.POSITIONS:
            row.append(_found(group.get(position)))
        row.append(F.num(_p50(ran, "prompt_tokens")))
        row.append(F.ms(_p50(ran, "ttft_ms")))
        pre, est, hit = _prefill(ran)
        text = F.DASH if pre is None else ("~" if est else "") + F.flt(pre, ".0f")
        if hit:
            text += " !"
            flagged.append(cases.size_label(size))
        row.append(Cell(text, "bad" if hit else "dim" if est else ""))
        if warm:
            row.append(F.ms(warm.get(size)))
        if base:
            bpre, best, bhit = _prefill(_ran(base.get(size, {})))
            btext = F.flt(bpre, ".0f")
            if bhit:
                btext += " !"
                label = cases.size_label(size)
                if label not in flagged:
                    flagged.append(label)
            row.append(Cell(btext, "bad") if bhit else btext)
            # a client-clock figure against a native baseline (or back) compares two kinds of measurement: marked,
            # as the per-case ΔPrefill column does
            row.append(F.delta_cell(pre, bpre, higher_is_better="up", approx=est != best))
        rows.append(row)
    table = Table(header, rows, aligns=aligns)
    note = ("sizes are nominal (the prompt is generated by character count, cases/depth.py); Prompt is what the server "
            "reported, and a prefill marked ~ is the client clock, not the server's number.")
    if flagged:
        note += (" a prefill marked ! came from a request the server reported as a cache hit (%s): its cold speed "
                 "means nothing, see the warm_prefill note of those cases." % ", ".join(flagged))
    if probes_cold:
        note += " a probe the server did not serve from cache (cold_probe) is left out of Cached TTFT."
    return [table, report.Note(note)]
