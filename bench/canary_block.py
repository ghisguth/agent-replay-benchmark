"""The canary report block (`--suite math | reasoning | canary`): a row per domain and tier (Math base, Math hard,
Reasoning base, Reasoning hard), so a quant that broke arithmetic but not logic (or the other way round) shows in
which half, and whether only the hard tier noticed. `--suite math` and `--suite reasoning` show the rows of their own
domain.

Columns: P/W/F, PASS % with its 95% Wilson interval, and the median time to first token and request time. With
`--compare-state` the baseline's PASS % and the change in percentage points are added. Only cases that were graded
count (a SKIP or an error measures nothing). A row is left out when the results hold no case of its domain and tier
(a state from before the hard tier has two rows); a row whose cases were all not graded is a row of dashes.

With a token baseline (token_baseline: the `--compare-state` run, else a shipped run of the same model family) two
columns are added: `Tok x`, the median of the row's output-token ratios (`≥` in front when a case of the row was cut
at the cap), and `>1.5x`, how many of its cases spent more than 1.5 times the baseline's tokens. Under the table the
baseline line, the summary and, when the run is inflated, a warning."""

from . import fmt as F
from . import results as R
from . import stats as S
from . import token_baseline
from .cases import canary as cases
from .report import Table

GRADED = ("PASS", "WARN", "FAIL")
TIER_ROWS = ((cases.MATH_SUITE, cases.TIER_BASE, "Math base"), (cases.MATH_SUITE, cases.TIER_HARD, "Math hard"),
        (cases.REASONING_SUITE, cases.TIER_BASE, "Reasoning base"),
        (cases.REASONING_SUITE, cases.TIER_HARD, "Reasoning hard"))


def _of(results, key, tier):
    """The results (any verdict) of one domain and tier, from a results dict or a list."""
    rs = results.values() if isinstance(results, dict) else (results or ())
    return [m for m in rs if cases.category(m.get("id") or "") == key and cases.tier(m.get("id") or "") == tier]


def _graded(rs):
    return [m for m in rs if m.get("eval_result") in GRADED]


def _pass_pct(rs):
    return 100.0 * sum(1 for m in rs if m["eval_result"] == "PASS") / len(rs) if rs else None


def _p50(rs, key):
    return F.p50([m[key] for m in rs if m.get(key) is not None])


def is_canary_suite(suite):
    """Whether a header's or comparison entry's suite is one of the canary suites (math, reasoning, canary): the report
    decides by the suite, never by an id that looks like one of its cases."""
    return suite in cases.CANARY_SUITES


def _token_cells(rs, token_view):
    """The `Tok x` and `>1.5x` cells of a row's cases."""
    median, over, cut = token_view.of([m.get("id") for m in rs])
    if median is None:
        return [F.DASH, F.DASH]
    return ["%sx%.2f" % ("≥" if cut else "", median), str(over)]


def _stats(all_rs):
    """The figures of one row's results (graded ones only count): verdict counts, the PASS count `k` of `n` graded
    and the median first-token and request times. One place for the terminal block and the JSON `canary` rows."""
    rs = _graded(all_rs)
    return {"rs": rs, "counts": R.verdict_counts(rs), "k": sum(1 for m in rs if m["eval_result"] == "PASS"),
            "n": len(rs), "ttft_p50_ms": _p50(rs, "ttft_ms"), "time_p50_ms": _p50(rs, "total_ms")}


def data(results, token_view=None):
    """The `canary` rows of the JSON report (the rows `block` prints, without the baseline columns), or None when the
    results hold no case of any row."""
    out = []
    for key, tier, label in TIER_ROWS:
        all_rs = _of(results, key, tier)
        if not all_rs:
            continue
        st = _stats(all_rs)
        ci = S.wilson(st["k"], st["n"]) if st["n"] else None
        median, over, cut = token_view.of([m.get("id") for m in all_rs]) if token_view else (None, 0, False)
        out.append({"category": label, "pass": st["counts"]["PASS"], "warn": st["counts"]["WARN"],
                    "fail": st["counts"]["FAIL"], "pass_pct": _pass_pct(st["rs"]),
                    "ci_low": ci[0] if ci else None, "ci_high": ci[1] if ci else None,
                    "ttft_p50_ms": st["ttft_p50_ms"], "time_p50_ms": st["time_p50_ms"],
                    "token_ratio_median": median, "over_1_5": over, "token_cut": bool(cut)})
    return out or None


def block(results, base_results=None, token_view=None):
    """The table (then the token lines of a `token_view`), or None when the results hold no case of any row."""
    rows_in = [(label, _of(results, key, tier), _of(base_results, key, tier) if base_results else [])
               for key, tier, label in TIER_ROWS]
    rows_in = [(label, rs, _graded(brs)) for label, rs, brs in rows_in if rs]
    if not rows_in:
        return None
    header = ["Category", "P/W/F", "PASS %", "TTFT p50", "Time p50"]
    aligns = ["l", "r", "r", "r", "r"]
    if base_results:
        header += ["Base PASS %", "Δ PASS"]
        aligns += ["r", "r"]
    rows = []
    if token_view:
        header += ["Tok x", ">1.5x"]
        aligns += ["r", "r"]
    for label, all_rs, brs in rows_in:
        st = _stats(all_rs)
        counts = st["counts"]
        row = [label, "%d/%d/%d" % (counts["PASS"], counts["WARN"], counts["FAIL"]), R.share_cell(st["k"], st["n"]),
               F.ms(st["ttft_p50_ms"]), F.ms(st["time_p50_ms"])]
        if base_results:
            row += [R.share_cell(sum(1 for m in brs if m["eval_result"] == "PASS"), len(brs)),
                    F.signed_pt(_pass_pct(st["rs"]), _pass_pct(brs))]
        if token_view:
            row += _token_cells(all_rs, token_view)
        rows.append(row)
    return [Table(header, rows, aligns=aligns)] + (token_baseline.lines(token_view) if token_view else [])
