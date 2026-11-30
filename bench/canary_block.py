"""The canary report block (`--suite canary`): one row for the math cases and one for the reasoning cases, so a
quant that broke arithmetic but not logic (or the other way round) shows in which half.

Columns: P/W/F, PASS % with its 95% Wilson interval, and the median time to first token and request time. With
`--compare-state` the baseline's PASS % and the change in percentage points are added. Only cases that were graded
count (a SKIP or an error measures nothing); a half with no graded case is a row of dashes."""

from . import fmt as F
from . import results as R
from .cases import canary as cases
from .report import Table

GRADED = ("PASS", "WARN", "FAIL")
HALVES = ((cases.MATH_SUITE, "Math (GSM8K-Platinum)"), (cases.REASONING_SUITE, "Reasoning (BBH)"))


def _graded(results, key):
    """The graded results (PASS, WARN or FAIL) of one half, from a results dict or a list."""
    rs = results.values() if isinstance(results, dict) else (results or ())
    return [m for m in rs if cases.category(m.get("id") or "") == key and m.get("eval_result") in GRADED]


def _pass_pct(rs):
    return 100.0 * sum(1 for m in rs if m["eval_result"] == "PASS") / len(rs) if rs else None


def _p50(rs, key):
    return F.p50([m[key] for m in rs if m.get(key) is not None])


def is_canary_suite(suite):
    """Whether a header's or comparison entry's suite is the canary suite: the report decides by the suite, never by
    an id that looks like one of its cases."""
    return suite == cases.CANARY_SUITE


def block(results, base_results=None):
    """The table, or None when the results hold no case of either half."""
    halves = [(label, _graded(results, key), _graded(base_results, key) if base_results else [])
              for key, label in HALVES]
    if not any(rs for _, rs, _ in halves):
        return None
    header = ["Category", "P/W/F", "PASS %", "TTFT p50", "Time p50"]
    aligns = ["l", "r", "r", "r", "r"]
    if base_results:
        header += ["Base PASS %", "Δ PASS"]
        aligns += ["r", "r"]
    rows = []
    for label, rs, brs in halves:
        counts = R.verdict_counts(rs)
        k = counts["PASS"]
        row = [label, "%d/%d/%d" % (k, counts["WARN"], counts["FAIL"]), R.share_cell(k, len(rs)),
               F.ms(_p50(rs, "ttft_ms")), F.ms(_p50(rs, "total_ms"))]
        if base_results:
            row += [R.share_cell(sum(1 for m in brs if m["eval_result"] == "PASS"), len(brs)),
                    F.signed_pt(_pass_pct(rs), _pass_pct(brs))]
        rows.append(row)
    return [Table(header, rows, aligns=aligns)]
