"""The canary report block (`--suite math | reasoning | canary`): a row per domain and tier (Math base, Math hard,
Reasoning base, Reasoning hard), so a quant that broke arithmetic but not logic (or the other way round) shows in
which half, and whether only the hard tier noticed. `--suite math` and `--suite reasoning` show the rows of their own
domain.

Columns: P/W/F, PASS % with its 95% Wilson interval, and the median time to first token and request time. With
`--compare-state` the baseline's PASS % and the change in percentage points are added. Only cases that were graded
count (a SKIP or an error measures nothing). A row is left out when the results hold no case of its domain and tier
(a state from before the hard tier has two rows); a row whose cases were all not graded is a row of dashes."""

from . import fmt as F
from . import results as R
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


def block(results, base_results=None):
    """The table, or None when the results hold no case of any row."""
    rows_in = [(label, _of(results, key, tier), _of(base_results, key, tier) if base_results else [])
               for key, tier, label in TIER_ROWS]
    rows_in = [(label, _graded(rs), _graded(brs)) for label, rs, brs in rows_in if rs]
    if not rows_in:
        return None
    header = ["Category", "P/W/F", "PASS %", "TTFT p50", "Time p50"]
    aligns = ["l", "r", "r", "r", "r"]
    if base_results:
        header += ["Base PASS %", "Δ PASS"]
        aligns += ["r", "r"]
    rows = []
    for label, rs, brs in rows_in:
        counts = R.verdict_counts(rs)
        k = counts["PASS"]
        row = [label, "%d/%d/%d" % (k, counts["WARN"], counts["FAIL"]), R.share_cell(k, len(rs)),
               F.ms(_p50(rs, "ttft_ms")), F.ms(_p50(rs, "total_ms"))]
        if base_results:
            row += [R.share_cell(sum(1 for m in brs if m["eval_result"] == "PASS"), len(brs)),
                    F.signed_pt(_pass_pct(rs), _pass_pct(brs))]
        rows.append(row)
    return [Table(header, rows, aligns=aligns)]
