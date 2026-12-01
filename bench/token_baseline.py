"""The token view of a case-suite run: how many more output tokens it spends than a baseline run of the same cases.

The baseline is the `--compare-state` run when one is given, else a shipped run of the same model family in
fixtures/baselines/ (`find`; `--no-baseline` turns that off). Information only: it changes no verdict and never feeds
the paired comparison tables.

A case's ratio is the run's output tokens (reasoning included) over the baseline's, over the cases both answered; a
case cut at the token cap counts at its own run's cap. `view` returns the ratios and their summary, `lines` the
report lines, `data` the JSON object."""

import json
import os
import re

from . import fmt as F
from . import paths, state
from .baseline import load_baseline
from .cases import canary
from .report import Line
from .utils import open_state_text, same_suite, state_files

INFLATION_MEDIAN = 1.20   # a median at or above this, or more than OVER_SHARE of the cases over OVER_RATIO, warns
OVER_RATIO = 1.5
OVER_SHARE = 0.25
FULL_BITS = 8             # a baseline quant narrower than this is "not full precision"
_WIDE = re.compile(r"(?<![a-z\d])(?:bf|fp|f)(?:16|32)(?!\d)")
_BITS = re.compile(r"(?<![a-z\d])(?:i?q|pq)(\d+)|(\d+)bit|(?<![a-z\d])fp(8)(?!\d)|(?<![a-z\d])(?:nv|mx)fp(\d+)")


class TokenBaseline:
    """A baseline run for the token view: its `results` {case id: metrics}, state `header`, `path`, and whether it is
    `shipped` (found in fixtures/baselines/) or the `--compare-state` file. `request_mismatch` lists how a
    `--compare-state` baseline asked differently from the run (`request_mismatch`); empty for a shipped one.
    `assumed_effort` is "medium" when a run that sent that effort was given a baseline that sent none, else None."""

    def __init__(self, results, header, path, shipped, request_mismatch=(), assumed_effort=None):
        self.results, self.header, self.path, self.shipped = results, header or {}, path, shipped
        self.request_mismatch = list(request_mismatch)
        self.assumed_effort = assumed_effort

    @property
    def model(self):
        return self.header.get("model") or "?"

    @property
    def family(self):
        return state.model_key(self.model)

    @property
    def cap(self):
        return (self.header.get("request") or {}).get("max_tokens")

    @property
    def quant(self):
        return state.model_quant(self.model)

    @property
    def full_precision(self):
        """False when the baseline's quant names fewer than 8 bits; a quant that names none is taken as full."""
        quant = (self.quant or "").lower()
        if _WIDE.search(quant):
            return True
        found = _BITS.search(quant)
        return found is None or int(next(g for g in found.groups() if g)) >= FULL_BITS


def suite_family(suite):
    """The suites whose cases pair: math, reasoning and canary share ids; any other suite pairs with itself."""
    return canary.CANARY_SUITE if suite in canary.CANARY_SUITES else suite


def _header(path):
    """The run header of a state file (its first line) as a dict, or None when it does not read as one."""
    try:
        with open_state_text(path) as f:
            head = json.loads(f.readline())
    except (OSError, ValueError):
        return None
    return head if isinstance(head, dict) and head.get("type") == "run" else None


REQUEST_KEYS = ("thinking", "max_tokens", "reasoning_effort")   # what changes how long a model thinks; temperature
                                                                # is ignored


def request_mismatch(base, run):
    """How the baseline header `base` asked differently from the run header `run`, in the order of REQUEST_KEYS:
    `["reasoning_effort: high vs null", ...]` (baseline vs run, an unset value is `null`). Empty when the same."""
    rb, rr = base.get("request") or {}, run.get("request") or {}
    return ["%s: %s vs %s" % (k, "null" if rb.get(k) is None else rb[k], "null" if rr.get(k) is None else rr[k])
            for k in REQUEST_KEYS if rb.get(k) != rr.get(k)]


def _same_request(a, b, assume_medium=False):
    """Whether two run headers asked the same thing: the thinking switch, the output cap and the reasoning effort
    (strict: not sent, so the server default applies, matches only not sent, never an explicit value). A run that
    thinks with another setting, effort or cap would read as inflation or deflation against the baseline.
    `assume_medium` lets the baseline `a` that sent no effort stand for the run `b` that sent "medium" (the server
    default of Splash and OpenAI-style APIs), never the other way round and never for another effort."""
    rb, rr = a.get("request") or {}, b.get("request") or {}
    if assume_medium and rb.get("reasoning_effort") is None and rr.get("reasoning_effort") == "medium":
        rr = dict(rr, reasoning_effort=None)
    return not request_mismatch(a, dict(b, request=rr))


def find(model_id, suite, header, folder=None):
    """The shipped baseline (a TokenBaseline) for a run of `model_id` in `suite` with this run `header`, or None:
    the same model family and suite family, not the run's own model, and the same thinking switch, token cap and
    reasoning effort (not sent matches only not sent; a run that sent "medium" falls back to a baseline that sent
    none when no baseline sent "medium", and the TokenBaseline says so in `assumed_effort`).
    Several matches: the exact suite first, then the newest. Only the headers of the files are read to choose."""
    if suite not in canary.CANARY_SUITES:
        return None
    family, wanted = state.model_key(model_id), suite_family(suite)
    exact, assumed = [], []
    for path in state_files(folder or paths.BASELINES_DIR):
        head = _header(path)
        if (head is None or suite_family(head.get("suite")) != wanted or state.model_key(head.get("model")) != family
                or str(head.get("model")).lower() == str(model_id).lower()):
            continue
        entry = (same_suite(head.get("suite"), suite), head.get("started_at") or "", path)
        if _same_request(head, header):
            exact.append(entry)
        elif _same_request(head, header, assume_medium=True):
            assumed.append(entry)
    found = exact or assumed
    if not found:
        return None
    path = max(found)[2]
    block = load_baseline(path).blocks()[0]
    return TokenBaseline(block, block.header, path, True, assumed_effort=None if exact else "medium")


def resolve(target, base_run, no_baseline):
    """The TokenBaseline of one run target: the `--compare-state` run (`base_run`, a baseline.BaselineRun) when there
    is one (kept even when it asked differently: `TokenBaseline.request_mismatch` says how), else the shipped baseline
    `find` picks unless `no_baseline`. None for a run that is not of a canary suite
    (math, reasoning, canary)."""
    header = target.get("header") or {}
    if header.get("suite") not in canary.CANARY_SUITES:
        return None
    if base_run is not None:
        return TokenBaseline(base_run.results, base_run.header, base_run.path, False,
                             request_mismatch(base_run.header or {}, header))
    if no_baseline:
        return None
    return find(header.get("model") or target.get("name"), header.get("suite"), header)


def _output_tokens(metrics, cap):
    """(output tokens, cut) of one result: None when it has no count; a case cut at the cap, or stopped as a runaway
    (which writes no count), counts at `cap`."""
    tokens = metrics.get("tokens")
    if metrics.get("finish_reason") == "length" and tokens:
        return max(tokens, cap or 0), True
    if str(metrics.get("error") or "").startswith("runaway") and cap:
        return max(tokens or 0, cap), True
    return (tokens, False) if tokens else None


class TokenView:
    """The token ratios of one run against one TokenBaseline: `ratios` {case id: (ratio, cut)} over the cases both
    answered, `cut` marking a run case cut at its cap."""

    def __init__(self, baseline, ratios):
        self.baseline, self.ratios = baseline, ratios
        values = [r for r, _ in ratios.values()]
        self.pairs = len(values)
        self.median = F.p50(values)
        self.p90 = F.quantile(values, 0.9)
        self.over = sum(1 for r in values if r > OVER_RATIO)
        self.cut = sum(1 for _, c in ratios.values() if c)

    @property
    def inflated(self):
        return bool(self.pairs) and (self.median >= INFLATION_MEDIAN or self.over > OVER_SHARE * self.pairs)

    def of(self, ids):
        """(median, cases over the ratio, any cut) over the ratios of `ids`; None for the median when none paired."""
        got = [self.ratios[i] for i in ids if i in self.ratios]
        return F.p50([r for r, _ in got]), sum(1 for r, _ in got if r > OVER_RATIO), any(c for _, c in got)


def view(results, header, baseline):
    """The TokenView of a run's `results` against `baseline`, or None without a baseline or without a paired case."""
    if baseline is None:
        return None
    cap = ((header or {}).get("request") or {}).get("max_tokens")
    ratios = {}
    for case_id, metrics in results.items():
        base = baseline.results.get(case_id)
        mine = _output_tokens(metrics, cap)
        theirs = _output_tokens(base, baseline.cap) if base else None
        if mine and theirs:
            ratios[case_id] = (mine[0] / theirs[0], mine[1])
    return TokenView(baseline, ratios) if ratios else None


def _baseline_line(baseline):
    """`baseline: <model> <suite> (shipped, same family <key>)`, with the not-full-precision remark."""
    name = baseline.model.rsplit("/", 1)[-1]
    origin = "shipped, same family %s" % baseline.family if baseline.shipped else "--compare-state"
    text = "baseline: %s %s (%s)" % (name, baseline.header.get("suite") or "", origin)
    if baseline.shipped and not baseline.full_precision:
        text += "; baseline is not full precision (%s)" % baseline.quant
    if baseline.assumed_effort:
        text += " (sent no effort; server default assumed %s)" % baseline.assumed_effort
    return Line(text)


def lines(tv):
    """The report lines of a TokenView: the baseline, the summary and, when it is inflated, the warning."""
    out = [_baseline_line(tv.baseline)]
    if tv.baseline.request_mismatch:
        out.append(Line("warning: baseline asked differently: " + ", ".join(tv.baseline.request_mismatch)))
    cut = " (%d cut, counted at the cap)" % tv.cut if tv.cut else ""
    out.append(Line("tokens vs baseline: median x%.2f, p90 x%.2f, %d/%d cases over %sx%s"
                    % (tv.median, tv.p90, tv.over, tv.pairs, F.flt(OVER_RATIO, ".1f"), cut)))
    if tv.inflated:
        out.append(Line("token inflation: this run thinks much longer than its baseline (possible quant or kernel "
                        "damage)"))
    return out


def data(tv):
    """The `token_ratio` object of the JSON report: None without a view."""
    if tv is None:
        return None
    b = tv.baseline
    return {"baseline": {"model": b.model, "file": os.path.basename(b.path or "") or None, "family": b.family,
                         "shipped": b.shipped, "full_precision": b.full_precision,
                         "request_mismatch": b.request_mismatch, "assumed_effort": b.assumed_effort},
            "median": tv.median, "p90": tv.p90, "over_1_5": tv.over, "pairs": tv.pairs, "cut": tv.cut,
            "inflated": tv.inflated}
