"""The regression gate: evaluate `--gate` rules against a run's results and exit 3 when one fails."""

import argparse
import re

from . import compare
from . import fmt as F
from . import results as R

GATE_EXIT = 3

# The name table, one row per gate metric. kind "count" is a verdict count; "share" a bool predicate over the run's
# requests, where `deltas` names its comparison row (under `deltas["reference"]` for the agreement rows, which need
# --reference); "stat" a `compare.stats` figure, whose `key` is also its deltas row. `unit` is what a change is
# measured in: a share or a point figure is "pt", a speed figure is "%". kind "token" is the median ratio of the run's
# output tokens to its baseline's (token_baseline), an absolute figure only: a ratio is already a relative one.
GATE_METRICS = {
    "fail": {"kind": "count", "verdict": "FAIL"},
    "warn": {"kind": "count", "verdict": "WARN"},
    "skip": {"kind": "count", "verdict": "SKIP"},
    "pass_pct": {"kind": "share", "pred": R.pred_pass, "deltas": ("pass_pct",), "unit": "pt"},
    "same_tools_pct": {"kind": "share", "pred": R.pred_same_tools, "deltas": ("same_tools_pct",), "unit": "pt"},
    "in_line_pct": {"kind": "share", "pred": R.pred_in_line, "deltas": ("in_line_pct",), "unit": "pt"},
    "same_targets_pct": {"kind": "share", "pred": R.pred_ref("targets"), "deltas": ("reference", "targets"),
                         "unit": "pt", "needs": "reference"},
    "same_calls_pct": {"kind": "share", "pred": R.pred_ref("calls"), "deltas": ("reference", "calls"),
                       "unit": "pt", "needs": "reference"},
    "cache_pct": {"kind": "stat", "key": "cache", "unit": "pt"},
    "cache_efficiency_pct": {"kind": "stat", "key": "cache_efficiency_pct", "unit": "pt"},
    "decode_tps": {"kind": "stat", "key": "native_dec_p50", "unit": "%"},
    "prefill_tps": {"kind": "stat", "key": "native_pre_p50", "unit": "%"},
    "ttft_p50": {"kind": "stat", "key": "ttft_p50", "unit": "%"},
    "wall": {"kind": "stat", "key": "wall_s", "unit": "%"},
    "token_ratio": {"kind": "token"},
}
# Agreement rules, so `--gate same_calls_pct>=60` without --reference is a usage error.
GATE_REFERENCE_METRICS = frozenset(n for n, m in GATE_METRICS.items() if m.get("needs") == "reference")
# The relative rules whose change carries a paired significance test, so `!` can spare a change within noise.
GATE_RELATIVE_METRICS = frozenset(n for n, m in GATE_METRICS.items() if m.get("unit") == "%")


class Rule:
    """One `--gate` rule: `metric OP value` with optional `!` (fail only when the change is significant) and `?`
    (skip when the value is absent). A value ending in `%` or `pt`, or starting with `+` or `-`, is relative."""

    def __init__(self, metric, op, value, significant=False, skip=False):
        self.metric = metric
        self.op = op
        self.value = value
        self.significant = significant
        self.skip = skip
        text = str(value).rstrip("!").rstrip("?")
        self.relative = text[0] in "+-" or text.endswith(("%", "pt"))
        self.limit = float(text.rstrip("%").rstrip("pt"))

    @property
    def text(self):
        """The rule as written: `metric OP value`, plus `!` for a significant change and `?` to skip an absent one."""
        return f"{self.metric}{self.op}{self.value}{'!' if self.significant else ''}{'?' if self.skip else ''}"


def parse_rule(text) -> list:
    """Parse comma-separated `--gate` rules: `metric OP value` with optional `!` and `?`; a bad rule raises
    argparse.ArgumentTypeError with a clear message."""
    rules = []
    for raw in str(text).split(","):
        part = raw.strip()
        m = re.fullmatch(r"([a-z_][a-z0-9_]*)(>=|<=|>|<)(.+?)(!)?(\?)?", part)
        if not m or m.group(1) not in GATE_METRICS:
            raise argparse.ArgumentTypeError(
                f"invalid --gate rule {part!r} (expected `metric OP value`, e.g. decode_tps>=-5%, "
                "with optional `!` and `?`)"
            )
        try:
            rules.append(Rule(m.group(1), m.group(2), m.group(3), significant=bool(m.group(4)), skip=bool(m.group(5))))
        except ValueError:  # a value that is not a number: say which rule, not which float() failed
            raise argparse.ArgumentTypeError(
                f"invalid --gate rule {part!r} (the value must be a number, with optional `!` and `?` suffixes)")
    return rules


class _Run:
    """The figures a gate reads from one model's run: the run's own summary and verdict counts for the absolute
    rules and, with a baseline, the summaries and the metric deltas over the requests the two runs share, which are
    exactly the Metrics table's baseline and this columns. Each figure is taken once per model."""

    def __init__(self, results, comparison, token_view=None):
        self.items = list(results.values()) if isinstance(results, dict) else list(results or [])
        self.token_view = token_view
        self.full = compare.stats(self.items)
        self.counts = R.verdict_counts(self.items)
        self.comparison = comparison
        self.this = self.base = self.deltas = None
        if comparison:
            self.this = compare.stats(comparison.this_results)
            self.base = compare.stats(comparison.base_results)
            self.deltas = compare.metric_deltas(comparison.this_results, comparison.base_results,
                                                s=self.this, b=self.base)

    def delta(self, rule):
        """(change, base, this, significant) of a relative rule against the baseline, or ``(None,) * 4`` when there
        is nothing to compare or the metric has no value: a count change, a percentage-point change, or a percent
        change, with the baseline and this-run figures the change is made of."""
        metric = GATE_METRICS[rule.metric]
        if not self.comparison:
            return (None, None, None, None)
        if metric["kind"] == "count":
            base = R.verdict_counts(self.comparison.base_results)[metric["verdict"]]
            this = R.verdict_counts(self.comparison.this_results)[metric["verdict"]]
            return (this - base, base, this, None)
        path = metric["deltas"] if "deltas" in metric else (metric["key"],)
        entry = self.deltas
        for part in path:
            entry = entry.get(part) if isinstance(entry, dict) else None
            if entry is None:
                return (None, None, None, None)
        change = entry.get("pt" if metric["unit"] == "pt" else "pct")
        if metric["kind"] == "share":
            base = self._share_pct(self.comparison.base_results, metric["pred"])
            this = self._share_pct(self.comparison.this_results, metric["pred"])
        else:
            base, this = self.base.get(metric["key"]), self.this.get(metric["key"])
        return (change, base, this, bool(entry.get("significant")))

    @staticmethod
    def _share_pct(results, pred):
        """The percent of results where `pred` is True, or None when none of them is judged."""
        k, n = R.bool_counts(results, pred)
        return 100.0 * k / n if n else None

    def value(self, rule):
        """The absolute figure a rule compares: a verdict count, a share of the run's requests, or a summary
        figure; None when the run has no value for it."""
        metric = GATE_METRICS[rule.metric]
        if metric["kind"] == "count":
            return self.counts[metric["verdict"]]
        if metric["kind"] == "share":
            return self._share_pct(self.items, metric["pred"])
        if metric["kind"] == "token":
            return self.token_view.median if self.token_view else None
        return self.full.get(metric["key"])


def rule_ok(value, op, limit) -> bool:
    """Both sides of every comparison operator over a number; False when the value is absent."""
    if value is None:
        return False
    v = float(value)
    if op == "<=":
        return v <= limit
    if op == "<":
        return v < limit
    if op == ">=":
        return v >= limit
    if op == ">":
        return v > limit
    return False


def _figure(metric, value) -> str:
    """One figure of a gate metric as text: a count, a share, a token ratio, or a summary figure."""
    if metric["kind"] == "count":
        return str(int(value))
    if metric["kind"] == "token":
        return "x%.2f" % value
    if metric["unit"] == "pt":
        return F.pct(value, ".1f")
    return F.flt(value, ".1f")


def _change(metric, value) -> str:
    """A change of a gate metric as text: a signed count, a signed point change, or a signed percent change."""
    if metric["kind"] == "count":
        return "%+d" % value
    if metric["unit"] == "%":
        return "%+.1f%%" % value
    return "%+.1f pt" % value


def _line(rule, run) -> tuple:
    """(ok, text) of one rule against one run: the figure it compares, the no-value message of a missing figure,
    and for a relative rule outside its limit the baseline-to-this note; `!` on a relative rule fails only when the
    change is significant, and says so when it is not."""
    metric = GATE_METRICS[rule.metric]
    missing = "%s: no value%s" % (rule.metric, " (skipped)" if rule.skip else "")
    if rule.relative:
        change, base, this, significant = run.delta(rule)
        if change is None:
            return bool(rule.skip), missing
        ok = rule_ok(change, rule.op, rule.limit)
        text = _change(metric, change)
        if not ok and rule.significant and not significant:
            return True, text + " (not significant)"
        if not ok and base is not None and this is not None:
            text += " (%s → %s)" % (_figure(metric, base), _figure(metric, this))
        return ok, text
    value = run.value(rule)
    if value is None:
        return bool(rule.skip), missing
    return rule_ok(value, rule.op, rule.limit), _figure(metric, value)


def evaluate(rules, results, comparison=None, token_view=None):
    """Evaluate a model's gate rules once: `(lines, failed)`, the gate block (the header line, then one line per
    rule: `ok` / `FAIL`, the rule, the figure it compared) and whether any rule failed. Absolute figures come from
    the run, changes from the baseline over the requests the two runs share, so a rule and the Metrics table read
    the same numbers. An own run's header names its condition and the requests `--own-compaction` touched,
    including any it then skipped, because the absolute figures under the line are that condition's and not a
    teacher-forced run's. `token_view` is the run's token_baseline.TokenView, the source of `token_ratio`."""
    run = _Run(results, comparison, token_view)
    lines, failed = [], 0
    for rule in rules:
        ok, text = _line(rule, run)
        failed += 0 if ok else 1
        lines.append("    " + ("FAIL" if not ok else "ok").ljust(6) + rule.text.ljust(19) + text)
    header = "gate: %d rules, %d failed" % (len(rules), failed)
    own = compare.own_summary_results(run.items)
    if own:
        header += " · own compaction over %d of %d requests" % (len(own), len(run.items))
    lines.insert(0, header)
    return lines, failed
