"""The regression gate: `--gate` rules, their evaluation, and the block that reports them.

    python3 -m unittest tests.test_gate
"""

import contextlib
import io
import os
import sys
import unittest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import isolation  # noqa: E402,F401 sys.path and isolation first

import replay_bench  # noqa: E402 needs sys.path set above
from bench import compare, gate  # noqa: E402 needs sys.path set above
from bench import fmt as F  # noqa: E402 needs sys.path set above
from bench import results as R  # noqa: E402 needs sys.path set above
from bench.baseline import Comparison, load_baseline  # noqa: E402 needs sys.path set above
from bench.state import load_state  # noqa: E402 needs sys.path set above

FLINT_FULL = os.path.join(ROOT, "fixtures", "samples",
                          "splash-1.6.0-m1_MBP-M2Max-64GB_unsloth-flint-GGUF-UD-Q4_K_XL_coding-full"
                          "_t0.6_20261108-161737.jsonl.gz")
BIT4_FULL = os.path.join(ROOT, "fixtures", "refs",
                         "splash-1.6.0-m1_MBP-M2Max-64GB_mlx-community-Qwen3.8-27B-4bit_coding-full"
                         "_t0.6_20261107-212525.jsonl.gz")


def res(tid, ev="PASS", dec=10.0, pre=100.0, ttft=50.0, wall=1000.0, cached=50, prompt=100, tokens=5,
        in_line=True, matches=True, own=False):
    """One judged case's metrics, as the runner's results carry them; `own` marks a request whose prompt carried
    the summary the model wrote at the compaction (`--own-compaction`)."""
    return {"id": tid, "eval_result": ev, "native_decode_tps": dec, "native_prefill_tps": pre,
            "native_ttft_ms": ttft, "ttft_ms": ttft, "wall_ms": wall, "total_ms": wall, "tokens": tokens,
            "prompt_tokens": prompt, "cached_tokens": cached, "kind": "chat", "matches_recorded": matches,
            "in_line": in_line, "own_summary": own,
            "ref": {"ok": True, "step": True, "tools": True, "targets": True, "calls": True}}


def run(results):
    """The results of a run, keyed by case id."""
    return {r["id"]: r for r in results}


def comparison(this, base):
    """A baseline comparison over the requests both sides carry."""
    return Comparison({"label": "this", "results": run(this)}, {"label": "base", "results": run(base)})


def lines_of(rules, results, comp=None):
    return gate.evaluate(rules, run(results), comp)[0]


class GateParseTests(unittest.TestCase):
    def test_absolute_count_rule(self):
        rules = gate.parse_rule("fail<=0")
        self.assertEqual(len(rules), 1)
        self.assertEqual((rules[0].metric, rules[0].op, rules[0].value, rules[0].relative, rules[0].limit),
                         ("fail", "<=", "0", False, 0.0))

    def test_relative_percent_rule(self):
        rules = gate.parse_rule("decode_tps>=-5%")
        self.assertEqual(len(rules), 1)
        self.assertEqual((rules[0].metric, rules[0].op, rules[0].value, rules[0].relative, rules[0].limit),
                         ("decode_tps", ">=", "-5%", True, -5.0))

    def test_significant_and_skipped_markers(self):
        rules = gate.parse_rule("wall<=+10%!")
        self.assertEqual(len(rules), 1)
        self.assertEqual((rules[0].metric, rules[0].op, rules[0].value, rules[0].significant, rules[0].relative,
                          rules[0].limit), ("wall", "<=", "+10%", True, True, 10.0))
        rules = gate.parse_rule("prefill_tps>=100?")
        self.assertEqual(len(rules), 1)
        self.assertEqual((rules[0].significant, rules[0].skip, rules[0].relative, rules[0].limit),
                         (False, True, False, 100.0))

    def test_absolute_speed_and_share_rules(self):
        for rule, limit, relative in (("ttft_p50<=15", 15.0, False), ("cache_pct>=90", 90.0, False),
                                      ("same_calls_pct>=60", 60.0, False), ("fail<=+0", 0.0, True),
                                      ("pass_pct>=-2pt", -2.0, True)):
            parsed = gate.parse_rule(rule)[0]
            self.assertEqual(parsed.limit, limit, rule)
            self.assertEqual(parsed.relative, relative, rule)

    def test_bad_rule_names_the_rule(self):
        for bad in ("speed>=30", "decode_tps 30", "fail<=0;warn<=2", "fail=0"):
            with self.assertRaises(Exception) as cm:
                gate.parse_rule(bad)
            self.assertIn(bad, str(cm.exception))


class GateMetricTableTests(unittest.TestCase):
    def test_only_the_agreement_rules_need_reference(self):
        self.assertEqual(gate.GATE_REFERENCE_METRICS, frozenset(("same_targets_pct", "same_calls_pct")))
        self.assertNotIn("in_line_pct", gate.GATE_REFERENCE_METRICS)

    def test_significance_is_offered_on_the_speed_rules(self):
        self.assertEqual(gate.GATE_RELATIVE_METRICS, frozenset(("wall", "ttft_p50", "decode_tps", "prefill_tps")))


class GateAbsoluteTests(unittest.TestCase):
    def test_fail_rule_shows_the_count(self):
        results = [res("TC01"), res("TC02", "FAIL")]
        self.assertEqual(lines_of([gate.Rule("fail", "<=", "0")], results),
                         ["gate: 1 rules, 1 failed", "    FAIL  fail<=0            1"])

    def test_pass_share_shows_a_percent(self):
        results = [res("TC%d" % i) for i in range(9)] + [res("TC9", "FAIL")]
        self.assertEqual(lines_of([gate.Rule("pass_pct", ">=", "95")], results),
                         ["gate: 1 rules, 1 failed", "    FAIL  pass_pct>=95       90.0%"])

    def test_warn_skip_and_speed_rules(self):
        results = [res("TC01"), res("TC02", "WARN")]
        self.assertEqual(lines_of(gate.parse_rule("warn<=0,skip<=0,cache_pct>=50"), results),
                         ["gate: 3 rules, 1 failed", "    FAIL  warn<=0            1", "    ok    skip<=0            0",
                          "    ok    cache_pct>=50      50.0%"])

    def test_missing_value_fails_and_question_mark_skips(self):
        results = [res("TC01", dec=None)]
        rules = gate.parse_rule("decode_tps>=10,decode_tps>=10?")
        self.assertEqual(lines_of(rules, results),
                         ["gate: 2 rules, 1 failed", "    FAIL  decode_tps>=10     decode_tps: no value",
                          "    ok    decode_tps>=10?    decode_tps: no value (skipped)"])


class GateRelativeTests(unittest.TestCase):
    """A relative rule compares against the baseline over the requests the two runs share."""

    def test_count_change_shows_a_signed_count(self):
        comp = comparison([res("TC01"), res("TC02", "FAIL")], [res("TC01"), res("TC02")])
        self.assertEqual(lines_of([gate.Rule("fail", "<=", "+0")], [], comp),
                         ["gate: 1 rules, 1 failed", "    FAIL  fail<=+0           +1 (0 → 1)"])

    def test_zero_count_change_passes(self):
        comp = comparison([res("TC01"), res("TC02", "FAIL")], [res("TC01"), res("TC02", "FAIL")])
        self.assertEqual(lines_of([gate.Rule("fail", "<=", "+0")], [], comp),
                         ["gate: 1 rules, 0 failed", "    ok    fail<=+0           +0"])

    def test_point_rule_on_cache(self):
        comp = comparison([res("TC01", cached=50)], [res("TC01", cached=60)])
        self.assertEqual(lines_of(gate.parse_rule("cache_pct>=-1pt"), [], comp),
                         ["gate: 1 rules, 1 failed", "    FAIL  cache_pct>=-1pt    -10.0 pt (60.0% → 50.0%)"])
        self.assertEqual(lines_of(gate.parse_rule("cache_pct>=-15pt"), [], comp),
                         ["gate: 1 rules, 0 failed", "    ok    cache_pct>=-15pt   -10.0 pt"])

    def test_share_change_shows_points_and_the_columns(self):
        this = [res("TC%d" % i) for i in range(8)] + [res("TC8", "FAIL"), res("TC9", "FAIL")]
        base = [res("TC%d" % i) for i in range(10)]
        comp = comparison(this, base)
        self.assertEqual(lines_of(gate.parse_rule("pass_pct>=-2pt"), [], comp),
                         ["gate: 1 rules, 1 failed", "    FAIL  pass_pct>=-2pt     -20.0 pt (100.0% → 80.0%)"])

    def test_exclamation_spares_a_change_within_noise(self):
        base_decs = [34, 30, 28, 36, 32, 27, 33, 29, 31, 35]
        this_decs = [30, 33, 26, 31, 30, 32, 29, 28, 34, 30]
        this = [res("TC%d" % i, dec=d) for i, d in enumerate(this_decs)]
        base = [res("TC%d" % i, dec=d) for i, d in enumerate(base_decs)]
        comp = comparison(this, base)
        self.assertEqual(lines_of(gate.parse_rule("decode_tps>=-4%!"), [], comp),
                         ["gate: 1 rules, 0 failed", "    ok    decode_tps>=-4%!   -4.8% (not significant)"])

    def test_exclamation_fails_a_significant_change(self):
        this = [res("TC%d" % i, dec=30.0) for i in range(30)]
        base = [res("TC%d" % i, dec=40.0) for i in range(30)]
        comp = comparison(this, base)
        self.assertEqual(lines_of(gate.parse_rule("decode_tps>=-5%!"), [], comp),
                         ["gate: 1 rules, 1 failed", "    FAIL  decode_tps>=-5%!   -25.0% (40.0 → 30.0)"])

    def test_no_common_requests_has_no_value(self):
        comp = comparison([res("TC09")], [res("TC01")])
        self.assertEqual(lines_of(gate.parse_rule("decode_tps>=-5%,decode_tps>=-5%?"), [res("TC09")], comp),
                         ["gate: 2 rules, 1 failed", "    FAIL  decode_tps>=-5%    decode_tps: no value",
                          "    ok    decode_tps>=-5%?   decode_tps: no value (skipped)"])


class GateBlockTests(unittest.TestCase):
    def test_header_counts_the_failed_rules(self):
        results = [res("TC01", "FAIL"), res("TC02", dec=30.0)]
        comp = comparison([res("TC02", dec=20.0)], [res("TC02", dec=30.0)])
        lines = lines_of(gate.parse_rule("fail<=0,pass_pct>=50,decode_tps>=-5%"), results, comp)
        self.assertEqual(lines[0], "gate: 3 rules, 2 failed")
        self.assertEqual([ln[:10] for ln in lines[1:]], ["    FAIL  ", "    ok    ", "    FAIL  "])
        self.assertIn("(30.0 → 20.0)", lines[3])  # the baseline and this-run columns of the change

    def test_block_with_no_rules(self):
        self.assertEqual(lines_of([], [res("TC01")]), ["gate: 0 rules, 0 failed"])

    def test_own_run_header_names_the_requests_the_mode_touched(self):
        results = [res("TC%02d" % (i + 1), own=(i < 3)) for i in range(7)]
        lines = lines_of(gate.parse_rule("fail<=0,pass_pct>=40"), results)
        self.assertEqual(lines[0], "gate: 2 rules, 0 failed · own compaction over 3 of 7 requests")

    def test_the_own_clause_counts_a_halted_run_too(self):
        """A compaction that gave no summary leaves the requests the mode was going to run as `SKIPped` rows that
        still carry `own_summary`: the header counts the whole subset, because the absolute figures under it are that
        condition's over that subset — every request past the compaction is one this run could not answer at all.
        Keying the line on the requests that ran prints `over 0 of 7 requests` and reads as a teacher-forced run
        that happened to lose a few rows, which is a different condition and a different gate."""
        halted = [dict(res("TC%02d" % (i + 1), ev="SKIP", own=True), fail_reason="own compaction skipped")
                  for i in range(3)]
        ran = [res("TC%02d" % (i + 1)) for i in range(3, 7)]
        lines = lines_of(gate.parse_rule("fail<=0,pass_pct>=40"), halted + ran)
        self.assertEqual(lines[0], "gate: 2 rules, 0 failed · own compaction over 3 of 7 requests")

    def test_teacher_forced_header_says_nothing_about_the_condition(self):
        # the exact line: anything appended to a run with no own results is a regression
        results = [res("TC%02d" % (i + 1)) for i in range(7)]
        lines = lines_of(gate.parse_rule("fail<=0,pass_pct>=40"), results)
        self.assertEqual(lines[0], "gate: 2 rules, 0 failed")


class ShippedPairTests(unittest.TestCase):
    """The gate must show the same figures the Metrics table shows, on a real run and a real baseline."""

    def markdown_stdout(self, argv):
        out, err = io.StringIO(), io.StringIO()
        code = None
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                replay_bench.main(list(argv))
            except SystemExit as e:
                code = e.code
        return code, out.getvalue(), err.getvalue()

    def test_relative_rule_shows_the_metrics_table_columns(self):
        code, out, err = self.markdown_stdout(["--state", FLINT_FULL, "--compare-state", BIT4_FULL,
                                               "--gate", "decode_tps>=+1000%", "--report-format", "markdown",
                                               "--no-mdcat"])
        self.assertEqual(code, 3)
        row = [ln for ln in out.splitlines() if "Native decode tok/s" in ln]
        self.assertEqual(len(row), 1, err)
        cells = [c.strip() for c in row[0].strip("|").split("|")]
        base_med, this_med = (v.split(" / ")[1] for v in cells[1:3])
        self.assertIn("FAIL", out)
        self.assertIn("gate: 1 rules, 1 failed", err)
        note = [ln for ln in err.splitlines() if "decode_tps>=+1000%" in ln][0]
        self.assertIn("(%s → %s)" % (base_med, this_med), note, note)

    def test_the_shown_change_is_the_common_request_statistics(self):
        raw, targets = load_state(FLINT_FULL)
        baseline = load_baseline(BIT4_FULL)
        target = targets[0]
        base_run = baseline.run_for(target, R.run_info("coding", target))
        comp = Comparison(compare.entries_from_run([target], raw)[0], compare.baseline_entry(base_run))
        this, base = compare.stats(comp.this_results), compare.stats(comp.base_results)
        self.assertNotEqual(this["native_dec_p50"], base["native_dec_p50"])  # a real change, not a dash
        shown = lines_of(gate.parse_rule("decode_tps>=+1000%"), [], comp)[1]
        self.assertIn("(%s → %s)" % (F.flt(base["native_dec_p50"], ".1f"), F.flt(this["native_dec_p50"], ".1f")),
                      shown, shown)
        self.assertIn("%+.1f%%" % (100 * (this["native_dec_p50"] / base["native_dec_p50"] - 1)), shown, shown)


if __name__ == "__main__":
    unittest.main()
