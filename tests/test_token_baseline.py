"""The token view of a case-suite run (bench/token_baseline.py): the shipped baseline found by model family, the output
token ratios, the canary columns and lines, the JSON `token_ratio` and the `token_ratio` gate metric.

    python3 -m unittest tests.test_token_baseline
"""

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import isolation  # noqa: E402,F401 imported for its side effect (test isolation)
from test_state import SplashLike  # noqa: E402 the tests folder is on sys.path above

import replay_bench  # noqa: E402 needs sys.path set above
from bench import canary_block, gate, paths, state, token_baseline  # noqa: E402 needs sys.path set above
from bench.cases import canary  # noqa: E402 needs sys.path set above

BASE_MODEL = "org/Foo-7B-GGUF:UD-Q8_K_XL"
LOW_MODEL = "org/Foo-7B-GGUF:UD-IQ1_S"
IDS = [tc["id"] for tc in canary.CANARY_CASES]


def header(model, suite="canary", thinking=None, cap=8192, started="2026-12-01T00:00:00+00:00", effort=None):
    return {"type": "run", "schema": 1, "suite": suite, "fixture": None, "started_at": started,
            "endpoint": "http://127.0.0.1:9/v1", "backend": "mock:9", "model": model,
            "request": {"temperature": 0.0, "thinking": thinking, "max_tokens": cap, "reasoning_effort": effort}}


def write_state(path, model, tokens, cut=(), **kw):
    """A synthetic case-suite state: `tokens` {case id: output tokens}, the ids in `cut` ended at the cap."""
    lines = [header(model, **kw)]
    for case_id, n in tokens.items():
        lines.append({"type": "result", "id": case_id, "tokens": n, "content": "FINAL: 1", "tool_calls": [],
                      "finish_reason": "length" if case_id in cut else "stop", "ttft_ms": 100, "total_ms": 900,
                      "eval_result": "PASS", "notes": []})
    lines.append({"type": "end", "cases": len(tokens), "interrupted": False})
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(json.dumps(ln) for ln in lines) + "\n")
    return path


def run_cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    code = None
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            replay_bench.main(["--no-mdcat"] + list(argv))
        except SystemExit as e:
            code = e.code
    return code, out.getvalue(), err.getvalue()


class Folder(unittest.TestCase):
    """A temporary states folder and baselines folder, the baselines folder standing in for the shipped one."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name
        self.baselines = os.path.join(self.dir, "baselines")
        os.makedirs(self.baselines)
        patch = mock.patch.object(paths, "BASELINES_DIR", self.baselines)
        patch.start()
        self.addCleanup(patch.stop)

    def baseline(self, name="base.jsonl", model=BASE_MODEL, tokens=None, **kw):
        return write_state(os.path.join(self.baselines, name), model, tokens or dict.fromkeys(IDS, 100), **kw)

    def run_state(self, tokens, model=LOW_MODEL, **kw):
        return write_state(os.path.join(self.dir, "run.jsonl"), model, tokens, **kw)


class Find(Folder):
    def found(self, model=LOW_MODEL, suite="canary", **request):
        head = header(model, suite=suite, **request)
        return token_baseline.find(model, suite, head)

    def test_the_same_family_is_found_and_a_lower_quant_of_it_inflates_nothing_by_itself(self):
        path = self.baseline()
        got = self.found()
        self.assertEqual((got.path, got.family, got.shipped), (path, "foo-7b", True))

    def test_the_baseline_itself_and_a_rerun_of_it_pick_nothing(self):
        self.baseline()
        self.assertIsNone(self.found(model=BASE_MODEL))
        self.assertIsNone(self.found(model=BASE_MODEL.lower()))

    def test_another_family_or_no_baseline_picks_nothing(self):
        self.baseline()
        self.assertIsNone(self.found(model="org/Bar-9B-GGUF:UD-IQ1_S"))
        os.remove(os.path.join(self.baselines, "base.jsonl"))
        self.assertIsNone(self.found())

    def test_another_thinking_switch_or_cap_picks_nothing(self):
        self.baseline(thinking="on")
        self.assertIsNone(self.found())                                 # think-off against think-on: deflation
        self.assertIsNotNone(self.found(thinking="on"))
        self.assertIsNone(self.found(thinking="on", cap=4096))

    def test_another_reasoning_effort_picks_nothing_and_not_sent_matches_only_not_sent(self):
        self.baseline()                                                 # effort not sent (null)
        self.assertIsNone(self.found(effort="high"))                    # null is unknown, never an explicit value
        self.assertIsNotNone(self.found())
        os.remove(os.path.join(self.baselines, "base.jsonl"))
        self.baseline(effort="medium")
        self.assertIsNone(self.found())
        self.assertIsNone(self.found(effort="high"))
        self.assertIsNotNone(self.found(effort="medium"))

    def test_a_medium_run_falls_back_to_a_not_sent_baseline_and_says_so(self):
        path = self.baseline()                                          # effort not sent (null)
        got = self.found(effort="medium")
        self.assertEqual((got.path, got.assumed_effort), (path, "medium"))
        self.assertIsNone(self.found().assumed_effort)

    def test_an_exact_medium_baseline_beats_the_not_sent_one(self):
        self.baseline("a_null.jsonl", started="2026-12-02T00:00:00+00:00")
        exact = self.baseline("b_medium.jsonl", effort="medium", started="2026-12-01T00:00:00+00:00")
        got = self.found(effort="medium")
        self.assertEqual((got.path, got.assumed_effort), (exact, None))

    def test_the_medium_fallback_is_one_way_and_only_for_medium_and_the_same_thinking_and_cap(self):
        self.baseline(effort="medium")
        self.assertIsNone(self.found())                                 # a not-sent run never takes a medium baseline
        os.remove(os.path.join(self.baselines, "base.jsonl"))
        self.baseline()
        self.assertIsNotNone(self.found(effort="medium"))               # the one fallback
        self.assertIsNone(self.found(effort="high"))
        self.assertIsNone(self.found(effort="medium", thinking="on"))
        self.assertIsNone(self.found(effort="medium", cap=4096))

    def test_math_reasoning_and_canary_are_one_suite_family_and_a_replay_suite_picks_nothing(self):
        self.baseline()
        for suite in ("math", "reasoning", "canary"):
            self.assertIsNotNone(self.found(suite=suite), suite)
        self.assertIsNone(self.found(suite="coding"))
        self.assertIsNone(self.found(suite="smoke"))

    def test_several_matches_the_exact_suite_first_then_the_newest(self):
        self.baseline("a.jsonl", suite="canary", started="2026-12-01T00:00:00+00:00")
        self.baseline("b.jsonl", suite="math", started="2026-12-02T00:00:00+00:00")
        self.baseline("c.jsonl", suite="math", started="2026-12-03T00:00:00+00:00")
        self.assertEqual(os.path.basename(self.found(suite="canary").path), "a.jsonl")
        self.assertEqual(os.path.basename(self.found(suite="math").path), "c.jsonl")
        self.assertEqual(os.path.basename(self.found(suite="reasoning").path), "c.jsonl")   # none exact: the newest


class Precision(unittest.TestCase):
    def full(self, model):
        return token_baseline.TokenBaseline({}, {"model": model}, None, True).full_precision

    def test_eight_bits_and_wider_or_no_quant_are_full_precision(self):
        for model in ("org/M-GGUF:UD-Q8_K_XL", "org/M-GGUF:Q8_0", "org/M-GGUF:BF16", "org/M-GGUF:F16", "org/M",
                      "org/M-fp16", "org/M-GGUF-UD-Q8_K_XL", "org/M-8bit"):
            self.assertTrue(self.full(model), model)

    def test_narrower_quants_are_not(self):
        for model in ("org/M-GGUF:Q2_0", "org/M-GGUF:UD-Q4_K_M", "org/M-GGUF:UD-IQ1_S", "org/M-4bit",
                      "org/M-GGUF:PQ2_0", "org/M-GGUF:Q4_0", "org/M-nvfp4", "org/M-MXFP4", "m-mlx-256k-nvfp4"):
            self.assertFalse(self.full(model), model)

    def test_the_quant_of_an_id(self):
        self.assertEqual(state.model_quant("ISTA/Flash-GSQ-RCO-GGUF:Q2_0"), "Q2_0")
        self.assertEqual(state.model_quant("org/M-GGUF-UD-Q8_K_XL"), "UD-Q8_K_XL")
        self.assertEqual(state.model_quant("mlx-community/M-4bit"), "4bit")
        self.assertIsNone(state.model_quant("org/Plain-Model"))


class Ratios(Folder):
    def view(self, tokens, base=None, cut=(), cap=8192):
        base_path = self.baseline(tokens=base or dict.fromkeys(IDS, 100))
        loaded = token_baseline.find(LOW_MODEL, "canary", header(LOW_MODEL))
        self.assertEqual(loaded.path, base_path)
        run = state.load_state(self.run_state(tokens, cut=cut))[0]
        (results,) = run.values()
        return token_baseline.view(results, header(LOW_MODEL, cap=cap), loaded)

    def test_median_p90_and_the_cases_over_one_and_a_half(self):
        tokens = dict.fromkeys(IDS, 100)
        tokens.update({"MT01": 100, "MT02": 200, "MT03": 150, "MT04": 151, "MT05": 400})
        tv = self.view(tokens)
        self.assertEqual((tv.pairs, tv.over, tv.cut), (60, 3, 0))     # 1.51, 2.0 and 4.0 are over 1.5; 1.5 is not
        self.assertEqual(tv.median, 1.0)
        self.assertAlmostEqual(tv.p90, 1.0)
        self.assertEqual(token_baseline.data(tv)["over_1_5"], 3)

    def test_a_cut_case_counts_at_the_cap_and_is_counted(self):
        tokens = dict.fromkeys(IDS, 100)
        tokens["MT01"] = 5000                                         # the server stopped early, at less than the cap
        tv = self.view(tokens, cut={"MT01"})
        self.assertEqual(tv.ratios["MT01"], (81.92, True))
        self.assertEqual(tv.cut, 1)
        self.assertEqual(tv.of(["MT01", "MT02"])[2], True)
        self.assertEqual(tv.of(["MT02"])[2], False)
        self.assertIn("(1 cut, counted at the cap)", " ".join(token_baseline.lines(tv)))

    def test_a_runaway_case_counts_at_the_cap_like_a_cut(self):
        self.baseline()
        loaded = token_baseline.find(LOW_MODEL, "canary", header(LOW_MODEL))
        results = dict(state.load_state(self.run_state(dict.fromkeys(IDS, 100)))[0].popitem()[1])
        results["MT01"] = dict(results["MT01"], tokens=0, finish_reason=None, error="runaway: over 8192 tokens: ...")
        tv = token_baseline.view(results, header(LOW_MODEL), loaded)
        self.assertEqual(tv.ratios["MT01"], (81.92, True))
        self.assertEqual((tv.pairs, tv.cut), (60, 1))

    def test_a_forty_case_run_against_a_sixty_case_baseline_pairs_forty(self):
        tv = self.view(dict.fromkeys(IDS[:40], 200))
        self.assertEqual((tv.pairs, tv.median), (40, 2.0))
        self.assertIn("40/40 cases over 1.5x", " ".join(token_baseline.lines(tv)))

    def test_no_paired_case_is_no_view_and_none_over_is_zero(self):
        self.baseline(tokens={"MT01": 100})
        base = token_baseline.find(LOW_MODEL, "canary", header(LOW_MODEL))
        self.assertIsNone(token_baseline.view({"RS01": {"tokens": 5}}, header(LOW_MODEL), base))
        self.assertIsNone(token_baseline.view({"MT01": {"tokens": 5}}, header(LOW_MODEL), None))
        self.assertIsNone(token_baseline.data(None))
        tv = self.view(dict.fromkeys(IDS, 100))
        self.assertEqual(token_baseline.data(tv)["over_1_5"], 0)

    def test_the_warning_thresholds(self):
        self.assertFalse(self.view(dict.fromkeys(IDS, 119)).inflated)               # median x1.19
        self.assertTrue(self.view(dict.fromkeys(IDS, 120)).inflated)                # median x1.20
        quarter = dict.fromkeys(IDS, 100)
        quarter.update(dict.fromkeys(IDS[:15], 300))                                # 15/60 = 25%: not more than 25%
        self.assertFalse(self.view(quarter).inflated)
        quarter["MT21"] = 300                                                       # 16/60: over a quarter
        tv = self.view(quarter)
        self.assertTrue(tv.inflated)
        self.assertLess(tv.median, 1.2)
        self.assertIn("token inflation:", " ".join(token_baseline.lines(tv)))
        self.assertNotIn("token inflation:", " ".join(token_baseline.lines(self.view(dict.fromkeys(IDS, 100)))))

    def test_the_block_has_the_columns_and_a_row_cell_marks_a_cut(self):
        tokens = dict.fromkeys(IDS, 200)
        tv = self.view(tokens, cut={"RS01"})
        results = [{"id": i, "eval_result": "PASS"} for i in IDS]
        table = canary_block.block(results, None, tv)[0]
        self.assertEqual([str(c) for c in table.header[-2:]], ["Tok x", ">1.5x"])
        self.assertEqual([str(r[-2]) for r in table.rows], ["x2.00", "x2.00", "≥x2.00", "x2.00"])
        self.assertEqual([str(r[-1]) for r in table.rows], ["20", "10", "20", "10"])
        plain = canary_block.block(results)
        self.assertEqual(len(plain), 1)
        self.assertNotIn("Tok x", [str(c) for c in plain[0].header])


class Cli(Folder):
    def setUp(self):
        super().setUp()
        self.baseline()

    def markdown(self, path, *extra):
        return run_cli("--state", path, "--report-format", "markdown", *extra)

    def test_a_lower_quant_prints_the_baseline_the_summary_and_the_warning(self):
        path = self.run_state(dict.fromkeys(IDS, 200))
        code, out, _ = self.markdown(path)
        self.assertIn("baseline: Foo-7B-GGUF:UD-Q8_K_XL canary (shipped, same family foo-7b)", out)
        self.assertIn("tokens vs baseline: median x2.00, p90 x2.00, 60/60 cases over 1.5x", out)
        self.assertIn("token inflation:", out)
        self.assertIn("| Tok x", out)

    def test_the_baseline_itself_prints_no_line_but_the_canary_block(self):
        _, out, _ = self.markdown(os.path.join(self.baselines, "base.jsonl"))
        self.assertIn("### Canary", out)                  # the block the positive case adds its lines to
        self.assertNotIn("baseline:", out)
        self.assertNotIn("Tok x", out)

    def test_no_baseline_switches_it_off_and_compare_state_wins_over_auto(self):
        path = self.run_state(dict.fromkeys(IDS, 200))
        _, out, _ = self.markdown(path, "--no-baseline")
        self.assertIn("### Canary", out)
        self.assertNotIn("baseline:", out)
        other = write_state(os.path.join(self.dir, "other.jsonl"), "org/Other-3B", dict.fromkeys(IDS, 50))
        _, out, _ = self.markdown(path, "--compare-state", other)
        self.assertIn("baseline: Other-3B canary (--compare-state)", out)
        self.assertIn("median x4.00", out)
        self.assertNotIn("shipped", out)
        _, out, _ = self.markdown(path, "--compare-state", other, "--no-baseline")     # an explicit baseline stays
        self.assertIn("median x4.00", out)

    def test_an_unknown_family_prints_no_line(self):
        path = self.run_state(dict.fromkeys(IDS, 200), model="org/Quux-9B-GGUF:UD-IQ1_S")
        _, out, _ = self.markdown(path)
        self.assertIn("### Canary", out)
        self.assertNotIn("baseline:", out)

    def test_a_baseline_below_full_precision_says_so(self):
        os.remove(os.path.join(self.baselines, "base.jsonl"))
        self.baseline(model="org/Foo-7B-GGUF:Q2_0")
        _, out, _ = self.markdown(self.run_state(dict.fromkeys(IDS, 200), model="org/Foo-7B-GGUF:UD-IQ1_S"))
        self.assertIn("baseline is not full precision (Q2_0)", out)

    def test_a_medium_run_against_a_not_sent_baseline_prints_and_exports_the_assumption(self):
        self.baseline()
        path = self.run_state(dict.fromkeys(IDS, 200), effort="medium")
        _, out, _ = self.markdown(path)
        self.assertIn("(sent no effort; server default assumed medium)", out)
        _, out, _ = run_cli("--state", path, "--report-format", "json")
        self.assertEqual(json.loads(out)["runs"][0]["token_ratio"]["baseline"]["assumed_effort"], "medium")

    def test_json_has_the_token_ratio_and_null_without_a_baseline(self):
        path = self.run_state(dict.fromkeys(IDS, 200))
        _, out, _ = run_cli("--state", path, "--report-format", "json")
        ratio = json.loads(out)["runs"][0]["token_ratio"]
        self.assertEqual((ratio["median"], ratio["p90"], ratio["over_1_5"], ratio["pairs"], ratio["cut"]),
                         (2.0, 2.0, 60, 60, 0))
        self.assertEqual(ratio["baseline"], {"model": BASE_MODEL, "file": "base.jsonl", "family": "foo-7b",
                                             "shipped": True, "full_precision": True,
                                             "request_mismatch": [], "assumed_effort": None,
                                             "match": "exact", "match_on": []})
        _, out, _ = run_cli("--state", path, "--report-format", "json", "--no-baseline")
        self.assertIsNone(json.loads(out)["runs"][0]["token_ratio"])
        _, out, _ = run_cli("--state", self.run_state(dict.fromkeys(IDS, 200), model="org/Quux-9B"),
                            "--report-format", "json")
        self.assertIsNone(json.loads(out)["runs"][0]["token_ratio"])

    def test_json_canary_rows_are_the_terminal_rows_with_the_token_columns(self):
        path = self.run_state(dict.fromkeys(IDS, 200), cut=())
        _, out, _ = run_cli("--state", path, "--report-format", "json")
        rows = json.loads(out)["runs"][0]["canary"]
        self.assertEqual([r["category"] for r in rows], [label for _, _, label in canary_block.TIER_ROWS])
        first = rows[0]
        self.assertEqual((first["pass"], first["warn"], first["fail"], first["pass_pct"]), (0, 0, 20, 0.0))
        self.assertEqual((first["token_ratio_median"], first["over_1_5"], first["token_cut"]), (2.0, 20, False))
        self.assertEqual((first["ttft_p50_ms"], first["time_p50_ms"]), (100, 900))
        self.assertTrue(first["ci_low"] == 0.0 and 0 < first["ci_high"] < 100)
        self.assertTrue(json.loads(out)["runs"][0]["token_ratio"]["inflated"])
        _, out, _ = run_cli("--state", path, "--report-format", "json", "--no-baseline")
        row = json.loads(out)["runs"][0]["canary"][0]
        self.assertEqual((row["token_ratio_median"], row["over_1_5"]), (None, 0))

    def test_json_canary_of_a_state_without_the_hard_tier_has_its_two_base_rows(self):
        base_ids = [i for i in IDS if canary.tier(i) == canary.TIER_BASE]
        path = self.run_state(dict.fromkeys(base_ids, 200))
        _, out, _ = run_cli("--state", path, "--report-format", "json", "--no-baseline")
        rows = json.loads(out)["runs"][0]["canary"]
        self.assertEqual([r["category"] for r in rows], ["Math base", "Reasoning base"])

    def test_html_report_has_the_canary_tiers_and_the_token_view(self):
        path = self.run_state(dict.fromkeys(IDS, 200))
        _, out, _ = run_cli("--state", path, "--report-format", "html")
        for text in ("Math base", "Math hard", "Reasoning hard", "tokens vs baseline: median x2.00", "token inflation"):
            self.assertIn(text, out)

    def test_a_compare_state_that_asked_differently_stays_the_baseline_and_is_flagged(self):
        path = self.run_state(dict.fromkeys(IDS, 200))
        asked = write_state(os.path.join(self.dir, "asked.jsonl"), "org/Other-3B", dict.fromkeys(IDS, 50), cap=4096,
                            effort="high", thinking="on")
        _, out, _ = self.markdown(path, "--compare-state", asked)
        self.assertIn("baseline: Other-3B canary (--compare-state)", out)
        self.assertIn("warning: baseline asked differently: thinking: on vs null, max_tokens: 4096 vs 8192, "
                      "reasoning_effort: high vs null", out)
        self.assertIn("median x4.00", out)
        _, out, _ = run_cli("--state", path, "--report-format", "json", "--compare-state", asked)
        base = json.loads(out)["runs"][0]["token_ratio"]["baseline"]
        self.assertEqual(base["request_mismatch"], ["thinking: on vs null", "max_tokens: 4096 vs 8192",
                                                    "reasoning_effort: high vs null"])
        same = write_state(os.path.join(self.dir, "same.jsonl"), "org/Other-3B", dict.fromkeys(IDS, 50))
        _, out, _ = self.markdown(path, "--compare-state", same)
        self.assertNotIn("asked differently", out)
        _, out, _ = run_cli("--state", path, "--report-format", "json", "--compare-state", same)
        self.assertEqual(json.loads(out)["runs"][0]["token_ratio"]["baseline"]["request_mismatch"], [])

    def test_a_suite_without_canary_rows_has_no_token_view_even_with_compare_state(self):
        mine = write_state(os.path.join(self.dir, "v1.jsonl"), LOW_MODEL, dict.fromkeys(IDS, 200), suite="vision")
        other = write_state(os.path.join(self.dir, "v2.jsonl"), "org/Other-3B", dict.fromkeys(IDS, 50), suite="vision")
        _, out, _ = run_cli("--state", mine, "--compare-state", other, "--report-format", "json")
        self.assertIsNone(json.loads(out)["runs"][0]["token_ratio"])

    def test_the_gate_fails_an_inflated_run_and_passes_a_normal_one(self):
        inflated = self.run_state(dict.fromkeys(IDS, 200))
        code, _, err = self.markdown(inflated, "--gate", "token_ratio<=1.2")
        self.assertEqual(code, 3)
        self.assertIn("token_ratio<=1.2", err)
        self.assertIn("x2.00", err)
        normal = write_state(os.path.join(self.dir, "normal.jsonl"), LOW_MODEL, dict.fromkeys(IDS, 101))
        code, _, err = self.markdown(normal, "--gate", "token_ratio<=1.2")
        self.assertIn(code, (None, 0))      # main returns without exiting when no rule failed
        self.assertIn("x1.01", err)

    def test_the_gate_without_a_baseline_has_no_value_and_a_relative_rule_is_refused(self):
        path = self.run_state(dict.fromkeys(IDS, 200), model="org/Quux-9B")
        code, _, err = self.markdown(path, "--gate", "token_ratio<=1.2")
        self.assertEqual(code, 3)
        self.assertIn("token_ratio: no value", err)
        code, _, _ = self.markdown(path, "--gate", "token_ratio<=1.2?")
        self.assertIn(code, (None, 0))
        code, _, err = self.markdown(path, "--gate", "token_ratio<=+20%", "--compare-state", path)
        self.assertEqual(code, 2)
        self.assertIn("token_ratio is already a ratio", err)
        self.assertIn("token_ratio", gate.GATE_METRICS)


class Live(Folder):
    """A live run (the mock answers every case with 7 output tokens) finds the baseline too, and `--no-baseline`
    reaches the live finish."""

    def run_live(self, *extra):
        with SplashLike(lambda payload: {"text": "FINAL: 1"}) as srv:
            return run_cli("--suite", "canary", "--endpoint", srv.url, "--no-save-state", "--report-format",
                           "markdown", *extra)

    def test_a_live_run_picks_the_baseline_and_no_baseline_turns_it_off(self):
        self.baseline(model="org/M-GGUF:UD-Q8_K_XL", tokens=dict.fromkeys(IDS, 3))     # the mock server's model is `m`
        _, out, err = self.run_live()
        self.assertIn("baseline: M-GGUF:UD-Q8_K_XL canary (shipped, same family m)", out, err)
        self.assertIn("tokens vs baseline: median x2.33, p90 x2.33, 60/60 cases over 1.5x", out)
        _, out, err = self.run_live("--no-baseline")
        self.assertIn("### Canary", out, err)
        self.assertNotIn("baseline:", out)


class ShippedBaselines(unittest.TestCase):
    """The shipped folder, not a temporary one: a lower quant of the 27B finds the 27B baseline."""

    def test_a_27b_iq1_s_run_picks_the_27b_baseline_and_nothing_else_does(self):
        head = header("unsloth/Qwen3.8-27B-GGUF:UD-IQ1_S")
        got = token_baseline.find(head["model"], "canary", head)
        self.assertEqual(got.family, "qwen3.8-27b")
        self.assertEqual(got.model, "unsloth/Qwen3.8-27B-GGUF:UD-Q8_K_XL")
        self.assertTrue(got.full_precision)
        self.assertEqual(got.cap, 8192)
        self.assertIsNone(token_baseline.find(got.model, "canary", header(got.model)))      # the baseline itself
        flash = token_baseline.find("unsloth/Qwen3.8-Flash-Next-GGUF:UD-IQ1_S", "canary", head)
        self.assertEqual(flash.family, "qwen3.8-flash-next")
        self.assertTrue(flash.full_precision)
        self.assertEqual(flash.quant, "Q8_0")
        self.assertEqual(flash.model, "unsloth/Qwen3.8-Flash-Next-GGUF:Q8_0")
        self.assertIsNone(token_baseline.find("org/Unknown-1B", "canary", head))

    def test_an_xhigh_run_of_another_27b_quant_picks_the_xhigh_baseline_and_the_baseline_itself_none(self):
        head = header("unsloth/Qwen3.8-27B-GGUF:UD-IQ1_S", effort="xhigh")
        got = token_baseline.find(head["model"], "canary", head)
        self.assertEqual(got.header["request"]["reasoning_effort"], "xhigh")
        self.assertEqual(got.model, "unsloth/Qwen3.8-27B-GGUF:UD-Q8_K_XL")
        self.assertIn("_e-xhigh_", os.path.basename(got.path))
        self.assertIsNone(token_baseline.find(got.model, "canary", header(got.model, effort="xhigh")))
        low = token_baseline.find(head["model"], "canary", header(head["model"], effort="low"))
        self.assertIn("_e-low_", os.path.basename(low.path))
        self.assertIsNone(token_baseline.find(head["model"], "canary", header(head["model"], effort="high")))

    def test_a_partial_qwen_name_finds_its_own_version_and_a_bare_size_the_newest(self):
        for model, shipped in (("org/Qwen4-35B", "unsloth/Qwen4-35B-A3B-GGUF:UD-Q8_K_XL"),
                               ("org/35B", "unsloth/Qwen4-35B-A3B-GGUF:UD-Q8_K_XL"),
                               ("org/Qwen3.6-35B", "unsloth/Qwen3.6-35B-A3B-MTP-GGUF:UD-Q8_K_XL")):
            got = token_baseline.find(model, "canary", header(model))
            self.assertEqual(got.model, shipped, model)



QWEN = "unsloth/Qwen3.8-27B-GGUF:UD-Q8_K_XL"
FLASH = "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:Q2_0"
INKLING = "unsloth/Inkling-2-Mini-GGUF:UD-Q8_K_XL"


class FamilyParts(unittest.TestCase):
    def parts(self, key):
        p = token_baseline.family_parts(key)
        return p.vendor, p.version, sorted(p.sizes), sorted(p.variants)

    def test_a_key_splits_into_vendor_version_sizes_and_variant_words(self):
        self.assertEqual(self.parts("qwen3.8-27b"), ("qwen", "3.8", ["27b"], []))
        self.assertEqual(self.parts("qwen3.8-flash-next"), ("qwen", "3.8", [], ["flash", "next"]))
        self.assertEqual(self.parts("qwen3.6-35b-a3b"), ("qwen", "3.6", ["35b", "a3b"], []))
        self.assertEqual(self.parts("gemma-4-e4b-it-qat"), ("gemma", "4", ["e4b"], []))
        self.assertEqual(self.parts("inkling-2-mini"), ("inkling", "2", [], ["mini"]))

    def test_a_bare_number_that_does_not_follow_the_vendor_is_no_part_at_all(self):
        self.assertEqual(self.parts("ternary-bonsai-2-27b"), ("ternary", None, ["27b"], ["bonsai"]))

    def test_a_vendor_and_version_token_anywhere_in_the_name_is_the_vendor(self):
        self.assertEqual(self.parts("swift-1.5-qwen3.8-27b"), ("qwen", "3.8", ["27b"], ["swift"]))
        self.assertEqual(self.parts("foo-flash-next"), ("foo", None, [], ["flash", "next"]))


class Tiers(Folder):
    """Which shipped family a run finds: exact, contains, near, vendor, weak, in that order."""

    def found(self, model, **request):
        head = header(model, **request)
        return token_baseline.find(model, "canary", head, folder=self.baselines)

    def families(self, *models):
        for i, model in enumerate(models):
            self.baseline(name="b%d.jsonl" % i, model=model)

    def pick(self, model):
        got = self.found(model)
        return (got.family, got.match, got.match_on) if got else None

    def test_the_five_user_examples(self):
        self.families(QWEN, FLASH, INKLING)
        self.assertEqual(self.pick("org/Qwen3.8-27B-4bit"), ("qwen3.8-27b", "exact", []))
        self.assertIsNone(self.pick("org/Qwen3.6-27B-4bit"))        # another version is another model
        self.assertEqual(self.pick("org/Qwen-27B-4bit"), ("qwen3.8-27b", "near", ["qwen", "27b"]))
        self.assertEqual(self.pick("prism-ml/Ternary-Bonsai-2-27B-gguf:PQ2_0"), ("qwen3.8-27b", "weak", ["27b"]))
        self.assertIsNone(self.pick("org/Qwen3.7-Flash-Next-GGUF"))
        self.assertEqual(self.pick("org/Qwen-Flash-Next-GGUF"), ("qwen3.8-flash-next", "near", ["qwen", "flash",
                                                                                                 "next"]))
        self.assertEqual(self.pick("org/Foo-Flash-Next-GGUF"), ("qwen3.8-flash-next", "weak", ["flash", "next"]))

    def test_a_name_with_extra_parts_that_holds_the_whole_family_is_a_contains_match(self):
        self.families(QWEN, FLASH)
        self.assertEqual(self.pick("ukisai/Swift-1.5-Qwen3.8-27b"), ("qwen3.8-27b", "contains", []))
        self.assertEqual(self.pick("org/Qwen3.8-27B-Coder-GGUF"), ("qwen3.8-27b", "contains", []))
        self.assertEqual(self.pick("org/Qwen3.8-Flash-Next-Turbo"), ("qwen3.8-flash-next", "contains", []))

    def test_a_contains_match_needs_the_version_too(self):
        self.families(QWEN)
        self.assertIsNone(self.pick("ukisai/Swift-1.5-Qwen3.6-27b"))

    def test_inkling_matches_nothing_but_its_own_family(self):
        self.families(QWEN, FLASH, INKLING)
        self.assertEqual(self.pick("org/Inkling-2-Mini-4bit"), ("inkling-2-mini", "exact", []))
        self.assertIsNone(self.pick("org/Inkling-3-Mini-4bit"))
        self.assertEqual(self.pick("org/Inkling-Mini-4bit"), ("inkling-2-mini", "near", ["inkling", "mini"]))
        self.assertIsNone(self.found("org/Mini-Thing-1B"))
        self.assertIsNone(self.found("org/Qwen3.8-35B-A3B"))        # same vendor and version, no shared part

    def test_the_best_tier_wins(self):
        self.families("org/Swift-Qwen3.8-27B", QWEN, "org/Qwen-27B", "org/Bar-27B")
        run = "org/Swift-Qwen3.8-27B-4bit"
        for expected in (("swift-qwen3.8-27b", "exact"), ("qwen3.8-27b", "contains"), ("qwen-27b", "near"),
                         ("bar-27b", "weak")):
            self.assertEqual(self.pick(run)[:2], expected)
            os.remove(os.path.join(self.baselines, sorted(os.listdir(self.baselines))[0]))

    def test_a_weak_match_needs_one_family_and_says_so_when_there_are_two(self):
        self.families(QWEN, "org/Other-27B-GGUF:Q8_0")
        got = self.found("prism-ml/Ternary-Bonsai-2-27B-gguf:PQ2_0")
        self.assertEqual((got.match, got.results, got.ambiguous), ("weak", {}, ["other-27b", "qwen3.8-27b"]))
        tv = token_baseline.view({"RS01": {"tokens": 5}}, header("x"), got)
        self.assertEqual(token_baseline.lines(tv), ["no baseline: ambiguous weak match (other-27b, qwen3.8-27b)"])
        self.assertIsNone(token_baseline.data(tv))

    def test_the_request_rules_apply_at_every_tier(self):
        self.baseline(model="org/Qwen3.8-27B", thinking="on")
        self.assertIsNone(self.found("org/Qwen-27B"))
        self.assertEqual(self.found("org/Qwen-27B", thinking="on").match, "near")

    def test_the_label_names_the_tier(self):
        self.families(QWEN)
        for model, text in (("org/Qwen-27B", "(shipped, near match qwen-27b ~ qwen3.8-27b)"),
                            ("org/Bar-27B", "(shipped, weak match on 27b)"),
                            ("org/Swift-Qwen3.8-27B", "(shipped, contains qwen3.8-27b)"),
                            ("org/Qwen3.8-27B-4bit", "(shipped, same family qwen3.8-27b)")):
            got = self.found(model)
            tv = token_baseline.view({"RS01": {"tokens": 5}}, header(model), got)
            self.assertIn(text, token_baseline.lines(tv)[0])

    def test_json_names_the_match_and_what_it_shares(self):
        self.families(QWEN)
        got = self.found("org/Qwen-27B")
        tv = token_baseline.view(dict.fromkeys(IDS, {"tokens": 200}), header("org/Qwen-27B"), got)
        b = token_baseline.data(tv)["baseline"]
        self.assertEqual((b["match"], b["match_on"]), ("near", ["qwen", "27b"]))
        exact = token_baseline.data(token_baseline.view(dict.fromkeys(IDS, {"tokens": 200}), header(QWEN),
                                                        self.found("org/Qwen3.8-27B-4bit")))["baseline"]
        self.assertEqual((exact["match"], exact["match_on"]), ("exact", []))


class VendorTier(Folder):
    """A run that names no size finds the one shipped family of its vendor: `ornith` -> `ornith-1.5-122b`."""

    ORNITH = "unsloth/Ornith-1.5-122B-GGUF:UD-IQ3_XXS"

    def pick(self, model):
        got = token_baseline.find(model, "canary", header(model), folder=self.baselines)
        return (got.family, got.match, got.match_on) if got else None

    def families(self, *models):
        for i, model in enumerate(models):
            self.baseline(name="b%d.jsonl" % i, model=model)

    def test_the_six_ways_to_name_the_ornith_family_find_it(self):
        self.families(self.ORNITH, QWEN)
        for model, tier in (("Ornith-1.5-122B", "exact"), ("Ornith-122B", "near"), ("Foo-1.5-122B", "weak"),
                            ("1.5-122B", "weak"), ("Foo-122B", "weak"), ("Ornith-1.5", "vendor"), ("Ornith", "vendor")):
            self.assertEqual(self.pick("org/" + model + "-GGUF")[:2], ("ornith-1.5-122b", tier), model)

    def test_the_vendor_tier_says_what_it_shares(self):
        self.families(self.ORNITH)
        self.assertEqual(self.pick("org/Ornith-1.5"), ("ornith-1.5-122b", "vendor", ["ornith", "1.5"]))
        self.assertEqual(self.pick("org/Ornith"), ("ornith-1.5-122b", "vendor", ["ornith"]))
        self.assertIsNone(self.pick("org/Ornith-2"))        # two versions that differ are no vendor match

    def test_a_version_alone_or_another_size_is_no_vendor_match(self):  # passes-at-base: guards today's rules keep
        self.families(self.ORNITH, QWEN)
        self.assertIsNone(self.pick("org/Bar-1.5-7B"))
        self.assertIsNone(self.pick("org/Ornith-1.5-35B"))
        self.assertIsNone(self.pick("org/Qwen3.8-Flash-Next-GGUF"))     # another family's variants: not this vendor's
        self.assertEqual(self.pick("org/Swift-1.5-Qwen3.8-27b"), ("qwen3.8-27b", "contains", []))

    def test_a_vendor_with_two_families_is_ambiguous_and_gives_no_baseline(self):
        self.families(QWEN, FLASH, INKLING)
        for model in ("org/Qwen3.8", "org/Qwen"):
            got = token_baseline.find(model, "canary", header(model), folder=self.baselines)
            self.assertEqual((got.match, got.results, got.ambiguous),
                             ("vendor", {}, ["qwen3.8-27b", "qwen3.8-flash-next"]))
        tv = token_baseline.view({"RS01": {"tokens": 5}}, header("x"), got)
        self.assertEqual(token_baseline.lines(tv),
                         ["no baseline: ambiguous vendor match (qwen3.8-27b, qwen3.8-flash-next)"])

    def test_the_label_names_the_vendor_match(self):
        self.families(self.ORNITH)
        got = token_baseline.find("org/Ornith-1.5", "canary", header("org/Ornith-1.5"), folder=self.baselines)
        tv = token_baseline.view({"RS01": {"tokens": 5}}, header("org/Ornith-1.5"), got)
        self.assertIn("(shipped, vendor match ornith-1.5 ~ ornith-1.5-122b)", token_baseline.lines(tv)[0])


class PartialSizes(Folder):
    """A run that names some of a family's sizes finds its own version first: `Qwen4-35B` -> `qwen4-35b-a3b`."""

    Q4 = "unsloth/Qwen4-35B-A3B-GGUF:UD-Q8_K_XL"
    Q36 = "unsloth/Qwen3.6-35B-A3B-MTP-GGUF:UD-Q8_K_XL"

    def pick(self, model):
        got = token_baseline.find(model, "canary", header(model), folder=self.baselines)
        if got is None:
            return None
        return (got.family, got.match) if not got.ambiguous else ("ambiguous", got.match, got.ambiguous)

    def test_a_subset_of_the_sizes_prefers_the_runs_own_version_over_another_one(self):
        for i, model in enumerate((self.Q36, self.Q4)):
            self.baseline(name="b%d.jsonl" % i, model=model)
        for model, family in (("org/Qwen4-35B", "qwen4-35b-a3b"), ("org/qwen-4-35b", "qwen4-35b-a3b"),
                              ("org/Qwen3.6-35B", "qwen3.6-35b-a3b-mtp"),
                              ("org/Qwen3.6-35B-A3B", "qwen3.6-35b-a3b-mtp")):
            self.assertEqual(self.pick(model), (family, "partial"), model)

    def test_the_newest_version_of_a_vendor_wins_a_weak_match_only_when_one_family_has_it(self):
        for i, model in enumerate((self.Q36, self.Q4)):
            self.baseline(name="b%d.jsonl" % i, model=model)
        for model in ("org/35B", "org/35B-A3B"):
            self.assertEqual(self.pick(model), ("qwen4-35b-a3b", "weak"), model)
        self.baseline(name="b2.jsonl", model="unsloth/Qwen4-35B-GGUF:Q8_0")
        self.assertEqual(self.pick("org/35B")[0], "ambiguous")
        self.baseline(name="b3.jsonl", model="org/Other-35B-GGUF:Q8_0")
        self.assertEqual(self.pick("org/35B")[0], "ambiguous")

    def test_the_vendor_tier_the_exact_ids_and_the_other_rows_stay(self):  # passes-at-base: guards today's rules keep
        for i, model in enumerate((self.Q36, self.Q4, QWEN, FLASH)):
            self.baseline(name="b%d.jsonl" % i, model=model)
        self.assertEqual(self.pick("unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL"), ("qwen4-35b-a3b", "exact"))
        self.assertEqual(self.pick("unsloth/Qwen3.6-35B-A3B-MTP-GGUF:UD-Q4_K_XL"), ("qwen3.6-35b-a3b-mtp", "exact"))
        self.assertEqual(self.pick("org/Qwen4"), ("qwen4-35b-a3b", "vendor"))
        self.assertEqual(self.pick("org/Qwen3.6"), ("qwen3.6-35b-a3b-mtp", "vendor"))
        self.assertEqual(self.pick("org/Qwen-35B"), ("qwen4-35b-a3b", "near"))
        self.assertEqual(self.pick("org/Qwen3.8")[0], "ambiguous")
        self.assertEqual(self.pick("org/Qwen")[0], "ambiguous")
        self.assertIsNone(self.pick("org/Bar-1.5-7B"))

    def test_another_version_is_never_a_near_match_and_a_versionless_name_takes_the_newest(self):
        for i, model in enumerate((self.Q36, self.Q4, QWEN)):
            self.baseline(name="b%d.jsonl" % i, model=model)
        self.assertIsNone(self.pick("org/Qwen3.5-27B"))     # was near qwen3.8-27b
        self.assertEqual(self.pick("org/Qwen-35B"), ("qwen4-35b-a3b", "near"))
        self.assertEqual(self.pick("org/Qwen-27B"), ("qwen3.8-27b", "near"))
        self.assertIsNone(self.pick("org/Qwen3.7-35B-A3B"))
        os.remove(os.path.join(self.baselines, "b1.jsonl"))
        self.assertEqual(self.pick("org/Qwen-35B"), ("qwen3.6-35b-a3b-mtp", "near"))

    def test_the_two_35b_baselines_do_not_find_each_other(self):
        self.baseline(name="b0.jsonl", model=self.Q36)
        self.assertIsNone(self.pick(self.Q4))
        os.remove(os.path.join(self.baselines, "b0.jsonl"))
        self.baseline(name="b1.jsonl", model=self.Q4)
        self.assertIsNone(self.pick(self.Q36))

    def test_the_label_and_the_json_name_the_partial_match(self):
        self.baseline(model=self.Q4)
        got = token_baseline.find("org/Qwen4-35B", "canary", header("org/Qwen4-35B"), folder=self.baselines)
        tv = token_baseline.view(dict.fromkeys(IDS, {"tokens": 200}), header("org/Qwen4-35B"), got)
        self.assertIn("(shipped, partial match qwen4-35b ~ qwen4-35b-a3b)", token_baseline.lines(tv)[0])
        b = token_baseline.data(tv)["baseline"]
        self.assertEqual((b["match"], b["match_on"]), ("partial", ["qwen", "35b"]))


class ShippedTiers(unittest.TestCase):
    def test_the_two_shipped_35b_baselines_do_not_resolve_to_each_other(self):
        for model in ("unsloth/Qwen3.6-35B-A3B-MTP-GGUF:UD-Q8_K_XL", "unsloth/Qwen4-35B-A3B-GGUF:UD-Q8_K_XL"):
            self.assertIsNone(token_baseline.find(model, "canary", header(model)), model)
        self.assertIsNone(token_baseline.find("org/Qwen3.5-27B", "canary", header("org/Qwen3.5-27B")))
        got = token_baseline.find("org/Qwen-35B", "canary", header("org/Qwen-35B"))
        self.assertEqual((got.family, got.match), ("qwen4-35b-a3b", "near"))
        got = token_baseline.find("org/Ornith-122B", "canary", header("org/Ornith-122B"))
        self.assertEqual((got.family, got.match), ("ornith-1.5-122b", "near"))

    def test_ornith_without_a_size_finds_the_shipped_ornith_baseline_as_a_vendor_match(self):
        got = token_baseline.find("org/Ornith-1.5", "canary", header("org/Ornith-1.5"))
        self.assertEqual((got.family, got.match, got.match_on), ("ornith-1.5-122b", "vendor", ["ornith", "1.5"]))

    def test_a_cap_8192_bonsai_header_finds_the_27b_baseline_as_a_weak_match_and_a_cap_4096_one_none(self):
        model = "prism-ml/Ternary-Bonsai-2-27B-gguf:PQ2_0"
        got = token_baseline.find(model, "canary", header(model))
        self.assertEqual((got.family, got.match, got.match_on), ("qwen3.8-27b", "weak", ["27b"]))
        self.assertIsNone(token_baseline.find(model, "canary", header(model, cap=4096)))

    def test_an_ollama_tag_of_the_27b_is_an_exact_match(self):
        model = "qwen3.8:27b-mlx-256k"
        self.assertEqual(token_baseline.find(model, "canary", header(model)).match, "exact")


if __name__ == "__main__":
    unittest.main()
