"""Offline tests for bench/compare.py on synthetic results. No server.

    python3 -m unittest discover -s tests
"""

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import isolation  # noqa: E402,F401

import replay_bench  # noqa: E402
from bench import compare, report  # noqa: E402
from bench import fmt as F  # noqa: E402
from bench import results as R  # noqa: E402
from bench.baseline import Comparison  # noqa: E402


def summary(entries):
    """The multi-run comparison as markdown, None for fewer than two runs."""
    blocks = compare.summary_blocks(entries)
    return None if blocks is None else report.blocks_markdown(blocks)


def run_markdown(e, base_e=None, **kw):
    """One run's report blocks as markdown, against base_e when given."""
    return report.blocks_markdown(compare.run_blocks(e, Comparison(e, base_e) if base_e else None, **kw))


def res(tid, ev, total=1000, ttft=200, tokens=100, prompt=1000, reason=""):
    return {"id": tid, "eval_result": ev, "total_ms": total, "ttft_ms": ttft, "tokens": tokens,
            "prompt_tokens": prompt, "cached_tokens": 0, "fail_reason": reason}


def raw(rows):
    """rows: [(test id, [verdict], kwargs)] -> raw results dict keyed by case id."""
    return {tid: res(tid, verdicts[0], **kw) for tid, verdicts, kw in rows}


def ent(name, rows, backend="h:1"):
    return compare.entry(backend, name, raw(rows))


BASE = [("TC01_A", ["PASS"], {}), ("TC02_B", ["PASS"], {}), ("TT01_C", ["WARN"], {}), ("TT02_D", ["FAIL"], {})]
FAST = [("TC01_A", ["PASS"], {"total": 500, "ttft": 100}), ("TC02_B", ["FAIL"], {"total": 500, "ttft": 100,
        "reason": "wrong answer"}), ("TT01_C", ["WARN"], {"total": 500, "ttft": 100}),
        ("TT02_D", ["PASS"], {"total": 500, "ttft": 100}), ("TT03_E", ["SKIP"], {})]


class StatsTests(unittest.TestCase):
    def test_warn_counts_and_skip_excluded(self):
        s = compare.stats(list(ent("m", FAST)["results"].values()))
        self.assertEqual((s["requests"], s["pass"], s["warn"], s["fail"]), (4, 2, 1, 1))

    def test_perf_numbers(self):
        s = compare.stats(list(ent("m", BASE)["results"].values()))
        self.assertAlmostEqual(s["wall_s"], 4.0)
        self.assertEqual(s["out"], 400)
        self.assertAlmostEqual(s["client_tps"], 400 / 3.2)  # 400 tokens over 4 x (1000-200) ms

    def test_deltas(self):
        self.assertEqual(compare.delta(150, 100), "+50.0%")
        self.assertEqual(compare.delta(1, None), "\u2013")
        self.assertEqual(compare.pt_delta(75.0, 50.0), "+25.0 pt")


class SummaryContentTests(unittest.TestCase):
    def test_summary_content(self):
        es = [ent("beta-Q4", FAST), ent("alpha", BASE), ent("gamma", BASE)]
        text = summary(es)
        self.assertIn("Baseline: beta-Q4 (marked \\*)", text)  # the first run is the baseline
        self.assertIn("TC02_B failed 1×: wrong answer", text)
        self.assertNotIn("TT01_C warned", text)  # warnings are listed once, in each model's anomalies
        self.assertNotIn("Per suite", text)
        self.assertNotIn("Pass rate", text)


class SummaryTests(unittest.TestCase):
    def test_single_model_prints_nothing(self):
        self.assertIsNone(summary([ent("only", BASE)]))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertFalse(compare.print_summary([ent("only", BASE)]))
        self.assertEqual(buf.getvalue(), "")

    def test_faster_model_deltas(self):
        text = summary([ent("slow", BASE), ent("fast", FAST)])
        self.assertIn("-50.0%", text)  # wall time 4.0s -> 2.0s
        self.assertIn("base", text)

    def test_quality_is_verdict_counts(self):
        worse = [("TC01_A", ["FAIL"], {}), ("TC02_B", ["FAIL"], {}), ("TT01_C", ["WARN"], {}), ("TT02_D", ["FAIL"], {})]
        text = summary([ent("a", BASE), ent("b", worse)])
        self.assertRegex(text, r"\| \*\*b\*\*\s*\|\s*4 \|\s*0 \|\s*1 \|\s*\*\*3\*\* \|")  # requests, PASS, WARN, FAIL

    def test_no_spread_section(self):
        self.assertNotIn("Run-to-run", summary([ent("a", BASE), ent("b", FAST)]))


def write_state(path, targets):
    """A schema 1 JSONL state: one block (header line, a result line per case) per (backend, model, rows)."""
    with open(path, "w") as f:
        for b, n, rows in targets:
            f.write(json.dumps({"type": "run", "schema": 1, "backend": b, "model": n, "endpoint": None, "n_ctx": None}) + "\n")
            for r in raw(rows).values():
                f.write(json.dumps(dict(r, type="result")) + "\n")


class OfflineStateTests(unittest.TestCase):
    def test_old_json_state_is_refused(self):
        from bench.baseline import load_baseline
        from bench.state import load_state
        from bench.utils import UserError
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "old.json")
            with open(path, "w") as f:
                json.dump({"meta": {}, "targets": [{"key": "h:1::m", "backend": "h:1", "name": "m",
                           "results": {"TC01_A::iter1": res("TC01_A", "PASS")}}]}, f)
            for load in (load_state, load_baseline):
                with self.assertRaisesRegex(UserError, "is not a state file"):
                    load(path)

    def test_two_states_are_an_error(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = (os.path.join(d, x) for x in ("a.jsonl", "b.jsonl"))
            write_state(a, [("h:1", "m-one", BASE)])
            write_state(b, [("h:2", "m-two", FAST)])
            err = io.StringIO()
            with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as cm:
                replay_bench.main(["--state", a, "--state", b, "--no-mdcat"])
            self.assertEqual(cm.exception.code, 2)
            self.assertIn("--state takes one file", err.getvalue())
            self.assertIn("--compare-state", err.getvalue())

    def test_state_with_compare_state_compares_case_by_case(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = (os.path.join(d, x) for x in ("a.jsonl", "b.jsonl"))
            write_state(a, [("h:1", "m-one", BASE)])
            write_state(b, [("h:2", "m-two", FAST)])
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                replay_bench.main(["--state", b, "--compare-state", a, "--no-mdcat"])
            text = out.getvalue()
            self.assertIn("compared with: m-one", text)
            self.assertIn("-50.0%", text)  # wall time 4.0s -> 2.0s on the 4 common requests
            self.assertIn("compared on 4 common requests (baseline 4, this run 5)", text)

    def test_baseline_option_is_gone(self):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            replay_bench.main(["--baseline", "x"])

    def test_single_state_not_compared_when_one_model(self):
        with tempfile.TemporaryDirectory() as d:
            a = os.path.join(d, "a.json")
            write_state(a, [("h:1", "m-one", BASE)])
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                replay_bench.main(["--state", a, "--no-mdcat"])
            self.assertNotIn("Comparison", out.getvalue())

    def test_single_state_two_models_compared(self):
        with tempfile.TemporaryDirectory() as d:
            a = os.path.join(d, "a.json")
            write_state(a, [("h:1", "m-one", BASE), ("h:1", "m-two", FAST)])
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                replay_bench.main(["--state", a, "--no-mdcat"])
            self.assertIn("Comparison", out.getvalue())
            self.assertIn("Baseline: m-one", out.getvalue())


def rich(tid, ev, prompt, dec=None, pre=None, cached=0, total=1000, ttft=200, tokens=100):
    r = res(tid, ev, total=total, ttft=ttft, tokens=tokens, prompt=prompt)
    r.update(cached_tokens=cached, native_decode_tps=dec, native_prefill_tps=pre)
    return r


def rent(name, rs, backend="h:1"):
    return compare.entry(backend, name, {r['id']: r for r in rs})


class ClientStatsTests(unittest.TestCase):
    def setUp(self):
        self.rs = [rich("TC01", "PASS", 1000, dec=10, pre=100, cached=500, total=2000, ttft=500, tokens=300),
                   rich("TC02", "WARN", 3000, dec=30, pre=300, cached=1000, total=1000, ttft=0, tokens=100),
                   rich("TC03", "FAIL", 2000, dec=20, pre=None, cached=0, total=1000, ttft=500, tokens=100),
                   rich("TC04", "SKIP", 9999)]
        self.s = compare.stats(self.rs)

    def test_counts(self):
        s = self.s
        self.assertEqual((s["requests"], s["pass"], s["warn"], s["fail"]), (3, 1, 1, 1))

    def test_times(self):
        s = self.s
        self.assertAlmostEqual(s["wall_s"], 4.0)
        self.assertAlmostEqual(s["ttft_p50"], 0.5)
        self.assertAlmostEqual(s["ttft_p90"], 0.5)
        self.assertAlmostEqual(s["e2e_p50"], 1.0)
        self.assertAlmostEqual(s["e2e_p90"], 1.8)

    def test_tokens_cache_rates(self):
        s = self.s
        self.assertEqual((s["in"], s["cached"], s["out"]), (6000, 1500, 500))
        self.assertAlmostEqual(s["cache"], 25.0)
        self.assertAlmostEqual(s["out_per_req"], 500 / 3)
        self.assertAlmostEqual(s["client_tps"], 500 / 3.0)  # gen time 1.5 + 1.0 + 0.5
        self.assertAlmostEqual(s["e2e_tps"], 500 / 4.0)

    def test_native_p50_skips_missing(self):
        self.assertAlmostEqual(self.s["native_dec_p50"], 20)
        self.assertAlmostEqual(self.s["native_pre_p50"], 200)  # [100, 300]; the None is left out

    def test_empty(self):
        s = compare.stats([])
        self.assertEqual(s["requests"], 0)
        self.assertIsNone(s["cache"])
        self.assertIsNone(s["native_dec_p50"])

    def test_every_client_row_renders(self):
        for label, key, f, _kind in compare.CLIENT_ROWS:
            cell = compare.client_cell(self.s, key, f)
            self.assertNotEqual(cell, "", label)
            self.assertNotIn("None", cell, label)


class RunTableTests(unittest.TestCase):
    def setUp(self):
        self.a = ent("alpha", BASE)
        self.b = ent("beta", FAST)

    def test_without_baseline_is_value_table(self):
        text = run_markdown(self.a)
        self.assertRegex(text, r"\| Metric\s*\|\s*Value \|")
        self.assertNotIn("Baseline", text)
        self.assertNotIn("Native", text)  # this server reports no native speeds: the rows are left out
        self.assertIn("Decode tok/s *(client)*", text)
        self.assertNotIn("Pass rate", text)

    def test_native_rows_shown_with_native_values(self):
        r = {"id": "x", "eval_result": "PASS", "ttft_ms": 100, "total_ms": 1000, "tokens": 10, "prompt_tokens": 100,
             "native_decode_tps": 20.0, "native_prefill_tps": 200.0}
        labels = [row[0] for row in compare._client_rows(compare.stats([r]))]
        self.assertIn("Native decode tok/s p25 / p50 / p75", labels)
        self.assertIn("Native prefill tok/s p50", labels)
        r = dict(r, native_prefill_tps=None)
        labels = [row[0] for row in compare._client_rows(compare.stats([r]))]
        self.assertIn("Native decode tok/s p25 / p50 / p75", labels)
        self.assertNotIn("Native prefill tok/s p50", labels)
        none = [row[0] for row in compare._client_rows(compare.stats([dict(r, native_decode_tps=None)]))]
        self.assertFalse([x for x in none if x.startswith("Native")])
        # a baseline that has them keeps the rows for both columns
        self.assertIn("Native decode tok/s p25 / p50 / p75",
                      [row[0] for row in compare._client_rows(compare.stats([dict(r, native_decode_tps=None)]),
                                                              compare.stats([r]))])

    def test_with_baseline_has_delta_columns(self):
        text = run_markdown(self.b, self.a)
        self.assertRegex(text, r"\| Metric\s*\|\s*alpha \|\s*This run \|\s*\u0394 \|")  # the baseline's label heads its column
        self.assertIn("Baseline: alpha.", text)
        # a faster wall time is a gain: bold
        self.assertRegex(text, r"Wall time \*\(sum of requests\)\*\s*\|\s*4.00s \|\s*2.00s \|\s*\*\*-50.0%\\\*\*\*")
        self.assertIn("2 PASS \u00b7 1 WARN \u00b7 **1 FAIL** \u00b7 1 SKIP", text)

    def test_anomalies_once(self):
        text = run_markdown(self.b)
        self.assertNotIn("Not clean passes", text)
        self.assertEqual(text.count("### Anomalies"), 1)
        self.assertIn("- **TC02_B** **FAIL**: wrong answer", text)
        self.assertIn("- **TT01_C** WARN", text)
        clean = run_markdown(ent("ok", [("TC01_A", ["PASS"], {})]))
        self.assertNotIn("Anomalies", clean)

    def test_counts_line_instead_of_rates(self):
        text = run_markdown(self.a)
        self.assertIn("2 PASS \u00b7 1 WARN \u00b7 1 FAIL \u00b7 0 SKIP".replace("1 FAIL", "**1 FAIL**"), text)
        for word in ("Pass rate", "Warn rate", "Fail rate"):
            self.assertNotIn(word, text)

    def test_no_per_suite_tables(self):
        self.assertNotIn("suite", run_markdown(self.b, self.a))

    def test_metrics_carry_the_verdict_shares_with_a_baseline(self):
        text = run_markdown(self.b, self.a)
        self.assertRegex(text, r"\| P/W/F\s*\|\s*2/1/1 \|\s*2/1/1 \|")
        self.assertNotIn("P/W/F", run_markdown(self.a))

    def test_single_model_run_prints_table(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            compare.emit(compare.run_blocks(self.a))
            self.assertFalse(compare.print_summary([self.a]))
        self.assertIn("Metrics", buf.getvalue())
        self.assertNotIn("Comparison", buf.getvalue())

    def test_state_replay_prints_per_run_tables(self):
        with tempfile.TemporaryDirectory() as d:
            a = os.path.join(d, "a.json")
            write_state(a, [("h:1", "m-one", BASE)])
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                replay_bench.main(["--state", a, "--no-mdcat"])
            self.assertIn("Metrics", out.getvalue())
            self.assertIn("2 PASS", out.getvalue())


class MdcatTests(unittest.TestCase):
    def render(self, mdcat, which, returncode=0):
        buf = io.StringIO()
        with mock.patch.object(compare.shutil, "which", return_value=which), \
                mock.patch.object(compare.subprocess, "run",
                                  return_value=mock.Mock(returncode=returncode)) as run, \
                contextlib.redirect_stdout(buf):
            buf.isatty = lambda: True  # mdcat is only used on a terminal
            compare.render("# hi", mdcat)
        return run, buf.getvalue()

    def test_uses_mdcat_when_present_and_enabled(self):
        run, out = self.render(True, "/x/mdcat")
        run.assert_called_once_with(["mdcat", "--full-width"], input="# hi", text=True)
        self.assertEqual(out, "")

    def test_falls_back_when_missing(self):
        run, out = self.render(True, None)
        run.assert_not_called()
        self.assertEqual(out, "# hi\n")

    def test_falls_back_when_disabled(self):
        run, out = self.render(False, "/x/mdcat")
        run.assert_not_called()
        self.assertEqual(out, "# hi\n")

    def test_falls_back_on_nonzero_exit(self):
        run, out = self.render(True, "/x/mdcat", returncode=1)
        run.assert_called_once()
        self.assertEqual(out, "# hi\n")

    def test_no_mdcat_flag_threads_to_runner(self):
        for argv, want in (([], True), (["--no-mdcat"], False)):
            with mock.patch.object(replay_bench, "run_benchmark") as rb, \
                    mock.patch.object(replay_bench, "resolve_endpoints", return_value=[]), \
                    contextlib.redirect_stderr(io.StringIO()):
                rb.return_value = False  # the "preset large: ..." line
                replay_bench.main(argv)
            self.assertIs(rb.call_args.kwargs["mdcat"], want)


class BandTests(unittest.TestCase):
    K = 1024

    def rs(self, scale=1.0):
        return [rich("TC01", "PASS", 10 * self.K, dec=50 * scale, pre=1000, ttft=100),
                rich("TC02", "FAIL", 70 * self.K, dec=40 * scale, pre=900, ttft=400),
                rich("TC03", "WARN", 130 * self.K, dec=30 * scale, pre=800, ttft=800),
                rich("TC04", "PASS", 200 * self.K, dec=20 * scale, pre=700, ttft=1600)]

    def test_boundaries_use_1024(self):
        r = lambda n: rich("T", "PASS", n)
        got = {lb: len(p) for lb, p in R.band_groups(
            [r(65535), r(65536), r(131071), r(131072), r(196607), r(196608)])}
        self.assertEqual(got, {"32-64k": 1, "64-96k": 1, "96-128k": 1, "128-160k": 1, "160-192k": 1, "192-224k": 1})

    def test_empty_bands_skipped_and_single_band_hidden(self):
        self.assertEqual([lb for lb, _ in R.band_groups(self.rs()[:2])], ["0-32k", "64-96k"])
        skip_only = [{"id": "s", "eval_result": "SKIP", "recorded_prompt_tokens": 40000}]
        self.assertEqual(R.band_groups(skip_only), [])
        self.assertEqual([lb for lb, _ in R.band_groups(skip_only, include_skip=True)], ["32-64k"])
        self.assertEqual([(sg, lb) for sg, lb, _ in R.band_groups(skip_only, by_stream=True, include_skip=True)],
                         [("main", "32-64k")])
        self.assertIsNone(R.breakdown_table([rich("T", "PASS", 10), rich("U", "PASS", 20)]))
        self.assertNotIn("By context", run_markdown(rent("m", [rich("T", "PASS", 10)])))

    def test_band_table_values(self):
        text = R.breakdown_table(self.rs()).markdown()
        self.assertRegex(text, r"\| 64-96k\s*\|\s*1 \|\s*0\s*\|\s*0\s*\|\s*\*\*1\*\*")
        self.assertRegex(text, r"\| 128-160k\s*\|\s*1 \|\s*0\s*\|\s*1\s*\|\s*0")
        self.assertIn("Prefill tok/s p50", text)
        self.assertNotIn("\u0394", text)

    def test_band_table_with_baseline(self):
        text = R.breakdown_table([r for r in self.rs(0.5)], self.rs()).markdown()
        self.assertIn("-50.0%", text)  # native decode halved in every band
        self.assertRegex(text, r"\| 0-32k\s*\|\s*1\s*\|")

    def test_summary_band_section(self):
        text = summary([rent("slow", self.rs()), rent("fast", self.rs(2))])
        self.assertIn("### Per context band", text)
        self.assertRegex(text, r"\| 0-32k\s*\| \*\*fast\*\*\s*\|")
        self.assertIn("+100.0%", text)
        single = [rich("T", "PASS", 10), rich("U", "PASS", 20)]
        self.assertNotIn("Per context band", summary([rent("a", single), rent("b", single)]))


class QualityPerfTableTests(unittest.TestCase):
    def test_columns(self):
        text = summary([ent("a", BASE), ent("b", FAST)])
        for col in ("Requests", "PASS", "WARN", "FAIL", "Wall", "TTFT p50/p90",
                    "Request p50/p90", "Out tok", "Client tok/s", "E2E tok/s"):
            self.assertIn(col, text)
        self.assertNotIn("Pass (P+W)", text)
        self.assertEqual(sum(l.count("\u0394") for l in text.splitlines() if l.startswith("|")), 4)  # performance only
        self.assertIn("### Quality", text)

    def test_table_hides_empty_delta_column(self):
        head = ["Model", "tok/s", "\u0394"]
        rows = [["base", "10.0", "base"], ["other", "–", "–"]]
        t = compare.table(head, rows)
        self.assertNotIn("\u0394", t.header)
        self.assertEqual(t.header, ["Model", "tok/s"])

    def test_state_with_retried_case_counts_unique_ids(self):
        from bench import state
        with tempfile.TemporaryDirectory() as tmp:
            state_a = os.path.join(tmp, "a.jsonl")
            state_b = os.path.join(tmp, "b.jsonl")
            recs_a = [
                {"type": "run", "schema": 1, "suite": "smoke", "backend": "h:1", "model": "mA"},
                {"type": "result", "id": "R001", "eval_result": "FAIL", "error": "timeout"},
                {"type": "result", "id": "R001", "eval_result": "PASS", "tokens": 50, "prompt_tokens": 100},
                {"type": "result", "id": "R002", "eval_result": "PASS", "tokens": 60, "prompt_tokens": 120},
                {"type": "end", "interrupted": False},
            ]
            recs_b = [
                {"type": "run", "schema": 1, "suite": "smoke", "backend": "h:1", "model": "mB"},
                {"type": "result", "id": "R001", "eval_result": "PASS", "tokens": 50, "prompt_tokens": 100},
                {"type": "result", "id": "R002", "eval_result": "PASS", "tokens": 60, "prompt_tokens": 120},
                {"type": "end", "interrupted": False},
            ]
            with open(state_a, "w") as f:
                for r in recs_a:
                    f.write(json.dumps(r) + "\n")
            with open(state_b, "w") as f:
                for r in recs_b:
                    f.write(json.dumps(r) + "\n")

            raw_a, targets_a = state.load_state(state_a)
            raw_b, targets_b = state.load_state(state_b)
            ea = compare.entries_from_run(targets_a, raw_a)[0]
            eb = compare.entries_from_run(targets_b, raw_b)[0]
            cmp = Comparison(ea, eb)
            self.assertEqual(cmp.n_this, 2)
            self.assertEqual(cmp.n_base, 2)
            self.assertEqual(len(cmp.ids), 2)
            self.assertFalse(cmp.partial)

            from bench import results as R
            from bench.baseline import BaselineRun, ModelResults
            brun = BaselineRun(ModelResults(raw_b[targets_b[0]["key"]]), {"backend": "h:1", "model": "mB"},
                               state_b, "mB")
            line = R.compared_line(brun, ["R001", "R001", "R002"])
            self.assertIn("2 common requests", line)

    def test_compared_on_line_position_in_run_blocks(self):
        ea = compare.entry("h:1", "mA", {"R001": res("R001", "PASS", prompt=1000), "R002": res("R002", "PASS", prompt=40000)})
        eb = compare.entry("h:1", "mB", {"R001": res("R001", "PASS", prompt=1000)})
        cmp = Comparison(ea, eb)
        self.assertTrue(cmp.partial)
        note = report.Note("compared with: mB (b.jsonl, 1 common request)")
        dummy_table = report.Table(["Case", "Verdict"], [["R001", "PASS"]])
        blocks = compare.run_blocks(ea, comparison=cmp, cases=[note, dummy_table])
        texts = [str(b) for b in blocks]
        # Find index of note and out_cmp
        note_idx = next(i for i, b in enumerate(blocks) if isinstance(b, report.Note) and "compared with:" in str(b))
        cmp_idx = next(i for i, b in enumerate(blocks) if isinstance(b, report.Line) and "compared on 1 common requests" in str(b))
        self.assertEqual(cmp_idx, note_idx + 1)
        by_ctx_idx = next(i for i, t in enumerate(texts) if t == "### By context")
        self.assertLess(cmp_idx, by_ctx_idx)
        metrics_idx = next(i for i, t in enumerate(texts) if t == "### Metrics")
        self.assertLess(cmp_idx, metrics_idx)

    def test_metrics_with_mixed_results_and_unknown_cache(self):
        r1 = {"id": "R001", "eval_result": "PASS", "prompt_tokens": 1000, "cached_tokens": 200,
              "tokens": 100, "ttft_ms": 500, "total_ms": 2500}
        r2 = {"id": "R002", "eval_result": "PASS", "prompt_tokens": 1000, "cached_tokens": None,
              "tokens": 50, "ttft_ms": 1000, "total_ms": 3000}
        s = compare.stats([r1, r2])
        self.assertEqual(s["cached"], 200)
        self.assertEqual(s["in"], 2000)
        self.assertEqual(s["cache"], 20.0)  # over the requests that reported a count only

        s_unknown = compare.stats([r2])
        self.assertIsNone(s_unknown["cached"])
        self.assertIsNone(s_unknown["cache"])
        c_cell = compare.client_cell(s_unknown, "cache", lambda v: F.pct(v, ".1f"))
        self.assertEqual(str(c_cell), "–")

        r3 = {"id": "R003", "eval_result": "PASS", "prompt_tokens": 1000, "cached_tokens": 0,
              "tokens": 50, "ttft_ms": 500, "total_ms": 2000}
        s_zero = compare.stats([r3])
        self.assertEqual(s_zero["cached"], 0)
        self.assertEqual(s_zero["cache"], 0.0)
        c_cell_zero = compare.client_cell(s_zero, "cache", lambda v: F.pct(v, ".1f"))
        self.assertEqual(str(c_cell_zero), "0.0%")

    def test_single_run_wilson_intervals_and_narrow_drop(self):
        rs = [dict(res("R%02d" % i, "PASS" if i < 3 else "WARN"), matches_recorded=(i < 3), in_line=(i < 5))
              for i in range(6)]
        e = compare.entry("h:1", "m", {r["id"]: r for r in rs})
        blocks = compare.run_blocks(e)
        md = report.blocks_markdown(blocks)
        self.assertIn("50% (19-81)", md)
        self.assertIn("83% (44-97)", md)
        # Summary lines stay one-line without intervals
        self.assertIn(
            "3 PASS \u00b7 3 WARN \u00b7 0 FAIL \u00b7 0 SKIP \u00b7 same tools as recorded 50% "
            "\u00b7 in line with reference models 5/6 (83%)",
            md,
        )
        metrics_tbl = next(b for b in blocks if isinstance(b, report.Table) and b.header == ["Metric", "Value"])
        with mock.patch.object(report, "term_limit", return_value=24):
            narrow = metrics_tbl.tui()
        self.assertIn("50%", narrow)
        self.assertNotIn("(19-81)", narrow)
        self.assertNotIn("(1…", narrow)


class SmoothnessAndTtfaMetricsTests(unittest.TestCase):
    def test_ttfa_row_hidden_when_equal_and_shown_when_different(self):
        same = [dict(res("R001", "PASS", ttft=200), ttfa_ms=200)]
        md_same = run_markdown(compare.entry("h:1", "m", {"R001": same[0]}))
        self.assertNotIn("Time to first answer", md_same)
        self.assertIsNone(compare.stats(same)["stalled_note"])

        diff = [dict(res("R001", "PASS", ttft=200), ttfa_ms=2400),
                dict(res("R002", "PASS", ttft=200), ttfa_ms=200)]
        s = compare.stats(diff)
        self.assertTrue(s["ttfa_differs"])
        self.assertAlmostEqual(s["ttfa_p50"], 1.3)
        self.assertAlmostEqual(s["ttfa_p90"], 2.18)
        md_diff = run_markdown(compare.entry("h:1", "m", {x["id"]: x for x in diff}))
        self.assertIn("Time to first answer p50 / p90", md_diff)

    def test_old_states_omit_gap_rows(self):
        old = [res("R001", "PASS")]
        s = compare.stats(old)
        self.assertIsNone(s["gap_p50_ms"])
        self.assertIsNone(s["gap_p99_ms"])
        self.assertIsNone(s["gap_max_ms"])
        self.assertIsNone(s["gap_over_1s_reqs"])
        md = run_markdown(compare.entry("h:1", "m", {"R001": old[0]}))
        self.assertNotIn("Chunk gap p50 / p99", md)
        self.assertNotIn("Longest gap", md)
        self.assertNotIn("Requests with a gap over 1 s", md)

    def test_gap_rows_shown_with_dash_when_one_side_lacks_gaps(self):
        with_gaps = [dict(res("R001", "PASS"),
                          gaps={"n": 10, "p50_ms": 20, "p99_ms": 100, "max_ms": 150, "over_1s": 0})]
        without_gaps = [res("R001", "PASS")]
        md = run_markdown(
            compare.entry("h:1", "cand", {"R001": with_gaps[0]}),
            compare.entry("h:1", "base", {"R001": without_gaps[0]}),
        )
        self.assertRegex(
            md,
            r"Chunk gap p50 / p99 \*\(median over requests\)\*\s*\|\s*– / –\s*\|\s*0\.02s / 0\.10s\s*\|",
        )
        self.assertRegex(md, r"Longest gap\s*\|\s*–\s*\|\s*0\.15s\s*\|")
        self.assertRegex(md, r"Requests with a gap over 1 s\s*\|\s*–\s*\|\s*0\s*\|")

    def test_gap_stats_stall_note_and_deltas(self):
        r1 = dict(res("R044_main_e0_t043", "PASS"),
                  gaps={"n": 100, "p50_ms": 20, "p99_ms": 400, "max_ms": 7200, "over_1s": 2})
        r2 = dict(res("R045_main_e0_t044", "PASS"),
                  gaps={"n": 50, "p50_ms": 40, "p99_ms": 120, "max_ms": 300, "over_1s": 0})
        r3 = dict(res("R046_main_e0_t045", "PASS"),
                  gaps={"n": 50, "p50_ms": 30, "p99_ms": 200, "max_ms": 4500, "over_1s": 1})
        s = compare.stats([r1, r2, r3])
        self.assertEqual(s["gap_p50_ms"], 30.0)
        self.assertEqual(s["gap_p99_ms"], 200.0)
        self.assertEqual(s["gap_max_ms"], 7200)
        self.assertEqual(s["gap_over_1s_reqs"], 2)
        self.assertEqual(s["stalled_note"], "1 request stalled mid-stream: R044 (7.2 s)")

        md = run_markdown(compare.entry("h:1", "m", {x["id"]: x for x in (r1, r2, r3)}))
        self.assertIn("1 request stalled mid-stream: R044 (7.2 s)", md)
        self.assertIn("Longest gap", md)

        # Delta handling when baseline has 0 over_1s_reqs or missing gaps
        base_rs = [dict(res("R044_main_e0_t043", "PASS"),
                        gaps={"n": 50, "p50_ms": 20, "p99_ms": 100, "max_ms": 200, "over_1s": 0})]
        deltas = compare.metric_deltas([r1], base_rs)
        self.assertIsNone(deltas["gap_over_1s_reqs"]["pct"])
        self.assertGreater(deltas["gap_max_ms"]["pct"], 0)
        deltas_old = compare.metric_deltas([r1], [res("R044_main_e0_t043", "PASS")])
        self.assertIsNone(deltas_old["gap_p50_ms"]["pct"])
        self.assertEqual(str(compare.client_delta(compare.stats([r1]), compare.stats(base_rs),
                                                  "gap_over_1s_reqs", "pct-")), "–")


class ReasoningAndVerbosityMetricsTests(unittest.TestCase):
    def _mk(self, tid, ev="PASS", tokens=100, rec_out=None, rt=None, rc=0, cut_in=None, prompt=1000):
        r = res(tid, ev, tokens=tokens, prompt=prompt)
        r["stream"] = "main"
        r["kind"] = "turn"
        r["reasoning_chars"] = rc
        if rt is not None:
            r["reasoning_tokens"] = rt
        if rec_out is not None:
            r["recorded_output_tokens"] = rec_out
        if cut_in is not None:
            r["cut_in"] = cut_in
        return r

    def test_all_four_rows_with_reported_reasoning_and_recorded_output(self):
        rs = [
            self._mk("R001_main_e0_t000", "PASS", tokens=200, rec_out=100, rt=100),
            self._mk("R002_main_e0_t001", "PASS", tokens=400, rec_out=200, rt=200),
            self._mk("R003_main_e0_t002", "PASS", tokens=300, rec_out=150, rt=150),
            self._mk("R004_main_e0_t003", "FAIL", tokens=500, rec_out=250, rt=400, cut_in="thinking"),
            self._mk("R005_main_e0_t004", "FAIL", tokens=600, rec_out=300, rt=150, cut_in="text"),
        ]
        s = compare.stats(rs)
        self.assertAlmostEqual(s["output_vs_recorded"], 2.0)
        self.assertAlmostEqual(s["reasoning_share_pct"], 50.0)
        self.assertFalse(s["reasoning_share_est"])
        self.assertEqual(s["reasoning_tok_p50"], 150)
        self.assertEqual(s["reasoning_tok_p90"], 320)
        self.assertEqual(s["cut_by_thinking"], 1)

        md = run_markdown(compare.entry("h:1", "m", {r["id"]: r for r in rs}))
        self.assertRegex(md, r"Output vs recorded\s*\|\s*×2\.00\s*\|")
        self.assertRegex(md, r"Reasoning share of output\s*\|\s*50\.0%\s*\|")
        self.assertRegex(md, r"Reasoning tokens per request p50 / p90\s*\|\s*150 / 320\s*\|")
        self.assertRegex(md, r"Answers cut by thinking\s*\|\s*1\s*\|")

    def test_absent_reasoning_drops_rows(self):
        rs = [self._mk("R00%d_main_e0_t00%d" % (i, i), "PASS", tokens=100, rec_out=100, rt=0, rc=0,
                       prompt=1000 if i <= 3 else 40000)
              for i in range(1, 6)]
        s = compare.stats(rs)
        self.assertEqual(s["reasoning_share_pct"], 0.0)
        self.assertFalse(s["reasoning_share_est"])
        self.assertEqual(s["reasoning_tok_p50"], 0.0)
        self.assertEqual(s["reasoning_tok_p90"], 0.0)
        self.assertEqual(s["cut_by_thinking"], 0)
        md = run_markdown(compare.entry("h:1", "m", {r["id"]: r for r in rs}))
        self.assertIn("Output vs recorded", md)
        self.assertIn("### By context", md)
        self.assertNotIn("Reasoning share of output", md)
        self.assertNotIn("Reasoning tokens per request", md)
        self.assertNotIn("Answers cut by thinking", md)
        self.assertNotIn("Reasoning share", md)

        self.assertEqual(R.reasoning_stats([]),
                         {"share_pct": None, "est": False, "tok_p50": None, "tok_p90": None})
        no_out = [self._mk("R001_main_e0_t000", "PASS", tokens=0, rt=0, rc=0)]
        self.assertEqual(R.reasoning_stats(no_out),
                         {"share_pct": None, "est": False, "tok_p50": 0.0, "tok_p90": 0.0})

    def test_think_on_vs_think_off_shows_zero_and_point_delta(self):
        think_on = [
            self._mk("R001_main_e0_t000", "PASS", tokens=200, rec_out=100, rt=100, prompt=1000),
            self._mk("R002_main_e0_t001", "PASS", tokens=200, rec_out=100, rt=100, prompt=40000),
        ]
        think_off = [
            self._mk("R001_main_e0_t000", "PASS", tokens=100, rec_out=100, rt=None, rc=0, prompt=1000),
            self._mk("R002_main_e0_t001", "PASS", tokens=100, rec_out=100, rt=None, rc=0, prompt=40000),
        ]
        md = run_markdown(
            compare.entry("h:1", "on", {r["id"]: r for r in think_on}),
            compare.entry("h:1", "off", {r["id"]: r for r in think_off}),
        )
        self.assertRegex(md, r"Reasoning share of output\s*\|\s*0\.0%\s*\|\s*50\.0%\s*\|\s*\*?\+50\.0 pt\*?\s*\|")
        self.assertRegex(md, r"Reasoning tokens per request p50 / p90\s*\|\s*0 / 0\s*\|\s*100 / 100\s*\|")
        self.assertIn("Answers cut by thinking", md)
        self.assertIn("Reasoning share", md.split("### By context")[1].split("### Metrics")[0])

        # Single think-off run hides the reasoning rows and drops the By context Reasoning share column
        off_md = run_markdown(compare.entry("h:1", "off", {r["id"]: r for r in think_off}))
        self.assertIn("### By context", off_md)
        self.assertNotIn("Reasoning share of output", off_md)
        self.assertNotIn("Reasoning tokens per request", off_md)
        self.assertNotIn("Answers cut by thinking", off_md)
        self.assertNotIn("Reasoning share", off_md)

    def test_chars_fallback_marked_approx_and_clamped(self):
        rs = [
            self._mk("R001_main_e0_t000", "PASS", tokens=100, rec_out=100, rc=700, prompt=1000),
            self._mk("R002_main_e0_t001", "PASS", tokens=200, rec_out=100, rc=350, prompt=40000),
        ]
        s = compare.stats(rs)
        self.assertTrue(s["reasoning_share_est"])
        self.assertEqual(s["reasoning_share_pct"], 100.0)  # (200 + 100) / 300 = 100%
        self.assertAlmostEqual(s["reasoning_tok_p50"], 150.0)
        self.assertAlmostEqual(s["reasoning_tok_p90"], 190.0)
        self.assertEqual(compare.client_cell(s, "reasoning_share_pct", lambda v: F.pct(v, ".1f")), "~100.0%")
        self.assertEqual(compare.client_cell(s, ("reasoning_tok_p50", "reasoning_tok_p90"), F.num), "~150 / ~190")

        # Clamp to <= 100.0 even when chars/3.5 exceeds tokens
        over = [self._mk("R001_main_e0_t000", "PASS", tokens=50, rc=700)]
        self.assertEqual(compare.stats(over)["reasoning_share_pct"], 100.0)

        # Comparing estimated against reported marks delta with ~ in dim style
        base = [
            self._mk("R001_main_e0_t000", "PASS", tokens=100, rec_out=100, rt=50, prompt=1000),
            self._mk("R002_main_e0_t001", "PASS", tokens=200, rec_out=100, rt=100, prompt=40000),
        ]
        md = run_markdown(
            compare.entry("h:1", "cand", {r["id"]: r for r in rs}),
            compare.entry("h:1", "base", {r["id"]: r for r in base}),
        )
        self.assertIn("~100.0%", md)
        self.assertIn("~+50.0 pt", md)
        self.assertIn("Reasoning share", md)  # By context column present

    def test_fewer_than_five_recorded_output_omits_output_vs_recorded(self):
        rs = [self._mk("R00%d_main_e0_t00%d" % (i, i), "PASS", tokens=200, rec_out=100, rt=50)
              for i in range(1, 5)]
        s = compare.stats(rs)
        self.assertIsNone(s["output_vs_recorded"])
        md = run_markdown(compare.entry("h:1", "m", {r["id"]: r for r in rs}))
        self.assertNotIn("Output vs recorded", md)

    def test_long_answers_note_capped_at_five_and_sorted(self):
        rs = [
            self._mk("R001_main_e0_t000", tokens=3000, rec_out=500),   # 6x
            self._mk("R002_main_e0_t001", tokens=8412, rec_out=760),   # 11.07x
            self._mk("R003_main_e0_t002", tokens=6000, rec_out=600),   # 10x
            self._mk("R004_main_e0_t003", tokens=4500, rec_out=500),   # 9x
            self._mk("R005_main_e0_t004", tokens=4000, rec_out=500),   # 8x
            self._mk("R006_main_e0_t005", tokens=3500, rec_out=500),   # 7x
            self._mk("R007_main_e0_t006", tokens=10000, rec_out=500),  # 20x
            self._mk("R008_main_e0_t007", tokens=1500, rec_out=100),   # 15x, <=2000: excluded
            self._mk("R009_main_e0_t008", tokens=5000, rec_out=1000),  # 5x (not >5x): excluded
        ]
        s = compare.stats(rs)
        self.assertEqual(
            s["long_answers_note"],
            "long answers: R007 ×20 (10,000 vs 500), R002 ×11 (8,412 vs 760), "
            "R003 ×10 (6,000 vs 600), R004 ×9 (4,500 vs 500), R005 ×8 (4,000 vs 500) (+2 more)",
        )
        md = run_markdown(compare.entry("h:1", "m", {r["id"]: r for r in rs}))
        self.assertIn("long answers: R007 ×20", md)


class TargetAgreementReportTests(unittest.TestCase):
    def test_counts_line_metrics_and_by_context_include_on_target_and_accepted_tool(self):
        rs = [
            dict(res("R001_main_e0_t000", "PASS", prompt=1000),
                 matches_recorded=True, in_line=True, accepted_tool=True, on_target=True),
            dict(res("R002_main_e0_t001", "PASS", prompt=40000),
                 matches_recorded=False, in_line=True, accepted_tool=False, on_target=False),
            dict(res("R003_main_e0_t002", "PASS", prompt=40000),
                 matches_recorded=True, in_line=True, accepted_tool=True, on_target=None),
        ]
        line = R.counts_line(R.verdict_counts(rs), R.tools_agreement(rs),
                             R.in_line_share(rs), R.on_target_share(rs))
        self.assertIn("on target 1/2 (50%)", str(line))
        self.assertIn("on target 1/2 (50%)", line.markdown())

        md = run_markdown(compare.entry("h:1", "cand", {r["id"]: r for r in rs}))
        self.assertIn("on target 1/2 (50%)", md)
        self.assertIn("| Accepted tool %", md)
        self.assertIn("| On target %", md)
        self.assertIn("On target", md.split("### By context")[1].split("### Metrics")[0])

        # With baseline comparison: McNemar delta rendered
        base = [
            dict(res("R001_main_e0_t000", "PASS", prompt=1000),
                 matches_recorded=True, in_line=True, accepted_tool=True, on_target=True),
            dict(res("R002_main_e0_t001", "PASS", prompt=40000),
                 matches_recorded=True, in_line=True, accepted_tool=True, on_target=True),
            dict(res("R003_main_e0_t002", "PASS", prompt=40000),
                 matches_recorded=True, in_line=True, accepted_tool=True, on_target=None),
        ]
        cmp_md = run_markdown(
            compare.entry("h:1", "cand", {r["id"]: r for r in rs}),
            compare.entry("h:1", "base", {r["id"]: r for r in base}),
        )
        self.assertIn("| Accepted tool %", cmp_md)
        self.assertIn("| On target %", cmp_md)
        self.assertIn("-50.0 pt", cmp_md)

    def test_leave_one_out_omits_on_target_and_accepted_tool_on_ref_run(self):
        from bench import state
        ref_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "..", "fixtures", "refs",
            "llamacpp-b12117_MBP-M2Max-64GB_unsloth-Qwen3.8-27B-GGUF-Q8_0_coding-large_t0.6_20261108-161443.jsonl.gz",
        )
        raw, targets = state.load_state(ref_path)
        self.assertTrue(targets[0].get("accepted_ref_omitted"))
        res_map = raw[targets[0]["key"]]
        self.assertTrue(all(m.get("on_target") is None and m.get("accepted_tool") is None for m in res_map.values()))
        self.assertTrue(any(m.get("in_line") is not None for m in res_map.values()))

        entries = compare.entries_from_run(targets, raw)
        md = report.blocks_markdown(compare.run_blocks(entries[0]))
        self.assertIn(
            "On-target and accepted-tool shares omitted: this file is one of the reference runs "
            "in the checks sidecar.",
            md,
        )
        self.assertNotIn("on target ", md)
        self.assertNotIn("| Accepted tool %", md)
        self.assertNotIn("| On target %", md)
        self.assertNotIn("On target", md.split("### By context")[1].split("### Metrics")[0])


class HeaderWithoutSelectionMappingTests(unittest.TestCase):
    def test_selection_that_is_not_a_mapping_is_not_own_compaction(self):
        """A header may hold a preset name or a list where the selection mapping belongs (an old writer or a
        hand-edited file); the comparison must read past that instead of crashing on it, and must read such a run
        as an ordinary run, never as an --own-compaction one."""
        targets = [
            {"backend": "h:1", "name": "model", "key": "k1", "header": {"selection": "full"}},
            {"backend": "h:1", "name": "model", "key": "k2", "header": {"selection": ["full"]}},
        ]
        entries = compare.entries_from_run(targets, {"k1": raw(BASE), "k2": raw(BASE)})
        for e in entries:
            self.assertFalse(e["own_compaction"])
            self.assertNotIn("own compaction", e["label"])
            self.assertNotIn("recorded summary", e["label"])


class ModelLabelTest(unittest.TestCase):
    SHA = "10c35caafbb80f7dc6a7a432cdd11af10a6d4818"

    def entry(self):
        return compare.entry("localhost:8134", self.SHA, {}, model_info={"label": "mlx-community/Qwen3.8-27B-4bit"})

    # passes-at-base: moved here unchanged from test_polish or test_review_fixes
    def test_markdown_heading_uses_the_label(self):
        blocks = compare.run_blocks(self.entry(), titles=True)
        self.assertIn("## mlx-community/Qwen3.8-27B-4bit", blocks)
        self.assertNotIn("## " + self.SHA, blocks)

    # passes-at-base: moved here unchanged from test_polish or test_review_fixes
    def test_comparison_names_use_the_label(self):
        e = self.entry()
        self.assertEqual(compare.labels([e, dict(e, name="other-model", model_info=None)]),
                         ["mlx-community/Qwen3.8-27B-4bit", "other-model"])


class TotalsConsistencyTest(unittest.TestCase):
    # passes-at-base: moved here unchanged from test_polish or test_review_fixes
    def test_total_row_excludes_a_paused_request_like_metrics(self):
        ok = {"id": "a", "eval_result": "PASS", "ttft_ms": 1000, "total_ms": 1000, "native_ttft_ms": 1000,
              "prompt_tokens": 10, "tokens": 5}
        paused = dict(ok, id="b", ttft_ms=601000, total_ms=601000)
        tot = R.run_totals([ok, paused])
        self.assertEqual(tot["time"], 1.0)
        self.assertEqual(tot["ttft"], 1.0)
        self.assertEqual(compare.stats([ok, paused])["wall_s"], 1.0)

    # passes-at-base: moved here unchanged from test_polish or test_review_fixes
    def test_run_totals_drops_errors(self):
        ok = {"id": "a", "eval_result": "PASS", "ttft_ms": 1000, "total_ms": 2000, "prompt_tokens": 10, "tokens": 5}
        bad = {"id": "b", "eval_result": "FAIL", "error": "boom", "total_ms": 9000, "prompt_tokens": 99, "tokens": 7}
        tot = R.run_totals([ok, bad])
        self.assertEqual((tot["time"], tot["in"], tot["out"]), (2.0, 10, 5))


if __name__ == "__main__":
    unittest.main()
