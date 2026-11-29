"""Perf tables (by context bucket, prefill by append size) on synthetic results. No server.

    python3 -m unittest discover -s tests
"""

import json
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import isolation  # noqa: E402,F401

from bench import compare, export, gate, perf, report, state
from bench import results as R  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")

K = 1024


def r(i, prompt, cached=0, tokens=100, ttft=1000, total=3000, cycles=None, accepted=0, ev="PASS", **kw):
    d = {"id": "R%03d" % i, "eval_result": ev, "prompt_tokens": prompt, "cached_tokens": cached, "tokens": tokens,
         "ttft_ms": ttft, "total_ms": total}
    if cycles is not None:
        d["metrics"] = {"speculation": {"drafted_tokens": cycles * 4, "accepted_draft_tokens": accepted, "cycles": cycles}}
    d.update(kw)
    return d


def ent(name, results, backend="h:1"):
    return compare.entry(backend, name, {x["id"]: x for x in results})


class Buckets(unittest.TestCase):
    def test_context_labels(self):
        self.assertEqual([R.band_label(n) for n in (1, 32 * K, 32 * K + 1, 64 * K, 256 * K, 256 * K + 1)],
                         ["0-32k", "32-64k", "32-64k", "64-96k", "256-288k", "256-288k"])

    def test_empty_buckets_skipped_and_order(self):
        e = ent("m", [r(1, 100 * K), r(2, 10 * K), r(3, 12 * K)])
        groups = R.band_groups(list(e["results"].values()))
        self.assertEqual([(lb, len(part)) for lb, part in groups], [("0-32k", 2), ("96-128k", 1)])


class ContextNumbers(unittest.TestCase):
    def test_decode_prefill_and_cycles(self):
        rs = [r(1, 10000, cached=2000, tokens=100, ttft=2000, total=4000, cycles=40, accepted=60),
              r(2, 20000, cached=10000, tokens=300, ttft=3000, total=9000, cycles=100, accepted=140),
              r(3, 5000, tokens=10, ttft=500, total=1000, cycles=5, accepted=5)]  # < 50 tokens
        s = perf.context_stats(rs)
        self.assertEqual(s["requests"], 3)
        self.assertAlmostEqual(s["decode_tps"], 410 / (2 + 6 + 0.5))  # output-weighted: sum tokens / sum decode time
        self.assertAlmostEqual(s["prefill_tps"], (8000 + 10000 + 5000) / 5.5)
        self.assertAlmostEqual(s["tok_per_cycle"], 1 + 205 / 145)  # Splash: 1 + accepted / cycles, all requests
        self.assertAlmostEqual(s["cycles_per_s"], 140 / 8)  # only the requests with >= 50 output tokens
        self.assertAlmostEqual(s["ms_per_cycle"], 1000 / (140 / 8))
        self.assertEqual(R.speculation_stats(rs), {
            "tok_per_cycle": s["tok_per_cycle"],
            "cycles_per_s": s["cycles_per_s"],
            "ms_per_cycle": s["ms_per_cycle"],
        })

    def test_missing_telemetry_is_none(self):
        s = perf.context_stats([r(1, 1000), r(2, 2000, error="boom"), r(3, 3000, ev="SKIP")])
        self.assertEqual(s["requests"], 1)
        self.assertIsNone(s["tok_per_cycle"])
        self.assertIsNone(s["cycles_per_s"])
        self.assertIsNone(s["ms_per_cycle"])
        self.assertIsNotNone(s["decode_tps"])

    def test_malformed_speculation_ignored(self):
        s = perf.context_stats([r(1, 1000, metrics={"speculation": {"cycles": 0}}), r(2, 1000, metrics="x")])
        self.assertIsNone(s["tok_per_cycle"])


class Tables(unittest.TestCase):
    def setUp(self):
        self.a = ent("MLX", [r(i, 20000, cached=5000, ttft=2000, total=6000, cycles=50, accepted=150) for i in range(3)])
        self.b = ent("Q2", [r(i, 20000, cached=5000, ttft=1000, total=4000, cycles=60, accepted=120) for i in range(3)])
        self.nospec = ent("plain", [r(i, 20000, cached=5000) for i in range(3)])

    def md(self, entries, bi=0):
        return report.blocks_markdown(perf.perf_blocks(entries, bi))

    def test_has_spec(self):
        self.assertTrue(perf.has_spec([self.a]))
        self.assertFalse(perf.has_spec([self.nospec]))

    def test_run_names_fall_back_to_labels_when_models_repeat(self):
        a2 = ent("MLX", [r(1, 1000)], backend="h:2")
        self.assertEqual(perf.run_names(compare.run_labels([self.a, a2])), ["MLX · h:1", "MLX · h:2"])  # only the host differs
        self.assertEqual(perf.run_names([self.a, self.b]), ["MLX", "Q2"])

    def test_run_names_comparison_base_this_run(self):
        e1 = ent("m1 (baseline)", [r(1, 100)])
        e2 = ent("m2", [r(1, 100)])
        self.assertEqual(perf.run_names([e1, e2]), ["base", "this run"])

    def test_append_buckets_and_threshold(self):
        rs = [r(1, 100, cached=90, ttft=10),                       # 10 new: below the threshold
              r(2, 116, cached=100, ttft=10),                      # 16 new: not "more than 16"
              r(3, 117, cached=100, ttft=100),                     # 17 new: < 1k
              r(4, 2000, cached=0, ttft=2000),                     # 2000: 1-5k
              r(5, 6000, cached=0, ttft=3000),                     # >= 5K
              r(6, 1024 + 5, cached=5, ttft=500)]                  # exactly 1k new: 1-5k
        rows = perf.append_rows([("m", rs)])
        got = {x["bucket"]: (x["requests"], x["sum_new"], x["tps"]) for x in rows}
        self.assertEqual(got["< 1k"], (1, 17, 17 / 0.1))
        self.assertEqual(got["1–5k"], (2, 3024, 3024 / 2.5))
        self.assertEqual(got["≥ 5k"], (1, 6000, 2000.0))

    def test_append_table_markdown(self):
        text = self.md([self.a])
        self.assertIn("### Prefill by append size", text)
        self.assertIn("| New tokens |", text)

    def test_nothing_to_show(self):
        self.assertEqual(perf.perf_blocks([ent("m", [])]), [])
        self.assertEqual(perf.perf_blocks([ent("m", [r(1, 100, cached=100)])]), [])
        self.assertEqual(perf.perf_blocks([ent("m", [r(1, 1000, cached=100)])])[:2], ["## Performance", "### Prefill by append size"])

    def test_print_perf_returns_false_without_data(self):
        self.assertFalse(compare.print_perf([ent("m", [])]))


class CacheEfficiencyTests(unittest.TestCase):
    def _replay(self, tid, stream, epoch, prompt, cached, kind="turn", ttft=1000, total=3000):
        return r(0, prompt, cached=cached, ttft=ttft, total=total,
                 id=tid, stream=stream, epoch=epoch, kind=kind)

    def test_synthetic_switch_miss_efficiency_and_by_hand_numbers(self):
        rs = [
            self._replay("R001_main_e0_t000", "main", 0, 10000, 0),
            self._replay("R002_main_e0_t001", "main", 0, 12000, 10000),
            self._replay("R003_S1_t000", "S1", 0, 5000, 0),
            self._replay("R004_S1_t001", "S1", 0, 6000, 5000),
            self._replay("R005_main_e0_t002", "main", 0, 14000, 0, ttft=12000, total=15000),
        ]
        R.fill_prev_prompts(rs)
        rows = perf.cache_expectation(rs)
        self.assertEqual([x["expected"] for x in rows], [0, 10000, 0, 5000, 12000])
        self.assertEqual([x["is_miss"] for x in rows], [False, False, False, False, True])
        self.assertEqual([x["after"] for x in rows],
                         [None, "after main", "after main", "after subagent S1", "after subagent S1"])
        self.assertEqual([x["same_stream"] for x in rows], [None, True, False, True, False])
        self.assertNotIn("efficiency", rows[0])
        self.assertIsNone(perf.cache_efficiency(rs[:1]))
        self.assertAlmostEqual(perf.cache_efficiency(rs[:2]), 100.0)
        self.assertAlmostEqual(perf.cache_efficiency(rs[4:5]), 0.0)

        self.assertAlmostEqual(perf.cache_efficiency(rs), 100.0 * 15000 / 27000)

        md = report.blocks_markdown(perf.cache_blocks([ent("m", rs)]))
        self.assertIn("### Cache efficiency", md)
        self.assertIn("Cache misses: 1 of 3 (re-prefilled 12k tokens, 12.0s of TTFT)", md)
        self.assertIn("R005_main_e0_t002", md)
        self.assertIn("after subagent S1", md)
        self.assertIn("By switch kind:", md)
        self.assertRegex(md, r"\|\s*same stream\s*\|\s*2\s*\|\s*100\.0%\s*\|")
        self.assertRegex(md, r"\|\s*another stream\s*\|\s*1\s*\|\s*0\.0%\s*\|")

    def test_efficiency_clamped_and_miss_thresholds(self):
        rs = [
            self._replay("R001_main_e0_t000", "main", 0, 3000, 0),
            self._replay("R002_main_e0_t001", "main", 0, 10000, 0),      # expected 3000 < 4096: not a miss
            # expected 10000, cached 5000 >= 0.5 * expected: not a miss
            self._replay("R003_main_e0_t002", "main", 0, 11000, 5000),
            self._replay("R004_main_e0_t003", "main", 0, 12000, 11500),  # cached 11500 > expected 11000: clamped to 1.0
        ]
        R.fill_prev_prompts(rs)
        self.assertEqual([R.expected_cached(x) for x in rs], [0, 3000, 10000, 11000])
        self.assertFalse(any(R.is_cache_miss(x) for x in rs))
        rows = perf.cache_expectation(rs)
        self.assertFalse(any(x["is_miss"] for x in rows))
        self.assertAlmostEqual(perf.cache_efficiency([rs[3]]), 100.0)
        self.assertAlmostEqual(perf.cache_efficiency(rs), 100.0 * (0 + 5000 + 11000) / (3000 + 10000 + 11000))

    def test_compaction_and_epoch_start_expect_zero_never_miss(self):
        rs = [
            self._replay("R001_main_e0_t000", "main", 0, 10000, 0),
            self._replay("R002_main_e0_t001", "main", 0, 12000, 10000),
            self._replay("R003_main_c0", "main", 0, 15000, 0, kind="compaction"),
            self._replay("R004_main_e1_t002", "main", 1, 8000, 0),
            self._replay("R005_main_e1_t003", "main", 1, 9000, 8000),
        ]
        R.fill_prev_prompts(rs)
        rows = perf.cache_expectation(rs)
        self.assertEqual([x["expected"] for x in rows], [0, 10000, 0, 0, 8000])
        self.assertEqual([x["is_miss"] for x in rows], [False] * 5)
        self.assertEqual(rows[3]["after"], "after compaction")
        md = report.blocks_markdown(perf.cache_blocks([ent("m", rs)]))
        self.assertIn("Cache misses: 0 of 2", md)
        self.assertNotIn("By switch kind:", md)  # no switches with expected > 0

    def test_server_without_cache_counts_renders_dash_without_crash(self):
        rs = [
            self._replay("R001_main_e0_t000", "main", 0, 10000, None),
            self._replay("R002_main_e0_t001", "main", 0, 12000, None),
        ]
        R.fill_prev_prompts(rs)
        self.assertIsNone(perf.cache_efficiency(rs))
        self.assertIsNone(perf.cache_misses_data(rs))
        self.assertEqual(compare.stats(rs)["cache_efficiency_pct"], None)
        md = report.blocks_markdown(perf.perf_blocks([ent("lmstudio", rs)]))
        self.assertIn("### Cache efficiency", md)
        self.assertIn("Cache efficiency: – · Cache misses: –", md)
        metrics_md = report.blocks_markdown(compare.run_blocks(ent("lmstudio", rs)))
        self.assertRegex(metrics_md, r"Cache efficiency \*\(cached ÷ cacheable\)\*\s*\|\s*–\s*\|")

    def test_case_layout_marks_miss_in_c_pct_and_keeps_width(self):
        hit = self._replay("R002_main_e0_t001", "main", 0, 12000, 10000)
        hit["prev_prompt_tokens"] = 10000
        miss = self._replay("R003_main_e0_t002", "main", 0, 20000, 0)
        miss["prev_prompt_tokens"] = 12000
        no_cache = self._replay("R004_main_e0_t003", "main", 0, 20000, None)
        no_cache["prev_prompt_tokens"] = 12000

        layout = R.CaseLayout(has_stats=True, stream=True)
        widths = layout.widths(["R002_main_e0_t001", "R003_main_e0_t002", "R004_main_e0_t003"], ["m"], ["main/e0"])
        c_idx = layout.header.index("C%")
        self.assertEqual(widths[c_idx], 4)

        hit_cell = layout.cells(hit)[c_idx]
        self.assertEqual(str(hit_cell), "83%")
        self.assertEqual(hit_cell.style, "cache_hi")

        miss_cell = layout.cells(miss)[c_idx]
        self.assertEqual(str(miss_cell), "0%!")
        self.assertEqual(miss_cell.style, "bad")

        dash_cell = layout.cells(no_cache)[c_idx]
        self.assertEqual(str(dash_cell), "–")
        self.assertEqual(dash_cell.style, "dim")

    def test_shipped_full_and_quickstart_samples(self):
        full_q8 = os.path.join(
            ROOT, "fixtures/refs/"
            "splash-1.6.0-m1_MBP-M2Max-64GB_unsloth-Qwen3.8-27B-GGUF-Q8_0_conv-3_t0.6_20261107-125422.jsonl.gz",
        )
        full_4bit = os.path.join(
            ROOT, "fixtures/refs/"
            "splash-1.6.0-m1_MBP-M2Max-64GB_mlx-community-Qwen3.8-27B-4bit_coding-full_t0.6_20261107-212525.jsonl.gz",
        )
        qs_llama = os.path.join(
            ROOT, "fixtures/samples/"
            "llamacpp-b12117_MBP-M2Max-64GB_unsloth-Qwen3.8-27B-GGUF-Q4_K_M_"
            "coding-quickstart_t0.6_20261109-171700.jsonl.gz",
        )
        qs_lms = os.path.join(
            ROOT, "fixtures/samples/"
            "lmstudio_MBP-M2Max-64GB_qwen3.8-27b-Q4_K_M_coding-quickstart_t0.6_20261109-174808.jsonl.gz",
        )

        b_q8 = state.read_blocks(full_q8)[0]
        md_q8 = report.blocks_markdown(perf.cache_blocks([compare.entry("h:1", "q8", b_q8["results"])]))
        self.assertIn("Cache misses: 4 of 465", md_q8)
        self.assertIn("By switch kind:", md_q8)
        self.assertRegex(md_q8, r"\|\s*another stream\s*\|\s*4\s*\|\s*0\.0%\s*\|")

        b_4bit = state.read_blocks(full_4bit)[0]
        res_4bit = list(b_4bit["results"].values())
        self.assertAlmostEqual(perf.cache_efficiency(res_4bit), 99.6225353, places=4)
        md_4bit = report.blocks_markdown(perf.cache_blocks([compare.entry("h:1", "4bit", b_4bit["results"])]))
        self.assertIn("Cache misses: 1 of 465", md_4bit)
        self.assertRegex(md_4bit, r"\|\s*another stream\s*\|\s*4\s*\|\s*66\.4%\s*\|")

        b_llama = state.read_blocks(qs_llama)[0]
        b_lms = state.read_blocks(qs_lms)[0]
        self.assertAlmostEqual(perf.cache_efficiency(list(b_llama["results"].values())), 99.980312, places=4)
        self.assertIsNone(perf.cache_efficiency(list(b_lms["results"].values())))
        md_pair = report.blocks_markdown(perf.cache_blocks([
            compare.entry("h:1", "llama.cpp", b_llama["results"]),
            compare.entry("h:2", "LM Studio", b_lms["results"]),
        ]))
        self.assertIn("llama.cpp: Cache misses: 0 of 4", md_pair)
        self.assertIn("LM Studio: Cache efficiency: – · Cache misses: –", md_pair)

    def test_json_export_deltas_and_gate(self):
        base_rs = [
            self._replay("R001_main_e0_t000", "main", 0, 10000, 0),
            self._replay("R002_main_e0_t001", "main", 0, 12000, 10000),
        ]
        this_rs = [
            self._replay("R001_main_e0_t000", "main", 0, 10000, 0),
            self._replay("R002_main_e0_t001", "main", 0, 12000, 0, ttft=5000),
        ]
        R.fill_prev_prompts(base_rs)
        R.fill_prev_prompts(this_rs)

        summary = export.summary_data(this_rs)
        self.assertEqual(summary["metrics"]["cache_efficiency_pct"], 0.0)
        self.assertEqual(summary["cache_misses"]["count"], 1)
        self.assertEqual(summary["cache_misses"]["checked"], 1)
        self.assertEqual(summary["cache_misses"]["re_prefilled_tokens"], 10000)
        self.assertAlmostEqual(summary["cache_misses"]["ttft_s"], 5.0)
        self.assertEqual(summary["cache_misses"]["cases"][0]["id"], "R002_main_e0_t001")
        json.dumps(summary)

        deltas = compare.metric_deltas(this_rs, base_rs)
        self.assertAlmostEqual(deltas["cache_efficiency_pct"]["pt"], -100.0)

        rules = gate.parse_rule("cache_efficiency_pct>=95")
        lines, failed = gate.evaluate(rules, this_rs)
        self.assertEqual(failed, 1)
        self.assertIn("FAIL", lines[1])
        self.assertIn("0.0%", lines[1])

        rel_rules = gate.parse_rule("cache_efficiency_pct>=-2pt")
        from bench.baseline import Comparison
        comp = Comparison(
            {"label": "this", "results": {x["id"]: x for x in this_rs}},
            {"label": "base", "results": {x["id"]: x for x in base_rs}},
        )
        rel_lines, rel_failed = gate.evaluate(rel_rules, this_rs, comp)
        self.assertEqual(rel_failed, 1)
        self.assertIn("-100.0 pt (100.0% → 0.0%)", rel_lines[1])


class StallDetectionTests(unittest.TestCase):
    @staticmethod
    def gap(rid, p50, mx, verdict="PASS", **extra):
        return {"id": rid, "eval_result": verdict, **extra,
                "gaps": {"n": 10, "p50_ms": p50, "p99_ms": mx, "max_ms": mx, "over_1s": 1}}

    def test_stalled_gap_ms_thresholds_and_exclusions(self):
        self.assertIsNone(perf.stalled_gap_ms({"id": "R001", "eval_result": "PASS"}))
        self.assertIsNone(perf.stalled_gap_ms(self.gap("R001", 20, 5000)))
        self.assertEqual(perf.stalled_gap_ms(self.gap("R001", 20, 5100)), 5100)
        # p50=200 -> threshold max(5000, 10000)=10000: 8000 does not trigger, 10500 does
        self.assertIsNone(perf.stalled_gap_ms(self.gap("R002", 200, 8000)))
        self.assertEqual(perf.stalled_gap_ms(self.gap("R002", 200, 10500)), 10500)
        self.assertIsNone(perf.stalled_gap_ms(self.gap("R003", 20, 9000, verdict="SKIP")))
        self.assertIsNone(perf.stalled_gap_ms(self.gap("R004", 20, 9000, verdict="FAIL", error="boom")))

    def test_stalled_note_singular_and_plural(self):
        one = [{"id": "R044_main_e0_t043", "eval_result": "PASS",
                "gaps": {"n": 20, "p50_ms": 20, "p99_ms": 7200, "max_ms": 7200, "over_1s": 1}}]
        self.assertEqual(perf.stalled_note(one), "1 request stalled mid-stream: R044 (7.2 s)")
        two = one + [{"id": "R051_main_e0_t050", "eval_result": "PASS",
                      "gaps": {"n": 20, "p50_ms": 25, "p99_ms": 5800, "max_ms": 5800, "over_1s": 1}}]
        self.assertEqual(perf.stalled_note(two), "2 requests stalled mid-stream: R044 (7.2 s), R051 (5.8 s)")
        self.assertIsNone(perf.stalled_note([r(1, 1000)]))


class IndependentCasesAndCacheTest(unittest.TestCase):
    # passes-at-base: moved here unchanged from test_polish or test_review_fixes
    def test_smoke_cases_are_not_one_stream(self):
        rs = [{"id": "a", "prompt_tokens": 500, "ttft_ms": 100}, {"id": "b", "prompt_tokens": 300, "ttft_ms": 100}]
        R.fill_prev_prompts(rs)
        self.assertNotIn("prev_prompt_tokens", rs[1])
        self.assertEqual(R.new_tokens(rs[1]), 300)

    # passes-at-base: moved here unchanged from test_polish or test_review_fixes
    def test_replay_requests_still_chain(self):
        rs = [{"id": "a", "stream": "main", "epoch": 0, "prompt_tokens": 500},
              {"id": "b", "stream": "main", "epoch": 0, "prompt_tokens": 800}]
        R.fill_prev_prompts(rs)
        self.assertEqual(R.new_tokens(rs[1]), 300)

    # passes-at-base: moved here unchanged from test_polish or test_review_fixes
    def test_no_client_prefill_speed_for_a_fully_cached_request(self):
        r = {"prompt_tokens": 5000, "cached_tokens": 4995, "ttft_ms": 200}
        self.assertEqual(R.request_prefill_speed(r), (None, False))
        r = {"prompt_tokens": 5000, "cached_tokens": 4000, "ttft_ms": 1000}
        self.assertEqual(R.request_prefill_speed(r), (1000.0, True))
        from bench import perf
        self.assertIs(perf.MIN_NEW_TOKENS, R.MIN_NEW_TOKENS)


if __name__ == "__main__":
    unittest.main()
