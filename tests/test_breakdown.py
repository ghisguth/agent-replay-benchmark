import contextlib
import io
import os
import re
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import isolation  # noqa: E402,F401

import replay_bench
from bench import (
    compare,
    reference,
    report,
    state,
)
from bench import fmt as F  # noqa: E402
from bench import results as R  # noqa: E402
from bench.baseline import Comparison
from bench.report import Table  # noqa: E402

ANSI = re.compile(r"\x1b\[[0-9;]*m")


def widest(text):
    return max(report.vlen(ANSI.sub("", l)) for l in text.splitlines())


class BreakdownTableTests(unittest.TestCase):
    def test_rows_and_counts_right(self):
        res = [
            # main <64k: 2 cases (1 PASS, 1 WARN)
            {
                "id": "R001_main_e0_t000", "stream": "main", "kind": "turn", "epoch": 0,
                "prompt_tokens": 10000, "tokens": 100, "native_decode_tps": 50.0, "native_prefill_tps": 150.0,
                "eval_result": "PASS", "matches_recorded": True, "in_line": True,
            },
            {
                "id": "R002_main_e0_t001", "stream": "main", "kind": "turn", "epoch": 0,
                "prompt_tokens": 20000, "tokens": 200, "native_decode_tps": 40.0, "native_prefill_tps": 100.0,
                "eval_result": "WARN", "matches_recorded": False, "in_line": True,
            },
            # main 64-128k: 3 cases (2 PASS, 1 FAIL)
            {
                "id": "R003_main_e0_t002", "stream": "main", "kind": "turn", "epoch": 0,
                "prompt_tokens": 70000, "tokens": 300, "native_decode_tps": 30.0, "native_prefill_tps": 80.0,
                "eval_result": "PASS", "matches_recorded": True, "in_line": True,
            },
            {
                "id": "R004_main_e0_t003", "stream": "main", "kind": "turn", "epoch": 0,
                "prompt_tokens": 80000, "tokens": 300, "native_decode_tps": 30.0, "native_prefill_tps": 80.0,
                "eval_result": "PASS", "matches_recorded": True, "in_line": True,
            },
            {
                "id": "R005_main_e0_t004", "stream": "main", "kind": "turn", "epoch": 0,
                "prompt_tokens": 90000, "tokens": 400, "native_decode_tps": 20.0, "native_prefill_tps": 70.0,
                "eval_result": "FAIL", "matches_recorded": False, "in_line": False,
            },
            # compaction ≥192k: 1 case
            {
                "id": "R157_main_c0", "stream": "main", "kind": "compaction", "epoch": 0,
                "prompt_tokens": 200000, "tokens": 4000, "native_decode_tps": 15.0, "native_prefill_tps": 50.0,
                "eval_result": "PASS", "matches_recorded": True, "in_line": True,
            },
            # subagent <64k: 2 cases (1 PASS, 1 SKIP)
            {
                "id": "R200_S1_t000", "stream": "S1", "kind": "turn", "epoch": 0,
                "prompt_tokens": 15000, "tokens": 120, "native_decode_tps": 60.0, "native_prefill_tps": 200.0,
                "eval_result": "PASS", "matches_recorded": True, "in_line": True,
            },
            {
                "id": "R201_S1_t001", "stream": "S1", "kind": "turn", "epoch": 0,
                "prompt_tokens": 25000, "tokens": 0,
                "eval_result": "SKIP",
            },
        ]

        table = R.breakdown_table(res)
        self.assertIsNotNone(table)
        self.assertIsInstance(table, Table)
        self.assertEqual(len(table.rows), 4)
        self.assertEqual(table.header[8], "In line %")

        # Check row 0 (main 0-32k): unified pct% (lo-hi) · k/n format with droppable tails
        r0 = [str(c) for c in table.rows[0]]
        self.assertEqual(r0, ["main", "0-32k", "2", "1", "1", "0", "0",
                              "50% (9-91) \u00b7 1/2", "100% (34-100) \u00b7 2/2", "45.0", "125.0"])
        self.assertEqual((table.rows[0][7].head, table.rows[0][7].tail), ("50%", " (9-91) \u00b7 1/2"))
        self.assertEqual((table.rows[0][8].head, table.rows[0][8].tail), ("100%", " (34-100) \u00b7 2/2"))

        # Check row 1 (main 64-96k)
        r1 = [str(c) for c in table.rows[1]]
        self.assertEqual(r1, ["main", "64-96k", "3", "2", "0", "1", "0",
                              "67% (21-94) \u00b7 2/3", "67% (21-94) \u00b7 2/3", "30.0", "80.0"])

        # Check row 2 (compaction 192-224k): compaction excluded from agreement & consensus
        r2 = [str(c) for c in table.rows[2]]
        self.assertEqual(r2, ["compaction", "192-224k", "1", "1", "0", "0", "0", F.DASH, F.DASH, "15.0", "50.0"])

        # Check row 3 (subagent 0-32k): 1 PASS, 1 SKIP
        r3 = [str(c) for c in table.rows[3]]
        self.assertEqual(r3, ["subagent", "0-32k", "2", "1", "0", "0", "1",
                              "100% (21-100) \u00b7 1/1", "100% (21-100) \u00b7 1/1", "60.0", "200.0"])

    def test_empty_groups_absent(self):
        res = [
            {"id": "R001", "stream": "main", "prompt_tokens": 1000, "eval_result": "PASS"},
            {"id": "R002", "stream": "S1", "prompt_tokens": 150000, "eval_result": "PASS"},
        ]
        table = R.breakdown_table(res)
        self.assertIsNotNone(table)
        self.assertEqual(len(table.rows), 2)
        r0 = [str(c) for c in table.rows[0]]
        r1 = [str(c) for c in table.rows[1]]
        self.assertEqual((r0[0], r0[1]), ("main", "0-32k"))
        self.assertEqual((r1[0], r1[1]), ("subagent", "128-160k"))

    def test_skip_table_when_fewer_than_2_rows(self):
        self.assertIsNone(R.breakdown_table([]))
        self.assertIsNone(R.breakdown_table([{"id": "R001", "stream": "main", "prompt_tokens": 1000}]))
        # 2 cases in the same group and band -> 1 row -> skipped
        self.assertIsNone(R.breakdown_table([
            {"id": "R001", "stream": "main", "prompt_tokens": 1000},
            {"id": "R002", "stream": "main", "prompt_tokens": 2000},
        ]))

    def test_consensus_none_when_no_consensus_ids(self):
        res = [
            {"id": "R001", "stream": "main", "prompt_tokens": 1000, "eval_result": "PASS", "in_line": None},
            {"id": "R002", "stream": "S1", "prompt_tokens": 1000, "eval_result": "PASS", "in_line": None},
        ]
        table = R.breakdown_table(res)
        self.assertIsNotNone(table)
        # When all rows have no consensus, the column is omitted entirely
        self.assertNotIn("In line %", table.header)
        self.assertNotIn("Path N/M (%)", table.header)

        # But when at least one row has consensus data, the column is kept
        res[0]["in_line"] = True
        table_with_con = R.breakdown_table(res)
        self.assertIsNotNone(table_with_con)
        self.assertIn("In line %", table_with_con.header)

    def test_fits_80_columns(self):
        # Create multiple rows with long values across stream groups and bands
        res = [
            {"id": f"R00{i}", "stream": "main", "prompt_tokens": 10000, "eval_result": "PASS",
             "tokens": 1234, "native_decode_tps": 45.6, "native_prefill_tps": 1234.5,
             "matches_recorded": True, "in_line": True}
            for i in range(5)
        ] + [
            {"id": f"R01{i}", "stream": "F428FalsifyP1213R2", "prompt_tokens": 70000, "eval_result": "WARN",
             "tokens": 456, "native_decode_tps": 23.4, "native_prefill_tps": 567.8,
             "matches_recorded": False, "in_line": True}
            for i in range(5)
        ] + [
            {"id": "R157", "stream": "main", "kind": "compaction", "prompt_tokens": 200000, "eval_result": "PASS",
             "tokens": 4936, "native_decode_tps": 13.6, "native_prefill_tps": 50.3}
        ]

        table = R.breakdown_table(res)
        self.assertIsNotNone(table)
        with mock.patch.object(report, "term_limit", return_value=80):
            tui_text = table.tui()
        self.assertLessEqual(widest(tui_text), 80)

    def test_fallback_to_recorded_prompt_tokens(self):
        res = [
            {"id": "R001", "stream": "main", "prompt_tokens": None, "recorded_prompt_tokens": 80000, "eval_result": "PASS"},
            {"id": "R002", "stream": "main", "prompt_tokens": None, "recorded_prompt_tokens": 1000, "eval_result": "PASS"},
        ]
        table = R.breakdown_table(res)
        self.assertIsNotNone(table)
        self.assertEqual(len(table.rows), 2)
        # Both rows share "main" stream, so Stream column is omitted
        self.assertNotIn("Stream", table.header)
        bands = [str(r[0]) for r in table.rows]
        self.assertEqual(bands, ["0-32k", "64-96k"])

    def test_smoke_cases_ignored(self):
        # Cases without stream or compaction are ignored
        res = [
            {"id": "TC01", "eval_result": "PASS", "prompt_tokens": 1000},
            {"id": "TC02", "eval_result": "PASS", "prompt_tokens": 2000},
        ]
        self.assertIsNone(R.breakdown_table(res))

    def test_dict_input(self):
        res_dict = {
            "R001": {"id": "R001", "stream": "main", "prompt_tokens": 1000, "eval_result": "PASS"},
            "R002": {"id": "R002", "stream": "S1", "prompt_tokens": 1000, "eval_result": "PASS"},
        }
        table = R.breakdown_table(res_dict)
        self.assertIsNotNone(table)
        self.assertEqual(len(table.rows), 2)

    def test_markdown_rendering(self):
        res = [
            {
                "id": "R001", "stream": "main", "prompt_tokens": 1000, "eval_result": "PASS",
                "tokens": 100, "native_decode_tps": 50.0, "native_prefill_tps": 150.0,
                "matches_recorded": True, "in_line": True,
            },
            {
                "id": "R002", "stream": "S1", "prompt_tokens": 1000, "eval_result": "PASS",
                "tokens": 200, "native_decode_tps": 40.0, "native_prefill_tps": 100.0,
                "matches_recorded": False, "in_line": True,
            },
        ]
        table = R.breakdown_table(res)
        md = table.markdown()
        head = md.splitlines()[0]
        for col in ("Stream", "Band", "Cases", "PASS", "WARN", "FAIL", "SKIP", "Same tools %",
                    "In line %", "Decode tok/s p50", "Prefill tok/s p50"):
            self.assertIn(col, head)
        self.assertNotIn("Out tok p50", head)
        self.assertNotIn("Consensus N/M (%)", head)
        self.assertNotIn("Path N/M (%)", head)
        self.assertIn("| `main`", md)
        self.assertIn("| `subagent`", md)

    def test_all_dash_column_omitted(self):
        # res where timings are absent across all rows
        res = [
            {"id": "R001", "stream": "main", "prompt_tokens": 1000, "eval_result": "PASS",
             "matches_recorded": True, "in_line": True},
            {"id": "R002", "stream": "S1", "prompt_tokens": 1000, "eval_result": "PASS",
             "matches_recorded": True, "in_line": True},
        ]
        table = R.breakdown_table(res)
        self.assertIsNotNone(table)
        for omitted in ("Decode tok/s p50", "Prefill tok/s p50", "Tok/cycle"):
            self.assertNotIn(omitted, table.header)
        for kept in ("Stream", "Band", "Cases", "PASS", "WARN", "FAIL", "SKIP", "Same tools %", "In line %"):
            self.assertIn(kept, table.header)

    def test_stream_column_omitted_when_single_group(self):
        # 2 cases in different bands, both in stream "main"
        res_single = [
            {"id": "R001", "stream": "main", "prompt_tokens": 1000, "eval_result": "PASS"},
            {"id": "R002", "stream": "main", "prompt_tokens": 70000, "eval_result": "PASS"},
        ]
        table = R.breakdown_table(res_single)
        self.assertIsNotNone(table)
        self.assertNotIn("Stream", table.header)
        self.assertEqual(table.header[0], "Band")

        # 2 cases in different stream groups
        res_multi = [
            {"id": "R001", "stream": "main", "prompt_tokens": 1000, "eval_result": "PASS"},
            {"id": "R002", "stream": "S1", "prompt_tokens": 1000, "eval_result": "PASS"},
        ]
        table_multi = R.breakdown_table(res_multi)
        self.assertIsNotNone(table_multi)
        self.assertIn("Stream", table_multi.header)
        self.assertEqual(table_multi.header[0], "Stream")

    def test_speculation_columns_included_when_metrics_present(self):
        res = [
            {"id": "R001", "stream": "main", "prompt_tokens": 1000, "eval_result": "PASS",
             "tokens": 100, "total_ms": 2000, "ttft_ms": 500, "native_decode_tps": 50.0, "native_prefill_tps": 150.0,
             "metrics": {"speculation": {"cycles": 20, "accepted_draft_tokens": 60}}},
            {"id": "R002", "stream": "main", "prompt_tokens": 70000, "eval_result": "PASS",
             "tokens": 80, "total_ms": 1500, "ttft_ms": 300, "native_decode_tps": 40.0, "native_prefill_tps": 100.0},
        ]
        table = R.breakdown_table(res)
        self.assertIsNotNone(table)
        self.assertIn("Tok/cycle", table.header)
        self.assertIn("Cycles/s", table.header)
        self.assertIn("ms/cycle", table.header)

    def test_drop_order_prefers_dropping_cycles_before_prefill(self):
        res = [
            {
                "id": "R001", "stream": "main", "prompt_tokens": 1000, "eval_result": "PASS",
                "tokens": 100, "total_ms": 2000, "ttft_ms": 500, "native_decode_tps": 50.0, "native_prefill_tps": 150.0,
                "metrics": {"speculation": {"cycles": 20, "accepted_draft_tokens": 60}},
                "matches_recorded": True, "in_line": True,
            },
            {
                "id": "R002", "stream": "S1", "prompt_tokens": 70000, "eval_result": "PASS",
                "tokens": 200, "total_ms": 3000, "ttft_ms": 800, "native_decode_tps": 40.0, "native_prefill_tps": 100.0,
                "matches_recorded": False, "in_line": True,
            },
        ]
        table = R.breakdown_table(res)
        w = table.widths()
        total_w = sum(w) + 3 * len(w) + 1
        tight_limit = total_w - 5
        fitted = table.fitted(w, limit=tight_limit)
        kept_cols = [h for h, col_w in zip(table.header, fitted) if col_w is not None]
        self.assertNotIn("ms/cycle", kept_cols)
        self.assertIn("Prefill tok/s p50", kept_cols)


class BandLabelTests(unittest.TestCase):
    def test_specific_token_counts(self):
        self.assertEqual(R.band_label(0), "0-32k")
        self.assertEqual(R.band_label(32767), "0-32k")
        self.assertEqual(R.band_label(32768), "32-64k")
        self.assertEqual(R.band_label(131072), "128-160k")


class SkipBandTests(unittest.TestCase):
    """A SKIP sent nothing (live prompt_tokens 0): the By context table bands it by the size it would have had."""

    def test_depth_skip_bands_by_its_counted_size(self):
        r = {"id": "DP_064K_P50", "eval_result": "SKIP", "prompt_tokens": 0, "prompt_tokens_counted": 99062,
             "prompt_tokens_est": 70000}
        self.assertEqual(R.prompt_tokens(r), 99062)
        self.assertEqual([label for label, _ in R.band_groups([r], include_skip=True)], ["96-128k"])

    def test_depth_skip_bands_by_its_estimate_without_a_count(self):
        r = {"id": "DP_128K_P50", "eval_result": "SKIP", "prompt_tokens": 0, "prompt_tokens_est": 140000}
        self.assertEqual([label for label, _ in R.band_groups([r], include_skip=True)], ["128-160k"])

    def test_replay_skip_bands_by_its_recorded_size(self):
        r = {"id": "R001_main_e0_t000", "stream": "main", "eval_result": "SKIP", "prompt_tokens": 0,
             "recorded_prompt_tokens": 150000}
        self.assertEqual([(sg, label) for sg, label, _ in R.breakdown_groups([r])], [("main", "128-160k")])

    def test_old_depth_skip_bands_by_the_estimate_of_its_nominal_size(self):
        r = {"id": "DP_512K_P50", "eval_result": "SKIP", "prompt_tokens": 0}
        self.assertEqual([label for label, _ in R.band_groups([r], include_skip=True)], ["448-480k"])

    def test_a_ran_result_still_bands_by_its_live_count(self):  # passes-at-base: the ran path is untouched
        r = {"id": "DP_064K_P50", "eval_result": "PASS", "prompt_tokens": 10000, "prompt_tokens_est": 70000}
        self.assertEqual(R.prompt_tokens(r), 10000)


class MergedTableTests(unittest.TestCase):
    def test_merged_table_without_baseline(self):
        res = [
            {"id": "R001", "stream": "main", "prompt_tokens": 1000, "eval_result": "PASS",
             "tokens": 50, "native_decode_tps": 40.0, "native_prefill_tps": 500.0},
            {"id": "R002", "stream": "main", "prompt_tokens": 70000, "eval_result": "PASS",
             "tokens": 60, "native_decode_tps": 30.0, "native_prefill_tps": 400.0},
        ]
        table = R.breakdown_table(res)
        self.assertIsNotNone(table)
        self.assertIn("Decode tok/s p50", table.header)
        self.assertIn("Prefill tok/s p50", table.header)
        self.assertNotIn("Δ", table.header)

    def test_merged_table_with_baseline(self):
        res = [
            {"id": "R001", "stream": "main", "prompt_tokens": 1000, "eval_result": "PASS",
             "tokens": 50, "native_decode_tps": 50.0, "native_prefill_tps": 600.0},
            {"id": "R002", "stream": "main", "prompt_tokens": 70000, "eval_result": "PASS",
             "tokens": 60, "native_decode_tps": 40.0, "native_prefill_tps": 500.0},
        ]
        base_res = [
            {"id": "R001", "stream": "main", "prompt_tokens": 1000, "eval_result": "PASS",
             "tokens": 50, "native_decode_tps": 40.0, "native_prefill_tps": 500.0},
            {"id": "R002", "stream": "main", "prompt_tokens": 70000, "eval_result": "PASS",
             "tokens": 60, "native_decode_tps": 30.0, "native_prefill_tps": 400.0},
        ]
        table = R.breakdown_table(res, base_results=base_res)
        self.assertIsNotNone(table)
        self.assertIn("Δ", table.header)
        self.assertEqual(table.header.count("Δ"), 2)


class DeltaHelperTests(unittest.TestCase):
    def test_pct_deltas(self):
        c = F.delta_cell(120, 100, "up")
        self.assertEqual(str(c), "+20.0%")
        self.assertEqual(c.style, "good")

        c = F.delta_cell(80, 100, "up")
        self.assertEqual(str(c), "-20.0%")
        self.assertEqual(c.style, "bad")

        c = F.delta_cell(120, 100, "down")
        self.assertEqual(c.style, "bad")

        c = F.delta_cell(100, 100, "up")
        self.assertEqual(str(c), "+0.0%")
        self.assertEqual(c.style, "dim")

        c = F.delta_cell(None, 100)
        self.assertEqual(str(c), F.DASH)
        self.assertEqual(c.style, "dim")

    def test_native_against_estimate_is_dim_and_approximate(self):
        c = R.delta_cell(120, 100, "up", approx=True)
        self.assertEqual((str(c), c.style), ("~+20.0%", "dim"))
        layout = R.CaseLayout(True, base=True)
        native = {"total_ms": 1000, "native_decode_tps": 20.0, "native_prefill_tps": 100.0, "prompt_tokens": 100}
        est = {"total_ms": 1000, "tokens": 20, "ttft_ms": 500, "prompt_tokens": 100}  # ~40 decode, ~200 prefill
        cells = layout.delta_cells(est, native)
        self.assertEqual([str(x) for x in cells[1:]], ["~+100.0%", "~+100.0%"])
        self.assertEqual({x.style for x in cells[1:]}, {"dim"})
        both = layout.delta_cells(native, native)
        self.assertEqual(str(both[1]), "+0.0%")

    def test_pt_deltas(self):
        c = F.delta_cell(75.0, 50.0, "up", unit="pt")
        self.assertEqual(str(c), "+25.0 pt")
        self.assertEqual(c.style, "good")

        c = F.delta_cell(50.0, 50.0, "up", unit="pt")
        self.assertEqual(str(c), "+0.0 pt")
        self.assertEqual(c.style, "dim")


class ReferenceBreakdownAndTrendTests(unittest.TestCase):
    def _ref_turn(self, idx, tokens, match="targets", targets=True, calls=False, step=True,
                  stream="main", kind="turn", eval_result="PASS", edit_no_match=0, edits=0):
        return {
            "id": "R%03d_%s_t%03d" % (idx, stream, idx),
            "stream": stream,
            "kind": kind,
            "epoch": 0,
            "prompt_tokens": tokens,
            "tokens": 80,
            "native_decode_tps": 40.0,
            "native_prefill_tps": 120.0,
            "eval_result": eval_result,
            "matches_recorded": True,
            "in_line": True,
            "ref": {
                "ok": True,
                "label": "REF",
                "match": match,
                "step": step,
                "tools": True,
                "targets": targets,
                "calls": calls,
                "first": "read",
            },
            "context": {"edits": edits, "edit_ok": max(0, edits - edit_no_match), "edit_no_match": edit_no_match,
                        "paths": 1, "path_ok": 1},
        }

    def test_reference_columns_for_targets_and_step_match(self):
        res = [
            self._ref_turn(1, 10000, match="targets", targets=True, calls=True),
            self._ref_turn(2, 20000, match="targets", targets=False, calls=False),
            self._ref_turn(3, 70000, match="targets", targets=True, calls=False),
        ]
        tbl = R.breakdown_table(res)
        self.assertIsNotNone(tbl)
        self.assertIn("Same targets %", tbl.header)
        self.assertIn("Same calls %", tbl.header)
        self.assertNotIn("Same step %", tbl.header)
        self.assertNotIn("Same tools %", tbl.header)
        self.assertNotIn("In line %", tbl.header)
        self.assertNotIn("Edit no-match", tbl.header)
        self.assertEqual(str(tbl.rows[0][tbl.header.index("Same targets %")]), "50% (9-91) \u00b7 1/2")
        self.assertEqual(str(tbl.rows[1][tbl.header.index("Same targets %")]), "100% (21-100) \u00b7 1/1")

        step_res = [
            self._ref_turn(1, 10000, match="step", step=True, targets=True, calls=False),
            self._ref_turn(2, 70000, match="step", step=False, targets=False, calls=False),
        ]
        step_tbl = R.breakdown_table(step_res)
        self.assertIn("Same step %", step_tbl.header)
        self.assertIn("Same targets %", step_tbl.header)
        self.assertIn("Same calls %", step_tbl.header)
        self.assertNotIn("Same tools %", step_tbl.header)

    def test_edit_no_match_column_and_trend_only_when_nonzero(self):
        clean = [
            self._ref_turn(i, 15000 + i * 25000, edits=1, edit_no_match=0)
            for i in range(4)
        ]
        clean_tbl = R.breakdown_table(clean)
        self.assertNotIn("Edit no-match", clean_tbl.header)
        clean_md = report.blocks_markdown(compare.run_blocks(compare.entry("h:1", "m", clean)))
        self.assertNotIn("edit_no_match vs depth:", clean_md)

        broken = [
            self._ref_turn(i, 10000 + i * 5000, edits=1, edit_no_match=0)
            for i in range(15)
        ] + [
            self._ref_turn(15 + i, 80000 + i * 5000, edits=1, edit_no_match=1)
            for i in range(15)
        ]
        tbl = R.breakdown_table(broken)
        self.assertIn("Edit no-match", tbl.header)
        enm_trend = R.depth_trend(R.pred_edit_no_match, broken)
        self.assertIsNotNone(enm_trend)
        self.assertEqual(enm_trend["direction"], 1)
        self.assertTrue(enm_trend["significant"])
        md = report.blocks_markdown(compare.run_blocks(compare.entry("h:1", "m", broken)))
        self.assertIn("edit_no_match vs depth: rises with depth (separated)", md)

    def test_stream_and_compaction_exclusions(self):
        # Main turns are constant True (100%), while subagent and compaction turns are False at high depth
        res = [
            self._ref_turn(i, 10000 + i * 20000, targets=True, stream="main")
            for i in range(5)
        ] + [
            self._ref_turn(10 + i, 90000 + i * 10000, targets=False, stream="S1")
            for i in range(5)
        ] + [
            self._ref_turn(20, 120000, targets=False, stream="main", kind="compaction"),
            self._ref_turn(21, 130000, targets=False, stream="main", eval_result="SKIP"),
        ]
        main_fit = R.depth_trend(R.pred_ref("targets"), res, main_only=True)
        self.assertTrue(main_fit["constant"])
        self.assertEqual((main_fit["k"], main_fit["n"]), (5, 5))
        all_fit = R.depth_trend(R.pred_ref("targets"), res, main_only=False)
        self.assertEqual(all_fit["n"], 10)  # compaction + SKIP still excluded
        self.assertTrue(all_fit["separated"])

    def test_trend_wording_for_falling_flat_constant_and_compare_diff(self):
        # Clear decline on main turns
        falling = [
            self._ref_turn(i, 8000 + i * 3200, targets=(i < 20 and i % 5 != 0) or (i >= 20 and i % 6 == 0), calls=True)
            for i in range(40)
        ]
        flat = [
            self._ref_turn(i, 8000 + i * 3200, targets=(i % 2 == 0), calls=True)
            for i in range(40)
        ]
        all_ones = [
            self._ref_turn(i, 8000 + i * 3200, targets=True, calls=True)
            for i in range(40)
        ]

        fall_blk = str(R.breakdown_trend_block(falling))
        self.assertRegex(fall_blk, r"same targets vs depth: \d+% \u2192 \d+% \(8k \u2192 130k\), -\d+\.\d pt per 32k")
        self.assertIn("pt per 32k (95%", fall_blk)
        self.assertIn(", 40 main requests", fall_blk)
        self.assertIn("same calls vs depth: no trend (40/40), 40 main requests", fall_blk)

        flat_blk = str(R.breakdown_trend_block(flat))
        self.assertIn("same targets vs depth: no trend (", flat_blk)
        self.assertIn("same calls vs depth: no trend (40/40)", flat_blk)

        const_blk = str(R.breakdown_trend_block(all_ones))
        self.assertIn("same targets vs depth: no trend (40/40), 40 main requests", const_blk)

        diff_blk = str(R.breakdown_trend_block(falling, base_results=flat))
        self.assertIn("  baseline: no trend (", diff_blk)
        self.assertIn("  depth trend differs from baseline: yes (", diff_blk)
        self.assertIn("same calls vs depth: no trend (40/40), 40 main requests\n  baseline: no trend (40/40)", diff_blk)

        same_blk = str(R.breakdown_trend_block(flat, base_results=flat))
        self.assertIn("  depth trend differs from baseline: no (p = 1.00)", same_blk)

        const_diff_blk = str(R.breakdown_trend_block(falling, base_results=all_ones))
        self.assertIn("  baseline: no trend (40/40)", const_diff_blk)
        self.assertNotIn("depth trend differs from baseline", const_diff_blk)

    def test_min_events_guard_and_constant_precedence(self):
        # k = 1 of 50 with separation -> "too few events to test (1/50)" and no difference line
        sep_one = [
            self._ref_turn(i, 8000 + i * 2400, targets=(i == 49), calls=False)
            for i in range(50)
        ]
        fit_one = R.depth_trend(R.pred_ref("targets"), sep_one)
        self.assertTrue(fit_one["few_events"])
        self.assertFalse(fit_one["constant"])
        self.assertFalse(fit_one["separated"])
        self.assertFalse(fit_one["significant"])
        blk_one = str(R.breakdown_trend_block(sep_one))
        self.assertIn("same targets vs depth: too few events to test (1/50), 50 main requests", blk_one)
        self.assertNotIn("depth trend differs from baseline", blk_one)

        # k = 4 of 58 -> "too few events to test (4/58)"
        four_58 = [
            self._ref_turn(i, 8000 + i * 2000, targets=(i < 4), calls=False)
            for i in range(58)
        ]
        fit_four = R.depth_trend(R.pred_ref("targets"), four_58)
        self.assertTrue(fit_four["few_events"])
        blk_four = str(R.breakdown_trend_block(four_58))
        self.assertIn("same targets vs depth: too few events to test (4/58), 58 main requests", blk_four)

        # Constant 0/58 -> keeps "no trend (0/58)" (constant precedence over few_events)
        self.assertIn("same calls vs depth: no trend (0/58), 58 main requests", blk_four)
        fit_zero = R.depth_trend(R.pred_ref("calls"), four_58)
        self.assertTrue(fit_zero["constant"])
        self.assertFalse(fit_zero["few_events"])

        # Single depth with < 5 events -> keeps "no trend (single depth)"
        single_x = [self._ref_turn(i, 16000, targets=(i < 2)) for i in range(4)]
        fit_single = R.depth_trend(R.pred_ref("targets"), single_x)
        self.assertTrue(fit_single["constant"])
        self.assertTrue(fit_single["single_x"])
        self.assertFalse(fit_single["few_events"])
        self.assertIn("same targets vs depth: no trend (single depth), 4 main requests",
                      str(R.breakdown_trend_block(single_x)))

        # k = 5 of 58 -> runs the logistic test (not "too few events")
        five_58 = [
            self._ref_turn(i, 8000 + i * 2000, targets=(i < 5), calls=(i % 2 == 0))
            for i in range(58)
        ]
        fit_five = R.depth_trend(R.pred_ref("targets"), five_58)
        self.assertFalse(fit_five["few_events"])
        blk_five = str(R.breakdown_trend_block(five_58))
        self.assertNotIn("same targets vs depth: too few events", blk_five)

        # Baseline comparison when one run has < 5 events still prints baseline and omits diff line
        bal_58 = [
            self._ref_turn(i, 8000 + i * 2000, targets=(i % 2 == 0), calls=(i % 3 == 0))
            for i in range(58)
        ]
        cand_few = str(R.breakdown_trend_block(four_58, base_results=bal_58))
        self.assertIn("same targets vs depth: too few events to test (4/58), 58 main requests", cand_few)
        self.assertIn("  baseline: no trend (", cand_few)
        self.assertNotIn("depth trend differs from baseline", cand_few)

        base_few = str(R.breakdown_trend_block(bal_58, base_results=four_58))
        self.assertIn("  baseline: too few events to test (4/58)", base_few)
        self.assertIn("  baseline: no trend (0/58)", base_few)
        self.assertNotIn("depth trend differs from baseline", base_few)

    @staticmethod
    def _shipped_paths():
        root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
        return (
            os.path.join(
                root, "fixtures", "samples",
                "splash-37c550ac_MBP-M2Max-64GB_unsloth-Qwen3.8-27B-GGUF-UD-Q4_K_M"
                "_coding-large_t0_20261110-124535.jsonl.gz",
            ),
            os.path.join(
                root, "fixtures", "samples",
                "splash-37c550ac_MBP-M2Max-64GB_unsloth-Qwen3.8-27B-GGUF-Q4_0"
                "_coding-large_t0_20261110-135011.jsonl.gz",
            ),
            os.path.join(
                root, "fixtures", "refs",
                "splash-37c550ac_MBP-M2Max-64GB_unsloth-Qwen3.8-27B-GGUF-UD-Q8_K_XL"
                "_coding-large_t0_20261110-101551.jsonl.gz",
            ),
        )

    @staticmethod
    def _by_ctx_tui(blocks):
        sub = blocks[blocks.index("### By context"):blocks.index("### Metrics")]
        return ANSI.sub("", report.blocks_tui(sub))

    def test_shipped_reference_and_compare_fit_150_columns(self):
        q4m, q40, q8_ref = self._shipped_paths()
        raw_m, tm = state.load_state(q4m)
        raw_0, t0 = state.load_state(q40)
        ref = reference.load_reference(q8_ref, "coding", (tm[0]["header"].get("fixture") or {}).get("sha256"),
                                       "targets")
        jm = ref.judge_all(raw_m[tm[0]["key"]], tm[0]["backend"], tm[0]["name"])
        j0 = ref.judge_all(raw_0[t0[0]["key"]], t0[0]["backend"], t0[0]["name"])

        q40_calls = R.depth_trend(R.pred_ref("calls"), j0)
        self.assertAlmostEqual(q40_calls["slope"], -16.45, delta=0.1)
        self.assertAlmostEqual(q40_calls["p_min"], 56.9, delta=0.5)
        self.assertAlmostEqual(q40_calls["p_max"], 0.0, delta=0.5)

        em = compare.entry(tm[0]["backend"], tm[0]["name"], jm, model_info=tm[0].get("model_info"))
        e0 = compare.entry(t0[0]["backend"], t0[0]["name"], j0, model_info=t0[0].get("model_info"))

        with mock.patch.object(report, "term_limit", return_value=150):
            blocks_single = compare.run_blocks(em)
            tui_s = self._by_ctx_tui(blocks_single)
            for ln in tui_s.splitlines():
                self.assertLessEqual(report.vlen(ln), 150, ln)
            self.assertIn("56%", tui_s)
            self.assertNotIn("(27-81)", tui_s)
            self.assertIn("100%", tui_s)
            self.assertNotIn("(89-100)", tui_s)
            self.assertIn("intervals shown on wider terminals", tui_s)
            self.assertIn("same targets vs depth: no trend", tui_s)

            blocks_cmp = compare.run_blocks(em, Comparison(em, e0))
            tui_c = self._by_ctx_tui(blocks_cmp)
            for ln in tui_c.splitlines():
                self.assertLessEqual(report.vlen(ln), 150, ln)
            self.assertIn("intervals shown on wider terminals", tui_c)
            self.assertIn("baseline: 57% \u2192 0% (18k \u2192 124k), -16.4 pt per 32k", tui_c)
            self.assertIn("p = 0.02", tui_c)
            self.assertIn("depth trend differs from baseline: no (p = 0.51)", tui_c)
            self.assertIn("depth trend differs from baseline: yes (p < 0.001)", tui_c)

            blocks_q40 = compare.run_blocks(e0)
            tui_0 = self._by_ctx_tui(blocks_q40)
            for ln in tui_0.splitlines():
                self.assertLessEqual(report.vlen(ln), 150, ln)
            self.assertIn("intervals shown on wider terminals", tui_0)
            self.assertIn("same calls vs depth: 57% \u2192 0% (18k \u2192 124k), -16.4 pt per 32k", tui_0)

        with mock.patch.object(report, "term_limit", return_value=200):
            wide_tui = self._by_ctx_tui(blocks_single)
            self.assertIn("56% (27-81) \u00b7  5/9 ", wide_tui)
            self.assertIn("100% (89-100) \u00b7 30/30", wide_tui)
            self.assertNotIn("intervals shown on wider terminals", wide_tui)
            self.assertIn("\u2518\n\nsame targets vs depth:", wide_tui)

        with mock.patch.object(report, "term_limit", return_value=110):
            narrow_tui = self._by_ctx_tui(blocks_single)
            self.assertIn("56%", narrow_tui)
            self.assertNotIn("(27-81)", narrow_tui)
            self.assertIn("intervals shown on wider terminals", narrow_tui)

        md = report.blocks_markdown(blocks_cmp)
        self.assertRegex(md, r"\|\s+Same targets % \|\s+Same calls % \|")
        self.assertNotIn("intervals shown on wider terminals", md)
        self.assertNotIn("\n\n\n", md)
        self.assertIn("- same targets vs depth:", md)
        self.assertIn("  - baseline: 57% \u2192 0% (18k \u2192 124k), -16.4 pt per 32k", md)
        self.assertIn("  - depth trend differs from baseline: yes (p < 0.001)", md)

    def test_cli_by_context_wider_terminals_note_at_150_not_200(self):
        q4m, _, q8_ref = self._shipped_paths()
        self.addCleanup(lambda: report.configure("tui", io.StringIO()))

        def run_cli(cols):
            out, err = io.StringIO(), io.StringIO()
            with mock.patch.dict(os.environ, {"COLUMNS": str(cols)}):
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                    replay_bench.main(["--state", q4m, "--reference", q8_ref, "--match", "targets", "--no-mdcat"])
            text = ANSI.sub("", out.getvalue())
            return text.split("\u25b8 By context")[1].split("\u25b8 Metrics")[0]

        sec_150 = run_cli(150)
        self.assertIn("intervals shown on wider terminals", sec_150)
        self.assertIn("100%", sec_150)
        self.assertNotIn("(89-100)", sec_150)
        self.assertIn("same targets vs depth: no trend", sec_150)

        sec_200 = run_cli(200)
        self.assertNotIn("intervals shown on wider terminals", sec_200)
        self.assertIn("100% (89-100) \u00b7 30/30", sec_200)
        self.assertIn("\u2518\n\nsame targets vs depth:", sec_200)


class ShareAlignmentTests(unittest.TestCase):
    def _mixed_results(self):
        # 0-32k: 4/9 -> 44% (19-73) · 4/9
        # 32-64k: 9/9 -> 100% (70-100) · 9/9
        # 64-96k: 9/16 -> 56% (33-77) · 9/16
        # 96-128k: 1 compaction turn -> "–"
        rows = []
        idx = 1
        for k, n, tok in ((4, 9, 10000), (9, 9, 40000), (9, 16, 70000)):
            for i in range(n):
                rows.append({
                    "id": "R%03d_main_t%03d" % (idx, idx),
                    "stream": "main",
                    "kind": "turn",
                    "epoch": 0,
                    "prompt_tokens": tok,
                    "tokens": 80,
                    "native_decode_tps": 40.0,
                    "native_prefill_tps": 120.0,
                    "eval_result": "PASS",
                    "matches_recorded": i < k,
                    "in_line": i < k,
                })
                idx += 1
        rows.append({
            "id": "R%03d_main_c0" % idx,
            "stream": "main",
            "kind": "compaction",
            "epoch": 0,
            "prompt_tokens": 100000,
            "tokens": 800,
            "native_decode_tps": 20.0,
            "native_prefill_tps": 80.0,
            "eval_result": "PASS",
        })
        return rows

    @staticmethod
    def _col_cells(rendered, sep, col_idx, header_prefix):
        lines = ANSI.sub("", rendered).splitlines()
        out = []
        started = False
        for ln in lines:
            if not ln.startswith(sep):
                continue
            parts = ln.split(sep)[1:-1]
            if len(parts) <= col_idx:
                continue
            if parts[0].strip() == header_prefix:
                started = True
                continue
            if started:
                out.append(parts[col_idx])
        return out

    def test_by_context_share_alignment_tui_and_markdown(self):
        res = self._mixed_results()
        tbl = R.breakdown_table(res)
        self.assertIsNotNone(tbl)
        # Same tools % is present in all 4 rows: 44% (19-73) · 4/9, 100% (70-100) · 9/9, 56% (33-77) · 9/16, –
        col_idx = tbl.header.index("Same tools %")
        with mock.patch.object(report, "term_limit", return_value=200):
            tui = tbl.tui()
        md = tbl.markdown()
        for rendered, sep, hdr in ((tui, "│", "Stream"), (md, "|", "Stream")):
            cells = self._col_cells(rendered, sep, col_idx, hdr)
            if sep == "|":
                cells = [c for c in cells if not set(c.strip()) <= set("-:")]
            self.assertEqual(len(cells), 4)
            pct_cells = [c for c in cells if "%" in c]
            self.assertEqual(len(pct_cells), 3)
            self.assertEqual(cells[-1].strip(), F.DASH)
            self.assertEqual(len({c.index("%") for c in pct_cells}), 1, (sep, cells))
            self.assertEqual(len({c.index(")") for c in pct_cells}), 1, (sep, cells))
            self.assertEqual(len({c.index("/") for c in pct_cells}), 1, (sep, cells))
            for c in pct_cells:
                self.assertRegex(c, r"\d+/\d+")

    def test_by_context_dropped_tails_keep_percent_right_aligned(self):
        res = self._mixed_results()
        tbl = R.breakdown_table(res)
        col_idx = tbl.header.index("Same tools %")
        limit = 130
        with mock.patch.object(report, "term_limit", return_value=limit):
            self.assertTrue(tbl.tails_dropped(limit=limit))
            tui = tbl.tui()
        cells = self._col_cells(tui, "│", col_idx, "Stream")
        pct_cells = [c for c in cells if "%" in c]
        self.assertEqual(len(pct_cells), 3)
        for c in pct_cells:
            self.assertNotIn(")", c)
        self.assertEqual(len({c.index("%") for c in pct_cells}), 1, cells)

    def test_metrics_share_alignment_tui_and_markdown(self):
        shares = [
            ("PASS %", R.share_cell(4, 9), R.share_cell(9, 9), ""),
            ("In line %", R.share_cell(9, 16), R.share_cell(4, 9), ""),
            ("Edits that match seen text %", R.share_cell(4, 9, show_count=True),
             R.share_cell(9, 9, show_count=True), ""),
            ("Paths known %", R.share_cell(9, 16, show_count=True),
             R.share_cell(9, 16, show_count=True), ""),
            ("Empty %", R.share_cell(0, 0), R.share_cell(0, 0), ""),
        ]
        s = compare.stats(self._mixed_results())
        blocks = compare.client_table(s, s, "cand", "base", shares=shares)
        tbl = blocks[0]
        with mock.patch.object(report, "term_limit", return_value=200):
            tui = tbl.tui()
        md = tbl.markdown()
        for rendered, sep in ((tui, "│"), (md, "|")):
            for col_idx in (1, 2):
                cells = self._col_cells(rendered, sep, col_idx, "Metric")
                if sep == "|":
                    cells = [c for c in cells if not set(c.strip()) <= set("-:")]
                no_count = [c for c in cells if "%" in c and "/" not in c]
                with_count = [c for c in cells if "%" in c and "/" in c]
                self.assertEqual(len(no_count), 2, (sep, col_idx, cells))
                self.assertEqual(len(with_count), 2, (sep, col_idx, cells))
                self.assertEqual(len({c.index("%") for c in no_count}), 1, (sep, col_idx, no_count))
                self.assertEqual(len({c.index(")") for c in no_count}), 1, (sep, col_idx, no_count))
                self.assertEqual(len({c.index("%") for c in with_count}), 1, (sep, col_idx, with_count))
                self.assertEqual(len({c.index(")") for c in with_count}), 1, (sep, col_idx, with_count))
                self.assertEqual(len({c.index("/") for c in with_count}), 1, (sep, col_idx, with_count))

        # Narrow width dropping tails in Metrics keeps % right-aligned
        limit = 40
        with mock.patch.object(report, "term_limit", return_value=limit):
            self.assertTrue(tbl.tails_dropped(limit=limit))
            narrow_tui = tbl.tui()
        for col_idx in (1, 2):
            cells = self._col_cells(narrow_tui, "│", col_idx, "Metric")
            pct_cells = [c for c in cells if "%" in c]
            self.assertEqual(len(pct_cells), 4)
            for c in pct_cells:
                self.assertNotIn(")", c)
            self.assertEqual(len({c.index("%") for c in pct_cells}), 1, (col_idx, pct_cells))


if __name__ == "__main__":
    unittest.main()
