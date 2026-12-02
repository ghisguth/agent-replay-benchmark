"""The "Anomalies by kind" grouping: its counts, its columns, the shortened anomaly list, and the README code list."""

import contextlib
import io
import os
import re
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import isolation  # noqa: E402,F401 sys.path and isolation first

import replay_bench  # noqa: E402 needs sys.path set above
from bench import (  # noqa: E402 needs sys.path set above
    compare,
    reference,
    report,
    state,
)
from bench import results as R  # noqa: E402 needs sys.path set above
from bench.cases import grading  # noqa: E402 needs sys.path set above

ANSI = re.compile(r"\x1b\[[0-9;]*m")


def note(problem):
    """One note dict from `code` or `(code, items)`: `items` becomes the note's individual problems."""
    code, items = (problem, None) if isinstance(problem, str) else problem
    return grading.make_note(code, "; ".join(items) if items else "%s problem" % code, items=items)


def result(cid, verdict, problems=(), tokens=10_000, stream="main", kind="turn"):
    """A minimal graded result: one note per problem, each `code` or `(code, items)`. A bare problem stands on its
    own, so `("schema", ["a", "b"])` is one note and `["off_pattern", ("schema", ["a"])]` is two."""
    if problems and isinstance(problems, (str, tuple)):
        problems = [problems]
    notes = [note(p) for p in problems]
    return {"id": cid, "eval_result": verdict, "prompt_tokens": tokens, "tokens": 20, "stream": stream, "kind": kind,
            "native_decode_tps": 40.0, "native_prefill_tps": 200.0, "notes": notes,
            "fail_reason": grading.notes_text(notes)}


# 15 WARN/FAIL requests over four bands and three stream groups, in run order, plus one far-out SKIP.
RUN = [
    result("R001", "WARN", [("schema", ["read unknown key 'limit'", "edit missing 'new_string'"])], 10_000),
    result("R002", "WARN", [("schema", ["read unknown key 'limit'"])], 35_000),
    result("R003", "WARN", [("schema", ["edit missing 'new_string'"])], 40_000),
    result("R004", "WARN", "off_pattern", 35_000),
    result("R005", "WARN", "off_pattern", 100_000),
    result("R006", "WARN", [("schema", ["read unknown key 'offset'"]), "off_pattern"], 70_000, stream="sub1"),
    result("R007", "WARN", "edit_noop", 35_000),
    result("R008", "WARN", "edit_noop", 40_000),
    result("R009", "WARN", "edit_noop", 70_000, stream="sub1"),
    result("R010", "WARN", "edit_noop", 100_000),
    result("R011", "WARN", [("schema", ["todo list: JSON string"])], 100_000),
    result("R012", "WARN", [("schema", ["bash unknown key 'workdir'"])], 10_000),
    result("R013", "WARN", [("schema", ["read unknown key 'offset'"])], 35_000),
    result("R014", "FAIL", "length", 100_000),
    result("R015", "FAIL", "repeat_calls", 100_000, kind="compaction"),
    result("R016", "SKIP", (), 300_000),
]
RAN = [r for r in RUN if r["eval_result"] != "SKIP"]


class Kinds(unittest.TestCase):
    def test_counts_share_bands_streams_and_first_seen(self):
        kinds = R.anomaly_kinds(RUN)
        self.assertEqual(kinds["ran"], 15)  # the SKIP request counts neither as a request nor as a band
        self.assertEqual(kinds["bands"], ["0-32k", "32-64k", "64-96k", "96-128k"])
        self.assertEqual(kinds["streams"], ["main", "compaction", "subagent"])
        self.assertEqual([(row["code"], row["verdict"], row["requests"]) for row in kinds["rows"]],
                         [("schema", "WARN", 7), ("edit_noop", "WARN", 4), ("off_pattern", "WARN", 3),
                          ("length", "FAIL", 1), ("repeat_calls", "FAIL", 1)])
        rows = {(row["code"], row["verdict"]): row for row in kinds["rows"]}
        self.assertEqual(rows[("schema", "WARN")]["share_pct"], 100.0 * 7 / 15)
        self.assertEqual(rows[("schema", "WARN")]["bands"],
                         {"0-32k": 2, "32-64k": 3, "64-96k": 1, "96-128k": 1})
        self.assertEqual(rows[("schema", "WARN")]["streams"], {"main": 6, "compaction": 0, "subagent": 1})
        self.assertEqual(rows[("schema", "WARN")]["first"], "R001")
        self.assertEqual(rows[("off_pattern", "WARN")]["first"], "R004")
        self.assertEqual(rows[("length", "FAIL")]["first"], "R014")
        self.assertEqual(rows[("length", "FAIL")]["streams"], {"main": 1, "compaction": 0, "subagent": 0})
        self.assertEqual(rows[("repeat_calls", "FAIL")]["bands"],
                         {"0-32k": 0, "32-64k": 0, "64-96k": 0, "96-128k": 1})
        self.assertNotIn("base", rows[("schema", "WARN")])  # no baseline given

    def test_a_fail_kind_shows_above_a_warn_kind_of_the_same_count(self):
        res = [result("R001", "WARN", "edit_noop", 40_000), result("R002", "WARN", "edit_noop", 40_000),
               result("R003", "FAIL", "length", 40_000), result("R004", "FAIL", "length", 40_000),
               result("R005", "WARN", "repeat_calls", 40_000), result("R006", "WARN", "repeat_calls", 40_000)]
        self.assertEqual([(row["code"], row["verdict"]) for row in R.anomaly_kinds(res)["rows"]],
                         [("length", "FAIL"), ("edit_noop", "WARN"), ("repeat_calls", "WARN")])

    def test_the_table_shows_only_from_six_anomalies_on(self):
        self.assertIsNone(R.anomaly_kind_table(RUN[:0]))
        self.assertIsNone(R.anomaly_kind_table(RAN[:5]))
        table = R.anomaly_kind_table(RAN[:6])
        self.assertEqual(table.header, ["Kind", "Verdict", "Requests", "Share", "0-32k", "32-64k", "64-96k",
                                        "96-128k", "main", "subagent", "First seen"])
        first = table.rows[0]
        self.assertEqual(first[0], grading.CODES["schema"].label)
        self.assertEqual(list(first[2:6]), ["4", "67%", "1", "2"])
        self.assertEqual(first[-1], "R001")  # the first request that showed the kind

    def test_a_request_with_two_notes_counts_in_both_rows(self):
        res = [result("R001", "WARN", ["off_pattern", ("schema", ["bash unknown key 'd'"])], 40_000)]
        res += [result("R%03d" % (i + 2), "WARN", "off_pattern", 40_000) for i in range(6)]
        self.assertEqual({row["code"]: row["requests"] for row in R.anomaly_kinds(res)["rows"]},
                         {"off_pattern": 7, "schema": 1})
        self.assertEqual(R.verdict_counts(res)["WARN"], 7)  # the rows add up to more than that

    def test_a_band_without_anomalies_has_no_column_and_first_seen_is_short(self):
        res = [result("R013_main_e0_t012", "WARN", "schema", 10_000)]
        res += [result("R%03d" % i, "WARN", "schema", 10_000) for i in range(1, 6)]
        res += [result("P%03d" % i, "PASS", (), 100_000) for i in range(8)]
        self.assertEqual(R.anomaly_kinds(res)["bands"], ["0-32k", "96-128k"])  # the data keeps the run's bands
        self.assertEqual(R.anomaly_kinds(res)["rows"][0]["first"], "R013_main_e0_t012")
        table = R.anomaly_kind_table(res)
        self.assertEqual(table.header, ["Kind", "Verdict", "Requests", "Share", "0-32k", "main", "First seen"])
        self.assertEqual(table.rows[0][-1], "R013")  # the table shows the case number, not the full case id

    def test_a_share_below_one_percent_shows_as_under_one(self):
        res = [result("R%03d" % i, "WARN", "schema", 10_000) for i in range(6)]
        res += [result("P%03d" % i, "PASS", (), 10_000) for i in range(994)]
        self.assertEqual(R.anomaly_kind_table(res).rows[0][3], "<1%")  # six of a thousand
        self.assertEqual(R.anomaly_kind_table(RAN).rows[0][3], "47%")  # and a real share stays a real share

    def test_a_stream_group_without_anomalies_has_no_column(self):
        res = [result("R%03d" % i, "WARN", "schema", 40_000) for i in range(6)]
        res += [result("S001", "PASS", (), 40_000, stream="sub1")]
        self.assertEqual(R.anomaly_kinds(res)["streams"], ["main", "subagent"])  # the data keeps the run's groups
        self.assertEqual(R.anomaly_kind_table(res).header,
                         ["Kind", "Verdict", "Requests", "Share", "32-64k", "main", "First seen"])

    def test_dropped_columns_are_named_in_a_note(self):
        table = R.anomaly_kind_table(RAN)
        self.assertEqual(table.dropped_columns(200), [])
        self.assertEqual(table.dropped_columns(120), ["96-128k"])
        self.assertEqual(table.dropped_columns(80), ["0-32k", "32-64k", "64-96k", "96-128k", "subagent"])
        self.assertEqual(ANSI.sub("", report.dropped_columns_note(table, "band and stream columns", 120).tui()),
                         "1 band and stream column shown on wider terminals: 96-128k")
        self.assertEqual(ANSI.sub("", report.dropped_columns_note(table, limit=80).tui()),
                         "5 columns shown on wider terminals: 0-32k, 32-64k, 64-96k, 96-128k, subagent")
        self.assertEqual(report.dropped_columns_note(table, limit=200).tui(), "")  # nothing dropped: nothing said
        self.assertEqual(report.dropped_columns_note(table, limit=200).markdown(), "")

    def test_narrow_terminals_drop_band_columns_first(self):
        table = R.anomaly_kind_table(RAN)
        self.assertEqual(table.drop, ("96-128k", "64-96k", "32-64k", "0-32k",  # used bands, rightmost first
                                      "subagent", "compaction", "main", "First seen"))
        widths = table.widths()
        # the kind label narrows first; a band column goes before any stream column, and no stream column before the
        # first case id
        for limit, gone in ((120, ["96-128k"]),
                            (110, ["64-96k", "96-128k"]),
                            (100, ["32-64k", "64-96k", "96-128k"]),
                            (80, ["0-32k", "32-64k", "64-96k", "96-128k", "subagent"])):
            fitted = table.fitted(widths, limit=limit)
            self.assertEqual([h for h, w in zip(table.header, fitted) if w is None], gone, "at %d columns" % limit)
            self.assertLessEqual(report.table_width(fitted), limit)
            self.assertIn("Kind", [h for h, w in zip(table.header, fitted) if w is not None])


class Baseline(unittest.TestCase):
    def test_base_and_delta_columns(self):
        base = [result("R001", "WARN", [("schema", ["a"])], 40_000),
                result("R002", "WARN", [("schema", ["a"])], 40_000),
                result("R003", "WARN", [("schema", ["a"])], 40_000),
                result("R004", "WARN", [("schema", ["a"])], 40_000),
                result("R005", "WARN", "off_pattern", 40_000),
                result("R006", "FAIL", "length", 40_000)]
        table = R.anomaly_kind_table(RAN, base_results=base)
        self.assertEqual(table.header[-3:], ["Base", "\u0394", "First seen"])
        self.assertEqual(table.dirs, {table.header.index("\u0394"): "down"})  # fewer anomalies is the good side
        rows = R.anomaly_kinds(RAN, base_results=base)["rows"]
        self.assertEqual({(row["code"], row["verdict"]): row["base"] for row in rows},
                         {("schema", "WARN"): 4, ("edit_noop", "WARN"): 0, ("off_pattern", "WARN"): 1,
                          ("length", "FAIL"): 1, ("repeat_calls", "FAIL"): 0})
        base_col, delta_col = table.header.index("Base"), table.header.index("\u0394")
        for row, src in zip(table.rows, rows):
            self.assertEqual(row[base_col], str(src["base"]))
            self.assertEqual(row[delta_col], "%+d" % (src["requests"] - src["base"]))
            self.assertEqual(row[2], str(src["requests"]))


class DetailProblems(unittest.TestCase):
    def test_schema_problems_and_reference_difference_kinds(self):
        res = [result("R001", "WARN", [("schema", ["read unknown key 'limit'", "edit missing 'new_string'"])]),
               result("R002", "WARN", ("schema", ["read unknown key 'limit'"])),
               result("R003", "WARN", ("schema", ["read unknown key 'limit'", "read unknown key 'offset'"])),
               result("R004", "WARN", ("ref_diff", ["other tool"]))]
        problems, hidden = R.anomaly_details(res)
        self.assertEqual(hidden, 0)
        self.assertEqual(problems, [("schema problem in arguments", "read unknown key 'limit'", 3),
                                    ("differs from reference", "other tool", 1),
                                    ("schema problem in arguments", "edit missing 'new_string'", 1),
                                    ("schema problem in arguments", "read unknown key 'offset'", 1)])
        blocks = R.anomaly_detail_blocks(res)
        self.assertEqual([b.header for b in blocks], [["Kind", "Problem", "Requests"]])

    def test_only_the_first_eight_problems_show(self):
        res = [result("R%03d" % (i + 1), "WARN", ("schema", ["problem %d" % i, "common problem"])) for i in range(9)]
        problems, hidden = R.anomaly_details(res)
        self.assertEqual(len(problems), R.ANOMALY_DETAIL_SHOWN)
        self.assertEqual(problems[0], ("schema problem in arguments", "common problem", 9))
        self.assertEqual(hidden, 2)  # ten problems in all: eight show
        blocks = R.anomaly_detail_blocks(res)
        self.assertEqual(str(blocks[1]), "%d more kinds of problem not shown." % hidden)

    def test_nothing_shows_without_items(self):
        self.assertEqual(R.anomaly_details([result("R001", "WARN", "off_pattern")]), ([], 0))
        self.assertEqual(R.anomaly_detail_blocks([result("R001", "WARN", "off_pattern")]), [])


class ShortList(unittest.TestCase):
    def test_every_fail_and_three_of_each_warn_kind_stay(self):
        items, hidden = R.short_anomalies(RAN)
        # three of each WARN kind; R006 stays visible because its other kind (off_pattern) still has room
        self.assertEqual([it[0] for it in items],
                         ["R001", "R002", "R003", "R004", "R005", "R006", "R007", "R008", "R009", "R014", "R015"])
        self.assertEqual(hidden, (4, [("schema", 3), ("edit_noop", 1)]))  # the most frequent hidden kind first
        self.assertTrue(all(v == "WARN" for _, v, _ in items[:9]))
        self.assertEqual([it[1] for it in items[9:]], ["FAIL", "FAIL"])  # every FAIL stays, whatever its kind

    def test_a_warn_without_a_code_stays_in_the_list(self):
        legacy = dict(RAN[0], id="R020", notes=[], fail_reason="odd legacy reason")
        items, hidden = R.short_anomalies([legacy] + RAN[1:])
        self.assertIn("R020", [it[0] for it in items])
        self.assertEqual(hidden, (4, [("schema", 3), ("edit_noop", 1)]))

    def test_the_note_names_the_hidden_kinds(self):
        entry = compare.entry("h:1", "m", {r["id"]: r for r in RAN})
        md = report.blocks_markdown(compare.run_blocks(entry))
        self.assertLess(md.index("### Anomalies by kind"), md.index("### Anomalies\n"))
        self.assertIn("### Anomalies by kind", md)
        self.assertIn("… and 4 more (schema 3 · edit_noop 1)", md)
        for cid in ("R010", "R011", "R012", "R013"):
            self.assertNotIn(cid, md)
        self.assertIn("R006", md)

    def test_the_note_names_a_single_kind_alone(self):
        res = [result("R%03d" % (i + 1), "WARN", ("schema", ["problem %d" % i]), 40_000) for i in range(7)]
        items, hidden = R.short_anomalies(res)
        self.assertEqual(len(items), 3)
        self.assertEqual(str(R.anomaly_more_note(hidden)), "… and 4 more (schema)")

    def test_all_anomalies_keeps_the_whole_list(self):
        entry = compare.entry("h:1", "m", {r["id"]: r for r in RAN})
        with mock.patch.object(report, "all_anomalies", return_value=True):
            whole = report.blocks_markdown(compare.run_blocks(entry))
        self.assertIn("### Anomalies by kind", whole)  # the table stays either way
        self.assertNotIn("more (schema)", whole)
        for cid in ("R010", "R011", "R012", "R013"):
            self.assertIn(cid, whole)

    def test_chat_keeps_its_fail_list_and_its_turn_notes(self):
        entry = compare.entry("h:1", "m", {r["id"]: r for r in RAN})
        report.configure("chat")
        self.addCleanup(report.configure, "tui")
        md = report.blocks_markdown(compare.run_blocks(entry))
        self.assertIn("### Anomalies by kind", md)
        self.assertIn("WARN shown under their turns", md)
        self.assertNotIn("more (schema)", md)
        self.assertIn("R014", md)
        self.assertNotIn("R010", md)


class SummaryLine(unittest.TestCase):
    def test_the_triage_line_names_the_codes_most_frequent_first(self):
        self.assertEqual(R.anomaly_kind_summary(RAN),
                         "schema 7 \u00b7 edit_noop 4 \u00b7 off_pattern 3 \u00b7 length 1 \u00b7 repeat_calls 1")
        self.assertIsNone(R.anomaly_kind_summary([result("R001", "PASS"), result("R002", "SKIP")]))

    def test_a_long_tail_shows_as_more(self):
        codes = ("schema", "off_pattern", "edit_noop", "length", "repeat_calls", "repeat_text", "bad_json",
                 "empty", "path_dir")
        res = [result("R%03d" % (i + 1), "FAIL", code, 40_000) for i, code in enumerate(codes)]
        line = R.anomaly_kind_summary(res)
        self.assertEqual(line.split(" \u00b7 ")[:8], ["bad_json 1", "edit_noop 1", "empty 1", "length 1",
                                                     "off_pattern 1", "path_dir 1", "repeat_calls 1",
                                                     "repeat_text 1"])
        self.assertTrue(line.endswith("+1 more"), line)


class Readme(unittest.TestCase):
    def test_readme_lists_every_code_with_its_label(self):
        with open(os.path.join(ROOT, "docs", "results.md"), encoding="utf-8") as f:
            readme = f.read()
        section = readme.split("### Anomaly kinds\n", 1)[1].split("\n### ", 1)[0]
        shown = dict(re.findall(r"^\| `(\w+)` \| (.+) \|$", section, re.M))
        self.assertEqual(shown, {code: spec.label for code, spec in grading.CODES.items()})


class Shipped(unittest.TestCase):
    """Shipped runs: the table over the real anomalies, and its width in a real terminal. Shipped `large` runs have
    at most five WARN or FAIL requests of their own, so the one that shows the table is judged against a shipped
    reference, which turns its differences from that run into `ref_diff` notes."""

    Q4M = os.path.join(ROOT, "fixtures", "samples",
                       "splash-37c550ac_MBP-M2Max-64GB_unsloth-Qwen3.8-27B-GGUF-UD-Q4_K_M"
                       "_coding-large_t0_20261110-124535.jsonl.gz")
    Q8 = os.path.join(ROOT, "fixtures", "refs",
                      "splash-37c550ac_MBP-M2Max-64GB_unsloth-Qwen3.8-27B-GGUF-UD-Q8_K_XL"
                      "_coding-large_t0_20261110-101551.jsonl.gz")
    FULL = os.path.join(ROOT, "fixtures", "samples",
                        "splash-1.6.0-m1_MBP-M2Max-64GB_unsloth-flint-GGUF-UD-Q4_K_XL"
                        "_coding-full_t0.6_20261108-161737.jsonl.gz")

    @staticmethod
    def _anomaly_section(tui):
        """The kinds and problems tables of a tui report, as text."""
        lines = tui.splitlines()
        return "\n".join(lines[lines.index("▸ Anomalies by kind"):lines.index("▸ Anomalies")])

    @classmethod
    def setUpClass(cls):
        raw, targets = state.load_state(cls.Q4M)
        head = targets[0]["header"]
        ref = reference.load_reference(cls.Q8, "coding", (head.get("fixture") or {}).get("sha256"), "targets")
        cls.results = ref.judge_all(raw[targets[0]["key"]], targets[0]["backend"], targets[0]["name"])
        cls.entry = compare.entry(targets[0]["backend"], targets[0]["name"], cls.results,
                                  model_info=head.get("model_info"))

    def test_a_full_run_fits_120_columns_by_dropping_bands(self):
        raw, targets = state.load_state(self.FULL)
        target = targets[0]
        res = raw[target["key"]]
        entry = compare.entry(target["backend"], target["name"], res, model_info=target["header"].get("model_info"))
        with mock.patch.object(report, "term_limit", return_value=120):
            section = self._anomaly_section(ANSI.sub("", report.blocks_tui(compare.run_blocks(entry))))
            for ln in section.splitlines():
                self.assertLessEqual(report.vlen(ln), 120, ln)
            kinds_header = [ln for ln in section.splitlines() if ln.startswith("\u2502 Kind")][0]
            self.assertIn("0-32k", kinds_header)          # the shallow bands stay...
            self.assertIn("96-128k", kinds_header)        # ... 96-128k keeps its place at this width ...
            self.assertNotIn("128-160k", kinds_header)    # ... and the deeper ones give way ...
            self.assertIn("2 band and stream columns shown on wider terminals: 128-160k, 160-192k",
                          section)                        # ... with the note naming them
            self.assertNotIn("compaction", kinds_header)  # no compaction anomaly: no column, at any width
            md = report.blocks_markdown(compare.run_blocks(entry))
        with mock.patch.object(report, "term_limit", return_value=200):
            wide = self._anomaly_section(ANSI.sub("", report.blocks_tui(compare.run_blocks(entry))))
        self.assertNotIn("wider terminals", wide)  # everything fits here, so nothing to say
        self.assertIn("160-192k", wide)
        self.assertNotIn("wider terminals", md)    # markdown has no width limit, so no column is ever dropped
        header = [ln for ln in md.splitlines() if ln.startswith("| Kind ")][0]
        kinds = R.anomaly_kinds(list(res.values()))
        for band in kinds["bands"]:
            if any(row["bands"][band] for row in kinds["rows"]):    # a band without an anomaly has no column
                self.assertIn(band, header)
        self.assertRegex(md, r"read unknown key 'limit' \(omp drops it\) +\| +11 \|")
        self.assertIn("2 more kinds of problem not shown.", md)
        self.assertIn("… and 33 more (schema 24 · off_pattern 6 · edit_no_match 5)", md)

    def test_reference_differences_group_by_kind_within_120_columns(self):
        res = list(self.results.values())
        kinds = R.anomaly_kinds(res)
        row = [r for r in kinds["rows"] if r["code"] == "ref_diff"][0]
        self.assertEqual(row["label"], "differs from reference")
        self.assertGreater(row["requests"], 20)
        self.assertEqual(row["first"], "R005_main_e0_t004")
        ref_problems = [problem for label, problem, _ in R.anomaly_details(res)[0]
                        if label == "differs from reference"]
        self.assertIn("other tool", ref_problems)
        self.assertIn("other programs", ref_problems)
        with mock.patch.object(report, "term_limit", return_value=120):
            tui = ANSI.sub("", report.blocks_tui(compare.run_blocks(self.entry)))
            section = self._anomaly_section(tui)
            for ln in section.splitlines():
                self.assertLessEqual(report.vlen(ln), 120, ln)
            self.assertEqual(section.count("Kind"), 2)  # the kinds and the problems table
            md = report.blocks_markdown(compare.run_blocks(self.entry))
        self.assertIn("| differs from reference      | WARN    |       27 |   47% |     4 |      9 |     10 |       4 |"
                      "   27 | **R005**", md)  # the case number, not the full case id
        self.assertIn("| differs from reference      | other programs                                |       11 |",
                      md)
        self.assertIn("… and %d more (ref_diff)" % (row["requests"] - R.ANOMALY_KIND_SHOWN), md)


class CommandLine(unittest.TestCase):
    """`--all-anomalies` through main(), on a saved run with eight anomalies and no fixture to regrade it with."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "s.jsonl")
        w = state.StateWriter(self.path)
        w.write(state.make_header("conv-3", {"backend": "h:1", "name": "m",
                                             "url": "http://h:1/v1/chat/completions", "n_ctx": 262144},
                                 request={"temperature": 0.0}, argv=["--suite", "coding"]))
        stored = [("WARN", ("schema", ["read unknown key 'limit'"]), 10_000),
                  ("WARN", ("schema", ["edit missing 'new_string'"]), 40_000),
                  ("WARN", ("schema", ["bash unknown key 'workdir'"]), 70_000),
                  ("WARN", ("schema", ["todo list: JSON string"]), 100_000),
                  ("WARN", "off_pattern", 40_000),
                  ("WARN", "off_pattern", 70_000),
                  ("WARN", "off_pattern", 100_000),
                  ("FAIL", "length", 100_000)]
        for i, (verdict, problem, tokens) in enumerate(stored):
            cid = "R%03d_main_e0_t%03d" % (i + 1, i)
            metrics = result(cid, verdict, [problem], tokens)
            metrics["finish_reason"] = "stop"
            w.write(state.result_record(metrics))
        w.write(state.end_record({}))
        w.close()
        self.HIDDEN = "R004_main_e0_t003"  # the fourth schema WARN: hidden by the shortened list

    def show(self, *extra):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = replay_bench.main(["--state", self.path, "--no-mdcat", "--report-format", "markdown"] + list(extra))
        return code, out.getvalue(), err.getvalue()

    def test_the_table_above_the_shortened_list(self):
        code, out, err = self.show()
        self.assertIsNone(code)
        self.assertEqual(err, "")
        self.assertLess(out.index("### Anomalies by kind"), out.index("### Anomalies\n"))
        self.assertIn("| schema problem in arguments | WARN     |        4 |   50% |     1 |      1 |      1 |"
                      "       1 |    4 | **R001**", out)
        self.assertIn("| off first-step pattern      | WARN     |        3 |   38% |", out)
        self.assertIn("schema problem in arguments | read unknown key 'limit'   |        1 |", out)
        self.assertIn("… and 1 more (schema)", out)
        anomalies = out[out.index("\n### Anomalies\n"):]
        self.assertIn("R003_main_e0_t002", anomalies)
        self.assertNotIn(self.HIDDEN, anomalies)

    def test_all_anomalies_lists_the_hidden_ones_too(self):
        code, out, _ = self.show("--all-anomalies")
        self.assertIsNone(code)
        self.assertIn("### Anomalies by kind", out)
        self.assertNotIn("more (schema)", out)
        self.assertIn(self.HIDDEN, out)


if __name__ == "__main__":
    unittest.main()
