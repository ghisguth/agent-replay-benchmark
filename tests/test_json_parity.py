"""`--report-format json` carries everything the report shows: every heading, table column, Metrics row and line of
the markdown report of the shipped t0 trio (run, baseline, reference) has a JSON path, and the values agree.

    python3 -m unittest tests.test_json_parity
"""

import gzip
import io
import json
import os
import re
import sys
import tempfile
import unittest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import isolation  # noqa: E402,F401 sys.path and isolation first
from test_json_report import BASE_REF, SAMPLE, T0_REF, T0_SAMPLE, T0_SAMPLE_B  # noqa: E402 needs sys.path set above
from test_report import run_main  # noqa: E402 needs sys.path set above

from bench import compare, export, report, state  # noqa: E402 needs sys.path set above

ALLOWED = "text only"  # the items that are not in the document by decision; each one is named where it is used

# `### ` headings: a path of the run object that must exist.
HEADINGS = {
    "Results": "summary.verdicts",
    "By context": "by_context",
    "Metrics": "summary.metrics",
    "Verdict changes": "comparison.verdict_changes",
    "Anomalies by kind": "summary.anomaly_kinds",
    "Anomalies": "cases[].reason",
    "Prefill by append size": "comparison.baseline.append",
    "Cache efficiency": "summary.cache_misses",
}

# table header cells, by table (the first header cell, `Kind/Problem` for the problems table): a path or several.
TABLES = {
    "Field": {"Field": "run", "Value": "run"},
    "Case": {
        "Case": "cases[].id", "Stream": "cases[].stream", "TTFT": "cases[].ttft_ms", "Time": "cases[].total_ms",
        "In": "cases[].prompt_tokens", "Out": "cases[].tokens", "C%": "cases[].cached_tokens",
        "Decode": "cases[].decode_tps", "Prefill": "cases[].prefill_tps",
        "ΔTime": "cases[].base.delta_time_pct", "ΔDecode": "cases[].base.delta_decode_pct",
        "ΔPrefill": "cases[].base.delta_prefill_pct", "Verdict": "cases[].verdict", "Base": "cases[].base.same",
        "Reason / Preview": ALLOWED,  # the preview is answer text, which the document never carries
    },
    "Band": {
        "Band": "by_context[].band", "Cases": "by_context[].requests", "PASS": "by_context[].verdicts",
        "WARN": "by_context[].verdicts", "FAIL": "by_context[].verdicts", "SKIP": "by_context[].verdicts",
        "Same targets %": "by_context[].ref.targets", "Same calls %": "by_context[].ref.calls",
        "Ctx ok %": "by_context[].context_ok", "Reasoning share": "by_context[].reasoning_share_pct",
        "Decode tok/s p50": "by_context[].decode_tps_p50", "Prefill tok/s p50": "by_context[].prefill_tps_p50",
        "Δ": ("by_context[].base_decode_tps_p50", "by_context[].base_prefill_tps_p50"),
        "Tok/cycle": "by_context[].tok_per_cycle", "Cycles/s": "by_context[].cycles_per_s",
        "ms/cycle": "by_context[].ms_per_cycle",
    },
    "Metric": {"Metric": "summary.metrics", "This run": "summary.metrics",
               "Δ": "comparison.deltas"},
    "Kind/Verdict": {
        "Kind": "summary.anomaly_kinds[].label", "Verdict": "summary.anomaly_kinds[].verdict",
        "Requests": "summary.anomaly_kinds[].requests", "Share": "summary.anomaly_kinds[].share_pct",
        "main": "summary.anomaly_kinds[].streams", "Base": "comparison.baseline.summary.anomaly_kinds[].requests",
        "Δ": "comparison.baseline.summary.anomaly_kinds[].requests", "First seen": "summary.anomaly_kinds[].first",
        "@band": "summary.anomaly_kinds[].bands", "@baseline": "comparison.baseline.summary.anomaly_kinds[].label",
    },
    "Kind/Problem": {"Kind": "summary.anomaly_problems[].label", "Problem": "summary.anomaly_problems[].problem",
                     "Requests": "summary.anomaly_problems[].requests"},
    "New tokens": {
        "New tokens": "comparison.baseline.append[].bucket", "Run": "comparison.this.append",
        "Requests": "comparison.baseline.append[].requests", "Sum new": "comparison.baseline.append[].sum_new",
        "TTFT": "comparison.baseline.append[].ttft_s", "tok/s": "comparison.baseline.append[].tps",
    },
}

# the first cell of the rows of the tables that are not lists of requests
RUN_ROWS = {"Server": "run.server", "Model": "run.model", "Device": "run.device", "Context": "run.n_ctx",
            "Suite": "run.suite", "Selection": "run.selection", "Sampling": "run.request",
            "Endpoint": ALLOWED}  # the endpoint is deliberately not in the document
TOTAL_ROWS = {"Baseline": "comparison.baseline.summary.totals", "This run": "summary.totals",
              "Δ": "comparison.deltas"}
_SHARES = "summary.shares."
_REF = "summary.reference_shares."
_M = "summary.metrics."
METRIC_ROWS = {
    "Requests": _M + "requests", "P/W/F": "summary.verdicts",
    "PASS %": _SHARES + "pass", "Not FAIL %": _SHARES + "not_fail", "Same tools as recorded %": _SHARES + "same_tools",
    "In line %": _SHARES + "in_line", "Accepted tool %": _SHARES + "accepted_tool",
    "On target %": _SHARES + "on_target", "Edits that match seen text %": _SHARES + "edit_ok",
    "Paths known %": _SHARES + "path_ok",
    "Same first step %": _REF + "step", "Same tools %": _REF + "tools", "Same targets %": _REF + "targets",
    "Same calls %": _REF + "calls", "Same text %": _REF + "text",
    "Args similarity": "summary.reference.sim", "Output tokens vs reference": "summary.reference.tokens",
    "Broken calls": "summary.reference.broken", "Loops": "summary.reference.loops",
    "Same calls by first tool": "summary.reference.calls_by_tool",
    "Same targets by first tool": "summary.reference.targets_by_tool",
    "Wall time (sum of requests)": _M + "wall_s", "TTFT p50 / p90": _M + "ttft_p90",
    "Request time p50 / p90": _M + "e2e_p90", "Prompt tokens": _M + "in",
    "Cache hit (cached ÷ prompt)": _M + "cache", "Cache efficiency (cached ÷ cacheable)": _M + "cache_efficiency_pct",
    "Output tokens": _M + "out", "Output per request": _M + "out_per_req",
    "Output vs recorded": _M + "output_vs_recorded",
    "Reasoning share of output": _M + "reasoning_share_pct",
    "Reasoning tokens per request p50 / p90": _M + "reasoning_tok_p90",
    "Answers cut by thinking": _M + "cut_by_thinking", "Decode tok/s (client)": _M + "client_tps",
    "End-to-end tok/s": _M + "e2e_tps", "Native decode tok/s p25 / p50 / p75": _M + "native_dec_p75",
    "Native prefill tok/s p50": _M + "native_pre_p50", "Draft acceptance": _M + "draft_acc",
}

# the lines that are not a table or a heading: (pattern, path or ALLOWED)
LINES = (
    (r"^# ", ALLOWED),  # the title
    (r"^## ", ALLOWED),  # run, model and Performance headings
    (r"^\d+ PASS · ", "summary.verdicts"),
    (r"^vs reference ", "summary.reference"),
    (r"^\*compared with: ", "comparison.baseline.run"),
    (r"^- same \w+ vs depth: ", "depth_trends[].this"),
    (r"^ +- baseline", "depth_trends[].baseline"),
    (r"^ +- depth trend differs from baseline: ", "depth_trends[].differs"),
    (r"^\*Baseline: ", ALLOWED),  # the baseline's label: comparison.baseline.run.model says it
    (r"^\*Δ marked ", ALLOWED),  # the legend; its request count is comparison.common_requests (asserted below)
    (r"^\*long answers: ", "summary.metrics.long_answers"),
    (r"^\*Edits that match seen text — recorded: ", "recorded_context"),
    (r"^- \*\*\w+\*\* (PASS|WARN|FAIL|SKIP) → ", "comparison.verdict_changes"),
    (r"^- \*\*\w+\*\* (WARN|\*\*FAIL\*\*): ", "cases[].reason"),
    (r"^\*… and \d+ more", ALLOWED),  # derivable: the document holds every case
    (r"^(base|this run): Cache misses: ", "summary.cache_misses"),
    (r"^\*(wider|\d+ more kinds|\d+ columns?)", ALLOWED),  # the dropped-column and wider-terminal notes
)
FOOTER = "*TTFT = "  # from this line to the end: the legend of the report, text only


def clean(cell):
    """A markdown table cell without its emphasis and code marks."""
    return re.sub(r"[*`\\]", "", cell).strip()


def parse(md):
    """`(headings, tables, others)`: the `### ` headings, the tables as `(header cells, [row cells])` and the other
    non-blank lines before the legend footer."""
    headings, tables, others, cur = [], [], [], None
    for line in md.splitlines():
        if line.startswith(FOOTER):
            break
        if line.startswith("|"):
            cells = [clean(c) for c in line.strip().strip("|").split("|")]
            if cur is None:
                cur = (cells, [])
                tables.append(cur)
            elif not set(line.replace("|", "").strip()) <= set("-: "):
                cur[1].append(cells)
            continue
        cur = None
        if line.startswith("### "):
            headings.append(line[4:].strip())
        elif line.strip():
            others.append(line)
    return headings, tables, others


def has_path(node, path):
    """True when `path` (`a.b[].c`: `[]` walks a list) exists below `node`; a list needs one item that has the rest."""
    head, _, rest = path.partition(".")
    if head.endswith("[]"):
        items = node.get(head[:-2]) if isinstance(node, dict) else None
        return isinstance(items, list) and any(has_path(i, rest) if rest else True for i in items)
    if not isinstance(node, dict) or head not in node:
        return False
    return has_path(node[head], rest) if rest else True


def table_key(header):
    return "%s/%s" % tuple(header[:2]) if header[0] == "Kind" else header[0]


def metric_label(label):
    return re.sub(r"\s+", " ", re.sub(r"[*\\]", "", label)).replace("( ", "(").strip()


def unmapped(md, run):
    """What of the markdown has no path in the run object, as `kind: text` strings (empty when everything has)."""
    headings, tables, others = parse(md)
    missing = []
    for h in headings:
        if h not in HEADINGS or not has_path(run, HEADINGS[h]):
            missing.append("heading: " + h)
    kind_tables = {"Kind/Verdict", "Kind/Problem"}
    for header, rows in tables:
        key = table_key(header)
        cols = TABLES.get(key)
        if cols is None:
            missing.append("table: " + " | ".join(header))
            continue
        bands = {b for k in run["summary"]["anomaly_kinds"] for b in k["bands"]}
        for cell in header:
            name = cell
            if key == "Kind/Verdict" and cell in bands:
                name = "@band"
            elif key == "Kind/Verdict" and cell not in cols:
                name = "@baseline"
            elif key == "Metric" and cell not in cols:
                name = "This run" if cell != "Metric" else cell  # the baseline's column is named by its label
            paths = cols.get(name)
            paths = (paths,) if isinstance(paths, str) else paths
            if not paths or (paths != (ALLOWED,) and not all(has_path(run, p) for p in paths)):
                missing.append("column: %s / %s" % (key, cell))
        if key in kind_tables or key == "New tokens":
            continue
        for row in rows:
            label = row[0]
            if key == "Field":
                path = RUN_ROWS.get(label)
            elif key == "Metric":
                path = METRIC_ROWS.get(metric_label(label)) if not label.startswith("↳") else METRIC_ROWS.get(
                    "Same calls by first tool")
            elif key == "Case":
                path = "cases[].id" if re.match(r"R\d+_", label) else TOTAL_ROWS.get(label)
            else:
                path = "by_context[].band"
            if path is None or (path != ALLOWED and not has_path(run, path)):
                missing.append("row: %s / %s" % (key, label))
    for line in others:
        for pattern, path in LINES:
            if re.match(pattern, line):
                if path != ALLOWED and not has_path(run, path):
                    missing.append("line: %s (no %s)" % (line[:40], path))
                break
        else:
            missing.append("line: " + line[:60])
    return missing


def trio(*extra):
    """`(markdown, json document)` of the run against the baseline, judged against the reference by targets."""
    argv = ("--state", T0_SAMPLE, "--compare-state", T0_SAMPLE_B, "--reference", T0_REF, "--match", "targets") + extra
    md, md_err = run_main(*argv, "--report-format", "markdown", "--no-mdcat")
    js, js_err = run_main(*argv, "--report-format", "json")
    assert md_err == "" and js_err == "", (md_err, js_err)
    return md, js


def refuse(name):
    raise AssertionError("JSON has a non-finite number: " + name)


class ParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.md, cls.out = trio()
        cls.doc = json.loads(cls.out, parse_constant=refuse)
        cls.rn = cls.doc["runs"][0]
        cls.headings, cls.tables, cls.others = parse(cls.md)

    def setUp(self):
        self.addCleanup(lambda: report.configure("tui", io.StringIO()))

    def table(self, first):
        return next(t for t in self.tables if t[0][0] == first)

    def test_every_heading_column_row_and_line_has_a_json_path(self):
        self.assertEqual(unmapped(self.md, self.rn), [])
        self.assertEqual(set(self.rn), {
            "run", "summary", "by_context", "depth_trends", "append", "recorded_context", "warnings", "cases",
            "comparison", "token_ratio", "canary"})

    def test_an_item_without_a_path_fails(self):  # the parity check can fail: a new heading, column, row, line
        extra = (self.md.replace("### Metrics\n", "### Metrics\n\n### Brand new section\n", 1)
                 .replace("| Case ", "| Brand new column | Case ", 1)
                 .replace("| Requests ", "| Brand new row | 1 | 1 | 1 |\n| Requests ", 1)
                 .replace(FOOTER, "A line the report did not have before\n\n" + FOOTER, 1))
        bad = unmapped(extra, self.rn)
        self.assertIn("heading: Brand new section", bad)
        self.assertTrue(any(b.startswith("table: Brand new column | Case") for b in bad), bad)
        self.assertIn("row: Metric / Brand new row", bad)
        self.assertIn("line: A line the report did not have before", bad)
        broken = json.loads(self.out)["runs"][0]
        for c in broken["cases"]:
            del c["base"]
        del broken["depth_trends"]
        bad = unmapped(self.md, broken)
        self.assertIn("column: Case / ΔTime", bad)
        self.assertTrue(any(b.startswith("line: - same targets vs depth") for b in bad), bad)

    def test_the_document_has_only_finite_numbers_and_no_answer_text(self):
        raw, targets = state.load_state(T0_SAMPLE)
        answers = [r["content"].strip() for r in raw[targets[0]["key"]].values()
                   if isinstance(r.get("content"), str) and len(r["content"].strip()) >= 30]
        self.assertTrue(answers)
        text = json.dumps([[c["reason"], c["base"]] for c in self.rn["cases"]], ensure_ascii=False)
        text += json.dumps(self.rn["summary"]["anomaly_problems"], ensure_ascii=False)
        for a in answers:
            self.assertNotIn(a, text)
        for c in self.rn["cases"]:
            self.assertNotIn("reason", c["base"] or {})
            self.assertNotIn("preview", c["base"] or {})

    def test_case_table_deltas_and_base_match_the_cells(self):
        header, rows = self.table("Case")
        col = {name: i for i, name in enumerate(header)}
        cases = {c["id"]: c for c in self.rn["cases"]}
        glyph = {"PASS": "✅", "WARN": "⚠", "FAIL": "✗", "SKIP": "⏭"}

        def pct(v, approx):
            text = "+0.0%" if abs(v) < 0.05 else "%+.1f%%" % v
            return "~" + text if approx else text

        seen = 0
        for row in rows:
            if not re.match(r"R\d+_", row[0]):
                continue
            seen += 1
            c = cases[row[0]]
            b = c["base"]
            self.assertEqual(row[col["ΔTime"]], pct(b["delta_time_pct"], False))
            self.assertEqual(row[col["ΔDecode"]], pct(b["delta_decode_pct"], b["delta_decode_approx"]))
            self.assertEqual(row[col["ΔPrefill"]], pct(b["delta_prefill_pct"], b["delta_prefill_approx"]))
            other = sorted(b["tool_names"]) != sorted(c["tool_names"])
            want = "=" if b["same"] else glyph[b["verdict"]] + (" " + b["first_step"] if other else "")
            self.assertEqual(row[col["Base"]], want, row[0])
            self.assertEqual(b["same"], b["verdict"] == c["verdict"] and not other)
        self.assertEqual(seen, len(cases))
        r1, r53 = cases["R001_main_e0_t000"]["base"], cases["R053_main_e0_t052"]["base"]
        self.assertEqual((pct(r1["delta_time_pct"], False), pct(r1["delta_decode_pct"], False),
                          pct(r1["delta_prefill_pct"], False), r1["same"]), ("+2.0%", "-1.2%", "-3.4%", True))
        self.assertEqual((r53["same"], r53["verdict"], r53["first_step"]), (False, "WARN", "bash"))

    def test_base_is_only_present_with_a_comparison_and_null_without_a_result(self):
        self.assertIsNone(export.base_record({"eval_result": "PASS"}, None))
        self.assertIsNone(export.base_record({"eval_result": "PASS"}, {}))
        plain, _ = run_main("--state", T0_SAMPLE, "--report-format", "json")
        run = json.loads(plain)["runs"][0]
        self.assertTrue(all("base" not in c for c in run["cases"]))
        self.assertEqual(run["depth_trends"][0]["baseline"], None)
        self.assertEqual(run["depth_trends"][0]["differs"], None)

    def test_depth_trends_match_the_trend_lines(self):
        lines = [x for x in self.others if "vs depth:" in x or "baseline" in x.split(":")[0] or "differs from" in x]
        by_label = {t["label"]: t for t in self.rn["depth_trends"]}
        self.assertEqual(list(by_label), ["same targets", "same calls"])
        tg, ca = by_label["same targets"], by_label["same calls"]
        text = "\n".join(lines)
        self.assertIn("same targets vs depth: no trend (%+.1f pt per 32k, p = %.2f), %d main requests"
                      % (tg["this"]["slope"], tg["this"]["p"], tg["this"]["n"]), text)
        self.assertIn("baseline: no trend (%+.1f pt per 32k, p = %.2f)" % (tg["baseline"]["slope"],
                                                                         tg["baseline"]["p"]), text)
        self.assertIn("depth trend differs from baseline: no (p = %.2f)" % tg["differs"]["p"], text)
        self.assertFalse(tg["differs"]["differs"])
        self.assertIn("same calls vs depth: no trend (%+.1f pt per 32k, p = %.2f)" % (ca["this"]["slope"],
                                                                                      ca["this"]["p"]), text)
        b = ca["baseline"]
        self.assertIn("baseline: %d%% → %d%%" % (round(b["p_min"]), round(b["p_max"])), text)
        self.assertIn("%+.1f pt per 32k (95%% %+.1f to %+.1f), p = %.2f" % (b["slope"], b["ci"][0], b["ci"][1],
                                                                          b["p"]), text)
        self.assertIn("depth trend differs from baseline: yes (p < 0.001)", text)
        self.assertTrue(ca["differs"]["differs"])
        self.assertLess(ca["differs"]["p"], 0.001)
        self.assertTrue(isinstance(b["ci"], list))

    def test_problem_rows_and_recorded_note_and_long_answers(self):
        _, rows = next(t for t in self.tables if t[0][:2] == ["Kind", "Problem"])
        problems = self.rn["summary"]["anomaly_problems"]
        self.assertEqual(len(rows), 6)
        self.assertEqual([[p["label"], p["problem"], str(p["requests"])] for p in problems],
                         [[r[0], r[1], r[2]] for r in rows])
        self.assertEqual([p["code"] for p in problems], ["ref_diff"] * 4 + ["schema"] * 2)
        self.assertEqual([p["requests"] for p in problems], [14, 11, 1, 1, 1, 1])
        rec = self.rn["recorded_context"]
        note = next(x for x in self.others if "— recorded:" in x)
        self.assertIn("recorded: %d%% (%d/%d)" % (round(100 * rec["edit_ok"] / rec["edits"]), rec["edit_ok"],
                                                  rec["edits"]), note)
        self.assertIn("paths known — recorded: %d%% (%d/%d)" % (round(100 * rec["path_ok"] / rec["paths"]),
                                                                rec["path_ok"], rec["paths"]), note)
        self.assertEqual((rec["edit_ok"], rec["edits"], rec["path_ok"], rec["paths"]), (140, 145, 215, 215))
        long = self.rn["summary"]["metrics"]["long_answers"]
        line = next(x for x in self.others if x.startswith("*long answers:"))
        shown = ", ".join("%s ×%d (%s vs %s)" % (o["id"].split("_")[0], round(o["ratio"]), format(o["tokens"], ","),
                                                  format(o["recorded"], ",")) for o in long[:5])
        self.assertIn(shown, line)
        self.assertEqual((long[0]["id"], long[0]["tokens"], long[0]["recorded"]), ("R031_main_e0_t030", 4023, 332))
        self.assertEqual(len(long), 5)
        self.assertEqual(self.rn["summary"]["metrics"]["paused"], [])
        self.assertEqual(self.rn["summary"]["metrics"]["stalled"], [])

    def test_baseline_append_rows_and_common_requests(self):
        _, rows = self.table("New tokens")
        base = self.rn["comparison"]["baseline"]["append"]
        this = self.rn["comparison"]["this"]["append"]
        for kind, data in (("base", base), ("this run", this)):
            got = [(r[0], r[2], r[3], r[5]) for r in rows if r[1] == kind]
            want = [(a["bucket"], str(a["requests"]), format(a["sum_new"], ","), "%.1f" % a["tps"]) for a in data]
            self.assertEqual(got, want)
        self.assertEqual((base[0]["bucket"], base[0]["requests"], base[0]["sum_new"], round(base[0]["tps"], 1)),
                         ("< 1k", 20, 12525, 110.6))
        legend = next(x for x in self.others if x.startswith("*Δ marked"))
        self.assertIn("%d common requests" % self.rn["comparison"]["common_requests"], legend)

    def test_every_metrics_share_has_its_interval(self):
        header, rows = self.table("Metric")
        cmp_sum = self.rn["comparison"]["baseline"]["summary"]
        sides = ((1, cmp_sum), (2, self.rn["summary"]))
        paths = {"PASS %": ("shares", "pass"), "Not FAIL %": ("shares", "not_fail"),
                 "Same tools as recorded %": ("shares", "same_tools"), "In line %": ("shares", "in_line"),
                 "Accepted tool %": ("shares", "accepted_tool"), "On target %": ("shares", "on_target"),
                 "Edits that match seen text %": ("shares", "edit_ok"), "Paths known %": ("shares", "path_ok"),
                 "Same first step %": ("reference_shares", "step"), "Same tools %": ("reference_shares", "tools"),
                 "Same targets %": ("reference_shares", "targets"), "Same calls %": ("reference_shares", "calls"),
                 "Same text %": ("reference_shares", "text")}
        seen = set()
        for row in rows:
            label = metric_label(row[0])
            if label not in paths:
                continue
            seen.add(label)
            for i, side in sides:
                share = side[paths[label][0]][paths[label][1]]
                m = re.search(r"\((\d+)-(\d+)\)", row[i])
                if share["n"] == 0:
                    self.assertIsNone(m, row)
                    self.assertIsNone(share["ci"])
                    continue
                self.assertEqual((int(m.group(1)), int(m.group(2))),
                                 (round(share["ci"][0]), round(share["ci"][1])), "%s: %s" % (label, row[i]))
                self.assertEqual(share["pct"], 100.0 * share["k"] / share["n"])
        self.assertEqual(seen, set(paths))
        for key in ("in_line", "accepted_tool", "on_target"):
            self.assertEqual(self.rn["summary"][key]["ci"], self.rn["summary"]["shares"][key]["ci"])
        self.assertEqual(self.rn["summary"]["shares"]["pass"]["k"], 29)
        self.assertEqual([round(x) for x in self.rn["summary"]["shares"]["pass"]["ci"]], [38, 62])
        base_pass = cmp_sum["shares"]["pass"]
        self.assertEqual((base_pass["k"], [round(x) for x in base_pass["ci"]]), (21, [25, 49]))

    def test_by_context_baseline_speeds_and_speculation(self):
        header, rows = self.table("Band")
        deltas = [i for i, h in enumerate(header) if h == "Δ"]
        self.assertEqual(len(deltas), 2)
        for band, row in zip(self.rn["by_context"], rows):
            for i, key, here in ((deltas[0], "base_decode_tps_p50", "decode_tps_p50"),
                                 (deltas[1], "base_prefill_tps_p50", "prefill_tps_p50")):
                v = (band[here] - band[key]) / abs(band[key]) * 100
                self.assertIn("%+.1f%%" % v, row[i])
        sp = self.rn["summary"]["speculation"]
        self.assertEqual(set(sp), {"tok_per_cycle", "cycles_per_s", "ms_per_cycle"})
        deltas = self.rn["comparison"]["deltas"]
        base_sp = self.rn["comparison"]["baseline"]["summary"]["speculation"]
        for key in ("tok_per_cycle", "cycles_per_s"):
            self.assertAlmostEqual(deltas[key]["pct"], (sp[key] - base_sp[key]) / abs(base_sp[key]) * 100)
            self.assertEqual(set(deltas[key]), {"pct"})


class PartialBaselineTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(lambda: report.configure("tui", io.StringIO()))

    def test_the_trends_use_the_common_baseline_requests_like_the_report(self):
        with gzip.open(T0_SAMPLE, "rt", encoding="utf-8") as f:
            lines = f.read().splitlines()
        kept, results = [], 0
        for line in lines:
            if json.loads(line).get("type") == "result":
                results += 1
                if results > 40:
                    continue
            kept.append(line)
        with tempfile.TemporaryDirectory() as tmp:
            short = os.path.join(tmp, "short.jsonl")
            with open(short, "w", encoding="utf-8") as f:
                f.write("\n".join(kept) + "\n")
            argv = ("--state", short, "--compare-state", T0_SAMPLE_B, "--reference", T0_REF, "--match", "targets")
            md, _ = run_main(*argv, "--report-format", "markdown", "--no-mdcat")
            js, _ = run_main(*argv, "--report-format", "json")
        run = json.loads(js)["runs"][0]
        self.assertEqual(run["comparison"]["common_requests"], 40)
        item = next(t for t in run["depth_trends"] if t["label"] == "same targets")
        self.assertEqual(item["this"]["n"], item["baseline"]["n"])  # the common ones: this run has only those
        self.assertLess(item["this"]["n"], 58)
        self.assertIn("baseline: ", md)
        self.assertIn("same targets vs depth: no trend (%s pt per 32k, p = %.2f), 40 main requests"
                      % ("%+.1f" % item["this"]["slope"], item["this"]["p"]), md)
        self.assertEqual(item["differs"]["n"], 40)


class StatsListsTests(unittest.TestCase):
    def test_the_notes_are_built_from_lists_of_the_requests(self):
        def req(i, **kw):
            return dict({"id": "R%03d_main_e0_t%03d" % (i, i), "eval_result": "PASS", "ttft_ms": 1000,
                         "total_ms": 5000, "tokens": 100}, **kw)
        results = [req(1, ttft_ms=120000, native_ttft_ms=500),
                   req(2, gaps={"max_ms": 9000.0, "p50_ms": 20.0}),
                   req(3, tokens=9000, recorded_output_tokens=1000),
                   req(4, tokens=2100, recorded_output_tokens=400),
                   req(5)]
        s = compare.stats(results)
        self.assertEqual(s["paused"], [{"id": results[0]["id"], "ttft_ms": 120000, "native_ttft_ms": 500,
                                        "paused_ms": 119500}])
        self.assertEqual(s["stalled"], [{"id": results[1]["id"], "max_gap_ms": 9000.0}])
        self.assertEqual([(o["id"], o["tokens"], o["recorded"]) for o in s["long_answers"]],
                         [(results[2]["id"], 9000, 1000), (results[3]["id"], 2100, 400)])
        self.assertIn("R003 ×9 (9,000 vs 1,000), R004 ×5 (2,100 vs 400)", s["long_answers_note"])
        self.assertIn("1 request excluded", s["paused_note"])
        self.assertIn("R002 (9.0 s)", s["stalled_note"])
        quiet = compare.stats([req(5)])
        self.assertEqual((quiet["paused"], quiet["stalled"], quiet["long_answers"]), ([], [], []))
        self.assertIsNone(quiet["long_answers_note"])


class WarningsTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(lambda: report.configure("tui", io.StringIO()))

    def test_judging_warnings_are_the_stderr_lines(self):
        base = os.path.join(ROOT, "fixtures/samples/splash-1.6.0-m1_MBP-M2Max-64GB_unsloth-Qwen3.8-27B-GGUF-Q4_0_"
                                  "coding-large_t0.6_20261107-212934.jsonl.gz")
        argv = ("--state", SAMPLE, "--compare-state", base, "--reference", T0_REF, "--match", "targets",
                "--report-format", "json")
        out, err = run_main(*argv)
        run = json.loads(out)["runs"][0]
        lines = [x[len("warning: "):] for x in err.splitlines()]
        self.assertEqual(len(lines), 2)
        self.assertEqual(run["warnings"], lines[:1])
        self.assertEqual(run["comparison"]["baseline"]["warnings"], lines[1:])
        self.assertIn("temperature 0.6", run["warnings"][0])
        self.assertTrue(all(x.startswith("--match targets:") for x in lines))

    def test_without_a_reference_the_lists_are_empty(self):
        out, err = run_main("--state", SAMPLE, "--compare-state", BASE_REF, "--report-format", "json")
        self.assertEqual(err, "")
        run = json.loads(out)["runs"][0]
        self.assertEqual(run["warnings"], [])
        self.assertEqual(run["comparison"]["baseline"]["warnings"], [])
        self.assertIsNone(run["summary"]["reference_shares"])


if __name__ == "__main__":
    unittest.main()
