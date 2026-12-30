"""Tests for compaction fact extraction, scoring, sidecar determinism, and reporting."""

import ast
import contextlib
import io
import os
import re
import shutil
import sys
import tempfile
import unittest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import build_checks  # noqa: E402 needs sys.path set above
import isolation  # noqa: E402,F401 needs sys.path set above; side effects only

from bench import compare, export, report, state, utils  # noqa: E402 needs sys.path set above
from bench import results as R  # noqa: E402 needs sys.path set above
from bench.cases import compaction, grading, replay  # noqa: E402 needs sys.path set above
from bench.chat import ChatTranscript  # noqa: E402 needs sys.path set above

ANSI = re.compile(r"\x1b\[[0-9;]*m")
HEADINGS = ["Goal", "Constraints & Preferences", "Progress", "Key Decisions", "Critical Context", "Next Steps"]


def _compaction_body(extra=""):
    parts = ["## %s\n- %s detail line %s.\n" % (h, h, "word " * 35) for h in HEADINGS]
    return "\n".join(parts) + ("\n" + extra if extra else "")


class ExtractionTests(unittest.TestCase):
    def test_extracts_all_kinds_and_normalizes(self):
        text = (
            "Task P12.13 in F428 (D-014): updated /Users/standard.analyst/Code/Repo/src/App.cs, "
            "Options/{Foo,Bar}.cs, and /tmp/out.log on branch feature/census (commit e8a3b6714, 66018df0b HEAD). "
            "Ran scripts/check.sh, make tier1, dotnet test: 25/25 pass, 14 tests, 3 auto-wrong."
        )
        facts = compaction.extract_facts(text, cwd="/Users/standard.analyst/Code/Repo")
        self.assertIn(("path", "src/app.cs"), facts)
        self.assertIn(("path", "options/foo.cs"), facts)
        self.assertIn(("path", "options/bar.cs"), facts)
        self.assertIn(("path", "/tmp/out.log"), facts)
        self.assertIn(("id", "P12.13"), facts)
        self.assertIn(("id", "F-428"), facts)
        self.assertIn(("id", "D-014"), facts)
        self.assertIn(("commit", "e8a3b6714"), facts)
        self.assertIn(("commit", "66018df0b"), facts)
        self.assertIn(("cmd", "scripts/check.sh"), facts)
        self.assertIn(("cmd", "make tier1"), facts)
        self.assertIn(("cmd", "dotnet test"), facts)
        self.assertIn(("branch", "feature/census"), facts)
        self.assertIn(("count", "25/25"), facts)
        self.assertIn(("count", "14 test"), facts)
        self.assertIn(("count", "3 auto-wrong"), facts)
        # Script path captured as cmd is not duplicated as path.
        self.assertNotIn(("path", "scripts/check.sh"), facts)

    def test_drops_root_level_paths_and_default_branches(self):
        text = (
            "Check /nonexistent.jsonl and /tmp/keep.jsonl on branch main, branch master, "
            "and branch release/v2."
        )
        facts = compaction.extract_facts(text)
        self.assertNotIn(("path", "/nonexistent.jsonl"), facts)
        self.assertIn(("path", "/tmp/keep.jsonl"), facts)
        self.assertNotIn(("branch", "main"), facts)
        self.assertNotIn(("branch", "master"), facts)
        self.assertIn(("branch", "release/v2"), facts)

    def test_excludes_prose_numbers_urls_versions_and_properties(self):
        text = (
            "Version 1.2.3 beta saw 42 lines, 5 tokens, 100% pass, 2% milk, and 2026-11-26 build "
            "on https://example.com/a/b.json. Called FooCli.RunAsync and State.None with <trace.jsonl>, "
            "e.g. SA1201/1202/1203."
        )
        facts = compaction.extract_facts(text)
        self.assertEqual(facts, set())

    def test_generic_fact_present_matching(self):
        summary = "Debug autoWrong=57, batch auto wrong: 74, metric_rate: 88.8%, 25/25 green, 44 pairs."
        sl = summary.lower()
        sf = compaction.extract_facts(summary)
        sp = compaction.extract_paths(summary)
        self.assertTrue(compaction.fact_present("count", "57 auto-wrong", sf, sp, sl))
        self.assertTrue(compaction.fact_present("count", "74 auto-wrong", sf, sp, sl))
        self.assertTrue(compaction.fact_present("count", "44 pair", sf, sp, sl))
        self.assertTrue(compaction.fact_present("count", "25/25", sf, sp, sl))
        self.assertTrue(compaction.fact_present("count", "metric_rate=88.8%", sf, sp, sl))
        # Boundary guards: P12.13 must not match "13 widget", and 125/250 must not match "25/25".
        other = "See P12.13 widget and 125/250."
        ol = other.lower()
        of = compaction.extract_facts(other)
        op = compaction.extract_paths(other)
        self.assertFalse(compaction.fact_present("count", "13 widget", of, op, ol))
        self.assertFalse(compaction.fact_present("count", "25/25", of, op, ol))

    def test_compaction_module_has_no_grading_or_replay_imports(self):
        with open(compaction.__file__, encoding="utf-8") as f:
            tree = ast.parse(f.read(), filename=compaction.__file__)
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    imported.add(node.module)
                imported.update(alias.name for alias in node.names)
        # only the stdlib and the shared low-level helpers of bench/utils.py, never grading or replay
        self.assertEqual(imported, {"re", "utils", "normalize_target_path"})
        self.assertFalse(hasattr(compaction, "build_compaction_facts"))


class ScoringAndGradingTests(unittest.TestCase):
    def _case(self, n_facts=10, prompt=None):
        if prompt is None:
            prompt = "See " + " ".join("src/f%d.py" % i for i in range(10)) + " and P12.1."
        facts = [{"kind": "path", "value": "src/f%d.py" % i, "weight": 1} for i in range(n_facts)]
        entry = {
            "label": "main/c0", "stream": "main", "epoch": 0, "kind": "compaction", "turn": None,
            "messages": [0], "tools": [], "params": {},
            "recorded_answer": {"content": _compaction_body()},
        }
        fx = {
            "turns": [entry],
            "messages": [{"role": "user", "content": prompt}],
            "checks": {"compaction": {"headings": HEADINGS, "min_headings": 4, "facts": facts}},
        }
        return replay.make_case(fx, 1, entry), fx

    def test_missing_three_facts_and_thresholds(self):
        case, _ = self._case(10)
        # 8/10 -> PASS
        m_pass = {"content": _compaction_body(" ".join("src/f%d.py" % i for i in range(8))), "tool_calls": []}
        v_pass, _ = grading.grade(case, m_pass)
        self.assertEqual(v_pass, "PASS")
        self.assertEqual(m_pass["compaction"]["found"], 8)
        self.assertEqual(m_pass["compaction"]["missing"], ["src/f8.py", "src/f9.py"])

        # 6/10 -> WARN (<70%), 4 missing (and test 7/10 missing 3 -> PASS)
        m_seven = {"content": _compaction_body(" ".join("src/f%d.py" % i for i in range(7))), "tool_calls": []}
        v_seven, _ = grading.grade(case, m_seven)
        self.assertEqual(v_seven, "PASS")
        self.assertEqual(m_seven["compaction"]["missing"], ["src/f7.py", "src/f8.py", "src/f9.py"])

        m_warn = {"content": _compaction_body(" ".join("src/f%d.py" % i for i in range(6))), "tool_calls": []}
        v_warn, r_warn = grading.grade(case, m_warn)
        self.assertEqual(v_warn, "WARN")
        self.assertEqual([n["code"] for n in m_warn["notes"]], ["compaction_facts"])
        self.assertIn("6/10 facts, 0 invented", r_warn)

        # 2/10 -> FAIL (<30%)
        m_fail = {"content": _compaction_body(" ".join("src/f%d.py" % i for i in range(2))), "tool_calls": []}
        v_fail, r_fail = grading.grade(case, m_fail)
        self.assertEqual(v_fail, "FAIL")
        self.assertEqual([n["code"] for n in m_fail["notes"]], ["compaction_facts_low"])
        self.assertIn("2/10 facts (<30%)", r_fail)

    def test_invented_path_triggers_warn_and_caps_examples_at_five(self):
        case, _ = self._case(4)
        extra = " ".join("src/f%d.py" % i for i in range(4)) + " " + " ".join(
            "hallucinated/g%d.py" % i for i in range(6)
        )
        m = {"content": _compaction_body(extra), "tool_calls": []}
        v, reason = grading.grade(case, m)
        self.assertEqual(v, "WARN")
        self.assertEqual([n["code"] for n in m["notes"]], ["compaction_facts"])
        self.assertEqual(len(m["compaction"]["invented"]), 6)
        self.assertIn("4/4 facts, 6 invented", reason)
        self.assertIn("(+1 more)", reason)
        self.assertNotIn("hallucinated/g5.py", reason)

    def test_tool_call_arguments_and_reasoning_count_in_haystack(self):
        facts = [{"kind": "path", "value": "src/in_tool.py", "weight": 1}]
        entry = {
            "label": "main/c0", "stream": "main", "epoch": 0, "kind": "compaction", "turn": None,
            "messages": [0, 1], "tools": [], "params": {},
            "recorded_answer": {"content": _compaction_body()},
        }
        fx = {
            "turns": [entry],
            "messages": [
                {"role": "user", "content": "Investigate the bug."},
                {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": "Check Services/FromReasoning.cs too.",
                    "tool_calls": [
                        {"function": {"name": "read", "arguments": '{"path": "src/in_tool.py"}'}},
                    ],
                },
            ],
            "checks": {"compaction": {"headings": HEADINGS, "min_headings": 4, "facts": facts}},
        }
        case = replay.make_case(fx, 1, entry)
        m = {
            "content": _compaction_body("Checked src/in_tool.py, Services/FromReasoning.cs, and src/ghost.py."),
            "tool_calls": [],
        }
        v, reason = grading.grade(case, m)
        self.assertEqual(v, "WARN")
        self.assertEqual([n["code"] for n in m["notes"]], ["compaction_facts"])
        self.assertEqual(m["compaction"]["invented"], ["src/ghost.py"])
        self.assertIn("1/1 facts, 1 invented (src/ghost.py)", reason)

    def test_non_compaction_runs_never_build_compaction_haystack(self):
        entry = {
            "label": "main/e0", "stream": "main", "epoch": 0, "kind": "turn", "turn": 1,
            "messages": [0], "tools": [], "params": {}, "recorded_answer": {"tool_calls": []},
        }
        fx = {"turns": [entry], "messages": [{"role": "user", "content": "hi"}], "checks": {}}
        case = replay.make_case(fx, 1, entry)
        grading.grade(case, {"content": "ok", "tool_calls": []})
        self.assertNotIn("_compaction_haystack", fx)


class SidecarAndRealFixtureTests(unittest.TestCase):
    def test_build_checks_reproduces_committed_sidecar_byte_identically(self):
        committed_path = os.path.join(ROOT, "fixtures", "conv-3.checks.json")
        with open(committed_path, "rb") as f:
            committed = f.read()
        with tempfile.TemporaryDirectory() as d:
            tmp_checks = os.path.join(d, "conv-3.checks.json")
            with open(tmp_checks, "wb") as f:
                f.write(committed)
            rc = build_checks.main(["--fixture", "conv-3", "--checks", tmp_checks])
            self.assertEqual(rc, 0)
            with open(tmp_checks, "rb") as f:
                rebuilt = f.read()
        self.assertEqual(rebuilt, committed)

    def test_build_checks_report_survives_an_ascii_console(self):
        committed_path = os.path.join(ROOT, "fixtures", "conv-3.checks.json")
        with tempfile.TemporaryDirectory() as d:
            tmp_checks = os.path.join(d, "conv-3.checks.json")
            shutil.copy(committed_path, tmp_checks)
            out = io.TextIOWrapper(io.BytesIO(), encoding="ascii")
            err = io.TextIOWrapper(io.BytesIO(), encoding="ascii")
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                rc = build_checks.main(["--fixture", "conv-3", "--checks", tmp_checks])
        self.assertEqual(rc, 0)

    def test_build_compaction_facts_in_build_checks_filters_junk_and_requires_ref_agreement_for_counts(self):
        fx = {
            "turns": [{
                "label": "main/c0", "stream": "main", "epoch": 0, "kind": "compaction", "turn": None,
                "messages": [], "tools": [], "params": {},
                "recorded_answer": {
                    "content": "Updated src/app.py on branch main; /nonexistent.jsonl; 12 tests; 3 quirks.",
                },
            }],
            "messages": [],
        }
        cid = replay.case_id(1, fx["turns"][0])
        refs = [
            [{"results": {cid: {"eval_result": "PASS", "content": "Updated src/app.py; 12 tests; 3 quirks."}}}],
            [{"results": {cid: {"eval_result": "PASS", "content": "Updated src/app.py; 12 tests."}}}],
        ]
        built = {(f["kind"], f["value"]) for f in build_checks.build_compaction_facts(fx, refs)}
        self.assertIn(("path", "src/app.py"), built)
        self.assertIn(("count", "12 test"), built)
        self.assertNotIn(("count", "3 quirk"), built)
        self.assertNotIn(("path", "/nonexistent.jsonl"), built)
        self.assertNotIn(("branch", "main"), built)

    def test_recorded_compaction_scores_100_percent_with_zero_invented(self):
        fx = replay.load_fixture(os.path.join(ROOT, "fixtures", "conv-3.json.gz"))
        facts = (fx.get("checks") or {}).get("compaction", {}).get("facts") or []
        vals = {(f["kind"], f["value"]) for f in facts}
        self.assertNotIn(("path", "/nonexistent.jsonl"), vals)
        self.assertNotIn(("branch", "main"), vals)
        comp_pos, comp_entry = next(
            (pos, e) for pos, e in enumerate(fx["turns"], 1) if e.get("kind") == "compaction"
        )
        case = replay.make_case(fx, comp_pos, comp_entry)
        m = {"content": comp_entry["recorded_answer"]["content"], "tool_calls": []}
        v, reason = grading.grade(case, m)
        self.assertEqual((v, reason), ("PASS", ""))
        comp = m["compaction"]
        self.assertGreaterEqual(comp["required"], 20)
        self.assertLessEqual(comp["required"], 60)
        self.assertEqual(comp["found"], comp["required"])
        self.assertEqual(comp["missing"], [])
        self.assertEqual(comp["invented"], [])

    def test_shipped_runs_all_pass_with_zero_invented(self):
        ref_paths = utils.state_files(os.path.join(ROOT, "fixtures", "refs"))
        checked_refs = 0
        for p in ref_paths:
            for b in state.read_blocks(p):
                m = b["results"].get("R157_main_c0")
                if m is not None:
                    checked_refs += 1
                    if "NemoChonk-Nano-95B-A7B-Preview-GGUF-UD-Q8_K_XL_coding-full" in p:
                        # the thinnest shipped summary: no Next Steps heading (a WARN), facts still over the 0.70 line
                        self.assertEqual((m["eval_result"], m["compaction"]["found"]), ("WARN", 41), p)
                        self.assertEqual([n["code"] for n in m["notes"]], ["compaction_heading"], p)
                        self.assertEqual(m["compaction"]["invented"], [], p)
                        continue
                    self.assertGreaterEqual(m["compaction"]["found"] / m["compaction"]["required"], 0.80, p)
                    if "Flash-Next-GGUF-Q8_0_coding-full" in p:
                        # the one shipped run whose summary names two paths the prompt does not hold: a WARN
                        self.assertEqual(m["eval_result"], "WARN", p)
                        self.assertEqual(len(m["compaction"]["invented"]), 2, p)
                        continue
                    self.assertEqual(m["eval_result"], "PASS", p)
                    self.assertEqual(m["compaction"]["invented"], [], p)
        self.assertEqual(checked_refs, 9)

        flint_path = os.path.join(
            ROOT, "fixtures", "samples",
            "splash-1.6.0-m1_MBP-M2Max-64GB_unsloth-flint-GGUF-UD-Q4_K_XL_coding-full_t0.6_20261108-161737.jsonl.gz",
        )
        flint_m = state.read_blocks(flint_path)[0]["results"]["R157_main_c0"]
        self.assertEqual(flint_m["eval_result"], "PASS")
        self.assertEqual(flint_m["compaction"]["found"], 45)
        self.assertEqual(flint_m["compaction"]["required"], 55)
        self.assertEqual(flint_m["compaction"]["invented"], [])


class ReportingTests(unittest.TestCase):
    def _comp_result(self, cid="R157_main_c0", verdict="PASS", found=41, required=48,
                     missing=None, invented=None, reason=""):
        missing = list(missing or [])
        invented = list(invented or [])
        return {
            "id": cid, "stream": "main", "kind": "compaction", "eval_result": verdict,
            "fail_reason": reason, "prompt_tokens": 200000, "tokens": 2000,
            "ttft_ms": 1000, "total_ms": 5000, "content": _compaction_body(),
            "compaction": {"required": required, "found": found, "missing": missing, "invented": invented},
        }

    def test_reason_cell_shows_compaction_counts_on_pass_and_warn(self):
        pass_r = self._comp_result(verdict="PASS", found=41, required=48)
        self.assertEqual(str(R.reason_cell(pass_r)), "compaction: 41/48 facts, 0 invented")
        self.assertEqual(pass_r["eval_result"], "PASS")

        warn_r = self._comp_result(
            verdict="WARN", found=41, required=48, invented=["bad.py"],
            reason="compaction: 41/48 facts, 1 invented (bad.py)",
        )
        self.assertEqual(str(R.reason_cell(warn_r, limit=80)), "compaction: 41/48 facts, 1 invented (bad.py)")

        head_warn = self._comp_result(
            verdict="WARN", found=41, required=48, reason="compaction lacks heading Next Steps",
        )
        self.assertEqual(
            str(R.reason_cell(head_warn, limit=120)),
            "compaction: 41/48 facts, 0 invented; compaction lacks heading Next Steps",
        )

    def test_metrics_table_row_shown_with_compaction_and_omitted_without(self):
        turn = {"id": "R001_main_e0_t000", "stream": "main", "kind": "turn", "eval_result": "PASS",
                "prompt_tokens": 1000, "tokens": 50, "ttft_ms": 100, "total_ms": 500}
        no_comp_md = report.blocks_markdown(compare.client_table(compare.stats([turn]), None, "run", None))
        self.assertNotIn("Compaction facts kept", no_comp_md)

        this_res = [turn, self._comp_result(found=41, required=48)]
        base_res = [turn, self._comp_result(found=36, required=48)]
        s_this = compare.stats(this_res)
        s_base = compare.stats(base_res)
        with_comp_md = report.blocks_markdown(compare.client_table(
            s_this, s_base, "this", "base", this_results=this_res, base_results=base_res,
        ))
        self.assertIn("Compaction facts kept", with_comp_md)
        self.assertIn("41/48 (85%)", with_comp_md)
        self.assertIn("36/48 (75%)", with_comp_md)
        self.assertIn("+10.4 pt", with_comp_md)

    def test_chat_format_shows_missing_and_invented_under_compaction_turn(self):
        tr = ChatTranscript(width=100)
        tr.start_target({"started_at": "2026-11-26T10:00:00Z"})
        r = self._comp_result(
            verdict="WARN", found=46, required=48,
            missing=["P12.7", "base-batch.jsonl"], invented=["services/outputwriters.cs"],
            reason="compaction: 46/48 facts, 1 invented (services/outputwriters.cs)",
        )
        rendered = ANSI.sub("", tr.case(r))
        self.assertIn("missing facts (2): P12.7, base-batch.jsonl", rendered)
        self.assertIn("services/outputwriters.cs", rendered)
        self.assertEqual(rendered.count("46/48 facts"), 1)

        r_pass = self._comp_result(verdict="PASS", found=46, required=48, missing=["P12.7"])
        rendered_pass = ANSI.sub("", tr.case(r_pass))
        self.assertIn("compaction: 46/48 facts, 0 invented", rendered_pass)
        self.assertIn("missing facts (1): P12.7", rendered_pass)

    def test_json_export_includes_compaction_case_and_summary_metrics(self):
        turn = {"id": "R001_main_e0_t000", "stream": "main", "kind": "turn", "eval_result": "PASS",
                "prompt_tokens": 1000, "tokens": 50, "ttft_ms": 100, "total_ms": 500}
        comp_r = self._comp_result(found=41, required=48, missing=["P12.7"], invented=["x.py"])
        rec_turn = export.case_record(turn)
        rec_comp = export.case_record(comp_r)
        self.assertIsNone(rec_turn["compaction"])
        self.assertEqual(rec_comp["compaction"], {
            "required": 48, "found": 41, "missing": ["P12.7"], "invented": ["x.py"],
        })
        summary = export.summary_data([turn, comp_r])
        m = summary["metrics"]
        self.assertEqual(m["compaction_facts_found"], 41)
        self.assertEqual(m["compaction_facts_required"], 48)
        self.assertAlmostEqual(m["compaction_facts_pct"], 100.0 * 41 / 48)
        self.assertEqual(m["compaction_invented"], 1)

        # Delta in comparison_data
        deltas = compare.metric_deltas(
            [turn, comp_r],
            [turn, self._comp_result(found=36, required=48)],
        )
        self.assertAlmostEqual(deltas["compaction_facts_pct"]["pt"], 100.0 * (41 - 36) / 48)


if __name__ == "__main__":
    unittest.main()
