"""--report-format json and --export-cases CSV output tests.

    python3 -m unittest tests.test_json_report
"""

import contextlib
import csv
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
import isolation  # noqa: E402,F401 sys.path and isolation first
from test_replay import synthetic_fixture, write_fixture  # noqa: E402 needs sys.path set above
from test_report import TTY, run_main, write_state  # noqa: E402 needs sys.path set above
from test_state import SplashLike, behaviour  # noqa: E402 needs sys.path set above

import replay_bench  # noqa: E402 needs sys.path set above
from bench import (  # noqa: E402 needs sys.path set above
    compare,
    export,
    perf,
    report,
    resume,
    state,
    utils,
)
from bench import fmt as F  # noqa: E402 needs sys.path set above
from bench import results as R  # noqa: E402 needs sys.path set above

SAMPLE = os.path.join(
    ROOT,
    "fixtures/samples/"
    "splash-1.6.0-m1_MBP-M2Max-64GB_unsloth-Qwen3.8-27B-GGUF-UD-Q4_K_M_coding-large_t0.6_20261107-222306.jsonl",
)
BASE_REF = os.path.join(
    ROOT,
    "fixtures/refs/"
    "llamacpp-b12117_MBP-M2Max-64GB_unsloth-Qwen3.8-27B-GGUF-Q8_0_coding-large_t0.6_20261108-161443.jsonl",
)
T0_REF = os.path.join(
    ROOT,
    "fixtures/refs/"
    "splash-37c550ac_MBP-M2Max-64GB_unsloth-Qwen3.8-27B-GGUF-UD-Q8_K_XL_coding-large_t0_20261110-101551.jsonl",
)
T0_SAMPLE = os.path.join(
    ROOT,
    "fixtures/samples/"
    "splash-37c550ac_MBP-M2Max-64GB_unsloth-Qwen3.8-27B-GGUF-UD-Q4_K_M_coding-large_t0_20261110-124535.jsonl",
)
T0_SAMPLE_B = os.path.join(
    ROOT,
    "fixtures/samples/"
    "splash-37c550ac_MBP-M2Max-64GB_unsloth-Qwen3.8-27B-GGUF-Q4_0_coding-large_t0_20261110-135011.jsonl",
)


def run_code(*argv):
    """Return ``(stdout, stderr, exit_code)`` from ``replay_bench.main(argv)``."""
    out, err, code = io.StringIO(), io.StringIO(), 0
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            replay_bench.main(list(argv))
        except SystemExit as e:
            code = e.code or 0
    return out.getvalue(), err.getvalue(), code


def _md_metrics_deltas(md_text):
    """Parse ``### Metrics`` markdown table into ``{metric_name: delta_cell_text}``."""
    in_metrics = False
    deltas = {}
    for line in md_text.splitlines():
        if line.strip() == "### Metrics":
            in_metrics = True
            continue
        if in_metrics and line.startswith("### "):
            break
        if not in_metrics or not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) == 4 and cells[0] != "Metric" and not set(cells[0]) <= {"-"}:
            deltas[cells[0]] = cells[3]
    return deltas


class JsonReportSampleTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(lambda: report.configure("tui", io.StringIO()))

    def test_shipped_sample_json_structure_and_metrics_match_compare_stats(self):
        out, err = run_main("--state", SAMPLE, "--report-format", "json")
        self.assertEqual(err, "")
        self.assertTrue(out.endswith("\n"))
        doc = json.loads(out)
        self.assertEqual(doc["format"], 1)
        self.assertEqual(doc["tool"]["name"], "replay-bench")
        self.assertIn("version", doc["tool"])
        self.assertIn("git_commit", doc["tool"])
        self.assertNotIn("comparison", doc)
        self.assertEqual(len(doc["runs"]), 1)

        run = doc["runs"][0]
        self.assertEqual(set(run), {"run", "summary", "by_context", "append", "cases", "comparison"})
        self.assertIsNone(run["comparison"])
        meta = run["run"]
        self.assertEqual(meta["suite"], "coding")
        self.assertEqual(meta["preset"], "large")
        self.assertEqual(meta["state_file"], os.path.basename(SAMPLE))
        self.assertFalse(meta["interrupted"])
        for forbidden in ("endpoint", "backend", "argv"):
            self.assertNotIn(forbidden, meta)

        raw, targets = state.load_state(SAMPLE)
        res_list = list(raw[targets[0]["key"]].values())
        self.assertEqual(run["summary"]["metrics"], compare.stats(res_list))
        self.assertNotIn("pwf", run["summary"]["totals"])
        expected_totals = {k: v for k, v in R.run_totals(res_list).items() if k != "pwf"}
        self.assertEqual(run["summary"]["totals"], expected_totals)
        self.assertEqual(run["summary"]["requests"], len(res_list))
        self.assertEqual(sum(run["summary"]["verdicts"].values()), len(res_list))
        self.assertEqual(run["by_context"], R.breakdown_data(res_list))

        expected_append = [
            {k: r[k] for k in ("bucket", "requests", "sum_new", "ttft_s", "tps")}
            for r in perf.append_rows([(meta["model"], res_list)])
        ]
        self.assertEqual(run["append"], expected_append)
        self.assertEqual(len(run["cases"]), len(res_list))
        for c in run["cases"]:
            for omitted in ("content", "text", "tool_calls", "usage", "timings", "metrics"):
                self.assertNotIn(omitted, c)

    def test_json_matches_markdown_spot_checks(self):
        json_out, err = run_main("--state", SAMPLE, "--report-format", "json")
        self.assertEqual(err, "")
        md_out, err = run_main("--state", SAMPLE, "--report-format", "markdown", "--no-mdcat")
        self.assertEqual(err, "")
        doc = json.loads(json_out)
        run = doc["runs"][0]
        s = run["summary"]
        m = s["metrics"]

        self.assertIn(F.secs(m["wall_s"]), md_out)
        self.assertIn("%s / %s" % (F.secs(m["ttft_p50"]), F.secs(m["ttft_p90"])), md_out)
        self.assertIn(F.flt(m["client_tps"], ".1f"), md_out)
        self.assertIn(F.flt(m["native_dec_p50"], ".1f"), md_out)
        self.assertIn(F.pct(m["cache"], ".1f"), md_out)
        v = s["verdicts"]
        self.assertIn("%d PASS · %d WARN · %d FAIL · %d SKIP" % (v["PASS"], v["WARN"], v["FAIL"], v["SKIP"]), md_out)
        self.assertIn("in line with reference models %d/%d (%d%%)" % (
            s["in_line"]["k"], s["in_line"]["n"], round(s["in_line"]["pct"])
        ), md_out)

    def test_compare_state_json_deltas_match_markdown_table(self):
        out, err = run_main("--state", SAMPLE, "--compare-state", BASE_REF, "--report-format", "json")
        self.assertEqual(err, "")
        md_out, md_err = run_main("--state", SAMPLE, "--compare-state", BASE_REF, "--report-format", "markdown",
                                  "--no-mdcat")
        self.assertEqual(md_err, "")
        doc = json.loads(out)
        self.assertNotIn("comparison", doc)
        cmp_obj = doc["runs"][0]["comparison"]
        self.assertIsNotNone(cmp_obj)
        self.assertEqual(cmp_obj["common_requests"], 58)
        self.assertEqual(cmp_obj["baseline_requests"], 58)
        self.assertEqual(cmp_obj["run_requests"], 58)
        self.assertEqual(cmp_obj["baseline"]["run"]["state_file"], os.path.basename(BASE_REF))

        raw_t, t_targets = state.load_state(SAMPLE)
        raw_b, b_targets = state.load_state(BASE_REF)
        t_res = raw_t[t_targets[0]["key"]]
        b_res = raw_b[b_targets[0]["key"]]
        ids = [cid for cid in t_res if cid in b_res]
        t_common = [t_res[cid] for cid in ids]
        b_common = [b_res[cid] for cid in ids]
        self.assertEqual(cmp_obj["this"]["summary"]["metrics"], compare.stats(t_common))
        self.assertEqual(cmp_obj["baseline"]["summary"]["metrics"], compare.stats(b_common))
        expected_changes = [
            {"id": cid, "baseline": bv, "verdict": v}
            for cid, bv, v in R.verdict_changes(t_common, b_common)
        ]
        self.assertEqual(cmp_obj["verdict_changes"], expected_changes)

        md_deltas = _md_metrics_deltas(md_out)
        deltas = cmp_obj["deltas"]

        pass_d = deltas["pass_pct"]
        self.assertFalse(pass_d["significant"])
        self.assertEqual("*%+.1f pt*" % pass_d["pt"], md_deltas["PASS %"])

        ttft_d = deltas["ttft_p50"]
        self.assertTrue(ttft_d["significant"])
        self.assertEqual(
            "**%+.1f%%\\*** (%+d..%+d)" % (
                ttft_d["pct"], round(ttft_d["ci_pct"][0]), round(ttft_d["ci_pct"][1])
            ),
            md_deltas["TTFT p50 / p90"],
        )

        edit_d = deltas["edit_ok_pct"]
        self.assertEqual("*%+.1f pt*" % (0.0 if abs(edit_d["pt"]) < 0.05 else edit_d["pt"]),
                         md_deltas["Edits that match seen text %"])

    def test_reference_and_compare_state_json_match_markdown(self):
        out, err = run_main(
            "--state", T0_SAMPLE, "--compare-state", T0_SAMPLE_B,
            "--reference", T0_REF, "--match", "targets", "--report-format", "json",
        )
        self.assertEqual(err, "")
        md_out, md_err = run_main(
            "--state", T0_SAMPLE, "--compare-state", T0_SAMPLE_B,
            "--reference", T0_REF, "--match", "targets", "--report-format", "markdown", "--no-mdcat",
        )
        self.assertEqual(md_err, "")
        doc = json.loads(out)
        run = doc["runs"][0]
        self.assertIsNotNone(run["summary"]["reference"])
        self.assertEqual(run["summary"]["reference"]["turns"], 58)
        self.assertIsNotNone(run["by_context"][0]["ref"])
        self.assertTrue(run["cases"][0]["ref"]["ok"])

        md_deltas = _md_metrics_deltas(md_out)
        ref_deltas = run["comparison"]["deltas"]["reference"]
        targets_d = ref_deltas["targets"]
        self.assertTrue(targets_d["significant"])
        self.assertEqual("**%+.1f pt\\***" % targets_d["pt"], md_deltas["Same targets %"])
        self.assertEqual("*%+.2f*" % ref_deltas["sim"]["diff"], md_deltas["Args similarity"])


class JsonAndCsvEdgeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(lambda: report.configure("tui", io.StringIO()))

    def test_two_endpoints_with_compare_state_and_empty_comparison(self):
        fx = write_fixture(synthetic_fixture(), self.tmp.name)
        base_path = os.path.join(self.tmp.name, "base.jsonl")
        states_dir = os.path.join(self.tmp.name, "states")
        os.makedirs(states_dir)

        with SplashLike(behaviour) as srv1, SplashLike(behaviour) as srv2:
            _, base_err = run_main(
                "--suite", "coding", "--fixture", fx, "--endpoint", srv1.url,
                "--state-file", base_path, "--report-format", "json",
            )
            self.assertIn("R001", base_err)
            with mock.patch.object(replay_bench, "STATES_DIR", states_dir):
                out, err = run_main(
                    "--suite", "coding", "--fixture", fx,
                    "--endpoint", srv1.url, "--endpoint", srv2.url,
                    "--compare-state", base_path, "--report-format", "json",
                )

        self.assertIn("R001", err)
        doc = json.loads(out)
        self.assertNotIn("comparison", doc)
        self.assertEqual(len(doc["runs"]), 2)
        state_files = [r["run"]["state_file"] for r in doc["runs"]]
        self.assertTrue(all(state_files))
        self.assertEqual(len(set(state_files)), 2)
        for run in doc["runs"]:
            self.assertTrue(os.path.isfile(os.path.join(states_dir, run["run"]["state_file"])))
            cmp_obj = run["comparison"]
            self.assertIsNotNone(cmp_obj)
            self.assertEqual(cmp_obj["common_requests"], 10)
            self.assertEqual(cmp_obj["baseline"]["run"]["state_file"], os.path.basename(base_path))

        a = os.path.join(self.tmp.name, "a.jsonl")
        disjoint = os.path.join(self.tmp.name, "disjoint.jsonl")
        write_state(a, "alpha", 40.0, n=3)
        with open(a, encoding="utf-8") as f:
            text = f.read().replace("R000_", "X000_").replace("R001_", "X001_").replace("R002_", "X002_")
        with open(disjoint, "w", encoding="utf-8") as f:
            f.write(text)
        out, err = run_main("--state", a, "--compare-state", disjoint, "--report-format", "json")
        self.assertEqual(err, "")
        doc = json.loads(out)
        self.assertEqual(doc["runs"][0]["comparison"]["common_requests"], 0)
        self.assertEqual(doc["runs"][0]["comparison"]["deltas"], {})
        self.assertEqual(doc["runs"][0]["comparison"]["verdict_changes"], [])

    def test_smoke_state_and_dry_run_json(self):
        smoke_path = os.path.join(self.tmp.name, "smoke.jsonl")
        t = {"key": "h:1::m", "backend": "h:1", "name": "m", "url": "http://h:1/v1/chat/completions", "n_ctx": 8192}
        w = state.StateWriter(smoke_path)
        w.write(state.make_header("smoke", t, request={"temperature": 0.0}, started_at="2026-11-07T10:00:00+00:00"))
        w.write(state.result_record({
            "id": "SC01", "eval_result": "PASS", "fail_reason": "", "text": "feat: add",
            "ttft_ms": 100, "total_ms": 200, "tokens": 5, "prompt_tokens": 20, "cached_tokens": None,
            "native_ttft_ms": None, "native_prefill_tps": None, "native_decode_tps": None,
        }))
        w.write(state.end_record({"SC01": {"eval_result": "PASS"}}))
        w.close()

        out, err = run_main("--state", smoke_path, "--report-format", "json")
        self.assertEqual(err, "")
        doc = json.loads(out)
        case = doc["runs"][0]["cases"][0]
        self.assertIsNone(case["stream"])
        self.assertIsNone(case["kind"])
        self.assertIsNone(case["tool_names"])

        fx = write_fixture(synthetic_fixture(), self.tmp.name)
        out, err = run_main("--suite", "coding", "--dry-run", "--fixture", fx, "--report-format", "json")
        self.assertEqual(err, "warning: fx.json.gz: no sidecar matches its sha256 "
                              f"({utils.file_sha256(fx)[:8]}); grading without expectations\n")
        dry_doc = json.loads(out)
        self.assertEqual(dry_doc["format"], 1)
        self.assertEqual(len(dry_doc["cases"]), 10)
        self.assertEqual(dry_doc["cases"][0]["id"], "R001_main_e0_t000")

    def test_a_fixture_no_sidecar_matches_warns_once_on_stderr_only(self):
        """The `warning:` about a missing sidecar goes to stderr; stdout stays the JSON document."""
        fx = write_fixture(synthetic_fixture(), self.tmp.name, "homegrown.json.gz")
        out, err = run_main("--suite", "coding", "--dry-run", "--fixture", fx, "--report-format", "json")
        warns = [ln for ln in err.splitlines() if ln.startswith("warning:")]
        self.assertEqual(len(warns), 1, err)
        self.assertIn("homegrown.json.gz", warns[0])
        self.assertIn("no sidecar", warns[0])
        doc = json.loads(out)
        self.assertEqual(doc["format"], 1)
        self.assertEqual(len(doc["cases"]), 10)
        self.assertEqual(doc["cases"][0]["id"], "R001_main_e0_t000")
        out, err = run_main("--suite", "coding", "--dry-run", "--fixture", fx, "--report-format", "json")
        self.assertEqual(err, "")  # the same fixture path warns once per process

    # passes-at-base: BASE never warns about a sidecar at all; this guards the suite threaded into --dry-run
    def test_a_judge_dry_run_of_a_suite_less_fixture_warns_nothing(self):
        """--dry-run reads the fixture with the suite the run names, so judge stays silent without a suite key."""
        fx = synthetic_fixture()
        fx.pop("suite", None)
        path = write_fixture(fx, self.tmp.name, "judge-shaped.json.gz")
        out, err = run_main("--suite", "judge", "--dry-run", "--fixture", path, "--report-format", "json")
        self.assertEqual(err, "")
        self.assertEqual(len(json.loads(out)["cases"]), 10)

    # passes-at-base: judge's expectations live in the fixture, so it warns about none
    def test_judge_dry_run_warns_about_no_sidecar_never(self):
        out, err = run_main("--suite", "judge", "--dry-run", "--report-format", "json")
        self.assertNotIn("warning:", err)
        self.assertEqual(json.loads(out)["format"], 1)

    def test_a_reference_run_of_a_sidecar_less_fixture_warns_once(self):
        """--reference reads the fixture's vocabulary too: the missing sidecar is said there, once per fixture."""
        fx = write_fixture(synthetic_fixture(), self.tmp.name, "homegrown.json.gz")
        first = os.path.join(self.tmp.name, "first.jsonl")
        warns = []
        with SplashLike(behaviour) as srv:
            _, err = run_main("--suite", "coding", "--fixture", fx, "--turns", "1-2", "--endpoint", srv.url,
                              "--state-file", first, "--no-mdcat")
            warns += [ln for ln in err.splitlines() if ln.startswith("warning:")]
            _, err = run_main("--suite", "coding", "--fixture", fx, "--turns", "1-2", "--endpoint", srv.url,
                              "--reference", first, "--no-save-state", "--no-mdcat")
            warns += [ln for ln in err.splitlines() if ln.startswith("warning:")]
        self.assertEqual(len(warns), 1, warns)
        self.assertIn("homegrown.json.gz", warns[0])

    # passes-at-base: judge's own expectations, so --reference must not make it miss a sidecar
    def test_a_reference_judge_run_warns_about_no_sidecar_never(self):
        judge = os.path.join(ROOT, "fixtures", "judge.json.gz")
        first = os.path.join(self.tmp.name, "judge_ref.jsonl")
        with SplashLike(behaviour) as srv:
            run_main("--suite", "judge", "--fixture", judge, "--endpoint", srv.url, "--state-file", first,
                     "--no-mdcat", stderr=io.StringIO())
            _, err = run_main("--suite", "judge", "--fixture", judge, "--endpoint", srv.url,
                              "--reference", first, "--no-save-state", "--no-mdcat")
        self.assertNotIn("warning:", err)

    def test_live_mock_run_json_clean_stdout_and_no_ansi(self):
        fx = write_fixture(synthetic_fixture(), self.tmp.name)
        csv_path = os.path.join(self.tmp.name, "nested", "live.csv")
        with SplashLike(behaviour) as srv:
            out, err = run_main(
                "--suite", "coding", "--fixture", fx, "--endpoint", srv.url,
                "--no-save-state", "--report-format", "json", "--export-cases", csv_path, stdout=TTY(),
            )
        doc = json.loads(out)
        self.assertEqual(doc["format"], 1)
        self.assertNotIn("comparison", doc)
        self.assertEqual(len(doc["runs"]), 1)
        self.assertIsNone(doc["runs"][0]["comparison"])
        self.assertEqual(len(doc["runs"][0]["cases"]), 10)
        self.assertIsNone(doc["runs"][0]["run"]["state_file"])
        self.assertIn("R001", err)
        self.assertIn("Splash 1a2b3c4d", err)
        self.assertNotIn("\x1b[", out)
        with open(csv_path, encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 10)
        self.assertEqual(rows[0]["state_file"], "")

    def test_csv_export_concatenable_and_overwrites_existing(self):
        csv_plain = os.path.join(self.tmp.name, "plain.csv")
        csv_ref = os.path.join(self.tmp.name, "ref.csv")
        with open(csv_plain, "w", encoding="utf-8") as f:
            f.write("stale,content\n1,2\n")

        out, err = run_main("--state", T0_SAMPLE, "--export-cases", csv_plain)
        self.assertEqual(err, "")
        self.assertIn("Metrics", out)  # normal tui output still runs when --report-format is default

        _, err = run_main("--state", T0_SAMPLE, "--reference", T0_REF, "--match", "targets", "--export-cases", csv_ref)
        self.assertEqual(err, "")

        with open(csv_plain, encoding="utf-8", newline="") as f:
            plain_reader = csv.DictReader(f)
            plain_rows = list(plain_reader)
        with open(csv_ref, encoding="utf-8", newline="") as f:
            ref_reader = csv.DictReader(f)
            ref_rows = list(ref_reader)

        self.assertEqual(tuple(plain_reader.fieldnames), export.CASES_CSV_FIELDS)
        self.assertEqual(tuple(ref_reader.fieldnames), export.CASES_CSV_FIELDS)
        self.assertEqual(len(plain_rows), 58)
        self.assertEqual(len(ref_rows), 58)
        self.assertEqual(plain_rows[0]["ref_ok"], "")
        self.assertEqual(ref_rows[0]["ref_ok"], "true")
        self.assertIn(ref_rows[0]["ref_targets"], ("true", "false"))
        self.assertEqual(plain_rows[0]["state_file"], os.path.basename(T0_SAMPLE))
        self.assertEqual(plain_rows[0]["model"], "unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M")

    def test_negative_cases_and_sanitization(self):
        a = os.path.join(self.tmp.name, "a.jsonl")
        write_state(a, "alpha", 40.0, n=2)
        for fmt in ("chat", "chat-compact"):
            _, err, code = run_code("--state", a, "--compare-state", a, "--report-format", fmt)
            self.assertEqual(code, 2)
            self.assertIn("--compare-state is not supported with --report-format %s" % fmt, err)

        out, err, code = run_code("--state", a, "--report-format", "json", "--export-cases", self.tmp.name)
        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("error: cannot write CSV", err)

        self.assertIn("export_cases", resume.RESUME_PRESENTATION)
        sanitized = state.sanitize_argv(
            ["--export-cases", "/Users/standard.analyst/out/cases.csv", "--export-cases=/tmp/x.csv"],
            cwd=self.tmp.name,
        )
        self.assertEqual(sanitized, ["--export-cases", "cases.csv", "--export-cases=x.csv"])

    def test_case_record_and_summary_metrics_include_ttfa_and_gaps(self):
        gaps = {"n": 20, "p50_ms": 30, "p99_ms": 200, "max_ms": 250, "over_1s": 0}
        r = {
            "id": "R001_main_e0_t000", "stream": "main", "kind": "turn", "eval_result": "PASS",
            "ttft_ms": 100, "ttfa_ms": 900, "total_ms": 2000, "prompt_tokens": 100, "cached_tokens": 0,
            "tokens": 20, "gaps": gaps,
        }
        rec = export.case_record(r)
        self.assertEqual(rec["ttfa_ms"], 900)
        self.assertEqual(rec["gaps"], gaps)
        self.assertIsNone(rec["reasoning_tokens"])
        self.assertIsNone(rec["recorded_output_tokens"])
        summary = export.summary_data([r])
        self.assertEqual(summary["metrics"]["ttfa_p50"], 0.9)
        self.assertTrue(summary["metrics"]["ttfa_differs"])
        self.assertEqual(summary["metrics"]["gap_p50_ms"], 30.0)
        self.assertEqual(summary["metrics"]["gap_p99_ms"], 200.0)
        self.assertEqual(summary["metrics"]["gap_max_ms"], 250)
        self.assertEqual(summary["metrics"]["gap_over_1s_reqs"], 0)
        self.assertIsNone(summary["metrics"]["stalled_note"])

        old_rec = export.case_record({"id": "R002", "eval_result": "PASS", "ttft_ms": 100, "total_ms": 200})
        self.assertIsNone(old_rec["ttfa_ms"])
        self.assertIsNone(old_rec["gaps"])

    def test_case_record_and_summary_include_reasoning_and_recorded_output(self):
        out, err = run_main("--state", T0_SAMPLE, "--report-format", "json")
        self.assertEqual(err, "")
        doc = json.loads(out)
        run = doc["runs"][0]
        first_case = run["cases"][0]
        self.assertIn("reasoning_tokens", first_case)
        self.assertIn("recorded_output_tokens", first_case)
        self.assertIsNotNone(first_case["reasoning_tokens"])
        self.assertIsNotNone(first_case["recorded_output_tokens"])

        metrics = run["summary"]["metrics"]
        for key in ("output_vs_recorded", "reasoning_share_pct", "reasoning_share_est",
                    "reasoning_tok_p50", "reasoning_tok_p90", "cut_by_thinking", "long_answers_note"):
            self.assertIn(key, metrics)
        self.assertIsNotNone(metrics["output_vs_recorded"])
        self.assertIsNotNone(metrics["reasoning_share_pct"])

        no_think = export.summary_data([{"id": "R001", "eval_result": "PASS", "tokens": 50, "prompt_tokens": 100}])
        self.assertEqual(no_think["metrics"]["reasoning_share_pct"], 0.0)
        self.assertEqual(no_think["metrics"]["reasoning_tok_p50"], 0.0)
        self.assertEqual(no_think["metrics"]["reasoning_tok_p90"], 0.0)
        empty_sum = export.summary_data([])
        self.assertIsNone(empty_sum["metrics"]["reasoning_share_pct"])
        self.assertIsNone(empty_sum["metrics"]["reasoning_tok_p50"])
        self.assertIsNone(empty_sum["metrics"]["reasoning_tok_p90"])
        self.assertFalse(metrics["reasoning_share_est"])
        self.assertIn("reasoning_share_pct", run["by_context"][0])
        self.assertIn("reasoning_share_est", run["by_context"][0])

    def test_json_includes_accepted_tool_and_on_target(self):
        out, err = run_main("--state", SAMPLE, "--compare-state", BASE_REF, "--report-format", "json")
        self.assertEqual(err, "")
        doc = json.loads(out)
        run = doc["runs"][0]
        s = run["summary"]
        self.assertIsNotNone(s["accepted_tool"])
        self.assertIsNotNone(s["on_target"])
        self.assertGreater(s["on_target"]["n"], 0)
        self.assertIn("accepted_tool", run["by_context"][0])
        self.assertIn("on_target", run["by_context"][0])
        self.assertIn("accepted_tool", run["cases"][0])
        self.assertIn("on_target", run["cases"][0])
        # BASE_REF is a reference run -> leave-one-out clears its accepted_tool and on_target
        base_sum = run["comparison"]["baseline"]["summary"]
        self.assertIsNone(base_sum["accepted_tool"])
        self.assertIsNone(base_sum["on_target"])
        self.assertIn("accepted_tool_pct", run["comparison"]["deltas"])
        self.assertIn("on_target_pct", run["comparison"]["deltas"])


if __name__ == "__main__":
    unittest.main()
