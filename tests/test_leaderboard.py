"""--leaderboard: grouped leaderboard over many state files. Offline only; no real server.

    python3 -m unittest tests.test_leaderboard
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
import isolation  # noqa: E402,F401 sys.path and isolation first
from test_replay import synthetic_fixture, write_fixture  # noqa: E402 needs sys.path set above
from test_report import assert_valid_markdown  # noqa: E402 needs sys.path set above

import replay_bench  # noqa: E402 needs sys.path set above
from bench import fmt, leaderboard, report, state  # noqa: E402 needs sys.path set above
from bench.cases import replay as replay_cases  # noqa: E402 needs sys.path set above

ANSI = fmt.ANSI
T0_REF = (
    "splash-37c550ac_MBP-M2Max-64GB_unsloth-Qwen3.8-27B-GGUF-UD-Q8_K_XL_"
    "coding-large_t0_20261110-101551.jsonl.gz"
)


def run_cli(*argv, term_width=None):
    """Return ``(stdout, stderr, exit_code)`` from ``replay_bench.main(argv)``."""
    out, err, code = io.StringIO(), io.StringIO(), 0
    ctx = (mock.patch.object(report, "term_limit", return_value=term_width)
           if term_width is not None else contextlib.nullcontext())
    with ctx, contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            replay_bench.main(list(argv))
        except SystemExit as e:
            code = e.code or 0
    return out.getvalue(), err.getvalue(), code


def _make_answer(tool_name="read", path="src/app.py"):
    """Return a valid tool-call result payload for synthetic state records."""
    args = {"path": path, "i": "check file"} if tool_name in ("read", "write", "edit") else {"command": "ls", "i": "ls"}
    calls = [{"id": "c1", "type": "function", "function": {"name": tool_name, "arguments": json.dumps(args)}}]
    return {"content": "", "tool_calls": calls, "tool_names": [tool_name], "finish_reason": "tool_calls"}


def _write_synthetic_state(
    path,
    fixture_path,
    model="org/model-a",
    quant=None,
    server_kind="splash",
    server_version="1.6.0-m1",
    suite="coding",
    preset="full",
    selection=None,
    request=None,
    note=None,
    started_at="2026-11-10T10:00:00+00:00",
    cases=None,
    interrupted=False,
):
    """Write a complete or partial JSONL state file against ``fixture_path``."""
    fx = replay_cases.load_fixture(fixture_path)
    entries = [(pos, e) for pos, e in enumerate(fx["turns"], 1)]
    if cases is None:
        cases = [{"pos": pos, "entry": e} for pos, e in entries]

    model_info = {"quant": quant} if quant else None
    target = {
        "backend": "localhost:8080",
        "name": model,
        "url": "http://localhost:8080/v1/chat/completions",
        "n_ctx": 131072,
        "backend_info": {"kind": server_kind, "version": server_version, "build": "x", "details": {}},
        "model_info": model_info,
    }
    header = state.make_header(
        suite,
        target,
        request=request or {"temperature": 0.0, "reasoning_effort": None, "thinking": None, "seed": None},
        fixture_path=fixture_path,
        argv=[],
        selection=selection,
        started_at=started_at,
        preset=preset,
        note=note,
    )
    w = state.StateWriter(path)
    raw = {}
    try:
        w.write(header)
        for item in cases:
            if "pos" in item:
                pos, e = item["pos"], item["entry"]
            else:
                pos, e = item["index"], entries[item["index"] - 1][1]
            cid = replay_cases.case_id(pos, e)
            verdict = item.get("verdict", "PASS")
            ans = item.get("answer") or _make_answer(
                tool_name=item.get("tool", "read"),
                path=item.get("path", "src/app.py"),
            )
            prompt_tok = item.get("prompt_tokens", e.get("recorded_prompt_tokens") or 1000)
            rec = {
                "id": cid,
                "stream": e.get("stream", "main"),
                "epoch": e.get("epoch", 0),
                "kind": e.get("kind", "turn"),
                "prompt_tokens": prompt_tok,
                "cached_tokens": item.get("cached_tokens", int(prompt_tok * 0.8)),
                "tokens": item.get("tokens", 40),
                "ttft_ms": item.get("ttft_ms", 500.0),
                "total_ms": item.get("total_ms", 1500.0),
                "native_decode_tps": item.get("decode_tps", 40.0),
                "native_prefill_tps": item.get("prefill_tps", 200.0),
                "eval_result": verdict,
                "fail_reason": item.get("fail_reason", "empty" if verdict == "FAIL" else ""),
                "matches_recorded": item.get("matches_recorded", True),
                "in_line": item.get("in_line", True),
                **ans,
            }
            if verdict == "FAIL":
                rec.update({"content": "", "tool_calls": [], "tool_names": []})
            if item.get("error"):
                rec["error"] = item["error"]
            raw[cid] = rec
            w.write(state.result_record(rec))
        w.write(state.end_record(raw, interrupted="Ctrl+C" if interrupted else None))
    finally:
        w.close()
    return path


class LeaderboardGroupingAndSorting(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(lambda: report.configure("tui", io.StringIO()))

        dir_a = os.path.join(self.tmp.name, "fix_a")
        dir_b = os.path.join(self.tmp.name, "fix_b")
        os.makedirs(dir_a)
        os.makedirs(dir_b)
        fx_a = synthetic_fixture()
        self.fix_a = write_fixture(fx_a, dir_a, name="conv-a.json.gz")

        fx_b = synthetic_fixture()
        fx_b["turns"][0]["recorded_answer"]["content"] = "fixture b difference"
        self.fix_b = write_fixture(fx_b, dir_b, name="conv-b.json.gz")

    def test_two_fixtures_and_selections_form_separate_tables(self):
        dir_a = os.path.dirname(self.fix_a)
        dir_b = os.path.dirname(self.fix_b)
        # Group 1: fix_a, full (10 requests) — includes conv-3 alias with preset=None to verify normalization
        _write_synthetic_state(
            os.path.join(dir_a, "a1.jsonl"), self.fix_a, model="org/alpha", quant="Q8_0",
            suite="coding", preset="full", selection=None,
        )
        _write_synthetic_state(
            os.path.join(dir_a, "a2.jsonl"), self.fix_a, model="org/beta", quant="Q4_K_M",
            suite="conv-3", preset=None, selection={"max_context": None, "no_subagents": False, "turns": None},
        )
        # Group 2: fix_a, quickstart (5 requests)
        _write_synthetic_state(
            os.path.join(dir_a, "a_qs.jsonl"), self.fix_a, model="org/alpha",
            suite="coding", preset="quickstart",
            cases=[{"index": i} for i in range(1, 6)],
        )
        # Group 3: fix_b, full (10 requests)
        _write_synthetic_state(
            os.path.join(dir_b, "b1.jsonl"), self.fix_b, model="org/gamma",
            suite="coding", preset="full",
        )

        out, err, code = run_cli("--leaderboard", dir_a, dir_b, "--report-format", "markdown")
        self.assertEqual(code, 0, err)
        self.assertEqual(err, "")
        assert_valid_markdown(self, out)
        headings = [ln for ln in out.splitlines() if ln.startswith("## ")]
        self.assertEqual(len(headings), 3, headings)
        self.assertTrue(any("(10 requests, 2 runs)" in h for h in headings), headings)
        self.assertTrue(any("(5 requests, 1 run)" in h for h in headings), headings)
        self.assertTrue(any("(10 requests, 1 run)" in h for h in headings), headings)
        # Identical sampling across runs: no sampling comparability warning
        self.assertNotIn("not comparable", out)
        self.assertIn("org/alpha", out)
        self.assertIn("org/gamma", out)

    def test_different_sampling_in_same_group_warns_and_shows_column(self):
        d = os.path.join(self.tmp.name, "samp")
        os.makedirs(d)
        _write_synthetic_state(
            os.path.join(d, "s0.jsonl"), self.fix_a, model="org/m0",
            request={"temperature": 0.0, "thinking": None, "reasoning_effort": None, "seed": None},
        )
        _write_synthetic_state(
            os.path.join(d, "s1.jsonl"), self.fix_a, model="org/m6",
            request={"temperature": 0.6, "thinking": "off", "reasoning_effort": None, "seed": None},
        )
        out, err, code = run_cli("--leaderboard", d, "--report-format", "markdown")
        self.assertEqual(code, 0, err)
        self.assertIn("Sampling settings differ across runs; agreement figures across sampling settings are not "
                      "comparable.", out)
        self.assertIn("t=0", out)
        self.assertIn("t=0.6 think=off", out)

    def test_sort_orders_and_latest_deduplication(self):
        d = os.path.join(self.tmp.name, "sort")
        os.makedirs(d)
        # Fast model: 1 FAIL, fast decode, slow prefill, high TTFT, older date
        _write_synthetic_state(
            os.path.join(d, "fast_old.jsonl"), self.fix_a, model="org/zeta",
            note="MTP", started_at="2026-11-01T10:00:00+00:00",
            cases=[{"index": i, "verdict": "FAIL" if i == 1 else "PASS", "decode_tps": 90.0,
                    "prefill_tps": 100.0, "ttft_ms": 3000.0} for i in range(1, 11)],
        )
        # Same (model, server, sampling, note) newer date -> --latest should keep this and drop fast_old
        _write_synthetic_state(
            os.path.join(d, "fast_new.jsonl"), self.fix_a, model="org/zeta",
            note="MTP", started_at="2026-11-05T10:00:00+00:00",
            cases=[{"index": i, "verdict": "FAIL" if i == 1 else "PASS", "decode_tps": 95.0,
                    "prefill_tps": 110.0, "ttft_ms": 2500.0} for i in range(1, 11)],
        )
        # Different note -> MUST NOT be collapsed by --latest
        _write_synthetic_state(
            os.path.join(d, "fast_other_note.jsonl"), self.fix_a, model="org/zeta",
            note="DFlash2", started_at="2026-11-02T10:00:00+00:00",
            cases=[{"index": i, "verdict": "PASS", "decode_tps": 30.0,
                    "prefill_tps": 400.0, "ttft_ms": 400.0} for i in range(1, 11)],
        )
        # Clean alpha model: 0 FAIL, slower decode, medium prefill, lowest TTFT, newest date
        _write_synthetic_state(
            os.path.join(d, "alpha.jsonl"), self.fix_a, model="org/alpha",
            started_at="2026-11-09T10:00:00+00:00",
            cases=[{"index": i, "verdict": "PASS", "decode_tps": 50.0,
                    "prefill_tps": 250.0, "ttft_ms": 200.0} for i in range(1, 11)],
        )

        # Default: duplicates preserved (4 rows)
        out_all, _, code = run_cli("--leaderboard", d, "--report-format", "json")
        self.assertEqual(code, 0)
        runs_all = json.loads(out_all)["groups"][0]["runs"]
        self.assertEqual(len(runs_all), 4)

        # --latest collapses only fast_old -> fast_new (3 rows), keeps fast_other_note
        def order_for(sort_key):
            o, e, c = run_cli("--leaderboard", d, "--latest", "--sort", sort_key, "--report-format", "json")
            self.assertEqual(c, 0, e)
            return [(r["run"]["model"], r["run"]["note"]) for r in json.loads(o)["groups"][0]["runs"]]

        self.assertEqual(order_for("quality"), [("org/alpha", None), ("org/zeta", "DFlash2"), ("org/zeta", "MTP")])
        self.assertEqual(order_for("decode"), [("org/zeta", "MTP"), ("org/alpha", None), ("org/zeta", "DFlash2")])
        self.assertEqual(order_for("prefill"), [("org/zeta", "DFlash2"), ("org/alpha", None), ("org/zeta", "MTP")])
        self.assertEqual(order_for("ttft"), [("org/alpha", None), ("org/zeta", "DFlash2"), ("org/zeta", "MTP")])
        self.assertEqual(order_for("date"), [("org/alpha", None), ("org/zeta", "MTP"), ("org/zeta", "DFlash2")])
        self.assertEqual(order_for("model"), [("org/alpha", None), ("org/zeta", "DFlash2"), ("org/zeta", "MTP")])


class HeaderWithoutSelectionMappingGrouping(unittest.TestCase):
    def test_group_key_reads_headers_that_store_no_selection_mapping(self):
        """A header may hold a preset name, a list or nothing at all where the selection mapping belongs (an old
        writer or a hand-edited file); grouping such a run must not crash on that, and must treat it as the plain
        run it is -- the same key as a header whose selection mapping carries no --own-compaction flag."""
        plain = {"suite": "coding", "fixture": {"sha256": "a" * 64},
                 "selection": {"max_context": None, "no_subagents": False, "turns": None}}
        expected = leaderboard.group_key(plain)
        self.assertFalse(state.own_compaction_flag(plain))
        for sel in ("full", ["full"], None):
            header = dict(plain, selection=sel)
            self.assertEqual(leaderboard.group_key(header), expected, sel)


class CaseSuiteTokenCapGrouping(unittest.TestCase):
    def test_canary_runs_of_another_token_cap_form_separate_groups(self):
        """0.2.1 canary runs (4096 cap) and 0.2.2 runs (8192 cap) are not one comparable set; a replay run's key
        carries no cap, and a header that records none groups under None."""
        def canary(cap):
            return {"suite": "canary", "request": {"max_tokens": cap}, "selection": {}}
        self.assertNotEqual(leaderboard.group_key(canary(4096)), leaderboard.group_key(canary(8192)))
        self.assertEqual(leaderboard.group_key(canary(8192)), leaderboard.group_key(canary(8192)))
        self.assertEqual(leaderboard.group_key(canary(8192))[-1], 8192)
        self.assertIsNone(leaderboard.group_key({"suite": "canary", "selection": {}})[-1])
        replay = {"suite": "coding", "request": {"max_tokens": 4096}, "fixture": {"sha256": "a" * 64}}
        self.assertIsNone(leaderboard.group_key(replay)[-1])

    def test_group_heading_names_the_cap(self):
        group = {"suite": "canary", "preset": None, "selection": {}, "common_requests": None, "min_requests": 60,
                 "max_requests": 60, "rows": [{}] * 2, "max_tokens": 8192}
        self.assertIn("canary \u00b7 cap 8192 (60 requests, 2 runs)", leaderboard._group_heading(group))


class LeaderboardCommonAndTies(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(lambda: report.configure("tui", io.StringIO()))
        self.fix = write_fixture(synthetic_fixture(), self.tmp.name)

    def test_partial_run_marked_and_common_uses_mcnemar_ties(self):
        d = os.path.join(self.tmp.name, "runs")
        os.makedirs(d)
        # Complete 10-turn run: 9/10 PASS, 1/10 FAIL
        _write_synthetic_state(
            os.path.join(d, "full.jsonl"), self.fix, model="org/full",
            cases=[{"index": i, "verdict": "FAIL" if i == 10 else "PASS", "in_line": True} for i in range(1, 11)],
        )
        # Interrupted 7-turn run (turns 1..7): 7/7 PASS, 0/7 FAIL -> marked 7* without --common
        _write_synthetic_state(
            os.path.join(d, "part.jsonl"), self.fix, model="org/partial", interrupted=True,
            cases=[{"index": i, "verdict": "PASS", "in_line": True} for i in range(1, 8)],
        )

        out_raw, err, code = run_cli("--leaderboard", d, "--report-format", "markdown")
        self.assertEqual(code, 0, err)
        self.assertIn("7\\*", out_raw)
        self.assertIn("overlap the first run in their tie block", out_raw)
        self.assertIn("interrupted or fewer requests", out_raw)

        # With --common: both restricted to 7 turns, both 0 FAIL, both 100% in_line -> McNemar p=1.0 -> tied 1=
        out_c, err_c, code_c = run_cli("--leaderboard", d, "--common", "--report-format", "json")
        self.assertEqual(code_c, 0, err_c)
        g = json.loads(out_c)["groups"][0]
        self.assertEqual(g["common_requests"], 7)
        self.assertEqual(g["tie_rule"], "mcnemar")
        self.assertEqual([r["summary"]["requests"] for r in g["runs"]], [7, 7])
        self.assertTrue(all(r["tied"] and r["rank"] == 1 and not r["partial"] for r in g["runs"]))

    def test_mcnemar_separates_paired_runs_when_discordant_p_lt_005(self):
        d = os.path.join(self.tmp.name, "mcnemar")
        os.makedirs(d)
        # 10 common requests: A passes all 10, B fails 6 -> discordant (6, 0), McNemar p = 0.03125 < 0.05
        _write_synthetic_state(
            os.path.join(d, "a.jsonl"), self.fix, model="org/strong",
            cases=[{"index": i, "verdict": "PASS"} for i in range(1, 11)],
        )
        _write_synthetic_state(
            os.path.join(d, "b.jsonl"), self.fix, model="org/weak",
            cases=[{"index": i, "verdict": "FAIL" if i <= 6 else "PASS"} for i in range(1, 11)],
        )
        out, err, code = run_cli("--leaderboard", d, "--common", "--report-format", "json")
        self.assertEqual(code, 0, err)
        runs = json.loads(out)["groups"][0]["runs"]
        self.assertEqual([(r["model_label"], r["rank"], r["tied"]) for r in runs],
                         [("org/strong", 1, False), ("org/weak", 2, False)])

    def test_disjoint_common_reports_no_common_requests(self):
        d = os.path.dirname(self.fix)
        _write_synthetic_state(
            os.path.join(d, "r1.jsonl"), self.fix, model="org/first",
            cases=[{"index": i} for i in range(1, 4)],
        )
        _write_synthetic_state(
            os.path.join(d, "r2.jsonl"), self.fix, model="org/second",
            cases=[{"index": i} for i in range(4, 7)],
        )
        out, err, code = run_cli("--leaderboard", d, "--common", "--report-format", "markdown")
        self.assertEqual(code, 0, err)
        self.assertEqual(err, "")
        self.assertIn("no common requests across all 2 runs in this group", out)

    def test_tie_block_compares_against_first_row_no_chaining(self):
        d = os.path.join(self.tmp.name, "tieblock")
        os.makedirs(d)
        # 10 fixture turns (9 non-compaction turns: indices 1..6, 8..10)
        # ref: always read a.py; m1=9/9 (69-100), m2=6/9 (35-88, overlaps m1), m3=3/9 (12-65, overlaps m2 not m1)
        ref_p = _write_synthetic_state(
            os.path.join(d, "ref.jsonl"), self.fix, model="org/ref",
            cases=[{"index": i, "tool": "read", "path": "a.py"} for i in range(1, 11)],
        )
        non_comp = [1, 2, 3, 4, 5, 6, 8, 9, 10]
        for name, match_n in (("m1", 9), ("m2", 6), ("m3", 3)):
            matched = set(non_comp[:match_n])
            _write_synthetic_state(
                os.path.join(d, name + ".jsonl"), self.fix, model="org/" + name,
                cases=[{"index": i, "tool": "read", "path": "a.py" if i in matched else "b.py"}
                       for i in range(1, 11)],
            )
        out, err, code = run_cli(
            "--leaderboard", os.path.join(d, "m1.jsonl"), os.path.join(d, "m2.jsonl"), os.path.join(d, "m3.jsonl"),
            "--reference", ref_p, "--match", "targets", "--report-format", "json",
        )
        self.assertEqual(code, 0, err)
        runs = json.loads(out)["groups"][0]["runs"]
        self.assertEqual(
            [(r["model_label"], r["rank"], r["tied"]) for r in runs],
            [("org/m1", 1, True), ("org/m2", 1, True), ("org/m3", 3, False)],
        )

    def test_reference_run_shown_as_ref_and_unranked(self):
        d = os.path.join(self.tmp.name, "refrow")
        os.makedirs(d)
        ref_p = _write_synthetic_state(
            os.path.join(d, "ref.jsonl"), self.fix, model="org/ref-model",
            cases=[{"index": i, "tool": "read", "path": "a.py"} for i in range(1, 11)],
        )
        _write_synthetic_state(
            os.path.join(d, "cand1.jsonl"), self.fix, model="org/cand-1",
            cases=[{"index": i, "tool": "read", "path": "a.py" if i <= 8 else "b.py"} for i in range(1, 11)],
        )
        _write_synthetic_state(
            os.path.join(d, "cand2.jsonl"), self.fix, model="org/cand-2",
            cases=[{"index": i, "tool": "read", "path": "b.py"} for i in range(1, 11)],
        )
        out_md, err, code = run_cli(
            "--leaderboard", d, "--reference", ref_p, "--match", "targets", "--report-format", "markdown",
        )
        self.assertEqual(code, 0, err)
        self.assertIn("| *ref* | **ref-model**", out_md)
        self.assertIn("ref = the reference run itself.", out_md)

        out_j, err_j, code_j = run_cli(
            "--leaderboard", d, "--reference", ref_p, "--match", "targets", "--report-format", "json",
        )
        self.assertEqual(code_j, 0, err_j)
        runs = json.loads(out_j)["groups"][0]["runs"]
        self.assertEqual(
            [(r["model_label"], r["is_reference"], r["rank"], r["tied"]) for r in runs],
            [("org/ref-model", True, None, False), ("org/cand-1", False, 1, False), ("org/cand-2", False, 2, False)],
        )

    def test_partial_star_and_extra_plus_against_most_common_set(self):
        d = os.path.join(self.tmp.name, "mode")
        os.makedirs(d)
        # Most common set has 7 requests (turns 1..7) across two runs
        for name in ("m1", "m2"):
            _write_synthetic_state(
                os.path.join(d, name + ".jsonl"), self.fix, model="org/" + name,
                cases=[{"index": i} for i in range(1, 8)],
            )
        # Extra requests (turns 1..9) -> marked 9+
        _write_synthetic_state(
            os.path.join(d, "extra.jsonl"), self.fix, model="org/extra",
            cases=[{"index": i} for i in range(1, 10)],
        )
        # Fewer requests (turns 1..5) -> marked 5*
        _write_synthetic_state(
            os.path.join(d, "short.jsonl"), self.fix, model="org/short",
            cases=[{"index": i} for i in range(1, 6)],
        )
        out_md, err, code = run_cli("--leaderboard", d, "--report-format", "markdown")
        self.assertEqual(code, 0, err)
        self.assertIn("9+", out_md)
        self.assertIn("5\\*", out_md)
        self.assertIn("7-request set", out_md)
        self.assertIn("+ extra requests", out_md)

        out_j, err_j, code_j = run_cli("--leaderboard", d, "--report-format", "json")
        self.assertEqual(code_j, 0, err_j)
        g = json.loads(out_j)["groups"][0]
        self.assertEqual(g["mode_requests"], 7)
        markers = {r["model_label"]: r["req_marker"] for r in g["runs"]}
        self.assertEqual(markers, {"org/m1": None, "org/m2": None, "org/extra": "+", "org/short": "*"})


class LeaderboardReferenceByBandAndWidth(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(lambda: report.configure("tui", io.StringIO()))
        dir_a = os.path.join(self.tmp.name, "fa")
        dir_b = os.path.join(self.tmp.name, "fb")
        os.makedirs(dir_a)
        os.makedirs(dir_b)
        self.fix_a = write_fixture(synthetic_fixture(), dir_a, name="fa.json.gz")
        fx_b = synthetic_fixture()
        fx_b["turns"][0]["recorded_answer"]["content"] = "other"
        self.fix_b = write_fixture(fx_b, dir_b, name="fb.json.gz")

    def test_reference_selective_group_and_by_band_metrics(self):
        dir_a = os.path.dirname(self.fix_a)
        dir_b = os.path.dirname(self.fix_b)
        ref_path = _write_synthetic_state(
            os.path.join(dir_a, "ref.jsonl"), self.fix_a, model="org/ref-q8",
            cases=[{"index": i, "tool": "read", "path": "a.py", "prompt_tokens": 10000 if i <= 5 else 40000}
                   for i in range(1, 11)],
        )
        cand_path = _write_synthetic_state(
            os.path.join(dir_a, "cand.jsonl"), self.fix_a, model="org/cand-q4",
            cases=[{"index": i, "tool": "read", "path": "a.py" if i <= 5 else "b.py",
                    "prompt_tokens": 10000 if i <= 5 else 40000, "decode_tps": 55.0 if i <= 5 else 35.0}
                   for i in range(1, 11)],
        )
        other_path = _write_synthetic_state(
            os.path.join(dir_b, "other.jsonl"), self.fix_b, model="org/other-fix",
            cases=[{"index": i, "prompt_tokens": 10000} for i in range(1, 11)],
        )

        # --by-band --metric targets judges fix_a group and skips fix_b group cleanly (main stream only: 3+3 turns)
        out, err, code = run_cli(
            "--leaderboard", ref_path, cand_path, other_path,
            "--reference", ref_path, "--match", "targets", "--by-band", "--metric", "targets",
            "--report-format", "markdown",
        )
        self.assertEqual(code, 0, err)
        assert_valid_markdown(self, out)
        self.assertIn("### By context (main agent) — Same targets %", out)
        self.assertIn("0-32k", out)
        self.assertIn("32-64k", out)
        self.assertIn("Targets %", out)
        self.assertIn("Calls %", out)
        self.assertIn("100% (44-100)", " ".join(out.split()))
        self.assertIn("0% (0-56)", " ".join(out.split()))
        self.assertIn("| *ref* | **ref-q8**", out)

        # --by-band --metric decode and JSON machine-readable by_band values
        out_dec, err_dec, code_dec = run_cli(
            "--leaderboard", ref_path, cand_path, "--by-band", "--metric", "decode", "--report-format", "markdown",
        )
        self.assertEqual(code_dec, 0, err_dec)
        self.assertIn("### By context (main agent) — Decode tok/s p50", out_dec)
        self.assertIn("55.0", out_dec)
        self.assertIn("35.0", out_dec)

        out_json, err_json, code_json = run_cli(
            "--leaderboard", ref_path, cand_path, other_path,
            "--reference", ref_path, "--match", "targets", "--by-band", "--metric", "targets",
            "--report-format", "json",
        )
        self.assertEqual(code_json, 0, err_json)
        jdoc = json.loads(out_json)
        ref_group = next(g for g in jdoc["groups"] if g["reference_applied"])
        non_ref_group = next(g for g in jdoc["groups"] if not g["reference_applied"])
        self.assertEqual(ref_group["bands"], ["0-32k", "32-64k"])
        cand_row = next(r for r in ref_group["runs"] if r["model_label"] == "org/cand-q4")
        self.assertEqual(cand_row["by_band"]["32-64k"]["k"], 0)
        self.assertEqual(cand_row["by_band"]["32-64k"]["n"], 3)
        self.assertNotIn("bands", non_ref_group)
        self.assertNotIn("by_band", non_ref_group["runs"][0])

    def test_shared_prefix_model_labels_distinguishable_at_120_columns(self):
        d = os.path.join(self.tmp.name, "prefix")
        os.makedirs(d)
        _write_synthetic_state(
            os.path.join(d, "q8.jsonl"), self.fix_a,
            model="unsloth/Qwen3.8-27B-Very-Long-Model-Name-GGUF:UD-Q8_K_XL",
            cases=[{"index": i} for i in range(1, 11)],
        )
        _write_synthetic_state(
            os.path.join(d, "q4.jsonl"), self.fix_a,
            model="unsloth/Qwen3.8-27B-Very-Long-Model-Name-GGUF:UD-Q4_K_M",
            cases=[{"index": i} for i in range(1, 11)],
        )
        out_tui, err, code = run_cli("--leaderboard", d, term_width=120)
        self.assertEqual(code, 0, err)
        clean = ANSI.sub("", out_tui)
        self.assertIn("Q8_K_XL", clean)
        self.assertIn("Q4_K_M", clean)
        for ln in clean.splitlines():
            if ln.startswith(("┌", "├", "│", "└")):
                self.assertLessEqual(report.vlen(ln), 120)

        out_j, err_j, code_j = run_cli("--leaderboard", d, "--report-format", "json")
        self.assertEqual(code_j, 0, err_j)
        labels = {r["model_label"] for r in json.loads(out_j)["groups"][0]["runs"]}
        self.assertEqual(labels, {
            "unsloth/Qwen3.8-27B-Very-Long-Model-Name-GGUF:UD-Q8_K_XL",
            "unsloth/Qwen3.8-27B-Very-Long-Model-Name-GGUF:UD-Q4_K_M",
        })

    def test_reference_coverage_note_appears_when_turns_missing(self):
        d = os.path.join(self.tmp.name, "cov")
        os.makedirs(d)
        ref_p = _write_synthetic_state(
            os.path.join(d, "ref.jsonl"), self.fix_a, model="org/ref-3",
            cases=[{"index": i, "tool": "read", "path": "a.py"} for i in range(1, 4)],
        )
        cand_p = _write_synthetic_state(
            os.path.join(d, "cand.jsonl"), self.fix_a, model="org/cand-10",
            cases=[{"index": i, "tool": "read", "path": "a.py"} for i in range(1, 11)],
        )
        out, err, code = run_cli(
            "--leaderboard", cand_p, "--reference", ref_p, "--match", "targets", "--report-format", "markdown",
        )
        self.assertEqual(code, 0, err)
        self.assertIn("had no reference answer", out)
        self.assertIn("covered turns", out)

    def test_120_column_width_drops_columns_never_wraps(self):
        d = os.path.join(self.tmp.name, "width")
        os.makedirs(d)
        ref_path = _write_synthetic_state(
            os.path.join(d, "r.jsonl"), self.fix_a, model="org/very-long-model-name-with-quant-UD-Q8_K_XL",
            note="MTP-spec",
            cases=[{"index": i, "prompt_tokens": (i - 1) * 32768 + 1000} for i in range(1, 9)],
        )
        _write_synthetic_state(
            os.path.join(d, "c.jsonl"), self.fix_a, model="org/another-long-model-name-Q4_K_M",
            note="DFlash2",
            cases=[{"index": i, "prompt_tokens": (i - 1) * 32768 + 1000} for i in range(1, 9)],
        )
        for width in (120, 100, 80):
            out, err, code = run_cli(
                "--leaderboard", d, "--reference", ref_path, "--match", "targets", "--by-band",
                term_width=width,
            )
            self.assertEqual(code, 0, err)
            clean_lines = [ANSI.sub("", ln) for ln in out.splitlines()]
            for ln in clean_lines:
                if ln.startswith(("┌", "├", "│", "└")):
                    self.assertLessEqual(report.vlen(ln), width, "width=%d line=%r" % (width, ln))
            # Every table has exactly 2 data rows + 4 box-rule/header lines = 6 box lines (never wrapped)
            box_lines = [ln for ln in clean_lines if ln.startswith(("┌", "├", "│", "└"))]
            self.assertEqual(len(box_lines), 12, "expected 6 lines per table (main + by-band) at width %d" % width)

    def test_120_columns_preserves_identifying_columns_and_quant_suffix(self):
        d = os.path.join(self.tmp.name, "ident")
        os.makedirs(d)
        model = "unsloth/Qwen3.8-27B-GGUF:UD-Q8_K_XL"
        base_cases = [{"index": i, "tool": "read", "path": "a.py"} for i in range(1, 6)]
        extra_cases = [{"index": i, "tool": "read", "path": "a.py"} for i in range(1, 7)]
        specs = [
            ("r1.jsonl", "MTP", {"temperature": 0.0, "thinking": None}, base_cases),
            ("r2.jsonl", "DFlash2", {"temperature": 0.0, "thinking": None}, base_cases),
            ("r3.jsonl", "MTP", {"temperature": 0.0, "thinking": "off"}, base_cases),
            ("r4.jsonl", None, {"temperature": 0.0, "thinking": "off"}, extra_cases),
        ]
        for fname, note, req, cases in specs:
            _write_synthetic_state(
                os.path.join(d, fname), self.fix_a, model=model,
                server_kind="llamacpp", server_version="b8736",
                note=note, request=req, cases=cases,
            )
        out, err, code = run_cli("--leaderboard", d, term_width=120)
        self.assertEqual(code, 0, err)
        clean = ANSI.sub("", out)
        row_lines = [ln for ln in clean.splitlines() if ln.startswith("│")]
        for ln in clean.splitlines():
            if ln.startswith(("┌", "├", "│", "└")):
                self.assertLessEqual(report.vlen(ln), 120)
        headers = [c.strip() for c in row_lines[0].strip("│").split("│")]
        for col in ("Model", "Note", "Sampling", "Reqs"):
            self.assertIn(col, headers, "dropped %s: headers=%r" % (col, headers))
        idx = {col: headers.index(col) for col in ("Model", "Note", "Sampling", "Reqs")}
        seen = []
        reqs = []
        for ln in row_lines[1:]:
            cells = [c.strip() for c in ln.strip("│").split("│")]
            m_cell = cells[idx["Model"]]
            n_cell = cells[idx["Note"]]
            s_cell = cells[idx["Sampling"]]
            self.assertIn("UD-Q8_K_XL", m_cell)
            seen.append((m_cell, n_cell, s_cell))
            reqs.append(cells[idx["Reqs"]])
        self.assertEqual(len(seen), 4)
        self.assertEqual(len(set(seen)), 4, "duplicate identifying tuples: %r" % seen)
        self.assertTrue(any("MTP" in n for _, n, _ in seen))
        self.assertTrue(any("DFlash2" in n for _, n, _ in seen))
        self.assertTrue(any(s == "t=0" for _, _, s in seen))
        self.assertTrue(any("think=off" in s for _, _, s in seen))
        self.assertIn("6+", reqs)


class LeaderboardResolutionAndCliValidation(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(lambda: report.configure("tui", io.StringIO()))
        self.fix = write_fixture(synthetic_fixture(), self.tmp.name)

    def test_no_args_reads_states_dir_and_supports_globs_and_substrings(self):
        states_dir = os.path.join(self.tmp.name, "states")
        os.makedirs(states_dir)
        p1 = _write_synthetic_state(os.path.join(states_dir, "alpha_run.jsonl"), self.fix, model="org/alpha")
        p2 = _write_synthetic_state(os.path.join(states_dir, "beta_run.jsonl"), self.fix, model="org/beta")

        with mock.patch.object(replay_bench, "STATES_DIR", states_dir):
            out, err, code = run_cli("--leaderboard", "--report-format", "json")
        self.assertEqual(code, 0, err)
        self.assertEqual(len(json.loads(out)["groups"][0]["runs"]), 2)

        # Glob pattern
        out_g, err_g, code_g = run_cli("--leaderboard", os.path.join(states_dir, "*_run.jsonl"),
                                       "--report-format", "json")
        self.assertEqual(code_g, 0, err_g)
        self.assertEqual(len(json.loads(out_g)["groups"][0]["runs"]), 2)

        # Substring matching multiple files in states_dir (and deduplication against explicit path)
        resolved = leaderboard.resolve_paths(["_run", p1, p2], states_dir=states_dir)
        self.assertEqual(len(resolved), 2)

    def test_negative_cli_and_resolution_errors(self):
        empty_dir = os.path.join(self.tmp.name, "empty")
        os.makedirs(empty_dir)
        # Empty directory
        _, err, code = run_cli("--leaderboard", empty_dir)
        self.assertEqual(code, 2)
        self.assertIn("no state files found", err)

        # Missing glob and missing name
        for arg in (os.path.join(self.tmp.name, "*.missing"), "definitely-no-such-state-xyz"):
            _, err, code = run_cli("--leaderboard", arg)
            self.assertEqual(code, 2, arg)

        # Flags requiring --leaderboard or --by-band or --reference
        for bad_args, needle in (
            (["--sort", "decode"], "--sort needs --leaderboard"),
            (["--latest"], "--latest needs --leaderboard"),
            (["--common"], "--common needs --leaderboard"),
            (["--by-band"], "--by-band needs --leaderboard"),
            (["--metric", "decode"], "--metric needs --by-band"),
            (["--leaderboard", T0_REF, "--by-band", "--metric", "targets"], "--metric targets needs --reference"),
            (["--leaderboard", T0_REF, "--endpoint", "http://localhost:8080/v1"],
             "--leaderboard cannot be combined with"),
            (["--leaderboard", T0_REF, "--state", T0_REF], "--leaderboard cannot be combined with"),
            (["--leaderboard", T0_REF, "--compare-state", T0_REF], "--leaderboard cannot be combined with"),
            (["--leaderboard", T0_REF, "--preset", "large"], "--leaderboard cannot be combined with"),
            (["--leaderboard", T0_REF, "--export-cases", "x.csv"], "--leaderboard cannot be combined with"),
            (["--leaderboard", T0_REF, "--report-format", "chat"],
             "--leaderboard is not supported with --report-format"),
        ):
            _, err, code = run_cli(*bad_args)
            self.assertEqual(code, 2, bad_args)
            self.assertIn(needle, err, bad_args)

        # --reference matching no loaded run's fixture raises UserError (exit 2)
        other_dir = os.path.join(self.tmp.name, "other_fx")
        os.makedirs(other_dir)
        other_fix = synthetic_fixture()
        other_fix["turns"][0]["recorded_answer"]["content"] = "mismatch"
        other_fp = write_fixture(other_fix, other_dir, name="other.json.gz")
        other_state = _write_synthetic_state(os.path.join(other_dir, "other.jsonl"), other_fp, model="org/o")
        _, err_ref, code_ref = run_cli("--leaderboard", other_state, "--reference", T0_REF, "--match", "targets")
        self.assertEqual(code_ref, 2)
        self.assertIn("does not match any loaded run", err_ref)


class DepthTierGrouping(unittest.TestCase):
    """The depth tiers are different conditions: group_key carries the tier, matching_preset names the tier's
    preset, and only the 1m tiers put depth_tier in the group's selection."""

    @staticmethod
    def _header(preset, selection):
        return {"suite": "depth", "preset": preset, "selection": selection, "request": {"max_tokens": 64}}

    @staticmethod
    def _run(preset, selection, rid):
        return {"path": preset + ".jsonl", "header": DepthTierGrouping._header(preset, selection),
                "results": {rid: {"id": rid, "eval_result": "PASS", "prompt_tokens": 8000, "cached_tokens": 0,
                                  "tokens": 5, "ttft_ms": 100, "total_ms": 200, "native_decode_tps": 50.0,
                                  "native_prefill_tps": 900.0, "fail_reason": "", "matches_recorded": True,
                                  "in_line": True, "text": "AMBER-4417-HERON", "tool_calls": [],
                                  "tool_names": [], "finish_reason": "stop"}},
                "end": {"cases": 1}, "interrupted": False, "order": (0, 0)}

    def test_group_key_carries_the_depth_tier(self):
        base = self._header("depth", None)
        one_m = self._header("depth-1m", {"max_context": None, "no_subagents": False, "turns": None,
                                           "depth_tier": "1m"})
        full = self._header("depth-1m-full", {"max_context": None, "no_subagents": False, "turns": None,
                                              "depth_tier": "1m-full"})
        keys = [leaderboard.group_key(h) for h in (base, one_m, full)]
        self.assertEqual(len(set(keys)), 3)  # three groups, and the base run's key differs from the tiers'
        self.assertEqual([k[3] for k in keys], ["base", "1m", "1m-full"])
        self.assertIsNone(leaderboard.group_key({"suite": "coding", "selection": {}})[3])

    def test_matching_preset_names_the_tiers(self):
        norm = (None, False, None)
        runs = [{"header": self._header("depth-1m", {"depth_tier": "1m"})},
                {"header": self._header("depth-1m-full", {"depth_tier": "1m-full"})},
                {"header": self._header("depth", None)}]
        self.assertEqual(leaderboard.matching_preset("depth", norm, "1m", runs), "depth-1m")
        self.assertEqual(leaderboard.matching_preset("depth", norm, "1m-full", runs), "depth-1m-full")
        self.assertEqual(leaderboard.matching_preset("depth", norm, "base", runs), "depth")
        # a non-depth suite keeps naming its preset, tier argument or not
        self.assertEqual(leaderboard.matching_preset("coding", (131072, True, None), None,
                                                     [{"header": {"preset": "large"}}]), "large")

    def test_group_selection_carries_the_tier_only_for_the_1m_tiers(self):
        runs = [self._run("depth", None, "DP_008K_P50"),
                self._run("depth-1m", {"max_context": None, "no_subagents": False, "turns": None,
                                       "depth_tier": "1m"}, "DP_008K_P50"),
                self._run("depth-1m-full", {"max_context": None, "no_subagents": False, "turns": None,
                                            "depth_tier": "1m-full"}, "DP_008K_P50")]
        with mock.patch.object(leaderboard, "load_runs", return_value=runs):
            board = leaderboard.build_leaderboard(["unused"])
        by_preset = {g["preset"]: g for g in board["groups"]}
        self.assertEqual(set(by_preset), {"depth", "depth-1m", "depth-1m-full"})
        self.assertNotIn("depth_tier", by_preset["depth"]["selection"])
        self.assertEqual(by_preset["depth-1m"]["selection"]["depth_tier"], "1m")
        self.assertEqual(by_preset["depth-1m-full"]["selection"]["depth_tier"], "1m-full")

    def test_the_shipped_depth_samples_group_by_tier(self):
        # the base-tier sample (no depth_tier in its header) and the depth-1m-full sample never share a group
        samples = os.path.join(ROOT, "fixtures", "samples")
        paths = [p for p in leaderboard.resolve_paths([samples]) if "depth" in os.path.basename(p)]
        board = leaderboard.build_leaderboard(paths)
        by_preset = {g["preset"]: g for g in board["groups"]}
        self.assertEqual(set(by_preset), {"depth", "depth-1m-full"})
        self.assertTrue(all(g["suite"] == "depth" and len(g["rows"]) == 1 for g in board["groups"]))
        self.assertNotIn("depth_tier", by_preset["depth"]["selection"])
        self.assertEqual(by_preset["depth-1m-full"]["selection"]["depth_tier"], "1m-full")


class LeaderboardShippedStates(unittest.TestCase):
    def setUp(self):
        self.addCleanup(lambda: report.configure("tui", io.StringIO()))

    def test_a_folder_of_gzipped_states_is_listed_and_a_plain_twin_wins(self):
        with tempfile.TemporaryDirectory() as d:
            for name in ("a.jsonl.gz", "b.jsonl.gz", "b.jsonl", "c.txt"):
                open(os.path.join(d, name), "w", encoding="utf-8").close()
            self.assertEqual([os.path.basename(p) for p in leaderboard.resolve_paths([d])],
                             ["a.jsonl.gz", "b.jsonl"])

    def test_a_name_matching_a_plain_and_gzipped_twin_is_one_run(self):
        with tempfile.TemporaryDirectory() as d:
            for name in ("qzabc.jsonl", "qzabc.jsonl.gz", "only.jsonl.gz"):
                open(os.path.join(d, name), "w", encoding="utf-8").close()
            os.makedirs(os.path.join(d, "x"))
            for name in ("qzabd.jsonl", "qzabd.jsonl.gz"):
                open(os.path.join(d, name), "w", encoding="utf-8").close()
            got = leaderboard.resolve_paths(["qzab"], states_dir=d)   # a substring of both pairs
            self.assertEqual([os.path.basename(p) for p in got], ["qzabc.jsonl", "qzabd.jsonl"])
            old = os.getcwd()
            os.chdir(d)
            try:  # back out before the folder is removed: Windows cannot remove the current directory
                got = leaderboard.resolve_paths([os.path.join("x", "..", "only.jsonl")],
                                                states_dir=os.path.join(d, "none"))
            finally:
                os.chdir(old)
            self.assertEqual([os.path.basename(p) for p in got], ["only.jsonl.gz"])

    # passes-at-base: BASE had no .gz spellings to shadow or double
    def test_a_file_in_the_current_directory_does_not_shadow_the_states_folder(self):
        with tempfile.TemporaryDirectory() as d:
            states, cwd = os.path.join(d, "states"), os.path.join(d, "cwd")
            os.makedirs(states)
            os.makedirs(cwd)
            wanted = os.path.join(states, "ghi.jsonl")
            for path in (wanted, os.path.join(cwd, "ghi.jsonl.gz")):
                open(path, "w", encoding="utf-8").close()
            old = os.getcwd()
            os.chdir(cwd)
            try:  # back out before the folder is removed: Windows cannot remove the current directory
                got = leaderboard.resolve_paths(["ghi.jsonl"], states_dir=states)
            finally:
                os.chdir(old)
            self.assertEqual(got, [wanted])

    def test_all_shipped_refs_and_samples_render_tui_markdown_json_and_reference(self):
        refs = os.path.join(ROOT, "fixtures", "refs")
        samples = os.path.join(ROOT, "fixtures", "samples")

        paths = leaderboard.resolve_paths([samples, refs])
        board = leaderboard.build_leaderboard(paths)
        blocks = leaderboard.leaderboard_blocks(board)

        with mock.patch.object(report, "term_limit", return_value=120):
            report.configure("tui", io.StringIO())
            out_tui = report.blocks_tui(blocks)
        self.assertIn("Leaderboard", out_tui)
        self.assertIn("coding (large)", out_tui)
        self.assertIn("coding (quickstart)", out_tui)
        self.assertIn("coding (full)", out_tui)
        for ln in out_tui.splitlines():
            if ln.startswith(("┌", "├", "│", "└")):
                self.assertLessEqual(report.vlen(ANSI.sub("", ln)), 120)

        out_md = report.blocks_markdown(blocks)
        self.assertGreaterEqual(assert_valid_markdown(self, out_md), 3)

        doc = json.loads(leaderboard.export.json_dumps(leaderboard.leaderboard_json(board)))
        self.assertEqual(doc["format"], 1)
        self.assertGreaterEqual(len(doc["groups"]), 3)
        total_runs = sum(len(g["runs"]) for g in doc["groups"])
        # 64 + Qwen3.6 and flint + Flash-Next x4 + Ornith x4 + Qwen4 vision, coding-large and coding-full
        # + Qwen4 MLX 4bit canary and coding-large x2 (MacBook Air, M2 Max) + Qwen4 oQ3e-mtp coding-large x2
        # + Qwen4 mlx-community 4bit coding-large + Qwen4 IQ1_S, Q4_K_XL, 3bit and Ternary-Bonsai-2.5 coding-large
        # + Qwen4 UD-Q8_K_XL on llama.cpp coding-large + Qwen4 UD-Q8_K_XL depth-1m-full
        # + Muse-Glimmer-1.5 x5 and NemoChonk-Nano x4 (one reference each), Qwen4 coding-full x2, ThinkingCap, Swift
        self.assertEqual(total_runs, 102)
        for g in doc["groups"]:
            for r in g["runs"]:
                self.assertIn("summary", r)
                self.assertIn("verdicts", r["summary"])
                self.assertIn("metrics", r["summary"])
                for forbidden in ("endpoint", "backend", "argv"):
                    self.assertNotIn(forbidden, r["run"])

        # End-to-end CLI with --reference on 3 shipped files (keeps total test runtime under ~5s)
        q8_t0 = os.path.join(
            refs,
            "splash-37c550ac_MBP-M2Max-64GB_unsloth-Qwen3.8-27B-GGUF-Q8_0_coding-large_t0_20261110-113106.jsonl.gz",
        )
        q4_t0 = os.path.join(
            samples,
            "splash-37c550ac_MBP-M2Max-64GB_unsloth-Qwen3.8-27B-GGUF-UD-Q4_K_M_coding-large_t0_20261110-124535.jsonl.gz",
        )
        out_ref, err_ref, code_ref = run_cli(
            "--leaderboard", os.path.join(refs, T0_REF), q8_t0, q4_t0,
            "--reference", T0_REF, "--match", "targets", "--report-format", "json",
        )
        self.assertEqual(code_ref, 0, err_ref)
        self.assertEqual(err_ref, "")
        large_group = next(g for g in json.loads(out_ref)["groups"] if g["preset"] == "large")
        ref_row = large_group["runs"][0]
        self.assertTrue(ref_row["is_reference"])
        self.assertIsNone(ref_row["rank"])
        self.assertEqual(ref_row["model_label"], "unsloth/Qwen3.8-27B-GGUF:UD-Q8_K_XL")
        self.assertEqual(large_group["runs"][1]["rank"], 1)


if __name__ == "__main__":
    unittest.main()
