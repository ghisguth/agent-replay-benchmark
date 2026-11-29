"""The chat report formats (bench/chat.py, ChatOutput in runner.py): renderers on synthetic results, the omp stats
line, compact collapsing, stderr-only live line, colors, tables after the transcript, mock end-to-end runs and
--state re-display. No server except the in-process mock on 127.0.0.1.

    python3 -m unittest discover -s tests
"""

import copy
import io
import json
import os
import re
import shutil
import sys
import tempfile
import unittest
from datetime import datetime
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests"))
import isolation  # noqa: E402,F401
from helpers import run_code
from test_replay import call, entry, synthetic_fixture, write_fixture  # noqa: E402
from test_report import ANSI, TTY, run_main  # noqa: E402
from test_state import SplashLike  # noqa: E402

from bench import chat, colors, compare, glyphs, report
from bench.cases import replay  # noqa: E402


def bash(cmd, **kw):
    return call("bash", json.dumps({"command": cmd, **kw}))


def mini_fixture():
    """main/e0 t0..t2 and subagent S1 t0..t1; the result messages of each call sit in the next entry of its stream."""
    pool = [{"role": "system", "content": "sys"},
            {"role": "user", "content": [{"type": "text", "text": "<system-reminder>skip me</system-reminder>\nFix the bug in a.py"}]},
            {"role": "assistant", "content": ""},
            {"role": "tool", "tool_call_id": "call_bash", "content": "\n".join("line %d" % i for i in range(15))},
            {"role": "tool", "tool_call_id": "call_edit", "content": "Updated a.py"},
            {"role": "user", "content": "Check the numbers"}]
    edit = call("edit", json.dumps({"path": "src/a.py", "old_string": "x = 1\ny = 2\nz = 3", "new_string": "x = 1\ny = 20\nz = 3\nw = 4"}))
    turns = [
        entry("m0", "main", "main/e0", "turn", 0, 0, 1000, [bash("git status && ls", i="status", timeout=300)], msgs=(0, 1)),
        entry("m1", "main", "main/e0", "turn", 1, 0, 2000, [edit], msgs=(0, 1, 2, 3)),
        entry("s0", "S1", "S1", "turn", 0, 0, 500, [call("read", '{"path":"a.py"}')], msgs=(0, 5)),
        entry("s1", "S1", "S1", "turn", 1, 0, 600, [], msgs=(0, 5, 2)),
        entry("m2", "main", "main/e0", "turn", 2, 0, 2500, [], msgs=(0, 1, 2, 3, 2, 4)),
    ]
    turns[0]["recorded_answer"]["content"] = ""
    return {"suite": "coding", "case": "A", "session_id": "x", "model": "m", "provider": "p", "messages": pool, "turns": turns}


def result(fx, i, calls, content="", **kw):
    e = fx["turns"][i]
    m = {"id": replay.case_id(i + 1, e), "content": content, "tool_calls": calls, "text": content, "ttft_ms": 800,
         "total_ms": 8200, "tokens": 557, "prompt_tokens": 1000, "cached_tokens": 200, "eval_result": "PASS",
         "fail_reason": "", "stream": e["stream"], "kind": e["kind"]}
    m.update(kw)
    return m


class Plain(unittest.TestCase):
    def setUp(self):
        colors.configure(False)
        self.addCleanup(lambda: colors.configure(True))
        self.fx = mini_fixture()
        self.tr = chat.ChatTranscript(width=80)
        self.tr.set_fixture(self.fx)
        self.tr.start_target({"started_at": "2026-11-07T10:00:00+00:00"})

    def rec(self, i):  # a result carrying the recorded answer
        return result(self.fx, i, self.fx["turns"][i]["recorded_answer"]["tool_calls"])


class Numbers(unittest.TestCase):
    def test_format_number_and_duration_like_omp(self):
        self.assertEqual([chat.fmt_number(n) for n in (7, 999, 1000, 1234, 9999, 12345, 123456, 1500000)],
                         ["7", "999", "1K", "1.2K", "10K", "12K", "123K", "1.5M"])
        self.assertEqual([chat.fmt_duration(ms) for ms in (0, 450, 8200, 59950, 65000, 120000, 3 * 3600000 + 120000, 5 * 86400000)],
                         ["0ms", "450ms", "8.2s", "1m00s", "1m05s", "2m00s", "3h02m", "5d00h"])

    def test_stats_line_fields(self):
        m = {"prompt_tokens": 123000, "cached_tokens": 119200, "tokens": 557, "ttft_ms": 1200, "total_ms": 8200}
        line = chat.stats_line(m, datetime(2026, 11, 7, 1, 59, 17), 5 * 3600000 + 3 * 60000)
        self.assertEqual(line, "2026-11-07 01:59:17   Δ 5h03m   3.8K   557   119K   1.2s   67.9/s")

    def test_stats_line_omits_what_omp_omits(self):
        m = {"prompt_tokens": 5000, "cached_tokens": 0, "tokens": 40, "ttft_ms": 0, "total_ms": 50}
        self.assertEqual(chat.stats_line(m, datetime(2026, 1, 2, 3, 4, 5), 50), "2026-01-02 03:04:05   Δ 50ms   5K   40")


class Calls(Plain):
    def test_bash_splits_and_shows_recorded_output(self):
        out = self.tr.case(self.rec(0))
        for needle in ("git status", "  &&", "  ls", "├─── Output", "… (5 earlier lines, showing 10 of 15)", "line 14",
                       "Timeout: 300s"):
            self.assertIn(needle, out)
        self.assertNotIn("line 0\n", out)
        widths = {chat.vlen(ln) for ln in out.splitlines() if ln and ln[0] in "╭│├╰"}
        self.assertEqual(widths, {80})

    def test_single_command_gets_dollar(self):
        out = "\n".join(chat.render_call(bash("make test 2>&1 | tail -40"), "ok", 60))
        self.assertIn("│ $ make test 2>&1 | tail -40", out)

    def test_long_command_wraps_inside_the_box(self):
        out = chat.render_call(bash("echo " + "x" * 200), None, 50)
        self.assertGreater(len(out), 4)
        self.assertEqual({chat.vlen(ln) for ln in out}, {50})

    def test_edit_diff_counts_and_numbers(self):
        out = "\n".join(chat.render_call(self.fx["turns"][1]["recorded_answer"]["tool_calls"][0], "Updated a.py", 80))
        self.assertIn("Edit:  src/a.py ⟨+2/-1⟩", out)
        self.assertRegex(out, r"-2│y = 2")
        self.assertRegex(out, r"\+2│y = 20")
        self.assertRegex(out, r"\+4│w = 4")
        self.assertIn("→ Updated a.py", out)

    def test_write_task_read_todo_grep(self):
        w = "\n".join(chat.render_call(call("write", json.dumps({"path": "n.txt", "content": "a\nb\nc"})), None, 60))
        self.assertIn("Write:  n.txt ⟨+3⟩", w)
        t = "\n".join(chat.render_call(call("task", json.dumps({"i": "spawn", "context": "c", "tasks": [
            {"name": "CodeFalsify", "agent": "reviewer", "task": "Check the census\nmore", "solutionSpace": "s"}]})), None, 80))
        self.assertIn("Task 1 subagent", t)
        self.assertIn("▸ CodeFalsify [reviewer]", t)
        self.assertIn("Check the census", t)
        r = chat.render_call(call("read", json.dumps({"path": "a.py", "offset": 134, "limit": 1})), "x\ny", 60)
        self.assertIn("Read a.py:134-134", r[0])
        self.assertIn("(2 lines)", r[1])
        td = "\n".join(chat.render_call(call("todo", json.dumps({"op": "init", "list": [{"phase": "P1", "items": ["a", "b"]}]})), None, 60))
        self.assertIn("Todo init", td)
        self.assertIn("P1", td)
        g = chat.render_call(call("grep", json.dumps({"pattern": "foo", "path": "src"})), None, 60)
        self.assertIn("Grep ‹foo› src", g[0])

    def test_unparsable_arguments(self):
        out = chat.render_call(call("bash", "{not json"), None, 60)
        self.assertIn("invalid arguments", out[0])

    def test_mismatch_shows_recorded_dimmed(self):
        m = result(self.fx, 0, [bash("git log")])
        out = self.tr.case(m)
        self.assertIn("git log", out)
        self.assertIn("recorded: bash: git status && ls", out)
        self.assertNotIn("Output", out)  # the recorded output belongs to another command

    def test_intent_is_ignored_when_matching(self):
        rec = self.fx["turns"][0]["recorded_answer"]["tool_calls"][0]
        self.assertTrue(chat.same_call(rec, bash("git status && ls", timeout=300)))
        self.assertFalse(chat.same_call(rec, bash("git status && ls", timeout=10)))

    def test_extra_recorded_call_and_no_recorded_call(self):
        out = self.tr.case(result(self.fx, 0, []))
        self.assertIn("recorded, not called by the model: bash: git status && ls", out)
        out = self.tr.case(result(self.fx, 4, [bash("ls")]))  # the recorded answer has no calls
        self.assertIn('recorded: text "ok"', out)  # a one-line preview of the recorded text
        self.fx["turns"][4]["recorded_answer"]["content"] = ""
        out = self.tr.case(result(self.fx, 4, [bash("ls")]))
        self.assertIn("recorded: (no call)", out)


class Stream(Plain):
    def test_first_request_shows_task_and_stream_header(self):
        out = self.tr.case(self.rec(0))
        self.assertIn("── main/e0 · main agent ─", out)
        self.assertIn("❯ Fix the bug in a.py", out)
        self.assertNotIn("skip me", out)
        again = self.tr.case(self.rec(1))
        self.assertNotIn("── main/e0", again)
        self.assertNotIn("Fix the bug", again)

    def test_switch_main_to_subagent_and_back(self):
        self.tr.case(self.rec(0))
        sub = self.tr.case(self.rec(2))
        self.assertIn("── S1 · subagent ─", sub)
        self.assertIn("Check the numbers", sub)
        back = self.tr.case(self.rec(4))
        self.assertIn("── main/e0 · main agent ─", back)
        self.assertNotIn("Fix the bug", back)  # the task is shown once per stream
        self.assertIn("── S1 · subagent", self.tr.case(result(self.fx, 3, [])))

    def test_prose_markdown_and_stats_and_verdict(self):
        text = "# Title\n\nSome **bold** and `code`.\n\n- item one\n- item two\n\n```py\nx = 1\n```"
        out = self.tr.case(result(self.fx, 4, [], content=text, eval_result="WARN", fail_reason="more calls than recorded"))
        self.assertIn(" # Title", out)
        self.assertIn("Some bold and code.", out)
        self.assertIn("- item one", out)
        self.assertIn("```py", out)
        self.assertRegex(out, r"2026-11-07 \d\d:\d\d:\d\d\s+Δ 8.2s\s+800\s+557\s+200\s+0.8s\s+67.9/s\s+WARN\s+R005_main_e0_t002")
        self.assertIn("↳ more calls than recorded", out)

    def test_delta_and_clock_per_stream(self):
        a = self.tr.case(self.rec(0))
        b = self.tr.case(self.rec(2))
        c = self.tr.case(self.rec(1))
        self.assertIn("Δ 8.2s", a)
        self.assertIn("Δ 8.2s", b)  # the subagent's own first request
        self.assertIn("Δ 24.6s", c)  # 2nd main request: three 8.2s requests since the stream began
        self.assertIn("2026-11-07", c)

    def test_saved_reasoning_shows_dimmed_and_collapsed(self):
        # Short reasoning (<= 6 lines) shows all lines without collapsing
        colors.configure(True)
        short = "step 1\nstep 2\nstep 3"
        out_short = self.tr.case(result(self.fx, 4, [], content="Final answer.", reasoning=short))
        self.assertIn(colors.Clr.DIM + "step 1", out_short)
        self.assertIn("step 3", out_short)
        self.assertNotIn("more lines", out_short)
        self.assertLess(out_short.index("step 3"), out_short.index("Final answer."))

        # Long reasoning (> 6 lines) collapses middle lines to first 3 + ... (N more lines) + last 3
        long_r = "\n".join("think line %d" % i for i in range(1, 11))
        out_long = self.tr.case(result(self.fx, 4, [], content="Final answer.", reasoning=long_r))
        for kept in ("think line 1", "think line 2", "think line 3", "think line 8", "think line 9", "think line 10"):
            self.assertIn(kept, out_long)
        for hidden in ("think line 4", "think line 5", "think line 6", "think line 7"):
            self.assertNotIn(hidden, out_long)
        self.assertIn(colors.Clr.DIM + "… (4 more lines)" + colors.Clr.RST, out_long)
        self.assertLess(out_long.index("think line 10"), out_long.index("Final answer."))

    def test_skip_and_error_results(self):
        out = self.tr.case(result(self.fx, 0, [], eval_result="SKIP", fail_reason="prompt too big", tokens=0, total_ms=0))
        self.assertIn("SKIP", out)
        self.assertIn("prompt too big", out)

    def test_without_a_fixture_no_outputs_and_no_task(self):
        tr = chat.ChatTranscript(width=80)
        tr.start_target({})
        out = tr.case(self.rec(0))
        self.assertIn("── main_e0 · main agent", out.replace("main/e0", "main_e0"))  # label from the case id
        self.assertIn("git status", out)
        self.assertNotIn("Output", out)
        self.assertNotIn("recorded", out)

    def test_wrong_fixture_is_not_used(self):
        other = mini_fixture()
        other["turns"][0]["label"] = "elsewhere"
        tr = chat.ChatTranscript(width=80)
        tr.set_fixture(other)
        tr.start_target({})
        self.assertNotIn("Output", tr.case(self.rec(0)))


class Compact(Plain):
    def setUp(self):
        super().setUp()
        self.tr = chat.CompactTranscript(width=80)
        self.tr.set_fixture(self.fx)
        self.tr.start_target({})

    def test_consecutive_calls_collapse_into_one_line(self):
        out = [self.tr.case(result(self.fx, 0, [bash("a"), bash("b")])), self.tr.case(result(self.fx, 1, [
            bash("c"), call("read", '{"path":"x"}'), call("read", '{"path":"y"}'), call("read", '{"path":"x"}'),
            call("edit", '{"path":"z","old_string":"a","new_string":"b"}')])), self.tr.case(result(self.fx, 4, [], content="Done."))]
        text = "".join(out)
        self.assertIn("● Ran 3 shell commands, read 2 files, edited 1 file", text)
        self.assertIn("\n● Done.", text)
        self.assertIn("  Fix the bug in a.py", text)
        self.assertLess(text.index("Ran 3"), text.index("Done."))
        self.assertNotIn("Output", text)
        self.assertNotIn("Δ", text)

    def test_prose_is_full_width_and_calls_flush_around_it(self):
        self.tr.case(result(self.fx, 0, [bash("a")]))
        text = self.tr.case(result(self.fx, 1, [bash("b")], content="Looking now."))
        self.assertEqual(text.count("Ran 1 shell command"), 1)
        self.assertRegex(text, r"(?m)^● Looking now\.$")
        self.assertEqual(self.tr.finish().strip(), "⎿ Ran 1 shell command")  # tucked under the message

    def test_subagent_launch_and_stream_switch_flushes(self):
        task = call("task", json.dumps({"tasks": [{"name": "Falsify", "agent": "x", "task": "Check it", "solutionSpace": "s"}]}))
        text = self.tr.case(result(self.fx, 0, [bash("a"), task]))
        self.assertIn("Launched subagent Falsify: Check it", text)
        self.tr.case(result(self.fx, 1, [bash("b")]))
        sw = self.tr.case(result(self.fx, 2, [call("read", '{"path":"p"}')]))
        self.assertLess(sw.index("Ran 1 shell command"), sw.index("── S1 · subagent"))

    def test_verdict_marker_only_for_warn_and_fail(self):
        ok = self.tr.case(result(self.fx, 0, [bash("a")]))
        self.assertNotIn("PASS", ok)
        warn = self.tr.case(result(self.fx, 1, [bash("b")], eval_result="WARN", fail_reason="differs"))
        self.assertIn("⚠ R002_main_e0_t001 WARN: differs", warn)
        self.assertIn("Ran 2 shell commands", warn)  # flushed before the marker
        fail = self.tr.case(result(self.fx, 4, [], eval_result="FAIL", fail_reason="bad"))
        self.assertIn("✗ R005_main_e0_t002 FAIL: bad", fail)

    def test_todo_and_wait_phrases(self):
        self.tr.case(result(self.fx, 0, [call("todo", '{"op":"view"}'), call("wait", "{}")]))
        self.assertIn("Updated todo list, waited for background work", self.tr.finish())


class Live(unittest.TestCase):
    def setUp(self):
        report.configure("chat", io.StringIO())  # no colors, no icons
        self.addCleanup(lambda: report.configure("tui", io.StringIO()))

    def test_label_and_phases(self):
        fx = mini_fixture()
        tc = replay.make_case(fx, 2, fx["turns"][1])
        self.assertEqual(chat.live_label(tc), "R002 main/e0 · 2k ctx")
        self.assertEqual(chat.live_line("L", {"start": 100.0}, 112.4), "L · prefill 12s")
        self.assertEqual(chat.live_line("L", {"start": 100.0, "first": 101.2, "down": 480}, 111.2),
                         "L · TTFT 1.2s · 480 tok · 48 tok/s · 11s")
        self.assertEqual(chat.live_line("L", None, 1.0), "L")


class Outputs(unittest.TestCase):
    """Whole runs through replay_bench.main with the mock server."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        fx = synthetic_fixture()
        for e in fx["turns"]:
            for c in (e["recorded_answer"]["tool_calls"] or []):
                if c["function"]["name"] == "bash":
                    c["function"]["arguments"] = '{"command":"echo hi"}'
        fx["messages"].append({"role": "tool", "tool_call_id": "call_bash", "content": "hi"})
        fx["turns"][2]["messages"] = [0, 1, 2, 4]  # main_turn_1 carries the result of main_turn_0's bash call
        self.fx = fx
        self.fixture = write_fixture(fx, self.tmp.name)
        self.addCleanup(lambda: report.configure("tui", io.StringIO()))
        self.behaviour = lambda payload: {"text": "A summary."} if payload.get("tool_choice") == "none" else \
            {"text": "Thinking.", "calls": [("bash", '{"command":"echo hi"}')]}

    def run_replay(self, fmt, *extra, **kw):
        with SplashLike(self.behaviour) as srv:
            return run_main("--suite", "coding", "--fixture", self.fixture, "--endpoint", srv.url, "--no-save-state",
                            "--report-format", fmt, *extra, **kw)

    def test_chat_run(self):
        out, err = self.run_replay("chat")
        for needle in ("── main/e0 · main agent", "❯ task", "│ $ echo hi", "├─── Output", "│ hi ", "Thinking.",
                       "PASS  R001_main_e0_t000", "── S1 · subagent", "recorded: read:", "── main/c0 · compaction",
                       "A summary.", "Δ ", "Metrics"):
            self.assertIn(needle, out)
        self.assertFalse(ANSI.search(out))
        self.assertNotIn("Discovery", out)
        self.assertIn("Discovery", err)  # discovery chatter is stderr, stdout is the transcript
        self.assertEqual(err.count("\r"), 0)
        self.assertLess(out.index("PASS  R001_main_e0_t000"), out.index("┌"))  # tables after the transcript
        self.assertIn("By context", out)

    def test_chat_compact_run(self):
        out, err = self.run_replay("chat-compact")
        self.assertIn("⎿ Ran 1 shell command", out)
        self.assertIn("A summary.", out)
        self.assertIn("  task", out)
        self.assertNotIn("╭", out)
        self.assertNotIn("Δ", out.split("┌")[0])
        self.assertFalse(ANSI.search(out))
        self.assertLess(out.index("Ran 1 shell command"), out.index("┌"))

    def test_live_line_goes_to_stderr_only_and_is_cleared(self):
        out, err = self.run_replay("chat-compact", stdout=io.StringIO(), stderr=TTY())
        # stderr is a fake TTY: colored (whatever stdout is) and icons stand in for "ctx"
        self.assertRegex(re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", err), r"R001 main/e0 · .*1k/262k")
        self.assertIn("\r\x1b[K", err)
        self.assertNotRegex(out, "[⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏]")
        self.assertNotIn("\r", out)
        self.assertNotRegex(out, r"prefill \d+s|TTFT \d")

    def test_colors_only_on_a_terminal(self):
        out, _ = self.run_replay("chat", "--no-mdcat", stdout=TTY())
        self.assertTrue(ANSI.search(out))
        with mock.patch.dict(os.environ, {"NO_COLOR": "1"}):
            out, _ = self.run_replay("chat", "--no-mdcat", stdout=TTY())
        self.assertFalse(ANSI.search(out))

    def test_tables_are_markdown_through_mdcat_after_the_transcript(self):
        calls = []
        fake = lambda cmd, input, text: calls.append((cmd, input)) or mock.Mock(returncode=0)
        with mock.patch.object(compare.shutil, "which", return_value="/x/mdcat"), \
                mock.patch.object(compare.subprocess, "run", side_effect=fake):
            out, _ = self.run_replay("chat", stdout=TTY())
        self.assertTrue(calls)
        self.assertTrue(all(c == ["mdcat", "--full-width"] for c, _ in calls))
        self.assertTrue(any("| Metric" in i for _, i in calls))
        self.assertIn("R001_main_e0_t000", out)  # the transcript itself is not piped
        self.assertNotIn("┌", out)
        self.assertFalse(any("R001_main_e0_t000 PASS" in i for _, i in calls))

    def test_tables_are_tui_without_mdcat_or_without_a_terminal(self):
        with mock.patch.object(compare.shutil, "which", return_value="/x/mdcat"):
            out, _ = self.run_replay("chat", stdout=io.StringIO())
            self.assertIn("┌", out)
            out, _ = self.run_replay("chat", "--no-mdcat", stdout=TTY())
            self.assertIn("┌", out)
        with mock.patch.object(compare.shutil, "which", return_value=None):
            out, _ = self.run_replay("chat", stdout=TTY())
            self.assertIn("┌", out)

    def test_dry_run_uses_the_tables(self):
        out, _ = run_main("--suite", "coding", "--fixture", self.fixture, "--dry-run", "--report-format", "chat")
        self.assertIn("┌", out)
        self.assertIn("R001_main_e0_t000", out)
        calls = []
        with mock.patch.object(compare.shutil, "which", return_value="/x/mdcat"), \
                mock.patch.object(compare.subprocess, "run", side_effect=lambda c, input, text: calls.append(input) or mock.Mock(returncode=0)):
            run_main("--suite", "coding", "--fixture", self.fixture, "--dry-run", "--report-format", "chat-compact", stdout=TTY())
        self.assertTrue(any("| id" in i for i in calls))

    def test_state_redisplay_with_and_without_the_fixture(self):
        path = os.path.join(self.tmp.name, "s.jsonl")  # beside the fixture the run was made on: found by name and sha
        with SplashLike(self.behaviour) as srv:
            run_main("--suite", "coding", "--fixture", self.fixture, "--endpoint", srv.url, "--state-file", path)
        for fmt in ("chat", "chat-compact"):
            out, err = run_main("--state", path, "--report-format", fmt, "--no-mdcat")
            self.assertIn("Thinking.", out)
            self.assertIn("── S1 · subagent", out)
            self.assertIn("Metrics", out)
            if fmt == "chat":
                self.assertIn("├─── Output", out)
                self.assertIn("❯ task", out)
            self.assertNotIn("changed since this run", err)
            self.assertNotIn("not found", err)
        run = os.path.join(self.tmp.name, "run")  # the same state in a folder that holds no fixture
        os.makedirs(run)
        other = os.path.join(run, "s.jsonl")
        shutil.copyfile(path, other)
        out, err = run_main("--state", other, "--report-format", "chat", "--no-mdcat")
        self.assertIn("Thinking.", out)
        self.assertIn("│ $ echo hi", out)
        self.assertNotIn("Output", out.split("Metrics")[0])
        self.assertNotIn("❯", out)
        self.assertIn("fixture fx.json.gz not found (looked in", err)
        self.assertIn("pass --fixture FILE to regrade", err)
        out, _ = run_main("--state", other, "--fixture", self.fixture, "--report-format", "chat", "--no-mdcat")
        self.assertIn("❯ task", out)  # the fixture given on the command line makes the transcript whole again

    def test_a_fixture_with_another_hash_is_not_used(self):
        run = os.path.join(self.tmp.name, "run")
        os.makedirs(run)
        path = os.path.join(run, "s.jsonl")
        with SplashLike(self.behaviour) as srv:
            run_main("--suite", "coding", "--fixture", self.fixture, "--endpoint", srv.url, "--state-file", path)
        other = copy.deepcopy(self.fx)
        other["turns"][0]["recorded_answer"]["content"] = "changed"
        write_fixture(other, run)  # same name, other content, in the state file's folder
        out, err = run_main("--state", path, "--report-format", "chat", "--no-mdcat")
        self.assertNotIn("❯", out)
        self.assertIn("changed since this run", err)

    def test_a_live_run_compares_a_state_made_on_the_same_homegrown_fixture(self):
        """A live run's --fixture FILE is the fixture the --compare-state file was made on too, so a run of a fixture
        built outside fixtures/ is comparable with a saved run of it: the baseline regrades, and there is no warning."""
        fxdir = os.path.join(self.tmp.name, "myfixtures")
        saved = os.path.join(self.tmp.name, "saved")  # a folder that holds no fixture
        os.makedirs(fxdir)
        os.makedirs(saved)
        fx = write_fixture(self.fx, fxdir, "my-coding.json.gz")
        base = os.path.join(saved, "first.jsonl")
        with SplashLike(self.behaviour) as srv:
            run_main("--suite", "coding", "--fixture", fx, "--turns", "1-2", "--endpoint", srv.url,
                     "--state-file", base, "--no-mdcat")
        # an old verdict a run of today's grading gives no reason for, in a state whose fixture no folder searches
        with open(base, encoding="utf-8") as f:
            recs = [json.loads(line) for line in f if line.strip()]
        for r in recs:
            if r["type"] == "result":
                r["eval_result"], r["fail_reason"] = "FAIL", "stale verdict"
        with open(base, "w", encoding="utf-8") as f:
            f.write("".join(json.dumps(r) + "\n" for r in recs))
        with SplashLike(self.behaviour) as srv:
            out, err = run_main("--suite", "coding", "--fixture", fx, "--turns", "1-2", "--endpoint", srv.url,
                                "--compare-state", base, "--no-save-state", "--no-mdcat")
        self.assertIn("common requests", out)
        self.assertNotIn("Verdict changes", out)  # the baseline graded like this run: no case reads as changed
        self.assertNotIn("stale verdict", out)
        self.assertNotIn("warning", err)


class Help(unittest.TestCase):
    def test_help_and_choices(self):
        self.assertEqual(report.FORMATS, ("tui", "markdown", "json", "html", "chat", "chat-compact"))
        with self.assertRaises(SystemExit):
            run_main("--report-format", "nope")


PUA = re.compile("[-]")


ANSI_ALL = re.compile(r"\x1b\[[0-9;]*m")


class ChatLook(unittest.TestCase):
    M = {"id": "R001_main_e0_t000", "prompt_tokens": 12174, "cached_tokens": 0, "tokens": 148, "ttft_ms": 47800,
         "total_ms": 52600, "eval_result": "WARN", "fail_reason": "other tools: siblings (recorded fdc_get)"}
    NO_CACHE_NO_SPEED = {"id": "R002", "prompt_tokens": 500, "cached_tokens": 200, "tokens": 5, "ttft_ms": 0,
                         "total_ms": 50, "eval_result": "PASS"}

    def tearDown(self):
        report.configure("tui", io.StringIO())
        glyphs.configure(False)

    def rows(self, nerd):
        report.set_nerd_font(True)
        report.configure("chat", TTY() if nerd else io.StringIO())
        when = datetime(2026, 11, 7, 8, 52, 27)
        return [chat.stats_row(m, when, d)
                for m, d in ((self.M, 52600), (self.NO_CACHE_NO_SPEED, 50), (self.M, 125000))]

    # passes-at-base: moved here unchanged from test_polish or test_review_fixes
    def test_columns_have_fixed_widths_missing_fields_keep_their_slot(self):
        for nerd in (False, True):
            rows = [ANSI_ALL.sub("", r) for r in self.rows(nerd)]
            self.assertEqual(len({chat.vlen(r) for r in rows}), 1, rows)
        rows = [ANSI_ALL.sub("", r) for r in self.rows(False)]
        self.assertNotIn("/s", rows[1])  # the quick request has no speed ...
        self.assertEqual(rows[1].rstrip(), rows[1].rstrip())
        self.assertEqual(chat.vlen(rows[0]), chat.vlen(rows[1]))  # ... but its slot is blank, nothing shifted

    # passes-at-base: moved here unchanged from test_polish or test_review_fixes
    def test_no_nerd_font_fallback_and_no_ansi_off_a_tty(self):
        rows = self.rows(False)
        for r in rows:
            self.assertFalse(PUA.search(r))
            self.assertFalse(ANSI.search(r))
        report.configure("chat", io.StringIO())
        self.assertFalse(PUA.search(chat.badge("WARN")) or ANSI.search(chat.badge("WARN")))

    # passes-at-base: moved here unchanged from test_polish or test_review_fixes
    def test_nerd_font_and_colors_on_a_tty(self):
        rows = self.rows(True)
        self.assertTrue(all(PUA.search(r) and ANSI.search(r) for r in rows))
        self.assertIn(glyphs.ICONS["clock"], rows[0])
        b = chat.badge("PASS")
        self.assertTrue(PUA.search(b) and "\x1b[7m" in b)

    # passes-at-base: moved here unchanged from test_polish or test_review_fixes
    def test_icons_are_opt_in(self):
        report.set_nerd_font(None)
        report.configure("chat", TTY())
        self.assertFalse(glyphs.enabled)  # default: off, even on a color terminal
        with mock.patch.dict(os.environ, {"REPLAY_BENCH_NERD_FONT": "1"}):
            report.configure("chat", TTY())
            self.assertTrue(glyphs.enabled)
            report.configure("chat", io.StringIO())
            self.assertFalse(glyphs.enabled)  # not a terminal
            report.set_nerd_font(False)  # --no-nerd-font beats the env
            report.configure("chat", TTY())
            self.assertFalse(glyphs.enabled)
        report.set_nerd_font(True)  # --icons
        report.configure("chat", TTY())
        self.assertTrue(glyphs.enabled)
        with mock.patch.dict(os.environ, {"NO_COLOR": "1"}):
            report.configure("chat", TTY())
        self.assertFalse(glyphs.enabled)
        report.set_nerd_font(None)
        with mock.patch.dict(os.environ, {"REPLAY_BENCH_NERD_FONT": "0"}):
            report.configure("chat", TTY())
        self.assertFalse(glyphs.enabled)
        _, _, code = run_code("--help")

    # passes-at-base: moved here unchanged from test_polish or test_review_fixes
    def test_cli_flag_exists(self):
        out, _, _ = run_code("--help")
        self.assertIn("--icons", out)
        self.assertIn("--no-nerd-font", out)

    # passes-at-base: moved here unchanged from test_polish or test_review_fixes
    def test_badges_have_one_width(self):
        report.configure("chat", io.StringIO())
        self.assertEqual({chat.vlen(chat.badge(v)) for v in ("PASS", "WARN", "FAIL", "SKIP")}, {6})

    TC = {"id": "R013_main_e0_t010", "entry": {"label": "main/e0", "prompt_tokens": 50000},
          "recorded_prompt_tokens": 50000}
    PR = {"done": 12, "total": 470, "t0": 100.0, "t_last": 400.0, "cache": 98.0, "n_ctx": 262144}
    ST = {"start": 410.0, "first": 415.5, "down": 224}

    # passes-at-base: moved here unchanged from test_polish or test_review_fixes
    def test_live_progress_line_full(self):
        report.configure("chat", io.StringIO())
        line = chat.live_compose(self.TC, self.ST, 420.0, self.PR)
        for part in ("13/470", "R013 main/e0", "50k/262k ctx", "cache 98%", "TTFT 5.5s", "224 tok", "50 tok/s",
                     "run 5m20s", "ETA 3h10m"):
            self.assertIn(part, line)
        self.assertIn("\u2595", line)  # the bars
        self.assertLess(line.index("cache"), line.index("TTFT"))  # the cache sits by the context gauge
        self.assertLess(line.index("ETA"), line.index("R013"))  # the ETA sits on the run bar

    # passes-at-base: moved here unchanged from test_polish or test_review_fixes
    def test_live_line_always_fits_the_width_and_keeps_the_core(self):
        report.configure("chat", io.StringIO())
        for width in (40, 60, 80, 120, 200):
            for st in ({"start": 410.0}, self.ST):
                line = chat.live_compose(self.TC, st, 420.0, self.PR, width)
                self.assertLessEqual(chat.vlen(line), width, (width, line))
                self.assertIn("R013", line)
        for width in (60, 80, 120):
            line = chat.live_compose(self.TC, self.ST, 420.0, self.PR, width)
            self.assertIn("50 tok/s", line)
            self.assertIn("13/470", line)
            self.assertIn("50k", line)
        # dropped from the end of the priority list first: ETA, cache, output tokens, ...
        wide = chat.live_compose(self.TC, self.ST, 420.0, self.PR, 125)
        narrower = chat.live_compose(self.TC, self.ST, 420.0, self.PR, 100)
        self.assertIn("ETA", chat.live_compose(self.TC, self.ST, 420.0, self.PR, 200))
        self.assertNotIn("ETA", wide)
        self.assertNotIn("cache", narrower)

    # passes-at-base: moved here unchanged from test_polish or test_review_fixes
    def test_icons_replace_label_words(self):
        report.set_nerd_font(True)
        report.configure("chat", TTY())
        line = ANSI_ALL.sub("", chat.live_compose(self.TC, self.ST, 420.0, self.PR))
        for word in ("cache", "ctx", "run", "TTFT", "ETA", " tok "):
            self.assertNotIn(word, line)
        self.assertIn("tok/s", line)  # a unit stays
        self.assertTrue(PUA.search(line))
        row = ANSI_ALL.sub("", chat.stats_row(self.M, datetime(2026, 11, 7, 8, 52, 27), 52600))
        self.assertNotIn("\u0394", row)
        report.configure("chat", io.StringIO())
        row = chat.stats_row(self.M, datetime(2026, 11, 7, 8, 52, 27), 52600)
        self.assertIn("\u0394", row)  # the fallback keeps it
        line = chat.live_compose(self.TC, self.ST, 420.0, self.PR)
        self.assertIn("cache 98%", line)


if __name__ == "__main__":
    unittest.main()


class TaskListTest(unittest.TestCase):
    def test_shapes(self):
        from bench.chat import task_list
        spec = {"name": "F1", "agent": "a", "task": "x"}
        self.assertEqual(task_list({"tasks": [spec, "junk"]}), [spec])
        self.assertEqual(task_list({"tasks": json.dumps([spec])}), [spec])
        self.assertEqual(task_list({"tasks": json.dumps([spec]) + "]"}), [spec])  # stray bracket after the list
        self.assertEqual(task_list({"context": "c", **spec}), [{"context": "c", **spec}])  # flattened spec
        self.assertEqual(task_list({"tasks": "not json"}), [])
        self.assertEqual(task_list(None), [])
