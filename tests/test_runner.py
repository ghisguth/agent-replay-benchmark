"""The run loop (bench/runner.py): the live line, Ctrl+C and error handling with an `end` record, fsync and loading
interrupted states. A mock Splash on 127.0.0.1 and synthetic states.

    python3 -m unittest tests.test_runner
"""

import contextlib
import io
import json
import os
import signal
import sys
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import isolation  # noqa: F401 imported for its effect on every test
from helpers import run_code
from test_replay import synthetic_fixture, write_fixture
from test_report import write_state
from test_state import SplashLike, behaviour

from bench import report, runner, state
from bench.cases import depth as depth_cases
from bench.cases import replay as replay_cases
from tools import mock_server


class Run(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.fixture = write_fixture(synthetic_fixture(), self.tmp.name)
        self.path = os.path.join(self.tmp.name, "s.jsonl")
        self.addCleanup(lambda: report.configure("tui", io.StringIO()))

    def run_replay(self, srv, *extra):
        return run_code("--suite", "coding", "--fixture", self.fixture, "--endpoint", srv.url,
                        "--state-file", self.path, *extra)

    def records(self):
        with open(self.path, encoding="utf-8") as f:
            return [json.loads(x) for x in f if x.strip()]

    def failing_after(self, n, exc):
        real, calls = runner.query_model, []

        def fake(*a, **k):
            calls.append(1)
            if len(calls) > n:
                raise exc
            return real(*a, **k)
        return mock.patch.object(runner, "query_model", side_effect=fake)

    # passes-at-base: moved here unchanged from test_polish or test_review_fixes
    def test_ctrl_c_writes_interrupted_end_and_reports_everything(self):
        for fmt_ in ("tui", "markdown", "chat"):
            if os.path.exists(self.path):
                os.remove(self.path)
            with SplashLike(behaviour) as srv, self.failing_after(4, KeyboardInterrupt()):  # warmup + 3 cases
                out, err, code = self.run_replay(srv, "--report-format", fmt_, "--no-mdcat")
            self.assertEqual(code, 130, fmt_)
            recs = self.records()
            self.assertEqual([r["type"] for r in recs], ["run"] + ["result"] * 3 + ["end"])
            end = recs[-1]
            self.assertTrue(end["interrupted"])
            self.assertEqual(end["reason"], "Ctrl+C")
            self.assertEqual(end["cases"], 3)
            self.assertRegex(out, r"Interrupted\*{0,2} \(Ctrl\+C\) after 3 requests")
            self.assertIn("Metrics", out)  # the reports of the finished cases
            self.assertIn("R003_main_e0_t001", out)
            self.assertIn("interrupted", out.lower() if fmt_ != "markdown" else out.lower())

    # passes-at-base: moved here unchanged from test_polish or test_review_fixes
    @unittest.skipIf(os.name == "nt", "os.kill(SIGINT) terminates the whole process on Windows")
    def test_a_real_sigint_aborts_the_request_in_flight(self):
        gate = threading.Event()
        seen = []

        def blocking(payload):
            seen.append(1)
            if len(seen) == 4:  # the third case: hang until the test is over
                gate.wait(20)
            return behaviour(payload)

        timer = None
        with SplashLike(blocking) as srv:
            def kill():
                while len(seen) < 4:
                    time.sleep(0.05)
                time.sleep(0.2)
                os.kill(os.getpid(), signal.SIGINT)
            timer = threading.Thread(target=kill, daemon=True)
            timer.start()
            try:
                out, err, code = self.run_replay(srv)
            finally:
                gate.set()
        self.assertEqual(code, 130)
        recs = self.records()
        self.assertEqual(sum(r["type"] == "result" for r in recs), 2)  # the in-flight request is not a result
        self.assertTrue(recs[-1]["interrupted"])
        self.assertRegex(out, r"Interrupted\*{0,2} \(Ctrl\+C\) after 2 requests")

    # passes-at-base: moved here unchanged from test_polish or test_review_fixes
    def test_second_ctrl_c_exits_at_once(self):
        with runner._interrupt_guard():
            first = signal.getsignal(signal.SIGINT)
            with self.assertRaises(KeyboardInterrupt):
                first(signal.SIGINT, None)
            second = signal.getsignal(signal.SIGINT)
            self.assertIs(second, runner._hard_exit)
            with mock.patch.object(runner.os, "_exit") as ex, contextlib.redirect_stderr(io.StringIO()):
                second(signal.SIGINT, None)
            ex.assert_called_once_with(130)

    # passes-at-base: moved here unchanged from test_polish or test_review_fixes
    def test_exception_in_the_loop(self):
        with SplashLike(behaviour) as srv, self.failing_after(3, RuntimeError("boom")):
            out, err, code = self.run_replay(srv)
        self.assertEqual(code, 1)
        end = self.records()[-1]
        self.assertTrue(end["interrupted"])
        self.assertIn("RuntimeError: boom", end["reason"])
        self.assertIn("Traceback", err)
        self.assertIn("Metrics", out)
        self.assertRegex(out, r"Interrupted\*{0,2} \(error: RuntimeError: boom\)")

    # passes-at-base: moved here unchanged from test_polish or test_review_fixes
    def test_clean_run_end_record_and_one_state_line_at_the_end(self):
        with SplashLike(behaviour) as srv:
            out, err, code = self.run_replay(srv)
        self.assertEqual(code, 0)
        end = self.records()[-1]
        self.assertFalse(end["interrupted"])
        self.assertNotIn("reason", end)
        self.assertEqual(out.count(self.path), 1)
        self.assertEqual(out.count("state:"), 1)

    # passes-at-base: moved here unchanged from test_polish or test_review_fixes
    def test_every_state_line_is_fsynced(self):
        with mock.patch.object(state.os, "fsync") as fs:
            w = state.StateWriter(os.path.join(self.tmp.name, "f.jsonl"))
            w.write({"type": "run"})
            w.flush()
            w.write({"type": "end"})
            w.close()
        self.assertEqual(fs.call_count, 2)

    # passes-at-base: moved here unchanged from test_polish or test_review_fixes
    def test_interrupted_and_unfinished_states_load(self):
        write_state(self.path, "m", n=3)
        recs = self.records()
        recs[-1] = state.end_record({}, interrupted="Ctrl+C")
        with open(self.path, "w", encoding="utf-8") as f:
            f.write("".join(json.dumps(r) + "\n" for r in recs))
        out, _, code = run_code("--state", self.path)
        self.assertEqual(code, 0)
        self.assertRegex(out, r"Interrupted\*{0,2} \(Ctrl\+C\)")
        with open(self.path, "w", encoding="utf-8") as f:  # no end record at all (killed run), and a torn last line
            f.write("".join(json.dumps(r) + "\n" for r in recs[:-1]) + '{"type": "res')
        out, _, code = run_code("--state", self.path)
        self.assertEqual(code, 0)
        self.assertIn("R002_main_e0_t002", out)
        self.assertNotIn("Interrupted", out)


class WarmupFailureTest(unittest.TestCase):
    # passes-at-base: moved here unchanged from test_polish or test_review_fixes
    def test_failed_warmup_warns_once_and_columns_come_from_the_first_result(self):
        from unittest import mock

        from helpers import run_code

        from bench import transport
        httpd = mock_server.make_server("generic")
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        url = "http://127.0.0.1:%d/v1" % httpd.server_address[1]
        real = runner.query_model

        def fake(u, model, tc, **kw):
            if kw.get("max_tokens") == 256:
                return transport._error("boom", "server")
            return real(u, model, tc, **kw)
        with tempfile.TemporaryDirectory() as d, mock.patch.object(runner, "query_model", side_effect=fake):
            out, err, code = run_code("--suite", "smoke", "--endpoint", url, "--test", "TC01_GIT_COMMIT",
                                      "--state-file", os.path.join(d, "s.jsonl"))
        self.assertEqual(code, 0, err)
        warnings = [x for x in err.splitlines() if x.startswith("warning: warmup")]
        self.assertEqual(len(warnings), 1, err)
        self.assertIn("boom", warnings[0])
        self.assertIn("Prefill", out)  # the In / Out / C% / Prefill columns: the first real result reported counts


class AnswerClock(unittest.TestCase):
    """The depth answer clock is a run setting: 120 s with thinking off, the replay reserve with it on, decided next
    to the suite cap and handed over on a copy of the case. The memoised case never holds it."""

    def test_answer_seconds_per_thinking(self):
        self.assertEqual(runner._suite_answer_seconds("depth", "off"), depth_cases.ANSWER_SECONDS)
        self.assertEqual(runner._suite_answer_seconds("depth", None), depth_cases.ANSWER_SECONDS)
        self.assertEqual(runner._suite_answer_seconds("depth", "on"), replay_cases.MAX_GEN_SECONDS)
        self.assertIsNone(runner._suite_answer_seconds("smoke", "off"))

    def test_case_for_send_copies_the_clock_and_leaves_the_memo_alone(self):
        case = depth_cases.build_case("DP_008K_P10")
        ctx = SimpleNamespace(answer_seconds=depth_cases.ANSWER_SECONDS, count_routes={}, request_settings={},
                              reasoning_effort=None, thinking=None, temperature=None, seed=None)
        target = {"key": "k", "name": "mock-model",  # nothing listens on port 1: the probe fails at once
                  "url": "http://127.0.0.1:1/v1/chat/completions"}
        send = runner._case_for_send(ctx, target, case)
        self.assertIsNot(send, case)
        self.assertEqual(send["max_gen_seconds"], depth_cases.ANSWER_SECONDS)
        self.assertEqual(send["id"], "DP_008K_P10")
        self.assertNotIn("max_gen_seconds", case)  # the memoised case is never mutated
        self.assertNotIn("prompt_tokens_counted", send)  # no route answered: the estimate stays
        plain = {"id": "TC01_GIT_COMMIT"}
        self.assertIs(runner._case_for_send(ctx, target, plain), plain)


class DepthTierSelection(unittest.TestCase):
    """A depth-1m run records its tier in the header's selection, so the leaderboard groups it apart from the base
    run; a base depth run records what it records today (None), and a replay run keeps its own selection."""

    def test_replay_selection_records_the_depth_tier(self):
        self.assertIsNone(runner._replay_selection(None, None, "depth", "base"))
        for tier in ("1m", "1m-full"):
            self.assertEqual(runner._replay_selection(None, None, "depth", tier),
                             {"max_context": None, "no_subagents": False, "turns": None, "depth_tier": tier})
        self.assertIsNone(runner._replay_selection(None, None, "smoke", "1m"))  # the tier is the depth suite's
        sel = {"max_context": 128000, "no_subagents": True, "turns": [1, 5]}
        self.assertEqual(runner._replay_selection(sel, None, "coding", "base"), dict(sel))


class CountPayload(unittest.TestCase):
    """The token-count request carries exactly the payload query_model would send for the case, minus stream and
    stream_options: the recorded Splash capture of DP_008K_P10."""

    def test_suite_payload_equals_the_recorded_count_payload(self):
        case = depth_cases.build_case("DP_008K_P10")
        payload = runner._suite_payload("unsloth/Qwen4-35B-A3B-GGUF:UD-Q8_K_XL", case, 64, None, "off", None, None)
        payload.pop("stream")
        payload.pop("stream_options")
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "splash_count_payload_dp8k.json")
        with open(path, encoding="utf-8") as f:
            recorded = json.load(f)
        self.assertEqual(payload, recorded)


class ProbeCountRoute(unittest.TestCase):
    """`_probe_count_route` finds a target's count route before its live table opens and prints the one line about
    it -- what the server did, or why the run keeps the ~ estimate. `_count_case_tokens` itself never prints."""

    def setUp(self):
        for name in ("DIM", "RST"):  # the line is dim-wrapped; with the codes off the text is what the test pins
            patcher = mock.patch.object(runner.Clr, name, "")
            patcher.start()
            self.addCleanup(patcher.stop)
        self.lines = []
        patcher = mock.patch.object(runner.report, "info", side_effect=self.lines.append)
        patcher.start()
        self.addCleanup(patcher.stop)
        patcher = mock.patch.object(runner.backend, "count_prompt_tokens", return_value=(6294, "count_tokens"))
        self.stub = patcher.start()
        self.addCleanup(patcher.stop)

    def ctx(self, **kw):
        base = {"mode": "depth", "count_routes": {}, "resume": None,
                "test_cases": [depth_cases.build_case("DP_008K_P50")],  # the selection's first, smallest case
                "request_settings": {}, "reasoning_effort": None, "thinking": None, "temperature": None, "seed": None}
        base.update(kw)
        return SimpleNamespace(**base)

    @property
    def target(self):
        return {"key": "k", "name": "mock-model", "url": "http://127.0.0.1:1/v1/chat/completions"}

    def test_counted_count_tokens_line(self):
        runner._probe_count_route(self.ctx(), self.target)
        self.assertEqual(self.lines, ["prompt tokens of mock-model: counted by the server "
                                      "(/chat/completions/count_tokens)"])

    def test_counted_input_tokens_line(self):
        self.stub.return_value = (6294, "input_tokens")
        runner._probe_count_route(self.ctx(), self.target)
        self.assertEqual(self.lines, ["prompt tokens of mock-model: counted by the server "
                                      "(/chat/completions/input_tokens)"])

    def test_counted_tokenize_line(self):
        self.stub.return_value = (6294, "tokenize")
        runner._probe_count_route(self.ctx(), self.target)
        self.assertEqual(self.lines, ["prompt tokens of mock-model: counted by the server "
                                      "(/apply-template + /tokenize)"])

    def test_no_route_line(self):
        self.stub.return_value = (None, "none")
        runner._probe_count_route(self.ctx(), self.target)
        self.assertEqual(self.lines, ["prompt tokens of mock-model: ~ estimate "
                                      "(the server offers no count route)"])

    def test_failed_route_line(self):
        self.stub.return_value = (None, "count_tokens")  # the route exists but did not answer: kept for the next case
        runner._probe_count_route(self.ctx(), self.target)
        self.assertEqual(self.lines, ["prompt tokens of mock-model: ~ estimate "
                                      "(/chat/completions/count_tokens did not answer; tried again on each case)"])

    def test_prints_once_per_target_key(self):
        ctx = self.ctx()
        runner._probe_count_route(ctx, self.target)
        runner._probe_count_route(ctx, self.target)  # the route is known: nothing is counted, nothing is printed
        self.assertEqual(len(self.lines), 1)
        self.assertEqual(self.stub.call_count, 1)
        self.assertEqual(ctx.count_routes, {"k": "count_tokens"})

    def test_non_depth_mode_sends_nothing(self):
        runner._probe_count_route(self.ctx(mode="smoke"), self.target)
        self.stub.assert_not_called()
        self.assertEqual(self.lines, [])

    def test_resume_with_an_empty_todo_sends_nothing(self):
        runner._probe_count_route(self.ctx(resume={"todo": [], "loaded": {}}), self.target)
        self.stub.assert_not_called()
        self.assertEqual(self.lines, [])

    def test_count_case_tokens_never_prints(self):
        self.stub.return_value = (None, "count_tokens")
        count = runner._count_case_tokens(self.ctx(), self.target, depth_cases.build_case("DP_008K_P50"))
        self.assertIsNone(count)
        self.assertEqual(self.lines, [])  # at BASE this printed `token counts: count_tokens` inside the table


if __name__ == "__main__":
    unittest.main()
