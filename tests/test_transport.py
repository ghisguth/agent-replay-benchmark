"""Transport tests: retries, server pauses, stream errors, runaway limits, and api keys.

    python3 -m unittest tests.test_transport
"""

import contextlib
import io
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import isolation  # noqa: E402,F401
from helpers import run_code  # noqa: E402 sys.path is set up above
from test_replay import synthetic_fixture, write_fixture  # noqa: E402
from test_state import SplashLike, behaviour  # noqa: E402

from bench import auth, compare, perf, report, runner, state, telemetry, transport  # noqa: E402
from bench.telemetry import init_acc, normalize  # noqa: E402 sys.path is set up above
from tools import mock_server  # noqa: E402 sys.path is set up above

CONNECT = "Inference failure: [Errno 61] Connection refused"


class Retry(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.fixture = write_fixture(synthetic_fixture(), self.tmp.name)
        self.path = os.path.join(self.tmp.name, "s.jsonl")
        self.addCleanup(lambda: report.configure("tui", io.StringIO()))
        for name, value in (("SERVER_POLL_S", 0.01), ("SERVER_WAIT_S", 0.5)):
            p = mock.patch.object(transport, name, value)
            p.start()
            self.addCleanup(p.stop)

    def run_with_errors(self, errors_for_case, case="R001_main_e0_t000"):
        """Run the synthetic replay; the first `errors_for_case` real attempts of `case` fail with a connect error."""
        real, left = runner.query_model, [errors_for_case]

        def fake(url, model, tc, *a, **k):
            if tc["id"] == case and k.get("max_tokens") is None and left[0] > 0:
                left[0] -= 1
                return {"error": CONNECT}
            return real(url, model, tc, *a, **k)

        with SplashLike(behaviour) as srv, mock.patch.object(runner, "query_model", side_effect=fake):
            out, err, code = run_code("--suite", "coding", "--fixture", self.fixture, "--endpoint", srv.url,
                                      "--state-file", self.path, "--no-mdcat")
        with open(self.path) as f:
            recs = [json.loads(x) for x in f if x.strip()]
        return {r["id"]: r for r in recs if r["type"] == "result"}, err

    def test_connect_failure_then_success_passes(self):
        res, err = self.run_with_errors(1)
        r = res["R001_main_e0_t000"]
        self.assertEqual(r["eval_result"], "PASS")
        self.assertEqual(r["attempts"], 2)
        self.assertEqual(r["retry_errors"], [CONNECT])
        self.assertIn("server unreachable (%s), waiting for it" % CONNECT, err)
        self.assertIn("attempt 2/3", err)
        self.assertTrue(all("attempts" not in x for i, x in res.items() if i != "R001_main_e0_t000"))

    def test_three_failures_fail_as_server(self):
        res, err = self.run_with_errors(5)
        r = res["R001_main_e0_t000"]
        self.assertEqual(r["eval_result"], "FAIL")
        self.assertEqual(r["fail_reason"], "server: " + CONNECT)
        self.assertEqual(r["attempts"], 3)
        self.assertEqual(r["retry_errors"], [CONNECT, CONNECT])
        self.assertIn("attempt 3/3", err)

    def test_http_400_is_not_retried(self):
        calls = []

        def send():
            calls.append(1)
            return {"error": "HTTP 400 Bad Request: context overflow"}

        m = transport.query_with_retry(send, "http://127.0.0.1:1/v1/chat/completions")
        self.assertEqual(len(calls), 1)
        self.assertNotIn("attempts", m)
        self.assertEqual(m["error"], "HTTP 400 Bad Request: context overflow")

    def test_which_errors_are_transient(self):
        for e in (CONNECT, "timeout", "stalled: no data for 300s after 4 lines", "HTTP 503 Service Unavailable"):
            self.assertTrue(transport.is_transient(e), e)
        for e in ("HTTP 400 Bad Request", "HTTP 500 x", "runaway: over 8192 tokens: abc", "timeout (3600s max duration reached)",
                  "Exception: boom"):
            self.assertFalse(transport.is_transient(e), e)

    def test_wait_gives_up_after_the_limit(self):
        with mock.patch.object(transport, "discover_models", return_value=None):
            self.assertFalse(transport.wait_for_server("http://h:1/v1/chat/completions", limit=0.05))

    def test_ctrl_c_during_the_wait_propagates(self):
        with mock.patch.object(transport, "discover_models", side_effect=KeyboardInterrupt), \
                contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(KeyboardInterrupt):
                transport.query_with_retry(lambda: {"error": "timeout"}, "http://h:1/v1/chat/completions")


def result(i, ttft, native, total=None, tokens=100):
    p = 8000 + i * 30000
    return state.result_record({
        "id": "R%03d_main_e0_t%03d" % (i, i), "stream": "main", "kind": "turn", "epoch": 0, "text": "ok",
        "ttft_ms": ttft, "total_ms": total or ttft + 3000, "tokens": tokens, "prompt_tokens": p, "cached_tokens": p - 400,
        "native_ttft_ms": native, "native_prefill_tps": 900.0, "native_decode_tps": 30.0, "eval_result": "PASS",
        "fail_reason": ""})


class Pause(unittest.TestCase):
    def test_rule(self):
        self.assertIsNone(perf.server_paused_ms({"ttft_ms": 50000, "native_ttft_ms": 1000}))  # under 60 s
        self.assertEqual(perf.server_paused_ms({"ttft_ms": 257198, "native_ttft_ms": 16586}), 257198 - 16586)
        self.assertIsNone(perf.server_paused_ms({"ttft_ms": 200000, "native_ttft_ms": 120000}))  # under 2 x native
        self.assertIsNone(perf.server_paused_ms({"ttft_ms": 257198, "native_ttft_ms": None}))
        self.assertIsNone(perf.server_paused_ms({"ttft_ms": 257198, "native_ttft_ms": 1, "error": "x"}))

    def make_state(self, d):
        path = os.path.join(d, "s.jsonl")
        t = {"key": "h:1::m", "backend": "h:1", "name": "m", "url": "http://h:1/v1/chat/completions",
             "n_ctx": 262144, "backend_info": {"kind": "splash", "version": "1a2b3c4d", "build": "x", "details": {}}}
        w = state.StateWriter(path)
        w.write(state.make_header("coding", t, request={"temperature": None, "reasoning_effort": None},
                                  fixture_path=None, argv=[], selection=None, started_at="2026-11-07T10:00:00+00:00"))
        for rec in (result(0, 500, 400), result(1, 600, 500), result(2, 257198, 16586, total=433719, tokens=810)):
            w.write(rec)
        w.write(state.end_record({}))
        w.close()
        return path

    def test_paused_case_leaves_client_figures_and_is_noted(self):
        with tempfile.TemporaryDirectory() as d:
            res = [result(0, 500, 400), result(1, 600, 500), result(2, 257198, 16586, total=433719, tokens=810)]
            s = compare.stats(res)
            self.assertEqual(s["requests"], 3)
            self.assertAlmostEqual(s["ttft_p90"], 0.59, places=2)  # the 257 s TTFT is out
            self.assertAlmostEqual(s["wall_s"], 3.5 + 3.6)
            self.assertAlmostEqual(s["client_tps"], 200 / 6.0, places=1)
            self.assertEqual(s["out"], 1010)  # counts keep every request
            self.assertEqual(s["native_dec_p50"], 30.0)  # server-native figures stay
            self.assertEqual(s["paused_note"], "1 request excluded from client-clock figures: the server paused "
                                               "(client TTFT 257s vs server 16.6s)")
            from bench import results as R
            groups = R.band_groups(res)
            self.assertEqual(sum(perf.context_stats(part)["requests"] for _, part in groups), 3)
            self.assertEqual([perf.context_stats(part)["decode_tps"] for lb, part in groups if lb == "64-96k"], [None])
            self.assertEqual(sum(r["requests"] for r in perf.append_rows([("m", res)])), 2)
            code_out, _, code = run_code("--state", self.make_state(d), "--no-mdcat")
            self.assertEqual(code, 0)
            self.assertIn("1 request excluded from client-clock figures: the server paused", code_out)
            self.assertIn("PASS", code_out)

    def test_no_note_without_pauses(self):
        s = compare.stats([result(0, 500, 400), result(1, 600, 500)])
        self.assertIsNone(s["paused_note"])

    def test_stall_seconds_env(self):
        from bench.transport import _stall_seconds
        with mock.patch.dict(os.environ, {"REPLAY_BENCH_STALL_SECONDS": "120"}, clear=False):
            self.assertEqual(_stall_seconds(), 120.0)
        env = dict(os.environ)
        env.pop("REPLAY_BENCH_STALL_SECONDS", None)
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertEqual(_stall_seconds(), 300.0)


class Stub:
    """Answers every POST with the given SSE chunks (dicts) and [DONE]."""

    def __init__(self, chunks, delay=0.0):
        chunks, delay = list(chunks), delay

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                try:
                    for c in chunks:
                        if delay:
                            time.sleep(delay)  # a server whose first token comes late
                        self.wfile.write(b"data: " + json.dumps(c).encode() + b"\n\n")
                    self.wfile.write(b"data: [DONE]\n\n")
                except (BrokenPipeError, ConnectionResetError):  # the client stopped reading (a runaway cutoff)
                    pass

            def log_message(self, *a):
                pass

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = "http://127.0.0.1:%d/v1/chat/completions" % self.srv.server_address[1]

    def __enter__(self):
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *a):
        self.srv.shutdown()
        self.srv.server_close()


class SilentAfterOneLine:
    """Sends one SSE line, then stays silent until stopped: a server whose handler is gone."""

    def __init__(self):
        self.release = threading.Event()
        release = self.release

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                try:
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
                    release.wait(15)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def log_message(self, *a):
                pass

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = "http://127.0.0.1:%d/v1/chat/completions" % self.srv.server_address[1]

    def __enter__(self):
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *a):
        self.release.set()
        self.srv.shutdown()
        self.srv.server_close()


class StallTimeout(unittest.TestCase):
    """_set_read_timeout reaches into a private attribute chain of http.client: this fails on a Python where it no
    longer bounds the read."""

    def test_silent_server_is_a_stalled_error(self):
        with SilentAfterOneLine() as s, mock.patch.dict(os.environ, {"REPLAY_BENCH_STALL_SECONDS": "1"}):
            t0 = time.time()
            r = transport._send(s.url, {"model": "m", "messages": [], "stream": True}, {}, {})
        self.assertTrue(r["error"].startswith("stalled: no data for 1s after"), r)
        self.assertLess(time.time() - t0, 10)


def send(chunks):
    with Stub(chunks) as s:
        return transport._send(s.url, {"model": "m", "messages": [], "stream": True}, {}, {})


def text_chunk(text):
    return {"object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"content": text}}]}


def tool_chunk(name="", args="", index=0):
    """One tool-call delta: the name rides on the first chunk of its call, the arguments are streamed in pieces."""
    fn = {}
    if name:
        fn["name"] = name
    if args:
        fn["arguments"] = args
    return {"object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": {"tool_calls": [{"index": index, "function": fn}]}}]}


def finish_chunk(reason="tool_calls"):
    return {"choices": [{"index": 0, "delta": {}, "finish_reason": reason}]}


class StreamErrors(unittest.TestCase):
    def test_mtplx_error_chunk(self):
        r = send([text_chunk("par"), {
            "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "error"}],
            "error": {"message": "not enough memory", "type": "server_error", "code": "insufficient_memory"},
            "timings": {"prompt_ms": 0.0, "predicted_ms": 0.0, "prompt_per_second": 0.0,
                        "predicted_per_second": 0.0, "prompt_n": 100, "predicted_n": 5}}])
        self.assertEqual(r, {"error": "server: insufficient_memory: not enough memory"})

    def test_llamacpp_error_only_chunk(self):
        r = send([{"error": {"code": 500, "message": "context overflow", "type": "server_error"}}])
        self.assertEqual(r, {"error": "server: 500: context overflow"})

    def test_error_string_and_missing_fields(self):
        self.assertEqual(send([{"error": "boom"}]), {"error": "server: boom"})
        self.assertEqual(send([{"error": {"type": "oom"}}]), {"error": "server: oom"})
        self.assertEqual(send([{"error": {"foo": 1}}]), {"error": "server: stream error"})

    def test_bare_finish_reason_error(self):
        r = send([{"choices": [{"index": 0, "delta": {}, "finish_reason": "error"}]}])
        self.assertEqual(r, {"error": "server: stream ended with finish_reason error"})

    def test_normal_stream_unaffected(self):
        r = send([text_chunk("hi"), {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}])
        self.assertNotIn("error", r)
        self.assertEqual((r["text"], r["finish_reason"]), ("hi", "stop"))

    def test_not_retried_and_not_double_prefixed(self):
        err = "server: insufficient_memory: x"
        self.assertFalse(transport.is_transient(err))
        calls = []

        def fake():
            calls.append(1)
            return {"error": err}

        m = transport.query_with_retry(fake, "http://x/v1/chat/completions", wait_fn=lambda u: True)
        self.assertEqual((len(calls), m["error"]), (1, err))


class Runaway(unittest.TestCase):
    def test_token_cap_and_time_cap_have_distinct_messages(self):
        chunks = [text_chunk("x" * 100)] * 3
        with Stub(chunks) as s:
            tok = transport._send(s.url, {"stream": True}, {"max_gen_tokens": 10}, {})
            secs = transport._send(s.url, {"stream": True}, {"max_gen_seconds": -1}, {})
        self.assertTrue(tok["error"].startswith("runaway: over 10 tokens"), tok)
        self.assertTrue(secs["error"].startswith("runaway: over -1 s"), secs)
        self.assertEqual((tok["error"].kind, transport.is_transient(tok["error"])), ("runaway", False))

    def test_error_kind_decides_transience(self):
        self.assertTrue(transport.is_transient(transport._error("whatever", "stalled")["error"]))
        self.assertTrue(transport.is_transient(transport._error("HTTP 503 x", "http", 503)["error"]))
        self.assertFalse(transport.is_transient(transport._error("HTTP 400 x", "http", 400)["error"]))


class PrefillCeiling(unittest.TestCase):
    """A depth case carries `prefill_seconds` (bench/cases/depth.py): the seconds cap then counts the generation from
    the first token, and a prefill past the allowance ends the request as a timeout, never a runaway. A case without
    one keeps the fixed clocks (the Runaway tests above)."""

    def test_a_late_first_token_inside_the_prefill_budget_is_not_a_runaway(self):
        # First token 0.2 s in with max_gen_seconds 0.1 s: the seconds cap counts from the first token, so the answer
        # passes. Without the allowance the same request is the Runaway test's.
        with Stub([text_chunk("AMBER-4417-HERON")], delay=0.2) as s:
            r = transport._send(s.url, {"stream": True},
                                {"max_gen_seconds": 0.1, "prefill_seconds": 600}, {})
        self.assertNotIn("error", r, r)
        self.assertEqual(r["text"].strip(), "AMBER-4417-HERON")

    def test_a_prefill_past_the_allowance_is_a_timeout_not_a_runaway(self):
        with Stub([text_chunk("AMBER-4417-HERON")], delay=0.25) as s:
            r = transport._send(s.url, {"stream": True},
                                {"max_gen_seconds": 3600, "prefill_seconds": 0.05}, {})
        self.assertEqual(r["error"].kind, "timeout", r)
        self.assertIn("prefill ceiling", r["error"])


class ToolcallLongArgumentCap(unittest.TestCase):
    """TL04 streams a 300-line file in one argument after some thinking: the transport's default cap cut it on every
    model, so the case carries its own."""

    def test_tl04_with_thinking_and_a_real_token_count_is_not_a_runaway(self):
        from bench.cases.toolcall import TL04_CONTENT, TL04_PATH, TOOLCALL_CASES
        tc = next(c for c in TOOLCALL_CASES if c["id"] == "TL04_LONG_ARGUMENT")
        args = json.dumps({"path": TL04_PATH, "content": TL04_CONTENT})
        think = {"object": "chat.completion.chunk",
                 "choices": [{"index": 0, "delta": {"reasoning_content": "Let me copy the file exactly. " * 350}}]}
        pieces = [args[i:i + 400] for i in range(0, len(args), 400)]
        chunks = ([think, tool_chunk(name="write_file", args=pieces[0])] + [tool_chunk(args=a) for a in pieces[1:]]
                  + [finish_chunk()])
        with Stub(chunks) as s:
            capped = transport._send(s.url, {"stream": True}, {}, {})
            m = transport._send(s.url, {"stream": True}, tc, {})
        self.assertEqual(capped["error"].kind, "runaway")  # the default cap: what every model hit
        self.assertNotIn("error", m)
        self.assertEqual(m["tool_calls"][0]["function"]["arguments"], args)


class ToolCallTokens(unittest.TestCase):
    """A server that reports no output-token count must still account for the tool-call arguments it streamed: a
    coding answer is mostly those, and an answer of only a tool call has no text at all."""

    def test_tool_call_arguments_count_in_the_token_fallback(self):
        args = ["x" * 1000] * 7  # 7000 argument characters ≈ 2000 tokens
        chunks = [tool_chunk(name="write", args=args[0])] + [tool_chunk(args=a) for a in args[1:]] + [finish_chunk()]
        m = send(chunks)
        self.assertNotIn("error", m)
        self.assertEqual(len(m["tool_calls"]), 1)
        self.assertEqual(len(m["tool_calls"][0]["function"]["arguments"]), 7000)
        self.assertEqual(m["tokens"], 2001)  # int(7005 chars / 3.5); with no text it used to be 0

    def test_endless_tool_call_argument_hits_the_token_cap(self):
        args = "y" * 100
        chunks = [tool_chunk(name="write", args=args)] + [tool_chunk(args=args)] * 59
        with Stub(chunks) as s:
            m = transport._send(s.url, {"stream": True}, {"max_gen_tokens": 10}, {})
        self.assertEqual(m["error"].kind, "runaway")
        self.assertTrue(m["error"].startswith("runaway: over 10 tokens: "), m["error"])
        self.assertIn("yyy", m["error"])  # no text at all: the tail shows the arguments that ran away

    # passes-at-base: guards that a server's own count wins over the new character fallback
    def test_a_server_reported_completion_count_is_kept(self):
        chunks = [tool_chunk(name="write", args="z" * 4000), finish_chunk(),
                  {"choices": [], "usage": {"prompt_tokens": 100, "completion_tokens": 9, "total_tokens": 109}}]
        m = send(chunks)
        self.assertEqual(m["tokens"], 9)  # not the ~1142 the character fallback would have guessed


class ApiKey(unittest.TestCase):
    def tearDown(self):
        auth.set_api_key(None)

    def test_configured_key_then_environment_then_dummy(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("OPENAI_API_KEY", None)
            self.assertEqual(auth.api_key(), "not-needed")
            os.environ["OPENAI_API_KEY"] = "env-key"
            self.assertEqual(auth.api_key(), "env-key")
            auth.set_api_key("cli-key")
            self.assertEqual(auth.api_key(), "cli-key")


class ZeroTimings(unittest.TestCase):
    def run_chunks(self, *chunks):
        acc = telemetry.init_acc()
        for c in chunks:
            telemetry.normalize(c, acc)
        telemetry.finalize(acc, 1.0, token_count=5)
        return acc

    def test_all_zero_timings_are_missing(self):
        acc = self.run_chunks({"timings": {"prompt_ms": 0.0, "predicted_ms": 0.0, "prompt_per_second": 0.0,
                                           "predicted_per_second": 0.0, "prompt_n": 100, "predicted_n": 5}})
        for k in ("native_ttft_ms", "native_prefill_tps", "native_decode_tps"):
            self.assertIsNone(acc[k], k)
        self.assertEqual((acc["prompt_tokens"], acc["exact_tokens"]), (100, 5))

    def test_zero_mtplx_stats_are_missing(self):
        acc = self.run_chunks({"mtplx_stats": {"ttft_s": 0.0, "prefill_tok_s": 0.0, "decode_tok_s": 0.0}})
        for k in ("native_ttft_ms", "native_prefill_tps", "native_decode_tps"):
            self.assertIsNone(acc[k], k)

    def test_later_real_values_fill_in_and_positive_kept(self):
        acc = self.run_chunks({"timings": {"prompt_ms": 0.0, "predicted_per_second": 0.0}},
                              {"timings": {"prompt_ms": 250.0, "predicted_per_second": 40.0}})
        self.assertEqual((acc["native_ttft_ms"], acc["native_decode_tps"]), (250.0, 40.0))


class TimingsPrefillTest(unittest.TestCase):
    """prompt_per_second means different things per server; the new-token prefill rate must come out right for each."""

    def test_llamacpp_splash_mtplx(self):
        from bench.telemetry import timings_prefill_tps
        # llama.cpp: prompt_n = new tokens, rate over them
        self.assertAlmostEqual(timings_prefill_tps(
            {"cache_n": 17283, "prompt_n": 527, "prompt_ms": 3480.38, "prompt_per_second": 151.42}, 17810, 17283), 151.42)
        # Splash: prompt_n = whole prompt, rate over new tokens
        self.assertAlmostEqual(timings_prefill_tps(
            {"cache_n": 18080, "prompt_n": 18686, "prompt_ms": 3325.27, "prompt_per_second": 182.24}, 18686, 18080), 182.24)
        # MTPLX: rate over the whole prompt -> recomputed from new tokens
        self.assertAlmostEqual(timings_prefill_tps(
            {"prompt_n": 64155, "prompt_ms": 3579.16, "prompt_per_second": 17924.6}, 64155, 63731), 424 / 3.57916, places=2)
        # cold prompt: raw
        self.assertEqual(timings_prefill_tps({"prompt_n": 100, "prompt_ms": 1000, "prompt_per_second": 100.0}, 100, 0), 100.0)

    def test_old_state_recomputed_on_load(self):
        from bench import state
        m = state._metrics_from_record({"type": "result", "id": "R2", "content": "x", "prompt_tokens": 17810,
                                        "cached_tokens": 17283, "native_prefill_tps": 4.48,
                                        "timings": {"cache_n": 17283, "prompt_n": 527, "prompt_ms": 3480.38,
                                                    "prompt_per_second": 151.42}})
        self.assertAlmostEqual(m["native_prefill_tps"], 151.42)


class LoadOldStateTest(unittest.TestCase):
    """States written before the transport/telemetry fixes are cleaned up on load."""

    def test_zero_native_and_finish_reason_error(self):
        from bench import state
        ok = state._metrics_from_record({"type": "result", "id": "R1", "ttft_ms": 90000, "native_ttft_ms": 0.0,
                                         "native_prefill_tps": 0.0, "native_decode_tps": 0.0,
                                         "server_paused_ms": 90000, "content": "x", "eval_result": "PASS"})
        self.assertIsNone(ok["native_ttft_ms"])
        self.assertIsNone(ok["native_decode_tps"])
        self.assertNotIn("server_paused_ms", ok)
        bad = state._metrics_from_record({"type": "result", "id": "R2", "content": "", "tool_calls": [],
                                          "finish_reason": "error", "eval_result": "FAIL",
                                          "fail_reason": "Empty response (no content and no tool calls)"})
        self.assertEqual(bad["error"], "server: stream ended with finish_reason error")
        self.assertEqual(bad["fail_reason"], bad["error"])


def _reason_chunk(text):
    return {"object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"reasoning_content": text}}]}


class StreamTtfaAndGapsTests(unittest.TestCase):
    def _acc(self, start=100.0):
        return transport._StreamAcc(start, 8192, 600, {})

    def test_reasoning_then_content_ttft_vs_ttfa(self):
        acc = self._acc(100.0)
        acc.feed(_reason_chunk("think 1"), 101.0)
        acc.feed(_reason_chunk("think 2"), 102.5)
        acc.feed(text_chunk("Answer"), 104.0)
        acc.feed(finish_chunk("stop"), 104.1)
        m = acc.finish(4.1)
        self.assertEqual(m["ttft_ms"], 1000)
        self.assertEqual(m["ttfa_ms"], 4000)
        self.assertEqual(m["gaps"]["n"], 2)
        self.assertEqual(m["gaps"]["max_ms"], 1500)
        self.assertEqual(m["gaps"]["over_1s"], 2)

    def test_no_reasoning_ttfa_equals_ttft_and_zero_ttfa_preserved(self):
        acc = self._acc(100.0)
        acc.feed(text_chunk("Hi"), 100.0)
        acc.feed(finish_chunk("stop"), 100.2)
        m = acc.finish(0.2)
        self.assertEqual(m["ttft_ms"], 0)
        self.assertEqual(m["ttfa_ms"], 0)
        self.assertIsNone(m["gaps"])

    def test_inline_think_tags_split_and_leading_whitespace(self):
        acc = self._acc(10.0)
        acc.feed(text_chunk("  \n"), 10.5)
        acc.feed(text_chunk("<thi"), 10.6)
        acc.feed(text_chunk("nk>hmm"), 11.0)
        acc.feed(text_chunk(" still</thi"), 12.0)
        acc.feed(text_chunk("nk>"), 12.5)
        acc.feed(text_chunk("\n\n"), 12.6)
        acc.feed(text_chunk("Actual answer"), 13.0)
        acc.feed(finish_chunk("stop"), 13.1)
        m = acc.finish(3.1)
        self.assertEqual(m["ttft_ms"], 500)
        self.assertEqual(m["ttfa_ms"], 3000)
        self.assertEqual(m["content"], "Actual answer")

    def test_partial_non_think_tag_keeps_ttft_timestamp(self):
        acc = self._acc(10.0)
        acc.feed(text_chunk("<"), 10.5)
        acc.feed(text_chunk("div>hi"), 11.0)
        acc.feed(finish_chunk("stop"), 11.1)
        m = acc.finish(1.1)
        self.assertEqual(m["ttft_ms"], 500)
        self.assertEqual(m["ttfa_ms"], 500)

    def test_reasoning_only_answer_has_none_ttfa(self):
        acc = self._acc(10.0)
        acc.feed(_reason_chunk("only thinking"), 11.0)
        acc.feed(finish_chunk("stop"), 12.0)
        m = acc.finish(2.0)
        self.assertEqual(m["ttft_ms"], 1000)
        self.assertIsNone(m["ttfa_ms"])

        acc2 = self._acc(10.0)
        acc2.feed(text_chunk("<think>inline only"), 11.0)
        acc2.feed(finish_chunk("stop"), 12.0)
        m2 = acc2.finish(2.0)
        self.assertIsNone(m2["ttfa_ms"])

    def test_tool_call_only_answer_has_ttfa(self):
        acc = self._acc(10.0)
        acc.feed(_reason_chunk("plan"), 11.0)
        acc.feed(tool_chunk(name="read", args='{"path": "a.py"}'), 12.5)
        acc.feed(finish_chunk("tool_calls"), 12.6)
        m = acc.finish(2.6)
        self.assertEqual(m["ttft_ms"], 1000)
        self.assertEqual(m["ttfa_ms"], 2500)

    def test_progress_and_unchanged_mtplx_do_not_reset_gap_timer(self):
        acc = self._acc(0.0)
        # First token at 1.0s via mtplx_progress without choices
        acc.feed({"mtplx_progress": {"phase": "generating", "completion_tokens": 0, "heartbeat": True}}, 0.5)
        self.assertIsNone(acc.ttft)
        acc.feed({"mtplx_progress": {"phase": "generating", "completion_tokens": 1}}, 1.0)
        self.assertEqual(acc.ttft, 1.0)
        # Unchanged heartbeat and prompt_progress must not record a gap or reset _last_tok_at
        acc.feed({"mtplx_progress": {"phase": "generating", "completion_tokens": 1, "heartbeat": True}}, 1.8)
        acc.feed({"prompt_progress": {"total": 100, "cache": 0, "processed": 100, "time_ms": 50}}, 2.2)
        acc.feed({"choices": [{"index": 0, "delta": {}}]}, 2.4)
        # Advancing mtplx_progress at 3.5s -> gap from 1.0s = 2500 ms
        acc.feed({"mtplx_progress": {"phase": "generating", "completion_tokens": 2}}, 3.5)
        acc.feed(finish_chunk("stop"), 3.6)
        m = acc.finish(3.6)
        self.assertEqual(m["gaps"]["n"], 1)
        self.assertEqual(m["gaps"]["max_ms"], 2500)
        self.assertEqual(m["gaps"]["over_1s"], 1)

    def test_known_gap_sequence_histogram_percentiles(self):
        acc = self._acc(0.0)
        t = 1.0
        acc.feed(text_chunk("0"), t)
        # 98 fast gaps of 20 ms, then 2 slow gaps of 1500 ms and 2300 ms
        for _ in range(98):
            t += 0.02
            acc.feed(text_chunk("a"), t)
        t += 1.5
        acc.feed(text_chunk("b"), t)
        t += 2.3
        acc.feed(text_chunk("c"), t)
        acc.feed(finish_chunk("stop"), t + 0.01)
        m = acc.finish(t + 0.01)
        g = m["gaps"]
        self.assertEqual(g["n"], 100)
        self.assertEqual(g["max_ms"], 2300)
        self.assertEqual(g["over_1s"], 2)
        self.assertLessEqual(g["p50_ms"], g["p99_ms"])
        self.assertLessEqual(g["p99_ms"], g["max_ms"])
        # Bucket around 20 ms and bucket around 1500-2300 ms
        self.assertTrue(12 <= g["p50_ms"] <= 30, g)
        self.assertTrue(1400 <= g["p99_ms"] <= 2300, g)

    # passes-at-base: guards that result records keep the new fields and old records still load
    def test_state_round_trip_with_and_without_new_fields(self):
        gaps = {"n": 10, "p50_ms": 25, "p99_ms": 120, "max_ms": 150, "over_1s": 0}
        rec = state.result_record({
            "id": "R001_main_e0_t000", "stream": "main", "kind": "turn", "epoch": 0,
            "content": "hi", "tool_calls": [], "ttft_ms": 100, "ttfa_ms": 400, "total_ms": 900,
            "tokens": 12, "prompt_tokens": 500, "cached_tokens": 0, "gaps": gaps,
            "eval_result": "PASS", "fail_reason": "",
        })
        loaded = state._metrics_from_record(json.loads(json.dumps(rec)))
        self.assertEqual(loaded["ttfa_ms"], 400)
        self.assertEqual(loaded["gaps"], gaps)

        legacy = state._metrics_from_record({
            "type": "result", "id": "R002_main_e0_t001", "content": "ok",
            "ttft_ms": 100, "total_ms": 200, "tokens": 5, "eval_result": "PASS",
        })
        self.assertIsNone(legacy.get("ttfa_ms"))
        self.assertIsNone(legacy.get("gaps"))


class ReasoningRepetitionAndSaveTests(unittest.TestCase):
    def _acc(self, save_reasoning=False):
        return transport._StreamAcc(0.0, 32768, 600, {}, save_reasoning=save_reasoning)

    def test_looping_reasoning_crosses_thresholds_and_omits_text_by_default(self):
        from bench import utils
        acc = self._acc(save_reasoning=False)
        acc.feed(_reason_chunk("Let me inspect that config file again.\n" * 200), 0.1)
        acc.feed(finish_chunk("length"), 0.2)
        m = acc.finish(0.2)
        self.assertIn("reasoning_repeat", m)
        self.assertNotIn("reasoning", m)
        self.assertEqual(m["reasoning_repeat"]["top_line_count"], 200)
        self.assertGreaterEqual(m["reasoning_repeat"]["top_line_share"], utils.REPEAT_LINE_SHARE)
        self.assertLess(m["reasoning_repeat"]["zlib_ratio"], utils.REPEAT_ZLIB_RATIO)
        self.assertIsNotNone(utils.repetition_kind(m["reasoning_repeat"]))

    def test_varied_long_reasoning_is_measured_without_crossing_thresholds(self):
        from bench import utils
        acc = self._acc(save_reasoning=False)
        varied = "\n".join(
            "Step %04d: check file_%d.py symbol_%d for discrepancy %d." % (i, i * 3, i * 7, i * 11)
            for i in range(80)
        )
        self.assertGreaterEqual(len(varied), utils.REPEAT_MIN_CHARS)
        acc.feed(_reason_chunk(varied), 0.1)
        acc.feed(text_chunk("Done."), 0.2)
        acc.feed(finish_chunk("stop"), 0.3)
        m = acc.finish(0.3)
        self.assertIn("reasoning_repeat", m)
        self.assertIsNone(utils.repetition_kind(m["reasoning_repeat"]))
        self.assertNotIn("reasoning", m)

    def test_short_reasoning_omits_reasoning_repeat(self):
        acc = self._acc(save_reasoning=False)
        acc.feed(_reason_chunk("Brief thought."), 0.1)
        acc.feed(text_chunk("Done."), 0.2)
        acc.feed(finish_chunk("stop"), 0.3)
        m = acc.finish(0.3)
        self.assertNotIn("reasoning_repeat", m)
        self.assertNotIn("reasoning", m)

    def test_inline_think_and_save_reasoning_toggle(self):
        from bench import utils
        line = "Checking the inline think loop branch.\n"
        acc_off = self._acc(save_reasoning=False)
        acc_off.feed(text_chunk("<think>" + line * 100 + "</think>Final text."), 0.1)
        acc_off.feed(finish_chunk("stop"), 0.2)
        m_off = acc_off.finish(0.2)
        self.assertEqual(m_off["content"], "Final text.")
        self.assertIsNotNone(utils.repetition_kind(m_off["reasoning_repeat"]))
        self.assertNotIn("reasoning", m_off)

        acc_on = self._acc(save_reasoning=True)
        acc_on.feed(_reason_chunk("Delta thought."), 0.1)
        acc_on.feed(text_chunk("<think>Inline thought.</think>Answer."), 0.2)
        acc_on.feed(finish_chunk("stop"), 0.3)
        m_on = acc_on.finish(0.3)
        self.assertEqual(m_on["content"], "Answer.")
        self.assertEqual(m_on["reasoning"], "Delta thought.\nInline thought.")
        self.assertNotIn("<think>", m_on["reasoning"])
        self.assertNotIn("</think>", m_on["reasoning"])


CASE = {"id": "X", "system": "s", "prompt": "p"}


class RawServer:
    """A server answering every chat request with the given SSE lines (bytes), then closing the connection."""

    def __init__(self, test, lines):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"

            def log_message(self, *a):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for line in lines:
                    self.wfile.write(line + b"\n\n")

        httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        httpd.daemon_threads = True
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        test.addCleanup(httpd.server_close)
        test.addCleanup(httpd.shutdown)
        self.url = "http://127.0.0.1:%d/v1/chat/completions" % httpd.server_address[1]


def sse(obj):
    return b"data: " + json.dumps(obj).encode()


class UnfinishedStreamTest(unittest.TestCase):
    # passes-at-base: moved here unchanged from test_polish or test_review_fixes
    def test_mock_stream_cut_short_is_a_server_error(self):
        httpd = mock_server.make_server("generic", drop_stream_end=True)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        url = "http://127.0.0.1:%d/v1/chat/completions" % httpd.server_address[1]
        m = runner.query_model(url, "m", CASE)
        self.assertIn("stream ended without finish_reason", str(m["error"]))
        self.assertEqual(m["error"].kind, "server")

    # passes-at-base: moved here unchanged from test_polish or test_review_fixes
    def test_complete_streams_still_pass(self):
        httpd = mock_server.make_server("generic")
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        m = runner.query_model("http://127.0.0.1:%d/v1/chat/completions" % httpd.server_address[1], "m", CASE)
        self.assertFalse(m.get("error"), m)

    # passes-at-base: moved here unchanged from test_polish or test_review_fixes
    def test_done_without_finish_reason_is_accepted(self):
        srv = RawServer(self, [sse({"choices": [{"index": 0, "delta": {"content": "hi"}}]}), b"data: [DONE]"])
        self.assertFalse(runner.query_model(srv.url, "m", CASE).get("error"))


class NullUsageTest(unittest.TestCase):
    # passes-at-base: moved here unchanged from test_polish or test_review_fixes
    def test_normalize_treats_null_counts_as_absent(self):
        acc = init_acc()
        normalize({"usage": {"prompt_tokens": None, "completion_tokens": None, "total_tokens": 5}}, acc,
                  current_time=1.0, start_time=0.0, ttft=0.5)
        self.assertEqual(acc["exact_tokens"], 0)
        self.assertEqual(acc["prompt_tokens"], 0)

    # passes-at-base: moved here unchanged from test_polish or test_review_fixes
    def test_a_run_with_null_completion_tokens_completes(self):
        srv = RawServer(self, [
            sse({"choices": [{"index": 0, "delta": {"content": "hello there"}}]}),
            sse({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}),
            sse({"choices": [], "usage": {"prompt_tokens": None, "completion_tokens": None}}),
            b"data: [DONE]"])
        m = runner.query_model(srv.url, "m", CASE)
        self.assertFalse(m.get("error"), m)
        self.assertGreater(m["tokens"], 0)


class ErrorKindsAndStreamLines(unittest.TestCase):
    """The error kind a failed request gets decides whether it is retried, waited for or final; these branches had no
    test. urlopen is replaced, so nothing is sent."""

    def send(self, **kw):
        with mock.patch.object(transport.urllib.request, "urlopen", **kw):
            return transport._send("http://127.0.0.1:1/v1/chat/completions", {"stream": True}, {}, {})

    def test_an_unreachable_server_is_a_transient_error(self):  # passes-at-base: uncovered branch
        err = self.send(side_effect=transport.urllib.error.URLError("Connection refused"))["error"]
        self.assertEqual((str(err), err.kind), ("Inference failure: Connection refused", "unreachable"))
        self.assertTrue(transport.is_transient(err))

    def test_silence_before_the_first_line_is_a_timeout_and_after_it_a_stall(self):  # passes-at-base: uncovered branch
        err = self.send(side_effect=TimeoutError())["error"]
        self.assertEqual((str(err), err.kind), ("timeout", "timeout"))

        class GoesQuiet:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def __iter__(self):
                yield b": keepalive"
                raise TimeoutError()

        err = self.send(return_value=GoesQuiet())["error"]
        self.assertEqual((err.kind, str(err).startswith("stalled: no data for")), ("stalled", True))
        self.assertTrue(transport.is_transient(err))

    def test_a_dropped_connection_is_an_exception_and_not_transient(self):  # passes-at-base: uncovered branch
        err = self.send(side_effect=ConnectionResetError("reset by peer"))["error"]
        self.assertEqual((str(err), err.kind), ("Exception: reset by peer", "exception"))
        self.assertFalse(transport.is_transient(err))

    def test_an_http_error_keeps_its_status_even_when_the_body_cannot_be_read(self):  # passes-at-base: uncovered branch
        class Unreadable:
            def read(self, n=-1):
                raise OSError("closed")

            def close(self):
                pass

        http_err = transport.urllib.error.HTTPError("http://x", 500, "Internal Server Error", {}, Unreadable())
        err = self.send(side_effect=http_err)["error"]
        self.assertEqual((str(err), err.kind, err.status), ("HTTP 500 Internal Server Error", "http", 500))
        self.assertFalse(transport.is_transient(err))

    def test_busy_is_decided_from_a_saved_error_text_too(self):  # passes-at-base: uncovered branch
        for text, busy in (("HTTP 429 Too Many Requests", True), ("HTTP 503 Service Unavailable", True),
                           ("HTTP 500 oops", False), ("Inference failure: refused", False)):
            self.assertEqual(transport.is_busy_error(text), busy, text)

    def test_a_route_is_rejected_by_status_or_by_an_empty_answer(self):  # passes-at-base: uncovered branch
        rejected = transport._route_rejected
        self.assertTrue(rejected({"error": "HTTP 404 Not Found"}))
        self.assertTrue(rejected({"error": "HTTP 405"}))
        self.assertFalse(rejected({"error": "HTTP 500 boom"}))
        self.assertTrue(rejected({"text": "", "tool_calls": None}))  # a 200 with nothing in it
        for answer in ({"text": "hi"}, {"tool_calls": [{}]}, {"prompt_tokens": 5}, {"tokens": 3}):
            self.assertFalse(rejected(answer), answer)

    def test_a_server_that_never_comes_back_ends_the_retries(self):  # passes-at-base: uncovered branch
        calls = []

        def send():
            calls.append(1)
            return {"error": transport.TransportError("Inference failure: refused")}

        with contextlib.redirect_stderr(io.StringIO()):
            m = transport.query_with_retry(send, "http://x/v1/chat/completions", wait_fn=lambda url: False)
        self.assertEqual(len(calls), 1)
        self.assertIn("no answer for", m["error"])
        self.assertTrue(m["error"].startswith("server: Inference failure: refused"))

    def test_lines_that_are_not_json_objects_are_skipped(self):  # passes-at-base: uncovered branch
        state = {"lines": 0}
        acc = transport._StreamAcc(time.time(), 8192, 600, state)
        lines = [b"data: {broken", b"data: [1, 2]", b": comment", b'data: {"choices": [{"delta": {"content": "ok"}}]}',
                 b"data: [DONE]"]
        failure, last, done = transport._consume_stream(iter(lines), acc, state, time.time())
        self.assertIsNone(failure)
        self.assertTrue(done)
        self.assertEqual(acc.text, "ok")
        self.assertEqual(last, {"choices": [{"delta": {"content": "ok"}}]})

    def test_an_answer_longer_than_an_hour_is_cut(self):  # passes-at-base: uncovered branch
        state = {"lines": 0}
        acc = transport._StreamAcc(0.0, 8192, 600, state)
        failure, _, done = transport._consume_stream(iter([b"data: {}"]), acc, state, time.time() - 3601)
        self.assertEqual((failure["error"].kind, done), ("timeout", False))
        self.assertIn("3600s", str(failure["error"]))

    def test_an_unreadable_chunk_size_falls_back_to_the_default(self):  # passes-at-base: uncovered branch
        snap = {"in_flight": [{"request_id": "r1", "prefill_state": {
            "phase": "chunk", "tokens_total": 1000, "tokens_done": 500, "cached_tokens": 100, "elapsed_s": 1.5,
            "chunk_size": "many"}}]}
        self.assertEqual(transport.mtplx_pp(snap, "r1")["chunk"], 2048)
        snap["in_flight"][0]["prefill_state"]["chunk_size"] = 512
        self.assertEqual(transport.mtplx_pp(snap, "r1")["chunk"], 512)


if __name__ == "__main__":
    unittest.main()
