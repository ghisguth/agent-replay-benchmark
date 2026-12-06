"""JSONL state: round trip, crash safety, several models in one file, auto naming, old JSON states, and a full mock
run (header, results with Splash-style telemetry, --state re-display, divergence). Mock servers only, on 127.0.0.1.

    python3 -m unittest tests.test_state
"""

import contextlib
import gzip
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import threading
import unittest
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import isolation  # noqa: E402,F401
from helpers import run_code  # noqa: E402 the tests folder is on sys.path above
from test_backend import SPLASH  # noqa: E402
from test_replay import no_sidecar_warning, synthetic_fixture, write_fixture  # noqa: E402 the root is on sys.path above

import replay_bench  # noqa: E402
from bench import baseline, compare, state, utils  # noqa: E402 the repo root is put on sys.path above
from bench import results as R  # noqa: E402
from bench.display import display_state  # noqa: E402
from bench.utils import UserError  # noqa: E402

SPLASH_METRICS = {
    "prefill": {"tokens": 50}, "decode": {"tokens": 6},
    "request_latency": {"start_to_first_token_ms": 120.0, "first_token_to_done_ms": 80.0, "wall_ms": 210.0,
                        "ttft_ms": 130.0, "stream_tokens_per_second": 75.0},
    "cache": {"status": "hit", "matched_tokens": 50, "deduplicated_tokens": 0, "lane": 0},
    "speculation": {"drafted_tokens": 12, "accepted_draft_tokens": 9, "cycles": 4},
}
SPLASH_TIMINGS = {"prompt_n": 100, "prompt_ms": 120.0, "prompt_per_second": 416.0, "predicted_n": 7,
                  "predicted_ms": 80.0, "predicted_per_second": 75.0, "cache_n": 50, "draft_n": 12,
                  "draft_n_accepted": 9}


class SplashLike:
    """Mock of Splash: GET routes of the real shapes, streaming chat completions whose final chunk carries usage,
    timings and metrics (server/dialects/openai.py), plus reasoning deltas."""

    def __init__(self, behaviour):
        self.behaviour = behaviour
        self.requests = []
        outer = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"

            def log_message(self, *a):
                pass

            def do_GET(self):
                if self.path not in SPLASH:
                    self.send_response(404)
                    self.end_headers()
                    return
                body = json.dumps(SPLASH[self.path]).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                try:
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError):
                    return

            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append(payload)
                spec = outer.behaviour(payload)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                chunks = [{"choices": [{"delta": {"role": "assistant"}}]}]
                chunks.append({"choices": [{"delta": {"reasoning_content": "hmm, let me think. "}}]})
                chunks.append({"choices": [{"delta": {"content": spec.get("text", "")}}]})
                for idx, (name, args) in enumerate(spec.get("calls", [])):
                    chunks.append({"choices": [{"delta": {"tool_calls": [{
                        "index": idx, "id": "call_%d" % idx, "type": "function",
                        "function": {"name": name, "arguments": args}}]}}]})
                chunks.append({"choices": [{"delta": {}, "finish_reason": "tool_calls" if spec.get("calls") else "stop"}]})
                chunks.append({"choices": [], "usage": {"prompt_tokens": 100 * len(payload["messages"]),
                                                        "completion_tokens": 7,
                                                        "completion_tokens_details": {"reasoning_tokens": 3},
                                                        "prompt_tokens_details": {"cached_tokens": 50}},
                               "timings": SPLASH_TIMINGS, "metrics": SPLASH_METRICS})
                try:
                    for c in chunks:
                        self.wfile.write(b"data: " + json.dumps(c).encode() + b"\n\n")
                    self.wfile.write(b"data: [DONE]\n\n")
                except (BrokenPipeError, ConnectionResetError):
                    return

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.httpd.daemon_threads = True
        self.url = "http://127.0.0.1:%d/v1" % self.httpd.server_address[1]

    def __enter__(self):
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *a):
        self.httpd.shutdown()
        self.httpd.server_close()


SUMMARY = ("A summary of the work so far. " * 40).strip()


def behaviour(payload):
    if payload.get("tool_choice") == "none":
        return {"text": SUMMARY}
    if payload.get("max_tokens") == 256:
        return {"text": "feat: x"}
    return {"text": "Thinking.", "calls": [("bash", '{"x":1}')]}


def run_main(*argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        replay_bench.main(list(argv))
    return out.getvalue()


def lines(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


TARGET = {"key": "h:1::m", "backend": "h:1", "name": "m", "url": "http://h:1/v1/chat/completions", "n_ctx": 4096,
          "backend_info": {"kind": "splash", "version": "1a2b3c4d", "build": "src-x", "details": {}}}


def metrics(i, **kw):
    m = {"id": "C%02d" % i, "text": "hello", "content": "hello", "ttft_ms": 10, "total_ms": 20, "tokens": 5,
         "prompt_tokens": 100, "cached_tokens": 0, "native_ttft_ms": None, "native_prefill_tps": None,
         "native_decode_tps": None, "eval_result": "PASS", "fail_reason": "", "notes": []}
    m.update(kw)
    return m


class Format(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "s.jsonl")

    def write(self, target=TARGET, n=3, end=True):
        w = state.StateWriter(self.path)
        w.write(state.make_header("smoke", target, request={"temperature": 0.0}, argv=["--suite", "smoke"]))
        raw = {}
        for i in range(n):
            raw["C%02d" % i] = metrics(i)
            w.write(state.result_record(raw["C%02d" % i]))
        if end:
            w.write(state.end_record(raw))
        w.close()

    def test_round_trip(self):
        calls = [{"id": "c1", "type": "function", "function": {"name": "bash", "arguments": "{}"}}]
        w = state.StateWriter(self.path)
        w.write(state.make_header("smoke", TARGET))
        m = metrics(0, text="prose\n" + json.dumps(calls), content="prose", tool_calls=calls, finish_reason="tool_calls",
                    usage={"prompt_tokens": 100}, metrics=SPLASH_METRICS, reasoning_chars=18, reasoning_tokens=3)
        w.write(state.result_record(m))
        w.close()
        raw, keys = state.load_state(self.path)
        self.assertEqual(keys[0]["key"], "h:1::m")
        self.assertEqual((keys[0]["backend"], keys[0]["name"], keys[0]["n_ctx"]), ("h:1", "m", 4096))
        self.assertEqual(keys[0]["url"], "http://h:1/v1/chat/completions")
        got = raw["h:1::m"]["C00"]
        self.assertEqual(got, m)  # the runner's shape comes back, "text" rebuilt
        self.assertNotIn("text", lines(self.path)[1])  # one copy of the answer on disk
        self.assertEqual(lines(self.path)[1]["metrics"]["speculation"]["cycles"], 4)

    def test_header_fields(self):
        self.write()
        h = lines(self.path)[0]
        self.assertEqual((h["type"], h["schema"], h["suite"], h["model"], h["n_ctx"]), ("run", 1, "smoke", "m", 4096))
        self.assertEqual(h["endpoint"], "http://h:1/v1")
        self.assertEqual(h["server"]["version"], "1a2b3c4d")
        self.assertEqual(h["request"], {"temperature": 0.0, "reasoning_effort": None, "thinking": None, "seed": None})
        self.assertEqual(h["argv"], ["--suite", "smoke"])
        self.assertRegex(h["started_at"], r"^\d{4}-\d\d-\d\dT")
        self.assertIsNone(h["fixture"])
        self.assertEqual(lines(self.path)[-1]["counts"], {"PASS": 3})

    def test_old_header_without_thinking_loads(self):
        self.write()
        recs = lines(self.path)
        del recs[0]["request"]["reasoning_effort"]  # an older header
        with open(self.path, "w", encoding="utf-8") as f:
            f.write("".join(json.dumps(r) + "\n" for r in recs))
        raw, keys = state.load_state(self.path)
        self.assertEqual(sorted(raw[keys[0]["key"]]), ["C00", "C01", "C02"])
        self.assertIsNone(lines(self.path)[0]["request"].get("thinking"))
        self.assertEqual(R.sampling_text(lines(self.path)[0]["request"]), "temperature 0.0, reasoning effort none sent")
        self.assertIn("thinking off", R.sampling_text({"thinking": "off"}))

    def test_crash_keeps_everything_so_far(self):
        self.write(end=False)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write('{"type": "result", "id": "C03", "te')  # torn by a crash
        raw, keys = state.load_state(self.path)
        self.assertEqual(sorted(raw["h:1::m"]), ["C00", "C01", "C02"])
        self.assertEqual(baseline.load_baseline(self.path).pick("h:1", "m")["C01"]["eval_result"], "PASS")

    def test_every_line_is_on_disk_before_close(self):
        w = state.StateWriter(self.path)
        w.write(state.make_header("smoke", TARGET))
        w.write(state.result_record(metrics(0)))
        w.flush()
        raw, _ = state.load_state(self.path)  # read while the writer is still open
        self.assertEqual(list(raw["h:1::m"]), ["C00"])
        w.close()

    def test_several_models_in_one_file(self):
        self.write()
        other = dict(TARGET, key="h:1::n", name="n")
        w = state.StateWriter(self.path)  # appends
        w.write(state.make_header("smoke", other))
        w.write(state.result_record(metrics(7, eval_result="FAIL")))
        w.write(state.make_header("smoke", TARGET))  # the same model again in the same file
        w.write(state.result_record(metrics(8)))
        w.close()
        raw, keys = state.load_state(self.path)
        self.assertEqual([k["key"] for k in keys], ["h:1::m", "h:1::n", "h:1::m#2"])
        self.assertEqual(sorted(raw["h:1::m"]), ["C00", "C01", "C02"])
        self.assertEqual(list(raw["h:1::n"]), ["C07"])
        self.assertEqual(list(raw["h:1::m#2"]), ["C08"])
        labels = [e["label"] for e in compare.entries_from_run(keys, raw)]
        self.assertEqual(labels, ["m", "n", "m #2"])

    def test_not_a_state_file(self):
        with open(self.path, "w", encoding="utf-8") as f:
            f.write("hello\n")
        with self.assertRaises(ValueError):
            state.load_state(self.path)

    def test_naming(self):
        when = datetime(2026, 11, 7, 12, 30, 5)
        p = state.default_path("states", TARGET["backend_info"], "unsloth/Qwen3.6 27B (Q4)", "coding", when)
        self.assertEqual(p, os.path.join("states", "splash-1a2b3c4d_unsloth-Qwen3.6-27B-Q4_coding_20261107-123005.jsonl"))
        p = state.default_path(self.tmp.name, {"kind": "generic", "version": None}, "m", "smoke", when)
        self.assertTrue(p.endswith("generic_m_smoke_20261107-123005.jsonl"))
        open(p, "w", encoding="utf-8").close()
        p3 = state.default_path("states", TARGET["backend_info"], "m", "coding", when, {"temperature": 0.6, "reasoning_effort": "low"})
        self.assertRegex(p3, r"splash-1a2b3c4d_m_coding_t0\.6_e-low_\d{8}-\d{6}\.jsonl$")
        p5 = state.default_path("states", TARGET["backend_info"], "m", "coding", when,
                                {"temperature": 0.6, "reasoning_effort": "low", "thinking": "off"})
        self.assertRegex(p5, r"_coding_t0\.6_e-low_think-off_\d{8}-\d{6}\.jsonl$")
        self.assertIn("_think-on_", state.default_path("states", TARGET["backend_info"], "m", "coding", when, {"thinking": "on"}))
        p4 = state.default_path("states", TARGET["backend_info"], "m", "coding", when, {"temperature": 0.0})
        self.assertIn("_coding_t0_", p4)  # greedy is given, so it is named
        p2 = state.default_path(self.tmp.name, {"kind": "generic", "version": None}, "m", "smoke", when)
        self.assertTrue(p2.endswith("_20261107-123005-2.jsonl"))  # never an existing file
        self.assertEqual(state.slug("a/b\\c:d"), "a-b-c-d")

    def test_model_label_and_file_slug(self):
        mi = {"quant": "Q4_K_M"}
        # Appended once
        self.assertEqual(state.model_label("qwen3.8:27b-256k", mi), "qwen3.8:27b-256k \u00b7 Q4_K_M")
        self.assertEqual(state.model_file_slug("qwen3.8:27b-256k", mi), "qwen3.8-27b-256k-Q4_K_M")

        # Not doubled if already in model name (case-insensitive)
        self.assertEqual(state.model_label("qwen3.8:27b-256k-Q4_K_M", mi), "qwen3.8:27b-256k-Q4_K_M")
        self.assertEqual(state.model_label("qwen3.8:27b-256k-q4_k_m", mi), "qwen3.8:27b-256k-q4_k_m")
        self.assertEqual(state.model_file_slug("qwen3.8:27b-256k-q4_k_m", mi), "qwen3.8-27b-256k-q4_k_m")

        # Without model_info or without quant
        self.assertEqual(state.model_label("qwen3.8:27b-256k", None), "qwen3.8:27b-256k")
        self.assertEqual(state.model_file_slug("qwen3.8:27b-256k", {}), "qwen3.8-27b-256k")

        # default_path incorporates quant
        when = datetime(2026, 11, 7, 12, 30, 5)
        p = state.default_path("states", {"kind": "ollama", "version": "0.40.15"}, "qwen3.8:27b-256k", "coding",
                               when=when, model_info=mi)
        self.assertEqual(p, os.path.join("states", "ollama-0.40.15_qwen3.8-27b-256k-Q4_K_M_coding_20261107-123005.jsonl"))

    def test_make_header_stores_model_info(self):
        target = {"backend": "localhost:11434", "name": "qwen3.8:27b-256k", "model_info": {"quant": "Q4_K_M"}}
        h = state.make_header("coding", target)
        self.assertEqual(h.get("model_info"), {"quant": "Q4_K_M"})


class EndToEnd(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.fixture = write_fixture(synthetic_fixture(), self.tmp.name)
        self.states = os.path.join(self.tmp.name, "states")
        patch = mock.patch.object(replay_bench, "STATES_DIR", self.states)
        patch.start()
        self.addCleanup(patch.stop)

    def run_replay(self, srv, *extra):
        return run_main("--suite", "coding", "--fixture", self.fixture, "--endpoint", srv.url, "--no-mdcat", *extra)

    def test_full_run_auto_saves_jsonl(self):
        with SplashLike(behaviour) as srv:
            out = self.run_replay(srv, "--temperature", "0.5")
        self.assertIn("Splash 1a2b3c4d", out)  # discovery shows the backend
        files = os.listdir(self.states)
        self.assertEqual(len(files), 1)
        # the run is on a fixture of the user's, not the suite's own, so its name says which (@fx)
        self.assertRegex(files[0], r"^splash-1a2b3c4d_([A-Za-z0-9.+-]+_)?m_coding@fx_t0\.5_\d{8}-\d{6}\.jsonl$")
        recs = lines(os.path.join(self.states, files[0]))
        h, results, end = recs[0], recs[1:-1], recs[-1]
        self.assertEqual((h["type"], h["suite"], h["model"], h["endpoint"]), ("run", "coding", "m", srv.url))
        self.assertEqual(h["server"]["kind"], "splash")
        req = dict(h["request"])
        self.assertTrue(req.pop("cache_salt", "").startswith("arb-"))  # a salted run records its isolation salt
        self.assertEqual(req, {"temperature": 0.5, "reasoning_effort": None, "thinking": None, "seed": None})
        self.assertEqual(h["fixture"]["file"], "fx.json.gz")
        self.assertRegex(h["fixture"]["sha256"], r"^[0-9a-f]{64}$")
        self.assertEqual(h["selection"]["turns"], None)
        self.assertIn("--temperature", h["argv"])
        self.assertEqual(len(results), 10)
        self.assertEqual(end["type"], "end")
        r = next(x for x in results if x["id"] == "R003_main_e0_t001")
        self.assertEqual(r["type"], "result")
        self.assertEqual(r["content"], "Thinking.")
        self.assertEqual(r["tool_calls"][0]["function"], {"name": "bash", "arguments": '{"x":1}'})
        self.assertEqual(r["finish_reason"], "tool_calls")
        self.assertEqual((r["reasoning_tokens"], r["reasoning_chars"]), (3, len("hmm, let me think. ")))
        self.assertNotIn("hmm", json.dumps(r))  # counts only, no thinking text
        self.assertEqual(r["metrics"]["speculation"], SPLASH_METRICS["speculation"])
        self.assertEqual(r["metrics"]["request_latency"]["wall_ms"], 210.0)
        self.assertEqual(r["timings"]["draft_n_accepted"], 9)
        self.assertEqual(r["usage"]["completion_tokens"], 7)
        self.assertEqual((r["stream"], r["kind"], r["epoch"], r["recorded_prompt_tokens"]), ("main", "turn", 0, 2000))
        self.assertEqual((r["recorded_tools"], r["tool_names"], r["eval_result"]), (["bash", "read"], ["bash"], "PASS"))
        self.assertEqual((r["prompt_tokens"], r["cached_tokens"], r["tokens"]), (200, 50, 7))
        c = next(x for x in results if x["id"] == "R007_main_c0")
        self.assertEqual((c["content"], c["tool_calls"], c["eval_result"]), (SUMMARY, [], "PASS"))

        # --state re-displays it (no server, no fixture), alone and against itself
        path = os.path.join(self.states, files[0])
        os.remove(self.fixture)
        out = run_main("--state", path, "--no-mdcat")
        self.assertIn("R003_main_e0_t001", out)
        self.assertIn("Agent replay \u00b7 suite coding", out)
        out = run_main("--state", path, "--compare-state", path, "--no-mdcat")
        self.assertIn("R001_main_e0_t000", out)

    def test_state_file_and_no_save(self):
        forced = os.path.join(self.tmp.name, "forced.jsonl")
        with SplashLike(behaviour) as srv:
            self.run_replay(srv, "--turns", "1-2", "--state-file", forced)
            # a second run into the same file is refused: a second block would make it a file --resume refuses
            _, err, code = run_code("--suite", "coding", "--fixture", self.fixture, "--endpoint", srv.url, "--no-mdcat",
                                    "--turns", "1-2", "--state-file", forced)
            self.run_replay(srv, "--turns", "1-2", "--no-save-state")
        self.assertEqual(code, 2, err)
        self.assertIn("already holds a run: continue it with --resume %s" % forced, err)
        self.assertFalse(os.path.exists(self.states))
        recs = lines(forced)
        self.assertEqual([r["type"] for r in recs], ["run", "result", "result", "end"])
        raw, keys = state.load_state(forced)
        self.assertEqual([k["key"] for k in keys], ["%s::m" % keys[0]["backend"]])


class StateComparisonTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def write_state(self, path, suite="smoke", fixture=None, target=TARGET, case_ids=("C00", "C01", "C02"), **metric_kw):
        w = state.StateWriter(path)
        w.write(state.make_header(suite, target, request={"temperature": 0.0}, argv=["--suite", suite], fixture_path=fixture))
        raw = {}
        for i, cid in enumerate(case_ids):
            raw[cid] = metrics(i, id=cid, **metric_kw)
            w.write(state.result_record(raw[cid]))
        w.write(state.end_record(raw))
        w.close()

    def run_main_with_stderr(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            replay_bench.main(list(argv))
        return out.getvalue(), err.getvalue()

    def test_different_suite_is_refused(self):
        s1 = os.path.join(self.tmp.name, "s1.jsonl")
        s2 = os.path.join(self.tmp.name, "s2.jsonl")
        self.write_state(s1, suite="coding")
        self.write_state(s2, suite="judge")
        with self.assertRaisesRegex(UserError, "is suite coding, this run is judge"):
            display_state(s2, compare_state_path=s1)

    def test_different_fixture_is_refused(self):
        fx1 = os.path.join(self.tmp.name, "fx1.json.gz")
        fx2 = os.path.join(self.tmp.name, "fx2.json.gz")
        with open(fx1, "wb") as f:
            f.write(b"data1")
        with open(fx2, "wb") as f:
            f.write(b"data2")
        s1 = os.path.join(self.tmp.name, "s1.jsonl")
        s2 = os.path.join(self.tmp.name, "s2.jsonl")
        self.write_state(s1, suite="coding", fixture=fx1)
        self.write_state(s2, suite="coding", fixture=fx2)
        with self.assertRaisesRegex(UserError, "another fixture"):
            display_state(s2, compare_state_path=s1)

    def test_identical_runs_delta_zero(self):
        s1 = os.path.join(self.tmp.name, "s1.jsonl")
        self.write_state(s1, case_ids=["C00", "C01", "C02"])
        out, err = self.run_main_with_stderr("--state", s1, "--compare-state", s1, "--no-mdcat")
        self.assertNotIn("compared on", out)
        self.assertEqual(err, "")
        self.assertIn("+0.0%", out)

    def test_compare_state_different_lengths(self):
        s1 = os.path.join(self.tmp.name, "s1.jsonl")
        s2 = os.path.join(self.tmp.name, "s2.jsonl")
        self.write_state(s1, case_ids=["C00", "C01", "C02"])
        self.write_state(s2, case_ids=["C00", "C01"])
        out, err = self.run_main_with_stderr("--state", s2, "--compare-state", s1, "--no-mdcat")
        self.assertIn("compared on 2 common requests (baseline 3, this run 2)", out)
        self.assertIn("Baseline", out)
        self.assertIn("This run", out)

    def test_compare_state_empty_intersection(self):
        s1 = os.path.join(self.tmp.name, "s1.jsonl")
        s2 = os.path.join(self.tmp.name, "s2.jsonl")
        self.write_state(s1, case_ids=["C00", "C01"])
        self.write_state(s2, case_ids=["C02", "C03"])
        out, err = self.run_main_with_stderr("--state", s2, "--compare-state", s1, "--no-mdcat")
        self.assertIn("no common requests (baseline 2, this run 2), nothing to compare", out)  # the compared-with line
        self.assertIn("no common requests with the baseline", out)
        self.assertNotIn("Baseline", out)


class RegradeWarningTests(unittest.TestCase):
    """The fixture a state header names is looked for in the shipped folder, next to the state file and in the current
    directory, or given with --fixture; one warning line per file says which of those failed."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = self.tmp.name
        self.shipped = os.path.join(self.dir, "shipped")  # stands for paths.FIXTURES_DIR: empty here
        self.build = os.path.join(self.dir, "build")      # a fixture the user built: no folder searches it
        self.work = os.path.join(self.dir, "work")        # where the state files are saved
        for d in (self.shipped, self.build, self.work):
            os.makedirs(d)
        self.fx = synthetic_fixture()
        self.fx_path = write_fixture(self.fx, self.build, "fx.json.gz")
        self.sha = state.file_sha256(self.fx_path)
        old_fixtures = state.FIXTURES_DIR
        state.FIXTURES_DIR = self.shipped
        self.addCleanup(setattr, state, "FIXTURES_DIR", old_fixtures)
        state._fixture_cache.clear()
        self.addCleanup(state._fixture_cache.clear)
        state.set_explicit_fixture(None)
        self.addCleanup(lambda: state.set_explicit_fixture(None))
        self.cid = "R001_main_e0_t000"

    def header(self, name="fx.json.gz", sha=None):
        return {"type": "run", "schema": 1, "suite": "coding",
                "fixture": {"file": name, "sha256": self.sha if sha is None else sha},
                "backend": "mock:8080", "model": "m"}

    def write_jsonl(self, recs, filename="a.jsonl", folder=None):
        path = os.path.join(folder or self.work, filename)
        with open(path, "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        return path

    def copy_fixture_here(self, name="fx.json.gz"):
        """Put the fixture in the state folder, the way a run made with --fixture next to its state saves it."""
        shutil.copyfile(self.fx_path, os.path.join(self.work, name))

    def test_a_fixture_next_to_the_state_file_is_regraded(self):
        self.copy_fixture_here()
        r = {"type": "result", "id": self.cid, "eval_result": "FAIL", "fail_reason": "stale"}
        p = self.write_jsonl([self.header(), r])
        from bench.cases import grading
        err = io.StringIO()
        with mock.patch.object(grading, "grade", return_value=("PASS", "regraded")) as grade:
            with contextlib.redirect_stderr(err):
                blocks = state.read_blocks(p)
        self.assertEqual(err.getvalue(), no_sidecar_warning(os.path.join(self.work, "fx.json.gz")))
        self.assertEqual(grade.call_args[0][0]["id"], self.cid)  # the case came from the fixture beside the state
        self.assertEqual(blocks[0]["results"][self.cid]["eval_result"], "PASS")
        self.assertEqual(blocks[0]["results"][self.cid]["fail_reason"], "regraded")

    def test_a_header_whose_selection_is_not_a_mapping_still_regrades(self):
        """A header may hold a preset name, a list or nothing where the selection mapping belongs (an old writer
        or a hand-edited file): regrade must read past that instead of crashing on it, and must read such a run
        as an ordinary one -- no --own-compaction overlay gets built over it."""
        self.copy_fixture_here()
        fx = os.path.join(self.work, "fx.json.gz")
        from bench.cases import grading
        for i, sel in enumerate(("full", ["full"], None)):
            header = dict(self.header(), selection=sel)
            r = {"type": "result", "id": self.cid, "eval_result": "FAIL", "fail_reason": "stale"}
            p = self.write_jsonl([header, r], filename=f"n_sel_{i}.jsonl")
            err = io.StringIO()
            with mock.patch.object(grading, "grade", return_value=("PASS", "regraded")) as grade:
                with contextlib.redirect_stderr(err):
                    out = state.regrade({"header": header, "results": {self.cid: dict(r)}}, state_path=p)
            self.assertEqual(out[:2], (0, None), sel)   # regraded with no failures
            self.assertGreater(grade.call_count, 0, sel)
            # the fixture has no sidecar: it says so once, for the first file that reads it
            self.assertEqual(err.getvalue(), "" if i else no_sidecar_warning(fx), sel)
            self.assertFalse(state.own_compaction_flag(header), sel)

    def test_the_fixture_given_as_explicit_is_used_when_no_folder_holds_it(self):
        own = write_fixture(self.fx, self.build, "own.json.gz")  # no searched folder holds own.json.gz
        own_sha = state.file_sha256(own)  # gzip stamps a time, so this file's digest is its own
        r = {"type": "result", "id": self.cid, "eval_result": "FAIL", "fail_reason": "stale"}
        p = self.write_jsonl([self.header(name="own.json.gz", sha=own_sha), r])
        from bench.cases import grading
        err = io.StringIO()
        with mock.patch.object(grading, "grade", return_value=("PASS", "regraded")) as grade:
            with contextlib.redirect_stderr(err):
                blocks = state.read_blocks(p)  # without the explicit fixture this warns "not found"
        self.assertIn("own.json.gz not found", err.getvalue())
        self.assertEqual(grade.call_count, 0)
        state.set_explicit_fixture(own, checked=True)
        err2 = io.StringIO()
        with mock.patch.object(grading, "grade", return_value=("PASS", "regraded")) as grade:
            with contextlib.redirect_stderr(err2):
                blocks = state.read_blocks(p)
        self.assertEqual(err2.getvalue(), no_sidecar_warning(own))
        self.assertEqual(grade.call_args[0][0]["id"], self.cid)
        self.assertEqual(blocks[0]["results"][self.cid]["eval_result"], "PASS")

    def test_an_explicit_fixture_with_another_sha_is_an_error_naming_both(self):
        other = json.loads(json.dumps(self.fx))
        other["turns"][0]["recorded_answer"]["content"] = "changed"
        wrong = write_fixture(other, self.build, "wrong.json.gz")
        self.copy_fixture_here()
        p = self.write_jsonl([self.header(), {"type": "result", "id": self.cid, "eval_result": "PASS"}])
        state.set_explicit_fixture(wrong, checked=True)
        from bench.cases import grading
        with mock.patch.object(grading, "grade", side_effect=AssertionError("must not regrade on the wrong fixture")):
            with self.assertRaises(UserError) as cm:
                state.read_blocks(p)
        msg = str(cm.exception)
        self.assertIn(state.file_sha256(wrong), msg)
        self.assertIn(self.sha, msg)

    def test_an_explicit_fixture_for_a_run_without_one_is_an_error(self):
        h = {"type": "run", "schema": 1, "suite": "smoke", "backend": "mock:8080", "model": "m"}
        p = self.write_jsonl([h, {"type": "result", "id": "C00", "eval_result": "PASS"}], filename="s.jsonl")
        state.set_explicit_fixture(self.fx_path, checked=True)
        with self.assertRaises(UserError) as cm:
            state.read_blocks(p)
        self.assertIn("records no fixture", str(cm.exception))

    def test_fixture_sha_differs_warns_and_keeps_stored_verdicts(self):
        self.copy_fixture_here()
        p = self.write_jsonl([self.header(sha="0" * 64), {"type": "result", "id": self.cid, "eval_result": "PASS",
                                                          "fail_reason": None}])
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            blocks = state.read_blocks(p)
        self.assertIn(f"warning: {p}: fixture fx.json.gz changed since this run; showing stored verdicts\n", err.getvalue())
        self.assertEqual(blocks[0]["results"][self.cid]["eval_result"], "PASS")

    def test_fixture_not_found_says_so_and_points_at_dash_fixture(self):
        p = self.write_jsonl([self.header(name="missing.json.gz", sha="abc"),
                              {"type": "result", "id": self.cid, "eval_result": "PASS", "fail_reason": None}])
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            blocks = state.read_blocks(p)
        text = err.getvalue()
        self.assertIn(f"warning: {p}: fixture missing.json.gz not found (looked in ", text)
        self.assertIn(self.shipped, text)  # the folders searched are named
        self.assertIn("): showing stored verdicts; pass --fixture FILE to regrade\n", text)
        self.assertNotIn("changed since this run", text)
        self.assertEqual(blocks[0]["results"][self.cid]["eval_result"], "PASS")
        self.assertEqual(blocks[0]["results"][self.cid]["notes"], [])

    def test_missing_fixture_and_skip_error_get_fallback_notes(self):
        p = self.write_jsonl([
            self.header(name="missing.json.gz", sha="abc"),
            {"type": "result", "id": self.cid, "eval_result": "WARN",
             "fail_reason": "schema: bash unknown key 'x' (omp drops it); "
                            "off pattern: look (reference models: change)"},
            {"type": "result", "id": "R002_S1_t000", "eval_result": "SKIP", "fail_reason": "prompt too big"},
            {"type": "result", "id": "R003_S1_t001", "eval_result": "FAIL",
             "error": "timeout", "fail_reason": "timeout"},
        ])
        with contextlib.redirect_stderr(io.StringIO()):
            blocks = state.read_blocks(p)
        res = blocks[0]["results"]
        self.assertEqual([n["code"] for n in res[self.cid]["notes"]], ["schema", "off_pattern"])
        self.assertEqual(res["R002_S1_t000"]["notes"], [])
        self.assertEqual(res["R003_S1_t001"]["notes"], [{"code": "error", "text": "timeout"}])

    def test_grade_raises_warns_with_count_and_keeps_stored_verdicts(self):
        self.copy_fixture_here()
        p = self.write_jsonl([self.header(), {"type": "result", "id": self.cid, "eval_result": "PASS",
                                              "fail_reason": None}])
        from bench.cases import grading
        err = io.StringIO()
        with mock.patch.object(grading, "grade", side_effect=ValueError("bad syntax")):
            with contextlib.redirect_stderr(err):
                blocks = state.read_blocks(p)
        self.assertIn(f"warning: {p}: 1 results could not be re-graded (bad syntax)\n", err.getvalue())
        self.assertEqual(blocks[0]["results"][self.cid]["eval_result"], "PASS")

    def test_skip_and_error_results_are_never_regraded(self):
        self.copy_fixture_here()
        r1 = {"type": "result", "id": self.cid, "eval_result": "SKIP", "fail_reason": "turn skipped"}
        r2 = {"type": "result", "id": "R002_S1_t000", "error": "timeout", "eval_result": "FAIL"}
        p = self.write_jsonl([self.header(sha="0" * 64), r1, r2])
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            blocks = state.read_blocks(p)
        self.assertEqual(err.getvalue(), "")
        self.assertEqual(blocks[0]["results"][self.cid]["eval_result"], "SKIP")

        p2 = self.write_jsonl([self.header(), r1, r2], filename="b.jsonl")
        from bench.cases import grading
        err2 = io.StringIO()
        with mock.patch.object(grading, "grade", side_effect=ValueError("should not be called")):
            with contextlib.redirect_stderr(err2):
                state.read_blocks(p2)
        self.assertEqual(err2.getvalue(), no_sidecar_warning(os.path.join(self.work, "fx.json.gz")))

    def test_multiple_grade_errors_aggregated_once(self):
        self.copy_fixture_here()
        r1 = {"type": "result", "id": "R001_main_e0_t000", "eval_result": "PASS", "fail_reason": None}
        r2 = {"type": "result", "id": "R002_S1_t000", "eval_result": "PASS", "fail_reason": None}
        p = self.write_jsonl([self.header(), r1, r2])
        from bench.cases import grading
        err = io.StringIO()
        with mock.patch.object(grading, "grade", side_effect=RuntimeError("eval crash")):
            with contextlib.redirect_stderr(err):
                blocks = state.read_blocks(p)
        self.assertEqual(err.getvalue(), no_sidecar_warning(os.path.join(self.work, "fx.json.gz")) +
                         f"warning: {p}: 2 results could not be re-graded (eval crash)\n")
        self.assertEqual(blocks[0]["results"]["R001_main_e0_t000"]["eval_result"], "PASS")
        self.assertEqual(blocks[0]["results"]["R002_S1_t000"]["eval_result"], "PASS")

    def test_the_status_is_reported_even_when_there_is_nothing_to_regrade(self):
        """regrade never calls a not-found fixture 'ok'; only read_blocks stays quiet about a block it could not
        have regraded anyway (all SKIP or errors)."""
        header = {
            "suite": "coding",
            "fixture": {"file": "fx.json.gz", "sha256": "0" * 64},  # fx.json.gz has another sha
        }
        # a state file in the folder that holds fx.json.gz
        state_path = os.path.join(self.build, "s.jsonl")
        self.assertEqual(state.regrade({"header": header, "results": {self.cid: {"eval_result": "SKIP"}}},
                                       state_path=state_path)[2:], ("changed", None))
        self.assertEqual(state.regrade({"header": header, "results": {self.cid: {"eval_result": "PASS"}}},
                                       state_path=state_path)[2:], ("changed", "fx.json.gz"))


class RegradeOwnOverlayTests(unittest.TestCase):
    """`--state` of an `--own-compaction` run re-grades the turns after the compaction, so it must do the context
    checks against the summary *that run* wrote: the point of the mode is to see a path its own summary lost, and a
    re-grade that reads the fixture's recorded summary reports a hallucination the run never made."""

    PATH = "src/OwnOnly.cs"

    def setUp(self):
        from test_own_compaction import MINE, RECORDED, own_fixture  # the fixture that holds a real summary frame
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = self.tmp.name
        old_fixtures = state.FIXTURES_DIR
        state.FIXTURES_DIR = os.path.join(self.dir, "empty-shipped")
        os.makedirs(state.FIXTURES_DIR)
        self.addCleanup(setattr, state, "FIXTURES_DIR", old_fixtures)
        state._fixture_cache.clear()
        self.addCleanup(state._fixture_cache.clear)
        state.set_explicit_fixture(None)
        self.addCleanup(lambda: state.set_explicit_fixture(None))
        # the model's summary names a path the recorded one never mentioned; the fixture is beside the state file
        self.own_summary = MINE + "\nThe file to read next is %s." % self.PATH
        self.assertNotIn(self.PATH, RECORDED)
        fixture = own_fixture(n_epoch2=0)
        fixture["turns"][4]["recorded_answer"]["tool_calls"] = [{"id": "c1", "type": "function",
                                                                "function": {"name": "read",
                                                             "arguments": json.dumps({"path": self.PATH})}}]
        self.fx_path = write_fixture(fixture, self.dir, "own.json.gz")
        self.state = os.path.join(self.dir, "own.jsonl")

    def regrade(self, own, epoch1_calls=True, warned=True):
        """One re-grade pass over a two-result state file of that run: the compaction's own answer, and the turn
        after it that read the path. Returns that turn's context counts. `warned` is whether this is the first read
        of the fixture in this process: only that one prints its missing sidecar."""
        header = {"type": "run", "schema": 1, "suite": "coding",
                  "fixture": {"file": "own.json.gz", "sha256": state.file_sha256(self.fx_path)},
                  "backend": "h:1", "model": "m",
                  "selection": {"own_compaction": True} if own else {"turns": [1, 7]}}
        comp = {"id": "R004_main_c0", "eval_result": "PASS", "content": self.own_summary}
        turn = {"id": "R005_main_e1_t000", "eval_result": "PASS", "content": "",
                "tool_calls": [{"id": "c1", "type": "function",
                                "function": {"name": "read", "arguments": json.dumps({"path": self.PATH})}}]
                if epoch1_calls else None}
        results = {"R004_main_c0": comp, "R005_main_e1_t000": turn}
        with contextlib.redirect_stderr(io.StringIO()) as err:
            out = state.regrade({"header": header, "results": results}, state_path=self.state)
        self.assertEqual(err.getvalue(), no_sidecar_warning(self.fx_path) if warned else "")
        self.assertEqual(out[:2], (0, None), out)      # nothing failed to re-grade
        return results["R005_main_e1_t000"].get("context") or {}

    def test_an_own_run_is_checked_against_the_summary_it_wrote_and_not_the_recorded_one(self):
        """The one comparison that says which summary the checks were made on: the path is known under the run's
        own summary and unknown under the recorded one."""
        own = self.regrade(own=True)
        self.assertEqual(own.get("path_ok"), 1, own)          # its summary said it read the file
        self.assertEqual(own.get("path_unknown"), 0, own)
        plain = self.regrade(own=False, warned=False)
        self.assertEqual(plain.get("path_unknown"), 1, plain)  # the recorded history never showed the path
        self.assertEqual(plain.get("path_ok"), 0, plain)

    def test_the_flip_survives_the_shared_context_cache_being_asked_for_the_recorded_view(self):
        """One fixture, one lazy context index: a re-grade of the recorded run fills that index in between, and the
        own view must still be answered on its own summary. A cache that memoized the facts per pool index, or kept
        an incremental cursor across overlays, answers this from the wrong history."""
        from bench.cases import context_checks
        first = self.regrade(own=True)
        self.assertEqual(first.get("path_unknown"), 0, first)
        recorded = list(state._fixture_cache.values())[0][1]   # the fixture object the report shares with regrade
        context_checks.recorded_stats(recorded)               # the aggregate the report shows next to the run's
        plain = self.regrade(own=False, warned=False)
        self.assertEqual(plain.get("path_unknown"), 1, plain)
        again = self.regrade(own=True, warned=False)
        self.assertEqual(again.get("path_ok"), 1, again)
        self.assertEqual(again.get("path_unknown"), 0, again)

    def test_a_summary_the_fixture_does_not_hold_keeps_the_verdicts_the_run_made(self):
        """The re-grade builds the overlay by searching the fixture's pool for the recorded summary, and a fixture
        whose summary span was touched (redaction, a format pass) has none. Re-grading must then say so once and
        leave the file's own verdicts alone: grading the requests after the compaction against a recorded summary
        the run did not continue on is worse than not re-grading them, and a traceback out of `--state` is worse
        still."""
        from test_own_compaction import RECORDED, own_fixture
        fixture = own_fixture(n_epoch2=0)
        frame = fixture["messages"][2]["content"][1]["text"]
        fixture["messages"][2]["content"][1]["text"] = frame.replace(RECORDED, "[summary redacted]")
        fx = write_fixture(fixture, self.dir, "redacted.json.gz")
        header = {"type": "run", "schema": 1, "suite": "coding",
                  "fixture": {"file": "redacted.json.gz", "sha256": state.file_sha256(fx)},
                  "backend": "h:1", "model": "m", "selection": {"own_compaction": True}}
        # verdicts an older grading wrote, with the note the run left next to them: re-grading would rewrite both
        results = {"R004_main_c0": {"id": "R004_main_c0", "eval_result": "FAIL", "fail_reason": "written by the run",
                                    "content": self.own_summary, "notes": []},
                   "R005_main_e1_t000": {"id": "R005_main_e1_t000", "eval_result": "FAIL",
                                         "fail_reason": "written by the run", "content": "", "notes": []}}
        kept = {k: dict(v) for k, v in results.items()}
        with contextlib.redirect_stderr(io.StringIO()) as err:
            out = state.regrade({"header": header, "results": results}, state_path=self.state)
        note = err.getvalue()
        self.assertIn("warning:", note)
        self.assertIn(os.path.basename(self.state), note)                          # which file it is about
        self.assertIn("is not in the fixture's message pool", note)                # and why nothing was re-graded
        self.assertEqual(out[:2], (0, None), out)                                  # not reported as failed grading
        self.assertEqual(out[2:], ("none", None), out)
        self.assertEqual(results, kept)                                            # the stored verdicts survived


class OwnCompactionRunHeaderOnlyTests(unittest.TestCase):
    """An `--own-compaction` state file is refused as a reference from its header line alone: reading its blocks
    would re-grade it against a fixture whose recorded summary its own answers replaced. A file whose later lines
    cannot be read must still be recognized — recognizing it only after a full read turns a clean refusal into a
    half-read file, which is exactly what `tools/build_checks.py` must not put into the sidecar."""

    def write(self, name, own=True, tail=('{"type": "result", "id": "R1",\n',   # a line torn by a crash
                                          'not json at all\n',
                                          '{"type": "result"}\n')):
        path = os.path.join(self.tmp.name, name)
        header = {"type": "run", "schema": 1, "suite": "coding", "model": "m", "backend": "h:1",
                  "fixture": {"file": "conv-3.json.gz", "sha256": "0" * 64},
                  "selection": {"own_compaction": True} if own else {"turns": [1, 7]}}
        with open(path, "w", encoding="utf-8") as f:
            f.write(json.dumps(header) + "\n")
            for ln in tail:
                f.write(ln)
        return path

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_a_file_whose_blocks_cannot_be_read_is_still_recognized(self):
        self.assertTrue(state.own_compaction_run(self.write("own.jsonl", own=True)))

    def test_the_same_tail_on_a_teacher_forced_file_is_not(self):
        self.assertFalse(state.own_compaction_run(self.write("plain.jsonl", own=False)))

    def test_a_broken_file_whose_header_is_readable_never_has_its_blocks_read(self):
        """`tools/build_checks.py` answers an own run from the header and hands it no blocks: its reference-set
        rebuild must not fall through into the block reader just because the blocks are unreadable."""
        from tools import build_checks
        path = self.write("own.jsonl")
        with mock.patch("bench.state.read_blocks", side_effect=AssertionError("the blocks were read")):
            header, sha, blocks = build_checks.read_header(path)
        self.assertTrue(state.own_compaction_flag(header))
        self.assertEqual(sha, "0" * 64)
        self.assertEqual(blocks, [])   # and no half-read results behind it


class StateWriterTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "s.jsonl")

    def _read_records(self, path=None):
        target = path or self.path
        with open(target, "r", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    def test_write_header_and_three_results_in_order(self):
        w = state.StateWriter(self.path)
        w.write(state.make_header("smoke", TARGET))
        for i in range(3):
            w.write(state.result_record(metrics(i)))
        w.close()
        recs = self._read_records()
        self.assertEqual(len(recs), 4)
        self.assertEqual([r["type"] for r in recs], ["run", "result", "result", "result"])
        self.assertEqual([r["id"] for r in recs[1:]], ["C00", "C01", "C02"])

    def test_keyboard_interrupt_has_every_finished_case(self):
        w = state.StateWriter(self.path)
        w.write(state.make_header("smoke", TARGET))
        raw = {}
        for i in range(4):
            raw[f"C{i:02d}"] = metrics(i)
            w.write(state.result_record(raw[f"C{i:02d}"]))
        w.write(state.end_record(raw, interrupted="Ctrl+C"))
        w.close()
        recs = self._read_records()
        self.assertEqual(len(recs), 6)
        self.assertEqual(recs[-1]["type"], "end")
        self.assertTrue(recs[-1]["interrupted"])
        self.assertEqual(recs[-1]["reason"], "Ctrl+C")
        self.assertEqual([r["id"] for r in recs[1:5]], ["C00", "C01", "C02", "C03"])

    def test_no_temp_file_left_behind_after_normal_finish(self):
        w = state.StateWriter(self.path)
        w.write(state.make_header("smoke", TARGET))
        for i in range(5):
            w.write(state.result_record(metrics(i)))
        w.close()
        dir_files = os.listdir(os.path.dirname(self.path))
        tmp_files = [f for f in dir_files if f.endswith(".tmp") or f.startswith(".")]
        self.assertEqual(tmp_files, [])
        self.assertIn(os.path.basename(self.path), dir_files)

    def test_appends_to_existing_file(self):
        w = state.StateWriter(self.path)
        w.write(state.make_header("smoke", TARGET))
        w.write(state.result_record(metrics(0)))
        w.close()

        w2 = state.StateWriter(self.path)
        w2.write(state.result_record(metrics(1)))
        w2.close()

        recs = self._read_records()
        self.assertEqual(len(recs), 3)
        self.assertEqual([r["type"] for r in recs], ["run", "result", "result"])
        self.assertEqual([r["id"] for r in recs[1:]], ["C00", "C01"])

    def test_partial_last_line_skipped_on_read(self):
        w = state.StateWriter(self.path)
        w.write(state.make_header("smoke", TARGET))
        w.write(state.result_record(metrics(0)))
        w.write(state.result_record(metrics(1)))
        w.close()

        # Simulate a crash leaving an incomplete last line
        with open(self.path, "a", encoding="utf-8") as f:
            f.write('{"type": "result", "id": "C02", "tokens": 5')

        blocks = state.read_blocks(self.path)
        self.assertEqual(len(blocks), 1)
        self.assertEqual(list(blocks[0]["results"].keys()), ["C00", "C01"])

    def test_file_sha256_caching(self):
        fpath = os.path.join(self.tmp.name, "hash_test.txt")
        with open(fpath, "w", encoding="utf-8") as f:
            f.write("hello")
        h1 = state.file_sha256(fpath)
        h2 = state.file_sha256(fpath)
        self.assertEqual(h1, h2)
        self.assertIn((os.path.abspath(fpath), os.stat(fpath).st_mtime_ns, os.stat(fpath).st_size), utils._SHA_CACHE)


class SanityRegrade(unittest.TestCase):
    def test_saved_sanity_and_smoke_states_are_regraded(self):
        for suite in ("sanity", "smoke"):
            results = {
                "SC05_COUNT_AND_STOP": {"text": "1, 2, 3, 4, 5", "eval_result": "FAIL", "fail_reason": "old"},
                "SC08_ARITHMETIC": {"text": "7", "eval_result": "PASS", "fail_reason": ""},
                "SC10_UNICODE_ECHO": {"text": "x", "error": "timeout", "eval_result": "FAIL"},
            }
            self.assertEqual(state.regrade({"header": {"suite": suite}, "results": results}),
                             (0, None, "none", None))
            self.assertEqual(results["SC05_COUNT_AND_STOP"]["eval_result"], "PASS", suite)
            self.assertEqual(results["SC08_ARITHMETIC"]["eval_result"], "FAIL", suite)
            self.assertEqual(results["SC10_UNICODE_ECHO"]["eval_result"], "FAIL")  # error: verdict kept
            self.assertNotIn("fail_reason", results["SC10_UNICODE_ECHO"])


class RouteChange(unittest.TestCase):
    def test_fallback_after_the_header_is_recorded_and_loaded(self):
        from bench import transport
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "s.jsonl")
            target = {**TARGET, "url": "http://h:1/api/v0/chat/completions",
                      "fallback_url": "http://h:1/v1/chat/completions"}
            w = state.StateWriter(path)
            target["header"] = state.make_header("smoke", target)
            w.write(target["header"])
            target["state_writer"] = w
            sent = []
            def send(url):
                sent.append(url)
                return {"error": "HTTP 404 Not Found"} if "/api/v0" in url else {"text": "ok", "prompt_tokens": 3}
            with contextlib.redirect_stderr(io.StringIO()):
                transport.post_with_fallback(target, send)
            w.write(state.result_record(metrics(0)))
            w.close()
            self.assertEqual(sent[-1], "http://h:1/v1/chat/completions")
            with open(path, encoding="utf-8") as f:
                recs = [json.loads(line) for line in f]
            self.assertEqual([r["type"] for r in recs], ["run", "route", "result"])
            self.assertEqual(recs[0]["endpoint"], "http://h:1/api/v0")  # the line on disk keeps the old route
            self.assertEqual(recs[1]["endpoint"], "http://h:1/v1")
            block = state.read_blocks(path)[0]
            self.assertEqual(block["header"]["endpoint"], "http://h:1/v1")


class RecordedOutputAndCutInBackfillTests(unittest.TestCase):
    def test_old_state_backfills_recorded_output_tokens_and_cut_in_on_load(self):
        from bench.cases import replay as replay_cases
        with tempfile.TemporaryDirectory() as tmp:
            fx_path = os.path.join(tmp, "fx.json.gz")
            fx = {
                "messages": [{"role": "user", "content": "hi"}],
                "turns": [
                    {
                        "stream": "main", "kind": "turn", "epoch": 0, "turn": 0,
                        "label": "main/e0", "messages": [0], "tools": [],
                        "params": {}, "recorded_prompt_tokens": 100,
                        "recorded_output_tokens": 321, "recorded_tools": [],
                    },
                    {
                        "stream": "main", "kind": "turn", "epoch": 0, "turn": 1,
                        "label": "main/e0", "messages": [0], "tools": [],
                        "params": {}, "recorded_prompt_tokens": 200,
                        "recorded_output_tokens": 654, "recorded_tools": [],
                    },
                    {
                        "stream": "main", "kind": "turn", "epoch": 0, "turn": 2,
                        "label": "main/e0", "messages": [0], "tools": [],
                        "params": {}, "recorded_prompt_tokens": 300,
                        "recorded_output_tokens": 111, "recorded_tools": [],
                    },
                ],
            }
            import gzip
            with gzip.open(fx_path, "wt", encoding="utf-8") as f:
                json.dump(fx, f)
            c0 = replay_cases.case_id(1, fx["turns"][0])
            c1 = replay_cases.case_id(2, fx["turns"][1])
            c2 = replay_cases.case_id(3, fx["turns"][2])

            state_path = os.path.join(tmp, "old.jsonl")
            w = state.StateWriter(state_path)
            w.write(state.make_header("coding", TARGET, fixture_path=fx_path))
            # Old records have neither recorded_output_tokens nor cut_in
            w.write({"type": "result", "id": c0, "eval_result": "FAIL", "fail_reason": "old",
                     "content": "", "tool_calls": [], "finish_reason": "length",
                     "tokens": 32768, "prompt_tokens": 100, "reasoning_chars": 500})
            w.write({"type": "result", "id": c1, "eval_result": "FAIL", "fail_reason": "old",
                     "content": "", "tool_calls": [], "finish_reason": "stop",
                     "tokens": 200, "prompt_tokens": 200, "reasoning_chars": 300})
            w.write({"type": "result", "id": c2, "eval_result": "PASS", "fail_reason": "",
                     "content": "ok", "tool_calls": [], "finish_reason": "stop",
                     "tokens": 50, "prompt_tokens": 300, "reasoning_chars": 0})
            w.close()

            raw, targets = state.load_state(state_path)
            res = raw[targets[0]["key"]]
            self.assertEqual(res[c0]["recorded_output_tokens"], 321)
            self.assertEqual(res[c1]["recorded_output_tokens"], 654)
            self.assertEqual(res[c2]["recorded_output_tokens"], 111)
            self.assertEqual(res[c0]["cut_in"], "thinking")
            self.assertEqual(res[c1]["cut_in"], "thinking")
            self.assertNotIn("cut_in", res[c2])

    def test_save_reasoning_and_reasoning_repeat_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = write_fixture(synthetic_fixture(), tmp)
            states_no = os.path.join(tmp, "states_no")
            states_yes = os.path.join(tmp, "states_yes")
            with SplashLike(behaviour) as srv:
                with mock.patch.object(replay_bench, "STATES_DIR", states_no):
                    run_main("--suite", "coding", "--fixture", fx, "--turns", "1-1", "--endpoint", srv.url,
                             "--no-mdcat")
                with mock.patch.object(replay_bench, "STATES_DIR", states_yes):
                    run_main("--suite", "coding", "--fixture", fx, "--turns", "1-1", "--endpoint", srv.url,
                             "--save-reasoning", "--no-mdcat")
            p_no = os.path.join(states_no, os.listdir(states_no)[0])
            p_yes = os.path.join(states_yes, os.listdir(states_yes)[0])
            recs_no = lines(p_no)
            recs_yes = lines(p_yes)
            self.assertNotIn("save_reasoning", recs_no[0]["request"])
            self.assertNotIn("reasoning", recs_no[1])
            self.assertTrue(recs_yes[0]["request"]["save_reasoning"])
            self.assertEqual(recs_yes[1]["reasoning"], "hmm, let me think. ")

            # JSON report never exports reasoning text
            out = run_main("--state", p_yes, "--fixture", fx, "--report-format", "json")
            doc = json.loads(out)
            self.assertNotIn("reasoning", doc["runs"][0]["cases"][0])
            self.assertNotIn("hmm, let me think.", out)

    # passes-at-base: guards that legacy states load unchanged and stored fields round-trip
    def test_reasoning_repeat_preserved_and_legacy_loads_unchanged(self):
        rep = {"zlib_ratio": 0.05, "top_line_count": 30, "top_line_share": 0.7}
        rec = state.result_record({
            "id": "R001_main_e0_t000", "content": "", "tool_calls": [], "finish_reason": "length",
            "reasoning_chars": 4000, "reasoning_repeat": rep, "reasoning": "x\n" * 30,
            "eval_result": "FAIL", "fail_reason": "looped in thinking (line repeated 30 times), cut at 32768 tokens",
        })
        loaded = state._metrics_from_record(json.loads(json.dumps(rec)))
        self.assertEqual(loaded["reasoning_repeat"], rep)
        self.assertEqual(loaded["reasoning"], "x\n" * 30)

        old = state._metrics_from_record({
            "type": "result", "id": "R002_main_e0_t001", "content": "ok", "tool_calls": [],
            "finish_reason": "stop", "eval_result": "PASS", "fail_reason": "",
        })
        self.assertNotIn("reasoning_repeat", old)
        self.assertNotIn("reasoning", old)


class SanitizeArgvTest(unittest.TestCase):
    # passes-at-base: moved here unchanged from test_polish or test_review_fixes
    def test_api_key_is_dropped_in_both_forms(self):
        self.assertEqual(state.sanitize_argv(["--api-key", "SECRET", "--suite", "smoke"]), ["--suite", "smoke"])
        self.assertEqual(state.sanitize_argv(["--suite", "smoke", "--api-key=SECRET"]), ["--suite", "smoke"])

    # passes-at-base: moved here unchanged from test_polish or test_review_fixes
    def test_state_file_relative_when_under_cwd_else_basename(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = os.path.realpath(tmp)
            inside = os.path.join(d, "states", "a.jsonl")
            self.assertEqual(state.sanitize_argv(["--state-file", inside], cwd=d),
                             ["--state-file", os.path.join("states", "a.jsonl")])
            self.assertEqual(state.sanitize_argv(["--state-file=/Users/standard.analyst/x/b.jsonl"], cwd=d),
                             ["--state-file=b.jsonl"])
            self.assertEqual(state.sanitize_argv(["--state-file", "rel.jsonl"], cwd=d), ["--state-file", "rel.jsonl"])

    # passes-at-base: moved here unchanged from test_polish or test_review_fixes
    def test_none_stays_none(self):
        self.assertIsNone(state.sanitize_argv(None))

    # passes-at-base: moved here unchanged from test_polish or test_review_fixes
    def test_header_and_resume_record_use_it(self):
        target = {"backend": "x", "name": "m", "url": "http://127.0.0.1:1/v1"}
        h = state.make_header("smoke", target, argv=["--api-key", "K", "--suite", "smoke"])
        self.assertEqual(h["argv"], ["--suite", "smoke"])
        self.assertEqual(state.resume_record(target, ["--api-key=K"])["argv"], [])

    def test_every_parser_spelling_of_api_key_is_dropped(self):
        from bench import manifest
        key = "SECRETKEY"
        parser = replay_bench.build_parser()
        opt = next(a for a in parser._actions if a.dest == "api_key")
        long = opt.option_strings[0]
        self.assertEqual(long, state.API_KEY_OPTION)
        spellings = set()
        for n in range(3, len(long) + 1):
            for form in ((long[:n], key), (long[:n] + "=" + key,)):
                with contextlib.redirect_stderr(io.StringIO()):
                    try:
                        got = parser.parse_args(list(form)).api_key
                    except SystemExit:
                        continue
                if got == key:
                    spellings.add(form)
        self.assertGreater(len({f[0].split("=")[0] for f in spellings}), 1, "no abbreviation found")
        self.assertIn((long, key), spellings)
        target = {"backend": "x", "name": "m", "url": "http://127.0.0.1:1/v1"}
        for form in sorted(spellings) + [("--a", key), ("--a=" + key,)]:
            argv = list(form) + ["--suite", "smoke"]
            self.assertIn(key, " ".join(argv))
            for got in (state.make_header("smoke", target, argv=argv)["argv"],
                        state.resume_record(target, argv)["argv"],
                        manifest.make_manifest("smoke", [target], ["/tmp/x.jsonl"], argv, {}, None, None, None,
                                               "2026-11-29T10:00:00Z", "/tmp/m.json")["argv"]):
                self.assertEqual(got, ["--suite", "smoke"], form)

    # passes-at-base: guards the length bound of the new predicate; the old code never dropped these tokens
    def test_bare_double_dash_and_short_prefixes_pass_through(self):
        self.assertEqual(state.sanitize_argv(["--", "x", "--suite", "smoke"]), ["--", "x", "--suite", "smoke"])
        self.assertEqual(state.sanitize_argv(["--=x", "--suite"]), ["--=x", "--suite"])

    def test_empty_and_dash_values_are_dropped_as_inline(self):
        self.assertEqual(state.sanitize_argv(["--api-key=", "--api-k=-K", "--suite", "smoke"]), ["--suite", "smoke"])

    def test_no_other_parser_option_is_dropped(self):
        for a in replay_bench.build_parser()._actions:
            for o in a.option_strings:
                if o.startswith("--") and o != state.API_KEY_OPTION:
                    self.assertEqual(state.sanitize_argv([o]), [o], o)


class DisplayOrderTest(unittest.TestCase):
    # passes-at-base: moved here unchanged from test_polish or test_review_fixes
    def test_state_display_keeps_the_run_order(self):
        from helpers import run_code
        from test_state import TARGET, metrics
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "s.jsonl")
            w = state.StateWriter(path)
            w.write(state.make_header("sanity", TARGET, argv=["--suite", "sanity"]))
            for i, cid in enumerate(("TC01_X", "SC05_Y", "AA00_Z")):
                w.write(state.result_record(metrics(i, id=cid)))
            w.close()
            out, err, code = run_code("--state", path)
        self.assertEqual(code, 0, err)
        pos = [out.index(c) for c in ("TC01_X", "SC05_Y", "AA00_Z")]
        self.assertEqual(pos, sorted(pos))


class StateFileDecisions(unittest.TestCase):
    """What a state file's reader and writer decide on bad input: the error it names, the header it gives up on, the
    fixture state it reports. Branches that had no test."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = self.tmp.name

    def write(self, name, text):
        path = os.path.join(self.dir, name)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        return path

    def test_a_header_for_a_fixture_that_cannot_be_read_records_no_sha256(self):  # passes-at-base: uncovered branch
        header = state.make_header("coding", TARGET, fixture_path=os.path.join(self.dir, "gone.json.gz"))
        self.assertEqual(header["fixture"], {"file": "gone.json.gz", "sha256": None})

    def test_first_header_gives_up_on_anything_that_is_not_a_json_object(self):  # passes-at-base: uncovered branch
        self.assertIsNone(state.first_header(os.path.join(self.dir, "missing.jsonl")))
        self.assertIsNone(state.first_header(self.write("text.jsonl", "not json\n")))
        self.assertIsNone(state.first_header(self.write("list.jsonl", "[1, 2]\n")))
        self.assertEqual(state.first_header(self.write("ok.jsonl", "\n" + json.dumps({"type": "run"}) + "\n")),
                         {"type": "run"})  # a blank first line is skipped

    def test_a_model_without_a_name_has_no_label(self):  # passes-at-base: uncovered branch
        self.assertIsNone(state.model_label(None))
        self.assertEqual(state.model_label(""), "")

    def test_a_state_file_that_cannot_be_read_is_one_error_line(self):  # passes-at-base: uncovered branch
        with self.assertRaisesRegex(UserError, "cannot read state file .*missing.jsonl"):
            state.read_blocks(os.path.join(self.dir, "missing.jsonl"))
        binary = os.path.join(self.dir, "bin.jsonl")
        with open(binary, "wb") as f:
            f.write(b"\xff\xfe\x00\x80")
        with self.assertRaisesRegex(UserError, "is not a state file \\(not text\\)"):
            state.read_blocks(binary)

    def test_blank_lines_between_records_are_ignored(self):  # passes-at-base: uncovered branch
        header = {"type": "run", "schema": 1, "suite": "smoke", "backend": "h:1", "model": "m"}
        path = self.write("blank.jsonl", json.dumps(header) + "\n\n   \n" + json.dumps(state.end_record({})) + "\n")
        blocks = state.read_blocks(path)
        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0]["results"], {})

    def test_a_run_without_an_endpoint_cannot_be_resumed(self):  # passes-at-base: uncovered branch
        header = {"type": "run", "schema": 1, "suite": "smoke", "backend": "h:1", "model": "m"}
        path = self.write("noend.jsonl", json.dumps(header) + "\n")
        with self.assertRaisesRegex(UserError, "records no endpoint and cannot be resumed"):
            state.load_resume(path)

    def test_a_header_without_a_sha256_cannot_match_a_fixture(self):  # passes-at-base: uncovered branch
        write_fixture(synthetic_fixture(), self.dir, "fx.json.gz")
        path = os.path.join(self.dir, "s.jsonl")
        header = {"fixture": {"file": "fx.json.gz", "sha256": None}}
        self.assertEqual(state.fixture_lookup(header, path), ("changed", "fx.json.gz", None))
        self.assertEqual(state.fixture_lookup({"fixture": {"file": "nowhere.json.gz", "sha256": "ab"}}, path)[0],
                         "missing")

    def test_a_header_with_no_fixture_is_not_a_second_fixture(self):  # passes-at-base: uncovered branch
        self.assertTrue(state.fixture_is_default({"suite": "smoke"}))
        self.assertTrue(state.fixture_is_default(None))

    def test_a_reference_is_only_accepted_from_a_sidecar_that_lists_it(self):  # passes-at-base: uncovered branch
        self.assertFalse(state._is_accepted_ref({"refs": ["a.jsonl"]}, None))
        self.assertFalse(state._is_accepted_ref(None, "a.jsonl"))
        self.assertFalse(state._is_accepted_ref("sidecar", "a.jsonl"))

    def test_an_unreadable_explicit_fixture_is_an_error(self):  # passes-at-base: uncovered branch
        blocks = [{"header": {"fixture": {"file": "fx.json.gz", "sha256": "ab"}}}]
        state.set_explicit_fixture(os.path.join(self.dir, "gone.json.gz"), checked=True)
        self.addCleanup(lambda: state.set_explicit_fixture(None))
        with self.assertRaisesRegex(UserError, "cannot read fixture .*gone.json.gz"):
            state.check_explicit_fixture(blocks, "s.jsonl")

    def test_the_writer_takes_text_records_and_refuses_a_closed_file(self):  # passes-at-base: uncovered branch
        path = os.path.join(self.dir, "w.jsonl")
        with state.StateWriter(path) as w:
            w.write('{"type": "run"}')
            w.write('{"type": "end"}\n')
            w.write(7)  # anything else goes in as JSON
        with open(path, encoding="utf-8") as f:
            self.assertEqual(f.read(), '{"type": "run"}\n{"type": "end"}\n7\n')
        with self.assertRaisesRegex(RuntimeError, "closed StateWriter"):
            w.write({"type": "late"})

    def test_a_text_that_does_not_end_in_its_calls_is_kept_whole(self):  # passes-at-base: uncovered branch
        calls = [{"id": "c1", "function": {"name": "bash"}}]
        self.assertEqual(state._strip_calls("answer\n" + json.dumps(calls), calls), "answer")
        self.assertEqual(state._strip_calls("answer", calls), "answer")

    def test_a_target_carries_the_model_info_of_its_header(self):  # passes-at-base: uncovered branch
        info = {"quant": "Q4_K_M"}
        target = state._target("h:1", "m", "http://h:1/v1/chat/completions", 4096, "h:1::m",
                               {"model_info": info, "server": {"name": "s"}, "device": {"gpu": "g"}})
        self.assertEqual((target["model_info"], target["backend_info"], target["device"]),
                         (info, {"name": "s"}, {"gpu": "g"}))
        bare = state._target("h:1", "m", "http://h:1/v1/chat/completions", 4096, "h:1::m", {})
        self.assertNotIn("model_info", bare)

    def test_a_failed_fsync_does_not_lose_the_line(self):  # passes-at-base: uncovered branch
        path = os.path.join(self.dir, "f.jsonl")
        with mock.patch.object(state.os, "fsync", side_effect=OSError("not supported")):
            with state.StateWriter(path) as w:
                w.write({"type": "run"})
        with open(path, encoding="utf-8") as f:
            self.assertEqual(f.read(), '{"type": "run"}\n')

    def test_flushing_all_writers_survives_one_that_fails(self):  # passes-at-base: uncovered branch
        path = os.path.join(self.dir, "x.jsonl")
        w = state.StateWriter(path)
        self.addCleanup(w.close)
        with mock.patch.object(w, "close", side_effect=OSError("disk gone")) as closing:
            state.flush_all()
        closing.assert_called_once()


class GzippedStates(unittest.TestCase):
    """A `.jsonl.gz` state reads as its plain form; writing stays plain JSONL."""

    RECS = [{"type": "run", "schema": 1, "backend": "h:1", "model": "m", "endpoint": "http://h:1/v1"},
            {"type": "result", "id": "A", "content": "x", "eval_result": "PASS"},
            {"type": "end", "interrupted": False}]

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = self.tmp.name
        self.text = "".join(json.dumps(r) + "\n" for r in self.RECS)
        self.plain = os.path.join(self.dir, "s.jsonl")
        with open(self.plain, "w", encoding="utf-8", newline="") as f:  # the same bytes as the .gz on Windows too
            f.write(self.text)
        self.gz = self.plain + ".gz"
        with gzip.GzipFile(self.gz, "wb", mtime=0) as f:
            f.write(self.text.encode("utf-8"))

    def test_a_gzipped_state_loads_like_the_plain_one(self):
        self.assertEqual(state.read_blocks(self.gz), state.read_blocks(self.plain))
        self.assertEqual(state.first_header(self.gz), self.RECS[0])

    def test_the_sha256_of_a_gzipped_state_is_that_of_its_content(self):
        self.assertEqual(utils.file_sha256(self.gz), utils.file_sha256(self.plain))
        with open(self.gz, "rb") as f:
            raw = hashlib.sha256(f.read()).hexdigest()
        self.assertNotEqual(utils.file_sha256(self.gz), raw)

    def test_a_truncated_gzip_is_one_error_line(self):
        with open(self.gz, "rb") as f:
            data = f.read()
        cut = os.path.join(self.dir, "cut.jsonl.gz")
        with open(cut, "wb") as f:
            f.write(data[:len(data) // 2])
        with self.assertRaisesRegex(UserError, "cut.jsonl.gz.*(truncated|damaged)"):
            state.read_blocks(cut)
        junk = os.path.join(self.dir, "junk.jsonl.gz")
        with open(junk, "wb") as f:
            f.write(b"not gzip at all")
        with self.assertRaisesRegex(UserError, "junk.jsonl.gz.*(truncated|damaged)"):
            state.read_blocks(junk)

    def test_a_gzipped_state_is_never_appended_to(self):
        with self.assertRaisesRegex(UserError, "gunzip"):
            state.StateWriter(self.gz)


if __name__ == "__main__":
    unittest.main()
