"""End to end: tools/capture_fixture.py builds a fixture from a synthetic proxy capture, checks it, and the real
CLI replays it against tools/mock_server.py (subprocess) on 127.0.0.1. No real server is contacted. Not part of
`make test`; run with `make integration`."""

import gzip
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
CLI = os.path.join(ROOT, "replay_bench.py")
MOCK = os.path.join(ROOT, "tools", "mock_server.py")
BUILD = os.path.join(ROOT, "tools", "capture_fixture.py")
ENV = dict(os.environ, NO_COLOR="1", PYTHONUNBUFFERED="1")
ENV.pop("REPLAY_BENCH_NERD_FONT", None)
TIMEOUT = 45


class MockServer:
    """tools/mock_server.py as a subprocess on a free port."""

    def __init__(self, tmp):
        cmd = [sys.executable, MOCK, "--flavor", "llamacpp", "--log", os.path.join(tmp, "requests.jsonl")]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, env=ENV)
        line = self.proc.stdout.readline().strip()
        if not line.startswith("listening on "):
            self.stop()
            raise RuntimeError("mock server did not start: %r" % line)
        self.url = line[len("listening on "):]

    def stop(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc.stdout.close()


def run(*args, timeout=TIMEOUT):
    return subprocess.run(args, capture_output=True, text=True, env=ENV, timeout=timeout, cwd=ROOT)


def call(cid, name, args):
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def pair(d, ms, messages, answer, tools=None, usage=None, stream=True):
    req = {"model": "test/model", "stream": stream, "stream_options": {"include_usage": True},
           "messages": messages}
    if tools:
        req["tools"] = tools
    with open(os.path.join(d, "%d_req.json" % ms), "w", encoding="utf-8") as f:
        json.dump(req, f)
    path = os.path.join(d, "%d_resp.json" % ms)
    if stream:
        body = "".join("data: " + json.dumps(c) + "\n\n" for c in answer) + "data: [DONE]\n\n"
        with open(path, "w", encoding="utf-8") as f:
            f.write(body)
    else:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(answer, f)


TOOLS = [{"type": "function", "function": {"name": "read", "parameters": {"type": "object"}}},
         {"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}}]
# a raw home directory is what the build must redact; spelled in two pieces, so no literal one is in the repo
RAW_HOME = "/Users/%s" % "jane"
SYS = {"role": "system", "content": "MAIN AGENT. Work in " + RAW_HOME + "/app."}
SYS_S = {"role": "system", "content": "SUBAGENT. Find the failing test."}
SUMMARY = "Looked at " + RAW_HOME + "/app/src/a.py and ran pytest; one test fails. Next: fix its assertion."


def make_capture(d):
    """A main chain of 3 requests, the compaction call, the epoch restart, and a 2-request subagent chain
    interleaved with them, plus one embeddings side call: 7 fixture entries of 8 dumped pairs."""
    c1 = call("x1", "read", {"path": "src/a.py"})
    u1 = {"role": "user", "content": "fix src/a.py"}
    m1 = [SYS, u1]
    m2 = m1 + [{"role": "assistant", "content": None, "tool_calls": [c1]},
               {"role": "tool", "tool_call_id": "x1", "content": "def f(): return 1"}]
    m3 = m2 + [{"role": "assistant", "content": None,
                "tool_calls": [call("x2", "bash", {"command": "pytest"})]},
               {"role": "tool", "tool_call_id": "x2", "content": "FAILED test_a"}]
    m4 = m3 + [{"role": "user", "content": "Summarize everything so far."}]
    m5 = [SYS, {"role": "user", "content": "Summary: " + SUMMARY}]
    s1 = [SYS_S, {"role": "user", "content": "Find the failing test"}]
    s2 = s1 + [{"role": "assistant", "content": "test_a in tests/test_a.py"}]
    usage = {"prompt_tokens": 512, "completion_tokens": 16}
    chunk = lambda d: {"choices": [{"delta": d, "index": 0}], "usage": usage}
    pair(d, 1000, m1, [chunk({"content": "looking"}), chunk({"finish_reason": "tool_calls"}),
                        chunk({"tool_calls": [{"index": 0, "id": c1["id"],
                                               "function": {"name": "read",
                                                          "arguments": "{\"path\": \"src/a.py\"}"}}]})],
         TOOLS)
    pair(d, 1100, s1, {"choices": [{"message": {"role": "assistant", "content": "test_a.py"},
                                     "finish_reason": "stop"}], "usage": usage},
         TOOLS, stream=False)
    pair(d, 2000, m2, [chunk({"content": "ok"}), chunk({"finish_reason": "tool_calls"}),
                       chunk({"tool_calls": [{"index": 0, "id": "x2",
                                              "function": {"name": "bash",
                                                         "arguments": "{\"command\": \"pytest\"}"}}]})],
         TOOLS)
    pair(d, 3000, m3, [chunk({"content": SUMMARY}), chunk({"finish_reason": "stop"})], TOOLS)
    pair(d, 4000, m4, [chunk({"content": SUMMARY}), chunk({"finish_reason": "stop"})], TOOLS)
    pair(d, 5000, m5, [chunk({"content": "on it"}), chunk({"finish_reason": "stop"})], TOOLS)
    pair(d, 5500, s2, {"choices": [{"message": {"role": "assistant", "content": "done"},
                                    "finish_reason": "stop"}], "usage": usage}, TOOLS, stream=False)
    # embeddings side call: no messages in the body, must be skipped
    with open(os.path.join(d, "6000_req.json"), "w", encoding="utf-8") as f:
        json.dump({"model": "e5", "input": ["x"]}, f)
    with open(os.path.join(d, "6000_resp.json"), "w", encoding="utf-8") as f:
        json.dump({"data": []}, f)
    return 7  # expected fixture entry count


class CaptureFixtureEndToEnd(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="replay-bench-capture-")
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.servers = []
        self.addCleanup(lambda: [s.stop() for s in self.servers])

    def server(self):
        s = MockServer(self.tmp)
        self.servers.append(s)
        return s

    def test_captured_fixture_builds_checks_and_replays(self):
        capture = os.path.join(self.tmp, "dumps")
        os.makedirs(capture)
        n_entries = make_capture(capture)
        out = os.path.join(self.tmp, "built", "synth.json.gz")
        os.makedirs(os.path.dirname(out))
        # no rules file: only the built-in generic redaction runs, which is enough for this synthetic capture
        r = run(sys.executable, BUILD, "build", "--capture", capture, "-o", out,
                "--redact", os.path.join(self.tmp, "no-rules.json"))
        self.assertEqual(r.returncode, 0, r.stdout[-1500:] + r.stderr[-1500:])
        self.assertTrue(os.path.isfile(out))
        with gzip.open(out, "rb") as f:
            blob = json.dumps(json.loads(f.read().decode("utf-8")))
        self.assertNotIn("jane", blob.lower())
        self.assertIn("/Users/standard.analyst", blob)
        self.assertTrue(os.path.isfile(os.path.join(os.path.dirname(out), "synth.checks.json")))
        r = run(sys.executable, BUILD, "check", out, "--redact", os.path.join(self.tmp, "no-rules.json"))
        self.assertEqual(r.returncode, 0, r.stdout[-1500:] + r.stderr[-1500:])
        self.assertIn("Check PASSED", r.stdout)

        srv = self.server()
        state = os.path.join(self.tmp, "run.jsonl")
        r = run(sys.executable, CLI, "--endpoint", srv.url, "--preset", "full", "--fixture", out,
                "--state-file", state)
        self.assertEqual(r.returncode, 0, r.stdout[-1500:] + r.stderr[-2000:])
        with open(state, encoding="utf-8") as f:
            recs = [json.loads(line) for line in f if line.strip()]
        header = recs[0]
        self.assertEqual(header["type"], "run")
        self.assertEqual(header["suite"], "coding")
        results = [x for x in recs if x.get("type") == "result"]
        self.assertEqual(len(results), n_entries)
        kinds = sorted(x["kind"] for x in results)
        self.assertEqual(kinds.count("compaction"), 1)  # the marked compaction call replays as a compaction
        streams = sorted(x["stream"] for x in results)
        self.assertIn("main", streams)
        self.assertIn("find-the-failing-test", streams)  # the subagent stream, by its task slug
        self.assertTrue(all(x.get("prompt_tokens") for x in results))


if __name__ == "__main__":
    unittest.main()
