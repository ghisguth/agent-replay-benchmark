"""End to end: the real CLI (subprocess) against tools/mock_server.py (subprocess) on 127.0.0.1. No real server is
contacted. Not part of `make test`; run with `make integration`.

    python3 -m unittest discover -s tests/integration

Supported servers in README.md and their integration tests:
  llama.cpp     test_smoke_writes_a_state_file, test_return_progress_only_to_llamacpp
  Splash        test_splash_mock_server
  Kapitsa       test_kapitsa_mock_server
  MTPLX         test_mtplx_multi_chunk_prefill_gives_a_real_percentage
  Ollama        test_ollama_mock_server
  LM Studio     test_lmstudio_mock_server
  OMLX          test_omlx_mock_server
  mlx-dspark    test_mlx_dspark_mock_server
  mlx_lm.server test_mlx_lm_mock_server
"""

import csv
import json
import os
import re
import select
import shlex
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.request

try:  # POSIX only: the terminal tests need a pseudo-terminal, and are skipped on Windows
    import fcntl
    import pty
    import termios
except ImportError:
    fcntl = pty = termios = None

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
CLI = os.path.join(ROOT, "replay_bench.py")
MOCK = os.path.join(ROOT, "tools", "mock_server.py")
# utf-8 both ways: the reports draw boxes and glyphs, which a Windows pipe (cp1252) would turn into "?" or refuse.
ENV = dict(os.environ, NO_COLOR="1", PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
# Popen.send_signal(SIGINT) raises ValueError on Windows, and there is no pty module there.
POSIX_ONLY = unittest.skipIf(os.name == "nt", "needs POSIX signals or a pseudo-terminal")
ENV.pop("REPLAY_BENCH_NERD_FONT", None)
REPLAY = ["--suite", "coding", "--turns", "1-6"]
TIMEOUT = 45


class MockServer:
    """tools/mock_server.py as a subprocess on a free port; `log` collects the request bodies."""

    def __init__(self, tmp, flavor="llamacpp", delay=0.0, extra=()):
        self.log = os.path.join(tmp, "requests-%s.jsonl" % flavor)
        self.paths_log = os.path.join(tmp, "paths-%s.txt" % flavor)
        cmd = [sys.executable, MOCK, "--flavor", flavor, "--delay", str(delay), "--log", self.log,
               "--paths-log", self.paths_log, *extra]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, encoding="utf-8", env=ENV)
        line = self.proc.stdout.readline().strip()
        if not line.startswith("listening on "):
            self.stop()
            raise RuntimeError("mock server did not start: %r" % line)
        self.url = line[len("listening on "):]

    def requests(self):
        """Replay requests (they carry tools); the small warm-up request before the first one is left out."""
        return [r for r in self.all_requests() if r.get("tools")]

    def paths(self):
        """`METHOD /path` of every request, in order (needs --paths-log)."""
        if not os.path.exists(self.paths_log):
            return []
        with open(self.paths_log) as f:
            return [line.strip() for line in f if line.strip()]

    def all_requests(self):
        if not os.path.exists(self.log):
            return []
        with open(self.log) as f:
            return [json.loads(line) for line in f if line.strip()]

    def raw_stream(self, extra_body=None, headers=None):
        """The raw SSE bytes of one streamed chat answer to a tiny prompt."""
        body = dict({"model": "mock-model", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
                    **(extra_body or {}))
        req = urllib.request.Request(self.url + "/chat/completions", data=json.dumps(body).encode(),
                                     headers=dict({"Content-Type": "application/json"}, **(headers or {})))
        with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
            return resp.read()

    def stop(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc.stdout.close()


def cli(*args, **kw):
    return subprocess.run([sys.executable, CLI, *args], capture_output=True, text=True, encoding="utf-8", env=ENV,
                          timeout=TIMEOUT, cwd=kw.get("cwd"))


def read_state(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def of_type(records, t):
    return [r for r in records if r.get("type") == t]


class EndToEnd(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="replay-bench-it-")
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.servers = []
        self.addCleanup(lambda: [s.stop() for s in self.servers])

    def server(self, **kw):
        s = MockServer(self.tmp, **kw)
        self.servers.append(s)
        return s

    def path(self, name):
        return os.path.join(self.tmp, name)

    def run_ok(self, srv, *args):
        r = cli("--endpoint", srv.url, *args)
        self.assertEqual(r.returncode, 0, r.stdout[-1500:] + r.stderr[-1500:])
        return r

    def test_smoke_writes_a_state_file(self):
        srv = self.server()
        state = self.path("smoke.jsonl")
        self.run_ok(srv, "--suite", "smoke", "--state-file", state)
        recs = read_state(state)
        self.assertEqual(recs[0]["type"], "run")
        self.assertEqual(recs[0]["suite"], "smoke")
        self.assertEqual(recs[-1]["type"], "end")
        results = of_type(recs, "result")
        self.assertEqual(len(results), 4)
        self.assertEqual(len({r["id"] for r in results}), 4)
        self.assertEqual(len(srv.all_requests()), 5)  # four cases and the warm-up
        self.assertTrue(all(r.get("eval_result") for r in results))

    def test_sanity_runs_to_verdicts(self):
        # The mock recognises the sanity prompts (tools/mock_server.py _sanity_answer) and answers them correctly;
        # the four smoke cases too: all ten PASS.
        srv = self.server()
        state = self.path("sanity.jsonl")
        r = self.run_ok(srv, "--preset", "sanity", "--state-file", state)
        recs = read_state(state)
        self.assertEqual(recs[0]["suite"], "sanity")
        self.assertEqual(recs[-1]["type"], "end")
        results = of_type(recs, "result")
        self.assertEqual(len(results), 10)
        self.assertTrue(all(x["eval_result"] in ("PASS", "WARN", "FAIL") for x in results))
        by_id = {x["id"]: x["eval_result"] for x in results}
        self.assertEqual(list(by_id.values()), ["PASS"] * 10, by_id)
        self.assertIn("SC09_NEEDLE_8K", r.stdout)
        shown = self.run_ok(srv, "--state", state)  # a saved sanity state shows again
        self.assertIn("SC10_UNICODE_ECHO", shown.stdout)

    def test_toolcall_runs_to_verdicts(self):
        # The mock answers all sixteen toolcall prompts right (tools/mock_server.py _sanity_answer), so --preset
        # toolcall is a fast all-PASS check of the tool-call grading path.
        srv = self.server()
        state = self.path("toolcall.jsonl")
        r = self.run_ok(srv, "--preset", "toolcall", "--state-file", state)
        recs = read_state(state)
        self.assertEqual(recs[0]["suite"], "toolcall")
        self.assertEqual(recs[-1]["type"], "end")
        results = of_type(recs, "result")
        self.assertEqual(len(results), 16)
        self.assertEqual(len({x["id"] for x in results}), 16)
        by_id = {x["id"]: x["eval_result"] for x in results}
        self.assertEqual(list(by_id.values()), ["PASS"] * 16, by_id)
        self.assertIn("TL04_LONG_ARGUMENT", r.stdout)
        shown = self.run_ok(srv, "--state", state)  # a saved toolcall state regrades with the current validators
        self.assertIn("TL16_NO_MARKUP_LEAK", shown.stdout)

    def test_math_reasoning_and_canary_all_pass_on_the_mock(self):
        # the mock answers every MT and RS prompt with the case's own gold answer (tools/mock_server.py)
        srv = self.server()
        for suite, n in (("math", 30), ("reasoning", 30), ("canary", 60)):
            state = self.path("%s.jsonl" % suite)
            r = self.run_ok(srv, "--suite", suite, "--state-file", state)
            recs = read_state(state)
            self.assertEqual(recs[0]["suite"], suite)
            self.assertEqual(recs[0]["request"]["max_tokens"], 8192)
            results = of_type(recs, "result")
            self.assertEqual([x["eval_result"] for x in results], ["PASS"] * n, suite)
            self.assertIn("\u25b8 Canary", r.stdout, suite)
            self.assertIn("Math base" if suite != "reasoning" else "Reasoning hard", r.stdout, suite)
            shown = self.run_ok(srv, "--state", state)  # a saved state regrades with the current validators
            self.assertIn("MT01" if suite != "reasoning" else "RS01", shown.stdout)

    def test_canary_cap_is_8192_with_thinking_off_on_and_unset(self):
        srv = self.server()
        for thinking in ("off", "on", None):
            state = self.path("canary-%s.jsonl" % thinking)
            extra = ("--thinking", thinking) if thinking else ()
            self.run_ok(srv, "--suite", "math", *extra, "--state-file", state)
            self.assertEqual(read_state(state)[0]["request"]["max_tokens"], 8192, thinking)

    def test_canary_break_fails_one_math_and_one_reasoning_case_and_the_gate_exits_3(self):
        srv = self.server(extra=("--break", "canary"))
        state = self.path("canary-break.jsonl")
        r = cli("--endpoint", srv.url, "--suite", "canary", "--state-file", state, "--gate", "fail<=0")
        self.assertEqual(r.returncode, 3, r.stdout[-800:] + r.stderr[-800:])
        by_id = {x["id"]: x for x in of_type(read_state(state), "result")}
        self.assertEqual([k for k, v in by_id.items() if v["eval_result"] != "PASS"], ["MT01", "RS01"])
        self.assertRegex(by_id["MT01"]["fail_reason"], r"^expected \d+, got \d+$")
        self.assertEqual(by_id["RS01"]["fail_reason"], "no FINAL answer found")
        self.assertIn("\u25b8 Canary", r.stdout)

    def test_vision_all_pass_on_the_mock_and_no_image_data_leaves_the_requests(self):
        # the mock answers a vision case right only when its PNGs and JPEGs arrive (tools/mock_server.py _vision_answer)
        srv = self.server()
        state, csv_path, html = self.path("vision.jsonl"), self.path("vision.csv"), self.path("vision.html")
        r = self.run_ok(srv, "--suite", "vision", "--state-file", state, "--report-format", "json",
                        "--export-cases", csv_path, "--html", html)
        recs = read_state(state)
        self.assertEqual((recs[0]["suite"], recs[0]["request"]["max_tokens"], recs[0]["request"]["temperature"]),
                         ("vision", 2048, 0.0))
        results = of_type(recs, "result")
        self.assertEqual([x["id"] for x in results], [
            "VS01_OCR_CODE", "VS02_COLOR_COUNT", "VS03_BAR_CHART", "VS04_GRID_LETTERS", "VS05_MULTI_IMAGE_DIFF",
            "VS06_TERMINAL_OCR", "VS07_PHOTO_COUNT", "VS08_EXIF_ORIENTATION", "VS09_SCENE_TEXT", "VS10_UI_STATE",
            "VS11_SIGN_AND_BIRD"])
        self.assertEqual([x["eval_result"] for x in results], ["PASS"] * 11)
        sent = [q for q in srv.all_requests() if isinstance(q["messages"][-1]["content"], list)]
        self.assertEqual([(q["max_tokens"], q["temperature"]) for q in sent], [(2048, 0.0)] * 11)
        self.assertIn("data:image/png;base64,iVBORw0KGgo", json.dumps(sent))  # the requests do carry the images
        self.assertIn("data:image/jpeg;base64,/9j/", json.dumps(sent))
        shown = self.run_ok(srv, "--state", state, "--report-format", "chat")
        outputs = {"json": r.stdout, "chat": shown.stdout, "stderr": r.stderr + shown.stderr}
        for name, path in (("state", state), ("csv", csv_path), ("html", html)):
            with open(path, encoding="utf-8") as f:
                outputs[name] = f.read()
        for name, text in outputs.items():
            self.assertTrue(name == "stderr" or "VS0" in text, name)  # what is scanned is the run's output
            self.assertNotIn("data:image", text, name)
            self.assertNotIn("iVBORw0KGgo", text, name)
            self.assertNotIn("/9j/", text, name)

    def test_vision_preset_and_the_cap_with_thinking_off(self):
        srv = self.server()
        state = self.path("vision-off.jsonl")
        self.run_ok(srv, "--preset", "vision", "--thinking", "off", "--state-file", state)
        recs = read_state(state)
        self.assertEqual((recs[0]["suite"], recs[0]["request"]["max_tokens"]), ("vision", 2048))
        self.assertEqual([x["eval_result"] for x in of_type(recs, "result")], ["PASS"] * 11)

    def test_vision_refused_by_the_server_sends_one_request_and_skips_the_rest(self):
        srv = self.server(extra=("--no-vision",))
        state = self.path("vision-refused.jsonl")
        r = self.run_ok(srv, "--suite", "vision", "--state-file", state)
        with_images = [q for q in srv.all_requests() if isinstance(q["messages"][-1]["content"], list)]
        self.assertEqual(len(with_images), 1)
        self.assertEqual(len(srv.all_requests()), 2)  # and the text-only warm-up
        results = of_type(read_state(state), "result")
        self.assertEqual([x["eval_result"] for x in results], ["FAIL"] + ["SKIP"] * 10)
        self.assertEqual(results[0]["error"], "vision not supported by server/model: image input is not supported - "
                                              "hint: if this is unexpected, you may need to provide the mmproj")
        self.assertEqual({x["fail_reason"] for x in results[1:]},
                         {"not sent: the server refused the images of VS01_OCR_CODE"})
        self.assertEqual(r.stderr.count("vision: the cases left are not sent"), 1, r.stderr)
        self.assertEqual(sum("vision not supported" in str(x) for x in results), 1)

    def test_vision_refusal_warning_comes_after_the_live_rows_not_between_them(self):
        srv = self.server(extra=("--no-vision",))
        r = subprocess.run([sys.executable, CLI, "--endpoint", srv.url, "--suite", "vision", "--state-file",
                            self.path("vision-order.jsonl")], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, encoding="utf-8", env=ENV, timeout=TIMEOUT)
        lines = r.stdout.splitlines()
        warn = [i for i, line in enumerate(lines) if "vision: the cases left are not sent" in line]
        rows = [i for i, line in enumerate(lines) if "VS0" in line and "warning" not in line]
        self.assertEqual(len(warn), 1, r.stdout)
        self.assertTrue(rows, r.stdout)
        self.assertFalse(rows[0] < warn[0] < rows[-1], "the warning breaks the table:\n" + r.stdout)

    def test_vision_break_fails_the_colour_count_and_the_gate_exits_3(self):
        srv = self.server(extra=("--break", "vision"))
        state = self.path("vision-break.jsonl")
        r = cli("--endpoint", srv.url, "--suite", "vision", "--state-file", state, "--gate", "fail<=0")
        self.assertEqual(r.returncode, 3, r.stdout[-800:] + r.stderr[-800:])
        by_id = {x["id"]: x for x in of_type(read_state(state), "result")}
        self.assertEqual(len(by_id), 11)
        self.assertEqual([k for k, v in by_id.items() if v["eval_result"] != "PASS"], ["VS02_COLOR_COUNT"])
        self.assertEqual(by_id["VS02_COLOR_COUNT"]["fail_reason"], "expected blue 3, got 4")

    def test_toolcall_break_escape_fails_the_exact_content_case(self):
        srv = self.server(extra=("--break", "escape"))
        state = self.path("toolcall-escape.jsonl")
        self.run_ok(srv, "--suite", "toolcall", "--state-file", state)
        by_id = {x["id"]: x for x in of_type(read_state(state), "result")}
        bad = by_id["TL01_WRITE_EXACT"]
        self.assertEqual(bad["eval_result"], "FAIL")
        self.assertRegex(bad["fail_reason"], r"content differs at char \d+: expected '\\\\' got newline")
        self.assertEqual(bad["notes"], [{"code": "validator", "text": bad["fail_reason"]}])
        self.assertEqual([k for k, v in by_id.items() if v["eval_result"] != "PASS"], ["TL01_WRITE_EXACT"], by_id)

    def test_toolcall_break_markup_fails_the_leak_case(self):
        srv = self.server(extra=("--break", "markup"))
        state = self.path("toolcall-markup.jsonl")
        self.run_ok(srv, "--suite", "toolcall", "--state-file", state)
        by_id = {x["id"]: x for x in of_type(read_state(state), "result")}
        bad = by_id["TL16_NO_MARKUP_LEAK"]
        self.assertEqual(bad["eval_result"], "FAIL")
        self.assertIn("markup leaked into the content", bad["fail_reason"])
        self.assertIn("<tool_call>", bad["fail_reason"])
        self.assertEqual([k for k, v in by_id.items() if v["eval_result"] != "PASS"], ["TL16_NO_MARKUP_LEAK"], by_id)

    def test_toolcall_break_extra_key_warns_on_the_optional_key_case(self):
        srv = self.server(extra=("--break", "extra-key"))
        state = self.path("toolcall-extra-key.jsonl")
        self.run_ok(srv, "--suite", "toolcall", "--state-file", state)
        by_id = {x["id"]: x for x in of_type(read_state(state), "result")}
        warn = by_id["TL08_NO_INVENTED_KEYS"]
        self.assertEqual(warn["eval_result"], "WARN")  # the right call, plus the optional key the prompt forbids
        self.assertIn("invented key", warn["fail_reason"])
        self.assertIn("tag", warn["fail_reason"])
        self.assertNotIn("replicas", warn["fail_reason"])
        self.assertEqual([k for k, v in by_id.items() if v["eval_result"] != "PASS"], ["TL08_NO_INVENTED_KEYS"], by_id)

    def test_depth_stops_when_the_model_thinks_with_thinking_off(self):
        # --loop-reasoning: every answer is reasoning only, cut at max_tokens, like a model that ignores
        # enable_thinking false. The first case says it was cut in thinking; the rest are not sent.
        srv = self.server(extra=("--loop-reasoning",))
        state = self.path("depth-think.jsonl")
        r = self.run_ok(srv, "--preset", "depth", "--max-context", "32k", "--state-file", state)
        results = of_type(read_state(state), "result")
        self.assertEqual(len(results), 18)
        first, rest = results[0], results[1:]
        self.assertEqual((first["id"], first["eval_result"], first["fail_reason"]),
                         ("DP_008K_P10", "FAIL", "Cut at 64 tokens in thinking, before any answer"))
        self.assertEqual({x["eval_result"] for x in rest}, {"SKIP"})
        self.assertTrue(all(x["fail_reason"] == "not sent: DP_008K_P10 reasoned with thinking off (64 of 64 tokens); "
                                                "run with --thinking on" for x in rest), rest[0])
        # The warm-up and one case, not eighteen: the token-count probe of the first case carries no stream.
        self.assertEqual(len([q for q in srv.all_requests() if q.get("stream")]), 2)
        self.assertIn("the cases left are not sent", r.stdout + r.stderr)

    def test_depth_runs_the_sizes_that_fit_and_skips_the_rest(self):
        # The mock reports one token per four characters. With thinking off the depth reserve is 512 tokens, so with
        # --max-context 32k the 8k, 16k and 32k nominal sizes fit (3+3+3 cases) and 64k and up do not.
        # --max-context is the only selection option the depth suite takes.
        srv = self.server()
        state = self.path("depth.jsonl")
        r = self.run_ok(srv, "--preset", "depth", "--max-context", "32k", "--report-format", "markdown",
                        "--state-file", state)
        recs = read_state(state)
        header = recs[0]
        self.assertEqual(header["suite"], "depth")
        self.assertEqual(header["request"]["max_tokens"], 64)
        self.assertEqual(header["request"]["thinking"], "off")
        self.assertEqual(header["request"]["temperature"], 0.0)
        results = of_type(recs, "result")
        self.assertEqual(len(results), 18)  # the whole family is selected, sizes that do not fit are SKIPped
        ran = [x for x in results if x["eval_result"] != "SKIP"]
        self.assertEqual([x["id"] for x in ran],
                         ["DP_008K_P10", "DP_008K_P50", "DP_008K_P90",
                          "DP_016K_P10", "DP_016K_P50", "DP_016K_P90",
                          "DP_032K_P10", "DP_032K_P50", "DP_032K_P90"], ran)
        # the mock reads the code out of the prompt
        self.assertEqual([x["eval_result"] for x in ran], ["PASS"] * 9, ran)
        self.assertTrue(all(x["prompt_tokens"] > 6000 for x in ran), [x["prompt_tokens"] for x in ran])
        skipped = {x["id"]: x["fail_reason"] for x in results if x["eval_result"] == "SKIP"}
        self.assertEqual(len(skipped), 9)
        for pos in ("10", "50", "90"):
            self.assertIn("+ 512 reserve > --max-context 32768", skipped["DP_064K_P%s" % pos], skipped)
        for size in ("128", "192"):
            for pos in ("10", "50", "90"):
                self.assertIn("ctx 65536", skipped["DP_%sK_P%s" % (size, pos)], skipped)
        self.assertIn("### Depth", r.stdout)
        self.assertIn("Found 50%", r.stdout)
        self.assertIn("\u2713", r.stdout)  # 8k and 16k were found
        self.assertNotIn("DW_", r.stdout)  # no probes without --depth-warm
        asked = [q for q in srv.all_requests()
                 if q.get("stream")  # the token-count probe of the first case carries no stream
                 and (q.get("messages") or [{}])[-1].get("content", "").endswith(
                     "Which handover code appears in the log above? Answer with the code and nothing else.")]
        self.assertEqual(len(asked), 9)  # the nine cases that fit; the warm-up asks something else
        for q in asked:
            self.assertEqual(q.get("max_tokens"), 64, q)
            self.assertIs(False, (q.get("chat_template_kwargs") or {}).get("enable_thinking"), q)

    def test_depth_warm_adds_the_cached_probe_of_each_case(self):
        srv = self.server()
        state = self.path("depth-warm.jsonl")
        r = self.run_ok(srv, "--suite", "depth", "--max-context", "16k", "--depth-warm", "--report-format", "markdown",
                        "--state-file", state)
        results = of_type(read_state(state), "result")
        ids = [x["id"] for x in results]
        self.assertEqual(len(ids), 36)  # both families are selected; the sizes that do not fit are SKIPped
        self.assertEqual(ids[:6], ["DP_008K_P10", "DW_008K_P10", "DP_008K_P50", "DW_008K_P50",
                                   "DP_008K_P90", "DW_008K_P90"])  # each probe runs right after its cold case
        by_id = {x["id"]: x for x in results}
        self.assertEqual([x["id"] for x in results if x["eval_result"] != "SKIP"],
                         ["DP_%s_P%s" % (size, pos) if kind == "DP" else "DW_%s_P%s" % (size, pos)
                          for size in ("008K", "016K") for pos in ("10", "50", "90") for kind in ("DP", "DW")])
        for size in ("008K", "016K"):
            for pos in ("10", "50", "90"):
                cold, warm = by_id["DP_%s_P%s" % (size, pos)], by_id["DW_%s_P%s" % (size, pos)]
                self.assertEqual((cold["eval_result"], warm["eval_result"]), ("PASS", "PASS"), pos)
                # the probe is a follow-up turn on the cold case: the same haystack plus the reply and the warm
                # question, so its prompt is a little longer than the cold one's
                self.assertGreater(warm["prompt_tokens"], cold["prompt_tokens"], pos)
                self.assertLess(warm["prompt_tokens"] - cold["prompt_tokens"], 96, pos)
        self.assertIn("### Depth", r.stdout)
        self.assertIn("Cached TTFT p50", r.stdout)

    def test_depth_thinking_on_sends_the_replay_reserve_and_cap(self):
        # With thinking on a 64-token cap cuts every thinking model off, so the depth cases send 4096 tokens and keep
        # the 4096 reserve: 32k does not fit --max-context 32k any more. The header records what was sent.
        srv = self.server()
        state = self.path("depth-thinking.jsonl")
        self.run_ok(srv, "--suite", "depth", "--max-context", "32k", "--depth-warm", "--thinking", "on",
                    "--state-file", state)
        recs = read_state(state)
        self.assertEqual(recs[0]["request"]["max_tokens"], 4096)
        self.assertEqual(recs[0]["request"]["thinking"], "on")
        ran = [x["id"] for x in of_type(recs, "result") if x["eval_result"] != "SKIP"]
        self.assertEqual(len(ran), 12, ran)  # 8k and 16k, cold and cached; 32k skips with the 4096 reserve
        asked = [q for q in srv.all_requests()
                 if q.get("stream")  # the token-count probe of the first case carries no stream
                 and (q.get("messages") or [{}])[-1].get("content", "").endswith(
                     ("Answer with the code and nothing else.",
                      "repeat only the handover code it contains, on a line of its own."))]
        self.assertEqual(len(asked), 12)
        for q in asked:
            self.assertEqual(q.get("max_tokens"), 4096, q)
            self.assertIs(True, (q.get("chat_template_kwargs") or {}).get("enable_thinking"), q)

    def test_depth_test_ids_run_as_the_depth_suite(self):
        # A bare --test resolved to the smoke suite, so a `--test DP_...` run recorded suite smoke, sent no
        # enable_thinking (a thinking-on server was measured on its thinking phase) and printed no Depth table.
        srv = self.server()
        state = self.path("depth-test.jsonl")
        r = self.run_ok(srv, "--test", "DP_008K_P10", "--test", "DP_016K_P10", "--depth-warm",
                        "--report-format", "markdown", "--state-file", state)
        recs = read_state(state)
        self.assertEqual(recs[0]["suite"], "depth")
        self.assertEqual(recs[0]["request"]["thinking"], "off")
        self.assertEqual(recs[0]["request"]["max_tokens"], 64)
        self.assertEqual(recs[0]["request"]["temperature"], 0.0)
        results = of_type(recs, "result")
        self.assertEqual([x["id"] for x in results],
                         ["DP_008K_P10", "DW_008K_P10", "DP_016K_P10", "DW_016K_P10"])  # probe after its own case
        self.assertEqual([x["eval_result"] for x in results], ["PASS"] * 4, results)
        self.assertIn("### Depth", r.stdout)
        self.assertIn("Cached TTFT p50", r.stdout)
        sent = [q for q in srv.all_requests()  # the warm-up asks with 256; the count probe carries no stream
                if q.get("max_tokens") == 64 and q.get("stream")]
        self.assertEqual(len(sent), 4, sent)
        for q in sent:
            self.assertIs(False, (q.get("chat_template_kwargs") or {}).get("enable_thinking"), q)

    def test_depth_1m_lists_every_size_and_skips_what_does_not_fit(self):
        # The 1m tier is the 11 sizes at 50% only. The shipped mock reports a 65536 context: the sizes from 128k up
        # are SKIP rows with the reason, never filtered out of the selection, and the Depth table lists them.
        srv = self.server()
        state = self.path("depth-1m.jsonl")
        r = self.run_ok(srv, "--preset", "depth-1m", "--report-format", "markdown", "--state-file", state)
        recs = read_state(state)
        header = recs[0]
        self.assertEqual((header["suite"], header["preset"]), ("depth", "depth-1m"))
        self.assertEqual(header["selection"], {"max_context": None, "no_subagents": False, "turns": None,
                                               "depth_tier": "1m"})
        results = of_type(recs, "result")
        self.assertEqual([x["id"] for x in results],
                         ["DP_%sK_P50" % s for s in ("008", "016", "032", "064", "128", "192", "256", "384",
                                                     "512", "768", "1024")])
        ran = [x["id"] for x in results if x["eval_result"] != "SKIP"]
        self.assertEqual(ran, ["DP_008K_P50", "DP_016K_P50", "DP_032K_P50", "DP_064K_P50"], ran)
        skipped = {x["id"]: x["fail_reason"] for x in results if x["eval_result"] == "SKIP"}
        self.assertEqual(len(skipped), 7)
        for tid, reason in skipped.items():
            self.assertIn("ctx 65536", reason, tid)
        self.assertIn("### Depth", r.stdout)
        self.assertIn("| **1M**", r.stdout)  # the table lists every size up to 1M
        self.assertNotIn("DW_", r.stdout)  # no probes without --depth-warm

    def test_depth_skips_count_in_the_band_of_their_size(self):
        # A SKIP sent nothing (prompt_tokens 0) but the By context table bands it by the size it would have had: the
        # 1m sizes above --max-context never sit in 0-32k.
        srv = self.server()
        state = self.path("depth-skip-band.jsonl")
        r = self.run_ok(srv, "--preset", "depth-1m", "--max-context", "32k", "--report-format", "markdown",
                        "--state-file", state)
        skipped = [x for x in of_type(read_state(state), "result") if x["eval_result"] == "SKIP"]
        self.assertEqual(len(skipped), 8)  # 64k and up
        self.assertTrue(all(x["prompt_tokens"] == 0 and x["prompt_tokens_est"] > 50000 for x in skipped), skipped)
        table = r.stdout.split("### By context")[1]
        rows = {m.group(1): m.group(2).split("|") for m in re.finditer(r"^\| (\d+-\d+k)\s*\|(.*)$", table, re.M)}
        for x in skipped:  # the SKIP sits in the 32k band of its estimated size (est // 32768), with no PASS beside it
            lo = x["prompt_tokens_est"] // 32768 * 32
            row = rows["%d-%dk" % (lo, lo + 32)]
            self.assertEqual(row[0].strip(), "1", (x["id"], row))
            self.assertEqual(row[4].strip(), "*1*", (x["id"], row))  # the SKIP column
        self.assertEqual(rows["0-32k"][0].strip(), "3", rows)  # the three sizes that ran, and no SKIP
        self.assertEqual(rows["0-32k"][4].strip(), "0", rows)

    def test_depth_1m_full_lists_all_33_cases(self):
        srv = self.server()
        state = self.path("depth-1m-full.jsonl")
        self.run_ok(srv, "--preset", "depth-1m-full", "--state-file", state)
        recs = read_state(state)
        self.assertEqual(recs[0]["selection"]["depth_tier"], "1m-full")
        results = of_type(recs, "result")
        self.assertEqual(len(results), 33)
        ran = [x for x in results if x["eval_result"] != "SKIP"]
        self.assertEqual(len(ran), 12)  # 8k, 16k, 32k, 64k at three positions; the rest SKIP on the 65536 mock

    def test_depth_1m_passes_all_eleven_on_a_large_context_server(self):
        srv = self.server(extra=("--n-ctx", "1572864"))
        state = self.path("depth-1m-big.jsonl")
        r = self.run_ok(srv, "--preset", "depth-1m", "--report-format", "markdown", "--state-file", state)
        recs = read_state(state)
        self.assertEqual(recs[0]["selection"]["depth_tier"], "1m")
        results = of_type(recs, "result")
        self.assertEqual(len(results), 11)
        self.assertEqual([x["eval_result"] for x in results], ["PASS"] * 11, results)
        self.assertIn("| **1M**", r.stdout)

    def test_depth_warm_interleaves_the_1m_tier_probes(self):
        srv = self.server()
        state = self.path("depth-1m-warm.jsonl")
        self.run_ok(srv, "--preset", "depth-1m", "--depth-warm", "--state-file", state)
        ids = [x["id"] for x in of_type(read_state(state), "result")]
        self.assertEqual(len(ids), 22)  # every size, cold case and its cached probe
        self.assertEqual(ids[:4], ["DP_008K_P50", "DW_008K_P50", "DP_016K_P50", "DW_016K_P50"])
        self.assertIn("DW_1024K_P50", ids)  # the probe family covers the whole tier

    @POSIX_ONLY
    def test_resume_of_a_depth_1m_run_sends_only_the_missing_ids(self):
        # The preset comes back from the header's recorded argv, so the resumed run selects the 1m tier again and
        # sends only the ids the interrupted run never finished.
        srv = self.server(delay=0.3, extra=("--n-ctx", "1572864"))
        state = self.path("depth-1m-resume.jsonl")
        proc = subprocess.Popen([sys.executable, CLI, "--endpoint", srv.url, "--preset", "depth-1m",
                                 "--state-file", state],
                                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, encoding="utf-8",
                                env=ENV)
        try:
            deadline = time.time() + 60
            while time.time() < deadline and proc.poll() is None:
                if os.path.exists(state) and len(of_type(read_state(state), "result")) >= 2:
                    break
                time.sleep(0.05)
            self.assertIsNone(proc.poll(), "the run ended before it could be interrupted")
            proc.send_signal(signal.SIGINT)
            proc.communicate(timeout=30)
        finally:
            if proc.poll() is None:
                proc.kill()
        graded = {r["id"] for r in of_type(read_state(state), "result") if not r.get("error")}
        self.assertTrue(2 <= len(graded) < 11, graded)
        before = len(srv.all_requests())  # depth requests carry no tools, so count every logged request
        r = cli("--resume", state, "--endpoint", srv.url)
        self.assertEqual(r.returncode, 0, r.stdout[-1500:] + r.stderr[-1500:])
        recs = read_state(state)
        final = {}
        for rec in of_type(recs, "result"):
            final[rec["id"]] = rec
        self.assertEqual(len(final), 11)  # the whole tier: the resume sent the missing ids
        sent = [q for q in srv.all_requests()[before:]  # the warm-up asks with 256; the count probe no stream
                if q.get("max_tokens") == 64 and q.get("stream")]
        self.assertEqual(len(sent), 11 - len(graded))
        self.assertEqual(of_type(recs, "end")[-1]["cases"], 11)

    def test_depth_counts_prompts_when_the_server_offers_it(self):
        # The counting mock answers /count_tokens with the prompt tokens it would report: the fit test works from
        # the exact count (the SKIP reasons carry no `~`) and the result line stores it next to what the request
        # cost. --max-context 32k: 8k, 16k and 32k run, 64k up are SKIP rows.
        srv = self.server(extra=("--count-tokens",))
        state = self.path("depth-counted.jsonl")
        r = self.run_ok(srv, "--preset", "depth-1m", "--max-context", "32k", "--report-format", "markdown",
                        "--state-file", state)
        self.assertIn("prompt tokens of mock-model: counted by the server (/chat/completions/count_tokens)", r.stderr)
        results = of_type(read_state(state), "result")
        ran = [x for x in results if x["eval_result"] != "SKIP"]
        self.assertEqual([x["id"] for x in ran], ["DP_008K_P50", "DP_016K_P50", "DP_032K_P50"], ran)
        for x in ran:
            self.assertEqual(x["prompt_tokens_counted"], x["prompt_tokens"], x)  # the count is what the request costs
        skipped = {x["id"]: x["fail_reason"] for x in results if x["eval_result"] == "SKIP"}
        self.assertIn("--max-context 32768", skipped["DP_064K_P50"])
        for reason in skipped.values():
            self.assertNotIn("~", reason, reason)  # a counted prompt is exact, not an estimate

    def test_depth_without_a_count_route_keeps_the_estimate(self):
        srv = self.server()  # no --count-tokens: the route keeps answering 404
        state = self.path("depth-uncounted.jsonl")
        r = self.run_ok(srv, "--preset", "depth-1m", "--max-context", "32k", "--report-format", "markdown",
                        "--state-file", state)
        self.assertIn("prompt tokens of mock-model: ~ estimate (the server offers no count route)", r.stderr)
        results = of_type(read_state(state), "result")
        skipped = {x["id"]: x["fail_reason"] for x in results if x["eval_result"] == "SKIP"}
        self.assertIn("prompt ~", skipped["DP_064K_P50"])
        self.assertTrue(all("prompt_tokens_counted" not in x for x in results))

    @POSIX_ONLY  # the live screen needs a terminal: stdout on a pty, as TestParallelOnATerminal forces it
    def test_depth_prompt_tokens_line_sits_above_the_live_table(self):
        # The counting mock, --preset depth-1m --max-context 32k, default (tui) report format: the `prompt tokens
        # of` line comes before the table's top border, and every line between the top and the bottom border is a
        # box line. stderr stays off the pty: the spinner (stderr-only) would otherwise draw between the rows.
        srv = self.server(extra=("--count-tokens",))
        state = self.path("depth-tui.jsonl")
        master, slave = pty.openpty()
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 40, 160, 0, 0))
        proc = subprocess.Popen([sys.executable, CLI, "--endpoint", srv.url, "--preset", "depth-1m",
                                 "--max-context", "32k", "--state-file", state],
                                stdout=slave, stderr=subprocess.DEVNULL, env=ENV)
        os.close(slave)
        buf, deadline = b"", time.time() + TIMEOUT
        try:
            while time.time() < deadline:
                ready, _, _ = select.select([master], [], [], 0.5)
                if ready:
                    try:
                        data = os.read(master, 65536)
                    except OSError:
                        break
                    if not data:
                        break
                    buf += data
                elif proc.poll() is not None:
                    break
            proc.wait(timeout=10)
        finally:
            if proc.poll() is None:
                proc.kill()
            os.close(master)
        self.assertEqual(proc.returncode, 0, buf[-1500:].decode("utf-8", "replace"))
        text = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", buf.decode("utf-8", "replace"))
        lines = text.splitlines()
        prompt_at = next((i for i, ln in enumerate(lines) if "prompt tokens of mock-model:" in ln), None)
        top_at = next((i for i, ln in enumerate(lines) if ln.startswith("┌")), None)
        self.assertIsNotNone(prompt_at, text[-1500:])  # the line exists, above the table
        self.assertIsNotNone(top_at, text[-1500:])
        self.assertLess(prompt_at, top_at)  # above the top border, not inside the box
        bottom_at = next((i for i in range(top_at + 1, len(lines)) if lines[i].startswith("└")), None)
        self.assertIsNotNone(bottom_at, text[-1500:])
        for ln in lines[top_at:bottom_at + 1]:
            self.assertTrue(ln and ln[0] in "│├┌└┼", "a line inside the table is not a box line: %r" % ln[:80])

    def test_depth_warm_cache_hit_is_a_warn_with_the_code_still_found(self):
        # The mtplx mock reports most of the prompt cached: a cold depth case measured on it is a bad prefill
        # measurement, which is a WARN with a note, while the Depth table still shows the needle found.
        srv = self.server(flavor="mtplx")
        state = self.path("depth-mtplx.jsonl")
        r = self.run_ok(srv, "--suite", "depth", "--max-context", "32k", "--report-format", "markdown",
                        "--state-file", state)
        ran = [x for x in of_type(read_state(state), "result") if x["eval_result"] != "SKIP"]
        self.assertEqual(len(ran), 9, ran)
        for x in ran:
            self.assertEqual(x["eval_result"], "WARN", x)
            self.assertGreater(x["cached_tokens"], 0.1 * x["prompt_tokens"], x)
            self.assertEqual([n["code"] for n in x["notes"]], ["warm_prefill"], x)
            self.assertIn("cache hit, not a cold prefill (cached", x["fail_reason"], x)
            self.assertIn(" of %d prompt tokens" % x["prompt_tokens"], x["fail_reason"])
            self.assertEqual(x["fail_reason"], x["notes"][0]["text"])
        self.assertIn("### Depth", r.stdout)
        self.assertIn("cache hit on a cold prefill", r.stdout)
        for size in ("8k", "16k", "32k"):
            row = next(line for line in r.stdout.splitlines() if line.startswith("| **%s**" % size))
            self.assertEqual(row.count("\u2713"), 3, row)
        gate = cli("--state", state, "--gate", "warn<=0")
        self.assertEqual(gate.returncode, 3, gate.stdout + gate.stderr)

    def test_depth_rejects_the_replay_selection_options(self):
        srv = self.server()
        for argv in (("--turns", "1-3"), ("--no-subagents",), ("--fixture", "x.json.gz")):
            r = cli("--endpoint", srv.url, "--suite", "depth", *argv)
            self.assertEqual(r.returncode, 2, r.stderr)
            self.assertIn("not with the smoke, sanity, toolcall, depth, math, reasoning, canary and vision suites",
                          r.stderr, r.stderr)

    def test_judge_and_replay_in_report_formats(self):
        srv = self.server()
        judge = self.run_ok(srv, "--suite", "judge", "--report-format", "markdown", "--state-file", self.path("j.jsonl"))
        self.assertIn("|", judge.stdout)
        for fmt in ("markdown", "chat-compact"):
            state = self.path("r-%s.jsonl" % fmt)
            r = self.run_ok(srv, *REPLAY, "--report-format", fmt, "--state-file", state)
            self.assertIn("R001_main_e0_t000", r.stdout)
            if fmt == "markdown":
                self.assertIn("|", r.stdout)
            self.assertEqual(len(of_type(read_state(state), "result")), 6)

    def test_json_report_and_csv_export_on_mock_server(self):
        srv = self.server()
        state_path = self.path("r-json.jsonl")
        csv_path = self.path("cases.csv")
        r = self.run_ok(
            srv, *REPLAY, "--report-format", "json", "--export-cases", csv_path, "--state-file", state_path
        )
        doc = json.loads(r.stdout)
        self.assertEqual(doc["format"], 1)
        self.assertNotIn("comparison", doc)
        self.assertEqual(len(doc["runs"]), 1)
        self.assertEqual(len(doc["runs"][0]["cases"]), 6)
        self.assertIsNone(doc["runs"][0]["comparison"])
        self.assertEqual(doc["runs"][0]["run"]["state_file"], "r-json.jsonl")
        with open(csv_path, encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 6)
        self.assertEqual(rows[0]["id"], "R001_main_e0_t000")
        self.assertEqual(rows[0]["state_file"], "r-json.jsonl")

    def test_a_state_of_a_homegrown_fixture_shows_from_any_directory(self):
        """A run of a fixture built outside fixtures/: with --fixture FILE it regrades from any directory, and without
        it the warning says the file was not found, not that it changed."""
        srv = self.server()
        fxdir = self.path("myfixtures")
        os.makedirs(fxdir)
        fx = os.path.join(fxdir, "my-judge.json.gz")
        shutil.copyfile(os.path.join(ROOT, "fixtures", "judge.json.gz"), fx)
        state = self.path("j.jsonl")
        self.run_ok(srv, "--suite", "judge", "--fixture", fx, "--state-file", state)
        self.assertEqual(of_type(read_state(state), "run")[0]["fixture"]["file"], "my-judge.json.gz")
        elsewhere = self.path("elsewhere")  # a directory that holds no fixture, and not the state file's own
        os.makedirs(elsewhere)
        shown = cli("--state", state, cwd=elsewhere)
        self.assertEqual(shown.returncode, 0, shown.stdout[-1500:] + shown.stderr[-1500:])
        self.assertIn("fixture my-judge.json.gz not found (looked in", shown.stderr)
        self.assertIn("pass --fixture FILE to regrade", shown.stderr)
        self.assertNotIn("changed since this run", shown.stderr)
        shown = cli("--state", state, "--fixture", fx, cwd=elsewhere)
        self.assertEqual(shown.returncode, 0, shown.stdout[-1500:] + shown.stderr[-1500:])
        self.assertNotIn("not found", shown.stderr)
        self.assertNotIn("changed since this run", shown.stderr)
        self.assertNotIn("could not be re-graded", shown.stderr)

    def test_reference_run_of_the_deterministic_mock_agrees_with_itself(self):
        srv = self.server()
        ref = self.path("ref.jsonl")
        self.run_ok(srv, *REPLAY, "--temperature", "0", "--state-file", ref)
        state = self.path("quant.jsonl")
        r = self.run_ok(srv, *REPLAY, "--temperature", "0", "--reference", ref, "--match", "calls", "--state-file", state)
        self.assertIn("same calls 100%", r.stdout)
        self.assertIn("same first step 100%", r.stdout)
        self.assertNotIn("temperature 0", r.stderr)
        head = of_type(read_state(state), "run")[0]
        self.assertEqual(head["reference"]["file"], "ref.jsonl")
        self.assertEqual(head["reference"]["match"], "calls")
        self.assertEqual(len(head["reference"]["sha256"]), 64)
        shown = cli("--state", state, "--reference", ref, "--match", "exact")
        self.assertEqual(shown.returncode, 0, shown.stdout[-1500:] + shown.stderr[-1500:])
        self.assertIn("same calls 100%", shown.stdout)

    def test_gate_passes_and_fails_on_a_mock_run(self):
        srv = self.server()
        state = self.path("gate.jsonl")
        r = self.run_ok(srv, *REPLAY, "--temperature", "0", "--state-file", state, "--gate", "fail<=0")
        self.assertEqual(r.returncode, 0, r.stdout[-1500:] + r.stderr[-1500:])
        self.assertIn("gate: 1 rules, 0 failed", r.stdout)
        self.assertLess(r.stdout.index("done"), r.stdout.index("gate: 1 rules"))  # after the final output
        r = cli("--endpoint", srv.url, *REPLAY, "--temperature", "0", "--state-file", self.path("gate2.jsonl"),
                "--gate", "warn<=0")  # every mock answer has a schema WARN
        self.assertEqual(r.returncode, 3, r.stdout[-1500:] + r.stderr[-1500:])
        self.assertIn("FAIL", r.stdout)
        r = self.run_ok(srv, *REPLAY, "--temperature", "0", "--state-file", self.path("gate3.jsonl"),
                        "--compare-state", state, "--gate", "decode_tps>=-5%,fail<=+0")
        self.assertIn("gate: 2 rules, 0 failed", r.stdout)
        self.assertIn("ok    fail<=+0", r.stdout)

    def test_noise_floor_from_two_mock_runs_feeds_reference_report(self):
        srv = self.server()
        r1 = self.path("r1.jsonl")
        r2 = self.path("r2.jsonl")
        cand = self.path("cand.jsonl")
        floor = self.path("floor.json")
        self.run_ok(srv, *REPLAY, "--temperature", "0", "--state-file", r1)
        self.run_ok(srv, *REPLAY, "--temperature", "0", "--state-file", r2)
        self.run_ok(srv, *REPLAY, "--temperature", "0", "--state-file", cand)

        nf_tool = os.path.join(ROOT, "tools", "noise_floor.py")
        nf = subprocess.run([sys.executable, nf_tool, "--write", floor, r1, r2],
                            capture_output=True, text=True, encoding="utf-8", env=ENV, timeout=TIMEOUT)
        self.assertEqual(nf.returncode, 0, nf.stdout + nf.stderr)
        self.assertIn("100% (61-100)", nf.stdout)
        self.assertIn("2 runs give 1 pair", nf.stdout)
        with open(floor, encoding="utf-8") as f:
            floor_data = json.load(f)
        self.assertEqual(floor_data["turns"], 6)
        self.assertEqual(floor_data["levels"]["calls"]["mean"], 100.0)

        shown = cli("--state", cand, "--reference", r1, "--match", "calls", "--noise-floor", floor, "--no-mdcat")
        self.assertEqual(shown.returncode, 0, shown.stdout[-1500:] + shown.stderr[-1500:])
        self.assertEqual(shown.stderr.strip(), "")
        self.assertNotIn("of 100%", shown.stdout)
        self.assertNotIn("of the self-agreement 100%", shown.stdout)
        self.assertIn("same calls on stable turns 100% (6 turns)", shown.stdout)
        self.assertIn("Same calls on stable turns %", shown.stdout)
        self.assertIn(
            "Noise floor: floor.json (self-agreement: step 100%, tools 100%, targets 100%, calls 100%; "
            "6/6 turns stable on calls).",
            shown.stdout,
        )

    def test_reference_warns_about_live_run_temperature(self):
        srv = self.server()
        ref = self.path("ref.jsonl")
        self.run_ok(srv, *REPLAY, "--temperature", "0", "--state-file", ref)
        r = self.run_ok(srv, *REPLAY, "--temperature", "0.6", "--reference", ref,
                        "--match", "targets", "--no-save-state")
        warns = [ln for ln in r.stderr.splitlines() if ln.startswith("warning:")]
        self.assertEqual(len(warns), 1, warns)
        self.assertIn("this run was sent at temperature 0.6", warns[0])

    def test_json_stores_the_judging_warnings_of_a_live_run_and_its_baseline(self):
        srv = self.server()
        ref, base = self.path("ref.jsonl"), self.path("base.jsonl")
        self.run_ok(srv, *REPLAY, "--temperature", "0", "--state-file", ref)
        self.run_ok(srv, *REPLAY, "--temperature", "0.6", "--state-file", base)
        r = self.run_ok(srv, *REPLAY, "--temperature", "0.6", "--reference", ref, "--match", "targets",
                        "--compare-state", base, "--no-save-state", "--report-format", "json")
        lines = [ln[len("warning: "):] for ln in r.stderr.splitlines() if ln.startswith("warning:")]
        self.assertEqual(len(lines), 2, lines)
        run = json.loads(r.stdout)["runs"][0]
        self.assertEqual(run["warnings"], [x for x in lines if "this run was sent" in x])
        self.assertEqual(run["comparison"]["baseline"]["warnings"], [x for x in lines if "the baseline (" in x])
        self.assertEqual(len(run["warnings"]) + len(run["comparison"]["baseline"]["warnings"]), 2)

    def test_state_replays_without_a_server(self):
        srv = self.server()
        state = self.path("s.jsonl")
        live = self.run_ok(srv, *REPLAY, "--state-file", state)
        srv.stop()
        replayed = cli("--state", state)
        self.assertEqual(replayed.returncode, 0, replayed.stdout[-1500:] + replayed.stderr[-1500:])
        self.assertIn("R006_main_e0_t005", replayed.stdout)
        self.assertIn("R006_main_e0_t005", live.stdout)

    @POSIX_ONLY
    def test_resume_sends_only_the_missing_requests(self):
        srv = self.server(delay=0.4)
        state = self.path("resume.jsonl")
        proc = subprocess.Popen([sys.executable, CLI, "--endpoint", srv.url, *REPLAY, "--state-file", state],
                                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, encoding="utf-8", env=ENV)
        try:
            deadline = time.time() + 30
            while time.time() < deadline and proc.poll() is None:
                if os.path.exists(state) and len(of_type(read_state(state), "result")) >= 2:
                    break
                time.sleep(0.05)
            self.assertIsNone(proc.poll(), "the run ended before it could be interrupted")
            proc.send_signal(signal.SIGINT)
            stderr = proc.communicate(timeout=20)[1]
        finally:
            if proc.poll() is None:
                proc.kill()
        graded = {r["id"] for r in of_type(read_state(state), "result") if not r.get("error")}
        self.assertTrue(2 <= len(graded) < 6, graded)
        before = len(srv.requests())
        tail = stderr.rstrip().splitlines()[-2:]  # the last lines: how to continue
        self.assertTrue(tail[0].startswith("interrupted: "), stderr[-500:])
        parts = shlex.split(tail[1])
        self.assertEqual(parts[0], "python3")
        self.assertEqual(parts[2], "--resume")
        r = subprocess.run([sys.executable, *parts[1:]],  # exactly the printed command
                           capture_output=True, text=True, encoding="utf-8", env=ENV, timeout=TIMEOUT)
        self.assertEqual(r.returncode, 0, r.stdout[-1500:] + r.stderr[-1500:])
        recs = read_state(state)
        self.assertTrue(of_type(recs, "resume"), "no resume record")
        final = {}
        for r in of_type(recs, "result"):
            final[r["id"]] = r
        self.assertEqual(len(final), 6)
        for r in final.values():
            self.assertFalse(r.get("error"), r)
            self.assertTrue(r.get("eval_result"), r)
        self.assertEqual(len(srv.requests()) - before, 6 - len(graded))
        self.assertEqual(of_type(recs, "end")[-1]["cases"], 6)

    def finished_run(self, srv, name, *extra):
        """A complete six-case coding run on the mock: its state file path and the case ids in order."""
        state = self.path(name)
        self.run_ok(srv, *REPLAY, "--state-file", state, *extra)
        return state, [r["id"] for r in of_type(read_state(state), "result")]

    def rewrite_results(self, state, skip=(), error=()):
        """Turn the stored results of the given ids into SKIP (context too small) or error results."""
        out = []
        for rec in read_state(state):
            new = rec
            if rec.get("type") == "result" and rec["id"] in skip:
                new = {"type": "result", "id": rec["id"], "eval_result": "SKIP", "notes": [], "text": "",
                       "fail_reason": "prompt 217681 + 4096 reserve > ctx 221169", "prompt_tokens": 0}
            elif rec.get("type") == "result" and rec["id"] in error:
                new = dict(rec, error="connection reset", eval_result="FAIL")
            out.append(new)
        with open(state, "w", encoding="utf-8") as f:
            f.write("".join(json.dumps(r) + "\n" for r in out))

    def test_resume_keeps_skipped_cases_unless_resend_skipped(self):  # passes-at-base: guards the unchanged default
        srv = self.server()
        state, ids = self.finished_run(srv, "skips.jsonl")
        self.rewrite_results(state, skip=ids[1:3], error=ids[3:4])
        before = len(srv.requests())
        r = cli("--resume", state, "--endpoint", srv.url)
        self.assertEqual(r.returncode, 0, r.stdout[-1500:] + r.stderr[-1500:])
        self.assertEqual(len(srv.requests()) - before, 1)  # the error only
        self.assertIn("5 of 6 cases done, 1 to run", r.stderr)
        final = {x["id"]: x for x in of_type(read_state(state), "result")}
        self.assertEqual([final[i]["eval_result"] for i in ids[1:3]], ["SKIP", "SKIP"])

    def test_resend_skipped_sends_the_skips_and_errors_in_order_and_not_the_later_cases(self):
        srv = self.server()
        state, ids = self.finished_run(srv, "resend.jsonl")
        self.rewrite_results(state, skip=ids[1:3], error=ids[3:4])
        later = [x for x in of_type(read_state(state), "result") if x["id"] in ids[4:]]
        before = len(srv.requests())
        r = cli("--resume", state, "--resend-skipped", "--endpoint", srv.url)
        self.assertEqual(r.returncode, 0, r.stdout[-1500:] + r.stderr[-1500:])
        self.assertEqual(len(srv.requests()) - before, 3)
        self.assertIn("3 of 6 cases done, 3 to run (2 re-sent SKIP)", r.stderr)
        recs = read_state(state)
        results = of_type(recs, "result")
        self.assertEqual([x["id"] for x in results[-3:]], ids[1:4])  # the recorded order, appended after the resume
        final = {x["id"]: x for x in results}  # the last line of an id wins
        for i in ids[1:4]:
            self.assertNotIn(final[i]["eval_result"], ("SKIP", None), final[i])
            self.assertFalse(final[i].get("error"))
        self.assertEqual([final[x["id"]] for x in later], later)  # not sent again
        self.assertEqual(of_type(recs, "end")[-1]["cases"], 6)
        shown = cli("--state", state)
        self.assertEqual(shown.returncode, 0, shown.stderr)
        self.assertNotIn("SKIP", shown.stdout.split("Comparison")[0].replace("0 SKIP", ""))
        self.assertTrue(of_type(recs, "resume")[-1]["argv"])
        header = of_type(recs, "run")[0]
        self.assertNotIn("--resend-skipped", header["argv"])  # a run-time option of that invocation only
        again = cli("--resume", state, "--endpoint", srv.url)  # a later plain --resume goes on as before
        self.assertEqual(again.returncode, 0, again.stderr)
        self.assertEqual(len(srv.requests()) - before, 3)

    def test_resend_skipped_needs_resume(self):
        r = cli("--resend-skipped", "--suite", "smoke")
        self.assertEqual(r.returncode, 2)
        self.assertIn("--resend-skipped needs --resume", r.stderr)

    def test_resend_skipped_is_refused_with_own_compaction(self):
        srv = self.server()
        state, _ = self.finished_run(srv, "own.jsonl")
        recs = read_state(state)  # a run recorded as an own-compaction one (the mock selection holds no compaction)
        recs[0]["argv"] = recs[0]["argv"] + ["--own-compaction"]
        with open(state, "w", encoding="utf-8") as f:
            f.write("".join(json.dumps(x) + "\n" for x in recs))
        r = cli("--resume", state, "--resend-skipped", "--endpoint", srv.url)
        self.assertEqual(r.returncode, 2)
        self.assertIn("--resend-skipped does not work with --own-compaction", r.stderr)

    def test_resend_skipped_reopens_a_done_manifest_entry_for_its_skips_only(self):
        s1 = self.server(flavor="llamacpp")
        s2 = self.server(flavor="generic")
        base = self.path("two.jsonl")
        self.run_ok(s1, *REPLAY, "--endpoint", s2.url, "--state-file", base)
        manifest = self.path("two.manifest.json")
        with open(manifest, encoding="utf-8") as f:
            mf = json.load(f)
        self.assertEqual([t["status"] for t in mf["targets"]], ["done", "done"])
        state_b = self.path(mf["targets"][1]["state_file"])
        ids = [x["id"] for x in of_type(read_state(state_b), "result")]
        self.rewrite_results(state_b, skip=ids[2:4])
        b1, b2 = len(s1.requests()), len(s2.requests())
        r = cli("--resume", manifest, "--resend-skipped", "--endpoint", s1.url, "--endpoint", s2.url)
        self.assertEqual(r.returncode, 0, r.stdout[-1500:] + r.stderr[-1500:])
        self.assertEqual(len(s1.requests()), b1)  # a done entry without SKIPs stays as it is
        self.assertEqual(len(s2.requests()) - b2, 2)
        final = {x["id"]: x for x in of_type(read_state(state_b), "result")}
        self.assertNotIn("SKIP", {final[i]["eval_result"] for i in ids})
        with open(manifest, encoding="utf-8") as f:
            self.assertEqual([t["status"] for t in json.load(f)["targets"]], ["done", "done"])

    @POSIX_ONLY
    def test_resume_multi_model_manifest(self):
        s1 = self.server(flavor="llamacpp", delay=0.05)
        s2 = self.server(flavor="generic", delay=0.4)
        state_base = self.path("multi.jsonl")
        manifest = self.path("multi.manifest.json")
        proc = subprocess.Popen(
            [sys.executable, CLI, "--endpoint", s1.url, "--endpoint", s2.url, *REPLAY, "--state-file", state_base],
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, encoding="utf-8", env=ENV,
        )
        state_b = None
        try:
            deadline = time.time() + 40
            while time.time() < deadline and proc.poll() is None:
                if state_b is None and os.path.isfile(manifest):
                    with open(manifest, encoding="utf-8") as f:
                        state_b = self.path(json.load(f)["targets"][1]["state_file"])
                if state_b and os.path.exists(state_b) and len(of_type(read_state(state_b), "result")) >= 2:
                    break
                time.sleep(0.05)
            self.assertIsNone(proc.poll(), "the run ended before it could be interrupted")
            proc.send_signal(signal.SIGINT)
            stderr = proc.communicate(timeout=20)[1]
        finally:
            if proc.poll() is None:
                proc.kill()
        self.assertTrue(os.path.isfile(manifest), "manifest not created")
        self.assertIsNotNone(state_b)
        graded_b = {r["id"] for r in of_type(read_state(state_b), "result") if not r.get("error")}
        self.assertTrue(2 <= len(graded_b) < 6, graded_b)
        s1_before = len(s1.requests())
        s2_before = len(s2.requests())
        tail = stderr.rstrip().splitlines()[-2:]
        self.assertTrue(tail[0].startswith("interrupted: "), stderr[-500:])
        parts = shlex.split(tail[1])
        self.assertEqual(parts[0], "python3")
        self.assertEqual(parts[2], "--resume")
        self.assertTrue(parts[3].endswith("multi.manifest.json"), parts)
        r = subprocess.run([sys.executable, *parts[1:]],
                           capture_output=True, text=True, encoding="utf-8", env=ENV, timeout=TIMEOUT)
        self.assertEqual(r.returncode, 0, r.stdout[-1500:] + r.stderr[-1500:])
        self.assertEqual(len(s1.requests()), s1_before, "first model should not be re-sent")
        self.assertEqual(len(s2.requests()) - s2_before, 6 - len(graded_b))
        self.assertIn("Comparison", r.stdout)
        with open(manifest, encoding="utf-8") as f:
            mf = json.load(f)
        self.assertEqual([t["status"] for t in mf["targets"]], ["done", "done"])

    def test_a_fresh_run_refuses_a_state_file_that_holds_a_run(self):
        srv = self.server()
        sf = self.path("again.jsonl")
        self.run_ok(srv, *REPLAY, "--state-file", sf)
        sent = len(srv.all_requests())
        r = cli("--endpoint", srv.url, *REPLAY, "--state-file", sf)
        self.assertEqual(r.returncode, 2, r.stderr[-1500:])
        self.assertIn("already holds a run: continue it with --resume %s" % sf, r.stderr)
        self.assertEqual(len(srv.all_requests()), sent)
        self.assertEqual(len(of_type(read_state(sf), "run")), 1)

    def test_a_fresh_multi_model_run_refuses_its_earlier_files(self):
        s1, s2 = self.server(flavor="llamacpp"), self.server(flavor="generic")
        sf = self.path("multi.jsonl")
        args = ("--endpoint", s1.url, "--endpoint", s2.url, *REPLAY, "--state-file", sf)
        r = cli(*args)
        self.assertEqual(r.returncode, 0, r.stderr[-1500:])
        sent = len(s1.all_requests()) + len(s2.all_requests())
        r = cli(*args)
        self.assertEqual(r.returncode, 2, r.stderr[-1500:])
        self.assertIn("continue it with --resume %s" % self.path("multi.manifest.json"), r.stderr)
        self.assertEqual(len(s1.all_requests()) + len(s2.all_requests()), sent)

    @POSIX_ONLY
    def test_resume_repeat_manifest(self):
        s1 = self.server(flavor="llamacpp", delay=0.05)
        s2 = self.server(flavor="generic", delay=0.4)
        state_base = self.path("multi.jsonl")
        manifest = self.path("multi.manifest.json")
        proc = subprocess.Popen(
            [sys.executable, CLI, "--endpoint", s1.url, "--endpoint", s2.url, *REPLAY, "--repeat", "2",
             "--state-file", state_base],
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, encoding="utf-8", env=ENV,
        )
        state_b2 = None
        try:
            deadline = time.time() + 40
            while time.time() < deadline and proc.poll() is None:
                if state_b2 is None and os.path.isfile(manifest):
                    with open(manifest, encoding="utf-8") as f:
                        state_b2 = self.path(json.load(f)["targets"][3]["state_file"])
                if state_b2 and os.path.exists(state_b2) and len(of_type(read_state(state_b2), "result")) >= 2:
                    break
                time.sleep(0.05)
            self.assertIsNone(proc.poll(), "the run ended before it could be interrupted")
            proc.send_signal(signal.SIGINT)
            stderr = proc.communicate(timeout=20)[1]
        finally:
            if proc.poll() is None:
                proc.kill()
        self.assertIsNotNone(state_b2)
        graded_b2 = {r["id"] for r in of_type(read_state(state_b2), "result") if not r.get("error")}
        self.assertTrue(2 <= len(graded_b2) < 6, graded_b2)
        s1_before = len(s1.all_requests())
        s2_before = len(s2.requests())
        tail = stderr.rstrip().splitlines()[-2:]
        self.assertTrue(tail[0].startswith("interrupted: "), stderr[-500:])
        parts = shlex.split(tail[1])
        self.assertEqual(parts[2], "--resume")
        r = subprocess.run([sys.executable, *parts[1:]],
                           capture_output=True, text=True, encoding="utf-8", env=ENV, timeout=TIMEOUT)
        self.assertEqual(r.returncode, 0, r.stdout[-1500:] + r.stderr[-1500:])
        self.assertNotIn("warning:", r.stderr)
        self.assertEqual(len(s1.all_requests()), s1_before, "the finished model gets nothing, not even a warm-up")
        self.assertEqual(len(s2.requests()) - s2_before, 6 - len(graded_b2))
        with open(manifest, encoding="utf-8") as f:
            mf = json.load(f)
        self.assertEqual([t["status"] for t in mf["targets"]], ["done"] * 4)
        self.assertEqual([t["repeat"]["index"] for t in mf["targets"]], [1, 2, 1, 2])
        named = {self.path(t["state_file"]) for t in mf["targets"]}
        self.assertEqual(len(named), 4)
        on_disk = {os.path.join(self.tmp, n) for n in os.listdir(self.tmp)
                   if n.startswith("multi_") and n.endswith(".jsonl")}
        self.assertEqual(named, on_disk)
        self.assertEqual(len(of_type(read_state(state_b2), "result")), 6)

    def test_return_progress_only_to_llamacpp(self):
        llama = self.server(flavor="llamacpp")
        self.run_ok(llama, "--suite", "coding", "--turns", "1-2", "--no-save-state")
        reqs = llama.requests()
        self.assertTrue(reqs)
        self.assertTrue(all(r.get("return_progress") is True for r in reqs))
        generic = self.server(flavor="generic")
        self.run_ok(generic, "--suite", "coding", "--turns", "1-2", "--no-save-state")
        reqs = generic.requests()
        self.assertTrue(reqs)
        self.assertFalse(any("return_progress" in r for r in reqs))

    def live_prefill_segments(self, srv, *args):
        """Run the CLI with stderr on a pty (the live line only draws on a terminal) and return the `prefill …` pieces
        of the live line it drew, as text."""
        master, slave = pty.openpty()
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 40, 160, 0, 0))
        proc = subprocess.Popen([sys.executable, CLI, "--endpoint", srv.url, "--suite", "coding", "--turns", "1-1",
                                 "--no-save-state", *args], stdout=subprocess.DEVNULL, stderr=slave, env=ENV)
        os.close(slave)
        buf, deadline = b"", time.time() + TIMEOUT
        try:
            while time.time() < deadline:
                ready, _, _ = select.select([master], [], [], 0.5)
                if ready:
                    try:
                        data = os.read(master, 65536)
                    except OSError:
                        break
                    if not data:
                        break
                    buf += data
                elif proc.poll() is not None:
                    break
            proc.wait(timeout=10)
        finally:
            if proc.poll() is None:
                proc.kill()
            os.close(master)
        self.assertEqual(proc.returncode, 0, buf[-1500:])
        return re.findall(r"prefill [^\x1b]*", buf.decode("utf-8", "replace"))

    @POSIX_ONLY  # live_prefill_segments needs a pseudo-terminal
    def test_mtplx_small_append_shows_the_estimate_not_zero_percent(self):
        srv = self.server(flavor="mtplx", delay=3.0)  # the suffix fits one 2048-token chunk: no reading until the end
        segs = self.live_prefill_segments(srv)
        pcts = [m.group(1) for seg in segs for m in [re.search(r"(~?\d+)%", seg)] if m]
        # no history for an estimate here, so only the timer shows: never "0% <?" from the zero-new-token reading
        self.assertFalse(pcts, segs)

    @POSIX_ONLY  # live_prefill_segments needs a pseudo-terminal
    def test_mtplx_multi_chunk_prefill_gives_a_real_percentage(self):
        srv = self.server(flavor="mtplx", delay=4.0, extra=("--chunk", "4", "--cached-ratio", "0.2"))
        segs = self.live_prefill_segments(srv)
        pcts = [m.group(1) for seg in segs for m in [re.search(r"(~?\d+)%", seg)] if m]
        self.assertTrue(pcts, segs)
        self.assertTrue(any(not p.startswith("~") and int(p) > 0 for p in pcts), segs)  # real: from the snapshot
        real = [int(p) for p in pcts if not p.startswith("~")]
        self.assertEqual(real, sorted(real), segs)  # never backwards

    @POSIX_ONLY  # live_prefill_segments needs a pseudo-terminal
    def test_no_prompt_progress_turns_the_snapshot_off(self):
        srv = self.server(flavor="mtplx", delay=2.0)
        segs = self.live_prefill_segments(srv, "--no-prompt-progress")
        self.assertFalse(any(re.search(r"(?<!~)\b\d+%", seg) for seg in segs), segs)

    def test_ollama_mock_server(self):
        srv = self.server(flavor="ollama")
        state = self.path("ollama-smoke.jsonl")
        r = self.run_ok(srv, "--suite", "smoke", "--state-file", state)
        self.assertIn("ollama 0.40.15", r.stdout)
        self.assertIn("Q4_K_M", r.stdout)
        recs = read_state(state)
        self.assertEqual(recs[0]["type"], "run")
        self.assertEqual(recs[0]["server"]["kind"], "ollama")
        self.assertEqual(recs[0]["n_ctx"], 262144)
        self.assertEqual(recs[0]["model_info"], {
            "quant": "Q4_K_M",
            "format": "gguf",
            "family": "qwen35",
            "parameter_size": "27.3B",
            "context_length": 262144,
            "runner": "llamacpp",
            "digest": "4010bd202712ea6bee89a163733011c461085c2bd1154caa2a49bcabb7c5eaa6",
        })

    def test_lmstudio_mock_server(self):
        srv = self.server(flavor="lmstudio")
        state = self.path("lmstudio-smoke.jsonl")
        r = self.run_ok(srv, "--suite", "smoke", "--state-file", state)
        self.assertIn("LM Studio", r.stdout)
        self.assertIn("4bit", r.stdout)
        recs = read_state(state)
        self.assertEqual(recs[0]["type"], "run")
        self.assertEqual(recs[0]["server"]["kind"], "lmstudio")
        self.assertEqual(recs[0]["n_ctx"], 65536)
        self.assertEqual(recs[0]["model_info"], {
            "quant": "4bit",
            "format": "mlx",
            "family": "mock_arch",
            "context_length": 65536,
        })
        res = [rec for rec in recs if rec.get("type") == "result"]
        self.assertTrue(res)
        self.assertIsNone(res[0]["native_decode_tps"])  # a stream carries no speeds
        self.assertIsNone(res[0]["native_ttft_ms"])
        self.assertIsNone(res[0].get("cached_tokens"))
        self.assertIsNone(res[0]["native_prefill_tps"])  # prompt_tokens / TTFT is no native figure
        self.assertEqual(res[0]["metrics"]["speculation"], {"drafted_tokens": 49, "accepted_draft_tokens": 21})
        posts = [p for p in srv.paths() if p.startswith("POST")]
        self.assertTrue(posts)
        self.assertEqual(set(posts), {"POST /api/v0/chat/completions"})
        self.assertTrue(recs[0]["endpoint"].endswith("/api/v0"), recs[0]["endpoint"])

    def test_mlx_dspark_mock_server(self):
        srv = self.server(flavor="mlx-dspark")
        state = self.path("dspark-smoke.jsonl")
        r = self.run_ok(srv, "--suite", "smoke", "--state-file", state)
        self.assertIn("mlx-dspark 0.20.4", r.stdout)
        self.assertIn("mlx-community/Qwen3.8-27B-4bit", r.stdout)
        self.assertIn("incoai/Qwen3.8-27B-DFlash2", r.stdout)
        self.assertNotIn("/Users/", r.stdout)
        recs = read_state(state)
        self.assertEqual(recs[0]["server"]["kind"], "mlx-dspark")
        self.assertEqual(recs[0]["server"]["version"], "0.20.4")
        self.assertEqual(recs[0]["model_info"], {"label": "mlx-community/Qwen3.8-27B-4bit", "mode": "dflash",
                                                 "drafter": "incoai/Qwen3.8-27B-DFlash2"})
        self.assertNotIn("/Users/", json.dumps(recs[0]))
        res = [rec for rec in recs if rec.get("type") == "result"]
        self.assertEqual(res[0]["native_decode_tps"], 50.9)  # decode_tokens_per_sec, not tokens_per_sec
        self.assertEqual(res[0]["metrics"]["speculation"]["cycles"], 15)

    def test_mlx_lm_mock_server(self):
        srv = self.server(flavor="mlx_lm")
        state = self.path("mlxlm-smoke.jsonl")
        r = self.run_ok(srv, "--suite", "smoke", "--state-file", state)
        self.assertIn("mlx_lm.server", r.stdout)
        recs = read_state(state)
        self.assertEqual(recs[0]["server"]["kind"], "mlx_lm")
        self.assertEqual(recs[0]["model"], "mlx-community/Mock-4bit")

    def test_generic_mock_is_not_taken_for_mlx_lm(self):
        srv = self.server(flavor="generic")
        state = self.path("generic-smoke.jsonl")
        self.run_ok(srv, "--suite", "smoke", "--state-file", state)
        self.assertEqual(read_state(state)[0]["server"]["kind"], "generic")

    def test_lmstudio_debug_names_the_route_and_the_last_chunk(self):
        srv = self.server(flavor="lmstudio")
        env = dict(ENV, REPLAY_BENCH_DEBUG="1")
        r = subprocess.run([sys.executable, CLI, "--suite", "smoke", "--endpoint", srv.url, "--no-save-state"],
                           capture_output=True, text=True, encoding="utf-8", env=env, timeout=TIMEOUT)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("[debug] POST ", r.stderr)
        self.assertIn("/api/v0/chat/completions", r.stderr)
        self.assertIn("last chunk keys", r.stderr)
        self.assertIn("'stats'", r.stderr)  # the last chunk carries `stats`
        self.assertIn("'total_draft_tokens_count': 49", r.stderr)
        quiet = cli("--suite", "smoke", "--endpoint", srv.url, "--no-save-state")
        self.assertNotIn("[debug]", quiet.stderr)

    def test_lmstudio_falls_back_to_v1_when_v0_chat_is_404(self):
        srv = self.server(flavor="lmstudio", extra=("--v0-chat-status", "404"))
        state = self.path("lmstudio-fallback.jsonl")
        r = self.run_ok(srv, "--suite", "smoke", "--state-file", state)
        self.assertEqual(r.stderr.count("using http://"), 1, r.stderr)
        posts = [p for p in srv.paths() if p.startswith("POST")]
        self.assertEqual(posts[0], "POST /api/v0/chat/completions")  # tried once, then /v1 for the rest
        self.assertEqual(posts.count("POST /api/v0/chat/completions"), 1, posts)
        self.assertTrue(len(posts) > 1)
        self.assertEqual(set(posts[1:]), {"POST /v1/chat/completions"})
        recs = read_state(state)
        self.assertTrue(recs[0]["endpoint"].endswith("/v1"), recs[0]["endpoint"])
        res = of_type(recs, "result")
        self.assertEqual(len(res), 4)
        self.assertFalse([x for x in res if x.get("error")])

    def test_repeat_judge_deterministic_yes_and_no(self):
        srv_ok = self.server()
        state = self.path("judge-rep.jsonl")
        r = self.run_ok(srv_ok, "--suite", "judge", "--temperature", "0", "--repeat", "2",
                        "--state-file", state, "--no-mdcat")
        p1, p2 = self.path("judge-rep_r1.jsonl"), self.path("judge-rep_r2.jsonl")
        self.assertTrue(os.path.isfile(p1))
        self.assertTrue(os.path.isfile(p2))
        self.assertEqual(len(srv_ok.all_requests()), 13)  # 1 warmup + 6 * 2 passes
        h1, h2 = of_type(read_state(p1), "run")[0], of_type(read_state(p2), "run")[0]
        self.assertEqual(h1["repeat"], {"index": 1, "of": 2})
        self.assertEqual(h2["repeat"], {"index": 2, "of": 2})
        self.assertNotIn("cache_warm_start", h1)
        self.assertTrue(h2["cache_warm_start"])
        self.assertIn("Warm cache start (pass 2/2)", r.stdout)
        self.assertIn("Repeat summary", r.stdout)
        self.assertIn("deterministic: yes (6/6 identical calls)", r.stdout)

        shown2 = cli("--state", p2, "--no-mdcat")
        self.assertEqual(shown2.returncode, 0, shown2.stderr)
        self.assertIn("Warm cache start (pass 2/2)", shown2.stdout)

        srv_vary = self.server(extra=("--vary-on", "8"))  # 1 warmup + 6 pass1 + 1st request of pass2 = 8
        r_no = self.run_ok(srv_vary, "--suite", "judge", "--temperature", "0", "--repeat", "2",
                           "--no-save-state", "--no-mdcat")
        self.assertIn(
            "deterministic: no (5/6; first difference at R001_main_e0_t000: call 1 fdc_search: query differs)",
            r_no.stdout,
        )

        # Negative tests: non-zero temperature (unseeded and seeded) omits determinism line
        for extra in (("--temperature", "0.6"), ("--temperature", "0.6", "--seed", "7")):
            r_nonzero = self.run_ok(srv_ok, "--suite", "judge", *extra, "--repeat", "2",
                                    "--no-save-state", "--no-mdcat")
            self.assertIn("Repeat summary", r_nonzero.stdout, extra)
            self.assertNotIn("deterministic:", r_nonzero.stdout, extra)

    def test_repeat_quickstart_and_seed_progression(self):
        srv = self.server()
        states_dir = self.path("states")
        env = dict(ENV, REPLAY_BENCH_STATES_DIR=states_dir)
        r = subprocess.run(
            [sys.executable, CLI, "--endpoint", srv.url, "--preset", "quickstart",
             "--temperature", "0", "--seed", "10", "--repeat", "2", "--no-mdcat"],
            capture_output=True, text=True, encoding="utf-8", env=env, timeout=TIMEOUT,
        )
        self.assertEqual(r.returncode, 0, r.stdout[-1500:] + r.stderr[-1500:])
        files = sorted(os.listdir(states_dir))
        self.assertEqual(len(files), 2, files)
        self.assertIn("_s10_", files[0])
        self.assertTrue(files[0].endswith("_r1.jsonl"), files[0])
        self.assertIn("_s11_", files[1])
        self.assertTrue(files[1].endswith("_r2.jsonl"), files[1])
        self.assertIn("deterministic: yes (5/5 identical calls)", r.stdout)

        cases = srv.requests()
        self.assertEqual(len(cases), 10)
        self.assertEqual([req.get("seed") for req in cases], [10] * 5 + [11] * 5)

    def test_mid_stream_stall_shows_note_and_keeps_pass_verdict(self):
        srv = self.server(extra=("--stall-ms", "5200", "--stall-on", "2"))
        state_path = self.path("stall.jsonl")
        r = self.run_ok(srv, "--suite", "smoke", "--state-file", state_path, "--no-mdcat")
        self.assertIn("4 PASS · 0 WARN · 0 FAIL · 0 SKIP", r.stdout)
        self.assertIn("1 request stalled mid-stream: TC01", r.stdout)
        self.assertIn("Chunk gap p50 / p99", r.stdout)
        self.assertIn("Longest gap", r.stdout)
        self.assertIn("Requests with a gap over 1 s", r.stdout)
        recs = of_type(read_state(state_path), "result")
        self.assertEqual(len(recs), 4)
        self.assertEqual([x["eval_result"] for x in recs], ["PASS"] * 4)
        self.assertIsNotNone(recs[0]["gaps"])
        self.assertGreater(recs[0]["gaps"]["max_ms"], 5000)

    def test_thinking_off_that_the_server_ignored_is_said_once_per_model(self):
        # --loop-reasoning: every answer carries reasoning, like a template that ignores enable_thinking false
        srv = self.server(extra=("--loop-reasoning",))
        off = cli("--endpoint", srv.url, "--suite", "smoke", "--thinking", "off", "--no-save-state")
        self.assertEqual(off.stderr.count("--thinking off was sent"), 1, off.stderr)
        self.assertIn("4 of 4 answers carry reasoning", off.stderr)
        for extra in ((), ("--thinking", "on")):
            plain = cli("--endpoint", srv.url, "--suite", "smoke", "--no-save-state", *extra)
            self.assertNotIn("--thinking off", plain.stdout + plain.stderr)
        quiet = cli("--endpoint", self.server().url, "--suite", "smoke", "--thinking", "off", "--no-save-state")
        self.assertNotIn("--thinking off", quiet.stdout + quiet.stderr)

    def test_loop_reasoning_mock_server_fails_with_repeat_thinking_and_saves_reasoning(self):
        srv = self.server(extra=("--loop-reasoning",))
        state_path = self.path("loop-reasoning.jsonl")
        r = self.run_ok(srv, "--suite", "coding", "--turns", "1-1", "--save-reasoning",
                        "--state-file", state_path, "--no-mdcat")
        self.assertIn("FAIL", r.stdout)
        self.assertIn("looped in thinking (line repeated 200 times)", r.stdout)
        recs = read_state(state_path)
        self.assertTrue(recs[0]["request"]["save_reasoning"])
        res = of_type(recs, "result")[0]
        self.assertEqual(res["eval_result"], "FAIL")
        self.assertEqual(res["cut_in"], "thinking")
        self.assertEqual([n["code"] for n in res["notes"]], ["repeat_thinking"])
        self.assertEqual(res["reasoning_repeat"]["top_line_count"], 200)
        self.assertIn("reasoning", res)

        chat_view = cli("--state", state_path, "--report-format", "chat", "--no-mdcat")
        self.assertEqual(chat_view.returncode, 0, chat_view.stderr)
        self.assertIn("… (194 more lines)", chat_view.stdout)
        self.assertIn("looped in thinking (line repeated 200 times)", chat_view.stdout)

    def test_splash_mock_server(self):
        srv = self.server(flavor="splash", extra=("--speculation",))
        disc = self.run_ok(srv, "--discover")
        self.assertIn("Splash 37c550ac", disc.stdout)
        self.assertIn("mock-model", disc.stdout)

        state = self.path("splash-coding.jsonl")
        r = self.run_ok(srv, "--suite", "coding", "--turns", "10-12", "--state-file", state,
                        "--report-format", "markdown", "--no-mdcat")
        self.assertIn("Splash 37c550ac", r.stdout)
        self.assertIn("Tok/cycle", r.stdout)
        self.assertIn("Draft acceptance", r.stdout)
        self.assertIn("Cache hit", r.stdout)
        self.assertIn("Native decode tok/s", r.stdout)
        self.assertIn("Native prefill tok/s", r.stdout)
        self.assertNotIn("~150.0", r.stdout)
        self.assertIn("150.0", r.stdout)
        recs = read_state(state)
        self.assertEqual(recs[0]["server"]["kind"], "splash")
        self.assertEqual(recs[0]["server"]["version"], "37c550ac")
        self.assertEqual(recs[0]["server"]["details"]["schema_version"], 8)
        self.assertEqual(recs[0]["server"]["details"]["kv_format"], "bf16")
        # Server header and owned_by as in the shipped splash-37c550ac states
        self.assertEqual(recs[0]["server"]["details"]["server"], "Splash")
        self.assertEqual(recs[0]["server"]["details"]["owned_by"], "splash")
        res = of_type(recs, "result")
        self.assertEqual(len(res), 3)
        self.assertAlmostEqual(res[0]["native_decode_tps"], 150.0)
        self.assertIsNotNone(res[0]["native_prefill_tps"])
        self.assertGreater(res[0]["cached_tokens"], 0)
        self.assertIsNotNone(res[0]["prompt_progress"])
        self.assertEqual(res[0]["metrics"]["speculation"],
                         {"drafted_tokens": 98, "accepted_draft_tokens": 71, "cycles": 14})
        # Client contract: return_progress is sent by default, omitted with --no-prompt-progress
        sent = srv.all_requests()
        self.assertTrue(all(q.get("return_progress") is True for q in sent[1:]))
        state_nopp = self.path("splash-nopp.jsonl")
        self.run_ok(srv, "--suite", "smoke", "--no-prompt-progress", "--state-file", state_nopp, "--no-mdcat")
        res_nopp = of_type(read_state(state_nopp), "result")
        self.assertTrue(all(x.get("prompt_progress") is None for x in res_nopp))
        # The mock itself: prompt_progress chunks only when the body asks for them
        self.assertNotIn(b"prompt_progress", srv.raw_stream())
        self.assertIn(b"prompt_progress", srv.raw_stream({"return_progress": True}))

    def test_kapitsa_mock_server(self):
        srv = self.server(flavor="kapitsa")
        disc = self.run_ok(srv, "--discover")
        self.assertIn("Kapitsa 0.2.31", disc.stdout)
        self.assertIn("mock-model", disc.stdout)

        state = self.path("kapitsa-smoke.jsonl")
        r = self.run_ok(srv, "--suite", "smoke", "--state-file", state, "--report-format", "markdown", "--no-mdcat")
        self.assertIn("Kapitsa 0.2.31", r.stdout)
        self.assertIn("Cache hit", r.stdout)
        self.assertIn("Native decode tok/s", r.stdout)
        self.assertIn("Native prefill tok/s", r.stdout)
        recs = read_state(state)
        self.assertEqual(recs[0]["server"]["kind"], "kapitsa")
        self.assertEqual(recs[0]["server"]["version"], "0.2.31")
        self.assertEqual(recs[0]["server"]["details"]["chip"], "Apple M2 Max")
        self.assertEqual(recs[0]["server"]["details"]["owned_by"], "nace")
        res = of_type(recs, "result")
        self.assertEqual(len(res), 4)
        self.assertIsNotNone(res[0]["native_decode_tps"])
        self.assertIsNotNone(res[0]["native_prefill_tps"])
        self.assertGreater(res[0]["cached_tokens"], 0)
        self.assertIsNotNone(res[0]["prompt_progress"])
        # Client contract: X-Kapitsa-Bench-Telemetry header opts in; --no-prompt-progress omits it
        state_nopp = self.path("kapitsa-nopp.jsonl")
        self.run_ok(srv, "--suite", "smoke", "--no-prompt-progress", "--state-file", state_nopp, "--no-mdcat")
        res_nopp = of_type(read_state(state_nopp), "result")
        self.assertTrue(all(x.get("prompt_progress") is None for x in res_nopp))
        # The mock itself: kapitsa_progress SSE events (shape of tests/test_progress.py) only with the header
        self.assertNotIn(b"kapitsa_progress", srv.raw_stream())
        raw = srv.raw_stream(headers={"X-Kapitsa-Bench-Telemetry": "1"})
        self.assertIn(b"event: kapitsa_progress\ndata: {\"kapitsa_progress\": {", raw)

    def test_omlx_mock_server(self):
        srv = self.server(flavor="omlx")
        disc = self.run_ok(srv, "--discover")
        self.assertIn("OMLX 0.32.3.dev8+g0d4d3d04f", disc.stdout)
        self.assertIn("mock-model", disc.stdout)

        state = self.path("omlx-smoke.jsonl")
        r = self.run_ok(srv, "--suite", "smoke", "--state-file", state, "--report-format", "markdown", "--no-mdcat")
        self.assertIn("OMLX 0.32.3.dev8+g0d4d3d04f", r.stdout)
        self.assertIn("Cache hit", r.stdout)
        self.assertIn("Native decode tok/s", r.stdout)
        self.assertIn("Native prefill tok/s", r.stdout)
        self.assertNotIn("~55.1", r.stdout)
        recs = read_state(state)
        self.assertEqual(recs[0]["server"]["kind"], "omlx")
        self.assertEqual(recs[0]["server"]["version"], "0.32.3.dev8+g0d4d3d04f")
        self.assertEqual(recs[0]["server"]["build"], "0d4d3d04")
        self.assertEqual(recs[0]["server"]["details"]["owned_by"], "omlx")
        res = of_type(recs, "result")
        self.assertEqual(len(res), 4)
        self.assertAlmostEqual(res[0]["native_decode_tps"], 55.06)
        self.assertIsNotNone(res[0]["native_prefill_tps"])
        self.assertGreater(res[0]["cached_tokens"], 0)
        self.assertIsNone(res[0].get("prompt_progress"))


if __name__ == "__main__":
    unittest.main()
