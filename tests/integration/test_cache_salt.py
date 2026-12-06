"""Integration tests for per-run cache isolation against tools/mock_server.py: every request of a Splash run carries
the run's cache_salt (the warmup included, each --repeat pass its own, each clone stream its own), --cache-salt off
and unsalted backends carry none, and --resume reuses the recorded salt. Not part of `make test`; run with
`make integration`.

    python3 -m unittest discover -s tests/integration
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest

from tools import mock_server

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
CLI = os.path.join(ROOT, "replay_bench.py")
# utf-8 both ways: the reports draw boxes and glyphs, which a Windows pipe (cp1252) would turn into "?" or refuse.
ENV = dict(os.environ, NO_COLOR="1", PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
ENV.pop("REPLAY_BENCH_NERD_FONT", None)
TIMEOUT = 60


def read_state(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class CacheSaltIntegration(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="replay-bench-salt-")
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.n = 0

    def server(self, flavor="splash", **kw):
        """(url, log path): the mock on 127.0.0.1 with every POST body logged to one JSON per line."""
        self.n += 1
        log = os.path.join(self.tmp, "req-%d.jsonl" % self.n)
        httpd = mock_server.make_server(flavor, log=log, **kw)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(httpd.shutdown)
        self.addCleanup(httpd.server_close)
        return "http://127.0.0.1:%d/v1" % httpd.server_address[1], log

    def cli(self, *args):
        r = subprocess.run([sys.executable, CLI, *args], capture_output=True, text=True, encoding="utf-8",
                           env=ENV, timeout=TIMEOUT, cwd=ROOT)
        self.assertEqual(r.returncode, 0, r.stdout[-1500:] + r.stderr[-1500:])
        return r

    def payloads(self, log, after=0):
        if not os.path.exists(log):
            return []
        with open(log, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()][after:]

    def path(self, name):
        return os.path.join(self.tmp, name)

    def by_salt(self, payloads):
        out = {}
        for p in payloads:
            out.setdefault(p.get("cache_salt"), []).append(p)
        return out

    def test_splash_run_salts_every_request_including_the_warmup(self):
        url, log = self.server("splash")
        state = self.path("splash.jsonl")
        self.cli("--suite", "judge", "--turns", "1-2", "--endpoint", url, "--state-file", state,
                 "--report-format", "markdown", "--no-mdcat")
        payloads = self.payloads(log)
        self.assertGreaterEqual(len(payloads), 2)
        for p in payloads:
            self.assertIn("cache_salt", p, p)
        salts = {p["cache_salt"] for p in payloads}
        self.assertEqual(len(salts), 1, payloads)  # warmup and every case of the run share the one salt
        salt = salts.pop()
        self.assertTrue(salt.startswith("arb-"), salt)
        warm = [p for p in payloads if p.get("max_tokens") == 256]
        self.assertEqual(len(warm), 1)  # the warmup ran, and it carries the salt
        self.assertEqual(warm[0]["cache_salt"], salt)
        self.assertEqual(read_state(state)[0]["request"]["cache_salt"], salt)  # the header records it

    def test_repeat_passes_have_their_own_salt(self):
        url, log = self.server("splash")
        state = self.path("rep.jsonl")
        self.cli("--suite", "judge", "--turns", "1-2", "--repeat", "2", "--endpoint", url, "--state-file", state,
                 "--report-format", "markdown", "--no-mdcat")
        payloads = self.payloads(log)
        warm = [p for p in payloads if p.get("max_tokens") == 256]
        self.assertEqual(len(warm), 1)  # warmed once per model, with the first pass's salt
        by_salt = self.by_salt([p for p in payloads if p.get("max_tokens") != 256])
        self.assertEqual(len(by_salt), 2, payloads)
        r1 = [s for s in by_salt if s.endswith("-r1")]
        r2 = [s for s in by_salt if s.endswith("-r2")]
        self.assertEqual((len(r1), len(r2)), (1, 1))
        self.assertEqual(warm[0]["cache_salt"], r1[0])
        h1 = read_state(self.path("rep_r1.jsonl"))[0]
        h2 = read_state(self.path("rep_r2.jsonl"))[0]
        self.assertEqual(h1["request"]["cache_salt"], r1[0])
        self.assertEqual(h2["request"]["cache_salt"], r2[0])
        self.assertNotIn("cache_warm_start", h2)  # a salted run starts every pass cold, not warm

    def test_clone_streams_get_their_own_salt_and_no_marker(self):
        url, log = self.server("splash")
        state = self.path("clone.jsonl")
        r = self.cli("--suite", "judge", "--turns", "1-2", "--parallel", "2", "--parallel-streams", "clone",
                     "--endpoint", url, "--state-file", state, "--report-format", "markdown", "--no-mdcat")
        payloads = self.payloads(log)
        warm = [p for p in payloads if p.get("max_tokens") == 256]
        self.assertEqual(len(warm), 1)
        run_salt = warm[0]["cache_salt"]
        by_salt = self.by_salt([p for p in payloads if p.get("max_tokens") != 256])
        self.assertEqual(set(by_salt), {run_salt + "-clone-1", run_salt + "-clone-2"})  # each clone isolates
        for p in payloads:  # the salt does the isolation: no marker line is in any prompt
            for m in p.get("messages") or []:
                self.assertNotIn("parallel-clone", m.get("content") or "")
        self.assertEqual(read_state(state)[0]["request"]["cache_salt"], run_salt)
        # the Load note reports what happened: a salted run's clones keep their prompt and get their own salt, so the
        # note names cache_salt (an unsalted run's note talks about a marker instead)
        self.assertIn("cache_salt", r.stdout)

    def test_unsalted_backends_send_no_salt_and_keep_the_marker(self):  # passes-at-base: guards the unchanged default
        for flavor in ("llamacpp", "generic"):
            with self.subTest(flavor=flavor):
                url, log = self.server(flavor)
                state = self.path("clone-%s.jsonl" % flavor)
                self.cli("--suite", "judge", "--turns", "1-2", "--parallel", "2", "--parallel-streams", "clone",
                         "--endpoint", url, "--state-file", state, "--report-format", "markdown", "--no-mdcat")
                payloads = self.payloads(log)
                for p in payloads:
                    self.assertNotIn("cache_salt", p)  # a salt there would suggest isolation that does not happen
                marked = [p for p in payloads
                          if any("parallel-clone" in (m.get("content") or "") for m in p.get("messages") or [])]
                self.assertEqual(len(marked), len(payloads) - 1)  # every clone case, the warmup (TC01) untouched
                self.assertNotIn("cache_salt", read_state(state)[0]["request"])

    def test_cache_salt_off_sends_no_salt(self):
        url, log = self.server("splash")
        state = self.path("off.jsonl")
        self.cli("--suite", "judge", "--turns", "1-2", "--cache-salt", "off", "--endpoint", url,
                 "--state-file", state, "--report-format", "markdown", "--no-mdcat")
        for p in self.payloads(log):
            self.assertNotIn("cache_salt", p)
        self.assertNotIn("cache_salt", read_state(state)[0]["request"])

    def test_run_section_shows_cache_isolation(self):
        # the Run section's Sampling line says "cache isolated" for a salted target only, as --state re-display does
        for flavor, isolated in (("splash", True), ("llamacpp", False)):
            with self.subTest(flavor=flavor):
                url, log = self.server(flavor)
                state = self.path("run-section-%s.jsonl" % flavor)
                r = self.cli("--suite", "judge", "--turns", "1-2", "--endpoint", url, "--state-file", state,
                             "--report-format", "markdown", "--no-mdcat")
                run_section = r.stdout.split("## Run", 1)[1].split("\n## ", 1)[0]
                self.assertEqual("cache isolated" in run_section, isolated, r.stdout)

    def test_cache_salt_off_run_section_says_nothing(self):  # passes-at-base: guards the unchanged off default
        url, log = self.server("splash")
        state = self.path("off-section.jsonl")
        r = self.cli("--suite", "judge", "--turns", "1-2", "--cache-salt", "off", "--endpoint", url,
                     "--state-file", state, "--report-format", "markdown", "--no-mdcat")
        run_section = r.stdout.split("## Run", 1)[1].split("\n## ", 1)[0]
        self.assertNotIn("cache isolated", run_section)

    def test_resume_of_a_state_with_no_recorded_salt_sends_none(self):
        # a state from before the field (its header records no salt): the resume continues with no salt at all
        url, log = self.server("splash")
        state = self.path("resume-nosalt.jsonl")
        self.cli("--suite", "judge", "--turns", "1-2", "--endpoint", url, "--state-file", state,
                 "--report-format", "markdown", "--no-mdcat")
        recs = read_state(state)
        self.assertIn("cache_salt", recs[0]["request"])
        recs[0]["request"].pop("cache_salt")  # the header of a pre-feature state records no salt
        victim = next(r["id"] for r in recs if r.get("type") == "result")
        out = [dict(r, error="connection reset", eval_result="FAIL") if r.get("type") == "result" and r["id"] == victim
               else r for r in recs]  # an errored case is sent again by --resume
        with open(state, "w", encoding="utf-8") as f:
            f.write("".join(json.dumps(r) + "\n" for r in out))
        before = len(self.payloads(log))
        r = self.cli("--resume", state, "--endpoint", url, "--report-format", "markdown", "--no-mdcat")
        new = self.payloads(log, after=before)
        self.assertTrue(new)
        for p in new:  # the warmup and the re-sent case continue with no salt: the state recorded none
            self.assertNotIn("cache_salt", p)
        run_section = r.stdout.split("## Run", 1)[1].split("\n## ", 1)[0]
        self.assertNotIn("cache isolated", run_section)

    def test_resume_reuses_the_recorded_salt(self):
        url, log = self.server("splash")
        state = self.path("resume.jsonl")
        self.cli("--suite", "judge", "--turns", "1-2", "--endpoint", url, "--state-file", state,
                 "--report-format", "markdown", "--no-mdcat")
        recs = read_state(state)
        salt = recs[0]["request"]["cache_salt"]
        victim = next(r["id"] for r in recs if r.get("type") == "result")
        out = [dict(r, error="connection reset", eval_result="FAIL") if r.get("type") == "result" and r["id"] == victim
               else r for r in recs]  # an errored case is sent again by --resume
        with open(state, "w", encoding="utf-8") as f:
            f.write("".join(json.dumps(r) + "\n" for r in out))
        before = len(self.payloads(log))
        self.cli("--resume", state, "--endpoint", url)
        new = self.payloads(log, after=before)
        self.assertTrue(new)
        for p in new:  # the warmup and the re-sent case continue on the salt the run recorded
            self.assertEqual(p.get("cache_salt"), salt)

    def test_llamacpp_depth_cold_cases_force_cold_prompt(self):
        url, log = self.server("llamacpp", count_tokens=True)
        state = self.path("depth-llamacpp.jsonl")
        self.cli("--suite", "depth", "--test", "DP_008K_P10", "--depth-warm", "--endpoint", url,
                 "--state-file", state, "--report-format", "markdown", "--no-mdcat")
        payloads = self.payloads(log)
        warm = [p for p in payloads if p.get("max_tokens") == 256]
        self.assertEqual(len(warm), 1)
        self.assertNotIn("cache_prompt", warm[0])  # the warmup is not a cold case
        counts = [p for p in payloads if "stream" not in p]  # the probe before the table and one per case
        self.assertEqual(len(counts), 3)
        for p in counts:
            self.assertNotIn("cache_prompt", p)  # the count bodies stay as recorded
            self.assertNotIn("cache_salt", p)  # llama.cpp gets no salt on any route
        cases = [p for p in payloads if "stream" in p and p.get("max_tokens") != 256]
        cold = [p for p in cases if len(p["messages"]) == 2]  # system + user
        probe = [p for p in cases if len(p["messages"]) == 4]  # the follow-up turn of DW_
        self.assertEqual((len(cold), len(probe)), (1, 1))
        self.assertIs(cold[0]["cache_prompt"], False)  # the cold case computes its whole prompt
        self.assertNotIn("cache_prompt", probe[0])
        for p in payloads:
            self.assertNotIn("cache_salt", p)

    def test_splash_and_generic_depth_never_carry_cache_prompt(self):
        for flavor in ("splash", "generic"):
            with self.subTest(flavor=flavor):
                url, log = self.server(flavor, count_tokens=True)
                state = self.path("depth-%s.jsonl" % flavor)
                self.cli("--suite", "depth", "--test", "DP_008K_P10", "--depth-warm", "--endpoint", url,
                         "--state-file", state, "--report-format", "markdown", "--no-mdcat")
                payloads = self.payloads(log)
                for p in payloads:
                    self.assertNotIn("cache_prompt", p)  # only llama.cpp's cold cases ask for it
                if flavor == "splash":
                    case_salts = {p.get("cache_salt") for p in payloads if "stream" in p}
                    count_salts = {p.get("cache_salt") for p in payloads if "stream" not in p}
                    self.assertEqual(len(case_salts), 1)  # warmup and cases: the pass salt
                    self.assertEqual(len(count_salts), 1)  # the count requests: the `-count` one
                    salt, count = case_salts.pop(), count_salts.pop()
                    self.assertEqual(count, salt + "-count")
                else:
                    for p in payloads:
                        self.assertNotIn("cache_salt", p)

    def test_a_replay_on_llamacpp_carries_neither_field(self):  # passes-at-base: guards the unchanged default
        url, log = self.server("llamacpp")
        state = self.path("coding-llamacpp.jsonl")
        self.cli("--suite", "coding", "--turns", "1-2", "--no-subagents", "--endpoint", url,
                 "--state-file", state, "--report-format", "markdown", "--no-mdcat")
        for p in self.payloads(log):
            self.assertNotIn("cache_salt", p)
            self.assertNotIn("cache_prompt", p)
        self.assertNotIn("cache_salt", read_state(state)[0]["request"])


if __name__ == "__main__":
    unittest.main()
