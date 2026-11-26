"""Offline unit tests for --seed, --repeat N, warm-cache marking, repeat summary, and determinism line."""

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from datetime import datetime
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import isolation  # noqa: F401 imported for its side effect (test isolation)
from test_replay import synthetic_fixture, write_fixture
from test_state import SplashLike, behaviour

import replay_bench
from bench import noise, report, runner, state
from bench import results as R
from bench.cases import replay as replay_cases
from bench.cases import select_cases


def _run_cli(*argv):
    """Run replay_bench.main(argv) and return (stdout, stderr, exit_code)."""
    out, err, code = io.StringIO(), io.StringIO(), 0
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            replay_bench.main(list(argv))
        except SystemExit as e:
            code = e.code or 0
    return out.getvalue(), err.getvalue(), code


def _read_jsonl(path):
    """Return parsed JSON records from a JSONL state file."""
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class SeedPayloadTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.fixture_path = write_fixture(synthetic_fixture(), self.tmp.name)
        self.fixture = replay_cases.load_fixture(self.fixture_path)
        self.entry = self.fixture["turns"][0]
        self.replay_case = replay_cases.make_case(self.fixture, 1, self.entry)

    def test_seed_reaches_replay_payload_and_absent_by_default(self):
        default_payload = replay_cases.build_payload(self.replay_case, "m")
        self.assertNotIn("seed", default_payload)

        seeded_zero = replay_cases.build_payload(self.replay_case, "m", seed=0)
        self.assertEqual(seeded_zero["seed"], 0)

        seeded_42 = replay_cases.build_payload(self.replay_case, "m", seed=42)
        self.assertEqual(seeded_42["seed"], 42)

    def test_seed_reaches_smoke_and_replay_via_query_model(self):
        sent = []

        def fake_send(endpoint_url, payload, tc, st, prompt_progress, save_reasoning=False):
            sent.append(payload)
            return {"text": "ok", "ttft_ms": 1.0, "total_ms": 2.0, "tokens": 1}

        smoke_tc = select_cases(["TC01_GIT_COMMIT"])[0]
        with mock.patch.object(runner, "send_progress", side_effect=fake_send):
            runner.query_model("http://h:1/v1/chat/completions", "m", smoke_tc)
            runner.query_model("http://h:1/v1/chat/completions", "m", smoke_tc, seed=0)
            runner.query_model("http://h:1/v1/chat/completions", "m", self.replay_case)
            runner.query_model("http://h:1/v1/chat/completions", "m", self.replay_case, seed=99)

        self.assertNotIn("seed", sent[0])
        self.assertEqual(sent[1]["seed"], 0)
        self.assertNotIn("seed", sent[2])
        self.assertEqual(sent[3]["seed"], 99)


class SeedStateNamingAndTextTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_default_path_seed_and_repeat_suffixes(self):
        when = datetime(2026, 11, 10, 12, 0, 0)
        info = {"kind": "splash", "version": "1.0"}
        plain = state.default_path(self.tmp.name, info, "m", "coding", when=when)
        self.assertTrue(plain.endswith("splash-1.0_m_coding_20261110-120000.jsonl"))

        seeded_zero = state.default_path(self.tmp.name, info, "m", "coding", when=when, request={"seed": 0})
        self.assertTrue(seeded_zero.endswith("splash-1.0_m_coding_s0_20261110-120000.jsonl"))

        repeated = state.default_path(
            self.tmp.name, info, "m", "coding", when=when,
            request={"temperature": 0.6, "seed": 10}, repeat_index=2,
        )
        self.assertTrue(repeated.endswith("splash-1.0_m_coding_t0.6_s10_20261110-120000_r2.jsonl"))

    def test_sampling_text_includes_seed_including_zero(self):
        self.assertEqual(R.sampling_text({"temperature": 0.0}), "temperature 0.0, reasoning effort none sent")
        self.assertEqual(
            R.sampling_text({"temperature": 0.0, "seed": 0}),
            "temperature 0.0, reasoning effort none sent, seed 0",
        )
        self.assertEqual(
            R.sampling_text({"temperature": 0.6, "thinking": "off", "seed": 42}),
            "temperature 0.6, reasoning effort none sent, thinking off, seed 42",
        )


class RepeatRunnerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.fixture = write_fixture(synthetic_fixture(), self.tmp.name)
        self.states = os.path.join(self.tmp.name, "states")
        self.addCleanup(lambda: report.configure("tui", io.StringIO()))

    def test_repeat_writes_separate_files_warms_once_increments_seed_and_marks_warm_cache(self):
        state_arg = os.path.join(self.tmp.name, "run.jsonl")
        with SplashLike(behaviour) as srv, mock.patch.object(replay_bench, "STATES_DIR", self.states):
            out, err, code = _run_cli(
                "--suite", "coding", "--fixture", self.fixture, "--turns", "1-3",
                "--endpoint", srv.url, "--temperature", "0", "--seed", "10", "--repeat", "3",
                "--state-file", state_arg, "--no-mdcat",
            )
        self.assertEqual(code, 0, err)
        warmups = [r for r in srv.requests if r.get("max_tokens") == 256]
        cases = [r for r in srv.requests if r.get("max_tokens") != 256]
        self.assertEqual(len(warmups), 1)
        self.assertEqual(warmups[0]["seed"], 10)
        self.assertEqual(len(cases), 9)
        self.assertEqual([r["seed"] for r in cases], [10, 10, 10, 11, 11, 11, 12, 12, 12])

        files = [os.path.join(self.tmp.name, "run_r%d.jsonl" % i) for i in (1, 2, 3)]
        for idx, p in enumerate(files, 1):
            self.assertTrue(os.path.isfile(p), p)
            recs = _read_jsonl(p)
            h = recs[0]
            self.assertEqual(h["repeat"], {"index": idx, "of": 3})
            self.assertEqual(h["request"]["seed"], 10 + idx - 1)
            if idx == 1:
                self.assertNotIn("cache_warm_start", h)
            else:
                self.assertTrue(h["cache_warm_start"])

        self.assertEqual(out.count("Warm cache start"), 2)
        self.assertIn("Warm cache start (pass 2/3)", out)
        self.assertIn("Warm cache start (pass 3/3)", out)
        self.assertIn("Repeat summary", out)
        self.assertIn("deterministic: yes (3/3 identical calls)", out)

        # Reloading pass 2 via --state still displays the warm-cache note, pass 1 does not.
        out1, err1, code1 = _run_cli("--state", files[0], "--no-mdcat")
        self.assertEqual(code1, 0, err1)
        self.assertNotIn("Warm cache start", out1)
        self.assertIn("R001_main_e0_t000", out1)

        out2, err2, code2 = _run_cli("--state", files[1], "--no-mdcat")
        self.assertEqual(code2, 0, err2)
        self.assertIn("Warm cache start (pass 2/3)", out2)

    def test_repeat_with_compare_state_and_reference(self):
        ref_path = os.path.join(self.tmp.name, "ref.jsonl")
        base_path = os.path.join(self.tmp.name, "base.jsonl")
        rep_path = os.path.join(self.tmp.name, "rep.jsonl")
        with SplashLike(behaviour) as srv:
            _, err0, c0 = _run_cli(
                "--suite", "coding", "--fixture", self.fixture, "--turns", "1-3",
                "--endpoint", srv.url, "--temperature", "0", "--state-file", ref_path, "--no-mdcat",
            )
            self.assertEqual(c0, 0, err0)
            _, errb, cb = _run_cli(
                "--suite", "coding", "--fixture", self.fixture, "--turns", "1-3",
                "--endpoint", srv.url, "--temperature", "0", "--state-file", base_path, "--no-mdcat",
            )
            self.assertEqual(cb, 0, errb)
            out, err, code = _run_cli(
                "--suite", "coding", "--fixture", self.fixture, "--turns", "1-3",
                "--endpoint", srv.url, "--temperature", "0", "--repeat", "2",
                "--compare-state", base_path, "--reference", ref_path, "--match", "calls",
                "--state-file", rep_path, "--no-mdcat",
            )
        self.assertEqual(code, 0, err)
        self.assertEqual(out.count("compared with:"), 2)
        self.assertEqual(out.count("vs reference m:"), 2)
        self.assertIn("Repeat summary", out)
        self.assertIn("Ref calls", out)
        self.assertIn("deterministic: yes (3/3 identical calls)", out)

    def test_repeat_rejections_on_cli(self):
        dummy = os.path.join(self.tmp.name, "dummy.jsonl")
        with open(dummy, "w", encoding="utf-8") as f:
            f.write(json.dumps({"type": "run", "schema": 1, "suite": "smoke", "model": "m",
                                "backend": "h:1", "endpoint": "http://h:1/v1"}) + "\n")
        for argv in (
            ["--repeat", "0"],
            ["--repeat", "-2"],
            ["--repeat", "abc"],
            ["--repeat", "2", "--state", dummy],
            ["--repeat", "2", "--dry-run"],
            ["--repeat", "2", "--resume", dummy],
        ):
            _, err, code = _run_cli(*argv)
            self.assertEqual(code, 2, argv)
            self.assertIn("error:", err, argv)


class RepeatResumeSeedTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.fixture = write_fixture(synthetic_fixture(), self.tmp.name)
        self.addCleanup(lambda: report.configure("tui", io.StringIO()))

    def test_resume_checks_seed_and_preserves_pass_seed(self):
        base = os.path.join(self.tmp.name, "run.jsonl")
        real, calls = runner.query_model, []

        def interrupt_pass2(*a, **k):
            calls.append(1)
            if len(calls) > 13:  # warmup (1) + pass 1 (10) + 2 cases of pass 2 -> interrupt pass 2
                raise KeyboardInterrupt()
            return real(*a, **k)

        with SplashLike(behaviour) as srv:
            with mock.patch.object(runner, "query_model", side_effect=interrupt_pass2):
                _, _, code = _run_cli(
                    "--suite", "coding", "--fixture", self.fixture, "--endpoint", srv.url,
                    "--seed", "10", "--repeat", "2", "--state-file", base, "--no-mdcat",
                )
            self.assertEqual(code, 130)
            p2 = os.path.join(self.tmp.name, "run_r2.jsonl")
            self.assertTrue(os.path.isfile(p2))

            srv.requests.clear()
            _, err_diff, code_diff = _run_cli("--resume", p2, "--seed", "10")
            self.assertEqual(code_diff, 2)
            self.assertIn("--seed: recorded 11, given 10", err_diff)
            self.assertEqual(srv.requests, [])

            _, err_ok, code_ok = _run_cli("--resume", p2, "--seed", "11", "--no-mdcat")
            self.assertEqual(code_ok, 0, err_ok)
            case_reqs = [r for r in srv.requests if r.get("max_tokens") != 256]
            self.assertEqual(len(case_reqs), 8)
            self.assertTrue(all(r["seed"] == 11 for r in case_reqs))


class DeterminismHelperTests(unittest.TestCase):
    def _run_entry(self, idx, calls_map, temperature=0.0, seed=None):
        target = {
            "key": "h:1::m#r%d" % idx,
            "backend": "h:1",
            "name": "m",
            "repeat": {"index": idx, "of": 2},
            "header": {
                "type": "run",
                "schema": 1,
                "suite": "coding",
                "backend": "h:1",
                "model": "m",
                "fixture": {"file": "fx.json.gz", "sha256": "abc"},
                "request": {"temperature": temperature, "seed": seed},
                "repeat": {"index": idx, "of": 2},
            },
        }
        return noise.run_from_target(target, calls_map, path="")

    def _res(self, cid, cmd):
        return {
            "id": cid,
            "stream": "main",
            "kind": "turn",
            "epoch": 0,
            "prompt_tokens": 100,
            "cached_tokens": 0,
            "ttft_ms": 10,
            "total_ms": 20,
            "tokens": 5,
            "content": "",
            "tool_calls": [{"id": "c1", "type": "function",
                            "function": {"name": "bash", "arguments": json.dumps({"command": cmd})}}],
            "eval_result": "PASS",
            "fail_reason": "",
        }

    def test_determinism_yes_no_and_omitted_when_unseeded_nonzero_temp(self):
        r1 = self._run_entry(1, {"R001": self._res("R001", "ls"), "R002": self._res("R002", "pwd")}, temperature=0.0)
        r2_same = self._run_entry(2, {"R001": self._res("R001", "ls"), "R002": self._res("R002", "pwd")},
                                  temperature=0.0)
        blocks_yes = noise.repeat_summary_blocks([r1, r2_same])
        text_yes = report.blocks_markdown(blocks_yes)
        self.assertIn("deterministic: yes (2/2 identical calls)", text_yes)

        r2_diff = self._run_entry(2, {"R001": self._res("R001", "ls"), "R002": self._res("R002", "cat a")},
                                  temperature=0.0)
        blocks_no = noise.repeat_summary_blocks([r1, r2_diff])
        text_no = report.blocks_markdown(blocks_no)
        self.assertIn("deterministic: no (1/2; first difference at R002: call 1 bash: command differs)", text_no)

        # Seeded at non-zero temperature omits determinism line (passes use S + i - 1)
        s1 = self._run_entry(1, {"R001": self._res("R001", "ls")}, temperature=0.6, seed=7)
        s2 = self._run_entry(2, {"R001": self._res("R001", "ls")}, temperature=0.6, seed=8)
        text_seeded = report.blocks_markdown(noise.repeat_summary_blocks([s1, s2]))
        self.assertIn("## Repeat summary", text_seeded)
        self.assertNotIn("deterministic:", text_seeded)

        # Unseeded non-zero temperature must NOT print determinism line
        u1 = self._run_entry(1, {"R001": self._res("R001", "ls")}, temperature=0.6, seed=None)
        u2 = self._run_entry(2, {"R001": self._res("R001", "ls")}, temperature=0.6, seed=None)
        text_unseeded = report.blocks_markdown(noise.repeat_summary_blocks([u1, u2]))
        self.assertIn("## Repeat summary", text_unseeded)
        self.assertNotIn("deterministic:", text_unseeded)

    def test_pass_label_helper(self):
        self.assertEqual(R.pass_label({"index": 2, "of": 3}), "pass 2/3")
        self.assertIsNone(R.pass_label({"of": 3}))
        self.assertIsNone(R.pass_label(None))


if __name__ == "__main__":
    unittest.main()
