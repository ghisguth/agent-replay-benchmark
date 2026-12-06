"""Per-run cache isolation: the cache_salt every Splash run carries (transport.SALT_BACKENDS) -- the salts of a run,
of its --repeat passes, of its clone streams and of its count requests -- and the cache_prompt false a depth cold
case sends to llama.cpp (transport.COLD_PROMPT_BACKENDS). The recorded streams the design rests on are parsed
through the bench's own telemetry reader.

    python3 -m unittest tests.test_cache_salt
"""

import json
import os
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import isolation  # noqa: F401 imported for its effect on every test

import replay_bench
from bench import parallel, runner, telemetry, transport
from bench import results as R
from bench.cases import replay as replay_cases

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def recorded_tokens(name):
    """(cached_tokens, prompt_tokens) a recorded stream reports, read through the bench's own telemetry parser."""
    acc = telemetry.init_acc()
    with open(os.path.join(DATA, name), encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            telemetry.normalize(json.loads(line[len("data: "):]), acc)
    return acc["cached_tokens"], acc["prompt_tokens"]


def salt_target(kind, salt=None):
    target = {"key": "k", "name": "mock-model", "url": "http://127.0.0.1:1/v1/chat/completions",
              "backend_info": {"kind": kind}}
    if salt is not None:
        target["cache_salt"] = salt
    return target


class RecordedSplashSaltStreams(unittest.TestCase):
    """The recorded Splash streams of the 2026-12-05 captures: a salt no other request used computed nothing the
    server had cached before, and a request shared only the cache of its own salt."""

    def test_splash_176_isolates_by_salt(self):  # passes-at-base: pins the recorded captures
        # 1.7.6-m1, DP_008K_P50 (prompt 6277): A no salt cold; B salt 1 cold (A not shared); C salt 1 again 6272
        # cached; D no salt 6272 cached (shares A); E new salt 2 cold. The findings table, in order.
        self.assertEqual([recorded_tokens("splash_cache_salt_176_%s.sse" % letter) for letter in "ABCDE"],
                         [(0, 6277), (0, 6277), (6272, 6277), (6272, 6277), (0, 6277)])

    def test_splash_177_isolates_by_salt(self):  # passes-at-base: pins the recorded captures
        # 1.7.7, DP_008K_P10 (prompt 6294): A no salt cold; B no salt again 6272 cached; C salt 1 cold; D salt 1
        # again 6272 cached; E new salt 2 cold. The same request-kind to cached-count mapping as the 1.7.6 set.
        self.assertEqual([recorded_tokens("splash_cache_salt_177_%s.sse" % letter) for letter in "ABCDE"],
                         [(0, 6294), (6272, 6294), (0, 6294), (6272, 6294), (0, 6294)])

    def test_splash_refuses_an_empty_salt(self):  # passes-at-base: pins the recorded captures
        with open(os.path.join(DATA, "splash_cache_salt_empty_400.txt"), "rb") as f:
            raw = f.read()  # a raw HTTP response: CRLF headers, as captured
        head, body = raw.split(b"\r\n\r\n", 1)
        self.assertEqual(head.split(b"\r\n", 1)[0], b"HTTP/1.1 400 Bad Request")
        self.assertEqual(json.loads(body.strip())["error"]["message"], "cache_salt must be a non-empty string")


class RecordedLlamaCppSaltStreams(unittest.TestCase):
    """The recorded llama.cpp b12881 streams: cache_salt is accepted and ignored (every request served from cache),
    and cache_prompt false forces one full prefill but isolates nothing."""

    def test_cache_salt_is_ignored(self):  # passes-at-base: pins the recorded captures
        # C/D/E: salts rb-salt-1, rb-salt-2 and "" all answered 5985 of 5986 cached, without an error
        for name in ("llamacpp_cache_salt_1.sse", "llamacpp_cache_salt_2.sse", "llamacpp_cache_salt_empty.sse"):
            self.assertEqual(recorded_tokens(name), (5985, 5986), name)

    def test_cache_prompt_false_computes_the_whole_prompt(self):  # passes-at-base: pins the recorded captures
        # F/G: cache_prompt false, twice: cached 0, prompt_n 5986 (a full recompute each time)
        self.assertEqual(recorded_tokens("llamacpp_cache_prompt_false.sse"), (0, 5986))
        self.assertEqual(recorded_tokens("llamacpp_cache_prompt_false_again.sse"), (0, 5986))

    def test_cache_prompt_false_isolates_nothing(self):  # passes-at-base: pins the recorded captures
        # H: a plain request right after the two cold ones is a full hit again (the slot still holds the prompt)
        self.assertEqual(recorded_tokens("llamacpp_cache_prompt_after.sse"), (5985, 5986))


class SaltBackends(unittest.TestCase):
    def test_sends_salt_only_for_splash(self):
        self.assertTrue(transport.sends_salt(salt_target("splash")))
        for kind in ("llamacpp", "generic", "kapitsa", "mtplx", "ollama", "lmstudio", "omlx", "mlx-dspark", "mlx_lm"):
            self.assertFalse(transport.sends_salt(salt_target(kind)), kind)
        self.assertFalse(transport.sends_salt({"key": "k"}))  # no backend_info at all


class ForcesColdBackends(unittest.TestCase):
    def test_forces_cold_only_for_llamacpp(self):
        self.assertTrue(transport.forces_cold(salt_target("llamacpp")))
        for kind in ("splash", "generic", "kapitsa", "mtplx"):
            self.assertFalse(transport.forces_cold(salt_target(kind)), kind)
        self.assertFalse(transport.forces_cold({"key": "k"}))


SUITE_TC = {"id": "TC01_GIT_COMMIT", "system": "s", "prompt": "p"}


def sent_payload(**kw):
    """The payload query_model hands to the transport for SUITE_TC, with send_progress mocked out."""
    with mock.patch.object(runner, "send_progress") as sp:
        runner.query_model("http://127.0.0.1:1/v1/chat/completions", "mock-model", SUITE_TC, **kw)
    return sp.call_args[0][1]


class QueryModelSalt(unittest.TestCase):
    def test_cache_salt_goes_into_the_payload(self):
        self.assertEqual(sent_payload(cache_salt="arb-0123456789abcdef")["cache_salt"], "arb-0123456789abcdef")

    def test_no_salt_means_no_field(self):  # passes-at-base: guards the default (no salt given, no field)
        self.assertNotIn("cache_salt", sent_payload())
        self.assertNotIn("cache_salt", sent_payload(cache_salt=None))

    def test_replay_payload_gets_the_salt_and_the_marker_switch(self):
        case = {"id": "R001_main_e0_t000", "fixture": {"messages": [{"role": "system", "content": "sys"},
                                                                    {"role": "user", "content": "usr"}]},
                "entry": {"params": {}, "messages": [0, 1]}, "clone_marker": "[parallel-clone-1]"}
        with mock.patch.object(runner, "send_progress") as sp:
            runner.query_model("http://127.0.0.1:1/v1/chat/completions", "m", case,
                               cache_salt="arb-x", clone_marker=False)
        payload = sp.call_args[0][1]
        self.assertEqual(payload["cache_salt"], "arb-x")
        self.assertEqual(payload["messages"], case["fixture"]["messages"])  # byte-identical to the recording
        with mock.patch.object(runner, "send_progress") as sp:
            runner.query_model("http://127.0.0.1:1/v1/chat/completions", "m", case, cache_salt="arb-x")
        self.assertTrue(sp.call_args[0][1]["messages"][0]["content"].startswith("[parallel-clone-1]"))


class SuitePayloadCachePrompt(unittest.TestCase):
    def test_cache_prompt_is_copied_when_the_case_has_it(self):
        tc = dict(SUITE_TC, id="DP_008K_P10", cache_prompt=False)
        payload = runner._suite_payload("m", tc, 64, None, None, None, None)
        self.assertIs(payload["cache_prompt"], False)
        self.assertNotIn("cache_prompt", runner._suite_payload("m", SUITE_TC, 64, None, None, None, None))


class CountPayload(unittest.TestCase):
    """The count body carries the `-count` salt on a salted target only, and never the stream fields or a
    cache_prompt (the cold-prompt opt-out is for the real request, not the count)."""

    def ctx(self):
        return SimpleNamespace(request_settings={"max_tokens": 64}, reasoning_effort=None, thinking=None,
                               temperature=None, seed=None)

    def test_salted_target_gets_the_count_salt(self):
        payload = runner._count_payload(self.ctx(), salt_target("splash", "arb-x"), dict(SUITE_TC, cache_prompt=False))
        self.assertEqual(payload["cache_salt"], "arb-x-count")
        self.assertNotIn("cache_prompt", payload)
        self.assertNotIn("stream", payload)
        self.assertNotIn("stream_options", payload)

    def test_unsalted_target_gets_no_salt(self):  # passes-at-base: guards no count salt for unsalted targets
        for target in (salt_target("llamacpp"), salt_target("generic"), salt_target("splash")):
            payload = runner._count_payload(self.ctx(), target, SUITE_TC)
            self.assertNotIn("cache_salt", payload)


class CaseForSendColdPrompt(unittest.TestCase):
    """A depth cold case (DP_) on llama.cpp is sent with cache_prompt false; nothing else ever carries the field."""

    def send(self, kind, tc):
        target = salt_target(kind)
        ctx = SimpleNamespace(answer_seconds=None, count_routes={target["key"]: "none"})
        return runner._case_for_send(ctx, target, tc)

    def test_only_the_depth_cold_case_on_llamacpp_gets_cache_prompt(self):
        cold = self.send("llamacpp", {"id": "DP_008K_P10", "cold_prefill": True})
        self.assertIs(cold["cache_prompt"], False)
        # the warm probe, other servers, a replay case and the warmup never carry it
        self.assertNotIn("cache_prompt", self.send("llamacpp", {"id": "DW_008K_P10", "cold_prefill": False}))
        for kind in ("splash", "generic"):
            self.assertNotIn("cache_prompt", self.send(kind, {"id": "DP_008K_P10", "cold_prefill": True}), kind)
        self.assertNotIn("cache_prompt", self.send("llamacpp", {"id": "R001_main_e0_t000"}))
        self.assertNotIn("cache_prompt", self.send("llamacpp", {"id": "TC01_GIT_COMMIT"}))


class PassSalt(unittest.TestCase):
    """The salt of one pass, decided in one place (runner._pass_salt): the run's salt on a salt backend, `-r<pass>`
    per pass of --repeat, the salt a resumed state recorded replaces both, and none when a resume plan exists but
    the state recorded no salt; only a pass with no plan gets a fresh salt."""

    RUN_SALT = "arb-0123456789abcdef"

    def test_single_pass_uses_the_run_salt(self):
        self.assertEqual(runner._pass_salt(self.RUN_SALT, salt_target("splash"), 1, 1), self.RUN_SALT)

    def test_repeat_passes_get_their_own(self):
        self.assertEqual(runner._pass_salt(self.RUN_SALT, salt_target("splash"), 2, 3), self.RUN_SALT + "-r2")

    def test_unsalted_run_or_target_has_none(self):
        self.assertIsNone(runner._pass_salt(None, salt_target("splash"), 1, 1))
        self.assertIsNone(runner._pass_salt(self.RUN_SALT, salt_target("llamacpp"), 1, 1))
        self.assertIsNone(runner._pass_salt(self.RUN_SALT, salt_target("generic"), 1, 2))

    def test_resumed_pass_reuses_the_recorded_salt(self):
        self.assertEqual(runner._pass_salt(self.RUN_SALT, salt_target("splash"), 1, 1,
                                           resume={"cache_salt": "arb-oldrun"}), "arb-oldrun")
        resumes = {"k#r2": {"cache_salt": "arb-oldrun-r2"}, "k#r1": None}
        self.assertEqual(runner._pass_salt(self.RUN_SALT, salt_target("splash"), 2, 2, resumes=resumes),
                         "arb-oldrun-r2")
        # a pass the manifest left without a plan (not started yet) gets a fresh salt
        self.assertEqual(runner._pass_salt(self.RUN_SALT, salt_target("splash"), 1, 2, resumes=resumes),
                         self.RUN_SALT + "-r1")

    def test_resumed_state_with_no_recorded_salt_sends_none(self):
        # a state from before the field, or written with --cache-salt off: the plan exists, the header recorded none
        self.assertIsNone(runner._pass_salt(self.RUN_SALT, salt_target("splash"), 1, 1, resume={}))
        self.assertIsNone(runner._pass_salt(self.RUN_SALT, salt_target("splash"), 1, 1,
                                            resume={"cache_salt": None}))
        self.assertIsNone(runner._pass_salt(self.RUN_SALT, salt_target("splash"), 2, 2, resumes={"k#r2": {}}))


class CaseSalt(unittest.TestCase):
    """The salt of one request: the pass's salt, the clone stream's name appended for a clone case."""

    def test_clone_stream_salt(self):
        tc = {"stream": "clone-1", "clone_marker": "[parallel-clone-1]"}
        self.assertEqual(runner._case_salt(salt_target("splash", "arb-x"), tc), "arb-x-clone-1")

    def test_plain_case_uses_the_pass_salt(self):
        self.assertEqual(runner._case_salt(salt_target("splash", "arb-x"), {"stream": "main"}), "arb-x")
        self.assertEqual(runner._case_salt(salt_target("splash", "arb-x"), {}), "arb-x")

    def test_unsalted_target_has_none(self):
        self.assertIsNone(runner._case_salt(salt_target("llamacpp"), {"stream": "clone-1",
                                                                      "clone_marker": "m"}))


class PassCopyWarmStart(unittest.TestCase):
    def test_salted_passes_are_not_warm_starts(self):
        target = salt_target("splash")
        self.assertFalse(runner._pass_copy(target, 2, 3, salted=True)["cache_warm_start"])
        self.assertTrue(runner._pass_copy(target, 2, 3)["cache_warm_start"])
        self.assertNotIn("cache_warm_start", runner._pass_copy(target, 1, 1))  # a single pass is the target itself


class CacheSaltFlag(unittest.TestCase):
    def test_flag_defaults_on_and_takes_on_off(self):
        parser = replay_bench.build_parser()
        self.assertEqual(parser.parse_args([]).cache_salt, "on")
        self.assertEqual(parser.parse_args(["--cache-salt", "off"]).cache_salt, "off")
        with self.assertRaises(SystemExit):
            parser.parse_args(["--cache-salt", "maybe"])


class SamplingTextCacheIsolated(unittest.TestCase):
    def test_cache_salt_shows_as_cache_isolated(self):
        text = R.sampling_text({"temperature": 0, "cache_salt": "arb-x"})
        self.assertIn("cache isolated", text)
        self.assertNotIn("cache isolated", R.sampling_text({"temperature": 0}))
        self.assertNotIn("cache isolated", R.sampling_text(None))


class CloneNoteSalted(unittest.TestCase):
    RESULTS = [{"id": "a", "eval_result": "PASS", "started_at_ms": 0, "finished_at_ms": 1000, "in_flight": 1,
                "total_ms": 1000, "ttft_ms": 100, "tokens": 50, "prompt_tokens": 100, "cached_tokens": 50}]

    def notes(self, **kw):
        return [str(b) for b in parallel.load_blocks(self.RESULTS, {"n": 2, "streams": "clone"}, **kw)]

    def test_salted_run_says_the_prompt_is_unchanged(self):
        text = " ".join(self.notes(salted=True))
        self.assertIn("cache_salt", text)
        self.assertNotIn("not comparable", text)

    def test_unsalted_run_keeps_the_marker_note(self):  # passes-at-base: guards the unchanged unsalted clone note
        text = " ".join(self.notes())
        self.assertIn("marker", text)
        self.assertIn("not comparable", text)


class BuildPayloadCloneMarker(unittest.TestCase):
    CASE = {"id": "R001_main_e0_t000@c1",
            "fixture": {"messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "usr"}]},
            "entry": {"params": {}, "messages": [0, 1]}, "clone_marker": "[parallel-clone-1]"}

    def test_marker_applies_by_default(self):  # passes-at-base: guards the unchanged default
        payload = replay_cases.build_payload(self.CASE, "m")
        self.assertEqual(payload["messages"][0], {"role": "system", "content": "[parallel-clone-1]\nsys"})

    def test_clone_marker_false_keeps_the_recorded_prompt(self):
        payload = replay_cases.build_payload(self.CASE, "m", clone_marker=False)
        self.assertEqual(payload["messages"], self.CASE["fixture"]["messages"])


if __name__ == "__main__":
    unittest.main()
