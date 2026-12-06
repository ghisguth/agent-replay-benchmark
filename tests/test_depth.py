"""The depth suite (--suite depth), offline: determinism, nominal size, needle depth, cold-prefix properties,
validators, lazy registry, the warm-prefill flag and the report block. Never builds a 128k or 192k case: the digit
test generates their haystacks through `depth.generate`, which the registry memo never holds."""

import argparse
import math
import os
import subprocess
import sys
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "bench"))
sys.path.insert(0, ROOT)

from bench import depth as depth_report  # noqa: E402 the repo root is put on sys.path above
from bench import fmt as F  # noqa: E402 the repo root is put on sys.path above
from bench import presets, state  # noqa: E402 the repo root is put on sys.path above
from bench.cases import depth, grading, smoke  # noqa: E402 the repo root is put on sys.path above
from bench.cases import replay as replay_cases  # noqa: E402 the repo root is put on sys.path above
from bench.utils import CHARS_PER_TOKEN  # noqa: E402 the repo root is put on sys.path above

SMALL = (8192, 16384, 32768)  # sizes these tests build; the two large ones are checked by arithmetic only


class Naming(unittest.TestCase):
    def test_family_is_18_cases_and_ids_parse_back(self):
        ids = depth.case_ids()
        self.assertEqual(len(ids), 18)
        self.assertEqual(len(set(ids)), 18)
        for tid in ids:
            parsed = depth.parse_case_id(tid)
            self.assertIsNotNone(parsed, tid)
            size, position, warm = parsed
            self.assertFalse(warm, tid)
            self.assertEqual(depth.case_id(size, position), tid)
        self.assertEqual(depth.case_count(), 18)
        self.assertEqual(depth.case_count(warm=True), 36)

    def test_unknown_ids_are_not_mine(self):
        for bad in ("DP_064K_P77", "DP_2048K_P50", "XX_008K_P10", "TC01_GIT_COMMIT", "", None):
            self.assertIsNone(depth.parse_case_id(bad), bad)
            self.assertFalse(depth.is_case_id(bad), bad)
        self.assertTrue(depth.is_case_id("DW_008K_P10"))
        self.assertTrue(depth.is_warm_id("DW_008K_P10"))
        self.assertFalse(depth.is_warm_id("DP_008K_P10"))

    def test_warm_ids_are_the_same_prompt_family(self):
        for tid in depth.case_ids():
            self.assertEqual(depth.warm_id(tid), "D" + "W" + tid[2:])
            self.assertEqual(depth.warm_id(depth.warm_id(tid)), depth.warm_id(tid))
            self.assertEqual(depth.parse_case_id(depth.warm_id(tid)), depth.parse_case_id(tid)[:2] + (True,))


class Filler(unittest.TestCase):
    def test_remarks_hold_no_hyphenated_word(self):
        """A hyphenated remark is a word the fixture-vocab check looks up in the fixtures; the filler stays clear."""
        self.assertEqual([r for r in depth._REMARKS if "-" in r], [])


class Generation(unittest.TestCase):
    def test_the_same_id_builds_byte_identical_text(self):
        a = depth.build_case("DP_016K_P50")["prompt"]
        b = depth.build_case("DP_016K_P50")["prompt"]
        self.assertIs(a, b)  # memoised: one object, not a copy
        self.assertEqual(a.encode(), b.encode())
        # a fresh generator of the same case is identical too, which is what makes the suite re-runnable
        text, code, offset = depth.generate("DP_016K_P50", 16384, 50)
        again, code_again, offset_again = depth.generate("DP_016K_P50", 16384, 50)
        self.assertEqual((text, code, offset), (again, code_again, offset_again))

    def test_different_ids_do_not_share_a_prefix(self):
        openings = set()
        for size in SMALL:
            for position in depth.POSITIONS:
                tid = depth.case_id(size, position)
                openings.add(depth.build_case(tid)["prompt"][:200])
        self.assertEqual(len(openings), len(SMALL) * len(depth.POSITIONS))
        self.assertEqual(len(depth.OPENINGS), 33)
        self.assertEqual(len(set(depth.OPENINGS)), 33)
        # the other sizes open with the other sentences, so no two cases in the suite start alike
        first = [o[:200] for o in depth.OPENINGS]
        self.assertEqual(len(set(first)), 33)

    def test_size_is_under_the_nominal_and_within_margin(self):
        for size in SMALL:
            tid = depth.case_id(size, 50)
            case = depth.build_case(tid)
            ratio = len(case["prompt"]) / (size * depth.HAYSTACK_CHARS_PER_TOKEN)
            self.assertGreaterEqual(ratio, 0.8, "%s too small (%.2f)" % (tid, ratio))
            self.assertLessEqual(ratio, 1.0, "%s over the nominal size (%.2f)" % (tid, ratio))
            # the estimate is a measurement of the text built, at the ratio that sized it
            chars = len(depth.SYSTEM) + len(case["prompt"])
            self.assertEqual(case["prompt_tokens_est"], depth.estimate_tokens(chars))
            self.assertEqual(case["prompt_tokens_est"], math.ceil(chars / depth.HAYSTACK_CHARS_PER_TOKEN))
            self.assertLess(case["prompt_tokens_est"], size)
        # the sizes the tests do not build follow the same arithmetic
        for size in depth.SIZES[3:]:
            self.assertGreater(depth.target_chars(size), 0)

    def test_haystack_is_sized_at_three_point_two_chars_per_token(self):
        self.assertEqual(depth.HAYSTACK_CHARS_PER_TOKEN, 3.2)
        for size in depth.SIZES:
            self.assertEqual(depth.target_chars(size), int(size * depth.SIZE_MARGIN * depth.HAYSTACK_CHARS_PER_TOKEN))

    def test_digits_stay_under_six_percent_at_every_size(self):
        # a tokenizer that counts one token per digit (Qwen) pays for every digit: the haystack keeps them rare.
        # `generate`, not `build_case`: the memo then never holds the 128k and 192k text
        for size in depth.SIZES:
            for position in depth.POSITIONS:
                tid = depth.case_id(size, position)
                text = depth.generate(tid, size, position)[0]
                share = sum(c.isdigit() for c in text) / len(text)
                self.assertLess(share, 0.06, "%s: %.2f%% digits" % (tid, 100 * share))

    def test_a_digit_per_token_count_fits_the_32k_size(self):
        # a Qwen-like proxy: one token per digit, the other characters at the generic ratio
        for position in depth.POSITIONS:
            tid = depth.case_id(32768, position)
            case = depth.build_case(tid)
            text = depth.SYSTEM + case["prompt"]
            digits = sum(c.isdigit() for c in text)
            tokens = digits + (len(text) - digits) / CHARS_PER_TOKEN
            self.assertLessEqual(case["prompt_tokens_est"] + depth.OUTPUT_RESERVE, 32768, tid)
            self.assertLessEqual(tokens + depth.OUTPUT_RESERVE, 32768, "%s: ~%d tokens" % (tid, tokens))

    def test_needle_sits_at_the_asked_depth(self):
        # the haystack is what has a depth: the opening line and the question are outside it. The plant happens at
        # the first line that reaches the nominal depth, so the needle line starts at or after its depth and at most
        # a line late -- measured at the start of the needle line, the unit the plant rule works in (the code sits
        # about 110 characters into the line, which at 8k P10 alone is 4.6% of the haystack and would make the bound
        # depend on wording luck). The old bound of 10% of the whole prompt could never bind.
        for size in SMALL:
            for position in depth.POSITIONS:
                tid = depth.case_id(size, position)
                case = depth.build_case(tid)
                haystack = "\n".join(case["prompt"].split("\n")[1:-1])
                at = haystack.index(case["needle"])
                offset = haystack.rfind("\n", 0, at) + 1
                want = int(depth.target_chars(size) * position / 100)
                self.assertGreaterEqual(offset, want, "%s needle planted before its depth" % tid)
                self.assertLess((offset - want) / want, 0.05,
                                "%s needle at %.4f not %.2f of the haystack" % (tid, offset / len(haystack),
                                                                                position / 100.0))

    def test_one_code_in_the_whole_prompt(self):
        for size in SMALL:
            tid = depth.case_id(size, 10)
            case = depth.build_case(tid)
            self.assertEqual(len(depth.CODE_RE.findall(case["prompt"])), 1, tid)
            self.assertEqual(depth.CODE_RE.search(case["prompt"]).group(0), case["needle"])

    def test_warm_probe_is_a_follow_up_turn_on_the_cold_case(self):
        # the probe is the cold case plus a reply and the warm question, so it contains the whole cold prompt:
        # the server's replay page and all, and a hybrid server can resume from it (8k only: the shape is the
        # same at every size, and a 16k case here would only be slower)
        cold = depth.build_case("DP_008K_P10")
        warm = depth.build_case("DW_008K_P10")
        self.assertTrue(cold["cold_prefill"])
        self.assertFalse(warm["cold_prefill"])
        self.assertEqual(warm["needle"], cold["needle"])
        self.assertEqual(depth.PROBE_REPLY, "Noted.")
        self.assertNotIn("messages", cold)  # build_messages must not deep-copy the haystack
        self.assertNotIn("prompt", warm)  # the warm case carries no prompt of its own
        self.assertEqual(warm["messages"], [
            {"role": "system", "content": depth.SYSTEM},
            {"role": "user", "content": cold["prompt"]},
            {"role": "assistant", "content": depth.PROBE_REPLY},
            {"role": "user", "content": depth.WARM_QUESTION.strip()},
        ])
        self.assertTrue(cold["prompt"].endswith(depth.COLD_QUESTION.strip()))
        self.assertEqual(warm["prompt_tokens_est"],
                         depth.estimate_tokens(sum(len(m["content"]) for m in warm["messages"])))
        self.assertGreater(warm["prompt_tokens_est"], cold["prompt_tokens_est"])


class Grading(unittest.TestCase):
    def test_the_validator_passes_the_code_and_fails_without_it(self):
        case = depth.build_case("DP_008K_P50")
        ok, reason = case["validator"](case["needle"])
        self.assertTrue(ok, reason)
        self.assertIn("nominal 8k haystack", reason)
        self.assertIn("needle at 50%", reason)
        bad, reason = case["validator"]("I could not find it")
        self.assertFalse(bad)
        self.assertIn(case["needle"], reason)
        self.assertIn("nominal 8k haystack, needle at 50%", reason)
        empty, reason = case["validator"]("")
        self.assertFalse(empty)

    def test_smoke_evaluation_runs_the_validator(self):
        case = depth.build_case("DP_008K_P90")
        verdict, reason = smoke.evaluate_response(case, case["needle"])
        self.assertEqual(verdict, "PASS")
        self.assertEqual(reason, "")  # smoke discards a validator's PASS message, as it does for every suite
        verdict, reason = smoke.evaluate_response(case, "no code here")
        self.assertEqual(verdict, "FAIL")
        self.assertIn(case["needle"], reason)
        self.assertIn("nominal 8k haystack, needle at 90%", reason)
        metrics = {}
        smoke.grade_into(case, metrics, case["needle"])
        self.assertEqual(metrics["eval_result"], "PASS")

    def test_a_case_carries_its_generation_limits(self):
        case = depth.build_case("DP_008K_P10")
        self.assertEqual(case["max_tokens"], depth.MAX_OUTPUT_TOKENS)
        self.assertEqual(case["max_tokens"], 64)
        self.assertIs(False, case["is_json"])
        self.assertNotIn("messages", case)  # build_messages must not deep-copy the haystack

    def test_a_stored_verdict_is_graded_again(self):
        # a state written under older grading keeps the stored verdict: --state regrades it through state.regrade,
        # which dispatches to depth.regrade, so a stale FAIL on an answer that carries the code comes back PASS
        case = depth.build_case("DP_008K_P50")
        results = {
            "DP_008K_P50": {"id": "DP_008K_P50", "text": case["needle"], "eval_result": "FAIL",
                            "fail_reason": "stale: the validator of an older build did not know this code"},
            "DP_016K_P10": {"id": "DP_016K_P10", "text": "nothing", "eval_result": "FAIL",
                            "fail_reason": "stale, and still a FAIL: the code is not in there"},
            "DW_008K_P50": {"id": "DW_008K_P50", "text": "nothing", "eval_result": "FAIL", "fail_reason": "stale"},
            "DP_032K_P50": {"id": "DP_032K_P50", "eval_result": "SKIP", "fail_reason": "--max-context 16384"},
            "DP_064K_P10": {"id": "DP_064K_P10", "eval_result": "FAIL", "error": "timeout", "fail_reason": "timeout"},
            "ZZ_NOT_A_CASE": {"id": "ZZ_NOT_A_CASE", "eval_result": "FAIL", "fail_reason": "another suite"},
        }
        self.assertEqual(state.regrade({"header": {"suite": "depth"}, "results": results}),
                         (0, None, "none", None))
        self.assertEqual(results["DP_008K_P50"]["eval_result"], "PASS")
        self.assertNotIn("stale", results["DP_008K_P50"]["fail_reason"])
        self.assertEqual(results["DP_008K_P50"]["notes"], [])  # grade_into fills the notes as the live run does
        still_bad = results["DP_016K_P10"]
        self.assertEqual(still_bad["eval_result"], "FAIL")
        self.assertIn("nominal 16k haystack, needle at 10%", still_bad["fail_reason"])  # today's reason, not the stale
        self.assertNotIn("stale", still_bad["fail_reason"])
        for tid, reason in (("DP_032K_P50", "--max-context 16384"), ("DP_064K_P10", "timeout"),
                            ("ZZ_NOT_A_CASE", "another suite")):
            self.assertEqual(results[tid]["fail_reason"], reason, tid)  # SKIP, errors and other suites stay

    def test_a_regrade_keeps_the_warm_prefill_flag(self):
        # the flag is applied after the validator, so a regrade has to re-apply it or the state loses it
        results = {"DP_008K_P50": {"id": "DP_008K_P50", "text": depth.build_case("DP_008K_P50")["needle"],
                                   "eval_result": "FAIL", "fail_reason": "stale verdict",
                                   "prompt_tokens": 6624, "cached_tokens": 5961}}
        depth.regrade(results)
        m = results["DP_008K_P50"]
        self.assertEqual(m["eval_result"], "WARN")
        self.assertEqual(m["fail_reason"], "cache hit, not a cold prefill (cached 5961 of 6624 prompt tokens)")
        self.assertEqual([n["code"] for n in m["notes"]], ["warm_prefill"])

    def test_a_pre_change_state_regrades_to_one_warn_note(self):
        # a state saved when the flag only wrote the reason: PASS, the cache text, no notes
        text = depth.build_case("DP_008K_P10")["needle"]
        results = {"DP_008K_P10": {"id": "DP_008K_P10", "text": text, "eval_result": "PASS", "notes": [],
                                   "fail_reason": "cache hit, not a cold prefill (cached 5961 of 6624 prompt tokens)",
                                   "prompt_tokens": 6624, "cached_tokens": 5961}}
        doc = {"header": {"suite": "depth"}, "results": results}
        for _ in range(2):  # idempotent: a second regrade must not add the note again
            state.regrade(doc)
            m = results["DP_008K_P10"]
            self.assertEqual(m["eval_result"], "WARN")
            self.assertEqual(m["notes"], [grading.make_note(
                "warm_prefill", "cache hit, not a cold prefill (cached 5961 of 6624 prompt tokens)")])
            self.assertEqual(m["fail_reason"], grading.notes_text(m["notes"]))


class WarmPrefillFlag(unittest.TestCase):
    def test_a_warm_prefix_makes_a_found_code_a_warn(self):
        case = depth.build_case("DP_008K_P50")
        metrics = {"text": case["needle"], "prompt_tokens": 6624, "cached_tokens": 5961}
        smoke.grade_into(case, metrics)
        self.assertEqual(metrics["eval_result"], "PASS")
        depth.flag_warm_prefill(case, metrics)
        self.assertEqual(metrics["eval_result"], "WARN")
        self.assertEqual([n["code"] for n in metrics["notes"]], ["warm_prefill"])
        self.assertEqual(metrics["fail_reason"], grading.notes_text(metrics["notes"]))
        self.assertEqual(metrics["fail_reason"], "cache hit, not a cold prefill (cached 5961 of 6624 prompt tokens)")
        depth.flag_warm_prefill(case, metrics)  # applying it again adds nothing
        self.assertEqual(len(metrics["notes"]), 1)

    def test_a_missed_code_stays_a_fail_and_the_flag_follows_the_validator(self):
        case = depth.build_case("DP_008K_P50")
        metrics = {"text": "no idea", "prompt_tokens": 6624, "cached_tokens": 5961}
        smoke.grade_into(case, metrics)
        depth.flag_warm_prefill(case, metrics)
        self.assertEqual(metrics["eval_result"], "FAIL")
        self.assertEqual([n["code"] for n in metrics["notes"]], ["validator", "warm_prefill"])
        self.assertTrue(metrics["fail_reason"].startswith("Failed: code "), metrics["fail_reason"])
        self.assertEqual(metrics["fail_reason"], grading.notes_text(metrics["notes"]))

    def test_a_cold_request_is_left_alone(self):
        case = depth.build_case("DP_016K_P50")
        for cached in (None, 0, 600):
            metrics = {"eval_result": "FAIL", "fail_reason": "Failed: code not found.", "prompt_tokens": 13133,
                       "cached_tokens": cached}
            depth.flag_warm_prefill(case, metrics)
            self.assertEqual(metrics["fail_reason"], "Failed: code not found.")

    def test_the_cache_share_boundary_is_pinned(self):
        # the rule is "more than WARM_CACHE_RATIO of the own prompt", so a hair under it is a cold request, at it is
        # still a cold request, and a hair over it is a cache hit that makes the prefill figure meaningless
        case = depth.build_case("DP_008K_P50")
        for cached, want in ((990, False), (1000, False), (1010, True)):
            metrics = {"eval_result": "PASS", "fail_reason": "", "prompt_tokens": 10000, "cached_tokens": cached}
            self.assertEqual(depth.warm_prefill_hit(metrics) is not None, want, cached)
            depth.flag_warm_prefill(case, metrics)
            self.assertEqual(bool(metrics["fail_reason"]), want, cached)
            self.assertEqual(metrics["eval_result"], "WARN" if want else "PASS", cached)

    def test_a_reason_is_appended_not_overwritten(self):
        case = depth.build_case("DP_016K_P50")
        metrics = {"eval_result": "FAIL", "fail_reason": "Failed: code X not found.",
                   "prompt_tokens": 13133, "cached_tokens": 13133}
        depth.flag_warm_prefill(case, metrics)
        self.assertTrue(metrics["fail_reason"].startswith("Failed: code X not found.; "))
        self.assertIn("cache hit, not a cold prefill", metrics["fail_reason"])
        self.assertEqual(metrics["eval_result"], "FAIL")

    def test_probes_errors_and_skips_are_never_flagged(self):
        probe = depth.build_case("DW_008K_P10")
        metrics = {"eval_result": "PASS", "fail_reason": "", "prompt_tokens": 6624, "cached_tokens": 6624}
        depth.flag_warm_prefill(probe, metrics)
        self.assertEqual(metrics["fail_reason"], "")
        cold = depth.build_case("DP_008K_P10")
        for bad in ({"error": "timeout", "prompt_tokens": 6624, "cached_tokens": 6624},
                    {"eval_result": "SKIP", "prompt_tokens": 6624, "cached_tokens": 6624}):
            metrics = dict(bad, fail_reason="")
            depth.flag_warm_prefill(cold, metrics)
            self.assertEqual(metrics["fail_reason"], "")


class ColdProbeFlag(unittest.TestCase):
    """The warm probe's opposite of flag_warm_prefill: a probe the server did not serve from cache measured a
    second cold prefill, so its cached figure is a bad measurement (the live Splash runs behind this flag: cached
    0 on about 14 of 33 probes when the probe diverged before the replay page)."""

    def test_a_probe_the_server_did_not_serve_from_cache_becomes_a_warn(self):
        case = depth.build_case("DW_008K_P10")
        metrics = {"text": case["needle"], "prompt_tokens": 6299, "cached_tokens": 0}
        smoke.grade_into(case, metrics)
        self.assertEqual(metrics["eval_result"], "PASS")
        depth.flag_cold_probe(case, metrics)
        self.assertEqual(metrics["eval_result"], "WARN")
        self.assertEqual([n["code"] for n in metrics["notes"]], ["cold_probe"])
        self.assertEqual(metrics["fail_reason"], "probe not served from cache (cached 0 of 6299 prompt tokens)")
        self.assertEqual(metrics["fail_reason"], grading.notes_text(metrics["notes"]))
        depth.flag_cold_probe(case, metrics)  # applying it again adds nothing
        self.assertEqual(len(metrics["notes"]), 1)

    def test_a_missed_code_stays_a_fail_and_the_flag_follows_the_validator(self):
        case = depth.build_case("DW_008K_P10")
        metrics = {"text": "no idea", "prompt_tokens": 6299, "cached_tokens": 0}
        smoke.grade_into(case, metrics)
        depth.flag_cold_probe(case, metrics)
        self.assertEqual(metrics["eval_result"], "FAIL")
        self.assertEqual([n["code"] for n in metrics["notes"]], ["validator", "cold_probe"])
        self.assertTrue(metrics["fail_reason"].startswith("Failed: code "), metrics["fail_reason"])

    def test_the_cache_share_boundary_is_pinned(self):
        # the rule is "under PROBE_CACHE_RATIO of the own prompt": at the ratio the probe was served from cache,
        # a hair below it was not
        case = depth.build_case("DW_008K_P10")
        for cached, want in ((8000, False), (7990, True)):
            metrics = {"eval_result": "PASS", "fail_reason": "", "prompt_tokens": 10000, "cached_tokens": cached}
            self.assertEqual(bool(depth.cold_probe_note(metrics)), want, cached)
            depth.flag_cold_probe(case, metrics)
            self.assertEqual(metrics["eval_result"], "WARN" if want else "PASS", cached)
            self.assertEqual(bool(metrics["fail_reason"]), want, cached)

    def test_no_cache_figures_mean_no_flag(self):
        # the server reports no cache: nothing can be judged, so a probe is never flagged
        probe = depth.build_case("DW_008K_P10")
        for cached in ({}, {"cached_tokens": None}):
            metrics = dict({"eval_result": "PASS", "fail_reason": "", "prompt_tokens": 6299}, **cached)
            depth.flag_cold_probe(probe, metrics)
            self.assertEqual(metrics["fail_reason"], "")

    def test_cold_cases_errors_and_skips_are_never_flagged(self):
        cold = depth.build_case("DP_008K_P10")
        for cached in (None, 0, 6299):
            metrics = {"eval_result": "PASS", "fail_reason": "", "prompt_tokens": 6299, "cached_tokens": cached}
            depth.flag_cold_probe(cold, metrics)
            self.assertEqual(metrics["fail_reason"], "")
        probe = depth.build_case("DW_008K_P10")
        for bad in ({"error": "timeout", "prompt_tokens": 6299, "cached_tokens": 0},
                    {"eval_result": "SKIP", "prompt_tokens": 6299, "cached_tokens": 0}):
            metrics = dict(bad, fail_reason="")
            depth.flag_cold_probe(probe, metrics)
            self.assertEqual(metrics["fail_reason"], "")

    def test_a_regrade_keeps_the_cold_probe_flag(self):
        # the flag is applied after the validator, so a regrade has to re-apply it or the state loses it
        results = {"DW_008K_P50": {"id": "DW_008K_P50", "text": depth.build_case("DW_008K_P50")["needle"],
                                   "eval_result": "WARN", "fail_reason": "stale verdict",
                                   "prompt_tokens": 6299, "cached_tokens": 0}}
        for _ in range(2):  # idempotent: a second regrade must not add the note again
            depth.regrade(results)
            m = results["DW_008K_P50"]
            self.assertEqual(m["eval_result"], "WARN")
            self.assertEqual([n["code"] for n in m["notes"]], ["cold_probe"])
            self.assertEqual(m["fail_reason"], "probe not served from cache (cached 0 of 6299 prompt tokens)")


class LazyRegistry(unittest.TestCase):
    def test_import_builds_nothing(self):
        code = ("import sys; sys.path.insert(0, %r); "
                "import bench.cases as reg; from bench.cases import depth; "
                "print(len(reg.SUITE_CASES['depth']), len(depth.built()))" % ROOT)
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
        self.assertEqual(out.stdout.split(), ["18", "0"])

    def test_only_the_asked_case_is_built(self):
        depth.built().clear()
        from bench.cases import select_cases
        picked = select_cases(["DP_032K_P50"])
        self.assertEqual([c["id"] for c in picked], ["DP_032K_P50"])
        self.assertEqual(sorted(depth.built()), ["DP_032K_P50"])

    def test_unknown_case_ids_still_raise(self):
        from bench.cases import select_cases
        with self.assertRaises(ValueError):
            select_cases(["DP_064K_P77"])

    def test_warm_family_is_the_interleaved_run(self):
        depth.built().clear()
        from bench.cases import select_cases
        picked = select_cases(suite="depth", warm=True)
        self.assertEqual(len(picked), 36)
        self.assertEqual(depth.built(), {})  # counting the family lists it, it does not generate it
        ids = [c["id"] for c in picked]
        self.assertEqual(ids[:6], ["DP_008K_P10", "DW_008K_P10", "DP_008K_P50", "DW_008K_P50",
                                   "DP_008K_P90", "DW_008K_P90"])

    def test_a_test_selection_with_the_probes_interleaves_them(self):
        # a probe measures the cache its own prompt just filled, so it must run right after that prompt and never
        # at the end of the run, where every request in between would have evicted it
        depth.built().clear()
        from bench.cases import select_cases
        picked = select_cases(["DP_016K_P10", "DP_008K_P50"], suite="depth", warm=True)
        self.assertEqual([c["id"] for c in picked],
                         ["DP_016K_P10", "DW_016K_P10", "DP_008K_P50", "DW_008K_P50"])
        # a cold id gets its probe even when a probe of another case is given directly, and a cold id given twice
        # runs once
        picked = select_cases(["DW_008K_P50", "DP_016K_P10", "DP_016K_P10"], suite="depth", warm=True)
        self.assertEqual([c["id"] for c in picked], ["DW_008K_P50", "DP_016K_P10", "DW_016K_P10"])
        # a probe given directly after its own cold case is not run a second time
        picked = select_cases(["DP_008K_P50", "DW_008K_P50"], suite="depth", warm=True)
        self.assertEqual([c["id"] for c in picked], ["DP_008K_P50", "DW_008K_P50"])
        # without --depth-warm the ids are exactly what was asked for, in that order, no probes
        picked = select_cases(["DP_016K_P10", "DP_008K_P50"], suite="depth")
        self.assertEqual([c["id"] for c in picked], ["DP_016K_P10", "DP_008K_P50"])

    def test_a_whole_suite_still_listed_lazily(self):
        depth.built().clear()
        from bench.cases import select_cases
        picked = select_cases(suite="depth")
        self.assertEqual(len(picked), 18)
        self.assertEqual(depth.built(), {})

    def test_other_suites_and_the_warmup_are_unchanged(self):
        from bench.cases import ALL_TEST_CASES, case_count, get_warmup_case, select_cases
        self.assertEqual(case_count("smoke"), 4)
        self.assertEqual(case_count("sanity"), 10)
        self.assertEqual(case_count("toolcall"), 16)
        self.assertEqual(select_cases(suite="toolcall")[0]["id"], "TL01_WRITE_EXACT")
        self.assertEqual(get_warmup_case()["id"], "TC01_GIT_COMMIT")
        self.assertTrue(all(not depth.is_case_id(tc["id"]) for tc in ALL_TEST_CASES))

    def test_a_warmup_case_can_be_a_depth_case(self):
        from bench.cases import get_warmup_case
        self.assertEqual(get_warmup_case("DP_008K_P50")["id"], "DP_008K_P50")


class PresetGate(unittest.TestCase):
    def test_depth_is_a_case_suite_and_takes_only_max_context(self):
        self.assertIn("depth", presets.CASE_SUITES)
        self.assertEqual(presets.SUITES["depth"], None)
        self.assertTrue(presets.is_case_suite("depth"))
        self.assertEqual(presets.CASE_SUITE_FLAGS["depth"], ("--max-context",))
        self.assertTrue(presets.suite_accepts_flag("depth", "--max-context"))
        self.assertFalse(presets.suite_accepts_flag("depth", "--turns"))
        self.assertFalse(presets.suite_accepts_flag("depth", "--no-subagents"))
        self.assertFalse(presets.suite_accepts_flag("depth", "--dry-run"))
        self.assertTrue(presets.suite_accepts_flag("coding", "--turns"))
        self.assertEqual(presets.case_suites_refusing("--max-context"),
                         "smoke, sanity, toolcall, math, reasoning, canary and vision")
        self.assertEqual(presets.case_suites_refusing("--turns"),
                         "smoke, sanity, toolcall, depth, math, reasoning, canary and vision")

    def test_depth_preset_size_comes_from_the_case_count(self):
        depth.built().clear()
        n, maxp = presets.preset_size("depth")
        self.assertEqual((n, maxp), (18, None))
        self.assertEqual(depth.case_count(warm=True), 36)  # --depth-warm doubles it
        self.assertEqual(depth.built(), {})  # counting does not build a prompt

    def test_resolve_lays_an_explicit_limit_under_the_depth_preset_only(self):
        def ns(**kw):
            base = {"preset": None, "suite": None, "max_context": None, "no_subagents": False, "turns": None,
                    "fixture": None}
            base.update(kw)
            return argparse.Namespace(**base)

        preset, suite, mc, _ns, _turns = presets.resolve_selection(ns(preset="depth", max_context=32768))
        self.assertEqual((preset, suite, mc), ("depth", "depth", 32768))
        # a replay preset has a limit of its own, so an explicit one that differs still clashes with it
        with self.assertRaises(Exception) as cm:
            presets.resolve_selection(ns(preset="large", max_context=32768))
        self.assertIn("--max-context 32k conflicts with --preset large", str(cm.exception))
        _preset, _suite, mc, _ns, _turns = presets.resolve_selection(ns(preset="large", max_context=131072))
        self.assertEqual(mc, 131072)  # the same value the preset already means is not a clash
        _preset, suite, mc, _ns, _turns = presets.resolve_selection(ns(suite="depth", max_context=16384))
        self.assertEqual((suite, mc), ("depth", 16384))


class ReportBlock(unittest.TestCase):
    @staticmethod
    def result(tid, verdict="PASS", **kw):
        out = {"id": tid, "eval_result": verdict, "prompt_tokens": 14745, "ttft_ms": 1000.0,
               "native_prefill_tps": 12000.0, "cached_tokens": 0, "fail_reason": ""}
        out.update(kw)
        return out

    def test_no_depth_cases_means_no_block(self):
        self.assertIsNone(depth_report.block([]))
        self.assertIsNone(depth_report.block([self.result("S01_JSON"), self.result("TC01_GIT_COMMIT", "PASS")]))
        self.assertFalse(depth_report.is_depth_suite("coding"))
        self.assertTrue(depth_report.is_depth_suite("depth"))

    def test_found_at_is_the_verdict_and_skips_say_nothing(self):
        res = [self.result("DP_016K_P10", "PASS"), self.result("DP_016K_P50", "WARN"),
               self.result("DP_016K_P90", "FAIL"), self.result("DP_032K_P50", "SKIP")]
        block = depth_report.block(res)
        self.assertIsNotNone(block)
        table = block[0]
        rows = {str(r[0]): r for r in table.rows}
        self.assertEqual([str(c) for c in rows["16k"][1:4]], ["\u2713", "\u2713", "\u2717"])
        self.assertEqual([str(c) for c in rows["32k"][1:4]], ["\u2013"] * 3)

    def test_warm_probes_are_never_in_the_recall_columns(self):
        res = [self.result("DP_016K_P50", "FAIL"), self.result("DW_016K_P50", "PASS", ttft_ms=40.0)]
        table = depth_report.block(res)[0]
        row = table.rows[0]
        self.assertEqual(str(row[2]), "\u2717")  # the cold case failed; the probe's PASS is not counted
        header = [str(c) for c in table.header]
        self.assertIn("Cached TTFT p50", header)
        self.assertEqual(str(row[header.index("Cached TTFT p50")]), F.ms(40.0))

    def test_a_cold_probe_is_left_out_of_the_cached_column(self):
        # a probe the server did not serve from cache measured a second cold prefill: its TTFT is not a cached
        # figure, so the block leaves it out and says so in the note
        cold_note = grading.make_note("cold_probe", "probe not served from cache (cached 0 of 6299 prompt tokens)")
        res = [self.result("DP_016K_P50"),
               self.result("DW_016K_P50", "WARN", ttft_ms=9000.0, notes=[cold_note]),
               self.result("DW_016K_P10", "PASS", ttft_ms=40.0)]
        table, note = depth_report.block(res)
        header = [str(c) for c in table.header]
        self.assertIn("Cached TTFT p50", header)
        col = header.index("Cached TTFT p50")
        self.assertEqual(str(table.rows[0][col]), F.ms(40.0))  # the flagged probe's 9 s is out of the median
        self.assertIn("cold_probe", str(note))
        self.assertIn("left out of Cached TTFT", str(note))

    def test_a_size_whose_probes_were_all_cold_shows_a_dash(self):
        cold_note = grading.make_note("cold_probe", "probe not served from cache (cached 0 of 6299 prompt tokens)")
        res = [self.result("DP_016K_P50"), self.result("DW_016K_P50", "PASS", ttft_ms=40.0),
               self.result("DP_032K_P50"), self.result("DW_032K_P50", "WARN", ttft_ms=9000.0, notes=[cold_note])]
        table, note = depth_report.block(res)
        header = [str(c) for c in table.header]
        col = header.index("Cached TTFT p50")
        self.assertEqual(str(table.rows[0][col]), F.ms(40.0))  # 16k: its probe was served from cache
        self.assertEqual(str(table.rows[1][col]), F.DASH)  # 32k: every probe was left out
        self.assertIn("left out of Cached TTFT", str(note))

    def test_the_cached_column_stays_when_every_probe_was_cold(self):
        # a fully cold size must not make the column vanish: the probe ran and was left out, so the row shows –
        # and the note says why
        cold_note = grading.make_note("cold_probe", "probe not served from cache (cached 0 of 6299 prompt tokens)")
        res = [self.result("DP_016K_P50"), self.result("DW_016K_P50", "WARN", ttft_ms=9000.0, notes=[cold_note])]
        table, note = depth_report.block(res)
        header = [str(c) for c in table.header]
        self.assertIn("Cached TTFT p50", header)
        self.assertEqual(str(table.rows[0][header.index("Cached TTFT p50")]), F.DASH)
        self.assertIn("left out of Cached TTFT", str(note))

    def test_a_cache_hit_marks_the_prefill(self):
        res = [self.result("DP_016K_P10", "PASS", cached_tokens=14000),
               self.result("DP_016K_P50", "PASS", cached_tokens=14000)]
        block = depth_report.block(res)
        prefill = str(block[0].rows[0][6])
        self.assertIn("!", prefill)
        self.assertIn("cache hit", str(block[1]))
        self.assertIn("16k", str(block[1]))

    def test_a_cache_hit_warn_still_shows_the_code_found(self):
        hit = {"prompt_tokens": 6624, "cached_tokens": 5961}
        results = {"DP_008K_P10": dict(hit, id="DP_008K_P10", text=depth.build_case("DP_008K_P10")["needle"],
                                       eval_result="PASS", fail_reason="", notes=[]),
                   "DP_008K_P50": dict(hit, id="DP_008K_P50", text="no idea", eval_result="PASS", fail_reason="",
                                       notes=[])}
        state.regrade({"header": {"suite": "depth"}, "results": results})
        self.assertEqual(results["DP_008K_P10"]["eval_result"], "WARN")
        self.assertEqual(results["DP_008K_P50"]["eval_result"], "FAIL")
        row = depth_report.block(list(results.values()))[0].rows[0]
        self.assertEqual([str(c) for c in row[1:4]], ["\u2713", "\u2717", "\u2013"])

    def test_a_client_clock_prefill_is_marked(self):
        res = [self.result("DP_016K_P10", "PASS", native_prefill_tps=None, ttft_ms=1000.0)]
        block = depth_report.block(res)
        self.assertTrue(str(block[0].rows[0][6]).startswith("~"))
        self.assertIn("client clock", str(block[1]))

    def test_a_baseline_adds_its_prefill_and_the_change(self):
        res = [self.result("DP_016K_P10", "PASS", native_prefill_tps=6000.0)]
        base = [self.result("DP_016K_P10", "PASS", native_prefill_tps=12000.0)]
        table = depth_report.block(res, base)[0]
        self.assertIn("Base prefill", [str(c) for c in table.header])
        self.assertEqual(str(table.rows[0][7]), "12000")
        self.assertIn("%", str(table.rows[0][8]))
        self.assertFalse(str(table.rows[0][8]).startswith("~"))  # two server-native figures: a real comparison

    def test_a_baseline_cache_hit_marks_base_prefill(self):
        res = [self.result("DP_016K_P10", "PASS", native_prefill_tps=6000.0, cached_tokens=0)]
        base = [self.result("DP_016K_P10", "PASS", native_prefill_tps=12000.0, cached_tokens=14000)]
        table, note = depth_report.block(res, base)
        self.assertEqual(str(table.rows[0][7]), "12000 !")
        self.assertEqual(table.rows[0][7].style, "bad")
        self.assertIn("cache hit", str(note))
        self.assertIn("16k", str(note))
        # when both sides hit on the same size, the size label appears once in the note
        both_res = [self.result("DP_016K_P10", "PASS", native_prefill_tps=6000.0, cached_tokens=14000)]
        both_table, both_note = depth_report.block(both_res, base)
        self.assertEqual(str(both_table.rows[0][6]), "6000 !")
        self.assertEqual(str(both_table.rows[0][7]), "12000 !")
        self.assertEqual(str(both_note).count("16k"), 1)

    def test_a_mixed_prefill_comparison_is_marked(self):
        # a client-clock figure against the baseline's server-native one (or the other way round) compares two
        # kinds of measurement, so the change is marked, never coloured: the same rule as the per-case ΔPrefill
        ours, theirs = self.result("DP_016K_P10", "PASS"), self.result("DP_016K_P10", "PASS", native_prefill_tps=None)
        cell = str(depth_report.block([ours], [theirs])[0].rows[0][8])
        self.assertTrue(cell.startswith("~"), cell)
        cell = str(depth_report.block([theirs], [ours])[0].rows[0][8])
        self.assertTrue(cell.startswith("~"), cell)

    def test_a_list_of_results_is_accepted_as_well_as_a_mapping(self):
        res = [self.result("DP_008K_P10", "PASS")]
        self.assertIsNotNone(depth_report.block(res))
        self.assertIsNotNone(depth_report.block({"DP_008K_P10": res[0]}))

    def test_the_note_names_the_nominal_size_rule(self):
        text = str(depth_report.block([self.result("DP_008K_P10", "PASS")])[1])
        self.assertIn("nominal", text)
        self.assertIn("cases/depth.py", text)


class AnswerReserve(unittest.TestCase):
    """The tokens kept free for the answer follow the answer the request allows: 64 plus overshoot with thinking off,
    the replay reserve with thinking on."""

    def test_the_budget_follows_the_thinking_switch(self):
        self.assertEqual(depth.answer_budget("off"), (64, 512))
        self.assertEqual(depth.answer_budget(None), (64, 512))
        self.assertEqual(depth.answer_budget("on"), (4096, 4096))
        self.assertEqual(depth.answer_budget(True), (4096, 4096))

    def test_a_size_fits_its_own_limit_with_thinking_off(self):
        for size, limit in ((8, 8192), (16, 16384), (32, 32768)):
            for code in ("DP", "DW"):
                for pos in (10, 50, 90):
                    case = depth.build_case("%s_%03dK_P%02d" % (code, size, pos))
                    self.assertIsNone(replay_cases.skip_reason(case, {}, limit, thinking="off"), case["id"])
                    self.assertIsNone(replay_cases.skip_reason(case, {"n_ctx": limit}, None, thinking="off"),
                                      case["id"])
                    self.assertIn("+ 4096 reserve > --max-context %d" % limit,
                                  replay_cases.skip_reason(case, {}, limit, thinking="on"), case["id"])
                    self.assertIn("reserve > ctx %d" % limit,
                                  replay_cases.skip_reason(case, {"n_ctx": limit}, None, thinking="on"), case["id"])

    def test_the_next_size_still_skips_with_the_small_reserve(self):
        case = depth.build_case("DP_064K_P10")
        self.assertIn("+ 512 reserve > --max-context 32768",
                      replay_cases.skip_reason(case, {}, 32768, thinking="off"))
        self.assertIn("+ 512 reserve > ctx 32768", replay_cases.skip_reason(case, {"n_ctx": 32768}, None))


class ThinkingWithThinkingOff(unittest.TestCase):
    """A model that reasons although enable_thinking is false spends the 64-token cap thinking: every depth answer is
    cut before its code. Seen with a GGUF model on Splash: 62 of 64 tokens reasoning, graded "Empty response" at all
    18 sizes after an hour of prefill. The answer now says it was cut in thinking, and the run stops after it."""

    CUT = {"text": "", "content": "", "finish_reason": "length", "tokens": 64, "reasoning_tokens": 62}

    def test_an_answer_cut_in_thinking_says_so(self):
        case = depth.build_case("DP_008K_P10")
        m = dict(self.CUT)
        smoke.grade_into(case, m)
        self.assertEqual((m["eval_result"], m["fail_reason"]),
                         ("FAIL", "Cut at 64 tokens in thinking, before any answer"))
        self.assertEqual(m["cut_in"], "thinking")  # counted by "Answers cut by thinking"
        # an empty answer that was not cut, or carried no reasoning, is still an empty response
        for other in (dict(self.CUT, finish_reason="stop"), dict(self.CUT, reasoning_tokens=0)):
            smoke.grade_into(case, other)
            self.assertEqual(other["fail_reason"], "Empty response (no content and no tool calls)")
            self.assertNotIn("cut_in", other)

    def test_the_first_cut_stops_a_run_with_thinking_off_only(self):
        case = depth.build_case("DP_008K_P10")
        m = dict(self.CUT)
        smoke.grade_into(case, m)
        for thinking in ("off", None, False):
            self.assertEqual(depth.thinking_stop(case, m, thinking),
                             "not sent: DP_008K_P10 reasoned with thinking off (62 of 64 tokens); "
                             "run with --thinking on")
        self.assertIsNone(depth.thinking_stop(case, m, "on"))  # thinking on has its own 4096 budget
        passed = {"text": case["needle"], "content": case["needle"], "finish_reason": "stop", "tokens": 5}
        smoke.grade_into(case, passed)
        self.assertIsNone(depth.thinking_stop(case, passed, "off"))
        smoke_case = {"id": "TC01", "validator": lambda t, m: True, "is_json": False}
        self.assertIsNone(depth.thinking_stop(smoke_case, m, "off"))  # only the depth suite stops


class MockAnswers(unittest.TestCase):
    """The mock server must answer the depth question with the code it can see, so an integration run grades
    honestly rather than on a per-case table that could disagree with the validator."""

    @staticmethod
    def payload(case):
        return {"messages": smoke.build_messages(case), "tools": []}

    def test_the_mock_answers_both_question_families(self):
        from tools import mock_server
        for tid in ("DP_008K_P10", "DW_008K_P10"):
            case = depth.build_case(tid)
            content, calls = mock_server._answer(self.payload(case))
            self.assertEqual(calls, [], tid)
            self.assertEqual(content, case["needle"], tid)
            verdict, reason = smoke.evaluate_response(case, content)
            self.assertEqual(verdict, "PASS", "%s: %s" % (tid, reason))

    def test_a_prompt_that_is_not_a_depth_question_is_left_alone(self):
        from tools import mock_server
        payload = {"messages": [{"role": "user",
                                 "content": "Here is OCHRE-6703-MARLIN in some replay prompt. Summarise it."}],
                   "tools": []}
        content, _calls = mock_server._answer(payload)
        self.assertNotEqual(content, "OCHRE-6703-MARLIN")


class PrefillBudget(unittest.TestCase):
    """The seconds a depth request may prefill (bench/transport.time_budget reads them): the size estimate at a floor
    speed with a safety factor over it, never under the minimum. The answer clock (ANSWER_SECONDS) is a run setting
    the runner hands over on a copy of the case; the memoised case never holds it."""

    def test_prefill_seconds_follows_the_formula_at_every_size(self):
        for size in depth.SIZES:
            tokens = depth.estimate_tokens(depth.target_chars(size))
            expect = max(depth.MIN_PREFILL_SECONDS,
                         math.ceil(tokens * depth.PREFILL_SAFETY / depth.PREFILL_FLOOR_TOK_S))
            self.assertEqual(depth.prefill_seconds(tokens), expect, depth.size_label(size))

    def test_a_built_case_carries_its_prefill_budget_and_no_answer_clock(self):
        case = depth.build_case("DP_008K_P10")
        self.assertEqual(case["prefill_seconds"],
                         depth.prefill_seconds(depth.estimate_tokens(depth.target_chars(8192))))
        self.assertNotIn("max_gen_seconds", case)  # the answer clock is a run setting, never a case one

    def test_the_answer_clock_is_the_thinking_off_one(self):
        self.assertEqual(depth.ANSWER_SECONDS, 120)


class LargeTier(unittest.TestCase):
    """The sizes beyond the base six, up to 1M nominal: they parse, label and build, the default selection stays the
    18 base ids, and the memo does not pile megabytes of text into the process."""

    def test_sizes_grow_to_eleven_and_the_default_selection_stays_eighteen(self):
        self.assertEqual(depth.BASE_SIZES, (8192, 16384, 32768, 65536, 131072, 196608))
        self.assertEqual(depth.SIZES[:6], depth.BASE_SIZES)
        self.assertEqual(len(depth.SIZES), 11)
        self.assertEqual(len(depth.case_ids()), 18)
        self.assertEqual(depth.case_count(), 18)
        self.assertEqual(len(depth.case_ids(warm=True)), 36)

    def test_four_digit_sizes_parse_and_unknown_sizes_do_not(self):
        self.assertEqual(depth.parse_case_id("DP_1024K_P50"), (1048576, 50, False))
        self.assertEqual(depth.parse_case_id("DW_0256K_P10"), (262144, 10, True))
        for size in depth.SIZES:
            self.assertEqual(depth.parse_case_id(depth.case_id(size, 50))[0], size, depth.size_label(size))
        for bad in ("DP_2048K_P50", "DP_000K_P50", "DP_1025K_P50"):
            self.assertIsNone(depth.parse_case_id(bad), bad)

    def test_size_label_calls_a_megabyte_one_m(self):
        self.assertEqual(depth.size_label(1048576), "1M")
        self.assertEqual(depth.size_label(196608), "192k")
        self.assertEqual(depth.size_label(8192), "8k")

    def test_only_cases_up_to_one_mib_are_memoised(self):
        # `generate` is stubbed at the real character counts: the memo rule is about the prompt's length, and a real
        # 384k haystack would only slow the test down.
        real = depth.generate
        try:
            depth.generate = lambda cold, size, position: ("x" * depth.target_chars(size), "AMBER-0001-TEST", 0)
            depth.built().clear()
            depth.build_case("DP_192K_P50")  # about 700 KB: kept
            self.assertIn("DP_192K_P50", depth.built())
            depth.build_case("DP_384K_P50")  # over 1 MiB: returned, not kept
            self.assertNotIn("DP_384K_P50", depth.built())
            self.assertEqual(depth.build_case("DP_384K_P50")["size"], 393216)
        finally:
            depth.generate = real
            depth.built().clear()


class Tiers(unittest.TestCase):
    """The three depth tiers: base is the 18-case default, 1m the 11 sizes at 50% only, 1m-full all 33 cases."""

    def test_tiers_map_sizes_and_positions(self):
        self.assertEqual(depth.DEPTH_TIERS["base"], (depth.BASE_SIZES, depth.POSITIONS))
        self.assertEqual(depth.DEPTH_TIERS["1m"], (depth.SIZES, (50,)))
        self.assertEqual(depth.DEPTH_TIERS["1m-full"], (depth.SIZES, depth.POSITIONS))

    def test_case_ids_and_counts_per_tier(self):
        self.assertEqual(depth.case_count(), 18)
        self.assertEqual(depth.case_count(tier="1m"), 11)
        self.assertEqual(depth.case_count(tier="1m-full"), 33)
        self.assertEqual(depth.case_ids(tier="1m"),
                         ["DP_%sK_P50" % s for s in ("008", "016", "032", "064", "128", "192", "256", "384",
                                                     "512", "768", "1024")])
        self.assertEqual(len(depth.case_ids(warm=True, tier="1m")), 22)
        self.assertEqual(len(depth.case_ids(tier="1m-full")), 33)


class CountedSkip(unittest.TestCase):
    """A depth case whose prompt the server counted carries the exact count: need_tokens prefers it over the
    estimate and the SKIP reason drops the `~` mark (bench/cases/replay.py)."""

    def test_need_tokens_prefers_the_count(self):
        case = depth.build_case("DP_008K_P50")
        self.assertEqual(replay_cases.need_tokens(case), case["prompt_tokens_est"])
        self.assertEqual(replay_cases.need_tokens(dict(case, prompt_tokens_counted=7000)), 7000)

    def test_skip_reason_drops_the_estimate_mark_when_counted(self):
        case = depth.build_case("DP_008K_P50")
        est = case["prompt_tokens_est"]
        self.assertIn("~%d" % est, replay_cases.skip_reason(case, {"n_ctx": est // 2}, None, thinking="off"))
        counted = dict(case, prompt_tokens_counted=est)
        self.assertEqual(replay_cases.skip_reason(counted, {"n_ctx": est // 2}, None, thinking="off"),
                         "prompt %d + 512 reserve > ctx %d" % (est, est // 2))
        self.assertEqual(replay_cases.skip_reason(counted, {}, est - 100, thinking="off"),
                         "prompt %d + 512 reserve > --max-context %d" % (est, est - 100))


if __name__ == "__main__":
    unittest.main()
