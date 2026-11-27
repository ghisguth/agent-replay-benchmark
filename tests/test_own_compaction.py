"""--own-compaction: continue after a compaction on the summary the model wrote, not the recorded one.

Offline against synthetic fixtures, the shipped one read-only (never written), and one in-process mock server:
where the recorded summary is found, that the overlay leaves the fixture untouched, that putting the recorded
summary back builds a byte-identical payload, the token adjustment, the halt of a failed compaction, a chain of
two compactions, and the block the report shows. No real model server is ever contacted.

    python3 -m unittest tests.test_own_compaction
"""

import contextlib
import copy
import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import isolation  # noqa: E402,F401 imported for its side effect (test isolation)
import test_state  # noqa: E402 its SPLASH table is what the mock server answers GET with
from test_replay import call, entry, write_fixture  # noqa: E402 the repo root is put on sys.path above
from test_state import SplashLike  # noqa: E402 the repo root is put on sys.path above

import replay_bench  # noqa: E402 the repo root is put on sys.path above
from bench import compare, runner, state, transport  # noqa: E402 the repo root is put on sys.path above
from bench.cases import replay  # noqa: E402 the repo root is put on sys.path above
from bench.utils import UserError  # noqa: E402 the repo root is put on sys.path above
from tools import omp_requests  # noqa: E402 the repo root is put on sys.path above

REAL_FIXTURE = os.path.join(ROOT, "fixtures", "conv-3.json.gz")


def filler(what, n):
    """`n` summary lines: a replayed compaction answer is graded like any other text, so lines that repeat would
    FAIL the compaction and halt the requests after it. A per-line reference keeps it from reading as one chunk."""
    lines = []
    for i in range(n):
        ref = hashlib.sha1(("%s-%d" % (what, i)).encode()).hexdigest()[:16]
        lines.append("%s note %d (ticket %d, ref %s): the change touched src/mod%d.py and the check passed."
                     % (what, i, 1000 + i * 13, ref, i % 40))
    return "\n".join(lines)


# Clean text on purpose: omp's format pass trims trailing spaces of a line, so a recorded summary with them would
# not be in the pool verbatim -- exactly the case --own-compaction refuses instead of guessing at.
RECORDED = filler("Recorded", 90)
RECORDED2 = filler("Second recorded", 80)
MINE = filler("Own", 120)


def frame(template, summary):
    """How omp puts a summary into the messages of the epoch that follows the compaction."""
    return omp_requests.render_summary_template(template, summary)


def pool_with_frames(summary=RECORDED, summary2=None):
    """A message pool whose message 2 holds `summary` inside omp's handoff frame, with a system-reminder part in
    front of it as the shipped fixture has; message 3 holds `summary2` in the plain summary frame."""
    pool = [{"role": "system", "content": "sys"},
            {"role": "user", "content": "the task"},
            {"role": "user", "content": [
                {"type": "text", "text": "Today: 2000-01-01; current working directory: '/w'.",
                 "attribution": "user"},
                {"type": "text", "text": frame(omp_requests.HANDOFF_SUMMARY_TEMPLATE, summary)}]},
            {"role": "assistant", "content": "a turn before the compaction"}]
    if summary2:
        pool.append({"role": "user", "content": frame(omp_requests.COMPACTION_SUMMARY_TEMPLATE, summary2)})
    return pool


def own_fixture(n_epoch1=3, n_epoch2=2):
    """main epoch 0, a compaction, main epoch 1 carrying its summary; with `n_epoch2`, a second compaction whose
    summary sits in another frame and a main epoch 2 carrying both. A subagent runs all along; compaction requests
    carry no tools, as the recorded ones do."""
    fixture = {"suite": "coding", "case": "A", "session_id": "x", "model": "recorded-model", "provider": "p",
               "messages": pool_with_frames(RECORDED, RECORDED2 if n_epoch2 else None),
               "turns": [
                   entry("main_turn_0", "main", "main/e0", "turn", 0, 0, 1000, [call("bash")]),
                   entry("S1_turn_0", "S1", "S1", "turn", 0, 0, 500, [call("read")]),
                   entry("main_turn_1", "main", "main/e0", "turn", 1, 0, 1000, [call("bash")]),
                   entry("main_compaction_0", "main", "main/c0", "compaction", 0, 0, 2000, [], compaction=0,
                         tool_choice="none", msgs=(0, 1)),
               ]}
    turns = fixture["turns"]
    for i in range(n_epoch1):
        turns.append(entry("main_turn_%d" % (2 + i), "main", "main/e1", "turn", i, 1, 1000 + i,
                           [call("bash")], msgs=(0, 1, 2)))
    turns.append(entry("S1_turn_1", "S1", "S1", "turn", 1, 0, 600, [call("read")]))
    turns[3]["recorded_answer"]["content"] = RECORDED
    if n_epoch2:
        turns.append(entry("main_compaction_1", "main", "main/c1", "compaction", 1, 1, 5000, [], compaction=1,
                           tool_choice="none", msgs=(0, 1, 2)))
        for i in range(n_epoch2):
            turns.append(entry("main_turn_b%d" % i, "main", "main/e2", "turn", i, 2, 9000,
                               [call("bash")], msgs=(0, 1, 2, 4)))
        turns[-(n_epoch2 + 1)]["recorded_answer"]["content"] = RECORDED2
    return fixture


def cases(fixture, **selection):
    return [replay.make_case(fixture, p, e) for p, e in replay.select_entries(fixture, **selection)]


def plan(fixture, **selection):
    """The overlay of a run over `selection`, and the cases of that run: the copies `with_own_overlay` returns, which
    is all that reaches the overlay (the runner builds them the same way)."""
    cs = cases(fixture, **selection)
    own = replay.OwnCompaction(fixture, cs, name="own")
    return own, replay.with_own_overlay(cs, own)


def texts(message):
    return "\n".join(t for _part, t in replay._text_parts(message))


def tokens(chars):
    """The token adjustment the run makes from a change of `chars` characters in a prompt."""
    return int(chars / transport.CHARS_PER_TOKEN)


class Frames(unittest.TestCase):
    def test_the_tags_are_omp_s(self):
        """omp's templates wrap the summary in exactly the tags the mode recognises: a frame change upstream fails
        here, instead of making --own-compaction refuse a fixture for the wrong reason."""
        for tpl in (omp_requests.COMPACTION_SUMMARY_TEMPLATE, omp_requests.HANDOFF_SUMMARY_TEMPLATE,
                    omp_requests.BRANCH_SUMMARY_TEMPLATE):
            head, sep, tail = tpl.partition("{{summary}}")
            self.assertEqual(sep, "{{summary}}")
            self.assertTrue(any(head.endswith(tag + "\n") for tag in replay.SUMMARY_FRAME_TAGS), head[-30:])
            self.assertTrue(any(tail.startswith("\n</%s>" % tag[1:-1]) for tag in replay.SUMMARY_FRAME_TAGS))

    def test_a_span_is_found_in_each_frame(self):
        for tpl, name in ((omp_requests.HANDOFF_SUMMARY_TEMPLATE, "handoff"),
                          (omp_requests.COMPACTION_SUMMARY_TEMPLATE, "summary")):
            rendered = frame(tpl, RECORDED)
            spans = replay.find_summary_spans([{"role": "user", "content": rendered}], RECORDED)
            self.assertEqual(len(spans), 1, name)
            i, part, start, end = spans[0]
            self.assertEqual((i, part), (0, None), name)
            self.assertEqual(rendered[start:end], RECORDED, name)
            self.assertEqual(rendered[:start], frame(tpl, "")[:start], name)  # the frame's head is kept

    def test_a_span_in_a_multi_part_message_names_its_part(self):
        spans = replay.find_summary_spans(pool_with_frames(), RECORDED)
        self.assertEqual(len(spans), 1)
        i, part, start, end = spans[0]
        self.assertEqual((i, part), (2, 1))
        self.assertEqual(pool_with_frames()[i]["content"][part]["text"][start:end], RECORDED)
        self.assertNotIn(RECORDED, pool_with_frames()[i]["content"][0]["text"])  # the reminder part is not the frame

    def test_a_summary_not_inside_a_frame_is_not_a_span(self):
        pool = [{"role": "user", "content": "here is the summary of the session: " + RECORDED}]
        self.assertEqual(replay.find_summary_spans(pool, RECORDED), [])

    def test_a_frame_that_never_closes_is_not_a_span(self):
        """The closing tag is part of what a frame is: a summary that opens a frame and runs on to the end of the
        text is not where omp put the summary, and the mode refuses it instead of guessing where it would have
        ended."""
        head = omp_requests.HANDOFF_SUMMARY_TEMPLATE.partition("{{summary}}")[0]
        pool = [{"role": "user", "content": head + RECORDED}]
        self.assertEqual(replay.find_summary_spans(pool, RECORDED), [])
        pool = [{"role": "user", "content": head + RECORDED + "\n</wrongtag>"}]
        self.assertEqual(replay.find_summary_spans(pool, RECORDED), [])

    def test_the_tags_are_omp_s_format_pass_too(self):
        """Not only the tags: omp renders the frame and then runs `prompt_format`, its post-render format pass, over
        the whole rendered frame, so a summary that trails spaces or blank lines reaches the model as the pass leaves
        it. `--own-compaction` writes a summary into that frame, so it must go through the same pass, and this is the
        test that pins the two sides of it being the same function on the same text."""
        raw = "## Goal\nfix it   \n\n\n"
        spliced = omp_requests.HANDOFF_SUMMARY_TEMPLATE.replace("{{summary}}", raw)
        self.assertNotEqual(spliced, omp_requests.render_summary_template(omp_requests.HANDOFF_SUMMARY_TEMPLATE, raw))
        self.assertEqual(replay.prompt_format(spliced),
                         omp_requests.render_summary_template(omp_requests.HANDOFF_SUMMARY_TEMPLATE, raw))
        # and the text a fixture holds has already been through it, which is what keeps putting the recorded summary
        # back in place byte-identical: formatting it again changes nothing
        recorded_part = pool_with_frames()[2]["content"][1]["text"]
        self.assertEqual(replay.prompt_format(recorded_part), recorded_part)


class Locating(unittest.TestCase):
    def test_the_not_found_error_names_what_was_searched(self):
        fixture = own_fixture()
        part = fixture["messages"][2]["content"][1]
        part["text"] = part["text"].replace(RECORDED[-10:], RECORDED[-10:].upper())
        with self.assertRaises(UserError) as got:
            plan(fixture)
        msg = str(got.exception)
        self.assertIn("--own-compaction: the recorded summary of compaction main/c0 is not in", msg)
        self.assertIn("inside an omp summary frame (<summary>, <handoff>)", msg)
        self.assertIn("every message of the fixture pool (5, indices 0-4)", msg)
        self.assertIn(RECORDED[:40], msg)  # first 60 chars of what was searched
        self.assertIn("Closest: pool index 2 holds the start of it", msg)
        self.assertIn("never replaced on a near miss", msg)

    def test_a_recorded_summary_of_nothing_is_refused(self):
        fixture = own_fixture()
        fixture["turns"][3]["recorded_answer"]["content"] = ""
        with self.assertRaises(UserError) as got:
            plan(fixture)
        self.assertIn("main/c0 of fixture own records no summary", str(got.exception))

    def test_a_selection_without_a_compaction(self):
        with self.assertRaises(UserError) as got:
            plan(own_fixture(), turns=(1, 2))
        self.assertIn("this selection holds none", str(got.exception))

    def test_a_selection_with_nothing_after_the_compaction(self):
        with self.assertRaises(UserError) as got:
            plan(own_fixture(), turns=(1, 4))
        self.assertIn("nothing follows compaction main/c0 of this selection", str(got.exception))

    def test_the_dependents_are_the_later_requests_carrying_the_summary(self):
        own, cs = plan(own_fixture())
        self.assertEqual([c["id"] for c in own.comps], ["R004_main_c0", "R009_main_c1"])
        self.assertEqual([tc["id"] for tc in own.dependents(own.comps[0])],
                         ["R005_main_e1_t000", "R006_main_e1_t001", "R007_main_e1_t002", "R009_main_c1",
                          "R010_main_e2_t000", "R011_main_e2_t001"])
        self.assertEqual([tc["id"] for tc in own.dependents(own.comps[1])],
                         ["R010_main_e2_t000", "R011_main_e2_t001"])
        self.assertEqual([c["spans"][0][0] for c in own.comps], [2, 4])


class Overlay(unittest.TestCase):
    def setUp(self):
        self.fixture = own_fixture()
        self.pool_before = copy.deepcopy(self.fixture["messages"])
        self.own, self.cases = plan(self.fixture)

    def apply(self, summary=MINE):
        self.own.after_case(self.cases[3], {"content": summary, "eval_result": "WARN"})

    def test_the_model_s_summary_replaces_the_recorded_one(self):
        self.apply()
        payload = replay.build_payload(self.cases[4], "target-model")
        text = texts(payload["messages"][-1])
        self.assertIn(MINE, text)
        self.assertNotIn(RECORDED, text)
        self.assertIn("Context replaced", text)  # the frame omp put around it is exactly as it was
        self.assertTrue(text.endswith("</handoff>"))

    def test_the_fixture_is_never_mutated(self):
        ids = [id(m) for m in self.fixture["messages"]]
        self.apply()
        for tc in self.cases:
            replay.build_payload(tc, "target-model")
        self.assertEqual(self.fixture["messages"], self.pool_before)
        self.assertEqual([id(m) for m in self.fixture["messages"]], ids)  # not even swapped for copies in place
        self.assertEqual(json.dumps(self.fixture["messages"], sort_keys=True),
                         json.dumps(self.pool_before, sort_keys=True))

    def test_the_recorded_summary_substituted_for_itself_builds_the_same_bytes(self):
        plain = [json.dumps(replay.build_payload(tc, "target-model")) for tc in self.cases]
        self.apply(RECORDED)
        self.assertEqual(self.own.deltas, {2: 0})
        self.assertEqual([json.dumps(replay.build_payload(tc, "target-model")) for tc in self.cases], plain)

    def test_a_model_answer_is_formatted_with_the_frame_as_omp_formats_it(self):
        """omp formats the rendered frame, not the summary inside it alone, so a summary ending in spaces or blank
        lines is sent without them, with the closing tag where the format pass leaves it -- and it is that text the
        token delta is measured on."""
        plain4 = json.dumps(replay.build_payload(self.cases[4], "target-model"))
        self.apply("## Goal\nfix it   \n\n\n")
        text = texts(replay.build_payload(self.cases[4], "target-model")["messages"][-1])
        self.assertIn("<handoff>\n## Goal\nfix it\n</handoff>", text)
        self.assertNotIn("fix it   \n", text)   # the spaces the model wrote are not what the history says
        # and the delta is measured on the text that goes out: a summary that is the recorded one plus whitespace the
        # format pass removes costs nothing, as the recorded summary itself does
        own, cs = plan(self.fixture)
        own.after_case(cs[3], {"content": RECORDED + "   \n\n\n", "eval_result": "PASS"})
        self.assertEqual(own.deltas, {2: 0})
        self.assertEqual(json.dumps(replay.build_payload(cs[4], "target-model")), plain4)

    def test_the_requests_the_overlay_does_not_reach_are_the_pool_objects(self):
        self.apply()
        for tc in (self.cases[0], self.cases[1], self.cases[3]):  # before it, and a subagent
            payload = replay.build_payload(tc, "target-model")
            pool = self.fixture["messages"]
            for got, idx in zip(payload["messages"], tc["entry"]["messages"]):
                self.assertIs(got, pool[idx])

    def test_affects_marks_only_the_dependents(self):
        self.assertFalse(self.own.affects(self.cases[0]))  # epoch 0
        self.assertFalse(self.own.affects(self.cases[1]))  # the subagent
        self.assertFalse(self.own.affects(self.cases[3]))  # the compaction itself
        self.assertTrue(self.own.affects(self.cases[4]))
        self.assertFalse(self.own.affects(self.cases[7]))  # the later subagent turn
        self.assertTrue(self.own.affects(self.cases[-1]))

    def test_two_compactions_chain(self):
        fixture = own_fixture()
        own, cs = plan(fixture)
        first = "OWN FIRST SUMMARY\n" + "x" * 500
        second = "OWN SECOND SUMMARY\n" + "y" * 500
        own.after_case(cs[3], {"content": first, "eval_result": "PASS"})
        # the second compaction request runs on the first epoch's own summary: epoch k on k - 1's
        self.assertIn("OWN FIRST SUMMARY", texts(replay.build_payload(cs[8], "m")["messages"][-1]))
        own.after_case(cs[8], {"content": second, "eval_result": "PASS"})
        last = texts(replay.build_payload(cs[-1], "m"))
        joined = "\n".join(texts(m) for m in replay.build_payload(cs[-1], "m")["messages"])
        self.assertIn("OWN FIRST SUMMARY", joined)
        self.assertIn("OWN SECOND SUMMARY", joined)
        self.assertNotIn(RECORDED, joined)
        self.assertNotIn(RECORDED2, joined)
        self.assertIn("OWN FIRST SUMMARY", texts(replay.build_payload(cs[4], "m")["messages"][-1]))
        self.assertNotIn("OWN SECOND SUMMARY", last)

    def test_with_own_overlay_hands_out_copies_and_never_the_selection(self):
        """An overlay is written into as a run answers its compaction, so the cases that carry it must be this run's
        own objects. Two runs of one selection share the selection and share nothing else: `with_own_overlay` returns
        copies, and the list it was given comes back untouched. Handing back the shared list, or hanging the overlay
        on it in place, is the mutation this test is for: it would send one model's summary into another's requests
        and `--repeat` into itself, with nothing in the report to show for it."""
        fixture = own_fixture()
        shared = cases(fixture)
        snapshot = copy.deepcopy(shared)
        own_a = replay.OwnCompaction(fixture, shared, name="a")
        own_b = replay.OwnCompaction(fixture, shared, name="b")
        a = replay.with_own_overlay(shared, own_a)
        b = replay.with_own_overlay(shared, own_b)
        self.assertEqual(shared, snapshot)                                  # the selection was not touched
        self.assertNotIn("own_compaction", shared[0])
        self.assertIsNot(a, shared)
        self.assertIsNot(b, shared)
        self.assertIsNot(replay.with_own_overlay(shared, None), shared)     # the plain run gets copies too
        self.assertTrue(all(x is not y for x, y in zip(shared, a)))         # one run's case list shares no object
        self.assertTrue(all(x is not y for x, y in zip(a, b)))              # with the selection, or with each other
        self.assertTrue(all(tc["own_compaction"] is own_a for tc in a))
        self.assertTrue(all(tc["own_compaction"] is own_b for tc in b))


class Position(unittest.TestCase):
    """A hand-made selection in which a request *before* the compaction carries the pool message its summary sits in
    -- no shipped fixture does this, and none ever will: it is how a fixture's `messages` list would have to be
    written to lie about the order. `dependents` counts the requests after a compaction; the overlay, the mark and
    the token adjustment must apply the same rule and not the mere fact that a prompt lists a pool index."""

    def fixture_of_it(self):
        fixture = own_fixture()
        early = fixture["turns"][0]   # main epoch 0, well before the compaction
        early["messages"] = list(early["messages"]) + [2]   # it carries the frame epoch 1 carries
        return fixture

    def test_a_request_before_the_compaction_keeps_the_recorded_history(self):
        fixture = self.fixture_of_it()
        own, cs = plan(fixture)
        own.after_case(cs[3], {"content": MINE, "eval_result": "PASS"})
        payload = replay.build_payload(cs[0], "target-model")
        pool = fixture["messages"]
        for got, idx in zip(payload["messages"], cs[0]["entry"]["messages"]):
            self.assertIs(got, pool[idx], "pool index %d substituted into a request that predates the compaction" % idx)
        self.assertFalse(own.affects(cs[0]))                # so it is not an own-summary request either
        self.assertEqual(own.prompt_delta(cs[0]), 0)
        self.assertEqual(replay.need_tokens(cs[0]), 1000)   # and its recorded count stands as the fixture has it

    def test_a_halted_compaction_does_not_skip_a_request_before_it(self):
        fixture = self.fixture_of_it()
        own, cs = plan(fixture)
        own.after_case(cs[3], {"content": "", "eval_result": "FAIL"})
        self.assertEqual(own.skip_reason(cs[0]), None)      # it never needed that summary
        self.assertEqual(own.skip_reason(cs[4]), replay.OWN_HALT_SKIP)


class Tokens(unittest.TestCase):
    def setUp(self):
        self.fixture = own_fixture()
        self.own, self.cases = plan(self.fixture)
        self.ep1 = self.cases[4]

    def apply_summary(self, summary):
        """Take `summary` as the model's answer, and return the prompt the epoch-1 request now needs."""
        self.own.after_case(self.cases[3], {"content": summary, "eval_result": "PASS"})
        self.assertEqual(list(self.own.deltas), [2])  # the one pool message the summary sits in
        return 1000 + tokens(self.own.deltas[2])      # its recorded prompt plus the adjustment

    def test_a_long_summary_pushes_a_turn_over_the_edge(self):
        self.assertEqual(replay.need_tokens(self.ep1), 1000)
        target = {"n_ctx": 1000 + replay.SKIP_RESERVE}  # exactly fits as recorded
        self.assertIsNone(replay.skip_reason(self.ep1, target))
        need = self.apply_summary(RECORDED + "\n" + "x" * int(3.5 * 500))
        self.assertGreater(need, 1000)
        self.assertEqual(replay.need_tokens(self.ep1), need)
        self.assertIn("reserve > ctx %d" % target["n_ctx"], replay.skip_reason(self.ep1, target))
        self.assertIsNone(replay.skip_reason(self.ep1, {"n_ctx": need + replay.SKIP_RESERVE}))

    def test_a_short_summary_lets_in_a_turn_the_recorded_count_skipped(self):
        target = {"n_ctx": 1000 + replay.SKIP_RESERVE - 1}  # one token too small for the recorded prompt
        self.assertIn("prompt 1000 + 4096 reserve > ctx %d" % target["n_ctx"], replay.skip_reason(self.ep1, target))
        need = self.apply_summary(RECORDED[:int(len(RECORDED) - 3.5 * 500)])
        self.assertLess(need, 1000)
        self.assertEqual(replay.need_tokens(self.ep1), need)
        self.assertIsNone(replay.skip_reason(self.ep1, target))

    def test_only_the_dependents_are_adjusted(self):
        need = self.apply_summary(RECORDED + "\n" + "x" * 3500)
        self.assertEqual(replay.need_tokens(self.cases[0]), 1000)   # epoch 0: no summary in its prompt
        self.assertEqual(replay.need_tokens(self.cases[1]), 500)    # the subagent: never carries it
        self.assertEqual(replay.need_tokens(self.cases[4]), need)

    def test_a_run_without_the_overlay_never_adjusts(self):
        tc = cases(own_fixture())[4]
        self.assertEqual(replay.need_tokens(tc), 1000)
        self.assertIsNone(tc.get("own_compaction"))

    def test_an_adjusted_prompt_is_named_as_an_estimate(self):
        """The fixture's prompt count is exact, and the skip message says so. Once --own-compaction has put the
        model's own summary in that prompt the number is a sum of an exact count and an estimate of the replacement:
        `~` in the message, because a turn pushed over the edge by a model's summary is not a turn the server would
        have refused on the recorded history."""
        need = self.apply_summary(RECORDED + "\n" + "x" * int(3.5 * 500))
        self.assertGreater(need, 1000)
        target = {"n_ctx": need - replay.SKIP_RESERVE}   # fits as recorded, and not once the summary is in
        self.assertIn("prompt ~%d + %d reserve > ctx %d" % (need, replay.SKIP_RESERVE, target["n_ctx"]),
                      replay.skip_reason(self.ep1, target))
        # a summary that replaces the recorded one with itself leaves the count exact: the mark is for the estimate,
        # not for the mode
        own, cs = plan(self.fixture)
        own.after_case(cs[3], {"content": RECORDED, "eval_result": "PASS"})
        self.assertEqual(own.prompt_delta(cs[4]), 0)
        self.assertIn("prompt 1000 + %d reserve > ctx %d" % (replay.SKIP_RESERVE, 1000 + replay.SKIP_RESERVE - 1),
                      replay.skip_reason(cs[4], {"n_ctx": 1000 + replay.SKIP_RESERVE - 1}))


class Halting(unittest.TestCase):
    def setUp(self):
        self.own, self.cases = plan(own_fixture())

    def test_a_failed_compaction_skips_the_dependents(self):
        comp = self.own.after_case(self.cases[3], {"content": "", "eval_result": "FAIL"})
        self.assertEqual(comp["halt"], replay.OWN_HALT_SKIP)
        self.assertEqual(self.own.skip_reason(self.cases[4]), "own compaction failed")
        self.assertEqual(self.own.skip_reason(self.cases[7]), None)  # the subagent: its prompt never had the summary
        self.assertEqual(self.own.skip_reason(self.cases[0]), None)  # before the compaction
        self.assertEqual(self.own.messages, {})  # and nothing at all is substituted

    def test_a_skipped_compaction_is_named_as_such(self):
        """A compaction that was never sent is named as the skip it is: 'own compaction failed' would say the
        request ran and gave a broken answer, which is a different thing to read in a report."""
        comp = self.own.after_case(self.cases[3], {"eval_result": "SKIP"})
        self.assertEqual(comp["halt"], replay.OWN_HALT_SKIP_SKIP)
        self.assertEqual(self.own.skip_reason(self.cases[4]), replay.OWN_HALT_SKIP_SKIP)

    def test_the_halt_line_names_the_count(self):
        comp = self.own.after_case(self.cases[3], {"content": "", "eval_result": "FAIL"})
        note = self.own.halt_note(comp)
        self.assertIn("--own-compaction: compaction main/c0 own compaction failed", note)
        self.assertIn("6 requests whose prompt carried its summary would also have been skipped by the mode", note)

    def test_a_compaction_refused_before_it_was_sent_halts_with_the_refusal(self):
        """The runner hands `after_case` the SKIP placeholder too, so a compaction the context check refused before
        sending reaches the plan with the reason it was refused. The dependents keep `own compaction skipped` as
        their own reason (what they lost is the summary), while the line the run prints names the prompt and the
        server's context: that is why the mode did not run, and without it a `0 of N` counts line is a fact with no
        explanation next to it."""
        skip = {"id": self.cases[3]["id"], "eval_result": "SKIP",
                "fail_reason": "prompt 236618 + 4096 reserve > ctx 100000"}
        comp = self.own.after_case(self.cases[3], skip)
        self.assertEqual(comp["halt"], replay.OWN_HALT_SKIP_SKIP)
        self.assertEqual(self.own.skip_reason(self.cases[4]), replay.OWN_HALT_SKIP_SKIP)
        self.assertEqual(self.own.messages, {})  # and still nothing at all is substituted
        note = self.own.halt_note(comp)
        self.assertIn("--own-compaction: compaction main/c0 was skipped before it was sent "
                      "(prompt 236618 + 4096 reserve > ctx 100000)", note)
        self.assertIn("6 requests whose prompt carried its summary would also have been skipped by the mode "
                      "(own compaction skipped)", note)

    def test_an_answer_with_no_text_halts(self):
        comp = self.own.after_case(self.cases[3], {"content": "", "text": "   ", "eval_result": "WARN"})
        self.assertEqual(comp["halt"], replay.OWN_HALT_SKIP)


class Rebuild(unittest.TestCase):
    def overlay(self, fixture, **stored):
        cs = cases(fixture)
        own = replay.OwnCompaction(fixture, cs, stored=stored)
        return own, replay.with_own_overlay(cs, own)

    def test_the_stored_summary_rebuilds_the_overlay(self):
        fixture = own_fixture()
        own, cs = self.overlay(fixture, R004_main_c0={"content": MINE, "eval_result": "WARN"})
        self.assertIn(MINE, texts(replay.build_payload(cs[4], "m")["messages"][-1]))
        self.assertNotIn(RECORDED, texts(replay.build_payload(cs[4], "m")["messages"][-1]))
        self.assertEqual(list(own.deltas), [2])
        self.assertIsNone(own.skip_reason(cs[4]))

    def test_a_stored_failure_halts(self):
        fixture = own_fixture()
        own, cs = self.overlay(fixture, R004_main_c0={"eval_result": "FAIL", "content": MINE})
        self.assertEqual(own.skip_reason(cs[4]), "own compaction failed")
        self.assertEqual(own.messages, {})

    def test_a_stored_error_does_not_halt(self):
        fixture = own_fixture()
        own, cs = self.overlay(fixture, R004_main_c0={"error": "connection reset"})
        self.assertIsNone(own.skip_reason(cs[4]))
        self.assertEqual(own.messages, {})

    def test_a_stored_skip_halts_as_a_skip(self):
        """The same reading from the file as from the live run: a compaction the interrupted run skipped says so,
        and the requests that would have carried its summary are named as skipped, not as failed."""
        fixture = own_fixture()
        own, cs = self.overlay(fixture, R004_main_c0={"eval_result": "SKIP",
                                                      "fail_reason": "prompt 9 + 4096 reserve > ctx 8"})
        self.assertEqual(own.skip_reason(cs[4]), replay.OWN_HALT_SKIP_SKIP)
        self.assertEqual(own.messages, {})

    def test_halted_by_names_the_dependents_of_a_resent_compaction_that_halted_them(self):
        fixture = own_fixture()
        own, cs = self.overlay(fixture)
        deps = [tc["id"] for tc in own.dependents(own.comps[0])]
        halted = {i: {"eval_result": "SKIP", "fail_reason": replay.OWN_HALT_SKIP} for i in deps}
        halted[deps[0]] = {"eval_result": "SKIP", "fail_reason": replay.OWN_HALT_SKIP_SKIP}
        halted[deps[1]] = {"eval_result": "SKIP", "fail_reason": "prompt 9 + 4096 reserve > ctx 8"}
        halted[deps[2]] = {"eval_result": "PASS", "fail_reason": ""}
        self.assertEqual(own.halted_by(halted, {"R004_main_c0"}), set(deps[3:]) | {deps[0]})
        self.assertEqual(own.halted_by(halted, set()), set())
        self.assertEqual(own.halted_by(halted, {cs[0]["id"]}), set())

    def test_halted_by_follows_a_compaction_it_reopens(self):
        fixture = own_fixture()
        for e in fixture["turns"]:
            if e.get("epoch") == 2 and e["kind"] == "turn":
                e["messages"] = [0, 1, 4]  # carries the second summary only: c0 does not reach it directly
        own, _cs = self.overlay(fixture)
        halted = {tc["id"]: {"eval_result": "SKIP", "fail_reason": replay.OWN_HALT_SKIP}
                  for tc in own.dependents(own.comps[0]) + own.dependents(own.comps[1])}
        self.assertEqual(own.halted_by(halted, {own.comps[0]["id"]}), set(halted))
        self.assertEqual(own.halted_by(halted, {own.comps[1]["id"]}), {tc["id"] for tc in own.dependents(own.comps[1])})


class RealFixture(unittest.TestCase):
    """The shipped fixture, read-only: the recorded summary is where the mode looks for it, and putting it back
    in place changes nothing at all."""

    @classmethod
    def setUpClass(cls):
        cls.fixture = replay.load_fixture(REAL_FIXTURE)
        cls.pool_before = copy.deepcopy(cls.fixture["messages"])
        cls.selected = replay.select_entries(cls.fixture, no_subagents=True)

    def test_the_recorded_summary_is_found_in_the_epoch_one_messages(self):
        comp = [(p, e) for p, e in self.selected if e["kind"] == "compaction"]
        self.assertEqual([p for p, _e in comp], [157])
        entry = comp[0][1]
        spans = replay.find_summary_spans(self.fixture["messages"], replay.recorded_summary(entry))
        self.assertEqual(len(spans), 1)
        i, part, start, end = spans[0]
        self.assertEqual(self.fixture["messages"][i]["content"][part]["text"][start:end],
                         replay.recorded_summary(entry))
        carrying = [e for p, e in self.selected if i in e["messages"]]
        self.assertEqual(len(carrying), 141)  # every epoch-1 request, and no other
        self.assertEqual({(e.get("epoch") or 0) for e in carrying}, {1})

    def test_the_recorded_summary_substituted_for_itself_builds_the_same_payloads(self):
        epoch1 = [(p, e) for p, e in self.selected if (e.get("epoch") or 0) >= 1][:5]
        plain = {p: json.dumps(replay.build_payload(replay.make_case(self.fixture, p, e), "target-model"))
                 for p, e in epoch1}
        own, cs = plan(self.fixture, no_subagents=True)
        self.assertEqual(list(own.spans), [352])
        comp = next(tc for tc in cs if tc["kind"] == "compaction")
        own.after_case(comp, {"content": replay.recorded_summary(comp["entry"]), "eval_result": "PASS"})
        self.assertEqual(own.deltas, {352: 0})
        by_id = {tc["id"]: tc for tc in cs}
        for p, e in epoch1:
            tc = by_id[replay.case_id(p, e)]
            self.assertTrue(own.affects(tc))
            self.assertEqual(json.dumps(replay.build_payload(tc, "target-model")), plain[p])

    # passes-at-base: guards that the overlay never mutates the shared message pool
    def test_the_pool_is_untouched(self):
        self.assertEqual(self.fixture["messages"], self.pool_before)


class ReportBlock(unittest.TestCase):
    def result(self, cid, verdict, own=True, **kw):
        r = {"id": cid, "eval_result": verdict, "kind": "turn", "stream": "main", "epoch": 1,
             "tokens": 10, "ttft_ms": 10, "total_ms": 20}
        if own:
            r["own_summary"] = True
        r.update(kw)
        return r

    def test_a_normal_run_shows_nothing(self):
        res = [self.result("R1", "PASS", own=False), self.result("R2", "WARN", own=False)]
        self.assertEqual(compare.own_compaction_blocks(res), [])
        self.assertIsNone(compare.own_compaction_split(res))

    def test_its_own_counts_line_and_the_paired_difference(self):
        own = [self.result("R1", "PASS", in_line=True),
               self.result("R2", "FAIL", in_line=False),
               self.result("R3", "PASS", in_line=True)]
        base = [self.result("R1", "PASS", own=False, in_line=True),
                self.result("R2", "PASS", own=False, in_line=True),
                self.result("R3", "FAIL", own=False, in_line=False)]
        blocks = compare.own_compaction_blocks(own, base)
        text = "\n".join(str(b) for b in blocks)
        self.assertIn("3 of 3 requests ran on the summary this model wrote at the compaction", text)
        self.assertIn("2 PASS \u00b7 0 WARN \u00b7 1 FAIL \u00b7 0 SKIP", text)  # its own counts line
        self.assertIn("own compaction vs teacher-forced: the difference below is over the 3 requests", text)
        self.assertIn("the baseline on the recorded one", text)
        table = [b for b in blocks if isinstance(b, compare.Table)][0]
        self.assertEqual([str(row[0]) for row in table.rows],
                         ["In line with reference models", "Not FAIL", "FAIL"])
        self.assertIn("1/3", table.markdown())

    def test_a_baseline_that_is_an_own_run_too_is_named_as_one(self):
        own = [self.result("R1", "PASS", in_line=True)]
        text = "\n".join(str(b) for b in compare.own_compaction_blocks(own, [self.result("R1", "PASS", in_line=True)]))
        self.assertIn("own compaction vs own compaction", text)
        self.assertIn("the baseline on its own summary", text)

    def test_a_failed_compaction_shows_as_a_note(self):
        own = [self.result("R1", "SKIP", fail_reason="own compaction failed"), self.result("R2", "PASS")]
        text = "\n".join(str(b) for b in compare.own_compaction_blocks(own, None))
        self.assertIn("1 request whose prompt would have carried that summary was skipped "
                      "(own compaction failed)", text)
        self.assertEqual(compare.own_compaction_split(own)["skipped_after_failure"], 1)

    def test_the_count_line_counts_only_requests_that_ran(self):
        """A request the mode skipped was never sent, so it did not run on the model's summary: the count line counts
        the ones that ran and the Note is where the skipped ones are. It used to add the skipped ones to the own
        subset, which read as `3 of 7 requests ran on the summary this model wrote` in a run where nothing ran."""
        own = [self.result("R1", "SKIP", fail_reason="own compaction failed"),
               self.result("R2", "SKIP", fail_reason="own compaction failed"),
               self.result("R3", "SKIP", fail_reason="own compaction failed")]
        every = own + [self.result("R4", "PASS", own=False), self.result("R5", "WARN", own=False),
                       self.result("R6", "FAIL", own=False), self.result("R7", "PASS", own=False)]
        text = "\n".join(str(b) for b in compare.own_compaction_blocks(own, None, all_results=every))
        self.assertIn("0 of 7 requests ran on the summary this model wrote", text)
        self.assertIn("3 requests whose prompt would have carried that summary were skipped", text)
        # a dependent the prompt estimate skipped is not counted as running either, though nothing failed
        half = [self.result("R1", "PASS"), self.result("R2", "SKIP", fail_reason="prompt ~9 + 4096 reserve > ctx 8")]
        text = "\n".join(str(b) for b in compare.own_compaction_blocks(half, None, all_results=half))
        self.assertIn("1 of 2 requests ran on the summary this model wrote", text)

    def test_the_context_checks_join_the_paired_rows_when_they_ran(self):
        own = [self.result("R1", "PASS", context={"checked": 1, "edits": 1, "edit_ok": 1, "paths": 2, "path_ok": 2})]
        base = [self.result("R1", "PASS", context={"checked": 1, "edits": 1, "edit_ok": 0, "paths": 2, "path_ok": 1})]
        table = [b for b in compare.own_compaction_blocks(own, base) if isinstance(b, compare.Table)][0]
        self.assertIn("Edits that match seen text %", "\n".join(str(row) for row in table.rows))

    def test_unpaired_requests_say_so(self):
        text = "\n".join(str(b) for b in compare.own_compaction_blocks([self.result("R9", "PASS")],
                                                                      [self.result("R1", "PASS")]))
        self.assertIn("the baseline has none of these requests", text)

    def test_pairing_is_by_request_id_not_by_order(self):
        own = [self.result("R2", "FAIL", in_line=False), self.result("R1", "PASS", in_line=True)]
        base = [self.result("R1", "PASS", in_line=True), self.result("R2", "PASS", in_line=True)]
        split = compare.own_compaction_split(own, base)
        self.assertEqual(split["requests"], 2)
        self.assertEqual(split["in_line"], {"k": 1, "n": 2, "pct": 50.0})
        self.assertEqual(split["paired_requests"], 2)
        self.assertEqual(split["paired"]["fail"], {"this_k": 1, "this_n": 2, "base_k": 0, "base_n": 2})

    def test_the_mode_that_never_ran_says_so_instead_of_pairing_zeros(self):
        """A compaction refused before it was sent leaves every marked request skipped. The counts line then names
        what stopped the mode, and the paired table is dropped: over requests both runs sent on the recorded summary
        every row would be `+0.0 pt`, which reads as "the model's own summaries are indistinguishable from the
        recording's" — the exact conclusion the mode exists to refuse, printed for a mode that never ran."""
        comp = {"id": "R157_main_c0", "kind": "compaction", "eval_result": "SKIP", "stream": "main", "epoch": 0,
                "fail_reason": "prompt 236618 + 4096 reserve > ctx 100000"}
        own = [self.result("R158_main_e1_t156", "SKIP", fail_reason="own compaction skipped"),
               self.result("R159_main_e1_t157", "SKIP", fail_reason="own compaction skipped")]
        every = [self.result("R156_main_e0_t155", "SKIP", own=False, fail_reason="prompt 235920 + 4096 > ctx"),
                 comp] + own
        base = [self.result("R158_main_e1_t156", "PASS", own=False),
                self.result("R159_main_e1_t157", "FAIL", own=False)]
        blocks = compare.own_compaction_blocks(own, base, all_results=every)
        text = "\n".join(str(b) for b in blocks)
        self.assertIn("0 of 4 requests ran on the summary this model wrote at the compaction", text)
        self.assertIn("R157_main_c0 was skipped before it was sent (prompt 236618 + 4096 reserve > ctx 100000)", text)
        self.assertIn("so the mode never ran", text)
        self.assertIn("2 requests whose prompt would have carried that summary were skipped "
                      "(own compaction skipped)", text)
        self.assertIn("the mode did not run", text)
        self.assertNotIn("own compaction vs teacher-forced", text)   # no paired table at all
        self.assertEqual([b for b in blocks if isinstance(b, compare.Table)], [])
        # a run with no baseline to be read against still explains the zero, and says nothing else
        text = "\n".join(str(b) for b in compare.own_compaction_blocks(own, None, all_results=every))
        self.assertIn("0 of 4 requests ran", text)
        self.assertIn("prompt 236618 + 4096 reserve > ctx 100000", text)
        self.assertNotIn("the mode did not run", text)               # nothing to be read as a tie with

    def test_a_compaction_that_wrote_a_summary_is_not_named_as_a_reason(self):
        """The reason the counts line gives is for a mode that did not run: a compaction that wrote a summary the
        requests after it were built on must not be named, whatever else got skipped afterwards."""
        comp = {"id": "R157_main_c0", "kind": "compaction", "eval_result": "PASS", "stream": "main", "epoch": 0,
                "content": "the model's own summary"}
        own = [self.result("R158_main_e1_t156", "PASS"),
               self.result("R159_main_e1_t157", "SKIP", fail_reason="prompt ~9 + 4096 reserve > ctx 8")]
        blocks = compare.own_compaction_blocks(own, None, all_results=[comp] + own)
        text = "\n".join(str(b) for b in blocks)
        self.assertIn("1 of 3 requests ran on the summary this model wrote", text)
        self.assertNotIn("R157_main_c0", text)
        self.assertNotIn("the mode never ran", text)

    def test_the_json_document_carries_the_flag_and_the_split(self):
        from bench import export
        results = {"R1": self.result("R1", "PASS", in_line=True), "R2": self.result("R2", "FAIL")}
        target = {"header": {"selection": {"own_compaction": True}, "model": "m", "backend": "h:1"},
                  "name": "m", "key": "k"}
        run = export.run_data(target, {"label": "m", "results": results}, interrupted=False)
        self.assertTrue(run["run"]["selection"]["own_compaction"])
        self.assertEqual(run["summary"]["own_compaction"]["requests"], 2)
        self.assertTrue(export.case_record(results["R1"])["own_summary"])
        self.assertNotIn("own_summary", export.case_record({"id": "R1", "eval_result": "PASS"}))

    def test_the_csv_column_appears_only_for_an_own_run(self):
        from bench import export
        plain = export._csv_fieldnames([{"id": "R1"}])
        own = export._csv_fieldnames([{"id": "R1"}, {"id": "R2", "own_summary": True}])
        self.assertEqual(plain, export.CASES_CSV_FIELDS)
        self.assertEqual(own, export.CASES_CSV_FIELDS + ("own_summary",))


class SkippedBeforeSending(unittest.TestCase):
    """The realistic refusal of the mode on a real server: a context window big enough for the epoch-1 turns and too
    small for the compaction that writes the summary they are built on. `conv-3` puts that window in the band
    [79,282, 240,713] (its compaction prompt is 236,618 tokens, the epoch-1 turns after it 75,186-76,787, plus the
    4,096 reserve the skip check keeps). The run must refuse the compaction, halt its dependents with it, and say the
    mode did not run — not send the dependents on the recorded summary, mark them as the model's own, and report a
    tie with the teacher-forced twin as the conclusion the mode exists to refuse.

    No request is sent here at all, which is the whole point of the test: the server is there to be refused."""

    N_CTX = 100000  # inside the band above
    TURNS = (157, 160)  # main-only positions in conv-3: the compaction and three epoch-1 turns

    @classmethod
    def setUpClass(cls):
        fixture = replay.load_fixture(REAL_FIXTURE)
        selected = replay.select_entries(fixture, no_subagents=True)
        cls.ids = [replay.case_id(p, e) for p, e in selected[cls.TURNS[0] - 1:cls.TURNS[1]]]
        comp, first, last = selected[cls.TURNS[0] - 1][1], selected[cls.TURNS[0]][1], selected[cls.TURNS[1] - 1][1]
        band = (max(first["prompt_tokens"], last["prompt_tokens"]) + replay.SKIP_RESERVE,
                comp["prompt_tokens"] + replay.SKIP_RESERVE - 1)
        assert band[0] <= cls.N_CTX <= band[1], (band, cls.N_CTX)
        assert comp["kind"] == "compaction" and (first.get("epoch") or 0) >= 1

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "run.jsonl")
        self.sent = []

    def behaviour(self, payload):
        self.sent.append(payload)
        return {"text": "should not have been sent"}

    def server(self):
        """Splash's shapes with a `--ctx`-sized window: the number that refuses the compaction is the one the server
        advertises, so the test changes the model list the mock answers with."""
        small = {"object": "list", "data": [{"id": "m", "object": "model", "created": 0, "owned_by": "splash",
                                             "max_model_len": self.N_CTX, "context_length": self.N_CTX,
                                             "reasoning": True}]}
        return mock.patch.dict(test_state.SPLASH, {"/v1/models": small})

    def run_main(self, *argv):
        out, err, code = io.StringIO(), io.StringIO(), 0
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                replay_bench.main(list(argv))
            except SystemExit as e:
                code = e.code or 0
        return out.getvalue(), err.getvalue(), code

    def run_own(self, url):
        return self.run_main("--suite", "coding", "--fixture", REAL_FIXTURE, "--endpoint", url, "--own-compaction",
                             "--no-subagents", "--turns", "%d-%d" % self.TURNS, "--report-format", "markdown",
                             "--state-file", self.path)

    def records(self):
        with open(self.path, encoding="utf-8") as f:
            return [json.loads(x) for x in f if x.strip()]

    def results(self):
        return {r["id"]: r for r in self.records() if r["type"] == "result"}

    def only_the_warmup_was_sent(self):
        """The run may warm the model up; nothing of the fixture may be sent."""
        self.assertEqual([p.get("max_tokens") for p in self.sent], [256],
                         "requests sent: %d, first: %s" % (len(self.sent), str(self.sent[:1])[:200]))

    @staticmethod
    def skip_reasons(results):
        """(id, reason) of every SKIPped request, the file's order."""
        return [(r["id"], r.get("fail_reason")) for r in results.values() if r.get("eval_result") == "SKIP"]

    def test_a_compaction_the_context_refuses_halts_every_dependent_on_the_live_run(self):
        with SplashLike(self.behaviour) as srv, self.server():
            out, err, code = self.run_own(srv.url)
        self.assertEqual(code, 0, err)
        self.only_the_warmup_was_sent()  # no compaction, no epoch-1 request sent
        results = self.results()
        self.assertEqual(sorted(results), sorted(self.ids), list(results))
        comp = [r for r in results.values() if r["kind"] == "compaction"]
        self.assertEqual(len(comp), 1)
        self.assertEqual(comp[0]["eval_result"], "SKIP")
        self.assertIn("prompt 236618 + 4096 reserve > ctx %d" % self.N_CTX, comp[0]["fail_reason"])
        deps = sorted((r for r in results.values() if r.get("own_summary")), key=lambda r: r["id"])
        self.assertEqual([r["id"] for r in deps], sorted(self.ids[1:]), self.ids)
        self.assertEqual([r["eval_result"] for r in deps], ["SKIP"] * len(deps))
        self.assertEqual({r["fail_reason"] for r in deps}, {replay.OWN_HALT_SKIP_SKIP})
        # the reason the mode did not run, at the line where the compaction was refused
        self.assertIn("--own-compaction: compaction main/c0 was skipped before it was sent "
                      "(prompt 236618 + 4096 reserve > ctx %d)" % self.N_CTX, err)
        # and in the report: nothing ran, and the count line says why instead of leaving 0 to be read as a tie
        self.assertIn("### Own compaction", out)
        self.assertIn("0 of %d requests ran on the summary this model wrote at the compaction" % len(self.ids), out)
        self.assertIn("prompt 236618 + 4096 reserve > ctx %d" % self.N_CTX, out)
        self.assertIn("so the mode never ran", out)

    def test_resuming_the_same_file_skips_the_same_requests_for_the_same_reason(self):
        """The stored path must not be nicer than the live one: with the epoch-1 rows deleted, `--resume` rebuilds the
        halt from the compaction the file holds and SKIPs exactly the requests the live run SKIPped, naming the same
        reason. A resume that sent them on the recorded summary instead would be the same lie with the file as proof."""
        with SplashLike(self.behaviour) as srv, self.server():
            _out, err, code = self.run_own(srv.url)
            self.assertEqual(code, 0, err)
            self.only_the_warmup_was_sent()
            live = self.results()
            self.assertTrue(any(r.get("own_summary") for r in live.values()))
            epoch1 = [i for i, r in live.items() if r.get("own_summary")]
            kept = [r for r in self.records() if r["type"] != "result" or r["id"] not in epoch1]
            with open(self.path, "w", encoding="utf-8") as f:
                for r in kept:
                    f.write(json.dumps(r) + "\n")
            self.sent.clear()
            out, _err2, code2 = self.run_main("--resume", self.path, "--endpoint", srv.url)
        self.assertEqual(code2, 0, _err2)
        self.only_the_warmup_was_sent()
        results = self.results()
        self.assertEqual(sorted(results), sorted(self.ids), list(results))
        self.assertEqual(self.skip_reasons(results), self.skip_reasons(live))
        self.assertIn("0 of %d requests ran on the summary this model wrote at the compaction" % len(self.ids), out)


class Naming(unittest.TestCase):
    def test_the_state_name_gains_owncomp_and_nothing_else_moves(self):
        target = {"kind": "splash", "version": "1a2b3c"}
        plain = state.default_path("/tmp", target, "m", "coding")
        self.assertEqual(plain, state.default_path("/tmp", target, "m", "coding", own_compaction=False))
        self.assertNotIn("_owncomp", plain)
        own = state.default_path("/tmp", target, "m", "coding", own_compaction=True)
        self.assertIn("_owncomp", own)
        self.assertEqual(own.replace("_owncomp", ""), plain)  # everything else is placed as it was
        note_plain = state.default_path("/tmp", target, "m", "coding", note="MTP")
        note_own = state.default_path("/tmp", target, "m", "coding", note="MTP", own_compaction=True)
        self.assertEqual(note_own, note_plain.replace("_mtp_", "_owncomp_mtp_"))

    def test_the_selection_line_names_it(self):
        from bench import results as R
        self.assertEqual(R.selection_text({"own_compaction": True}), "own compaction summary")
        self.assertEqual(R.selection_text({"turns": [1, 5], "own_compaction": True}),
                         "requests 1-5, own compaction summary")

    def test_runs_of_one_model_are_named_apart(self):
        entries = compare.run_labels([compare.entry("h:1", "m", {}), compare.entry("h:1", "m", {},
                                                  own_compaction=True)])
        self.assertEqual([e["label"] for e in entries], ["m \u00b7 recorded summary", "m \u00b7 own compaction"])

    # passes-at-base: guards that the labels of ordinary runs do not change
    def test_labels_without_the_flag_are_as_they_were(self):
        entries = compare.run_labels([compare.entry("h:1", "m", {}), compare.entry("h:1", "m", {})])
        self.assertEqual([e["label"] for e in entries], ["m", "m #2"])


def body_text(payload):
    """All the text a request body carries: what to search for a summary, since a JSON dump escapes its newlines."""
    out = []
    for msg in payload.get("messages") or []:
        content = msg.get("content")
        if isinstance(content, str):
            out.append(content)
        elif isinstance(content, list):
            out.extend(part.get("text", "") for part in content if isinstance(part, dict))
    return "\n".join(out)


class CommandLine(unittest.TestCase):
    """One in-process run through the real CLI: header, state name, results, report; and the refusals."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.fixture = write_fixture(own_fixture(n_epoch2=0), self.tmp.name)
        self.path = os.path.join(self.tmp.name, "run.jsonl")
        self.sent = []

    def behaviour(self, payload):
        self.sent.append(payload)
        if payload.get("max_tokens") == 256:
            return {"text": "warmup"}
        if payload.get("tool_choice") == "none":
            return {"text": MINE}
        return {"text": "", "calls": [("bash", '{"x":1}')]}

    def run_main(self, *argv):
        out, err, code = io.StringIO(), io.StringIO(), 0
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                replay_bench.main(list(argv))
            except SystemExit as e:
                code = e.code or 0
        return out.getvalue(), err.getvalue(), code

    def records(self):
        with open(self.path, encoding="utf-8") as f:
            return [json.loads(x) for x in f if x.strip()]

    def test_a_run_carries_the_flag_the_marked_results_and_the_block(self):
        with SplashLike(self.behaviour) as srv:
            out, err, code = self.run_main("--suite", "coding", "--fixture", self.fixture, "--endpoint", srv.url,
                                           "--own-compaction", "--turns", "1-7", "--report-format", "markdown",
                                           "--state-file", self.path)
        self.assertEqual(code, 0, err)
        records = self.records()
        self.assertTrue(records[0]["selection"]["own_compaction"])
        self.assertIn("--own-compaction", records[0]["argv"])
        results = {r["id"]: r for r in records if r["type"] == "result"}
        self.assertEqual(sorted(results), ["R001_main_e0_t000", "R002_S1_t000", "R003_main_e0_t001",
                                           "R004_main_c0", "R005_main_e1_t000", "R006_main_e1_t001",
                                           "R007_main_e1_t002"], list(results))
        self.assertNotEqual(results["R004_main_c0"]["eval_result"], "FAIL")  # else the epoch-1 turns would be SKIPped
        self.assertEqual([results[c]["eval_result"] for c in ("R005_main_e1_t000", "R006_main_e1_t001",
                                                               "R007_main_e1_t002")],
                         ["PASS", "PASS", "PASS"])
        for cid in ("R005_main_e1_t000", "R006_main_e1_t001", "R007_main_e1_t002"):
            self.assertTrue(results[cid].get("own_summary"), cid)
        for cid in ("R001_main_e0_t000", "R002_S1_t000", "R003_main_e0_t001", "R004_main_c0"):
            self.assertIsNone(results[cid].get("own_summary"), cid)
        self.assertIn("### Own compaction", out)
        self.assertIn("3 of 7 requests ran on the summary this model wrote at the compaction", out)
        self.assertIn("own compaction summary", out)  # the Run section's Selection line
        self.assertIn("3 PASS \u00b7", out)
        # the model's own summary, not the recorded one, is in the body of the request that followed
        compaction_request = next(p for p in self.sent if p.get("tool_choice") == "none")
        body = body_text(self.sent[self.sent.index(compaction_request) + 1])
        self.assertIn(MINE, body)
        self.assertNotIn(RECORDED, body)
        # the same fixture and the same selection without the flag: that request carries the recorded summary
        self.sent.clear()
        plain = os.path.join(self.tmp.name, "plain.jsonl")
        with SplashLike(self.behaviour) as srv2:
            _out, err2, code2 = self.run_main("--suite", "coding", "--fixture", self.fixture, "--endpoint", srv2.url,
                                              "--turns", "1-7", "--report-format", "markdown", "--state-file", plain)
        self.assertEqual(code2, 0, err2)
        plain_compaction = next(p for p in self.sent if p.get("tool_choice") == "none")
        plain_body = body_text(self.sent[self.sent.index(plain_compaction) + 1])
        self.assertIn(RECORDED, plain_body)
        self.assertNotIn(MINE, plain_body)

    def test_the_default_state_name_gets_owncomp(self):
        states = os.path.join(self.tmp.name, "states")
        os.makedirs(states)
        with SplashLike(self.behaviour) as srv:
            with mock.patch.object(replay_bench, "STATES_DIR", states):
                out, err, code = self.run_main("--suite", "coding", "--fixture", self.fixture, "--endpoint", srv.url,
                                               "--own-compaction", "--turns", "1-5", "--report-format", "markdown")
                self.assertEqual(code, 0, err)
        names = os.listdir(states)
        self.assertEqual(len(names), 1, names)
        self.assertIn("_owncomp", names[0])

    def test_each_pass_keeps_the_summary_it_wrote_to_itself(self):  # passes-at-base: guard, no overlay is shared
        written = []

        def per_pass(payload):
            if payload.get("tool_choice") == "none":  # the model writes a different summary at each pass
                written.append(filler("Pass%d" % (len(written) + 1), 100))
                self.sent.append(payload)
                return {"text": written[-1]}
            return self.behaviour(payload)

        with SplashLike(per_pass) as srv:
            _out, err, code = self.run_main("--suite", "coding", "--fixture", self.fixture, "--endpoint", srv.url,
                                            "--own-compaction", "--turns", "1-7", "--repeat", "2",
                                            "--state-file", self.path)
        self.assertEqual(code, 0, err)
        self.assertEqual(len(written), 2, "one compaction per pass")
        starts = [i for i, p in enumerate(self.sent) if p.get("tool_choice") == "none"]
        self.assertEqual(len(starts), 2, starts)
        for n, start in enumerate(starts):
            epoch1 = [body_text(p) for p in self.sent[start + 1:start + 4]]  # the compaction's three dependents
            mine, other = written[n], written[1 - n]
            self.assertEqual(len(epoch1), 3, "pass %d sent all its epoch-1 requests" % (n + 1))
            for body in epoch1:
                self.assertIn(mine, body, "pass %d" % (n + 1))
                self.assertNotIn(other, body, "pass %d" % (n + 1))
                self.assertNotIn(RECORDED, body)

    def test_a_case_suite_refuses_the_flag(self):
        with SplashLike(self.behaviour) as srv:
            _out, err, code = self.run_main("--suite", "smoke", "--endpoint", srv.url, "--own-compaction")
        self.assertEqual(code, 2)
        self.assertIn("--own-compaction", err)
        self.assertIn("replay suite", err)

    def test_a_selection_without_a_compaction_is_a_clear_error(self):
        with SplashLike(self.behaviour) as srv:
            _out, err, code = self.run_main("--suite", "coding", "--fixture", self.fixture, "--endpoint", srv.url,
                                            "--own-compaction", "--turns", "1-3", "--no-save-state")
        self.assertEqual(code, 2, _out)
        self.assertIn("this selection holds none", err)

    def test_dry_run_validates_without_a_server(self):
        out, err, code = self.run_main("--suite", "coding", "--fixture", self.fixture, "--own-compaction",
                                       "--turns", "1-5", "--dry-run", "--no-mdcat")
        self.assertEqual(code, 0, err)
        self.assertIn("R004_main_c0", out)
        _out, err, code = self.run_main("--suite", "coding", "--fixture", self.fixture, "--own-compaction",
                                        "--turns", "1-4", "--dry-run")
        self.assertEqual(code, 2)
        self.assertIn("nothing follows compaction main/c0", err)

    def test_resume_rejects_the_mode_it_was_not_recorded_with(self):
        with SplashLike(self.behaviour) as srv:
            _out, err, code = self.run_main("--suite", "coding", "--fixture", self.fixture, "--endpoint", srv.url,
                                            "--turns", "1-5", "--state-file", self.path)
            self.assertEqual(code, 0, err)
            _out, err, code = self.run_main("--resume", self.path, "--endpoint", srv.url, "--own-compaction")
        self.assertEqual(code, 2)
        self.assertIn("--own-compaction", err)
        self.assertIn("differ from the recorded run", err)

    def test_resume_of_an_own_run_keeps_the_overlay(self):
        with SplashLike(self.behaviour) as srv:
            _out, err, code = self.run_main("--suite", "coding", "--fixture", self.fixture, "--endpoint", srv.url,
                                            "--own-compaction", "--turns", "1-7", "--state-file", self.path)
            self.assertEqual(code, 0, err)
            # a file with the epoch-1 turns missing: their bodies must be rebuilt from the stored summary
            records = self.records()
            epoch1 = [r["id"] for r in records if r["type"] == "result" and "_e1_" in r["id"]]
            self.assertTrue(epoch1, records)
            kept = [r for r in records if r["type"] != "result" or r["id"] not in epoch1]
            with open(self.path, "w", encoding="utf-8") as f:
                for r in kept:
                    f.write(json.dumps(r) + "\n")
            before = len(self.sent)
            _out, err, code = self.run_main("--resume", self.path, "--endpoint", srv.url)
            self.assertEqual(code, 0, err)
            sent = self.sent[before:]
            self.assertTrue(sent, "resume sent nothing")
            last = body_text(sent[-1])
            self.assertIn(MINE, last)
            self.assertNotIn(RECORDED, last)
            after = [r for r in self.records() if r.get("type") == "result" and r["id"] in epoch1]
            self.assertEqual(len(after), len(epoch1))
            self.assertTrue(all(r.get("own_summary") for r in after))

    def test_resume_after_errored_compaction_re_decides_and_runs_epoch1(self):
        real_send = runner.send_progress

        def drop_compaction(endpoint_url, payload, *args, **kwargs):
            if payload.get("tool_choice") == "none" and payload.get("max_tokens") != 256:
                self.sent.append(payload)
                return transport._error("server: stream ended without finish_reason", "server")
            return real_send(endpoint_url, payload, *args, **kwargs)

        epoch1 = ("R005_main_e1_t000", "R006_main_e1_t001", "R007_main_e1_t002")
        with SplashLike(self.behaviour) as srv:
            with mock.patch.object(runner, "send_progress", drop_compaction):
                _out, err, code = self.run_main("--suite", "coding", "--fixture", self.fixture, "--endpoint", srv.url,
                                                "--own-compaction", "--turns", "1-7", "--state-file", self.path)
            self.assertEqual(code, 0, err)
            by_id = {r["id"]: r for r in self.records() if r.get("type") == "result"}
            self.assertEqual(by_id["R004_main_c0"]["eval_result"], "FAIL")
            self.assertIn("error", by_id["R004_main_c0"])
            for cid in epoch1:
                self.assertEqual(by_id[cid]["eval_result"], "SKIP", cid)
                self.assertEqual(by_id[cid]["fail_reason"], replay.OWN_HALT_SKIP, cid)
                self.assertNotIn("error", by_id[cid], cid)
            before = len(self.sent)
            out, err, code = self.run_main("--resume", self.path, "--endpoint", srv.url, "--report-format", "markdown")
            self.assertEqual(code, 0, err)
            sent = self.sent[before:]
            # warmup + compaction + 3 epoch-1 turns
            self.assertEqual(len(sent), 5, len(sent))
            self.assertIn("3 of 7 cases done, 4 to run", err)
            last = body_text(sent[-1])
            self.assertIn(MINE, last)
            self.assertNotIn(RECORDED, last)
            self.assertIn("3 of 7 requests ran on the summary this model wrote at the compaction", out)
            by_id = {r["id"]: r for r in self.records() if r.get("type") == "result"}
            self.assertNotEqual(by_id["R004_main_c0"]["eval_result"], "FAIL")
            for cid in epoch1:
                self.assertEqual(by_id[cid]["eval_result"], "PASS", cid)
                self.assertTrue(by_id[cid].get("own_summary"), cid)

    def test_resume_after_errored_first_compaction_of_two_continues_through_the_second(self):
        """The second compaction's prompt carries the first one's summary, so it is halted with the first and
        re-sent with it: its old SKIP row must not halt the overlay it is re-decided in, and what it halted is
        re-sent too, whether the requests after it carry the first summary as well or only the second."""
        fixture = own_fixture()
        for e in fixture["turns"]:
            if e.get("epoch") == 2 and e["kind"] == "turn":
                e["messages"] = [0, 1, 4]  # the history after the second compaction holds its summary only
        self.fixture = write_fixture(fixture, self.tmp.name)
        real_send = runner.send_progress
        dropped = []

        def drop_first_compaction(endpoint_url, payload, *args, **kwargs):
            if payload.get("tool_choice") == "none" and payload.get("max_tokens") != 256 and not dropped:
                dropped.append(payload)
                return transport._error("server: stream ended without finish_reason", "server")
            return real_send(endpoint_url, payload, *args, **kwargs)

        with SplashLike(self.behaviour) as srv:
            with mock.patch.object(runner, "send_progress", drop_first_compaction):
                _out, err, code = self.run_main("--suite", "coding", "--fixture", self.fixture, "--endpoint", srv.url,
                                                "--own-compaction", "--state-file", self.path)
            self.assertEqual(code, 0, err)
            out, err, code = self.run_main("--resume", self.path, "--endpoint", srv.url, "--report-format", "markdown")
        self.assertEqual(code, 0, err)
        self.assertNotIn("own compaction skipped", err)
        by_id = {r["id"]: r for r in self.records() if r.get("type") == "result"}
        later = [r for i, r in by_id.items() if i != "R004_main_c0" and r.get("kind") == "compaction"
                 or "_e2_" in i]
        self.assertEqual(len(later), 3, by_id)
        for r in later:
            self.assertEqual(r["eval_result"], "PASS", r["id"])
            self.assertTrue(r.get("own_summary") or r.get("kind") == "compaction", r["id"])
        self.assertIn("6 of 11 requests ran on the summary this model wrote", out)
        self.assertNotIn("never ran", out)

    def test_resume_after_stored_fail_or_skip_compaction_stays_halted(self):
        with SplashLike(self.behaviour) as srv:
            _out, err, code = self.run_main("--suite", "coding", "--fixture", self.fixture, "--endpoint", srv.url,
                                            "--own-compaction", "--turns", "1-7", "--state-file", self.path)
            self.assertEqual(code, 0, err)
            base_records = self.records()
            for verdict, expected_reason in (("FAIL", replay.OWN_HALT_SKIP), ("SKIP", replay.OWN_HALT_SKIP_SKIP)):
                path = os.path.join(self.tmp.name, "resume_%s.jsonl" % verdict.lower())
                rewritten = []
                for r in base_records:
                    if r.get("type") == "result" and "_e1_" in r["id"]:
                        continue
                    if r.get("type") == "result" and r["id"] == "R004_main_c0":
                        rewritten.append(dict(r, eval_result=verdict, content="",
                                              fail_reason="bad summary" if verdict == "FAIL"
                                              else "prompt 9000 + 4096 reserve > ctx 8192"))
                        continue
                    rewritten.append(r)
                with open(path, "w", encoding="utf-8") as f:
                    for r in rewritten:
                        f.write(json.dumps(r) + "\n")
                before = len(self.sent)
                _out, err, code = self.run_main("--resume", path, "--endpoint", srv.url, "--report-format", "markdown")
                self.assertEqual(code, 0, err)
                # only warmup (or nothing): neither compaction nor epoch-1 turns may be sent
                non_warmup = [p for p in self.sent[before:] if p.get("max_tokens") != 256]
                self.assertEqual(non_warmup, [], verdict)
                with open(path, encoding="utf-8") as f:
                    by_id = {r["id"]: r for r in (json.loads(x) for x in f if x.strip()) if r.get("type") == "result"}
                for cid in ("R005_main_e1_t000", "R006_main_e1_t001", "R007_main_e1_t002"):
                    self.assertEqual(by_id[cid]["eval_result"], "SKIP", (verdict, cid))
                    self.assertEqual(by_id[cid]["fail_reason"], expected_reason, (verdict, cid))

    def test_cli_paired_refusal_when_own_mode_never_ran(self):
        plain = os.path.join(self.tmp.name, "plain.jsonl")
        dead = os.path.join(self.tmp.name, "dead.jsonl")

        def fail_compaction(payload):
            self.sent.append(payload)
            if payload.get("max_tokens") == 256:
                return {"text": "warmup"}
            if payload.get("tool_choice") == "none":
                return {"text": ""}  # empty compaction -> FAIL -> dependents halted
            return {"text": "", "calls": [("bash", '{"x":1}')]}

        with SplashLike(self.behaviour) as srv_plain:
            _out, err, code = self.run_main("--suite", "coding", "--fixture", self.fixture, "--endpoint", srv_plain.url,
                                            "--turns", "1-7", "--report-format", "markdown", "--state-file", plain)
            self.assertEqual(code, 0, err)
        with SplashLike(fail_compaction) as srv_dead:
            _out, err, code = self.run_main("--suite", "coding", "--fixture", self.fixture, "--endpoint", srv_dead.url,
                                            "--own-compaction", "--turns", "1-7", "--report-format", "markdown",
                                            "--state-file", dead)
            self.assertEqual(code, 0, err)
        out, err, code = self.run_main("--state", dead, "--compare-state", plain, "--report-format", "markdown")
        self.assertEqual(code, 0, err)
        self.assertIn("0 of 7 requests ran on the summary this model wrote at the compaction", out)
        self.assertIn("the mode did not run", out)
        self.assertNotIn("| Own epoch |", out)

    def test_passing_compaction_with_no_ran_dependents_names_no_false_cause(self):
        every = [
            {"id": "R004_main_c0", "kind": "compaction", "eval_result": "PASS", "content": MINE},
            {"id": "R005_main_e1_t000", "kind": "turn", "eval_result": "SKIP", "own_summary": True,
             "fail_reason": replay.OWN_HALT_SKIP},
        ]
        blocks = compare.own_compaction_blocks(every, all_results=every)
        head = str(blocks[0])
        self.assertIn("the mode produced no request of its own", head)
        self.assertNotIn("own compaction failed", head)
