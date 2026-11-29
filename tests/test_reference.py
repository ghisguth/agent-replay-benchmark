"""--reference: one answer against another (identical, other arguments, other order, text, intent), the verdicts that
follow, and the agreement numbers. Canned results, no server.

    python3 -m unittest tests.test_reference
"""

import json
import os
import sys
import tempfile
import types
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import isolation  # noqa: F401 imported for its side effect (test isolation)

from bench import (
    compare,
    report,
    state,
)
from bench import reference as ref
from bench.cases import grading, vocabulary
from bench.utils import UserError


def call(name, **args):
    return {"id": "c", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def res(calls=(), content="", verdict="PASS", reason="", tokens=10, kind="turn"):
    return {"id": "x", "kind": kind, "content": content, "tool_calls": list(calls), "eval_result": verdict,
            "fail_reason": reason, "tokens": tokens}


class Difference(unittest.TestCase):
    def d(self, a, b, match="calls"):
        """The reason `a` is not the same as `b` under `match` (`calls` default), or None; the note kind is checked in
        RefDiffKinds."""
        diff = ref.difference(a, b, match)
        return diff.text if diff is not None else None

    def test_identical(self):
        a = res([call("bash", command="ls"), call("read", path="a")])
        self.assertIsNone(self.d(a, dict(a)))

    def test_same_tools_other_args(self):
        why = self.d(res([call("bash", command="ls")]), res([call("bash", command="pwd")]))
        self.assertEqual(why, "call 1 bash: command differs")

    def test_key_order_and_whitespace_of_the_json_do_not_count(self):
        a = res([{"function": {"name": "edit", "arguments": '{"path": "a", "x": 1}'}}])
        b = res([{"function": {"name": "edit", "arguments": '{"x":1,"path":"a"}'}}])
        self.assertIsNone(self.d(a, b))

    def test_other_order(self):
        a = res([call("read", path="a"), call("bash", command="ls")])
        b = res([call("bash", command="ls"), call("read", path="a")])
        self.assertEqual(self.d(a, b), "call 1: read, reference bash")

    def test_extra_call(self):
        a = res([call("read", path="a"), call("read", path="b"), call("read", path="c")])
        b = res([call("read", path="a"), call("read", path="b")])
        self.assertEqual(self.d(a, b), "3 calls vs 2")

    def test_text_same_different_and_whitespace(self):
        self.assertIsNone(self.d(res(content="done"), res(content="done")))
        self.assertIsNone(self.d(res(content="a  b\n c"), res(content="a b c")))
        self.assertEqual(self.d(res(content="done"), res(content="finished")), "text differs")
        self.assertEqual(self.d(res(content="a  b"), res(content="a b"), "exact"), "text differs")
        self.assertIsNone(self.d(res(content=" a b\n"), res(content="a b"), "exact"))

    def test_text_against_a_call(self):
        self.assertEqual(self.d(res(content="done"), res([call("bash", command="ls")])), "reference: bash, this: text")
        self.assertEqual(self.d(res([call("bash", command="ls")]), res(content="done")), "reference: text, this: bash")

    def test_intent_counts_only_for_exact(self):
        a, b = res([call("bash", command="ls", i="list files")]), res([call("bash", command="ls", i="look around")])
        self.assertIsNone(self.d(a, b, "calls"))
        self.assertEqual(self.d(a, b, "exact"), "call 1 bash: i differs")

    def test_exact_compares_the_text_before_the_calls(self):
        a = res([call("bash", command="ls")], content="Let me look.")
        b = res([call("bash", command="ls")], content="I will look.")
        self.assertIsNone(self.d(a, b, "calls"))
        self.assertEqual(self.d(a, b, "exact"), "text before the calls differs")


class RefDiffKinds(unittest.TestCase):
    """The kind each difference carries (`Diff.kind`), so the "Anomalies by kind" detail table groups ref_diff notes
    without parsing the reason text."""

    def kind(self, a, b, match="calls"):
        diff = ref.difference(a, b, match)
        self.assertIsNotNone(diff, (a, b, match))
        return diff.kind

    def test_kind_of_each_difference(self):
        cases = [
            (res(content="done"), res(content="finished"), "calls", "text differs"),
            (res(content="done"), res([call("bash", command="ls")]), "calls", "text answer vs tool calls"),
            (res([call("read", path="a")]), res([call("bash", command="ls")]), "calls", "other tool"),
            (res([call("bash", command="ls")]), res([call("bash", command="pwd")]), "calls", "bash command differs"),
            (res([call("bash", command="ls", cwd="/x")]), res([call("bash", command="pwd", cwd="/y")]), "calls",
             "bash command, cwd differ"),
            (res([{"function": {"name": "bash", "arguments": "ls -la"}}]),
             res([{"function": {"name": "bash", "arguments": "ls"}}]), "calls", "bash arguments differ"),
            (res([call("read", path="a"), call("read", path="b")]), res([call("read", path="a")]), "calls",
             "different number of calls"),
            (res([call("bash", command="ls")], content="Let me look."),
             res([call("bash", command="ls")], content="I will look."), "exact", "text differs before the calls"),
            (res([call("bash", command="ls", i="here")]), res([call("bash", command="ls", i="there")]), "exact",
             "bash i differs"),
        ]
        for a, b, match, expected in cases:
            self.assertEqual(self.kind(a, b, match), expected, expected)

    def test_targets_kinds(self):
        self.assertEqual(ref.targets_difference(res([call("read", path="a")]), res([call("read", path="b")])).kind,
                         "other file")
        self.assertEqual(ref.targets_difference(res([call("find", path="a")]), res([call("find", path="b")])).kind,
                         "other path")
        self.assertEqual(ref.targets_difference(res([call("bash", command="ls")]),
                                                res([call("bash", command="pwd")])).kind, "other programs")

    def test_the_ref_diff_note_carries_its_kind(self):
        out = ref.judge(res([call("read", path="a")]), res([call("read", path="b")]), "targets", "REF")
        self.assertEqual(out["eval_result"], "WARN")
        self.assertEqual(out["notes"][0], grading.make_note("ref_diff", "call 1 read: other file (a vs b)",
                                                          items=["other file"]))
        out = ref.judge(res([call("bash", command="ls")]), res(content="done"), "step", "REF")
        self.assertEqual(out["notes"][0]["items"], ["other first step"])

    def test_a_match_keeps_no_ref_diff_note(self):
        a, b = res([call("bash", command="ls")]), res([call("bash", command="ls")])
        out = ref.judge(a, b, "calls", "REF")
        self.assertEqual((out["eval_result"], out["notes"]), ("PASS", []))


class Targets(unittest.TestCase):
    def d(self, a, b):
        diff = ref.targets_difference(a, b)
        return diff.text if diff is not None else None

    def test_read_line_ranges_and_whitespace_are_ignored(self):
        a, b = res([call("read", path="a.cs:10-20")]), res([call("read", path=" a.cs ")])
        self.assertIsNone(self.d(a, b))
        self.assertIsNone(self.d(res([call("edit", path="a.cs:5", old="x")]), res([call("edit", path="a.cs", old="y")])))

    def test_other_file(self):
        self.assertEqual(self.d(res([call("read", path="a.cs"), call("read", path="a.cs")]),
                                res([call("read", path="a.cs"), call("read", path="b.cs")])),
                         "call 2 read: other file (a.cs vs b.cs)")

    def test_bash_program_sets(self):
        same = lambda x, y: self.assertIsNone(self.d(res([call("bash", command=x)]), res([call("bash", command=y)])))
        same("ls -la src | grep cs", "grep -r x . | ls")
        same("cd a && make; make", "cd b || make")
        why = self.d(res([call("bash", command="grep x . | ls")]), res([call("bash", command="cat f")]))
        self.assertEqual(why, "call 1 bash: other programs (grep, ls vs cat)")

    def test_path_tools_and_other_tools(self):
        self.assertIsNone(self.d(res([call("grep", pattern="a", path="src")]), res([call("grep", pattern="b", path="src")])))
        self.assertIsNone(self.d(res([call("grep", pattern="a")]), res([call("grep", pattern="b")])))
        self.assertEqual(self.d(res([call("find", path="a")]), res([call("find", path="b")])), "call 1 find: other path (a vs b)")
        self.assertIsNone(self.d(res([call("todo", ops=[1])]), res([call("todo", ops=[2])])))

    def test_extra_call_order_and_text(self):
        a, b = res([call("read", path="a"), call("read", path="b")]), res([call("read", path="a")])
        self.assertEqual(self.d(a, b), "2 calls vs 1")
        self.assertEqual(self.d(res([call("read", path="a"), call("bash", command="ls")]),
                                res([call("bash", command="ls"), call("read", path="a")])), "call 1: read, reference bash")
        self.assertIsNone(self.d(res(content="a  b"), res(content="a b")))
        self.assertEqual(self.d(res(content="a"), res(content="b")), "text differs")
        self.assertEqual(self.d(res(content="a"), res([call("read", path="a")])), "reference: read, this: text")

    def test_judge_wording_and_verdicts(self):
        j = lambda a, b: ref.judge(a, b, "targets", "REF")
        out = j(res([call("bash", command="ls x")]), res([call("bash", command="ls y")]))
        self.assertEqual((out["eval_result"], out["fail_reason"].startswith("same targets")), ("PASS", True))
        self.assertTrue(out["ref"]["targets"] and not out["ref"]["calls"])
        out = j(res([call("read", path="a")]), res([call("read", path="b")]))
        self.assertEqual((out["eval_result"], out["fail_reason"]), ("WARN", "call 1 read: other file (a vs b)"))

    def test_the_cli_choice_is_between_step_and_calls(self):
        self.assertEqual(ref.MATCHES, ("step", "targets", "calls", "exact"))
        import replay_bench
        with self.assertRaises(SystemExit):
            replay_bench.main(["--state", "x", "--reference", "y", "--match", "bogus"])


class PerTool(unittest.TestCase):
    def test_strings(self):
        pairs = ([("read", "a", "a")] * 8 + [("read", "a", "b")] * 4 + [("bash", "ls", "ls")] * 8
                 + [("bash", "ls", "cat")] * 19 + [("write", "a", "b")] * 13)
        judged = [ref.judge(res([call(n, **({"command": x} if n == "bash" else {"path": x}))]),
                            res([call(n, **({"command": y} if n == "bash" else {"path": y}))]), "targets", "R")
                  for n, x, y in pairs]
        judged.append(ref.judge(res(content="done"), res(content="done"), "targets", "R"))
        st = ref.stats(judged)
        self.assertEqual(ref.by_tool_text(st["targets_by_tool"]), "bash 8/27 · write 0/13 · read 8/12 · <text> 1/1")
        self.assertEqual(ref.by_tool_text(st["calls_by_tool"]), "bash 8/27 · write 0/13 · read 8/12 · <text> 1/1")
        self.assertEqual(ref.by_tool_text([]), ref.F.DASH)
        many = [("t%d" % i, 1, 2) for i in range(8)]
        self.assertTrue(ref.by_tool_text(many).endswith("+2 more"))
        self.assertIn("same targets", ref.line(st))


class Judge(unittest.TestCase):
    def j(self, a, b, match="calls"):
        return ref.judge(a, b, match, "REF")

    def test_same_calls_pass(self):
        a = res([call("bash", command="ls")], reason="same as recorded: bash")
        out = self.j(a, dict(a))
        self.assertEqual(out["eval_result"], "PASS")
        self.assertTrue(out["ref"]["calls"] and out["ref"]["step"] and out["ref"]["tools"])
        self.assertEqual(out["ref"]["match"], "calls")
        self.assertEqual(out["ref"]["sim"], 1.0)
        self.assertEqual(a["eval_result"], "PASS")  # a copy: the stored result is not changed

    def test_other_args_warn_with_the_difference(self):
        out = self.j(res([call("bash", command="ls")]), res([call("bash", command="pwd")]))
        self.assertEqual((out["eval_result"], out["fail_reason"]), ("WARN", "call 1 bash: command differs"))
        self.assertTrue(out["ref"]["tools"] and not out["ref"]["calls"])
        self.assertTrue(0 < out["ref"]["sim"] < 1)

    def test_exact_match_also_checks_the_intent_argument(self):
        a = res([call("todo", todos=[{"id": "1"}], i="plan the tests")], reason="same as recorded: todo")
        b = res([call("todo", todos=[{"id": "1"}], i="write the tests")])
        self.assertEqual(self.j(a, b, "calls")["eval_result"], "PASS")  # the intent is not part of `calls`
        out = self.j(a, b, "exact")
        self.assertEqual((out["eval_result"], out["fail_reason"]), ("WARN", "call 1 todo: i differs"))
        self.assertEqual(out["notes"][0]["code"], "ref_diff")
        self.assertEqual(out["notes"][0]["items"], ["todo i differs"])
        self.assertTrue(out["ref"]["calls"] and not out["ref"]["text"])

    def test_step_match_compares_the_first_action_category(self):
        a, b = res([call("read", path="a")]), res([call("grep", pattern="x")])
        self.assertEqual(self.j(a, b, "step")["eval_result"], "PASS")  # both look
        out = self.j(res([call("write", path="/src/a.py", content="")]), res([call("read", path="a")]), "step")
        self.assertEqual((out["eval_result"], out["fail_reason"]), ("WARN", "reference: look, this: change"))

    def test_schema_notes_are_kept_and_recording_notes_dropped(self):
        a = res([call("read", path="a")], verdict="WARN",
                reason="off pattern: look (reference models: change); schema: read missing required 'path'")
        out = self.j(a, dict(a, eval_result="PASS"), "step")
        self.assertEqual((out["eval_result"], out["fail_reason"]), ("WARN", "schema: read missing required 'path'"))

    def test_kept_notes_keeps_schema_with_semicolon_and_drops_off_pattern(self):
        schema_note = grading.make_note("schema", "schema: bash a; bash b", items=["bash a", "bash b"])
        off_note = {"code": "off_pattern", "text": "off pattern: look (reference models: change)"}
        m = res([call("read", path="a")], verdict="WARN", reason=schema_note["text"] + "; " + off_note["text"])
        m["notes"] = [schema_note, off_note]
        self.assertEqual(ref._kept_notes(m), [schema_note])
        out = self.j(m, dict(m, eval_result="PASS"), "step")
        self.assertEqual((out["eval_result"], out["fail_reason"], out["notes"]),
                         ("WARN", "schema: bash a; bash b", [schema_note]))
        # Same when notes must be derived from fail_reason without stored notes (the fallback splits the joined text
        # back into the same items)
        m_old = res([call("read", path="a")], verdict="WARN", reason=schema_note["text"] + "; " + off_note["text"])
        self.assertEqual(ref._kept_notes(m_old), [schema_note])

    def test_judge_attaches_ref_diff_note_and_clears_notes_on_pass(self):
        a = res([call("bash", command="ls")])
        b = res([call("bash", command="pwd")])
        warn = self.j(a, b, "calls")
        self.assertEqual(warn["notes"], [grading.make_note("ref_diff", "call 1 bash: command differs",
                                                          items=["bash command differs"])])
        ok = self.j(a, dict(a), "calls")
        self.assertEqual(ok["notes"], [])

    def test_a_fail_stays_a_fail(self):
        a = res(verdict="FAIL", reason="Empty response")
        out = self.j(a, res([call("bash", command="ls")]))
        self.assertEqual((out["eval_result"], out["fail_reason"]), ("FAIL", "Empty response"))
        self.assertFalse(out["ref"]["step"])

    def test_no_usable_reference_answer_keeps_the_normal_verdict(self):
        a = res([call("bash", command="ls")], reason="same as recorded: bash")
        for b in (None, res(verdict="FAIL"), res(verdict="SKIP"), dict(res(), error="boom", eval_result="FAIL")):
            out = self.j(a, b)
            self.assertEqual(out["eval_result"], "PASS")
            self.assertTrue(out["fail_reason"].endswith("(no reference answer)"))
            self.assertFalse(out["ref"]["ok"])
            self.assertEqual(out["ref"]["match"], "calls")

    def test_compaction_and_skip_are_left_alone(self):
        c = res(content="summary", kind="compaction")
        self.assertNotIn("ref", self.j(c, res(content="other", kind="compaction")))
        s = res(verdict="SKIP")
        self.assertNotIn("ref", self.j(s, res()))


class Stats(unittest.TestCase):
    def test_numbers(self):
        r1 = res([call("bash", command="ls")], tokens=10)
        r2 = res([call("read", path="a")], tokens=10)
        r3 = res(content="done", tokens=10)
        r4 = res([call("bash", command="ls")], tokens=10)
        refs = [r1, r2, r3, r4, res([call("bash", command="x")]), res(verdict="FAIL")]
        runs = [r1, res([call("read", path="b")], tokens=20), res(content="finished", tokens=20),
                res([call("grep", pattern="x")], tokens=20),
                res(verdict="FAIL", reason="same call bash repeated 3 times", tokens=5), res(content="x")]
        judged = [ref.judge(a, b, "calls", "REF") for a, b in zip(runs, refs)]
        st = ref.stats(judged)
        self.assertEqual((st["turns"], st["missing"]), (5, 1))
        self.assertEqual(st["step"], 80.0)     # bash, read, text and grep-for-bash are all the same kind of step
        self.assertEqual(st["tools"], 60.0)    # bash, read, text
        self.assertEqual(st["calls"], 20.0)
        self.assertEqual(st["text"], 0.0)      # the one text turn differs
        self.assertAlmostEqual(st["sim"], (1.0 + judged[1]["ref"]["sim"]) / 2)
        self.assertAlmostEqual(st["tokens"], (10 + 20 + 20 + 20 + 5) / 50)
        self.assertEqual((st["broken"], st["loops"]), (1, 1))
        self.assertIn("vs reference REF:", ref.line(st))
        self.assertIsNone(ref.stats([r1]))

    def test_self_comparison_is_complete(self):
        rs = [res([call("bash", command="ls")]), res(content="done"), res([call("read", path="a")])]
        st = ref.stats([ref.judge(r, r, "exact") for r in rs])
        self.assertEqual([st[k] for k in ("step", "tools", "calls", "text", "sim", "tokens")], [100.0, 100.0, 100.0, 100.0, 1.0, 1.0])
        self.assertEqual((st["broken"], st["loops"]), (0, 0))

    def test_loops_counted_by_note_code_not_substring(self):
        loop_call = dict(res(verdict="FAIL", reason="looped"), notes=[{"code": "repeat_calls", "text": "looped"}])
        loop_text = dict(res(verdict="FAIL", reason="looped"), notes=[{"code": "repeat_text", "text": "looped"}])
        loop_think = dict(res(verdict="FAIL", reason="looped in thinking"),
                          notes=[{"code": "repeat_thinking", "text": "looped in thinking"}])
        # A non-loop FAIL whose reason happens to contain "repeat" is not counted as a loop
        other = dict(res(verdict="FAIL", reason="repeat mention in error"),
                     notes=[{"code": "error", "text": "repeat mention in error"}])
        r = res([call("bash", command="ls")])
        judged = [ref.judge(x, r, "calls", "REF") for x in (loop_call, loop_text, loop_think, other)]
        st = ref.stats(judged)
        self.assertEqual((st["broken"], st["loops"]), (4, 3))


class Programs(unittest.TestCase):
    def test_cases(self):
        programs = vocabulary.programs
        self.assertEqual(programs("grep -n 'ComputeSlug\\|class' f | head"), ("grep", "head"))
        self.assertEqual(programs('echo "a | b; c" && ls'), ("echo", "ls"))
        self.assertEqual(programs("cat > f <<'EOF'\nfoo | bar\nvar x = 1;\nEOF"), ("cat",))
        self.assertEqual(programs("cat <<-EOF > f\n  x\n  EOF\nls"), ("cat", "ls"))
        self.assertEqual(programs("cat <<EOF\nnever closed\nrm -rf x"), ("cat",))
        self.assertEqual(programs("cd x && make test | tail -5"), ("cd", "make", "tail"))
        self.assertEqual(programs("FOO=1 ./run.sh"), ("run.sh",))
        self.assertEqual(programs("sudo env A=1 ./.venv/bin/python3 x.py"), ("python3",))
        self.assertEqual(programs("ls\ncd y\n(cd z; pwd) & { echo hi; }"), ("cd", "echo", "ls", "pwd"))
        self.assertEqual(programs(None), ())

    def test_unbalanced_quotes_do_not_crash(self):
        self.assertIn("echo", P2("echo 'oops | grep x; ls"))
        self.assertEqual(P2("echo 'a | b' \"c; d\" 'oops | ls"), ("echo", "ls"))
        self.assertEqual(P2('cd a && echo "x'), ("cd", "echo"))

    def test_warn_text_uses_fixed_sets(self):
        diff = ref.targets_difference(res([call("bash", command="grep -n 'a\\|b' f | head")]),
                                      res([call("bash", command="cat > f <<'EOF'\nx; y\nEOF")]))
        self.assertEqual(diff.text, "call 1 bash: other programs (grep, head vs cat)")
        self.assertEqual(diff.kind, "other programs")


P2 = vocabulary.programs


class WarningsAndCoverage(unittest.TestCase):
    """Per-block temperature warnings, thinking/reasoning_effort mismatch warnings, and missing-reference notes."""

    def _write_two_block_ref(self, td):
        path = os.path.join(td, "ref.jsonl")
        w = state.StateWriter(path)
        for model, temp in (("model-a", 0), ("model-b", 0.6)):
            w.write({
                "type": "run", "schema": 1, "suite": "coding",
                "backend": "h:1", "model": model,
                "fixture": {"file": "fx.json.gz", "sha256": "abc"},
                "request": {"temperature": temp, "thinking": "on"},
            })
            w.write(state.result_record(res([call("bash", command="ls")])))
        w.close()
        return path

    def test_two_block_reference_warning_follows_picked_block(self):
        with tempfile.TemporaryDirectory() as td:
            path = self._write_two_block_ref(td)
            loaded = ref.load_reference(path, "coding", "abc", "calls")
            run_hdr = {"request": {"temperature": 0, "thinking": "on"}}
            # Picking model-a (temperature 0): no warning
            ref_a = loaded.run_for("h:1", "model-a")
            self.assertIsNone(ref.temperature_warning(ref_a, run_hdr, "calls"))
            # Picking model-b (temperature 0.6): warns about the reference
            ref_b = loaded.run_for("h:1", "model-b")
            w = ref.temperature_warning(ref_b, run_hdr, "calls")
            self.assertIsNotNone(w)
            self.assertIn("the reference was sent at temperature 0.6", w)

    def test_an_own_run_and_a_teacher_forced_reference_are_named_apart(self):
        """After the compaction the two sides work from different histories: one continued on the summary it wrote,
        the other on the recorded one. One line before the agreement figures, naming which side is which."""
        ref_run = ref.ReferenceRun({}, {"request": {"temperature": 0}}, "r.jsonl", "REF")
        run_hdr = {"request": {"temperature": 0}, "selection": {"own_compaction": True}}
        w = ref.own_condition_warning(ref_run, run_hdr, run_name="cand")
        self.assertIn("cand continued after the compaction on the summary it wrote itself", w)
        self.assertIn("the reference continued on the recorded summary", w)
        self.assertIn("different histories", w)
        ref_own = ref.ReferenceRun({}, {"request": {"temperature": 0},
                                        "selection": {"own_compaction": True}}, "r.jsonl", "REF")
        w2 = ref.own_condition_warning(ref_own, {"request": {"temperature": 0}}, run_name="cand")
        self.assertIn("cand continued after the compaction on the recorded summary", w2)
        self.assertIn("the reference continued on the summary it wrote itself", w2)
        # neither side is own: nothing to say, and nothing is added to the warnings a plain run prints
        self.assertIsNone(ref.own_condition_warning(ref_run, {"request": {"temperature": 0}}))
        self.assertEqual(ref.warnings(ref_run, {"request": {"temperature": 0}}, "calls"), [])
        self.assertEqual(len(ref.warnings(ref_run, run_hdr, "calls", run_name="cand")), 1)
        self.assertIn("compaction", ref.warnings(ref_run, run_hdr, "calls", run_name="cand")[0])

    def test_temperature_none_against_zero_reference_says_not_set(self):
        ref_run = ref.ReferenceRun({}, {"request": {"temperature": 0}}, "r.jsonl", "REF")
        w = ref.temperature_warning(ref_run, {"request": {"temperature": None}}, "calls")
        self.assertIsNotNone(w)
        self.assertIn("temperature not set (server default)", w)
        self.assertNotIn("the reference", w)

    def test_thinking_and_reasoning_effort_mismatch(self):
        ref_on = ref.ReferenceRun({}, {"request": {"temperature": 0, "thinking": "on"}}, "r.jsonl", "REF")
        w = ref.thinking_warning(ref_on, {"request": {"temperature": 0, "thinking": "off"}})
        self.assertIsNotNone(w)
        self.assertEqual(len(w.splitlines()), 1)
        self.assertIn("thinking", w)
        self.assertIsNone(ref.thinking_warning(ref_on, {"request": {"temperature": 0, "thinking": "on"}}))
        # Unset thinking says "as recorded"; unset reasoning_effort says "server default"
        ref_rec = ref.ReferenceRun({}, {"request": {"thinking": None}}, "r.jsonl", "REF")
        w_rec = ref.thinking_warning(ref_rec, {"request": {"thinking": "off"}})
        self.assertIn("reference: as recorded", w_rec)
        ref_eff = ref.ReferenceRun({}, {"request": {"reasoning_effort": "high"}}, "r.jsonl", "REF")
        w_eff = ref.thinking_warning(ref_eff, {"request": {"reasoning_effort": None}})
        self.assertIsNotNone(w_eff)
        self.assertIn("reasoning effort", w_eff)
        self.assertIn("this run: server default", w_eff)

    def test_coverage_note_above_ten_percent(self):
        good = res([call("bash", command="ls")])
        # 3 of 10 without a reference answer -> note appears
        judged_partial = ([ref.judge(good, good, "calls", "REF") for _ in range(7)]
                          + [ref.judge(good, None, "calls", "REF") for _ in range(3)])
        st_partial = ref.stats(judged_partial)
        note = ref.coverage_note(st_partial)
        self.assertIsNotNone(note)
        self.assertIn("3 of 10", note)
        entry_partial = {"name": "m", "label": "m", "results": {f"t{i}": r for i, r in enumerate(judged_partial)}}
        blocks = compare.run_blocks(entry_partial)
        notes = [b for b in blocks if isinstance(b, report.Note) and "no reference answer" in str(b)]
        self.assertEqual(len(notes), 1)
        # 0 of 10 without a reference answer -> no note
        judged_full = [ref.judge(good, good, "calls", "REF") for _ in range(10)]
        self.assertIsNone(ref.coverage_note(ref.stats(judged_full)))
        entry_full = {"name": "m", "label": "m", "results": {f"t{i}": r for i, r in enumerate(judged_full)}}
        blocks_full = compare.run_blocks(entry_full)
        notes_full = [b for b in blocks_full if isinstance(b, report.Note) and "no reference answer" in str(b)]
        self.assertEqual(notes_full, [])


class ReferenceGaps(unittest.TestCase):
    """The reference's refusals and its "nothing to compare" answers; branches that had no test."""

    def test_a_case_suite_has_no_answers_to_compare(self):  # passes-at-base: uncovered branch
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "s.jsonl")
            header = {"type": "run", "schema": 1, "suite": "smoke", "backend": "h:1", "model": "m",
                      "endpoint": "http://h:1/v1"}
            with open(path, "w", encoding="utf-8") as f:
                f.write(json.dumps(header) + "\n")
            with self.assertRaisesRegex(UserError, "compares replay answers; the smoke suite has none"):
                ref.load_reference(path)

    def test_a_run_the_file_does_not_hold_is_not_judged(self):  # passes-at-base: uncovered branch
        empty = types.SimpleNamespace(pick=lambda backend, model: None, path="empty.jsonl")
        reference = ref.Reference(empty, "step")
        self.assertIsNone(reference.run_for("h:1", "m"))
        results = {"R1": res([call("bash", command="ls")], verdict="WARN", reason="off pattern")}
        judged = reference.judge_all(results, "h:1", "m")
        self.assertEqual(judged, results)
        self.assertIsNot(judged, results)  # a copy: judging never edits the run's own results

    def test_no_reference_run_means_no_warning_and_no_label(self):  # passes-at-base: uncovered branch
        self.assertIsNone(ref.thinking_warning(None, {"request": {"thinking": "on"}}))
        self.assertIsNone(ref.own_condition_warning(None, {"own_compaction": True}))
        self.assertFalse(ref.run_label(None))

    def test_a_missing_number_leaves_its_delta_cell_empty(self):  # passes-at-base: uncovered branch
        self.assertEqual(ref.delta_text(None, 1.0, "pct"), "")
        self.assertEqual(ref.delta_text(0.5, None, "ratio"), "")
        self.assertEqual(ref.delta_text(5, 3, "count"), "+2")


if __name__ == "__main__":
    unittest.main()
