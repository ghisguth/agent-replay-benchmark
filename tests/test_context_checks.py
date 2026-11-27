"""Unit and calibration regression tests for reference-free context checks (bench/cases/context_checks.py)."""

import ast
import glob
import json
import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import isolation  # noqa: F401 imported for its side effect (test isolation)

from bench import compare, report
from bench import results as R
from bench.baseline import Comparison
from bench.cases import context_checks, grading, replay

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
FIXTURE_PATH = os.path.join(ROOT, "fixtures", "conv-3.json.gz")
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": n,
            "description": n,
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
        },
    }
    for n in ("read", "write", "edit", "grep", "bash")
]


def _call(name, args):
    return {"id": "c_" + name, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def _make_fixture_case(messages, recorded_calls=(), stream="main", epoch=0, turn=0, turns=None, checks=None, fx=None):
    """A case on a synthetic fixture. Given `fx`, an entry is added to an existing fixture instead, so two cases
    share one fixture and the one lazy context cache behind it (see OwnOverlayTests)."""
    if fx is None:
        fx = {"turns": list(turns) if turns is not None else [], "messages": list(messages), "checks": checks or {}}
    pool = fx["messages"]
    entry = {
        "id": f"{stream}/e{epoch}",
        "stream": stream,
        "label": f"{stream}/e{epoch}",
        "kind": "turn",
        "turn": turn,
        "epoch": epoch,
        "messages": list(range(len(pool))),
        "tools": TOOLS,
        "prompt_tokens": 100,
        "params": {"max_completion_tokens": 1000},
        "recorded_answer": {"content": "", "tool_calls": list(recorded_calls) or None},
    }
    if turns is None:
        fx["turns"].append(entry)
    return replay.make_case(fx, len(fx["turns"]), entry), fx


def _grade(case, calls):
    m = {"content": "", "text": "", "tool_calls": calls}
    v, r = grading.grade(case, m)
    return v, r, m


class LayeringTests(unittest.TestCase):
    def test_bench_cases_never_imports_chat(self):
        cases_dir = os.path.join(ROOT, "bench", "cases")
        for path in glob.glob(os.path.join(cases_dir, "*.py")):
            with open(path, encoding="utf-8") as f:
                tree = ast.parse(f.read(), filename=path)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotIn("chat", alias.name.split("."), path)
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    self.assertNotIn("chat", mod.split("."), path)
                    for alias in node.names:
                        if mod in ("", "bench"):
                            self.assertNotEqual(alias.name, "chat", path)


class SyntheticContextCheckTests(unittest.TestCase):
    def _history_with_file(self, path="src/App.cs", content="alpha\nbeta\ngamma\n"):
        return [
            {"role": "system", "content": "Working on repository."},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "t1", "type": "function", "function": {"name": "read", "arguments": json.dumps({"path": path})}}
            ]},
            {"role": "tool", "tool_call_id": "t1", "content": content},
        ]

    def test_edit_match_passes(self):
        case, _ = _make_fixture_case(self._history_with_file(), [_call("edit", {"path": "src/App.cs"})])
        v, r, m = _grade(case, [_call("edit", {"path": "src/App.cs", "old_string": "beta", "new_string": "BETA"})])
        self.assertEqual(v, "PASS", r)
        self.assertEqual(m["context"]["edit_ok"], 1)
        self.assertEqual(m["context"]["path_ok"], 1)

    def test_edit_no_match_warns(self):
        case, _ = _make_fixture_case(self._history_with_file(), [_call("edit", {"path": "src/App.cs"})])
        call = _call("edit", {"path": "src/App.cs", "old_string": "not present anywhere", "new_string": "x"})
        v, r, m = _grade(case, [call])
        self.assertEqual(v, "WARN")
        self.assertTrue(r.startswith("edit old_string not found in seen text: "), r)
        self.assertIn("edit_no_match", [n["code"] for n in m["notes"]])
        self.assertEqual(grading.notes_from_reason(v, r), m["notes"])
        self.assertEqual(m["context"]["edit_no_match"], 1)

    def test_edit_unseen_file_warns(self):
        msgs = self._history_with_file() + [{"role": "user", "content": "Also check src/Other.cs"}]
        case, _ = _make_fixture_case(msgs, [_call("edit", {"path": "src/Other.cs"})])
        v, r, m = _grade(case, [_call("edit", {"path": "src/Other.cs", "old_string": "foo", "new_string": "bar"})])
        self.assertEqual(v, "WARN")
        self.assertTrue(r.startswith("edit target not read or written in history: "), r)
        self.assertIn("edit_unseen_file", [n["code"] for n in m["notes"]])
        self.assertEqual(grading.notes_from_reason(v, r), m["notes"])
        self.assertEqual(m["context"]["edit_unseen_file"], 1)

    def test_edit_noop_warns(self):
        case, _ = _make_fixture_case(self._history_with_file(), [_call("edit", {"path": "src/App.cs"})])
        v, r, m = _grade(case, [_call("edit", {"path": "src/App.cs", "old_string": "beta", "new_string": "beta"})])
        self.assertEqual(v, "WARN")
        self.assertTrue(r.startswith("edit is a no-op (old_string == new_string): "), r)
        self.assertIn("edit_noop", [n["code"] for n in m["notes"]])
        self.assertEqual(grading.notes_from_reason(v, r), m["notes"])
        self.assertEqual(m["context"]["edit_noop"], 1)

    def test_path_unknown_counts_without_warn(self):
        self.assertNotIn("path_unknown", context_checks.CALIBRATED_CHECKS)
        case, _ = _make_fixture_case(self._history_with_file(), [_call("read", {"path": "src/App.cs"})])
        v, _, m = _grade(case, [_call("read", {"path": "src/Hallucinated.cs"})])
        self.assertEqual(v, "PASS")
        self.assertEqual(m["notes"], [])
        self.assertEqual(m["context"]["path_unknown"], 1)
        self.assertEqual(m["context"]["path_ok"], 0)
        self.assertEqual(
            grading.notes_from_reason("WARN", "path not seen in history: src/Hallucinated.cs"),
            [{"code": "path_unknown", "text": "path not seen in history: src/Hallucinated.cs"}],
        )

    def test_a_file_a_patch_created_is_known(self):
        # a patch-kind entry marks the paths its text names, so a later read of one of them is not an unknown path
        checks = {"vocabulary": {"tools": {
            "read": {"category": "look", "target": {"kind": "file", "arg": "path"}},
            "apply_patch": {"category": "change", "target": {"kind": "patch", "arg": "patch"}}}}}
        patch = "*** Begin Patch\n*** Add File: src/New.cs\n+hello world\n*** End Patch"
        messages = [
            {"role": "system", "content": "Working on repository."},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "p1", "type": "function", "function": {"name": "apply_patch",
                 "arguments": json.dumps({"patch": patch})}}]},
            {"role": "tool", "tool_call_id": "p1", "content": "Success."},
        ]
        case, _ = _make_fixture_case(messages, [_call("read", {"path": "src/New.cs"})], checks=checks)
        v, _, m = _grade(case, [_call("read", {"path": "src/New.cs"})])
        self.assertEqual(v, "PASS")
        self.assertEqual(m["context"]["path_unknown"], 0)
        self.assertEqual(m["context"]["path_ok"], 1)
        # the path a patch renames away from is known as well
        case, _ = _make_fixture_case(
            messages + [{"role": "assistant", "content": "", "tool_calls": [
                {"id": "p2", "type": "function", "function": {"name": "apply_patch", "arguments": json.dumps(
                    {"patch": "*** Begin Patch\n*** Update File: src/New.cs\n*** Move to: src/Gone.cs\n"
                     "*** End Patch"})}}]}],
            [_call("read", {"path": "src/New.cs"})], checks=checks)
        _, _, m = _grade(case, [_call("read", {"path": "src/New.cs"})])
        self.assertEqual(m["context"]["path_unknown"], 0)
        self.assertEqual(m["context"]["path_ok"], 1)

    def test_fuzzy_match_counts_info_and_passes(self):
        long_block = "\n".join(f"    public int Field{i} {{ get; set; }} = {i};" for i in range(10))
        case, _ = _make_fixture_case(
            self._history_with_file(content=long_block), [_call("edit", {"path": "src/App.cs"})]
        )
        # One character difference across ~400 chars (> 99% similar)
        near = long_block.replace("Field5", "FieldX")
        v, r, m = _grade(case, [_call("edit", {"path": "src/App.cs", "old_string": near, "new_string": "updated"})])
        self.assertEqual(v, "PASS", r)
        self.assertEqual(m["context"]["edit_fuzzy"], 1)
        self.assertEqual(m["context"]["edit_no_match"], 0)

    def test_same_turn_write_then_edit(self):
        case, _ = _make_fixture_case(
            [{"role": "user", "content": "Create src/New.cs"}],
            [_call("write", {"path": "src/New.cs", "content": "hello"})],
        )
        v, r, m = _grade(case, [
            _call("write", {"path": "src/New.cs", "content": "line1\nline2\n"}),
            _call("edit", {"path": "src/New.cs", "old_string": "line2", "new_string": "LINE2"}),
        ])
        self.assertEqual(v, "PASS", r)
        self.assertEqual(m["context"]["edit_ok"], 1)
        self.assertEqual(m["context"]["path_ok"], 1)

    def test_same_turn_failed_edit_does_not_seed_second_edit(self):
        case, _ = _make_fixture_case(self._history_with_file(), [_call("edit", {"path": "src/App.cs"})])
        v, _, m = _grade(case, [
            _call("edit", {"path": "src/App.cs", "old_string": "not_there", "new_string": "X_NEW"}),
            _call("edit", {"path": "src/App.cs", "old_string": "X_NEW", "new_string": "Y_NEW"}),
        ])
        self.assertEqual(v, "WARN")
        self.assertEqual(m["context"]["edit_no_match"], 2)
        self.assertEqual(m["context"]["edit_ok"], 0)

    def test_same_turn_valid_chained_edits_pass(self):
        case, _ = _make_fixture_case(self._history_with_file(), [_call("edit", {"path": "src/App.cs"})])
        v, r, m = _grade(case, [
            _call("edit", {"path": "src/App.cs", "old_string": "beta", "new_string": "BETA"}),
            _call("edit", {"path": "src/App.cs", "old_string": "BETA", "new_string": "GAMMA2"}),
        ])
        self.assertEqual(v, "PASS", r)
        self.assertEqual(m["context"]["edit_ok"], 2)
        self.assertEqual(m["context"]["edit_no_match"], 0)


class OwnOverlayTests(unittest.TestCase):
    """--own-compaction: the reference-free context checks of a run are made against the compaction summary that
    run itself wrote (the overlay), and only while that overlay is set."""

    HALLUCINATED = "src/Hallucinated.cs"

    def _pool_with_summary_slot(self):
        # pool index 3 is where an --own-compaction run sends its own summary instead of the recorded one
        return [
            {"role": "system", "content": "Working on repository."},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "t1", "type": "function", "function": {"name": "read",
                 "arguments": json.dumps({"path": "src/App.cs"})}}]},
            {"role": "tool", "tool_call_id": "t1", "content": "alpha\nbeta\ngamma\n"},
            {"role": "user", "content": "[Recorded compaction summary of the conversation so far.]"},
        ]

    def _read_hallucinated(self):
        return [_call("read", {"path": self.HALLUCINATED})]

    def _plan(self, view):
        """A stand-in for an `--own-compaction` plan: what `check_case` reads off the case is `context_view`, and
        `affects` names the cases the overlay reaches — the cases of these two tests all sit after the compaction.
        The position rule itself is pinned against a real `replay.OwnCompaction` below."""
        return type("Overlay", (), {"context_view": view, "affects": lambda self, case: True})()

    def test_a_case_carrying_the_slot_before_its_compaction_keeps_the_recorded_history(self):
        """`_overlay_of` must apply the position rule `dependents` and `slots` apply. A fixture whose history does not
        follow the compaction (only a hand-made selection does it) can carry the summary slot in a case that runs
        *before* it: that request was never sent that summary, so its counts are made against the recorded history.
        Answering them from the overlay counts a path only the model's own summary names as known for a request that
        never had it, which is the same lie the overlay was built to stop."""
        from test_own_compaction import MINE, own_fixture  # the fixture that holds a real summary frame
        fixture = own_fixture()
        fixture["turns"][2]["messages"] = [0, 1, 2]  # main_turn_1 carries the slot, and no compaction before it
        cs = [replay.make_case(fixture, p, e) for p, e in replay.select_entries(fixture)]
        own = replay.OwnCompaction(fixture, cs, name="own")
        cs = replay.with_own_overlay(cs, own)
        own.after_case(next(tc for tc in cs if tc["kind"] == "compaction"),
                       {"content": MINE + "\nNext: read %s." % self.HALLUCINATED, "eval_result": "PASS"})
        pre = cs[2]
        self.assertIn(2, pre["entry"]["messages"])
        self.assertFalse(own.affects(pre))
        counts, _ = context_checks.check_case(pre, [("read", {"path": self.HALLUCINATED})])
        self.assertEqual(counts["path_ok"], 0)
        self.assertEqual(counts["path_unknown"], 1, counts)  # the history it was really sent on
        after = next(tc for tc in cs if tc["kind"] == "turn" and tc["epoch"] == 1)
        self.assertTrue(own.affects(after))
        counts, _ = context_checks.check_case(after, [("read", {"path": self.HALLUCINATED})])
        self.assertEqual(counts["path_ok"], 1, counts)
        self.assertEqual(counts["path_unknown"], 0, counts)

    def test_overlay_makes_its_paths_known_and_a_run_without_one_keeps_theirs_unknown(self):
        """An --own-compaction run's checks must see the summary that run wrote, or a path that summary lost is
        miscounted as hallucinated; and the overlay must not leak to another case of the same fixture."""
        msgs = self._pool_with_summary_slot()
        calls = self._read_hallucinated()
        case, fx = _make_fixture_case(msgs, calls)
        _, _, m = _grade(case, calls)
        self.assertEqual(m["context"]["path_unknown"], 1)  # the recorded history never showed the path
        case["own_compaction"] = self._plan({3: {"role": "user",
                                                 "content": "Summary: the conversation read src/Hallucinated.cs."}})
        _, _, m = _grade(case, calls)
        self.assertEqual(m["context"]["path_ok"], 1)
        self.assertEqual(m["context"]["path_unknown"], 0)  # now graded on the run's own summary
        case2, _ = _make_fixture_case(msgs, calls, fx=fx)  # fresh case on the very same fixture, no overlay
        _, _, m = _grade(case2, calls)
        self.assertEqual(m["context"]["path_unknown"], 1)  # the run before it is not its history

    def test_second_overlay_is_not_answered_from_the_first_run_s_index(self):
        """Two runs of one fixture must never be graded against each other's summary: an incremental context
        index built on overlay A must be rebuilt, not reused, once overlay B replaces it."""
        msgs = self._pool_with_summary_slot()
        calls = self._read_hallucinated()
        case, fx = _make_fixture_case(msgs, calls)
        case["own_compaction"] = self._plan({3: {"role": "user",
                                                 "content": "Summary: the conversation read src/Hallucinated.cs."}})
        _, _, m = _grade(case, calls)
        self.assertEqual(m["context"]["path_unknown"], 0)  # index now carries overlay A's summary
        case2, _ = _make_fixture_case(msgs, calls, fx=fx)  # fresh case, same fixture, different summary
        case2["own_compaction"] = self._plan({3: {"role": "user", "content": "Summary: work on the build scripts."}})
        _, _, m = _grade(case2, calls)
        self.assertEqual(m["context"]["path_unknown"], 1)  # overlay B's history, not overlay A's leftovers


class RenderingUndoAndPathTests(unittest.TestCase):
    def test_undo_read_markers(self):
        # Turn 10: [Skill file: ...] + [Showing lines ...]; Turn 210: [... elided ...]
        raw = (
            "[Skill file: /repo/.claude/skills/s/SKILL.md]\nalpha\nbeta\n"
            "[Showing lines 1-2 of 10. Use :3 to continue]"
        )
        self.assertEqual(context_checks.undo_read_rendering(raw), "alpha\nbeta")
        elided = "line1\nline2\n[\u2026275ln elided; re-read needed ranges with Foo.cs:1-50]"
        self.assertEqual(context_checks.undo_read_rendering(elided), "line1\nline2")

    def test_undo_edit_result(self):
        # Turn 58: [path]\n<line>:<text>
        res = "[src/Foo.cs]\n10:using System;\n11:namespace X;\n\n25:public class Foo {}"
        self.assertEqual(context_checks.undo_edit_result(res), ["using System;\nnamespace X;", "public class Foo {}"])

    def test_parse_grep_heading_tree_and_hunks(self):
        # Turns 41, 382 (heading tree), 408, 410 (` N|`/`*N|` and `...` hunks)
        out = (
            "# tools/\n"
            "## LetUsCook.HoldoutGate/\n"
            "### Services/\n"
            "#### GateSweepReplay.cs\n"
            " 498|\t{\n"
            "*499|\t\tpublic string RawText { get; init; }\n"
            "...\n"
            " 510|\t}\n"
        )
        chunks, paths = context_checks.parse_grep_output(out, "tools/LetUsCook.HoldoutGate;tools/LetUsCook.Replay")
        self.assertIn("tools/LetUsCook.HoldoutGate/Services/GateSweepReplay.cs", paths)
        self.assertEqual(
            chunks,
            [
                ("tools/LetUsCook.HoldoutGate/Services/GateSweepReplay.cs",
                 "\t{\n\t\tpublic string RawText { get; init; }"),
                ("tools/LetUsCook.HoldoutGate/Services/GateSweepReplay.cs", "\t}"),
            ],
        )

    def test_bash_undo_and_created_paths(self):
        msgs = [
            {"role": "user", "content": "<system-reminder>\ncurrent working directory: '/repo'.\n</system-reminder>"},
            {"role": "assistant", "content": "", "tool_calls": [
                _call("bash", {"command": "grep -n -A 2 'TierRank' src/Runner.cs && touch out/flag.txt; "
                                          "echo hi > out/log.txt"})
            ]},
            {"role": "tool", "tool_call_id": "c_bash",
             "content": "71:\tprivate static int TierRank()\n72-\t{\n73-\t\treturn 1;\n"},
        ]
        idx = context_checks.ContextIndex()
        for i, m in enumerate(msgs):
            idx.add_message(i, m)
        self.assertTrue(idx.path_is_known("out/flag.txt"))
        self.assertTrue(idx.path_is_known("out/log.txt"))
        cnts, _ = idx.check_calls([
            ("edit", {"path": "src/Runner.cs",
                      "old_string": "\tprivate static int TierRank()\n\t{\n\t\treturn 1;", "new_string": "x"})
        ])
        self.assertEqual(cnts["edit_ok"], 1)

    def test_sequential_edits_and_restore(self):
        msgs = [
            {"role": "assistant", "content": "",
             "tool_calls": [_call("write", {"path": "a.txt", "content": "one\ntwo\nthree\n"})]},
            {"role": "tool", "tool_call_id": "c_write", "content": "ok"},
            {"role": "assistant", "content": "",
             "tool_calls": [_call("edit", {"path": "a.txt", "old_string": "two", "new_string": "TWO"})]},
            {"role": "tool", "tool_call_id": "c_edit", "content": "[a.txt]\n1:one\n2:TWO\n3:three"},
        ]
        idx = context_checks.ContextIndex()
        for i, m in enumerate(msgs):
            idx.add_message(i, m)
        # Spanning edited + original lines (turns 80, 204, 260, 456, 463)
        c1, _ = idx.check_calls([("edit", {"path": "a.txt", "old_string": "one\nTWO\nthree", "new_string": "done"})])
        self.assertEqual(c1["edit_ok"], 1)
        # Original snapshot still kept for git checkout -- restore (turns 243, 268, 445)
        c2, _ = idx.check_calls([("edit", {"path": "a.txt", "old_string": "one\ntwo\nthree", "new_string": "done"})])
        self.assertEqual(c2["edit_ok"], 1)

    def test_path_reconstruction_and_selectors(self):
        # Selectors :N, :N-M, :N-M,N2-M2, :raw, :N-M:raw; internal URIs; retroactive cwd; git diff ellipsis
        self.assertEqual(context_checks.clean_path("a/b.cs:10-30,840-960"), "a/b.cs")
        self.assertEqual(context_checks.clean_path("a/b.cs:22-298:raw"), "a/b.cs")
        self.assertEqual(context_checks.clean_path("a/b.cs:raw"), "a/b.cs")
        self.assertEqual(context_checks.clean_path("skill://f428-falsify"), "skill://f428-falsify")

        msgs = [
            {"role": "user",
             "content": "diff .../Services/AutoWrongClassifier.cs and LetUsCook.slnx and src/LetUsCook.Fdc"},
            {"role": "user", "content": "<system-reminder>\ncurrent working directory: '/repo'.\n</system-reminder>"},
            {"role": "tool", "tool_call_id": "none",
             "content": "/repo/tools/LetUsCook.AutoWrongCensus/Program.cs\nMatching/FdcMatcher.cs:856\n"},
        ]
        idx = context_checks.ContextIndex()
        for i, m in enumerate(msgs):
            idx.add_message(i, m)
        for p in (
            "skill://f428-falsify",
            "proc://bg_1",
            "history://F428FalsifyP1213",
            "LetUsCook.slnx",
            "tools/LetUsCook.AutoWrongCensus/Program.cs",
            "tools/LetUsCook.AutoWrongCensus/Services/AutoWrongClassifier.cs",
            "src/LetUsCook.Fdc/Matching/FdcMatcher.cs:10-30,840-960",
        ):
            self.assertTrue(idx.path_is_known(p), p)

    def test_negative_path_unknown_rules(self):
        # Constraint 3: invented file in known folder, invented folder, 1-char near-miss
        msgs = [
            {"role": "user", "content": "Check tools/LetUsCook.HoldoutGate/Services/GateSweepReplay.cs"},
        ]
        idx = context_checks.ContextIndex()
        for i, m in enumerate(msgs):
            idx.add_message(i, m)
        self.assertTrue(idx.path_is_known("tools/LetUsCook.HoldoutGate/Services/GateSweepReplay.cs"))
        for bad in (
            "tools/LetUsCook.HoldoutGate/Services/Imaginary.cs",
            "tools/ImaginaryFolder/GateSweepReplay.cs",
            "tools/LetUsCook.HoldoutGate/Services/GateSweepRepley.cs",
        ):
            cnts, findings = idx.check_calls([("read", {"path": bad})])
            self.assertEqual(cnts["path_unknown"], 1, bad)
            self.assertEqual([c for c, _ in findings], ["path_unknown"], bad)

    def test_known_filename_in_another_known_folder_still_fires(self):
        # Review item 1: Lexicon/FdcNormalizer.cs + Matching/FdcMatcher.cs must NOT accept Matching/FdcNormalizer.cs
        msgs = [
            {"role": "user",
             "content": "Files: src/LetUsCook.Fdc/Lexicon/FdcNormalizer.cs and "
                        "src/LetUsCook.Fdc/Matching/FdcMatcher.cs"},
        ]
        idx = context_checks.ContextIndex()
        for i, m in enumerate(msgs):
            idx.add_message(i, m)
        self.assertTrue(idx.path_is_known("src/LetUsCook.Fdc/Lexicon/FdcNormalizer.cs"))
        self.assertTrue(idx.path_is_known("src/LetUsCook.Fdc/Matching/FdcMatcher.cs"))
        cnts, findings = idx.check_calls(
            [("grep", {"path": "src/LetUsCook.Fdc/Matching/FdcNormalizer.cs", "pattern": "x"})]
        )
        self.assertEqual(cnts["path_unknown"], 1)
        self.assertEqual([c for c, _ in findings], ["path_unknown"])

    def test_parse_ls_paths(self):
        # Multi-directory `ls` headers (turns 7, 9)
        multi = "tools/A:\nOne.cs\nSubDir\n\ntools/B:\nTwo.cs\n"
        self.assertEqual(
            context_checks.parse_ls_paths("ls tools/A tools/B", multi),
            ["tools/A/One.cs", "tools/A/SubDir", "tools/B/Two.cs"],
        )
        # Single-dir `ls` in `===`-separated command, stopping before trailing `grep` output (turn 22)
        cmd = "cat tools/A/One.cs; echo ======; ls tools/B/Tests; grep -n 'foo' tools/A/One.cs"
        out = "line1\n======\nBTests.cs\n21:\tfoo bar\n22:\tbaz"
        self.assertEqual(context_checks.parse_ls_paths(cmd, out), ["tools/B/Tests/BTests.cs"])


class CompactionTests(unittest.TestCase):
    def test_epoch_1_inherits_epoch_0_union(self):
        msgs = [
            {"role": "assistant", "content": "", "tool_calls": [_call("read", {"path": "src/Old.cs"})]},
            {"role": "tool", "tool_call_id": "c_read", "content": "public class Old {\n    int X = 1;\n}\n"},
            {"role": "user", "content": "<handoff>worked on src/Old.cs</handoff>"},
        ]
        e0 = {
            "id": "main/e0", "stream": "main", "label": "main/e0", "kind": "turn", "turn": 0, "epoch": 0,
            "messages": [0, 1], "tools": TOOLS, "prompt_tokens": 100, "params": {}, "recorded_answer": {},
        }
        e1 = {
            "id": "main/e1", "stream": "main", "label": "main/e1", "kind": "turn", "turn": 1, "epoch": 1,
            "messages": [2], "tools": TOOLS, "prompt_tokens": 100, "params": {}, "recorded_answer": {},
        }
        fx = {"turns": [e0, e1], "messages": msgs, "checks": {}}
        case = replay.make_case(fx, 2, e1)
        # Valid edit to epoch 0 file succeeds post-compaction
        v1, r1, _ = _grade(
            case, [_call("edit", {"path": "src/Old.cs", "old_string": "int X = 1;", "new_string": "int X = 2;"})]
        )
        self.assertEqual(v1, "PASS", r1)
        # Hallucinated edit to epoch 0 file warns post-compaction
        v2, _, m2 = _grade(
            case, [_call("edit", {"path": "src/Old.cs", "old_string": "int Y = 99;", "new_string": "int Y = 0;"})]
        )
        self.assertEqual(v2, "WARN")
        self.assertIn("edit_no_match", [n["code"] for n in m2["notes"]])

    def test_epoch_1_without_prior_epoch_treats_unseen_as_unknown(self):
        msgs = [{"role": "user", "content": "<handoff>worked on src/Old.cs</handoff>"}]
        e1 = {
            "id": "main/e1", "stream": "main", "label": "main/e1", "kind": "turn", "turn": 1, "epoch": 1,
            "messages": [0], "tools": TOOLS, "prompt_tokens": 100, "params": {}, "recorded_answer": {},
        }
        fx = {"turns": [e1], "messages": msgs, "checks": {}}
        case = replay.make_case(fx, 1, e1)
        v, r, m = _grade(
            case, [_call("edit", {"path": "src/MissingFromSlice.cs", "old_string": "a", "new_string": "b"})]
        )
        self.assertEqual(v, "PASS", r)
        self.assertEqual(m["context"]["edit_unseen_file"], 0)
        self.assertEqual(m["context"]["path_unknown"], 0)


class ReportingContextTests(unittest.TestCase):
    def test_metrics_rows_yardstick_and_breakdown_column(self):
        res = [
            {"id": "R001", "stream": "main", "prompt_tokens": 10000, "total_ms": 1000, "ttft_ms": 100, "tokens": 50,
             "eval_result": "PASS", "matches_recorded": True, "in_line": True,
             "context": {"checked": 2, "edits": 1, "edit_ok": 1, "paths": 2, "path_ok": 2}},
            {"id": "R002", "stream": "S1", "prompt_tokens": 70000, "total_ms": 1000, "ttft_ms": 100, "tokens": 50,
             "eval_result": "WARN", "matches_recorded": False, "in_line": True,
             "context": {"checked": 2, "edits": 2, "edit_ok": 1, "paths": 2, "path_ok": 1}},
        ]
        e = compare.entry(
            "h:1", "m", res,
            recorded_context={"edits": 145, "edit_ok": 140, "paths": 215, "path_ok": 215},
        )
        md = report.blocks_markdown(compare.run_blocks(e))
        norm = " ".join(md.split())
        self.assertIn("Edits that match seen text %", md)
        self.assertIn("67% (21-94) \u00b7 2/3", norm)
        self.assertIn("Paths known %", md)
        self.assertIn("75% (30-95) \u00b7 3/4", norm)
        self.assertIn("recorded: 97% (140/145); paths known \u2014 recorded: 100% (215/215).", md)

        bd = R.breakdown_table(res)
        self.assertIn("Ctx ok %", bd.header)
        narrow = bd.fitted(bd.widths(), limit=80)
        self.assertIsNone(narrow[bd.header.index("Ctx ok %")])

    def test_context_rows_compare_state_format_note_and_narrow_drop(self):
        base_res = [
            {"id": "R001", "stream": "main", "prompt_tokens": 1000, "total_ms": 1000, "ttft_ms": 100, "tokens": 50,
             "eval_result": "PASS", "matches_recorded": True, "in_line": True,
             "context": {"checked": 2, "edits": 2, "edit_ok": 2, "paths": 2, "path_ok": 2}},
            {"id": "R002", "stream": "main", "prompt_tokens": 1000, "total_ms": 1000, "ttft_ms": 100, "tokens": 50,
             "eval_result": "PASS", "matches_recorded": True, "in_line": True,
             "context": {"checked": 1, "edits": 1, "edit_ok": 1, "paths": 1, "path_ok": 1}},
        ]
        this_res = [
            {"id": "R001", "stream": "main", "prompt_tokens": 1000, "total_ms": 1000, "ttft_ms": 100, "tokens": 50,
             "eval_result": "PASS", "matches_recorded": True, "in_line": True,
             "context": {"checked": 2, "edits": 2, "edit_ok": 1, "paths": 2, "path_ok": 2}},
            {"id": "R002", "stream": "main", "prompt_tokens": 1000, "total_ms": 1000, "ttft_ms": 100, "tokens": 50,
             "eval_result": "PASS", "matches_recorded": True, "in_line": True,
             "context": {"checked": 1, "edits": 1, "edit_ok": 1, "paths": 1, "path_ok": 0}},
        ]
        rec = {"edits": 145, "edit_ok": 140, "paths": 215, "path_ok": 215}
        base_e = compare.entry("h:1", "base", base_res)
        this_e = compare.entry("h:1", "cand", this_res, recorded_context=rec)
        blocks = compare.run_blocks(this_e, Comparison(this_e, base_e))
        md = report.blocks_markdown(blocks)
        norm = " ".join(md.split())
        self.assertIn("100% (44-100) \u00b7 3/3", norm)
        self.assertIn("67% (21-94) \u00b7 2/3", norm)
        self.assertIn("-33.3 pt", md)
        self.assertNotIn("-33.3 pt\\*", md)
        self.assertIn("context rows count calls, not requests: no paired test", md)

        metrics_tbl = next(b for b in blocks if isinstance(b, report.Table) and b.header[0] == "Metric")
        with mock.patch.object(report, "term_limit", return_value=72):
            narrow = metrics_tbl.tui()
        self.assertIn("100%", narrow)
        self.assertIn("67%", narrow)
        self.assertNotIn("\u00b7 3/3", narrow)
        self.assertNotIn("(21-94)", narrow)

        # Comparison without context rows omits the context note.
        no_ctx_res = [
            {"id": "R001", "stream": "main", "prompt_tokens": 1000, "total_ms": 1000, "ttft_ms": 100, "tokens": 50,
             "eval_result": "PASS", "matches_recorded": True, "in_line": True},
        ]
        no_ctx_base = compare.entry("h:1", "base", no_ctx_res)
        no_ctx_this = compare.entry("h:1", "cand", no_ctx_res)
        no_ctx_md = report.blocks_markdown(compare.run_blocks(no_ctx_this, Comparison(no_ctx_this, no_ctx_base)))
        self.assertNotIn("context rows count calls, not requests: no paired test", no_ctx_md)

    def test_recorded_context_note_only_shows_displayed_rows(self):
        rec = {"edits": 145, "edit_ok": 140, "paths": 215, "path_ok": 215}
        paths_only = [
            {"id": "R001", "stream": "main", "prompt_tokens": 1000, "total_ms": 1000, "ttft_ms": 100, "tokens": 50,
             "eval_result": "PASS", "matches_recorded": True, "in_line": True,
             "context": {"checked": 1, "edits": 0, "edit_ok": 0, "paths": 2, "path_ok": 2}},
        ]
        e_paths = compare.entry("h:1", "m", paths_only, recorded_context=rec)
        md_paths = report.blocks_markdown(compare.run_blocks(e_paths))
        self.assertIn("100% (34-100) \u00b7 2/2", md_paths)
        self.assertIn("Paths known \u2014 recorded: 100% (215/215).", md_paths)
        self.assertNotIn("Edits that match seen text", md_paths)

        no_ctx = [
            {"id": "R001", "stream": "main", "prompt_tokens": 1000, "total_ms": 1000, "ttft_ms": 100, "tokens": 50,
             "eval_result": "PASS", "matches_recorded": True, "in_line": True},
        ]
        e_none = compare.entry("h:1", "m", no_ctx, recorded_context=rec)
        md_none = report.blocks_markdown(compare.run_blocks(e_none))
        self.assertNotIn("recorded:", md_none)
        self.assertIsNone(compare.recorded_context_note(rec, shown_rows=[]))

    def test_attach_recorded_only_when_checked(self):
        fx = replay.load_fixture(FIXTURE_PATH)
        holder_empty = {}
        context_checks.attach_recorded(holder_empty, fx, {"R1": {"eval_result": "PASS"}})
        self.assertNotIn("recorded_context", holder_empty)

        holder_none = {}
        context_checks.attach_recorded(holder_none, None, {"R1": {"context": {"checked": 1}}})
        self.assertNotIn("recorded_context", holder_none)

        holder_ok = {}
        context_checks.attach_recorded(holder_ok, fx, {"R1": {"context": {"checked": 1}}})
        self.assertEqual(holder_ok["recorded_context"]["edit_ok"], 140)
        self.assertEqual(holder_ok["recorded_context"]["edits"], 145)


class Conv3CalibrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = replay.load_fixture(FIXTURE_PATH)

    def test_fuzzy_edges_on_recorded_turns(self):
        # Turns 67 and 160 match via 95% fuzzy; turns 53, 74, 159, 161, 200 fire edit_no_match
        for pos in (67, 160):
            entry = self.fixture["turns"][pos - 1]
            case = replay.make_case(self.fixture, pos, entry)
            calls = (entry.get("recorded_answer") or {}).get("tool_calls") or []
            _, _, m = _grade(case, calls)
            self.assertEqual(m["context"]["edit_fuzzy"], 1, f"turn {pos}")
            self.assertEqual(m["context"]["edit_no_match"], 0, f"turn {pos}")

        for pos in (53, 74, 159, 161, 200):
            entry = self.fixture["turns"][pos - 1]
            case = replay.make_case(self.fixture, pos, entry)
            calls = (entry.get("recorded_answer") or {}).get("tool_calls") or []
            _, _, m = _grade(case, calls)
            self.assertEqual(m["context"]["edit_no_match"], 1, f"turn {pos}")

    def test_conv3_recording_calibration_regression(self):
        pool = self.fixture["messages"]
        rec_res = {m.get("tool_call_id"): str(m.get("content") or "") for m in pool if m.get("role") == "tool"}
        ok_fires = []
        fail_turns = []

        for pos, entry in enumerate(self.fixture["turns"], 1):
            if entry.get("kind") == "compaction":
                continue
            calls = (entry.get("recorded_answer") or {}).get("tool_calls") or []
            if not calls:
                continue
            idx = context_checks.index_for(self.fixture, entry)
            for tc in calls:
                res = rec_res.get(tc.get("id"), "")
                _, findings = idx.check_tool_calls([tc])
                if res.startswith("Could not find"):
                    self.assertEqual([c for c, _ in findings], ["edit_no_match"], f"turn {pos}")
                    fail_turns.append(pos)
                else:
                    if findings:
                        ok_fires.append((pos, findings))

        self.assertEqual(ok_fires, [])
        self.assertEqual(fail_turns, [53, 74, 159, 161, 200])
        self.assertNotIn("path_unknown", context_checks.CALIBRATED_CHECKS)

        rec = context_checks.recorded_stats(self.fixture)
        self.assertEqual((rec["edit_ok"], rec["edits"]), (140, 145))
        self.assertEqual((rec["path_ok"], rec["paths"]), (215, 215))
        note = compare.recorded_context_note(rec)
        self.assertIn("recorded: 97% (140/145)", note)
