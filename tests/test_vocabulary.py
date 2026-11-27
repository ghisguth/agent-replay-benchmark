"""Unit tests for the per-fixture tool vocabulary (bench/cases/vocabulary.py): the sidecar "vocabulary" block,
the built-in omp/claude-code/codex tables, patch targets, and the grading/chat paths that go through it."""

import contextlib
import io
import json
import os
import sys
import unittest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import isolation  # noqa: E402,F401 imported for its side effect (test isolation)

from bench.cases import context_checks, grading, replay, vocabulary  # noqa: E402 the repo root is put on sys.path above

# A synthetic second agent: capitalized tools, `file_path` and `cmd` argument keys, an inline sidecar block.
# The entries carry only category/target/content_arg/edit; the context-check roles are derived from them.
AGENT_VOCAB = {
    "tools": {
        "Read": {"category": "look", "target": {"kind": "file", "arg": "file_path"}},
        "Write": {"category": "change", "target": {"kind": "file", "arg": "file_path"}, "content_arg": "content"},
        "Edit": {"category": "change", "target": {"kind": "file", "arg": "file_path"},
                 "edit": {"old": "old_string", "new": "new_string", "all": "replace_all"}},
        "Bash": {"category": "shell", "target": {"kind": "programs", "arg": "cmd"}, "primary_arg": "cmd"},
        "Grep": {"category": "look", "target": {"kind": "path", "arg": "path"}},
        "Task": {"category": "delegate"},
        "TodoWrite": {"category": "plan"},
    },
}


def call(name, args):
    return {"id": "c_" + name, "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)}}


def raw_call(name, arguments):
    """A raw tool call whose `arguments` field is `arguments` as it came, not a JSON object: the freeform form a
    patch tool such as codex's `apply_patch` carries its patch text in."""
    return {"id": "c_" + name, "type": "function", "function": {"name": name, "arguments": arguments}}


def _make_fixture(checks, messages, recorded_calls, tools):
    pool = list(messages)
    entry = {
        "id": "main/e0", "stream": "main", "label": "main/e0", "kind": "turn", "turn": 0, "epoch": 0,
        "messages": list(range(len(pool))), "tools": tools, "prompt_tokens": 100,
        "params": {"max_completion_tokens": 1000},
        "recorded_answer": {"content": "", "tool_calls": list(recorded_calls) or None},
    }
    fx = {"turns": [entry], "messages": pool, "checks": checks}
    return replay.make_case(fx, len(fx["turns"]), entry), fx


_TOOLS = [{"type": "function", "function": {"name": n, "description": n,
            "parameters": {"type": "object", "properties": {
                "file_path": {"type": "string"}, "path": {"type": "string"}, "content": {"type": "string"},
                "old_string": {"type": "string"}, "new_string": {"type": "string"}, "cmd": {"type": "string"}}}}}
           for n in ("Read", "Write", "Edit", "Bash", "Grep")]


class CategoriesAndTargets(unittest.TestCase):
    def setUp(self):
        self.vocab = vocabulary.Vocabulary.from_checks({"vocabulary": AGENT_VOCAB})

    def cat(self, name, **args):
        return grading.tool_category([call(name, args)], self.vocab)

    def test_categories(self):
        self.assertEqual(self.cat("Read", file_path="a.py"), "look")
        self.assertEqual(self.cat("Edit", file_path="a.py"), "change")
        self.assertEqual(self.cat("Edit", file_path="/tmp/scratch.py"), "look")   # scratch is not a change
        self.assertEqual(self.cat("TodoWrite"), "plan")
        self.assertEqual(self.cat("Task"), "delegate")
        self.assertEqual(self.cat("Bash", cmd="ls -la"), "look")
        self.assertEqual(self.cat("Bash", cmd="git commit -m x"), "change")
        self.assertEqual(grading.tool_category([call("Read", {}), call("Write", {})], self.vocab), "look")

    def test_targets(self):
        self.assertEqual(grading.target(call("Read", {"file_path": "src/a.py:10-20"}), self.vocab),
                         ("file", "src/a.py"))
        self.assertEqual(grading.target(call("Bash", {"cmd": "ls -la | grep x"}), self.vocab),
                         ("programs", ("grep", "ls")))
        self.assertEqual(grading.target(call("Grep", {"path": "src/"}), self.vocab), ("path", "src/"))
        self.assertEqual(grading.target(call("Grep", {}), self.vocab), ("none", None))
        self.assertEqual(grading.target(call("TodoWrite", {}), self.vocab), ("none", None))

    def test_unmapped_tool_falls_back_to_its_own_name(self):
        self.assertEqual(self.cat("WebSearch", query="x"), "WebSearch")
        self.assertFalse(self.vocab.covers("WebSearch"))
        self.assertEqual(grading.target(call("WebSearch", {"query": "x"}), self.vocab), ("none", None))

    def test_accessor_methods(self):
        v = self.vocab
        self.assertEqual(v.file_path(call("Read", {"file_path": "a/b.py"})), "a/b.py")
        self.assertEqual(v.write_content(call("Write", {"content": "hi"})), "hi")
        self.assertIsNone(v.write_content(call("Write", {"content": 7})))
        self.assertEqual(v.edit_strings(call("Edit", {"old_string": "o", "new_string": "n",
                                                      "replace_all": True})), ("o", "n", True))
        self.assertIsNone(v.edit_strings(call("Edit", {"old_string": "o"})))
        self.assertEqual(v.primary_arg("Bash"), "cmd")


class PatchTargets(unittest.TestCase):
    def codex_target(self, text):
        """The target of a codex `apply_patch` call carrying `text` as its freeform arguments."""
        vocab = vocabulary.Vocabulary.from_checks({"vocabulary": "codex"})
        return vocab.target(raw_call("apply_patch", text))

    def test_codex_star_headers(self):
        text = ("*** Begin Patch\n*** Update File: src/a.py\n@@\n-old\n+new\n"
                "*** Add File: src/b.py\n+added\n*** Delete File: old/c.py\n*** End Patch")
        self.assertEqual(self.codex_target(text), ("patch", ("old/c.py", "src/a.py", "src/b.py")))

    def test_unified_diff_headers(self):
        text = ("--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n-old\n+new\n"
                "diff --git a/other.txt b/other.txt\n--- a/other.txt\n+++ b/other.txt\n--- /dev/null\n+++ b/new.txt\n")
        self.assertEqual(self.codex_target(text), ("patch", ("new.txt", "other.txt", "x.py")))

    def test_move_headers_take_the_destination_too(self):
        # a move is not the same target as a plain edit of the file it moves out of
        self.assertEqual(self.codex_target("*** Update File: old/path.py\n*** Move to: new/path.py\n"),
                         ("patch", ("new/path.py", "old/path.py")))

    def test_git_rename_only_targets_both_ends(self):
        a_to_b = "diff --git a/a.py b/b.py\nsimilarity index 100%\nrename from a.py\nrename to b.py\n"
        self.assertEqual(self.codex_target(a_to_b), ("patch", ("a.py", "b.py")))
        # ... so renaming one file is no longer the same target as renaming another
        self.assertNotEqual(self.codex_target(a_to_b),
                            self.codex_target("diff --git a/c.py b/d.py\nrename from c.py\nrename to d.py\n"))

    def test_diff_git_header_pair_without_a_content_header(self):
        # git writes this for a binary file, where no `---`/`+++` header follows
        self.assertEqual(self.codex_target("diff --git a/x.py b/y.py\nBinary files a/x.py and b/y.py differ\n"),
                         ("patch", ("x.py", "y.py")))

    def test_git_quoted_headers_are_unquoted(self):
        text = '--- "a/src/my file.py"\n+++ "b/src/my file.py"\n@@ -1 +1 @@\n-old\n+new\n'
        self.assertEqual(self.codex_target(text), ("patch", ("src/my file.py",)))

    def test_git_quoted_headers_are_unescaped(self):
        # git quotes `"a/src/é.py"` as `"a/src/\303\251.py"` and escapes a real quote and backslash
        self.assertEqual(self.codex_target('--- "a/src/\\303\\251.py"\n+++ "b/src/\\303\\251.py"\n'),
                         ("patch", ("src/é.py",)))
        self.assertEqual(self.codex_target('--- "a/src/we\\"rd.py"\n+++ "b/src/we\\"rd.py"\n'),
                         ("patch", ('src/we"rd.py',)))

    def test_a_path_that_really_starts_with_a_is_kept(self):
        # not the git form: `--- a/notes.txt` is the path, not a prefix on `notes.txt`
        self.assertEqual(self.codex_target("--- a/notes.txt\n+++ a/notes.txt\n@@ -1 +1 @@\n-old\n+new\n"),
                         ("patch", ("a/notes.txt",)))

    def test_text_without_headers_targets_nothing(self):
        self.assertEqual(self.codex_target("not a patch"), ("none", None))

    def test_inline_patch_kind(self):
        vocab = vocabulary.Vocabulary.from_checks(
            {"vocabulary": {"tools": {"Patcher": {"category": "change",
                                                   "target": {"kind": "patch", "arg": "patch"}}}}})
        self.assertEqual(vocab.category(call("Patcher", {})), "change")
        self.assertEqual(vocab.target(call("Patcher", {"patch": "*** Update File: q.txt"})),
                         ("patch", ("q.txt",)))

    def test_a_patch_entry_collects_its_paths(self):
        vocab = vocabulary.Vocabulary.from_checks(
            {"vocabulary": {"tools": {"Patcher": {"category": "change",
                                                   "target": {"kind": "patch", "arg": "patch"}}}}})
        self.assertTrue(vocab.collect_paths("Patcher"))     # a file a patch creates must be known to the index
        self.assertEqual(vocab.call_paths("Patcher", {"patch": "*** Add File: a/b.py\n+x\n*** Update File: c.py"}),
                         ("a/b.py", "c.py"))
        self.assertEqual(vocabulary.Vocabulary.from_checks({"vocabulary": "codex"}).collect_paths("exec_command"),
                         False)


class BuiltInTables(unittest.TestCase):
    def test_default_is_the_omp_table(self):
        d = vocabulary.Vocabulary.default()
        self.assertEqual(d.name, "omp")
        self.assertIs(d, vocabulary.Vocabulary.from_checks({}))
        self.assertIs(d, vocabulary.Vocabulary.from_checks(None))
        self.assertIs(d, vocabulary.Vocabulary.from_checks({"vocabulary": "omp"}))

    def test_claude_code_table_selects_by_name(self):
        v = vocabulary.Vocabulary.from_checks({"vocabulary": "claude-code"})
        self.assertEqual(v.category(call("Read", {"file_path": "a.py"})), "look")
        self.assertEqual(v.category(call("Edit", {"file_path": "a.py"})), "change")
        self.assertEqual(v.category(call("Bash", {"command": "make test"})), "look")   # `make` changes nothing
        self.assertEqual(v.category(call("Bash", {"command": "make clean && rm -r dist"})), "change")
        self.assertEqual(v.category(call("TodoWrite", {})), "plan")
        self.assertEqual(v.target(call("Read", {"file_path": "a.py:1"})), ("file", "a.py"))
        self.assertEqual(v.target(call("Bash", {"command": "grep x y | wc -l"})), ("programs", ("grep", "wc")))
        self.assertEqual(v.role("Edit"), "editor")
        self.assertEqual(v.render("Write"), "create")
        # the subagent tool is Agent now (the old name Task is gone), and PowerShell is the other shell
        self.assertEqual(v.category(call("Agent", {"description": "x", "prompt": "look around",
                                                    "subagent_type": "Explore"})), "delegate")
        self.assertEqual(v.subagent_keys("Agent")["text"], "prompt")
        self.assertEqual(v.category(call("PowerShell", {"command": "git commit -m x"})), "change")
        self.assertEqual(v.role("PowerShell"), "shell")
        # the task-tracking tools that replaced TodoWrite; their argument keys are not documented, so no target
        for name in ("TaskCreate", "TaskGet", "TaskList", "TaskUpdate"):
            self.assertEqual(v.category(call(name, {})), "plan", name)
            self.assertIsNone(v.target_kind(name), name)

    def test_codex_table_selects_by_name(self):
        v = vocabulary.Vocabulary.from_checks({"vocabulary": "codex"})
        self.assertEqual(v.category(call("update_plan", {"plan": []})), "plan")
        self.assertEqual(v.category(call("apply_patch", {"input": "x"})), "change")
        # the command tool is exec_command with `cmd` (a string); the old `shell` argv-array tool is gone
        self.assertEqual(v.category(call("exec_command", {"cmd": "echo hi > f"})), "change")
        self.assertEqual(v.target(call("exec_command", {"cmd": "ls | wc -l"})), ("programs", ("ls", "wc")))
        self.assertEqual(v.role("exec_command"), "shell")
        self.assertEqual(v.target_kind("apply_patch"), "patch")
        self.assertEqual(v.category(call("write_stdin", {"session_id": 3})), "wait")
        self.assertEqual(v.target(call("view_image", {"path": "a.png"})), ("file", "a.png"))

    def test_an_argv_list_command_still_grades(self):
        # `command_of` still unwraps an argv list, so a hand-written inline block for a tool that sends
        # ["bash", "-lc", "<script>"] grades the script and not the wrapper. (The built-in codex table no longer
        # has a tool in that form: upstream `exec_command` takes `cmd` as a string.)
        vocab = vocabulary.Vocabulary.from_checks(
            {"vocabulary": {"tools": {"shell": {"category": "shell",
                                                 "target": {"kind": "programs", "arg": "command"}}}}})
        self.assertEqual(vocab.target(call("shell", {"command": ["bash", "-lc", "ls | wc -l"]})),
                         ("programs", ("ls", "wc")))
        self.assertEqual(vocab.category(call("shell", {"command": ["bash", "-lc", "echo hi > f"]})), "change")


class SidecarOverrides(unittest.TestCase):
    def test_inline_block_overrides_a_default_tool_name(self):
        vocab = vocabulary.Vocabulary.from_checks(
            {"vocabulary": {"tools": {"read": {"category": "plan"}}}})
        self.assertEqual(grading.tool_category([call("read", {"path": "a"})], vocab), "plan")
        self.assertEqual(grading.target(call("read", {"path": "a"}), vocab), ("none", None))

    def test_wait_list_is_data(self):
        vocab = vocabulary.Vocabulary.from_checks(
            {"vocabulary": {"wait": [{"tool": "exec", "arg": "cmd", "prefix": "bg:"}]}})
        self.assertEqual(vocab.category(call("exec", {"cmd": "bg:12"})), "wait")
        self.assertEqual(vocab.category(call("exec", {"cmd": "ls"})), "exec")   # unmapped, own name

    def test_scratch_prefixes_are_data(self):
        vocab = vocabulary.Vocabulary.from_checks(
            {"vocabulary": {"scratch_prefixes": ["/scratch/"],
                            "tools": {"write": {"category": "change", "target": {"kind": "file", "arg": "path"}}}}})
        self.assertEqual(vocab.category(call("write", {"path": "/scratch/x"})), "look")
        self.assertEqual(vocab.category(call("write", {"path": "/tmp/x"})), "change")
        # with no vocab, omp's prefixes still stand (regression pin for the shipped fixtures):
        d = vocabulary.Vocabulary.default()
        self.assertEqual(d.category(call("write", {"path": "/tmp/x"})), "look")


class MalformedVocabularyBlocks(unittest.TestCase):
    """The fallback paths of `_parse`: a block that cannot be used warns once on stderr and keeps omp's default
    vocabulary. Without that warning-and-fallback, a typo in a sidecar turns into an exception inside
    `state.regrade`'s `try`, which regrades nothing and reports the state with stale verdicts."""

    def parse(self, spec):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            vocab = vocabulary.Vocabulary.from_checks({"vocabulary": spec})
        return vocab, err.getvalue()

    def test_an_unknown_built_in_name_warns_and_keeps_the_default(self):
        vocab, text = self.parse("Claude-Code")
        self.assertIs(vocab, vocabulary.Vocabulary.default())
        self.assertIn("is not a built-in name (omp, claude-code, codex)", text)
        self.assertIn("Claude-Code", text)

    def test_a_non_object_block_warns_and_keeps_the_default(self):
        for bad in (True, [1], 7):
            vocab, text = self.parse(bad)
            self.assertIs(vocab, vocabulary.Vocabulary.default(), bad)
            self.assertIn("neither a built-in name nor an object", text, bad)

    def test_a_tools_that_is_a_string_warns_and_keeps_the_default(self):
        vocab, text = self.parse({"tools": "x"})
        self.assertIs(vocab, vocabulary.Vocabulary.default())
        self.assertIn('"tools" is not an object', text)

    def test_a_non_object_tool_entry_warns_and_is_dropped_on_its_own(self):
        vocab, text = self.parse({"tools": {"read": "look", "Read": {"category": "look", "role": "reader"}}})
        self.assertIn("vocabulary tool 'read' is not an object; dropped", text)
        self.assertFalse(vocab.covers("read"))
        self.assertTrue(vocab.covers("Read"))     # the rest of the block still stands
        self.assertEqual(vocab.role("Read"), "reader")


class VocabularyMemo(unittest.TestCase):
    """`from_checks` memoizes per sidecar dict and clears the memo when it grows: every fresh sidecar gets its own
    vocabulary, and one that has been evicted is parsed again rather than answered from an entry that is not its
    own."""

    def test_many_fresh_sidecars_all_keep_their_own_vocabulary(self):
        n = 200   # well past the memo's 64-entry cap, so entries are evicted along the way
        sidecars = [{"vocabulary": {"tools": {"Tool%d" % i: {"category": "plan"}}}} for i in range(n)]
        for i, checks in enumerate(sidecars):
            vocab = vocabulary.Vocabulary.from_checks(checks)
            self.assertEqual(vocab.category(call("Tool%d" % i, {})), "plan", i)
            self.assertFalse(vocab.covers("Tool%d" % ((i + 1) % n)), i)
        self.assertLessEqual(len(vocabulary._CACHE), 64, "the memo grows without bound")
        # the first sidecar is long gone from the memo by now; it still grades as its own block says
        self.assertEqual(vocabulary.Vocabulary.from_checks(sidecars[0]).category(call("Tool0", {})), "plan")

    def test_the_same_sidecar_dict_is_answered_from_the_memo(self):
        checks = {"vocabulary": {"tools": {"Xy": {"category": "plan"}}}}
        self.assertIs(vocabulary.Vocabulary.from_checks(checks), vocabulary.Vocabulary.from_checks(checks))


class AccessorFallbacks(unittest.TestCase):
    def test_file_path_arg_falls_back_to_the_omp_spelling(self):
        vocab = vocabulary.Vocabulary.from_checks({"vocabulary": {"tools": {
            "Reader": {"category": "look", "role": "reader"},
            "Opener": {"category": "look", "role": "reader", "target": {"kind": "file", "arg": "file_path"}},
            "Shell": {"category": "shell", "role": "shell"}}}})
        self.assertEqual(vocab.file_path_arg("Reader"), "path")            # no target of its own
        self.assertEqual(vocab.file_path_arg("Opener"), "file_path")       # the target's own key
        self.assertIsNone(vocab.file_path_arg("Shell"))                    # not a file tool
        self.assertIsNone(vocab.file_path_arg("NoSuchTool"))


# A fixture whose own path keys are none of the ones the shared heuristic (`tools.arg_path`) tries.
OWN_KEYS_VOCAB = {
    "tools": {
        "Open": {"category": "look", "target": {"kind": "file", "arg": "filename"}},
        "Save": {"category": "change", "target": {"kind": "file", "arg": "filename"}, "content_arg": "text"},
        "Patch": {"category": "change", "target": {"kind": "file", "arg": "filename"},
                  "edit": {"old": "old", "new": "new"}},
        "Find": {"category": "look", "role": "searcher", "target": {"kind": "path", "arg": "where"}},
        "Run": {"category": "shell", "target": {"kind": "programs", "arg": "cmd"}},
        "read": {"category": "look", "role": "reader"},
    },
}


class ContextChecksReadTheVocabularyPathArg(unittest.TestCase):
    def _index(self, *messages):
        idx = context_checks.ContextIndex(vocab=vocabulary.Vocabulary.from_checks({"vocabulary": OWN_KEYS_VOCAB}))
        for i, msg in enumerate(messages):
            idx.add_message(i, msg)
        return idx

    @staticmethod
    def _turn(name, args, result):
        return [{"role": "assistant", "content": "", "tool_calls": [call(name, args)]},
                {"role": "tool", "tool_call_id": "c_" + name, "content": result}]

    def test_a_reader_on_its_own_key_gives_a_seen_text_and_a_checked_edit(self):
        idx = self._index(*self._turn("Open", {"filename": "src/App.cs"}, "alpha\nbeta\ngamma\n"))
        self.assertTrue(idx.seen_text("src/App.cs"))
        counts, findings = idx.check_calls(
            [("Patch", {"filename": "src/App.cs", "old": "beta", "new": "BETA"})])
        self.assertEqual((counts["checked"], counts["edit_ok"], counts["edit_no_match"]), (1, 1, 0))
        self.assertEqual(findings, [])

    def test_a_searcher_on_its_own_key_gives_the_edited_line(self):
        idx = self._index(*self._turn("read", {"path": "src/App.cs"}, "alpha\nbeta\n"),
                          *self._turn("Find", {"where": "src/App.cs"}, " 40|    delta = 4;\n"))
        counts, findings = idx.check_calls(
            [("Patch", {"filename": "src/App.cs", "old": "    delta = 4;", "new": "    delta = 5;"})])
        self.assertEqual((counts["edit_ok"], counts["edit_no_match"]), (1, 0))
        self.assertEqual(findings, [])

    def _edit_ok(self, idx, old, new, path="src/N.cs"):
        counts, findings = idx.check_calls([("Patch", {"filename": path, "old": old, "new": new})])
        self.assertEqual((counts["edit_ok"], counts["edit_no_match"], findings), (1, 0, []))

    def test_a_write_in_history_on_its_own_key_gives_a_seen_text(self):
        idx = self._index(*self._turn("Save", {"filename": "src/N.cs", "text": "one\ntwo\n"}, "Wrote src/N.cs"))
        self._edit_ok(idx, "two", "TWO")

    def test_a_failed_write_on_its_own_key_still_marks_the_path_created(self):
        idx = self._index(*self._turn("Save", {"filename": "src/N.cs", "text": "x"}, "Error: disk full"))
        self.assertIn("src/N.cs", idx.created_paths)

    def test_an_edit_result_on_its_own_key_gives_the_new_text(self):
        idx = self._index(*self._turn("Open", {"filename": "src/N.cs"}, "a\nb\n"),
                          *self._turn("Patch", {"filename": "src/N.cs", "old": "b", "new": "B9"}, "Edited src/N.cs"))
        self._edit_ok(idx, "B9", "C")

    def test_a_write_then_an_edit_in_one_turn_on_its_own_key(self):
        idx = self._index()
        counts, findings = idx.check_calls([("Save", {"filename": "src/T.cs", "text": "x\n"}),
                                            ("Patch", {"filename": "src/T.cs", "old": "x", "new": "y"})])
        self.assertEqual((counts["edit_ok"], counts["edit_no_match"], findings), (1, 0, []))

    def test_the_path_of_a_reader_on_its_own_key_is_known(self):
        idx = self._index(*self._turn("Open", {"filename": "src/App.cs"}, "alpha\n"))
        self.assertTrue(idx.path_is_known("src/App.cs"))
        self.assertFalse(idx.path_is_known("src/Other.cs"))
        self.assertEqual(idx.vocab.call_paths("Open", {"filename": "src/App.cs;src/B.cs"}),
                         ["src/App.cs", "src/B.cs"])

    def test_a_named_entry_with_no_target_still_indexes_a_path_read(self):  # passes-at-base: the fallback
        idx = self._index(*self._turn("read", {"path": "src/App.cs"}, "alpha\nbeta\n"))
        self.assertTrue(idx.seen_text("src/App.cs"))

    def test_the_path_of_an_unnamed_tool_is_the_shared_heuristic(self):  # passes-at-base: the fallback
        vocab = vocabulary.Vocabulary.from_checks({"vocabulary": OWN_KEYS_VOCAB})
        unnamed = call("NoSuchTool", {"file_path": "a/b.py", "filename": "ignored"})
        self.assertEqual(vocab.file_path(unnamed), "a/b.py")

    def test_path_of_on_a_programs_entry_is_not_its_command(self):
        vocab = vocabulary.Vocabulary.from_checks({"vocabulary": OWN_KEYS_VOCAB})
        self.assertEqual(vocab.file_path(call("Run", {"cmd": "ls src", "path": "src"})), "src")


class GradingThroughTheVocabulary(unittest.TestCase):
    def _history(self, path="src/App.cs", content="alpha\nbeta\ngamma\n"):
        return [
            {"role": "system", "content": "Working on repository."},
            {"role": "assistant", "content": "", "tool_calls": [
                call("Read", {"file_path": path})]},
            {"role": "tool", "tool_call_id": "c_Read", "content": content},
        ]

    def _grade(self, calls, recorded_calls, checks=None):
        fx_checks = {"vocabulary": AGENT_VOCAB}
        fx_checks.update(checks or {})
        case, _ = _make_fixture(fx_checks, self._history(), recorded_calls, _TOOLS)
        m = {"content": "", "text": "", "tool_calls": calls}
        v, r = grading.grade(case, m)
        return v, r, m

    def test_edit_no_match_fires_on_the_synthetic_agent(self):
        v, r, m = self._grade(
            [call("Edit", {"file_path": "src/App.cs", "old_string": "not present anywhere", "new_string": "x"})],
            [call("Edit", {"file_path": "src/App.cs"})])
        self.assertEqual(v, "WARN", r)
        self.assertIn("edit_no_match", [n["code"] for n in m["notes"]])
        self.assertEqual(m["context"]["edit_no_match"], 1)

    def test_edit_match_passes(self):
        v, r, m = self._grade(
            [call("Edit", {"file_path": "src/App.cs", "old_string": "beta", "new_string": "BETA"})],
            [call("Edit", {"file_path": "src/App.cs"})])
        self.assertEqual(v, "PASS", r)
        self.assertEqual(m["context"]["edit_ok"], 1)
        self.assertEqual(m["context"]["path_ok"], 1)

    def test_path_notes_fire(self):
        v, r, m = self._grade([call("Write", {"file_path": "src/", "content": "x"})],
                              [call("Write", {"file_path": "src/"})])
        self.assertIn("path_dir", [n["code"] for n in m["notes"]])
        v, r, m = self._grade([call("Read", {"file_path": "src/*.cs"})], [call("Read", {"file_path": "src/"})])
        self.assertIn("path_glob", [n["code"] for n in m["notes"]])

    def test_write_syntax_note_fires(self):
        v, r, m = self._grade(
            [call("Write", {"file_path": "src/app.json", "content": "{not json"})],
            [call("Write", {"file_path": "src/app.json"})])
        self.assertIn("write_syntax", [n["code"] for n in m["notes"]])
        self.assertIn("Write app.json: not JSON", r)

    def test_accepted_target_matches_a_vocabulary_target(self):
        case, _ = _make_fixture({"vocabulary": AGENT_VOCAB,
                                 "accepted_targets": {"main/0/turn/0": {"file": ["src/App.cs"],
                                                                        "tools": ["Read"]}}},
                                self._history(), [call("Read", {"file_path": "src/App.cs"})], _TOOLS)
        m = {"content": "", "text": "", "tool_calls": [call("Read", {"file_path": "src/App.cs"})]}
        grading.grade(case, m)
        self.assertEqual((m["accepted_tool"], m["on_target"]), (True, True))


class ChatThroughTheVocabulary(unittest.TestCase):
    def test_generic_and_named_renderers_follow_the_vocabulary(self):
        from bench import chat
        vocab = vocabulary.Vocabulary.from_checks({"vocabulary": AGENT_VOCAB})
        out = chat.render_call(call("Read", {"file_path": "a.py"}), None, 80, vocab)
        self.assertTrue(any("a.py" in ln for ln in out))
        out = chat.describe_call(call("Bash", {"cmd": "ls -la"}), 80, vocab)
        self.assertEqual(out, "Bash: ls -la")
        # a tool the vocabulary has no renderer for falls back to the generic one-line render
        out = chat.render_call(call("WebSearch", {"query": "q"}), None, 80, vocab)
        self.assertTrue(any('"query"' in ln for ln in out), out)

    def _compact_text(self, tools):
        from bench import chat, colors
        colors.configure(False)
        self.addCleanup(lambda: colors.configure(True))
        fixture = {"turns": []}
        if tools is not None:
            fixture["checks"] = {"vocabulary": {"tools": tools}}
        tr = chat.CompactTranscript(width=100)
        tr.set_fixture(fixture)
        tr.start_target({})
        n = (lambda name: name) if tools is None else (lambda name: "X" + name.capitalize())
        spec = {"name": "Falsify", "task": "Check it"} if tools is None else {"who": "Falsify", "brief": "Check it"}
        calls = [call(n("bash"), {"command": "a"}), call(n("bash"), {"command": "b"}),
                 call(n("read"), {"path": "p.py"}), call(n("read"), {"path": "q.py"}),
                 call(n("edit"), {"path": "p.py", "old_string": "a", "new_string": "b"}),
                 call(n("write"), {"path": "r.py", "content": "x"}),
                 call(n("grep"), {"pattern": "a", "path": "."}), call(n("glob"), {"path": "*.py"}),
                 call(n("find"), {"query": "z"}), call(n("fetch"), {"url": "http://u"}),
                 call(n("skill"), {"skill": "demo"}), call(n("todo"), {"op": "view"}), call(n("todo"), {"op": "view"}),
                 call(n("wait"), {}),
                 call(n("task"), {"tasks": [spec]}), call(n("ls"), {"path": "."})]
        text = tr.case({"id": "R001_main_e0_t000", "eval_result": "PASS", "content": "", "tool_calls": calls})
        return text + tr.finish()

    def test_compact_summary_reads_the_vocabulary(self):
        omp = vocabulary.BUILTINS["omp"][0]
        renamed = {"X" + name.capitalize(): entry for name, entry in omp.items()}
        renamed["XTask"] = dict(renamed["XTask"], subagents={"name": "who", "agent": "kind", "text": "brief"})
        text, plain = self._compact_text(renamed), self._compact_text(None)
        self.assertEqual(text.replace("XLs", "ls"), plain)
        for phrase in ("ran 2 shell commands", "read 2 files", "searched 3 times", "fetched 1 page",
                       "loaded skill demo", "Updated todo list", "waited for background work",
                       "Launched subagent Falsify: Check it",
                       "Called XLs"):
            self.assertIn(phrase, text)
        self.assertEqual(text.count("pdated todo list"), 1)  # two todo calls, one phrase

    def test_summary_kinds_of_the_omp_table(self):
        vocab = vocabulary.Vocabulary.default()
        kinds = {"bash": "shell", "read": "reader", "edit": "editor", "write": "writer", "grep": "search",
                 "glob": "search", "find": "search", "todo": "phases", "wait": "wait", "task": "subagents",
                 "fetch": "page", "skill": "skill", "ls": None, "lsp": None, "eval": None, "nope": None}
        self.assertEqual({name: vocab.summary(name) for name in kinds}, kinds)


class OmpCarriesTheQwenAliases(unittest.TestCase):
    """The Qwen Code names are data in omp's table (`aliases`), resolved in one place, `Vocabulary.canonical_name`."""

    @staticmethod
    def _read_file_call():
        return call("read_file", {"path": "a.py"})

    def test_omp_resolves_the_aliases_and_grades_them_as_their_tool(self):
        omp = vocabulary.Vocabulary.default()
        names = {"read_file": "read", "read_many_files": "read", "write_file": "write", "replace": "edit",
                 "run_shell_command": "bash", "todo_write": "todo", "grep_search": "grep",
                 "list_directory": "glob", "web_fetch": "fetch", "read": "read", "nope": "nope"}
        self.assertEqual({n: omp.canonical_name(n) for n in names}, names)
        self.assertTrue(omp.covers("read_file"))
        self.assertEqual((omp.category(self._read_file_call()), omp.target(self._read_file_call())),
                         ("look", ("file", "a.py")))
        self.assertEqual((omp.role("write_file"), omp.summary("web_fetch"), omp.render("read_file")),
                         ("writer", "page", "view"))
        self.assertEqual(omp.category(call("web_fetch", {"url": "u"})), "fetch")
        self.assertEqual(omp.category(call("read_file", {"path": "proc://1"})), "wait")   # the wait rule: canonical
        # no other table, and no inline block, gets them implicitly
        inline = vocabulary.Vocabulary.from_checks({"vocabulary": {"tools": {"read": {"category": "look"}}}})
        for vocab in (inline, vocabulary.from_checks({"vocabulary": "claude-code"}),
                      vocabulary.from_checks({"vocabulary": "codex"})):
            self.assertFalse(vocab.covers("read_file"))
            self.assertEqual(vocab.canonical_name("read_file"), "read_file")
            self.assertEqual(vocab.category(self._read_file_call()), "read_file")

    def test_an_inline_entry_may_declare_its_own_aliases(self):
        vocab = vocabulary.Vocabulary.from_checks({"vocabulary": {"tools": {
            "Open": {"category": "look", "aliases": ["open_file", 7], "target": {"kind": "file", "arg": "path"}},
            "open_file": {"category": "change"}}}})
        self.assertEqual(vocab.canonical_name("open_file"), "open_file")   # a name the table has is never shadowed
        vocab = vocabulary.Vocabulary.from_checks({"vocabulary": {"tools": {
            "Open": {"category": "look", "aliases": ["open_file", 7], "target": {"kind": "file", "arg": "path"}}}}})
        self.assertEqual(vocab.canonical_name("open_file"), "Open")
        self.assertEqual(vocab.category(call("open_file", {"path": "a.py"})), "look")
        for bad in ("open", {"open": 1}, 5):   # not a list: no aliases, never one per character
            vocab = vocabulary.Vocabulary.from_checks({"vocabulary": {"tools": {"Open": {"aliases": bad}}}})
            self.assertEqual(vocab.aliases, {})

    def test_an_inline_vocabulary_naming_read_file_feeds_the_context_index(self):
        vocab = vocabulary.Vocabulary.from_checks({"vocabulary": {"tools": {
            "read_file": {"category": "look", "target": {"kind": "file", "arg": "path"}}}}})
        idx = context_checks.ContextIndex(vocab=vocab)
        idx.add_message(1, {"role": "assistant", "content": "", "tool_calls": [call("read_file", {"path": "a.py"})]})
        idx.add_message(2, {"role": "tool", "tool_call_id": "c_read_file", "content": "x = 1\n"})
        self.assertEqual(idx.seen_text("a.py"), ["x = 1\n"])
        omp = context_checks.ContextIndex(vocab=vocabulary.Vocabulary.default())   # omp keeps what it had
        omp.add_message(1, {"role": "assistant", "content": "", "tool_calls": [call("read_file", {"path": "a.py"})]})
        omp.add_message(2, {"role": "tool", "tool_call_id": "c_read_file", "content": "x = 1\n"})
        self.assertEqual(omp.seen_text("a.py"), ["x = 1\n"])

    @staticmethod
    def _verdict(declared, name):
        tools = [{"type": "function", "function": {"name": n, "description": n, "parameters": {
            "type": "object", "properties": {"path": {"type": "string"}}}}} for n in declared]
        case, _ = _make_fixture({}, [{"role": "system", "content": "s"}], [call(name, {"path": "a.py"})], tools)
        m = {"content": "", "text": "", "tool_calls": [call(name, {"path": "a.py"})]}
        verdict, reason = grading.grade(case, m)
        return verdict, reason, m

    def test_the_unknown_tool_check_still_reads_the_raw_name(self):  # passes-at-base: pins the raw-name schema lookup
        verdict, reason, m = self._verdict(["read"], "read_file")
        self.assertEqual(verdict, "FAIL")
        self.assertIn("read_file", reason)
        self.assertIn("unknown_tool", [n["code"] for n in m["notes"]])
        verdict, _, m = self._verdict(["read_file"], "read_file")
        self.assertNotIn("unknown_tool", [n["code"] for n in m["notes"]])
        self.assertNotEqual(verdict, "FAIL")


if __name__ == "__main__":
    unittest.main()
