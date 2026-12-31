"""tools/check.py: every check gets a red test (a seeded violation is reported) and a green one (clean input passes).

The checks run on tiny temporary git repositories; nothing here touches this checkout, a server or the network.
"""

import contextlib
import fnmatch
import gzip
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
import unittest.mock

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "tools"))
import check  # noqa: E402 the tools folder is put on the path above

RUFF = os.path.join(ROOT, ".venv", "bin", "ruff")
NOQA = "# no" + "qa"  # spelled in two pieces so that this file does not carry a bare marker itself
HOME = "/Us" + "ers/"
AT = "@"
ALLOW = "# arb-" + "allow"  # spelled in two pieces so that this file does not carry a waiver comment itself


PROBES = ("**Probe input:** an empty run; expected 0%, because nothing was sent — caught: 0%\n"
          "**Probe old/new:** two states at BASE and HEAD; expected only the new row — caught: only that\n")


def to_path(key):
    """A keyword name as a path: double underscores are folders, a trailing _md/_py/_txt/_json an extension."""
    return re.sub(r"_(md|py|txt|json)$", r".\1", key.replace("__", "/"))


class TempRepo:
    """A throwaway git repository with a few helpers."""

    def __init__(self):
        self.path = tempfile.mkdtemp(prefix="arb-test-")
        self.git("init", "-q", "-b", "main")
        self.git("config", "user.name", "Test")
        self.git("config", "user.email", "test" + AT + "example.com")
        self.git("config", "commit.gpgsign", "false")
        self.git("config", "core.autocrlf", "false")  # Git for Windows turns it on system-wide

    def git(self, *args):
        """Run git and return its stdout."""
        proc = subprocess.run(["git"] + list(args), cwd=self.path, capture_output=True, text=True, check=True)
        return proc.stdout.strip()

    def write(self, rel, text):
        """Write a file (creating folders)."""
        full = os.path.join(self.path, rel)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "w", encoding="utf-8", newline="") as f:  # "\n" stays one byte on Windows too
            f.write(text)

    def commit(self, subject, **files):
        """Write files given as path=text (see to_path), commit everything, return the sha."""
        for rel, text in files.items():
            self.write(to_path(rel), text)
        self.git("add", "-A")
        self.git("commit", "-q", "-m", subject)
        return self.git("rev-parse", "HEAD")

    def cleanup(self):
        """Remove the repository."""
        shutil.rmtree(self.path, ignore_errors=True)


class RepoCase(unittest.TestCase):
    """A repository with one base commit; the tests change the working tree on top of it."""

    def setUp(self):
        self.repo = TempRepo()
        self.addCleanup(self.repo.cleanup)
        self.scratch = tempfile.mkdtemp(prefix="arb-scratch-")
        self.addCleanup(shutil.rmtree, self.scratch, ignore_errors=True)
        self.base = self.repo.commit("chore: base", README_md="# T\n", AGENTS_md="# A\n", bench__grading_py="X = 1\n")

    def ctx(self):
        """A Ctx over the working tree against the base commit."""
        return check.Ctx(self.repo.path, self.base, ruff=RUFF, cache_dir=os.path.join(self.scratch, "cache"))

    def run_check(self, func, **files):
        """Write the files (path__with__double__underscores), then run a check on the working tree."""
        for rel, text in files.items():
            self.repo.write(to_path(rel), text)
        return func(self.ctx())

    def fails(self, findings, name=None):
        """The FAIL findings, optionally of one check."""
        return [f for f in findings if f[1] == "FAIL" and (name is None or f[0] == name)]

    def levels(self, findings):
        """The distinct levels the findings carry: there is no warning level any more."""
        return sorted({f[1] for f in findings})


@unittest.skipUnless(os.path.exists(RUFF), "needs .venv/bin/ruff")
class StrictRuffTest(RepoCase):
    """The strict ruff pass keeps only diagnostics on added lines."""

    def strict(self, **files):
        """Run the strict pass with the shipped configuration."""
        return self.run_check(check.check_ruff_strict, **files)

    def test_long_added_line_fails(self):
        found = self.strict(bench__mod_py="X = '%s'\n" % ("a" * 130))
        self.assertTrue(any(f[0] == "ruff-strict" and "E501" in f[4] and f[2] == "bench/mod.py" for f in found))

    def test_two_blank_lines_inside_a_body_fail(self):
        found = self.strict(bench__mod_py="def f():\n    a = 1\n\n\n    return a\n")
        self.assertTrue(any("E303" in f[4] for f in found))

    def test_old_function_grown_past_the_complexity_limit_fails(self):
        branches = "".join("    if a == %d:\n        return %d\n" % (i, i) for i in range(14))
        self.repo.commit("chore: old code", bench__old_py="def f(a):\n%s    return -1\n" % branches)
        self.base = self.repo.git("rev-parse", "HEAD")
        grown = branches + "".join("    if a == %d:\n        return %d\n" % (i, i) for i in range(14, 17))
        found = self.strict(bench__old_py="def f(a):\n%s    return -1\n" % grown)
        self.assertTrue(any("C901" in f[4] and f[3] == 1 for f in found), found)

    def test_old_complex_function_touched_but_not_grown_fails(self):
        branches = "".join("    if a == %d:\n        return %d\n" % (i, i) for i in range(17))
        self.repo.commit("chore: old code", bench__old_py="def f(a):\n%s    return -1\n" % branches)
        self.base = self.repo.git("rev-parse", "HEAD")
        found = self.strict(bench__old_py="def f(a):\n%s    return -2\n" % branches)
        self.assertEqual(self.levels(found), ["FAIL"])
        self.assertTrue(any("(was 18 at BASE)" in f[4] for f in self.fails(found, "ruff-strict")), found)

    def test_old_complex_function_that_grows_fails(self):
        branches = "".join("    if a == %d:\n        return %d\n" % (i, i) for i in range(17))
        self.repo.commit("chore: old code", bench__old_py="def f(a):\n%s    return -1\n" % branches)
        self.base = self.repo.git("rev-parse", "HEAD")
        found = self.strict(bench__old_py="def f(a):\n%s    if a == 99:\n        return 99\n    return -1\n" % branches)
        self.assertEqual(self.levels(found), ["FAIL"])
        self.assertTrue(any("(was 18 at BASE)" in f[4] for f in self.fails(found, "ruff-strict")), found)

    def test_old_complex_function_with_a_reasoned_waiver_passes(self):
        branches = "".join("    if a == %d:\n        return %d\n" % (i, i) for i in range(17))
        self.repo.commit("chore: old code", bench__old_py="def f(a):\n%s    return -1\n" % branches)
        self.base = self.repo.git("rev-parse", "HEAD")
        waived = "def f(a):  %s: C901 old debt, split in its own task\n%s    return -2\n" % (ALLOW, branches)
        self.assertEqual(self.strict(bench__old_py=waived), [])
        bare = "def f(a):  %s: C901\n%s    return -2\n" % (ALLOW, branches)
        self.assertEqual(self.levels(self.strict(bench__old_py=bare)), ["FAIL"])

    def test_old_complex_function_untouched_is_grandfathered(self):
        branches = "".join("    if a == %d:\n        return %d\n" % (i, i) for i in range(17))
        source = "def f(a):\n%s    return -1\n" % branches
        self.repo.commit("chore: old code", bench__old_py=source)
        self.base = self.repo.git("rev-parse", "HEAD")
        self.assertEqual(self.strict(bench__old_py=source + "\n\nY = 2\n"), [])

    def test_old_long_line_is_grandfathered(self):
        long_line = "X = '%s'\n" % ("a" * 130)
        self.repo.commit("chore: old code", bench__old_py=long_line)
        self.base = self.repo.git("rev-parse", "HEAD")
        self.assertEqual(self.strict(bench__old_py=long_line + "Y = 2\n"), [])

    def test_clean_new_code_passes(self):
        source = '"""Doc."""\n\n\ndef f(a):\n    """Return a."""\n    return a\n'
        self.assertEqual(self.strict(bench__mod_py=source), [])

    def test_a_reasoned_noqa_silences_the_rule(self):
        line = "X = '%s'  %s: E501 exact prompt text\n" % ("a" * 130, NOQA)
        self.assertEqual(self.strict(bench__mod_py=line), [])


class NoqaTest(RepoCase):
    """noqa comments name codes and give a reason."""

    def test_bare_noqa_fails(self):
        found = self.run_check(check.check_noqa, bench__mod_py="import os  %s\n" % NOQA)
        self.assertEqual([f[0] for f in self.fails(found)], ["noqa"])

    def test_codes_without_a_reason_fail(self):
        found = self.run_check(check.check_noqa, bench__mod_py="import os  %s: F401\n" % NOQA)
        self.assertEqual(len(self.fails(found, "noqa")), 1)

    def test_codes_with_a_reason_pass(self):
        found = self.run_check(check.check_noqa, bench__mod_py="import os  %s: F401 re-exported\n" % NOQA)
        self.assertEqual(found, [])

    def test_old_bare_noqa_is_grandfathered(self):
        self.repo.commit("chore: old", bench__old_py="import os  %s\n" % NOQA)
        self.base = self.repo.git("rev-parse", "HEAD")
        self.assertEqual(self.run_check(check.check_noqa, bench__old_py="import os  %s\nY = 1\n" % NOQA), [])


class MarkdownTest(RepoCase):
    """Markdown width, trailing space, split code spans and link definitions on added lines."""

    def md(self, text):
        """Run the Markdown check on a new file."""
        return self.fails(self.run_check(check.check_markdown, NOTES_md=text), "markdown")

    def test_long_line_fails(self):
        self.assertEqual(len(self.md("word " * 29 + "word\n")), 1)

    def test_split_code_span_fails(self):
        self.assertEqual(len(self.md("start `code\ncontinues` end\n")), 2)

    def test_missing_link_definition_fails(self):
        found = self.md("See [the doc][guide] and [other][].\n")
        self.assertEqual(len(found), 2)
        self.assertIn("guide", found[0][4])

    def test_trailing_whitespace_fails(self):
        self.assertEqual(len(self.md("text \n")), 1)

    def test_table_row_fence_url_and_front_matter_are_exempt(self):
        long_row = "| " + "cell " * 40 + "|"
        url_line = "Read https://example.com/" + "p" * 130
        fenced = "```\n" + "x " * 80 + "\n`odd\n```"
        front = "---\ndescription: " + "word " * 40 + "\n---"
        self.assertEqual(self.md("\n".join([front, long_row, url_line, fenced]) + "\n"), [])

    def test_defined_references_and_balanced_spans_pass(self):
        text = "See [the doc][guide], [guide][] and `code`.\n\n[guide]: https://example.com\n"
        self.assertEqual(self.md(text), [])

    def test_old_long_line_is_grandfathered(self):
        self.repo.commit("docs: old", OLD_md="word " * 30 + "\n")
        self.base = self.repo.git("rev-parse", "HEAD")
        self.assertEqual(self.fails(self.run_check(check.check_markdown, OLD_md="word " * 30 + "\nshort\n")), [])

    def test_wrap_text_splits_wide_lines_outside_code_spans_and_keeps_prefixes(self):
        wide = "> - " + ("word " * 20) + "`a long code span that must stay intact` tail words here\n"
        new, count = check.wrap_text("# " + ("h " * 70) + "\n" + wide + "| " + ("c " * 70) + "|\n")
        self.assertEqual(count, 1)
        lines = new.splitlines()
        self.assertEqual(lines[0], "# " + ("h " * 70))
        self.assertTrue(all(line.startswith("> ") for line in lines[1:-1]))
        self.assertTrue(all(line.count("`") % 2 == 0 for line in lines[1:-1]))
        self.assertEqual(lines[-1], "| " + ("c " * 70) + "|")

    def test_check_wrap_rewrites_file_and_lints_clean(self):
        path = os.path.join(self.repo.path, "NOTES.md")
        self.repo.write("NOTES.md", "word " * 30 + "\n")
        found = check.check_wrap(self.repo.path, [path])
        self.assertEqual(self.fails(found), [])
        self.assertIn("1 lines wrapped", found[0][4])
        with open(path, encoding="utf-8") as f:
            self.assertTrue(all(len(line) <= 120 for line in f.read().splitlines()))


class AstCheckTest(RepoCase):
    """The AST checks on bench/, tools/ and replay_bench.py."""

    def test_alias_of_a_module_attribute_fails(self):
        self.repo.commit("chore: grading", bench__grading_py="X = 1\n\n\ndef programs():\n    return 1\n")
        self.base = self.repo.git("rev-parse", "HEAD")
        source = "from bench import grading\n\nprograms = grading.programs\n"
        found = self.run_check(check.check_alias, bench__mod_py=source)
        self.assertEqual(len(self.fails(found, "alias")), 1)

    def test_alias_of_a_function_fails(self):
        found = self.run_check(check.check_alias, bench__mod_py="def real():\n    return 1\n\n\nnickname = real\n")
        self.assertEqual(len(self.fails(found, "alias")), 1)

    def test_plain_assignments_pass(self):
        source = "import os\n\nTHRESHOLD = 5\nSEP = os.sep\nJOINED = [1]\n"
        found = self.run_check(check.check_alias, bench__mod_py=source)
        self.assertEqual(found, [])

    def test_name_used_only_by_tests_fails(self):
        self.repo.write("tests/test_mod.py", "from bench import mod\n\nmod.helper_only()\n")
        found = self.run_check(check.check_test_only, bench__mod_py="def helper_only():\n    return 1\n")
        self.assertEqual(len(self.fails(found, "test-only")), 1)

    def test_name_used_nowhere_fails(self):
        found = self.run_check(check.check_test_only, bench__mod_py="def forgotten():\n    return 1\n")
        self.assertEqual([f[4] for f in self.fails(found, "test-only")], ["forgotten is used nowhere: dead code"])

    def test_name_used_by_the_product_passes(self):
        self.repo.write("tests/test_mod.py", "from bench import mod\n\nmod.helper_only()\n")
        self.repo.write("bench/user.py", "from bench import mod\n\nRESULT = mod.helper_only()\n")
        found = self.run_check(check.check_test_only, bench__mod_py="def helper_only():\n    return 1\n")
        self.assertEqual(found, [])

    def test_duplicate_constant_fails(self):
        self.repo.commit("chore: limit", bench__first_py="LIMIT = 5\n")
        self.base = self.repo.git("rev-parse", "HEAD")
        found = self.run_check(check.check_dup_const, bench__second_py="LIMIT = 6\n")
        self.assertEqual(len(self.fails(found, "dup-const")), 1)

    def test_new_constant_passes(self):
        self.repo.commit("chore: limit", bench__first_py="LIMIT = 5\n")
        self.base = self.repo.git("rev-parse", "HEAD")
        self.assertEqual(self.run_check(check.check_dup_const, bench__second_py="CAP = 6\n"), [])

    FUNC = ("def total(items):\n    result = 0\n    for item in items:\n        if item > 0:\n"
            "            result += item\n    return result\n")
    RENAMED = ("def sum_up(values):\n    acc = 0\n    for v in values:\n        if v > 0:\n"
               "            acc += v\n    return acc\n")
    OTHER = ("def describe(items):\n    names = []\n    for item in items:\n        names.append(str(item))\n"
             "    text = ', '.join(names)\n    print(text)\n    return len(names)\n")

    def test_renamed_copy_of_a_function_fails(self):
        self.repo.commit("chore: total", tools__orig_py=self.FUNC)
        self.base = self.repo.git("rev-parse", "HEAD")
        found = self.run_check(check.check_dup_func, bench__copy_py=self.RENAMED)
        self.assertEqual(len(self.fails(found, "dup-func")), 1)

    def test_different_function_passes(self):
        self.repo.commit("chore: total", tools__orig_py=self.FUNC)
        self.base = self.repo.git("rev-parse", "HEAD")
        self.assertEqual(self.run_check(check.check_dup_func, bench__other_py=self.OTHER), [])

    def test_getattr_with_a_default_fails(self):
        source = "def f(x):\n    return getattr(x, 'size', 0)\n"
        found = self.run_check(check.check_getattr_default, bench__mod_py=source)
        self.assertEqual([f[:2] for f in found], [("getattr-default", "FAIL")])

    def test_getattr_with_a_reasoned_waiver_passes(self):
        source = "def f(x):\n    return getattr(x, 'size', 0)  %s: getattr-default x is a foreign object\n" % ALLOW
        self.assertEqual(self.run_check(check.check_getattr_default, bench__mod_py=source), [])

    def test_two_new_copies_of_one_function_are_reported_once(self):
        found = self.run_check(check.check_dup_func, bench__first_py=self.FUNC, bench__second_py=self.RENAMED)
        self.assertEqual([(f[0], f[1], f[2]) for f in found], [("dup-func", "FAIL", "bench/second.py")])
        self.assertIn("bench/first.py:1", found[0][4])

    def test_a_reasoned_waiver_on_either_def_line_silences_a_copy(self):
        for first, second in ((self.FUNC, self.RENAMED), (self.RENAMED, self.FUNC)):
            for wrapped in (0, 1):
                texts = [first, second]
                texts[wrapped] = texts[wrapped].replace(":\n", ":  %s: dup-func mirrors the other on purpose\n" %
                                                        ALLOW, 1)
                found = self.run_check(check.check_dup_func, bench__first_py=texts[0], bench__second_py=texts[1])
                self.assertEqual(found, [])

    def test_a_waiver_without_a_reason_does_not_silence_a_copy(self):
        bare = self.FUNC.replace(":\n", ":  %s: dup-func\n" % ALLOW, 1)
        found = self.run_check(check.check_dup_func, bench__first_py=bare, bench__second_py=self.RENAMED)
        self.assertEqual(len(self.fails(found, "dup-func")), 1)

    def test_getattr_without_a_default_or_with_a_computed_name_passes(self):
        found = self.run_check(check.check_getattr_default,
                               bench__mod_py="def f(x, n):\n    return getattr(x, 'size'), getattr(x, n, 0)\n")
        self.assertEqual(found, [])


class WaiverTest(RepoCase):
    """An arb-allow comment needs a check that can be waived and a reason."""

    def allow(self, comment):
        """The findings of the waiver check on a file with one comment."""
        return self.run_check(check.check_allow, bench__mod_py="X = 1  %s\n" % comment)

    def test_a_reason_passes(self):
        self.assertEqual(self.allow(ALLOW + ": dup-func mirrors the other on purpose"), [])

    def test_no_reason_fails(self):
        found = self.allow(ALLOW + ": dup-func")
        self.assertEqual([f[:3] for f in found], [("arb-allow", "FAIL", "bench/mod.py")])
        self.assertIn("without a reason", found[0][4])

    def test_an_unknown_check_fails(self):
        found = self.allow(ALLOW + ": nonsense because")
        self.assertEqual([f[:2] for f in found], [("arb-allow", "FAIL")])
        self.assertIn("'nonsense'", found[0][4])

    def test_a_comment_without_a_colon_or_check_fails(self):
        self.assertEqual(len(self.allow(ALLOW)), 1)
        self.assertEqual(len(self.allow(ALLOW + " dup-func because")), 1)

    def test_an_old_bad_comment_is_grandfathered(self):
        self.repo.commit("chore: old", bench__old_py="X = 1  %s: nonsense\n" % ALLOW)
        self.base = self.repo.git("rev-parse", "HEAD")
        self.assertEqual(self.run_check(check.check_allow, bench__old_py="X = 1  %s: nonsense\nY = 2\n" % ALLOW), [])


class FixtureVocabularyTest(RepoCase):
    """Words of the replay fixtures must not be spelled out in grading code that did not already know them."""

    def setUp(self):
        super().setUp()
        content = "call the readFileTool then the grep-search-tool and web-fetch-page"
        text = json.dumps({"messages": [{"content": content}]})
        os.makedirs(os.path.join(self.repo.path, "fixtures"))
        with gzip.open(os.path.join(self.repo.path, "fixtures", "conv.json.gz"), "wt", encoding="utf-8") as f:
            f.write(text)
        self.repo.commit("fixture: add", bench__known_py="OLD = 'grep-search-tool'\n")
        self.base = self.repo.git("rev-parse", "HEAD")

    def test_a_fixture_word_in_new_grading_code_fails(self):
        found = self.run_check(check.check_fixture_vocab, bench__grading_py="X = 1\nTOOL = 'readFileTool'\n")
        self.assertEqual([f[4] for f in self.fails(found, "fixture-vocab")],
                         ["fixture vocabulary in grading code: readFileTool"])

    def test_a_word_already_in_bench_at_base_passes(self):
        found = self.run_check(check.check_fixture_vocab, bench__grading_py="X = 1\nTOOL = 'grep-search-tool'\n")
        self.assertEqual(found, [])

    def test_words_not_in_the_fixtures_and_tools_pass(self):
        self.assertEqual(self.run_check(check.check_fixture_vocab, bench__grading_py="X = 'someOtherName'\n"), [])
        self.assertEqual(self.run_check(check.check_fixture_vocab, tools__helper_py="T = 'readFileTool'\n"), [])

    def test_a_capitalised_word_is_not_cut_into_a_kebab_fragment(self):
        found = self.run_check(check.check_fixture_vocab, bench__grading_py="X = 'Web-fetch-page'\n")
        self.assertEqual(found, [])
        found = self.run_check(check.check_fixture_vocab, bench__grading_py="X = 'a web-fetch-page'\n")
        self.assertEqual(len(self.fails(found, "fixture-vocab")), 1)

    def test_the_decoded_fixture_text_is_cached(self):
        self.run_check(check.check_fixture_vocab, bench__grading_py="TOOL = 'readFileTool'\n")
        cached = os.listdir(os.path.join(self.scratch, "cache"))
        self.assertEqual(len(cached), 1)
        self.assertTrue(cached[0].startswith("fixture-"))


class HistoryTest(RepoCase):
    """BASE..HEAD: ancestry, merges, subjects and fixups."""

    def history(self):
        """Run the history check."""
        return check.check_history(self.ctx())

    def test_clean_history_passes(self):
        self.repo.commit("tools: add a thing", A_txt="a\n")
        self.assertEqual(self.history(), [])

    def test_base_that_is_not_an_ancestor_fails(self):
        tip = self.repo.commit("tools: tip", A_txt="a\n")
        self.repo.git("reset", "-q", "--hard", self.base)
        self.repo.commit("tools: other", B_txt="b\n")
        self.base = tip
        found = self.fails(self.history(), "history")
        self.assertIn("history rewritten since BASE", found[0][4])

    def test_merge_commit_fails(self):
        self.repo.git("checkout", "-q", "-b", "side")
        self.repo.commit("tools: side", S_txt="s\n")
        self.repo.git("checkout", "-q", "main")
        self.repo.commit("tools: main", M_txt="m\n")
        self.repo.git("merge", "-q", "--no-ff", "-m", "tools: merge side", "side")
        self.assertTrue(any("merge commit" in f[4] for f in self.fails(self.history(), "history")))

    def test_bad_subject_fails(self):
        self.repo.commit("Fixed the thing", A_txt="a\n")
        found = self.fails(self.history(), "history")
        self.assertEqual(len(found), 1)
        self.assertIn("Fixed the thing", found[0][4])

    def test_fixup_without_a_target_fails(self):
        self.repo.commit("fixup! tools: never existed", A_txt="a\n")
        found = self.fails(self.history(), "fixup")
        self.assertEqual(len(found), 1)
        self.assertIn("no target", found[0][4])

    def test_fixup_touching_a_path_missing_at_the_target_fails(self):
        self.repo.commit("tools: first", A_txt="a\n")
        self.repo.commit("tools: second", B_txt="b\n")
        self.repo.commit("fixup! tools: first", B_txt="changed\n")
        found = self.fails(self.history(), "fixup")
        self.assertEqual(len(found), 1)
        self.assertIn("B.txt", found[0][4])
        self.assertIn("autosquash will conflict", found[0][4])

    def test_fixup_of_a_file_the_target_has_and_added_files_pass(self):
        self.repo.commit("tools: first", A_txt="a\n")
        self.repo.commit("tools: second", B_txt="b\n")
        self.repo.commit("fixup! tools: first", A_txt="changed\n", C_txt="new\n")
        self.assertEqual(self.history(), [])


class ContentTest(RepoCase):
    """Documented options, personal data, redaction rules and tests."""

    PARSER = "parser.add_argument('--new-flag', help='x')\n"

    def test_undocumented_option_fails(self):
        found = self.run_check(check.check_cli_docs, replay_bench_py=self.PARSER)
        self.assertEqual(sorted(f[4] for f in self.fails(found, "cli-docs")),
                         ["option --new-flag is not documented in AGENTS.md",
                          "option --new-flag is not documented in README.md or docs/*.md"])

    def test_multiline_add_argument_option_on_later_line_fails(self):
        source = "parser.add_argument(\n    '-n',\n    '--new-flag',\n    help='x')\n"
        found = self.fails(self.run_check(check.check_cli_docs, replay_bench_py=source), "cli-docs")
        self.assertEqual([f[3] for f in found], [3, 3])

    def test_editing_help_on_existing_option_does_not_flag_it(self):  # passes-at-base: the call line was not edited
        old = "parser.add_argument(\n    '--old-flag',\n    help='x')\n"
        start = self.repo.commit("tools: parser", replay_bench_py=old)
        self.repo.write("replay_bench.py", old.replace("help='x'", "help='y'"))
        ctx = check.Ctx(self.repo.path, start, ruff=RUFF, cache_dir=os.path.join(self.scratch, "cache"))
        self.assertEqual(check.check_cli_docs(ctx), [])

    def test_the_means_and_do_lines_name_where_the_check_looked(self):
        means = check.MEANINGS["cli-docs"][0]
        self.assertIn("docs/*.md", means)
        self.assertIn("AGENTS.md", means)

    def test_option_documented_only_in_a_docs_page_passes(self):
        self.repo.write("docs/x.md", "# X\n\n`--new-flag` does x\n")
        self.repo.write("AGENTS.md", "# A\n\n- `--new-flag`: x\n")
        self.assertEqual(self.run_check(check.check_cli_docs, replay_bench_py=self.PARSER), [])

    def test_option_documented_in_a_docs_page_still_needs_agents_md(self):
        self.repo.write("docs/x.md", "# X\n\n`--new-flag` does x\n")
        found = self.fails(self.run_check(check.check_cli_docs, replay_bench_py=self.PARSER), "cli-docs")
        self.assertEqual([f[4] for f in found], ["option --new-flag is not documented in AGENTS.md"])

    def test_documented_option_passes(self):
        self.repo.write("README.md", "# T\n\n`--new-flag` does x\n")
        self.repo.write("AGENTS.md", "# A\n\n- `--new-flag`: x\n")
        self.assertEqual(self.run_check(check.check_cli_docs, replay_bench_py=self.PARSER), [])

    def test_a_prefix_of_a_documented_option_is_not_documented(self):
        self.repo.write("README.md", "# T\n\n`--new-flag-long`\n")
        self.repo.write("AGENTS.md", "# A\n\n`--new-flag-long`\n")
        self.assertEqual(len(self.run_check(check.check_cli_docs, replay_bench_py=self.PARSER)), 2)

    def test_home_path_of_a_real_user_fails(self):
        found = self.run_check(check.check_paths, NOTES_md="see %sbob/code/x\n" % HOME)
        self.assertEqual(len(self.fails(found, "paths")), 1)

    def test_placeholder_home_path_passes(self):
        self.assertEqual(self.run_check(check.check_paths, NOTES_md="see %sstandard.analyst/code\n" % HOME), [])

    def test_fixtures_are_not_scanned(self):
        self.assertEqual(self.run_check(check.check_paths, fixtures__data_txt="%sbob/x\n" % HOME), [])

    def test_real_email_fails(self):
        found = self.run_check(check.check_email, NOTES_md="write to bob%sbob.dev\n" % AT)
        self.assertEqual(len(self.fails(found, "email")), 1)

    def test_placeholder_emails_pass(self):
        text = "dev%sexample.com and 123+bob%susers.noreply.github.com and @decorator.name\n" % (AT, AT)
        self.assertEqual(self.run_check(check.check_email, NOTES_md=text), [])

    def test_a_line_matching_a_redaction_rule_fails_without_printing_it(self):
        self.repo.write("sources/redact.json", json.dumps([["Secret[A-Z]+", "PLACEHOLDER"]]))
        found = self.run_check(check.check_redact, NOTES_md="the SecretWORD is here\n")
        self.assertEqual(len(self.fails(found, "redact")), 1)
        self.assertIn("PLACEHOLDER", found[0][4])
        self.assertNotIn("SecretWORD", found[0][4])

    def test_no_redaction_file_or_no_match_passes(self):
        self.assertEqual(self.run_check(check.check_redact, NOTES_md="anything\n"), [])
        self.repo.write("sources/redact.json", json.dumps([["Secret[A-Z]+", "PLACEHOLDER"]]))
        self.assertEqual(self.run_check(check.check_redact, NOTES_md="nothing to see\n"), [])

    def test_bench_change_without_a_test_fails(self):
        found = self.run_check(check.check_tests_changed, bench__grading_py="X = 2\n")
        self.assertEqual([f[:2] for f in found], [("tests-changed", "FAIL")])

    def test_replay_bench_change_without_a_test_fails(self):
        found = self.run_check(check.check_tests_changed, replay_bench_py="X = 2\n")
        self.assertEqual([f[:2] for f in found], [("tests-changed", "FAIL")])

    def test_bench_change_with_a_test_passes(self):
        found = self.run_check(check.check_tests_changed, bench__grading_py="X = 2\n", tests__test_x_py="pass\n")
        self.assertEqual(found, [])

    def test_comment_only_bench_change_without_a_test_passes(self):
        found = self.run_check(check.check_tests_changed, bench__grading_py="# clarify\n\nX = 1\n")
        self.assertEqual(found, [])


class TestsFailAtBaseTest(RepoCase):
    """New tests must fail on the base commit."""

    def setUp(self):
        super().setUp()
        self.repo.commit("chore: buggy calc", calc_py="def add(a, b):\n    return a - b\n")
        self.base = self.repo.git("rev-parse", "HEAD")
        self.repo.write("calc.py", "def add(a, b):\n    return a + b\n")

    def run_base_check(self, test_source):
        """Write the test module and run the check."""
        self.repo.write("tests/test_calc.py", test_source)
        return check.check_tests_fail_at_base(self.ctx(), sys.executable, os.path.join(self.scratch, "wt"))

    TEMPLATE = ("import unittest\nimport calc\n\n\nclass CalcTest(unittest.TestCase):\n%s    def test_x(self):\n"
                "        self.assertEqual(calc.add(2, 3), %d)\n")

    def test_a_test_that_fails_at_base_passes_the_check(self):
        found = self.run_base_check(self.TEMPLATE % ("", 5))
        self.assertEqual(self.fails(found), [])

    def test_a_test_that_passes_at_base_fails_the_check(self):
        found = self.run_base_check(self.TEMPLATE % ("", -1))
        self.assertEqual(len(self.fails(found, "tests-fail-at-base")), 1)
        self.assertIn("test_calc.CalcTest.test_x", found[0][4])

    def test_a_reasoned_waiver_is_accepted_and_counted_apart(self):
        found = self.run_base_check(self.TEMPLATE % ("    # passes-at-base: pins the old behaviour\n", -1))
        self.assertEqual(self.fails(found), [])
        self.assertIn("0 tests fail at BASE, 1 waived", found[0][4])

    def test_test_only_change_returns_info_without_failing(self):
        self.repo.write("calc.py", "def add(a, b):\n    return a - b\n")
        found = self.run_base_check(self.TEMPLATE % ("", -1))
        self.assertEqual(self.fails(found), [])
        self.assertIn("test-only change", found[0][4])

    def test_run_quick_includes_tests_fail_at_base(self):
        self.repo.write("tests/test_calc.py", self.TEMPLATE % ("", -1))
        out = io.StringIO()
        report = check.Report(out=out)
        with unittest.mock.patch.object(check, "venv_tools", return_value=(sys.executable, "ruff")), \
                unittest.mock.patch.object(check, "QUICK_CHECKS", ()), \
                unittest.mock.patch.object(check, "WORK_DIR", os.path.join(self.scratch, "wt")):
            check.run_quick(report, self.repo.path, self.base)
        self.assertEqual(report.counts["tests-fail-at-base"]["FAIL"], 1)

    def test_an_edited_existing_test_is_not_held_to_it(self):
        self.repo.commit("chore: old test", tests__test_calc_py=self.TEMPLATE % ("", -1))
        self.base = self.repo.git("rev-parse", "HEAD")
        assertion = "        self.assertEqual"
        edited = (self.TEMPLATE % ("", -1)).replace(assertion, "        # edited\n" + assertion)
        found = self.run_base_check(edited)
        self.assertEqual(self.fails(found), [])

    def test_no_new_tests_is_fine_and_the_worktree_is_gone(self):
        self.assertEqual(self.fails(check.check_tests_fail_at_base(self.ctx(), sys.executable, self.scratch)), [])
        self.run_base_check(self.TEMPLATE % ("", 5))
        self.assertEqual(self.repo.git("worktree", "list").count("\n"), 0)


class AutosquashTest(RepoCase):
    """Fixup commits must autosquash cleanly into their targets."""

    def setUp(self):
        super().setUp()
        self.repo.commit("tools: first", f_txt="1\n2\n3\n", h_txt="x\n")
        self.repo.commit("tools: second", f_txt="1\nB\n3\n")

    def squash(self):
        """Run the autosquash check over the commits since the base."""
        return check.check_autosquash(self.ctx(), os.path.join(self.scratch, "wt"))

    def test_no_fixups_is_ok(self):
        self.assertEqual([f[4] for f in self.squash()], ["no fixups"])

    def test_a_clean_fixup_squashes(self):
        self.repo.commit("fixup! tools: first", h_txt="y\n")
        found = self.squash()
        self.assertEqual(self.fails(found), [])
        self.assertEqual(self.repo.git("worktree", "list").count("\n"), 0)
        self.assertEqual(self.repo.git("branch", "--list", "arb-autosquash-*"), "")

    def test_a_conflicting_fixup_fails_and_names_the_path(self):
        self.repo.commit("fixup! tools: first", f_txt="1\nC\n3\n")
        found = self.fails(self.squash(), "autosquash")
        self.assertEqual([f[2] for f in found], ["f.txt"])
        self.assertEqual(self.repo.git("worktree", "list").count("\n"), 0)

    def test_fixup_after_an_earlier_fixup_to_an_older_commit_squashes(self):
        self.repo.commit("fixup! tools: first", h_txt="y\n")
        start = self.repo.commit("tools: third", k_txt="k\n")
        self.repo.commit("fixup! tools: second", f_txt="1\nB\n4\n")
        ctx = check.Ctx(self.repo.path, start, ruff=RUFF, cache_dir=os.path.join(self.scratch, "cache"))
        found = check.check_autosquash(ctx, os.path.join(self.scratch, "wt"))
        self.assertEqual(self.fails(found), [])

    def test_a_conflicting_fixup_names_the_stopped_commit(self):
        sha = self.repo.commit("fixup! tools: first", f_txt="1\nC\n3\n")
        found = self.fails(self.squash(), "autosquash")
        short = self.repo.git("rev-parse", "--short", sha)
        self.assertEqual([f[4] for f in found], ["autosquash conflicts at %s fixup! tools: first" % short])


class TaskLevelHelpersTest(unittest.TestCase):
    """Pure helpers of the task level."""

    def test_diff_classification_counts_every_kind(self):
        base = ["plain a.jsonl R001 PASS ", "plain a.jsonl R002 WARN x", "plain a.jsonl R003 PASS ", "json {\"a\": 1}",
                "plain a.jsonl R004 PASS "]
        head = ["plain a.jsonl R001 FAIL boom", "plain a.jsonl R002 WARN y", "plain a.jsonl R003 PASS ",
                "json {\"a\": 2}", "plain a.jsonl R005 PASS "]
        kinds = check.classify_diff(base, head)
        self.assertEqual({k: len(v) for k, v in kinds.items()},
                         {"verdicts": 1, "reasons": 1, "json": 1, "cases": 1, "head-only": 1,
                          "skipped-at-base": 0})
        self.assertIn("PASS", kinds["verdicts"][0][1])
        self.assertEqual(kinds["cases"][0][0], "a.jsonl")
        self.assertIn("(absent)", kinds["cases"][0][1])
        self.assertIn("R005", kinds["head-only"][0][1])

    def test_invariant_jobs_have_the_same_names_whether_states_are_plain_or_gzipped(self):
        with tempfile.TemporaryDirectory() as plain, tempfile.TemporaryDirectory() as zipped:
            for root, ext in ((plain, ".jsonl"), (zipped, ".jsonl.gz")):
                os.makedirs(os.path.join(root, "fixtures", "refs"))
                os.makedirs(os.path.join(root, "fixtures", "samples"))
                for rel in (check.INVARIANT_REF, check.INVARIANT_LEFT):
                    open(os.path.join(root, rel + ext), "w", encoding="utf-8").close()
            names = [[(j[0], j[1]) for j in check.invariant_jobs(r)] for r in (plain, zipped)]
        self.assertEqual(names[0], names[1])
        self.assertIn("ref-step", [tag for tag, _ in names[1]])

    def test_identical_dumps_have_no_differences(self):
        lines = ["plain a R1 PASS ", "json {}", "skip ref all gone"]
        empty = {k: [] for k in check.CHANGE_KINDS + ("head-only", "skipped-at-base")}
        self.assertEqual(check.classify_diff(lines, lines), empty)

    def fails(self, findings):
        """The FAIL findings."""
        return [f for f in findings if f[1] == "FAIL"]

    def kinds(self, **found):
        """A classified difference with the given kinds (lists of (file, line))."""
        return dict({k: [] for k in check.CHANGE_KINDS + ("head-only", "skipped-at-base")}, **found)

    def test_unexpected_kinds_fail_and_expected_ones_do_not(self):
        kinds = self.kinds(verdicts=[("a", "x: A -> B")], reasons=[("a", "y: r -> s")])
        found = check.invariant_findings(kinds, {"reasons"}, 3.0, False)
        self.assertEqual([f[4].split()[1] for f in found if f[1] == "FAIL"], ["verdicts"])
        self.assertTrue(any(f[1] == "INFO" and "verdicts 1, reasons 1" in f[4] for f in found))
        self.assertEqual([f for f in check.invariant_findings(kinds, {"verdicts", "reasons"}, 3.0, True)
                          if f[1] == "FAIL"], [])

    def test_cases_only_at_head_are_a_note_and_stay_green(self):
        kinds = self.kinds(**{"head-only": [("new.jsonl", "plain new.jsonl R1: (absent) -> PASS")] * 3})
        found = check.invariant_findings(kinds, set(), 1.0, True)
        self.assertEqual(self.fails(found), [])
        self.assertIn("3 cases exist only at HEAD: new suites, flags or files", [f[4] for f in found])
        self.assertFalse(any("new.jsonl 3" in f[4] for f in found))
        verbose = check.invariant_findings(kinds, set(), 1.0, True, verbose=True)
        self.assertTrue(any("new.jsonl 3" in f[4] for f in verbose))

    def test_a_case_only_at_base_fails(self):
        base, head = ["plain a.jsonl R1 PASS ", "plain a.jsonl R2 PASS "], ["plain a.jsonl R1 PASS "]
        found = check.invariant_findings(check.classify_diff(base, head), set(), 1.0, False)
        self.assertEqual(len(self.fails(found)), 1)
        self.assertIn("1 cases differences vs BASE in a.jsonl 1", self.fails(found)[0][4])
        self.assertEqual(self.fails(check.invariant_findings(check.classify_diff(base, head), {"cases"}, 1.0, False)),
                         [])

    def test_a_changed_skip_line_fails_as_cases(self):
        kinds = check.classify_diff(["skip ref all rc=0: a"], ["skip ref all rc=1: b"])
        self.assertEqual([len(kinds[k]) for k in ("cases", "head-only", "skipped-at-base")], [1, 0, 0])

    def test_a_skip_line_new_at_head_fails_as_cases(self):
        kinds = check.classify_diff([], ["skip plain new.jsonl rc=1: boom"])
        self.assertEqual([len(kinds[k]) for k in ("cases", "head-only", "skipped-at-base")], [1, 0, 0])
        self.assertEqual(len(self.fails(check.invariant_findings(kinds, set(), 1.0, False))), 1)

    def test_jobs_base_could_not_run_are_a_note_and_stay_green(self):
        base = ["skip plain a.jsonl rc=2: invalid choice: 'json'", "skip plain b.jsonl rc=2: invalid choice: 'json'"]
        kinds = check.classify_diff(base, ["plain a.jsonl R1 PASS ", "plain b.jsonl R1 PASS "])
        found = check.invariant_findings(kinds, set(), 1.0, True)
        self.assertEqual(self.fails(found), [])
        self.assertIn("2 jobs could not run at BASE: rc=2: invalid choice: 'json'", [f[4] for f in found])
        self.assertEqual(len(kinds["head-only"]), 2)

    def test_a_skip_example_shows_the_reason_once(self):
        kinds = check.classify_diff(["skip ref all rc=0: a"], ["skip ref all rc=1: b"])
        found = check.invariant_findings(kinds, set(), 1.0, False)
        example = [f[4] for f in found if "->" in f[4]][0]
        self.assertEqual(example, "skip ref all: rc=0: a -> rc=1: b")

    def test_a_verdict_change_fails_until_expected_and_the_hint_names_the_kinds(self):
        kinds = check.classify_diff(["plain a.jsonl R1 PASS "], ["plain a.jsonl R1 FAIL boom"])
        found = check.invariant_findings(kinds, set(), 1.0, False)
        self.assertEqual(len(self.fails(found)), 1)
        self.assertIn("EXPECT_CHANGES=verdicts", [f[4] for f in found if "allow it" in f[4]][0])
        self.assertTrue(any("R1: PASS -> FAIL" in f[4] and "a.jsonl" in f[4] for f in found if f[1] == "INFO"))
        self.assertEqual(self.fails(check.invariant_findings(kinds, {"verdicts"}, 1.0, False)), [])

    def test_at_most_ten_examples_unless_verbose(self):
        entries = [("a.jsonl", "plain a.jsonl R%d: PASS -> FAIL" % i) for i in range(25)]
        kinds = self.kinds(verdicts=entries)
        short = check.invariant_findings(kinds, set(), 1.0, False)
        self.assertEqual(len([f for f in short if "->" in f[4]]), 10)
        self.assertEqual(len([f for f in check.invariant_findings(kinds, set(), 1.0, False, True) if "->" in f[4]]), 25)

    def test_case_lines_and_expect_parsing(self):
        doc = {"runs": [{"cases": [{"id": "R1", "verdict": "WARN", "reason": "a\nb"}]}]}
        self.assertEqual(check.case_lines("plain", "f", doc), ["plain f R1 WARN a\\nb"])
        self.assertEqual(check.parse_expect("verdicts, json"), {"verdicts", "json"})
        with self.assertRaises(check.UsageError):
            check.parse_expect("nope")

    def test_suite_output_is_graded_strictly(self):
        ok = "....\nRan 12 tests in 0.1s\n\nOK\n"
        self.assertEqual([f[1] for f in check.suite_findings("tests", 0, ok)], ["INFO"])
        bad = ("FAIL: test_a (m.C.test_a)\nERROR: test_b (m.C.test_b)\nRan 12 tests in 1s\n\n"
               "FAILED (failures=1, errors=1)\n")
        found = check.suite_findings("tests", 1, bad)
        self.assertEqual(len(found), 3)
        self.assertIn("failures=1, errors=1", found[0][4])
        self.assertTrue(check.suite_findings("tests", 1, "Traceback: nothing ran\n"))

    def test_added_lines_come_from_zero_context_hunks(self):
        diff = ("diff --git a/x.py b/x.py\n--- a/x.py\n+++ b/x.py\n@@ -1,0 +2,2 @@\n+a\n+++ b\n@@ -9 +11 @@\n-x\n+y\n"
                "diff --git a/gone.py b/gone.py\n--- a/gone.py\n+++ /dev/null\n@@ -1 +0,0 @@\n-z\n")
        self.assertEqual(check.parse_added(diff), {"x.py": {2, 3, 11}})

    def test_report_summary_and_verdict(self):
        self.addCleanup(check.configure, check.Clr.RST != "")
        check.configure(False)
        out = io.StringIO()
        report = check.Report(out)
        report.register(["quiet"])
        for name, finding in (("noqa", check.fail("noqa", "p.py", 3, "bare noqa")),
                              ("alias", check.fail("alias", "q.py", 4, "broken")),
                              ("tests", check.info("tests", "12 tests"))):
            report.record([name], [finding], 0.0)
        self.assertEqual(report.finish(), 1)
        text = out.getvalue()
        self.assertRegex(text, r"noqa +FAIL +1 +0.0s\n  p.py\n    3: bare noqa")
        self.assertRegex(text, r"alias +FAIL +1 +0.0s\n  q.py\n    4: broken")
        self.assertRegex(text, r"tests +INFO +1 +0.0s\n  info: 12 tests")
        self.assertRegex(text, r"quiet +ok +0 ")
        self.assertRegex(text, r"noqa +FAIL +1 ")
        self.assertRegex(text, r"tests +INFO +1 ")
        self.assertTrue(text.rstrip().endswith("check: RED (2 failures)"))
        green = io.StringIO()
        self.assertEqual(check.Report(green).finish(), 0)
        self.assertIn("check: GREEN", green.getvalue())


class OutputTest(unittest.TestCase):
    """What the printed report says: what a failure means, what to do, colors, width, the finding limit."""

    CHECKS = ["ruff", "ruff-strict", "noqa", "arb-allow", "markdown", "alias", "test-only", "dup-const", "dup-func",
              "getattr-default", "fixture-vocab", "history", "fixup", "cli-docs", "paths", "email", "redact",
              "tests-changed", "tests", "tests-py39", "integration", "tree-unchanged", "build-checks",
              "tests-fail-at-base", "invariants", "autosquash", "release-history", "changelog", "agents-size", "report"]

    def setUp(self):
        before = check.Clr.RST != ""
        self.addCleanup(check.configure, before)
        check.configure(False)

    def render(self, findings, verbose=False):
        """The finished report of some findings as text."""
        out = io.StringIO()
        report = check.Report(out, verbose=verbose)
        for name in dict.fromkeys(f[0] for f in findings):
            report.record([name], [f for f in findings if f[0] == name], 0.0)
        report.finish()
        return out.getvalue()

    def test_a_failed_check_says_what_it_means_and_what_to_do(self):
        text = self.render([check.fail("noqa", "p.py", 3, "bare noqa")])
        self.assertIn("  noqa: means: %s / do: %s" % check.MEANINGS["noqa"], text)

    def test_every_check_has_a_meaning_and_a_do_line_that_fit_the_width(self):
        for name in self.CHECKS + [n for names, _, _ in check.QUICK_CHECKS for n in names]:
            means, todo = check.MEANINGS[name]
            line = "  %s: means: %s / do: %s" % (name, means, todo)
            self.assertLessEqual(len(line), 120, name)

    def test_the_invariants_hint_is_printed_with_the_failure(self):
        kinds = check.classify_diff(["plain a.jsonl R1 PASS "], ["plain a.jsonl R1 FAIL boom"])
        text = self.render(check.invariant_findings(kinds, set(), 1.0, False))
        self.assertIn("EXPECT_CHANGES=verdicts", text)
        self.assertIn("invariants: means:", text)
        self.assertIn("do: if intended, set EXPECT_CHANGES", text)

    def test_no_escape_codes_without_a_terminal_or_with_no_color(self):
        class Tty(io.StringIO):
            def isatty(self):
                return True

        findings = [check.fail("noqa", "p.py", 3, "bare noqa"), check.info("tests", "12 tests")]
        self.assertFalse(check.setup_colors(io.StringIO(), {}))
        self.assertNotIn("\033", self.render(findings))
        self.assertFalse(check.setup_colors(Tty(), {"NO_COLOR": "1"}))
        self.assertNotIn("\033", self.render(findings))
        self.assertTrue(check.setup_colors(Tty(), {}))
        self.assertIn("\033", self.render(findings))

    def test_each_check_shows_what_it_runs_and_its_result_before_the_next_starts(self):
        class Flushed(io.StringIO):
            """Keeps what had been flushed: a pipe shows only that, getvalue() also shows what is still buffered."""
            flushed = ""
            history = ()

            def flush(self):
                self.flushed = self.getvalue()
                self.history += (self.flushed,)

        out = Flushed()
        report = check.Report(out)
        seen = []
        during = []

        def first():
            report.step("part two")
            during.append(out.flushed)
            return [check.fail("first", "p.py", 3, "bare noqa")]

        report.run(["first"], first, doing="scanning p.py")
        self.assertIn("> first: scanning p.py\n", during[0])
        self.assertTrue(any(h.endswith("> first: scanning p.py\n") for h in out.history))
        self.assertTrue(during[0].endswith("  . part two\n"))
        report.run(["second"], lambda: seen.append(out.flushed) or [], doing="running the second")
        self.assertEqual(len(seen), 1)
        self.assertIn("> first: scanning p.py\n", seen[0])
        self.assertRegex(seen[0], r"first +FAIL +1 +\d\.\ds\n  p.py\n    3: bare noqa\n")
        self.assertIn("> second: running the second\n", out.getvalue())
        self.assertRegex(out.getvalue(), r"second +ok +0 +\d\.\ds\n")

    def test_a_pipe_gets_lines_without_carriage_returns_or_escape_codes(self):
        out = io.StringIO()
        report = check.Report(out)
        report.run(["slow"], lambda: [check.info("slow", "done")], doing="working")
        report.step("second part")
        report.finish()
        self.assertNotIn("\r", out.getvalue())
        self.assertNotIn("\033", out.getvalue())
        self.assertIn("  . second part\n", out.getvalue())

    def test_a_terminal_gets_a_ticking_live_line_replaced_by_the_result(self):
        class Tty(io.StringIO):
            def isatty(self):
                return True

        out = Tty()
        report = check.Report(out)
        report.TICK = 0.05
        report.run(["slow"], lambda: time.sleep(0.4) or [], doing="working")
        text = out.getvalue()
        self.assertGreaterEqual(text.count("slow: working"), 4)
        self.assertGreaterEqual(text.count("\r"), 3)
        self.assertRegex(text.rsplit("\r", 1)[1], r"^slow +ok +0 +\d\.\ds\n$")
        self.assertNotIn("> slow", text)

    def test_the_live_line_of_every_check_ticks_shows_the_sub_step_and_overwrites_the_whole_line(self):
        class Tty(io.StringIO):
            def isatty(self):
                return True

        out = Tty()
        report = check.Report(out)
        report.TICK = 0.05

        def first():
            report.step("part two")
            time.sleep(0.3)
            return []

        with unittest.mock.patch("shutil.get_terminal_size", return_value=os.terminal_size((80, 24))):
            report.run(["first"], first, doing="a longer description of the first check's work")
            report.started = time.time() - 100  # a start time that begin must replace, not keep
            report.run(["second"], lambda: time.sleep(0.3) or [], doing="working")
        parts = out.getvalue().split("\r")
        live = [p for p in parts if p.startswith(("first:", "second:"))]
        self.assertTrue(any(p.startswith("first: part two") for p in live))
        self.assertGreaterEqual(len([p for p in live if p.startswith("second: working")]), 3)
        self.assertEqual({len(p) for p in live}, {79})
        self.assertTrue(all(re.match(r"^(first: part two|second: working) +[01]s +$", p) or
                            p.startswith("first: a longer description") for p in live), live[:3])
        self.assertTrue(all(re.match(r"^second: working  [01]s +$", p) for p in live if p.startswith("second")))
        self.assertRegex(out.getvalue(), r"second +ok +0 +0\.[3-9]s")
        self.assertEqual(check.Report.TICK, 1.0)
        before = len(out.getvalue())
        time.sleep(0.2)
        self.assertEqual(len(out.getvalue()), before)
        report.finish()
        self.assertEqual(len(re.findall(r"second +ok +0 +0\.[3-9]s", out.getvalue())), 2)

    def test_a_narrow_terminal_keeps_the_live_line_within_its_width(self):
        class Tty(io.StringIO):
            def isatty(self):
                return True

        out = Tty()
        with unittest.mock.patch("shutil.get_terminal_size", return_value=os.terminal_size((15, 24))):
            check.Report(out).run(["noqa"], list, doing="a long description of the work")
        self.assertLessEqual(max(len(part) for part in out.getvalue().split("\r")[:-1]), 14)
        self.assertEqual(check.clip("noqa: first slow  3s", 1), "n")
        self.assertEqual(check.clip("abcdefgh", 6), "abc...")

    def test_no_line_is_wider_than_120_columns(self):
        findings = [check.fail("noqa", "p/" * 70 + "x.py", 3, "very long message " * 20),
                    check.fail("alias", "", 0, "long " * 60), check.info("tests", "note " * 60)]
        lines = self.render(findings).splitlines()
        self.assertLessEqual(max(len(line) for line in lines), 120)
        self.assertTrue(any(line.endswith("...") for line in lines))

    def test_findings_are_grouped_by_file_and_limited_to_ten_unless_verbose(self):
        findings = [check.fail("noqa", "a.py" if i % 2 else "b.py", i + 1, "problem %d" % i) for i in range(14)]
        text = self.render(findings)
        self.assertEqual(text.count("  a.py\n"), 1)
        self.assertEqual(text.count("  b.py\n"), 1)
        self.assertEqual(text.count("problem"), 10)
        self.assertIn("... 4 more, -v shows all", text)
        full = self.render(findings, verbose=True)
        self.assertEqual(full.count("problem"), 14)
        self.assertNotIn("more, -v", full)


class BaseAndStampTest(RepoCase):
    """BASE resolution, the start refusal, the stamp and the report validation."""

    def test_base_resolution_order(self):
        self.repo.git("checkout", "-q", "-b", "feature")
        second = self.repo.commit("tools: second", A_txt="a\n")
        path = self.repo.path
        self.assertEqual(check.resolve_base(path, second, {"BASE": self.base})[1], "--base")
        self.assertEqual(check.resolve_base(path, None, {"BASE": self.base}), (self.base, "env BASE"))
        self.assertEqual(check.resolve_base(path, None, {})[1], "merge-base HEAD main")
        check.write_arb(path, "base", second)
        self.assertEqual(check.resolve_base(path, None, {}), (second, "arb/base file"))
        with self.assertRaises(check.UsageError):
            check.resolve_base(path, "no-such-ref", {})

    def start(self, name=None, base=None):
        """check.py start on the test repository: (exit code, output)."""
        args = check.build_parser().parse_args(["start"] + (["--name=" + name] if name else [])
                                               + (["--base", base] if base else []))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = check.command_start(self.repo.path, args)
        return code, out.getvalue()

    def test_start_refuses_a_dirty_tree_and_records_a_clean_one(self):
        self.addCleanup(shutil.rmtree, os.path.join(check.WORK_ROOT, os.path.basename(self.repo.path)), True)
        self.repo.write("dirty.txt", "x\n")
        self.assertEqual(self.start()[0], 1)
        os.remove(os.path.join(self.repo.path, "dirty.txt"))
        self.assertEqual(self.start()[0], 0)
        self.assertEqual(check.read_arb(self.repo.path, "base"), self.base)

    def test_start_task_clears_the_last_tasks_markers_and_makes_the_folders(self):
        work = os.path.join(check.WORK_ROOT, os.path.basename(self.repo.path))
        self.addCleanup(shutil.rmtree, work, True)
        check.write_arb(self.repo.path, "base", "0" * 40)  # a stale BASE from an earlier task
        check.write_arb(self.repo.path, "check-task.pass", self.base)
        check.write_arb(self.repo.path, "code-go", self.base)
        code, out = self.start(name="fix-abc123-1")
        self.assertEqual(code, 0, out)
        self.assertEqual(check.read_arb(self.repo.path, "base"), self.base)
        self.assertIsNone(check.read_arb(self.repo.path, "check-task.pass"))
        self.assertIsNone(check.read_arb(self.repo.path, "code-go"))
        self.assertIn("cleared the previous task's check-task.pass, code-go", out)
        self.assertIn("(main)", out)  # the branch the task starts on
        for folder in ("runs", "briefs", "worktrees"):
            self.assertTrue(os.path.isdir(os.path.join(work, folder)), folder)
        run_dir = os.path.join(work, "runs", "fix-abc123-1")
        self.assertTrue(os.path.isdir(run_dir))
        self.assertIn("R=%s\n" % run_dir, out)
        # a second start has nothing to clear, and without --name prints no run dir
        code, out = self.start()
        self.assertNotIn("cleared", out)
        self.assertNotIn("R=", out)

    def test_start_task_refuses_a_run_id_that_is_not_a_file_name(self):
        for bad in ("../x", "a/b", "-x", "a b"):
            with self.assertRaises(check.UsageError, msg=bad):
                self.start(name=bad)
        self.assertIsNone(check.read_arb(self.repo.path, "base"))  # nothing written before the refusal

    def verdict(self, text):
        """A verdict file outside the repository."""
        path = os.path.join(self.scratch, "verdict.md")
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        return path

    def test_stamp_refuses_a_no_go_file(self):
        ok, message = check.check_stamp(self.repo.path, self.verdict("**Verdict:** CODE-NO-GO\n"))
        self.assertFalse(ok)
        self.assertIn("CODE-GO", message)
        self.assertIsNone(check.read_arb(self.repo.path, "code-go"))

    def test_stamp_refuses_a_dirty_tree(self):
        self.repo.write("dirty.txt", "x\n")
        self.assertFalse(check.check_stamp(self.repo.path, self.verdict("Verdict: CODE-GO\n"))[0])

    def test_stamp_records_head_for_both_spellings(self):
        for text in ("**Verdict:** CODE-GO\n**Experiment:** broke X\n",
                     "Verdict: CODE-GO\nExperiment: broke X\n",
                     "**Verdict: CODE-GO**\n**Experiment:** broke X\n"):
            whole = "%s**Reviewed:** %s\n%s" % (text, self.base[:8], PROBES)
            self.assertEqual(check.check_stamp(self.repo.path, self.verdict(whole)),
                             (True, "code-go recorded for %s" % self.base[:8]), text)
        self.assertEqual(check.read_arb(self.repo.path, "code-go"), self.base)

    def go(self, reviewed=None, probes=PROBES):
        """A verdict file with everything a CODE-GO needs."""
        return self.verdict("**Verdict:** CODE-GO\n**Reviewed:** %s\n**Experiment:** broke X\n%s"
                            % ((reviewed or self.base)[:8], probes))

    def test_a_go_for_older_code_is_not_stamped(self):
        self.repo.commit("docs: words only", docs__a_md="a\n")
        self.assertTrue(check.check_stamp(self.repo.path, self.go())[0])
        head = self.repo.commit("tools: a fix after the GO", bench__more_py="Y = 2\n")
        ok, message = check.check_stamp(self.repo.path, self.go())
        self.assertFalse(ok)
        self.assertIn("bench/more.py changed since", message)
        self.assertTrue(check.check_stamp(self.repo.path, self.go(head))[0])
        self.assertIn("not an ancestor", check.check_stamp(self.repo.path, self.go("0" * 40))[1])

    def test_a_go_needs_both_probes_and_none_escaped(self):
        first, second = PROBES.splitlines(True)
        for probes, name in ((second, "Probe input"), (first, "Probe old/new"),
                             (PROBES.replace("expected 0%", "it is 0%"), "Probe input"),
                             (first.replace("caught:", "escaped:") + second, "Probe input")):
            found = self.fails(check.check_verdict(self.go(probes=probes)))
            self.assertEqual([name in f[4] for f in found], [True], found)
        self.assertEqual(check.check_verdict(self.go()), [])

    def test_a_verdict_shows_its_findings_whole(self):
        lines = check.section_lines([check.fail("verdict", "f.md", 0, "word " * 60 + "END")], True)
        self.assertTrue(len(lines) > 2 and "END" in lines[-1] and "..." not in "".join(lines), lines)
        args = check.build_parser().parse_args(["verdict", "-v", "f.md"])
        self.assertTrue(args.verbose)

    def test_a_spec_brief_starts_only_after_its_review(self):
        work = os.path.join(self.scratch, "work")
        briefs = os.path.join(work, os.path.basename(self.repo.path), "briefs")
        os.makedirs(briefs)
        brief, review = os.path.join(briefs, "07-x.md"), os.path.join(briefs, "07-x.review.md")

        def write(path, text):
            with open(path, "w", encoding="utf-8") as f:
                f.write(text)

        def started(name="07-x"):
            with unittest.mock.patch.object(check, "WORK_ROOT", work):
                return self.start(name=name)

        write(brief, "# 07: x\n")
        code, out = started()
        self.assertEqual((code, "has no review" in out), (1, True), out)
        self.assertIsNone(check.read_arb(self.repo.path, "base"))  # nothing written before the refusal
        blob = self.repo.git("hash-object", brief).strip()[:12]
        head = "## Round %d — brief %s (first pass)\n**BRIEF:** %s\n"
        write(review, head % (1, blob, "GO") + head % (2, blob, "NO-GO"))
        self.assertIn("is no GO", started()[1])
        write(review, head % (1, blob, "NO-GO") + head % (2, blob, "GO"))
        self.assertEqual(started()[0], 0)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(check.command_brief(self.repo.path, brief), 0)
        self.assertEqual(out.getvalue(), "brief %s\nready to start\n" % blob)
        write(brief, "# 07: x, amended\n")
        self.assertIn("changed since its review", started()[1])
        write(os.path.join(briefs, "fix-abc123-1.md"), "# fix\n")
        self.assertEqual(started("fix-abc123-1")[0], 0)  # the orchestrator's own brief from an issue text
        self.assertEqual(started("no-brief")[0], 0)

    def test_omp_denies_what_claude_code_denies(self):
        with open(os.path.join(ROOT, ".claude", "settings.json"), encoding="utf-8") as f:
            denied = json.load(f)["permissions"]["deny"]
        with open(os.path.join(ROOT, ".omp", "config.yml"), encoding="utf-8") as f:
            rules = re.findall(r'\{match: "([^"]+)", approval: deny\}', f.read())
        self.assertEqual([d for d in denied if d[len("Bash("):-1] not in rules], [])
        for command, blocked in (("git -C /tmp/x push origin main", True), ("git -C /tmp/x rebase main", True),
                                 ("git -C /tmp/x commit -m 'tools: deny a push'", False), ("git status", False)):
            self.assertEqual(any(fnmatch.fnmatchcase(command, r) for r in rules), blocked, command)

    def test_stamp_and_verdict_refuse_missing_experiment(self):
        path = self.verdict("**Verdict:** CODE-GO\n**Reviewed:** %s\n%s" % (self.base[:8], PROBES))
        ok, message = check.check_stamp(self.repo.path, path)
        self.assertFalse(ok)
        self.assertIn("Experiment:", message)
        self.assertEqual(len(self.fails(check.check_verdict(path), "verdict")), 1)

    def prepare_report(self, quote="the experiment ran for three minutes straight and nothing broke"):
        """Markers, falsifier files and a report; returns (report path, run dir)."""
        run_dir = os.path.join(self.scratch, "run")
        os.makedirs(run_dir)
        head = check.head_sha(self.repo.path)
        check.write_arb(self.repo.path, "check-task.pass", head)
        check.write_arb(self.repo.path, "code-go", head)
        files = {"falsifier-code.md": "**Verdict:** CODE-GO\n**Reviewed:** %s\n**Experiment:** the experiment ran for\n"
                                      "three minutes straight and nothing broke\n%s" % (head[:8], PROBES)}
        for name, text in files.items():
            with open(os.path.join(run_dir, name), "w", encoding="utf-8") as f:
                f.write(text)
        report = os.path.join(self.scratch, "report.md")
        with open(report, "w", encoding="utf-8") as f:
            f.write('Done at %s.\n\n> **Experiment:** *"%s"*\n' % (head[:8], quote))
        return report, run_dir

    def test_a_complete_report_passes(self):
        report, run_dir = self.prepare_report()
        self.assertEqual(self.fails(check.check_report(self.repo.path, report, run_dir)), [])

    def test_a_missing_marker_fails(self):
        report, run_dir = self.prepare_report()
        os.remove(check.arb_file(self.repo.path, "check-task.pass"))
        found = self.fails(check.check_report(self.repo.path, report, run_dir), "report")
        self.assertTrue(any("check-task.pass" in f[4] for f in found))

    def test_a_marker_for_another_commit_fails(self):
        report, run_dir = self.prepare_report()
        check.write_arb(self.repo.path, "check-task.pass", "0" * 40)
        self.assertTrue(self.fails(check.check_report(self.repo.path, report, run_dir)))

    def test_a_mismatched_quote_fails(self):
        report, run_dir = self.prepare_report(quote="something the falsifier never wrote down")
        found = self.fails(check.check_report(self.repo.path, report, run_dir), "report")
        self.assertTrue(any(f[4].startswith("quote not found in the falsifier files:") for f in found))

    def test_truncated_experiment_fails(self):
        report, run_dir = self.prepare_report(quote="the experiment ran for three minutes")
        found = self.fails(check.check_report(self.repo.path, report, run_dir), "report")
        self.assertTrue(any("whole paragraph" in f[4] for f in found))

    def test_report_refuses_unreachable_commit_sha(self):
        self.repo.git("checkout", "-q", "-b", "side")
        side_sha = self.repo.commit("chore: side branch", side_txt="x\n")
        self.repo.git("checkout", "-q", "main")
        report, run_dir = self.prepare_report()
        with open(report, "a", encoding="utf-8") as f:
            f.write("Also see %s.\n" % side_sha[:8])
        found = self.fails(check.check_report(self.repo.path, report, run_dir), "report")
        self.assertTrue(any(side_sha[:8] in f[4] and "not reachable" in f[4] for f in found))

    def test_code_changed_after_the_stamp_fails(self):
        report, run_dir = self.prepare_report()
        self.repo.commit("tools: later", bench__more_py="Y = 2\n")
        head = check.head_sha(self.repo.path)
        check.write_arb(self.repo.path, "check-task.pass", head)
        with open(report, "w", encoding="utf-8") as f:
            f.write('at %s\n> **Experiment:** *"the experiment ran for three minutes straight and nothing broke"*\n'
                    % head[:8])
        found = self.fails(check.check_report(self.repo.path, report, run_dir), "report")
        self.assertEqual([f[2] for f in found], ["bench/more.py"])

    def test_a_report_without_the_head_sha_or_files_fails(self):
        report, run_dir = self.prepare_report()
        with open(report, "w", encoding="utf-8") as f:
            f.write("no sha here\n")
        os.remove(os.path.join(run_dir, "falsifier-code.md"))
        found = [f[4] for f in self.fails(check.check_report(self.repo.path, report, run_dir))]
        self.assertTrue(any("HEAD's sha" in m for m in found))
        self.assertTrue(any("Verdict: CODE-GO" in m for m in found))

    def test_work_dir_is_scoped_by_checkout_basename(self):
        self.assertEqual(check.WORK_DIR, os.path.join("/tmp/agent-replay-benchmark", os.path.basename(check.ROOT),
                                                      "worktrees"))
        self.assertEqual(check.CACHE_DIR, "/tmp/agent-replay-benchmark/cache")

    def test_report_passes_with_falsifier_code_only_and_needs_experiment(self):
        report, run_dir = self.prepare_report()
        self.assertEqual(self.fails(check.check_report(self.repo.path, report, run_dir)), [])
        with open(os.path.join(run_dir, "falsifier-code.md"), "w", encoding="utf-8") as f:
            f.write("**Verdict:** CODE-GO\n")
        found = [f[4] for f in self.fails(check.check_report(self.repo.path, report, run_dir))]
        self.assertTrue(any("Experiment:" in m for m in found))

    def test_red_run_kept_and_unchanged_rerun_requires_gate_reruns_cause(self):
        check.write_arb(self.repo.path, "base", self.base)
        rep = check.Report(out=io.StringIO())
        rep.run(["tests"], lambda: [check.fail("tests", "", 0, "1 failed")])
        kept = check.keep_red_run(self.repo.path, "task", self.base, rep, "failed output\n")
        self.assertTrue(os.path.isfile(kept))
        log_name = os.path.basename(kept)
        report, run_dir = self.prepare_report()
        found = self.fails(check.check_report(self.repo.path, report, run_dir), "report")
        self.assertTrue(any(log_name in f[4] and "Gate reruns" in f[4] for f in found))
        with open(report, "a", encoding="utf-8") as f:
            f.write("\n## Gate reruns\n- %s:\n" % log_name)
        self.assertTrue(self.fails(check.check_report(self.repo.path, report, run_dir), "report"))
        with open(report, "a", encoding="utf-8") as f:
            f.write("- %s: transient port conflict on mock server\n" % log_name)
        self.assertEqual(self.fails(check.check_report(self.repo.path, report, run_dir), "report"), [])

    def test_start_task_sweeps_stale_scratch_worktrees_and_keeps_others(self):
        wt_root = os.path.join(self.scratch, "work", os.path.basename(self.repo.path), "worktrees")
        os.makedirs(wt_root)
        falsify_wt = os.path.join(wt_root, "falsify-old")
        undo_dir = os.path.join(wt_root, "undo-leftover")
        keep_wt = os.path.join(wt_root, "inspect-base")
        self.repo.git("worktree", "add", "--detach", falsify_wt, "HEAD")
        self.repo.git("worktree", "add", "--detach", keep_wt, "HEAD")
        os.makedirs(undo_dir)
        args = check.build_parser().parse_args(["start"])
        with unittest.mock.patch.object(check, "WORK_ROOT", os.path.join(self.scratch, "work")):
            code = check.command_start(self.repo.path, args)
        self.assertEqual(code, 0)
        self.assertFalse(os.path.exists(falsify_wt))
        self.assertFalse(os.path.exists(undo_dir))
        self.assertTrue(os.path.exists(keep_wt))
        self.repo.git("worktree", "remove", "--force", keep_wt)


class ReleaseChecksTest(RepoCase):
    """CHANGELOG against pyproject, AGENTS.md size, fixup subjects."""

    def test_changelog_matches_pyproject(self):
        self.repo.write("pyproject.toml", '[project]\nversion = "1.2.3"\n')
        self.repo.write("CHANGELOG.md", "# Changelog\n\n## [Unreleased]\n\n## [1.2.3] - 2026\n")
        self.assertEqual(self.run_check(check.check_changelog), [])

    def test_changelog_that_is_behind_fails(self):
        self.repo.write("pyproject.toml", '[project]\nversion = "1.2.4"\n')
        found = self.run_check(check.check_changelog, CHANGELOG_md="# Changelog\n\n## [1.2.3] - 2026\n")
        self.assertEqual(len(self.fails(found, "changelog")), 1)

    def test_agents_size_boundary_is_24000_bytes_and_in_quick(self):
        self.assertIn(("agents-size",), [names for names, _func, _doing in check.QUICK_CHECKS])
        untouched = check.Ctx(self.repo.path, self.base, added={})
        self.repo.write("AGENTS.md", "x" * 23999 + "\n")
        self.assertEqual(check.check_agents_size(untouched), [])
        self.repo.write("AGENTS.md", "x" * 24000)
        edited = check.Ctx(self.repo.path, self.base, added={"AGENTS.md": {1}})
        self.assertEqual([f[1] for f in check.check_agents_size(edited)], ["INFO"])
        self.repo.write("AGENTS.md", "x" * 24001)
        self.assertEqual(len(self.fails(check.check_agents_size(untouched), "agents-size")), 1)

    def test_fixup_subjects_fail_in_a_release(self):
        self.repo.commit("tools: a", A_txt="a\n")
        self.repo.commit("fixup! tools: a", A_txt="b\n")
        self.assertEqual(len(self.fails(check.check_release_history(self.ctx()), "release-history")), 1)

    def test_a_squashed_history_passes_a_release(self):
        self.repo.commit("tools: a", A_txt="a\n")
        self.assertEqual(check.check_release_history(self.ctx()), [])


if __name__ == "__main__":
    unittest.main()
