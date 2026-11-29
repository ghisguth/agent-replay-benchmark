"""Golden corpus tests for bash parsing (bash_changes_files, programs) and conv-3 tool_category."""

import gzip
import json
import os
import sys
import unittest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import isolation  # noqa: E402,F401 imported for its side effect (test isolation)

from bench.cases import grading, replay, vocabulary  # noqa: E402 repo root is put on sys.path above
from tools import bash_corpus  # noqa: E402 repo root is put on sys.path above

CORPUS_PATH = os.path.join(ROOT, "tests", "data", "bash_corpus.jsonl.gz")
CATEGORIES_PATH = os.path.join(ROOT, "tests", "data", "conv3_tool_categories.json")
CONV3_PATH = os.path.join(ROOT, "fixtures", "conv-3.json.gz")
MAX_SHOW = 10


def _load_corpus():
    with gzip.open(CORPUS_PATH, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class BashCorpusTests(unittest.TestCase):
    def test_bash_corpus_golden(self):
        self.assertTrue(os.path.isfile(CORPUS_PATH), "missing golden corpus: %s" % CORPUS_PATH)
        rows = _load_corpus()
        self.assertGreater(len(rows), 0, "golden corpus is empty")
        diffs = []
        for row in rows:
            cmd = row["command"]
            got_changes = vocabulary.bash_changes_files(cmd)
            got_programs = list(vocabulary.programs(cmd))
            if got_changes != row["changes"] or got_programs != row["programs"]:
                diffs.append((cmd, (row["changes"], row["programs"]), (got_changes, got_programs)))
        if diffs:
            lines = ["%d differing command(s) out of %d (showing first %d):" % (len(diffs), len(rows), MAX_SHOW)]
            for cmd, old, new in diffs[:MAX_SHOW]:
                snippet = cmd.replace("\n", "\\n")
                if len(snippet) > 120:
                    snippet = snippet[:117] + "..."
                lines.append("  cmd=%r old=%r new=%r" % (snippet, old, new))
            self.fail("\n".join(lines))

    def test_conv3_tool_categories_golden(self):
        self.assertTrue(os.path.isfile(CATEGORIES_PATH), "missing golden categories: %s" % CATEGORIES_PATH)
        with open(CATEGORIES_PATH, encoding="utf-8") as f:
            expected = json.load(f)
        fixture = replay.load_fixture(CONV3_PATH)
        vocab = vocabulary.from_checks(replay.load_checks(CONV3_PATH))
        got = [[grading.entry_key(e), grading.tool_category(grading.calls_from(e.get("recorded_answer") or {}), vocab)]
               for e in fixture["turns"]]
        if got != expected:
            diffs = [(g, x) for g, x in zip(got, expected) if g != x]
            lines = ["%d differing turn(s) (got %d turns, expected %d):" % (len(diffs), len(got), len(expected))]
            for g, x in diffs[:MAX_SHOW]:
                lines.append("  got=%r expected=%r" % (g, x))
            self.fail("\n".join(lines))

    def test_scan_commands_rejects_pii(self):
        bash_corpus._scan_commands(["ls /Users/standard.analyst/code"])
        with self.assertRaises(ValueError):
            bash_corpus._scan_commands(["ls " + "/Users/" + "someone/code"])

    def test_encode_corpus_is_byte_reproducible(self):
        cmds = ["echo hi", "git status"]
        first = bash_corpus._encode_corpus(cmds)
        second = bash_corpus._encode_corpus(cmds)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
