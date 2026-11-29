"""tools/check_wheel.py: what a shipped wheel must and must not contain."""

import os
import sys
import tempfile
import unittest
import zipfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import check_wheel
import isolation  # noqa: F401 imported for its side effect (test isolation)

GOOD = {
    "replay_bench.py": "", "bench/fixtures/conv-3.json.gz": "x", "bench/fixtures/judge.json.gz": "x",
    "bench/fixtures/conv-3.checks.json": "{}", "bench/fixtures/refs/r.jsonl": "{}",
    "bench/fixtures/samples/s.jsonl": "{}",
    "agent_replay_benchmark-0.1.dist-info/entry_points.txt": "[console_scripts]\nreplay-bench = replay_bench:main\n",
}


class CheckWheel(unittest.TestCase):
    def wheel(self, files):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        path = os.path.join(d.name, "w.whl")
        with zipfile.ZipFile(path, "w") as z:
            for name, body in files.items():
                z.writestr(name, body)
        return path

    def test_a_good_wheel_has_no_problems(self):
        self.assertEqual(check_wheel.problems(self.wheel(GOOD)), [])
        self.assertEqual(check_wheel.sample_name(self.wheel(GOOD)), "s.jsonl")

    def test_missing_files_are_named(self):
        files = {k: v for k, v in GOOD.items() if k not in ("bench/fixtures/judge.json.gz", "replay_bench.py")}
        found = check_wheel.problems(self.wheel(files))
        self.assertIn("missing bench/fixtures/judge.json.gz", found)
        self.assertIn("missing replay_bench.py", found)

    def test_empty_refs_and_samples_dirs(self):
        files = {k: v for k, v in GOOD.items() if "refs/" not in k and "samples/" not in k}
        files.update({"bench/fixtures/refs/": "", "bench/fixtures/samples/": ""})  # bare directory entries
        found = check_wheel.problems(self.wheel(files))
        self.assertEqual(len(found), 2, found)

    def test_forbidden_top_level_dirs(self):
        files = dict(GOOD, **{"tests/test_x.py": "", "docs/a.md": "", "tools/t.py": ""})
        self.assertEqual(len(check_wheel.problems(self.wheel(files))), 3)

    def test_entry_point_and_size(self):
        files = dict(GOOD)
        del files["agent_replay_benchmark-0.1.dist-info/entry_points.txt"]
        self.assertIn("entry point 'replay-bench = replay_bench:main' not declared",
                      check_wheel.problems(self.wheel(files)))
        found = check_wheel.problems(self.wheel(GOOD), max_bytes=10)
        self.assertEqual(len(found), 1)
        self.assertIn("above the limit", found[0])

    def test_main_exit_codes(self):
        self.assertEqual(check_wheel.main([self.wheel(GOOD)]), 0)
        self.assertEqual(check_wheel.main([self.wheel(GOOD), "--max-bytes", "10"]), 1)
