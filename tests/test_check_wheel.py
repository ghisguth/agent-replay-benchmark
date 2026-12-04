"""tools/check_wheel.py: what a shipped wheel must and must not contain."""

import fnmatch
import json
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
    "bench/fixtures/conv-3.checks.json": "{}", "bench/fixtures/refs/r.jsonl.gz": "{}",
    "bench/fixtures/samples/s_coding-quickstart_t0.6.jsonl.gz": "{}",
    "bench/fixtures/baselines/b_canary.jsonl.gz": "{}",
    "agent_replay_benchmark-0.1.dist-info/entry_points.txt": "[console_scripts]\nreplay-bench = replay_bench:main\n",
}
VISION_ASSETS = ["bench/cases/vision_assets/" + name for name in (
    "vs06_terminal.png", "vs07_mugs.jpg", "vs08_mugs_rotated.jpg", "vs09_tea_can.jpg", "vs10_preferences.png",
    "vs11_sign.jpg")]
GOOD.update(dict.fromkeys(VISION_ASSETS, "x"))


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
        self.assertEqual(check_wheel.sample_name(self.wheel(GOOD)), "s_coding-quickstart_t0.6.jsonl.gz")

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

    def test_the_baselines_must_ship_gzipped(self):
        files = {k: v for k, v in GOOD.items() if "baselines/" not in k}
        self.assertEqual(check_wheel.problems(self.wheel(files)), ["no file under bench/fixtures/baselines/"])
        files["bench/fixtures/baselines/b_canary.jsonl"] = "{}"
        self.assertIn("bench/fixtures/baselines/b_canary.jsonl must be gzipped (.jsonl.gz)",
                      check_wheel.problems(self.wheel(files)))

    def test_only_gzipped_states_and_quickstart_samples_ship(self):
        files = dict(GOOD, **{"bench/fixtures/refs/plain.jsonl": "{}",
                              "bench/fixtures/samples/x_coding-large_t0.6.jsonl.gz": "x"})
        found = check_wheel.problems(self.wheel(files))
        self.assertEqual(found, ["bench/fixtures/refs/plain.jsonl must be gzipped (.jsonl.gz)",
                                 "bench/fixtures/samples/x_coding-large_t0.6.jsonl.gz is a repository-only sample "
                                 "(only quickstart ones ship)"])

    def test_the_vision_images_must_ship(self):
        files = {k: v for k, v in GOOD.items() if k != VISION_ASSETS[2]}
        self.assertEqual(check_wheel.problems(self.wheel(files)), ["missing " + VISION_ASSETS[2]])
        self.assertEqual([n for n in check_wheel.REQUIRED if "vision_assets" in n], VISION_ASSETS)
        self.assertEqual(check_wheel.MAX_BYTES, 7_000_000)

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

    def test_the_source_distribution_never_carries_run_outputs_or_raw_inputs(self):
        root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
        with open(os.path.join(root, "MANIFEST.in"), encoding="utf-8") as f:
            rules = [ln.split() for ln in f if ln.strip() and not ln.startswith("#")]
        self.assertIn(["prune", "states"], rules)
        self.assertIn(["prune", "sources"], rules)
        carried = {r[1] for r in rules if r[0] == "recursive-include"}
        self.assertLessEqual({"tools", "docs", "tests", "fixtures"}, carried)

    def test_the_package_data_and_the_sdist_carry_the_vision_images(self):
        root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
        with open(os.path.join(root, "pyproject.toml"), encoding="utf-8") as f:
            lines = [ln for ln in f if ln.startswith('"bench.cases" = ')]
        self.assertEqual(len(lines), 1, "no package-data entry for bench.cases")
        globs = json.loads(lines[0].split("=", 1)[1])
        for name in VISION_ASSETS:
            short = name[len("bench/cases/"):]
            self.assertTrue(any(fnmatch.fnmatch(short, g) for g in globs), (short, globs))
        with open(os.path.join(root, "MANIFEST.in"), encoding="utf-8") as f:
            rules = [ln.split() for ln in f if ln.strip() and not ln.startswith("#")]
        self.assertIn(["recursive-include", "bench/cases/vision_assets", "*.png", "*.jpg"], rules)

    def test_main_exit_codes(self):
        self.assertEqual(check_wheel.main([self.wheel(GOOD)]), 0)
        self.assertEqual(check_wheel.main([self.wheel(GOOD), "--max-bytes", "10"]), 1)
