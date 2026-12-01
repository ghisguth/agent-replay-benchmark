"""tools/triage_states.py on small synthetic states in a temp dir (no server)."""

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import isolation  # noqa: E402,F401
import triage_states  # noqa: E402
from test_replay import synthetic_fixture, write_fixture  # noqa: E402

from bench import paths, state  # noqa: E402
from bench.cases import grading, replay  # noqa: E402 the repo root is put on sys.path above


def header(fixture=None, suite="smoke"):
    return {"type": "run", "schema": 1, "suite": suite, "fixture": fixture, "started_at": "2026-11-07T10:00:00+00:00",
            "backend": "host:1", "model": "m/x", "device": {"name": "dev"}, "request": {"temperature": 0.6}}


def result(cid, verdict, reason=None, **kw):
    return {"type": "result", "id": cid, "eval_result": verdict, "fail_reason": reason, "prompt_tokens": 1500,
            "content": "x", **kw}


class Triage(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = self.tmp.name
        self.path = os.path.join(self.dir, "a.jsonl")
        self.write([header(), result("c1", "PASS"), result("c2", "FAIL", "empty"), result("c3", "WARN", "odd"),
                    {"type": "end", "interrupted": False}])

    def write(self, recs, path=None, mode="w"):
        with open(path or self.path, mode) as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")

    def run_cli(self, *args, files=True):
        out = io.StringIO()
        argv = ["--states-dir", self.dir] + list(args) + ([self.path] if files is True else list(files or []))
        with contextlib.redirect_stdout(out):
            triage_states.main(argv)
        return out.getvalue()

    def test_first_run_shows_everything(self):
        out = self.run_cli()
        self.assertIn("host:1 | dev | m/x | smoke | t0.6 | 2026-11-07T10:00:00+00:00 | finished", out)
        self.assertIn("1 PASS · 1 WARN · 1 FAIL · 0 SKIP", out)
        self.assertIn("FAIL c2", out)
        self.assertIn("WARN c3", out)
        self.assertNotIn("c1 ", out)

    def test_per_kind_line_under_the_verdicts(self):
        schema = "schema: bash unknown key 'd' (omp drops it)"
        self.write([header(suite="conv-3"),
                    result("c1", "WARN", schema,
                           notes=[grading.make_note("schema", schema,
                                                    items=["bash unknown key 'd' (omp drops it)"])]),
                    result("c2", "WARN", "schema: bash missing required 'i'"),
                    result("c3", "FAIL", "Empty response (no content and no tool calls)"),
                    {"type": "end", "interrupted": False}])
        out = self.run_cli()
        self.assertIn("0 PASS · 2 WARN · 1 FAIL · 0 SKIP", out)
        self.assertIn("schema 2 · empty 1", out)
        path = os.path.join(self.dir, "clean.jsonl")
        self.write([header(suite="conv-3"), result("c1", "PASS"), {"type": "end", "interrupted": False}], path=path)
        out = self.run_cli(files=[path])
        self.assertIn("1 PASS · 0 WARN · 0 FAIL · 0 SKIP", out)
        self.assertNotIn("schema", out)

    def test_second_run_shows_nothing_new(self):
        self.run_cli()
        out = self.run_cli()
        self.assertEqual(out.strip(), "1 file unchanged")

    def test_appended_cases_only(self):
        self.run_cli()
        self.write([result("c4", "FAIL", "loop"), result("c5", "PASS")], mode="a")
        out = self.run_cli()
        self.assertIn("+2 cases", out)
        self.assertIn("FAIL c4", out)
        self.assertNotIn("c2", out)
        self.assertIn("2 PASS · 1 WARN · 2 FAIL", out)
        self.assertEqual(self.run_cli().strip(), "1 file unchanged")

    def test_quiet_warn(self):
        out = self.run_cli("--quiet-warn")
        self.assertIn("FAIL c2", out)
        self.assertNotIn("WARN c3", out)

    def test_no_save_and_all_and_reset(self):
        self.run_cli("--no-save")
        self.assertFalse(os.path.exists(os.path.join(self.dir, ".triage.json")))
        self.assertIn("FAIL c2", self.run_cli("--no-save"))
        self.run_cli()
        self.assertIn("FAIL c2", self.run_cli("--all"))
        self.assertIn("reset", self.run_cli("--reset", files=None))
        self.assertIn("FAIL c2", self.run_cli())

    def test_default_files_and_unreadable(self):
        out = self.run_cli(files=None)
        self.assertIn("FAIL c2", out)
        with open(os.path.join(self.dir, "b.jsonl"), "w") as f:
            f.write("not a state\n")
        self.assertIn("b.jsonl: skipped", self.run_cli(files=None))

    def test_regrade_detected(self):
        fx = synthetic_fixture()
        fx_path = write_fixture(fx, self.dir, "fx.json.gz")
        old_state_fx = state.FIXTURES_DIR
        old_paths_fx = paths.FIXTURES_DIR
        state.FIXTURES_DIR = self.dir
        paths.FIXTURES_DIR = self.dir
        self.addCleanup(setattr, state, "FIXTURES_DIR", old_state_fx)
        self.addCleanup(setattr, paths, "FIXTURES_DIR", old_paths_fx)
        state._fixture_cache.clear()
        self.addCleanup(state._fixture_cache.clear)
        h = header({"file": "fx.json.gz", "sha256": state.file_sha256(fx_path)}, suite="coding")
        self.write([h, result("R001_main_e0_t000", "PASS"), result("R002_S1_t000", "PASS")])
        with mock.patch.object(grading, "grade", return_value=("PASS", None)):
            out = self.run_cli()
        self.assertNotIn("regraded", out)
        with mock.patch.object(grading, "grade", return_value=("FAIL", "now broken")):
            out = self.run_cli()
        self.assertIn("regraded: R001_main_e0_t000 PASS -> FAIL (now broken)", out)
        self.assertIn("2 FAIL", out)

    def test_missing_fixture(self):
        h = header({"file": "conv-2.json.gz", "sha256": "0" * 64}, suite="conv-2")
        self.write([h, result("R001_main_e0_t000", "PASS"), result("R002_S1_t000", "WARN", "w")])
        out = self.run_cli()
        self.assertIn("not re-graded (fixture conv-2 not here)", out)
        self.assertIn("1 PASS · 1 WARN · 0 FAIL", out)

    def test_a_run_on_a_copy_named_like_the_default_fixture_is_marked(self):
        """A run on another file called `conv-3.json.gz` (its own bytes) is a run of a second fixture: the state file
        is named `...@conv-3` and refuses `--compare-state`, so the triage line has to say `@conv-3` too, not plain
        `coding`. A run that is on the shipped fixture stays plain."""
        mine = write_fixture(synthetic_fixture(), self.dir, "conv-3.json.gz")
        h = header({"file": "conv-3.json.gz", "sha256": state.file_sha256(mine)}, suite="coding")
        self.write([h, result("c1", "PASS"), {"type": "end", "interrupted": False}])
        out = self.run_cli()
        self.assertIn("coding @conv-3", out)
        own = os.path.join(self.dir, "own.jsonl")
        shipped = replay.default_fixture("coding")
        self.write([header({"file": os.path.basename(shipped), "sha256": state.file_sha256(shipped)}, suite="coding"),
                    result("c1", "PASS"), {"type": "end", "interrupted": False}], path=own)
        out = self.run_cli(files=[own])
        self.assertIn("coding |", out)
        self.assertNotIn("@", out)

    def test_a_symlink_into_baselines_is_listed_not_triaged(self):
        base = os.path.join(self.dir, "baselines")
        os.makedirs(base)
        target = os.path.join(base, "b.jsonl")
        self.write([header(), result("c1", "FAIL", "empty"), {"type": "end", "interrupted": False}], path=target)
        link = os.path.join(self.dir, "link.jsonl")
        os.symlink(target, link)
        out = self.run_cli("--baselines-dir", base, files=[link])
        self.assertIn("baseline  link.jsonl", out)
        self.assertNotIn("FAIL c1", out)


if __name__ == "__main__":
    unittest.main()
