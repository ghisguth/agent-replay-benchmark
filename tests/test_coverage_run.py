"""tools/coverage_run.py (`make coverage`): the coverage.py steps, the subprocess hook and the missing-tool error.
coverage.py itself is not needed: subprocess.run is replaced.

    python3 -m unittest tests.test_coverage_run
"""

import configparser
import contextlib
import io
import os
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
import coverage_run  # noqa: E402 sys.path is set up above
import isolation  # noqa: E402,F401 imported for its side effect (test isolation)


class Steps(unittest.TestCase):
    def test_erase_then_each_suite_then_combine_then_report(self):
        steps = coverage_run.commands("py", "rc")
        verbs = [s[3] for s in steps]
        self.assertEqual(verbs, ["erase", "run", "run", "combine", "report"])
        runs = [s for s in steps if s[3] == "run"]
        self.assertEqual([s[-1] for s in runs], ["tests", os.path.join("tests", "integration")])
        for step in steps:
            self.assertEqual(step[:3], ["py", "-m", "coverage"])
            self.assertEqual(step[4:6], ["--rcfile", "rc"])

    def test_children_start_coverage_through_a_sitecustomize_on_the_path(self):
        env = coverage_run.child_env("/site", "rc", {"PYTHONPATH": "/old", "HOME": "/h"})
        self.assertEqual(env["COVERAGE_PROCESS_START"], "rc")
        self.assertEqual(env["PYTHONPATH"], os.pathsep.join(["/site", "/old"]))
        self.assertEqual(env["HOME"], "/h")
        self.assertEqual(coverage_run.child_env("/site", "rc", {})["PYTHONPATH"], "/site")

    def test_the_rcfile_gives_every_process_its_own_data_file(self):
        rc = configparser.ConfigParser(allow_no_value=True)
        rc.read(coverage_run.RCFILE)
        self.assertTrue(rc.getboolean("run", "parallel"))
        self.assertTrue(rc.getboolean("run", "branch"))
        self.assertIn("*/bench/*", rc.get("run", "include"))
        self.assertTrue(rc.getboolean("report", "show_missing"))


class Main(unittest.TestCase):
    def run_main(self, find_spec, runner):
        err = io.StringIO()
        with mock.patch.object(coverage_run.importlib.util, "find_spec", return_value=find_spec), \
                mock.patch.object(coverage_run.subprocess, "run", side_effect=runner), \
                contextlib.redirect_stderr(err):
            code = coverage_run.main()
        return code, err.getvalue()

    def test_without_coverage_installed_it_is_one_error_line(self):
        calls = []
        code, err = self.run_main(None, lambda *a, **k: calls.append(a))
        self.assertEqual(code, 2)
        self.assertTrue(err.startswith("error: coverage.py is not installed"))
        self.assertEqual(err.count("\n"), 1)
        self.assertEqual(calls, [])

    def test_every_step_runs_with_the_hook_in_place(self):
        seen = []

        def runner(step, cwd, env, check):
            site = env["PYTHONPATH"].split(os.pathsep)[0]
            with open(os.path.join(site, "sitecustomize.py"), encoding="utf-8") as f:
                seen.append((step[3], f.read(), env["COVERAGE_PROCESS_START"]))
            return SimpleNamespace(returncode=0)

        code, _ = self.run_main(object(), runner)
        self.assertEqual(code, 0)
        self.assertEqual([s[0] for s in seen], ["erase", "run", "run", "combine", "report"])
        self.assertTrue(all("coverage.process_startup()" in s[1] for s in seen))
        self.assertTrue(all(s[2] == coverage_run.RCFILE for s in seen))

    def test_a_failing_step_stops_the_run_with_exit_2(self):
        done = []

        def runner(step, cwd, env, check):
            done.append(step[3])
            return SimpleNamespace(returncode=1 if step[3] == "run" else 0)

        code, err = self.run_main(object(), runner)
        self.assertEqual((code, done), (2, ["erase", "run"]))
        self.assertIn("error: coverage run failed (exit 1)", err)


if __name__ == "__main__":
    unittest.main()
