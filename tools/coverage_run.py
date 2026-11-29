"""Run the unit and integration tests under coverage.py and print a per-module table with the missing lines.

Usage: coverage_run.py        (`make coverage`)

coverage.py is a development tool (the `dev` extra of pyproject.toml), never a runtime dependency. The integration
tests start the CLI and the mock server as subprocesses, so the child processes are measured too: a sitecustomize.py
in a temporary directory on PYTHONPATH calls coverage.process_startup() (COVERAGE_PROCESS_START names .coveragerc,
whose `parallel = true` gives every process its own data file), and `coverage combine` merges them before the report.
There is no threshold: the table is for reading. Exit 2 with one `error:` line when coverage.py is not installed.
"""

import importlib.util
import os
import subprocess
import sys
import tempfile

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RCFILE = os.path.join(ROOT, ".coveragerc")
SUITES = ("tests", os.path.join("tests", "integration"))
SITECUSTOMIZE = "import coverage\ncoverage.process_startup()\n"


def commands(python=sys.executable, rcfile=RCFILE):
    """The coverage.py invocations in order: erase, one measured run per test suite, combine, report."""
    cov = [python, "-m", "coverage"]
    rc = ["--rcfile", rcfile]
    steps = [cov + ["erase"] + rc]
    for suite in SUITES:
        steps.append(cov + ["run"] + rc + ["-m", "unittest", "discover", "-s", suite])
    steps.append(cov + ["combine"] + rc)
    steps.append(cov + ["report"] + rc)
    return steps


def child_env(site_dir, rcfile=RCFILE, environ=None):
    """The environment of every measured process: coverage starts in the subprocesses the tests launch."""
    env = dict(os.environ if environ is None else environ)
    env["COVERAGE_PROCESS_START"] = rcfile
    env["PYTHONPATH"] = os.pathsep.join(p for p in (site_dir, env.get("PYTHONPATH")) if p)
    return env


def main():
    if importlib.util.find_spec("coverage") is None:
        print("error: coverage.py is not installed: run `make bootstrap` (it is in the dev extra)", file=sys.stderr)
        return 2
    with tempfile.TemporaryDirectory() as site_dir:
        with open(os.path.join(site_dir, "sitecustomize.py"), "w", encoding="utf-8") as f:
            f.write(SITECUSTOMIZE)
        env = child_env(site_dir)
        for step in commands():
            done = subprocess.run(step, cwd=ROOT, env=env, check=False)
            if done.returncode != 0:
                print("error: coverage %s failed (exit %d)" % (step[3], done.returncode), file=sys.stderr)
                return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
