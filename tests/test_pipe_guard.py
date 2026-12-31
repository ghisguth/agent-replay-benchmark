"""Tests for tools/pipe_guard.py: a verdict command is never piped. Red proof per rule."""
import io
import json
import os
import subprocess
import sys
import unittest
from unittest import mock

TOOLS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools")
if TOOLS not in sys.path:
    sys.path.insert(0, TOOLS)

import pipe_guard as guard  # noqa: E402 tools/ is added to sys.path above


def setUpModule():
    if os.name != "posix":
        raise unittest.SkipTest("the pipe guard reads POSIX shell commands")


class BlocksTest(unittest.TestCase):
    """A verdict command before the last stage of a pipe."""

    def assert_blocked(self, command, name):
        reason = guard.decide(command)
        self.assertIsNotNone(reason, command)
        self.assertIn("`%s` is piped" % name, reason)
        self.assertIn("2>&1; echo \"exit $?\"", reason)

    def test_piped_verdicts(self):
        self.assert_blocked("cd /tmp/x && make check 2>&1 | tail -20", "make check")
        self.assert_blocked(".venv/bin/python -m unittest discover -s tests 2>&1 | tail -3", "python -m unittest")
        self.assert_blocked("make check-release | grep FAIL", "make check-release")
        self.assert_blocked("make integration |& tail", "make integration")

    def test_wrappers_tee_and_other_verdicts(self):
        self.assert_blocked("timeout 600 make check-task 2>&1 | tee log", "make check-task")
        self.assert_blocked("CI=1 make test | tail", "make test")
        self.assert_blocked(".venv/bin/python tools/check.py verdict x.md | tail", "tools/check.py")

    def test_inside_bash_c(self):
        self.assert_blocked("bash -c 'make check | tail -3'", "make check")

    def test_pipefail_set_later_does_not_count(self):
        self.assert_blocked("make check | tail; set -o pipefail", "make check")


class AllowsTest(unittest.TestCase):
    """Unpiped verdicts, pipefail, and pipes of other commands."""

    def assert_allowed(self, command):
        self.assertIsNone(guard.decide(command), command)

    def test_unpiped_and_redirected(self):  # passes-at-base: no guard existed, so everything passed
        self.assert_allowed('make check-task >"$R/check-task.log" 2>&1; echo "exit $?"')
        self.assert_allowed("make test && grep -c Passed log")
        self.assert_allowed("make check-task > log 2>&1 || tail -30 log")

    def test_pipefail_first(self):
        self.assert_allowed("set -o pipefail; make test 2>&1 | tail -5")
        self.assert_allowed("set -euo pipefail && make check | tail")

    def test_other_pipes_and_a_verdict_last(self):
        self.assert_allowed("git log --oneline | head -5")
        self.assert_allowed("grep -c Passed log | cat")
        self.assert_allowed("echo hi | make check")
        self.assert_allowed("make help | head")
        self.assert_allowed("cat <<'EOF'\nmake check | tail\nEOF")

    def test_a_help_text_is_no_verdict(self):
        self.assert_allowed("tools/check.py verdict --help 2>&1 | head -20")
        self.assert_allowed("make test --help | grep -i filter")
        self.assert_allowed("cd x && .venv/bin/python tools/check.py stamp -h | head")

    def test_what_it_cannot_parse_is_allowed(self):
        self.assert_allowed("echo 'unterminated | make check")
        self.assert_allowed(None)


class MainTest(unittest.TestCase):
    """The stdin/exit-code contracts of the OMP extension and the Claude Code hook."""

    def run_main(self, payload, argv):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch("sys.stdin", io.StringIO(payload)), mock.patch("sys.stdout", out), \
                mock.patch("sys.stderr", err):
            code = guard.main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_omp_blocks_with_exit_1_on_stdout(self):
        code, out, err = self.run_main(json.dumps({"tool": "bash", "cwd": "/x",
                                                   "input": {"command": "make check | tail"}}), [])
        self.assertEqual((code, "pipe-guard:" in out, err), (1, True, ""))

    def test_claude_blocks_with_exit_2_on_stderr(self):
        code, out, err = self.run_main(json.dumps({"tool_name": "Bash",
                                                   "tool_input": {"command": "make test | tail -5"}}),
                                       ["--hook", "claude"])
        self.assertEqual((code, out, "pipe-guard:" in err), (2, "", True))

    def test_other_tools_and_bad_input_pass(self):
        self.assertEqual(self.run_main(json.dumps({"tool_name": "Edit", "tool_input": {}}), ["--hook", "claude"])[0],
                         0)
        self.assertEqual(self.run_main("not json", ["--hook", "claude"])[0], 0)
        self.assertEqual(self.run_main(json.dumps({"tool": "read", "input": {}}), [])[0], 0)

    def test_the_settings_hook_runs_from_any_directory(self):
        settings_path = os.path.join(os.path.dirname(TOOLS), ".claude", "settings.json")
        with open(settings_path, encoding="utf-8") as handle:
            settings = json.load(handle)
        hooks = [h["command"] for entry in settings["hooks"]["PreToolUse"] for h in entry["hooks"]]
        command = next(h for h in hooks if "pipe_guard.py" in h)
        self.assertIn('"$CLAUDE_PROJECT_DIR"/tools/pipe_guard.py', command)
        env = dict(os.environ, CLAUDE_PROJECT_DIR=os.path.dirname(TOOLS))
        payload = json.dumps({"tool_name": "Bash", "tool_input": {"command": "make check | tail"}})
        proc = subprocess.run(["bash", "-c", command], input=payload, capture_output=True, text=True, env=env,
                              cwd="/", check=False)
        self.assertEqual((proc.returncode, "pipe-guard:" in proc.stderr), (2, True))
        bare = dict(env, PATH="/nonexistent")
        proc = subprocess.run(["/bin/bash", "-c", command], input=payload, capture_output=True, text=True, env=bare,
                              cwd="/", check=False)
        self.assertEqual(proc.returncode, 0)  # no python3: fail open


class PipefailTest(unittest.TestCase):
    """`--fix`, the call of the Oh My Pi extension: a pipe that only needs pipefail gets it."""

    def answer(self, command, *flags):
        """(exit code, stdout) of the guard for one bash call."""
        proc = subprocess.run([sys.executable, os.path.join(TOOLS, "pipe_guard.py"), *flags], capture_output=True,
                              text=True, check=False, input=json.dumps({"tool": "bash", "input": {"command": command}}))
        return proc.returncode, proc.stdout

    def test_a_reader_to_the_end_gets_pipefail(self):
        for command in ("make check 2>&1 | tail -5", "cd /tmp/x && make test | tee log | tail -3",
                        "make lint | sort | wc -l; echo \"exit $?\""):
            self.assertEqual(self.answer(command, "--fix"), (3, "set -o pipefail; " + command))

    # passes-at-base: these pipes were blocked and stay so
    def test_what_pipefail_would_turn_red_or_not_reach_stays_blocked(self):
        for command in ("make check | grep FAIL", "make check | sed 5q", "make check | head -c 40",
                        "make check | head -n -3", "echo 'make check | head'; make check | head | grep x",
                        "git log | head -3; make check | tail", "bash -c 'make check | tail'",
                        "bash -c 'make check | head'"):
            code, out = self.answer(command, "--fix")
            self.assertEqual(code, 1, command)
            self.assertIn("is piped", out)

    def test_head_becomes_a_reader_to_the_end(self):
        for piped, mended in (("make check 2>&1 | head -40", "make check 2>&1 | sed -n '1,40p'"),
                              ("make test | head", "make test | sed -n '1,10p'"),
                              ("make test |head -n 5; echo \"exit $?\"",
                               "make test |sed -n '1,5p'; echo \"exit $?\""),
                              ("make check | tail -30 | head -n5 && git status",
                               "make check | tail -30 | sed -n '1,5p' && git status")):
            self.assertEqual(self.answer(piped, "--fix"), (3, "set -o pipefail; " + mended))

    def test_a_heredoc_stays_byte_for_byte(self):
        body = "cat > notes.md <<'EOF'\nRun `git log | head -3`\ngit log | head -3\nEOF\n"
        for command in (body + "make check | tail -5", body.replace("<<'EOF'", "<<-EOF") + "make check | tail -5",
                        "make check | tail -5\n" + body):
            self.assertEqual(self.answer(command, "--fix"), (3, "set -o pipefail; " + command))
        self.assertEqual(self.answer(body + "make check | head -5\n" + body, "--fix"),
                         (3, "set -o pipefail; " + body + "make check | sed -n '1,5p'\n" + body))

    def test_a_mended_head_keeps_the_red_and_the_lines(self):
        fixed = self.answer("make check | head -2", "--fix")[1].replace("make check", "(seq 1 90000; exit 3)")
        proc = subprocess.run(["bash", "-c", fixed], capture_output=True, text=True, check=False)
        self.assertEqual((proc.returncode, proc.stdout), (3, "1\n2\n"))

    def test_without_the_flag_nothing_changes(self):  # passes-at-base: a session that runs keeps its answer
        code, out = self.answer("make check | tail")
        self.assertEqual(code, 1)
        self.assertIn("`make check` is piped", out)

    def test_an_allowed_command_is_left_alone(self):  # passes-at-base: nothing to mend
        self.assertEqual(self.answer("git log | head", "--fix"), (0, ""))
        self.assertEqual(self.answer("set -o pipefail; make check | tail", "--fix"), (0, ""))


if __name__ == "__main__":
    unittest.main()
