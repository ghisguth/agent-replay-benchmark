"""Tests for tools/falsifier_guard.py: what an Oh My Pi falsifier may change."""
import io
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

TOOLS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools")
if TOOLS not in sys.path:
    sys.path.insert(0, TOOLS)

import falsifier_guard as guard  # noqa: E402 tools/ is added to sys.path above

ROOT = os.path.realpath("/tmp/agent-replay-benchmark")
WT = "/tmp/agent-replay-benchmark/agent-replay-benchmark/worktrees/falsify-spec-1"
WT_REAL = ROOT + "/agent-replay-benchmark/worktrees/falsify-spec-1"
VERDICT = "/tmp/agent-replay-benchmark/agent-replay-benchmark/runs/spec-1/falsifier-code.md"
VERDICT_REAL = ROOT + "/agent-replay-benchmark/runs/spec-1/falsifier-code.md"
TARGET = "bench/report.py"
SHA = "817487ecd4ffe056fce752eff52c73023fb1ab00"


def setUpModule():
    if os.name != "posix":
        raise unittest.SkipTest("OMP falsifier guard checks POSIX /tmp paths")


class GuardCase(unittest.TestCase):
    """decide() wrapped for bash, edit and write against a temporary repo path."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.repo = os.path.realpath(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def bash(self, command, cwd=None):
        """The guard's answer for a bash call."""
        return guard.decide("bash", {"command": command}, cwd or self.repo)

    def write_to(self, path, cwd=None):
        """The guard's answer for a write call."""
        return guard.decide("write", {"path": path, "content": "x"}, cwd or self.repo)

    def assert_blocked(self, reason):
        """The call is blocked with a reason."""
        self.assertIsInstance(reason, str)
        self.assertTrue(reason)

    def assert_allowed(self, reason):
        """The call is allowed."""
        self.assertIsNone(reason)


class BlocksTest(GuardCase):
    """Calls that change the main checkout or that the guard cannot place."""

    def test_git_restore_and_checkout_in_main(self):
        self.assert_blocked(self.bash("cd %s && git restore --source=%s -- %s && git status --porcelain"
                                      % (self.repo, SHA, TARGET)))
        self.assert_blocked(self.bash("cd %s && git checkout HEAD -- %s && git diff --stat" % (self.repo, TARGET)))

    def test_git_dash_c_main(self):
        self.assert_blocked(self.bash("git -C %s restore x" % self.repo, cwd=WT))

    def test_edit_and_write_in_main(self):
        self.assert_blocked(guard.decide("edit", {"input": "@@:open %s\n@@:find\na\n@@:rep\nb\n" % TARGET}, self.repo))
        self.assert_blocked(self.write_to(os.path.join(self.repo, TARGET)))

    def test_edit_with_no_path(self):
        self.assert_blocked(guard.decide("edit", {"input": "@@:find\na\n@@:rep\nb\n"}, WT))
        self.assert_blocked(guard.decide("write", {"content": "x"}, WT))

    def test_indirect_git(self):
        self.assert_blocked(self.bash('bash -c "git checkout -- x"'))
        self.assert_blocked(self.bash("eval git restore x"))
        self.assert_blocked(self.bash("echo x | xargs git restore"))
        self.assert_blocked(self.bash("echo $(git -C %s restore x)" % self.repo, cwd=WT))
        self.assert_blocked(self.bash("echo 'git restore x' | bash"))
        self.assert_blocked(self.bash("env GIT_DIR=/x git -C %s reset" % WT))
        self.assert_blocked(self.bash("nice -n 5 git restore x"))

    def test_in_place_editors_in_main(self):
        self.assert_blocked(self.bash("sed -i '' 's/a/b/' %s" % TARGET))
        self.assert_blocked(self.bash("perl -pi -e 's/a/b/' %s" % TARGET))

    def test_redirections_and_tee_outside_the_boundary(self):
        self.assert_blocked(self.bash("cat x > /tmp/dump.py", cwd=WT))
        self.assert_blocked(self.bash("echo x >> %s/README.md" % self.repo, cwd=WT))
        self.assert_blocked(self.bash("git show HEAD~1:%s > %s" % (TARGET, TARGET)))
        self.assert_blocked(self.bash("make test 2> err.log"))
        self.assert_blocked(self.bash("git diff | tee %s/x.patch" % self.repo, cwd=WT))
        self.assert_blocked(self.bash("git diff | tee -a /tmp/x.patch", cwd=WT))
        self.assert_blocked(self.bash('make test > "$W/log"', cwd=WT))

    def test_variable_paths(self):
        self.assert_blocked(self.bash('git -C "$W" restore f'))
        self.assert_blocked(self.bash('cd "$W" && git restore f'))

    def test_directory_changes_the_guard_cannot_follow(self):
        self.assert_blocked(self.bash("pushd %s && git restore f" % WT))
        self.assert_blocked(self.bash("(cd %s) && git restore f" % WT))
        self.assert_blocked(self.bash("cd %s && cd - && git restore f" % WT))
        self.assert_blocked(self.bash("cd && git restore f", cwd=WT))

    def test_overrides_and_global_options(self):
        self.assert_blocked(self.bash("git --work-tree=%s -C %s restore f" % (self.repo, WT)))
        self.assert_blocked(self.bash("GIT_DIR=%s/.git git -C %s reset" % (self.repo, WT)))
        self.assert_blocked(self.bash("git -c core.x=y -C %s restore f" % self.repo, cwd=WT))
        self.assert_blocked(self.bash("git --no-pager -C %s -C . restore f" % self.repo, cwd=WT))

    def test_worktree_paths_outside(self):
        self.assert_blocked(self.bash("git -C %s worktree add --detach /tmp/elsewhere HEAD" % self.repo))
        self.assert_blocked(self.bash("git -C %s worktree remove --force /tmp/elsewhere" % self.repo))

    def test_no_cwd_unknown_tool_and_lsp_rename(self):
        self.assert_blocked(guard.decide("bash", {"command": "git status"}, None))
        self.assert_blocked(guard.decide("python", {"code": "1"}, self.repo))
        self.assert_blocked(guard.decide("lsp", {"action": "rename", "file": TARGET}, self.repo))
        self.assert_blocked(guard.decide("lsp", {"action": "code_actions", "apply": True}, self.repo))

    def test_verdict_file_outside_runs_folder(self):
        self.assert_blocked(self.write_to(os.path.join(self.repo, "falsifier-code.md")))
        self.assert_blocked(self.write_to("/tmp/agent-replay-benchmark/agent-replay-benchmark/runs/falsifier-code.md"))
        self.assert_blocked(self.write_to("/tmp/agent-replay-benchmark/agent-replay-benchmark/runs/spec-1/other.md"))
        self.assert_blocked(self.write_to("/tmp/agent-replay-benchmark/agent-replay-benchmark/briefs/07-x.md"))
        self.assert_blocked(self.write_to("/tmp/agent-replay-benchmark/agent-replay-benchmark/briefs/a/07-x.review.md"))


class AllowsTest(GuardCase):
    """What the falsifier skill itself does."""

    def test_restore_in_the_worktree(self):
        self.assert_allowed(self.bash("git -C %s restore f" % WT))
        self.assert_allowed(self.bash("git -C %s restore f" % WT_REAL))
        self.assert_allowed(self.bash("git -C %s checkout --detach %s" % (WT_REAL, SHA)))
        self.assert_allowed(self.bash("cd %s && git restore f && git status --porcelain" % WT))

    def test_the_skill_cd_idiom(self):
        self.assert_allowed(self.bash('cd "$(realpath /tmp/agent-replay-benchmark)/agent-replay-benchmark/'
                                      'worktrees/falsify-spec-1" && git restore f'))

    def test_worktree_add_from_the_tree(self):
        self.assert_allowed(self.bash("git -C %s worktree add --detach %s HEAD" % (self.repo, WT)))
        self.assert_allowed(self.bash("git -C %s worktree list --porcelain" % self.repo))

    def test_reading_git_in_main(self):
        self.assert_allowed(self.bash("git status --porcelain && git diff %s && git log --oneline -5" % SHA))
        self.assert_allowed(self.bash("git -c color.ui=never --no-pager show HEAD:%s | head" % TARGET))

    def test_git_tag_reads_allowed_and_writes_blocked(self):
        self.assert_allowed(self.bash("git tag"))
        self.assert_allowed(self.bash("git tag -l 'v0.2.*' | tail -3"))
        self.assert_allowed(self.bash("git tag --list --sort=-creatordate"))
        self.assert_allowed(self.bash("git tag -v v0.2.6"))
        self.assert_blocked(self.bash("git tag v0.2.7"))
        self.assert_blocked(self.bash("git tag -d v0.2.7"))
        self.assert_blocked(self.bash("git tag -a v0.2.7 -m release"))
        self.assert_blocked(self.bash("git tag -l -d v0.2.7"))

    def test_text_that_quotes_git_restore(self):
        self.assert_allowed(self.bash('rg "git restore" docs'))
        self.assert_allowed(self.bash("cat > /dev/null <<'EOF'\ngit restore --source=x -- y\nEOF\ngit status"))

    def test_edits_inside_the_worktree_and_the_verdict_file(self):
        self.assert_allowed(guard.decide("edit", {"input": "@@:open bench/report.py\n@@:find\na\n@@:rep\nb\n"}, WT))
        self.assert_allowed(self.write_to(WT + "/bench/report.py"))
        self.assert_allowed(self.write_to(VERDICT))
        self.assert_allowed(self.write_to(VERDICT_REAL))
        self.assert_allowed(self.write_to(ROOT + "/agent-replay-benchmark/briefs/07-x.review.md"))

    def test_redirections_inside_the_boundary_to_the_verdict_file_and_devices(self):
        self.assert_allowed(self.bash("make test > %s/test.log 2>&1" % WT, cwd=self.repo))
        self.assert_allowed(self.bash("cd %s && git diff > patch.diff" % WT_REAL))
        self.assert_allowed(self.bash("git diff | tee %s/x.patch" % WT))
        self.assert_allowed(self.bash("cat > %s <<'EOF'\n# spec-1\n**Verdict:** CODE-GO\nEOF" % VERDICT))
        self.assert_allowed(self.bash("cat >> %s <<EOF\nmore\nEOF" % VERDICT_REAL))
        self.assert_allowed(self.bash("make check >/dev/null 2>&1 && echo ok >&2"))

    def test_tests_and_reads_in_main(self):
        self.assert_allowed(self.bash("make check >/dev/null 2>&1; echo $?"))
        self.assert_allowed(self.bash(".venv/bin/python -m unittest tests.test_check_tool"))
        self.assert_allowed(guard.decide("read", {"path": TARGET}, self.repo))
        self.assert_allowed(guard.decide("lsp", {"action": "references", "file": TARGET}, self.repo))


class MainTest(GuardCase):
    """The stdin/exit-code contract the OMP extension relies on."""

    def run_main(self, text):
        """Run main() with text on stdin; returns (exit code, stdout)."""
        out = io.StringIO()
        with mock.patch("sys.stdin", io.StringIO(text)), mock.patch("sys.stdout", out):
            code = guard.main()
        return code, out.getvalue()

    def test_block_prints_the_reason_and_exits_1(self):
        code, out = self.run_main(json.dumps({"tool": "bash", "cwd": self.repo,
                                              "input": {"command": "git checkout HEAD -- %s" % TARGET}}))
        self.assertEqual((code, "git checkout" in out), (1, True))

    def test_allow_exits_0_silently(self):
        code, out = self.run_main(json.dumps({"tool": "bash", "cwd": self.repo, "input": {"command": "git status"}}))
        self.assertEqual((code, out), (0, ""))

    def test_bad_input_blocks(self):
        self.assertEqual(self.run_main("not json")[0], 1)
        self.assertEqual(self.run_main("[]")[0], 1)

    def test_module_has_no_third_party_imports(self):
        with open(os.path.join(TOOLS, "falsifier_guard.py"), encoding="utf-8") as f:
            imports = {line.split()[1].split(".")[0] for line in f if line.startswith(("import ", "from "))}
        self.assertEqual(imports - {"json", "os", "re", "shlex", "sys", "pathlib"}, set())


if __name__ == "__main__":
    unittest.main()
