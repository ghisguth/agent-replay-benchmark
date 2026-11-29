"""Unit tests for bench.shell (unified shell parser, programs, and changes_files)."""

import unittest

from bench import shell


class ShellParseTests(unittest.TestCase):
    def test_brief_table_four_commands(self):
        self.assertTrue(shell.changes_files("sudo rm -rf build"))
        self.assertEqual(shell.programs("sudo rm -rf build"), ("rm",))

        self.assertTrue(shell.changes_files("FOO=1 git commit -m x"))
        self.assertEqual(shell.programs("FOO=1 git commit -m x"), ("git",))

        self.assertTrue(shell.changes_files("env X=1 sed -i s/a/b/ f.txt"))
        self.assertEqual(shell.programs("env X=1 sed -i s/a/b/ f.txt"), ("sed",))

        self.assertFalse(shell.changes_files("if true; then echo hi; fi"))
        self.assertEqual(shell.programs("if true; then echo hi; fi"), ("echo", "true"))

    def test_heredocs_and_python_body_not_shell(self):
        cmd = "python3 - <<'EOF'\nimport os\nrm -rf /tmp/x\nEOF\n"
        self.assertEqual(shell.programs(cmd), ("python3",))
        self.assertFalse(shell.changes_files(cmd))

        cmd_indent = "cat <<-EOF > /tmp/out.txt\n\trm -rf build\n\tEOF\n"
        self.assertEqual(shell.programs(cmd_indent), ("cat",))
        self.assertFalse(shell.changes_files(cmd_indent))

        cmd_write = 'cat <<"EOF" > out.txt\nhello\nEOF\n'
        self.assertEqual(shell.programs(cmd_write), ("cat",))
        self.assertTrue(shell.changes_files(cmd_write))

    def test_command_substitution_and_backticks(self):
        self.assertEqual(shell.programs("echo $(git rev-parse HEAD)"), ("echo", "git"))
        self.assertEqual(shell.programs('echo "v=$(cat version.txt)"'), ("cat", "echo"))
        self.assertEqual(shell.programs("echo `date +%s`"), ("date", "echo"))
        self.assertTrue(shell.changes_files("echo $(rm -rf build)"))

    def test_subshell_and_brace_groups(self):
        self.assertEqual(shell.programs("(cd /tmp && ls -la)"), ("cd", "ls"))
        self.assertEqual(shell.programs("{ echo a; grep foo bar; }"), ("echo", "grep"))
        self.assertFalse(shell.changes_files("(cd /tmp && mkdir sub)"))

    def test_group_redirect_and_clobber_redirect(self):
        self.assertTrue(shell.changes_files("{ echo a; echo b; } > both"))
        self.assertEqual(shell.parse("{ echo a; echo b; } > both")[-1].redirects, ("both",))
        self.assertTrue(shell.changes_files("echo hi >| force.txt"))
        self.assertEqual(shell.programs("echo hi >| force.txt"), ("echo",))
        self.assertEqual(shell.parse("echo hi >| force.txt")[0].redirects, ("force.txt",))

    def test_line_continuations_comments_and_background(self):
        cmd = "# comment with rm -rf build\necho \\\n  hello &\nwc -l foo\n"
        self.assertEqual(shell.programs(cmd), ("echo", "wc"))
        self.assertFalse(shell.changes_files(cmd))

    def test_shell_keywords_not_programs(self):
        cmd = "for f in a b; do if test -f $f; then cat $f; else echo no; fi; done"
        self.assertEqual(shell.programs(cmd), ("cat", "echo", "test"))

        cmd_while = "while read line; do grep foo; done"
        self.assertEqual(shell.programs(cmd_while), ("grep", "read"))

        cmd_case = "case $x in a) echo 1;; *) echo 2;; esac"
        self.assertEqual(shell.programs(cmd_case), ("echo",))

    def test_xargs_and_find_exec(self):
        self.assertEqual(shell.programs("find . -name '*.py' | xargs -0 grep foo"), ("find", "grep", "xargs"))
        self.assertEqual(shell.programs("find src -type f -exec rm -f {} \\;"), ("find", "rm"))
        self.assertTrue(shell.changes_files("find src -type f -exec rm -f {} \\;"))
        self.assertTrue(shell.changes_files("ls | xargs rm -f"))

    def test_bash_c_and_sh_c(self):
        self.assertEqual(shell.programs("bash -c 'git status && echo ok'"), ("bash", "echo", "git"))
        self.assertEqual(shell.programs('sh -lc "rm -rf build"'), ("rm", "sh"))
        self.assertTrue(shell.changes_files("bash -c 'rm -rf build'"))

    def test_stderr_redirect_not_path_arg(self):
        self.assertFalse(shell.changes_files("cp /tmp/a /tmp/b 2>/dev/null"))
        segs = shell.parse("echo hi > out.txt")
        self.assertEqual(len(segs), 1)
        self.assertEqual(segs[0].program, "echo")
        self.assertEqual(segs[0].redirects, ("out.txt",))

    def test_tolerant_fallback_on_unclosed_quote(self):
        cmd = "echo 'unclosed quote; ls"
        self.assertIsInstance(shell.parse(cmd), list)
        self.assertIn("echo", shell.programs(cmd))


if __name__ == "__main__":
    unittest.main()
