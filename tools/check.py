"""Mechanical gate for a change: style, history and content checks on the lines ADDED since a BASE commit.

Usage: check.py COMMAND [--base SHA] [options]       (exit 0 green, 1 a check failed, 2 usage error)
  start [--base SHA] [--name ID]
                              start a task (`make start-task`): refuse a dirty tree, write BASE (default HEAD) to
                              <git dir>/arb/base, clear the last task's check-task.pass and code-go, make the work
                              folders (runs/, briefs/, worktrees/) and, with --name, the run dir runs/ID/ (printed R=);
                              a spec brief needs a GO of its BRIEF pass (briefs/ID.review.md)
  quick                       seconds: repo ruff, strict ruff, noqa and markdown hygiene, AST checks, history, content,
                              new tests fail at BASE
  task [--expect-changes K]   minutes: quick, then tests (3.15 and 3.9), integration, tree unchanged, build_checks,
                              invariants against BASE, autosquash; writes arb/check-task.pass
  release                     task with BASE = merge-base HEAD main, plus fixup and CHANGELOG checks
  wrap FILE [FILE ...]        split Markdown prose lines over 120 columns in place, then lint the files
  brief FILE                  read-only: the blob of a brief for its review, and whether it may start
  verdict FILE                read-only: check FILE has Verdict: CODE-GO, Experiment:, Reviewed: and both probes
  stamp FILE                  record HEAD in arb/code-go when FILE passes the verdict checks and no product code
                              changed since the commit it reviewed
  report FILE --run-dir DIR   validate a task report against the marker, the stamp and the falsifier files in DIR

BASE comes from --base, the BASE environment variable, <git dir>/arb/base, else the merge base with main. Old code is
grandfathered: every style and content check looks only at added lines (committed, uncommitted and untracked).
There is no warning level: a finding is a FAIL, or INFO (a fact, never a failure). An old problem on a line you
touched is yours; a deliberate exception carries an arb-allow comment ("arb-allow: <check> <reason>" after a hash, on
the def line for C901 and dup-func, on the getattr line for getattr-default); one without a reason, or naming another
check, fails by itself. -v shows every finding (else 10 per check). Colors only on a terminal with NO_COLOR unset.
Output: one section per check (findings grouped by file), a summary table, for every failed check what it means and
what to do, then "check: GREEN" or "check: RED (n failures)". The strict rule set is tools/ruff-strict.toml.
"""
import argparse
import ast
import concurrent.futures
import contextlib
import datetime
import difflib
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bench.colors import Clr, configure  # noqa: E402 sys.path is set above

CACHE_DIR = "/tmp/agent-replay-benchmark/cache"
WORK_ROOT = "/tmp/agent-replay-benchmark"  # <checkout name>/{runs,briefs,worktrees} below it; cache/ is shared
WORK_DIR = os.path.join(WORK_ROOT, os.path.basename(ROOT), "worktrees")
TASK_FOLDERS = ("runs", "briefs", "worktrees")
TASK_MARKERS = ("check-task.pass", "code-go")  # what the previous task left in the arb folder
RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
STRICT_CONFIG = os.path.join(ROOT, "tools", "ruff-strict.toml")

SUBJECT = re.compile(r"^(fixup! |squash! )?(replay|grading|compare|tools|docs|tests|fixture|state|transport|backend"
                     r"|report|ci|chore): \S")
HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")
NOQA = re.compile(r"#\s*noqa\b(?P<tail>[^\n]*)", re.IGNORECASE)
NOQA_CODES = re.compile(r"\s*:\s*[A-Z]+[0-9]+(?:\s*[, ]\s*[A-Z]+[0-9]+)*(?P<reason>.*)$")
UPPER = re.compile(r"^_?[A-Z][A-Z0-9_]+$")
VOCAB = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:[A-Z][a-z0-9]+)+|(?<![A-Za-z0-9-])[a-z0-9]+(?:-[a-z0-9]+)+(?![A-Za-z0-9-])")
HOME_PATH = re.compile(r"/Users/([A-Za-z0-9._-]+)/")
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@([A-Za-z0-9.-]+\.[A-Za-z]{2,})")
LONG_OPTION = re.compile(r"^--[a-z0-9][a-z0-9-]*$")
URL = re.compile(r"https?://\S+")
REF_LINK = re.compile(r"\[([^\]\n]+)\]\[([^\]\n]*)\]")
VERDICT_GO = re.compile(r"^\W*Verdict:\W*CODE-GO\b", re.MULTILINE)
EXPERIMENT = re.compile(r"^\s*(?:\*\*Experiment:\*\*|Experiment:)\s*\S", re.MULTILINE)
EXPERIMENT_PARAGRAPH = re.compile(r"^\s*(?:\*\*Experiment:\*\*|Experiment:)(.*?)(?=^\s*$|^#|^\*\*[^*\n]+:\*\*|\Z)",
                                  re.MULTILINE | re.DOTALL)
REPORT_EXPERIMENT = re.compile(r"^>\s*\*\*Experiment:\*\*(.*)$")
REPORT_FIELD = re.compile(r"^>\s*\*\*[^*\n]+:\*\*")
WRAP_PREFIX = re.compile(r"^((?:>\s?)*)(\s*)((?:[-*+]|\d+[.)])\s+)?")
ANSI = re.compile(r"\033\[[0-9;]*m")
RED_LEVELS = {"task": "check-task", "release": "check-release"}
RED_HEADER = re.compile(r"^RED (check-task|check-release) head=([0-9a-f]{40}) base=([0-9a-f]{40}) checks=(\S*)$")
SCRATCH_WT_PREFIX = ("falsify-", "undo-")
QUOTES = (re.compile(r"""^\s*>\s*["“]([^"”\n]{20,})["”]""", re.MULTILINE),
          re.compile(r"""\*["“]([^"”\n]{20,})["”]\*"""))
ALLOWED_EMAIL = ("example.com", "users.noreply.github.com")
SOURCE_DIRS = ("bench", "tools")
MARKDOWN_WIDTH = 120
# What a CODE-GO needs beside its experiment: the commit it reviewed, and two probes of the rule itself. A mutation
# shows that the tests guard the code; a probe asks whether the rule is right.
REVIEWED = re.compile(r"^\**Reviewed:\**\s*([0-9a-f]{7,40})\b", re.MULTILINE)
PROBES = ("Probe input", "Probe old/new")
# A brief of a spec item is read by a falsifier before its task starts; its review stands beside it.
BRIEF_ROUND = re.compile(r"^## Round \d+ — brief ([0-9a-f]{12})\b.*$", re.MULTILINE)
BRIEF_VERDICT = re.compile(r"^\*\*BRIEF:\*\* (GO|NO-GO|WAIVED)\b", re.MULTILINE)
BRIEFED_BY_ORCHESTRATOR = ("fix-", "new-", "batch-")  # written from an issue text: no BRIEF pass
AGENTS_LIMIT = 24000
CHANGE_KINDS = ("verdicts", "reasons", "json", "cases")
SHOWN = 10
NAME_WIDTH = 18
WIDTH = 120
ALLOW = re.compile(r"#\s*arb-allow\b(?P<tail>[^\n]*)")
ALLOW_TAIL = re.compile(r"^:\s*(?P<check>\S+)\s*(?P<reason>.*)$")
WAIVABLE = ("C901", "dup-func", "getattr-default")
HEAD_ONLY = "head-only"
BASE_SKIPPED = "skipped-at-base"
MATCHES = ("step", "targets", "calls", "exact")
INVARIANT_REF = ("fixtures/refs/splash-37c550ac_MBP-M2Max-64GB_unsloth-Qwen3.8-27B-GGUF-Q8_0_coding-large_t0_"
                 "20261110-113106")
INVARIANT_LEFT = ("fixtures/samples/splash-37c550ac_MBP-M2Max-64GB_unsloth-Qwen3.8-27B-GGUF-Q4_0_coding-large_t0_"
                  "20261110-135011")
INVARIANT_RIGHT = ("fixtures/samples/splash-37c550ac_MBP-M2Max-64GB_mlx-community-Qwen3.8-27B-4bit_coding-large_t0_"
                   "20261110-144927")
MEANINGS = {
    "ruff": ("repo ruff rules are broken", "run .venv/bin/ruff check . and fix what it lists"),
    "ruff-strict": ("a strict rule is broken on a line you added or touched",
                    "fix it (C901: split it)"),
    "noqa": ("a noqa comment is bare or has no reason", "name the rule codes and write a reason after them"),
    "arb-allow": ("an arb-allow comment has no reason or an unknown check", "write: <check> <reason>"),
    "markdown": ("Markdown line >120, trailing space or split span", "run tools/check.py wrap <file>"),
    "alias": ("a module-level name only renames another name", "use the original name where it is needed"),
    "test-only": ("a new top-level name is used by tests only, or nowhere", "use it in the product or delete it"),
    "dup-const": ("a constant is already defined in another bench/ module", "import the existing one"),
    "dup-func": ("a function copies another one", "reuse it; a real exception: arb-allow on a def line"),
    "getattr-default": ("getattr with a default hides a missing field", "read the attribute directly"),
    "fixture-vocab": ("grading code in bench/ spells out a word of the fixtures", "put it in the sidecar vocabulary"),
    "history": ("a commit subject or the history shape is wrong", "use 'type: text' subjects, no merges"),
    "fixup": ("a fixup commit has no target or touches a path its target lacks", "fix its subject or paths"),
    "cli-docs": ("an option is missing from README.md/docs/*.md or AGENTS.md", "document it in both places"),
    "paths": ("a real user's home path is in an added line", "write /Users/standard.analyst instead"),
    "email": ("an e-mail address other than the placeholders is in an added line", "write dev@example.com"),
    "redact": ("an added line matches a redaction rule", "remove or rewrite that text"),
    "tests-changed": ("bench/ or replay_bench.py changed and no test did", "add or change a test under tests/"),
    "tests": ("a unit test fails under the repo's Python", "run make test and fix the first failure"),
    "tests-py39": ("a unit test fails under the system Python 3.9", "run it with /usr/bin/python3 -m unittest"),
    "integration": ("an integration test fails against the mock server", "run make integration, fix the first"),
    "tree-unchanged": ("running the tests changed files in the tree", "stop the test writing into the tree"),
    "build-checks": ("tools/build_checks.py changed the tree: the sidecar is stale", "run it, commit the result"),
    "tests-fail-at-base": ("a new test passes at BASE", "make it fail there, or add '# passes-at-base: reason'"),
    "invariants": ("verdicts, reasons or JSON of shipped runs differ from BASE", "if intended, set EXPECT_CHANGES"),
    "autosquash": ("the fixups do not squash cleanly into their targets", "make each fixup touch its target's lines"),
    "release-history": ("fixup or merge commits are left", "autosquash before shipping"),
    "changelog": ("the CHANGELOG heading is not the pyproject version", "make them the same version"),
    "agents-size": ("AGENTS.md is over the 24,000 bytes the rule loaders accept", "shorten AGENTS.md"),
    "verdict": ("the verdict file lacks a line that a CODE-GO needs", "see arb-falsify, sections 2 and 4"),
    "report": ("the task report does not match the markers or falsifier files", "run check-task, stamp CODE-GO"),
}
TEST_RUNNER = """
import json, sys, unittest
class Result(unittest.TestResult):
    def __init__(self):
        super().__init__()
        self.passed = []
    def addSuccess(self, test):
        self.passed.append(test.id())
result = Result()
unittest.defaultTestLoader.loadTestsFromNames(sys.argv[1:]).run(result)
print("RESULT " + json.dumps(result.passed))
"""


class UsageError(Exception):
    """A problem with how the tool was called (exit 2)."""


class GitError(Exception):
    """A git command that had to succeed did not."""


def fail(check, path, line, message):
    """A finding that makes the run red."""
    return (check, "FAIL", path, line, message)


def info(check, message):
    """A fact shown with the findings of a check; it never fails the run."""
    return (check, "INFO", "", 0, message)


def clip(text, width=WIDTH):
    """The text cut to the width with '...' (every printed line stays within the width)."""
    if len(text) <= width:
        return text
    return text[:width - 3] + "..." if width > 3 else text[:width]


def whole(text):
    """The text on as many lines of the width as it needs, the later ones indented; a long word is never cut."""
    return textwrap.wrap(text, WIDTH, subsequent_indent="      ", break_long_words=False, break_on_hyphens=False)


def paint(code, text):
    """The text in a color; Clr holds empty strings when colors are off."""
    return code + text + Clr.RST


def setup_colors(stream, environ):
    """Turn colors on only for a terminal with NO_COLOR unset; returns whether they are on."""
    on = bool(stream.isatty() and not environ.get("NO_COLOR"))
    configure(on)
    return on


def section_lines(findings, verbose):
    """The findings of one check under its result line, grouped by file, then the notes: 10 FAILs, each cut to one line,
    unless verbose."""
    fails = [f for f in findings if f[1] == "FAIL"]
    shown = fails if verbose else fails[:SHOWN]
    lines = []
    by_path = {}
    for finding in shown + [f for f in findings if f[1] != "FAIL"]:
        by_path.setdefault(finding[2], []).append(finding)
    for path, group in by_path.items():
        if path:
            lines.append(paint(Clr.CYN, clip("  " + path)))
        for _, level, _, line, message in group:
            text = "%s%s%s%s" % ("    " if path else "  ", "info: " if level == "INFO" else "",
                                 "%d: " % line if line else "", message)
            for part in whole(text) if verbose else [clip(text)]:
                lines.append(paint(Clr.RED if level == "FAIL" else Clr.DIM, part))
    if len(shown) < len(fails):
        lines.append("  ... %d more, -v shows all" % (len(fails) - len(shown)))
    return lines


def result_line(name, counts, took):
    """One row: check, status (ok, INFO or FAIL), number of findings, time; padding comes before the colors."""
    status = "FAIL" if counts["FAIL"] else "INFO" if counts["INFO"] else "ok"
    color = {"FAIL": Clr.RED, "INFO": Clr.DIM, "ok": Clr.GRN}[status]
    return "%-*s %s %5d  %.1fs" % (NAME_WIDTH, name, paint(color, "%-6s" % status), counts["FAIL"] or counts["INFO"],
                                   took)


class Report:
    """Findings per check, shown one check at a time: on a terminal a live line says what runs and for how long, in
    a pipe a line says what starts; either way the result line and the findings follow the moment a check ends."""

    TICK = 1.0  # seconds between redraws of the live line

    def __init__(self, out=None, verbose=False):
        """Start empty; out is the stream the lines go to (default stdout)."""
        self.out = out or sys.stdout
        self.verbose = verbose
        self.live = bool(self.out.isatty())
        self.order = []
        self.counts = {}
        self.times = {}
        self.status = ""
        self.started = 0.0
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.ticker = None

    def register(self, names):
        """Make sure the checks appear in the summary even without findings."""
        for name in names:
            if name not in self.counts:
                self.order.append(name)
                self.counts[name] = {"FAIL": 0, "INFO": 0}

    def draw(self):
        """Redraw the live line (terminal only): what runs and the seconds so far."""
        width = max(1, shutil.get_terminal_size().columns - 1)
        text = clip("%s  %ds" % (self.status, time.time() - self.started), width)
        with self.lock:
            self.out.write("\r" + paint(Clr.DIM, text.ljust(width)))
            self.out.flush()

    def tick(self):
        """The ticker thread: a redraw every second until the check ends."""
        while not self.stop.wait(self.TICK):
            self.draw()

    def begin(self, name, doing):
        """A check starts: the live line on a terminal, one line elsewhere."""
        self.status = "%s: %s" % (name, doing)
        self.started = time.time()
        if self.live:
            self.stop.clear()
            self.draw()
            self.ticker = threading.Thread(target=self.tick, daemon=True)
            self.ticker.start()
        else:
            self.out.write("> %s\n" % clip(self.status, WIDTH - 2))
            self.out.flush()

    def step(self, doing):
        """A long check starts its next sub-step."""
        self.status = "%s: %s" % (self.status.split(":")[0], doing)
        if self.live:
            self.draw()
        else:
            self.out.write(clip("  . " + doing) + "\n")
            self.out.flush()

    def end(self):
        """The running check ended: stop the ticker and wipe the live line."""
        if self.ticker:
            self.stop.set()
            self.ticker.join()
            self.ticker = None
            with self.lock:
                self.out.write("\r" + " " * max(1, shutil.get_terminal_size().columns - 1) + "\r")

    def record(self, names, findings, took):
        """Show a finished check: its result line, then its findings; the secondary names of a group follow."""
        grouped = {name: [] for name in names}
        for finding in findings:
            grouped.setdefault(finding[0], []).append(finding)
        for name, items in grouped.items():
            self.register([name])
            for finding in items:
                self.counts[name][finding[1]] += 1
            self.times[name] = took if name == names[0] else 0.0
            self.out.write("\n".join([result_line(name, self.counts[name], self.times[name])] +
                                      section_lines(items, self.verbose)) + "\n")
        self.out.flush()

    def run(self, names, func, *args, doing=""):
        """Run one check (func returns findings); `doing` says what it runs."""
        self.register(names)
        self.begin(names[0], doing or "running")
        started = time.time()
        try:
            findings = func(*args)
        finally:
            self.end()
        self.record(names, findings, time.time() - started)

    def failures(self):
        """Number of FAIL findings so far."""
        return sum(c["FAIL"] for c in self.counts.values())

    def summary_lines(self):
        """The table: the result lines of every check under a header."""
        head = "%-*s %-6s %5s  %s" % (NAME_WIDTH, "check", "status", "count", "time")
        return [paint(Clr.BLD, head)] + [result_line(n, self.counts[n], self.times.get(n, 0.0)) for n in self.order]

    def finish(self):
        """Print the summary, what each failed check means and the verdict; return the exit code."""
        self.out.write("\n" + "\n".join(self.summary_lines()) + "\n")
        bad = [n for n in self.order if self.counts[n]["FAIL"]]
        if bad:
            self.out.write("\nwhat the failures mean, and what to do\n")
            for name in bad:
                means, todo = MEANINGS[name]
                self.out.write(clip("  %s: means: %s / do: %s" % (name, means, todo)) + "\n")
        failures = self.failures()
        self.out.write("check: GREEN\n" if not failures else "check: RED (%d failures)\n" % failures)
        self.out.flush()
        return 1 if failures else 0


def run_cmd(cmd, cwd, env=None, timeout=None):
    """Run a command and return the CompletedProcess with text output."""
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                          env=env, timeout=timeout, check=False)


def git(repo, *args, check=True, env=None):
    """Run git in repo; raise GitError on failure unless check is false."""
    proc = run_cmd(["git", "-c", "core.quotepath=off"] + list(args), repo, env)
    if check and proc.returncode != 0:
        raise GitError("git %s: %s" % (" ".join(args), proc.stderr.strip()))
    return proc


def arb_file(repo, name):
    """Path of a file in the per-worktree arb folder (git rev-parse --git-path works in linked worktrees)."""
    folder = git(repo, "rev-parse", "--git-path", "arb").stdout.strip()
    if not os.path.isabs(folder):
        folder = os.path.join(repo, folder)
    return os.path.join(folder, name)


def write_arb(repo, name, text):
    """Write a marker file into the arb folder."""
    path = arb_file(repo, name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    return path


def read_arb(repo, name):
    """Content of an arb marker, or None when it does not exist."""
    path = arb_file(repo, name)
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        return f.read().strip()


def head_sha(repo):
    """Full sha of HEAD."""
    return git(repo, "rev-parse", "HEAD").stdout.strip()


def is_dirty(repo):
    """True when git status --porcelain lists anything."""
    return bool(git(repo, "status", "--porcelain").stdout.strip())


def resolve_base(repo, arg=None, env=None):
    """Return (sha, where it came from): --base, env BASE, the arb/base file, else merge-base HEAD main."""
    env = os.environ if env is None else env
    stored = read_arb(repo, "base")
    if arg:
        source, ref = "--base", arg
    elif env.get("BASE"):
        source, ref = "env BASE", env["BASE"]
    elif stored:
        source, ref = "arb/base file", stored
    else:
        proc = git(repo, "merge-base", "HEAD", "main", check=False)
        if proc.returncode != 0:
            raise UsageError("no BASE: pass --base, set BASE, run 'check.py start', or have a main branch")
        source, ref = "merge-base HEAD main", proc.stdout.strip()
    proc = git(repo, "rev-parse", "--verify", "--quiet", ref + "^{commit}", check=False)
    if proc.returncode != 0:
        raise UsageError("BASE %s (%s) is not a commit" % (ref, source))
    return proc.stdout.strip(), source


def parse_added(diff_text):
    """Map path to the set of added line numbers (new side) from a zero-context diff."""
    added = {}
    path = None
    in_header = False
    for line in diff_text.splitlines():
        if line.startswith("diff --git "):
            in_header, path = True, None
        elif in_header and line.startswith("+++ "):
            path = line[6:].rstrip("\t") if line.startswith("+++ b/") else None
            if path is not None:
                added.setdefault(path, set())
        elif path is not None and HUNK.match(line):
            in_header = False
            m = HUNK.match(line)
            start = int(m.group(1))
            count = 1 if m.group(2) is None else int(m.group(2))
            added[path].update(range(start, start + count))
    return added


def count_lines(data):
    """Number of lines in a bytes object (a last line without newline counts)."""
    return data.count(b"\n") + (1 if data and not data.endswith(b"\n") else 0)


def collect_added(repo, base):
    """Added lines per path: the working tree against base, plus every line of untracked files."""
    diff = git(repo, "diff", base, "--unified=0", "--no-color", "--no-renames", "--no-ext-diff", "--no-textconv",
               "--diff-filter=d").stdout
    added = parse_added(diff)
    for path in git(repo, "ls-files", "--others", "--exclude-standard").stdout.splitlines():
        full = os.path.join(repo, path)
        if not os.path.isfile(full):
            continue
        with open(full, "rb") as f:
            data = f.read()
        if b"\0" not in data:
            added[path] = set(range(1, count_lines(data) + 1))
    return added


def source_path(path):
    """True for the Python files the AST checks cover: bench/, tools/ and replay_bench.py."""
    return path.endswith(".py") and (path == "replay_bench.py" or path.split("/")[0] in SOURCE_DIRS)


class Ctx:
    """A repo, a base and the added lines of the change; files are read and parsed once."""

    def __init__(self, repo, base, added=None, ruff=None, config=STRICT_CONFIG, cache_dir=CACHE_DIR):
        """Collect the added lines unless they are given."""
        self.repo = repo
        self.base = base
        self.added = collect_added(repo, base) if added is None else added
        self.ruff = ruff
        self.config = config
        self.cache_dir = cache_dir
        self.texts = {}
        self.trees = {}
        self.functions = None

    def lines(self, path):
        """Lines of a working-tree file; None when it is missing or binary."""
        if path not in self.texts:
            full = os.path.join(self.repo, path)
            lines = None
            if os.path.isfile(full):
                with open(full, "rb") as f:
                    data = f.read()
                if b"\0" not in data:
                    lines = data.decode("utf-8", errors="replace").splitlines()
            self.texts[path] = lines
        return self.texts[path]

    def text(self, path):
        """Whole text of a working-tree file ('' when missing)."""
        return "\n".join(self.lines(path) or [])

    def tree(self, path):
        """Parsed AST of a Python file; None on a syntax error or a missing file."""
        if path not in self.trees:
            tree = None
            if self.lines(path) is not None:
                with contextlib.suppress(SyntaxError):
                    tree = ast.parse(self.text(path), filename=path)
            self.trees[path] = tree
        return self.trees[path]

    def changed(self, keep):
        """Sorted changed paths for which keep(path) is true."""
        return sorted(p for p in self.added if keep(p))

    def python_files(self, folder):
        """Every .py file below a folder of the working tree (relative paths)."""
        found = []
        for base, dirs, files in os.walk(os.path.join(self.repo, folder)):
            dirs[:] = [d for d in dirs if d != "__pycache__"]
            # git names files with "/", and so must this list: it is matched against the diff's paths
            found += [os.path.relpath(os.path.join(base, f), self.repo).replace(os.sep, "/")
                      for f in files if f.endswith(".py")]
        return sorted(found)

    def source_files(self):
        """Working-tree files under bench/, tools/ plus replay_bench.py."""
        found = [p for d in SOURCE_DIRS for p in self.python_files(d)]
        return found + (["replay_bench.py"] if os.path.isfile(os.path.join(self.repo, "replay_bench.py")) else [])

    def text_files(self):
        """(path, lines, added line numbers) of every changed text file outside fixtures/."""
        for path in sorted(self.added):
            lines = None if path.startswith("fixtures/") else self.lines(path)
            if lines is not None:
                yield path, lines, self.added[path]


def decorators(node):
    """Decorator expressions of a def or class node (none for any other node)."""
    return node.decorator_list if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) else []


def intersects(node, lines):
    """True when a node's line range (decorators included) holds an added line."""
    first = min([node.lineno] + [d.lineno for d in decorators(node)])
    return any(n in lines for n in range(first, (node.end_lineno or node.lineno) + 1))


def ruff_findings(proc, repo, added):
    """Strict ruff diagnostics (JSON) on added lines only."""
    try:
        diags = json.loads(proc.stdout or "[]")
    except ValueError:
        return [fail("ruff-strict", "", 0, "ruff did not run: " + (proc.stderr.strip() or "no output"))]
    if proc.returncode not in (0, 1):
        return [fail("ruff-strict", "", 0, "ruff failed: " + proc.stderr.strip())]
    found = []
    top = os.path.realpath(repo)
    for diag in diags:
        rel = os.path.relpath(os.path.realpath(diag["filename"]), top).replace(os.sep, "/")  # as the diff names it
        row = diag["location"]["row"]
        lines = added.get(rel, ())
        message = "%s %s" % (diag["code"], diag["message"])
        if row in lines:
            found.append(fail("ruff-strict", rel, row, message))
        elif diag["code"] == "C901" and function_touched(diag["filename"], row, lines):
            found.append(("ruff-strict", "C901-TOUCHED", rel, row, message))
    return sorted(found, key=lambda f: (f[2], f[3]))


COMPLEXITY = re.compile(r"`([^`]+)` is too complex \((\d+) >")


def base_complexities(ctx, path):
    """{function name: complexity} of the functions over the limit in the BASE version of a file."""
    try:
        text = git(ctx.repo, "show", "%s:%s" % (ctx.base, path)).stdout
    except GitError:
        return {}
    cmd = [ctx.ruff, "check", "--config", ctx.config, "--select", "C901", "--output-format", "json", "--no-cache",
           "--stdin-filename", path, "-"]
    proc = subprocess.run(cmd, cwd=ctx.repo, input=text, capture_output=True, text=True, check=False)
    try:
        diags = json.loads(proc.stdout or "[]")
    except ValueError:
        return {}
    found = {}
    for diag in diags:
        m = COMPLEXITY.search(diag["message"])
        if m:
            found[m.group(1)] = int(m.group(2))
    return found


def settle_touched(ctx, finding, cache):
    """A C901 on a function the change touched but did not define is a FAIL; when the function was already over the
    limit at BASE the message says how far (an old debt is still the debt of whoever touches the function)."""
    check_name, _, path, row, message = finding
    m = COMPLEXITY.search(message)
    if path not in cache:
        cache[path] = base_complexities(ctx, path)
    before = cache[path].get(m.group(1)) if m else None
    return fail(check_name, path, row, message if before is None else "%s (was %d at BASE)" % (message, before))


def function_touched(filename, row, lines):
    """True when the function defined at `row` has an added line anywhere in its body: a function that grows past
    the complexity limit is the change's problem even when its def line is old."""
    if not lines:
        return False
    try:
        with open(filename, encoding="utf-8") as f:
            tree = ast.parse(f.read())
    except (OSError, SyntaxError, ValueError):
        return False
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.lineno == row:
            return intersects(node, lines)
    return False


def check_ruff_repo(ctx):
    """The repository's own ruff configuration over everything."""
    proc = run_cmd([ctx.ruff, "check", "--output-format", "concise", "--no-cache", "."], ctx.repo)
    if proc.returncode == 0:
        return []
    found = []
    for line in proc.stdout.splitlines():
        m = re.match(r"^(.+?):(\d+):\d+: (.*)$", line)
        if m:
            found.append(fail("ruff", m.group(1), int(m.group(2)), m.group(3)))
    return found or [fail("ruff", "", 0, (proc.stdout + proc.stderr).strip()[:300])]


def check_ruff_strict(ctx):
    """tools/ruff-strict.toml over the changed Python files, kept to added lines."""
    files = ctx.changed(lambda p: p.endswith(".py") and ctx.lines(p) is not None)
    if not files:
        return []
    cmd = [ctx.ruff, "check", "--config", ctx.config, "--output-format", "json", "--no-cache", "--force-exclude"]
    cache = {}
    found = [settle_touched(ctx, f, cache) if f[1] == "C901-TOUCHED" else f
             for f in ruff_findings(run_cmd(cmd + files, ctx.repo), ctx.repo, ctx.added)]
    return [f for f in found if not (f[4].startswith("C901") and waived_by(ctx, f[2], f[3], "C901"))]


def noqa_problem(line):
    """What is wrong with the noqa comment on a line (bare, or codes without a reason); None when fine."""
    m = NOQA.search(line)
    if not m:
        return None
    codes = NOQA_CODES.match(m.group("tail"))
    if not codes:
        return "bare noqa: name the rule codes and give a reason after them"
    if not codes.group("reason").strip():
        return "noqa without a reason after the codes"
    return None


def allow_problem(line):
    """What is wrong with the arb-allow comment on a line (no check, an unknown one, no reason); None when fine."""
    m = ALLOW.search(line)
    if not m:
        return None
    tail = ALLOW_TAIL.match(m.group("tail").strip())
    if not tail:
        return "arb-allow needs a colon, a check and a reason (%s)" % ", ".join(WAIVABLE)
    if tail.group("check") not in WAIVABLE:
        return "arb-allow names %r, which cannot be waived (%s)" % (tail.group("check"), ", ".join(WAIVABLE))
    return None if tail.group("reason").strip() else "arb-allow %s without a reason" % tail.group("check")


def waived_by(ctx, path, line, check):
    """True when the line carries a valid arb-allow comment for the check (a problem one waives nothing)."""
    lines = ctx.lines(path) or []
    text = lines[line - 1] if 0 < line <= len(lines) else ""
    m = ALLOW.search(text)
    tail = ALLOW_TAIL.match(m.group("tail").strip()) if m else None
    return bool(tail) and allow_problem(text) is None and tail.group("check") == check


def scan_comments(ctx, check, problem_of):
    """One finding for every added line of a Python file that problem_of(line) objects to."""
    found = []
    for path in ctx.changed(lambda p: p.endswith(".py")):
        lines = ctx.lines(path) or []
        for n in sorted(ctx.added[path]):
            problem = problem_of(lines[n - 1]) if n <= len(lines) else None
            if problem:
                found.append(fail(check, path, n, problem))
    return found


def check_allow(ctx):
    """Added arb-allow comments must name a waivable check and give a reason."""
    return scan_comments(ctx, "arb-allow", allow_problem)


def check_noqa(ctx):
    """Added noqa comments must name codes and give a reason."""
    return scan_comments(ctx, "noqa", noqa_problem)


def markdown_scan(lines):
    """Per line number: (text, exempt) for a Markdown file; code fences and a leading front matter are exempt."""
    out = {}
    front = bool(lines) and lines[0].strip() == "---"
    fenced = False
    for n, line in enumerate(lines, 1):
        if front:
            out[n] = (line, True)
            front = n == 1 or line.strip() != "---"
            continue
        marker = line.lstrip().startswith(("```", "~~~"))
        out[n] = (line, fenced or marker)
        fenced = fenced != marker
    return out


def markdown_line_problems(line, definitions):
    """Problems of one prose line of Markdown: width, trailing space, split code span, missing link definition."""
    problems = []
    plain = URL.sub("", line) if URL.search(line) else line
    if len(plain) > MARKDOWN_WIDTH and not line.startswith("|"):
        problems.append("line is %d characters (limit %d)" % (len(line), MARKDOWN_WIDTH))
    if line != line.rstrip():
        problems.append("trailing whitespace")
    if line.count("`") % 2:
        problems.append("odd number of backticks (code span split across lines?)")
    for m in REF_LINK.finditer(re.sub(r"`[^`]*`", "", line)):
        ref = (m.group(2) or m.group(1)).strip().lower()
        if ref not in definitions:
            problems.append("link reference [%s] has no definition in this file" % ref)
    return problems


def reference_definitions(lines):
    """Lower-cased names of the link reference definitions ([name]: url) of a Markdown file."""
    names = set()
    for line in lines:
        m = re.match(r"^\s*\[([^\]]+)\]:\s", line)
        if m:
            names.add(m.group(1).strip().lower())
    return names


def too_wide(line):
    """True when the width rule flags a prose line (URLs do not count, table rows are exempt)."""
    return len(URL.sub("", line)) > MARKDOWN_WIDTH and not line.startswith("|")


def wrap_line(line, width=MARKDOWN_WIDTH):
    """One prose line split at spaces outside code spans, each piece within width where a space allows; continuation
    lines keep quote markers and indent under list markers. Headings stay whole."""
    if line.lstrip().startswith("#"):
        return [line]
    quote, indent, marker = WRAP_PREFIX.match(line).groups()
    head = quote + indent + (marker or "")
    follow = quote + indent + " " * len(marker or "")
    text, out, prefix = line[len(head):], [], head
    while len(prefix) + len(text) > width:
        ticks, cuts = 0, []
        for i, char in enumerate(text):
            ticks += char == "`"
            if char == " " and ticks % 2 == 0 and i > 0:
                cuts.append(i)
        fits = [i for i in cuts if len(prefix) + i <= width]
        if not fits and not cuts:
            break
        cut = fits[-1] if fits else cuts[0]
        out.append((prefix + text[:cut]).rstrip())
        text, prefix = text[cut:].lstrip(" "), follow
    return out + [(prefix + text).rstrip() if out else prefix + text]


def wrap_text(text):
    """(new text, lines wrapped) of a Markdown file: only prose lines the width rule flags are split; code fences,
    front matter, table rows and headings stay as they are."""
    lines = text.split("\n")
    scan = markdown_scan(lines)
    out, wrapped = [], 0
    for n, line in enumerate(lines, 1):
        if not scan.get(n, (line, True))[1] and too_wide(line):
            pieces = wrap_line(line)
            wrapped += len(pieces) > 1
            out += pieces
        else:
            out.append(line)
    return "\n".join(out), wrapped


def markdown_findings(path, lines, numbers):
    """Markdown findings for the given line numbers of one file."""
    scan = markdown_scan(lines)
    definitions = reference_definitions(lines)
    found = []
    for n in numbers:
        line, fenced = scan.get(n, ("", True))
        if not fenced:
            found += [fail("markdown", path, n, p) for p in markdown_line_problems(line, definitions)]
    return found


def check_wrap(repo, paths):
    """check.py wrap: split too-wide prose lines of each Markdown file in place, then lint the whole file."""
    found = []
    for path in paths:
        full = os.path.join(os.getcwd(), path)
        rel = os.path.relpath(os.path.realpath(full), os.path.realpath(repo)).replace(os.sep, "/")
        rel = path if rel.startswith("../") else rel
        if not path.endswith(".md") or not os.path.isfile(full):
            found.append(fail("markdown", rel, 0, "not a Markdown file"))
            continue
        text = read_text_file(full)
        new, wrapped = wrap_text(text)
        if new != text:
            with open(full, "w", encoding="utf-8") as f:
                f.write(new)
        lines = new.splitlines()
        found.append(info("markdown", "%s: %d lines wrapped" % (rel, wrapped)))
        found += markdown_findings(rel, lines, range(1, len(lines) + 1))
    return found


def check_markdown(ctx):
    """Added lines of changed Markdown files."""
    found = []
    for path in ctx.changed(lambda p: p.endswith(".md")):
        found += markdown_findings(path, ctx.lines(path) or [], sorted(ctx.added[path]))
    return found


def module_bindings(tree, modules):
    """(project module names, other names) a module binds by import or top-level def/class."""
    mods, others = set(), set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            mods.update((a.asname or a.name.split(".")[0]) for a in node.names if a.name.split(".")[-1] in modules)
        elif isinstance(node, ast.ImportFrom):
            for a in node.names:
                (mods if a.name in modules else others).add(a.asname or a.name)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            others.add(node.name)
    return mods, others


def alias_of(value, mods, others):
    """Describe an assignment value that merely renames something else; None when it does not."""
    if isinstance(value, ast.Attribute) and isinstance(value.value, ast.Name) and value.value.id in mods:
        return "%s.%s" % (value.value.id, value.attr)
    if isinstance(value, ast.Name) and value.id in others:
        return value.id
    return None


def check_alias(ctx):
    """Module-level one-name aliases of another module's attribute or of a function or class."""
    modules = {os.path.splitext(os.path.basename(p))[0] for p in ctx.source_files()}
    found = []
    for path in ctx.changed(source_path):
        tree = ctx.tree(path)
        if tree is None:
            continue
        mods, others = module_bindings(tree, modules)
        for node in tree.body:
            single = isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
            target = alias_of(node.value, mods, others) if single and intersects(node, ctx.added[path]) else None
            if target:
                found.append(fail("alias", path, node.lineno, "%s is an alias of %s: use the original" %
                                  (node.targets[0].id, target)))
    return found


def module_constants(tree):
    """(name, line) of the UPPER_CASE names assigned at module level."""
    names = []
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names += [(t.id, node.lineno) for t in targets if isinstance(t, ast.Name) and UPPER.match(t.id)]
    return names


def top_level_names(tree):
    """(name, line) of top-level defs, classes and UPPER_CASE constants."""
    kinds = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    defs = [(n.name, n.lineno) for n in tree.body if isinstance(n, kinds)]
    return defs + module_constants(tree)


def used_elsewhere(name, own_path, own_line, texts):
    """True when the name occurs in a source file other than at its own definition line."""
    word = re.compile(r"\b%s\b" % re.escape(name))
    for path, lines in texts.items():
        for n, line in enumerate(lines, 1):
            if word.search(line) and not (path == own_path and n == own_line):
                return True
    return False


def check_test_only(ctx):
    """New top-level names that only tests use, or that nothing uses at all."""
    changed = [p for p in ctx.changed(source_path) if ctx.tree(p) is not None]
    if not changed:
        return []
    sources = {p: ctx.lines(p) or [] for p in ctx.source_files()}
    tests = {p: ctx.lines(p) or [] for p in ctx.python_files("tests")}
    found = []
    for path in changed:
        tree = ctx.tree(path)
        callables = {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
        for name, line in top_level_names(tree):
            if line not in ctx.added[path] or name.startswith("__") or name in ("main", "run"):
                continue
            if used_elsewhere(name, path, line, sources):
                continue
            if used_elsewhere(name, path, line, tests):
                found.append(fail("test-only", path, line, "%s is used by tests only: dead code in the product" % name))
            elif name in callables:
                found.append(fail("test-only", path, line, "%s is used nowhere: dead code" % name))
    return found


def check_dup_const(ctx):
    """A new module-level constant in bench/ that another bench/ module already defines."""
    changed = [p for p in ctx.changed(source_path) if p.startswith("bench/") and ctx.tree(p) is not None]
    if not changed:
        return []
    others = {}
    for path in ctx.python_files("bench"):
        if ctx.tree(path) is not None:
            for name, _ in module_constants(ctx.tree(path)):
                others.setdefault(name, []).append(path)
    found = []
    for path in changed:
        for name, line in module_constants(ctx.tree(path)):
            same = [p for p in others.get(name, []) if p != path]
            if line in ctx.added[path] and same:
                found.append(fail("dup-const", path, line, "constant %s is already defined in %s" % (name, same[0])))
    return found


def node_tokens(node):
    """Preorder tokens of a node: types plus attribute names, literals and keyword names (no variable names)."""
    out = []
    stack = [node]
    while stack:
        current = stack.pop()
        out.append(type(current).__name__)
        if isinstance(current, ast.Attribute):
            out.append(current.attr)
        elif isinstance(current, ast.Constant):
            out.append(repr(current.value))
        elif isinstance(current, ast.keyword) and current.arg:
            out.append(current.arg)
        stack.extend(reversed(list(ast.iter_child_nodes(current))))
    return out


def function_tokens(func):
    """Token list of a function body with variable and argument names normalised away (docstring left out)."""
    body = list(func.body)
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
        body = body[1:]
    return [token for stmt in body for token in node_tokens(stmt)]


def statement_count(func):
    """Statements inside a function, nested ones included."""
    return sum(isinstance(n, ast.stmt) for n in ast.walk(func)) - 1


def function_infos(ctx, path):
    """(line, name, statements, tokens) of every function of a file with at least 3 statements."""
    tree = ctx.tree(path)
    infos = []
    for node in ast.walk(tree) if tree is not None else []:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and statement_count(node) >= 3:
            infos.append((node, statement_count(node), function_tokens(node)))
    return infos


def best_match(tokens, count, others):
    """(ratio, other path, other function) of the most similar function among the candidates."""
    matcher = difflib.SequenceMatcher(None, autojunk=False)
    matcher.set_seq2(tokens)
    best = (0.0, "", None)
    for path, func, other_count, other_tokens in others:
        if abs(other_count - count) > 2:
            continue
        matcher.set_seq1(other_tokens)
        if matcher.real_quick_ratio() < 0.8 or matcher.quick_ratio() < 0.8:
            continue
        ratio = 1.0 if other_tokens == tokens else matcher.ratio()
        if ratio > best[0]:
            best = (ratio, path, func)
    return best


def check_dup_func(ctx):
    """New or changed functions that copy another function of bench/, tools/ or replay_bench.py."""
    changed = ctx.changed(source_path)
    mine = []
    for path in changed:
        mine += [(path,) + info for info in function_infos(ctx, path)
                 if statement_count(info[0]) >= 5 and intersects(info[0], ctx.added[path])]
    if not mine:
        return []
    others = [(p, f, c, t) for p in ctx.source_files() for f, c, t in function_infos(ctx, p)]
    pairs = {}
    for path, func, count, tokens in mine:
        ratio, other_path, other = best_match(tokens, count, [o for o in others if o[1] is not func])
        if ratio >= 0.8:
            left, right = (path, func), (other_path, other)
            pairs[frozenset([(path, func.lineno), (other_path, other.lineno)])] = (ratio, left, right)
    found = []
    for ratio, left, right in pairs.values():
        (path, func), (other_path, other) = sorted([left, right], key=lambda s: (s[0], s[1].lineno), reverse=True)
        if not (waived_by(ctx, path, func.lineno, "dup-func") or waived_by(ctx, other_path, other.lineno, "dup-func")):
            found.append(fail("dup-func", path, func.lineno, "%s is %d%% like %s (%s:%d)" %
                              (func.name, round(ratio * 100), other.name, other_path, other.lineno)))
    return sorted(found, key=lambda f: (f[2], f[3]))


def check_getattr_default(ctx):
    """getattr with a literal name and a default hides a missing field."""
    found = []
    for path in ctx.changed(source_path):
        for node in ast.walk(ctx.tree(path)) if ctx.tree(path) is not None else []:
            is_call = isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr"
            if is_call and len(node.args) == 3 and isinstance(node.args[1], ast.Constant) \
                    and isinstance(node.args[1].value, str) and node.lineno in ctx.added[path] \
                    and not waived_by(ctx, path, node.lineno, "getattr-default"):
                found.append(fail("getattr-default", path, node.lineno,
                                  "getattr(x, %r, default): read the attribute directly or fix the producer" %
                                  node.args[1].value))
    return found


def fixture_text(path, cache_dir):
    """Lowercased decoded text of a gzipped fixture, cached by the fixture's sha256."""
    with open(path, "rb") as f:
        data = f.read()
    cached = os.path.join(cache_dir, "fixture-%s.txt" % hashlib.sha256(data).hexdigest())
    if os.path.isfile(cached):
        with open(cached, encoding="utf-8") as f:
            return f.read()
    text = gzip.decompress(data).decode("utf-8", errors="replace").lower()
    os.makedirs(cache_dir, exist_ok=True)
    tmp = "%s.%d.tmp" % (cached, os.getpid())
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, cached)
    return text


def docstring_ids(tree):
    """Identity of the docstring constants of a module, class or function."""
    ids = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                ids.add(id(first.value))
    return ids


def vocabulary_tokens(ctx, path):
    """(line, token) of camelCase and kebab-case words in the string constants added to a file."""
    tree = ctx.tree(path)
    skip = docstring_ids(tree) if tree is not None else set()
    tokens = []
    for node in ast.walk(tree) if tree is not None else []:
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in skip \
                and intersects(node, ctx.added[path]):
            tokens += [(node.lineno, m.group(0)) for m in VOCAB.finditer(node.value) if len(m.group(0)) >= 6]
    return tokens


def check_fixture_vocab(ctx):
    """Words of the replay fixtures that new grading code in bench/ spells out (they belong in the sidecar)."""
    changed = [p for p in ctx.changed(source_path) if p.startswith("bench/")]
    candidates = [(p, n, t) for p in changed for n, t in vocabulary_tokens(ctx, p)]
    if not candidates:
        return []
    fixtures = sorted(os.path.join(ctx.repo, "fixtures", f) for f in os.listdir(os.path.join(ctx.repo, "fixtures"))
                      if f.endswith(".json.gz")) if os.path.isdir(os.path.join(ctx.repo, "fixtures")) else []
    texts = [fixture_text(f, ctx.cache_dir) for f in fixtures]
    known = {}
    found = []
    for path, line, token in candidates:
        if token not in known:
            in_fixture = any(token.lower() in t for t in texts)
            at_base = git(ctx.repo, "grep", "-i", "-w", "-q", "-F", token, ctx.base, "--", "bench",
                          check=False).returncode == 0
            known[token] = in_fixture and not at_base
        if known[token] and (path, line, token) not in found:
            found.append((path, line, token))
    return [fail("fixture-vocab", p, n, "fixture vocabulary in grading code: %s" % t) for p, n, t in found]


def commits_since(repo, base):
    """(sha, subject) of the commits in BASE..HEAD, oldest first."""
    out = git(repo, "log", "--reverse", "--format=%H%x00%s", base + "..HEAD").stdout
    return [tuple(line.split("\0", 1)) for line in out.splitlines() if line]


def fixup_target(repo, sha, subject):
    """Sha of the most recent earlier commit whose subject is the fixup's; None when there is none."""
    wanted = subject[len("fixup! "):]
    out = git(repo, "log", "--format=%H%x00%s", sha + "^", check=False).stdout
    for line in out.splitlines():
        found, _, title = line.partition("\0")
        if title == wanted:
            return found
    return None


def fixup_problems(repo, sha, subject):
    """Messages for one fixup commit: no target, or a changed path that does not exist at the target."""
    target = fixup_target(repo, sha, subject)
    if target is None:
        return ["fixup has no target: no earlier commit has the subject %r" % subject[len("fixup! "):]]
    changes = git(repo, "diff-tree", "--no-commit-id", "--name-status", "-r", "--no-renames", sha).stdout
    problems = []
    for line in changes.splitlines():
        status, _, path = line.partition("\t")
        if status[:1] in ("M", "D", "T") and git(repo, "cat-file", "-e", "%s:%s" % (target, path),
                                                 check=False).returncode != 0:
            problems.append("fixup touches %s, which does not exist at %s (autosquash will conflict)" %
                            (path, target[:8]))
    return problems


def check_history(ctx):
    """BASE is an ancestor, no merges, conventional subjects, fixups that autosquash cleanly."""
    repo = ctx.repo
    found = []
    if git(repo, "merge-base", "--is-ancestor", ctx.base, "HEAD", check=False).returncode != 0:
        return [fail("history", "", 0, "history rewritten since BASE (amend/rebase?)")]
    merges = git(repo, "rev-list", "--merges", ctx.base + "..HEAD").stdout.split()
    found += [fail("history", "", 0, "merge commit %s in BASE..HEAD" % m[:8]) for m in merges]
    for sha, subject in commits_since(repo, ctx.base):
        if not SUBJECT.match(subject):
            found.append(fail("history", "", 0, "%s: subject %r does not match 'type: text'" % (sha[:8], subject)))
        if subject.startswith("fixup! "):
            found += [fail("fixup", "", 0, "%s: %s" % (sha[:8], p)) for p in fixup_problems(repo, sha, subject)]
    return found


def added_cli_options(ctx):
    """(option, line) of each long option string of an add_argument call on an added line of replay_bench.py."""
    tree = ctx.tree("replay_bench.py")
    added = ctx.added.get("replay_bench.py", ())
    found = []
    for node in ast.walk(tree) if tree else ():
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
            for arg in node.args:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and LONG_OPTION.match(arg.value):
                    hit = [n for n in range(arg.lineno, arg.end_lineno + 1) if n in added]
                    if hit:
                        found.append((arg.value, hit[0]))
    return sorted(found, key=lambda item: item[1])


def check_cli_docs(ctx):
    """Every long option added to replay_bench.py must be in README.md or docs/*.md, and in AGENTS.md."""
    user_docs = ["README.md"] + glob_names(ctx.repo, "docs", ".md")
    docs = {"README.md or docs/*.md": "\n".join(ctx.text(doc) for doc in user_docs), "AGENTS.md": ctx.text("AGENTS.md")}
    found = []
    for option, n in added_cli_options(ctx):
        for doc, body in docs.items():
            if not re.search(re.escape(option) + r"(?![\w-])", body):
                found.append(fail("cli-docs", "replay_bench.py", n,
                                  "option %s is not documented in %s" % (option, doc)))
    return found


def scan_added(ctx, check, is_bad, message):
    """One finding for every added line of a text file outside fixtures/ that is_bad(line) objects to."""
    found = []
    for path, lines, added in ctx.text_files():
        found += [fail(check, path, n, message) for n in sorted(added) if n <= len(lines) and is_bad(lines[n - 1])]
    return found


def check_paths(ctx):
    """Home directories of real people in added lines."""
    return scan_added(ctx, "paths", lambda line: any(n != "standard.analyst" for n in HOME_PATH.findall(line)),
                      "home path of a real user: use /Users/standard.analyst")


def check_email(ctx):
    """E-mail addresses other than the placeholder ones in added lines."""
    return scan_added(ctx, "email", lambda line: any(d.lower() not in ALLOWED_EMAIL for d in EMAIL.findall(line)),
                      "e-mail address: use dev@example.com")


def check_redact(ctx):
    """Added lines that match a rule of sources/redact.json (never prints the matched text)."""
    rules_file = os.path.join(ctx.repo, "sources", "redact.json")
    if not os.path.isfile(rules_file):
        return []
    with open(rules_file, encoding="utf-8") as f:
        rules = json.load(f)
    found = []
    for path, lines, added in ctx.text_files():
        for n in sorted(added):
            for pattern, replacement in rules:
                if n <= len(lines) and re.search(pattern, lines[n - 1]):
                    found.append(fail("redact", path, n, "matches a redaction rule (replacement: %s)" % replacement))
    return found


def has_code_change(ctx, path):
    """True when a file's added lines include something other than blank lines and '#' comments (docstrings count)."""
    lines = ctx.lines(path) or []
    return any(lines[n - 1].strip() and not lines[n - 1].lstrip().startswith("#")
               for n in ctx.added.get(path, ()) if 1 <= n <= len(lines))


def check_tests_changed(ctx):
    """bench/ or replay_bench.py changed (not comment-only) but no test did."""
    code = any((p.startswith("bench/") or p == "replay_bench.py") and has_code_change(ctx, p) for p in ctx.added)
    if code and not any(p.startswith("tests/") for p in ctx.added):
        return [fail("tests-changed", "", 0, "bench/ or replay_bench.py changed but no file under tests/ did")]
    return []


def check_agents_size(ctx):
    """AGENTS.md size in bytes; Antigravity caps rule files at 24,000 bytes (docs/rules.md). INFO only when edited."""
    path = os.path.join(ctx.repo, "AGENTS.md")
    size = os.path.getsize(path) if os.path.isfile(path) else 0
    found = []
    if size > AGENTS_LIMIT:
        found.append(fail("agents-size", "AGENTS.md", 0, "%d bytes is over %d (Antigravity caps rule files at 24,000 "
                          "bytes)" % (size, AGENTS_LIMIT)))
    if "AGENTS.md" in ctx.added:
        found.append(info("agents-size", "AGENTS.md is %d bytes (limit %d)" % (size, AGENTS_LIMIT)))
    return found


QUICK_CHECKS = (
    (("ruff",), check_ruff_repo, "ruff check ."),
    (("ruff-strict",), check_ruff_strict, "ruff check --config tools/ruff-strict.toml on the changed .py files"),
    (("noqa",), check_noqa, "scanning added lines for noqa comments"),
    (("arb-allow",), check_allow, "scanning added lines for arb-allow comments"),
    (("markdown",), check_markdown, "scanning added lines of changed .md files"),
    (("alias",), check_alias, "parsing changed files for one-name aliases"),
    (("test-only",), check_test_only, "looking for new names that only tests use"),
    (("dup-const",), check_dup_const, "comparing new constants with the other bench/ modules"),
    (("dup-func",), check_dup_func, "comparing new or changed functions with every function"),
    (("getattr-default",), check_getattr_default, "parsing changed files for getattr with a default"),
    (("fixture-vocab",), check_fixture_vocab, "looking up new words of bench/ in the fixtures"),
    (("history", "fixup"), check_history, "git log BASE..HEAD: subjects, merges, fixup targets"),
    (("cli-docs",), check_cli_docs, "new options of replay_bench.py against README.md, docs/*.md and AGENTS.md"),
    (("paths",), check_paths, "scanning added lines for home paths"),
    (("email",), check_email, "scanning added lines for e-mail addresses"),
    (("redact",), check_redact, "scanning added lines against sources/redact.json"),
    (("tests-changed",), check_tests_changed, "bench/ and replay_bench.py changes against tests/ changes"),
    (("agents-size",), check_agents_size, "size of AGENTS.md against the limit of the rule loaders"),
)


def venv_tools(repo):
    """(python, ruff) of the repo's .venv; a UsageError when it is missing."""
    python = os.path.join(repo, ".venv", "bin", "python")
    ruff = os.path.join(repo, ".venv", "bin", "ruff")
    for tool in (python, ruff):
        if not os.path.exists(tool):
            raise UsageError("%s does not exist: run 'make bootstrap' (the checks never fall back to system python)"
                             % os.path.relpath(tool, repo))
    return python, ruff


def run_quick(report, repo, base):
    """The quick level: style, history, content and new-tests-at-BASE checks on the change since base; returns Ctx."""
    python, ruff = venv_tools(repo)
    ctx = Ctx(repo, base, ruff=ruff)
    for names, func, doing in QUICK_CHECKS:
        report.run(names, func, ctx, doing=doing)
    report.run(["tests-fail-at-base"], lambda: check_tests_fail_at_base(ctx, python, step=report.step),
               doing="new tests against a BASE worktree")
    return ctx


def suite_findings(name, returncode, output):
    """Findings of one unittest run: any failure or error is red, there is no allowance for known failures."""
    ran = re.search(r"^Ran (\d+) tests?", output, re.MULTILINE)
    counts = re.search(r"^FAILED \((.*)\)", output, re.MULTILINE)
    bad = [line.strip() for line in output.splitlines() if re.match(r"^(FAIL|ERROR): ", line)]
    if returncode == 0 and ran and not counts:
        return [info(name, "%s tests" % ran.group(1))]
    head = "%s tests, %s" % (ran.group(1) if ran else "no", counts.group(1) if counts else "exit code %d" % returncode)
    found = [fail(name, "", 0, head)]
    found += [fail(name, "", 0, line) for line in bad[:20]]
    if not ran:
        found.append(fail(name, "", 0, output.strip()[-300:]))
    return found


def run_suite(name, cmd, repo, env=None):
    """Run a unittest command line and grade its output."""
    proc = run_cmd(cmd, repo, env)
    return suite_findings(name, proc.returncode, proc.stdout + proc.stderr)


def check_suite_py39(repo):
    """Unit tests under /usr/bin/python3 when that is Python 3.9, the CI floor."""
    system = "/usr/bin/python3"
    if not os.path.exists(system):
        return [info("tests-py39", "skipped: %s does not exist" % system)]
    version = run_cmd([system, "-c", "import sys; print('%d.%d' % sys.version_info[:2])"], repo).stdout.strip()
    if version != "3.9":
        return [info("tests-py39", "skipped: %s is Python %s, not 3.9" % (system, version))]
    return run_suite("tests-py39", [system, "-m", "unittest", "discover", "-s", "tests"], repo)


def tree_snapshot(repo):
    """git status --porcelain plus a content hash of every listed file (status alone misses edits)."""
    status = git(repo, "status", "--porcelain", "-uall").stdout
    hashes = {}
    for line in status.splitlines():
        path = line[3:].split(" -> ")[-1]
        full = os.path.join(repo, path)
        if os.path.isfile(full):
            with open(full, "rb") as f:
                hashes[path] = hashlib.sha1(f.read()).hexdigest()
    return status, hashes


def snapshot_findings(name, before, after, what):
    """Findings for two snapshots that should be equal."""
    if before == after:
        return []
    paths = sorted(set(before[1]) ^ set(after[1]) | {p for p in before[1] if before[1].get(p) != after[1].get(p)})
    if not paths:
        paths = ["(status output differs)"]
    return [fail(name, p, 0, "%s changed the tree" % what) for p in paths[:20]]


def check_build_checks(repo, python):
    """tools/build_checks.py must leave the tree as it found it (the sidecar is up to date)."""
    before = tree_snapshot(repo)
    proc = run_cmd([python, "tools/build_checks.py"], repo)
    found = []
    if proc.returncode != 0:
        found.append(fail("build-checks", "", 0, "build_checks.py exited %d: %s" %
                          (proc.returncode, (proc.stderr or proc.stdout).strip()[-300:])))
    return found + snapshot_findings("build-checks", before, tree_snapshot(repo), "build_checks.py")


@contextlib.contextmanager
def throwaway_worktree(repo, rev, root, branch=None):
    """A temporary worktree of rev under root (optionally on a new branch), always removed afterwards."""
    os.makedirs(root, exist_ok=True)
    path = tempfile.mkdtemp(prefix="wt-", dir=root)
    try:
        args = ["worktree", "add", "-b", branch, path, rev] if branch else ["worktree", "add", "--detach", path, rev]
        git(repo, *args)
        yield path
    finally:
        git(repo, "worktree", "remove", "--force", path, check=False)
        shutil.rmtree(path, ignore_errors=True)
        git(repo, "worktree", "prune", check=False)
        if branch:
            git(repo, "branch", "-D", branch, check=False)


def test_method_ids(tree, module):
    """{module.Class.method: def line} of the test methods in a parsed test file."""
    found = {}
    for cls in [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)] if tree is not None else []:
        for node in cls.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
                found["%s.%s.%s" % (module, cls.name, node.name)] = node.lineno
    return found


def changed_test_methods(ctx, path):
    """(module.Class.method, line) of the NEW test methods of a file: a def line the change added, for a test that
    did not exist at BASE. An edited or re-wrapped existing test may pass at BASE; a new one must not."""
    module = path[:-3].replace("/", ".")
    try:
        base_tree = ast.parse(git(ctx.repo, "show", "%s:%s" % (ctx.base, path)).stdout)
    except (GitError, SyntaxError, ValueError):
        base_tree = None
    existing = test_method_ids(base_tree, module)
    return [(tid, line) for tid, line in test_method_ids(ctx.tree(path), module).items()
            if line in ctx.added[path] and tid not in existing]


def waived(lines, line):
    """True when a test's def line or the line above carries a passes-at-base reason."""
    marker = re.compile(r"#\s*passes-at-base:\s*\S")
    return any(marker.search(lines[i]) for i in (line - 1, line - 2) if 0 <= i < len(lines))


def run_tests_at(python, root, ids):
    """Ids of the tests that pass when run from root (a runner script prints the passed ids as JSON). `-S` keeps
    site-packages out: an editable install of the checkout would otherwise supply, from the checkout, every module
    the tree at root does not have, and a new module's tests would pass at BASE."""
    proc = run_cmd([python, "-S", "-c", TEST_RUNNER] + ids, root, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
                   timeout=600)
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("RESULT "):
            return set(json.loads(line[7:]))
    return set()


def copy_tests(repo, root, paths):
    """Copy the working-tree versions of the changed files under tests/ into a tree."""
    for path in paths:
        target = os.path.join(root, path)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        shutil.copyfile(os.path.join(repo, path), target)


def skip_step(doing):
    """The progress callback of a caller that shows none."""


def check_tests_fail_at_base(ctx, python, work_root=WORK_DIR, step=skip_step):
    """Every new or changed test must fail at BASE; one that passes there tests nothing of the change. A test-only
    change (every changed path under tests/) is INFO: BASE with the changed tests copied in is HEAD."""
    tests = {}
    for path in ctx.changed(lambda p: p.startswith("tests/") and p.endswith(".py")):
        tests[path] = changed_test_methods(ctx, path)
    ids = [(path, test, line) for path, methods in tests.items() for test, line in methods]
    if not ids:
        return [info("tests-fail-at-base", "no new or changed tests")]
    if all(p.startswith("tests/") for p in ctx.added):
        return [info("tests-fail-at-base", "test-only change, %d new tests: red at BASE cannot apply (BASE with the "
                     "changed tests is HEAD)" % len(ids))]
    found, waived_count = [], 0
    step("creating a worktree of BASE %s and running %d new tests there" % (ctx.base[:8], len(ids)))
    with throwaway_worktree(ctx.repo, ctx.base, work_root) as root:
        copy_tests(ctx.repo, root, ctx.changed(lambda p: p.startswith("tests/") and os.path.isfile(
            os.path.join(ctx.repo, p))))
        for path in tests:
            module_ids = [test for p, test, _ in ids if p == path]
            passed = run_tests_at(python, root, module_ids) if module_ids else set()
            for test, line in tests[path]:
                if test in passed:
                    if waived(ctx.lines(path) or [], line):
                        waived_count += 1
                    else:
                        found.append(fail("tests-fail-at-base", path, line, "%s passes at BASE: it does not test the "
                                          "change (or add '# passes-at-base: reason')" % test))
    return found or [info("tests-fail-at-base", "%d tests fail at BASE, %d waived (passes-at-base)" %
                          (len(ids) - waived_count, waived_count))]


def state_rels(root, folder):
    """{state name as plain JSONL: relative path} of the states in a folder: `.jsonl` or `.jsonl.gz`, so a tree that
    ships them gzipped and one that ships them plain dump the same job names (the plain file wins a pair)."""
    found = {}
    for rel in sorted(glob_names(root, folder, ".jsonl.gz")) + sorted(glob_names(root, folder, ".jsonl")):
        name = os.path.basename(rel)
        found[name[:-len(".gz")] if name.endswith(".gz") else name] = rel
    return found


def state_rel(root, rel_without_ext):
    """The relative path of a state given without its extension, in `root`: the plain file, else the gzipped one, else
    None."""
    for ext in (".jsonl", ".jsonl.gz"):
        if os.path.isfile(os.path.join(root, rel_without_ext + ext)):
            return rel_without_ext + ext
    return None


def invariant_jobs(root):
    """(tag, name, argv, skip reason) jobs of the invariants dump for a tree."""
    jobs = []
    for folder in ("refs", "samples", "baselines"):
        for name, rel in state_rels(root, "fixtures/%s" % folder).items():
            jobs.append(("plain", name, ["--state", rel], None))
    ref = state_rel(root, INVARIANT_REF)
    if ref is None:
        return jobs + [("ref", "all", None, "%s does not exist" % INVARIANT_REF)]
    for name, rel in state_rels(root, "fixtures/samples").items():
        if "coding-large_t0_" in rel:
            for match in MATCHES:
                jobs.append(("ref-" + match, name, ["--state", rel, "--reference", ref, "--match", match], None))
    left, right = state_rel(root, INVARIANT_LEFT), state_rel(root, INVARIANT_RIGHT)
    if left and right:
        jobs.append(("json", "compare", ["--state", left, "--compare-state", right,
                                         "--reference", ref, "--match", "targets"], None))
    return jobs


def glob_names(root, folder, suffix):
    """Relative paths of the files of a folder with a suffix (empty when the folder is missing)."""
    full = os.path.join(root, folder)
    return [folder + "/" + f for f in os.listdir(full) if f.endswith(suffix)] if os.path.isdir(full) else []


def case_lines(tag, name, document):
    """Dump lines of the cases of a JSON report document."""
    lines = []
    for run in document.get("runs", []):
        for case in run.get("cases", []):
            reason = str(case.get("reason") or "").replace("\n", "\\n")
            lines.append("%s %s %s %s %s" % (tag, name, case.get("id"), case.get("verdict"), reason))
    return lines


def run_job(root, python, job, states_dir):
    """The dump lines of one invariants job."""
    tag, name, argv, skipped = job
    if skipped:
        return ["skip %s %s %s" % (tag, name, skipped)]
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", NO_COLOR="1", REPLAY_BENCH_STATES_DIR=states_dir)
    proc = run_cmd([python, "-S", "replay_bench.py"] + argv + ["--report-format", "json"], root, env, timeout=900)
    try:
        document = json.loads(proc.stdout)
    except ValueError:
        reason = (proc.stderr.strip().splitlines() or ["no output"])[-1][:120]
        return ["skip %s %s rc=%d: %s" % (tag, name, proc.returncode, reason)]
    if tag == "json":
        document.get("tool", {}).pop("git_commit", None)
        return ["json " + json.dumps(document, sort_keys=True)]
    return case_lines(tag, name, document)


def dump_invariants(root, python, workers):
    """The invariants dump of a tree: verdicts and reasons of the shipped runs, and one comparison document."""
    states_dir = tempfile.mkdtemp(prefix="arb-states-")
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(lambda job: run_job(root, python, job, states_dir), invariant_jobs(root)))
    finally:
        shutil.rmtree(states_dir, ignore_errors=True)
    return sorted(line for lines in results for line in lines)


def parse_dump(lines):
    """Map each dump line to a key and a value, for comparison."""
    parsed = {}
    for line in lines:
        parts = line.split(" ", 4)
        if parts[0] == "json":
            parsed[("json",)] = line
        elif parts[0] == "skip":
            parsed[("skip", parts[1], parts[2])] = " ".join(parts[3:])
        elif len(parts) >= 4:
            parsed[(parts[0], parts[1], parts[2])] = (parts[3], parts[4] if len(parts) > 4 else "")
    return parsed


def diff_kind(key, before, after):
    """The kind of one difference: cases (removed, or a skip line that changed or is new), head-only, skipped-at-base
    (a job BASE could not run), json, verdicts or reasons."""
    if key[0] == "skip":
        return BASE_SKIPPED if after is None else "cases"
    if after is None:
        return "cases"
    if before is None:
        return HEAD_ONLY
    if key[0] == "json":
        return "json"
    return "verdicts" if before[0] != after[0] else "reasons"


def key_file(key):
    """The state file (or the json document) a dump key belongs to."""
    return key[2] if key[0] == "skip" else key[1] if len(key) > 1 else key[0]


def classify_diff(base_lines, head_lines):
    """Differences between two invariant dumps: {kind: [(file, "key: before -> after")]} for the kinds verdicts,
    reasons, json, cases, head-only (a key only HEAD has: a new suite, flag or file) and skipped-at-base (a job
    BASE could not run)."""
    base, head = parse_dump(base_lines), parse_dump(head_lines)
    kinds = {kind: [] for kind in CHANGE_KINDS + (HEAD_ONLY, BASE_SKIPPED)}
    for key in sorted(set(base) | set(head)):
        before, after = base.get(key), head.get(key)
        if before != after:
            kinds[diff_kind(key, before, after)].append((key_file(key), "%s: %s -> %s" % (
                " ".join(key), format_side(before), format_side(after))))
    return kinds


def format_side(value):
    """One side of a difference, shortened."""
    if value is None:
        return "(absent)"
    text = value if isinstance(value, str) else " ".join(value).strip()
    return text if len(text) <= 100 else text[:97] + "..."


def per_file(entries):
    """'a.jsonl 3, b.jsonl 1': the number of entries per file, the biggest first."""
    counts = {}
    for name, _ in entries:
        counts[name] = counts.get(name, 0) + 1
    return ", ".join("%s %d" % (n, c) for n, c in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))


def invariant_findings(kinds, expect, seconds, cached, verbose=False):
    """Findings from classified differences: a head-only key is a note, any other kind not expected fails with the
    counts per kind and file, at most 10 example lines and the EXPECT_CHANGES that would allow it."""
    name = "invariants"
    head_only = kinds.get(HEAD_ONLY, [])
    skipped = kinds.get(BASE_SKIPPED, [])
    counts = ", ".join("%s %d" % (k, len(kinds[k])) for k in CHANGE_KINDS)
    found = [info(name, "differences: %s (%.0fs, BASE dump %s)" % (counts, seconds, "cached" if cached else "built"))]
    if head_only:
        found.append(info(name, "%d cases exist only at HEAD: new suites, flags or files" % len(head_only)))
        if verbose:
            found.append(info(name, "only at HEAD, per file: " + per_file(head_only)))
    if skipped:
        reason = skipped[0][1].split(": ", 1)[1].rsplit(" -> ", 1)[0]
        found.append(info(name, "%d jobs could not run at BASE: %s" % (len(skipped), reason)))
    unexpected = [k for k in CHANGE_KINDS if kinds[k] and k not in expect]
    for kind in unexpected:
        found.append(fail(name, "", 0, "%d %s differences vs BASE in %s" % (len(kinds[kind]), kind,
                                                                             per_file(kinds[kind]))))
    if unexpected:
        allowed = [k for k in CHANGE_KINDS if k in expect or k in unexpected]
        found.append(info(name, "if every one is intended, allow it: EXPECT_CHANGES=%s" % ",".join(allowed)))
    examples = [line for k in unexpected for _, line in kinds[k]]
    return found + [info(name, line) for line in (examples if verbose else examples[:SHOWN])]


def check_invariants(ctx, python, expect, verbose=False, work_root=WORK_DIR, step=skip_step):
    """Compare the invariants dump of the working tree with BASE's (cached by base sha)."""
    started = time.time()
    workers = max(2, (os.cpu_count() or 4) // 2)
    cached_file = os.path.join(ctx.cache_dir, "invariants-%s.txt" % ctx.base)
    cached = os.path.isfile(cached_file)
    step("BASE %s: %s" % (ctx.base[:8], "reading the cached dump" if cached else "building the dump (minutes)"))
    if cached:
        with open(cached_file, encoding="utf-8") as f:
            base_lines = f.read().splitlines()
    else:
        with throwaway_worktree(ctx.repo, ctx.base, work_root) as root:
            base_lines = dump_invariants(root, python, workers)
        os.makedirs(ctx.cache_dir, exist_ok=True)
        with open(cached_file, "w", encoding="utf-8") as f:
            f.write("\n".join(base_lines) + "\n")
    step("HEAD: dumping verdicts, reasons and the JSON report of the shipped runs")
    head_lines = dump_invariants(ctx.repo, python, workers)
    return invariant_findings(classify_diff(base_lines, head_lines), expect, time.time() - started, cached, verbose)


def autosquash_oldest(repo, targets, order):
    """The oldest commit the rebase must start from: every fixup after it has its target inside the span."""
    oldest = min(targets, key=order.index)
    subjects = dict(line.split("\0", 1) for line in
                    git(repo, "log", "--format=%H%x00%s", "HEAD").stdout.splitlines() if line)
    while True:
        wanted = [fixup_target(repo, sha, subjects[sha]) for sha in order[order.index(oldest):]
                  if subjects[sha].startswith("fixup! ")]
        older = [t for t in wanted if t is not None and order.index(t) < order.index(oldest)]
        if not older:
            return oldest
        oldest = min(older, key=order.index)


def check_autosquash(ctx, work_root=WORK_DIR, step=skip_step):
    """If BASE..HEAD holds fixup commits, autosquash them in a throwaway worktree: no conflict, same tree."""
    repo = ctx.repo
    commits = commits_since(repo, ctx.base)
    targets = [fixup_target(repo, sha, subject) for sha, subject in commits if subject.startswith("fixup! ")]
    if not targets:
        return [info("autosquash", "no fixups")]
    if None in targets:
        return [fail("autosquash", "", 0, "a fixup has no target (see the fixup check)")]
    order = git(repo, "rev-list", "--reverse", "HEAD").stdout.split()
    oldest = autosquash_oldest(repo, targets, order)
    head = head_sha(repo)
    parent = git(repo, "rev-parse", "--verify", "--quiet", oldest + "^", check=False)
    upstream = [parent.stdout.strip()] if parent.returncode == 0 else ["--root"]
    branch = "arb-autosquash-%d" % os.getpid()
    env = dict(os.environ, GIT_SEQUENCE_EDITOR=":", GIT_EDITOR=":")
    step("rebasing %d fixups from %s in a throwaway worktree" % (len(targets), oldest[:8]))
    with throwaway_worktree(repo, head, work_root, branch=branch) as root:
        proc = git(root, "-c", "user.name=check", "-c", "user.email=check@example.com", "rebase", "-i", "--autosquash",
                   "--empty=drop", *upstream, check=False, env=env)
        if proc.returncode != 0:
            conflicts = git(root, "diff", "--name-only", "--diff-filter=U", check=False).stdout.split()
            stopped = git(root, "show", "-s", "--format=%h %s", "REBASE_HEAD", check=False).stdout.strip()
            git(root, "rebase", "--abort", check=False)
            message = "autosquash conflicts at " + stopped if stopped else "autosquash conflicts"
            return [fail("autosquash", p, 0, message) for p in conflicts] or \
                [fail("autosquash", "", 0, "autosquash stopped: " + proc.stderr.strip()[-300:])]
        return autosquash_result(root, head, upstream)


def autosquash_result(root, head, upstream):
    """Findings after a clean autosquash: the tree must equal the original and no fixup may remain."""
    found = []
    if git(root, "diff", "--quiet", "HEAD", head, check=False).returncode != 0:
        found.append(fail("autosquash", "", 0, "the autosquashed tree differs from HEAD"))
    span = "HEAD" if upstream == ["--root"] else upstream[0] + "..HEAD"
    left = [s for s in git(root, "log", "--format=%s", span).stdout.splitlines() if s.startswith("fixup! ")]
    found += [fail("autosquash", "", 0, "fixup commit remains after autosquash: %s" % s) for s in left]
    return found or [info("autosquash", "fixups squash cleanly")]


def check_release_history(ctx):
    """No fixup or squash commits and no merges in BASE..HEAD."""
    found = []
    for sha, subject in commits_since(ctx.repo, ctx.base):
        if subject.startswith(("fixup!", "squash!")):
            found.append(fail("release-history", "", 0, "%s: %s still has to be squashed" % (sha[:8], subject)))
    merges = git(ctx.repo, "rev-list", "--merges", ctx.base + "..HEAD").stdout.split()
    return found + [fail("release-history", "", 0, "merge commit %s" % m[:8]) for m in merges]


def check_changelog(ctx):
    """The first version heading of CHANGELOG.md is the version in pyproject.toml."""
    heading = re.search(r"^##\s+\[?v?(\d+\.\d+\.\d+[^\]\s]*)\]?", ctx.text("CHANGELOG.md"), re.MULTILINE)
    version = re.search(r'^version\s*=\s*"([^"]+)"', ctx.text("pyproject.toml"), re.MULTILINE)
    if not heading or not version:
        return [fail("changelog", "CHANGELOG.md", 0, "no version heading in CHANGELOG.md or no version in pyproject")]
    if heading.group(1) != version.group(1):
        return [fail("changelog", "CHANGELOG.md", 0, "first version heading %s, pyproject.toml says %s" %
                     (heading.group(1), version.group(1)))]
    return []


def run_task(report, repo, base, expect):
    """The task level; returns after quick when quick is red."""
    ctx = run_quick(report, repo, base)
    if report.failures():
        return
    python, _ = venv_tools(repo)
    before = tree_snapshot(repo)
    report.run(["tests"], run_suite, "tests", ["make", "test"], repo, doing="make test")
    report.run(["tests-py39"], check_suite_py39, repo, doing="/usr/bin/python3 -m unittest discover -s tests")
    report.run(["integration"], run_suite, "integration", ["make", "integration"], repo, doing="make integration")
    report.run(["tree-unchanged"], snapshot_findings, "tree-unchanged", before, tree_snapshot(repo), "the tests",
               doing="git status and file hashes against the start of the tests")
    report.run(["build-checks"], check_build_checks, repo, python, doing="tools/build_checks.py, then git status")
    report.run(["invariants"], lambda: check_invariants(ctx, python, expect, report.verbose, step=report.step),
               doing="verdicts, reasons and JSON of the shipped runs against BASE")
    report.run(["autosquash"], lambda: check_autosquash(ctx, step=report.step),
               doing="git rebase --autosquash in a worktree")


def finish_task(report, repo):
    """Write the check-task marker on a green run (not on a dirty tree), delete it on a red one."""
    marker = arb_file(repo, "check-task.pass")
    if report.failures():
        with contextlib.suppress(FileNotFoundError):
            os.remove(marker)
    elif is_dirty(repo):
        report.out.write("note: no marker written, the tree is dirty (commit, then run the task check again)\n")
    else:
        write_arb(repo, "check-task.pass", head_sha(repo))
        report.out.write("note: wrote %s\n" % marker)
    return report.finish()


def probe_problems(text):
    """What the two probe paragraphs of a verdict file lack: each names the result it expected, written before the run,
    and ends in `caught:`; an escaped probe cannot stand under a CODE-GO."""
    problems = []
    for name in PROBES:
        m = re.search(r"^\**%s:\**(.*?)(?=^\s*$|^#|^\*\*[^*\n]+:\*\*|\Z)" % re.escape(name), text,
                      re.MULTILINE | re.DOTALL)
        body = m.group(1) if m else ""
        if not re.search(r"\bexpected\b", body) or not re.search(r"\b(?:caught|escaped|equivalent):", body):
            problems.append("no '%s:' paragraph with 'expected ...', written before the run, and its result 'caught: "
                            "...' (arb-falsify, section 2)" % name)
        elif re.search(r"\bescaped:", body):
            problems.append("'%s:' escaped: that is a CODE-NO-GO of class work" % name)
    return problems


def check_verdict(verdict_file, check="verdict", label=None):
    """Read-only lint of a falsifier verdict file: it must exist and carry Verdict: CODE-GO, Experiment:, the reviewed
    commit and both probes."""
    text = read_text_file(verdict_file)
    path = label or verdict_file
    found = []
    if not VERDICT_GO.search(text):
        found.append(fail(check, path, 0, "missing, or no 'Verdict: CODE-GO' line"))
    if not EXPERIMENT.search(text):
        found.append(fail(check, path, 0, "no 'Experiment:' line"))
    if not REVIEWED.search(text):
        found.append(fail(check, path, 0, "no 'Reviewed: <sha>' line: the commit that this verdict is about"))
    return found + [fail(check, path, 0, p) for p in probe_problems(text)]


def production_changes(repo, since):
    """The files of the product that changed between a commit and HEAD."""
    return git(repo, "diff", "--name-only", since, "HEAD", "--", "bench", "tools", "replay_bench.py",
               check=False).stdout.split()


def reviewed_problem(repo, text):
    """Why a verdict is not about HEAD's code: its commit is unknown here, outside HEAD's history, or older than a
    change of the product; None when it is."""
    sha = REVIEWED.search(text).group(1)
    if git(repo, "merge-base", "--is-ancestor", sha, "HEAD", check=False).returncode != 0:
        return "it reviewed %s, which is not an ancestor of HEAD" % sha[:8]
    moved = production_changes(repo, sha)
    if moved:
        return "it reviewed %s and %s changed since: a new CODE pass is needed" % (sha[:8], ", ".join(moved))
    return None


def check_stamp(repo, verdict_file):
    """Record HEAD as CODE-GO when the falsifier verdict file passes check_verdict; returns (ok, message)."""
    if is_dirty(repo):
        return False, "the tree is dirty: commit first, the stamp is for HEAD"
    problems = check_verdict(verdict_file)
    if problems:
        return False, "%s: %s" % (verdict_file, "; ".join(p[4] for p in problems))
    stale = reviewed_problem(repo, read_text_file(verdict_file))
    if stale:
        return False, "%s: %s" % (verdict_file, stale)
    write_arb(repo, "code-go", head_sha(repo))
    return True, "code-go recorded for %s" % head_sha(repo)[:8]


def normalise_space(text):
    """Whitespace-normalised text, for quote matching."""
    return " ".join(text.split())


def experiment_paragraph(text):
    """The text after 'Experiment:' in a falsifier file, up to a blank line, heading or next field."""
    m = EXPERIMENT_PARAGRAPH.search(text)
    return normalise_space(m.group(1)) if m else ""


def report_experiment(body):
    """The report's '> **Experiment:**' blockquote (without '>' prefixes or outer *\"...\"*), or None."""
    taken = None
    for line in body.splitlines():
        if taken is None:
            m = REPORT_EXPERIMENT.match(line)
            if m:
                taken = [m.group(1)]
        elif line.startswith(">") and not REPORT_FIELD.match(line):
            taken.append(line[1:])
        else:
            break
    if taken is None:
        return None
    text = normalise_space(" ".join(taken))
    for opening, closing in (('*"', '"*'), ("*“", "”*"), ('"', '"')):
        if text.startswith(opening) and text.endswith(closing) and len(text) >= len(opening) + len(closing):
            return text[len(opening):-len(closing)].strip()
    return text


def experiment_findings(path, body, falsifier_text):
    """The report's '> **Experiment:**' must match the falsifier's whole Experiment paragraph."""
    expected = experiment_paragraph(falsifier_text)
    if not expected:
        return []
    quoted = report_experiment(body)
    if quoted is None:
        return [fail("report", path, 0, "the report has no '> **Experiment:**' line")]
    if quoted != expected:
        return [fail("report", path, 0, "the report's Experiment does not match falsifier-code.md's whole paragraph")]
    return []


def unreachable_commit_findings(repo, path, body, head):
    """Any 7-40 hex token outside blockquotes that resolves to a commit not reachable from HEAD fails."""
    found, seen = [], set()
    for n, line in enumerate(body.splitlines(), 1):
        if line.lstrip().startswith(">"):
            continue
        for sha in re.findall(r"\b[0-9a-f]{7,40}\b", line):
            if sha in seen or sha.isdigit() or head.startswith(sha):
                continue
            seen.add(sha)
            kind = git(repo, "cat-file", "-t", sha, check=False).stdout.strip()
            if kind == "commit" and git(repo, "merge-base", "--is-ancestor", sha, head, check=False).returncode != 0:
                found.append(fail("report", path, n, "commit %s is not reachable from HEAD (%s)" % (sha, head[:8])))
    return found


def read_text_file(path):
    """Text of a file; '' when it does not exist."""
    if not os.path.isfile(path):
        return ""
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read()


def check_report_markers(repo, head):
    """The check-task marker must be HEAD's; the code-go stamp must still describe the shipped code."""
    found = []
    if read_arb(repo, "check-task.pass") != head:
        found.append(fail("report", "", 0, "check-task.pass is missing or not HEAD (%s): run check-task" % head[:8]))
    stamp = read_arb(repo, "code-go")
    if not stamp:
        return found + [fail("report", "", 0, "no code-go stamp: have the falsifier review the code, then stamp it")]
    moved = production_changes(repo, stamp)
    return found + [fail("report", p, 0, "changed since the code-go stamp (%s)" % stamp[:8]) for p in moved]


def check_report_files(run_dir):
    """falsifier-code.md must exist and carry the CODE-GO verdict and an experiment."""
    return check_verdict(os.path.join(run_dir, "falsifier-code.md"), check="report", label="falsifier-code.md")


class Tee:
    """A stream that writes to a terminal or pipe and keeps a copy (the report of a gate run, for its RED log)."""

    def __init__(self, stream):
        """Write through to stream; the copy starts empty."""
        self.stream = stream
        self.copy = io.StringIO()

    def write(self, text):
        """Write to both."""
        self.copy.write(text)
        return self.stream.write(text)

    def flush(self):
        """Flush the stream."""
        self.stream.flush()

    def isatty(self):
        """As the stream: Report draws its live line only on a terminal."""
        return self.stream.isatty()


def red_dir(repo):
    """Where a RED gate run's report is kept (inside the repo's arb marker folder)."""
    return arb_file(repo, "red")


def keep_red_run(repo, level, base, report, text):
    """Write a RED gate run's report under a unique name so a rerun never overwrites it; returns the path."""
    head = head_sha(repo)
    failed = [name for name in report.order if report.counts[name]["FAIL"]]
    plain = "\n".join(line.rpartition("\r")[2] for line in ANSI.sub("", text).split("\n"))
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    folder = red_dir(repo)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, "%s.red-%s-%s.log" % (RED_LEVELS[level], head[:8], stamp))
    resolved = git(repo, "rev-parse", base).stdout.strip()
    with open(path, "w", encoding="utf-8") as f:
        f.write("RED %s head=%s base=%s checks=%s\n%s\n" % (RED_LEVELS[level], head, resolved, ",".join(failed), plain))
    return path


def red_runs(repo, base):
    """[{name, path, head, checks}] of kept RED gate runs matching base."""
    if not base:
        return []
    folder = red_dir(repo)
    resolved = git(repo, "rev-parse", base, check=False).stdout.strip() or base
    runs = []
    for name in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
        full = os.path.join(folder, name)
        if not os.path.isfile(full):
            continue
        with open(full, encoding="utf-8", errors="replace") as f:
            found = RED_HEADER.match(f.readline().rstrip("\n"))
        if found and found.group(3) == resolved:
            runs.append({"name": name, "path": full, "head": found.group(2),
                         "checks": [c for c in found.group(4).split(",") if c]})
    return runs


def gate_rerun_problems(runs, head, text):
    """A kept RED run at HEAD means an unchanged rerun later went GREEN: require a '## Gate reruns' line naming the
    log with a non-empty cause."""
    section = re.search(r"^## Gate reruns\s*$(.*?)(?=^## |\Z)", text, re.MULTILINE | re.DOTALL)
    lines = section.group(1).splitlines() if section else []
    problems = []
    for run in [r for r in runs if head and r["head"] == head]:
        explained = False
        for line in lines:
            if run["name"] in line:
                rest = re.sub(r"[-*`:\s—–]+", "", line.replace(run["name"], ""))
                if rest:
                    explained = True
                    break
        if not explained:
            problems.append("%s went RED (%s) at %s, then GREEN with no change: name it under '## Gate reruns' "
                            "with a cause" % (run["name"], ", ".join(run["checks"]) or "?", run["head"][:8]))
    return problems


def sweep_scratch_worktrees(repo, work_dir):
    """Remove leftover falsify-* and undo-* worktrees under work_dir (git-registered or leftover dirs); returns
    (removed_names, stuck_names)."""
    if not os.path.isdir(work_dir):
        return [], []
    real_dir = os.path.realpath(work_dir)
    targets = set()
    porcelain = git(repo, "worktree", "list", "--porcelain", check=False).stdout
    for line in porcelain.splitlines():
        if line.startswith("worktree "):
            wt = os.path.realpath(line[9:].strip())
            if os.path.dirname(wt) == real_dir and os.path.basename(wt).startswith(SCRATCH_WT_PREFIX):
                targets.add(wt)
    for name in os.listdir(work_dir):
        if name.startswith(SCRATCH_WT_PREFIX):
            targets.add(os.path.join(real_dir, name))
    removed, stuck = [], []
    for path in sorted(targets):
        git(repo, "worktree", "remove", "--force", path, check=False)
        shutil.rmtree(path, ignore_errors=True)
        if os.path.exists(path):
            stuck.append(os.path.basename(path))
        else:
            removed.append(os.path.basename(path))
    if targets:
        git(repo, "worktree", "prune", check=False)
    return removed, stuck


def check_report(repo, report_file, run_dir):
    """Validate a task report: markers, falsifier files, quoted spans, Experiment paragraph, SHAs and gate reruns."""
    head = head_sha(repo)
    body = read_text_file(report_file)
    found = check_report_markers(repo, head) + check_report_files(run_dir)
    if not body:
        return found + [fail("report", report_file, 0, "report is missing or empty")]
    falsifier_text = read_text_file(os.path.join(run_dir, "falsifier-code.md"))
    evidence = normalise_space(falsifier_text)
    for pattern in QUOTES:
        for m in pattern.finditer(body):
            if normalise_space(m.group(1)) not in evidence:
                found.append(fail("report", report_file, body[:m.start()].count("\n") + 1,
                                  "quote not found in the falsifier files: %s" % m.group(1)[:60]))
    shas = re.findall(r"\b[0-9a-f]{7,40}\b", body)
    if not any(head.startswith(s) for s in shas):
        found.append(fail("report", report_file, 0, "the report does not contain HEAD's sha (%s)" % head[:8]))
    found += experiment_findings(report_file, body, falsifier_text)
    found += unreachable_commit_findings(repo, report_file, body, head)
    for problem in gate_rerun_problems(red_runs(repo, read_arb(repo, "base")), head, body):
        found.append(fail("report", report_file, 0, problem))
    return found


def parse_expect(value):
    """Set of change kinds from a comma-separated list; a UsageError for an unknown kind."""
    kinds = {k.strip() for k in (value or "").split(",") if k.strip()}
    unknown = kinds - set(CHANGE_KINDS)
    if unknown:
        raise UsageError("unknown change kind %s (use %s)" % (", ".join(sorted(unknown)), ", ".join(CHANGE_KINDS)))
    return kinds


def build_parser():
    """The command line."""
    parser = argparse.ArgumentParser(prog="check.py", description="Mechanical gate for a change since BASE.")
    sub = parser.add_subparsers(dest="command", required=True)
    start = sub.add_parser("start", help="start a task: record BASE (default HEAD), clear old markers, make folders")
    start.add_argument("--base", help="commit to record instead of HEAD")
    start.add_argument("--name", help="run id (a brief's file name without .md): also make runs/<name>/")
    for name in ("quick", "task", "release"):
        cmd = sub.add_parser(name, help="%s level checks" % name)
        cmd.add_argument("--base", help="BASE commit (else env BASE, the recorded one, merge-base with main; "
                                        "release always takes the merge base)")
        cmd.add_argument("-v", "--verbose", action="store_true", help="show every finding, not 10 per check")
        cmd.add_argument("--expect-changes", help="comma-separated change kinds the invariants may show: %s" %
                         ",".join(CHANGE_KINDS))
    wrap = sub.add_parser("wrap", help="split Markdown lines over 120 columns in place, then lint the files")
    wrap.add_argument("files", nargs="+", help="Markdown files")
    brief = sub.add_parser("brief", help="read-only: the blob of a brief, and whether its BRIEF pass lets it start")
    brief.add_argument("file", help="the brief")
    verdict = sub.add_parser("verdict", help="read-only: check a falsifier verdict file")
    verdict.add_argument("file", help="falsifier verdict file")
    stamp = sub.add_parser("stamp", help="record HEAD as code-go from a falsifier verdict file")
    stamp.add_argument("file", help="falsifier verdict file")
    rep = sub.add_parser("report", help="validate a task report")
    rep.add_argument("file", help="the report")
    rep.add_argument("--run-dir", required=True, help="folder with falsifier-code.md")
    for cmd in (verdict, stamp, rep):
        cmd.add_argument("-v", "--verbose", action="store_true", help="no effect: every finding is shown whole")
    return parser


def brief_blob(repo, brief):
    """The first 12 digits of the git hash of a brief's present text: what a review names."""
    return git(repo, "hash-object", os.path.abspath(brief)).stdout.strip()[:12]


def command_brief(repo, brief):
    """check.py brief: print the blob that a review of this brief names, and whether the brief may start."""
    if not os.path.isfile(brief):
        raise UsageError("no brief at %s" % brief)
    problem = brief_problem(repo, brief)
    sys.stdout.write("brief %s\n%s\n" % (brief_blob(repo, brief), problem or "ready to start"))
    return 1 if problem else 0


def brief_problem(repo, brief):
    """Why the brief of a spec item may not start, or None: a falsifier must have read its present text (BRIEF pass) and
    said GO, or the user waived that in words. A task without a brief file, or one briefed from an issue, needs none."""
    if os.path.basename(brief).startswith(BRIEFED_BY_ORCHESTRATOR) or not os.path.isfile(brief):
        return None
    review = brief[:-len(".md")] + ".review.md"
    text = read_text_file(review) or ""
    rounds = list(BRIEF_ROUND.finditer(text))
    if not rounds:
        return "%s has no review (%s): run the BRIEF pass (arb-brief)" % (brief, review)
    verdict = BRIEF_VERDICT.search(text, rounds[-1].end())
    if not verdict or verdict.group(1) == "NO-GO":
        return "the newest round of %s is no GO: amend the brief and run the BRIEF pass again" % review
    if brief_blob(repo, brief) != rounds[-1].group(1):
        return "%s changed since its review: run the BRIEF pass again" % brief
    return None


def command_start(repo, args):
    """check.py start (`make start-task`): record BASE, clear the previous task's markers, make the work folders."""
    name = args.name
    if name and not RUN_ID.match(name):
        raise UsageError("run id %r: use letters, digits, '.', '_' and '-' (a brief's file name without .md)" % name)
    if is_dirty(repo):
        sys.stdout.write("check: refusing to start on a dirty tree (commit or stash first)\n")
        return 1
    work = os.path.join(WORK_ROOT, os.path.basename(repo))
    problem = brief_problem(repo, os.path.join(work, "briefs", name + ".md")) if name else None
    if problem:
        sys.stdout.write("check: refusing to start: %s\n" % problem)
        return 1
    sha = resolve_base(repo, args.base or "HEAD", {})[0]
    write_arb(repo, "base", sha)
    branch = git(repo, "branch", "--show-current").stdout.strip() or "detached HEAD"
    sys.stdout.write("check: BASE recorded as %s (%s)\n" % (sha, branch))
    cleared = [m for m in TASK_MARKERS if os.path.isfile(arb_file(repo, m))]
    for marker in cleared:
        os.remove(arb_file(repo, marker))
    if cleared:
        sys.stdout.write("check: cleared the previous task's %s\n" % ", ".join(cleared))
    for folder in TASK_FOLDERS:
        os.makedirs(os.path.join(work, folder), exist_ok=True)
    removed, stuck = sweep_scratch_worktrees(repo, os.path.join(work, "worktrees"))
    if removed:
        sys.stdout.write("check: removed stale scratch worktrees: %s\n" % ", ".join(removed))
    if stuck:
        sys.stdout.write("check: refusing to start: could not remove scratch worktrees: %s\n" % ", ".join(stuck))
        return 1
    sys.stdout.write("work: %s (%s)\n" % (work, ", ".join(f + "/" for f in TASK_FOLDERS)))
    if name:
        run_dir = os.path.join(work, "runs", name)
        os.makedirs(run_dir, exist_ok=True)
        sys.stdout.write("R=%s\n" % run_dir)
    sys.stdout.write("next: make check before each commit, make check-task before the task is done\n")
    return 0


def command_levels(repo, args):
    """check.py quick, task and release."""
    expect = parse_expect(args.expect_changes) | parse_expect(os.environ.get("EXPECT_CHANGES"))
    if args.command == "release":
        proc = git(repo, "merge-base", "HEAD", "main", check=False)
        if proc.returncode != 0:
            raise UsageError("release needs a main branch to take the merge base from")
        base, source = proc.stdout.strip(), "merge-base HEAD main (release)"
    else:
        base, source = resolve_base(repo, args.base)
    out = Tee(sys.stdout)
    out.write("BASE: %s (%s)\n" % (base, source))
    report = Report(out=out, verbose=args.verbose)
    if args.command == "quick":
        run_quick(report, repo, base)
        return report.finish()
    run_task(report, repo, base, expect)
    if args.command == "release" and not report.failures():
        ctx = Ctx(repo, base, added={})
        report.run(["release-history"], check_release_history, ctx, doing="fixup and merge commits in BASE..HEAD")
        report.run(["changelog"], check_changelog, ctx, doing="CHANGELOG.md heading against pyproject.toml")
    code = finish_task(report, repo)
    if report.failures() and args.command in RED_LEVELS:
        kept = keep_red_run(repo, args.command, base, report, out.copy.getvalue())
        sys.stdout.write("note: kept this RED run's report at %s\n" % kept)
    return code


def main(argv=None):
    """Entry point: dispatch the command and map errors to exit codes."""
    args = build_parser().parse_args(argv)
    setup_colors(sys.stdout, os.environ)
    repo = git(os.getcwd(), "rev-parse", "--show-toplevel").stdout.strip()
    try:
        if args.command == "start":
            return command_start(repo, args)
        if args.command == "brief":
            return command_brief(repo, args.file)
        if args.command == "wrap":
            report = Report()
            report.run(["markdown"], check_wrap, repo, args.files,
                       doing="split too-wide Markdown lines, then lint the whole file")
            return report.finish()
        if args.command == "verdict":
            report = Report(verbose=True)
            report.run(["verdict"], check_verdict, args.file, doing="verdict file as stamp reads it")
            return report.finish()
        if args.command == "stamp":
            ok, message = check_stamp(repo, args.file)
            sys.stdout.write("check: %s\n" % message)
            return 0 if ok else 1
        if args.command == "report":
            report = Report(verbose=True)
            report.run(["report"], check_report, repo, args.file, args.run_dir,
                       doing="the report against the markers and the falsifier files")
            return report.finish()
        return command_levels(repo, args)
    except (UsageError, GitError, OSError) as exc:
        sys.stderr.write("error: %s\n" % exc)
        return 2


if __name__ == "__main__":
    sys.exit(main())
