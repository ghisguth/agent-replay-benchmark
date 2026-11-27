"""The per-fixture tool vocabulary: which tools the recorded agent had and what each one means.

Grading used to know omp's tools by name in code; a session recorded with another agent (Read, Edit, Bash,
Grep, Task, TodoWrite; argument keys file_path, cmd) would grade as all "unknown category" with no targets and
no path checks. A "vocabulary" block in the fixture's checks sidecar describes one agent's tools as data:

    "vocabulary": "claude-code"
or, fully inline:

    "vocabulary": {
      "tools": {
        "Read":  {"category": "look",   "target": {"kind": "file", "arg": "file_path"}},
        "Bash":  {"category": "shell",  "target": {"kind": "programs", "arg": "command"}},
        "Task":  {"category": "delegate"}
      },
      "wait": [{"tool": "read", "arg": "path", "prefix": "proc://"}],
      "scratch_prefixes": ["/tmp/", "$TMPDIR/"]
    }

omp's own vocabulary is the built-in default, so a sidecar without a "vocabulary" key (conv-3's) grades
exactly as before. A tool entry may carry:

  "category"      the first-step category of a call: one of the closed set "look", "wait", "change",
                  "delegate", "plan" plus "shell" (= decide by the command), or any other string (an
                  unmapped tool falls back to its own name, exactly as the code did before).
  "role"          what its result means to the context checks: "reader" (the result is the file's text),
                  "writer" (the text it writes is in "content_arg"), "editor" (mutates with the "edit" keys),
                  "searcher" (omp-style grep output), "shell" (runs a command). Derived when absent: an entry
                  with "content_arg" is a writer, with "edit" an editor, with "category": "shell" or a
                  programs target a shell, with a file target and none of those a reader.
  "target"        what the call acts on: {"kind": "file"|"programs"|"path"|"patch", "arg": <argument key>}.
                  "patch" parses the file list out of patch text: the `*** Update File:` / `*** Add File:` /
                  `*** Delete File:` headers (with the destination of a following `*** Move to:`), git's
                  `rename from` / `rename to` and `diff --git a/x b/y` lines, and the unified-diff
                  `--- a/x` / `+++ b/x` pair (`a/`/`b/` comes off only in that pair's form, git quoting is
                  undone); the target is the sorted, deduped tuple of those paths. A patch entry with no "arg"
                  reads the call's raw `arguments` text, the form a freeform apply_patch tool carries.
  "content_arg"   the argument carrying the text a write tool writes (also drives the write-syntax notes).
  "edit"          {"old": ..., "new": ..., "all": ...}: the old/new string argument keys and, when the tool
                  supports it, the replace-all flag key.
  "collect_paths" true when the call's path argument marks paths as known in the session history; derived for a
                  patch target, whose extracted paths feed the index the same way.
  "primary_arg"   the argument chat names the call by (for describe_call).
  "phases"        argument-key mapping for the "phases" renderer: {"op", "text", "list", "phase", "items"}
                  (values are argument keys; defaults are omp's todo schema).
  "subagents"     argument-key mapping for the "subagents" renderer: {"name", "agent", "text"} (defaults: omp's).
  "summary"       the phrase kind chat-compact groups the call under: one of "shell", "reader", "editor",
                  "writer", "search", "page", "skill", "phases", "wait", "subagents". Derived when absent: the
                  role for shell/reader/editor/writer, "search" for a "search" or "path_query" render, the
                  render itself for "phases", "wait" or "subagents"; any other tool is named ("Called X").
  "aliases"       a list of other names the agent called this tool by; a call under one of them is read as a
                  call of this tool (grading, context checks, chat renderers). omp's built-in table carries
                  Qwen Code's names (read_file, write_file, run_shell_command, ...); no other table, and no
                  inline block, gets any implicitly. A name the table has itself is never shadowed by an alias.
  "render"        the chat renderer: "command" (box with the shell line), "diff", "create", "view", "search",
                  "path_query", "wait", "phases", "subagents"; a tool with no render falls back to the generic
                  one-line render.

The built-in tables "claude-code" and "codex" encode tool names and argument keys read off those agents'
public documentation and upstream sources; they are NOT taken from a recorded session and are UNVERIFIED
against one (task 25 ships the first recording; correct these tables against real captures, and do not guess
further from here).
"""

import json
import os
import re
import shlex
import sys

from ..utils import normalize_path
from .tools import HEREDOC, QUOTED, REDIRECT, SEGMENTS, arg_path, unquote

# The closed set of first-step categories; "shell" is decided by the command, any other string an entry stores is
# returned verbatim, and an unmapped tool falls back to its own name.
CATEGORIES = ("look", "wait", "change", "delegate", "plan", "shell")


# -- shell tokenization (the "decide by the command" and the programs-target machinery) ----------------------

_PATH_TOOLS = {"mkdir", "touch", "rm", "mv", "cp", "tee"}
_GIT_MUTATING = {"add", "commit", "rm", "mv", "checkout", "reset", "apply", "stash", "restore", "switch",
                 "cherry-pick", "revert"}


# Scratch *names* (a bare /tmp counts as scratch too); the prefixes are per-vocabulary data.
_SCRATCH_EXACT = frozenset(("/tmp", "$TMPDIR", "${TMPDIR}"))


def _scratch_with(path, prefixes, in_tmp=False):
    """True for a path under a scratch prefix (or a scratch name); a relative path counts when the last `cd`
    went there."""
    if path.startswith(tuple(prefixes)) or path in _SCRATCH_EXACT:
        return True
    return in_tmp and not path.startswith(("/", "~", "$"))


def bash_changes_files(command, vocab=None):
    """True when a bash command line modifies the workspace (conservative: scripts that write files stay False).
    Counts: `dotnet new|add|sln add`, `git add|commit|...`, `sed|perl -i`, mkdir/touch/rm/mv/cp/tee unless every path
    argument is under /tmp, and `cat|printf|echo ... > FILE` (hand-made content) to a non-/tmp file. Output captured
    from other commands (`dotnet run > out.tsv`) is inspection, so it stays False."""
    scratch = (vocab or _DEFAULT).scratch
    cmd = HEREDOC.sub(r"\3", command)
    cmd = QUOTED.sub(unquote, cmd)
    in_tmp = False   # the last `cd` went under /tmp
    for seg in SEGMENTS.split(cmd):
        words = seg.split()
        if not words:
            continue
        w, rest = words[0], words[1:]
        if w == "cd":
            target = rest[0] if rest else "~"
            if target.startswith(("/", "~", "$")) or not rest:
                in_tmp = scratch(target, in_tmp)
            continue
        if w == "dotnet" and rest[:1] in (["new"], ["add"]):
            return True
        if w == "dotnet" and rest[:1] == ["sln"] and "add" in rest:
            return True
        if w == "git" and rest[:1] and rest[0] in _GIT_MUTATING:
            return True
        if w in ("sed", "perl") and any(re.fullmatch(r"-\w*i\w*", x) for x in rest):
            return True
        if w in _PATH_TOOLS:
            paths = [x for x in rest if not x.startswith("-")]
            if not (paths and all(scratch(x, in_tmp) for x in paths)):
                return True
        if w in ("cat", "printf", "echo") and any(not scratch(t, in_tmp) for t in REDIRECT.findall(seg)):
            return True
    return False


_SH_HEREDOC = re.compile(r"<<-?\s*(?:'([^'\n]+)'|\"([^\"\n]+)\"|\\?([A-Za-z_][A-Za-z0-9_]*))")
_SH_QUOTED = re.compile(r"'[^']*'|\"(?:\\.|[^\"\\])*\"")
_SH_WRAPPERS = ("sudo", "time", "env", "nohup", "command", "exec")
_SH_ASSIGN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")


def _strip_heredocs(command):
    """The command without heredoc bodies (the lines after `<<WORD` up to the closing WORD line; all the rest when
    the terminator is missing)."""
    lines = command.split("\n")
    out = []
    i = 0
    while i < len(lines):
        line = lines[i]
        out.append(line)
        i += 1
        tags = [m.group(1) or m.group(2) or m.group(3) for m in _SH_HEREDOC.finditer(line)]
        for tag in tags:
            while i < len(lines) and lines[i].strip() != tag:
                i += 1
            i += 1  # the closing line (or past the end)
    return "\n".join(out)


def _newlines_to_semicolons(command):
    """Unquoted newlines become `;` (shlex would treat them as plain whitespace); a trailing backslash joins lines."""
    out, quote, i = [], None, 0
    while i < len(command):
        c = command[i]
        if quote:
            if c == "\\" and quote == '"' and i + 1 < len(command):
                out.append(c)
                i += 1
                c = command[i]
            elif c == quote:
                quote = None
        elif c in "'\"":
            quote = c
        elif c == "\\" and i + 1 < len(command):
            if command[i + 1] == "\n":
                i += 2
                continue
            out.append(c)
            i += 1
            c = command[i]
        elif c == "\n":
            c = ";"
        out.append(c)
        i += 1
    return "".join(out)


def _first_words(segments):
    words = set()
    for parts in segments:
        i = 0
        while i < len(parts):
            w = parts[i]
            if _SH_ASSIGN.match(w) or w in _SH_WRAPPERS or w in ("(", "{", ")", "}", "!"):
                i += 1
                continue
            break
        if i < len(parts):
            w = parts[i].lstrip("({")
            base = os.path.basename(w.rstrip("/")) if w else ""
            if base and base not in (")", "}"):
                words.add(base)
    return words


def programs(command):
    """The sorted set of programs a shell command runs: the first word of each command, split on unquoted ; && || |
    & and newlines, heredoc bodies dropped, leading VAR=value and sudo/time/env/... skipped, basename only."""
    if not isinstance(command, str):
        return ()
    command = _strip_heredocs(command)
    try:
        command = _newlines_to_semicolons(command)
        lex = shlex.shlex(command, posix=True, punctuation_chars=True)
        lex.whitespace_split = True
        lex.commenters = ""
        tokens = list(lex)
        segments, cur = [], []
        for tok in tokens:
            if tok and set(tok) <= set(";&|"):
                segments.append(cur)
                cur = []
            else:
                cur.append(tok)
        segments.append(cur)
    except ValueError:
        plain = _SH_QUOTED.sub(" ", command)
        segments = [seg.split() for seg in re.split(r"\n|;|&&|\|\||\||&", plain)]
    return tuple(sorted(_first_words(segments)))


# -- patch targets -------------------------------------------------------------------------------------------

_PATCH_HEADER_RE = re.compile(r"^\*\*\*\s+(?:Update|Add|Delete)\s+File:\s*(.+?)[ \t]*$", re.M)
_PATCH_MOVE_RE = re.compile(r"^\*\*\*\s+Move to:\s*(.+?)[ \t]*$", re.M)
_DIFF_HEAD_RE = re.compile(r"^(---|\+\+\+)[ \t]+(.+)$", re.M)
_GIT_DIFF_RE = re.compile(r"^diff --git[ \t]+(.+)$", re.M)
_RENAME_RE = re.compile(r"^rename (?:from|to)[ \t]+(.+)$", re.M)
_OCTAL_RE = re.compile(r"[0-7]{1,3}")


def _git_unquote(path):
    """A path git writes quoted — `"src/my file.py"`, with `\\n` / `\\"` / backslash and non-ASCII bytes as `\\ooo`
    escapes — back to the plain path. Anything unquoted comes back unchanged."""
    if not (len(path) >= 2 and path[0] == '"' and path[-1] == '"'):
        return path
    inner, out, i = path[1:-1], bytearray(), 0
    while i < len(inner):
        c = inner[i]
        if c != "\\":
            out.extend(c.encode("utf-8", "surrogateescape"))
            i += 1
        elif inner[i + 1:i + 2] in ("n", "r", "t", '"', "\\"):
            out.append({"n": 10, "r": 13, "t": 9, '"': 34, "\\": 92}[inner[i + 1]])
            i += 2
        elif _OCTAL_RE.match(inner, i + 1):
            m = _OCTAL_RE.match(inner, i + 1)
            out.append(int(m.group(0), 8))
            i = m.end()
        else:   # not one of git's escapes: the backslash was the path's own
            out.append(92)
            i += 1
    return out.decode("utf-8", "surrogateescape")


def _patch_path(raw):
    """One path as a patch header writes it: git's `--- a/x\ttimestamp` tail off, then git quoting off."""
    return _git_unquote(re.sub(r"\t.*$", "", raw.strip()))


def _add_patch_path(paths, p, strip):
    """Add one extracted path, dropping `/dev/null` and an `a/`/`b/` prefix only where `strip` says the header was
    in that git form, so a real path that starts with `a/` keeps it."""
    if not p or p == "/dev/null":
        return
    if strip and p.startswith(strip):
        p = p[len(strip):]
    paths.add(p)


def patch_files(text):
    """The sorted tuple of paths a patch text touches: the `*** Update File: p` / `*** Add File: p` /
    `*** Delete File: p` headers (plus the destination of a following `*** Move to: q`, so a move is not the same
    target as a plain edit of `p`), git's `rename from p` / `rename to q` and `diff --git a/p b/q` lines (a rename
    with no content carries nothing else), and unified-diff `--- a/p` / `+++ b/q` headers. The `a/`/`b/` prefix
    comes off only when a `---`/`+++` pair is in that git form, git-quoted paths come back unquoted, and
    `/dev/null` and a header with no path contribute nothing. Text with no such header contributes nothing."""
    if not isinstance(text, str):
        return ()
    paths = set()
    for m in _PATCH_HEADER_RE.finditer(text):
        _add_patch_path(paths, _patch_path(m.group(1)), None)
    for m in _PATCH_MOVE_RE.finditer(text):
        _add_patch_path(paths, _patch_path(m.group(1)), None)
    for m in _RENAME_RE.finditer(text):
        _add_patch_path(paths, _patch_path(m.group(1)), None)
    for m in _GIT_DIFF_RE.finditer(text):
        try:
            sides = shlex.split(m.group(1).strip(), posix=True)
        except ValueError:      # an unbalanced quote in the header: split it the plain way instead
            sides = m.group(1).strip().split()
        for side, prefix in zip(sides, ("a/", "b/")):
            _add_patch_path(paths, _git_unquote(side), prefix)
    minus = None    # the path of a `--- ` line still waiting for the `+++ ` line that pairs with it
    for m in _DIFF_HEAD_RE.finditer(text):
        p = _patch_path(m.group(2))
        if m.group(1) == "---":
            _add_patch_path(paths, minus, None)   # a `--- ` whose partner never came: verbatim
            minus = p
            continue
        git_form = ((minus == "/dev/null" or (minus or "").startswith("a/"))
                    and (p == "/dev/null" or p.startswith("b/")))
        _add_patch_path(paths, minus, "a/" if git_form else None)
        _add_patch_path(paths, p, "b/" if git_form else None)
        minus = None
    _add_patch_path(paths, minus, None)
    return tuple(sorted(paths))


# -- the built-in tables -------------------------------------------------------------------------------------

# omp's own vocabulary: exactly the behaviour the code had before this file existed, plus the names Qwen Code
# calls the same tools by (`aliases`).
_OMP_SCRATCH = ["/tmp/", "$TMPDIR/", "${TMPDIR}/", "/dev/null"]

_OMP_TOOLS = {
    "read": {"category": "look", "role": "reader", "collect_paths": True, "target": {"kind": "file", "arg": "path"},
             "primary_arg": "path", "render": "view", "aliases": ["read_file", "read_many_files"]},
    "write": {"category": "change", "role": "writer", "collect_paths": True, "target": {"kind": "file", "arg": "path"},
              "content_arg": "content", "primary_arg": "path", "render": "create", "aliases": ["write_file"]},
    "edit": {"category": "change", "role": "editor", "collect_paths": True, "target": {"kind": "file", "arg": "path"},
             "edit": {"old": "old_string", "new": "new_string", "all": "replace_all"},
             "primary_arg": "path", "render": "diff", "aliases": ["replace"]},
    "bash": {"category": "shell", "role": "shell", "target": {"kind": "programs", "arg": "command"},
             "primary_arg": "command", "render": "command", "aliases": ["run_shell_command"]},
    "grep": {"category": "look", "role": "searcher", "collect_paths": True, "target": {"kind": "path", "arg": "path"},
             "primary_arg": "pattern", "render": "search", "aliases": ["grep_search"]},
    "glob": {"category": "look", "collect_paths": True, "target": {"kind": "path", "arg": "path"},
             "primary_arg": "path", "render": "path_query", "aliases": ["list_directory"]},
    "find": {"category": "look", "collect_paths": True, "target": {"kind": "path", "arg": "path"},
             "primary_arg": "query", "render": "path_query"},
    "ls": {"category": "look", "target": {"kind": "path", "arg": "path"}},
    "lsp": {"category": "look", "target": {"kind": "path", "arg": "path"}},
    "search": {"target": {"kind": "path", "arg": "path"}},
    "eval": {"category": "look"},
    "wait": {"category": "wait", "primary_arg": "i", "render": "wait"},
    "todo": {"category": "plan", "primary_arg": "op", "render": "phases",
             "phases": {"op": "op", "text": "task", "list": "list", "phase": "phase", "items": "items"},
             "aliases": ["todo_write"]},
    "task": {"category": "delegate", "render": "subagents",
             "subagents": {"name": "name", "agent": "agent", "text": "task"}},
    "skill": {"primary_arg": "skill", "summary": "skill"},
    "fetch": {"primary_arg": "url", "summary": "page", "aliases": ["web_fetch"]},
}

# Claude Code's tools, from its tools reference (https://code.claude.com/docs/en/tools-reference) and the
# `tool_input` field names of the hooks reference's PreToolUse input (https://code.claude.com/docs/en/hooks):
# `file_path`, `content`, `old_string`/`new_string`/`replace_all`, `command`, `pattern` + `path`, `url`, `query`,
# `prompt` + `subagent_type`. The subagent tool is `Agent` (the name `Task` is not in the table any more),
# `PowerShell` is the other shell, and `TodoWrite` is disabled by default in favour of `TaskCreate` / `TaskGet` /
# `TaskList` / `TaskUpdate`, whose argument keys those pages do not give, so they carry no target. `NotebookEdit`,
# `LSP` and `Skill` are left out on purpose: the reference names them without their argument keys, and inventing
# one would grade a real recording against the wrong argument.
# These names and keys are read off public documentation, NOT off a recorded session: UNVERIFIED — task 25
# supplies the first one; correct the roles and the output parsers against real captures (omp's read/grep output
# undoers in bench/cases/context_checks.py may need siblings).
_CLAUDE_TOOLS = {
    "Read": {"category": "look", "role": "reader", "collect_paths": True,
             "target": {"kind": "file", "arg": "file_path"}, "primary_arg": "file_path", "render": "view"},
    "Write": {"category": "change", "role": "writer", "collect_paths": True,
              "target": {"kind": "file", "arg": "file_path"}, "content_arg": "content",
              "primary_arg": "file_path", "render": "create"},
    "Edit": {"category": "change", "role": "editor", "collect_paths": True,
             "target": {"kind": "file", "arg": "file_path"},
             "edit": {"old": "old_string", "new": "new_string", "all": "replace_all"},
             "primary_arg": "file_path", "render": "diff"},
    "Bash": {"category": "shell", "role": "shell", "target": {"kind": "programs", "arg": "command"},
             "primary_arg": "command", "render": "command"},
    "PowerShell": {"category": "shell", "role": "shell", "target": {"kind": "programs", "arg": "command"},
                   "primary_arg": "command", "render": "command"},
    "Glob": {"category": "look", "collect_paths": True, "target": {"kind": "path", "arg": "path"},
             "primary_arg": "pattern"},
    "Grep": {"category": "look", "role": "searcher", "collect_paths": True, "target": {"kind": "path", "arg": "path"},
             "primary_arg": "pattern", "render": "search"},
    "Agent": {"category": "delegate", "render": "subagents",
              "subagents": {"agent": "subagent_type", "text": "prompt"}},
    "TodoWrite": {"category": "plan"},
    "TaskCreate": {"category": "plan"},
    "TaskGet": {"category": "plan"},
    "TaskList": {"category": "plan"},
    "TaskUpdate": {"category": "plan"},
    "WebFetch": {"category": "look", "primary_arg": "url"},
    "WebSearch": {"category": "look", "primary_arg": "query"},
}

# Codex CLI's tools, from upstream `main`: `exec_command` runs `cmd`, a string (codex-rs/core/src/tools/handlers/
# shell_spec.rs — the old `shell` tool with an argv array is gone), `write_stdin` writes to or polls one of its
# running sessions (`session_id`), `update_plan` carries its list under `plan` (plan_spec.rs), `view_image` takes
# `path` (view_image_spec.rs), and `apply_patch` is a *freeform* tool whose arguments are the patch text itself
# (apply_patch_spec.rs: "This is a FREEFORM tool, so do not wrap the patch in JSON"), so its patch entry names no
# argument and reads the raw arguments; the grammar in codex-rs/core/assets/tools/apply_patch.lark is the
# `*** Begin Patch` / `*** Update File:` / `*** Move to:` form patch_files parses. `web_search` is a hosted tool
# with no model-visible arguments, so it has no entry here.
# These names and keys are read off the upstream sources, NOT off a recorded session: UNVERIFIED — task 25
# supplies the first one.
_CODEX_TOOLS = {
    "exec_command": {"category": "shell", "role": "shell", "target": {"kind": "programs", "arg": "cmd"},
                     "primary_arg": "cmd"},
    "write_stdin": {"category": "wait", "primary_arg": "session_id"},
    "apply_patch": {"category": "change", "target": {"kind": "patch"}},
    "update_plan": {"category": "plan", "primary_arg": "plan"},
    "view_image": {"category": "look", "target": {"kind": "file", "arg": "path"},
                   "collect_paths": True, "primary_arg": "path"},
}

_BUILTINS = {
    "omp": (_OMP_TOOLS, [{"tool": "read", "arg": "path", "prefix": "proc://"}], _OMP_SCRATCH),
    "claude-code": (_CLAUDE_TOOLS, [], ["/tmp/", "$TMPDIR/", "${TMPDIR}/", "/dev/null"]),
    "codex": (_CODEX_TOOLS, [], ["/tmp/", "$TMPDIR/", "${TMPDIR}/", "/dev/null"]),
}

# default argument-key spellings the "phases" and "subagents" chat renderers read (omp's own todo/task schema;
# a vocabulary's entry may override any of them under "phases" / "subagents").
_PHASE_KEYS = {"op": "op", "text": "task", "list": "list", "phase": "phase", "items": "items"}
_SUBAGENT_KEYS = {"name": "name", "agent": "agent", "text": "task"}


def _call_name_args(call):
    """(name, parsed args dict) of a raw OpenAI tool call; {} when the arguments are unusable."""
    fn = (call or {}).get("function") or {}
    name = fn.get("name") or ""
    raw = fn.get("arguments")
    if isinstance(raw, dict):
        return name, raw
    try:
        args = json.loads(raw or "")
    except (ValueError, TypeError):
        return name, {}
    return name, (args if isinstance(args, dict) else {})


def _call_raw_arguments(call):
    """The `arguments` field of a raw OpenAI tool call as it came, or None; that text is what a freeform tool
    such as codex's `apply_patch` carries its patch in."""
    return ((call or {}).get("function") or {}).get("arguments")


class Vocabulary:
    """The tool table of one fixture: data read from the sidecar's "vocabulary" block; an entry per tool name
    with, optionally, category/role/target/content_arg/edit/collect_paths/primary_arg/render/aliases. Cheap to ask for
    (Vocabulary.from_checks memoizes per sidecar dict) and never imported by the display code."""

    def __init__(self, name="", tools=None, wait=(), scratch_prefixes=None):
        self.name = name
        self.tools = dict(tools or {})
        self.aliases = {}
        for tool, entry in self.tools.items():
            listed = entry.get("aliases")
            for alias in listed if isinstance(listed, (list, tuple)) else ():
                if isinstance(alias, str) and alias not in self.tools:
                    self.aliases.setdefault(alias, tool)
        self.wait = [r for r in (wait or ()) if isinstance(r, dict)]
        self.scratch_prefixes = list(_OMP_SCRATCH) if scratch_prefixes is None else [
            p for p in scratch_prefixes if isinstance(p, str)]

    @classmethod
    def default(cls):
        """omp's built-in vocabulary: what every sidecar without a "vocabulary" key gets."""
        return _DEFAULT

    @classmethod
    def from_checks(cls, checks):
        """The vocabulary a checks sidecar selects: omp's built-in default when it has no "vocabulary" key, a
        named built-in table for "vocabulary": "omp"/"claude-code"/"codex", or the inline block otherwise.
        A malformed block warns and keeps the default. Memoized per sidecar dict (Python 3.9 dicts take no
        weak reference, so the memo holds them alive; one sidecar per fixture, cleared when it grows)."""
        if not isinstance(checks, dict):
            return _DEFAULT
        spec = checks.get("vocabulary")
        if spec is None:
            return _DEFAULT
        hit = _CACHE.get(id(checks))
        if hit is not None and hit[0] is checks:
            return hit[1]
        vocab = _parse(spec)
        if len(_CACHE) >= 64:
            _CACHE.clear()
        _CACHE[id(checks)] = (checks, vocab)
        return vocab

    def canonical_name(self, name):
        """The table's own name of a tool: the name itself when the table has it, else the tool whose "aliases"
        list it, else the name unchanged."""
        return name if name in self.tools else self.aliases.get(name, name)

    def entry(self, name):
        """The entry dict of one tool name (or one of its aliases), or None when the vocabulary does not cover it."""
        return self.tools.get(self.canonical_name(name))

    def covers(self, name):
        """True when the vocabulary has an entry for this tool name or an alias of one (tools it does not cover
        fall back to the tool's own name as the category, with no target and no checks)."""
        return self.entry(name) is not None

    @staticmethod
    def _spec_arg(entry):
        """The argument key of an entry's target spec, None when there is none or it is not an object."""
        target = (entry or {}).get("target")
        return target.get("arg") if isinstance(target, dict) else None

    def category(self, call):
        """The first-step category of a raw tool call: the value stored on the entry ("shell" decided by the
        command; a "change" whose path is scratch becomes "look"), or the tool's own name when unmapped. A call
        matching a wait rule is "wait" before any of that."""
        raw, args = _call_name_args(call)
        name = self.canonical_name(raw)
        for rule in self.wait:
            path = args.get(rule.get("arg"))
            if name == rule.get("tool") and isinstance(path, str) and path.startswith(rule.get("prefix") or ""):
                return "wait"
        entry = self.tools.get(name)
        if entry is None:
            return raw
        cat = entry.get("category", name)
        if cat == "shell":
            command = self.command_of(name, args)
            return "change" if isinstance(command, str) and bash_changes_files(command, self) else "look"
        if cat == "change":
            path = args.get(self._spec_arg(entry))
            if isinstance(path, str) and self.scratch(path):
                return "look"   # a scratch script is not a change
        return cat

    def target(self, call):
        """What a raw call acts on, for target matching: (kind, value). "file": the normalized path (no `:N-M`
        range, no whitespace); "programs": the programs a shell command runs; "path": the trimmed path argument;
        "patch": the sorted tuple of paths a patch text touches (from the `arg`, or from the raw `arguments` text
        when the entry names none, the freeform patch form); "none" for anything else."""
        name, args = _call_name_args(call)
        spec = (self.entry(name) or {}).get("target")
        kind = spec.get("kind") if isinstance(spec, dict) else None
        arg = (spec or {}).get("arg")
        if kind == "file":
            return "file", normalize_path(args.get(arg))
        if kind == "programs":
            return "programs", programs(self.command_of(name, args))
        if kind == "path":
            value = args.get(arg)
            if isinstance(value, str) and value.strip():
                return "path", value.strip()
            return "none", None
        if kind == "patch":
            files = patch_files(args.get(arg) if arg else _call_raw_arguments(call))
            return ("patch", files) if files else ("none", None)
        return "none", None

    def file_path(self, call):
        """The file or directory a call names (its target argument, else the shared path heuristic), or ''."""
        return self.path_of(*_call_name_args(call)) or ""

    def write_content(self, call):
        """The text a write-tool call writes (its "content_arg" argument), or None."""
        name, args = _call_name_args(call)
        return self._content_of(name, args)

    def edit_strings(self, call):
        """(old, new, replace_all) of an edit-tool call when its old/new arguments are both strings, else None."""
        name, args = _call_name_args(call)
        return self._edit_of(name, args)

    def primary_arg(self, name):
        """The argument chat names a call of tool `name` by, or None for the generic key=value preview."""
        return (self.entry(name) or {}).get("primary_arg")

    def render(self, name):
        """Which chat renderer a call of tool `name` uses, or None for the generic one-line render."""
        return (self.entry(name) or {}).get("render")

    def target_kind(self, name):
        """The kind of target a tool has ("file", "programs", "path", "patch"), or None."""
        target = (self.entry(name) or {}).get("target")
        return target.get("kind") if isinstance(target, dict) else None

    def role(self, name):
        """The context-check role of a tool: reader/writer/editor/searcher/shell, or None. Derived from the entry's
        content_arg/edit/category/target when it sets no explicit "role"."""
        entry = self.entry(name)
        if entry is None:
            return None
        role = entry.get("role")
        if role:
            return role
        if entry.get("content_arg"):
            return "writer"
        if entry.get("edit"):
            return "editor"
        kind = (entry.get("target") or {}).get("kind") if isinstance(entry.get("target"), dict) else None
        if entry.get("category") == "shell" or kind == "programs":
            return "shell"
        if kind == "file":
            return "reader"
        return None

    def summary(self, name):
        """The phrase kind chat-compact files a call of tool `name` under (see the module docstring), or None for a
        tool it only names. The entry's "summary" when set, else derived from its role and render."""
        entry = self.entry(name)
        if entry is None:
            return None
        if entry.get("summary"):
            return entry["summary"]
        role, render = self.role(name), entry.get("render")
        if role in ("shell", "reader", "editor", "writer"):
            return role
        if render in ("search", "path_query"):
            return "search"
        return render if render in ("phases", "wait", "subagents") else None

    def collect_paths(self, name):
        """True when a call of this tool marks its path argument known in the session history; a patch target
        marks the paths its text names, since a patch creates files a later call reads."""
        entry = self.entry(name)
        if entry is None:
            return False
        if "collect_paths" in entry:
            return bool(entry["collect_paths"])
        if self.target_kind(name) == "patch":
            return True
        return self.role(name) in ("reader", "writer", "editor", "searcher")

    def call_paths(self, name, args):
        """The path strings one call marks as known in the session history: the paths of its patch text for a
        patch tool that names an `arg`, otherwise its path argument split on `;` (the multi-path form the search
        tools take). A freeform patch tool (no `arg`) has no parsed text here, so it contributes nothing."""
        if self.target_kind(name) == "patch":
            arg = self._spec_arg(self.entry(name))
            if arg:
                return patch_files(args.get(arg))
        return self.path_of(name, args).split(";")

    def command_arg(self, name):
        """The argument key carrying a shell tool's command ('command' when the entry names none)."""
        target = (self.entry(name) or {}).get("target")
        return (target.get("arg") if isinstance(target, dict) else None) or "command"

    def command_of(self, name, args):
        """The command a shell tool runs. A list argument (codex's ["bash", "-lc", "<script>"] argv form) yields
        its last element; anything unusable yields None."""
        value = args.get(self.command_arg(name))
        if isinstance(value, list):
            value = value[-1] if value else None
        return value if isinstance(value, str) else None

    def content_arg(self, name):
        """The argument key carrying a write tool's text, or None when the tool writes no text."""
        return (self.entry(name) or {}).get("content_arg")

    def file_path_arg(self, name):
        """The argument key a reader/writer/editor-style tool names its path by, or None for a non-file tool."""
        if self.role(name) not in ("reader", "writer", "editor"):
            return None
        target = (self.entry(name) or {}).get("target")
        return (target.get("arg") if isinstance(target, dict) else None) or "path"

    def phase_keys(self, name):
        """The argument keys the phases renderer reads: {"op", "text", "list", "phase", "items"}; the entry's
        "phases" mapping over the default one."""
        raw = (self.entry(name) or {}).get("phases")
        return dict(_PHASE_KEYS, **raw) if isinstance(raw, dict) else dict(_PHASE_KEYS)

    def subagent_keys(self, name):
        """The argument keys the subagents renderer reads from each spec: {"name", "agent", "text"}; the entry's
        "subagents" mapping over the default one."""
        raw = (self.entry(name) or {}).get("subagents")
        return dict(_SUBAGENT_KEYS, **raw) if isinstance(raw, dict) else dict(_SUBAGENT_KEYS)

    def edit_keys(self, name):
        """(old_key, new_key, all_key) of an edit tool, or None when the tool is not an editor."""
        edit = (self.entry(name) or {}).get("edit")
        if not isinstance(edit, dict):
            return None
        return edit.get("old"), edit.get("new"), edit.get("all")

    def scratch(self, path, in_tmp=False):
        """True for a path under this vocabulary's scratch prefixes (or a scratch name like /tmp); a relative
        path counts when the last `cd` went there."""
        return _scratch_with(path, self.scratch_prefixes, in_tmp)

    def path_of(self, name, args):
        """The path a call names: the target argument of a `file` or `path` entry when it is a string, else the
        shared `arg_path` heuristic (a tool the vocabulary does not name, an entry with no target, another kind)."""
        if self.target_kind(name) in ("file", "path"):
            arg = self._spec_arg(self.entry(name))
            if arg is not None and isinstance(args.get(arg), str):
                return args[arg]
        return arg_path(args)

    def _content_of(self, name, args):
        content = (self.entry(name) or {}).get("content_arg")
        value = args.get(content) if content else None
        return value if isinstance(value, str) else None

    def _edit_of(self, name, args):
        keys = self.edit_keys(name)
        if not keys:
            return None
        old, new = args.get(keys[0]), args.get(keys[1])
        if not (isinstance(old, str) and isinstance(new, str)):
            return None
        return old, new, bool(args.get(keys[2])) if keys[2] else False


def _parse(spec):
    """Build the Vocabulary one sidecar block selects: a built-in name, or an inline tools/wait/scratch block. A
    name that is not one of the built-ins, a block that is not an object, a `tools` that is not an object and a
    tool entry that is not an object each warn once on stderr and keep the built-in omp vocabulary."""
    if isinstance(spec, str):
        builtin = _BUILTINS.get(spec)
        if builtin is None:
            print("checks: vocabulary %r is not a built-in name (omp, claude-code, codex); using the built-in "
                  "omp one" % spec, file=sys.stderr)
            return _DEFAULT
        return _BUILTIN_VOCABS[spec]
    if not isinstance(spec, dict):
        print("checks: vocabulary is neither a built-in name nor an object; using the built-in omp one",
              file=sys.stderr)
        return _DEFAULT
    tools_spec = spec.get("tools", {})
    if not isinstance(tools_spec, dict):
        print('checks: vocabulary "tools" is not an object; using the built-in omp one', file=sys.stderr)
        return _DEFAULT
    tools = {}
    for name, entry in tools_spec.items():
        if isinstance(entry, dict):
            tools[name] = entry
        else:
            print("checks: vocabulary tool %r is not an object; dropped" % name, file=sys.stderr)
    raw = spec["scratch_prefixes"] if "scratch_prefixes" in spec else _OMP_SCRATCH
    scratch = [p for p in (raw if isinstance(raw, (list, tuple)) else []) if isinstance(p, str)]
    return Vocabulary("custom", tools, spec.get("wait"), scratch)


_BUILTIN_VOCABS = {name: Vocabulary(name, tools, wait, scratch) for name, (tools, wait, scratch) in _BUILTINS.items()}
_DEFAULT = _BUILTIN_VOCABS["omp"]
_CACHE = {}   # id(checks) -> (checks, Vocabulary); strong refs so ids never get reused out from under us

default = Vocabulary.default
from_checks = Vocabulary.from_checks
