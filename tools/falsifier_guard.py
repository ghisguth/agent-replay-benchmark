#!/usr/bin/env python3
"""Decide one tool call of the falsifier on Oh My Pi: allowed, or blocked with a reason.

`.omp/extensions/falsifier-guard.ts` runs this for every tool call of the `arb-falsify` agent except read, grep and
glob. Input on stdin: {"tool": <name>, "input": <the tool's arguments>, "cwd": <the call's directory>}. Exit 0
allows the call; exit 1 blocks it and prints the reason. Bad input blocks (fail closed).

The boundary matches the falsifier's allow list on Claude Code (`.claude/settings.json`): a change to a file is made
only under `realpath(/tmp/agent-replay-benchmark)/<checkout>/worktrees/`, plus the verdict file
`realpath(/tmp/agent-replay-benchmark)/<checkout>/runs/<run-id>/falsifier-code.md`. Standard library only: it runs
once per tool call, under `.venv/bin/python` or a bare `python3`.
"""
import json
import os
import re
import shlex
import sys
from pathlib import Path

SCRATCH = "/tmp/agent-replay-benchmark"
REALPATH_IDIOM = re.compile(r"\$\(\s*realpath\s+/tmp/agent-replay-benchmark/?\s*\)")
READ_TOOLS = {"read", "grep", "glob"}
WRITE_TOOLS = {"edit", "write"}
PATH_FIELDS = ("path", "file_path", "file", "new_path", "rename", "to", "from", "target")
LSP_READ = {"diagnostics", "definition", "references", "hover", "symbols", "type_definition", "implementation",
            "status", "reload", "capabilities"}
# git subcommands that never change the work tree, the index or a ref.
GIT_READ = {"status", "diff", "log", "show", "rev-parse", "ls-files", "ls-tree", "cat-file", "blame", "grep",
            "describe", "rev-list", "shortlog", "merge-base", "name-rev", "for-each-ref", "show-ref", "version",
            "help", "diff-tree", "diff-files", "diff-index", "whatchanged", "count-objects", "check-ignore",
            "check-attr", "var", "range-diff", "cherry"}
GIT_VALUE_OPTIONS = {"-C", "-c", "--git-dir", "--work-tree", "--namespace", "--config-env", "--super-prefix",
                     "--exec-path", "--list-cmds", "--attr-source"}
WORKTREE_VALUE_OPTIONS = {"-b", "-B", "--reason", "--orphan"}
SEPARATORS = {";", "&&", "||", "|", "&", "|&", "\n", ";;"}
SHELLS = {"bash", "sh", "zsh", "dash", "ksh"}
INDIRECT = {"eval", "xargs", "parallel", "watch", "timeout", "nice", "nohup", "time", "command", "builtin", "exec",
            "env", "sudo"}
WRITE_REDIRECTS = {">", ">>", ">|", "&>", "&>>"}
OTHER_REDIRECTS = {"<", "<<", "<<<", "<>", ">&", "<&", "<<-"}  # input, heredocs and fd duplication: no file written
DEVICES = {"/dev/null", "/dev/stdout", "/dev/stderr", "/dev/tty"}
HEREDOC = re.compile(r"(?<!<)<<(?!<)(-?)\s*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\2")
SUBSTITUTION = re.compile(r"\$\(([^()]*)\)|`([^`]*)`")
UNKNOWN = None


class BlockedError(Exception):
    """A tool call outside the falsifier's boundary; the message is the reason."""


def scratch_root():
    """The physical scratch folder (/private/tmp/agent-replay-benchmark on macOS)."""
    return Path(os.path.realpath(SCRATCH))


def scratch_parts(path):
    """Path parts below scratch_root(), or () when path is outside it."""
    real = Path(os.path.realpath(path))
    root = scratch_root()
    return real.relative_to(root).parts if real.is_relative_to(root) else ()


def in_worktrees(path):
    """True when path is inside realpath(/tmp/agent-replay-benchmark)/<checkout>/worktrees/."""
    parts = scratch_parts(path)
    return len(parts) >= 3 and parts[1] == "worktrees"


def is_verdict_file(path):
    """True for realpath(/tmp/agent-replay-benchmark)/<checkout>/runs/<run-id>/falsifier-code.md, and for the review of
    a brief, briefs/<run-id>.review.md."""
    parts = scratch_parts(path)
    if len(parts) == 3:
        return parts[1] == "briefs" and parts[2].endswith(".review.md")
    return len(parts) == 4 and parts[1] == "runs" and parts[3] == "falsifier-code.md"


def resolve(base, path):
    """path against base; None when either is unknown or path holds an unexpanded variable."""
    if path is None or "$" in path or "`" in path or path.startswith("~"):
        return UNKNOWN
    if os.path.isabs(path):
        return os.path.normpath(path)
    if base is UNKNOWN:
        return UNKNOWN
    return os.path.normpath(os.path.join(base, path))


def require_inside(directory, what):
    """Block unless directory is known and inside the worktrees boundary."""
    if directory is UNKNOWN:
        raise BlockedError("%s in a directory the guard cannot place (a variable, ~, pushd/popd, cd -, a subshell); "
                           "write the path literally" % what)
    if not in_worktrees(directory):
        raise BlockedError("%s in %s, outside %s/<checkout>/worktrees/" % (what, directory, scratch_root()))


# ---------------------------------------------------------------- edit, write, lsp


def edit_paths(tool_input):
    """Every file an edit or write call names: the path fields and each `@@:open <path>` header."""
    paths = [tool_input[k] for k in PATH_FIELDS if isinstance(tool_input.get(k), str) and tool_input[k]]
    body = tool_input.get("input")
    if isinstance(body, str):
        for match in re.finditer(r"(?:^|\n)@@:open[ \t]+([^\n]+)", body):
            name = match.group(1).strip()
            bracket = re.fullmatch(r"\[(.+?)(?:#[0-9A-Fa-f]{4})?\]", name)
            paths.append(bracket.group(1) if bracket else name)
    return paths


def require_writable(what, name, base):
    """Block unless name resolves inside worktrees/ or to a runs/<id>/falsifier-code.md verdict file."""
    full = resolve(base, name)
    if full is UNKNOWN:
        raise BlockedError("%s of %s, a path the guard cannot place; write it literally" % (what, name))
    if not (in_worktrees(full) or is_verdict_file(full)):
        raise BlockedError("%s of %s, outside %s/<checkout>/worktrees/ and not a runs/<id>/falsifier-code.md"
                           % (what, full, scratch_root()))


def check_write(tool, tool_input, cwd):
    """An edit or write is allowed only for files inside the boundary or the verdict file."""
    paths = edit_paths(tool_input)
    if not paths:
        raise BlockedError("%s call with no file path the guard can read" % tool)
    for name in paths:
        require_writable(tool, name, cwd)


def check_lsp(tool_input):
    """Read actions pass; code actions only without apply; rename, rename_file and raw requests block."""
    action = tool_input.get("action")
    if action in LSP_READ:
        return
    if action == "code_actions" and tool_input.get("apply") is not True:
        return
    raise BlockedError("lsp action %r can change files" % action)


# ---------------------------------------------------------------- bash


def heredoc_split(text):
    """[(line, in a heredoc)] of the text: a heredoc's body and its end tag are data for a command, never commands."""
    out, pending = [], []
    for line in text.split("\n"):
        out.append((line, bool(pending)))
        if pending:
            dash, tag = pending[0]
            if (line.lstrip("\t") if dash else line) == tag:
                pending.pop(0)
            continue
        pending.extend((m.group(1) == "-", m.group(3)) for m in HEREDOC.finditer(line))
    return out


def strip_heredocs(text):
    """The text without its heredoc bodies."""
    return "\n".join(line for line, data in heredoc_split(text) if not data)


def tokens(text):
    """Shell words and operators, quote-aware; a newline is an operator."""
    lex = shlex.shlex(text, posix=True, punctuation_chars=";&|()<>\n")
    lex.whitespace = " \t\r"
    lex.whitespace_split = True
    lex.commenters = ""
    try:
        return list(lex)
    except ValueError as err:
        raise BlockedError("cannot parse the command (%s)" % err) from err


def split_commands(words):
    """[(words, opens_subshell)] split at ; && || | & and newlines; ( and ) mark a subshell."""
    commands, current, subshell = [], [], False
    for word in words:
        if word in ("(", ")") or (set(word) <= set("();&|\n") and ("(" in word or ")" in word)):
            commands.append((current, subshell))
            current, subshell = [], True
        elif word in SEPARATORS or (word and set(word) <= set(";&|\n")):
            commands.append((current, subshell))
            current, subshell = [], False
        else:
            current.append(word)
    commands.append((current, subshell))
    return [(c, s) for c, s in commands if c or s]


def check_bash(command, cwd):
    """Walk the command line, following cd, and judge each git, sed -i, perl -i, redirection and tee in it."""
    for match in SUBSTITUTION.finditer(REALPATH_IDIOM.sub("", command)):
        check_bash(match.group(1) if match.group(1) is not None else match.group(2), UNKNOWN)
    text = REALPATH_IDIOM.sub(str(scratch_root()), strip_heredocs(command))
    text = SUBSTITUTION.sub("$SUBSTITUTION", text)
    here = cwd
    for words, subshell in split_commands(tokens(text)):
        if subshell:
            here = UNKNOWN
        here = check_simple(words, here)


def check_written_file(what, target, here):
    """A file written by a redirection or tee: only inside the boundary, the verdict file, or a device."""
    if target not in DEVICES:
        require_writable(what, target, here)


def strip_redirects(words, here):
    """The words without their redirections, each written file judged on the way."""
    kept = []
    i = 0
    while i < len(words):
        word = words[i]
        if word in WRITE_REDIRECTS or word in OTHER_REDIRECTS:
            if word in WRITE_REDIRECTS and i + 1 < len(words):
                check_written_file("redirection %s" % word, words[i + 1], here)
            if kept and kept[-1].isdigit() and word not in ("&>", "&>>"):
                kept.pop()  # the fd number of 2> or 2>&1
            i += 2
            continue
        kept.append(word)
        i += 1
    return kept


def check_simple(words, here):
    """Judge one simple command; returns the directory after it."""
    words = strip_redirects(words, here)
    env = {}
    while words and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", words[0]):
        name, _, value = words[0].partition("=")
        env[name] = value
        words = words[1:]
    if not words:
        return here
    name = os.path.basename(words[0])
    args = words[1:]
    if name == "cd":
        targets = [a for a in args if a not in ("-P", "-L", "-e", "-@", "--")]
        if not targets or targets[0] == "-":
            return UNKNOWN
        return resolve(here, targets[0])
    if name in ("pushd", "popd"):
        return UNKNOWN
    if name == "git":
        check_git(args, here, env)
    elif name in SHELLS:
        check_shell(args, here)
    elif name in INDIRECT:
        check_indirect(name, args, here)
    elif name == "tee":
        for arg in [a for a in args if not a.startswith("-")]:
            check_written_file("tee", arg, here)
    elif name == "sed" and any(a == "-i" or a.startswith(("-i", "--in-place")) for a in args):
        check_in_place("sed -i", args, here)
    elif name == "perl" and any(re.fullmatch(r"-[a-z]*i.*", a) for a in args):
        check_in_place("perl -i", args, here)
    return here


def check_shell(args, here):
    """bash -c '<script>': judge the script in the same directory."""
    for i, arg in enumerate(args):
        if arg.startswith("-") and "c" in arg[1:] and not arg.startswith("--") and i + 1 < len(args):
            check_bash(args[i + 1], here)
            return
    if not any(not a.startswith("-") for a in args):
        raise BlockedError("a shell reading its commands from stdin, which the guard cannot see")


def check_indirect(name, args, here):
    """eval, xargs, env, timeout and the like: judge what they run."""
    if name == "eval":
        check_bash(" ".join(args), here)
        return
    if name in ("xargs", "parallel"):
        if any(os.path.basename(a) == "git" for a in args) and not any(a in GIT_READ for a in args):
            raise BlockedError("git run through %s, where the guard cannot see its directory" % name)
        return
    watched = {"git", "cd", "sed", "perl"} | SHELLS | INDIRECT
    for i, arg in enumerate(args):
        if os.path.basename(arg) in watched:
            assignments = [a for a in args[:i] if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", a)]
            check_simple(assignments + args[i:], here)
            return


def check_in_place(what, args, here):
    """An in-place editor: only inside the boundary, with every absolute path inside too."""
    require_inside(here, what)
    for arg in args:
        if arg.startswith("/") and not in_worktrees(arg):
            raise BlockedError("%s of %s, outside %s/<checkout>/worktrees/" % (what, arg, scratch_root()))


def check_git(args, here, env):
    """One git invocation: global options, then the subcommand."""
    directory, override = here, [k for k in ("GIT_DIR", "GIT_WORK_TREE") if k in env]
    i = 0
    while i < len(args) and args[i].startswith("-"):
        opt = args[i]
        if opt == "-C" and i + 1 < len(args):
            directory = resolve(directory, args[i + 1])
        if opt.split("=", 1)[0] in ("--git-dir", "--work-tree"):
            override.append(opt.split("=", 1)[0])
        i += 2 if opt in GIT_VALUE_OPTIONS else 1
    if i >= len(args):
        return
    sub, rest = args[i], args[i + 1:]
    if git_reads(sub, rest):
        return
    if override:
        raise BlockedError("git %s with %s, which moves it off the directory the guard checks" % (sub, override[0]))
    if sub == "worktree":
        check_worktree(rest, directory)
        return
    require_inside(directory, "git %s" % sub)


def git_tag_reads(rest):
    """True for read-only `git tag` (bare listing, -l/--list, -v/--verify) with no mutating flag."""
    if not rest:
        return True
    write_long = ("--delete", "--annotate", "--sign", "--force", "--message", "--file", "--local-user")
    if any(a in write_long or a.startswith(("--message=", "--file=", "--local-user="))
           or (a.startswith("-") and not a.startswith("--") and any(c in "dasfmFu" for c in a[1:]))
           for a in rest):
        return False
    return any(a in ("-l", "--list", "-v", "--verify") or a.startswith("--list=") for a in rest)


def git_reads(sub, rest):
    """True for a git subcommand that changes nothing."""
    if sub in GIT_READ:
        return True
    if sub == "stash":
        return bool(rest) and rest[0] in ("list", "show")
    if sub == "branch":
        return all(a in ("--show-current", "--list", "-l", "-a", "-r", "-v", "-vv", "--all", "--remotes")
                   for a in rest)
    if sub == "config":
        return any(a in ("--get", "--get-all", "--get-regexp", "--list", "-l") for a in rest)
    if sub == "tag":
        return git_tag_reads(rest)
    if sub == "worktree":
        return bool(rest) and rest[0] == "list"
    return False


def check_worktree(rest, directory):
    """git worktree add|remove|move: every path it names lies inside the boundary."""
    if not rest:
        return
    action, positional, i = rest[0], [], 1
    while i < len(rest):
        arg = rest[i]
        if arg in WORKTREE_VALUE_OPTIONS:
            i += 2
            continue
        if not arg.startswith("-"):
            positional.append(arg)
        i += 1
    if action == "add":
        named = positional[:1]
    elif action in ("remove", "move"):
        named = positional[:2]
    else:
        raise BlockedError("git worktree %s outside a falsify worktree" % action)
    if not named:
        raise BlockedError("git worktree %s with no path" % action)
    for path in named:
        require_inside(resolve(directory, path), "git worktree %s" % action)


# ---------------------------------------------------------------- entry


def decide(tool, tool_input, cwd):
    """None when the call is allowed, else the reason it is blocked."""
    try:
        if not isinstance(tool, str) or not isinstance(tool_input, dict):
            raise BlockedError("malformed tool call")
        if not isinstance(cwd, str) or not os.path.isabs(cwd):
            raise BlockedError("no working directory for the call")
        if tool in READ_TOOLS:
            return None
        if tool in WRITE_TOOLS:
            check_write(tool, tool_input, cwd)
        elif tool == "bash":
            command = tool_input.get("command")
            if not isinstance(command, str):
                raise BlockedError("bash call with no command")
            start = tool_input.get("cwd") if isinstance(tool_input.get("cwd"), str) else cwd
            check_bash(command, resolve(cwd, start))
        elif tool == "lsp":
            check_lsp(tool_input)
        else:
            raise BlockedError("tool %r is not on the falsifier's list" % tool)
    except BlockedError as err:
        return str(err)
    return None


def main():
    """Read the call from stdin; exit 0 to allow, 1 to block with the reason on stdout."""
    try:
        call = json.load(sys.stdin)
    except ValueError:
        sys.stdout.write("malformed guard input\n")
        return 1
    if not isinstance(call, dict):
        sys.stdout.write("malformed guard input\n")
        return 1
    reason = decide(call.get("tool"), call.get("input"), call.get("cwd"))
    if reason is None:
        return 0
    sys.stdout.write(reason + "\n")
    return 1


if __name__ == "__main__":
    sys.exit(main())
