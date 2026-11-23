"""Shared tool-name alias, argument path and shell tokenization helpers (used by grading, context checks and chat
transcripts)."""

import re

# Other agents' tool names (Qwen Code) mapped to the omp ones the benchmark knows.
ALIASES = {
    "run_shell_command": "bash",
    "read_file": "read",
    "write_file": "write",
    "replace": "edit",
    "todo_write": "todo",
    "grep_search": "grep",
    "list_directory": "glob",
    "web_fetch": "fetch",
    "read_many_files": "read",
}


def canonical_name(name):
    """Map an aliased tool name to its canonical omp name."""
    return ALIASES.get(name, name)


def call_name(call):
    """Canonical tool name of an OpenAI tool-call dict, or '?' when missing."""
    name = (call.get("function") or {}).get("name", "") or "?"
    return ALIASES.get(name, name)


def arg_path(args):
    """The file or target of a call: path, file_path, absolute_path, skill or url."""
    if not isinstance(args, dict):
        return ""
    for k in ("path", "file_path", "absolute_path", "skill", "url"):
        if args.get(k):
            return str(args[k])
    return ""


# Shell tokenization shared by the grading of bash calls and the context checks.
HEREDOC = re.compile(r"<<-?\s*(['\"]?)(\w+)\1([^\n]*)\n.*?^[ \t]*\2[ \t]*$", re.S | re.M)
QUOTED = re.compile(r"'[^']*'|\"(?:[^\"\\\\]|\\\\.)*\"")
SEGMENTS = re.compile(r"&&|\|\||[;|(\n]")
REDIRECT = re.compile(r"(?<![\d&>])>>?(?!&)\s*(\S+)")


def unquote(m):
    """A quoted string without spaces or shell syntax loses its quotes (a path); any other becomes `Q`."""
    inner = m.group(0)[1:-1]
    return "Q" if re.search(r"[\s;&|<>()]", inner) else inner
