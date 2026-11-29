"""Tolerant shell command scanner shared by grading, reference comparison and context checks.

Provides `parse(command) -> [Segment]`, `programs(command) -> tuple[str, ...]`, and
`changes_files(command, scratch=None) -> bool`. Never raises on malformed input.
"""

import collections
import os
import re

Segment = collections.namedtuple("Segment", ("words", "program", "redirects", "separator"))

_HEREDOC_TAG = re.compile(r"(?<!<)<<-?\s*(?:'([^'\n]+)'|\"([^\"\n]+)\"|\\?([A-Za-z0-9_.-]+))")
_ASSIGN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_INLINE_FLAG_I = re.compile(r"-\w*i\w*")
_SHORT_C_FLAG = re.compile(r"-[A-Za-z]*c[A-Za-z]*$")
_FALLBACK_QUOTED = re.compile(r"'[^']*'|\"(?:\\.|[^\"\\])*\"")
_FALLBACK_SPLIT = re.compile(r"\n|;|&&|\|\||\||&")

_WRAPPERS = frozenset(("sudo", "time", "env", "nohup", "command", "exec"))
_WRAPPER_ARG_FLAGS = {
    "sudo": frozenset(("-u", "-g", "-C", "-D", "-h", "-p", "-r", "-t", "-T", "-U")),
    "env": frozenset(("-u", "-C", "-S")),
    "time": frozenset(("-f", "-o")),
}
_PREFIX_KEYWORDS = frozenset(("if", "then", "elif", "else", "while", "until", "do", "!", "{", "("))
_CLOSING_KEYWORDS = frozenset(("fi", "done", "esac", "}", ")", ";;", ";&", ";;&"))
_HEADER_KEYWORDS = frozenset(("for", "select", "case", "function"))
_XARGS_ARG_FLAGS = frozenset(("-I", "-L", "-n", "-P", "-d", "-E", "-s", "-J", "-R", "-a"))
_SHELL_NAMES = frozenset(("bash", "sh", "zsh", "dash", "ksh"))

_PATH_TOOLS = frozenset(("mkdir", "touch", "rm", "mv", "cp", "tee"))
_GIT_MUTATING = frozenset((
    "add", "commit", "rm", "mv", "checkout", "reset", "apply", "stash", "restore", "switch",
    "cherry-pick", "revert",
))
_DEFAULT_SCRATCH_PREFIXES = ("/tmp/", "$TMPDIR/", "${TMPDIR}/", "/dev/null")
SCRATCH_EXACT = frozenset(("/tmp", "$TMPDIR", "${TMPDIR}", "/dev/null"))


class _ParseError(Exception):
    pass


def _default_scratch(path, in_tmp=False):
    if path.startswith(_DEFAULT_SCRATCH_PREFIXES) or path in SCRATCH_EXACT:
        return True
    return in_tmp and not path.startswith(("/", "~", "$"))


def _strip_heredocs(command):
    """Drop heredoc bodies (lines after `<<TAG` up to the closing TAG line; all the rest if unterminated)."""
    lines = command.split("\n")
    out = []
    i = 0
    while i < len(lines):
        line = lines[i]
        out.append(line)
        i += 1
        tags = [m.group(1) or m.group(2) or m.group(3) for m in _HEREDOC_TAG.finditer(line)]
        for tag in tags:
            while i < len(lines) and lines[i].strip() != tag:
                i += 1
            i += 1
    return "\n".join(out)


def _scan_subcmd(text, i):
    """Starting at the character after `$(`, return (inner_text, next_index)."""
    depth, quote, start = 1, None, i
    n = len(text)
    while i < n and depth > 0:
        c = text[i]
        if quote:
            if c == "\\" and quote == '"' and i + 1 < n:
                i += 2
                continue
            if c == quote:
                quote = None
        elif c in "'\"":
            quote = c
        elif c == "\\" and i + 1 < n:
            i += 2
            continue
        elif c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                return text[start:i], i + 1
        i += 1
    raise _ParseError("unclosed $(")


def _scan_backtick(text, i):
    """Starting at the character after `` ` ``, return (inner_text, next_index)."""
    out, n = [], len(text)
    while i < n:
        c = text[i]
        if c == "\\" and i + 1 < n:
            out.append(text[i + 1])
            i += 2
            continue
        if c == "`":
            return "".join(out), i + 1
        out.append(c)
        i += 1
    raise _ParseError("unclosed backtick")


def _scan_dquote(text, i, sub_cmds):
    """Starting at the character after `"`, return (unquoted_text, next_index)."""
    out, n = [], len(text)
    while i < n:
        c = text[i]
        if c == "\\" and i + 1 < n:
            nxt = text[i + 1]
            if nxt == "\n":
                i += 2
                continue
            if nxt in ('"', "\\", "$", "`"):
                out.append(nxt)
            else:
                out.append(c + nxt)
            i += 2
            continue
        if c == '"':
            return "".join(out), i + 1
        if c == "$" and i + 1 < n and text[i + 1] == "(":
            inner, i = _scan_subcmd(text, i + 2)
            sub_cmds.append(inner)
            out.append("$(" + inner + ")")
            continue
        if c == "`":
            inner, i = _scan_backtick(text, i + 1)
            sub_cmds.append(inner)
            out.append("`" + inner + "`")
            continue
        out.append(c)
        i += 1
    raise _ParseError("unclosed double quote")


def _scan_redirect(text, i):
    """If text[i:] begins a redirect operator (with optional leading fd), return (kind, op, next_i) else None."""
    n = len(text)
    j = i
    if j < n and text[j].isdigit():
        j += 1
    if j >= n:
        return None
    if text[j] == "&" and j == i and j + 1 < n and text[j + 1] == ">":
        if j + 2 < n and text[j + 2] == ">":
            return ("redir_out", "&>>", j + 3)
        return ("redir_out", "&>", j + 2)
    if text[j] == ">":
        if j + 1 < n and text[j + 1] == "&":
            return ("redir_dup", text[i:j + 2], j + 2)
        if j + 1 < n and text[j + 1] == ">":
            return ("redir_out", text[i:j + 2], j + 2)
        if j + 1 < n and text[j + 1] == "|":
            return ("redir_out", text[i:j + 2], j + 2)
        return ("redir_out", text[i:j + 1], j + 1)
    if text[j] == "<":
        if j + 2 < n and text[j:j + 3] in ("<<<", "<<-"):
            return ("redir_in", text[i:j + 3], j + 3)
        if j + 1 < n and text[j + 1] == "<":
            return ("redir_in", text[i:j + 2], j + 2)
        if j + 1 < n and text[j + 1] == "&":
            return ("redir_dup", text[i:j + 2], j + 2)
        return ("redir_in", text[i:j + 1], j + 1)
    return None


def _scan_operator(text, i):
    """If text[i:] begins a separator operator, return (op, next_i) else None."""
    two = text[i:i + 2]
    if two in ("&&", "||", ";;", ";&"):
        return (two, i + 2)
    if text[i] in (";", "|", "&", "\n", "(", ")"):
        return (text[i], i + 1)
    return None


def _tokenize(text):  # arb-allow: C901 character-level shell tokenizer handles quotes, escapes, redirects and subcmds
    """Tokenize shell text into ([(kind, val), ...], [subcmd_str, ...])."""
    tokens, sub_cmds = [], []
    buf = []
    in_word = False
    i, n = 0, len(text)

    def flush():
        nonlocal in_word
        if in_word:
            tokens.append(("word", "".join(buf)))
            buf.clear()
            in_word = False

    while i < n:
        c = text[i]
        if c in (" ", "\t", "\r"):
            flush()
            i += 1
            continue
        if c == "\\" and i + 1 < n and text[i + 1] == "\n":
            i += 2
            continue
        if c == "#" and not in_word:
            while i < n and text[i] != "\n":
                i += 1
            continue
        if not in_word:
            redir = _scan_redirect(text, i)
            if redir is not None:
                tokens.append((redir[0], redir[1]))
                i = redir[2]
                continue
        elif c in (">", "<"):
            flush()
            redir = _scan_redirect(text, i)
            if redir is not None:
                tokens.append((redir[0], redir[1]))
                i = redir[2]
                continue
        op = _scan_operator(text, i)
        if op is not None:
            flush()
            tokens.append(("sep", op[0]))
            i = op[1]
            continue
        in_word = True
        if c == "'":
            end = text.find("'", i + 1)
            if end < 0:
                raise _ParseError("unclosed single quote")
            buf.append(text[i + 1:end])
            i = end + 1
        elif c == '"':
            part, i = _scan_dquote(text, i + 1, sub_cmds)
            buf.append(part)
        elif c == "\\" and i + 1 < n:
            buf.append(text[i + 1])
            i += 2
        elif c == "$" and i + 1 < n and text[i + 1] == "(":
            inner, i = _scan_subcmd(text, i + 2)
            sub_cmds.append(inner)
            buf.append("$(" + inner + ")")
        elif c == "`":
            inner, i = _scan_backtick(text, i + 1)
            sub_cmds.append(inner)
            buf.append("`" + inner + "`")
        else:
            buf.append(c)
            i += 1
    flush()
    return tokens, sub_cmds


def _split_segments(tokens):
    """Group token stream into [(separator, words, redirects), ...]."""
    out = []
    sep = ""
    words, redirects = [], []
    in_case = 0
    i, n = 0, len(tokens)
    while i < n:
        kind, val = tokens[i]
        if kind == "sep":
            if words or redirects:
                if words and words[0] == "case":
                    in_case += 1
                elif words and words[0] == "esac" and in_case > 0:
                    in_case -= 1
                if not (in_case > 0 and val == ")"):
                    out.append((sep, words, redirects))
                words, redirects = [], []
            sep = val
            i += 1
        elif kind == "redir_out":
            if i + 1 < n and tokens[i + 1][0] == "word":
                redirects.append(tokens[i + 1][1])
                i += 2
            else:
                i += 1
        elif kind in ("redir_in", "redir_dup"):
            if i + 1 < n and tokens[i + 1][0] == "word":
                i += 2
            else:
                i += 1
        else:
            words.append(val)
            i += 1
    if words or redirects:
        out.append((sep, words, redirects))
    return out


def _clean_words(words):
    """Strip shell keywords, leading assignments, and wrapper commands; return remaining words."""
    parts = list(words)
    while parts and parts[-1] in ("}", ")"):
        parts.pop()
    i = 0
    while i < len(parts):
        w = parts[i]
        if w in _CLOSING_KEYWORDS:
            return []
        if w in _HEADER_KEYWORDS:
            return []
        if w in _PREFIX_KEYWORDS:
            i += 1
            continue
        if _ASSIGN.match(w):
            i += 1
            continue
        if w in _WRAPPERS:
            arg_flags = _WRAPPER_ARG_FLAGS.get(w, ())
            i += 1
            while i < len(parts) and parts[i].startswith("-") and parts[i] != "--":
                flag = parts[i]
                i += 1
                if flag in arg_flags and i < len(parts):
                    i += 1
            if i < len(parts) and parts[i] == "--":
                i += 1
            continue
        break
    return parts[i:]


def _program_name(word):
    w = word.lstrip("({").rstrip("/")
    base = os.path.basename(w) if w else ""
    if not base or base in _CLOSING_KEYWORDS or base in _PREFIX_KEYWORDS or base in _HEADER_KEYWORDS:
        return ""
    return base


def _extract_xargs(words):
    """Return inner command words after `xargs [flags]`, or None."""
    i = 1
    while i < len(words):
        w = words[i]
        if w == "--":
            i += 1
            break
        if w.startswith("-") and len(w) > 1:
            i += 1
            if w in _XARGS_ARG_FLAGS and i < len(words):
                i += 1
            continue
        break
    return words[i:] if i < len(words) else None


def _extract_find_exec(words):
    """Yield inner command word lists from `find ... -exec/-execdir CMD ... ;/+`."""
    i = 1
    while i < len(words):
        if words[i] in ("-exec", "-execdir"):
            j = i + 1
            while j < len(words) and words[j] not in (";", "+"):
                j += 1
            if j > i + 1:
                yield words[i + 1:j]
            i = j + 1
        else:
            i += 1


def _extract_shell_c(words):
    """Return the script string of `bash -c '...'` / `sh -lc '...'`, or None."""
    i = 1
    while i < len(words):
        w = words[i]
        if w == "--":
            return None
        if _SHORT_C_FLAG.fullmatch(w):
            return words[i + 1] if i + 1 < len(words) else None
        if not w.startswith("-"):
            return None
        i += 1
    return None


def _make_segment(words, redirects, sep):
    cleaned = _clean_words(words)
    if not cleaned:
        return None
    prog = _program_name(cleaned[0])
    if not prog:
        return None
    return Segment(tuple(cleaned), prog, tuple(redirects), sep)


def _fallback_parse(command):
    plain = _FALLBACK_QUOTED.sub(" ", command)
    out = []
    for raw in _FALLBACK_SPLIT.split(plain):
        seg = _make_segment(raw.split(), (), "")
        if seg is not None:
            out.append(seg)
    return out


def _parse_inner(command, depth):
    if depth > 4 or not isinstance(command, str) or not command.strip():
        return []
    stripped = _strip_heredocs(command)
    try:
        tokens, sub_cmds = _tokenize(stripped)
    except _ParseError:
        return _fallback_parse(stripped)
    out = []
    for sep, words, redirects in _split_segments(tokens):
        seg = _make_segment(words, redirects, sep)
        if seg is None:
            if redirects and out and all(w in ("}", ")") for w in words):  # `{ a; b; } > f` writes for the group
                out[-1] = out[-1]._replace(redirects=out[-1].redirects + tuple(redirects))
            continue
        out.append(seg)
        if seg.program in _SHELL_NAMES:
            script = _extract_shell_c(seg.words)
            if script:
                out.extend(_parse_inner(script, depth + 1))
        elif seg.program == "xargs":
            inner = _extract_xargs(seg.words)
            if inner:
                inner_seg = _make_segment(inner, (), "|")
                if inner_seg is not None:
                    out.append(inner_seg)
        elif seg.program == "find":
            for inner in _extract_find_exec(seg.words):
                inner_seg = _make_segment(inner, (), ";")
                if inner_seg is not None:
                    out.append(inner_seg)
    for sub in sub_cmds:
        out.extend(_parse_inner(sub, depth + 1))
    return out


def parse(command):
    """Parse a shell command string into a list of `Segment(words, program, redirects, separator)`."""
    return _parse_inner(command, 0)


def programs(command):
    """Sorted tuple of distinct program basenames run by `command`."""
    return tuple(sorted({seg.program for seg in parse(command) if seg.program}))


def changes_files(command, scratch=None):
    """True when a shell command modifies the workspace (conservative: scripts that write files stay False).

    Counts: `dotnet new|add|sln add`, `git add|commit|...`, `sed|perl -i`, mkdir/touch/rm/mv/cp/tee unless every path
    argument is under scratch (/tmp), and `cat|printf|echo ... > FILE` to a non-scratch file.
    """
    if not isinstance(command, str) or not command.strip():
        return False
    is_scratch = scratch or _default_scratch
    in_tmp = False
    for seg in parse(command):
        w, rest = seg.program, seg.words[1:]
        if w == "cd":
            target = rest[0] if rest else "~"
            if target.startswith(("/", "~", "$")) or not rest:
                in_tmp = is_scratch(target, in_tmp)
            continue
        if w == "dotnet" and rest[:1] in (("new",), ("add",)):
            return True
        if w == "dotnet" and rest[:1] == ("sln",) and "add" in rest:
            return True
        if w == "git" and rest[:1] and rest[0] in _GIT_MUTATING:
            return True
        if w in ("sed", "perl") and any(_INLINE_FLAG_I.fullmatch(x) for x in rest):
            return True
        if w in _PATH_TOOLS:
            paths = [x for x in rest if not x.startswith("-")]
            if not (paths and all(is_scratch(x, in_tmp) for x in paths)):
                return True
        if w in ("cat", "printf", "echo") and any(not is_scratch(t, in_tmp) for t in seg.redirects):
            return True
    return False
