"""The prompt-format pass omp itself puts every rendered prompt through.

A rendered chatml body goes through this before it is sent: pi-utils' `prompt.format(content, {renderPhase:
"post-render"})`, ported verbatim from the omp 18.13 TypeScript (identical to the 18.17 bundle), so a prompt rebuilt
here matches what omp sent. It is the last step before the wire, so anything that writes a prompt has to apply it:
`tools/omp_requests.py` re-applies it when it rebuilds a request body from a capture, and `--own-compaction` applies
it to the summary frame it writes into a message, because that frame is a rendered prompt too and omp formats the
whole frame, not only the summary inside it.

It lives in bench/ because bench/ may not import tools/, and tools/ imports it from here.
"""
import re
from typing import Optional

# ECMAScript WhiteSpace + LineTerminator (String.prototype.trim, \s).
JS_WS = ("\u0009\u000a\u000b\u000c\u000d \xa0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007"
          "\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000\ufeff")
JS_NON_WS = re.compile("[^" + re.escape(JS_WS) + "]")


def js_trim(s: str) -> str:
    return s.strip(JS_WS)


def js_is_blank(s: str) -> bool:
    return js_trim(s) == ""


# --------------------------------------------------------------------------------------------- omp prompt format

_TABLE_ROW = re.compile(r"^\|.*\|$", re.S)
_TABLE_SEP = re.compile(r"^\|[-:" + re.escape(JS_WS) + r"|]+\|$")
_OPENING_XML = re.compile(r"^<([a-z_-]+)(?:[" + re.escape(JS_WS) + r"]+[^>]*)?>$", re.S)


def _closing_tag_name(s: str) -> Optional[str]:
    n = len(s)
    if n < 4 or s[-1] != ">":
        return None
    for c in s[2:n - 1]:
        if not ("a" <= c <= "z" or c in "-_"):
            return None
    return s[2:n - 1]


def _opening_tag_name(s: str) -> Optional[str]:
    n = len(s)
    if n < 3 or s[-1] != ">":
        return None
    j = 1
    while j < n - 1 and ("a" <= s[j] <= "z" or s[j] in "-_"):
        j += 1
    if j == 1:
        return None
    if j == n - 1:
        return s[1:j]
    c = s[j]
    if c not in " \t":
        if ord(c) < 128:
            return None
        m = _OPENING_XML.match(s)
        return m.group(1) if m else None
    return s[1:j] if s.find(">", j + 1) == n - 1 else None


def _compact_table_row(line: str) -> str:
    return "|".join(js_trim(c) for c in line.split("|"))


def _compact_table_sep(line: str) -> str:
    out = []
    for c in line.split("|"):
        t = js_trim(c)
        if not t:
            continue
        left, right = t.startswith(":"), t.endswith(":")
        out.append(":---:" if left and right else ":---" if left else "---:" if right else "---")
    return "|" + "|".join(out) + "|"


def _js_ord0(s: str) -> float:
    """charCodeAt(0) on a UTF-16 string: NaN for empty, surrogate for astral."""
    if not s:
        return float("nan")
    o = ord(s[0])
    return 0xD800 if o > 0xFFFF else o


def _indent_and_first(line: str) -> tuple:
    """(indent width, charCodeAt of the first non-indent character) of a line, JS-whitespace rules."""
    s = 0
    while s < len(line) and line[s] in " \t":
        s += 1
    first = _js_ord0(line[s:])
    if first >= 128:
        s = len(line) - len(line.lstrip(JS_WS))
        first = _js_ord0(line[s:])
    return s, first


def _scan_markup(line: str, s: int, first: int, tags: list) -> tuple:
    """(the line with a markdown table compacted, whether it is a closing tag line), keeping `tags` (the stack of
    open tags) up to date."""
    closing = False
    if first == 60:
        ts = line if s == 0 else line[s:]
        if ts[1:2] == "/":
            name = _closing_tag_name(ts)
            if name is not None:
                closing = True
                if tags and tags[-1] == name:
                    tags.pop()
        elif s == 0 and not ts.endswith("/>"):
            name = _opening_tag_name(ts)
            if name is not None:
                tags.append(name)
    elif first == 124:
        ts = line if s == 0 else line[s:]
        if _TABLE_SEP.match(ts):
            line = line[:s] + _compact_table_sep(ts)
        elif _TABLE_ROW.match(ts):
            line = line[:s] + _compact_table_row(ts)
    return line, closing


def _is_blank(text: str) -> bool:
    return len(text) == 0 or not JS_NON_WS.search(text)


def _blank_line_step(lines: list, i: int, result: list):
    """The index to go on from when line `i` is blank and is dropped (the end of a blank run, which also trims the
    blank lines before it, or the line after a leading or repeated blank), else None: the blank line is kept."""
    nxt = lines[i + 1] if i + 1 < len(lines) else None
    if nxt is None or _is_blank(nxt):
        while result and len(result[-1]) == 0:
            result.pop()
        j = i + 1
        while j < len(lines) and _is_blank(lines[j]):
            j += 1
        return j
    if not result or len(result[-1]) == 0:
        return i + 1
    return None


def prompt_format(content: str) -> str:
    """pi-utils `prompt.format(content, {renderPhase: "post-render"})` (18.13 TS == 18.17 bundle)."""
    lines = content.split("\n")
    result: list = []
    in_code = False
    tags: list = []
    i = 0
    while i < len(lines):
        raw = lines[i]
        last = _js_ord0(raw[-1:]) if raw else float("nan")
        line = raw.rstrip(JS_WS) if (last <= 32 or last >= 128) else raw
        s, first = _indent_and_first(line)
        fence = first in (96, 126) and (line.startswith("```", s) or line.startswith("~~~", s))
        if fence:
            in_code = not in_code
        if fence or in_code:
            result.append(line)
            i += 1
            continue
        line, closing = _scan_markup(line, s, first, tags)
        if s >= len(line):
            nxt_i = _blank_line_step(lines, i, result)
            if nxt_i is not None:
                i = nxt_i
                continue
        if closing:
            while result and len(result[-1]) == 0:
                result.pop()
        result.append(line)
        i += 1
    while result and len(result[-1]) == 0:
        result.pop()
    return "\n".join(result)
