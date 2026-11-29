"""Reference-free context checks: verify tool calls against what the agent has seen in its prompt history.

Each replay turn carries the full message history the model saw, so we can check without any reference model:
- `edit_noop`: edit has old_string == new_string
- `edit_unseen_file`: edit targets a file with no seen text and not created in the session
- `edit_no_match`: edit old_string does not match any seen text of the file (exact, then >=95% fuzzy fallback)
- `path_unknown`: read, edit, or grep path does not appear in session history or known directory reconstructions

Indexes are built lazily and cached on the fixture dict, pre-parsing each pool message once and advancing
incrementally per (stream, epoch). Post-compaction epochs (epoch >= 1) are seeded from the union of earlier
epochs of the same stream when present in the fixture; otherwise unseen files/paths are treated as unknown.
"""

import collections
import difflib
import json
import re
import threading

from ..utils import message_text
from . import vocabulary
from .tools import HEREDOC, QUOTED, REDIRECT, SEGMENTS, unquote

FUZZY_THRESHOLD = 0.95  # mirrors omp's 95% edit match threshold (turns 67 & 160 succeed; 53, 74, 159, 161, 200 fail)

# Only calibrated checks emit WARN notes; `path_unknown` stays count-only in metrics["context"] because correct
# inferred paths (abbreviated `git --stat`, conventional `.csproj` names) cannot be distinguished from hallucinations.
CALIBRATED_CHECKS = frozenset(("edit_no_match", "edit_unseen_file", "edit_noop"))

# Internal URI schemes (turn 10 skill://, turn 39 proc://, turn 338 history://) and URLs are not filesystem paths.
_URI_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")
# Inline selectors on read paths: :N (turn 187), :N-M (turn 10), :10-30,840-960 (ref R010),
# and :raw / :N-M:raw (refs R080, R211).
_SELECTOR_RE = re.compile(r"(?::\d+(?:-\d+)?(?:,\d+(?:-\d+)?)*)?(?::raw)?$")
# Working directory in omp's <system-reminder> (turns 208, 331).
CWD_RE = re.compile(r"current working directory:\s*'([^']+)'")

# read result markers (turns 10, 210).
_READ_SKILL_HDR_RE = re.compile(r"^\[Skill file: [^\]]+\]\n?")
_READ_SHOWING_RE = re.compile(r"\n?\[Showing lines \d+-\d+ of \d+\.[^\]]*\]\s*$")
_READ_ELIDED_RE = re.compile(r"\n?\[\u2026\d+ln elided;[^\]]*\]\s*$")

# edit result line-number prefix `<line>:` (turn 58).
_EDIT_LINE_RE = re.compile(r"^\d+:(.*)$")

# grep result markdown headings (`# dir/`, `## File.cs`, turns 41, 382)
# and match/context prefixes (` N|`, `*N|`, turns 408, 410).
_GREP_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_GREP_LINE_RE = re.compile(r"^\s*\*?\d+\|(.*)$")

# bash grep -n prefixes (`N:` / `N-`, turn 305) and omp-wrapped `N:\n  ` long lines (turn 313 / pool[676]),
# plus `tools/f428.py found` output (`filed: <line>`, `committed <path>`, turn 187).
_BASH_FOLDED_NUM_RE = re.compile(r"^(\d+):\s*$")
_BASH_GREP_LINE_RE = re.compile(r"^\d+[:-](.*)$")
_BASH_FILED_RE = re.compile(r"^filed:\s*(.*)$")
_BASH_COMMITTED_RE = re.compile(r"^committed\s+(\S+)", re.M)
_LS_CMD_RE = re.compile(r"\bls\b")
_LS_SEP_CMD_RE = re.compile(r"(?:;|&&)\s*echo\s+['\"]?=+['\"]?\s*(?:;|&&)")
_LS_SEP_OUT_RE = re.compile(r"(?m)^={3,}\s*$")
_LS_HEADER_RE = re.compile(r"^([A-Za-z0-9_./-]+):$")
_LS_ENTRY_RE = re.compile(r"^[A-Za-z0-9_.-]+$")

# Path extraction from prose/tool output and `git diff --stat` ellipsis paths
# (`.../Services/Foo.cs`, turns 210, 212, 215).
_ELLIPSIS_PATH_RE = re.compile(r"\.\.\./([A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)+)")
_PATH_TOKEN_RE = re.compile(r"(?:(?:\.\.?/|/|[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+/?)")
# Top-level files (`LetUsCook.slnx` turn 8, `.editorconfig` turn 40).
_FILE_BASENAME_RE = re.compile(r"(?<![A-Za-z0-9_.-])([A-Za-z0-9_.-]+\.[A-Za-z][A-Za-z0-9]{0,7})(?![A-Za-z0-9_.-])")
_DOTFILE_RE = re.compile(r"(?<![A-Za-z0-9_.-])(\.[A-Za-z][A-Za-z0-9_.-]{1,30})(?![A-Za-z0-9_.-])")


def clean_path(path, cwd=""):
    """Normalize a path: preserve URIs, strip inline selectors (:N, :N-M, :raw), strip cwd and './' and trailing '/'."""
    if not path or not isinstance(path, str):
        return ""
    p = path.strip()
    if _URI_RE.match(p):
        return p
    p = _SELECTOR_RE.sub("", p)
    if cwd and p.startswith(cwd + "/"):
        p = p[len(cwd) + 1:]
    while p.startswith("./"):
        p = p[2:]
    return p.rstrip("/")


def undo_read_rendering(text):
    """Strip omp's read headers/footers: skill header (turn 10), range footer (turn 10), elision footer (turn 210)."""
    t = _READ_SKILL_HDR_RE.sub("", text)
    t = _READ_SHOWING_RE.sub("", t)
    return _READ_ELIDED_RE.sub("", t)


def undo_edit_result(text):
    """Extract contiguous unnumbered code chunks from an omp `[path]\\n<line>:<text>` edit result (turn 58)."""
    lines = text.splitlines()
    if not lines or not lines[0].startswith("[") or not lines[0].endswith("]"):
        return []
    chunks, cur = [], []
    for ln in lines[1:]:
        m = _EDIT_LINE_RE.match(ln)
        if m:
            cur.append(m.group(1))
        elif cur:
            chunks.append("\n".join(cur))
            cur = []
    if cur:
        chunks.append("\n".join(cur))
    return chunks


def parse_grep_output(text, query_path="", cwd=""):
    """Parse omp grep output into ([(file_path, cleaned_chunk)], [reconstructed_paths]).

    Reconstructs paths from markdown heading trees (`# dir/`, `## file.cs`, turns 41, 382) combined with
    `query_path` (split on `;`, turn 9), and strips ` N|`/`*N|` line prefixes split on `...` hunks (turns 408, 410).
    """
    chunks, paths = [], []
    qparts = [clean_path(x, cwd) for x in (query_path or "").split(";") if x.strip()]
    single_base = qparts[0] if len(qparts) == 1 else ""
    stack = []
    cur_file = single_base if (single_base and "." in single_base.rsplit("/", 1)[-1]) else None
    cur_lines = []

    def flush():
        if cur_file and cur_lines:
            chunks.append((cur_file, "\n".join(cur_lines)))
        cur_lines.clear()

    for ln in text.splitlines():
        hm = _GREP_HEADING_RE.match(ln)
        if hm:
            flush()
            lvl, seg = len(hm.group(1)), hm.group(2).strip()
            while stack and stack[-1][0] >= lvl:
                stack.pop()
            stack.append((lvl, seg))
            if not seg.endswith("/"):
                rel = "".join(s for _, s in stack).lstrip("/")
                if single_base and not rel.startswith(single_base + "/") and rel != single_base:
                    first = stack[0][1].rstrip("/")
                    if single_base.endswith("/" + first) or single_base == first:
                        full = single_base + "/" + "".join(s for _, s in stack[1:]) if len(stack) > 1 else single_base
                    else:
                        full = single_base + "/" + rel
                else:
                    full = rel
                full = clean_path(full, cwd)
                cur_file = full
                if full:
                    paths.append(full)
            else:
                cur_file = None
            continue
        gm = _GREP_LINE_RE.match(ln)
        if gm:
            cur_lines.append(gm.group(1))
        elif ln.strip() == "...":
            flush()
    flush()
    return chunks, paths


def _strip_bash_output(text):
    """Strip grep -n prefixes (`N:`, `N-`, turn 305), folded `N:\\n  ` lines (turn 313), and `filed: ` (turn 187)."""
    lines = text.splitlines()
    out = []
    i = 0
    changed = False
    while i < len(lines):
        ln = lines[i]
        if _BASH_FOLDED_NUM_RE.match(ln) and i + 1 < len(lines) and lines[i + 1].startswith("  "):
            out.append(lines[i + 1][2:])
            i += 2
            changed = True
            continue
        gm = _BASH_GREP_LINE_RE.match(ln)
        if gm:
            out.append(gm.group(1))
            changed = True
        else:
            fm = _BASH_FILED_RE.match(ln)
            if fm:
                out.append(fm.group(1))
                changed = True
            else:
                out.append(ln)
        i += 1
    return "\n".join(out) if changed else None


def _bash_created_paths(command, cwd=""):
    """Paths created by mkdir/touch/tee/cp/mv or shell redirects (reuses grading's shell tokenization)."""
    cmd = HEREDOC.sub(r"\3", command)
    cmd = QUOTED.sub(unquote, cmd)
    created = []
    cur_dir = ""
    for seg in SEGMENTS.split(cmd):
        words = seg.split()
        if not words:
            continue
        w, rest = words[0], words[1:]
        if w == "cd":
            target = rest[0] if rest else ""
            if target.startswith(("/", "~", "$")):
                cur_dir = clean_path(target, cwd)
            elif target and target != "-":
                cur_dir = clean_path(f"{cur_dir}/{target}" if cur_dir else target, cwd)
            continue
        for t in REDIRECT.findall(seg):
            p = clean_path(t, cwd)
            if p and not _URI_RE.match(p):
                created.append(f"{cur_dir}/{p}" if (cur_dir and not t.startswith("/")) else p)
        if w in ("mkdir", "touch", "tee"):
            for arg in rest:
                if not arg.startswith("-"):
                    p = clean_path(arg, cwd)
                    if p and not _URI_RE.match(p):
                        created.append(f"{cur_dir}/{p}" if (cur_dir and not arg.startswith("/")) else p)
        elif w in ("cp", "mv"):
            args_non_flag = [x for x in rest if not x.startswith("-")]
            if len(args_non_flag) >= 2:
                p = clean_path(args_non_flag[-1], cwd)
                if p and not _URI_RE.match(p):
                    created.append(f"{cur_dir}/{p}" if (cur_dir and not args_non_flag[-1].startswith("/")) else p)
    return created


def _ls_header_paths(cmd, txt, cwd):
    """Entries listed under `dir:` headers, or under a header line of a `===`-delimited block."""
    out = []
    cur_dir = None
    for ln in txt.splitlines():
        s = ln.strip()
        if not s or set(s) <= {"="}:
            cur_dir = None
            continue
        hm = _LS_HEADER_RE.match(s)
        if hm and ("/" in hm.group(1) or hm.group(1) in cmd):
            cur_dir = clean_path(hm.group(1), cwd)
            continue
        if cur_dir and _LS_ENTRY_RE.match(s):
            out.append(f"{cur_dir}/{s}")
        else:
            cur_dir = None
    return out


def _ls_command_pairs(cmd, txt):
    """`(command part, output part)` pairs of a `===`-separated run, or the one whole pair of a single command."""
    cmd_parts = _LS_SEP_CMD_RE.split(cmd)
    out_parts = _LS_SEP_OUT_RE.split(txt)
    if len(cmd_parts) == len(out_parts):
        return list(zip(cmd_parts, out_parts))
    if len(cmd_parts) == 1:
        return [(cmd, txt)]
    return []


def _ls_block_dir(cpart, cwd):
    """The one directory a plain `ls <dir>` command part lists, or None."""
    first_seg = re.split(r"\|\||&&|\||;", cpart)[0].strip()
    words = first_seg.split()
    if not words or words[0] != "ls":
        return None
    args = [w.strip("'\"") for w in words[1:] if not w.startswith("-") and not re.match(r"^\d*>", w)]
    if len(args) != 1:
        return None
    d = clean_path(args[0], cwd)
    return d if d and d != "." else None


def _ls_block_entries(opart):
    """The leading run of entry lines of one `ls` output block."""
    entries = []
    for ln in opart.splitlines():
        s = ln.strip()
        if not s:
            if entries:
                break
            continue
        if not _LS_ENTRY_RE.match(s):
            break
        entries.append(s)
    return entries


def parse_ls_paths(cmd, txt, cwd=""):
    """Extract `<dir>/<entry>` paths from bash `ls` output so filenames stay bound to their listed folder.

    Handles multi-directory `ls` headers (`dir:\\nentry`, turns 7, 9) and `===`-delimited or single-command
    `ls <dir>` blocks (turns 4, 9, 16, 22, 41), stopping at the first non-entry line so trailing commands do not leak.
    """
    if not _LS_CMD_RE.search(cmd or "") or not txt:
        return []
    out = _ls_header_paths(cmd, txt, cwd)
    for cpart, opart in _ls_command_pairs(cmd, txt):
        d = _ls_block_dir(cpart, cwd)
        if d is not None:
            out.extend(f"{d}/{s}" for s in _ls_block_entries(opart))
    return out


def fuzzy_match_in_text(old, text, threshold=FUZZY_THRESHOLD):
    """Exact line-count sliding-window fuzzy match at >= `threshold` similarity.

    Uses exact `len(old.splitlines())` windows (so partial-line mismatches like turn 200 do not false-match),
    with an O(1) window character-length prefilter, exact-line ordering + prefix/suffix lower bound, and
    SequenceMatcher quick_ratio guards.
    """
    old_lines = old.splitlines()
    n = len(old_lines)
    if n == 0:
        return False
    text_lines = text.splitlines()
    if len(text_lines) < n:
        return False
    old_norm = "\n".join(old_lines)
    old_len = len(old_norm)
    line_lens = [len(ln) for ln in text_lines]
    cur_len = sum(line_lens[:n]) + (n - 1)
    cands = []
    limit = len(text_lines) - n
    for i in range(limit + 1):
        denom = old_len + cur_len
        if denom == 0 or (2 * min(old_len, cur_len) / denom) >= threshold:
            score = sum(len(a) for a, b in zip(old_lines, text_lines[i:i + n]) if a == b)
            cands.append((score, i, denom))
        if i < limit:
            cur_len += line_lens[i + n] - line_lens[i]
    if not cands:
        return False
    cands.sort(key=lambda x: -x[0])
    sm = difflib.SequenceMatcher(None, old_norm, "", autojunk=False)
    for _, i, denom in cands:
        cand = "\n".join(text_lines[i:i + n])
        lim = min(old_len, len(cand))
        p = 0
        while p < lim and old_norm[p] == cand[p]:
            p += 1
        s = 0
        while s < lim - p and old_norm[old_len - 1 - s] == cand[len(cand) - 1 - s]:
            s += 1
        if denom == 0 or (2 * (p + s) / denom) >= threshold:
            return True
        sm.set_seq2(cand)
        if sm.real_quick_ratio() >= threshold and sm.quick_ratio() >= threshold and sm.ratio() >= threshold:
            return True
    return False


def _extract_tokens(text):
    """Return (path_tokens, basenames, ellipsis_suffixes) scanned from a text block."""
    if not text:
        return (), (), ()
    ell = tuple(m.group(1) for m in _ELLIPSIS_PATH_RE.finditer(text))
    ptoks = []
    for m in _PATH_TOKEN_RE.finditer(text):
        tok = m.group(0).rstrip(".,;:)'\"`")
        if tok.startswith("//") or "://" in tok:
            continue
        ptoks.append(tok)
    bases = [m.group(1) for m in _FILE_BASENAME_RE.finditer(text)]
    bases.extend(m.group(1) for m in _DOTFILE_RE.finditer(text))
    return tuple(ptoks), tuple(bases), ell


def _parse_message_facts(msg):
    """Pre-extract all context-index facts from a pool message once (shared across runs on the same fixture)."""
    role = msg.get("role")
    txt = message_text(msg)
    cwd_m = CWD_RE.search(txt) if txt else None
    cwd_found = cwd_m.group(1).rstrip("/") if cwd_m else ""
    has_content = bool(txt.strip() or (msg.get("tool_calls") or []))
    facts = {"role": role, "cwd": cwd_found, "has_content": has_content}
    if role in ("system", "user"):
        facts["tokens"] = _extract_tokens(txt)
    elif role == "assistant":
        calls = []
        for tc in msg.get("tool_calls") or []:
            tid = tc.get("id")
            fn = tc.get("function") or {}
            name = fn.get("name") or ""
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except (ValueError, TypeError):
                args = {}
            if not isinstance(args, dict):
                args = {}
            calls.append((tid, name, args))
        facts["calls"] = tuple(calls)
    elif role == "tool":
        facts["tid"] = msg.get("tool_call_id")
        facts["txt"] = txt
        facts["tokens"] = _extract_tokens(txt)
    return facts


class ContextIndex:
    """Incremental index of seen file texts and known paths at a replay turn."""

    def __init__(self, cwd="", has_prior_epoch=True, vocab=None):
        self.cwd = cwd
        self.has_prior_epoch = has_prior_epoch
        self.vocab = vocab or vocabulary.Vocabulary.default()
        self.has_context = False
        self.indexed_mids = set()
        self.calls_by_id = {}
        self.base_snaps = collections.defaultdict(list)   # untouched read/write snapshots (for git checkout restores)
        self.cur_snaps = collections.defaultdict(list)    # mutated in-place by successful edits (sequential edits)
        self.extra_texts = collections.defaultdict(list)  # new_strings, edit-result snippets, grep chunks
        self.bash_texts_by_path = collections.defaultdict(list)
        self.created_paths = set()
        self.known_paths = set()
        self.known_dirs = set()
        self.known_basenames = set()
        self.ellipsis_suffixes = set()

    def clone(self, has_prior_epoch=True):
        """Shallow-ish copy of index state for seeding post-compaction epochs."""
        c = ContextIndex(self.cwd, has_prior_epoch=has_prior_epoch, vocab=self.vocab)
        c.has_context = self.has_context
        c.indexed_mids = set(self.indexed_mids)
        c.calls_by_id = dict(self.calls_by_id)
        c.base_snaps = collections.defaultdict(list, {k: list(v) for k, v in self.base_snaps.items()})
        c.cur_snaps = collections.defaultdict(list, {k: list(v) for k, v in self.cur_snaps.items()})
        c.extra_texts = collections.defaultdict(list, {k: list(v) for k, v in self.extra_texts.items()})
        c.bash_texts_by_path = collections.defaultdict(list, {k: list(v) for k, v in self.bash_texts_by_path.items()})
        c.created_paths = set(self.created_paths)
        c.known_paths = set(self.known_paths)
        c.known_dirs = set(self.known_dirs)
        c.known_basenames = set(self.known_basenames)
        c.ellipsis_suffixes = set(self.ellipsis_suffixes)
        return c

    def _set_cwd(self, cwd):
        if self.cwd or not cwd:
            return
        self.cwd = cwd.rstrip("/")
        prefix = self.cwd + "/"
        # Subagent turn 0 puts the prompt before <system-reminder>, so strip cwd retroactively (turns 208, 331).
        for p in list(self.known_paths):
            if p.startswith(prefix):
                self._add_path(p[len(prefix):])

    def _add_path(self, raw_p):
        p = clean_path(raw_p, self.cwd)
        if not p or _URI_RE.match(p):
            return
        self.known_paths.add(p)
        parts = p.split("/")
        for i in range(1, len(parts)):
            self.known_dirs.add("/".join(parts[:i]))
        if parts:
            self.known_basenames.add(parts[-1])

    def _ingest_tokens(self, tokens):
        ptoks, bases, ell = tokens
        if ell:
            self.ellipsis_suffixes.update(ell)
        for tok in ptoks:
            self._add_path(tok)
        if bases:
            self.known_basenames.update(bases)

    def _texts_for(self, p):
        """Seen text variants for `p` in match-priority order (current snapshots first, deduplicated)."""
        out = []
        seen = set()
        for lst in (self.cur_snaps.get(p, ()), self.base_snaps.get(p, ()),
                    self.extra_texts.get(p, ()), self.bash_texts_by_path.get(p, ())):
            for t in lst:
                if t not in seen:
                    seen.add(t)
                    out.append(t)
        return out

    def seen_text(self, path):
        """All seen text strings for `path` (normalized)."""
        return self._texts_for(clean_path(path, self.cwd))

    def apply_facts(self, mid, facts):
        """Update this index from pre-parsed pool message facts."""
        if mid in self.indexed_mids:
            return
        self.indexed_mids.add(mid)
        if facts["has_content"]:
            self.has_context = True
        if not self.cwd and facts["cwd"]:
            self._set_cwd(facts["cwd"])
        role = facts["role"]
        if role in ("system", "user"):
            self._ingest_tokens(facts["tokens"])
        elif role == "assistant":
            self._apply_assistant(facts)
        elif role == "tool":
            self._ingest_tokens(facts["tokens"])
            if facts["tid"] in self.calls_by_id:
                name, args = self.calls_by_id[facts["tid"]]
                handler = self._RESULT_HANDLERS.get(self.vocab.role(name))
                if handler:
                    handler(self, name, args, facts["txt"])

    def _apply_assistant(self, facts):
        """Remember the assistant's calls by id and the paths they name."""
        for tid, name, args in facts["calls"]:
            if tid:
                self.calls_by_id[tid] = (name, args)
            if self.vocab.collect_paths(name):
                for seg in self.vocab.call_paths(name, args):   # a patch tool marks the paths its text names
                    self._add_path(seg)
            if self.vocab.role(name) == "writer":
                p = clean_path(self.vocab.path_of(name, args), self.cwd)
                if p and not _URI_RE.match(p):
                    self.created_paths.add(p)

    def _result_read(self, name, args, txt):
        p = clean_path(self.vocab.path_of(name, args), self.cwd)
        if p and not _URI_RE.match(p) and not txt.startswith(("Error", "File not found", "ENOENT")):
            cleaned = undo_read_rendering(txt)
            self.base_snaps[p].append(cleaned)
            self.cur_snaps[p].append(cleaned)

    def _result_write(self, name, args, txt):
        p = clean_path(self.vocab.path_of(name, args), self.cwd)
        content = args.get(self.vocab.content_arg(name))
        if p and not _URI_RE.match(p) and isinstance(content, str) and not txt.startswith("Error"):
            self.created_paths.add(p)
            self.base_snaps[p].append(content)
            self.cur_snaps[p] = [content]

    def _result_edit(self, name, args, txt):
        p = clean_path(self.vocab.path_of(name, args), self.cwd)
        if p and not _URI_RE.match(p) and not txt.startswith(("Could not find", "Error")):
            keys = self.vocab.edit_keys(name)
            old_s, new_s = (args.get(keys[0]), args.get(keys[1])) if keys else (None, None)
            if isinstance(old_s, str) and isinstance(new_s, str):
                rep_all = bool(args.get(keys[2])) if keys[2] else False
                self.cur_snaps[p] = [
                    (prev.replace(old_s, new_s) if rep_all else prev.replace(old_s, new_s, 1))
                    if (old_s and old_s in prev) else prev
                    for prev in self.cur_snaps.get(p, ())
                ]
                self.extra_texts[p].append(new_s)
            for ch in undo_edit_result(txt):
                self.extra_texts[p].append(ch)

    def _result_grep(self, name, args, txt):
        chunks, gpaths = parse_grep_output(txt, self.vocab.path_of(name, args), self.cwd)
        for gp in gpaths:
            self._add_path(gp)
        for fp, ch in chunks:
            self.extra_texts[fp].append(ch)

    def _result_bash(self, name, args, txt):
        cmd = str(self.vocab.command_of(name, args) or "")
        self._ingest_tokens(_extract_tokens(cmd))
        for lp in parse_ls_paths(cmd, txt, self.cwd):
            self._add_path(lp)
        for cp in _bash_created_paths(cmd, self.cwd):
            self.created_paths.add(cp)
            self._add_path(cp)
        cmd_paths = {
            clean_path(tok, self.cwd)
            for tok in _extract_tokens(cmd)[0]
        }
        cmd_paths = {p for p in cmd_paths if p and not _URI_RE.match(p)}
        committed_paths = {
            clean_path(m.group(1), self.cwd)
            for m in _BASH_COMMITTED_RE.finditer(txt)
        }
        committed_paths = {p for p in committed_paths if p and not _URI_RE.match(p)}
        if cmd_paths or committed_paths:
            stripped = _strip_bash_output(txt)
            for mp in cmd_paths:
                self.bash_texts_by_path[mp].append(txt)
                if stripped is not None:
                    self.bash_texts_by_path[mp].append(stripped)
                if cmd:
                    self.bash_texts_by_path[mp].append(cmd)
            for mp in committed_paths:
                self.bash_texts_by_path[mp].append(stripped if stripped is not None else txt)

    # the handler of a result is picked by the role the fixture's vocabulary gives the tool, not by its name
    _RESULT_HANDLERS = {"reader": _result_read, "writer": _result_write, "editor": _result_edit,
                        "searcher": _result_grep, "shell": _result_bash}

    def add_message(self, mid, msg):
        """Convenience for adding an uncached message dict directly (e.g. in unit tests)."""
        self.apply_facts(mid, _parse_message_facts(msg))

    def path_is_known(self, raw_p):
        """True if `raw_p` is an internal URI, known directly, or reconstructible from known dirs/listings."""
        p = clean_path(raw_p, self.cwd)
        if not p or p == "." or _URI_RE.match(p):
            return True
        if p in self.known_paths or p in self.created_paths or p in self.known_dirs:
            return True
        # git diff --stat `.../Services/Foo.cs` suffix joined to known prefix (turns 210, 212, 215).
        for suf in self.ellipsis_suffixes:
            if p.endswith("/" + suf):
                prefix = p[:-(len(suf) + 1)]
                if prefix in self.known_dirs or prefix in self.known_paths:
                    return True
        parts = p.split("/")
        # Top-level file (`LetUsCook.slnx` turn 8, `.editorconfig` turn 40).
        if len(parts) == 1:
            return p in self.known_basenames
        # Known directory + known relative subpath (`src/LetUsCook.Fdc` + `Matching/FdcMatcher.cs`, turns 10, 11, 221).
        # `rest` must include at least one `/` (`i < len(parts) - 1`) so a bare filename cannot jump across folders.
        for i in range(1, len(parts) - 1):
            d, rest = "/".join(parts[:i]), "/".join(parts[i:])
            if (d in self.known_dirs or d in self.known_paths) and rest in self.known_paths:
                return True
        return False

    def _check_paths(self, call_role, raw_p, turn_created, counts, findings):
        """Count the paths of a read/search/edit call and flag the unknown ones; True when any path was checked."""
        splitter = call_role == "searcher"
        segs = [s.strip() for s in raw_p.split(";") if s.strip()] if splitter else ([raw_p] if raw_p else [])
        checked = False
        for seg in segs:
            if not seg or _URI_RE.match(seg):
                continue
            cp = clean_path(seg, self.cwd)
            if not cp or cp == ".":
                continue
            checked = True
            counts["paths"] += 1
            if cp in turn_created or self.path_is_known(seg):
                counts["path_ok"] += 1
            elif self.has_prior_epoch and self.has_context:
                counts["path_unknown"] += 1
                findings.append(("path_unknown", f"path not seen in history: {cp}"))
        return checked

    def _check_edit(self, name, raw_p, args, turn_seen, turn_created, counts, findings):
        """Check an edit's old_string against the text seen for its file; True when the edit was checked."""
        p = clean_path(raw_p, self.cwd)
        keys = self.vocab.edit_keys(name)
        old_s, new_s = (args.get(keys[0]), args.get(keys[1])) if keys else (None, None)
        if not (p and not _URI_RE.match(p) and isinstance(old_s, str) and isinstance(new_s, str)):
            return False
        counts["edits"] += 1
        if old_s == new_s:
            counts["edit_noop"] += 1
            findings.append(("edit_noop", f"edit is a no-op (old_string == new_string): {p}"))
        texts = self._texts_for(p) + list(turn_seen.get(p, ()))
        matched = False
        if not texts and p not in self.created_paths and p not in turn_created:
            if self.has_prior_epoch and self.has_context:
                counts["edit_unseen_file"] += 1
                findings.append(("edit_unseen_file", f"edit target not read or written in history: {p}"))
        elif texts:
            if any(old_s in t for t in texts):
                counts["edit_ok"] += 1
                matched = True
            elif any(fuzzy_match_in_text(old_s, t, FUZZY_THRESHOLD) for t in texts):
                counts["edit_ok"] += 1
                counts["edit_fuzzy"] += 1
                matched = True
            else:
                counts["edit_no_match"] += 1
                findings.append(("edit_no_match", f"edit old_string not found in seen text: {p}"))
        if matched:
            turn_seen[p].append(new_s)
        return True

    def check_calls(self, parsed_calls):
        """Check `[(tool_name, args_dict), ...]` against this index; returns (counts_dict, [(code, text), ...])."""
        counts = {
            "checked": 0,
            "edits": 0,
            "edit_ok": 0,
            "edit_fuzzy": 0,
            "edit_no_match": 0,
            "edit_unseen_file": 0,
            "edit_noop": 0,
            "paths": 0,
            "path_ok": 0,
            "path_unknown": 0,
        }
        findings = []
        turn_seen = collections.defaultdict(list)
        turn_created = set()
        vocab = self.vocab

        for name, args in parsed_calls or ():
            if not isinstance(args, dict):
                continue
            call_role = vocab.role(name)
            if call_role == "writer":
                p = clean_path(vocab.path_of(name, args), self.cwd)
                if p and not _URI_RE.match(p):
                    turn_created.add(p)
                    content = args.get(vocab.content_arg(name))
                    if isinstance(content, str):
                        turn_seen[p].append(content)
                continue
            if call_role not in ("reader", "searcher", "editor"):
                continue

            raw_p = vocab.path_of(name, args)
            call_checked = self._check_paths(call_role, raw_p, turn_created, counts, findings)
            if call_role == "editor" and self._check_edit(name, raw_p, args, turn_seen, turn_created, counts, findings):
                call_checked = True
            if call_checked:
                counts["checked"] += 1

        return counts, findings

    def check_tool_calls(self, tool_calls):
        """Parse raw OpenAI `tool_calls` dicts and run `check_calls()`."""
        parsed = []
        for tc in tool_calls or ():
            fn = tc.get("function") or {}
            name = fn.get("name") or ""
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except (ValueError, TypeError):
                continue
            if isinstance(args, dict):
                parsed.append((name, args))
        return self.check_calls(parsed)


class _FixtureContextCache:
    """Lazy per-fixture cache: pre-parses pool messages once and tracks incremental (view, stream, epoch) cursors."""

    def __init__(self, fixture):
        self.fixture = fixture
        self.pool = fixture.get("messages") or []
        self.turns = fixture.get("turns") or []
        self._lock = threading.RLock()
        self.msg_facts = {}          # pool index -> (message parsed from, facts): see `_facts`
        self.cursors = {}            # (view_id, stream, epoch) -> (overlay, ContextIndex, watermark)
        self.last_entry_by_se = {}   # (stream, epoch) -> last non-compaction entry
        self.vocab = vocabulary.Vocabulary.from_checks(fixture.get("checks") or {})
        for e in self.turns:
            if e.get("kind") != "compaction":
                self.last_entry_by_se[(e.get("stream"), e.get("epoch") or 0)] = e
        self._recorded_stats = None

    def _facts(self, mid, overlay):
        """Parsed facts of pool message `mid`, memoized on the very message they were parsed from: with an
        --own-compaction overlay the summary the model wrote replaces the recorded one in that slot, and switching
        overlays (another model's summary, another pass, or none at all) must never be answered with the facts of
        the one that was parsed before."""
        msg = self.pool[mid]
        if overlay:
            msg = overlay.get(mid, msg)   # what the model saw: its own summary, not the recorded one
        cached = self.msg_facts.get(mid)
        if cached is not None and cached[0] is msg:
            return cached[1]
        f = _parse_message_facts(msg)
        self.msg_facts[mid] = (msg, f)
        return f

    def _initial_index(self, stream, epoch, overlay):
        if epoch > 0:
            # Find the latest earlier epoch present for this stream in the fixture.
            for prev_ep in range(epoch - 1, -1, -1):
                prev_entry = self.last_entry_by_se.get((stream, prev_ep))
                if prev_entry is not None:
                    prev_idx = self._index_unlocked(prev_entry, overlay)
                    return prev_idx.clone(has_prior_epoch=True)
            return ContextIndex(has_prior_epoch=False, vocab=self.vocab)
        return ContextIndex(has_prior_epoch=True, vocab=self.vocab)

    def _index_unlocked(self, entry, overlay=None):
        """Advance or build the cursor for `(view, stream, epoch)` while holding `self._lock`."""
        view_id = id(overlay) if overlay is not None else None
        stream = entry.get("stream")
        epoch = entry.get("epoch") or 0
        msg_ids = entry.get("messages") or []
        key = (view_id, stream, epoch)
        cur = self.cursors.get(key)
        if cur is None or cur[0] is not overlay:
            idx = self._initial_index(stream, epoch, overlay)
            wm = 0
        else:
            _, idx, wm = cur
            if len(msg_ids) < wm:
                idx = self._initial_index(stream, epoch, overlay)
                wm = 0
        for mid in msg_ids[wm:]:
            idx.apply_facts(mid, self._facts(mid, overlay))
        self.cursors[key] = (overlay, idx, len(msg_ids))
        return idx

    def index_for(self, entry, overlay=None):
        """Return a thread-safe ContextIndex snapshot for `entry`, advancing incrementally per `(view, stream, epoch)`.

        `overlay` ({pool index: message as it is sent}) is the --own-compaction overlay the request this entry
        stands for was built on, and None the fixture's recorded history. Cursors are keyed by view so concurrent
        threads or alternating views never clear or corrupt each other's state."""
        with self._lock:
            idx = self._index_unlocked(entry, overlay)
            return idx.clone(has_prior_epoch=idx.has_prior_epoch)

    def recorded_stats(self):
        """Aggregate context-check counts over all recorded non-compaction answers in the fixture (cached). The
        overlay is never in force here: the recorded answers are checked against what was recorded."""
        with self._lock:
            if self._recorded_stats is not None:
                return dict(self._recorded_stats)
            totals = {
                "checked": 0, "edits": 0, "edit_ok": 0, "edit_fuzzy": 0,
                "edit_no_match": 0, "edit_unseen_file": 0, "edit_noop": 0,
                "paths": 0, "path_ok": 0, "path_unknown": 0,
            }
            for e in self.turns:
                if e.get("kind") == "compaction":
                    continue
                calls = (e.get("recorded_answer") or {}).get("tool_calls") or []
                if not calls:
                    continue
                idx = self._index_unlocked(e, None)
                cnts, _ = idx.check_tool_calls(calls)
                for k, v in cnts.items():
                    totals[k] += v
            self._recorded_stats = totals
            return dict(totals)


def _overlay_of(case):
    """The overlay a graded case was built on, or None for the fixture's recorded history. `affects` is the position
    rule `dependents` and `slots` apply: an entry that carries the summary slot but runs *before* the compaction that
    owns it was never sent that summary, so its checks are made on the recorded history, not on a summary the run
    wrote later. Overlaid here would count a path the model's summary lost as known for a request that never had it."""
    own = case.get("own_compaction")
    return own.context_view if own is not None and own.affects(case) else None


_CACHE_LOCK = threading.Lock()


def _cache_for(fixture):
    with _CACHE_LOCK:
        cache = fixture.get("_context_cache")
        if cache is None:
            cache = _FixtureContextCache(fixture)
            fixture["_context_cache"] = cache
        return cache


def index_for(fixture, entry, overlay=None):
    """Return the cached/incremental ContextIndex for `entry` in `fixture`, built on `overlay`'s messages where it
    names any (see `_FixtureContextCache.index_for`)."""
    return _cache_for(fixture).index_for(entry, overlay)


def recorded_stats(fixture):
    """Aggregate context-check counts across all recorded answers of `fixture`."""
    if not fixture or not fixture.get("turns"):
        return None
    return _cache_for(fixture).recorded_stats()


def attach_recorded(holder, fixture, results):
    """Attach the fixture's recorded context-check totals to `holder` when any result was checked."""
    if fixture is not None and any(isinstance(m, dict) and m.get("context") for m in (results or {}).values()):
        holder["recorded_context"] = recorded_stats(fixture)


def check_case(case, parsed_calls):
    """Run reference-free context checks for `case` on `parsed_calls` (`[(name, args), ...]`).

    Returns `(counts_dict, findings)` where `findings` is `[(code, text), ...]` for the calibrated checks (grading
    turns them into notes).
    """
    fixture = case.get("fixture")
    entry = case.get("entry")
    if not fixture or not entry or not parsed_calls or entry.get("kind") == "compaction":
        return {"checked": 0}, []
    idx = index_for(fixture, entry, _overlay_of(case))
    counts, findings = idx.check_calls(parsed_calls)
    return counts, [(code, text) for code, text in findings if code in CALIBRATED_CHECKS]
