"""Compaction fact extraction, retention scoring, and invented-identifier detection.

Extracts conservative, verifiable identifiers (file paths with extensions, task/ticket/decision ids, commit hashes in
commit context, command/script invocations, branch names, and metric-attached counts) from compaction summaries and
follow-up tool calls. Used by ``tools/build_checks.py`` to populate ``compaction.facts`` in the checks sidecar and by
``bench/cases/grading.py`` to score retention and flag invented identifiers.
"""

import re

from ..utils import normalize_target_path

# File extensions accepted as real file paths (excludes C# PascalCase properties, version numbers, prose abbrevs).
_FILE_EXTS = frozenset((
    "c", "cpp", "cs", "csproj", "css", "csv", "go", "gz", "h", "html", "java", "js", "json", "jsonl",
    "jsx", "log", "md", "pass", "props", "py", "rb", "rs", "sh", "slnx", "sql", "targets", "toml",
    "ts", "tsv", "tsx", "txt", "xml", "yaml", "yml",
))

_URL_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9+.-]*://\S+")
_ANGLE_PLACEHOLDER_RE = re.compile(r"<[^>\n]{1,40}>")
_BRACE_ANNOTATION_RE = re.compile(r"([A-Za-z0-9_./-]*)\{([^}\n]+)\}([A-Za-z0-9_./-]*)")
_BRACE_GROUP_RE = re.compile(r"([A-Za-z0-9_./-]*)\{([A-Za-z0-9_.,\s-]+)\}([A-Za-z0-9_./-]*)")
_DOT_EXT_BRACE_RE = re.compile(r"\.([A-Za-z0-9]+)\{,([A-Za-z0-9]+)\}")
_DOT_EXT_OPT_RE = re.compile(r"([A-Za-z0-9_./-]+\.[A-Za-z0-9]+)\(([A-Za-z0-9]+)\)")
_DOT_EXT_SLASH_RE = re.compile(r"([A-Za-z0-9_./-]+)\.([a-z0-9]{2,6})/([a-z0-9]{2,6})\b", re.I)

_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_.-])(/?(?:[A-Za-z0-9_.-]+/)*[A-Za-z0-9_.-]+\.([A-Za-z0-9]{1,8}))"
    r"(?![A-Za-z0-9_-]|\.[A-Za-z0-9_.-])"
)
_ID_RE = re.compile(r"(?<![A-Za-z0-9_])((?:P\d+(?:\.\d+)+)|(?:[FD]-?\d{3,4}))(?![A-Za-z0-9_])", re.I)
_COMMIT_RE = re.compile(
    r"(?:\b(?:commit|git\s+diff|HEAD|sha)\b[^A-Za-z0-9\n]{0,12})([0-9a-f]{7,40})\b"
    r"|\b([0-9a-f]{7,40})(?=\s+HEAD\b)",
    re.I,
)
_CMD_RE = re.compile(
    r"(?<![A-Za-z0-9_./-])("
    r"(?:tools|scripts|bin)/[A-Za-z0-9_./-]+\.(?:py|sh)"
    r"|make\s+[A-Za-z0-9_.-]+"
    r"|dotnet\s+(?:build|test|format|run)"
    r"|\./[A-Za-z0-9_./-]+\.(?:py|sh)"
    r")"
)
_BRANCH_RE = re.compile(r"\bbranch\s+[`'\"]?([A-Za-z0-9_./-]+)[`'\"]?", re.I)
_BRANCH_STOPWORDS = frozenset(("is", "the", "a", "an", "of", "to", "on", "at", "in", "that", "which"))
_DEFAULT_BRANCHES = frozenset(("main", "master"))

_RATIO_RE = re.compile(r"(?<![A-Za-z0-9_/])(\d+/\d+)(?![A-Za-z0-9_/])")
_NOUN_COUNT_RE = re.compile(
    r"(?:^|(?<=[\s(\[`\"']))(\d+)[ \t]+([a-z][a-z0-9-]{2,})(?=$|[\s,.;:)\]`\"'])",
    re.I,
)
_COUNT_STOPWORDS = frozenset((
    "line", "char", "token", "second", "minute", "min", "hour", "day", "step", "time", "file", "turn",
    "byte", "word", "item", "case", "part", "type", "more", "less", "new", "old", "total", "per", "with",
    "from", "into", "that", "this", "were", "been", "have", "also", "only", "still", "other", "each",
    "both", "same", "next", "last", "first", "after", "before", "under", "over", "between", "about",
    "around", "and", "or", "for", "are", "was", "but", "not", "all", "any", "can", "had", "has", "may",
    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "would", "could", "should", "will",
))


def _normalize_count_noun(word):
    """Normalize a counted noun: lowercase, strip edge hyphens, and strip a regular plural 's'."""
    w = word.lower().strip("-")
    if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us")):
        w = w[:-1]
    return w


def _expand_shorthand(text):
    """Strip URLs and angle-bracket placeholders, and expand brace/extension shorthands for path extraction."""
    s = _URL_RE.sub(" ", text or "")
    s = _ANGLE_PLACEHOLDER_RE.sub(" ", s)
    s = _BRACE_ANNOTATION_RE.sub(
        lambda m: m.group(1) + "{" + re.sub(r"\([^)]*\)", "", m.group(2)) + "}" + m.group(3),
        s,
    )
    s = _DOT_EXT_BRACE_RE.sub(r".\1/\1\2", s)
    s = _DOT_EXT_OPT_RE.sub(r"\1 \1\2", s)
    for _ in range(2):
        s = _BRACE_GROUP_RE.sub(
            lambda m: " ".join(m.group(1) + part.strip() + m.group(3)
                               for part in m.group(2).split(",") if part.strip()),
            s,
        )
    return _DOT_EXT_SLASH_RE.sub(r"\1.\2 \1.\3", s)


def extract_paths(text, cwd=""):
    """Extract normalized lowercase file paths with real extensions from `text`."""
    exp = _expand_shorthand(text)
    out = set()
    for m in _PATH_RE.finditer(exp):
        raw, ext = m.group(1), m.group(2).lower()
        if ext not in _FILE_EXTS:
            continue
        if ".." in raw or raw.startswith("..."):
            continue
        norm = normalize_target_path(raw, cwd=cwd).lower()
        if not norm or norm == "." or (norm.startswith("/") and norm.count("/") == 1):
            continue
        out.add(norm)
    return out


def _collapse_path_suffixes(paths):
    """Keep the longest path when a shorter path is a trailing slash-aligned suffix of it."""
    by_len = sorted(paths, key=lambda p: (-p.count("/"), -len(p), p))
    kept = []
    for p in by_len:
        if any(k == p or k.endswith("/" + p) for k in kept):
            continue
        kept.append(p)
    return set(kept)


def extract_ids(text):
    """Extract normalized uppercase task/feature/decision ids (e.g. ``P12.13``, ``F-428``, ``D-014``) from `text`."""
    out = set()
    for m in _ID_RE.finditer(text or ""):
        v = m.group(1).upper()
        if re.fullmatch(r"[FD]\d{3,4}", v):
            v = v[0] + "-" + v[1:]
        out.add(v)
    return out


def extract_facts(text, cwd=""):
    """Extract a conservative set of ``(kind, value)`` identifier pairs from `text`."""
    facts = set()
    cmds = set()
    for m in _CMD_RE.finditer(text or ""):
        c = " ".join(m.group(1).strip().lower().split())
        cmds.add(c)
        facts.add(("cmd", c))

    for p in _collapse_path_suffixes(extract_paths(text, cwd=cwd)):
        if p in cmds or any(c.endswith("/" + p) for c in cmds):
            continue
        facts.add(("path", p))

    for v in extract_ids(text):
        facts.add(("id", v))

    for m in _COMMIT_RE.finditer(text or ""):
        h = (m.group(1) or m.group(2) or "").lower()
        if re.search(r"[0-9]", h) and re.search(r"[a-f]", h):
            facts.add(("commit", h))

    for m in _BRANCH_RE.finditer(text or ""):
        b = m.group(1).strip().lower().rstrip(".")
        if b and b not in _BRANCH_STOPWORDS and b not in _DEFAULT_BRANCHES:
            facts.add(("branch", b))

    for m in _RATIO_RE.finditer(text or ""):
        a_str, b_str = m.group(1).split("/")
        a, b = int(a_str), int(b_str)
        if 0 <= a <= b <= 200 and b > 0:
            facts.add(("count", m.group(1)))

    for m in _NOUN_COUNT_RE.finditer(text or ""):
        noun = _normalize_count_noun(m.group(2))
        if len(noun) >= 3 and noun not in _COUNT_STOPWORDS and not noun.endswith("ly"):
            facts.add(("count", "%s %s" % (m.group(1), noun)))

    return facts


def _count_present(val, summary_lower):
    """True when a count fact ``val`` (ratio ``a/b``, ``key=val``, or ``N noun``) matches in ``summary_lower``."""
    if "/" in val:
        return re.search(r"(?<![A-Za-z0-9_/])%s(?![A-Za-z0-9_/])" % re.escape(val), summary_lower) is not None
    if "=" in val:
        key, rhs = val.split("=", 1)
        return re.search(
            r"(?<![A-Za-z0-9_])%s\s*[=:]\s*%s(?![A-Za-z0-9_.])" % (re.escape(key), re.escape(rhs)),
            summary_lower,
        ) is not None
    parts = val.split()
    if len(parts) == 2:
        num, noun = parts
        pieces = [re.escape(p) for p in noun.split("-") if p]
        if not pieces:
            return False
        noun_pat = r"[- ]?".join(pieces) + r"(?:es|s)?"
        num_pat = re.escape(num)
        return re.search(
            r"\b(?:%s)\b[^.\n]{0,25}(?<![A-Za-z0-9_./-])%s(?![A-Za-z0-9_.-])"
            r"|(?<![A-Za-z0-9_./-])%s(?![A-Za-z0-9_.-])[^.\n]{0,25}\b(?:%s)\b"
            % (noun_pat, num_pat, num_pat, noun_pat),
            summary_lower,
        ) is not None
    return False


def fact_present(kind, val, summary_facts, summary_paths, summary_lower, allow_stem=False):
    """True when ``(kind, val)`` is matched by the summary's extracted facts or normalized variants."""
    if (kind, val) in summary_facts:
        return True
    if kind == "path":
        base = val.rsplit("/", 1)[-1]
        if any(p == val or p.endswith("/" + base) or val.endswith("/" + p) for p in summary_paths):
            return True
        if allow_stem:
            stem = base.rsplit(".", 1)[0]
            if len(stem) >= 9 and re.search(r"(?<![A-Za-z0-9_])%s(?![A-Za-z0-9_])" % re.escape(stem), summary_lower):
                return True
    elif kind == "count":
        return _count_present(val, summary_lower)
    return False


def _message_haystack_text(msg):
    """Extract searchable text from a prompt message: content, reasoning, and tool_calls arguments."""
    if not isinstance(msg, dict):
        return ""
    parts = []
    content = msg.get("content")
    if isinstance(content, str):
        parts.append(content)
    elif isinstance(content, list):
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                txt = item.get("text")
                if isinstance(txt, str):
                    parts.append(txt)
    for key in ("reasoning_content", "reasoning"):
        val = msg.get(key)
        if isinstance(val, str) and val:
            parts.append(val)
    for tc in msg.get("tool_calls") or ():
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") or {}
        if isinstance(fn, dict):
            for fkey in ("name", "arguments"):
                fval = fn.get(fkey)
                if isinstance(fval, str) and fval:
                    parts.append(fval)
    return "\n".join(parts)


def _compaction_haystack(fixture, entry, entry_key=""):
    """Return the lazily-built lowercase prompt haystack for a compaction entry on `fixture`."""
    if not fixture or not entry:
        return ""
    cache = fixture.get("_compaction_haystack")
    if cache is None:
        cache = fixture["_compaction_haystack"] = {}
    key = entry_key or "%s/%s/%s/%s" % (
        entry.get("stream", ""),
        entry.get("epoch") or 0,
        entry.get("kind", "turn"),
        "-" if entry.get("turn") is None else entry.get("turn"),
    )
    if key not in cache:
        pool = fixture.get("messages") or []
        cache[key] = "\n".join(
            _message_haystack_text(pool[mid])
            for mid in (entry.get("messages") or ())
            if 0 <= mid < len(pool)
        ).lower()
    return cache[key]


def find_invented(content, entry, fixture, cwd="", entry_key=""):
    """Sorted list of paths and ids in `content` that do not appear in the compaction request's prompt messages."""
    if not fixture or not entry or not content:
        return []
    haystack = _compaction_haystack(fixture, entry, entry_key=entry_key)
    if not haystack:
        return []
    invented = []
    for p in sorted(extract_paths(content, cwd=cwd)):
        base = p.rsplit("/", 1)[-1]
        if p not in haystack and base not in haystack:
            invented.append(p)
    for ident in sorted(extract_ids(content)):
        low = ident.lower()
        if low not in haystack and low.replace("-", "") not in haystack:
            invented.append(ident)
    return invented


def score_compaction(case, content, checks, cwd="", entry_key=""):
    """Score retention of required facts and invented identifiers for one compaction response.

    Returns ``{"required": int, "found": int, "missing": [...], "invented": [...]}``.
    """
    facts = (checks.get("compaction") or {}).get("facts") or []
    fixture = case.get("fixture")
    entry = case["entry"]

    required = 0
    found = 0
    missing = []
    if facts:
        s_facts = extract_facts(content, cwd=cwd)
        s_paths = extract_paths(content, cwd=cwd)
        s_lower = (content or "").lower()
        for f in facts:
            weight = f.get("weight", 1)
            required += weight
            if fact_present(f["kind"], f["value"], s_facts, s_paths, s_lower, allow_stem=True):
                found += weight
            else:
                missing.append(f["value"])

    invented = find_invented(content, entry, fixture, cwd=cwd, entry_key=entry_key) if fixture else []
    return {"required": required, "found": found, "missing": missing, "invented": invented}
