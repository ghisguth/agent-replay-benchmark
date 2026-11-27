#!/usr/bin/env python3
"""Redaction rules and the PII rescan shared by every fixture builder.

Names, hosts and other personal strings are not in the repo. They come from a JSON file kept outside git
(default sources/redact.json): a list of [regex, replacement] pairs applied in order with re.sub. Only generic
rules live here. Every builder applies redact_obj to the fixture before it is written, then rescans the redacted
result with tools/pii_patterns.py (plus the --names file and the redact file's own regexes as forbidden patterns)
and fails before writing on any hit.

Used by tools/omp_fixture.py (the omp session path), tools/judge_fixture.py and tools/capture_fixture.py (the
proxy-capture path), so all of them share one rules file, one --names behaviour and one fail-on-hit rule.
"""
from __future__ import annotations

import json
import os
import re
import sys
from typing import Any, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pii_patterns

DEFAULT_REDACT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sources", "redact.json")

Rules = list[tuple["re.Pattern[str]", str]]

# Neutral home-directory user name. It is 16 characters and tokenizes like a typical `first.last` login in the Qwen
# tokenizer (also inside `/Users/<name>/...`), so redaction barely moves prompt token counts.
HOME_USER = "standard.analyst"

# A user segment that may start a home directory, and the same one excluded: a path that already names the
# neutral user is redacted, re-writing it would just churn the text.
_USER = r"[A-Za-z0-9_][A-Za-z0-9._-]*"
_NOT_NEUTRAL = r"(?!%s(?![A-Za-z0-9._-]))" % re.escape(HOME_USER)

# Home paths the PII rescan accepts as they are: the redacted home, and the two tilde forms the shipped prompts use as
# their own placeholders, omp's config directory and the `ssh://` docs' `~/path`.
HOME_PATH_ALLOWED = {"/Users/" + HOME_USER, "/home/" + HOME_USER, "/Users/...", "~/.omp", "~/path"}
_TILDE_KEPT = "|".join(re.escape(v[2:]) for v in sorted(HOME_PATH_ALLOWED) if v.startswith("~/"))

# Generic rules, applied after the file rules: any other home directory becomes /Users/<HOME_USER> — the macOS,
# Linux (`/home/...`) and tilde spellings of it all, so a fixture spells its home one way; the address in a
# co-author trailer (vendor tools add one to commit messages) becomes noreply@example.com. The tilde rule needs a
# non-word character before it: a `~` inside a word is a git revision (`HEAD~/src`), not a home directory; and it
# skips the rescan's allowlisted placeholders (`~/.omp`, `~/path`, as a whole first segment, as the rescan reads it).
BUILTIN_RULES: Rules = [
    (re.compile("/Users/" + _NOT_NEUTRAL + _USER), "/Users/" + HOME_USER),
    (re.compile("/home/" + _NOT_NEUTRAL + _USER), "/Users/" + HOME_USER),
    (re.compile(r"(?<![A-Za-z0-9_])~/(?!(?:%s)(?![A-Za-z0-9._-]))" % _TILDE_KEPT), "/Users/" + HOME_USER + "/"),
    (re.compile(r"(?i)(co-authored-by:[^<\n]*<)[^<>\s]+@[^<>\s]+(>)"), r"\1noreply@example.com\2"),
]


def load_rules(path: str) -> Rules:
    """Load [regex, replacement] pairs from a JSON file; raise with a clear message."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"redaction rules file not found: {path} (pass --redact FILE; keep it out of git)")
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"{path}: expected a JSON list of [regex, replacement] pairs")
    rules: Rules = []
    for i, pair in enumerate(data):
        if not (isinstance(pair, list) and len(pair) == 2 and all(isinstance(x, str) for x in pair)):
            raise ValueError(f"{path}: entry {i} is not a [regex, replacement] pair of strings")
        rules.append((re.compile(pair[0]), pair[1]))
    return rules


def redact_text(text: str, rules: Rules = ()) -> str:
    """Apply the given rules, then the built-in generic rules, to text."""
    for rx, repl in rules:
        text = rx.sub(repl, text)
    for rx, repl in BUILTIN_RULES:
        text = rx.sub(repl, text)
    return text


def redact_obj(obj: Any, rules: Rules = ()) -> Any:
    """Recursively redact strings (and dict keys) and drop 'syntax' keys from dicts."""
    if isinstance(obj, dict):
        return {
            redact_text(k, rules): redact_obj(v, rules)
            for k, v in obj.items()
            if k != "syntax"
        }
    if isinstance(obj, list):
        return [redact_obj(v, rules) for v in obj]
    if isinstance(obj, str):
        return redact_text(obj, rules)
    return obj


# --------------------------------------------------------------------------------------------- PII check

# Values of the repo scanner's patterns that are expected in a fixture (placeholders and code false positives).
ALLOWED_VALUES = {
    "pii:email": {"dev@example.com", "noreply@example.com", "n" + "@pytest.fixture"},  # the last is code, not mail
    "pii:ip": {"127.0.0.1", "0.0.0.0"},
    "id:home path": HOME_PATH_ALLOWED,
    # Case D: C# loop variables and prose about tokens, recipe words containing "mba" (checked by hand).
    "secret:assign": {"token = candidateTokens", "token: ExtractCandidateSatisfiers", "token: capers/drained",
                      "token: KeyHeadPhrase", "token: single-token"},
    "id:hostname": {"jambalaya", "chicken-jambalaya", "chicken-jambalaya-i", "SAMBAL", "cambala"},
}
INFO_ONLY = {"secret:hex40+"}  # git SHAs: counted, reported, not failed

# A home-relative path (`~/Code/repo`) is not in the scanner's pattern list, so the rescan looks for one itself:
# redaction rewrites those too, and one that survives is a home directory whose spelling the rules do not cover.
# The first segment is what is reported; `id:home path`'s allowed values apply to it as to any other hit.
TILDE_HOME = re.compile(r"(?<![A-Za-z0-9_])~/[A-Za-z0-9._-]+")


def iter_strings(obj: Any):
    """Yield every string (keys and values) in a JSON-like object."""
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield k
            yield from iter_strings(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from iter_strings(v)


def scan_pii(text_or_obj: Any, names: Optional[list[str]] = None, forbidden: Optional[list[str]] = None
             ) -> tuple[list[str], dict[str, int]]:
    """Scan with the repo scanner's patterns. Returns (issues, info counts).

    `names` are extra regexes reported as id:names (the scanner's --names format); `forbidden` are redact-file regexes.
    Both are fatal on any hit. Allowlisted values and INFO_ONLY patterns do not produce issues.
    """
    text = text_or_obj if isinstance(text_or_obj, str) else "\n".join(iter_strings(text_or_obj))
    pats = pii_patterns.patterns(list(names or []))
    for i, rx in enumerate(forbidden or []):  # one pattern each: redact-file regexes may carry inline (?i)
        pats[f"id:forbidden #{i}"] = rx
    counts, examples = pii_patterns.scan_text(text, pats)
    issues: list[str] = []
    info: dict[str, int] = {}
    for name in pats:
        if not counts[name]:
            continue
        if name in INFO_ONLY:
            info[name] = counts[name]
            continue
        allowed = ALLOWED_VALUES.get(name, set())
        bad = {v: n for v, n in examples[name].items() if v not in allowed}
        if bad:
            sample = [v for v, _ in sorted(bad.items(), key=lambda kv: -kv[1])[:3]]
            issues.append(f"{name}: {sum(bad.values())} hit(s) e.g. {sample}")
    tilde = sorted({m.group(0) for m in TILDE_HOME.finditer(text)} - ALLOWED_VALUES["id:home path"])
    if tilde:
        issues.append("id:home path: %d un-redacted home-relative path(s) e.g. %s" % (len(tilde), tilde[:3]))
    if re.search(r'"syntax"\s*:', text):
        issues.append("syntax field present")
    return issues, info
