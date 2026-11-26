"""Parsing and error helpers shared across the benchmark."""

import json
import os
import re
import subprocess
from importlib import metadata

from . import paths


class UserError(ValueError):
    """A problem the user can fix (a missing file, a bad combination of options): reported as one line on stderr,
    exit code 2; a traceback only with REPLAY_BENCH_DEBUG=1."""


# A validator returns a bool, a (bool, message) tuple, or (WARN, message) for an answer that is
# acceptable but not the ideal one (counted as a pass, listed in the anomaly report).
WARN = "WARN"

# Characters per token, where a token count has to be estimated from text: compaction length in grading, and the
# live "down" figure, the fallback "Out" and the runaway token cap in transport when a server reports no count.
CHARS_PER_TOKEN = 3.5


def verdict(result):
    """Normalize a validator result to (status, message), status being PASS, WARN or FAIL."""
    ok, msg = result if isinstance(result, tuple) else (result, "")
    if ok == WARN:
        return WARN, msg
    return ("PASS", "") if ok else ("FAIL", msg or "Logic Failed")


def safe_json(txt):
    try:
        return json.loads(txt)
    except Exception:
        return None


def strip_code_fence(text):
    trimmed = text.strip()
    first_brace = trimmed.find('{')
    first_bracket = trimmed.find('[')

    if first_brace < 0 and first_bracket < 0:
        return text

    if first_brace >= 0 and (first_bracket < 0 or first_brace < first_bracket):
        last_brace = trimmed.rfind('}')
        if last_brace > first_brace:
            return trimmed[first_brace:last_brace + 1]
    elif first_bracket >= 0:
        last_bracket = trimmed.rfind(']')
        if last_bracket > first_bracket:
            return trimmed[first_bracket:last_bracket + 1]

    return text


def git_commit(repo=None):
    """Short commit of this checkout, or None when git is absent or not a checkout."""
    try:
        out = subprocess.run(["git", "-C", repo or paths.ROOT, "rev-parse", "--short", "HEAD"], capture_output=True,
                             text=True, timeout=2)
        return out.stdout.strip() or None if out.returncode == 0 else None
    except Exception:  # noqa: BLE001 the commit is a label: no failure of git may break a run or its header
        return None


def tool_info():
    """Return {"name", "version", "git_commit"} identifying this tool."""
    version = None
    try:
        version = metadata.version("agent-replay-benchmark")
    except metadata.PackageNotFoundError:
        pass
    checkout = paths.is_checkout()
    if version is None or checkout:
        try:
            with open(os.path.join(paths.ROOT, "pyproject.toml"), encoding="utf-8") as f:
                m = re.search(r'^version\s*=\s*"([^"]+)"', f.read(), re.M)
            version = (m.group(1) if m else None) or version
        except OSError:
            pass
    commit = git_commit(paths.ROOT) if checkout else None
    return {"name": "replay-bench", "version": version or "unknown", "git_commit": commit}


def version_string():
    """`0.1.0` (the installed package's version, else pyproject.toml's), plus the short git commit in a checkout."""
    info = tool_info()
    return "%s (%s)" % (info["version"], info["git_commit"]) if info["git_commit"] else info["version"]


def message_text(msg):
    """The text of a chat message whose content is a string or a list of parts."""
    c = (msg or {}).get("content")
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "\n".join(p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") == "text")
    return ""


def normalize_path(path):
    """Normalize a file path for comparison: strip :N-M line-range suffix and whitespace."""
    if not path or not isinstance(path, str):
        return ""
    return re.sub(r":\d+(?:-\d+)?$", "", path.strip())


def normalize_target_path(path, cwd=""):
    """Normalize a target path: strip line ranges, leading cwd, leading './', and trailing '/'."""
    p = normalize_path(path)
    if not p:
        return ""
    if cwd:
        c = cwd.rstrip("/")
        if p == c:
            return "."
        if p.startswith(c + "/"):
            p = p[len(c) + 1:]
    while p.startswith("./"):
        p = p[2:]
    if p != "/":
        p = p.rstrip("/")
    return p or "."
