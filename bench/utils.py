"""Parsing and error helpers shared across the benchmark."""

import collections
import contextlib
import gzip
import hashlib
import json
import os
import re
import subprocess
import sys
import zlib
from importlib import metadata

from . import paths

# Degenerate repetition thresholds (shared by transport reasoning measurement and content grading).
REPEAT_MIN_CHARS = 2000      # shorter texts are not checked with zlib
REPEAT_ZLIB_RATIO = 0.15     # compressed / raw size below this: mostly a repeated chunk (good answers: 0.41+)
REPEAT_LINE_COUNT = 8        # one line (>= 12 chars) occurring this often (good answers: 2 at most)
REPEAT_LINE_SHARE = 0.30     # ... and making up this share of the text


def measure_repetition(text):
    """Measure repetition in a long text: {"zlib_ratio", "top_line_count", "top_line_share"} when
    len(text) >= REPEAT_MIN_CHARS, else None."""
    if not text or len(text) < REPEAT_MIN_CHARS:
        return None
    raw = text.encode("utf-8")
    ratio = len(zlib.compress(raw, 6)) / len(raw)
    lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) >= 12]
    top, n = collections.Counter(lines).most_common(1)[0] if lines else ("", 0)
    share = n * len(top) / len(text)
    return {
        "zlib_ratio": round(ratio, 4),
        "top_line_count": n,
        "top_line_share": round(share, 4),
    }


def repetition_kind(rep, prefer_line=False):
    """Return ('line', count) or ('zlib', pct) when `rep` crosses the repetition thresholds, else None."""
    if not isinstance(rep, dict):
        return None
    ratio = rep.get("zlib_ratio")
    n = rep.get("top_line_count") or 0
    share = rep.get("top_line_share") or 0.0
    line_hit = n >= REPEAT_LINE_COUNT and share >= REPEAT_LINE_SHARE
    zlib_hit = ratio is not None and ratio < REPEAT_ZLIB_RATIO
    if prefer_line:
        if line_hit:
            return "line", n
        if zlib_hit:
            return "zlib", 100.0 * ratio
    else:
        if zlib_hit:
            return "zlib", 100.0 * ratio
        if line_hit:
            return "line", n
    return None


def repetition_reason(rep, prefix="text", prefer_line=False):
    """Reason string when `rep` crosses repetition thresholds, else None."""
    hit = repetition_kind(rep, prefer_line=prefer_line)
    if hit is None:
        return None
    kind, val = hit
    if kind == "zlib":
        return "%s is mostly repeated (compresses to %.1f%%)" % (prefix, val)
    return "%s repeats one line %d times" % (prefix, val)


class UserError(ValueError):
    """A problem the user can fix (a missing file, a bad combination of options): reported as one line on stderr,
    exit code 2; a traceback only with REPLAY_BENCH_DEBUG=1."""


# A validator returns a bool, a (bool, message) tuple, or (WARN, message) for an answer that is
# acceptable but not the ideal one (counted as a pass, listed in the anomaly report).
WARN = "WARN"

# Characters per token, where a token count has to be estimated from text: compaction length in grading, and the
# live "down" figure, the fallback "Out" and the runaway token cap in transport when a server reports no count.
CHARS_PER_TOKEN = 3.5

# How an error starts when the server refused a request's images as unsupported (transport.vision_refusal); the vision
# suite stops sending on it (cases/vision.refusal_stop).
VISION_REFUSAL = "vision not supported by server/model"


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


def degrade_stdio():
    """Make stdout and stderr replace what their encoding cannot represent (the box-drawing characters in a cp1252
    or ASCII console) instead of raising UnicodeEncodeError in the middle of a report."""
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(AttributeError, ValueError):  # not a TextIOWrapper (a StringIO), or detached
            stream.reconfigure(errors="replace")


def version_string():
    """`0.1.0` (the installed package's version, else pyproject.toml's), plus the short git commit in a checkout."""
    info = tool_info()
    return "%s (%s)" % (info["version"], info["git_commit"]) if info["git_commit"] else info["version"]


def content_text(content, sep="\n"):
    """The text of a message `content` field: a string as-is, a list of parts as their text parts joined by `sep`."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return sep.join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")
    return ""


def message_text(msg):
    """The text of a chat message whose content is a string or a list of parts."""
    return content_text((msg or {}).get("content"))


def add_new(seen, key):
    """Add `key` to the set `seen`; True when it was not in it yet."""
    if key in seen:
        return False
    seen.add(key)
    return True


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


# Suite names that were renamed: the header of an older state says the old one. "conv-3" (the recorded omp coding
# session) is now "coding"; both are the same suite and the same fixture, so states of either compare and resume.
SUITE_ALIASES = {"conv-3": "coding", "single": "smoke", "3": "coding", "4": "judge"}


def same_suite(a, b):
    """Whether two header suite names are the same suite (renames and the smoke/single pair included)."""
    return SUITE_ALIASES.get(a, a) == SUITE_ALIASES.get(b, b)


# Suites of generic cases that need no replay fixture (their key is also the run's mode).
CASE_SUITES = ("smoke", "sanity", "toolcall", "depth", "math", "reasoning", "canary", "vision")

# The same list the way a help string or a usage error says it: "smoke, sanity, toolcall and depth".
CASE_SUITES_TEXT = ", ".join(CASE_SUITES[:-1]) + (" and " if len(CASE_SUITES) > 1 else "") + CASE_SUITES[-1]


def is_case_suite(suite):
    """Whether `suite` names one of CASE_SUITES (a suite of generic validator-graded cases with no replay fixture,
    of an old name for one included): such a run takes no --fixture, no --reference and no --noise-floor, defaults to
    temperature 0, and takes the selection options presets.CASE_SUITE_FLAGS lists for it (none, except --max-context
    for depth)."""
    return any(same_suite(suite, name) for name in CASE_SUITES)


_SHA_CACHE = {}
STATE_GZ = ".jsonl.gz"


def is_state_name(name):
    """True for the file name of a state: plain `.jsonl`, or `.jsonl.gz` (read-only: shipped refs and samples)."""
    return name.endswith((".jsonl", STATE_GZ))


def state_stem(name):
    """The name of a state without its `.jsonl` or `.jsonl.gz`: `x.jsonl`, `x.jsonl.gz` and `x` are one state."""
    for ext in (STATE_GZ, ".jsonl"):
        if name.endswith(ext):
            return name[:-len(ext)]
    return name


def state_spellings(path):
    """The files a state named `path` can be stored as, the plain one first: `x`, `x.jsonl` and `x.jsonl.gz` are one
    name, and when both a plain and a gzipped file exist the plain one wins. `path` itself comes last (any other
    file name)."""
    stem = state_stem(path)
    return [stem + ".jsonl", stem + STATE_GZ, path]


def is_gz_twin(folder, name):
    """True when `name` is a gzipped state with a plain file of the same name beside it (the plain one counts)."""
    return name.endswith(STATE_GZ) and os.path.isfile(os.path.join(folder, name[:-len(".gz")]))


def state_name(path):
    """The file name of a state as plain JSONL (`x.jsonl` for `dir/x.jsonl.gz`): the name a state goes by in the checks
    sidecar, so gzipping a shipped run changes nothing there."""
    return state_stem(os.path.basename(path)) + ".jsonl"


def state_files(folder):
    """The state files directly inside `folder`, sorted by name: `.jsonl` and `.jsonl.gz` regular files, a gzipped
    one left out when a plain file of the same name stands beside it (one run, the plain one wins). [] for a folder
    that does not exist."""
    try:
        names = sorted(os.listdir(folder))
    except OSError:
        return []
    return [os.path.join(folder, n) for n in names
            if is_state_name(n) and os.path.isfile(os.path.join(folder, n)) and not is_gz_twin(folder, n)]


def open_state_text(path):
    """A state file opened for reading as UTF-8 text, a `.jsonl.gz` decompressed on the fly."""
    if path.endswith(STATE_GZ):
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, "r", encoding="utf-8")


def file_sha256(path):
    """The sha256 hex digest of a file, cached by (resolved path, mtime, size). For a `.jsonl.gz` state it is the
    digest of the decompressed content, so the sha256 a header records for a reference run is the same whether the
    file is stored plain or gzipped (any other file, a gzipped fixture included, is hashed as stored)."""
    try:
        ap = os.path.abspath(path)
        st = os.stat(ap)
        key = (ap, st.st_mtime_ns, st.st_size)
    except OSError:
        key = None
    if key and key in _SHA_CACHE:
        return _SHA_CACHE[key]
    h = hashlib.sha256()
    opener = gzip.open if path.endswith(STATE_GZ) else open
    with opener(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    digest = h.hexdigest()
    if key:
        _SHA_CACHE[key] = digest
    return digest
