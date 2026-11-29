"""Scrub a state file for sharing (`--export-state`) and shared host/PII helpers for `tools/add_ref.py`."""
from __future__ import annotations

import collections
import getpass
import hashlib
import json
import os
import re
import socket
import sys
from urllib.parse import urlparse

from bench import manifest, utils
from bench import state as state_mod
from bench.utils import UserError

LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
LOCAL_NAME_RX = re.compile(r"\b[A-Za-z0-9-]+\.(?:local|lan|home|localdomain)\b\.?")
PLACEHOLDER_RX = re.compile(r"^host-")

PATTERNS: dict[str, str] = {
    "secret:openai/anthropic key": r"\bsk-(?:ant-)?[A-Za-z0-9_-]{20,}",
    "secret:github token": r"\bgh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}",
    "secret:aws key": r"\bAKIA[0-9A-Z]{16}\b",
    "secret:slack": r"\bxox[abpr]-[A-Za-z0-9-]{10,}",
    "secret:google key": r"\bAIza[0-9A-Za-z_-]{35}\b",
    "secret:private key": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    "secret:jwt": r"\beyJ[A-Za-z0-9_-]{15,}\.eyJ[A-Za-z0-9_-]{15,}\.[A-Za-z0-9_-]{10,}",
    "secret:bearer": r"(?i)bearer\s+[A-Za-z0-9._-]{20,}",
    "secret:assign": (
        r'(?i)\b(?:api[_-]?key|secret|password|passwd|token|client_secret|connectionstring)'
        r'\b["\']?\s*[:=]\s*["\']?(?!\$|<|\{|null|none|true|false|"")[A-Za-z0-9/+_.=-]{12,}'
    ),
    "secret:conn string": r"(?i)(?:postgres|mysql|mongodb|redis|amqp)(?:\+\w+)?://[^\s\"']*:[^\s\"'@]+@",
    "secret:hex40+": r"\b[0-9a-f]{40,64}\b",
    "pii:email": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
    "pii:phone": r"(?<![\d.])\+?1?[ (-]?\d{3}[) -]\d{3}-\d{4}\b",
    "pii:ip": r"\b(?:\d{1,3}\.){3}\d{1,3}\b",
    "pii:ipv6 link": r"fe80::[0-9a-f:]+",
    "id:home path": (
        r"/Users/[A-Za-z0-9._-]+|/home/[A-Za-z0-9._-]+"
        r"|[A-Za-z]:(?:\\\\|\\|/)+[Uu]sers(?:\\\\|\\|/)+[A-Za-z0-9._-]+"  # Windows: \, \\ (as JSON text) or /
    ),
    "id:hostname": r"(?i)\b[a-z0-9-]*(?:macbook|mbp|mba|imac)[a-z0-9-]*(?:\.local)?\b",
}

SAFE_EXPORT_ALLOWED = {
    "secret:hex40+": lambda _v: True,
    "id:home path": lambda v: v == "/Users/standard.analyst",
    "id:hostname": lambda v: bool(PLACEHOLDER_RX.match(v)) or v.lower() == "macbook",
}

_SAFE_HOME = "/Users/standard.analyst"
_SAFE_USER = "standard.analyst"


def patterns(names: list[str] | None = None) -> dict[str, str]:
    """PATTERNS plus an 'id:names' entry when a list of name regexes is given."""
    p = dict(PATTERNS)
    if names:
        p["id:names"] = "(?i)(?:" + "|".join(names) + ")"
    return p


def scan_text(text: str, pats: dict[str, str]) -> tuple[collections.Counter, dict[str, collections.Counter]]:
    """Return (hit count per pattern name, matched value counts per pattern name)."""
    c: collections.Counter = collections.Counter()
    ex: dict[str, collections.Counter] = {}
    for name, rx in pats.items():
        for m in re.finditer(rx, text):
            v = m.group(0)
            c[name] += 1
            ex.setdefault(name, collections.Counter())[v[:60]] += 1
    return c, ex


def scan_lines(text: str, pats: dict[str, str] | None = None, allowed=None):
    """Return [(line_no, pattern_name, value)] for non-allowed pattern hits."""
    pats = PATTERNS if pats is None else pats
    allowed = SAFE_EXPORT_ALLOWED if allowed is None else allowed
    hits = []
    for line_no, line in enumerate(text.splitlines(), 1):
        for name, rx in pats.items():
            ok = allowed.get(name)
            for m in re.finditer(rx, line):
                val = m.group(0)
                if ok and ok(val):
                    continue
                hits.append((line_no, name, val[:60]))
    return hits


def header_hosts(text):
    """Host names of every run, resume and route record: endpoint, backend and argv URLs (a `--opt=URL` token
    included), lowercased, local names too (`collect_hosts` drops those)."""
    urls = []
    for line in text.splitlines():
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if not isinstance(rec, dict) or rec.get("type") not in ("run", "resume", "route"):
            continue
        urls += [rec.get("endpoint"), rec.get("backend")]
        for tok in rec.get("argv") or []:
            if isinstance(tok, str) and "://" in tok:
                urls.append(tok.partition("=")[2] if tok.startswith("--") and "=" in tok else tok)
    hosts = set()
    for u in urls:
        if not isinstance(u, str) or not u:
            continue
        try:
            h = urlparse(u if "://" in u else "//" + u).hostname
        except ValueError:
            continue
        if h:
            hosts.add(h.lower().rstrip("."))
    return hosts


def collect_hosts(text):
    """All non-local, non-placeholder host names found in the header or as .local/.lan/.home/.localdomain tokens."""
    hosts = header_hosts(text)
    hosts |= {m.group(0).rstrip(".").lower() for m in LOCAL_NAME_RX.finditer(text)}
    return {h for h in hosts if h not in LOCAL_HOSTS and not PLACEHOLDER_RX.match(h)}


def assign(host, aliases):
    """Placeholder of host; with a table (not None) a new host takes the next free host-<n> and is added to it."""
    if aliases is None:
        return "host-" + hashlib.sha1(host.encode()).hexdigest()[:8]
    if host not in aliases:
        used = set(aliases.values())
        n = 1
        while "host-%d" % n in used:
            n += 1
        aliases[host] = "host-%d" % n
    return aliases[host]


def scrub(text, aliases):
    """(scrubbed text, {host: placeholder}); aliases (a dict, or None) gets new hosts added."""
    found = {}
    for host in sorted(collect_hosts(text), key=len, reverse=True):
        placeholder = assign(host, aliases)
        rx = re.compile(r"(?<![A-Za-z0-9.-])" + re.escape(host) + r"\.?(?![A-Za-z0-9-])", re.I)
        text, n = rx.subn(placeholder, text)
        if n:
            found[host] = placeholder
    return text, found


def path_options(parser):
    """The option strings of `parser` that take a file path: the metavar names FILE (`FILE`, `NAME|FILE`).
    `--export-state` and `--leaderboard` name a state (NAME) and return before any state is written, so they never
    appear in a recorded argv."""
    actions = parser._actions  # noqa: SLF001 argparse has no public list of a parser's actions (bench/resume.py too)
    return tuple(s for a in actions if "FILE" in (a.metavar or "").split("|") for s in a.option_strings)


def _is_path_option(tok, options):
    """True when `tok` spells a path option: exactly (`-o`, `--html`), or as a `--` abbreviation argparse resolves
    (`--state-f`), before any `=`. The rule is structural, like `state.api_key_spelling`."""
    name = tok.partition("=")[0]
    if name in options:
        return True
    return name.startswith("--") and len(name) > 2 and any(o.startswith(name) for o in options)


def _basename(value):
    """The last component of a POSIX or Windows path."""
    return re.split(r"[\\/]", value)[-1]


def _scrub_argv(argv, options):
    """Sanitize argv and cut the values of the path options `options` to basenames. Returns (new_argv, changes)."""
    if not isinstance(argv, list):
        return argv, 0
    cleaned = state_mod.sanitize_argv(argv)
    out = []
    skip_path = False
    for tok in cleaned:
        if skip_path:
            out.append(_basename(tok) if isinstance(tok, str) else tok)
            skip_path = False
        elif isinstance(tok, str) and tok.startswith("-") and _is_path_option(tok, options):
            flag, eq, val = tok.partition("=")
            if eq:
                out.append("%s=%s" % (flag, _basename(val)))
            else:
                out.append(tok)
                skip_path = True
        else:
            out.append(tok)
    changes = sum(1 for a, b in zip(argv, out) if a != b) + abs(len(argv) - len(out))
    return out, changes


def _clean_device_str(val, tokens):
    """Strip hostname or username tokens from a device string."""
    if not isinstance(val, str) or not val:
        return val, 0
    new_val = val
    removed = 0
    for tok in sorted(tokens, key=len, reverse=True):
        if not tok or len(tok) < 3:
            continue
        rx = re.compile(r"(?i)\b" + re.escape(tok) + r"\b")
        new_val, n = rx.subn("", new_val)
        removed += n
    if removed:
        new_val = re.sub(r"\(\s*\)|\[\s*\]", "", new_val)
        new_val = re.sub(r"\s{2,}", " ", new_val).strip(" -_,;:/")
    return new_val, removed


def _clean_device_value(val, tokens):
    """Strip hostname or username tokens from a device string or dict."""
    if isinstance(val, str):
        return _clean_device_str(val, tokens)
    if isinstance(val, dict):
        out = dict(val)
        total = 0
        for k, v in val.items():
            if isinstance(v, str):
                cleaned, n = _clean_device_str(v, tokens)
                if n:
                    out[k] = cleaned
                    total += n
        return out, total
    return val, 0


def _home_forms(home):
    """The spellings of a home directory in JSON text: as given, JSON-escaped (`C:\\Users\\x` is stored doubled) and,
    for a drive-letter home, with forward slashes; those are matched without regard to case."""
    forms = [home, json.dumps(home)[1:-1]]
    drive = bool(re.match(r"[A-Za-z]:[\\/]", home))
    if drive:
        forms.append(home.replace("\\", "/"))
    return sorted(set(forms), key=len, reverse=True), drive


def _scrub_home_and_user(text, home, user):
    """Replace current user's home directory and login name with placeholders. Returns (text, count)."""
    count = 0
    if home and home not in ("/", _SAFE_HOME):
        forms, drive = _home_forms(home)
        for form in forms:
            text, n = re.compile(re.escape(form), re.I if drive else 0).subn(_SAFE_HOME, text)
            count += n
    if user and len(user) >= 3 and user.lower() not in (_SAFE_USER, "root", "user"):
        rx = re.compile(r"\b" + re.escape(user) + r"\b")
        text, n = rx.subn(_SAFE_USER, text)
        count += n
    return text, count


def _scrub_argv_field(rec, options, counts):
    """Scrub the argv of a run or resume record in place, counting the changes."""
    if "argv" in rec:
        rec["argv"], n = _scrub_argv(rec["argv"], options)
        if n:
            counts["argv"] = counts.get("argv", 0) + n


def _scrub_header(rec, device_tokens, counts, *, options, no_device, no_answers):
    """Scrub argv, device/client_device, and mark answers: false on a run header."""
    _scrub_argv_field(rec, options, counts)
    if no_device:
        dropped = sum(1 for k in ("device", "client_device") if rec.pop(k, None) is not None)
        if dropped:
            counts["device"] = counts.get("device", 0) + dropped
    else:
        for k in ("device", "client_device"):
            if k in rec and rec[k] is not None:
                cleaned, n = _clean_device_value(rec[k], device_tokens)
                if n:
                    rec[k] = cleaned or None
                    counts["device"] = counts.get("device", 0) + n
    if no_answers:
        rec["answers"] = False


def _scrub_records(text, device_tokens, counts, *, options, no_device, no_answers):
    """Parse JSONL lines and scrub run headers, resume records and (with no_answers) result records."""
    records = []
    for raw in text.splitlines():
        if not raw.strip():
            continue
        try:
            rec = json.loads(raw)
        except ValueError:
            records.append(raw)
            continue
        if isinstance(rec, dict) and rec.get("type") == "run":
            _scrub_header(rec, device_tokens, counts, options=options, no_device=no_device, no_answers=no_answers)
        elif isinstance(rec, dict) and rec.get("type") == "resume":
            _scrub_argv_field(rec, options, counts)
        elif isinstance(rec, dict) and rec.get("type") == "result" and no_answers:
            dropped = sum(1 for k in ("content", "tool_calls", "text", "reasoning") if k in rec)
            for k in ("content", "tool_calls", "text", "reasoning"):
                rec.pop(k, None)
            if dropped:
                counts["answers"] = counts.get("answers", 0) + 1
        records.append(rec)
    return "\n".join(json.dumps(r) if isinstance(r, dict) else r for r in records) + "\n"


def _stamp_exported(serialized, scrubbed_kinds):
    """Add the `exported` metadata block to every run header in `serialized`."""
    exported_meta = {
        "at": state_mod.now_iso(),
        "by": "replay-bench %s" % utils.tool_info()["version"],
        "scrubbed": scrubbed_kinds,
    }
    final_lines = []
    for raw in serialized.splitlines():
        try:
            rec = json.loads(raw)
        except ValueError:
            final_lines.append(raw)
            continue
        if isinstance(rec, dict) and rec.get("type") == "run":
            rec["exported"] = exported_meta
            final_lines.append(json.dumps(rec))
        else:
            final_lines.append(raw)
    return "\n".join(final_lines) + "\n"


def _require_state(text, source):
    """A UserError unless the first non-empty line of `text` is a run header (a run manifest gets its own message)."""
    first = next((ln for ln in text.splitlines() if ln.strip()), "")
    try:
        head = json.loads(first)
    except ValueError:
        head = None
    kind = head.get("type") if isinstance(head, dict) else None
    if kind == manifest.MANIFEST_TYPE:
        raise UserError("%s is a run manifest, not a state file: export each state file it lists" % source)
    if kind != "run":
        raise UserError("%s is not a state file (its first line is not a run header)" % source)


def export_state_text(text, *, path_options, source="the input", no_device=False, no_answers=False, home=None,
                      user=None, hostname=None):
    """Scrub a JSONL state file's text for sharing. Returns (exported_text, counts, findings). `path_options` are
    the options whose values are cut to a basename (see `path_options`); a text that is not a state is refused."""
    _require_state(text, source)
    if home is None:
        home = os.path.expanduser("~")
    if user is None:
        try:
            user = getpass.getuser()
        except (OSError, KeyError):
            user = ""
    if hostname is None:
        hostname = socket.gethostname()

    device_tokens = collect_hosts(text)
    if hostname:
        device_tokens |= {hostname, hostname.split(".", 1)[0]}
    if user:
        device_tokens.add(user)

    counts = collections.OrderedDict()
    serialized = _scrub_records(text, device_tokens, counts, options=path_options, no_device=no_device,
                                no_answers=no_answers)

    serialized, found_hosts = scrub(serialized, None)
    if found_hosts:
        counts["hosts"] = len(found_hosts)

    serialized, home_count = _scrub_home_and_user(serialized, home, user)
    if home_count:
        counts["home"] = home_count

    scrubbed_kinds = [kind for kind in ("hosts", "argv", "device", "home") if counts.get(kind)]
    if no_answers:
        scrubbed_kinds.append("no-answers")

    out_text = _stamp_exported(serialized, scrubbed_kinds)
    return out_text, counts, scan_lines(out_text)


def default_export_path(src_path):
    """Default output path in the current directory: <stem>.shared.jsonl."""
    base = os.path.basename(src_path)
    stem = base[:-len(".jsonl")] if base.endswith(".jsonl") else os.path.splitext(base)[0]
    return stem + ".shared.jsonl"


def export_state_file(src_path, out_path=None, *, path_options, no_device=False, no_answers=False):
    """Read `src_path`, scrub it, write to `out_path` (or stdout for `-`), and print a summary to stderr."""
    target = default_export_path(src_path) if out_path is None else out_path
    if target != "-" and os.path.realpath(target) == os.path.realpath(src_path):
        raise UserError("refusing to overwrite source state file: %s" % src_path)
    try:
        with open(src_path, encoding="utf-8") as f:
            text = f.read()
    except OSError as e:
        raise UserError("cannot read state file %s: %s" % (src_path, e.strerror or e))

    out_text, counts, findings = export_state_text(
        text, path_options=path_options, source=src_path, no_device=no_device, no_answers=no_answers)
    if target == "-":
        sys.stdout.write(out_text)
    else:
        parent = os.path.dirname(os.path.abspath(target))
        try:
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(target, "w", encoding="utf-8") as f:
                f.write(out_text)
        except OSError as e:
            raise UserError("cannot write exported state %s: %s" % (target, e.strerror or e))

    summary_parts = ["%s: %d" % (k, v) for k, v in counts.items()]
    summary = ", ".join(summary_parts) if summary_parts else "nothing to scrub"
    dest_label = "stdout" if target == "-" else target
    print("exported %s -> %s (%s)" % (src_path, dest_label, summary), file=sys.stderr)
    for line_no, name, val in findings:
        print("warning: line %d: %s %r" % (line_no, name, val), file=sys.stderr)
    if findings:
        print("%d findings: review before sharing" % len(findings), file=sys.stderr)
    else:
        print("no findings", file=sys.stderr)
    return target
