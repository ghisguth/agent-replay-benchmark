"""Replay cases (--suite coding, judge): recorded agent requests from a fixture, sent one by one.

The fixture (``fixtures/conv-3.json.gz``, built by tools/omp_fixture.py) holds a pool of chat messages and a
chronological list of requests (main agent turns, subagent turns, compaction calls). A case only points at its
fixture entry; the request body is built right before it is sent (``build_payload``) and dropped afterwards, so a
run never holds 470 prompts of up to ~240k tokens in memory.
"""

import gzip
import json
import os
import re
import sys
import zlib

from .. import paths
from ..utils import UserError, file_sha256

DEFAULT_FIXTURES = {"coding": "conv-3.json.gz", "judge": "judge.json.gz"}  # file names in paths.FIXTURES_DIR

# What reading or reading into a fixture raises when it is broken: a file that is not there or not gzip (OSError,
# EOFError, zlib.error), not JSON (ValueError), or JSON of another shape (KeyError, TypeError, AttributeError).
FIXTURE_ERRORS = (OSError, EOFError, zlib.error, ValueError, KeyError, TypeError, AttributeError)

# The file-name suffixes a fixture can have (longest first, so a name is stripped once).
FIXTURE_SUFFIXES = (".json.gz", ".json")


def default_fixture(suite):
    """The shipped fixture of a replay suite (under paths.FIXTURES_DIR, read at call time), or None."""
    name = DEFAULT_FIXTURES.get(suite)
    return os.path.join(paths.FIXTURES_DIR, name) if name else None


def fixture_stem(name):
    """The file name of a fixture without its suffix: ``conv-3.json.gz`` -> ``conv-3``."""
    base = os.path.basename(str(name or ""))
    for suffix in FIXTURE_SUFFIXES:
        if base.endswith(suffix):
            return base[:-len(suffix)]
    return base


def is_fixture_file(name):
    """Whether a file in the fixtures folder is a fixture: a `.json` / `.json.gz` file that is not a sidecar
    (``conv-3.checks.json`` belongs to the fixture of the same stem)."""
    base = str(name)
    return not base.endswith(".checks.json") and any(base.endswith(suffix) for suffix in FIXTURE_SUFFIXES)


def shipped_fixtures(directory=None):
    """The names (file names without suffix) of the fixtures shipped under `directory` (paths.FIXTURES_DIR, read at
    call time): the default fixtures of the replay suites first, then any other fixture file, in name order."""
    out = []

    def add(file_name):
        stem = fixture_stem(file_name)
        if stem and stem not in out and os.path.isfile(os.path.join(directory, file_name)):
            out.append(stem)

    directory = directory or paths.FIXTURES_DIR
    for file_name in DEFAULT_FIXTURES.values():
        add(file_name)
    try:
        entries = sorted(os.listdir(directory))
    except OSError:
        entries = []
    for file_name in entries:
        if is_fixture_file(file_name):
            add(file_name)
    return out


def shipped_fixture_path(name, directory=None):
    """The shipped fixture file of a bare name (``conv-3`` -> ``fixtures/conv-3.json.gz``), or None."""
    directory = directory or paths.FIXTURES_DIR
    for suffix in FIXTURE_SUFFIXES:
        path = os.path.join(directory, name + suffix)
        if os.path.isfile(path):
            return path
    return None


def resolve_fixture_arg(arg):
    """`--fixture` as given, resolved to the file to read, so a fixture is addressed by name as well as by path.

    None stays None. An existing file is used as given, and so is anything that reads as a path: one with a folder
    in it, or a `name.json` / `name.json.gz` that is not a shipped fixture's (a fixture you built, found where you
    gave it). A name whose stem is a shipped fixture is that fixture, with or without the suffix: `conv-3`,
    `conv-3.json.gz` and `fixtures/conv-3.json.gz` all name the shipped one. A name of nothing raises a UserError
    saying what is shipped and how a path is written.
    """
    if arg is None:
        return None
    text = str(arg)
    expanded = os.path.expanduser(text)
    for candidate in (text, expanded):
        if os.path.isfile(candidate):
            return candidate
    if os.sep in text or "/" in text:
        return expanded
    path = shipped_fixture_path(fixture_stem(expanded))
    if path:
        return path
    if fixture_stem(expanded) == os.path.basename(expanded):  # a bare word: a fixture name, and there is none
        raise UserError("unknown fixture %r: no shipped fixture of that name (shipped: %s). A fixture outside "
                        "fixtures/ is given by its path, e.g. --fixture my/fixture.json.gz"
                        % (text, ", ".join(shipped_fixtures()) or "none"))
    return expanded


def _stream_counts(fixture):
    """{stream label: requests} of a fixture, from its counts when they are there, else from its entries."""
    counts = fixture.get("counts")
    if isinstance(counts, dict) and isinstance(counts.get("streams"), dict):
        return {str(k): int(v or 0) for k, v in counts["streams"].items()}
    out = {}
    for e in fixture.get("turns") or []:
        out[str(e.get("stream"))] = out.get(str(e.get("stream")), 0) + 1
    return out


def _fixture_summary(fixture):
    """One line on what a fixture holds, for `--list-fixtures` when it carries no description of its own:
    ``main 298, 2 subagents 172, 1 compaction``."""
    streams = _stream_counts(fixture)
    counts = fixture.get("counts") if isinstance(fixture.get("counts"), dict) else {}
    sub_names = [n for n in streams if n != "main"]
    sub_n = sum(streams[n] for n in sub_names)
    compactions = counts.get("compactions", sum(1 for e in fixture.get("turns") or [] if e.get("kind") == "compaction"))
    parts = ["main %d" % streams.get("main", 0)]
    if sub_names:
        parts.append("%d subagent%s %d" % (len(sub_names), "s" if len(sub_names) > 1 else "", sub_n))
    if compactions:
        parts.append("%d compaction%s" % (compactions, "s" if compactions > 1 else ""))
    return ", ".join(parts)


def fixture_meta(path):
    """What a fixture is and how big it is, for `--list-fixtures` and anything else that lists them.

    `name` is the file name without its suffix; `title`, `description`, `agent` and `language` come from the fixture
    and are None for a fixture built without those keys (they are optional, and every shipped fixture is). The rest
    is derived: `model` and `recorded_model` are the model the session was recorded on (`recorded_model` is the
    fixture's own key, `model` falls back to what the entries asked for), `requests` is the number of replayed
    requests, `max_prompt` the largest recorded prompt, `streams` how many streams it holds.
    """
    fixture = load_fixture(path) if isinstance(path, str) else path
    counts = fixture.get("counts") if isinstance(fixture.get("counts"), dict) else {}
    entries = fixture.get("turns") or []
    model = fixture.get("model")
    recorded_model = model
    if not model:
        for e in entries:
            model = (e.get("params") or {}).get("model") or None
            if model:
                break
    requests = counts.get("turns")
    compactions = counts.get("compactions")
    if isinstance(requests, int) and isinstance(compactions, int):
        requests += compactions
    else:
        requests = len(entries)
    max_prompt = max([recorded_prompt_tokens(e) for e in entries] or [0])
    streams = len(fixture.get("streams") or _stream_counts(fixture))
    return {
        "name": fixture_stem(path) if isinstance(path, str) else "",
        "title": fixture.get("title"),
        "description": fixture.get("description"),
        "agent": fixture.get("agent"),
        "language": fixture.get("language"),
        "model": model,
        "recorded_model": recorded_model,
        "requests": requests,
        "max_prompt": max_prompt,
        "streams": streams,
        "summary": _fixture_summary(fixture),
    }


def fixture_rows(directory=None):
    """fixture_meta of every fixture in `directory` (paths.FIXTURES_DIR). An unreadable one is skipped, with one
    line on stderr saying so: `--fixture NAME` reports the read error of a single fixture, so a listing that quietly
    left one out would hide a fixture that is there but broken."""
    rows = []
    for name in shipped_fixtures(directory):
        path = shipped_fixture_path(name, directory)
        try:
            rows.append(fixture_meta(path))
        except FIXTURE_ERRORS as e:
            print("%s: %s: skipped (%s)" % (name, path, e), file=sys.stderr)
    return rows


def fixtures_table(rows=None):
    """The `--list-fixtures` table: one row per fixture (name, its description or the derived summary, requests, the
    largest prompt, streams, the model it was recorded on) plus the `agent` and `language` columns when any fixture
    carries them. `rows`: fixture_meta dicts (default: the shipped fixtures)."""
    rows = list(rows) if rows is not None else fixture_rows()
    if not rows:
        return ""

    def kfmt(n):
        return "%.1fk" % (n / 1024) if n and n >= 1024 else str(n or 0)

    headers = ["name", "description", "requests", "max prompt", "streams", "recorded model"]
    cells = [[m["name"], m["description"] or m["summary"], str(m["requests"]), kfmt(m["max_prompt"]),
              str(m["streams"]), m["model"] or "-"] for m in rows]
    for key in ("agent", "language"):
        if any(m[key] for m in rows):
            headers.append(key)
            for row, m in zip(cells, rows):
                row.append(m[key] or "-")
    widths = [max(len(str(x)) for x in col) for col in zip(headers, *cells)]
    draw = lambda parts: "  " + "  ".join(str(p).ljust(w) for p, w in zip(parts, widths))
    return "\n".join([draw(headers)] + [draw(row) for row in cells])

# Runaway cutoffs for replay cases (the recorded run allowed 32768 completion tokens).
MAX_GEN_TOKENS = 32768
MAX_GEN_SECONDS = 1800

# Tokens kept free for the answer when deciding whether a prompt fits the target's context.
SKIP_RESERVE = 4096


_warned_fixture_sha = set()


def checks_path(fixture_path):
    """The sidecar of a fixture file: ``conv-3.json.gz`` -> ``conv-3.checks.json`` in the same folder."""
    return os.path.join(os.path.dirname(str(fixture_path)), fixture_stem(fixture_path) + ".checks.json")


def load_checks(fixture_path):
    """The fixture's expectations from its .checks.json sidecar ({} when there is none)."""
    try:
        with open(checks_path(fixture_path), "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return {}


def load_fixture(path):
    """The fixture dict from a .json or .json.gz file, with its sidecar under the `checks` key.

    Only `turns` and `messages` are required; everything else a fixture may carry (`counts`, `suite`, `case`,
    `model`, `provider`, `session_id`, the optional `title`, `description`, `agent` and `language`) is read where it
    is used and skipped when absent.
    """
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rb") as f:
        fixture = json.loads(f.read().decode("utf-8"))
    checks = load_checks(path)
    if checks:
        expected_sha = checks.get("fixture_sha256")
        if expected_sha:
            actual_sha = file_sha256(path)
            if expected_sha != actual_sha:
                cpath = checks_path(path)
                if cpath not in _warned_fixture_sha:
                    _warned_fixture_sha.add(cpath)
                    print(f"warning: {os.path.basename(cpath)}: fixture sha256 mismatch ({expected_sha[:8]} vs {actual_sha[:8]}); ignoring accepted steps", file=sys.stderr)
                checks.pop("accepted", None)
                checks.pop("accepted_targets", None)
                checks.pop("accepted_ref_files", None)
        fixture["checks"] = checks
    return fixture


def recorded_prompt_tokens(entry):
    """The original (pre-redaction) prompt token count when the fixture has it, else the re-counted one."""
    v = entry.get("recorded_prompt_tokens")
    return v if v is not None else entry.get("prompt_tokens", 0)


def recorded_tool_names(entry):
    """Names of the tools the recorded answer called, in order."""
    calls = (entry.get("recorded_answer") or {}).get("tool_calls") or []
    return [(c.get("function") or {}).get("name", "") for c in calls]


def case_id(pos, entry):
    """Stable, sortable id: position in the full chronological list, then the label (R001_main_e0_t000)."""
    label = re.sub(r"[^A-Za-z0-9]+", "_", str(entry["label"])).strip("_")
    if entry["kind"] == "compaction":
        return "R%03d_%s" % (pos, label)
    return "R%03d_%s_t%03d" % (pos, label, entry.get("turn") or 0)


def _case_type(entry):
    if entry["kind"] == "compaction":
        return "Replay compaction"
    return "Replay main" if entry["stream"] == "main" else "Replay subagent"


def limit_entries(entries, max_context):
    """Apply --max-context to [(pos, entry)]: drop compactions and main epochs >= 1, and end every stream at its
    first turn that does not fit a server whose context is exactly the limit (recorded prompt tokens + SKIP_RESERVE >
    limit, the same rule as skip_reason). None keeps everything."""
    if max_context is None:
        return list(entries)
    out, ended = [], set()
    for pos, e in entries:
        if e["kind"] == "compaction" or (e["stream"] == "main" and (e.get("epoch") or 0) >= 1):
            continue
        key = e["label"]
        if key in ended:
            continue
        if recorded_prompt_tokens(e) + SKIP_RESERVE > max_context:
            ended.add(key)
            continue
        out.append((pos, e))
    return out


def select_entries(fixture, max_context=None, no_subagents=False, turns=None):
    """The fixture entries to replay as [(position in the full list, entry)], in chronological order.

    Order of the filters: --no-subagents, --max-context, --turns A-B (1-based, inclusive, over what is left).
    """
    entries = list(enumerate(fixture["turns"], 1))
    if no_subagents:
        entries = [(p, e) for p, e in entries if e["stream"] == "main"]
    entries = limit_entries(entries, max_context)
    if turns:
        entries = entries[turns[0] - 1:turns[1]]
    return entries


def make_case(fixture, pos, entry):
    """A case dict that points at its fixture entry (no messages are copied or built)."""
    return {
        "id": case_id(pos, entry),
        "type": _case_type(entry),
        "fixture": fixture,
        "entry": entry,
        "stream": entry["stream"],
        "kind": entry["kind"],
        "epoch": entry.get("epoch"),
        "turn": entry.get("turn"),
        "recorded_prompt_tokens": recorded_prompt_tokens(entry),
        "recorded_output_tokens": entry.get("recorded_output_tokens"),
        "recorded_tools": recorded_tool_names(entry),
        "max_gen_tokens": MAX_GEN_TOKENS,
        "max_gen_seconds": MAX_GEN_SECONDS,
    }


def build_payload(case, model_name, reasoning_effort=None, temperature=None, thinking=None, seed=None):
    """The request body of a replay case: the recorded params and messages, model swapped for the target's.

    Nothing is added to what omp sent (no max_tokens); reasoning_effort, temperature and seed only when given.
    thinking (True/False) sets enable_thinking in a copy of the recorded chat_template_kwargs.
    """
    entry = case["entry"]
    pool = case["fixture"]["messages"]
    payload = dict(entry["params"])
    payload["model"] = model_name
    payload["messages"] = [pool[i] for i in entry["messages"]]
    if entry.get("tools") is not None:
        payload["tools"] = entry["tools"]
    if reasoning_effort is not None:
        payload["reasoning_effort"] = reasoning_effort
    if thinking is not None:
        payload["chat_template_kwargs"] = dict(payload.get("chat_template_kwargs") or {}, enable_thinking=thinking)
    if temperature is not None:
        payload["temperature"] = temperature
    if seed is not None:
        payload["seed"] = seed
    return payload


def need_tokens(case):
    """The prompt token count of a case, known before it is sent: the fixture's count for a replay case, the
    generation estimate (`prompt_tokens_est`, see cases/depth.py) for a generated one, 0 when nothing is known."""
    if case.get("fixture") is not None:
        return case["entry"].get("prompt_tokens") or case["recorded_prompt_tokens"]
    return case.get("prompt_tokens_est") or 0


def skip_reason(case, target, limit=None):
    """A SKIP reason when the prompt cannot fit the target's known context window, else None.

    A generated case (no fixture) carries an estimate instead of a count, which the message marks `~`, and takes
    `limit` (--max-context, in tokens): a generated size above the limit is skipped the way a turn that does not fit
    the server's context is."""
    n_ctx = target.get("n_ctx")
    need = need_tokens(case)
    if case.get("fixture") is None:
        if not need:
            return None  # smoke, sanity, toolcall: no size known beforehand, so never skipped
        mark = "~"
    else:
        mark = ""
    if n_ctx is not None and need + SKIP_RESERVE > n_ctx:
        return "prompt %s%d + %d reserve > ctx %d" % (mark, need, SKIP_RESERVE, n_ctx)
    if mark and limit is not None and need + SKIP_RESERVE > limit:
        return "prompt ~%d + %d reserve > --max-context %d" % (need, SKIP_RESERVE, limit)
    return None


def summary_line(selected):
    """One line describing a selection: entries per stream kind and the largest prompt."""
    n = {"main": 0, "subagent": 0, "compaction": 0}
    for _, e in selected:
        n["compaction" if e["kind"] == "compaction" else "main" if e["stream"] == "main" else "subagent"] += 1
    top = max((recorded_prompt_tokens(e) for _, e in selected), default=0)
    return "%d entries (main %d, subagent %d, compaction %d), max prompt %d tokens (%.1fk)" % (
        len(selected), n["main"], n["subagent"], n["compaction"], top, top / 1024)


def dry_run_table(selected):
    """--dry-run as a report Table (id, stream, kind, epoch, prompt tokens, recorded tools)."""
    from ..report import Table
    rows = [[case_id(pos, e), e["label"], e["kind"], str(e.get("epoch")), str(recorded_prompt_tokens(e)),
             ",".join(recorded_tool_names(e)) or "-"] for pos, e in selected]
    return Table(["id", "stream", "kind", "epoch", "prompt", "recorded tools"], rows,
                 aligns=["l", "l", "l", "l", "r", "l"])
