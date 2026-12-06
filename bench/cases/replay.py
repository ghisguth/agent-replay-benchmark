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

from .. import paths, report, transport
from ..prompt_format import prompt_format
from ..utils import UserError, file_sha256, is_case_suite, same_suite
from . import depth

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

    `name` is the file name without its suffix; `title`, `description`, `agent` and `language` come from the fixture,
    or from its `.checks.json` sidecar when the fixture itself has no such key (the fixture wins; both are optional,
    and a fixture with neither is described by the derived counts alone). The rest is derived: `model` and
    `recorded_model` are the model the session was recorded on (`recorded_model` is the fixture's own key, `model`
    falls back to what the entries asked for), `requests` is the number of replayed requests, `max_prompt` the largest
    recorded prompt, `streams` how many streams it holds.
    """
    fixture = load_fixture(path) if isinstance(path, str) else path
    checks = fixture.get("checks") or {}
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
        "title": fixture.get("title") or checks.get("title"),
        "description": fixture.get("description") or checks.get("description"),
        "agent": fixture.get("agent") or checks.get("agent"),
        "language": fixture.get("language") or checks.get("language"),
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
    """The `--list-fixtures` table: one row per fixture (name, its description, else its title, else the derived
    summary; requests, the largest prompt, streams, the model it was recorded on) plus the `agent` and `language`
    columns when any fixture carries them. `rows`: fixture_meta dicts (default: the shipped fixtures)."""
    rows = list(rows) if rows is not None else fixture_rows()
    if not rows:
        return ""

    def kfmt(n):
        return "%.1fk" % (n / 1024) if n and n >= 1024 else str(n or 0)

    headers = ["name", "description", "requests", "max prompt", "streams", "recorded model"]
    cells = [[m["name"], m["description"] or m["title"] or m["summary"], str(m["requests"]), kfmt(m["max_prompt"]),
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


_warned_no_sidecar = set()


def checks_path(fixture_path):
    """The sidecar of a fixture file: ``conv-3.json.gz`` -> ``conv-3.checks.json`` in the same folder."""
    return os.path.join(os.path.dirname(str(fixture_path)), fixture_stem(fixture_path) + ".checks.json")


def grades_with_sidecar(suite):
    """Whether a suite's expectations come from a .checks.json sidecar: judge grades from the fixture itself and the
    case suites have no fixture, so neither is missing anything when no sidecar fits. An unknown suite is taken as a
    replay suite that does use one."""
    return not is_case_suite(suite) and not same_suite(suite, "judge")


def find_checks(fixture_path, suite=None):
    """(sidecar path, checks) of a fixture, matched by its content, not only by its name:

    1. the sidecar named after the fixture (``conv-3.json.gz`` -> ``conv-3.checks.json`` beside it), used when it has
       no `fixture_sha256` or that sha256 is the fixture's;
    2. otherwise the first ``*.checks.json`` under paths.FIXTURES_DIR whose `fixture_sha256` is the fixture's, so a
       renamed copy of a shipped fixture grades with the expectations of its content;
    3. otherwise (None, {}), and for a suite that grades with a sidecar one `warning:` line on stderr naming the
       fixture and saying that grading runs without a sidecar, printed once per fixture path.

    `suite` (the fixture's own suite, or the run's) is only needed for that warning.
    """
    path = checks_path(fixture_path)
    try:
        sha = file_sha256(fixture_path)
    except OSError:
        return None, {}  # no fixture file: no digest for a sidecar to match
    try:
        with open(path, "r", encoding="utf-8") as f:
            checks = json.load(f)
        expected = checks.get("fixture_sha256")
        if expected is None or expected == sha:
            return path, checks
    except FileNotFoundError:
        pass

    try:
        names = sorted(os.listdir(paths.FIXTURES_DIR))
    except OSError:
        names = []
    for name in names:
        if not name.endswith(".checks.json"):
            continue
        candidate = os.path.join(paths.FIXTURES_DIR, name)
        if candidate == path:
            continue
        try:
            with open(candidate, "r", encoding="utf-8") as f:
                checks = json.load(f)
        except (OSError, ValueError):
            continue
        if checks.get("fixture_sha256") == sha:
            return candidate, checks

    if grades_with_sidecar(suite):
        key = os.path.abspath(str(fixture_path))
        if key not in _warned_no_sidecar:
            _warned_no_sidecar.add(key)
            report.warn(f"{os.path.basename(str(fixture_path))}: no sidecar matches its sha256 "
                        f"({sha[:8]}); grading without expectations")
    return None, {}


def load_checks(fixture_path, suite=None):
    """The fixture's expectations from its sidecar ({} when none fits it); see find_checks for how one is found."""
    return find_checks(fixture_path, suite)[1]


def load_fixture(path, suite=None):
    """The fixture dict from a .json or .json.gz file, with its sidecar under the `checks` key: `find_checks` finds
    it by name, then by the fixture's sha256, and `checks` is {} when nothing fits.

    Only `turns` and `messages` are required; everything else a fixture may carry (`counts`, `suite`, `case`,
    `model`, `provider`, `session_id`, the optional `title`, `description`, `agent` and `language`) is read where it
    is used and skipped when absent. `suite` is the suite the run is doing, which decides the missing-sidecar warning
    when the fixture gives no `suite` of its own.
    """
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rb") as f:
        fixture = json.loads(f.read().decode("utf-8"))
    fixture["checks"] = load_checks(path, suite or fixture.get("suite"))
    return fixture


def recorded_prompt_tokens(entry):  # arb-allow: dup-func recorded count first, the other takes the live count first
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


# -- own compaction (--own-compaction) ---------------------------------------------------------------------

# An omp summary frame: an open tag, a newline, the summary, a newline, the tag closed again. tools/omp_requests.py
# renders COMPACTION_SUMMARY_TEMPLATE, HANDOFF_SUMMARY_TEMPLATE and BRANCH_SUMMARY_TEMPLATE exactly this way (a
# `compactionSummary` whose method is "handoff" gets the handoff frame), so these two names are all --own-compaction
# needs to recognise the span it replaces: the instruction text omp puts around the summary stays word for word.
# tests/test_own_compaction.py checks the tags against the tool's templates.
SUMMARY_FRAME_TAGS = ("<summary>", "<handoff>")

# The SKIP reason of the requests whose prompt carries the summary of a compaction that failed.
OWN_HALT_SKIP = "own compaction failed"
OWN_HALT_SKIP_SKIP = "own compaction skipped"
OWN_HALT_REASONS = (OWN_HALT_SKIP, OWN_HALT_SKIP_SKIP)


def _text_parts(msg):
    """[(part index, text)] of the text a message carries: one part for a string content, one per text part."""
    content = msg.get("content")
    if isinstance(content, str):
        return [(None, content)]
    out = []
    if isinstance(content, list):
        for i, part in enumerate(content):
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                out.append((i, part["text"]))
    return out


def find_summary_spans(pool, summary):
    """[(pool index, part index or None, start, end)] of the messages of a fixture pool that hold `summary` between
    the open and the closing tag of one of omp's summary frames: exactly the span --own-compaction replaces, with the
    frame around it left alone. An empty list says the text is not there verbatim, which is never guessed at."""
    out = []
    for i, msg in enumerate(pool):
        for part, text in _text_parts(msg):
            pos = text.find(summary)
            while pos >= 0:
                head, tail = text[:pos], text[pos + len(summary):]
                for tag in SUMMARY_FRAME_TAGS:
                    if head.endswith(tag + "\n") and tail.startswith("\n</%s>" % tag[1:-1]):
                        out.append((i, part, pos, pos + len(summary)))
                        break
                pos = text.find(summary, pos + 1)
    return out


def _near_summary(pool, summary, probe=40):
    """Pool indices whose text holds one end of `summary` but not the whole: what a fixture redacted or a prompt
    format pass changed, to name in the error of a summary that is not found."""
    hits = {}
    for needle in (summary[:probe], summary[-probe:]):
        if not needle:
            continue
        for i, msg in enumerate(pool):
            for _part, text in _text_parts(msg):
                if needle in text and i not in hits:
                    hits[i] = needle
                    break
    return hits


def recorded_summary(entry):
    """The summary text a compaction entry records: the content of its recorded answer (what the frame holds)."""
    return ((entry.get("recorded_answer") or {}).get("content") or "").strip()


def answer_summary(metrics):
    """The summary text of a finished compaction request: the answer's own content (never the reasoning, never tool
    calls), the same text the state file stores under `content`."""
    return (metrics.get("content") or "").strip() or (metrics.get("text") or "").strip()


def _with_summary(msg, part, start, end, summary):
    """A copy of `msg` with [start:end] of one of its text parts replaced by `summary`, the whole part then put
    through `prompt_format`: omp renders the frame and formats *that*, so the summary is formatted together with the
    tags and the instruction text around it and never on its own. The pass leaves the text it is given alone when it
    is already formatted, which is what the fixture holds, so putting the recorded summary back in place builds a
    payload byte-identical to the normal one. The message's other parts, its other keys and their order are as the
    fixture has them, and nothing in the pool is ever modified."""
    out = dict(msg)
    if part is None:
        out["content"] = prompt_format(msg["content"][:start] + summary + msg["content"][end:])
        return out
    content = list(msg["content"])
    new_part = dict(content[part])
    text = content[part]["text"]
    new_part["text"] = prompt_format(text[:start] + summary + text[end:])
    content[part] = new_part
    out["content"] = content
    return out


class OwnCompaction:
    """The summary overlay of one `--own-compaction` run of one model on one pass.

    A replay run normally sends every request with the recorded history, so the requests after a compaction run on
    the recorded summary however the model under test wrote. With --own-compaction the compaction's own answer goes
    in its place: `spans` locates the recorded summary in the fixture's message pool (once per compaction, at
    construction), `messages` maps a pool index to the message with the model's summary between the frame tags, as
    soon as that compaction is answered, and `build_payload` takes those messages instead of the pool ones. Nothing
    is ever written into the fixture: `messages` is the only place the replacement exists, and a request whose prompt
    carries none of these indices is built exactly as before. The answer is put through `prompt_format` with the
    frame around it first (`_with_summary`), because that is the pass omp sends the rendered frame through.

    The overlay is per (model, pass): `new_run` hands out a copy for each, and nothing of one run's state is on the
    run context. A second model must continue on the summary it wrote itself, and so must a second pass of one
    model; an overlay shared between them is a wrong summary carried into a request.

    A compaction whose verdict is FAIL means the session could not have gone on: the requests that would have run on
    that summary are `SKIPped` (see `skip_reason`) instead of being sent on the recorded one.

    Carried on the cases of the run it belongs to, and rebuilt from the compaction results of a state file for
    `--resume` and `--state`."""

    def __init__(self, fixture, cases, stored=None, name=None, partial=False):
        """`cases`: the replay cases of the run, in chronological order; `stored`: the results a state file holds
        already (--resume, --state), from which the overlay is built before anything is sent; `name`: the fixture, as
        worth showing; `partial`: `cases` is what a state file holds, not the selection it was run on, so a
        compaction with no later case here is a run that stopped, not a selection that cannot use the mode. A
        UserError when the selection cannot use the mode, or a recorded summary is not in the fixture verbatim."""
        self.pool = fixture["messages"]
        self.fixture = fixture
        self.partial = partial
        self.name = name or ""
        self.comps = []       # one per compaction of the selection, in order
        self.spans = {}       # pool index -> (part index or None, start, end, comp case id): where a summary sits
        self.owned_by = {}    # pool index -> that compaction's record: which compaction a slot belongs to
        self.messages = {}    # pool index -> the message as it is sent: the model's summary between the frame tags
        self.context_view = {}  # a fresh mapping of `messages` on every install: what the context checks are made
        # on, and a new object each time so a cached context index notices the summary changed under it
        self.deltas = {}      # pool index -> characters the replacement adds to (or takes from) the message
        self.halted = set()   # pool indices whose compaction did not produce a summary
        self.cases = list(cases)
        self.pos = {tc["id"]: pos for pos, tc in enumerate(cases)}   # a case's place in the run's order
        for pos, tc in enumerate(cases):
            if tc.get("kind") != "compaction":
                continue
            entry = tc["entry"]
            label = "%s/c%s" % (entry.get("stream"), entry.get("epoch") or 0)
            summary = recorded_summary(entry)
            if not summary:
                raise UserError("--own-compaction: compaction %s%s records no summary, so the model's own answer has "
                                "nothing to replace" % (label, " of fixture %s" % self.name if self.name else ""))
            spans = find_summary_spans(self.pool, summary)
            if not spans:
                raise UserError(self._not_found_message(summary, label))
            comp = {"id": tc["id"], "label": label, "pos": pos, "spans": spans, "done": False, "halt": None,
                    "halt_cause": None, "recorded_chars": len(summary)}
            for i, part, start, end in spans:
                self.spans[i] = (part, start, end, tc["id"])
                self.owned_by[i] = comp
            self.comps.append(comp)
        if not self.comps:
            raise UserError("--own-compaction continues on the summary a compaction request writes, and this "
                            "selection holds none (check --turns, or run a preset that reaches the compaction: "
                            "--preset compaction, main or full)")
        for comp in self.comps:
            if not partial and not self.dependents(comp, cases):
                raise UserError("--own-compaction sends the requests after a compaction on the model's own summary, "
                                "and nothing follows compaction %s of this selection: extend --turns past it, or run "
                                "the whole selection" % comp["label"])
        self.stored = stored or {}
        if self.stored:  # a resumed or re-shown run: the overlay is what the file's compaction answers say
            self.rebuild(self.stored)

    def _not_found_message(self, summary, label):
        """What was searched, when a recorded summary is not in the pool verbatim: the first 60 characters of both
        sides, the frames accepted, and the pool indices examined. A near miss is reported, never replaced."""
        where = "every message of the fixture pool (%d, indices 0-%d)" % (len(self.pool), len(self.pool) - 1)
        near = _near_summary(self.pool, summary)
        if near:
            i = min(near)
            candidate = next(t for _p, t in _text_parts(self.pool[i]) if near[i] in t)
            hint = (" Closest: pool index %d holds %s of it; its text there begins %r, the recorded summary begins "
                    "%r. Redaction or a prompt-format pass may have touched one side, and a summary is never "
                    "replaced on a near miss."
                    % (i, "the start" if near[i] == summary[:40] else "the end",
                       candidate[:60] + ("\u2026" if len(candidate) > 60 else ""),
                       summary[:60] + ("\u2026" if len(summary) > 60 else "")))
        else:
            hint = " No message of the pool holds either end of it."
        return UserError("--own-compaction: the recorded summary of compaction %s is not in the fixture's message "
                         "pool, so the model's summary has nowhere to go in. Searched %s for the summary verbatim "
                         "inside an omp summary frame (<summary>, <handoff>): first 60 chars of what was searched "
                         "%r.%s" % (label, where, summary[:60] + ("\u2026" if len(summary) > 60 else ""), hint))

    def dependents(self, comp, cases=None):
        """The cases after `comp` whose prompt carries its summary: the requests this mode changes."""
        cases = self.cases if cases is None else cases
        idx = {i for i, _part, _start, _end in comp["spans"]}
        return [tc for pos, tc in enumerate(cases)
                if pos > comp["pos"] and any(i in idx for i in tc["entry"]["messages"])]

    def halted_by(self, stored, resend):
        """The ids of the stored cases that a compaction in `resend` halted: SKIP rows with one of the own-halt
        reasons (exact match, they carry no note) among its dependents. A run that sends the compaction again
        decides again, so these are sent again with it, and so are the rows a compaction among them halted."""
        out, todo = set(), set(resend)
        while todo:
            more = {tc["id"] for comp in self.comps if comp["id"] in todo for tc in self.dependents(comp)
                    if stored.get(tc["id"], {}).get("eval_result") == "SKIP"
                    and stored[tc["id"]].get("fail_reason") in OWN_HALT_REASONS} - out
            out |= more
            todo = more
        return out

    def slots(self, case):
        """Pool indices of `case`'s prompt that carry the summary of a compaction *before* `case`: the slots this
        case is built on, and the ones it is marked with. A pool index can be carried by an entry that runs before
        the compaction that owns it (a fixture whose history does not follow the compaction, which only a hand-made
        selection does), and such an entry has never seen that summary: `dependents` counts by the same test.
        Cases that are not one of the run's carry no slot."""
        pos = self.pos.get(case.get("id"))
        if pos is None:
            return ()
        out = []
        for i in case["entry"].get("messages") or ():
            comp = self.owned_by.get(i)
            if comp is not None and comp["pos"] < pos and i not in out:
                out.append(i)
        return tuple(out)

    def new_run(self, stored=None):
        """An overlay of the same selection for one (model, pass) of a run: the summary an overlay carries is that
        run's answer to a compaction prompt, so neither a second model nor a second pass may continue on another
        one's. The located spans are the fixture's, so searching them again costs nothing."""
        return OwnCompaction(self.fixture, self.cases, stored=stored, name=self.name, partial=self.partial)

    def _install(self, comp, summary):
        """Put `summary` in every slot of `comp` and measure what it costs the prompt, on the text that goes out
        (see `_with_summary`): the delta is what the skip check and the prefill figure work from."""
        for i, part, start, end in comp["spans"]:
            orig = self.pool[i]
            replaced = _with_summary(orig, part, start, end, summary)
            self.messages[i] = replaced
            before = sum(len(t) for _p, t in _text_parts(orig))
            after = sum(len(t) for _p, t in _text_parts(replaced))
            self.deltas[i] = after - before
        self.context_view = dict(self.messages)   # a new object: the cached context index is built on it anew
        comp["done"] = True
        comp["summary_chars"] = len(summary)

    def after_case(self, case, metrics):
        """Take a finished case into the plan: a compaction's answer becomes the summary of every later request that
        carries its slot; a failed compaction halts those requests instead. Returns the compaction's record, or None
        for any other case."""
        comp = next((c for c in self.comps if c["id"] == case["id"]), None)
        if comp is None or comp["done"] or comp["halt"]:
            return comp
        verdict = metrics.get("eval_result")
        if verdict == "SKIP":
            # the skip reason of the compaction itself is what names why the mode could not run: its prompt did not
            # fit the server's context, so it never wrote a summary the requests after it could be built on
            self.halt(comp, OWN_HALT_SKIP_SKIP, cause=metrics.get("fail_reason"))
            return comp
        if verdict == "FAIL" or metrics.get("error"):
            # a compaction the recording says was broken: whatever it wrote, the session could not have gone on with it
            self.halt(comp, OWN_HALT_SKIP)
            return comp
        summary = answer_summary(metrics)
        if not summary:
            self.halt(comp, OWN_HALT_SKIP)
            return comp
        self._install(comp, summary)
        return comp

    def halt_note(self, comp):
        """The line the run prints when a compaction leaves the requests after it without a summary of its own: what
        happened to it in words the report reader can act on. A compaction skipped before it was sent names the size
        of its prompt and the server's context, because that is the reason the whole mode did not run."""
        n = len(self.dependents(comp, self.cases))
        what = ("was skipped before it was sent (%s)" % comp["halt_cause"] if comp["halt_cause"]
                else comp["halt"] or "gave no summary")
        return "--own-compaction: compaction %s %s, so the %d request%s whose prompt carried its summary would also " \
               "have been skipped by the mode (%s): the session could not have gone on as recorded." % (
                   comp["label"], what, n, "" if n == 1 else "s",
                   comp["halt"] or OWN_HALT_SKIP)

    def halt(self, comp, reason, cause=None):
        """A compaction with no usable summary: the requests depending on it cannot run on the recorded one.
        `cause` is the compaction's own SKIP reason, which names its prompt and the server's context; the dependents
        keep `reason` as theirs, because what they lost is the summary, not the size check that stopped the run."""
        comp["halt"] = reason
        comp["halt_cause"] = cause
        self.halted.update(i for i, _p, _s, _e in comp["spans"])

    def skip_reason(self, case):
        """A SKIP reason when the entry's prompt carries the summary of a compaction that failed, else None. The
        compaction's own halt text, so a compaction that was skipped reads as skipped and never as one that ran and
        failed."""
        if not self.halted:
            return None
        for i in self.slots(case):
            if i in self.halted:
                return self.owned_by[i]["halt"] or OWN_HALT_SKIP
        return None

    def affects(self, case):
        """Whether `case`'s prompt carries the summary of a compaction before it, so its result is an own-summary
        result (the recorded one was replaced, or would have been)."""
        return bool(self.slots(case))

    def prompt_delta(self, case):
        """Tokens the overlay adds to or takes from a prompt: the characters of every applied replacement the entry
        carries, divided by the usual characters per token. The skip check and the prefill estimate use it, so a
        model that writes a long summary sees the honest edge of the context; the server's prompt count in the
        result stays the truth."""
        chars = sum(self.deltas.get(i, 0) for i in self.slots(case))
        return int(chars / transport.CHARS_PER_TOKEN) if chars else 0

    def rebuild(self, stored=None):
        """Rebuild the overlay from the compaction results a state file already holds (--resume, --state regrade),
        so a continued or shown run sends and shows the bodies it would have sent had it not stopped."""
        stored = stored if stored is not None else self.stored
        for comp in self.comps:
            if comp["done"] or comp["halt"]:
                continue
            metrics = stored.get(comp["id"])
            if not metrics:
                continue
            if metrics.get("error"):
                continue  # --resume re-sends error rows; let this run's after_case decide
            if metrics.get("eval_result") in ("FAIL", "SKIP"):
                self.halt(comp, OWN_HALT_SKIP_SKIP if metrics.get("eval_result") == "SKIP" else OWN_HALT_SKIP)
            else:
                summary = answer_summary(metrics)
                if summary:
                    self._install(comp, summary)


def with_own_overlay(cases, own):
    """The cases of one `--own-compaction` run: shallow copies of `cases` pointing at `own`, the overlay that run
    continues on. Copies, not the shared selection: an overlay is written into as the run answers its compaction,
    so the next model or the next pass must never see it. A run builds its own (`OwnCompaction.new_run`) and hands
    it to this; the returned list is the only place the overlay is reachable from."""
    if own is None:
        return list(cases)
    return [dict(tc, own_compaction=own) for tc in cases]


def build_payload(case, model_name, reasoning_effort=None, temperature=None, thinking=None, seed=None,
                  clone_marker=True):
    """The request body of a replay case: the recorded params and messages, model swapped for the target's.

    Nothing is added to what omp sent (no max_tokens); reasoning_effort, temperature and seed only when given.
    thinking (True/False) sets enable_thinking in a copy of the recorded chat_template_kwargs.

    A case of a --own-compaction run whose messages carry the summary of a compaction before it is built from that
    run's overlay: the pool entry the summary sits in is replaced by the copy holding the model's own summary, and
    every other message is the recorded one.

    A --parallel clone case carries a first-line marker that keeps the clones' caches apart; `clone_marker` False
    leaves it out, for a target that isolates by `cache_salt` instead, so the prompt stays byte-identical to the
    recording."""
    entry = case["entry"]
    pool = case["fixture"]["messages"]
    payload = dict(entry["params"])
    payload["model"] = model_name
    own = case.get("own_compaction")
    if own is None or not own.messages:
        payload["messages"] = [pool[i] for i in entry["messages"]]
    else:
        live = set(own.slots(case))
        payload["messages"] = [own.messages.get(i, pool[i]) if i in live else pool[i] for i in entry["messages"]]
    marker = case.get("clone_marker") if clone_marker else None
    if marker:
        msgs = list(payload["messages"])
        if msgs and msgs[0].get("role") == "system" and isinstance(msgs[0].get("content"), str):
            msgs[0] = dict(msgs[0], content=marker + "\n" + msgs[0]["content"])
        else:
            msgs.insert(0, {"role": "system", "content": marker})
        payload["messages"] = msgs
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


def own_prompt_delta(case):
    """Tokens the `--own-compaction` overlay of a run adds to (or takes from) this case's prompt: 0 for a case with
    no overlay, or one whose prompt carries no replacement."""
    own = case.get("own_compaction")
    return own.prompt_delta(case) if own is not None else 0


def need_tokens(case):
    """The prompt token count of a case, known before it is sent: the fixture's count for a replay case, the exact
    count the server gave for a generated case (`prompt_tokens_counted`, bench/runner.py), the generation estimate
    (`prompt_tokens_est`, see cases/depth.py) for a generated one, 0 when nothing is known.

    A case of a --own-compaction run carries the count its prompt really has: the recorded one plus the length
    difference of every summary the overlay replaced in it (characters at CHARS_PER_TOKEN), so a long summary pushes
    a turn over the edge of the context and a short one does not keep it in by mistake. The count the server reports
    in the result is the truth; this is the estimate the SKIP check and the live prefill figure work from."""
    if case.get("fixture") is not None:
        return (case["entry"].get("prompt_tokens") or case["recorded_prompt_tokens"]) + own_prompt_delta(case)
    return case.get("prompt_tokens_counted") or case.get("prompt_tokens_est") or 0


def skip_reason(case, target, limit=None, thinking=None):
    """A SKIP reason when the prompt cannot fit the target's known context window, else None.

    A generated case (no fixture) carries an estimate instead of a count, which the message marks `~` — unless the
    run counted the prompt exactly (`prompt_tokens_counted`), which drops the mark — and takes `limit`
    (--max-context, in tokens): a generated size above the limit is skipped the way a turn that does not fit the
    server's context is. A fixture case of a --own-compaction run also has an estimated count once the overlay
    has replaced a summary in its prompt, and says so; it is never measured against `limit`, which is the limit of a
    generated case's size. A depth case keeps free what its answer can take (`depth.answer_budget(thinking)`: 512 with
    thinking off, 4096 on); every other case keeps SKIP_RESERVE."""
    n_ctx = target.get("n_ctx")
    need = need_tokens(case)
    if case.get("fixture") is None:
        if not need:
            return None  # smoke, sanity, toolcall: no size known beforehand, so never skipped
        est = "" if case.get("prompt_tokens_counted") else "~"  # a counted prompt is exact, not an estimate
        limit_ok = limit is not None
    else:
        est = "~" if own_prompt_delta(case) else ""
        limit_ok = False  # a fixture case is never measured against `limit`, the limit of a generated size
    reserve = depth.answer_budget(thinking)[1] if depth.is_case_id(case.get("id")) else SKIP_RESERVE
    if n_ctx is not None and need + reserve > n_ctx:
        return "prompt %s%d + %d reserve > ctx %d" % (est, need, reserve, n_ctx)
    if limit_ok and need + reserve > limit:
        return "prompt %s%d + %d reserve > --max-context %d" % (est, need, reserve, limit)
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
