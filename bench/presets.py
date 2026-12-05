"""Named benchmark presets and selection resolution."""

import argparse
import os

from .cases import case_count
from .cases import replay as replay_cases
from .cli_args import parse_max_context
from .utils import CASE_SUITES, UserError, is_case_suite, same_suite

SUITES = {
    "smoke": None,
    "sanity": None,
    "toolcall": None,
    "depth": None,
    "math": None,
    "reasoning": None,
    "canary": None,
    "vision": None,
    "coding": "coding",
    "judge": "judge",
}

# The selection options a case suite takes: none of them by default, because its cases are fixed. `depth` is the one
# that takes --max-context, since its prompts are generated and a size above the limit has to be skipped like a turn
# that does not fit the server's context.
CASE_SUITE_FLAGS = {"depth": ("--max-context",)}

DEFAULT_PRESET = "large"
PRESET_ALIASES = {"128k": "large", "236k": "xlarge"}
UNSET = object()

# Presets: named sets of --suite/--max-context/--no-subagents/--turns.
PRESETS = {
    "quickstart": {
        "suite": "coding",
        "max_context": "full",
        "no_subagents": True,
        "turns": (1, 5),
        "what": "coding, main agent, requests 1-5",
        "use": "first try of a server or model",
    },
    "small": {
        "suite": "coding",
        "max_context": "32k",
        "no_subagents": True,
        "turns": None,
        "what": "coding, main agent up to 32k",
        "use": "quick checks, slow machines",
    },
    "medium": {
        "suite": "coding",
        "max_context": "64k",
        "no_subagents": True,
        "turns": None,
        "what": "coding, main agent up to 64k",
        "use": "quick checks, slow machines",
    },
    "large": {
        "suite": "coding",
        "max_context": "128k",
        "no_subagents": True,
        "turns": None,
        "what": "coding, main agent up to 128k",
        "use": "everyday model comparison (the default)",
    },
    "xlarge": {
        "suite": "coding",
        "max_context": "236k",
        "no_subagents": True,
        "turns": None,
        "what": "coding, main agent up to the compaction",
        "use": "long-context quality",
    },
    "compaction": {
        "suite": "coding",
        "max_context": "full",
        "no_subagents": True,
        "turns": (1, 217),
        "landmark": "compaction",
        "what": "coding, main agent, requests 1-217",
        "use": "the compaction call and the restart after it",
    },
    "main": {
        "suite": "coding",
        "max_context": "full",
        "no_subagents": True,
        "turns": None,
        "what": "coding, whole main session",
        "use": "the whole main session",
    },
    "full": {
        "suite": "coding",
        "max_context": "full",
        "no_subagents": False,
        "turns": None,
        "what": "coding, everything incl. subagents",
        "use": "everything, many hours",
    },
    "judge": {
        "suite": "judge",
        "max_context": "full",
        "no_subagents": False,
        "turns": None,
        "what": "one recorded match-judge case",
        "use": "the match-judge case",
    },
    "smoke": {
        "suite": "smoke",
        "max_context": "full",
        "no_subagents": False,
        "turns": None,
        "what": "4 generic cases",
        "use": "quick server check",
    },
    "sanity": {
        "suite": "sanity",
        "max_context": "full",
        "no_subagents": False,
        "turns": None,
        "what": "10 generic cases (format, JSON, tools, math, recall)",
        "use": "does the model work at all",
    },
    "toolcall": {
        "suite": "toolcall",
        "max_context": "full",
        "no_subagents": False,
        "turns": None,
        "what": "16 tool-call cases (exact arguments, schema, restraint, tool results)",
        "use": "does the tool-call path work",
    },
    "depth": {
        "suite": "depth",
        "max_context": "full",
        "no_subagents": False,
        "turns": None,
        "what": "18 generated needle cases, 8k to 192k nominal, one cold prefill each",
        "use": "recall at depth and the cold prefill speed curve",
    },
    "depth-1m": {
        "suite": "depth",
        "max_context": "full",
        "no_subagents": False,
        "turns": None,
        "depth_tier": "1m",
        "what": "11 generated needle cases, 8k to 1M nominal, needle at 50%, one cold prefill each",
        "use": "recall and cold prefill out to a 1M-context server",
    },
    "depth-1m-full": {
        "suite": "depth",
        "max_context": "full",
        "no_subagents": False,
        "turns": None,
        "depth_tier": "1m-full",
        "what": "33 generated needle cases, 8k to 1M nominal at 10/50/90%, one cold prefill each",
        "use": "the whole depth curve out to a 1M-context server",
    },
    "math": {
        "suite": "math",
        "max_context": "full",
        "no_subagents": False,
        "turns": None,
        "what": "30 GSM8K-Platinum arithmetic cases, 20 base and 10 hard",
        "use": "quant-degradation canary: exact answers, near 100% when healthy",
    },
    "reasoning": {
        "suite": "reasoning",
        "max_context": "full",
        "no_subagents": False,
        "turns": None,
        "what": "30 BIG-Bench-Hard logic cases, 20 base and 10 hard",
        "use": "quant-degradation canary: exact answers, near 100% when healthy",
    },
    "canary": {
        "suite": "canary",
        "max_context": "full",
        "no_subagents": False,
        "turns": None,
        "what": "60 cases, math plus reasoning, base and hard tier",
        "use": "quant-degradation canary in a minute or two",
    },
    "vision": {
        "suite": "vision",
        "max_context": "full",
        "no_subagents": False,
        "turns": None,
        "what": "5 synthetic-image cases and 6 real photos and screenshots (PNG, JPEG, EXIF)",
        "use": "does the server take images, and does the vision path read them right",
    },
}

# Requests after the compaction call the compaction preset takes on a fixture whose request numbers are not the
# shipped coding fixture's: "1-217" is its compaction and its restart there, so on another fixture the preset runs
# up to that fixture's first compaction call and COMPACTION_TAIL requests after it.
COMPACTION_TAIL = 60

# The PRESETS key marking an entry whose `turns` name landmarks of the default coding fixture.
LANDMARK = "compaction"

_FIXTURE_CACHE = {}


def suite_accepts_flag(suite, flag):
    """Whether `flag` ("--max-context", "--turns", ...) may be given with `suite`: a replay suite takes every
    selection option, a case suite only the ones it lists in CASE_SUITE_FLAGS."""
    if not is_case_suite(suite):
        return True
    for name, flags in CASE_SUITE_FLAGS.items():
        if same_suite(suite, name) and flag in flags:
            return True
    return False


def case_suites_refusing(flag):
    """The case suites that do not take `flag`, as CASE_SUITES_TEXT says them: for a help string or a usage error,
    so --max-context can say that the depth suite does take it."""
    out = [s for s in CASE_SUITES if not suite_accepts_flag(s, flag)]
    return ", ".join(out[:-1]) + (" and " if len(out) > 1 else "") + out[-1]


def _fixture_path(preset, fixture_path=None):
    """The fixture `preset` selects against: `fixture_path` (a name or a path, resolved) when given, else the
    suite's own fixture."""
    if fixture_path:
        return replay_cases.resolve_fixture_arg(fixture_path)
    return replay_cases.default_fixture(PRESETS[preset]["suite"])


def _get_fixture(path):
    path = path or ""
    if path and path not in _FIXTURE_CACHE:
        try:
            _FIXTURE_CACHE[path] = replay_cases.load_fixture(path)
        except Exception:
            return None
    return _FIXTURE_CACHE.get(path)


def is_default_fixture(suite, fixture_path):
    """Whether `fixture_path` is the fixture `suite` replays by default, or no path at all: the preset's own request
    numbers then apply, nothing has to be derived. The one answer to "is this the suite's own fixture", by realpath,
    that the state file name (`state._fixture_part`), the landmark presets and `triage_states.py` all ask the same
    way: a fixture kept elsewhere is another fixture, however its name reads."""
    if not fixture_path:
        return True
    default = replay_cases.default_fixture(suite)
    return default is not None and os.path.realpath(default) == os.path.realpath(fixture_path)


def selection_turns(preset, fixture_path=None):
    """The `--turns` range `preset` stands for on `fixture_path` (a name or a path; default: the suite's own fixture).

    A preset with no request range, or one whose range is not a landmark of the default coding fixture (`size`,
    quickstart, main, full: they count from the start of the selection), keeps what PRESETS says. The compaction
    preset counts to `fixture_path`'s first compaction call plus COMPACTION_TAIL requests, so it also runs on a
    fixture captured at another depth. A fixture without a compaction call is refused with a message naming it and
    the preset that needs one.
    """
    p = PRESETS.get(preset)
    if not p or not p["turns"]:
        return None
    if p.get("landmark") != LANDMARK:
        return p["turns"]
    path = replay_cases.resolve_fixture_arg(fixture_path) if fixture_path else None
    if is_default_fixture(p["suite"], path):
        return p["turns"]
    fixture = _get_fixture(path)
    if fixture is None:
        return p["turns"]  # unreadable here: the run says so itself when it cannot read the fixture
    entries = replay_cases.select_entries(fixture, no_subagents=p["no_subagents"])
    pos = next((i for i, (_, e) in enumerate(entries, 1) if e.get("kind") == "compaction"), None)
    if pos is None:
        raise UserError("preset %s runs up to the compaction call and the %d requests after it; fixture %s has none "
                        "(%d requests). Use --preset main for the whole main session, or --turns 1-N yourself"
                        % (preset, COMPACTION_TAIL, os.path.basename(str(path)), len(entries)))
    return 1, min(pos + COMPACTION_TAIL, len(entries))


def preset_size(name, fixture_path=None):
    """(n, top) request count and largest prompt (formatted string, or None) for preset `name`, counted against
    `fixture_path` (default: the suite's own fixture)."""
    p = PRESETS[name]
    if p["suite"] in CASE_SUITES:
        return case_count(p["suite"], depth_tier(name)), None  # a depth suite builds its prompts on use
    fx = _get_fixture(_fixture_path(name, fixture_path))
    if fx is not None:
        mc = parse_max_context(p["max_context"])
        sel = replay_cases.select_entries(
            fx, max_context=mc, no_subagents=p["no_subagents"], turns=selection_turns(name, fixture_path)
        )
        top_tok = max((replay_cases.recorded_prompt_tokens(e) for _, e in sel), default=0)
        top = ("%.1fk" % (top_tok / 1024)) if top_tok else None
        return len(sel), top
    return 0, None


def depth_tier(preset):
    """The depth tier a preset runs: its `depth_tier` key, or "base" for any preset without one (every non-depth
    preset reads as base)."""
    return (PRESETS.get(preset) or {}).get("depth_tier") or "base"


def parse_preset(value):
    v = str(value).strip().lower()
    v = PRESET_ALIASES.get(v, v)
    if v not in PRESETS:
        raise argparse.ArgumentTypeError("invalid preset %r (choose from %s)" % (value, ", ".join(PRESETS)))
    return v


def preset_line(name, fixture_path=None):
    """The line printed at the start of a run: 'preset large: coding, <=128k, main agent only, 58 requests'."""
    p = PRESETS[name]
    turns = selection_turns(name, fixture_path)
    parts = [p["suite"]]
    if p["suite"] not in CASE_SUITES:
        if p["max_context"] != "full":
            parts.append("\u2264" + p["max_context"])
        if turns:
            parts.append("requests %d-%d" % turns)
        if p["suite"] == "coding":
            parts.append("main agent only" if p["no_subagents"] else "all streams")
    n, _ = preset_size(name, fixture_path)
    parts.append("%d requests" % n if p["suite"] not in CASE_SUITES else "%d cases" % n)
    return "preset %s: %s" % (name, ", ".join(parts))


def presets_help():
    rows = [("name", "replays", "requests", "max prompt", "use")]
    for n, p in PRESETS.items():
        alias = [a for a, t in PRESET_ALIASES.items() if t == n]
        count, top = preset_size(n)
        rows.append(
            (
                n + (" (alias %s)" % alias[0] if alias else ""),
                p["what"],
                str(count),
                top or "-",
                p["use"],
            )
        )
    w = [max(len(r[i]) for r in rows) for i in range(4)]
    return "\n".join("  " + "  ".join(r[i].ljust(w[i]) for i in range(4)) + "  " + r[4] for r in rows)


def resolve_selection(ns, default=True):
    """(preset, suite key, max_context, no_subagents, turns) a parsed namespace stands for, preset values laid under
    the explicit options. A UserError when an explicit option differs from what the preset sets. No suite, preset
    or fixture and no --test: the default preset, or the coding suite when selection options are given."""
    suite, preset = ns.suite, ns.preset
    fixture = ns.fixture
    mc_given = ns.max_context is not UNSET
    mc = None if ns.max_context is UNSET else ns.max_context
    sel_given = mc_given or ns.no_subagents or ns.turns is not None or fixture is not None
    if preset is None and suite is None and not ns.test and default:
        if sel_given:
            suite = "coding"
        else:
            preset = DEFAULT_PRESET
    if preset is None:
        return None, suite or "smoke", mc, ns.no_subagents, ns.turns
    p = PRESETS[preset]
    pmc = parse_max_context(p["max_context"])
    # The preset's request range, which on a fixture of its own is what PRESETS names, and on another one (the
    # compaction preset, whose numbers are landmarks) is derived from that fixture: see selection_turns.
    pturns = selection_turns(preset, fixture)
    # A case suite has no limit of its own for --max-context (the only selection option it takes), so there the
    # explicit option is the limit instead of a clash; a replay preset sets one and still refuses to be contradicted.
    lays_under = is_case_suite(p["suite"]) and suite_accepts_flag(p["suite"], "--max-context")
    clashes = []
    if suite is not None and (SUITES[suite] or suite) != p["suite"]:
        clashes.append("--suite %s" % suite)
    if mc_given and mc != pmc and not lays_under:
        clashes.append("--max-context %s" % (("%dk" % (mc // 1024) if mc % 1024 == 0 else str(mc)) if mc else "full"))
    if ns.no_subagents and not p["no_subagents"]:
        clashes.append("--no-subagents")
    if ns.turns is not None and ns.turns != pturns:
        clashes.append("--turns %d-%d" % ns.turns)
    if clashes:
        what = preset_line(preset, fixture)[len("preset %s: " % preset):]
        if p["suite"] in CASE_SUITES:
            raise UserError("%s conflicts with --preset %s (%s); drop one of them (%s takes no selection options)"
                            % (", ".join(clashes), preset, what, p["suite"]))
        raise UserError("%s conflicts with --preset %s (%s); drop one of them, or use --suite %s with the options"
                        % (", ".join(clashes), preset, what, p["suite"]))
    # A case suite that takes --max-context has no limit of its own to lay the option under: the option is the limit.
    return preset, p["suite"], (mc if lays_under else pmc), p["no_subagents"], pturns
