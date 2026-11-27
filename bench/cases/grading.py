"""Grading for replay requests: PASS/WARN/FAIL verdicts, tool schema checks, repetition,
compaction requirements, step-category validation and notes.
"""

import ast
import collections
import json
import os
import re
import shlex

from ..utils import (
    CHARS_PER_TOKEN,
    measure_repetition,
    message_text,
    normalize_path,
    normalize_target_path,
    repetition_kind,
    repetition_reason,
)
from . import compaction, context_checks
from .judge import judge_verdict_check
from .tools import HEREDOC, QUOTED, REDIRECT, SEGMENTS, unquote

# Compaction summaries: at least this many tokens (chars / CHARS_PER_TOKEN) and at most this multiple of the recorded one.
COMPACTION_MIN_TOKENS = 300
COMPACTION_MAX_RATIO = 3.0
COMPACTION_FACT_WARN_RATIO = 0.70
COMPACTION_FACT_FAIL_RATIO = 0.30
# Degenerate repetition in the answer text or reasoning (constants live in bench/utils.py).
REPEAT_CALL_FAIL = 3
MAX_SCHEMA_NOTES = 3

_MARKUP_RE = re.compile(r'<tool_call>|<function=|<\|im_start\|>|\{\s*"name"\s*:\s*"[^"]+"\s*,\s*"arguments"\s*:')

CodeSpec = collections.namedtuple("CodeSpec", "verdict compares_with_recording description label")

# Closed set of structured note codes attached to results as metrics["notes"] = [{"code": ..., "text": ...}]; a schema
# note also carries "items", the individual problems its text joins.
# The label is the short human name the "Anomalies by kind" table shows; the code is what the JSON report carries.
CODES = {
    # FAIL
    "error":               CodeSpec("FAIL", False, "Request, transport, or server error", "request or server error"),
    "length":              CodeSpec("FAIL", False, "Cut off at the completion token cap", "cut at the token cap"),
    "empty":               CodeSpec("FAIL", False, "Empty response with no content and no tool calls", "empty answer"),
    "bad_json":            CodeSpec("FAIL", False, "Tool-call arguments are not valid JSON or not a JSON object",
                                    "unparsable tool call"),
    "unknown_tool":        CodeSpec("FAIL", False, "Called tool is not in the request's tool schemas",
                                    "unknown tool called"),
    "markup_text":         CodeSpec("FAIL", False, "Tool-call markup written as plain text with no parsed calls",
                                    "tool call as text"),
    "repeat_calls":        CodeSpec("FAIL", False, "Same tool call repeated 3 or more times", "same call 3+ times"),
    "repeat_text":         CodeSpec("FAIL", False, "Answer text is mostly a repeated chunk or line", "repeated text"),
    "repeat_thinking":     CodeSpec("FAIL", False, "Reasoning looped before token cap or empty answer",
                                    "looped in thinking"),
    "compaction_calls":    CodeSpec("FAIL", False, "Compaction response emitted tool calls", "calls in a compaction"),
    "compaction_short":    CodeSpec("FAIL", False, "Compaction summary shorter than the minimum token estimate",
                                    "compaction too short"),
    "compaction_headings": CodeSpec("FAIL", False, "Compaction summary missing too many required headings",
                                    "compaction headings missing"),
    "compaction_facts_low": CodeSpec("FAIL", False, "Compaction summary retains too few required facts",
                                     "compaction facts very low"),
    "judge_verdict":       CodeSpec("FAIL", False, "Judge final verdict does not match the expectation",
                                    "judge verdict wrong"),
    # WARN
    "intent_long":         CodeSpec("WARN", False, "Tool intent argument exceeds the character limit",
                                    "intent argument too long"),
    "markup_args":         CodeSpec("WARN", False, "Tool-call markup leaked into parsed tool arguments",
                                    "markup in arguments"),
    "path_dir":            CodeSpec("WARN", False, "Write or edit target path ends with a directory slash",
                                    "path is a directory"),
    "path_glob":           CodeSpec("WARN", False, "Glob characters used in a read, write, or edit path",
                                    "glob in a path"),
    "write_syntax":        CodeSpec("WARN", False, "Written file content fails syntax check for its extension",
                                    "invalid syntax written"),
    "schema":              CodeSpec("WARN", False, "Tool-call arguments fail JSON schema validation",
                                    "schema problem in arguments"),
    "call_twice":          CodeSpec("WARN", False, "Same tool call repeated twice", "same call twice"),
    "thinking_repeat":     CodeSpec("WARN", False, "Reasoning looped before recovering an answer", "thinking looped"),
    "reported_early":      CodeSpec("WARN", True, "Subagent emitted final report where recording called a tool",
                                    "subagent reported early"),
    "stopped":             CodeSpec("WARN", True,  "Main agent answered in text where recording called a tool",
                                    "stopped before the calls"),
    "text_for_call":       CodeSpec("WARN", True,  "Subagent answered in text where recording called a tool",
                                    "text where a call was due"),
    "report_parts":        CodeSpec("WARN", False, "Subagent final report lacks required parts",
                                    "report parts missing"),
    "off_pattern":         CodeSpec("WARN", True,  "First action category not taken by recording or reference models",
                                    "off first-step pattern"),
    "compaction_heading":  CodeSpec("WARN", False, "Compaction summary lacks a required heading",
                                    "compaction heading missing"),
    "compaction_preamble": CodeSpec("WARN", False, "Compaction summary has preamble text before the first heading",
                                    "compaction preamble"),
    "compaction_long":     CodeSpec("WARN", False, "Compaction summary exceeds 3x the recorded length",
                                    "compaction 3x too long"),
    "compaction_facts":    CodeSpec("WARN", False, "Compaction summary misses required facts or invents identifiers",
                                    "compaction facts or invented"),
    # Reference-free context checks
    "edit_no_match":       CodeSpec("WARN", False, "Edit old_string does not appear in any seen text of the file",
                                    "edit misses seen text"),
    "edit_unseen_file":    CodeSpec("WARN", False, "Edit targets a file never read or written in the session",
                                    "edit on an unseen file"),
    "path_unknown":        CodeSpec("WARN", False, "Read, edit, or grep path does not appear in session history",
                                    "path not seen in history"),
    "edit_noop":           CodeSpec("WARN", False, "Edit old_string is identical to new_string", "edit is a no-op"),
    # Reference view and non-replay validators
    "ref_diff":            CodeSpec("WARN", False, "Answer differs from the --reference run", "differs from reference"),
    "validator":           CodeSpec("FAIL/WARN", False, "Smoke or sanity validator failed (or recovered as WARN)",
                                    "validator failed"),
}


def compares_with_recording(code):
    """True when a note code compares the answer with the recording or reference models."""
    spec = CODES.get(code)
    return bool(spec and spec.compares_with_recording)


def make_note(code, text, items=None):
    """Build a structured note dict, validating that `code` belongs to CODES. `items` keeps the individual problems a
    schema note joins into its text, so they can be counted without parsing the text; every schema note carries them."""
    if code not in CODES:
        raise ValueError("unknown note code: %r" % (code,))
    note = {"code": code, "text": text}
    if items:
        note["items"] = list(items)
    return note


def dedupe_notes(notes):
    """Deduplicate note dicts by (code, text), preserving first-seen order."""
    out, seen = [], set()
    for n in notes:
        key = (n.get("code"), n.get("text"))
        if key not in seen:
            seen.add(key)
            out.append(n)
    return out


def notes_text(notes):
    """Display reason built by joining note texts with '; '."""
    return "; ".join(n["text"] for n in notes if n.get("text"))


_FAIL_PREFIXES = (
    (re.compile(r"^server: "), "error"),
    (re.compile(r"^cut at "), "length"),
    (re.compile(r"^Empty response"), "empty"),
    (re.compile(r"^tool call written as text$"), "markup_text"),
    (re.compile(r"^tool calls in a compaction:"), "compaction_calls"),
    (re.compile(r"^tool call .*: arguments are not "), "bad_json"),
    (re.compile(r"^tool .* is not in the request's tool schemas$"), "unknown_tool"),
    (re.compile(r"^same call .* repeated "), "repeat_calls"),
    (re.compile(r"^(?:text is mostly repeated|text repeats one line)"), "repeat_text"),
    (re.compile(r"^looped in thinking \("), "repeat_thinking"),
    (re.compile(r"^compaction summary too short"), "compaction_short"),
    (re.compile(r"^compaction lacks \d+ of \d+ headings:"), "compaction_headings"),
    (re.compile(r"^compaction: \d+/\d+ facts "), "compaction_facts_low"),
    (re.compile(r"^(?:final turn: no STATUS verdict$|got |description .* lacks )"), "judge_verdict"),
    (re.compile(r"^(?:Failed:|Failed on Strip:|Invalid JSON|Validator crash:|Logic Failed$)"), "validator"),
)

_WARN_PREFIXES = (
    (re.compile(r"^intent .* chars: tool not run"), "intent_long"),
    (re.compile(r"^markup: "), "markup_args"),
    (re.compile(r"^(?:write|edit) to a directory$"), "path_dir"),
    (re.compile(r"^glob in path \("), "path_glob"),
    (re.compile(r"^write .*(?:: not (?:JSON|Python|XML)$|: SyntaxError line )"), "write_syntax"),
    (re.compile(r"^schema: "), "schema"),
    (re.compile(r"^same call twice:"), "call_twice"),
    (re.compile(r"^thinking (?:repeated one line \d+ times|is mostly repeated )"), "thinking_repeat"),
    (re.compile(r"^reported early"), "reported_early"),
    (re.compile(r"^stopped:"), "stopped"),
    (re.compile(r"^text where the recording"), "text_for_call"),
    (re.compile(r"^final report lacks:"), "report_parts"),
    (re.compile(r"^off pattern:"), "off_pattern"),
    (re.compile(r"^compaction lacks heading "), "compaction_heading"),
    (re.compile(r"^text before '## "), "compaction_preamble"),
    (re.compile(r"^summary \d+(?:\.\d+)?x the recorded length$"), "compaction_long"),
    (re.compile(r"^compaction: (?:\d+/\d+ facts|\d+ invented)"), "compaction_facts"),
    (re.compile(r"^edit old_string not found in seen text: "), "edit_no_match"),
    (re.compile(r"^edit target not read or written in history: "), "edit_unseen_file"),
    (re.compile(r"^path not seen in history: "), "path_unknown"),
    (re.compile(r"^edit is a no-op \(old_string == new_string\): "), "edit_noop"),
    (re.compile(r"^Recovered from MarkDown Fence"), "validator"),
)

# The "schema: a; b (+2 more)" tail of a note built from more than MAX_SCHEMA_NOTES problems (fallback items only).
_SCHEMA_MORE_RE = re.compile(r" \(\+\d+ more\)$")


def notes_from_reason(verdict, reason, error=None, validator=False):
    """Fallback for old or un-regradable results without stored `notes`: map today's fail_reason prefixes to codes.
    A schema note gets the items its text carries; a problem folded into its "(+N more)" tail is not in the text, so
    it cannot be read back."""
    if verdict not in ("FAIL", "WARN"):
        return []
    if verdict == "FAIL":
        if error:
            return [make_note("error", str(reason or error))]
        text = (reason or "").strip()
        if not text:
            return []
        if validator:
            return [make_note("validator", text)]
        for rx, code in _FAIL_PREFIXES:
            if rx.match(text):
                return [make_note(code, text)]
        return [make_note("error", text)]
    text = (reason or "").strip()
    if not text:
        return []
    if validator:
        return [make_note("validator", text)]
    out = []
    for part in (p for p in text.split("; ") if p):
        matched = next((code for rx, code in _WARN_PREFIXES if rx.match(part)), None)
        if matched is not None:
            note = make_note(matched, part)
            if matched == "schema":
                note["items"] = [_SCHEMA_MORE_RE.sub("", part[len("schema: "):])]
            out.append(note)
        elif out and out[-1]["code"] == "schema":
            # schema notes join up to MAX_SCHEMA_NOTES problems with "; " inside one note
            out[-1]["text"] += "; " + part
            out[-1]["items"].append(_SCHEMA_MORE_RE.sub("", part))
    return out


def result_notes(m):
    """Structured notes of a result dict: stored `notes` when present, else derived from `fail_reason`."""
    notes = m.get("notes")
    if notes is not None:
        return notes
    return notes_from_reason(m.get("eval_result"), m.get("fail_reason"), error=m.get("error"))


def calls_from(metrics):
    """The tool calls of a stored or live answer (the OpenAI ``tool_calls`` list), [] when it made none."""
    return metrics.get("tool_calls") or []


def _content(metrics):
    """The answer's text without the tool-call JSON that the runner appends to ``text``."""
    if metrics.get("content") is not None:
        return metrics["content"]
    return metrics.get("text") or ""


def entry_key(entry):
    """Stable key of a fixture entry in the checks sidecar: <stream>/<epoch>/<kind>/<turn>
    (e.g. main/0/turn/3, main/0/compaction/-)."""
    turn = entry.get("turn")
    return "%s/%s/%s/%s" % (entry.get("stream", ""), entry.get("epoch") or 0, entry.get("kind", "turn"),
                            "-" if turn is None else turn)


def _call_args(call):
    """(name, args or None, problem or None): the arguments parsed, or why they are unusable."""
    fn = call.get("function") or {}
    name = fn.get("name") or ""
    try:
        args = json.loads(fn.get("arguments") or "")
    except (json.JSONDecodeError, TypeError):
        return name, None, "tool call %s: arguments are not valid JSON" % (name or "?")
    if not isinstance(args, dict):
        return name, None, "tool call %s: arguments are not a JSON object" % (name or "?")
    return name, args, None


_JSON_TYPES = {
    "string": lambda v: isinstance(v, str),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "integer": lambda v: (isinstance(v, int) and not isinstance(v, bool)) or (isinstance(v, float) and v.is_integer()),
    "boolean": lambda v: isinstance(v, bool),
    "array": lambda v: isinstance(v, list),
    "object": lambda v: isinstance(v, dict),
    "null": lambda v: v is None,
}


def _json_type(v):
    return ("null" if v is None else "boolean" if isinstance(v, bool) else "string" if isinstance(v, str)
            else "array" if isinstance(v, list) else "object" if isinstance(v, dict) else "number")


def markup_leak(text):
    """The first tool-call markup fragment written into a text, or None."""
    return _MARKUP_RE.search(text or "")


def schema_problems(schema, value, path=""):
    """Plain-words problems of a JSON value against a (simple) JSON schema: missing required keys, unknown keys of
    closed objects, wrong types, values outside an enum. Unknown schema keywords are ignored."""
    out = []
    if not isinstance(schema, dict):
        return out
    for key in ("anyOf", "oneOf"):
        if schema.get(key):
            if not any(not schema_problems(s, value, path) for s in schema[key]):
                out.append("%s: matches none of the allowed shapes" % (path or "arguments"))
            return out
    want = schema.get("type")
    if want is not None:
        wants = want if isinstance(want, list) else [want]
        if not any(_JSON_TYPES.get(w, lambda v: True)(value) for w in wants):
            what = "%s: %s, expected %s" % (path or "arguments", _json_type(value), "/".join(wants))
            if isinstance(value, str) and "array" in wants:
                what = "%s: JSON string, expected array" % (path or "arguments")
            return [what]
    if "enum" in schema and value not in schema["enum"]:
        out.append("%s: %r not in the allowed values" % (path or "arguments", value))
    if isinstance(value, dict):
        props = schema.get("properties") or {}
        for key in schema.get("required") or []:
            if key not in value:
                out.append("%smissing required %r" % (path + ": " if path else "", key))
        for key, v in value.items():
            sub = "%s.%s" % (path, key) if path else key
            if key in props:
                if v is None and key not in (schema.get("required") or []):
                    continue  # omp strips null optionals
                out += schema_problems(props[key], v, sub)
            elif schema.get("additionalProperties") is False:
                out.append("%sunknown key %r (omp drops it)" % (path + ": " if path else "", key))
    elif isinstance(value, list) and isinstance(schema.get("items"), dict):
        for i, v in enumerate(value[:20]):
            out += schema_problems(schema["items"], v, "%s[%d]" % (path or "arguments", i))
    return out


def _repetition(content):
    """A reason when a long text is mostly one repeated chunk, else None."""
    return repetition_reason(measure_repetition(content))


def _format_thinking_repeat(rep, line_fmt, zlib_fmt):
    """Format a thinking repetition threshold breach with `line_fmt` or `zlib_fmt`, or None."""
    hit = repetition_kind(rep, prefer_line=True)
    if hit is None:
        return None
    kind, val = hit
    return (line_fmt if kind == "line" else zlib_fmt) % val


def _thinking_loop_detail(rep):
    """Short phrase describing a thinking repetition threshold breach, or None."""
    return _format_thinking_repeat(rep, "line repeated %d times", "compresses to %.1f%%")


def _thinking_warn_note(rep):
    """WARN note when thinking crossed repetition thresholds before recovering, else None."""
    msg = _format_thinking_repeat(rep, "thinking repeated one line %d times",
                                  "thinking is mostly repeated (compresses to %.1f%%)")
    return make_note("thinking_repeat", msg) if msg is not None else None


def _heading_present(content, name):
    return re.search(r"^##(?!#)[ \t]*%s[ \t:]*$" % re.escape(name).replace(r"\ ", r"[ \t]+"), content,
                     re.M | re.I) is not None


def _invented_summary(inv):
    """Format up to 5 invented identifiers for compaction note text."""
    if not inv:
        return ""
    shown = ", ".join(inv[:5])
    if len(inv) > 5:
        shown += " (+%d more)" % (len(inv) - 5)
    return " (%s)" % shown


def _grade_compaction(case, content, checks, metrics=None):
    """(verdict, notes) problems of a compaction summary, or None when it is fine. Stores ``metrics["compaction"]``."""
    fixture = case.get("fixture")
    entry = case["entry"]
    score = compaction.score_compaction(
        case, content, checks, cwd=entry_cwd(fixture, entry), entry_key=entry_key(entry),
    )
    if metrics is not None:
        metrics["compaction"] = score
    est = len(content) / CHARS_PER_TOKEN
    if est < COMPACTION_MIN_TOKENS:
        return "FAIL", [make_note("compaction_short", "compaction summary too short (~%d tokens)" % est)]
    heads = (checks.get("compaction") or {}).get("headings") or []
    notes = []
    if heads:
        missing = [h for h in heads if not _heading_present(content, h)]
        need = (checks.get("compaction") or {}).get("min_headings", len(heads) - 2)
        if len(heads) - len(missing) < need:
            msg = "compaction lacks %d of %d headings: %s" % (len(missing), len(heads), ", ".join(missing))
            return "FAIL", [make_note("compaction_headings", msg)]
        if missing:
            notes.append(make_note("compaction_heading", "compaction lacks heading %s" % ", ".join(missing)))
        m = re.search(r"^##(?!#)[ \t]*%s" % re.escape(heads[0]), content, re.M | re.I)
        if m and content[:m.start()].strip():
            notes.append(make_note("compaction_preamble", "text before '## %s'" % heads[0]))
    rec = len((case["entry"].get("recorded_answer") or {}).get("content") or "")
    if rec and len(content) > COMPACTION_MAX_RATIO * rec:
        notes.append(make_note("compaction_long", "summary %.1fx the recorded length" % (len(content) / rec)))
    req, found, inv = score["required"], score["found"], score["invented"]
    inv_text = _invented_summary(inv)
    if req > 0:
        ratio = found / req
        if ratio < COMPACTION_FACT_FAIL_RATIO:
            notes.append(make_note(
                "compaction_facts_low",
                "compaction: %d/%d facts (<%d%%), %d invented%s" % (
                    found, req, round(100 * COMPACTION_FACT_FAIL_RATIO), len(inv), inv_text),
            ))
        elif ratio < COMPACTION_FACT_WARN_RATIO or inv:
            notes.append(make_note(
                "compaction_facts",
                "compaction: %d/%d facts, %d invented%s" % (found, req, len(inv), inv_text),
            ))
    elif inv:
        notes.append(make_note("compaction_facts", "compaction: %d invented%s" % (len(inv), inv_text)))
    if not notes:
        return None
    verdict = "FAIL" if any(CODES[n["code"]].verdict == "FAIL" for n in notes) else "WARN"
    return verdict, notes


def _report_spec(case, checks):
    for spec in checks.get("reports") or []:
        pre = spec.get("stream_prefix") or ""
        if str(case["entry"].get("label", "")).startswith(pre) or str(case.get("stream", "")).startswith(pre):
            return spec
    return None


def _report_missing(spec, content):
    """Names of the required parts a final report lacks."""
    out = []
    for req in spec.get("require") or []:
        if not any(re.search(rx, content) for rx in req.get("any") or []):
            out.append(req["name"])
    return out


TEXT_ONLY = "<text>"   # the "first tool" of an answer without tool calls


def first_tool(names):
    """The first tool name of an answer, or "<text>" when it called none."""
    return names[0] if names else TEXT_ONLY


_LOOK_TOOLS = {"read", "grep", "find", "eval", "lsp", "glob", "ls", "bash"}
_CHANGE_TOOLS = {"write", "edit"}
_CATEGORY_OF = {"wait": "wait", "task": "delegate", "todo": "plan"}


_PATH_TOOLS = {"mkdir", "touch", "rm", "mv", "cp", "tee"}
_GIT_MUTATING = {"add", "commit", "rm", "mv", "checkout", "reset", "apply", "stash", "restore", "switch",
                 "cherry-pick", "revert"}


def _scratch(path, in_tmp=False):
    """True for a path under /tmp or $TMPDIR (or /dev/null); a relative path counts when the last `cd` went there."""
    if path.startswith(("/tmp/", "$TMPDIR/", "${TMPDIR}/", "/dev/null")) or path in ("/tmp", "$TMPDIR", "${TMPDIR}"):
        return True
    return in_tmp and not path.startswith(("/", "~", "$"))


def bash_changes_files(command):
    """True when a bash command line modifies the workspace (conservative: scripts that write files stay False).
    Counts: `dotnet new|add|sln add`, `git add|commit|...`, `sed|perl -i`, mkdir/touch/rm/mv/cp/tee unless every path
    argument is under /tmp, and `cat|printf|echo ... > FILE` (hand-made content) to a non-/tmp file. Output captured
    from other commands (`dotnet run > out.tsv`) is inspection, so it stays False."""
    cmd = HEREDOC.sub(r"\3", command)
    cmd = QUOTED.sub(unquote, cmd)
    in_tmp = False   # the last `cd` went under /tmp
    for seg in SEGMENTS.split(cmd):
        words = seg.split()
        if not words:
            continue
        w, rest = words[0], words[1:]
        if w == "cd":
            target = rest[0] if rest else "~"
            if target.startswith(("/", "~", "$")) or not rest:
                in_tmp = _scratch(target)
            continue
        if w == "dotnet" and rest[:1] in (["new"], ["add"]):
            return True
        if w == "dotnet" and rest[:1] == ["sln"] and "add" in rest:
            return True
        if w == "git" and rest[:1] and rest[0] in _GIT_MUTATING:
            return True
        if w in ("sed", "perl") and any(re.fullmatch(r"-\w*i\w*", x) for x in rest):
            return True
        if w in _PATH_TOOLS:
            paths = [x for x in rest if not x.startswith("-")]
            if not (paths and all(_scratch(x, in_tmp) for x in paths)):
                return True
        if w in ("cat", "printf", "echo"):
            if any(not _scratch(t, in_tmp) for t in REDIRECT.findall(seg)):
                return True
    return False


def tool_category(calls):
    """The kind of step an answer takes, from its FIRST tool call (a raw tool_calls list): `look` (read, grep, find,
    eval, lsp, glob, ls, bash), `wait` (wait, or a read of a proc:// path), `change` (write, edit, or a bash command that modifies files; a write or edit under /tmp is scratch: `look`), `delegate` (task),
    `plan` (todo), "<text>" without calls, any other tool name as is. Good models differ in which look tool they
    pick, so the pattern check compares categories, not tool names."""
    if not calls:
        return TEXT_ONLY
    fn = calls[0].get("function") or {}
    name = fn.get("name") or ""
    if name == "read":
        try:
            path = json.loads(fn.get("arguments") or "").get("path")
        except (ValueError, TypeError, AttributeError):
            path = None
        return "wait" if isinstance(path, str) and path.startswith("proc://") else "look"
    if name == "bash":
        try:
            command = json.loads(fn.get("arguments") or "").get("command")
        except (ValueError, TypeError, AttributeError):
            command = None
        return "change" if isinstance(command, str) and bash_changes_files(command) else "look"
    if name in _LOOK_TOOLS:
        return "look"
    if name in _CHANGE_TOOLS:
        try:
            path = json.loads(fn.get("arguments") or "").get("path")
        except (ValueError, TypeError, AttributeError):
            path = None
        return "look" if isinstance(path, str) and _scratch(path) else "change"   # a scratch script is not a change
    return _CATEGORY_OF.get(name, name)


def _strip_intent(tool_schema, args, checks):
    """(schema, args, problem or None) without omp's intent field (checks "intent_field", e.g. "i"). omp injects the
    field into every tool schema and strips it from the arguments before validating, so a missing or extra one is
    harmless; one longer than "intent_max" makes omp refuse to run the tool. Without "intent_field" in the sidecar
    nothing is changed."""
    field = checks.get("intent_field")
    schema = tool_schema or {}
    if not field:
        return schema, args, None
    if isinstance(schema.get("properties"), dict):
        schema = dict(schema, properties={k: v for k, v in schema["properties"].items() if k != field},
                      required=[k for k in schema.get("required") or [] if k != field])
    rest = {k: v for k, v in args.items() if k != field}
    limit = checks.get("intent_max")
    v = args.get(field)
    if limit and isinstance(v, str) and len(v) > limit:
        return schema, rest, "intent %s over %d chars: tool not run" % (field, limit)
    return schema, rest, None


_GLOB_RE = re.compile(r"[*?\[]")
_LEAK_RE = re.compile(r"<parameter=|<function=|</parameter|</function|</?tool_call>")
_XML_EXT = (".xml", ".csproj", ".slnx", ".props", ".targets")


_TARGET_FILE_TOOLS = ("read", "write", "edit")
_TARGET_PATH_TOOLS = ("grep", "find", "glob", "ls", "search", "lsp")
_SH_HEREDOC = re.compile(r"<<-?\s*(?:'([^'\n]+)'|\"([^\"\n]+)\"|\\?([A-Za-z_][A-Za-z0-9_]*))")
_SH_QUOTED = re.compile(r"'[^']*'|\"(?:\\.|[^\"\\])*\"")
_SH_WRAPPERS = ("sudo", "time", "env", "nohup", "command", "exec")
_SH_ASSIGN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")


def _strip_heredocs(command):
    """The command without heredoc bodies (the lines after `<<WORD` up to the closing WORD line; all the rest when
    the terminator is missing)."""
    lines = command.split("\n")
    out = []
    i = 0
    while i < len(lines):
        line = lines[i]
        out.append(line)
        i += 1
        tags = [m.group(1) or m.group(2) or m.group(3) for m in _SH_HEREDOC.finditer(line)]
        for tag in tags:
            while i < len(lines) and lines[i].strip() != tag:
                i += 1
            i += 1  # the closing line (or past the end)
    return "\n".join(out)


def _newlines_to_semicolons(command):
    """Unquoted newlines become `;` (shlex would treat them as plain whitespace); a trailing backslash joins lines."""
    out, quote, i = [], None, 0
    while i < len(command):
        c = command[i]
        if quote:
            if c == "\\" and quote == '"' and i + 1 < len(command):
                out.append(c)
                i += 1
                c = command[i]
            elif c == quote:
                quote = None
        elif c in "'\"":
            quote = c
        elif c == "\\" and i + 1 < len(command):
            if command[i + 1] == "\n":
                i += 2
                continue
            out.append(c)
            i += 1
            c = command[i]
        elif c == "\n":
            c = ";"
        out.append(c)
        i += 1
    return "".join(out)


def _first_words(segments):
    words = set()
    for parts in segments:
        i = 0
        while i < len(parts):
            w = parts[i]
            if _SH_ASSIGN.match(w) or w in _SH_WRAPPERS or w in ("(", "{", ")", "}", "!"):
                i += 1
                continue
            break
        if i < len(parts):
            w = parts[i].lstrip("({")
            base = os.path.basename(w.rstrip("/")) if w else ""
            if base and base not in (")", "}"):
                words.add(base)
    return words


def programs(command):
    """The sorted set of programs a shell command runs: the first word of each command, split on unquoted ; && || |
    & and newlines, heredoc bodies dropped, leading VAR=value and sudo/time/env/... skipped, basename only."""
    if not isinstance(command, str):
        return ()
    command = _strip_heredocs(command)
    try:
        command = _newlines_to_semicolons(command)
        lex = shlex.shlex(command, posix=True, punctuation_chars=True)
        lex.whitespace_split = True
        lex.commenters = ""
        tokens = list(lex)
        segments, cur = [], []
        for tok in tokens:
            if tok and set(tok) <= set(";&|"):
                segments.append(cur)
                cur = []
            else:
                cur.append(tok)
        segments.append(cur)
    except ValueError:
        plain = _SH_QUOTED.sub(" ", command)
        segments = [seg.split() for seg in re.split(r"\n|;|&&|\|\||\||&", plain)]
    return tuple(sorted(_first_words(segments)))


def target(call):
    """What a call acts on, for target matching: (kind, value). read/write/edit: the file (no `:N-M` range, no
    whitespace); bash: the programs run; grep/find/glob/ls: the `path` argument, else nothing; others: nothing."""
    name = (call.get("function") or {}).get("name") or "?"
    _, args, _ = _call_args(call)
    args = args or {}
    if name in _TARGET_FILE_TOOLS:
        return "file", normalize_path(args.get("path"))
    if name == "bash":
        return "programs", programs(args.get("command"))
    if name in _TARGET_PATH_TOOLS and isinstance(args.get("path"), str) and args["path"].strip():
        return "path", args["path"].strip()
    return "none", None


def entry_cwd(fixture, entry):
    """The working directory from the fixture's system messages for `entry`, or ''."""
    if not fixture or not entry:
        return ""
    cache = fixture.get("_entry_cwd_cache")
    if cache is None:
        cache = fixture["_entry_cwd_cache"] = {}
    pool = fixture.get("messages") or []
    for mid in entry.get("messages") or []:
        if mid in cache:
            if cache[mid]:
                return cache[mid]
            continue
        if 0 <= mid < len(pool):
            txt = message_text(pool[mid])
            m = context_checks.CWD_RE.search(txt) if txt else None
            cwd = m.group(1).rstrip("/") if m else ""
            cache[mid] = cwd
            if cwd:
                return cwd
    return ""


def _path_matches(a, b):
    """True when normalized path `a` equals `b` or one is a parent directory of the other."""
    return a in (b, ".") or b == "." or b.startswith(a + "/") or a.startswith(b + "/")


def check_accepted_target(calls, acc_targets, cwd=""):
    """Return ``(accepted_tool, on_target)`` for a replay turn's tool calls against one turn's ``accepted_targets``."""
    if not calls or not isinstance(acc_targets, dict):
        return None, None
    first = calls[0]
    name = (first.get("function") or {}).get("name") or ""
    acc_tools = acc_targets.get("tools") or []
    accepted_tool = (name in acc_tools) if acc_tools else None

    kind, val = target(first)
    on_target = None
    if kind == "file":
        nv = normalize_target_path(val, cwd=cwd)
        acc_files = acc_targets.get("file") or []
        if nv and acc_files:
            on_target = any(nv == normalize_target_path(a, cwd=cwd) for a in acc_files)
    elif kind == "programs":
        acc_progs = acc_targets.get("programs") or []
        if val and acc_progs:
            sv = set(val)
            on_target = any(sv <= set(a) or set(a) <= sv for a in acc_progs if a)
    elif kind == "path":
        nv = normalize_target_path(val, cwd=cwd)
        acc_paths = acc_targets.get("path") or []
        if nv and acc_paths:
            on_target = any(_path_matches(nv, normalize_target_path(a, cwd=cwd)) for a in acc_paths)
    return accepted_tool, on_target


def _path_notes(tools, name, args):
    """WARN notes for the path argument of a read/write/edit call (tools whose schema has a "path" property): a
    directory given to write/edit, or glob characters. omp's "path:58-60" line-range suffix on read is fine."""
    props = (tools.get(name) or {}).get("properties")
    if name not in ("read", "write", "edit") or not isinstance(props, dict) or "path" not in props:
        return []
    path = args.get("path")
    if not isinstance(path, str):
        return []
    if name != "read" and path.endswith("/"):
        return [make_note("path_dir", "%s to a directory" % name)]
    if _GLOB_RE.search(path):
        return [make_note("path_glob", "glob in path (%s)" % name)]
    return []


def _write_notes(name, args):
    """WARN note when the content of a write is plainly wrong for the file's extension (.json, .py, XML files)."""
    path, content = args.get("path"), args.get("content")
    if name != "write" or not isinstance(path, str) or not isinstance(content, str):
        return []
    base = path.rsplit("/", 1)[-1]
    ext = os.path.splitext(base.split(":")[0])[1].lower()
    if ext == ".json":
        try:
            json.loads(content)
        except ValueError:
            return [make_note("write_syntax", "write %s: not JSON" % base)]
    elif ext == ".py":
        try:
            ast.parse(content)
        except SyntaxError as e:
            return [make_note("write_syntax", "write %s: SyntaxError line %s" % (base, e.lineno))]
        except ValueError:
            return [make_note("write_syntax", "write %s: not Python" % base)]
    elif ext in _XML_EXT:
        if not content.lstrip("\ufeff \t\r\n").startswith("<"):
            return [make_note("write_syntax", "write %s: not XML" % base)]
    return []


def _leak_clean(value):
    """(value without the keys that carry leaked tool-call markup, whether anything leaked), at any depth. A key leaks
    when it contains markup or a newline; a string value leaks when it matches the markup (the value is kept)."""
    if isinstance(value, str):
        return value, bool(_LEAK_RE.search(value))
    if isinstance(value, list):
        out = [_leak_clean(v) for v in value]
        return [v for v, _ in out], any(f for _, f in out)
    if isinstance(value, dict):
        kept, leaked = {}, False
        for k, v in value.items():
            if "\n" in k or _LEAK_RE.search(k):
                leaked = True
                continue
            kept[k], f = _leak_clean(v)
            leaked = leaked or f
        return kept, leaked
    return value, False


def _tools_phrase(names):
    return ",".join(names) if names else "text"


def schema_tool_names(entry):
    return [(t.get("function") or {}).get("name", "") for t in entry.get("tools") or []]


def grade(case, metrics):
    """(verdict, reason) of a finished replay request. Sets metrics["tool_names"], metrics["matches_recorded"],
    metrics["in_line"], and metrics["notes"] (list of {"code", "text"} dicts for FAIL/WARN, "items" additionally on the
    schema note; [] on PASS).

    FAIL (clearly broken): cut at the token cap (finish_reason "length"), empty answer, tool-call arguments that are
    not a JSON object, a tool name outside the request's schemas, tool-call markup written as text, the same call 3+
    times or mostly repeated text, a compaction with tool calls / too short / missing most of the required headings.
    WARN (real but recoverable): a write/edit to a directory path, a glob in a read/write/edit path, a write whose
    content is not valid for its extension (.json, .py, XML files), a first step (look / wait / change / delegate / plan / text) that no reference model took there,
    schema problems in the arguments, tool-call markup leaked into the arguments (parser), the same call twice, text where the recording
    called a tool unless a reference model also answered in text there (main: stopped; subagent: reported early), a final report without its required parts, a compaction
    missing a heading or wrapped in preamble or 3x the recorded length. Otherwise PASS; the reason only says how it
    compares with the recording. The fixture's sidecar (``case["fixture"]["checks"]``) holds the expectations that
    belong to one conversation (headings, report parts); the judge suite's final request is graded on its verdict.
    """
    def finish(verdict, note_list, reason=None):
        deduped = dedupe_notes(note_list)
        metrics["notes"] = deduped
        return verdict, (notes_text(deduped) if reason is None else reason)

    entry = case["entry"]
    calls = calls_from(metrics)
    names = [(c.get("function") or {}).get("name", "") for c in calls]
    recorded = case["recorded_tools"]
    metrics.pop("context", None)
    metrics.pop("cut_in", None)
    metrics.pop("compaction", None)
    metrics["tool_names"] = names
    metrics["matches_recorded"] = sorted(names) == sorted(recorded)
    content = _content(metrics)
    checks = (case["fixture"] or {}).get("checks") or {}
    category = tool_category(calls)
    ek = entry_key(entry)
    accepted = (checks.get("accepted") or {}).get(ek)
    metrics["in_line"] = (category == "look" or category in accepted) if accepted is not None else None
    acc_targets = (checks.get("accepted_targets") or {}).get(ek)
    metrics["accepted_tool"], metrics["on_target"] = check_accepted_target(
        calls, acc_targets, cwd=entry_cwd(case.get("fixture"), entry))
    if metrics.get("error"):
        return finish("FAIL", [make_note("error", str(metrics["error"]))])
    if metrics.get("finish_reason") == "length":
        cap = (metrics.get("usage") or {}).get("completion_tokens") or metrics.get("tokens") \
            or entry["params"].get("max_completion_tokens")
        what = "a tool call" if calls else "text" if content.strip() else "thinking"
        metrics["cut_in"] = what
        if what == "thinking":
            detail = _thinking_loop_detail(metrics.get("reasoning_repeat"))
            if detail:
                return finish("FAIL", [make_note("repeat_thinking",
                                                 "looped in thinking (%s), cut at %s tokens" % (detail, cap))])
        return finish("FAIL", [make_note("length", "cut at %s tokens (%s)" % (cap, what))])
    if not content.strip() and not calls:
        if (metrics.get("reasoning_chars") or 0) > 0 or metrics.get("reasoning_repeat") is not None:
            metrics["cut_in"] = "thinking"
            detail = _thinking_loop_detail(metrics.get("reasoning_repeat"))
            if detail:
                return finish("FAIL", [make_note("repeat_thinking",
                                                 "looped in thinking (%s), empty answer" % detail)])
            extra = ", only reasoning"
        else:
            extra = ""
        return finish("FAIL", [make_note("empty", "Empty response (no content and no tool calls%s)" % extra)])
    allowed = set(schema_tool_names(entry))
    parsed = []
    for c in calls:
        name, args, problem = _call_args(c)
        if problem:
            return finish("FAIL", [make_note("bad_json", problem)])
        if name not in allowed:
            return finish("FAIL", [make_note("unknown_tool", "tool %r is not in the request's tool schemas" % name)])
        parsed.append((name, args))
    if not calls and markup_leak(content):
        return finish("FAIL", [make_note("markup_text", "tool call written as text")])
    seen = collections.Counter((n, json.dumps(a, sort_keys=True)) for n, a in parsed)
    (top_key, top_n), = seen.most_common(1) if seen else [(("", ""), 0)]
    if top_n >= REPEAT_CALL_FAIL:
        return finish("FAIL", [make_note("repeat_calls", "same call %s repeated %d times" % (top_key[0], top_n))])
    rep = _repetition(content)
    if rep:
        return finish("FAIL", [make_note("repeat_text", rep)])
    thinking_warn = _thinking_warn_note(metrics.get("reasoning_repeat"))
    if case["kind"] == "compaction":
        if calls:
            return finish("FAIL", [make_note("compaction_calls", "tool calls in a compaction: %s" % ",".join(names))])
        comp = _grade_compaction(case, content, checks, metrics)
        if comp and comp[0] == "FAIL":
            return finish(*comp)
        comp_notes = list(comp[1]) if comp else []
        if thinking_warn:
            comp_notes.append(thinking_warn)
        return finish("WARN", comp_notes) if comp_notes else finish("PASS", [], "")
    expect = (case["fixture"].get("judge") or {}).get("expect")
    if entry.get("judge_final") and expect and not calls:
        # the judge's final request: the verdict is graded, not just the (empty) tool list
        ok, why = judge_verdict_check(expect, content)
        if not ok:
            return finish("FAIL", [make_note("judge_verdict", why)])
        return finish("WARN", [thinking_warn]) if thinking_warn else finish("PASS", [], "")

    notes = []
    tools = {(t.get("function") or {}).get("name"): (t.get("function") or {}).get("parameters")
             for t in entry.get("tools") or []}
    problems = []
    intent = []
    leaked = []
    for name, args in parsed:
        args, leak = _leak_clean(args)
        if leak and name not in leaked:
            leaked.append(name)
        schema, rest, bad = _strip_intent(tools.get(name), args, checks)
        if bad:
            intent.append(make_note("intent_long", bad))
        problems += ["%s %s" % (name, p) for p in schema_problems(schema, rest)]
    notes += intent[:1]
    notes += [make_note("markup_args", "markup: tool-call markup leaked into %s arguments (parser)" % n)
              for n in leaked]
    for name, args in parsed:
        notes += _path_notes(tools, name, args) + _write_notes(name, args)
    ctx_counts, ctx_findings = context_checks.check_case(case, parsed)
    if ctx_counts.get("checked"):
        metrics["context"] = ctx_counts
    notes += [make_note(code, text) for code, text in ctx_findings]
    if problems:
        tail = " (+%d more)" % (len(problems) - MAX_SCHEMA_NOTES) if len(problems) > MAX_SCHEMA_NOTES else ""
        notes.append(make_note("schema", "schema: " + "; ".join(problems[:MAX_SCHEMA_NOTES]) + tail, items=problems))
    if top_n == 2:
        notes.append(make_note("call_twice", "same call twice: %s" % top_key[0]))
    spec = _report_spec(case, checks) if case["stream"] != "main" else None
    if not calls:
        if recorded and accepted is not None and TEXT_ONLY in accepted:
            pass   # a reference model also answered in text here
        elif recorded:
            if spec is not None and re.search(spec.get("detect") or "$^", content):
                notes.append(make_note("reported_early", "reported early (recorded %s)" % _tools_phrase(recorded)))
            elif case["stream"] == "main":
                notes.append(make_note(
                    "stopped", "stopped: text where the agent continued (recorded %s)" % _tools_phrase(recorded)))
            else:
                notes.append(make_note("text_for_call", "text where the recording called %s" % _tools_phrase(recorded)))
        elif spec is not None:
            missing = _report_missing(spec, content)
            if missing:
                notes.append(make_note("report_parts", "final report lacks: %s" % ", ".join(missing)))
    if metrics["in_line"] is False and not (recorded and not calls):
        notes.append(make_note(
            "off_pattern", "off pattern: %s (reference models: %s)" % (category, "/".join(accepted))))
    if thinking_warn:
        notes.append(thinking_warn)
    if notes:
        return finish("WARN", notes)
    if metrics["matches_recorded"]:
        return finish("PASS", [], "same as recorded: %s" % _tools_phrase(sorted(names)))
    summary = "other tools: " + ",".join(names) if names else "text"
    return finish("PASS", [], "%s (recorded %s)" % (summary, _tools_phrase(recorded)))
