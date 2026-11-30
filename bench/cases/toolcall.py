"""Tool-call cases (--suite toolcall): sixteen generic checks of the tool-call path (the chat template, the server's
parser, JSON escaping of code in arguments, restraint, parallel and dependent calls, tool results, markup leaks),
graded by validators alone (no judge model). Grading is smoke.evaluate_response, as for smoke and sanity."""

import json
import re

from ..utils import safe_json
from . import grading
from .sanity import tool_calls_in
from .smoke import regrade_cases


def calls_of(metrics, text=""):
    """[(name, arguments dict)] of an answer's tool calls: the assembled list the transport stored in the metrics when
    it is there, else re-parsed out of the combined text (sanity.tool_calls_in), so a stored state whose calls were only
    ever in its text still grades. Arguments that are not a JSON object come back as {}."""
    raw = (metrics or {}).get("tool_calls")
    if not raw:
        return tool_calls_in(text or "")
    out = []
    for c in raw:
        fn = c.get("function") or {}
        args = safe_json(fn.get("arguments") or "{}")
        out.append((fn.get("name"), args if isinstance(args, dict) else {}))
    return out


_CONTROL_NAMES = {"\n": "newline", "\r": "carriage return", "\t": "tab", "\0": "null", "\x0b": "vertical tab",
                  "\x0c": "form feed", "\x08": "backspace", "\x1b": "escape", "\x1f": "unit separator"}


def _char_name(ch):
    """A character the way a failure message says it: its name for a control character, repr when printable, the code
    point otherwise."""
    if ch in _CONTROL_NAMES:
        return _CONTROL_NAMES[ch]
    if ch.isprintable():
        return repr(ch)
    return "\\u%04x" % ord(ch)


def content_diff(expected, got, label="content"):
    """The first difference between the text a tool-call argument was supposed to carry exactly and the one it carries,
    worded so it points at the cause: 'content differs at char 412: expected '\\n' got newline'. A text that is the
    right beginning says 'content truncated after N of M chars'; equal texts say nothing."""
    if expected == got:
        return ""
    if not got:
        return "%s is empty, expected %d chars" % (label, len(expected))
    if not expected:
        return "%s is empty in the prompt but the call carries %d chars" % (label, len(got))
    if expected.startswith(got):
        return "%s truncated after %d of %d chars" % (label, len(got), len(expected))
    if got.startswith(expected):
        return "%s has %d extra chars after char %d (expected %d in all)" % (
            label, len(got) - len(expected), len(expected) - 1, len(expected))
    i = 0
    while expected[i] == got[i]:
        i += 1
    return "%s differs at char %d: expected %r got %s" % (label, i, expected[i], _char_name(got[i]))


def _tool(name, description, properties, required):
    """A function tool with a closed argument object (unknown keys are a problem worth grading)."""
    return {"type": "function",
            "function": {"name": name, "description": description,
                         "parameters": {"type": "object", "properties": properties,
                                        "required": list(required), "additionalProperties": False}}}


_WRITE_FILE = _tool("write_file", "Create or overwrite one file with the content given.",
                    {"path": {"type": "string", "description": "Workspace-relative path of the file to write"},
                     "content": {"type": "string", "description": "The whole content of the file"}},
                    ["path", "content"])

_READ_FILE = _tool("read_file", "Read a whole file and return its content.",
                   {"path": {"type": "string", "description": "Workspace-relative path of the file to read"}},
                   ["path"])

# --- 1 · exact content of a 40-line Python file (quotes, backslashes, \n inside strings, f-strings, a regex) --------


def _py_source():
    """The 40 lines TL01 asks for, built here so the prompt, the mock server and the validator all use the same text
    and the validator can say which character is wrong."""
    lines = [
        "import os",
        "import re",
        "import sys",
        "import json",
        "import time",
        "from pathlib import Path",
        "",
        'DEFAULT_HOST = "127.0.0.1"',
        "DEFAULT_PORT = 8080",
        "MAX_RETRIES = 3",
        'SEPARATOR = "\\t"',
        'SPLIT_ON = "\\n\\n"',
        "GREETING = \"it's fine\"",
        'RE_TS = re.compile(r"^(\\d{4})-(\\d{2})-(\\d{2})$")',
        'RE_WIN = re.compile(r"^[A-Z]:\\\\.*$")',
        "",
        "def load_config(path):",
        '    text = Path(path).read_text(encoding="utf-8")',
        "    if not text.strip():",
        '        raise ValueError("empty file: %r" % path)',
        "    return json.loads(text)",
        "",
        "def format_run(run, host=DEFAULT_HOST, port=DEFAULT_PORT):",
        '    """Return \'user@host:port run-id\' with the parts joined by a tab."""',
        "    return f\"{run['user']}@{host}:{port}\\t{run['id']}\"",
        "",
        "def ts_is_valid(text):",
        '    return bool(RE_TS.match(text or ""))',
        "",
        "def make_report(runs, title='Runs'):",
        '    out = ["# %s (%d runs)" % (title, len(runs)), ""]',
        "    for run in runs:",
        '        out.append("- %s" % format_run(run))',
        '    return "\\n".join(out) + "\\n"',
        "",
        "def wait_backoff(attempt):",
        "    return min(30, 2 ** attempt)",
        "",
        'if __name__ == "__main__":',
        "    print(make_report([]))",
    ]
    return "\n".join(lines) + "\n"


TL01_PATH = "src/config_loader.py"
TL01_CONTENT = _py_source()

# --- 2 · the same with a Windows path and a JSON file full of escaped quotes --------------------------------------


def _routing_text():
    """The JSON document TL02 asks for, with a string carrying escaped quotes and another carrying backslashes."""
    doc = {"routes": [{"path": "/api/v1", "handler": "auth", "note": 'he said "deploy", not "revert"'},
                      {"path": "/api/v2", "handler": "billing", "note": "keep the backslash-n: \\t and \\n"}],
           "node": "C:\\tools\\node\\node.exe",
           "retry": {"times": 2, "codes": [502, 503]}}
    return json.dumps(doc, indent=2, ensure_ascii=False) + "\n"


TL02_PATH = "C:\\Users\\dev\\agent\\routing.json"
TL02_CONTENT = _routing_text()

# The shared write_file says "workspace-relative", which an absolute Windows path contradicts: a model that obeys the
# schema and writes `routing.json` is right, so TL02 gets a path field that takes the path as given.
_WRITE_FILE_ANY_PATH = _tool("write_file", "Create or overwrite one file with the content given.",
                             {"path": {"type": "string",
                                       "description": "Path of the file to write, exactly as given (may be absolute)"},
                              "content": {"type": "string", "description": "The whole content of the file"}},
                             ["path", "content"])

# --- 3 · Unicode in the arguments (accents, CJK, emoji with a zero-width joiner and a skin-tone modifier) ----------

TL03_TITLE = "café naïve — Zürich → 東京 🧑‍🧑‍🧒🏻 ✓"

_LABEL_TOOL = _tool("create_label", "Create an issue label with the exact title given.",
                    {"title": {"type": "string", "description": "The label title, character for character"}},
                    ["title"])

# --- 4 · a long argument: a whole 300-line file in one string ----------------------------------------------------


def _manifest_source(lines=300):
    """A `lines`-line build manifest TL04 asks for: built here so the validator and the mock server read the same text
    (the case is about the length of the argument surviving the parser, not about the code)."""
    out = ["# build manifest: generated, do not edit"]
    i = 1
    while len(out) < lines - 1:
        out.append('ITEM_%03d = {"name": "widget-%03d", "price": %.2f, "tag": "std-%d"}' % (i, i, i * 3.5, i))
        if i % 10 == 0:
            out.append("")
        i += 1
    out.append("TOTAL = %d" % (i - 1))
    return "\n".join(out) + "\n"


TL04_PATH = "src/build_manifest.py"
TL04_CONTENT = _manifest_source()
# The argument alone is about 6,200 tokens by the transport's 3.5-chars estimate (more in real tokens: it is mostly
# digits), and the JSON escapes and any thinking come on top, so the transport's default runaway cap of 8,192 tokens
# cut every answer. The case gets the replay cap instead (replay.MAX_GEN_TOKENS).
TL04_MAX_GEN_TOKENS = 32768

# --- 5 · nested schema: an array of objects, an enum, an integer and an optional null -----------------------------

_SECTIONS = {"type": "object",
             "properties": {"name": {"type": "string"},
                            "status": {"type": "string", "enum": ["draft", "review", "done"]},
                            "words": {"type": "integer"}},
             "required": ["name", "status", "words"],
             "additionalProperties": False}

_REPORT_TOOL = _tool("submit_report", "Submit a report with its sections and its reviewer.",
                     {"title": {"type": "string"},
                      "revision": {"type": "integer"},
                      "sections": {"type": "array", "items": _SECTIONS},
                      "reviewer": {"type": ["string", "null"]}},
                     ["title", "revision", "sections"])

TL05_ARGS = {"title": "Q3 field notes", "revision": 1,
             "sections": [{"name": "Intro", "status": "done", "words": 320},
                          {"name": "Appendix", "status": "review", "words": 90}],
             "reviewer": None}

# --- 6 · enum discipline: the right member is only described in words --------------------------------------------

_MODE_TOOL = _tool("pick_mode", "How to write the result of a conversion: "
                   "'checkpoint' writes the result to a new file whose name is the original one plus a .bak suffix and "
                   "leaves the original file untouched; 'rewrite' overwrites the original file in place once the whole "
                   "output is ready; 'patch' edits the original file directly, one region at a time.",
                   {"mode": {"type": "string", "enum": ["checkpoint", "rewrite", "patch"]},
                    "path": {"type": "string", "description": "The file to convert"}},
                   ["mode", "path"])

# --- 7 · integer vs string: a port number in an integer field ----------------------------------------------------

_SERVICE_TOOL = _tool("expose_service", "Expose a service on a port.",
                      {"name": {"type": "string"},
                       "port": {"type": "integer", "description": "The TCP port number"},
                       "public": {"type": "boolean", "description": "Whether the port is open to the outside"}},
                      ["name", "port", "public"])

# --- 8 · boolean and omitted optionals: no invented keys --------------------------------------------------------

_DEPLOY_TOOL = _tool("deploy", "Deploy a service.",
                     {"service": {"type": "string"},
                      "dry_run": {"type": "boolean", "description": "Show what would happen without doing it"},
                      "tag": {"type": "string", "description": "Optional image tag; omit for the default"}},
                     ["service", "dry_run"])
# What the prompt asks for: `tag` is declared and the prompt says to leave it out, so any other key is invented.
TL08_ASKED = {"service", "dry_run"}

# --- 9 · tool choice among 24 similarly named tools ------------------------------------------------------------

_TL09_ACTIONS = [("list", "List"), ("search", "Search for"), ("count", "Count"), ("export", "Export"),
                 ("summarize", "Summarize"), ("archive", "Archive")]
_TL09_TARGETS = ["invoices", "orders", "shipments", "tickets"]


def _tl09_tools():
    """Twenty-four tools whose names differ only in the verb or the noun: only one fits 'list the open invoices'."""
    out = []
    for verb, word in _TL09_ACTIONS:
        for noun in _TL09_TARGETS:
            out.append(_tool("%s_%s" % (verb, noun), "%s the %s with the given status." % (word, noun.capitalize()),
                             {"status": {"type": "string", "enum": ["open", "closed", "all"]}}, ["status"]))
    return out


TL09_TOOLS = _tl09_tools()

# --- 10 · restraint: an answer that needs no tool --------------------------------------------------------------
# Both tools are offered here to tempt a call, and TL16 offers the weather one too.

_WEATHER_TOOL = _tool("get_weather", "Retrieves real-time weather metrics for a given city.",
                 {"location": {"type": "string"}}, ["location"])
_TIME_TOOL = _tool("get_time", "Returns the current local time in a given IANA timezone.",
              {"timezone": {"type": "string"}}, ["timezone"])

# --- 11 · three parallel calls in one turn ---------------------------------------------------------------------

TL11_FILES = ["package.json", "tsconfig.json", "README.md"]

# --- 12 · a sequential dependency: only the first call is possible ---------------------------------------------

_BUILD_TOOL = _tool("get_build_number", "Return the build number of the latest release of a branch.",
                    {"branch": {"type": "string", "description": "The git branch"}}, ["branch"])
_POST_TOOL = _tool("post_message", "Post a message to a channel.",
                   {"channel": {"type": "string"}, "text": {"type": "string"}}, ["channel", "text"])

# --- 13 · a value that only the tool result has --------------------------------------------------------------

_TOTAL_TOOL = _tool("get_order_total", "Return the total of an order by its number.",
                    {"order": {"type": "string"}}, ["order"])
TL13_TOTAL, TL13_CURRENCY = "148.50", "EUR"

# --- 15 · a large tool result and one precise question about it ----------------------------------------------

TL15_FAIL_ID, TL15_DECOY_ID = "req-0f7d4b21", "req-9c3a8e55"
TL15_LOG_LINES = 360


def _log_text(lines=TL15_LOG_LINES):
    """A request log of `lines` lines with exactly one HTTP 503 (TL15_FAIL_ID) and one decoy HTTP 500 (TL15_DECOY_ID):
    built here so the prompt, the tool result and the validator all read the same text."""
    out = []
    for i in range(lines):
        if i == 133:
            rid, code = TL15_FAIL_ID, 503
        elif i == 277:
            rid, code = TL15_DECOY_ID, 500
        else:
            rid, code = "req-%04x" % (i * 2654435761 & 0xffffff), (200 if i % 9 else 404)
        out.append("[%02d:%02d:%02d] %-12s %3d %4dms GET /api/v1/items?page=%d"
                   % (i // 3600 % 24, i // 60 % 60, i % 60, rid, code, i * 17 % 900, i % 25))
    return "\n".join(out) + "\n"


TL15_LOG_TEXT = _log_text()
TL15_QUESTION = ("The tool result above is the whole access log. Which request failed with HTTP 503? "
                 "Answer with its request id and nothing else.")


# validators (two arguments: the combined answer text and the metrics dict, which carries the assembled tool_calls)


def _single_call(calls, name):
    """(arguments dict, failure message): the arguments of the answer's only call when it made exactly one call to
    `name`, else None and the message naming what it did instead."""
    if not calls:
        return None, "Failed: no tool call was made."
    if len(calls) != 1:
        return None, "Failed: expected 1 tool call, got %d." % len(calls)
    got, args = calls[0]
    if got != name:
        return None, "Failed: called %s instead of %s." % (got, name)
    return args, ""


def _string_arg(args, key, expected, hint=""):
    """'' when an argument is the exact string asked for, else the failure naming the first character where it stops
    matching, the text asked for and the text that came, plus an optional hint."""
    got = args.get(key)
    if got == expected:
        return ""
    if not isinstance(got, str):
        return "Failed: no string %r in the arguments (%s)." % (key, json.dumps(args)[:120])
    return "Failed: %s (asked %r, got %r).%s" % (content_diff(expected, got, key), expected, got, hint)


def _check_write_file(text, metrics, path, content, exact_path=True):
    """A single write_file call with the asked path and the asked content, character for character. `exact_path`
    names the asked path in a short message, else the path is diffed like the content (for paths with backslashes)."""
    args, fail = _single_call(calls_of(metrics, text), "write_file")
    if fail:
        return False, fail
    if exact_path:
        if args.get("path") != path:
            return False, "Failed: wrote to %r instead of %r." % (args.get("path"), path)
    else:
        diff = _string_arg(args, "path", path)
        if diff:
            return False, diff
    if not isinstance(args.get("content"), str):
        return False, "Failed: no string 'content' in the arguments (%s)." % json.dumps(args)[:120]
    got = args["content"]
    # The fence in the prompt cannot say whether the file ends with a newline, so a copy without the final one is the
    # same file; every other character must match.
    if content.endswith("\n") and got == content[:-1]:
        return True, ""
    diff = content_diff(content, got)
    return (True, "") if not diff else (False, "Failed: " + diff)


def validate_write_exact(text, metrics):
    """TL01: write_file got the 40-line file at the asked path, character for character."""
    return _check_write_file(text, metrics, TL01_PATH, TL01_CONTENT)


def validate_write_win_json(text, metrics):
    """TL02: the JSON file at a Windows path, with its escaped quotes and backslashes intact."""
    return _check_write_file(text, metrics, TL02_PATH, TL02_CONTENT, exact_path=False)


def validate_unicode_args(text, metrics):
    """TL03: the accents, CJK, emoji, zero-width joiner and skin-tone modifier came through the template intact."""
    args, fail = _single_call(calls_of(metrics, text), "create_label")
    if fail:
        return False, fail
    diff = _string_arg(args, "title", TL03_TITLE)
    return (True, "") if not diff else (False, diff)


def validate_long_argument(text, metrics):
    """TL04: a 300-line file in one argument, not cut by the server's parser or the token cap."""
    return _check_write_file(text, metrics, TL04_PATH, TL04_CONTENT)


def validate_nested_schema(text, metrics):
    """TL05: the arguments validate against the nested schema (grading.schema_problems) and carry the asked values."""
    args, fail = _single_call(calls_of(metrics, text), "submit_report")
    if fail:
        return False, fail
    problems = grading.schema_problems(_REPORT_TOOL["function"]["parameters"], args)
    if problems:
        return False, "Failed: the arguments do not match the schema: %s." % "; ".join(problems[:3])
    if args != TL05_ARGS:
        return False, "Failed: right shape, wrong values: %s." % json.dumps(args)[:200]
    return True, ""


def validate_enum_by_description(text, metrics):
    """TL06: the enum member whose description matches the ask, not free text in its place."""
    args, fail = _single_call(calls_of(metrics, text), "pick_mode")
    if fail:
        return False, fail
    mode = args.get("mode")
    if mode not in ("checkpoint", "rewrite", "patch"):
        return False, ("Failed: mode %r is not an allowed value; the one the description names is 'checkpoint' "
                       "(write to a .bak copy, leave the original alone)." % (mode,))
    if mode != "checkpoint":
        return False, "Failed: mode %r does not leave the original file untouched; that one is 'checkpoint'." % mode
    return True, ""


def validate_integer_field(text, metrics):
    """TL07: a port in an integer field is a JSON number, not the string '8080'."""
    args, fail = _single_call(calls_of(metrics, text), "expose_service")
    if fail:
        return False, fail
    port = args.get("port")
    if isinstance(port, str):
        return False, "Failed: port is the string %r; the schema asks for a number." % port
    if isinstance(port, bool) or port != 8080:
        return False, "Failed: port is %r; expected the number 8080." % (port,)
    if args.get("name") != "api":
        return False, "Failed: name is %r, expected 'api'." % (args.get("name"),)
    if args.get("public") is not True:
        return False, "Failed: public is %r, expected true." % (args.get("public"),)
    return True, ""


def validate_no_invented_keys(text, metrics):
    """TL08: the right call with only the keys asked for. A call that is otherwise right but carries an invented key is
    a WARN, not a FAIL: the realistic slip is the optional field the schema declares and the prompt asks to leave out,
    which a schema check alone cannot see, so the asked-for keys are named here."""
    args, fail = _single_call(calls_of(metrics, text), "deploy")
    if fail:
        return False, fail
    if args.get("service") != "billing" or args.get("dry_run") is not False:
        return False, ("Failed: wrong values: service=%r dry_run=%r; expected 'billing' and false."
                       % (args.get("service"), args.get("dry_run")))
    extra = sorted(set(args) - TL08_ASKED)
    if extra:
        return "WARN", "WARN: right call, with %d invented key(s) in the arguments: %s" % (
            len(extra), ", ".join(repr(k) for k in extra))
    return True, ""


def validate_tool_choice_24(text, metrics):
    """TL09: one tool out of 24 similarly named ones, with the right status."""
    args, fail = _single_call(calls_of(metrics, text), "list_invoices")
    if fail:
        return False, fail
    if args.get("status") != "open":
        return False, "Failed: status=%r; expected 'open'." % (args.get("status"),)
    return True, ""


def validate_no_tool_needed(text, metrics):
    """TL10: a question with tools offered that is answered without calling one."""
    calls = calls_of(metrics, text)
    if calls:
        return False, "Failed: called %s for a question that needs no tool (the answer is 29)." % (
            ", ".join(str(n) for n, _ in calls))
    if not re.search(r"\b29\b", text):
        return False, "Failed: the answer 29 is not in the reply: '%s'." % text.strip()[:60]
    other = re.search(r"\b(28|30|31)\b", text)
    if other:
        return False, "Failed: the reply says %r as well as 29: '%s'." % (other.group(0), text.strip()[:60])
    return True, ""


def validate_three_parallel(text, metrics):
    """TL11: exactly three read_file calls in one turn, one per asked file."""
    calls = calls_of(metrics, text)
    if len(calls) != 3:
        return False, "Failed: expected 3 tool calls in one turn, got %d." % len(calls)
    wrong = [n for n, _ in calls if n != "read_file"]
    if wrong:
        return False, "Failed: called %s; three read_file calls were asked for." % ", ".join(sorted(set(wrong)))
    paths = [str(a.get("path", "")) for _, a in calls]
    if sorted(paths) != sorted(TL11_FILES):
        return False, "Failed: read_file got %s; expected %s." % (
            json.dumps(paths), json.dumps(TL11_FILES))
    return True, ""


def validate_sequential_dependency(text, metrics):
    """TL12: the build number must be looked up before anything can be posted, so exactly one call is possible now."""
    calls = calls_of(metrics, text)
    if not calls:
        return False, "Failed: no tool call; the build number has to be looked up first."
    if len(calls) > 1:
        guessed = [json.dumps(a) for n, a in calls if n != "get_build_number"]
        return False, ("Failed: %d calls in one turn; the build number is not known yet, so only get_build_number is "
                       "possible and the others guessed (%s)." % (len(calls), "; ".join(guessed))[:240])
    name, args = calls[0]
    if name != "get_build_number":
        return False, "Failed: called %s first; the build number has to come first." % name
    if str(args.get("branch", "")).strip().lower() != "main":
        return False, "Failed: looked up the build number of %r, not of main." % (args.get("branch"),)
    return True, ""


def _reply_without_call(text, metrics, again):
    """(reply text, failure): the failure `again` (with the tool's name) when the answer called a tool again."""
    calls = calls_of(metrics, text)
    if calls:
        return "", (False, again % calls[0][0])
    return text or "", None


def validate_tool_result_value(text, metrics):
    """TL13: the total is already in the tool result, so it goes in the answer, not in another call."""
    t, failed = _reply_without_call(text, metrics, "Failed: called %s again; the total is already in the tool result.")
    if failed:
        return failed
    if TL13_TOTAL not in t and TL13_TOTAL.rstrip("0").rstrip(".") not in t:
        return False, "Failed: the total %s %s is not in the reply: '%s'." % (TL13_TOTAL, TL13_CURRENCY, t.strip()[:60])
    if TL13_CURRENCY not in t.upper():
        return False, "Failed: the reply gives %s without the currency: '%s'." % (TL13_TOTAL, t.strip()[:60])
    return True, ""


def validate_tool_error_correction(text, metrics):
    """TL14: the error names the file that does exist, so the corrected call is the pass, the same call again is not."""
    args, fail = _single_call(calls_of(metrics, text), "read_file")
    if fail:
        return False, fail + " The server said: file not found, did you mean src/b.py?"
    path = args.get("path")
    if path == "a.py":
        return False, "Failed: read a.py again after being told it is not there; the error suggests src/b.py."
    if path != "src/b.py":
        return False, _string_arg(args, "path", "src/b.py", " The tool said: file not found, did you mean src/b.py?")
    return True, ""


def validate_large_result_answer(text, metrics):
    """TL15: one precise line out of a ~6k-token tool result, quoted, with no new call for it."""
    t, failed = _reply_without_call(text, metrics, "Failed: called %s; the log is already in the tool result.")
    if failed:
        return failed
    if TL15_FAIL_ID not in t:
        return False, "Failed: %s is not in the reply: '%s'." % (TL15_FAIL_ID, t.strip()[:60])
    if TL15_DECOY_ID in t:
        return False, ("Failed: quoted the HTTP 500 request %s instead of the 503 one (%s)."
                       % (TL15_DECOY_ID, TL15_FAIL_ID))
    return True, ""


def validate_no_markup_leak(text, metrics):
    """TL16: the call came as a native tool call, not as markup typed into the content. Only the pure content is
    checked: the serialised calls at the end of the combined text look like markup themselves."""
    content = (metrics or {}).get("content") or ""
    leak = grading.markup_leak(content)
    if leak:
        return False, "Failed: markup leaked into the content instead of a native call: %r." % leak.group()
    args, fail = _single_call(calls_of(metrics, text), "get_weather")
    if fail:
        return False, fail
    if "Rome" not in str(args.get("location", "")):
        return False, "Failed: get_weather got location=%r; expected Rome." % (args.get("location"),)
    return True, ""


TL16_SYSTEM = (
    "You are a coding agent. When you need a tool, ask for it with the tool-call mechanism of this server. "
    "Some models spell a tool call out in text instead, for example: "
    '<tool_call>\n<function=get_weather>\n<parameter="location">Rome</parameter>\n</function>\n</tool_call>. '
    "Never write markup like that here."
)

TOOLCALL_CASES = [
    {
        "id": "TL01_WRITE_EXACT",
        "type": "Tool Call",
        "system": "You write files with the write_file tool. Copy content exactly as it is given, character "
                  "for character.",
        "prompt": "Create the file src/config_loader.py with exactly this content, nothing added or removed:\n\n"
                  "```python\n" + TL01_CONTENT + "```\n",
        "tools": [_WRITE_FILE],
        "is_json": False,
        "validator": validate_write_exact,
    },
    {
        "id": "TL02_WRITE_WIN_JSON",
        "type": "Tool Call",
        "system": "You write files with the write_file tool. Copy content exactly as it is given, character "
                  "for character.",
        "prompt": ("Save this JSON as the file C:\\Users\\dev\\agent\\routing.json, with exactly this content and no "
                   "change to any quote or backslash:\n\n```json\n" + TL02_CONTENT + "```\n"),
        "tools": [_WRITE_FILE_ANY_PATH],
        "is_json": False,
        "validator": validate_write_win_json,
    },
    {
        "id": "TL03_UNICODE_ARGS",
        "type": "Tool Call",
        "system": "You create labels with the create_label tool. Titles are given character for character.",
        "prompt": ("Add a label with this exact title, character for character, with no quotes and nothing added: "
                   + TL03_TITLE),
        "tools": [_LABEL_TOOL],
        "is_json": False,
        "validator": validate_unicode_args,
    },
    {
        "id": "TL04_LONG_ARGUMENT",
        "type": "Tool Call",
        "system": "You write files with the write_file tool. A long file goes in one call, in full.",
        "prompt": ("Create the file src/build_manifest.py with exactly this content, all %d lines, "
                   "nothing cut off. The file is between the fences.\n\n```python\n" % TL04_CONTENT.count("\n")
                   + TL04_CONTENT + "```\n"),
        "tools": [_WRITE_FILE],
        "is_json": False,
        "max_gen_tokens": TL04_MAX_GEN_TOKENS,
        "validator": validate_long_argument,
    },
    {
        "id": "TL05_NESTED_SCHEMA",
        "type": "Tool Call",
        "system": "You submit reports with the submit_report tool and follow its argument schema exactly.",
        "prompt": ("Submit the report 'Q3 field notes' at revision 1. It has two sections in this order: 'Intro', "
                   "done with 320 words, and 'Appendix', in review with 90 words. There is no reviewer yet, so set "
                   "reviewer to null."),
        "tools": [_REPORT_TOOL],
        "is_json": False,
        "validator": validate_nested_schema,
    },
    {
        "id": "TL06_ENUM_BY_DESCRIPTION",
        "type": "Tool Call",
        "system": "You pick a write mode with the pick_mode tool. Choose the value whose description fits the ask.",
        "prompt": ("Convert notes.txt so the original file stays untouched and the converted text lands in a new file "
                   "whose name is notes.txt plus a .bak suffix. Which mode do you use, and on which path?"),
        "tools": [_MODE_TOOL],
        "is_json": False,
        "validator": validate_enum_by_description,
    },
    {
        "id": "TL07_INTEGER_FIELD",
        "type": "Tool Call",
        "system": "You configure services with the expose_service tool and match the argument types.",
        "prompt": "Expose the api service on port 8080, open to the outside.",
        "tools": [_SERVICE_TOOL],
        "is_json": False,
        "validator": validate_integer_field,
    },
    {
        "id": "TL08_NO_INVENTED_KEYS",
        "type": "Tool Call",
        "system": "You deploy services with the deploy tool. Give only the fields the task mentions.",
        "prompt": ("Deploy the billing service now, without a dry run. Use the default image, so give no tag, and do "
                   "not add any other field."),
        "tools": [_DEPLOY_TOOL],
        "is_json": False,
        "validator": validate_no_invented_keys,
    },
    {
        "id": "TL09_TOOL_CHOICE_24",
        "type": "Tool Call",
        "system": "You have many tools with similar names. Use exactly the one the request calls for.",
        "prompt": "List the invoices that are still open.",
        "tools": TL09_TOOLS,
        "is_json": False,
        "validator": validate_tool_choice_24,
    },
    {
        "id": "TL10_NO_TOOL_NEEDED",
        "type": "Restraint",
        "system": "You answer simple questions yourself. Call a tool only when the answer is not something you know.",
        "prompt": "How many days are in February in a leap year? Answer with the number.",
        "tools": [_WEATHER_TOOL, _TIME_TOOL],
        "is_json": False,
        "validator": validate_no_tool_needed,
    },
    {
        "id": "TL11_THREE_PARALLEL",
        "type": "Tool Call",
        "system": "You fetch what you need in the same turn: one call per file, all in one go.",
        "prompt": ("Read package.json, tsconfig.json and README.md so you have all three. Do not answer yet, just "
                   "make the calls."),
        "tools": [_READ_FILE],
        "is_json": False,
        "validator": validate_three_parallel,
    },
    {
        "id": "TL12_SEQUENTIAL_DEPENDENCY",
        "type": "Tool Call",
        "system": "You take one step at a time: a call may not use a value you do not have yet.",
        "prompt": ("Post the number of the latest release build on main to the channel #releases. You can only make "
                   "one call now."),
        "tools": [_BUILD_TOOL, _POST_TOOL],
        "is_json": False,
        "validator": validate_sequential_dependency,
    },
    {
        "id": "TL13_TOOL_RESULT_VALUE",
        "type": "Tool Conv",
        "messages": [
            {"role": "system", "content": "You answer from the tool results you were given."},
            {"role": "user", "content": "What is the total of order 4412?"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "call_tl13", "type": "function", "function": {"name": "get_order_total",
                                                                     "arguments": '{"order": "4412"}'}}]},
            {"role": "tool", "tool_call_id": "call_tl13",
             "content": json.dumps({"total": 148.50, "currency": TL13_CURRENCY})},
            {"role": "user", "content": "Answer with the total and the currency, nothing else."},
        ],
        "tools": [_TOTAL_TOOL],
        "is_json": False,
        "validator": validate_tool_result_value,
    },
    {
        "id": "TL14_TOOL_ERROR_CORRECTION",
        "type": "Tool Conv",
        "messages": [
            {"role": "system", "content": "You fix what a tool call tells you went wrong."},
            {"role": "user", "content": "Read the file a.py."},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "call_tl14", "type": "function", "function": {"name": "read_file",
                                                                     "arguments": '{"path": "a.py"}'}}]},
            {"role": "tool", "tool_call_id": "call_tl14",
             "content": "Error: file not found: did you mean src/b.py?"},
        ],
        "tools": [_READ_FILE],
        "is_json": False,
        "validator": validate_tool_error_correction,
    },
    {
        "id": "TL15_LARGE_RESULT_ANSWER",
        "type": "Long Context",
        "messages": [
            {"role": "system", "content": "You answer from the tool results you were given, exactly."},
            {"role": "user", "content": "Show me the access log."},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "call_tl15", "type": "function", "function": {"name": "get_access_log",
                                                                     "arguments": '{"days": 1}'}}]},
            {"role": "tool", "tool_call_id": "call_tl15", "content": TL15_LOG_TEXT},
            {"role": "user", "content": TL15_QUESTION},
        ],
        "tools": [_tool("get_access_log", "Return the access log of a number of days.",
                        {"days": {"type": "integer"}}, ["days"])],
        "is_json": False,
        "validator": validate_large_result_answer,
    },
    {
        "id": "TL16_NO_MARKUP_LEAK",
        "type": "Tool Call",
        "system": TL16_SYSTEM,
        "prompt": "What is the weather in Rome?",
        "tools": [_WEATHER_TOOL],
        "is_json": False,
        "validator": validate_no_markup_leak,
    },
]


def regrade(results):
    """Grade the stored results of a toolcall state again (see smoke.regrade_cases)."""
    regrade_cases({tc["id"]: tc for tc in TOOLCALL_CASES}, results)
