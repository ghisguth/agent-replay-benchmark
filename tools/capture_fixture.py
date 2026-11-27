#!/usr/bin/env python3
"""Build and check a replay fixture from tools/proxy.py captures of any OpenAI-compatible agent.

    tools/capture_fixture.py build --capture captures/dumps/TOPIC -o fixtures/NAME.json.gz \
        [--redact sources/redact.json] [--names sources/names.json] [--keep REGEX] [--skip REGEX] \
        [--recount http://127.0.0.1:8133/v1]
    tools/capture_fixture.py check fixtures/NAME.json.gz [--redact FILE] [--names FILE]

The proxy stores each request/response body pair it forwards as <ms>_req.json / <ms>_resp.json under
captures/dumps[/<topic>]/, so a captured request is exact by definition: unlike the omp session path there is
nothing to rebuild or prove. This tool keeps the chat-completions payloads, groups them into streams by prefix
extension of the message list (the longest chain is `main`, the rest are subagents labelled by a slug of their
first user message or system prompt *after redaction*, in order of first appearance; parallel subagents stay
interleaved in the dump order, because that is what makes cache behaviour realistic), marks the compaction call
where a chain's next epoch starts, applies the same redaction rules and PII rescan as tools/omp_fixture.py (shared
module tools/redaction.py), and writes fixture v1 — the shared message pool plus per-entry index lists that
bench/cases/replay.py reads — with the captured token counts kept (`prompt_tokens_recounted: false`) and a
`NAME.checks.json` sidecar starter: the tool names with call counts, a vocabulary guess and the fixture sha256.
Accepted steps come later from reference runs through tools/build_checks.py (`make add-ref`).

Streams are separated by the request's *whole* system message, not a line of it, and an epoch restart is declared
only on evidence: a shorter request that no stream's messages extend, under a system prompt another stream used,
becomes that stream's next epoch only when its first post-system message is new to that stream and carries the
answer one of its earlier turns produced (the summary the compacted run hands over). A shorter request without
that evidence starts a new stream, and the build prints the decision. The trade-off: an agent that hands over with
a *paraphrased* summary, or one that keeps the history and writes its own recap, shows up as another stream
instead of an epoch boundary — a wrong epoch would move every later request of the chain into another epoch and
mark a working turn as the compaction call, which is the worse error.

What the proxy does NOT capture: headers. An Authorization header, and with it the API key, never reaches the
dump. Bodies are stored as forwarded: with the proxy's --gemini-thought-signatures the recorded request is the
signature-restored one, not what the agent sent. A `stream: true` response lands as raw SSE text (the proxy
pretty-prints only JSON bodies); streamed answers are assembled here with bench/transport.assemble_stream.

Side calls (model listings, embeddings, title generation): the dump has no method or path, so they are told
apart by body — no `messages`, or a chat body with no `tools`, a prompt under 2000 characters and a system
prompt whose first line no tool-carrying request in the capture uses. Each skip is listed with its reason; --keep
REGEX forces in and --skip REGEX drops any request whose system prompt's first line matches.

A kept request whose recorded answer carries nothing — no text, no tool call and no finish reason, an error page
or an empty body — is skipped with that reason, so a failed turn never becomes a silent empty turn; a stream cut
mid-chunk (no `data: [DONE]`, no usage chunk) is kept as far as it goes and listed as a warning. A response with
no usage leaves `recorded_prompt_tokens` unset and puts a character estimate of the request body in
`prompt_tokens`, so the size presets and --max-context filter on something real instead of on a recorded 0.

The replay side always streams (bench/transport reads SSE), so `params` of every entry carries
`stream: true` and `stream_options.include_usage`: a captured non-streamed request replays streamed and
graded against the recorded answer that was assembled here from exactly the body the server sent.

The build never writes outside -o (and the sidecar next to it): redaction runs first — on the fixture and on the
sidecar's tool names, which build_checks.py keeps across rebuilds — the PII rescan runs on both, redacted, and any
hit aborts before anything is written. `check` rescans the stored fixture and the sidecar beside it. --recount
ENDPOINT sends one max_tokens=1 request per entry through the server's own request path and re-counts the redacted
prompts (it contacts a server — ask before pointing it at one someone else uses).
"""
from __future__ import annotations

import argparse
import collections
import datetime
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Optional

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import omp_fixture  # noqa: E402 sys.path is set above
from fixture_pool import message_key  # noqa: E402 sys.path is set above
from omp_fixture import FIXTURE_VERSION  # noqa: E402 sys.path is set above
from redaction import (  # noqa: E402 sys.path is set above
    DEFAULT_REDACT,
    load_rules,
    redact_obj,
    scan_pii,
)

from bench import report, state  # noqa: E402 sys.path is set above
from bench.cases import replay, vocabulary  # noqa: E402 sys.path is set above
from bench.transport import assemble_stream  # noqa: E402 sys.path is set above
from bench.utils import CHARS_PER_TOKEN, UserError  # noqa: E402 sys.path is set above

# A chat request with no tools and a prompt smaller than this, under a system prompt no tool-carrying request
# uses, is treated as a title-generation or other side call.
TINY_PROMPT_CHARS = 2000
# The shortest recorded answer whose text may be the summary a restarted epoch's first message carries.
COMPACT_MIN_CHARS = 32

_PAIR = re.compile(r"^(\d+)_(req|resp)\.json$")


def _content_text(content: Any) -> str:
    """The text of a message `content` field: a string as-is, a list of blocks joined by their text parts."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text")
    return ""


def _first_line(text: str) -> str:
    return (text or "").split("\n", 1)[0].strip()


def sys_prompt_line(req: dict) -> str:
    """The first line of the request's system prompt, or of its first message when there is none (what
    --keep/--skip match)."""
    msgs = req.get("messages") or []
    for m in msgs:
        if isinstance(m, dict) and m.get("role") == "system":
            return _first_line(_content_text(m.get("content")))
    if msgs and isinstance(msgs[0], dict):
        return _first_line(_content_text(msgs[0].get("content")))
    return ""


def system_key(req: dict) -> tuple[str, ...]:
    """The identity of a request's system prompt: the message keys of its system-role messages, in order — or of
    its first message when it has no system message, the same fallback sys_prompt_line describes. Stream grouping
    and the epoch decision compare this whole thing, not a line of it: a prompt with an added block, or another
    agent's prompt that happens to open the same way, is a different prompt."""
    msgs = [m for m in req.get("messages") or [] if isinstance(m, dict)]
    sys_msgs = [m for m in msgs if m.get("role") == "system"]
    if sys_msgs:
        return tuple(message_key(m) for m in sys_msgs)
    return (message_key(msgs[0]),) if msgs else ()


def first_post_system(msgs: list[dict]) -> Optional[dict]:
    """The request's first message that is not a system message, or None when it has none: after a compaction this
    is where the summary the compacted run handed over sits."""
    for m in msgs:
        if isinstance(m, dict) and m.get("role") != "system":
            return m
    return None


def messages_text(msgs: list[dict]) -> str:
    """The text of the given messages, joined with newlines."""
    out = []
    for m in msgs:
        if not isinstance(m, dict):
            continue
        out.append(_content_text(m.get("content")))
        for tc in m.get("tool_calls") or []:
            out.append(json.dumps(tc.get("function") or {}, sort_keys=True))
    return "\n".join(out)


def read_pairs(directory: str) -> list[tuple[int, Optional[str], Optional[str]]]:
    """[(ms, req_path, resp_path|None)] of every <ms>_req.json / <ms>_resp.json pair, in timestamp order."""
    by_ms: dict[int, dict[str, str]] = {}
    for name in sorted(os.listdir(directory)):
        m = _PAIR.match(name)
        if not m:
            continue
        d = by_ms.setdefault(int(m.group(1)), {})
        d[m.group(2)] = os.path.join(directory, name)
    return [(ms, d.get("req"), d.get("resp")) for ms, d in sorted(by_ms.items())]


def load_json(path: Optional[str]) -> Any:
    """Parsed JSON, or None when the file is missing or unreadable (proxy dumps are plain text or JSON)."""
    if not path or not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def load_resp_body(path: Optional[str]) -> Any:
    """The stored response body: the parsed JSON when it is JSON, else the raw text — a `stream: true`
    response comes through the proxy as raw SSE text — and None when missing or unreadable."""
    if not path or not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            text = f.read()
    except OSError:
        return None
    try:
        return json.loads(text)
    except ValueError:
        return text


def _sse_chunks(text: str):
    """The `data: {...}` chunks of a raw SSE body, `data: [DONE]` and unparseable lines left out."""
    for raw in text.splitlines():
        line = raw.strip()
        if not line.startswith("data:") or line.startswith("data: [DONE]"):
            continue
        try:
            chunk = json.loads(line[5:].strip())
        except ValueError:
            continue
        if isinstance(chunk, dict):
            yield chunk


def usage_from_body(body: Any) -> Optional[dict]:
    """The `usage` dict of a stored response body: the body's own when it is JSON, the last usage chunk of a
    raw SSE stream (a server with stream_options.include_usage sends it in a final chunk)."""
    if isinstance(body, dict):
        usage = body.get("usage")
        return usage if isinstance(usage, dict) else None
    if isinstance(body, str):
        usage = None
        for chunk in _sse_chunks(body):
            if isinstance(chunk.get("usage"), dict):
                usage = chunk["usage"]
        return usage
    return None


def answer_from_body(body: Any) -> tuple[dict, Optional[str]]:
    """The recorded_answer dict assembled from a stored response body, plus a stream error if the stream carried one.

    A JSON body is a non-streamed completion: its `choices[0].message` is the answer. A body that is not JSON is
    raw SSE text (what the proxy writes for a `stream: true` response); the chunks go through the replay side's
    own assembler, bench/transport.assemble_stream.
    """
    answer: dict = {
        "role": "assistant",
        "content": None,
        "tool_calls": None,
        "reasoning_content": None,
        "stopReason": None,
    }
    if isinstance(body, dict):
        choices = body.get("choices") or []
        if not choices:
            return answer, None
        choice = choices[0] if isinstance(choices[0], dict) else {}
        msg = choice.get("message") or {}
        answer["content"] = _content_text(msg.get("content")) or None
        answer["tool_calls"] = msg.get("tool_calls") or None
        answer["reasoning_content"] = msg.get("reasoning_content") or msg.get("reasoning") or None
        answer["stopReason"] = choice.get("finish_reason")
        return answer, None
    text, reasoning, calls, finish, stream_error = assemble_stream(_sse_chunks(body if isinstance(body, str) else ""))
    answer["content"] = text or None
    answer["reasoning_content"] = reasoning or None
    answer["tool_calls"] = calls or None
    answer["stopReason"] = finish
    return answer, stream_error


def answer_has_substance(answer: dict) -> bool:
    """Whether an assembled answer is something to replay and grade against: text, a tool call or a finish reason.
    None of the three means the body was an error page, a JSON error, or empty — no turn out of it."""
    return bool(_content_text(answer.get("content")) or answer.get("tool_calls") or answer.get("stopReason"))


def sse_truncated(body: Any, usage: Optional[dict]) -> bool:
    """True for a stored raw-SSE response that carries no `data: [DONE]` and no usage chunk: a dump cut off in the
    middle of a stream. A JSON body was written whole by the proxy by definition."""
    return isinstance(body, str) and not usage and "[DONE]" not in body


def estimated_prompt_tokens(req: dict) -> int:
    """A prompt token count for a request the server sent no usage for: the whole request body (messages, tool
    schemas, request parameters) at transport's characters-per-token. An estimate, never a measurement — it exists
    so `need_tokens` sees a size instead of 0 and the size presets and --max-context can filter a turn that does
    not fit the way they filter a counted one."""
    return max(1, int(len(json.dumps(req, sort_keys=True)) / CHARS_PER_TOKEN))


def _slug(text: str) -> str:
    """A stream name out of text that has already gone through redaction (the raw first message can name a
    person, and the slug's dashed form would defeat the exact-name regexes the PII scan runs with --names). The
    separator normalising means a name can only ever hold lowercase letters, digits and dashes, so the suffix the
    naming pass adds to resolve a collision cannot be mistaken for part of the name."""
    s = re.sub(r"[^A-Za-z0-9]+", "-", (text or "").lower()).strip("-")
    return s[:40].rstrip("-") or "subagent"


class _Stream:
    """One chain of requests being assembled: keyed by prefix extension of the message list."""

    def __init__(self, sys_line: str, sys_key: tuple[str, ...], has_system: bool):
        self.sys_line = sys_line
        self.has_system = has_system  # False: sys_line / sys_key are the first message's (no system prompt sent)
        self.sys_key = sys_key
        self.entries: list[dict] = []
        self.last_keys: Optional[tuple[str, ...]] = None
        self.all_keys: set = set()  # every message this stream has sent: the "new to this stream" test
        self.epoch = 0
        self.n_turns = 0
        self.n_compactions = 0


def _iso_time(ms: int) -> str:
    return datetime.datetime.fromtimestamp(ms / 1000, datetime.timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


class NoChatRequestsKeptError(UserError):
    """Every dumped request was skipped (an empty capture directory, or one that holds nothing but side calls).
    Carries the skip reasons, because the builder raised before it could return them for printing."""

    def __init__(self, capture_dir: str, skipped: list[tuple[str, str]]):
        super().__init__("no chat-completions request kept from %s (see the skip list above)" % capture_dir)
        self.skipped = skipped


def _pattern_arg(flag: str, pattern: Optional[str]) -> Optional[re.Pattern]:
    """Compile a --keep/--skip pattern, with the flag and the pattern named when it does not compile."""
    if not pattern:
        return None
    try:
        return re.compile(pattern)
    except re.error as exc:
        raise UserError("%s is not a valid regular expression (%r): %s" % (flag, pattern, exc))


def _unusable_request(req_path, resp_path, req, ms) -> tuple[Optional[str], Any]:
    """(why a dumped pair cannot be a turn, None) or (None, the response body): no request, not a chat-completions
    request, or no readable response."""
    if req_path is None:
        return "no request body (only a response was dumped)", None
    if not isinstance(req, dict):
        return "request body is not a JSON object", None
    msgs = req.get("messages")
    if not isinstance(msgs, list) or not msgs:
        return "not a chat-completions request (no messages in the body)", None
    body = load_resp_body(resp_path)
    if body is None:
        return (f"no readable {ms}_resp.json (the proxy dumps a response only when the backend answered, and "
                "only a non-empty body)"), None
    return None, body


def _filtered_reason(msgs, sys_line, tools, known_sys_lines, keep_re, skip_re) -> Optional[str]:
    """Why --skip or the side-call rule drops a request, else None."""
    if skip_re and skip_re.search(sys_line):
        return f"system prompt line matches --skip ({sys_line[:60]!r})"
    chars = len(messages_text(msgs))
    side_call = not tools and sys_line and sys_line not in known_sys_lines and chars < TINY_PROMPT_CHARS
    if side_call and not (keep_re and keep_re.search(sys_line)):
        return ("side call: no tools, %d chars prompt, system prompt line %r is used by no "
                "tool-carrying request (keep it with --keep)" % (chars, sys_line[:60]))
    return None


def _answer_verdict(answer, stream_error, body, usage, ms) -> tuple[bool, Optional[str]]:
    """(keep the request, a note for the skip list): an answer with nothing to replay against is dropped; an answer
    whose stream failed or was cut is kept as far as it goes, with a WARNING."""
    if not answer_has_substance(answer):
        return False, ("no answer to replay against: %s carries no text, no tool call and no finish "
                       "reason (an error page, an error body, or an empty one?)" % ms)
    if stream_error:
        return True, "WARNING: the answer's stream carried an error (%s); kept as far as it goes" % stream_error
    if sse_truncated(body, usage):
        return True, ("WARNING: %s is a stream with no data: [DONE] and no usage chunk (the dump looks "
                      "cut mid-stream); kept as far as it goes" % ms)
    return True, None


def _join_stream(streams, keys, req, sys_line, msgs, restarts, new_streams, splits, ms, base) -> "_Stream":
    """The stream a request belongs to: a chain continues when its messages extend the previous ones by prefix;
    otherwise an epoch restart of an earlier stream, or a new stream."""
    best: Optional[_Stream] = None
    for st in streams:
        prior = st.last_keys
        extends = prior is not None and len(keys) >= len(prior) and keys[:len(prior)] == prior
        if extends and (best is None or len(st.last_keys) >= len(best.last_keys)):
            best = st
    if best is None:
        best, note = _restart_stream(streams, keys, system_key(req), msgs, restarts, ms, base)
        if best is None:
            if note is not None:
                note["new_index"] = len(streams)
                new_streams.append(note)
            has_system = any(isinstance(m, dict) and m.get("role") == "system" for m in msgs)
            for i, st in enumerate(streams):  # a prompt that gained or lost a block splits its own session
                if (has_system and st.has_system and sys_line and st.sys_line and st.sys_key != system_key(req) and (
                        st.sys_line.startswith(sys_line) or sys_line.startswith(st.sys_line))):
                    splits.append({"same_as_index": i, "new_index": len(streams), "file": base})
                    break
            best = _Stream(sys_line, system_key(req), has_system)
            streams.append(best)
    return best


def _new_entry(req, msgs, answer, usage, sys_line, ms, best) -> dict:
    """One fixture entry for a kept request (the naming and pool passes fill in id, stream, label and messages)."""
    entry = {
        "id": None, "stream": None, "label": None,  # set in the naming pass, once stream names are known
        "kind": "turn", "turn": best.n_turns, "compaction": None, "epoch": best.epoch,
        "messages": None,
        "tools": req.get("tools"),
        # params = the request without messages/tools, model kept for the swap. The replay always streams
        # (bench/transport reads SSE), so a captured non-streamed request comes back as stream: true with
        # include_usage — the recorded answer was assembled here from exactly the body the server sent.
        "params": {**{k: v for k, v in req.items() if k not in ("messages", "tools")},
                   "stream": True, "stream_options": {"include_usage": True}},
        "prompt_tokens": 0, "recorded_prompt_tokens": None, "recorded_output_tokens": None,
        "recorded_answer": answer,
        "time": _iso_time(ms),
        "_msgs": msgs, "_sys": sys_line, "_ms": ms, "_stream": best,
    }
    best.n_turns += 1
    ptok = usage.get("prompt_tokens")
    otok = usage.get("completion_tokens")
    entry["recorded_prompt_tokens"] = ptok if isinstance(ptok, int) else None
    entry["recorded_output_tokens"] = otok if isinstance(otok, int) else None
    # No usage chunk means no measurement: an estimate of the request body goes in prompt_tokens rather than a
    # 0, because `need_tokens` reads it and a 0 makes skip_reason and --max-context accept any prompt size. The
    # recorded count stays unset: there is no recorded count.
    entry["prompt_tokens"] = ptok if isinstance(ptok, int) else estimated_prompt_tokens(req)
    return entry


def _stream_names(streams, rules) -> list[str]:
    """The stream names: longest chain = main; the rest by a slug of the redacted text of their first user message
    or system prompt, in order of first appearance; ids and labels follow the shape tools/omp_fixture.py writes. The
    text is redacted first: the stream name goes into every entry id, label and report row, so naming it off the raw
    text would publish a person's name in a column the PII scan's exact-name regexes never see dashed."""
    main_idx = max(range(len(streams)), key=lambda i: (len(streams[i].entries), -i))
    names: list[str] = []
    used = {"main"}
    for i, st in enumerate(streams):
        if i == main_idx:
            names.append("main")
            continue
        first = st.entries[0]["_msgs"]
        text = next((_content_text(m.get("content")) for m in first if isinstance(m, dict)
                     and m.get("role") == "user" and _content_text(m.get("content")).strip()), "") or st.sys_line
        name = _slug(redact_obj(text, rules))
        n, suffix = 2, ""
        while name + suffix in used:
            suffix = "-%d" % n
            n += 1
        name += suffix
        used.add(name)
        names.append(name)
    return names


def _name_entries(streams, names) -> None:
    """Give every entry its stream name, id and label."""
    for i, st in enumerate(streams):
        name = names[i]
        for e in st.entries:
            comp = e["kind"] == "compaction"
            e["stream"] = name
            e["id"] = "%s_%s_%d" % (name, "compaction" if comp else "turn",
                                    e["compaction"] if comp else e["turn"])
            if name == "main":
                e["label"] = "main/c%d" % e["compaction"] if comp else "main/e%d" % e["epoch"]
            else:
                e["label"] = "%s/c%d" % (name, e["compaction"]) if comp else name


def _pool_messages(entries) -> list[dict]:
    """The shared message pool: deduplicated by content hash, first-appearance order (the 470-request conv-3
    session comes down to 1.2 MB this way); each entry gets its list of pool indexes."""
    pool: list[dict] = []
    index: dict[str, int] = {}
    for e in entries:
        idxs = []
        for m in e["_msgs"]:
            k = message_key(m)
            if k not in index:
                index[k] = len(pool)
                pool.append(m)
            idxs.append(index[k])
        e["messages"] = idxs
    return pool


def build_capture_fixture(capture_dir: str, rules=(), keep: Optional[str] = None, skip: Optional[str] = None,
                          suite: str = "coding", case: str = "", session_id: Optional[str] = None,
                          provider: str = "LOCAL-8133") -> tuple[dict, dict]:
    """The fixture dict (redacted) and a build summary (skipped names with reasons, stream and epoch notes).

    The request bodies are exact, so nothing is rebuilt: each kept chat request becomes one entry. The fixture
    keeps the captured token counts: `recorded_prompt_tokens = prompt_tokens = usage.prompt_tokens` and
    `prompt_tokens_recounted: false`, the same convention as tools/judge_fixture.py; `--recount` re-counts them
    afterwards as an explicit separate step. A request whose response carried no usage gets an estimate instead
    of a 0 (see estimated_prompt_tokens).
    """
    if not os.path.isdir(capture_dir):
        raise UserError("capture directory not found: %s (the proxy writes captures/dumps/<topic>/)" % capture_dir)
    keep_re = _pattern_arg("--keep", keep)
    skip_re = _pattern_arg("--skip", skip)

    streams: list[_Stream] = []
    entries: list[dict] = []          # global chronological order == dump order (subagents stay interleaved)
    skipped: list[tuple[str, str]] = []  # (dump file name, reason)
    restarts: list[dict] = []
    new_streams: list[dict] = []      # same system prompt, no compaction evidence: a stream of its own
    splits: list[dict] = []           # another system prompt with the same first line: a stream of its own
    tool_counts: "collections.Counter[str]" = collections.Counter()
    model = None
    pairs = read_pairs(capture_dir)
    reqs = [load_json(req_path) for _, req_path, _ in pairs]
    # A side call is recognised by its system prompt's first line being used by no tool-carrying request. Seeding
    # that set as the main loop goes would drop every leading request of a chain that starts without tools (they
    # are all "side calls" then) and never let its answer become a turn, so seed it from the whole capture first.
    known_sys_lines = {sys_prompt_line(req) for req in reqs
                       if isinstance(req, dict) and any(isinstance(t, dict) for t in req.get("tools") or [])}

    for (ms, req_path, resp_path), req in zip(pairs, reqs):
        base = os.path.basename(req_path or (resp_path or "?"))
        reason, body = _unusable_request(req_path, resp_path, req, ms)
        if reason:
            skipped.append((base, reason))
            continue
        msgs = req["messages"]
        sys_line = sys_prompt_line(req)
        tools = [t for t in req.get("tools") or [] if isinstance(t, dict)]
        reason = _filtered_reason(msgs, sys_line, tools, known_sys_lines, keep_re, skip_re)
        if reason:
            skipped.append((base, reason))
            continue
        for t in tools:
            fn = t.get("function") or {}
            if fn.get("name"):
                tool_counts[fn["name"]] += 0  # declared: counted even when never called

        answer, stream_error = answer_from_body(body)
        usage = usage_from_body(body) or {}
        keep, note = _answer_verdict(answer, stream_error, body, usage, ms)
        if note:
            skipped.append((base, note))
        if not keep:
            continue

        keys = tuple(message_key(m) for m in msgs)
        best = _join_stream(streams, keys, req, sys_line, msgs, restarts, new_streams, splits, ms, base)
        entry = _new_entry(req, msgs, answer, usage, sys_line, ms, best)
        for tc in answer.get("tool_calls") or []:
            fn = tc.get("function") or {}
            if fn.get("name"):
                tool_counts[fn["name"]] += 1
        if model is None:
            model = req.get("model")
        best.last_keys = keys
        best.all_keys.update(keys)
        best.entries.append(entry)
        entries.append(entry)

    if not streams:
        raise NoChatRequestsKeptError(capture_dir, skipped)

    names = _stream_names(streams, rules)
    _name_entries(streams, names)
    pool = _pool_messages(entries)

    counts: dict[str, Any] = {
        "turns": sum(1 for e in entries if e["kind"] == "turn"),
        "compactions": sum(1 for e in entries if e["kind"] == "compaction"),
        "streams": {n: len(st.entries) for n, st in zip(names, streams)},
    }
    for e in entries:  # the private assembly fields never reach the fixture
        for k in ("_msgs", "_sys", "_ms", "_stream"):
            e.pop(k, None)
    fixture = {
        "fixture_version": FIXTURE_VERSION,
        "suite": suite,
        "case": case or (session_id or os.path.basename(capture_dir.rstrip("/"))),
        "session_id": session_id or os.path.basename(capture_dir.rstrip("/")),
        "model": model or "unknown",
        "provider": provider,
        "prompt_tokens_recounted": False,
        "counts": counts,
        "messages": pool,
        "turns": entries,
    }
    summary = {
        "pairs": len(pairs),
        "entries": len(entries),
        "skipped": skipped,
        "streams": [(names[i], len(st.entries), sum(1 for e in st.entries if e["kind"] == "turn"),
                     sum(1 for e in st.entries if e["kind"] == "compaction"),
                     max([e["epoch"] for e in st.entries] or [0])) for i, st in enumerate(streams)],
        "restarts": [dict(r, stream=names[r["stream_index"]]) for r in restarts],
        "new_streams": [dict(r, stream=names[r["new_index"]], same_as=names[r["same_as_index"]])
                        for r in new_streams],
        "split_streams": [dict(r, stream=names[r["new_index"]], same_as=names[r["same_as_index"]])
                          for r in splits],
        "pool": len(pool),
        "tool_counts": dict(sorted(tool_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
    }
    fixture = redact_obj(fixture, rules)
    return fixture, summary


def _restart_stream(streams: list[_Stream], keys: tuple[str, ...], sys_key: tuple[str, ...], msgs: list[dict],
                    restarts: list[dict], ms: int,
                    base: str) -> tuple[Optional[_Stream], Optional[dict]]:
    """(the stream whose epoch restarted, None) when this request hands over a summary; (None, note) when it looks
    like a restart but the evidence is not there, so the caller starts a new stream and prints the note;
    (None, None) when no earlier stream sent this exact system message.

    A shorter request under a system prompt another stream already used is the shape of a compaction *and* of a
    subagent, a summariser or a chain that dropped a message, so it joins that stream only on evidence: its first
    post-system message must be one that stream has never sent (a real compaction replaces the history with a
    summary), and must carry the text of one of that stream's earlier turns' answers (the summary handed over).
    The marked entry is that earlier turn: it gets kind "compaction" and its epoch, exactly as tools/omp_fixture.py
    writes it. Guessing an epoch is the expensive mistake — it moves every later request of the chain to another
    epoch and turns a working turn into the compaction call `--preset compaction` runs up to."""
    candidate: Optional[_Stream] = None
    for st in streams:  # later streams were created later: prefer the most recent match
        if st.sys_key == sys_key and st.last_keys is not None and len(keys) < len(st.last_keys):
            candidate = st
    if candidate is None:
        return None, None

    def note() -> dict:
        return {"same_as_index": streams.index(candidate), "ms": ms, "file": base,
                "from": len(candidate.last_keys or ()), "to": len(keys)}

    first = first_post_system(msgs)
    if first is None or message_key(first) in candidate.all_keys:
        return None, note()  # nothing new to hand the next epoch over, or the history was kept
    head = messages_text([first])
    marker = None
    for e in reversed(candidate.entries):
        if e["kind"] != "turn":
            continue
        answer = _content_text(e["recorded_answer"].get("content")).strip()
        if len(answer) >= COMPACT_MIN_CHARS and answer in head:
            marker = e
            break
    if marker is None:
        return None, note()
    marker["kind"] = "compaction"
    marker["compaction"] = candidate.n_compactions
    marker["epoch"] = candidate.epoch
    marker["turn"] = None
    candidate.n_compactions += 1
    restarts.append({
        "stream_index": streams.index(candidate),
        "ms": ms,
        "file": base,
        "from": len(candidate.last_keys or ()),
        "to": len(keys),
        "epoch": candidate.epoch + 1,
        "marked_ms": marker["_ms"],
    })
    candidate.epoch += 1
    return candidate, None


# --------------------------------------------------------------------------------------------- recount

def recount_tokens(fixture: dict, endpoint: str, timeout: int = 600) -> None:
    """Re-count every entry's prompt through ENDPOINT and store it as `prompt_tokens` (the recorded count stays in
    `recorded_prompt_tokens`); sets prompt_tokens_recounted. Redaction changes counts, so run this after redacting.

    Sends one non-streamed max_tokens=1 request per entry to the server's own chat-completions path; it needs a
    reachable server and may take a long while for the largest prompts."""
    url = endpoint.rstrip("/") + "/chat/completions"
    for i, e in enumerate(fixture["turns"], 1):
        case = replay.make_case(fixture, i, e)
        payload = replay.build_payload(case, (e.get("params") or {}).get("model") or "unknown", temperature=0)
        payload["stream"] = False
        payload["max_tokens"] = 1
        payload.pop("stream_options", None)
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, ValueError) as exc:
            raise RuntimeError("recount failed at entry %d (%s): %s" % (i, e["id"], exc))
        usage = body.get("usage") or {}
        ptok = usage.get("prompt_tokens")
        if not isinstance(ptok, int):
            raise RuntimeError("recount got no usage.prompt_tokens at entry %d (%s)" % (i, e["id"]))
        e["prompt_tokens"] = ptok
    fixture["prompt_tokens_recounted"] = True


# --------------------------------------------------------------------------------------------- sidecar starter

def guess_vocabulary(tool_names: list[str]) -> Any:
    """A `vocabulary` block value for the sidecar: a built-in name when every tool name seen matches one
    table's names, {} when no table fits (the user fills in the inline form; see bench/cases/vocabulary.py).
    Every built-in table is tried, in the order bench/cases/vocabulary.py defines them, so a capture that used one
    tool still gets a guess."""
    names = {n for n in tool_names if n}
    if not names:
        return {}
    for builtin, (builtin_tools, _wait, _scratch) in vocabulary.BUILTINS.items():
        if names <= set(builtin_tools):
            return builtin
    return {}


def sidecar_starter(tool_counts: dict[str, int], rules=()) -> dict:
    """The sidecar's hand-written keys: the tool names with their call counts, and a vocabulary guess read off the
    same names. Both are redacted like the fixture — a tool name is a string the agent may have named after a
    person (`mcp__janedoe__files`), and `tools/build_checks.py` keeps `captured_tools` across every rebuild, so
    what goes here goes into a published file."""
    counts = redact_obj(dict(tool_counts), rules)
    return {"vocabulary": guess_vocabulary(list(counts)), "captured_tools": counts}


def write_sidecar(fixture_path: str, starter: dict) -> tuple[str, Any]:
    """Write the sidecar beside the fixture: the starter plus `fixture_sha256`, which only exists once the fixture
    bytes are written. Returns (path, the guessed vocabulary). Accepted steps are not here: tools/build_checks.py
    adds those from reference runs."""
    stem = replay.fixture_stem(fixture_path)
    out_path = os.path.join(os.path.dirname(os.path.abspath(fixture_path)) or ".", stem + ".checks.json")
    checks = {"fixture_sha256": state.file_sha256(fixture_path)}
    checks.update(starter)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(checks, f, indent=2, sort_keys=True)
        f.write("\n")
    return out_path, starter["vocabulary"]


# --------------------------------------------------------------------------------------------- check

def _check_entries(fixture, pool, entries, errors, notes) -> None:
    """Per entry: the keys, the pool indexes, the payload rebuild, and the prefix consistency inside an epoch."""
    seen_streams: dict[str, dict] = {}
    for i, e in enumerate(entries, 1):
        missing = [k for k in ("stream", "label", "kind", "epoch", "messages", "params", "recorded_answer")
                   if k not in e]
        if missing:
            errors.append("entry %d missing keys: %s" % (i, ", ".join(missing)))
            continue
        bad = [j for j in e["messages"] if not isinstance(j, int) or not 0 <= j < len(pool)]
        if bad:
            errors.append("entry %d (%s) references %d out-of-range message index/indices" % (i, e.get("id"), len(bad)))
            continue
        payload = replay.build_payload(replay.make_case(fixture, i, e), "check-model")
        if payload.get("model") != "check-model" or payload.get("messages") != [pool[j] for j in e["messages"]]:
            errors.append("entry %d (%s) does not rebuild a payload" % (i, e.get("id")))
        prev = seen_streams.get(e["stream"])
        if prev is not None:
            if e.get("epoch") == prev.get("epoch"):
                if e["messages"][:len(prev["messages"])] != prev["messages"]:
                    errors.append("stream %s: entry %d (%s) is not a prefix extension of the previous entry of "
                                  "epoch %s" % (e["stream"], i, e.get("id"), e.get("epoch")))
            elif prev.get("kind") != "compaction":
                notes.append("stream %s: epoch restart at entry %d (%s) with no compaction entry before it"
                             % (e["stream"], i, e.get("id")))
        seen_streams[e["stream"]] = e


def _check_counts(counts, entries, errors) -> None:
    """The fixture's own `counts` block against what its entries hold."""
    actual = {"turns": sum(1 for e in entries if e["kind"] == "turn"),
              "compactions": sum(1 for e in entries if e["kind"] == "compaction"),
              "streams": collections.Counter(e["stream"] for e in entries)}
    for key in ("turns", "compactions"):
        if key in counts and counts[key] != actual[key]:
            errors.append("counts.%s = %r but the fixture holds %d" % (key, counts[key], actual[key]))
    if isinstance(counts.get("streams"), dict) and counts["streams"] != dict(actual["streams"]):
        errors.append("counts.streams = %r but the fixture holds %r" % (counts["streams"], dict(actual["streams"])))


def _check_pii(fixture, path, redact_path, names, errors, notes) -> None:
    """The PII rescan of the stored fixture and of the sidecar beside it."""
    forbidden: list[str] = []
    if redact_path and os.path.isfile(redact_path):
        with open(redact_path, encoding="utf-8") as f:
            forbidden += [pair[0] for pair in json.load(f)]
    elif redact_path:
        notes.append("redaction rules file %s not found; its patterns were not checked" % redact_path)
    issues, info = scan_pii(fixture, names=names, forbidden=forbidden)
    for issue in issues:
        errors.append("PII hit: %s" % issue)
    # The sidecar beside it is a published file too (build_checks.py keeps the captured tool names across
    # rebuilds), so it gets the same rescan. It is optional: a bare fixture has none.
    sidecar_path = replay.checks_path(path)
    if os.path.isfile(sidecar_path):
        try:
            with open(sidecar_path, encoding="utf-8") as f:
                sidecar = json.load(f)
        except ValueError as exc:
            errors.append("sidecar %s does not parse: %s" % (os.path.basename(sidecar_path), exc))
        else:
            for issue in scan_pii(sidecar, names=names, forbidden=forbidden)[0]:
                errors.append("PII hit in %s: %s" % (os.path.basename(sidecar_path), issue))
    if info.get("secret:hex40+"):
        notes.append("%d hex40+ git SHAs (info only)" % info["secret:hex40+"])


def check_capture_fixture(path: str, redact_path: Optional[str] = None, names: Optional[list[str]] = None
                          ) -> tuple[bool, list[str], list[str]]:
    """(ok, errors, notes) for a built capture fixture: structure, payload rebuild through bench/cases/replay.py,
    stream prefix consistency inside each epoch, and the PII rescan on the stored fixture."""
    errors: list[str] = []
    notes: list[str] = []
    try:
        fixture = omp_fixture.load_fixture(path)
    except (OSError, ValueError) as exc:
        return False, ["fixture does not load: %s" % exc], notes
    if fixture.get("fixture_version") != FIXTURE_VERSION:
        errors.append("fixture_version %r (expected %d)" % (fixture.get("fixture_version"), FIXTURE_VERSION))
    pool = fixture.get("messages")
    entries = fixture.get("turns")
    if not isinstance(pool, list) or not isinstance(entries, list) or not entries:
        return False, errors + ["fixture needs a messages pool and a non-empty turns list"], notes
    _check_entries(fixture, pool, entries, errors, notes)
    if fixture.get("counts"):
        _check_counts(fixture["counts"], entries, errors)
    _check_pii(fixture, path, redact_path, names, errors, notes)
    return not errors, errors, notes


# --------------------------------------------------------------------------------------------- CLI

def load_names(path: Optional[str]) -> list[str]:
    """The --names file, with the file named when it is missing or unreadable."""
    if not path:
        return []
    try:
        return omp_fixture.load_names(path)
    except OSError as exc:
        raise UserError("names file not readable: %s (%s)" % (path, exc.strerror or exc))
    except ValueError as exc:
        raise UserError("names file %s is not valid JSON: %s" % (path, exc))


def _print_skipped(skipped: list[tuple[str, str]]) -> None:
    """The skip list: a reason starting with WARNING is a kept-but-flagged pair and goes to stderr."""
    warns, skips = [], []
    for name, reason in skipped:
        (warns if reason.startswith("WARNING") else skips).append((name, reason))
    if skips:
        print("skipped:")
        for name, reason in skips:
            print("  %s: %s" % (name, reason))
    for name, reason in warns:
        print("%s (%s)" % (reason, name), file=sys.stderr)


def cmd_build(args) -> int:
    rules = None
    if os.path.isfile(args.redact):
        rules = load_rules(args.redact)
    else:
        print("note: no rules file at %s; only the built-in generic rules run (home directories, co-author "
              "trailers)" % args.redact, file=sys.stderr)
    t0 = time.time()
    fixture, summary = build_capture_fixture(
        args.capture, rules=rules or (), keep=args.keep, skip=args.skip,
        suite=args.suite, case=args.case, session_id=args.session_id, provider=args.provider)
    n_rules = len(rules) if rules else 0

    print("capture %s: %d dump pairs, %d chat requests kept" % (args.capture, summary["pairs"], summary["entries"]))
    _print_skipped(summary["skipped"])
    print("streams (dump order preserved):")
    for name, n, turns, comps, epochs in summary["streams"]:
        print("  %s: %d entries (%d turns, %d compactions), epochs 0-%d" % (name, n, turns, comps, epochs))
    for r in summary["restarts"]:
        print("  epoch restart in %s at %s (%d messages -> %d): the summary the compacted run handed over, the "
              "answer of %d_req.json, sits in the new epoch's first message -> kind \"compaction\" there, then "
              "epoch %d"
              % (r["stream"], r["file"], r["from"], r["to"], r["marked_ms"], r["epoch"]))
    for r in summary["new_streams"]:
        print("  shorter request at %s (%d messages -> %d): same system prompt as %s, no compaction evidence -> "
              "new stream %s" % (r["file"], r["from"], r["to"], r["same_as"], r["stream"]))
    for r in summary["split_streams"]:
        print("warning: the system prompt of stream %s (first sent at %s) shares its first line with the system "
              "prompt of stream %s but is not the same prompt (a block added or dropped mid-session?); it became a "
              "stream of its own" % (r["stream"], r["file"], r["same_as"]), file=sys.stderr)
    print("message pool: %d unique messages for %d entries" % (summary["pool"], summary["entries"]))

    if args.recount:
        print("re-counting prompts through %s: %d requests (max_tokens=1 each) ..."
              % (args.recount, len(fixture["turns"])), file=sys.stderr)
        try:
            recount_tokens(fixture, args.recount)
        except RuntimeError as exc:
            print("ERROR: %s" % exc, file=sys.stderr)
            return 1

    names = load_names(args.names)
    forbidden = [pair[0].pattern for pair in (rules or [])]
    # The sidecar's tool names are redacted and scanned here, with the fixture, because build_checks.py keeps
    # captured_tools across every rebuild: nothing is written unless both are clean.
    starter = sidecar_starter(summary["tool_counts"], rules or ())
    issues, info = scan_pii([fixture, starter], names=names, forbidden=forbidden)
    if issues:
        print("PII scan of the redacted fixture and its sidecar starter FAILED with %d hit(s); nothing was "
              "written:" % len(issues), file=sys.stderr)
        for issue in issues:
            print("  - %s" % issue, file=sys.stderr)
        return 1

    omp_fixture.save_fixture(fixture, args.output)
    sidecar, vocab = write_sidecar(args.output, starter)
    size_mb = os.path.getsize(args.output) / (1024 * 1024)
    print("redaction: %d file rules + the built-in generic ones; rescan clean (%d hex40+ git SHAs, info only)"
          % (n_rules, info.get("secret:hex40+", 0)))
    print("wrote %s (%.2f MB) in %.1fs; sidecar starter %s"
          % (args.output, size_mb, time.time() - t0, sidecar))
    if isinstance(vocab, str):
        print('  sidecar "vocabulary": %r — every tool name seen matches that built-in table; the claude-code and '
              "codex tables are read off public docs, NOT off a capture: check the roles and argument keys "
              "against your agent before shipping" % vocab)
    else:
        seen = ", ".join(sorted(starter["captured_tools"])) or "none"
        print('  sidecar "vocabulary": {} — no built-in table matches the tool names seen (%s). Fill it in: '
              '{"vocabulary": {"tools": {NAME: {"category": ..., "target": {...}}}}}; the categories are look, '
              "wait, change, delegate, plan, shell; counts of the tools seen are in the sidecar's captured_tools. "
              "docs/capture-traces.md has the shape." % seen)
    print("Remember: the proxy stores only request/response bodies, never headers, so the API key is not in the "
          "capture — but the capture holds the whole session: you decide what of it may be published.")
    print("Next: python3 tools/capture_fixture.py check %s --redact %s --names %s, then the real replay and "
          "`make add-ref` on two reference runs to fill the sidecar's accepted steps."
          % (args.output, args.redact, args.names or "sources/names.json"))
    return 0


def cmd_check(args) -> int:
    names = load_names(args.names)
    ok, errors, notes = check_capture_fixture(args.output, redact_path=args.redact, names=names)
    fixture = omp_fixture.load_fixture(args.output)
    print("checking %s" % args.output)
    print("  %d entries, %d unique messages, streams %s, model %s"
          % (len(fixture["turns"]), len(fixture["messages"]),
             (fixture.get("counts") or {}).get("streams"), fixture.get("model")))
    selected = replay.select_entries(fixture)
    print(report.blocks_tui([replay.dry_run_table(selected),
                             report.Note(replay.summary_line(selected))]))
    for note in notes:
        print("  note: %s" % note)
    if ok:
        print("Check PASSED: structure, payload rebuild, prefix consistency and a clean PII rescan.")
        return 0
    print("Check FAILED with %d error(s):" % len(errors), file=sys.stderr)
    for e in errors:
        print("  - %s" % e, file=sys.stderr)
    return 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="build a fixture from a tools/proxy.py capture directory")
    b.add_argument("--capture", required=True, help="the captures/dumps/<topic>/ directory")
    b.add_argument("-o", "--output", required=True, help="output fixture (.json.gz); the sidecar goes beside it")
    b.add_argument("--redact", default=DEFAULT_REDACT,
                   help="JSON file of [regex, replacement] pairs, kept out of git (default sources/redact.json)")
    b.add_argument("--names", help="JSON list of regexes that must not appear (the scanner's --names format)")
    b.add_argument("--keep", help="regex on the system prompt's first line: force such requests in")
    b.add_argument("--skip", help="regex on the system prompt's first line: drop such requests")
    b.add_argument("--recount", metavar="ENDPOINT",
                   help="re-count prompt tokens through this OpenAI-compatible base URL (SENDS REQUESTS: ask "
                        "before running it against a server someone else uses)")
    b.add_argument("--suite", default="coding", help="fixture suite label (default %(default)s)")
    b.add_argument("--case", default="", help="fixture case label (default: the session id)")
    b.add_argument("--session-id", help="fixture session_id (default: the capture directory name)")
    b.add_argument("--provider", default="LOCAL-8133", help="fixture provider label")

    c = sub.add_parser("check", help="re-check a built fixture and print its selection table")
    c.add_argument("output", metavar="FIXTURE", help="the built fixture (.json.gz)")
    c.add_argument("--redact", default=DEFAULT_REDACT,
                   help="its rules file: these patterns must not appear (skipped with a note when missing)")
    c.add_argument("--names", help="JSON list of regexes that must not appear")

    args = ap.parse_args(argv)
    try:
        if args.cmd == "build":
            return cmd_build(args)
        return cmd_check(args)
    except NoChatRequestsKeptError as exc:
        _print_skipped(exc.skipped)  # the builder raised before it could return them, and they are the answer
        print("error: %s" % exc, file=sys.stderr)
        return 2
    except UserError as exc:  # a bad flag, pattern or file name: one line, not a traceback
        print("error: %s" % exc, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
