#!/usr/bin/env python3
"""Build and check replay fixtures from omp sessions.

Converts recorded omp sessions (main agent, subagents, compactions) into a deduplicated,
redacted fixture JSON file (.json.gz) for long-context benchmark replays.

Subcommands:
    build-proxy: retired; use tools/capture_fixture.py build.
    build: Load an omp session and snapshot, redact PII, optionally re-count tokens with SplashCounter,
           deduplicate messages into a pool, and save to fixtures/<name>.json.gz.
    check: Validate a fixture's structure, turn count, message reconstruction, and scan for PII.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time
from typing import Any, Optional, Union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import omp_requests  # noqa: E402
import omp_session  # noqa: E402
from fixture_pool import message_key
from redaction import (
    DEFAULT_REDACT,
    Rules,
    load_rules,
    redact_obj,
    redact_text,
    scan_pii,
)

# --------------------------------------------------------------------------------------------- Redaction rules
#
# The rules file, the redaction helpers and the PII rescan live in tools/redaction.py, shared with
# tools/capture_fixture.py and tools/judge_fixture.py, so every builder uses the same sources/redact.json rules,
# the same --names behaviour and the same fail-on-hit rule. Only the omp-specific in-place stream redaction,
# which knows the session types, stays here.


def redact_stream(stream: omp_session.Stream, rules: Rules = ()) -> None:
    """Redact a loaded stream in place upfront."""
    if stream.header:
        stream.header = redact_obj(stream.header, rules)
    if stream.session_init:
        stream.session_init = redact_obj(stream.session_init, rules)
    if stream.entries:
        stream.entries = redact_obj(stream.entries, rules)
    if stream.branch:
        stream.branch = redact_obj(stream.branch, rules)
    for t in stream.turns:
        if t.model:
            t.model = redact_text(t.model, rules)
        if t.provider:
            t.provider = redact_text(t.provider, rules)
        if t.tool_calls:
            t.tool_calls = redact_obj(t.tool_calls, rules)
        if t.timestamp:
            t.timestamp = redact_text(t.timestamp, rules)
    for c in stream.compactions:
        if c.timestamp:
            c.timestamp = redact_text(c.timestamp, rules)


# --------------------------------------------------------------------------------------------- Fixture builder

FIXTURE_VERSION = 1

def build_fixture(
    session_path: str,
    snapshot_path: str,
    counter: Optional[Any] = None,
    suite: str = "conv-2",
    case: str = "case-a",
    rules: Rules = (),
) -> dict:
    """Build a complete fixture dictionary from session and snapshot.

    `rules` are the redaction rules (see load_rules). With a counter, prompt_tokens is the re-count of the redacted
    request and the compactions' recorded_prompt_tokens is the count of the unredacted request.
    """
    sess = omp_session.load_session(session_path)
    snap = omp_requests.load_snapshot(snapshot_path)

    raw_streams: dict[str, Any] = {}
    raw_snap = None
    if counter is not None:
        # Unredacted copy: compaction requests have no recorded prompt count, so count what the original server saw.
        raw_snap = omp_requests.load_snapshot(snapshot_path)
        raw_streams = {st.name: st for st in omp_session.load_session(session_path).streams()}

    # Redact upfront for high performance
    for st in sess.streams():
        redact_stream(st, rules)
    snap = redact_obj(snap, rules)

    # Collect all items (turns and compactions) and sort chronologically
    all_items = []
    stream_order = {st.name: i for i, st in enumerate(sess.streams())}

    for st in sess.streams():
        for t in st.turns:
            all_items.append(("turn", t.start, st, t.index, t))
        for i, c in enumerate(st.compactions):
            ts = omp_session.parse_iso(c.timestamp)
            all_items.append(("compaction", ts, st, i, c))

    all_items.sort(key=lambda x: (x[1], stream_order[x[2].name], x[3]))

    messages_pool: list[dict] = []
    msg_to_index: dict[str, int] = {}

    def get_msg_idx(m: dict) -> int:
        key = message_key(m)
        idx = msg_to_index.get(key)
        if idx is None:
            idx = len(messages_pool)
            msg_to_index[key] = idx
            messages_pool.append(m)
        return idx

    turns_list = []
    for kind, _start_time, st, idx, item in all_items:
        if kind == "turn":
            t = item
            notes: list = []
            req = omp_requests.build_request(st, idx, snap, notes=notes)
            msg_indices = [get_msg_idx(m) for m in req.get("messages", [])]
            tools = req.get("tools")
            params = {k: v for k, v in req.items() if k not in ("messages", "tools")}

            # Re-count tokens or fallback to recorded promptTokens
            if counter is not None:
                prompt_tokens = counter.count(req)
            else:
                prompt_tokens = t.prompt_tokens or 0

            # Extract recorded answer from the active branch entry
            e = st.branch[t.branch_pos]
            m = e["message"]
            texts = [
                b for b in m.get("content") or []
                if b.get("type") == "text" and b.get("text") and not omp_requests.js_is_blank(b["text"])
            ]
            assistant_text = "".join(omp_requests.well_formed(b["text"]) for b in texts) if texts else None
            thinking = [
                b for b in m.get("content") or []
                if b.get("type") == "thinking" and b.get("thinking") and not omp_requests.js_is_blank(b["thinking"])
            ]
            reasoning_content = "\n".join(b["thinking"] for b in thinking) if thinking else None
            calls = [b for b in m.get("content") or [] if b.get("type") == "toolCall"]
            tool_calls = [
                {
                    "id": tc.get("id"),
                    "type": "function",
                    "function": {
                        "name": tc.get("name"),
                        "arguments": (
                            omp_requests.js_stringify(tc.get("arguments", {}))
                            if isinstance(tc.get("arguments"), (dict, list))
                            else (tc.get("arguments") or "")
                        ),
                    },
                }
                for tc in calls
            ] if calls else None

            if assistant_text is None and (reasoning_content or tool_calls):
                assistant_text = ""

            recorded_answer = {
                "role": "assistant",
                "content": assistant_text,
                "tool_calls": tool_calls,
                "reasoning_content": reasoning_content,
                "stopReason": t.stop_reason or m.get("stopReason"),
            }

            epoch = t.compaction_epoch if t.compaction_epoch is not None else 0
            label = f"main/e{epoch}" if st.name == "main" else st.name
            turn_id = f"{st.name.replace('/', '_')}_turn_{idx}"

            turns_list.append({
                "id": turn_id,
                "stream": st.name,
                "label": label,
                "kind": "turn",
                "turn": idx,
                "compaction": None,
                "epoch": epoch,
                "messages": msg_indices,
                "tools": tools,
                "params": params,
                "prompt_tokens": prompt_tokens,
                "recorded_prompt_tokens": t.prompt_tokens,
                "recorded_output_tokens": t.output_tokens,
                "recorded_answer": recorded_answer,
                "time": t.timestamp,
            })
        else:
            c = item
            notes = []
            req = omp_requests.build_compaction_request(st, idx, snap, notes=notes)
            msg_indices = [get_msg_idx(m) for m in req.get("messages", [])]
            tools = req.get("tools")
            params = {k: v for k, v in req.items() if k not in ("messages", "tools")}

            if counter is not None:
                prompt_tokens = counter.count(req)
            else:
                prompt_tokens = c.tokens_before or 0

            recorded_prompt_tokens = None
            if counter is not None:
                raw_req = omp_requests.build_compaction_request(raw_streams[st.name], idx, raw_snap, notes=[])
                recorded_prompt_tokens = counter.count(raw_req)

            e = st.branch[c.branch_pos]
            summary_text = e.get("summary") or ""
            recorded_answer = {
                "role": "assistant",
                "content": summary_text,
                "summary": summary_text,
            }

            epoch = idx
            label = f"main/c{idx}"
            comp_id = f"{st.name.replace('/', '_')}_compaction_{idx}"

            turns_list.append({
                "id": comp_id,
                "stream": st.name,
                "label": label,
                "kind": "compaction",
                "turn": None,
                "compaction": idx,
                "epoch": epoch,
                "messages": msg_indices,
                "tools": tools,
                "params": params,
                "prompt_tokens": prompt_tokens,
                "recorded_prompt_tokens": recorded_prompt_tokens,
                "recorded_output_tokens": None,
                "recorded_answer": recorded_answer,
                "time": c.timestamp,
            })

    session_id = sess.main.header.get("id") if sess.main.header else os.path.basename(session_path).replace(".jsonl", "")
    model = snap.get("model", "unsloth/Qwen3.8-Flash-Next-GGUF")

    streams: dict[str, int] = {}
    for t in turns_list:
        streams[t["stream"]] = streams.get(t["stream"], 0) + 1
    counts = {
        "turns": sum(1 for t in turns_list if t["kind"] == "turn"),
        "compactions": sum(1 for t in turns_list if t["kind"] == "compaction"),
        "streams": streams,
    }

    fixture = {
        "fixture_version": FIXTURE_VERSION,
        "suite": suite,
        "case": case,
        "session_id": session_id,
        "model": model,
        "provider": "LOCAL-8133",
        "counts": counts,
        "messages": messages_pool,
        "turns": turns_list,
    }
    return fixture


def reconstruct_turn_request(fixture: dict, turn: dict) -> dict:
    """Reconstruct the full chat completion request dict for a given turn."""
    pool = fixture["messages"]
    messages = [pool[i] for i in turn["messages"]]
    req = {
        **turn["params"],
        "messages": messages,
    }
    if turn.get("tools") is not None:
        req["tools"] = turn["tools"]
    return req


def save_fixture(fixture: dict, path: str) -> None:
    """Save fixture to disk (compressed if path ends with .gz)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    raw = json.dumps(fixture, separators=(",", ":")).encode("utf-8")
    if path.endswith(".gz"):
        with gzip.open(path, "wb") as f:
            f.write(raw)
    else:
        with open(path, "wb") as f:
            f.write(raw)


def load_fixture(path: str) -> dict:
    """Load fixture from disk (supporting .gz and uncompressed .json)."""
    if path.endswith(".gz"):
        with gzip.open(path, "rb") as f:
            return json.loads(f.read().decode("utf-8"))
    else:
        with open(path, "rb") as f:
            return json.loads(f.read().decode("utf-8"))


def _header_errors(fixture):
    """(errors, fatal) of a fixture's top-level keys, version, provider and its messages / turns types; fatal when
    nothing else can be checked."""
    errors = []
    required_meta = ["fixture_version", "suite", "case", "session_id", "model", "provider", "counts", "messages", "turns"]
    for k in required_meta:
        if k not in fixture:
            errors.append(f"Missing top-level key: {k}")
    if errors:
        return errors, True

    if fixture["fixture_version"] != FIXTURE_VERSION:
        errors.append(f"Unsupported fixture_version {fixture['fixture_version']} (expected {FIXTURE_VERSION})")
    if fixture.get("provider") != "LOCAL-8133":
        errors.append(f"Expected provider LOCAL-8133, got {fixture.get('provider')}")

    if not isinstance(fixture["messages"], list):
        errors.append("fixture['messages'] must be a list")
        return errors, True
    if not isinstance(fixture["turns"], list):
        errors.append("fixture['turns'] must be a list")
        return errors, True
    return errors, False


def _count_errors(fixture):
    """The errors of the fixture's counts block against its turn entries."""
    errors = []
    turns = fixture["turns"]
    counts = fixture["counts"]
    turns_count = sum(1 for t in turns if t.get("kind") == "turn")
    comps_count = sum(1 for t in turns if t.get("kind") == "compaction")
    stream_counts: dict[str, int] = {}
    for t in turns:
        stream_counts[t.get("stream")] = stream_counts.get(t.get("stream"), 0) + 1
    if turns_count != counts.get("turns"):
        errors.append(f"counts.turns = {counts.get('turns')} but fixture has {turns_count} turn entries")
    if comps_count != counts.get("compactions"):
        errors.append(f"counts.compactions = {counts.get('compactions')} but fixture has {comps_count}")
    if stream_counts != counts.get("streams"):
        errors.append(f"counts.streams {counts.get('streams')} != actual {stream_counts}")
    return errors


def _turn_token_errors(fixture, t):
    """The errors of one turn's prompt token count and recorded answer."""
    tid = t.get("id")
    errors = []
    pt = t["prompt_tokens"]
    if not (isinstance(pt, int) and pt > 0):
        errors.append(f"Turn {tid} has invalid prompt_tokens: {pt}")
    elif fixture.get("prompt_tokens_recounted") is False and pt != t["recorded_prompt_tokens"]:
        errors.append(f"Turn {tid}: prompt_tokens_recounted is false but prompt_tokens != recorded_prompt_tokens")
    if t["recorded_answer"].get("role") != "assistant":
        errors.append(f"Turn {tid} recorded_answer role != 'assistant'")
    return errors


def _turn_request_errors(fixture, t):
    """The errors of one turn's rebuilt request."""
    tid = t.get("id")
    errors = []
    try:
        req = reconstruct_turn_request(fixture, t)
    except Exception as exc:  # noqa: BLE001 any failure to rebuild a request is a finding about the fixture
        return [f"Turn {tid} reconstruction failed: {exc}"]
    msgs = req.get("messages")
    if not msgs:
        errors.append(f"Turn {tid} reconstructed empty messages")
    elif msgs[-1].get("role") not in ("user", "tool"):
        errors.append(f"Turn {tid} last message role is {msgs[-1].get('role')!r}, expected user or tool")
    if t["kind"] == "compaction" and t["params"].get("tool_choice") != "none":
        errors.append(f"Compaction {tid} params.tool_choice is not 'none'")
    return errors


def _turn_errors(fixture, i, t, seen_ids):
    """The errors of one turn entry (`seen_ids`: the ids of the turns before it, which it joins)."""
    tid = t.get("id")
    required_turn_keys = [
        "id", "stream", "label", "kind", "turn", "compaction", "epoch",
        "messages", "tools", "params", "prompt_tokens", "recorded_prompt_tokens", "recorded_output_tokens",
        "recorded_answer", "time",
    ]
    missing = [k for k in required_turn_keys if k not in t]
    if missing:
        return [f"Turn #{i} ({tid}) missing keys: {missing}"]
    errors = []
    if tid in seen_ids:
        errors.append(f"Duplicate turn id: {tid}")
    seen_ids.add(tid)

    pool = fixture["messages"]
    if not all(isinstance(m, int) and 0 <= m < len(pool) for m in t["messages"]):
        errors.append(f"Turn {tid} references an invalid message index")
        return errors

    return errors + _turn_token_errors(fixture, t) + _turn_request_errors(fixture, t)


def check_fixture(
    fixture_or_path: Union[dict, str],
    redact_rules_path: Optional[str] = None,
    names: Optional[list[str]] = None,
    forbidden: Optional[list[str]] = None,
    info: Optional[dict[str, Any]] = None,
) -> tuple[bool, list[str]]:
    """Check fixture integrity against its own counts block, reconstruct every entry, and scan for PII.

    `forbidden` are extra regexes (redact-file patterns) and `names` the scanner's --names regexes; any hit fails.
    `redact_rules_path` is a convenience: its regexes are added to `forbidden`. `info` (if given) receives notes.
    """
    if isinstance(fixture_or_path, str):
        if not os.path.isfile(fixture_or_path):
            return False, [f"Fixture file not found: {fixture_or_path}"]
        try:
            fixture = load_fixture(fixture_or_path)
        except Exception as exc:
            return False, [f"Failed to load fixture JSON: {exc}"]
    else:
        fixture = fixture_or_path

    errors, fatal = _header_errors(fixture)
    if fatal:
        return False, errors
    errors += _count_errors(fixture)
    seen_ids = set()
    for i, t in enumerate(fixture["turns"]):
        errors += _turn_errors(fixture, i, t, seen_ids)

    forbidden = list(forbidden or [])
    if redact_rules_path:
        with open(redact_rules_path, encoding="utf-8") as f:
            forbidden += [pair[0] for pair in json.load(f)]
    pii_issues, pii_info = scan_pii(fixture, names=names, forbidden=forbidden)
    for issue in pii_issues:
        errors.append(f"PII hit: {issue}")
    if info is not None:
        info.update(pii_info)
        info["forbidden_patterns"] = len(forbidden) + len(names or [])

    return len(errors) == 0, errors


# --------------------------------------------------------------------------------------------- CLI

def load_names(path: Optional[str]) -> list[str]:
    if not path:
        return []
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    build_p = sub.add_parser("build", help="Build a fixture from session and snapshot")
    build_p.add_argument("--session", required=True, help="Path to main session .jsonl")
    build_p.add_argument("--snapshot", required=True, help="Path to snapshot JSON")
    build_p.add_argument("--output", default="fixtures/conv-2.json.gz", help="Output fixture file (.json.gz)")
    build_p.add_argument("--suite", default="conv-2", help="Suite identifier")
    build_p.add_argument("--case", default="case-a", help="Case identifier")
    build_p.add_argument("--redact", default=DEFAULT_REDACT,
                         help="JSON file of [regex, replacement] redaction pairs, kept out of git (default sources/redact.json)")
    build_p.add_argument("--names", help="JSON list of regexes (the scanner's --names format) that must not appear")
    build_p.add_argument("--recount", action="store_true", help="Re-count prompt tokens with SplashCounter")
    build_p.add_argument("--splash", default=None, help="Path to splash directory")
    build_p.add_argument("--gguf", default=None, help="Path to model GGUF")
    build_p.add_argument("--family", default=None, help="Model family")
    build_p.add_argument("--effort", default=None, help="Default reasoning effort")

    check_p = sub.add_parser("check", help="Check fixture structure and scan for PII")
    check_p.add_argument("--fixture", required=True, help="Path to fixture file (.json.gz)")
    check_p.add_argument("--redact", default=DEFAULT_REDACT,
                         help="redaction rules file whose regexes must not appear (skipped with a note if missing)")
    check_p.add_argument("--names", help="JSON list of regexes (the scanner's --names format) that must not appear")

    if sys.argv[1:2] == ["build-proxy"]:
        print("error: build-proxy is retired; build proxy captures with tools/capture_fixture.py build "
              "(docs/capture-traces.md)", file=sys.stderr)
        sys.exit(2)
    args = parser.parse_args()

    if args.cmd == "build":
        try:
            rules = load_rules(args.redact)
        except (OSError, ValueError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            sys.exit(1)
        counter = None
        if args.recount:
            try:
                import omp_tokens
                counter = omp_tokens.SplashCounter(
                    splash_dir=args.splash or omp_tokens.DEFAULT_SPLASH,
                    gguf_path=args.gguf,
                    family=args.family or omp_tokens.DEFAULT_FAMILY,
                    default_reasoning_effort=args.effort or omp_tokens.DEFAULT_EFFORT,
                )
                print(f"Initialized SplashCounter: {counter.describe()}")
            except Exception as exc:
                print(f"ERROR initializing SplashCounter: {exc}", file=sys.stderr)
                print("Run with Splash's venv python to enable re-counting:", file=sys.stderr)
                print(f"  ~/Code/splash/.venv/bin/python {sys.argv[0]} ...", file=sys.stderr)
                sys.exit(1)

        t0 = time.time()
        print(f"Building fixture from session {args.session} and snapshot {args.snapshot}...")
        fixture = build_fixture(args.session, args.snapshot, counter=counter, suite=args.suite, case=args.case, rules=rules)
        save_fixture(fixture, args.output)
        t1 = time.time()

        size_mb = os.path.getsize(args.output) / (1024 * 1024)
        print(f"Saved fixture to {args.output} ({size_mb:.2f} MB, {len(fixture['turns'])} turns, "
              f"{len(fixture['messages'])} unique messages in pool) in {t1 - t0:.1f}s")

        # Run verification check
        notes: dict[str, Any] = {}
        ok, errors = check_fixture(fixture, redact_rules_path=args.redact, names=load_names(args.names), info=notes)
        if ok:
            print(f"Verification check PASSED: structure valid, {len(fixture['turns'])} entries, zero PII hits "
                  f"({notes.get('forbidden_patterns')} forbidden patterns, {notes.get('secret:hex40+', 0)} hex40 info).")
        else:
            print(f"Verification check FAILED with {len(errors)} error(s):", file=sys.stderr)
            for err in errors:
                print(f"  - {err}", file=sys.stderr)
            sys.exit(1)

    elif args.cmd == "check":
        print(f"Checking fixture {args.fixture}...")
        t0 = time.time()
        redact_path = args.redact if os.path.isfile(args.redact) else None
        notes = {}
        ok, errors = check_fixture(args.fixture, redact_rules_path=redact_path, names=load_names(args.names), info=notes)
        t1 = time.time()
        if ok:
            fixture = load_fixture(args.fixture)
            print(f"Check PASSED in {t1 - t0:.2f}s:")
            print(f"  Suite: {fixture.get('suite')}, Case: {fixture.get('case')}")
            print(f"  Provider: {fixture.get('provider')}, Model: {fixture.get('model')}")
            c = fixture["counts"]
            print(f"  Entries: {len(fixture['turns'])} ({c['turns']} turns, {c['compactions']} compactions)")
            print(f"  Streams: {c['streams']}")
            print(f"  Message pool: {len(fixture['messages'])} unique messages")
            print(f"  PII scan: CLEAN (zero hits besides the allowlist; {notes.get('secret:hex40+', 0)} hex40 git SHAs, info only)")
            if redact_path:
                print(f"  Forbidden patterns checked: {notes.get('forbidden_patterns')}")
            else:
                print(f"  NOTE: {args.redact} not found; redaction-file patterns were not checked")
        else:
            print(f"Check FAILED with {len(errors)} error(s):", file=sys.stderr)
            for err in errors:
                print(f"  - {err}", file=sys.stderr)
            sys.exit(1)


if __name__ == "__main__":
    main()
