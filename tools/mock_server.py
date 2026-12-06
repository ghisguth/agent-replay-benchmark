#!/usr/bin/env python3
"""Mock OpenAI-compatible server for offline end-to-end runs of replay_bench.py (127.0.0.1 only).

    python3 tools/mock_server.py [--port N] [--delay SECONDS] [--log FILE]
                                [--flavor llamacpp|splash|kapitsa|mtplx|ollama|lmstudio|omlx|mlx-dspark|mlx_lm|generic]
                                [--cached-ratio R] [--chunk TOKENS] [--paths-log FILE] [--v0-chat-status CODE]
                                [--drop-stream-end] [--no-usage] [--loop-reasoning] [--speculation] [--no-vision]
                                [--break NAME]...

Prints `listening on http://127.0.0.1:PORT/v1` and serves until killed. Answers are deterministic: the right answer to
a recognised smoke, sanity, toolcall, math, reasoning, vision or depth prompt (bench/cases/smoke.py,
bench/cases/sanity.py, bench/cases/toolcall.py, bench/cases/canary.py, bench/cases/vision.py; for depth the needle
code is read out of the prompt, so the whole generated family is right
without a case table; a vision case is answered right only when its images arrive as data URLs of the case's media
type (PNG or JPEG, checked by magic bytes), as many as the case sends, and VS08's JPEG with EXIF Orientation 6),
else a tool call (the first tool offered, empty arguments) when the request has tools, else a short text. --break NAME
(repeatable) makes the answer to one named case wrong in a named way: see BREAK_NAMES. Streaming responses carry
usage and llama.cpp-style timings; --no-usage sends no usage block, so the client has to estimate the output tokens
from the streamed characters; flavor llamacpp also answers /props (so the CLI detects llama.cpp) and honours
"return_progress": true with prompt_progress chunks before the first token. Flavor mtplx answers /health and
/v1/models (owned_by mtplx) so the CLI detects MTPLX, sends only ": keep-alive" comments during --delay while it
prefills like MTPLX, publishes it on GET /v1/mtplx/snapshot (in_flight[].prefill_state for the id of the
request's x-mtplx-request-id header, answered as "chatcmpl-<id>"), and adds mtplx_progress / mtplx_stats to the decode
chunks. Flavor mlx-dspark answers `Server: mlx-dspark Python/3.11.18`, /v1/models (a snapshot-hash id, owned_by
mlx-dspark, x_mlx_dspark with HF cache paths for target and drafter) and /doctor, and ends a stream with x_mlx_dspark.
Flavor mlx_lm answers like mlx_lm.server (`Server: BaseHTTP/0.6 Python/3.11.18`, /health {"status": "ok"}, models
without owned_by); flavor splash answers `Server: Splash` (as the shipped splash-37c550ac states record); every
other flavor sends a `mock-server/1.0` Server header. The MTPLX prefill: a share --cached-ratio (default 0.9; a
request field "mock_cached_ratio" overrides it) of the
prompt is cached, the rest is prefilled in --chunk token steps (default 2048) taking --delay seconds in all: "started", a
short setup, a chunk reading with no new token (tokens_done == cached_tokens), then one reading per finished chunk, and the
entry is gone before the first token. --no-vision answers any request with an image part with HTTP 500 and
llama.cpp's error for a server without a projector (read from its source, not captured). --log appends one JSON line
per POST (the request body), flushed at once.
"""

import argparse
import base64
import contextlib
import json
import os
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
sys.path.append(os.path.dirname(os.path.abspath(__file__)))  # build_vision_assets, beside this file
from build_vision_assets import JPEG_MAGIC, PNG_MAGIC, exif_orientation  # noqa: E402  the JPEG parser of the assets

from bench.cases import canary as canary_cases  # noqa: E402  the gold answers, so a canned reply matches the validator
from bench.cases import depth as depth_cases  # noqa: E402  its needle-code shape, so an answer matches the validator
from bench.cases import toolcall  # noqa: E402  the case suite's own constants, so a canned answer is what it expects
from bench.cases import vision as vision_cases  # noqa: E402  its prompts and answers, so a reply matches the validator
from bench.cases.vision_assets import TURNED  # noqa: E402  the EXIF orientation VS08 carries

MODEL = "mock-model"
DSPARK_ID = "10c35caafbb80f7dc6a7a432cdd11af10a6d4818"
DSPARK_TARGET = "/Users/USER/.cache/huggingface/hub/models--mlx-community--Qwen3.8-27B-4bit/snapshots/" + DSPARK_ID
DSPARK_DRAFTER = ("/Users/USER/.cache/huggingface/hub/models--incoai--Qwen3.8-27B-DFlash2/snapshots/"
                  "015e795645c74b1a0eeef3b570031fb62e769bc5")
MLX_LM_ID = "mlx-community/Mock-4bit"
N_CTX = 65536
PROGRESS = (0.25, 0.5, 1.0)
CACHED_RATIO = 0.9  # flavor mtplx: the share of the prompt that is cached
CHUNK = 2048  # flavor mtplx: the prefill chunk size in tokens

# --break NAME makes one toolcall case (bench/cases/toolcall.py) answer wrongly in a named way:
#   escape     TL01 writes a real newline where the prompt asks for the two characters \n
#   markup     TL16 types the call into the content instead of making a native call
#   extra-key  TL08 adds the declared optional `tag` key the prompt tells the model to leave out
#   canary     MT01 answers a wrong number, RS01 ends without a FINAL line (the math and reasoning suites)
#   vision     VS02 counts one blue shape too many (one case only: the other ten stay right)
BREAK_NAMES = ("escape", "markup", "extra-key", "canary", "vision")

# llama.cpp's error for image input without a projector (--mmproj): message text observed from b12881, status 500
# per its source (unconfirmed)
NO_VISION_ERROR = {"error": {"code": 500, "type": "server_error", "message": (
    "image input is not supported - hint: if this is unexpected, you may need to provide the mmproj")}}
IMAGE_MAGIC = {"image/png": PNG_MAGIC, "image/jpeg": JPEG_MAGIC}


def _models(flavor, n_ctx=N_CTX):
    owner = {"llamacpp": "llamacpp", "splash": "splash", "kapitsa": "nace", "mtplx": "mtplx", "ollama": "library",
             "lmstudio": "organization_owner", "omlx": "omlx", "mlx-dspark": "mlx-dspark"}.get(flavor, "mock")
    entry = {"id": MODEL, "object": "model", "created": 0, "owned_by": owner}
    if flavor == "mlx-dspark":
        entry.update(id=DSPARK_ID, display_name=DSPARK_ID + " (mlx-dspark dflash)",
                     x_mlx_dspark={"mode": "dflash", "target": DSPARK_TARGET, "drafter": DSPARK_DRAFTER})
    elif flavor == "mlx_lm":
        entry = {"id": MLX_LM_ID, "object": "model", "created": 0}
    elif flavor == "llamacpp":
        entry["meta"] = {"n_ctx": n_ctx}
    elif flavor == "ollama":
        pass
    elif flavor == "lmstudio":
        entry.update({
            "type": "llm",
            "publisher": "mock",
            "arch": "mock_arch",
            "compatibility_type": "mlx",
            "quantization": "4bit",
            "state": "loaded",
            "max_context_length": n_ctx,
            "loaded_context_length": n_ctx,
        })
    else:
        entry["max_model_len"] = n_ctx
    return {"object": "list", "data": [entry]}


def _routes(flavor, n_ctx=N_CTX):
    routes = {"/v1/models": _models(flavor, n_ctx), "/health": {"status": "ok"}}
    if flavor == "splash":
        routes["/status"] = {
            "schema_version": 8,
            "identity": {
                "cache": {"build_id": "src-37c550ac52da173e58b6ab3f355af7915909d788551f83ec7efd09894b1f1390"},
                "kv": {"format": "bf16"},
            },
            "instance": {"model": MODEL},
        }
    if flavor == "kapitsa":
        routes["/cluster"] = {"proto": 1, "version": "0.2.31", "chip": "Apple M2 Max", "model": MODEL}
    if flavor == "omlx":
        routes["/admin/api/stats"] = {
            "cli_prefix": "omlx",
            "uptime_seconds": 14.5,
            "engines": {
                "mlx": {"version": "0.32.4"},
                "mlx-lm": {"version": "0.32.3.dev8+g0d4d3d04f", "commit": "0d4d3d04f1234567"},
            },
        }
    if flavor == "mtplx":
        routes["/health"] = {"ok": True, "model": MODEL, "chip": "Mock", "profile": {"name": "mock"},
                             "mlx_runtime": {"version": "0.0.0-mock"}}
    if flavor == "mlx-dspark":
        routes["/doctor"] = {"ok": True, "problems": [], "environment": {
            "version": "0.20.4", "platform": "Darwin", "machine": "arm64", "python": "3.11.18", "device": "Apple M2 Max",
            "chip": {"name": "Apple M2 Max", "generation": "M2", "family": "M2 Max", "gpu_cores": 38}},
            "models": [{"id": "qwen3.8-27b", "target": "mlx-community/Qwen3.8-27B-4bit", "mode": "dflash", "ready": True}]}
    if flavor == "llamacpp":
        routes["/props"] = {"default_generation_settings": {"n_ctx": n_ctx}, "total_slots": 1,
                            "model_path": "/models/mock-Q4.gguf", "build_info": "b9999-mock000"}
    if flavor == "ollama":
        routes["/api/version"] = {"version": "0.40.15"}
        routes["/api/ps"] = {
            "models": [{
                "name": MODEL, "model": MODEL, "size": 26123268259,
                "digest": "4010bd202712ea6bee89a163733011c461085c2bd1154caa2a49bcabb7c5eaa6",
                "details": {"parent_model": "", "format": "gguf", "family": "qwen35", "families": ["qwen35"],
                            "parameter_size": "27.3B", "quantization_level": "Q4_K_M"},
                "expires_at": "2026-11-09T11:43:08.938437-08:00", "size_vram": 26123268259,
                "context_length": 262144, "runner": "llamacpp",
            }],
        }
    if flavor == "lmstudio":
        routes["/api/v0/models"] = {
            "data": [{
                "id": MODEL,
                "object": "model",
                "type": "llm",
                "publisher": "mock",
                "arch": "mock_arch",
                "compatibility_type": "mlx",
                "quantization": "4bit",
                "state": "loaded",
                "max_context_length": n_ctx,
                "loaded_context_length": n_ctx,
            }]
        }
    return routes


def _is_image(part):
    return isinstance(part, dict) and part.get("type") == "image_url"


def _image_parts(msg):
    content = msg.get("content")
    return [p for p in content if _is_image(p)] if isinstance(content, list) else []


def _prompt_tokens(payload):
    """The prompt tokens the mock reports: the JSON of the messages over 4, an image part counted as
    vision_cases.IMAGE_TOKENS_EST instead of its base64 text."""
    messages = payload.get("messages", [])
    n_images = sum(len(_image_parts(m)) for m in messages)
    if n_images:
        messages = [dict(m, content=[p for p in m["content"] if not _is_image(p)]) if _image_parts(m) else m
                    for m in messages]
    return max(1, len(json.dumps(messages)) // 4) + n_images * vision_cases.IMAGE_TOKENS_EST


def _image_bytes(part, mime):
    """The decoded bytes of an image part whose data URL says `mime` and whose bytes start with its magic, else None."""
    url = (part.get("image_url") or {}).get("url") or ""
    prefix = "data:%s;base64," % mime
    if not url.startswith(prefix):
        return None
    try:
        data = base64.b64decode(url[len(prefix):], validate=True)
    except ValueError:
        return None
    return data if data.startswith(IMAGE_MAGIC[mime]) else None


def _exif_turn(data):
    """The EXIF Orientation of a JPEG the way a server that applies it reads it; None when it has none or no parse."""
    try:
        return exif_orientation(data)
    except ValueError:
        return None


_VISION_BY_PROMPT = {text: tid for tid, text in vision_cases.PROMPTS.items()}


def _vision_answer(content, breaks):
    """The right reply to a vision case (list-form user content), or None for any other list content: the case is
    found by its text part, and only data URLs of the case's media types with matching magic bytes, as many as the
    case sends, get the right answer. VS08 answers as a server that applies EXIF would only when its JPEG says
    Orientation 6, else as one that shows the stored pixels."""
    text = "\n".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")
    tid = _VISION_BY_PROMPT.get(text)
    if tid is None:
        return None
    imgs = [p for p in content if _is_image(p)]
    mimes = vision_cases.MIMES[tid]
    data = [_image_bytes(p, m) for p, m in zip(imgs, mimes)]
    if len(imgs) != len(mimes) or any(d is None for d in data):
        return "I cannot see the image."
    if tid == "VS08_EXIF_ORIENTATION" and _exif_turn(data[0]) != TURNED:
        return "SPOONS: %s" % vision_cases.SPOONS_WHERE_UNROTATED
    if "vision" in breaks and tid == "VS02_COLOR_COUNT":
        return json.dumps(dict(vision_cases.COLOR_COUNTS, blue=vision_cases.COLOR_COUNTS["blue"] + 1))
    return vision_cases.ANSWERS[tid]


def _call(i, name, args):
    return {"index": i, "id": "call_mock%d" % i, "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)}}


def _split_chunks(text, n=6):
    """Split text into up to n non-empty chunks (returning [text] when empty)."""
    if not text:
        return [text]
    if len(text) < n:
        return list(text)
    return [text[i:i + 1] for i in range(n - 1)] + [text[n - 1:]]


_CANARY_BY_PROMPT = {tc["prompt"]: tc for tc in canary_cases.CANARY_CASES}


def _canary_answer(tc, breaks):
    """The right reply to a math or reasoning case, from the case's own gold answer so it cannot disagree with the
    validator; --break canary spoils MT01 (one more than the answer) and RS01 (no FINAL line, no fallback)."""
    if "canary" in breaks and tc["id"] == "MT01":
        return "Working it out.\nFINAL: %d" % (int(tc["expected"]) + 1)
    if "canary" in breaks and tc["id"] == "RS01":
        return "I think the answer is probably the first one, but I am not sure."
    return "Working it out step by step.\nFINAL: %s" % tc["expected"]


def _sanity_answer(payload, tools, breaks=()):
    """The right answer to a recognised smoke, sanity, toolcall, math, reasoning or vision prompt
    (bench/cases/sanity.py, bench/cases/toolcall.py, bench/cases/canary.py, bench/cases/vision.py), else None.
    `breaks` is a set of BREAK_NAMES: the one case it names answers wrongly."""
    msgs = payload.get("messages") or []
    user = next((m.get("content") for m in reversed(msgs) if m.get("role") == "user"), None)
    if isinstance(user, list):
        answer = _vision_answer(user, breaks)
        return None if answer is None else (answer, [])
    if not isinstance(user, str):
        return None
    names = {(t.get("function") or {}).get("name") for t in tools}
    if user in _CANARY_BY_PROMPT:
        return _canary_answer(_CANARY_BY_PROMPT[user], breaks), []
    if user.startswith("Summarize this diff into a standard conventional commit"):
        return "feat(storage): add async save with empty-data check", []
    if user.startswith("Route this user command"):
        return '{"route": "docker_rebuild", "confidence": 0.9, "args": {}}', []
    if "weather metrics for Seattle" in user and "get_weather" in names:
        return "", [_call(0, "get_weather", {"location": "Seattle, WA"})]
    if user.startswith("Return the capital as a JSON object"):
        return '{"capital": "Paris"}', []
    if user.startswith("Count from 1 to 5"):
        return "1, 2, 3, 4, 5", []
    if "weather in Paris and in Tokyo" in user and "get_weather" in names:
        return "", [_call(0, "get_weather", {"location": "Paris"}), _call(1, "get_weather", {"location": "Tokyo"})]
    if "250 euros" in user and "convert_currency" in names:
        return "", [_call(0, "convert_currency", {"amount": 250, "from": "EUR", "to": "JPY"})]
    if "bags sell for" in user:
        return "36", []
    if user.rstrip().endswith("What is the vault access code for the archive room?"):
        return "AMBER-4417-HERON", []
    marker = "character for character, with no quotes and nothing else:\n"
    if marker in user:
        return user.split(marker, 1)[1], []
    # The toolcall suite (bench/cases/toolcall.py): the exact call its validator expects, taken from the case
    # constants so a canned answer and the check can never disagree. --break spoils exactly one of them. The depth
    # suite's needle answer sits at the end of that chain and needs the whole message list (a warm probe is a
    # multi-message prompt), which is why the chain carries `msgs`.
    return _toolcall_write_answer(msgs, user, names, breaks)


def _toolcall_write_answer(msgs, user, names, breaks):
    """The right answer to a toolcall prompt that writes a file or builds a call (TL01-TL05), else the next group."""
    if "src/config_loader.py" in user and "write_file" in names:
        content = toolcall.TL01_CONTENT
        if "escape" in breaks:
            content = content.replace("\\n", "\n", 1)  # a real newline where the file asks for the two characters \n
        return "", [_call(0, "write_file", {"path": toolcall.TL01_PATH, "content": content})]
    if "routing.json" in user and "write_file" in names:
        return "", [_call(0, "write_file", {"path": toolcall.TL02_PATH, "content": toolcall.TL02_CONTENT})]
    if "Add a label with this exact title" in user and "create_label" in names:
        return "", [_call(0, "create_label", {"title": toolcall.TL03_TITLE})]
    if "src/build_manifest.py" in user and "write_file" in names:
        return "", [_call(0, "write_file", {"path": toolcall.TL04_PATH, "content": toolcall.TL04_CONTENT})]
    if user.startswith("Submit the report") and "submit_report" in names:
        return "", [_call(0, "submit_report", dict(toolcall.TL05_ARGS))]
    return _toolcall_schema_answer(msgs, user, names, breaks)


def _toolcall_schema_answer(msgs, user, names, breaks):
    """The right answer to a toolcall prompt about schemas and optional keys (TL06-TL09), else the next group."""
    if "stays untouched" in user and "pick_mode" in names:
        return "", [_call(0, "pick_mode", {"mode": "checkpoint", "path": "notes.txt"})]
    if "Expose the api service" in user and "expose_service" in names:
        return "", [_call(0, "expose_service", {"name": "api", "port": 8080, "public": True})]
    if "Deploy the billing service" in user and "deploy" in names:
        args = {"service": "billing", "dry_run": False}
        if "extra-key" in breaks:
            args["tag"] = "v1.2.3"  # declared by the schema, left out because the prompt says so
        return "", [_call(0, "deploy", args)]
    if "invoices that are still open" in user and "list_invoices" in names:
        return "", [_call(0, "list_invoices", {"status": "open"})]
    if "How many days are in February in a leap year" in user:
        return "29", []
    return _toolcall_result_answer(msgs, user, names, breaks)


def _toolcall_result_answer(msgs, user, names, breaks):
    """The right answer to a toolcall prompt with parallel calls or a tool result (TL10-TL16), else None."""
    if "Read package.json, tsconfig.json and README.md" in user and "read_file" in names:
        return "", [_call(i, "read_file", {"path": p}) for i, p in enumerate(toolcall.TL11_FILES)]
    if "latest release build on main" in user and "get_build_number" in names:
        return "", [_call(0, "get_build_number", {"branch": "main"})]
    if "Answer with the total and the currency" in user:
        return "%s %s" % (toolcall.TL13_TOTAL, toolcall.TL13_CURRENCY), []
    if user.startswith("Read the file a.py") and "read_file" in names:
        return "", [_call(0, "read_file", {"path": "src/b.py"})]
    if "failed with HTTP 503" in user:
        return toolcall.TL15_FAIL_ID, []
    if "weather in Rome" in user and "get_weather" in names:
        if "markup" in breaks:
            return ('<tool_call>\n<function=get_weather>\n{"location": "Rome"}\n</function>\n</tool_call>', [])
        return "", [_call(0, "get_weather", {"location": "Rome"})]
    # The depth suite (bench/cases/depth.py): a generated haystack whose one needle line carries a code. Only its
    # two questions are answered this way, so a replay prompt that happens to hold a code-shaped word is not
    # mistaken for one; the code itself is read out of the prompt with the suite's own pattern, so the 18 cold
    # cases and the --depth-warm probes of them all get the right answer, and no case table is kept here. A warm
    # probe is a follow-up turn on its cold case (the cold messages, a reply, the warm question), so its code is
    # searched over every message's content, not only the last user message.
    if user.rstrip().endswith((depth_cases.COLD_QUESTION.strip(), depth_cases.WARM_QUESTION.strip())):
        for m in msgs:
            content = m.get("content")
            if isinstance(content, str):
                code = depth_cases.CODE_RE.search(content)
                if code:
                    return code.group(0), []
    return None


def _answer(payload, vary=False, breaks=()):
    """(content, tool_calls) for a request."""
    tools = payload.get("tools") or []
    canned = _sanity_answer(payload, tools, breaks)
    if canned is not None:
        content, calls = canned
        if vary:
            if calls:
                calls = [dict(calls[0], function=dict(calls[0]["function"], arguments='{"varied": true}'))] + calls[1:]
            else:
                content = (content + " (varied)").strip()
        return content, calls
    if tools:
        fn = tools[0].get("function") or {}
        name = fn.get("name") or "tool"
        args = "{}"
        if vary:
            req = ((fn.get("parameters") or {}).get("required") or [])
            key = req[0] if req else "varied"
            args = json.dumps({key: "varied"})
        return "", [{"index": 0, "id": "call_mock0", "type": "function",
                     "function": {"name": name, "arguments": args}}]
    return ("Mock answer (varied)." if vary else "Mock answer."), []


def _completion(payload, req_idx, loop_reasoning, vary_on, breaks):
    """The canned answer to one chat request: reasoning, content, tool calls, token counts, usage, finish reason and
    the llama.cpp style timings."""
    if loop_reasoning:
        reasoning_text = "Let me check the configuration file again carefully.\n" * 200
        content, tool_calls = "", []
        p_tok = _prompt_tokens(payload)
        c_tok = payload.get("max_tokens") or 4096
        usage = {"prompt_tokens": p_tok, "completion_tokens": c_tok, "total_tokens": p_tok + c_tok,
                 "completion_tokens_details": {"reasoning_tokens": c_tok}}
        finish = "length"
    else:
        reasoning_text = ""
        content, tool_calls = _answer(payload, vary=(vary_on is not None and req_idx == vary_on), breaks=breaks)
        p_tok = _prompt_tokens(payload)
        c_tok = 4 if tool_calls else 3
        usage = {"prompt_tokens": p_tok, "completion_tokens": c_tok, "total_tokens": p_tok + c_tok}
        finish = "tool_calls" if tool_calls else "stop"
    timings = {"prompt_n": p_tok, "prompt_ms": 10.0, "prompt_per_second": p_tok / 0.01,
               "predicted_n": c_tok, "predicted_ms": 20.0, "predicted_per_second": c_tok / 0.02}
    return SimpleNamespace(reasoning=reasoning_text, content=content, tool_calls=tool_calls, p_tok=p_tok, c_tok=c_tok,
                           usage=usage, finish=finish, timings=timings)


def _plain_response(flavor, no_usage, ans):
    """The body of a non-streaming chat answer."""
    msg = {"role": "assistant", "content": ans.content or None}
    if ans.reasoning:
        msg["reasoning_content"] = ans.reasoning
    if ans.tool_calls:
        msg["tool_calls"] = [{k: v for k, v in tc.items() if k != "index"} for tc in ans.tool_calls]
    res = {"id": "mock", "object": "chat.completion", "model": MODEL,
           "choices": [{"index": 0, "message": msg, "finish_reason": ans.finish}],
           "timings": ans.timings}
    if not no_usage:
        res["usage"] = ans.usage
    if flavor == "lmstudio":
        res["stats"] = {"tokens_per_second": 25.0, "time_to_first_token": 0.04,
                        "generation_time": 0.12, "stop_reason": "eosFound"}
        res["model_info"] = {"arch": "mock_arch", "quant": "4bit"}
    return res


def _add_stall_tool_chunks(chunks, tc_i, tc):
    """Append the chunks of one tool call to a stream that stalls; the first call is split into pieces. Returns the
    index of the chunk the stall goes before when this call is the first, else None."""
    if tc_i:
        chunks.append({"choices": [{"index": 0, "delta": {"tool_calls": [tc]}}]})
        return None
    fn = tc["function"]
    args = fn["arguments"]
    has_args = bool(args and args != "{}")
    chunks.append({"choices": [{"index": 0, "delta": {
        "tool_calls": [{"index": tc["index"], "id": tc["id"], "type": "function",
                        "function": {"name": fn["name"] if has_args else "",
                                     "arguments": ""}}]}}]})
    field, text = ("arguments", args) if has_args else ("name", fn["name"])
    for part in _split_chunks(text, 6):
        chunks.append({"choices": [{"index": 0, "delta": {
            "tool_calls": [{"index": tc["index"], "function": {field: part}}]}}]})
    if not has_args and args:
        chunks.append({"choices": [{"index": 0, "delta": {
            "tool_calls": [{"index": tc["index"], "function": {"arguments": args}}]}}]})
    return len(chunks) - 1


def _add_stall_chunks(chunks, content, tool_calls):
    """Append the content and tool-call chunks of a stream that stalls; the index of the chunk the stall goes
    before (the end of the content, or of the first tool call's first piece), None without either."""
    stall_at = None
    if content:
        for i, part in enumerate(_split_chunks(content, 6)):
            d = {"role": "assistant", "content": part} if i == 0 else {"content": part}
            chunks.append({"choices": [{"index": 0, "delta": d}]})
        stall_at = len(chunks) - 1
    for tc_i, tc in enumerate(tool_calls or ()):
        at = _add_stall_tool_chunks(chunks, tc_i, tc)
        if stall_at is None:
            stall_at = at
    return stall_at


def _add_plain_chunks(chunks, ans):
    """Append the reasoning, content and tool-call chunks of an ordinary stream."""
    if ans.reasoning:
        chunks.append({"choices": [{"index": 0, "delta": {
            "role": "assistant", "reasoning_content": ans.reasoning}}]})
    if ans.content:
        delta = {"content": ans.content} if ans.reasoning else {"role": "assistant", "content": ans.content}
        chunks.append({"choices": [{"index": 0, "delta": delta}]})
    if ans.tool_calls:
        chunks.append({"choices": [{"index": 0, "delta": {"tool_calls": ans.tool_calls}}]})


def _extra_telemetry(mock, ans, last):
    """Attach splash, kapitsa, or omlx telemetry fields to the final chunk."""
    flavor, p_tok = mock.flavor, ans.p_tok
    cached = p_tok // 2 if p_tok > 1 else 0
    if flavor == "splash":
        if "usage" in last:
            last["usage"] = dict(last["usage"], prompt_tokens_details={"cached_tokens": cached},
                                 completion_tokens_details={"reasoning_tokens": 0})
        # As in the recorded Splash states, timings and metrics.request_latency report the same decode rate
        timings = dict(ans.timings, cache_n=cached, predicted_per_second=150.0)
        metrics = {
            "prefill": {"tokens": p_tok},
            "decode": {"tokens": max(1, ans.c_tok - 1)},
            "request_latency": {
                "start_to_first_token_ms": 10.0, "first_token_to_done_ms": 20.0, "wall_ms": 30.2,
                "ttft_ms": 10.2, "queue_to_start_ms": 0.2, "stream_tokens_per_second": 150.0,
            },
            "cache": {"status": "hit", "matched_tokens": cached, "deduplicated_tokens": 0, "lane": 0},
        }
        if mock.speculation:
            if "usage" in last:
                last["usage"]["completion_tokens"] = 86
                last["usage"]["total_tokens"] = p_tok + 86
            timings.update(predicted_n=86, draft_n=98, draft_n_accepted=71)
            metrics["decode"]["tokens"] = 85
            metrics["speculation"] = {"drafted_tokens": 98, "accepted_draft_tokens": 71, "cycles": 14}
        last["timings"] = timings
        last["metrics"] = metrics
    elif flavor == "kapitsa" and "usage" in last:
        last["usage"] = dict(last["usage"], prompt_tokens_details={"cached_tokens": cached},
                             completion_tokens_details={"reasoning_tokens": 0},
                             kapitsa={"prefill_ms": 10.0, "decode_ms": 20.0})
    elif flavor == "omlx" and "usage" in last:
        last["usage"] = dict(last["usage"], input_tokens=p_tok, output_tokens=ans.c_tok,
                             prompt_tokens_details={"cached_tokens": cached},
                             completion_tokens_details={"reasoning_tokens": 0},
                             time_to_first_token=0.05, time_to_first_visible_token=0.05, total_time=0.15,
                             prompt_eval_duration=0.05, generation_duration=0.1,
                             prompt_tokens_per_second=226.1, generation_tokens_per_second=55.06)


def _last_chunk(mock, payload, ans, mtplx_stream):
    """(the stream's last chunk, the cached prompt tokens mtplx reports): usage and the flavor's own statistics."""
    flavor = mock.flavor
    p_tok = ans.p_tok
    last = {"choices": []}
    if not mock.no_usage:
        last["usage"] = ans.usage
    if flavor == "llamacpp":
        last["timings"] = ans.timings
    _extra_telemetry(mock, ans, last)
    # MTPLX: the share of the prompt the request says is cached (--cached-ratio, overridden per request by a
    # "mock_cached_ratio" field), which is both what the snapshot shows it prefilled from and what the final
    # chunk's mtplx_stats reports, so a client can tell a warm request from a cold one.
    mtplx_cached = 0
    if mtplx_stream:
        ratio = payload.get("mock_cached_ratio", mock.cached_ratio)
        mtplx_cached = min(p_tok - 1, int(p_tok * ratio)) if p_tok > 1 else 0
        last["mtplx_stats"] = {"ttft_s": max(mock.delay, 0.01), "prefill_tok_s": p_tok / max(mock.delay, 0.01),
                               "decode_tok_s": 150.0, "cached_tokens": mtplx_cached, "prompt_tokens": p_tok,
                               "completion_tokens": ans.c_tok}
    if flavor == "lmstudio":  # a stream carries only the draft counters (no speeds, no cache count)
        last["stats"] = {"total_draft_tokens_count": 49, "accepted_draft_tokens_count": 21,
                         "rejected_draft_tokens_count": 28}
    if flavor == "mlx-dspark":
        last["x_mlx_dspark"] = {"mode": "dflash", "accept_len": 5.714, "tokens_per_sec": 19.6,
                                "decode_tokens_per_sec": 50.9, "target_forwards": 15, "cap": 7,
                                "prompt_tokens": p_tok, "cached_tokens": 0, "completion_tokens": ans.c_tok,
                                "ttft_seconds": 0.5, "prefill_tokens_per_sec": p_tok / 0.5}
    return last, mtplx_cached


def _stream_chunks(mock, payload, ans, req_idx, mtplx_stream, kapitsa_telemetry=False):
    """(chunks, stall_at, cached tokens) of a streaming answer: the progress, content and finish chunks and the last
    chunk with the usage. `stall_at` is the index of the chunk the stall goes before, None without a stall."""
    p_tok = ans.p_tok
    chunks = []
    if mock.flavor in ("llamacpp", "splash") and payload.get("return_progress"):
        chunks += [{"choices": [{"index": 0, "delta": {}}],
                    "prompt_progress": {"total": p_tok, "cache": 0, "processed": int(p_tok * f),
                                        "time_ms": int(10 * f)}} for f in PROGRESS]
    if mock.flavor == "kapitsa" and kapitsa_telemetry:
        cached = p_tok // 2 if p_tok > 1 else 0
        chunks += [{"kapitsa_progress": {"phase": 1, "prompt_tokens": p_tok, "cached_tokens": cached,
                                         "processed_tokens": int(p_tok * f), "completion_tokens": 0,
                                         "final": False}} for f in PROGRESS]
    stall_ms = mock.stall_ms
    do_stall = bool(stall_ms and stall_ms > 0 and (mock.stall_on is None or req_idx == mock.stall_on))
    stall_at = None
    if do_stall:
        stall_at = _add_stall_chunks(chunks, ans.content, ans.tool_calls)
    else:
        _add_plain_chunks(chunks, ans)
    if mtplx_stream:  # decode progress rides on the content chunks, the stats on the last one
        for c in chunks:
            c["mtplx_progress"] = {"completion_tokens": ans.c_tok}
    chunks.append({"choices": [{"index": 0, "delta": {}, "finish_reason": ans.finish}]})
    last, mtplx_cached = _last_chunk(mock, payload, ans, mtplx_stream)
    chunks.append(last)
    if mock.drop_stream_end:  # the server dies mid-answer: no finish chunk, no usage, no [DONE]
        chunks = chunks[:-2]
    return chunks, stall_at, mtplx_cached


class MockHandler(BaseHTTPRequestHandler):
    """The mock server's request handler; `mock` (a namespace of the server's settings and live state) is set on the
    subclass make_server builds."""
    protocol_version = "HTTP/1.0"
    mock = None

    def log_message(self, *a):
        pass

    def version_string(self):
        """The Server header: no trailing space when sys_version is empty (Splash sends exactly `Splash`)."""
        return " ".join(v for v in (self.server_version, self.sys_version) if v)

    def _json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        with contextlib.suppress(BrokenPipeError, ConnectionResetError):
            self.wfile.write(body)

    def _nap(self, secs):
        while secs > 0:  # keep-alives about every 0.25 s while "computing"
            step = min(secs, 0.25)
            time.sleep(step)
            secs -= step
            self.wfile.write(b": keep-alive\n\n")
            self.wfile.flush()

    def _mtplx_prefill(self, rid, p_tok, cached):
        """Prefill as MTPLX does it: ": keep-alive" comments on the stream and the state published on the snapshot,
        `delay` seconds in all: "started", a setup, a chunk reading with no new token, one reading per finished
        `chunk` tokens of the uncached suffix; the entry is gone before the first token."""
        in_flight, lock, delay, chunk = self.mock.in_flight, self.mock.lock, self.mock.delay, self.mock.chunk
        new = p_tok - cached
        with lock:
            in_flight[rid] = {"phase": "started", "tokens_total": p_tok}
        try:
            self._nap(delay * 0.1)
            t0 = time.monotonic()
            state = {"phase": "chunk", "tokens_total": p_tok, "cached_tokens": cached, "new_prefill_tokens": new,
                     "chunk_size": chunk}
            with lock:
                in_flight[rid] = dict(state, tokens_done=cached, elapsed_s=0.0)
            done = 0
            while done < new:
                n = min(chunk, new - done)
                self._nap(delay * 0.9 * n / new)
                done += n
                with lock:
                    in_flight[rid] = dict(state, tokens_done=cached + done, elapsed_s=time.monotonic() - t0)
        finally:
            with lock:
                in_flight.pop(rid, None)

    def _note_path(self):
        if self.mock.paths_log:
            with open(self.mock.paths_log, "a", encoding="utf-8") as f:
                f.write("%s %s\n" % (self.command, self.path.split("?")[0]))

    def do_GET(self):
        mock = self.mock
        path = self.path.split("?")[0]
        self._note_path()
        if path == "/mock/stats":
            with mock.lock:
                self._json(200, dict(mock.state))
        elif mock.flavor == "mtplx" and path == "/v1/mtplx/snapshot":
            with mock.lock:
                flights = [{"request_id": rid, "prefill_state": dict(ps) if ps else None}
                           for rid, ps in mock.in_flight.items()]
            self._json(200, {"active_requests": len(flights), "in_flight": flights})
        elif path in mock.routes:
            self._json(200, mock.routes[path])
        else:
            self._json(404, {"error": "not found"})

    def _send_stream(self, chunks, stall_at, mtplx_stream, p_tok, mtplx_cached):
        mock = self.mock
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        try:
            if mtplx_stream:
                hint = self.headers.get("x-mtplx-request-id") or uuid.uuid4().hex
                rid = hint if hint.startswith("chatcmpl-") else "chatcmpl-" + hint
                self._mtplx_prefill(rid, p_tok, mtplx_cached)
            for idx, c in enumerate(chunks):
                if stall_at is not None and idx == stall_at:
                    time.sleep(mock.stall_ms / 1000.0)
                if "kapitsa_progress" in c:
                    self.wfile.write(b"event: kapitsa_progress\ndata: " + json.dumps(c).encode() + b"\n\n")
                else:
                    c.update(id="mock", object="chat.completion.chunk", model=MODEL)
                    self.wfile.write(b"data: " + json.dumps(c).encode() + b"\n\n")
                self.wfile.flush()
            if not mock.drop_stream_end:
                self.wfile.write(b"data: [DONE]\n\n")
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_POST(self):
        mock = self.mock
        self._note_path()
        payload = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        if mock.log:
            with open(mock.log, "a", encoding="utf-8") as f:
                f.write(json.dumps(payload) + "\n")
        if mock.v0_chat_status and self.path.split("?")[0] == "/api/v0/chat/completions":
            self._json(mock.v0_chat_status, {"error": "mock: /api/v0/chat/completions is refused"})
            return
        if mock.count_tokens and self.path.split("?")[0].endswith("/count_tokens"):
            self._json(200, {"input_tokens": _prompt_tokens(payload)})
            return
        if not self.path.split("?")[0].endswith("/chat/completions"):
            self._json(404, {"error": "not found"})
            return
        if mock.no_vision and any(_image_parts(m) for m in payload.get("messages") or ()):
            self._json(500, NO_VISION_ERROR)
            return
        with mock.lock:
            mock.state["req_count"] += 1
            mock.state["active"] += 1
            mock.state["max_in_flight"] = max(mock.state["max_in_flight"], mock.state["active"])
            req_idx = mock.state["req_count"]
        try:
            mtplx_stream = mock.flavor == "mtplx" and payload.get("stream")
            if mock.delay and not mtplx_stream:
                time.sleep(mock.delay)
            ans = _completion(payload, req_idx, mock.loop_reasoning, mock.vary_on, mock.breaks)
            if not payload.get("stream"):
                self._json(200, _plain_response(mock.flavor, mock.no_usage, ans))
                return
            kapitsa_telemetry = bool(self.headers.get("X-Kapitsa-Bench-Telemetry"))
            chunks, stall_at, mtplx_cached = _stream_chunks(mock, payload, ans, req_idx, mtplx_stream,
                                                            kapitsa_telemetry=kapitsa_telemetry)
            self._send_stream(chunks, stall_at, mtplx_stream, ans.p_tok, mtplx_cached)
        finally:
            with mock.lock:
                mock.state["active"] -= 1


def make_server(flavor="generic", delay=0.0, log=None, host="127.0.0.1", port=0, cached_ratio=CACHED_RATIO, chunk=CHUNK,
                paths_log=None, v0_chat_status=None, drop_stream_end=False, no_usage=False, vary_on=None,
                stall_ms=0.0, stall_on=None, loop_reasoning=False, speculation=False, breaks=(), no_vision=False,
                n_ctx=N_CTX, count_tokens=False):
    mock = SimpleNamespace(
        flavor=flavor, delay=delay, log=log, cached_ratio=cached_ratio, chunk=chunk, paths_log=paths_log,
        v0_chat_status=v0_chat_status, drop_stream_end=drop_stream_end, no_usage=no_usage, vary_on=vary_on,
        stall_ms=stall_ms, stall_on=stall_on, loop_reasoning=loop_reasoning, speculation=speculation,
        breaks=frozenset(breaks or ()),  # BREAK_NAMES: the case answers that are deliberately wrong
        no_vision=no_vision,  # refuse image input as llama.cpp does without --mmproj
        n_ctx=n_ctx,  # the context the discovery routes report, so a test can run sizes above the default
        count_tokens=count_tokens,  # answer /count_tokens with the prompt tokens this mock reports
        routes=_routes(flavor, n_ctx),
        in_flight={},  # flavor mtplx: response id -> prefill_state (or None), what /v1/mtplx/snapshot lists
        lock=threading.Lock(), state={"req_count": 0, "active": 0, "max_in_flight": 0})
    handler = type("H", (MockHandler,), {
        "mock": mock,
        "server_version": {"mlx-dspark": "mlx-dspark", "mlx_lm": "BaseHTTP/0.6",
                           "splash": "Splash"}.get(flavor, "mock-server/1.0"),
        "sys_version": "Python/3.11.18" if flavor in ("mlx-dspark", "mlx_lm") else ""})
    httpd = ThreadingHTTPServer((host, port), handler)
    httpd.daemon_threads = True
    return httpd


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--port", type=int, default=0, help="port on 127.0.0.1 (default: a free one)")
    ap.add_argument("--flavor", "--flavour", dest="flavor",
                    choices=("llamacpp", "splash", "kapitsa", "mtplx", "ollama", "lmstudio", "omlx",
                             "mlx-dspark", "mlx_lm", "generic"),
                    default="generic")
    ap.add_argument("--delay", type=float, default=0.0, metavar="SECONDS", help="sleep before every chat answer")
    ap.add_argument("--log", metavar="FILE", help="append every POST body as one JSON line")
    ap.add_argument("--cached-ratio", type=float, default=CACHED_RATIO, metavar="R",
                    help="flavor mtplx: share of the prompt that is cached (default %(default)s)")
    ap.add_argument("--chunk", type=int, default=CHUNK, metavar="TOKENS",
                    help="flavor mtplx: prefill chunk size (default %(default)s)")
    ap.add_argument("--n-ctx", type=int, default=N_CTX, metavar="TOKENS",
                    help="context window the discovery routes report (default %(default)s)")
    ap.add_argument("--paths-log", metavar="FILE", help="append `METHOD /path` of every request (GET and POST)")
    ap.add_argument("--v0-chat-status", type=int, metavar="CODE",
                    help="answer POST /api/v0/chat/completions with this HTTP status (e.g. 404: an LM Studio without it)")
    ap.add_argument("--drop-stream-end", action="store_true",
                    help="end every stream after the content, without finish_reason, usage or [DONE]")
    ap.add_argument("--no-usage", action="store_true",
                    help="send no usage block at all: the client must fall back to counting streamed characters")
    ap.add_argument("--vary-on", type=int, default=None, metavar="N",
                    help="vary the answer on the N-th POST /chat/completions request (1-based)")
    ap.add_argument("--stall-ms", type=float, default=0.0, metavar="MS",
                    help="inject a mid-stream gap of MS milliseconds between two token chunks")
    ap.add_argument("--stall-on", type=int, default=None, metavar="N",
                    help="only inject --stall-ms on the N-th POST /chat/completions request (1-based)")
    ap.add_argument("--loop-reasoning", action="store_true",
                    help="stream a looping reasoning block (200 repeated lines) and end with finish_reason length")
    ap.add_argument("--speculation", action="store_true",
                    help="flavor splash: emit metrics.speculation and timings draft counters")
    ap.add_argument("--no-vision", action="store_true",
                    help="answer a request with an image part with HTTP 500, llama.cpp's error without --mmproj")
    ap.add_argument("--count-tokens", action="store_true",
                    help="answer POST /v1/chat/completions/count_tokens with the prompt tokens the mock reports")
    ap.add_argument("--break", dest="breaks", action="append", metavar="NAME",
                    help="make the named case answer wrongly (%s); repeatable" % ", ".join(BREAK_NAMES))
    args = ap.parse_args(argv)
    unknown = sorted(set(args.breaks or ()) - set(BREAK_NAMES))
    if unknown:
        print("error: unknown --break %s (choose from %s)"
              % (", ".join(unknown), ", ".join(BREAK_NAMES)), file=sys.stderr)
        return 2
    httpd = make_server(args.flavor, args.delay, args.log, port=args.port, cached_ratio=args.cached_ratio, chunk=args.chunk,
                        paths_log=args.paths_log, v0_chat_status=args.v0_chat_status,
                        drop_stream_end=args.drop_stream_end, no_usage=args.no_usage, vary_on=args.vary_on,
                        stall_ms=args.stall_ms, stall_on=args.stall_on, loop_reasoning=args.loop_reasoning,
                        speculation=args.speculation, breaks=args.breaks, no_vision=args.no_vision,
                        n_ctx=args.n_ctx, count_tokens=args.count_tokens)
    print("listening on http://127.0.0.1:%d/v1" % httpd.server_address[1], flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    sys.exit(main())
