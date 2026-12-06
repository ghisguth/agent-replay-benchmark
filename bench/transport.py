"""HTTP transport, SSE reading, timeout and stall handling, retry and progress fallback."""

import http.client
import json
import os
import re
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from bisect import bisect_left

from . import auth
from .colors import Clr
from .discovery import discover_models
from .telemetry import finalize, init_acc, normalize
from .tls import ssl_context
from .utils import CHARS_PER_TOKEN, VISION_REFUSAL, measure_repetition


# Seconds a streaming response may send nothing, once it has sent its first line, before the
# request counts as stalled. Splash writes an SSE keepalive every 2 s while it works (prefill
# included), so silence means its handler is gone; a server that sends nothing until its first
# token gets the case's own prefill allowance (transport.time_budget). REPLAY_BENCH_STALL_SECONDS overrides it (read
# per request).
def _stall_seconds():
    v = os.environ.get("REPLAY_BENCH_STALL_SECONDS")
    if v is not None:
        return float(v)
    return 300.0


# The seconds a request gets to answer and to finish when its case says nothing about it. A case that measures a long
# prefill carries `prefill_seconds` (bench/cases/depth.py): the seconds its prompt may take before the first token,
# on top of the generation budget. Both caps then follow the case instead of a constant -- a 1M nominal prefill is
# half an hour on a fast server and hours on a slow one, which no fixed cap survives.
DEFAULT_TIMEOUT_SECONDS = 3600


def time_budget(tc):
    """(first byte, whole request) seconds a request of case `tc` is allowed: its prefill allowance on top of the
    generation budget, never less than what a request without one has always had. A case without `prefill_seconds`
    keeps the fixed 3600 s of both."""
    prefill = tc.get("prefill_seconds") or 0
    if not prefill:
        return DEFAULT_TIMEOUT_SECONDS, DEFAULT_TIMEOUT_SECONDS
    return (max(DEFAULT_TIMEOUT_SECONDS, prefill),
            max(DEFAULT_TIMEOUT_SECONDS, prefill + (tc.get("max_gen_seconds") or 600)))


# A server that goes away mid-run (idle sleep, a restart) is not a model failure: these errors of query_model are
# retried after the server answers again. REPLAY_BENCH_SERVER_WAIT = seconds to wait for it per retry.
SERVER_WAIT_S = float(os.environ.get("REPLAY_BENCH_SERVER_WAIT", "900"))
SERVER_POLL_S = 10.0
MAX_ATTEMPTS = 3

# Prefill progress (--no-prompt-progress turns it off). Splash and llama.cpp answer a streaming request that carries
# "return_progress": true with chunks of an empty delta and a "prompt_progress" object before the first token.
# Kapitsa instead opts in by a request header and sends `kapitsa_progress` events (data lines without choices).
PROGRESS_BACKENDS = ("splash", "llamacpp")
KAPITSA_HEADER = {"X-Kapitsa-Bench-Telemetry": "1"}
# MTPLX sends only ": keep-alive" comments during prefill, but publishes its chunked prefill on GET /v1/mtplx/snapshot
# (in_flight[].prefill_state). The request carries its own id (x-mtplx-request-id: rb-<hex>, answered as
# "chatcmpl-rb-<hex>") and a daemon thread polls the snapshot until the first token.
MTPLX_POLL_S = 0.5
MTPLX_POLL_TIMEOUT = 2.0

# Per-run cache isolation (--cache-salt off turns it off). Splash isolates a request's cache by a `cache_salt`
# string: a salt no other request used computes what it would on a server that served nothing before, and a request
# shares only the cache of its own salt (recorded on Splash 1.7.6-m1 and 1.7.7: tests/data/splash_cache_salt_17*).
# llama.cpp ignores the field (it accepts any value, empty included, without error:
# tests/data/llamacpp_cache_salt_*), and vLLM is not detected (it runs as generic), so the field is never sent to
# anything but Splash: a salt there would suggest isolation that does not happen.
SALT_BACKENDS = ("splash",)


def sends_salt(target):
    """True when requests to this target carry a `cache_salt` (Splash isolates its cache by it)."""
    return (target.get("backend_info") or {}).get("kind") in SALT_BACKENDS


# llama.cpp has no cache_salt but honours `cache_prompt: false`: a request carrying it false computes its whole
# prompt (recorded: cached 0, prompt_n 5986; tests/data/llamacpp_cache_prompt_*), but the next plain request is a
# full cache hit again (it isolates nothing), so it fits only the requests that measure a cold prefill -- the depth
# cold cases -- and is never sent for replays or other suites.
COLD_PROMPT_BACKENDS = ("llamacpp",)


def forces_cold(target):
    """True when requests to this target should opt out of the prompt cache with `cache_prompt: false` (llama.cpp
    honours that field but ignores cache_salt)."""
    return (target.get("backend_info") or {}).get("kind") in COLD_PROMPT_BACKENDS


_THINK = re.compile(r"<think>(.*?)</think>", re.DOTALL)

# Inter-chunk gap histogram: 24 log-spaced buckets from 1 ms to 60,000 ms (23 internal bounds).
_GAP_BUCKETS = 24
_GAP_MAX_MS = 60000.0
_GAP_EDGES = [_GAP_MAX_MS ** (i / _GAP_BUCKETS) for i in range(_GAP_BUCKETS + 1)]
_GAP_BOUNDS = _GAP_EDGES[1:-1]


class TransportError(str):
    """An error message that also carries its kind ("unreachable", "stalled", "timeout", "http", "runaway", "server",
    "exception") and, for "http", the status code. It is a plain str everywhere else (compares, serialises)."""

    kind = None
    status = None


def _error(message, kind, status=None):
    err = TransportError(scrub_image_data(message))
    err.kind, err.status = kind, status
    return {"error": err}


# Image data a server may echo back in an error body: a data URL (cut or whole), or a bare base64 PNG or JPEG.
_IMAGE_DATA_RE = re.compile(r"data:image/[\w.+-]*;base64,[A-Za-z0-9+/=]*|(?:iVBORw0KGgo|/9j/)[A-Za-z0-9+/=]*")


def scrub_image_data(text):
    """`text` with every base64 image in it replaced by `[image data]`: an error message never carries a request's
    image into a state file or a report."""
    return _IMAGE_DATA_RE.sub("[image data]", text)


# How a server refuses images it cannot take, matched on the message text (case-insensitive) of an HTTP 400, 415, 422
# or 500. The first is llama.cpp's server without a projector (--mmproj): message text observed from llama.cpp b12881
# ("image input is not supported - hint: if this is unexpected, you may need to provide the mmproj"); its HTTP status
# was not recorded, 500 (per the source) is unconfirmed (docs/servers/llamacpp.md). The others are the wordings an
# OpenAI-compatible server uses for a text-only model.
_VISION_REFUSALS = (
    re.compile(r"image input is not supported", re.IGNORECASE),
    re.compile(r"does(?: not|n't) support (?:image|vision|multimodal)", re.IGNORECASE),
    re.compile(r"missing data required for image input", re.IGNORECASE),
    re.compile(r"\b(?:vision|multimodal|image)\b.{0,40}\bnot supported", re.IGNORECASE),
)
_VISION_REFUSAL_STATUS = (400, 415, 422, 500)
_REFUSAL_TEXT_MAX = 120


def vision_refusal(status, body):
    """`vision not supported by server/model: <the server's text>` when an HTTP error of `status` with `body` is a
    refusal of image input, else None. The text is cut at 120 characters and carries no image data."""
    if status not in _VISION_REFUSAL_STATUS or not any(p.search(body or "") for p in _VISION_REFUSALS):
        return None
    return "%s: %s" % (VISION_REFUSAL, scrub_image_data(_error_message(body))[:_REFUSAL_TEXT_MAX])


def _error_message(body):
    """The message of a JSON error body (`{"error": {"message": ...}}`, `{"error": "..."}`, `{"detail": ...}` or
    `{"message": ...}`), else the body as it is (also when it was cut and does not parse)."""
    try:
        doc = json.loads(body)
    except ValueError:
        return body
    if not isinstance(doc, dict):
        return body
    err = doc.get("error")
    for text in ((err or {}).get("message") if isinstance(err, dict) else err, doc.get("detail"), doc.get("message")):
        if isinstance(text, str) and text.strip():
            return " ".join(text.split())
    return body


def _has_images(payload):
    """True when a chat request carries an `image_url` part in any message."""
    return any(isinstance(m.get("content"), list) and any(isinstance(p, dict) and p.get("type") == "image_url"
                                                          for p in m["content"])
               for m in payload.get("messages") or ())


_TRANSIENT_KINDS = ("unreachable", "stalled", "timeout")


def is_busy_error(error):
    """True for HTTP 429/503 busy/overload errors under parallel load."""
    if isinstance(error, TransportError) and error.kind == "http":
        return error.status in (429, 503)
    e = str(error)
    if e.startswith("server: "):   # a busy error that ran out of retries is stored as "server: HTTP 429 ..."
        e = e[len("server: "):]
    return e.startswith(("HTTP 429", "HTTP 503"))


def is_transient(error):
    """True for the errors of an unreachable or frozen server (not HTTP 4xx/500, not a runaway generation). Uses the
    kind a TransportError carries; a plain string (an error read back from a saved state) is matched by its prefix."""
    kind = getattr(error, "kind", None)
    if kind is not None:
        return kind in _TRANSIENT_KINDS or (kind == "http" and error.status in (502, 503, 504))
    e = str(error)
    return (e.startswith(("Inference failure:", "stalled:")) or e == "timeout"
            or e.startswith(("HTTP 502", "HTTP 503", "HTTP 504")))


def chunk_error(chunk):
    """The "server: ..." message of an SSE chunk that reports a failure (a top-level `error` object or string, as
    MTPLX and llama.cpp send, or finish_reason "error"), else None."""
    err = chunk.get("error")
    if err:
        if isinstance(err, dict):
            code, msg = err.get("code"), err.get("message") or err.get("type")
            parts = [str(x) for x in (code, msg) if x]
            return "server: " + (": ".join(parts) if parts else "stream error")
        return "server: " + " ".join(str(err).split())
    choices = chunk.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict) \
            and choices[0].get("finish_reason") == "error":
        return "server: stream ended with finish_reason error"
    return None


def wait_for_server(chat_url, limit=None, discover_fn=None):
    """Poll GET <base>/models until the server answers; False after `limit` seconds (default SERVER_WAIT_S)."""
    if discover_fn is None:
        discover_fn = discover_models
    base = chat_url.rsplit("/chat/completions", 1)[0]
    deadline = time.monotonic() + (SERVER_WAIT_S if limit is None else limit)
    while True:
        if discover_fn(base) is not None:
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(SERVER_POLL_S)


def _route_rejected(metrics):
    """True when the answer says the route does not exist or does not speak chat completions: HTTP 404/400/405, or a
    200 with nothing in it (no text, no tool calls, no token counts: an unparseable body)."""
    err = str(metrics.get("error") or "")
    if err:
        return err.startswith(("HTTP 404", "HTTP 400", "HTTP 405"))
    return not (metrics.get("text") or metrics.get("tool_calls") or metrics.get("prompt_tokens")
                or metrics.get("tokens"))


def post_with_fallback(target, send):
    """send(url) -> metrics, to the target's chat URL. A target with a `fallback_url` (LM Studio: /api/v0/chat/completions,
    with /v1 behind it) tries the first request on its own route; when that is rejected (_route_rejected) the target
    switches to the fallback for the rest of the run (target["url"], and the endpoint of its state header, one dim
    note on stderr) and the request is sent again. After the first answer that is not a rejection the route is kept."""
    metrics = send(target["url"])
    fallback = target.get("fallback_url")
    if not fallback:
        return metrics
    if not _route_rejected(metrics):
        target.pop("fallback_url")
        return metrics
    old, target["url"] = target["url"], target.pop("fallback_url")
    hdr = target.get("header")
    if isinstance(hdr, dict):
        hdr["endpoint"] = target["url"][:-len("/chat/completions")]
    writer = target.get("state_writer")
    if writer:  # the header on disk was written before the switch: record it
        writer.write({"type": "route", "endpoint": target["url"][:-len("/chat/completions")]})
    print(f"{Clr.DIM}{old} did not take the request ({metrics.get('error') or 'empty answer'}): "
          f"using {target['url']} for this run{Clr.RST}", file=sys.stderr, flush=True)
    return send(target["url"])


def query_with_retry(send, chat_url, spinner=None, restart=None, wait_fn=None, load_mode=False):
    """send() -> metrics (query_model's result). A transient server error waits for the server and resends, up to
    MAX_ATTEMPTS attempts; `attempts` and `retry_errors` are recorded when it took more than one, and a final failure
    reads "server: <error>". In `load_mode`, HTTP 429/503 retries with a short backoff and counts `busy_retries`
    rather than waiting 900 s. Ctrl+C during the wait propagates as usual. restart() re-starts the spinner."""
    if wait_fn is None:
        wait_fn = wait_for_server
    errors, sends, busy_retries = [], 0, 0
    while True:
        metrics = send()
        sends += 1
        err = metrics.get("error")
        busy = bool(err and load_mode and is_busy_error(err))
        if not err or (not busy and not is_transient(err)):
            break
        errors.append(err)
        if sends >= MAX_ATTEMPTS:
            metrics["error"] = "server: " + err
            break
        if busy:
            busy_retries += 1
            time.sleep(min(2.0, 0.25 * (2 ** (sends - 1))))
            continue
        if spinner:
            spinner.stop()
        print(f"server unreachable ({err}), waiting for it… attempt {sends + 1}/{MAX_ATTEMPTS}",
              file=sys.stderr, flush=True)
        up = wait_fn(chat_url)
        if restart:
            restart()
        if not up:
            metrics["error"] = "server: %s (no answer for %.0fs)" % (err, SERVER_WAIT_S)
            break
    if sends > 1:
        metrics["attempts"] = sends
        # the errors of the attempts before the last one (the last is the case's own result when it failed)
        metrics["retry_errors"] = errors[:sends - 1]
    if busy_retries:
        metrics["busy_retries"] = busy_retries
    return metrics


class PromptProgress:
    """Whether requests ask the server for prefill progress: on by default, off with --no-prompt-progress or after a
    server rejected the field (send_with_progress_fallback)."""

    def __init__(self, enabled=True):
        self.enabled = enabled

    def sends(self, target):
        """True: add the return_progress body field; "header": the Kapitsa request header; "snapshot": poll the MTPLX
        snapshot endpoint (no request field, so never rejected with 400); False: nothing."""
        kind = (target.get("backend_info") or {}).get("kind")
        if not self.enabled:
            return False
        if kind == "mtplx":
            return "snapshot"
        return True if kind in PROGRESS_BACKENDS else ("header" if kind == "kapitsa" else False)


def send_with_progress_fallback(send, policy, target, spinner=None, restart=None):
    """send(with_progress) -> metrics. When the server answers HTTP 400 to a request that carried return_progress, the
    request is sent once more without it; if that one is not rejected, the field is off for the rest of the run (one
    stderr line). A 400 that stays is the case's own error, and the field stays on."""
    flag = policy.sends(target)
    metrics = send(flag)
    if flag and flag != "snapshot" and str(metrics.get("error", "")).startswith("HTTP 400"):
        again = send(False)
        if not str(again.get("error", "")).startswith("HTTP 400"):
            policy.enabled = False
            if spinner:
                spinner.stop()
            print("server rejected return_progress (HTTP 400): sent without it, prompt progress off for this run",
                  file=sys.stderr, flush=True)
            if restart:
                restart()
        return again
    return metrics


def _set_read_timeout(response, seconds):
    """Bound each further read of an open urllib response (http.client keeps the socket private)."""
    try:
        response.fp.raw._sock.settimeout(seconds)
    except AttributeError:
        pass


def snapshot_url(endpoint_url):
    """`http://h:p/v1/chat/completions` -> `http://h:p/v1/mtplx/snapshot`."""
    return endpoint_url.rsplit("/chat/completions", 1)[0].rstrip("/") + "/mtplx/snapshot"


def mtplx_pp(snapshot, response_id, last=None):
    """Map a /v1/mtplx/snapshot body to the prompt_progress shape {total, cache, processed, time_ms}, or None.
    Only a chunk-phase reading of this request counts ("started" has no tokens done yet, "completed" clears the state),
    a reading with no new token yet (processed <= cache: MTPLX publishes one as chunk work starts) does not count, so the
    estimate stays, and a reading not ahead of `last` (a stale or repeated poll) is ignored. The reading also carries `chunk` (MTPLX prefills
    in steps of that many tokens, default 2048) and `at`, the time.time() it was taken, for the display to interpolate."""
    flights = snapshot.get("in_flight") if isinstance(snapshot, dict) else None
    for f in flights if isinstance(flights, list) else ():
        if not (isinstance(f, dict) and f.get("request_id") == response_id):
            continue
        ps = f.get("prefill_state")
        if not (isinstance(ps, dict) and ps.get("phase") == "chunk"):
            return None
        try:
            total, done = int(ps["tokens_total"]), int(ps["tokens_done"])
            cache, secs = int(ps.get("cached_tokens") or 0), float(ps.get("elapsed_s") or 0.0)
        except (KeyError, TypeError, ValueError):
            return None
        try:
            chunk = int(ps.get("chunk_size") or 2048)
        except (TypeError, ValueError):
            chunk = 2048
        if total <= 0 or done <= cache or (last and done <= last["processed"]):
            return None  # an unchanged reading keeps `last` (its "at" and "shown"), so the interpolation goes on
        return {"total": total, "cache": min(cache, total), "processed": min(done, total), "time_ms": int(secs * 1000),
                "chunk": chunk if chunk > 0 else 2048, "at": time.time()}
    return None


def _poll_snapshot(url, headers, response_id, state, stop):
    """Daemon thread body: every MTPLX_POLL_S seconds read the snapshot and set state["pp"] until the first token or
    `stop`. Any 4xx/5xx (an older MTPLX without the endpoint, auth) ends the polling for this request, which then keeps
    the estimate; a timeout or a dropped connection only skips that poll."""
    while not stop.wait(MTPLX_POLL_S):
        if state.get("first"):
            return
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=MTPLX_POLL_TIMEOUT, context=ssl_context()) as r:
                body = json.loads(r.read(1 << 20).decode("utf-8"))
        except urllib.error.HTTPError as e:
            e.close()
            return
        except (OSError, http.client.HTTPException, ValueError):
            continue
        pp = mtplx_pp(body, response_id, state.get("pp"))
        if pp and not stop.is_set() and not state.get("first"):
            state["pp"] = pp


def _send_snapshot(endpoint_url, payload, tc, state, send_fn, save_reasoning=False):
    """Send with an x-mtplx-request-id and poll the snapshot endpoint meanwhile (see MTPLX_POLL_S)."""
    rid = "rb-" + uuid.uuid4().hex
    if state is None:
        state = {}
    state.pop("first", None)  # a resend reuses the dict
    state.pop("pp", None)
    stop = threading.Event()
    poller = threading.Thread(
        target=_poll_snapshot, daemon=True,
        args=(snapshot_url(endpoint_url), {**auth.auth_header(), "Accept": "application/json"},
              "chatcmpl-" + rid, state, stop))
    poller.start()
    try:
        return send_fn(endpoint_url, payload, tc, state, headers={"x-mtplx-request-id": rid},
                       save_reasoning=save_reasoning)
    finally:
        stop.set()


def send_progress(endpoint_url, payload, tc, state, prompt_progress, send_fn=None, save_reasoning=False):
    if send_fn is None:
        send_fn = _send
    if prompt_progress == "snapshot" and payload.get("stream"):
        return _send_snapshot(endpoint_url, payload, tc, state, send_fn, save_reasoning=save_reasoning)
    if prompt_progress == "header" and payload.get("stream"):
        return send_fn(endpoint_url, payload, tc, state, headers=KAPITSA_HEADER, save_reasoning=save_reasoning)
    if prompt_progress is True and payload.get("stream"):
        payload["return_progress"] = True
    return send_fn(endpoint_url, payload, tc, state, save_reasoning=save_reasoning)


class _StreamAcc:
    """Accumulates one streamed chat-completions answer: text, reasoning, tool-call deltas and server telemetry.
    `feed` takes each decoded SSE chunk; `finish` builds the metrics dict."""

    def __init__(self, start_time, max_gen, max_secs, state, save_reasoning=False, prefill_secs=0,
                 total_secs=DEFAULT_TIMEOUT_SECONDS):
        self.start, self.max_gen, self.max_secs, self.state = start_time, max_gen, max_secs, state
        self.prefill, self.total_secs = prefill_secs, total_secs
        # What the seconds cap counts from: the request's own start plus a prefill allowance, until the first token
        # arrives and it becomes the generation's clock (see time_budget).
        self.clock = start_time + prefill_secs if prefill_secs else start_time
        self.save_reasoning = save_reasoning
        self.text = ""
        self.reasoning = ""
        self.tool_calls = []  # one {"id", "type", "function": {"name", "arguments"}} per tool-call index
        self.finish_reason = None
        self.stream_error = None  # an error the server reported inside the stream
        self.ttft = None
        self.ttfa = None
        self._in_think = False
        self._saw_think = False
        self._tag_buf = ""
        self._tag_buf_at = None
        self._ws_at = None
        self._last_tok_at = None
        self._last_mp_tokens = 0
        self._gap_n = 0
        self._gap_max_ms = 0.0
        self._gap_over_1s = 0
        self._gap_hist = [0] * _GAP_BUCKETS
        self.chars = 0  # streamed characters incl. tool-call arguments: the live "down" estimate
        self.tel = init_acc()

    def _record_gap(self, gap_ms):
        """Record one inter-chunk gap in ms into the summary counters and log histogram."""
        self._gap_n += 1
        if gap_ms > self._gap_max_ms:
            self._gap_max_ms = gap_ms
        if gap_ms > 1000.0:
            self._gap_over_1s += 1
        self._gap_hist[bisect_left(_GAP_BOUNDS, gap_ms)] += 1

    def _gap_percentile(self, q):
        """Approximate quantile q in [0, 1] from the log-spaced gap histogram, clamped to <= max_ms."""
        target = q * self._gap_n
        cum = 0
        for i, count in enumerate(self._gap_hist):
            if not count:
                continue
            prev = cum
            cum += count
            if cum >= target:
                lo = 0.0 if i == 0 else _GAP_EDGES[i]
                hi = max(_GAP_EDGES[i + 1], self._gap_max_ms) if i == _GAP_BUCKETS - 1 else _GAP_EDGES[i + 1]
                frac = (target - prev) / count
                val = lo * ((hi / lo) ** frac) if lo > 0 else hi * frac
                return min(val, self._gap_max_ms)
        return self._gap_max_ms

    def _feed_ttfa(self, content, has_tc, now):
        """Track inline <think>...</think> (including split tags and leading whitespace) until the first answer
        token."""
        if has_tc:
            self.ttfa = now - self.start
            self._tag_buf = ""
            self._tag_buf_at = None
            self._ws_at = None
            return
        if not content:
            return
        s = self._tag_buf + content if self._tag_buf else content
        self._tag_buf = ""
        i, n = 0, len(s)
        while i < n:
            if self._in_think:
                end = s.find("</think>", i)
                if end != -1:
                    self._in_think = False
                    i = end + 8
                    continue
                lt = s.rfind("<", i)
                if lt != -1 and "</think>".startswith(s[lt:]):
                    self._tag_buf = s[lt:]
                break
            while i < n and s[i].isspace():
                if self._ws_at is None and not self._saw_think:
                    self._ws_at = now - self.start
                i += 1
            if i >= n:
                break
            if s[i] != "<":
                self.ttfa = self._ws_at if (not self._saw_think and self._ws_at is not None) else (now - self.start)
                self._tag_buf_at = None
                self._ws_at = None
                return
            if s.startswith("<think>", i):
                self._in_think = True
                self._saw_think = True
                self._ws_at = None
                self._tag_buf_at = None
                i += 7
                continue
            if "<think>".startswith(s[i:]):
                if self._tag_buf_at is None:
                    self._tag_buf_at = now - self.start
                self._tag_buf = s[i:]
                break
            self._settle_ttfa(now)
            return

    def _settle_ttfa(self, now):
        """Fix ttfa at a `<` that opens no think tag: the leading whitespace, a held partial tag or this chunk."""
        if not self._saw_think and self._ws_at is not None:
            self.ttfa = self._ws_at
        elif self._tag_buf_at is not None:
            self.ttfa = self._tag_buf_at
        else:
            self.ttfa = now - self.start
        self._tag_buf_at = None
        self._ws_at = None

    def _tool_deltas(self, deltas):
        """Merge the tool-call deltas into self.tool_calls; return (characters added, whether any carried content)."""
        added, has = 0, False
        for d in deltas:
            idx = d.get("index", 0)
            while len(self.tool_calls) <= idx:
                self.tool_calls.append({"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
            call = self.tool_calls[idx]
            fn = d.get("function") or {}
            name, args = fn.get("name") or "", fn.get("arguments") or ""
            if d.get("id"):
                call["id"] = d["id"]
            call["function"]["name"] += name
            call["function"]["arguments"] += args
            added += len(name) + len(args)
            has = has or bool(d.get("id") or name or args)
        return added, has

    def feed(self, chunk, now):
        """Take one SSE chunk (a dict). Returns a "runaway: ..." message when a generation cap is hit, else None."""
        state = self.state
        self.stream_error = self.stream_error or chunk_error(chunk)
        prev_pp = self.tel.get("last_progress")
        normalize(chunk, self.tel, current_time=now, start_time=self.start, ttft=self.ttft)
        if self.tel.get("last_progress") is not None and self.tel.get("last_progress") is not prev_pp:
            state["pp"] = self.tel["last_progress"]

        choices = chunk.get("choices")
        mp = chunk.get("mtplx_progress")
        mp_tokens = mp.get("completion_tokens") if isinstance(mp, dict) else None
        if not choices and mp_tokens is None:
            return None

        content, reasoning, tc_chars, has_tc = "", "", 0, False
        if choices:
            choice = choices[0]
            if choice.get("finish_reason"):
                self.finish_reason = choice["finish_reason"]
            delta = choice.get("delta") or {}
            content = delta.get("content") or ""
            reasoning = delta.get("reasoning_content") or delta.get("reasoning") or delta.get("thought") or ""
            tc_chars, has_tc = self._tool_deltas(delta.get("tool_calls") or [])

        mp_advanced = False
        if mp_tokens is not None:
            mp_int = int(mp_tokens)
            if mp_int > self._last_mp_tokens:
                self._last_mp_tokens = mp_int
                mp_advanced = True

        self.chars += len(content) + len(reasoning) + tc_chars
        state["down"] = int(mp_tokens) if mp_tokens is not None else int(self.chars / CHARS_PER_TOKEN)

        if content or reasoning or has_tc or mp_advanced:
            if self.ttft is None:
                self.ttft = now - self.start
                if self.prefill:
                    self.clock = now  # from here the seconds cap measures the generation, not the prefill
                state["first"] = now  # the live line shows TTFT and decode speed
            if self._last_tok_at is not None:
                self._record_gap(max(0.0, (now - self._last_tok_at) * 1000.0))
            self._last_tok_at = now
            self.text += content
            self.reasoning += reasoning
            if reasoning:
                self._saw_think = True
                self._ws_at = None
            if self.ttfa is None:
                self._feed_ttfa(content, has_tc, now)

        # `chars` counts tool-call arguments too: a model streaming an endless argument must be stopped by the token
        # cap, not only by the time cap.
        if self.tel["exact_tokens"] > self.max_gen or self.chars / CHARS_PER_TOKEN > self.max_gen:
            return "runaway: over %d tokens: %s" % (self.max_gen, self._tail())
        if now - self.clock > self.max_secs:
            return "runaway: over %s s: %s" % (self.max_secs, self._tail())
        return None

    def _tail(self):
        """The end of what streamed, for the runaway message. A tool-call-only answer has no text: show the last tool
        call's arguments, or the message would say nothing about what ran away."""
        s = self.text + self.reasoning
        if not s and self.tool_calls:
            s = self.tool_calls[-1]["function"]["arguments"]
        return s[-50:].replace("\n", " ")

    def finish(self, total_duration):
        tel = self.tel
        # No server token count: estimate from every streamed character, tool-call arguments included (a coding answer
        # is mostly those). An estimate with no marker of its own in the report; see results.request_decode_speed.
        token_count = tel["exact_tokens"] if tel["exact_tokens"] > 0 else int(self.chars / CHARS_PER_TOKEN)
        ttft = finalize(tel, total_duration, ttft=self.ttft, token_count=token_count)

        # The answer's own text (no thinking, no tool calls) and how much was thought, as counts only (plus optional
        # saved reasoning when --save-reasoning was passed, and numeric repetition stats when long enough).
        answer = _THINK.sub("", self.text)
        content = answer.strip()
        reasoning_chars = len(self.reasoning) + len(self.text) - len(answer)
        inline_think = [b for b in _THINK.findall(self.text) if b]
        parts = ([self.reasoning] if self.reasoning else []) + inline_think
        full_reasoning = "\n".join(parts)
        reasoning_repeat = measure_repetition(full_reasoning)

        if self.ttfa is None and not self._in_think and self._tag_buf:
            self.ttfa = self._ws_at if (not self._saw_think and self._ws_at is not None) else self._tag_buf_at
        if self._gap_n > 0:
            max_ms = int(round(self._gap_max_ms))
            p50_ms = min(int(round(self._gap_percentile(0.5))), max_ms)
            p99_ms = min(max(p50_ms, int(round(self._gap_percentile(0.99)))), max_ms)
            gaps = {"n": self._gap_n, "p50_ms": p50_ms, "p99_ms": p99_ms, "max_ms": max_ms,
                    "over_1s": self._gap_over_1s}
        else:
            gaps = None

        text = self.text
        if self.tool_calls:  # the fully assembled tool calls, serialised after the text
            calls = json.dumps(self.tool_calls)
            text = calls if not text.strip() else text + "\n" + calls
        rnd = lambda v: round(v, 2) if v is not None else None  # noqa: E731
        ret = {
            "text": _THINK.sub("", text).strip(),
            "ttft_ms": int(ttft * 1000) if ttft else 0,
            "ttfa_ms": int(self.ttfa * 1000) if self.ttfa is not None else None,
            "total_ms": int(total_duration * 1000),
            "tokens": token_count,
            "prompt_tokens": tel["prompt_tokens"],
            "cached_tokens": tel["cached_tokens"],
            "native_ttft_ms": rnd(tel["native_ttft_ms"]),
            "native_prefill_tps": rnd(tel["native_prefill_tps"]),
            "native_decode_tps": rnd(tel["native_decode_tps"]),
            "content": content,
            "tool_calls": self.tool_calls,
            "finish_reason": self.finish_reason,
            "reasoning_tokens": tel["reasoning_tokens"],
            "reasoning_chars": reasoning_chars,
            "gaps": gaps,
        }
        if reasoning_repeat is not None:
            ret["reasoning_repeat"] = reasoning_repeat
        if self.save_reasoning and full_reasoning:
            ret["reasoning"] = full_reasoning
        if tel["last_progress"]:
            ret["prompt_progress"] = tel["last_progress"]
        for key, raw in (("usage", tel["raw_usage"]), ("timings", tel["raw_timings"]), ("metrics", tel["raw_metrics"]),
                         ("kapitsa", tel["kapitsa_meta"]), ("stats", tel["raw_stats"])):
            if raw is not None:
                ret[key] = raw
        return ret


def assemble_stream(chunks, start_time=0.0):
    """Assemble a streamed answer out of decoded SSE chunks with the replay side's own accumulator: (text,
    reasoning, tool_calls, finish_reason, stream_error). No generation caps, no telemetry, no metrics: for a tool
    that rebuilds a recorded answer from a stored stream instead of sending one (tools/capture_fixture.py)."""
    acc = _StreamAcc(start_time, 10 ** 15, 10 ** 15, {})  # the caps never bite: this assembles, not watches, a stream
    for i, chunk in enumerate(chunks):
        acc.feed(chunk, start_time + i * 0.001)
    inline = [b for b in _THINK.findall(acc.text) if b]
    text = _THINK.sub("", acc.text).strip()
    reasoning = "\n".join(([acc.reasoning] if acc.reasoning else []) + inline)
    return text, reasoning, acc.tool_calls, acc.finish_reason, acc.stream_error


def _debug(message):
    """REPLAY_BENCH_DEBUG=1: one line of what the transport saw, on stderr."""
    if os.environ.get("REPLAY_BENCH_DEBUG") == "1":
        print(f"[debug] {message}", file=sys.stderr, flush=True)


def _consume_stream(response, acc, state, start_time):
    """Feed the SSE lines of `response` to `acc`: (failure, last chunk, saw [DONE]), failure being an `_error` result
    for a timeout or a runaway answer, else None."""
    last_chunk = None
    for line in response:
        now = time.time()
        if now - start_time > acc.total_secs:
            return _error("timeout (%ss max duration reached)" % acc.total_secs, "timeout"), last_chunk, False
        if acc.prefill and acc.ttft is None and now - start_time > acc.prefill:
            # The prefill is the case's allowance, not a runaway: past it the request never answers, and the message
            # says prefill, so the report reads it as a timeout of the measurement and not of the answer.
            return (_error("timeout: no first token after %s s (prefill ceiling)" % acc.prefill, "timeout"),
                    last_chunk, False)
        state["last"] = now
        state["lines"] += 1
        if state["lines"] == 1:
            _set_read_timeout(response, _stall_seconds())
        line_str = line.decode("utf-8").strip()
        if not line_str.startswith("data:"):
            continue
        data = line_str[5:].strip()
        if data == "[DONE]":
            return None, last_chunk, True
        try:
            chunk = json.loads(data)
        except json.JSONDecodeError:
            continue
        if not isinstance(chunk, dict):
            continue
        last_chunk = chunk
        runaway = acc.feed(chunk, now)
        if runaway:
            return _error(runaway, "runaway"), last_chunk, False
    return None, last_chunk, False


def _send(endpoint_url, payload, tc, state, headers=None, save_reasoning=False):
    """POST a chat-completions payload, stream the answer and collect text, tool calls and server telemetry."""
    _debug(f"POST {endpoint_url} (stream={payload.get('stream')}, stream_options={payload.get('stream_options')})")
    req = urllib.request.Request(
        endpoint_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **auth.auth_header(), **(headers or {})}
    )
    start_time = time.time()
    # Live progress for the spinner (see ProgressAnimation): every line received from the server counts.
    if state is None:
        state = {}
    state.update(start=start_time, last=start_time, lines=0, down=0)
    state.pop("first", None)  # a resend reuses the dict: no first token or progress yet
    state.pop("pp", None)
    # Runaway-generation cutoffs (tokens, seconds); cases that reason at length raise them. A case that measures a
    # long prefill (prefill_seconds) gets its allowance on top: the clocks follow the case, see time_budget.
    first_byte, total_secs = time_budget(tc)
    acc = _StreamAcc(start_time, tc.get("max_gen_tokens", 8192), tc.get("max_gen_seconds", 600), state,
                     save_reasoning=save_reasoning, prefill_secs=tc.get("prefill_seconds") or 0,
                     total_secs=total_secs)
    try:
        with urllib.request.urlopen(req, timeout=first_byte, context=ssl_context()) as response:
            failure, last_chunk, saw_done = _consume_stream(response, acc, state, start_time)
        if failure is not None:
            return failure
    except urllib.error.HTTPError as e:  # the server answered with an error status: keep it and a short body
        try:
            body = " ".join(e.read(400).decode("utf-8", "replace").split())
        except (OSError, http.client.HTTPException):
            body = ""
        e.close()
        refused = vision_refusal(e.code, body) if _has_images(payload) else None
        if refused:  # not transient either: the same request is refused the same way
            return _error(refused, "http", e.code)
        return _error("HTTP %s %s%s" % (e.code, e.reason or "", ": " + body[:200] if body else ""), "http", e.code)
    except urllib.error.URLError as e:
        return _error(f"Inference failure: {e.reason}", "unreachable")
    except (TimeoutError, socket.timeout):
        if state["lines"]:
            return _error(f"stalled: no data for {_stall_seconds():.0f}s after {state['lines']} lines", "stalled")
        return _error("timeout", "timeout")
    except (OSError, http.client.HTTPException, ValueError) as e:  # a dropped connection, a truncated or undecodable body
        return _error(f"Exception: {e}", "exception")

    _debug(f"{endpoint_url}: {state['lines']} lines, last chunk keys "
           f"{sorted(last_chunk) if last_chunk else None}, stats {acc.tel.get('raw_stats')}")
    if acc.stream_error:
        # Not transient (is_transient): the server answered and refused, e.g. out of memory; waiting will not help,
        # so no retry. Already prefixed "server: ", which query_with_retry only adds to errors it retried.
        return _error(acc.stream_error, "server")
    if not saw_done and acc.finish_reason is None:
        # The connection closed cleanly in the middle of an answer: not a result to grade.
        return _error("server: stream ended without finish_reason", "server")
    return acc.finish(time.time() - start_time)
