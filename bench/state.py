"""State persistence for benchmark runs: JSONL, one file per model, appended after every case.

File layout (one JSON object per line):
  {"type": "run", ...}      header, first line of a model's block: schema, suite, fixture {file, sha256}, started_at,
                            endpoint, backend (host:port label), model, n_ctx, server (bench/backend.py's
                            {kind, version, build, details}), request {temperature, reasoning_effort, thinking, seed},
                            optional repeat {index, of} and cache_warm_start, git_commit, argv, and note
                            (--run-note, e.g. "MTP": what the server's settings were when the header cannot tell, shown
                            next to the model everywhere)
  {"type": "result", ...}   one per case, written and flushed as soon as the case is graded: id, the runner's metrics,
                            content, tool_calls, finish_reason, reasoning_chars / reasoning_tokens / optional
                            reasoning_repeat (and optional reasoning text with --save-reasoning), and the server's own
                            telemetry objects raw: usage, timings (llama.cpp style), metrics (Splash: speculation,
                            request_latency, cache), kapitsa
  {"type": "resume", ...}   written by --resume when it continues the block: at, git_commit, server, argv of the new
                            invocation. More result lines follow, then a new end. The block stays one block: a
                            result for an id seen before replaces the earlier one (the last wins) and a resume clears
                            the earlier end (an interrupted run that was continued is no longer interrupted)
  {"type": "route", ...}    endpoint: the chat route changed after the header was written (LM Studio /api/v0 to /v1
                            fallback); the loader takes it as the header's endpoint
  {"type": "end", ...}      optional last line of a block: finished_at, cases, counts per verdict, interrupted (true when
                            the run was stopped by Ctrl+C or an error) and reason; a state without it (killed run)
                            loads as well

A crash keeps every line written so far; a torn last line is skipped on load. A live run writes one file per model;
a file with several blocks (older runs) still loads, each block starting with its own header.

Only this JSONL format (schema 1) is read; any other file is refused with an error.
Loaded results keep the runner's in-memory shape: "text" is rebuilt as content plus the tool calls as a JSON array.

  read_blocks()  : the blocks of a file, results re-graded with today's grading
  load_state()   : (raw_results, ordered_model_keys), the structures the runner builds
  (bench/baseline.py loads a file as a --compare-state baseline.)
"""

import atexit
import gzip
import json
import os
import re
import sys
import threading
import zlib
from datetime import datetime, timezone

from . import device, paths, telemetry, utils
from . import results as R
from .cases import canary, context_checks, depth, grading, smoke, toolcall, vision, vocabulary
from .cases import replay as replay_cases
from .presets import is_default_fixture
from .utils import CASE_SUITES_TEXT, STATE_GZ, UserError, file_sha256, is_case_suite, open_state_text

SCHEMA = 1

REPO = paths.ROOT


# ---------------------------------------------------------------------------
# Header, record shapes and file naming
# ---------------------------------------------------------------------------

def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def relative_inside(real, root):
    """`real` relative to `root` when it is root or below it (both real paths), else None."""
    if real == root or real.startswith(root + os.sep):
        return os.path.relpath(real, root)
    return None


API_KEY_OPTION = "--api-key"


def api_key_spelling(token):
    """How `token` spells the API key option: "drop" (`--api-k`: the key is the next token), "inline"
    (`--api-k=KEY`) or None. The rule is structural, not a list: a `--` token longer than 2 characters, before any
    `=`, that is a prefix of `--api-key`. That is every spelling argparse resolves to the option (it accepts
    abbreviations), and also the old `--a`, which resolved to it until `--all-anomalies` existed, so a state
    written by an early release still loses its key."""
    if not token.startswith("--"):
        return None
    name, eq, _ = token.partition("=")
    if len(name) <= 2 or not API_KEY_OPTION.startswith(name):
        return None
    return "inline" if eq else "drop"


def sanitize_argv(argv, cwd=None):
    """The command line as recorded in a state file: every accepted spelling of `--api-key` dropped with its
    value (`--api-key VALUE`, `--api-k=VALUE`, ...), and
    `--state-file` / `--export-cases` paths made relative to the current directory when under it, else just their
    basename. A `--fixture` path keeps its folder: --resume replays the recorded command, and a fixture the user
    built is only ever found by the path they gave it (the header's own fixture record holds just the file name and
    the sha256)."""
    if argv is None:
        return None
    cwd = os.path.realpath(cwd or os.getcwd())

    def clean(path):
        rel = relative_inside(os.path.realpath(os.path.abspath(os.path.expanduser(path))), cwd)
        return os.path.basename(path) if rel is None else rel

    out, skip = [], None
    for t in argv:
        if skip == "drop":
            skip = None
        elif skip == "path":
            out.append(clean(t))
            skip = None
        elif (spelling := api_key_spelling(t)):
            skip = spelling if spelling == "drop" else None
        elif t in ("--state-file", "--export-cases", "--ca-file", "--compare-state", "--reference"):
            out.append(t)
            skip = "path"
        elif t.startswith(("--state-file=", "--export-cases=", "--ca-file=", "--compare-state=", "--reference=")):
            flag, val = t.split("=", 1)
            out.append("%s=%s" % (flag, clean(val)))
        else:
            out.append(t)
    return out


def make_header(suite, target, request=None, fixture_path=None, argv=None, selection=None, started_at=None,
                preset=None, note=None, reference=None, repeat=None, cache_warm_start=False, parallel=None,
                run=None):
    """The run header of one (endpoint, model) target."""
    fixture = None
    if fixture_path:
        try:
            fixture = {"file": os.path.basename(fixture_path), "sha256": file_sha256(fixture_path)}
        except OSError:
            fixture = {"file": os.path.basename(fixture_path), "sha256": None}
    url = target.get("url", "")
    header = {
        "type": "run",
        "schema": SCHEMA,
        "suite": suite,
        "fixture": fixture,
        "started_at": started_at or now_iso(),
        "endpoint": url[:-len("/chat/completions")] if url.endswith("/chat/completions") else url,
        "backend": target["backend"],
        "model": target["name"],
        "n_ctx": target.get("n_ctx"),
        "server": target.get("backend_info"),
        "device": target.get("device"),
        "client_device": device.local(),
        "request": {"temperature": None, "reasoning_effort": None, "thinking": None, "seed": None,
                    **(request or {})},
        "git_commit": utils.git_commit(REPO),
        "argv": sanitize_argv(argv),
    }
    if selection:
        header["selection"] = selection
    if preset:
        header["preset"] = preset
    if note:
        header["note"] = note
    if reference:
        header["reference"] = reference
    if repeat:
        header["repeat"] = repeat
    if cache_warm_start:
        header["cache_warm_start"] = True
    if parallel:
        header["parallel"] = parallel
    if run:
        header["run"] = run
    if target.get("model_info"):
        header["model_info"] = target["model_info"]
    return header


_SLUG_RE = re.compile(r"[^A-Za-z0-9._]+")


def _fixture_part(suite, fixture_path):
    """The `@<fixture-stem>` part of an automatic state name: only when `fixture_path` is not the suite's own
    fixture, so a run of a second fixture stays apart from the runs of the first, and a run on the default fixture
    keeps exactly the file name it has always had. The decision itself is `presets.is_default_fixture`, the one this
    file's `fixture_is_default` and `tools/triage_states.py` ask the same way."""
    if not fixture_path:
        return ""
    if is_default_fixture(suite, fixture_path):
        return ""
    return "@" + slug(replay_cases.fixture_stem(fixture_path), 40)


def slug(text, limit=80):
    """Filesystem-safe form of a name: letters, digits, '.', '_', other runs become '-'."""
    s = _SLUG_RE.sub("-", str(text or "")).strip("-.")
    return s[:limit].rstrip("-.") or "x"


def with_note(label, note):
    """`label · note`, or the label alone without a note."""
    return "%s \u00b7 %s" % (label, note) if note else label


def first_header(path):
    """The first line of a state file parsed, or None when it cannot be read or is not a JSON object. The header
    only on purpose: deciding what to do with a file must not require re-grading the whole thing first."""
    try:
        with open_state_text(path) as f:
            line = next((ln for ln in f if ln.strip()), "")
    except (OSError, EOFError, zlib.error, UnicodeDecodeError):  # BadGzipFile is an OSError
        return None
    try:
        head = json.loads(line)
    except ValueError:
        return None
    return head if isinstance(head, dict) else None


def own_compaction_run(path):
    """True when a state file's header records an `--own-compaction` run. A run that is not a reference is refused
    from the header alone: `read_blocks` re-grades a file against the fixture it names, and the summary that mode
    replaced is not in that fixture's pool, so there is nothing worth doing with its results."""
    return own_compaction_flag(first_header(path))


def own_compaction_flag(header):
    """Whether a run header records `--own-compaction`: the requests after the compaction ran on the summary that
    run wrote, which no other run has, so it is another condition than a teacher-forced run and is shown, named and
    grouped apart. The one reader of that header field, because a header may hold anything where the selection
    mapping belongs (a preset name, a list, nothing) and reading it must never crash on an old or hand-written file."""
    sel = (header or {}).get("selection")
    return bool(isinstance(sel, dict) and sel.get("own_compaction"))


def parallel_info(header):
    """The `parallel` dict (`{"n": N, "streams": ...}`) of a run header, or None for sequential runs."""
    par = (header or {}).get("parallel")
    return par if isinstance(par, dict) and par.get("n") else None


def parallel_run(path):
    """True when a state file's header records a `--parallel` load run."""
    return bool(parallel_info(first_header(path)))


def decoded_model(model, model_info):
    """The model id, or model_info["label"] (ORG/NAME of an MLX server's hash or path id, never a local path)."""
    label = model_info.get("label") if isinstance(model_info, dict) else None
    return label if isinstance(label, str) and label else model


def model_and_quant(model, model_info):
    """(the decoded model id, the server's quant of it when it is not already part of the id, else None)."""
    model = decoded_model(model, model_info)
    quant = (model_info or {}).get("quant") if isinstance(model_info, dict) else None
    if quant and isinstance(quant, str) and model and quant.lower() not in model.lower():
        return model, quant
    return model, None


def model_label(model, model_info=None):
    """The model's display label: appends the quant (`qwen3.8:27b-256k · Q4_K_M`) when not already in the model id."""
    if not model:
        return model
    model, quant = model_and_quant(model, model_info)
    return "%s \u00b7 %s" % (model, quant) if quant else model


# Tokens at the end of a model id that name a format or a quantisation, not the model: whole words, then the shapes
# of a quant (`ud`, `q8_k_xl`, `iq1_s`, `pq2_0`, `4bit`).
_FORMAT_WORDS = {"gguf", "mlx", "gptq", "awq", "gsq", "rco", "dflash"}
_FORMAT_TAGS = _FORMAT_WORDS | {"ud", "f16", "f32", "bf16", "fp16", "fp8"}
_QUANT_SHAPE = re.compile(r"^(?:i?q|pq)\d\w*$|^\d+bit$|^(?:nv|mx)fp\d+$")
_OQ_SHAPE = re.compile(r"^oq\d[a-z]?$")   # an oMLX quant token anywhere after the name ('-oQ3e-mtp'), not a word part
_CONTEXT_SHAPE = re.compile(r"^\d+k$")   # a context tag after the base name ('-256k')
# A token that starts the part of an id that describes the build (a mixed-precision recipe, an engine), not the model.
_BUILD_TAGS = ("mtplx", "mixed")
_SIZE_TAG = re.compile(r"^\d+(?:\.\d+)?b(?:-|$)")   # an Ollama tag that names a size ('27b-mlx-256k'), not a quant


def model_key(model_id):
    """The model family behind a model id, lower case, without organisation, quant (after ':'), format and build tags:
    'unsloth/Qwen3.8-27B-GGUF:Q8_0', 'mlx-community/Qwen3.8-27B-GPTQ-4bit' and 'qwen3.8-27b' all give 'qwen3.8-27b';
    '...Qwen3.8-Flash-Next-GSQ-RCO-GGUF' and 'unsloth/Qwen3.8-Flash-Next-GGUF:UD-IQ1_S' give 'qwen3.8-flash-next';
    'mlx-community/flint-mixed-3-4bit' gives 'flint'. An unknown id gives its lowered name without the org.
    A Hugging Face cache id (`mlx-community--Qwen3.8-27B-4bit`, org and name joined by `--`) keys like its path form;
    an Ollama tag that starts with a size (`qwen3.8:27b-mlx-256k`) is part of the name, not a quant."""
    name = str(model_id or "?").strip().lower()
    if "/" not in name:
        name = name.rsplit("--", 1)[-1]
    name = name.rsplit("/", 1)[-1]
    base, _, tag = name.partition(":")
    name = "%s-%s" % (base, tag) if _SIZE_TAG.match(tag) else base
    parts = name.split("-")
    cuts = [parts.index(t) for t in _BUILD_TAGS if t in parts and parts.index(t) > 0]   # '-MTPLX-Optimized-Speed-FP16'
    if cuts:
        parts = parts[:min(cuts)]
    parts = parts[:1] + [p for p in parts[1:] if not _OQ_SHAPE.match(p)]
    while len(parts) > 1 and (parts[-1] in _FORMAT_TAGS or _QUANT_SHAPE.match(parts[-1])
                           or _CONTEXT_SHAPE.match(parts[-1])):
        parts.pop()
    return "-".join(parts) or "?"


def model_quant(model_id):
    """The quant a model id names: its `:tag` ('UD-Q8_K_XL'), else its trailing quant words ('4bit', 'IQ2_XXS'), an oMLX
    `oQ3e` token anywhere after the name, else None."""
    name = str(model_id or "").strip().rsplit("/", 1)[-1]
    if ":" in name:
        return name.split(":", 1)[1] or None
    parts, quant = name.split("-"), []
    oq = [p for p in parts[1:] if _OQ_SHAPE.match(p.lower())]
    parts = parts[:1] + [p for p in parts[1:] if p not in oq]
    while len(parts) > 1 and (parts[-1].lower() in _FORMAT_TAGS or _QUANT_SHAPE.match(parts[-1].lower())):
        tag = parts.pop()
        if tag.lower() not in _FORMAT_WORDS:
            quant.insert(0, tag)
    return "-".join(oq + quant) or None


def model_file_slug(model, model_info=None):
    """Filesystem slug for the model: appends quant when not already in model id."""
    model, quant = model_and_quant(model, model_info)
    return slug("%s-%s" % (model, quant)) if quant else slug(model)


def default_path(states_dir, info, model, suite, when=None, request=None, dev=None, preset=None, note=None,
                 model_info=None, repeat_index=None, fixture=None, own_compaction=False, parallel=None):
    """Automatic JSONL path under `states_dir`:
    `<backend>-<version>[_<device>]_<model-slug>_<suite>[_t<temp>][_e-<effort>][_think-on|off][_s<seed>]`
    followed by `[_<fixture>][_owncomp][_<note>]_<YYYYmmdd-HHMMSS>[_r<pass>].jsonl` (never overwrites an existing file).
    Presets use `<suite>-<preset>` unless the preset shares the suite name; sampling parts appear only when set.
    `fixture` (the fixture of the run) adds an `@<fixture-stem>` part when it is not the suite's own fixture, so runs
    of several fixtures stay apart; a run on the default fixture keeps the name it always had.
    `own_compaction` (--own-compaction) adds `_owncomp`: continuing on the model's own summary is another condition
    than the recorded one, and its runs must not be mistaken for the ordinary ones. A run without the flag is named
    exactly as before.
    """
    info = info or {}
    note = note or (model_info.get("mode") if isinstance(model_info, dict) else None)  # mlx-dspark: _dflash_ / _dspark_
    prefix = slug(info.get("kind") or "generic") + ("-" + slug(info["version"]) if info.get("version") else "")
    stamp = (when or datetime.now()).strftime("%Y%m%d-%H%M%S")
    request = request or {}
    sampling = ""
    if request.get("temperature") is not None:
        sampling += "_t%s" % slug("%g" % request["temperature"])
    if request.get("reasoning_effort") is not None:
        sampling += "_e-%s" % slug(request["reasoning_effort"])
    if request.get("thinking") is not None:
        sampling += "_think-%s" % slug(request["thinking"])
    if request.get("seed") is not None:
        sampling += "_s%d" % request["seed"]
    fixture_part = _fixture_part(suite, fixture)
    own_part = "_owncomp" if own_compaction else ""
    par_part = "_par%d" % parallel["n"] if parallel and parallel.get("n") else ""
    if note:
        sampling += "_%s" % slug(note).lower()
    short = device.short(dev.get("name")) if dev else None
    if short:
        prefix += "_" + short
    m_slug = model_file_slug(model, model_info)
    suite_part = slug("%s-%s" % (suite, preset) if preset and preset != suite else suite)
    rep_part = "_r%d" % repeat_index if repeat_index else ""
    base = os.path.join(states_dir, "%s_%s_%s%s%s%s%s_%s%s" % (prefix, m_slug, suite_part, fixture_part, own_part,
                                                               par_part, sampling, stamp, rep_part))
    path, n = base + ".jsonl", 1
    while os.path.exists(path):
        n += 1
        path = "%s-%d.jsonl" % (base, n)
    return path


def _strip_calls(text, calls):
    """The content of a combined text (content + '\\n' + tool calls as a JSON array)."""
    tail = json.dumps(calls)
    if text.endswith(tail):
        return text[:-len(tail)].rstrip("\n")
    return text


def result_record(metrics):
    """The state line of one finished case: the runner's metrics with content next to the calls, no combined text."""
    rec = {"type": "result", "id": metrics.get("id")}
    for k, v in metrics.items():
        if k not in ("type", "id", "text"):
            rec[k] = v
    if "content" not in rec:
        text = metrics.get("text") or ""
        rec["content"] = _strip_calls(text, metrics["tool_calls"]) if metrics.get("tool_calls") else text
    return rec


def resume_record(target, argv=None, note=None):
    """The line --resume appends before the new results: when, with which checkout and server, and the new command.
    `note` (the run note of this invocation) replaces the header's when it differs: a presentation option."""
    rec = {
        "type": "resume", "at": now_iso(), "git_commit": utils.git_commit(REPO),
        "server": target.get("backend_info"), "argv": sanitize_argv(argv),
    }
    if note:
        rec["note"] = note
    return rec


def end_record(raw_results, interrupted=None):
    """The last line of a block. `interrupted` is the reason a run stopped early (Ctrl+C, an error), else None."""
    counts = {}
    for m in raw_results.values():
        counts[m.get("eval_result")] = counts.get(m.get("eval_result"), 0) + 1
    rec = {"type": "end", "finished_at": now_iso(), "cases": len(raw_results), "counts": counts,
           "interrupted": bool(interrupted)}
    if interrupted:
        rec["reason"] = str(interrupted)
    return rec


_ACTIVE_WRITERS = set()
_WRITERS_LOCK = threading.Lock()


def _register_writer(w):
    with _WRITERS_LOCK:
        _ACTIVE_WRITERS.add(w)


def _unregister_writer(w):
    with _WRITERS_LOCK:
        _ACTIVE_WRITERS.discard(w)


def flush_all():
    """Flush and wait for all active StateWriter instances."""
    with _WRITERS_LOCK:
        writers = list(_ACTIVE_WRITERS)
    for w in writers:
        try:
            w.close()
        except Exception:
            pass


atexit.register(flush_all)


def refuse_gzipped(path):
    """A UserError for a gzipped state named as one to write or resume: states are written as plain JSONL."""
    if path.endswith(STATE_GZ):
        raise UserError("%s is gzipped: states are written and resumed as plain JSONL (gunzip it first)" % path)


class StateWriter:
    """Writes JSON lines to a state file, appended, flushed and fsynced after each record."""

    def __init__(self, path):
        refuse_gzipped(path)
        self.path = path
        dirname = os.path.dirname(self.path)
        if dirname:
            os.makedirs(dirname, exist_ok=True)
        self._file = open(self.path, "a", encoding="utf-8")
        self._lock = threading.Lock()
        _register_writer(self)

    def write(self, record):
        if isinstance(record, (dict, list)):
            line = json.dumps(record, ensure_ascii=False) + "\n"
        elif isinstance(record, str):
            line = record if record.endswith("\n") else record + "\n"
        else:
            line = json.dumps(record, ensure_ascii=False) + "\n"

        with self._lock:
            if self._file is None:
                raise RuntimeError("write to closed StateWriter")
            self._file.write(line)
            self._file.flush()
            try:
                os.fsync(self._file.fileno())
            except OSError:
                pass

    def flush(self, timeout=None):
        with self._lock:
            if self._file is not None:
                self._file.flush()

    def close(self):
        with self._lock:
            if self._file is not None:
                self._file.close()
                self._file = None
        _unregister_writer(self)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------

def _metrics_from_record(rec, header=None):
    """A result line back into the runner's metrics dict (rebuilds "text")."""
    m = {k: v for k, v in rec.items() if k != "type"}
    if "text" not in m:
        content = m.get("content") or ""
        calls = m.get("tool_calls")
        if calls:
            tail = json.dumps(calls)
            m["text"] = tail if not content.strip() else content + "\n" + tail
        else:
            m["text"] = content
    # llama.cpp / Splash prefill speed is recomputed from the stored timings (both servers send cache_n; MTPLX does not
    # and keeps its own figure). All-zero native timings count as missing (no 0.0 speed, no fake pause), and a stream
    # the server ended with finish_reason "error" is a server error, not an empty answer.
    t = m.get("timings")
    if isinstance(t, dict) and "cache_n" in t and t.get("prompt_per_second") is not None:
        m["native_prefill_tps"] = telemetry.timings_prefill_tps(t, m.get("prompt_tokens") or 0, m.get("cached_tokens") or 0)
    native = [m.get(k) for k in ("native_ttft_ms", "native_prefill_tps", "native_decode_tps")]
    telemetry.drop_nonpositive_native(m)
    if any(v is not None for v in native) and m.get("native_ttft_ms") is None:
        m.pop("server_paused_ms", None)
    if m.get("finish_reason") == "error" and not m.get("error"):
        m["error"] = "server: stream ended with finish_reason error"
        m["eval_result"], m["fail_reason"] = "FAIL", m["error"]
        m["notes"] = [grading.make_note("error", m["error"])]
    return m


def _target(backend, name, url, n_ctx, key, header=None):
    t = {"key": key, "backend": backend, "name": name, "url": url, "n_ctx": n_ctx}
    if header is not None:
        t["header"] = header
        if header.get("model_info"):
            t["model_info"] = header["model_info"]
        if header.get("server"):
            t["backend_info"] = header["server"]
        if header.get("device"):
            t["device"] = header["device"]
    return t


FIXTURES_DIR = paths.FIXTURES_DIR
_fixture_cache = {}  # path -> (sha256, fixture, {case id: (position, entry)}); the last one only
_FIXTURE_CACHE_LOCK = threading.Lock()
_explicit_fixture = None  # the --fixture FILE given on the command line: the first candidate of every lookup
_explicit_checked = False  # it was given with --state, so a state whose sha256 differs must be refused


def set_explicit_fixture(path, checked=False):
    """Record the fixture the command line names (`--fixture FILE`): it is looked for before the shipped folder, the
    state file's folder and the current directory, so a saved run of a fixture built outside `fixtures/` regrades.
    `checked` (--state) also means every state file loaded afterwards must have been made on it; None clears it."""
    global _explicit_fixture, _explicit_checked
    _explicit_fixture = os.path.abspath(path) if path else None
    _explicit_checked = bool(_explicit_fixture and checked)


def _fixture_search_dirs(state_path=None):
    """The folders a recorded fixture is looked for in, in order: `paths.FIXTURES_DIR` (the shipped ones), the folder of
    the state file (a run made on a fixture kept beside it), the current directory. Duplicates folded; the explicit
    `--fixture` file is not a folder, so it comes first in _fixture_candidates."""
    here = os.path.dirname(os.path.abspath(state_path)) if state_path else None
    seen, out = set(), []
    for d in (FIXTURES_DIR, here, os.getcwd()):
        if not d:
            continue
        real = os.path.realpath(d)
        if real not in seen:
            seen.add(real)
            out.append(d)
    return out


def _shown_dir(d):
    """A folder as a warning says it: relative to the checkout when it is in one (`.` for the checkout itself), else
    with ~ for the home folder."""
    rel = relative_inside(os.path.realpath(d), os.path.realpath(REPO))
    return paths.tilde(d) if rel is None else rel


def _fixture_candidates(name, state_path=None):
    """The existing files a header's fixture `name` could be, in the order they are trusted: the explicit `--fixture`
    file (any name: the user said this is it), then FIXTURES_DIR, the state file's folder and the current directory by
    name. A file counted once, so it is hashed once."""
    out, seen = [], set()

    def add(p):
        if not p or not os.path.isfile(p):
            return
        key = os.path.realpath(p)
        if key not in seen:
            seen.add(key)
            out.append(p)

    add(_explicit_fixture)
    for d in _fixture_search_dirs(state_path):
        add(os.path.join(d, name))
    return out


def find_fixture(name, state_path=None):
    """The first file _fixture_candidates offers for a fixture a state header records by name (the `--fixture` file,
    then the shipped folder, the state file's folder, the current directory), or None when there is no such file.
    The recorded sha256 is not checked here: the caller read it from the same header."""
    found = _fixture_candidates(name, state_path)
    return found[0] if found else None


def fixture_lookup(header, state_path=None):
    """Look up the fixture a header records, among the candidates of _fixture_candidates: the `--fixture` file, then
    the folders. Returns (status, name, found):
      - status: 'none' (the header names no fixture: a case-suite run: smoke, sanity or toolcall), 'ok' (a file with
        the recorded sha256 was found and loaded), 'missing' (no file by that name, and no explicit `--fixture`, in
        any search folder) or 'changed' (a file by that name is there, but not with that sha256, or the header
        recorded no sha256 so nothing can match it, or the only file with that sha256 would not load).
      - name: the fixture file name recorded in header, or None.
      - found: (fixture, cases) if status == 'ok', else None.
    """
    fx = (header or {}).get("fixture")
    if not isinstance(fx, dict) or not fx.get("file"):
        return "none", None, None
    name, sha = fx.get("file"), fx.get("sha256")
    candidates = _fixture_candidates(name, state_path)
    if not candidates:
        return "missing", name, None
    if not sha:
        return "changed", name, None
    for path in candidates:
        if file_sha256(path) != sha:
            continue
        with _FIXTURE_CACHE_LOCK:
            hit = _fixture_cache.get(path)
            if hit is not None and hit[0] == sha:
                return "ok", name, (hit[1], hit[2])
        try:
            fixture = replay_cases.load_fixture(path)
        except (OSError, ValueError):
            continue
        cases = {replay_cases.case_id(pos, e): (pos, e) for pos, e in enumerate(fixture["turns"], 1)}
        with _FIXTURE_CACHE_LOCK:
            _fixture_cache.clear()
            hit = _fixture_cache[path] = (sha, fixture, cases)
        return "ok", name, (hit[1], hit[2])
    return "changed", name, None


def fixture_vocab(header, state_path=None):
    """The tool vocabulary of the fixture a header names, read through its checks sidecar (the one the run's
    grading would use), or None for the built-in one: a case-suite run, a header that names no fixture, or a
    fixture that is missing or has another sha256 than the run was made on."""
    status, _, found = fixture_lookup(header, state_path=state_path)
    if status != "ok" or not found:
        return None
    return vocabulary.Vocabulary.from_checks(found[0].get("checks") or {})


def runs_vocab(runs):
    """The tool vocabulary of the fixture the runs were made on (read through its checks sidecar, the same way the
    regrade finds it), or None for the built-in one: the levels a leaderboard group or the noise floor measure are the
    ones `--reference` judges, so they must be judged with the fixture's own vocabulary."""
    for r in runs:
        vocab = fixture_vocab(r.get("header"), r.get("path"))
        if vocab is not None:
            return vocab
    return None


def fixture_missing(header, state_path=None):
    """The file name of the fixture a state header records when no file of that name is to be found anywhere (else
    None, also for a case suite (smoke, sanity, toolcall) and for headers that record no fixture). A fixture that is
    there with another sha256 is not missing: the run was made on a different file, which is not this function's to
    report."""
    if is_case_suite((header or {}).get("suite")):
        return None
    status, name, _ = fixture_lookup(header, state_path=state_path)
    return name if status == "missing" else None


def fixture_is_default(header, state_path=None):
    """Whether the fixture a state header records is the suite's own default fixture: the recorded name is looked for
    among `_fixture_candidates`, the file whose sha256 the header agrees with is the one the run was on, and
    `presets.is_default_fixture` compares that file with the suite's own. So a same-named fixture kept elsewhere, or
    one whose bytes are not the header's, is a second fixture however its name reads, and a header that records no
    fixture (a case suite) is not a run of a second one. `tools/triage_states.py` labels a run by this, so it says
    the same thing as the `@<fixture>` part of the run's state name."""
    fx = (header or {}).get("fixture")
    if not isinstance(fx, dict) or not fx.get("file"):
        return True
    name, sha = fx["file"], fx.get("sha256")
    for path in _fixture_candidates(name, state_path):
        if sha and file_sha256(path) != sha:
            continue
        return is_default_fixture((header or {}).get("suite"), path)
    # Nothing with the recorded sha is here: another file of that name, or none at all; either way it is not the
    # fixture the suite replays today.
    return False


def check_explicit_fixture(blocks, path):
    """When `--fixture FILE` was given with `--state`, check it against every header in `blocks` that names a fixture:
    a sha256 that differs raises a UserError naming both digests, so a wrong file never regrades a run silently."""
    if not _explicit_checked:
        return
    label = paths.tilde(_explicit_fixture)
    recorded = []
    for b in blocks:
        fx = (b.get("header") or {}).get("fixture")
        if isinstance(fx, dict) and fx.get("file"):
            recorded.append(fx)
    if not recorded:
        raise UserError("--fixture %s does not apply: the run in %s records no fixture (%s runs have none)"
                        % (label, path, CASE_SUITES_TEXT))
    try:
        given = file_sha256(_explicit_fixture)
    except OSError as e:
        raise UserError("cannot read fixture %s: %s" % (label, e.strerror or e))
    for fx in recorded:
        sha = fx.get("sha256")
        if sha != given:
            raise UserError("fixture %s is %s, but the run in %s was made on fixture %s (%s)"
                            % (label, given, path, fx.get("file"), sha or "no sha256 recorded"))


def _fill_fallback_notes(results, validator=False):
    """Populate `notes` on results that could not be regraded (fixture missing/changed, SKIP, errors, old data)."""
    missing = [m for m in results.values() if "notes" not in m]
    if not missing:
        return
    for m in missing:
        m["notes"] = grading.notes_from_reason(m.get("eval_result"), m.get("fail_reason"),
                                               error=m.get("error"), validator=validator)


def _is_accepted_ref(checks, state_path):
    """True when `state_path` is one of the reference runs listed in the fixture checks sidecar."""
    if not state_path or not isinstance(checks, dict):
        return False
    names = {utils.state_name(state_path), utils.state_name(os.path.realpath(state_path))}
    ref_files = set(checks.get("accepted_ref_files") or ())
    return bool(names & ref_files)


def regrade(block, state_path=None):
    """Grade the results of a loaded block again with today's grading, so a state written under older grading shows
    current verdicts everywhere (report, --compare-state, comparison). A replay block needs the fixture it was run on
    (same name and sha256, in one of the folders of _fixture_search_dirs), a case-suite block (smoke, sanity,
    toolcall) their cases; SKIP and error results keep their stored verdicts.
    Returns (failed, first_error, fixture_status, fixture_name): how many results could not be graded and why, and what
    the fixture lookup said ('none' or 'ok' when the block was graded, else 'missing' or 'changed' with the recorded
    name, when it could not be: the stored verdicts stay). The name is None when the block held nothing to regrade, so
    a caller warns about a file that has work for the current grading only."""
    header = block.get("header") or {}
    results = block.get("results", {})
    suite = header.get("suite")
    if header.get("answers") is False:
        _fill_fallback_notes(results, validator=is_case_suite(suite))
        return 0, None, "none", None
    if is_case_suite(suite):
        smoke.regrade(results)  # the smoke and sanity cases live in one list; toolcall ids are not in it
        toolcall.regrade(results)
        canary.regrade(results)  # the math and reasoning cases: their own validators
        vision.regrade(results)  # the vision cases: their validators, without drawing the images
        depth.regrade(results)  # a depth verdict is the case's own validator, so only its id is rebuilt
        _fill_fallback_notes(results, validator=True)
        return 0, None, "none", None
    status, name, found = fixture_lookup(header, state_path=state_path)
    if status in ("missing", "changed"):
        regradeable = any(not m.get("error") and m.get("eval_result") != "SKIP" for m in results.values())
        if not regradeable:
            name = None  # all SKIP or errors: no grading was missed, nothing to warn about
        _fill_fallback_notes(results)
        return 0, None, status, name
    if not found:
        _fill_fallback_notes(results)
        return 0, None, "none", None
    fixture, cases = found
    own = None
    fx = header.get("fixture")
    if own_compaction_flag(header) and any(pe[1].get("kind") == "compaction" for pe in cases.values()):
        # --own-compaction re-grades against the summary the model wrote, not the recorded one: the overlay is built
        # from the compaction results this file already holds, the same way --resume rebuilds it. The case it travels
        # on is where the grading reads it, and the context checks read `own.context_view` off the same case.
        try:
            own = replay_cases.OwnCompaction(
                fixture, [replay_cases.make_case(fixture, *pe) for pe in sorted(cases.values(), key=lambda pe: pe[0])],
                stored=results, partial=True,
                name=replay_cases.fixture_stem((fx.get("file") if isinstance(fx, dict) else "") or ""))
        except UserError as e:
            # the recorded summary the mode replaces is not in the fixture this file points at: its history cannot be
            # rebuilt here, so the verdicts the run made itself stay, and one line says why instead of a traceback
            print("warning: %s: %s" % (state_path or "state file", e), file=sys.stderr)
            _fill_fallback_notes(results)
            return 0, None, "none", None
    failed_count, first_error = _grade_replay_results(fixture, cases, results, own)
    _fill_fallback_notes(results)
    if _is_accepted_ref(fixture.get("checks"), state_path):
        _omit_accepted_ref(block, results)
    context_checks.attach_recorded(block, fixture, results)
    return failed_count, first_error, "ok", None


def _grade_replay_results(fixture, cases, results, own):
    """Grade the replay results of a block again (SKIP and error results keep their verdicts); backfills
    recorded_output_tokens. Returns (how many could not be graded, the first error)."""
    failed_count = 0
    first_error = None
    for cid, m in results.items():
        if cid not in cases:
            continue
        if "recorded_output_tokens" not in m:
            m["recorded_output_tokens"] = cases[cid][1].get("recorded_output_tokens")
        if m.get("error") or m.get("eval_result") == "SKIP":
            continue
        try:
            case = replay_cases.make_case(fixture, *cases[cid])
            if own is not None:
                case["own_compaction"] = own
            m["eval_result"], m["fail_reason"] = grading.grade(case, m)
        except Exception as e:
            failed_count += 1
            if first_error is None:
                first_error = str(e).strip().replace("\n", " ") or type(e).__name__
    return failed_count, first_error


def _omit_accepted_ref(block, results):
    """A reference run in the checks sidecar would score itself on target: clear those shares and say so."""
    for m in results.values():
        if isinstance(m, dict):
            m["on_target"] = None
            m["accepted_tool"] = None
    block["accepted_ref_omitted"] = True


def read_blocks(path):
    """The blocks of a state file as [{"header": dict, "results": {id: metrics}, "end": dict or None, "resumes": [...]}],
    results re-graded (regrade). One block per header line; a torn or unparsable line is skipped. Raises UserError for a
    file that cannot be read or is not a schema 1 JSONL state. The fixture a header records is looked for in the shipped
    folder, next to this file and in the current directory (or given as --fixture FILE); one line on stderr says which
    block could not be re-graded and why."""
    text = read_state_text(path)
    first = next((ln for ln in text.splitlines() if ln.strip()), "")
    try:
        head = json.loads(first)
    except ValueError:
        head = None
    if not (isinstance(head, dict) and head.get("type") == "run"):
        raise UserError("%s is not a state file: expected JSONL starting with a run header line "
                        "({\"type\": \"run\", \"schema\": 1, ...}); re-run to produce a new one" % path)
    blocks = []
    for ln in text.splitlines():
        if not ln.strip():
            continue
        try:
            rec = json.loads(ln)
        except ValueError:
            continue  # a line torn by a crash
        if isinstance(rec, dict):
            _add_record(blocks, rec)
    check_explicit_fixture(blocks, path)
    warned, total_failed, first_error = set(), 0, None
    for b in blocks:
        R.fill_prev_prompts(b["results"].values())
        failed, err, fixture_status, fixture_name = regrade(b, state_path=path)
        total_failed += failed
        first_error = first_error or err
        if fixture_name and fixture_status in ("missing", "changed") and (fixture_status, fixture_name) not in warned:
            warned.add((fixture_status, fixture_name))
            _warn_fixture(path, fixture_status, fixture_name)
    if total_failed > 0:
        print(f"warning: {path}: {total_failed} results could not be re-graded ({first_error})", file=sys.stderr)
    return blocks


def read_state_text(path):
    """The text of a state file; a UserError for a file that cannot be read or is not text."""
    try:
        with open_state_text(path) as f:
            return f.read()
    except (EOFError, zlib.error, gzip.BadGzipFile) as e:  # the last is an OSError: it must come first
        raise UserError("cannot read state file %s: the gzip data is truncated or damaged (%s)" % (path, e))
    except OSError as e:
        raise UserError("cannot read state file %s: %s" % (path, e.strerror or e))
    except UnicodeDecodeError:
        raise UserError("%s is not a state file (not text)" % path)


def _add_record(blocks, rec):
    """Fold one record of a state file into the blocks read so far."""
    kind = rec.get("type")
    if kind == "run":
        blocks.append({"header": rec, "results": {}, "end": None, "resumes": []})
    elif kind == "resume" and blocks:
        blocks[-1]["resumes"].append(rec)
        if rec.get("note"):  # the last note given wins
            blocks[-1]["header"] = dict(blocks[-1]["header"], note=rec["note"])
        blocks[-1]["end"] = None  # continued: the block's end is the one written after this line
    elif kind == "route" and blocks and rec.get("endpoint"):  # the chat route changed after the header was written
        blocks[-1]["header"] = dict(blocks[-1]["header"], endpoint=rec["endpoint"])
    elif kind == "result" and blocks and rec.get("id") is not None:
        blocks[-1]["results"][rec["id"]] = _metrics_from_record(rec, header=blocks[-1]["header"])
    elif kind == "end" and blocks:
        blocks[-1]["end"] = rec


def _warn_fixture(path, fixture_status, fixture_name):
    """One stderr line for a run whose fixture is missing or changed, so its stored verdicts are shown."""
    if fixture_status == "missing":
        where = ", ".join(_shown_dir(d) for d in _fixture_search_dirs(path))
        print(f"warning: {path}: fixture {fixture_name} not found (looked in {where}): showing stored "
              f"verdicts; pass --fixture FILE to regrade", file=sys.stderr)
    else:
        print(f"warning: {path}: fixture {fixture_name} changed since this run; showing stored verdicts",
              file=sys.stderr)


def load_resume(path):
    """(header, results, resumes) of the single-model state file `path`, for --resume. A UserError for a file that
    holds several run blocks or no recorded command (no endpoint in its header)."""
    blocks = read_blocks(path)
    if len(blocks) != 1:
        raise UserError("resume works on single-model state files: %s holds %d run blocks" % (path, len(blocks)))
    b = blocks[0]
    if not b["header"].get("endpoint"):
        raise UserError("%s records no endpoint and cannot be resumed" % path)
    return b["header"], b["results"], b["resumes"]


def load_state(state_path: str):
    """Load a state file and return (raw_results, ordered_model_keys), as run_benchmark() builds them.

    A (backend, model) block repeated in one file gets a "#2" key suffix, so nothing is overwritten.
    """
    raw_results, ordered_keys = {}, []
    for b in read_blocks(state_path):
        h = b["header"]
        key = "%s::%s" % (h["backend"], h["model"])
        n = 1
        while key in raw_results:
            n += 1
            key = "%s::%s#%d" % (h["backend"], h["model"], n)
        url = (h["endpoint"] + "/chat/completions") if h.get("endpoint") else ""
        t = _target(h["backend"], h["model"], url, h.get("n_ctx"), key, header=h)
        t["end"] = b["end"]
        t["state_path"] = state_path  # so the chat formats find the fixture the header names beside this file
        if b.get("recorded_context"):
            t["recorded_context"] = b["recorded_context"]
        if b.get("accepted_ref_omitted"):
            t["accepted_ref_omitted"] = True
        ordered_keys.append(t)
        raw_results[key] = b["results"]
    return raw_results, ordered_keys
