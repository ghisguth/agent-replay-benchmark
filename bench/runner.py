"""Benchmark execution: querying models, grading, and orchestration of a live run."""

import contextlib
import os
import signal
import sys
import threading
import time
import traceback
import uuid
from datetime import datetime, timezone
from types import SimpleNamespace

from . import backend, manifest, noise, paths, perf, presets, report, transport
from . import fmt as F
from . import parallel as parallel_mod
from . import reference as reference_mod
from . import results as R
from . import state as state_mod
from .baseline import check_baseline, load_baseline
from .cases import canary as canary_cases
from .cases import context_checks, get_warmup_case, grading, select_cases, smoke, vocabulary
from .cases import depth as depth_cases
from .cases import replay as replay_cases
from .cases import vision as vision_cases
from .colors import Clr
from .discovery import discover_and_report
from .display import display_state, finish_target, print_final, print_gate_blocks, resume_hint, warn_judging
from .endpoints import resolve_endpoints
from .outputs import _chatter, output
from .progress import ProgressAnimation
from .transport import PromptProgress, post_with_fallback, query_with_retry, send_progress, send_with_progress_fallback
from .utils import UserError, git_commit, same_suite

# What a case that sent nothing, or failed, has instead of measurements.
NO_METRICS = {"ttft_ms": 0, "total_ms": 0, "tokens": 0, "native_ttft_ms": None, "native_prefill_tps": None,
              "native_decode_tps": None}


def live_state(tc, hist, policy, target):
    """Initial spinner state of a live case: {"pp_expected": True} when the server will send real prefill progress (the
    line shows 0% until the first chunk, never an estimate), else the prefill estimate (possibly {}). MTPLX ("snapshot")
    keeps the estimate until its first chunk-phase reading arrives."""
    return {"pp_expected": True} if policy.sends(target) in (True, "header") else prefill_estimate(tc, hist)


# Estimated prefill for the live line when the server sends no progress. Uncached tokens = the request's prompt tokens
# (known from the fixture, as for the skip check) minus the expected cache: the previous finished turn of the same
# stream and epoch is its cached prefix (a turn extends it), a compaction or a first turn expects none. Speed = the
# median native prefill tok/s of the last 5 finished requests of this run; without any, there is no estimate.
ESTIMATE_WINDOW = 5


def prefill_estimate(tc, hist):
    """{"est_tokens", "est_tps"} for the live state of a replay case, or {} when it cannot be estimated."""
    if tc.get("fixture") is None or not hist["tps"]:
        return {}
    need = replay_cases.need_tokens(tc)
    cached = 0
    if tc.get("kind") != "compaction":
        cached = min(need, hist["prev"].get((tc.get("stream"), tc.get("epoch")), 0))
    median = F.p50(hist["tps"][-ESTIMATE_WINDOW:])
    return {"est_tokens": max(0, need - cached), "est_tps": median}


def note_finished(tc, metrics, hist):
    """Feed a finished case into the estimator's history (errors and SKIPs add nothing)."""
    if "error" in metrics or metrics.get("eval_result") == "SKIP" or tc.get("fixture") is None:
        return
    key = (tc.get("stream"), tc.get("epoch"))
    tokens = metrics.get("prompt_tokens") or replay_cases.need_tokens(tc)
    if metrics.get("native_prefill_tps") is not None:  # the server's figure, a speed only over enough new tokens
        tps = R.server_prefill_tps(metrics)
    else:
        # The server reports no prefill speed (LM Studio, Ollama, vLLM): the client clock, over the tokens prefill_estimate
        # would expect to be new (cached as reported, else the previous turn's prompt).
        cached = metrics.get("cached_tokens")
        if cached is None:
            cached = 0 if tc.get("kind") == "compaction" else min(tokens, hist["prev"].get(key, 0))
        ttft = (metrics.get("ttft_ms") or 0) / 1000
        tps = (tokens - cached) / ttft if ttft > 0 and tokens - cached >= R.MIN_NEW_TOKENS else None
    if tps and tps > 0:
        hist["tps"].append(tps)
    if tc.get("kind") != "compaction":
        hist.setdefault("last", {})[key] = tokens
        hist["prev"][(tc.get("stream"), tc.get("epoch"))] = max(hist["prev"].get((tc.get("stream"), tc.get("epoch")), 0), tokens)


def _skip_metrics(tc, reason):
    """Build a SKIP result placeholder (no query issued, excluded from scoring)."""
    m = {"id": tc["id"], "eval_result": "SKIP", "fail_reason": reason, "notes": [], "text": "", "prompt_tokens": 0,
         "cached_tokens": None, **NO_METRICS}
    m.update(_replay_fields(tc))
    if tc.get("fixture") is None:  # a generated case knows its size: the report bands the SKIP by it, not at 0
        for key in ("prompt_tokens_counted", "prompt_tokens_est"):
            if tc.get(key) is not None:
                m[key] = tc[key]
                break
    return m


def _replay_fields(tc):
    """Extra result fields of a replay case (empty for the other suites). `own_summary` marks a request whose prompt
    would have carried the model's own compaction summary (--own-compaction): it is graded the same way, but
    comparing it with the recording compares an agent that saw a different history, so the report shows those
    requests apart. A request the run then skipped carries the mark too — what it would have been built on is still
    true of it — and the report's counts line separates the ones that ran from the ones that did not."""
    if tc.get("fixture") is None:
        return {}
    fields = {k: tc.get(k) for k in ("stream", "kind", "epoch", "turn", "recorded_prompt_tokens",
                                     "recorded_output_tokens", "recorded_tools")}
    own = tc.get("own_compaction")
    if own is not None and own.affects(tc):
        fields["own_summary"] = True
    return fields


def _thinking_flag(thinking):
    """--thinking on/off (or a bool) as the enable_thinking boolean; None stays None."""
    return None if thinking is None else thinking in (True, "on")


def _suite_payload(model_name, tc, max_tokens, reasoning_effort, thinking, temperature, seed):
    """The payload query_model sends for a case-suite case: the messages the case builds, the cap the run sends and
    the sampling options given. The token-count requests send the same body minus stream and stream_options."""
    messages = smoke.build_messages(tc)

    payload = {
        "model": model_name,
        "messages": messages,
        "stream": True,
        "stream_options": {"include_usage": True}
    }

    # Warmup caps generation: the point is to prefill the (large) prompt cache for
    # the first real test, not to wait out a full completion.
    if max_tokens is not None:
        payload["max_tokens"] = max_tokens

    if reasoning_effort is not None:
        payload["reasoning_effort"] = reasoning_effort

    if thinking is not None:
        payload["chat_template_kwargs"] = {"enable_thinking": _thinking_flag(thinking)}

    # Sampling temperature: sent only when given (--temperature), else the server's default applies.
    if temperature is not None:
        payload["temperature"] = temperature

    if seed is not None:
        payload["seed"] = seed

    # A depth cold case on llama.cpp (which ignores cache_salt) carries cache_prompt False from _case_for_send, so
    # the request computes its whole prompt; _count_payload pops it, so the count bodies stay as recorded.
    if "cache_prompt" in tc:
        payload["cache_prompt"] = tc["cache_prompt"]

    if "tools" in tc:
        payload["tools"] = tc["tools"]

    return payload


def query_model(endpoint_url, model_name, tc, max_tokens=None, reasoning_effort=None, state=None, temperature=None,
                prompt_progress=False, thinking=None, seed=None, save_reasoning=False, cache_salt=None,
                clone_marker=True):
    """prompt_progress: ask the server for prefill progress on streaming requests: True adds return_progress to the
    body, "header" sends the Kapitsa opt-in header instead, "snapshot" (MTPLX) sends x-mtplx-request-id and polls the
    snapshot endpoint meanwhile. A caller that passes no cap gets the case's own `max_tokens`, which is how the depth
    suite caps an answer that is one code; the warmup still passes its own 256.

    `cache_salt` (a Splash run's isolation string) goes into the payload when given; `clone_marker` False leaves a
    --parallel clone case's first-line marker out, for a target that isolates by salt instead."""
    if max_tokens is None:
        max_tokens = tc.get("max_tokens")
    if tc.get("fixture") is not None:
        # Replay case: the recorded request, built now and dropped when this call returns.
        payload = replay_cases.build_payload(tc, model_name, reasoning_effort=reasoning_effort, temperature=temperature,
                                             thinking=_thinking_flag(thinking), seed=seed, clone_marker=clone_marker)
        if max_tokens is not None:  # only the --warmup-first-test warmup caps a replay request
            payload["max_tokens"] = max_tokens
    else:
        payload = _suite_payload(model_name, tc, max_tokens, reasoning_effort, thinking, temperature, seed)
    if cache_salt:
        payload["cache_salt"] = cache_salt
    return send_progress(endpoint_url, payload, tc, state, prompt_progress, save_reasoning=save_reasoning)


# ---------------------------------------------------------------------------
# Main entry
# ---------------------------------------------------------------------------

def _hard_exit(signum, frame):
    """The second Ctrl+C: leave at once (the state file is complete up to the last finished case)."""
    try:
        sys.stdout.flush()
        sys.stderr.write("\nsecond interrupt: exiting now\n")
        sys.stderr.flush()
    finally:
        os._exit(130)


@contextlib.contextmanager
def _interrupt_guard():
    """First Ctrl+C: KeyboardInterrupt in the main thread (aborts the request in flight: its connection is closed on the
    way out); from then on a second Ctrl+C exits immediately."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    previous = signal.getsignal(signal.SIGINT)

    def first(signum, frame):
        signal.signal(signal.SIGINT, _hard_exit)
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, first)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)


def _resume_plan(path, mode, replay, targets, test_cases, force_done=False, resend_skipped=False):
    """Checks of --resume against the live target, before anything is sent. {"path", "loaded": {id: metrics} of the
    graded results of the selection, "todo": ids still to send (no result, or an error)}. A UserError when the run
    cannot continue: several targets, another model, suite or fixture. Differences in server, commit or context
    size are one warning line each on stderr. `resend_skipped` (--resend-skipped) puts the stored SKIP results into
    `todo` as well, whatever else was kept; a `force_done` plan then holds only those. The plan carries the state's
    recorded `cache_salt` (None when the run sent none), so a resumed run continues on the cache its own salt built."""
    header, results, resumes = state_mod.load_resume(path)
    if len(targets) != 1:
        raise UserError("--resume continues one model: the selection resolved to %d (check --endpoint / --model)"
                        % len(targets))
    target = targets[0]
    if target["name"] != header["model"]:
        raise UserError("--resume: %s was run on model %s, the server now offers %s"
                        % (path, header["model"], target["name"]))
    if not same_suite(header.get("suite") or mode, mode):
        raise UserError("--resume: %s is suite %s, this run is %s" % (path, header.get("suite"), mode))
    sha = (header.get("fixture") or {}).get("sha256")
    if replay is not None and sha:
        now = state_mod.file_sha256(replay["fixture"])
        if now != sha:
            raise UserError("--resume: the fixture changed since %s was started (sha256 %s, now %s)"
                            % (path, sha[:8], now[:8]))
    last = resumes[-1] if resumes else header  # the most recent invocation that wrote to the file
    old_server, new_server = last.get("server") or {}, target.get("backend_info") or {}
    for k in ("kind", "version", "build"):
        if old_server.get(k) != new_server.get(k):
            report.warn("--resume: server %s differs: %s before, %s now" % (k, old_server.get(k), new_server.get(k)))
    commit = git_commit()
    if last.get("git_commit") != commit:
        report.warn("--resume: git commit differs: %s before, %s now" % (last.get("git_commit"), commit))
    if header.get("n_ctx") != target.get("n_ctx"):
        report.warn("--resume: n_ctx differs: %s before, %s now" % (header.get("n_ctx"), target.get("n_ctx")))
    if header.get("backend") != target["backend"]:
        report.warn("--resume: endpoint differs: %s before, %s now" % (header.get("backend"), target["backend"]))
    ids = {tc["id"] for tc in test_cases}
    skipped = ({i for i, m in results.items() if i in ids and m.get("eval_result") == "SKIP"}
               if resend_skipped else set())
    if force_done:
        loaded = {i: m for i, m in results.items() if i in ids and i not in skipped}
        todo = set(skipped)
    else:
        loaded = {i: m for i, m in results.items() if i in ids and "error" not in m and i not in skipped}
        todo = {tc["id"] for tc in test_cases if tc["id"] not in loaded}
        if replay is not None and replay.get("own_compaction") and test_cases:
            # the requests an errored compaction halted are sent with it: it is decided again, and so are they
            halted = _own_compaction(replay, test_cases[0]["fixture"], test_cases).halted_by(loaded, todo)
            todo |= halted
            loaded = {i: m for i, m in loaded.items() if i not in halted}
            results = {i: m for i, m in results.items() if i not in halted}  # a halted compaction is decided anew too
    resent = " (%d re-sent SKIP)" % len(skipped) if skipped else ""
    print("resuming %s: %d of %d cases done, %d to run%s"
          % (report.rel_path(path), len(loaded), len(test_cases), len(todo), resent), file=sys.stderr, flush=True)
    return {"path": path, "loaded": loaded, "todo": todo, "stored": results,
            "cache_salt": (header.get("request") or {}).get("cache_salt")}  # a resumed run continues on it


def _match_manifest_target(entry, pool):
    """Find and remove the discovered target matching a manifest entry (prefer exact backend+model, else model)."""
    for pred in (lambda t: t["backend"] == entry.get("backend") and t["name"] == entry["model"],
                 lambda t: t["name"] == entry["model"]):
        for i, t in enumerate(pool):
            if pred(t):
                return pool.pop(i)
    return None


def _manifest_resume_plan(mf_path, mode, replay, targets, test_cases, resend_skipped=False):
    """Match a run manifest's entries (one per model and pass) against discovered targets and build per-entry resume
    plans: `(entry index, target, pass index or None, state path, plan)`. The passes of a model share its target.
    A missing file is normal for a `pending` entry; for any other status it is one warning, and a `done` entry is
    then skipped (a finished pass is never sent again) while an unfinished one starts over."""
    mf_data = manifest.load_manifest(mf_path)
    pool = list(targets)
    served = {}
    matched, unserved, skipped = [], 0, 0
    for idx, entry in enumerate(mf_data["targets"]):
        group = manifest.entry_group(entry)
        if group not in served:
            served[group] = _match_manifest_target(entry, pool)
            if served[group] is None:
                report.warn("--resume: target %s (%s) is no longer served; skipping"
                            % (entry["model"], entry.get("backend") or "?"))
        target = served[group]
        if target is None:
            unserved += 1
            continue
        sp = manifest.target_state_path(mf_path, entry)
        status = entry.get("status")
        pass_index = manifest.entry_pass(entry)
        plan = None
        if status == "pending":
            pass
        elif os.path.isfile(sp):
            plan = _resume_plan(sp, mode, replay, [target], test_cases, force_done=status == "done",
                                resend_skipped=resend_skipped)
        else:
            what = "%s%s" % (entry["model"], " pass %d" % pass_index if pass_index else "")
            if status == "done":
                report.warn("--resume: state file %s of %s is missing (status done); skipping it; resume a moved "
                            "file by its own path" % (report.rel_path(sp), what))
                skipped += 1
                continue
            report.warn("--resume: state file %s of %s is missing (status %s); sending it again from the start"
                        % (report.rel_path(sp), what, status))
        matched.append((idx, target, pass_index, sp, plan))
    if not matched:
        if skipped:
            raise UserError("--resume: no state file of %s is left" % mf_path)
        raise UserError("--resume: none of the recorded targets in %s are served" % mf_path)
    return mf_data, matched


def _plan_state_path(states_dir, state_file, run_started, mode, target, taken, n_targets,
                     request_settings, preset, run_note, replay, own_compaction, parallel_cfg,
                     pass_index=None, seed=None):
    """Compute the state file path for one (model, pass) target, avoiding collisions with `taken`."""
    if state_file:
        return _case_state_path(state_file, target["name"], taken, n_targets=n_targets, repeat_index=pass_index)
    pass_request = dict(request_settings, seed=seed)
    cand = state_mod.default_path(
        states_dir, target.get("backend_info"), target["name"], mode,
        when=run_started, request=pass_request, dev=target.get("device"),
        preset=preset, note=run_note, model_info=target.get("model_info"),
        repeat_index=pass_index, fixture=replay["fixture"] if replay else None,
        own_compaction=bool(own_compaction), parallel=parallel_cfg)
    if cand not in taken:
        return cand
    stem, ext = os.path.splitext(cand)
    n = 2
    while "%s-%d%s" % (stem, n, ext) in taken or os.path.exists("%s-%d%s" % (stem, n, ext)):
        n += 1
    return "%s-%d%s" % (stem, n, ext)


def _case_state_path(path, model, taken, n_targets=1, repeat_index=None):
    """Explicit `--state-file` path for one (model, repeat pass): appends `_<model>` when several models run,
    `_r<pass>` when `--repeat >= 2`, and `-2`, `-3` ... on collisions."""
    if n_targets == 1 and repeat_index is None:
        return path
    stem, ext = os.path.splitext(path)
    base = "%s_%s" % (stem, state_mod.slug(model)) if n_targets > 1 else stem
    if repeat_index is not None:
        base = "%s_r%d" % (base, repeat_index)
    out, n = base + (ext or ".jsonl"), 1
    while out in taken:
        n += 1
        out = "%s-%d%s" % (base, n, ext or ".jsonl")
    return out


def _grade(tc, metrics):
    """Give a finished request its verdict (a failed one keeps its error as the reason) and flag a server pause."""
    if "error" in metrics:
        metrics.update(NO_METRICS, eval_result="FAIL", fail_reason=metrics["error"],
                       notes=[grading.make_note("error", str(metrics["error"]))])
    elif tc.get("fixture") is not None:
        metrics["eval_result"], metrics["fail_reason"] = grading.grade(tc, metrics)
    else:
        smoke.grade_into(tc, metrics, metrics["text"])
    paused = perf.server_paused_ms(metrics)  # the server froze mid-request: flagged, not a verdict
    if paused is not None:
        metrics["server_paused_ms"] = round(paused)


def _warm_up(ctx, t, cache_salt=None):
    """Warm the model up (weights loaded) with a small generic case, not the first real one, so that case does not come
    back as a spurious ~100% cache hit with no cold prefill speed; --warmup-first-test warms with the first case. Returns
    whether the server reports token counts, or None when the warmup failed (one warning line; the first real result
    decides). The warmup carries the first pass's cache_salt, so --warmup-first-test primes that pass's cache (not a
    clone's, nor a later --repeat pass's)."""
    if ctx.resume and not ctx.resume["todo"]:
        warmup_tc = None  # nothing to send
    elif ctx.warmup_first_test:
        warmup_tc = ctx.test_cases[0]
    else:
        warmup_tc = get_warmup_case() or ctx.test_cases[0]
    if warmup_tc is None:
        return any(m.get("prompt_tokens") for m in ctx.resume["loaded"].values())
    ctx.spinner.start(f"{Clr.YEL}⚡ WARMUP{Clr.RST} | {Clr.WHT}{t['backend']}{Clr.RST} :: {Clr.DIM}{t['name']}{Clr.RST}")
    try:
        res = post_with_fallback(t, lambda url: query_model(
            url, t["name"], warmup_tc, max_tokens=256, reasoning_effort=ctx.reasoning_effort,
            temperature=ctx.temperature, thinking=ctx.thinking, seed=ctx.seed, cache_salt=cache_salt,
            clone_marker=not transport.sends_salt(t)))
    finally:
        ctx.spinner.stop()
    if res.get("error"):
        report.warn("warmup of %s failed (%s); the table columns follow the first real result" % (t["name"], res["error"]))
        return None
    return res.get("prompt_tokens", 0) > 0


def _open_state(ctx, tr):
    """The state writer of a target (None: nothing is saved, or a resumed file is already complete) and its path."""
    target = tr.target
    pass_request = dict(ctx.request_settings, seed=tr.seed)
    if target.get("cache_salt"):  # a salted run records the salt it sent (a random string, not a secret)
        pass_request["cache_salt"] = target["cache_salt"]
    hdr = state_mod.make_header(
        ctx.mode, target, request=pass_request, fixture_path=ctx.replay["fixture"] if ctx.replay else None,
        argv=ctx.cmdline, selection=ctx.selection, preset=ctx.preset, note=ctx.run_note,
        reference=ctx.reference.info() if ctx.reference else None,
        repeat=target.get("repeat"), cache_warm_start=bool(target.get("cache_warm_start")),
        parallel=ctx.parallel_cfg, run=ctx.manifest_run,
        started_at=ctx.run_started.astimezone(timezone.utc).isoformat(timespec="seconds"))
    target["suite"] = ctx.mode
    target["header"] = hdr
    if ctx.resume:
        if not ctx.resume["todo"]:
            return None, ctx.resume["path"]
        writer = state_mod.StateWriter(ctx.resume["path"])
        writer.write(state_mod.resume_record(target, ctx.cmdline, ctx.run_note))
        return writer, ctx.resume["path"]
    if not ctx.save_state:
        return None, None
    planned = ctx.planned_paths.get(target["key"])
    path = planned or _plan_state_path(
        ctx.states_dir, ctx.state_file, ctx.run_started, ctx.mode, target, ctx.state_paths, ctx.n_targets,
        ctx.request_settings, ctx.preset, ctx.run_note, ctx.replay, ctx.own_compaction, ctx.parallel_cfg,
        pass_index=tr.pass_index, seed=tr.seed)
    writer = state_mod.StateWriter(path)
    writer.write(hdr)
    return writer, path


def _send_case(ctx, target, tc, label, live, prog, hist, seed=None):
    """Send one request (retrying transient failures) behind the live spinner; returns its metrics. `live`: the dict the
    spinner reads and query_model writes."""
    spinner, policy = ctx.spinner, ctx.progress_policy
    label, formatter = ctx.out.live(tc, label, prog)

    def start_spinner():
        if not policy.sends(target) and live.get("pp_expected"):
            live.pop("pp_expected")  # progress fell back off (HTTP 400): show the estimate
            live.update(prefill_estimate(tc, hist))
        spinner.start(label, state=live, formatter=formatter)

    start_spinner()
    try:
        return query_with_retry(
            lambda: send_with_progress_fallback(
                lambda with_progress: post_with_fallback(target, lambda url: query_model(
                    url, target["name"], tc, reasoning_effort=ctx.reasoning_effort,
                    temperature=ctx.temperature, state=live, prompt_progress=with_progress,
                    thinking=ctx.thinking, seed=seed, save_reasoning=ctx.save_reasoning,
                    max_tokens=ctx.request_settings.get("max_tokens"), cache_salt=_case_salt(target, tc),
                    clone_marker=not transport.sends_salt(target))),
                policy, target, spinner, start_spinner),
            target["url"], spinner, start_spinner)
    finally:
        spinner.stop()


def _warn_about_baseline_and_reference(ctx, tr):
    """Judge the baseline against the reference, and warn about mismatched runs and noise floors; returns the
    reference's run for this model (or None)."""
    target = tr.target
    key = target["key"]
    warned_floor = set()
    if tr.base_run:
        if ctx.reference:  # the baseline is judged against the reference too
            bh = tr.base_run.header
            base_ref = ctx.reference.run_for(bh.get("backend"), bh.get("model"))
            tr.base_run.results = ctx.reference.judge_all(tr.base_run.results, bh.get("backend"), bh.get("model"))
            base_name = reference_mod.baseline_name(tr.base_run)
            tr.base_run.warnings = reference_mod.judging_warnings(base_ref, bh, ctx.reference.match, ctx.noise_floor,
                                                                  run_name=base_name)
            warn_judging(tr.base_run.warnings, warned_floor)
        ctx.base_runs[key] = tr.base_run
    ref_run = ctx.reference.run_for(target["backend"], target["name"]) if ctx.reference else None
    if ref_run is not None:
        th = target.get("header") or {}
        run_name = None if ctx.n_targets == 1 else reference_mod.run_label(th)
        target["warnings"] = reference_mod.judging_warnings(ref_run, th, ctx.reference.match, ctx.noise_floor,
                                                            run_name=run_name)
        warn_judging(target["warnings"], warned_floor)
    return ref_run


def _start_target(ctx, tr):
    """Open the model's state file and, unless its columns wait for a first result, its live table; returns
    `(results, deferred, ref_run)`."""
    target, out = tr.target, ctx.out
    key = target["key"]
    results = ctx.raw_results[key] = {}
    ctx.targets.append(target)
    warm = tr.warm
    loaded = ctx.resume["loaded"] if ctx.resume else {}
    if warm is None and loaded:  # a resumed run: its loaded results say
        warm = any(m.get("prompt_tokens") for m in loaded.values())
    tr.has_stats = bool(warm)
    deferred = warm is None and out.layout_needs_stats  # the columns wait for the first real result
    tr.writer, tr.path = _open_state(ctx, tr)
    tr.target["state_writer"] = tr.writer
    tr.target["state_path"] = tr.path
    tr.target["noise_floor"] = ctx.noise_floor
    if tr.path and tr.path not in ctx.state_paths:
        ctx.state_paths.append(tr.path)
    tr.base_run = ctx.baseline.run_for(target, ctx.infos[key]) if ctx.baseline else None
    ref_run = _warn_about_baseline_and_reference(ctx, tr)
    _probe_count_route(ctx, target)  # the depth route line goes above the table, never inside it
    if not deferred:
        out.target_start(target, tr.has_stats, ctx.test_cases, tr.base_run)
        tr.started = True
    return results, deferred, ref_run


def _own_cases(ctx):
    """(the cases this (model, pass) runs, its --own-compaction overlay or None). The overlay is built here and held by
    this run's own copies of the selection's cases. It is not on the run context, and nothing of another target's run
    is in it: the summary an overlay carries is the answer this run wrote, and the next model or the next pass must
    answer the compaction itself. The cases are shallow copies, so the selection the other targets run is untouched."""
    if ctx.own_compaction is None:
        return ctx.test_cases, None
    own = ctx.own_compaction.new_run(stored=ctx.resume["stored"] if ctx.resume else None)
    return replay_cases.with_own_overlay(ctx.test_cases, own), own


def _case_metrics(ctx, tr, tc, idx, hist, prog, results, own=None):
    """Send one case (or skip it) and grade the answer. `own` is this run's --own-compaction overlay, or None: a
    compaction's answer becomes the summary of the requests that follow it, and a request that would run on a
    summary that never came is skipped."""
    target = tr.target
    tc = _case_for_send(ctx, target, tc)  # a depth case is sent as a copy carrying the run's clock and count
    skip = replay_cases.skip_reason(tc, target, ctx.max_context, thinking=ctx.thinking)
    if skip is None and own is not None:
        skip = own.skip_reason(tc)  # its summary is gone: this request would run on history the model never wrote
    if skip:
        return _skip_metrics(tc, skip)
    live = live_state(tc, hist, ctx.progress_policy, target)
    prog["done"] = len(results)
    total = len(ctx.test_cases)
    metrics = _send_case(ctx, target, tc, f"[{idx:02d}/{total:02d}] {tc['id']}...", live, prog, hist,
                         seed=tr.seed)
    metrics["id"] = tc["id"]
    metrics.update(_replay_fields(tc))
    return _grade_sent(tc, metrics, hist)


def _grade_sent(tc, metrics, hist):
    """Grade a sent request and add what the report needs from the run so far; shared by the sequential and the
    parallel path."""
    _grade(tc, metrics)
    depth_cases.flag_warm_prefill(tc, metrics)  # a warm prefix is a bad prefill measurement: the reason says so
    depth_cases.flag_cold_probe(tc, metrics)  # a probe the server did not serve from cache is not a cached figure
    if tc.get("prompt_tokens_counted") is not None:  # the exact count the fit test used: stored with the result
        metrics["prompt_tokens_counted"] = tc["prompt_tokens_counted"]
    prev = None if tc.get("kind") == "compaction" else hist.get("last", {}).get((tc.get("stream"), tc.get("epoch")))
    if prev:  # new tokens are estimated from it when the server reports no cache (results.new_tokens)
        metrics["prev_prompt_tokens"] = prev
    return metrics


def _record_case(ctx, tr, tc, metrics, results, hist, prog, ref_run, deferred, own=None):
    """Keep one case's result in order, write it to the state file, judge it against the reference, and show it."""
    target, out = tr.target, ctx.out
    if own is not None:  # a compaction's answer becomes the summary of the requests that follow it, and a
        # compaction that never got sent (its prompt did not fit the server's context, see skip_reason) halts them
        # too: without that the run would go on with the recorded summary, mark those requests `own_summary`
        # anyway, and report a mode that never ran as one that came out even with the recording.
        comp = own.after_case(tc, metrics)
        if comp is not None and comp["halt"]:
            report.warn(own.halt_note(comp))
    results[tc["id"]] = metrics
    if ctx.resume:  # fixture order, whatever was loaded and what is new
        order = {c["id"]: i for i, c in enumerate(ctx.test_cases)}
        done = sorted(results.items(), key=lambda kv: order[kv[0]])
        results.clear()
        results.update(done)
    if tr.writer:
        tr.writer.write(state_mod.result_record(metrics))  # the normal verdict is stored: a reference is a view
    if ref_run:
        metrics.update(
            reference_mod.judge(metrics, ref_run.results.get(tc["id"]), ctx.reference.match, ref_run.label,
                                vocab=ctx.reference.vocab))
    prog["done"], prog["t_last"] = len(results), time.time()
    note_finished(tc, metrics, hist)
    if metrics.get("prompt_tokens"):
        cached = metrics.get("cached_tokens")
        prog["cache"] = (100.0 * cached / metrics["prompt_tokens"]) if cached is not None else None
    if deferred and not tr.started and (metrics.get("eval_result") != "SKIP" and not metrics.get("error")):
        tr.has_stats = (metrics.get("prompt_tokens") or 0) > 0
        out.target_start(target, tr.has_stats, ctx.test_cases, tr.base_run)
        tr.started = True
        for shown in list(results.values())[:-1]:  # skipped or failed cases before it
            out.case_done(target, shown, tr.has_stats)
    if not deferred or tr.started:
        out.case_done(target, metrics, tr.has_stats)


def _send_case_parallel(ctx, target, tc, seed=None):
    """Send one case in parallel load mode (no per-request spinner, short-backoff retry on HTTP 429/503)."""
    return query_with_retry(
        lambda: send_with_progress_fallback(
            lambda with_progress: post_with_fallback(target, lambda url: query_model(
                url, target["name"], tc, reasoning_effort=ctx.reasoning_effort,
                temperature=ctx.temperature, state={}, prompt_progress=with_progress,
                thinking=ctx.thinking, seed=seed, save_reasoning=ctx.save_reasoning,
                max_tokens=ctx.request_settings.get("max_tokens"), cache_salt=_case_salt(target, tc),
                clone_marker=not transport.sends_salt(target))),
            ctx.progress_policy, target),
        target["url"], load_mode=True)


def _run_target_parallel(ctx, tr, results, hist, prog, ref_run, deferred, own):
    """Run all streams of one target concurrently under --parallel N behind one summary spinner line."""
    target = tr.target
    total = len(ctx.test_cases)
    live_sum = {"in_flight": 0, "done": len(results), "tps": 0.0}
    stop = threading.Event()  # set by the first Ctrl+C: the line says so while the workers still in flight are awaited

    def fmt_live(_label, s):
        if stop.is_set():
            return "Ctrl+C: stopping, waiting up to %.0fs for %d in flight · Ctrl+C again exits now" % (
                parallel_mod.STOP_JOIN_S, s["in_flight"])
        return "%d in flight · %d/%d done · %.0f tok/s total" % (s["in_flight"], s["done"], total, s["tps"])

    def on_progress(in_flight, done, tps):
        live_sum.update(in_flight=in_flight, done=done, tps=tps)

    def run_case(tc, _in_flight):
        tc = _case_for_send(ctx, target, tc)
        skip = replay_cases.skip_reason(tc, target, ctx.max_context, thinking=ctx.thinking)
        if skip is None and own is not None:
            skip = own.skip_reason(tc)
        if skip:
            return _skip_metrics(tc, skip)
        metrics = _send_case_parallel(ctx, target, tc, seed=tr.seed)
        metrics["id"] = tc["id"]
        metrics.update(_replay_fields(tc))
        return _grade_sent(tc, metrics, hist)

    def on_done(tc, metrics):
        with ctx.spinner.hold():  # the spinner keeps running between rows: clear its line before the row is printed
            _record_case(ctx, tr, tc, metrics, results, hist, prog, ref_run, deferred, own)

    ctx.spinner.start("parallel", state=live_sum, formatter=fmt_live)
    try:
        completed = set(ctx.resume["loaded"].keys()) if ctx.resume else set()
        parallel_mod.run_streams(
            ctx.parallel_streams, ctx.parallel_cfg["n"], run_case=run_case, on_done=on_done,
            completed=completed, stop_event=stop, on_progress=on_progress,
            offset_ms=parallel_mod.resume_offset_ms(ctx.resume["loaded"]) if ctx.resume else 0)
    finally:
        ctx.spinner.stop()


def _send_stop(tc, metrics, thinking):
    """(suite, reason) when a finished case means the cases left of the run are not sent, else (None, None): a depth
    answer cut in thinking with thinking off (depth_cases.thinking_stop), or images the server refused as unsupported
    (vision_cases.refusal_stop). Sequential runs only: the case suites take no --parallel."""
    for suite, reason in ((depth_cases.SUITE, depth_cases.thinking_stop(tc, metrics, thinking)),
                          (vision_cases.VISION_SUITE, vision_cases.refusal_stop(tc, metrics))):
        if reason:
            return suite, reason
    return None, None


def _warn_thinking_ignored(ctx, target, results):
    """One line when `--thinking off` was sent and answers carry reasoning anyway (the server or its chat template
    ignores the switch). Depth has its own stop for this (`depth_cases.thinking_stop`)."""
    if ctx.thinking not in (False, "off") or ctx.mode == depth_cases.SUITE:
        return
    ran = [r for r in results.values() if r.get("eval_result") != "SKIP"]
    n = R.reasoning_count(ran)
    if n:
        report.warn("--thinking off was sent (enable_thinking false), but %d of %d answers carry reasoning: the server "
                    "or its chat template ignores the switch (%s)" % (n, len(ran), target["name"]))


def _run_target(ctx, tr, rules=None):
    """Run every case on one model: state file, the live table row by row, then its tables and end record. With
    `rules`, returns its gate block for `print_gate_blocks`, so the run shows it after the final output."""
    target, out = tr.target, ctx.out
    results, deferred, ref_run = _start_target(ctx, tr)

    prog = {"done": len(ctx.resume["loaded"]) if ctx.resume else 0, "total": len(ctx.test_cases), "t0": time.time(),
            "t_last": time.time(), "cache": None, "n_ctx": target.get("n_ctx")}
    hist = {"tps": [], "prev": {}, "last": {}}  # for the prefill estimate of the live line
    cases, own = _own_cases(ctx)
    if ctx.resume:  # the loaded results are done: shown, and they feed the prefill estimate
        for tc in cases:
            m = ctx.resume["loaded"].get(tc["id"])
            if m is not None:
                results[tc["id"]] = m
                note_finished(tc, m, hist)
                out.case_loaded(target, m, tr.has_stats)
    stop = suite = None  # why nothing more is sent (_send_stop): the cases left become SKIPs saying so
    if ctx.parallel_streams is not None:
        _run_target_parallel(ctx, tr, results, hist, prog, ref_run, deferred, own)
    else:
        for idx, tc in enumerate(cases, 1):
            if ctx.resume and tc["id"] not in ctx.resume["todo"]:
                continue
            metrics = _skip_metrics(tc, stop) if stop else _case_metrics(ctx, tr, tc, idx, hist, prog, results, own)
            _record_case(ctx, tr, tc, metrics, results, hist, prog, ref_run, deferred, own)
            if stop is None:
                suite, stop = _send_stop(tc, metrics, ctx.thinking)

    if deferred and not tr.started:  # no case produced a result: plain columns
        out.target_start(target, False, ctx.test_cases, tr.base_run)
        tr.started = True
        for shown in results.values():
            out.case_done(target, shown, False)
    context_checks.attach_recorded(target, ctx.test_cases[0].get("fixture") if ctx.test_cases else None, results)
    gate_block = finish_target(out, target, ctx.targets, ctx.raw_results, tr.base_run, tr.has_stats, ctx.mdcat,
                               rules=rules, no_baseline=ctx.no_baseline)
    if stop:  # after the tables: a line between two live rows would break the case table
        report.warn("%s: %s" % (suite, stop.replace("not sent: ", "the cases left are not sent: ", 1)))
    _warn_thinking_ignored(ctx, target, results)
    if tr.writer:  # a complete resumed file has no writer: it stays as it is
        tr.writer.write(state_mod.end_record(results))
        tr.writer.close()
    return gate_block


def _select_cases(mode, target_test_ids, replay, out, warm=False, tier="base"):
    """(test cases, one-line summary of a replay selection or None, the run's fixture or None) of the run; a UserError
    for an empty or unknown one. `tier` is the run's depth tier (bench/presets.depth_tier)."""
    if replay is None:
        try:
            return select_cases(target_test_ids, suite=mode, warm=warm, tier=tier), None, None
        except ValueError as missing:
            raise UserError("test ID(s) not found: %s" % missing)
    try:
        fixture = replay_cases.load_fixture(replay["fixture"], suite=mode)
    except (OSError, ValueError) as e:
        raise UserError("cannot read fixture %s: %s" % (replay["fixture"], getattr(e, "strerror", None) or e))
    selected = replay_cases.select_entries(
        fixture, max_context=replay.get("max_context"), no_subagents=replay.get("no_subagents", False),
        turns=replay.get("turns"))
    summary = replay_cases.summary_line(selected)
    if report.current_format() != "markdown":  # markdown: the `## Run` section carries it
        report.info(f"{Clr.DIM}{mode} selection: {summary}{Clr.RST}")
    test_cases = [replay_cases.make_case(fixture, p, e) for p, e in selected]
    out.set_fixture(fixture)
    if not test_cases:
        raise UserError("the selection is empty (check --max-context, --turns and --no-subagents)")
    return test_cases, summary, fixture


def _own_compaction(replay, fixture, test_cases):
    """The `--own-compaction` plan of a run, or None without the flag: an overlay of the selection built once, here,
    before any request is sent (`_resume_plan` builds a throwaway one to find the rows a compaction halted), so a
    selection that cannot use the mode, or a fixture whose summary is not in the pool verbatim, is an error before
    a server is contacted. It is never the overlay a request is built on: `_own_cases` builds one per (model, pass),
    because an overlay holds the summaries of the run that wrote them."""
    return replay_cases.OwnCompaction(fixture, test_cases,
                                      name=replay_cases.fixture_stem(replay["fixture"]))


def _fixture_vocab(replay, suite=None):
    """The tool vocabulary of the run's fixture (its checks sidecar), for --reference target matching; None for
    the built-in one (no replay, or no sidecar)."""
    if not replay or not replay.get("fixture"):
        return None
    return vocabulary.Vocabulary.from_checks(replay_cases.load_checks(replay["fixture"], suite))


def _load_floor(noise_floor_path, reference_path, mode, fixture_sha, replay):
    """The noise floor --noise-floor names (None without the flag), checked against the run."""
    if not noise_floor_path:
        return None
    if not reference_path:
        raise UserError("--noise-floor needs --reference")
    # this run is an own run when it asked for the mode: `_own_compaction` raises before any request is sent on
    # a selection the mode cannot use, so the flag is the condition the run will carry in its header.
    return noise.load_floor(noise_floor_path, mode, fixture_sha, own=bool(replay and replay.get("own_compaction")))


def _discover_targets(endpoints, model_filters, spinner, first_model, server_version):
    """The models to run, probed on the endpoints, with the server version override applied."""
    chatter = _chatter()
    with chatter:
        targets = discover_and_report(endpoints or resolve_endpoints(None), model_filters, spinner=spinner,
                                      first_model=first_model)
    if not targets:
        if chatter.text:
            print(chatter.text, file=sys.stderr, end="")
        raise UserError("no models to benchmark: check --endpoint / --model and that the servers are up")
    for t in targets:
        t["backend_info"] = backend.apply_version_override(t.get("backend_info"), server_version)
    return targets


def _replay_selection(replay, own_compaction, mode, tier):
    """The selection a run records in its header: a depth run of the 1m tier records its tier, so the leaderboard
    groups the tiers apart and a base depth run keeps recording what it records today (None); a replay run records
    its replay selection; any other run None."""
    if mode == depth_cases.SUITE and tier != "base":
        return {"max_context": None, "no_subagents": False, "turns": None, "depth_tier": tier}
    if replay is None:
        return None
    selection = {"max_context": replay.get("max_context"), "no_subagents": replay.get("no_subagents", False),
                 "turns": list(replay["turns"]) if replay.get("turns") else None}
    if own_compaction is not None:  # an own-compaction run is another condition than a teacher-forced one
        selection["own_compaction"] = True
    return selection


def _pass_key(target, pass_idx, repeat):
    """The key of one pass of a target: its own with a single pass, else `<key>#r<pass>`."""
    return target["key"] if repeat <= 1 else "%s#r%d" % (target["key"], pass_idx)


def _pass_salt(run_salt, target, pass_idx, repeat, resumes=None, resume=None):
    """The cache_salt of one pass: the run's salt when this target isolates its cache by it (Splash), `<salt>-r<pass>`
    per pass of --repeat. A pass with a resume plan sends exactly the salt its state header recorded -- None when the
    header has none, so a state from before the field or a --cache-salt off run resumes with no salt at all; only a
    pass with no plan (a --repeat pass the manifest left unstarted) gets a fresh salt. None when the run sends no salt
    to this target (--cache-salt off, or not a salt backend)."""
    if run_salt is None or not transport.sends_salt(target):
        return None
    plan = resumes.get(_pass_key(target, pass_idx, repeat)) if resumes is not None else resume
    if plan is not None:
        return plan.get("cache_salt")
    return run_salt if repeat <= 1 else "%s-r%d" % (run_salt, pass_idx)


def _run_section_salts(infos, targets, run_salt, repeat, resumes, resume):
    """Lay the salt each target's run will send into its info, so the live Run section's Sampling line says
    "cache isolated" exactly for a salted target, as a --state re-display of the header does."""
    for t, info in zip(targets, infos):
        salt = _pass_salt(run_salt, t, 1, repeat, resumes, resume)
        if salt:
            info["request"] = dict(info["request"], cache_salt=salt)


def _case_salt(target, tc):
    """The cache_salt of one request: the pass's salt, with the clone stream's name appended for a clone case (each
    clone isolates its cache from the others'). None when the run sends no salt to this target."""
    salt = target.get("cache_salt")
    if not salt:
        return None
    return "%s-%s" % (salt, tc["stream"]) if tc.get("clone_marker") else salt


def _pass_copy(target, pass_idx, repeat, salted=False):
    """The target of one pass: with --repeat a copy keyed per pass. A salted run (--cache-salt on, Splash) starts
    every pass cold: its salt isolates it from the cache the previous pass built, so no pass is a warm start."""
    if repeat <= 1:
        return target
    return dict(
        target,
        key=_pass_key(target, pass_idx, repeat),
        base_key=target["key"],
        repeat={"index": pass_idx, "of": repeat},
        cache_warm_start=pass_idx > 1 and not salted,
    )


def _pass_target(ctx, target, pass_idx, repeat, cache_salt=None):
    """The target of one pass, whose info is registered in ctx and which carries the pass's cache_salt (None when the
    run sends no salt to it)."""
    pass_target = _pass_copy(target, pass_idx, repeat, salted=cache_salt is not None)
    pass_target["cache_salt"] = cache_salt
    if pass_target is target:
        return target
    ctx.infos[pass_target["key"]] = dict(
        ctx.infos[target["key"]],
        repeat=pass_target["repeat"],
        cache_warm_start=pass_target["cache_warm_start"],
    )
    return pass_target


def _run_targets(ctx, targets, rules, progress):
    """Every pass of every target, in order; progress.tr is the model in flight, progress.gate_blocks collects the
    gate blocks of the finished ones."""
    repeat, seed = ctx.repeat, ctx.seed
    for target in targets:
        # a resumed manifest names the passes it still has; a pass it left out is finished or gone
        passes = [k for k in range(1, repeat + 1)
                  if ctx.target_resumes is None or _pass_key(target, k, repeat) in ctx.target_resumes]
        if not passes:
            continue
        first = passes[0]
        if ctx.target_resumes is not None:  # warm up for the first pass with something to send, else the first
            plans = {k: ctx.target_resumes[_pass_key(target, k, repeat)] for k in passes}
            first = next((k for k in passes if plans[k] is None or plans[k]["todo"]), first)
            ctx.resume = plans[first]
        # the warmup carries the first pass's salt
        first_salt = _pass_salt(ctx.cache_salt, target, first, repeat, ctx.target_resumes, ctx.resume)
        progress.target = _pass_copy(target, first, repeat, salted=first_salt is not None)
        warm = _warm_up(ctx, target, cache_salt=first_salt)
        for pass_idx in passes:
            if ctx.target_resumes is not None:
                ctx.resume = ctx.target_resumes[_pass_key(target, pass_idx, repeat)]
            pass_target = _pass_target(ctx, target, pass_idx, repeat,
                                       cache_salt=_pass_salt(ctx.cache_salt, target, pass_idx, repeat,
                                                             ctx.target_resumes, ctx.resume))
            progress.target = pass_target
            mf_idx = ctx.manifest_indices.get(pass_target["key"])
            if mf_idx is not None and ctx.manifest_data["targets"][mf_idx].get("status") != "done":
                manifest.update_status(ctx.manifest_path, ctx.manifest_data, mf_idx, "running")
            pass_seed = (seed + pass_idx - 1) if seed is not None else None
            progress.tr = SimpleNamespace(
                target=pass_target, writer=None, path=None, base_run=None, has_stats=False, started=False,
                warm=warm, pass_index=pass_idx if repeat > 1 else None, seed=pass_seed,
            )
            gate_block = _run_target(ctx, progress.tr, rules)
            if gate_block:
                progress.gate_blocks.append(gate_block)
            target["url"] = pass_target["url"]
            if warm is None and progress.tr.has_stats:
                warm = True
            progress.tr = None
            if mf_idx is not None:
                manifest.update_status(ctx.manifest_path, ctx.manifest_data, mf_idx, "done")
        progress.target = None


def _stop_run(ctx, tr, interrupted, rules, active_target=None):
    """Stop cleanly: record why in the state and manifest, then report everything that finished."""
    print(f"\n{Clr.BYEL}⚠ {interrupted}: stopping, reporting the finished cases{Clr.RST}",
          file=sys.stderr, flush=True)
    stopped_target = tr.target if tr else active_target
    if ctx.manifest_path and stopped_target is not None:
        mf_idx = ctx.manifest_indices.get(stopped_target["key"])
        if mf_idx is not None:
            status = "interrupted" if interrupted == "Ctrl+C" else "failed"
            manifest.update_status(ctx.manifest_path, ctx.manifest_data, mf_idx, status)
    if not tr:
        return
    key = tr.target["key"]
    try:
        if tr.writer:
            tr.writer.write(state_mod.end_record(ctx.raw_results[key], interrupted=interrupted))
            tr.writer.close()
        if tr.started:
            context_checks.attach_recorded(
                tr.target, ctx.test_cases[0].get("fixture") if ctx.test_cases else None,
                ctx.raw_results.get(key))
            finish_target(ctx.out, tr.target, ctx.targets, ctx.raw_results, tr.base_run, tr.has_stats, ctx.mdcat,
                          rules=rules, no_baseline=ctx.no_baseline, interrupted=interrupted)
        else:  # nothing shown for it yet
            ctx.targets.remove(tr.target)
            del ctx.raw_results[key]
    except Exception:  # noqa: BLE001 reporting an interrupted run must never hide the interruption itself
        traceback.print_exc()


def _init_manifest(resume, save_state, targets, mode, replay, test_cases, states_dir, state_file, run_started,
                   cmdline, request_settings, selection, preset, run_note, own_compaction, parallel_cfg, seed, repeat,
                   resend_skipped=False):
    """Initialize manifest and resume plans. Returns `(targets, resume_plan, mf_state)`; `mf_state["repeat"]` is the
    number of passes of the run (a resumed manifest says how many it had)."""
    mf_state = {"path": None, "data": None, "run": None, "planned": {}, "indices": {}, "resumes": None,
                "repeat": repeat}
    if resume and manifest.is_manifest(resume):
        mf_data, matched = _manifest_resume_plan(resume, mode, replay, targets, test_cases, resend_skipped)
        mf_repeat = max((t.get("repeat") or {}).get("of", 1) for t in mf_data["targets"])
        keys = [_pass_key(t, p, mf_repeat) for _, t, p, _, _ in matched]
        mf_state.update(
            path=resume, data=mf_data, run=os.path.basename(resume), repeat=mf_repeat,
            planned={k: sp for k, (_, _, _, sp, _) in zip(keys, matched)},
            indices={k: idx for k, (idx, _, _, _, _) in zip(keys, matched)},
            resumes={k: plan for k, (_, _, _, _, plan) in zip(keys, matched)},
        )
        return list({id(t): t for _, t, _, _, _ in matched}.values()), None, mf_state
    if resume:
        return targets, _resume_plan(resume, mode, replay, targets, test_cases, resend_skipped=resend_skipped), mf_state
    if not save_state:
        return targets, None, mf_state
    multi = len(targets) > 1
    mf_path = manifest.manifest_path(states_dir, state_file, run_started) if multi else None
    taken, planned_list, pass_targets = [], [], []
    for t in targets:
        for k in range(1, repeat + 1):
            sp = _plan_state_path(
                states_dir, state_file, run_started, mode, t, taken, len(targets),
                request_settings, preset, run_note, replay, own_compaction, parallel_cfg,
                pass_index=k if repeat > 1 else None, seed=(seed + k - 1) if seed is not None else None)
            taken.append(sp)
            planned_list.append(sp)
            pass_targets.append(_pass_copy(t, k, repeat))
    _refuse_written_paths(planned_list, mf_path)
    if multi:
        mf_data = manifest.make_manifest(
            mode, pass_targets, planned_list, cmdline, request_settings, selection, preset,
            replay["fixture"] if replay else None,
            run_started.astimezone(timezone.utc).isoformat(timespec="seconds"), mf_path)
        manifest.write_manifest(mf_path, mf_data)
        mf_state.update(
            path=mf_path, data=mf_data, run=os.path.basename(mf_path),
            planned={t["key"]: sp for t, sp in zip(pass_targets, planned_list)},
            indices={t["key"]: i for i, t in enumerate(pass_targets)},
        )
    return targets, None, mf_state


def _refuse_written_paths(state_paths, mf_path):
    """A fresh run never writes into a state file that already holds a run, nor over a run manifest: appending a second
    run block makes the file one `--resume` refuses. Checked once every path is planned, before any request is sent."""
    for p in state_paths:
        if os.path.exists(p) and os.path.getsize(p) > 0:
            again = mf_path if mf_path and os.path.exists(mf_path) else p
            raise UserError("%s already holds a run: continue it with --resume %s, or name a new --state-file"
                            % (p, again))
    if mf_path and os.path.exists(mf_path):
        raise UserError("%s already exists: continue that run with --resume %s, or name a new --state-file"
                        % (mf_path, mf_path))


def _suite_max_tokens(mode, thinking):
    """The `max_tokens` a depth, math, reasoning, canary or vision run sends with every request, else None."""
    if mode == depth_cases.SUITE:
        return depth_cases.answer_budget(thinking)[0]
    if mode in canary_cases.CANARY_SUITES:
        return canary_cases.CANARY_ANSWER_CAP
    if mode == vision_cases.VISION_SUITE:
        return vision_cases.ANSWER_CAP
    return None


def _suite_answer_seconds(mode, thinking):
    """The seconds a generated answer may take in a `mode` run, else None. A depth answer is one code, so with
    thinking off the clock is short (depth_cases.ANSWER_SECONDS); with thinking on it is the replay reserve, because
    the model may think at length before the code. Every depth case carries prefill_seconds, so the transport counts
    this clock from the first token (bench/transport.time_budget)."""
    if mode == depth_cases.SUITE:
        return replay_cases.MAX_GEN_SECONDS if thinking in (True, "on") else depth_cases.ANSWER_SECONDS
    return None


def _count_payload(ctx, target, tc):
    """The payload a count route gets: the case-suite payload the request would carry, minus stream,
    stream_options and cache_prompt (the count runs no inference; the body stays as recorded). A salted target
    gets the `-count` salt, which keeps the real request's tokenization cold (Splash 1.7.7 keys its tokenizer cache
    by salt); a target with no salt gets none."""
    payload = _suite_payload(target["name"], tc, ctx.request_settings.get("max_tokens"),
                             ctx.reasoning_effort, ctx.thinking, ctx.temperature, ctx.seed)
    payload.pop("stream", None)
    payload.pop("stream_options", None)
    payload.pop("cache_prompt", None)  # the cold-prompt opt-out is for the real request, not the count
    salt = target.get("cache_salt")
    if salt:
        payload["cache_salt"] = "%s-count" % salt
    return payload


# The route's place in the `prompt tokens of <model>` line: the endpoint the count came from, or did not answer.
_COUNT_ROUTE_PATH = {"count_tokens": "/chat/completions/count_tokens",
                     "input_tokens": "/chat/completions/input_tokens",
                     "tokenize": "/apply-template + /tokenize"}


def _count_route_text(route, count):
    """The tail of the `prompt tokens of <model>` line: what the server did with the count, or why the run keeps
    the ~ estimate (no route at all, or the route it kept for the next case did not answer)."""
    if route == "none":
        return "~ estimate (the server offers no count route)"
    path = _COUNT_ROUTE_PATH[route]
    if count is not None:
        return "counted by the server (%s)" % path
    return "~ estimate (%s did not answer; tried again on each case)" % path


def _probe_count_route(ctx, target):
    """Find a target's count route before its live table opens, and print the one line about it (dim, through
    report.info: stdout in the TUI, stderr in markdown/JSON). Only a depth run probes, and only while the route is
    unknown (ctx.count_routes, keyed by target["key"]) and the target has something to send (a resume whose todo
    is empty has none). The probe counts the first case of the selection, the smallest size, with the payload
    every count uses; the route is stored for `_count_case_tokens`, which never prints."""
    key = target["key"]
    if ctx.mode != depth_cases.SUITE or key in ctx.count_routes:
        return
    if ctx.resume is not None and not ctx.resume["todo"]:
        return
    count, route = backend.count_prompt_tokens(target["url"], _count_payload(ctx, target, ctx.test_cases[0]))
    ctx.count_routes[key] = route
    text = _count_route_text(route, count)
    report.info("%sprompt tokens of %s: %s%s" % (Clr.DIM, target["name"], text, Clr.RST))


def _count_case_tokens(ctx, target, tc):
    """The exact prompt token count of a depth case, or None when the target answers no count route: the route is
    found by `_probe_count_route` before the table opens (a case sent before any probe still probes silently here),
    and a route kept after a timeout is tried again for the next case. The count never resizes the prompt: it is
    what the fit test and the prefill ceiling work from."""
    key = target["key"]
    route = ctx.count_routes.get(key)
    if route == "none":  # every route known absent: the estimate stays the answer for every case of this target
        return None
    count, route = backend.count_prompt_tokens(target["url"], _count_payload(ctx, target, tc), route=route)
    ctx.count_routes[key] = route
    return count


def _case_for_send(ctx, target, tc):
    """The case dict a request is sent with: a depth case gets a shallow copy carrying this run's answer clock and,
    when the server counts prompts, the exact count and the prefill allowance it sizes (the memoised case never
    holds a run setting). A cold depth case (DP_) on a server with no cache_salt but cache_prompt (llama.cpp) also
    carries cache_prompt False, so it computes its whole prompt; any other case is returned unchanged."""
    if not depth_cases.is_case_id(tc.get("id")):
        return tc
    send = dict(tc)
    if ctx.answer_seconds is not None:
        send["max_gen_seconds"] = ctx.answer_seconds
    count = _count_case_tokens(ctx, target, send)
    if count is not None:
        send["prompt_tokens_counted"] = count
        send["prefill_seconds"] = depth_cases.prefill_seconds(count)
    if transport.forces_cold(target) and tc.get("cold_prefill"):
        send["cache_prompt"] = False  # llama.cpp ignores cache_salt; the cold case asks for a full prefill instead
    return send


def run_benchmark(mode, target_test_ids=None,
                  endpoints=None, model_filters=None, first_model=False,
                  state_file=None, save_state=True, states_dir=None, cmdline=None,
                  compare_state_path=None, load_state_path=None,
                  warmup_first_test=False, reasoning_effort=None, temperature=None, thinking=None,
                  seed=None, repeat=1, parallel=None, parallel_streams=None, save_reasoning=False,
                  mdcat=True, replay=None, report_format="tui", prompt_progress=True, resume=None,
                  preset=None, run_note=None, server_version=None, reference_path=None, match="step",
                  noise_floor_path=None, export_cases_path=None, rules=None, max_context=None, depth_warm=False,
                  html_path=None, no_baseline=False, resend_skipped=False, cache_salt=True):
    """Run a suite. ``replay`` ({"fixture": path, "max_context", "no_subagents", "turns"}) selects the
    replay suite named by ``mode`` (e.g. "coding") instead of the smoke cases.

    ``max_context`` (--max-context) is the token limit a generated case suite skips its sizes against: the replay
    suites apply it to the fixture selection themselves, ``depth_warm`` runs the depth suite's cached-probe family too.

    Every live run saves one JSONL state per model (bench/state.py) under ``states_dir``; ``state_file`` names the file
    (with several models: one file per model, `_<model>` added to the name), ``save_state=False`` saves nothing.
    ``reference_path`` (--reference) judges every answer against that saved run by ``match`` (bench/reference.py).
    ``cmdline`` is the argument list recorded in the header. ``compare_state_path`` (or, with ``load_state_path``, the
    saved run shown) is compared case by case with that state file.

    The first Ctrl+C, or any exception in the run loop, stops the run: the request in flight is dropped, the state's
    `end` record says `interrupted` and why, every report is printed for the finished cases, and the process exits
    with 130 (Ctrl+C) or 1 (error). A second Ctrl+C exits immediately.

    ``resume`` (a single-model state file, --resume) continues that run: the cases without a result, or whose last
    result is an error, are sent and appended to the same file after a `resume` record; the graded ones are not
    sent again. `resend_skipped` (--resend-skipped) sends the cases stored as SKIP as well.
    The report covers the loaded and the new results.

    ``no_baseline`` (--no-baseline) leaves out the shipped baseline of the token view (token_baseline); a
    `--compare-state` run is still the token view's baseline.

    ``rules`` (--gate) checks every finished model against the gate; the gate block comes after the run's final
    output, and the return says whether any rule failed (a `--state` run answers the same way)."""

    report.configure(report_format)
    if load_state_path:  # no discovery, no requests: show the saved run again
        return display_state(load_state_path, target_test_ids=target_test_ids, compare_state_path=compare_state_path,
                             mdcat=mdcat, reference_path=reference_path, match=match,
                             noise_floor_path=noise_floor_path, export_cases_path=export_cases_path, rules=rules,
                             html_path=html_path, no_baseline=no_baseline)

    out = output()
    fixture_sha = state_mod.file_sha256(replay["fixture"]) if replay and os.path.exists(replay["fixture"]) else None
    fixture_label = replay_cases.fixture_stem(replay["fixture"]) if replay and replay["fixture"] else None
    baseline = None
    if compare_state_path:
        baseline = load_baseline(compare_state_path)
        check_baseline(baseline, mode, fixture_sha, name=fixture_label)
    reference = None
    if reference_path:
        reference = reference_mod.load_reference(reference_path, mode, fixture_sha, match, name=fixture_label,
                                                 vocab=_fixture_vocab(replay, mode))
    floor = _load_floor(noise_floor_path, reference_path, mode, fixture_sha, replay)
    tier = presets.depth_tier(preset) if preset else "base"
    test_cases, selection_summary, fixture = _select_cases(mode, target_test_ids, replay, out, warm=depth_warm,
                                                           tier=tier)
    parallel_cfg, streams = None, None
    if parallel is not None:
        streams, resolved_streams = parallel_mod.build_streams(test_cases, parallel, parallel_streams)
        parallel_cfg = {"n": parallel, "streams": resolved_streams}
        test_cases = parallel_mod.all_stream_cases(streams)
    own_compaction = _own_compaction(replay, fixture, test_cases) if replay and replay.get("own_compaction") else None

    spinner = ProgressAnimation()
    targets = _discover_targets(endpoints, model_filters, spinner, first_model, server_version)

    request_settings = {"temperature": temperature, "reasoning_effort": reasoning_effort,
                        "thinking": thinking, "seed": seed}
    if save_reasoning:
        request_settings["save_reasoning"] = True
    suite_cap = _suite_max_tokens(mode, thinking)
    if suite_cap:  # the suite's own cap: every request sends max_tokens (cases/depth.py, canary.py, vision.py)
        request_settings["max_tokens"] = suite_cap
    answer_seconds = _suite_answer_seconds(mode, thinking)
    run_salt = "arb-" + uuid.uuid4().hex[:16] if cache_salt else None  # once per run; --cache-salt off sends none
    selection = _replay_selection(replay, own_compaction, mode, tier)
    run_started = datetime.now()
    eff_states_dir = states_dir or paths.default_states_dir()
    targets, resume_plan, mf_state = _init_manifest(
        resume, save_state, targets, mode, replay, test_cases, eff_states_dir, state_file, run_started,
        cmdline, request_settings, selection, preset, run_note, own_compaction, parallel_cfg, seed, repeat,
        resend_skipped)
    repeat = mf_state["repeat"]
    infos = [R.run_info(mode, t, request_settings, selection, selection_summary, run_note, preset) for t in targets]
    _run_section_salts(infos, targets, run_salt, repeat, mf_state["resumes"], resume_plan)
    if repeat > 1:
        for info in infos:
            info["repeat"] = {"of": repeat}
    out.begin(infos, targets, len(test_cases), mdcat)
    out.live_run = True

    ctx = SimpleNamespace(
        mode=mode, out=out, spinner=spinner, progress_policy=PromptProgress(prompt_progress), test_cases=test_cases,
        resume=resume_plan, target_resumes=mf_state["resumes"],
        manifest_path=mf_state["path"], manifest_data=mf_state["data"], manifest_run=mf_state["run"],
        planned_paths=mf_state["planned"], manifest_indices=mf_state["indices"],
        baseline=baseline, no_baseline=no_baseline,
        reference=reference, noise_floor=floor, infos={t["key"]: i for t, i in zip(targets, infos)},
        replay=replay, preset=preset, run_note=run_note, own_compaction=own_compaction,
        selection=selection, request_settings=request_settings, cmdline=cmdline, run_started=run_started,
        save_state=save_state, state_file=state_file, states_dir=eff_states_dir,
        reasoning_effort=reasoning_effort, thinking=thinking, temperature=temperature, seed=seed, repeat=repeat,
        parallel_cfg=parallel_cfg, parallel_streams=streams,
        save_reasoning=save_reasoning, warmup_first_test=warmup_first_test, mdcat=mdcat, max_context=max_context,
        answer_seconds=answer_seconds,
        cache_salt=run_salt,
        count_routes={},
        targets=[], raw_results={}, state_paths=[], base_runs={}, n_targets=len(targets))

    interrupted = None  # why the run stopped early: "Ctrl+C" or "error: ..."
    exit_code = 0
    progress = SimpleNamespace(tr=None, target=None, gate_blocks=[])
    with _interrupt_guard():
        try:
            _run_targets(ctx, targets, rules, progress)
        except KeyboardInterrupt:
            interrupted, exit_code = "Ctrl+C", 130
        except Exception as e:
            interrupted, exit_code = "error: %s: %s" % (type(e).__name__, e), 1
            traceback.print_exc()
        spinner.stop()

        if interrupted:
            _stop_run(ctx, progress.tr, interrupted, rules, active_target=progress.target)

        state_mod.flush_all()
        print_final(out, ctx.targets, ctx.raw_results, ctx.base_runs, mdcat, ctx.state_paths, interrupted,
                    export_cases_path=export_cases_path, html_path=html_path)
        tr = progress.tr
        if interrupted and (ctx.manifest_path or (tr and tr.path)):
            hint = resume_hint([tr.path] if tr and tr.path else [], sys.argv[0], len(test_cases),
                               manifest_path=ctx.manifest_path)
            if hint:
                print(hint, file=sys.stderr, flush=True)
    if exit_code:
        sys.exit(exit_code)
    return print_gate_blocks(progress.gate_blocks)
