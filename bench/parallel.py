"""Parallel load mode: stream scheduling, clone builders, and the Load report section."""

import threading
import time
from collections import defaultdict

from . import fmt as F
from . import results as R
from .report import Note, Table
from .transport import is_busy_error

PARALLEL_STREAMS = ("recorded", "clone")
STOP_JOIN_S = 2.0  # the most a stop waits in all for the workers still in flight
SCHEDULER_TICK_S = 0.02  # how often the main thread looks for a finished stream to replace


def resolve_streams_mode(cases, streams_mode=None):
    """Default to 'recorded' when the selection has subagents (>1 stream), else 'clone'."""
    if streams_mode is not None:
        return streams_mode
    distinct = {tc.get("stream") for tc in cases}
    return "recorded" if len(distinct) > 1 else "clone"


def build_streams(cases, n, streams_mode=None):
    """Build ordered streams for parallel execution: (list of {name, after_id, cases}, resolved_mode).

    In 'recorded' mode, each stream starts after the request immediately preceding its first entry in recorded order
    has completed. In 'clone' mode, N copies of the main stream are created with distinct clone_marker tags and unique
    case ids (`<id>@c<k>`).
    """
    mode = resolve_streams_mode(cases, streams_mode)
    if mode == "clone":
        main = [tc for tc in cases if tc.get("stream") == "main"] or list(cases)
        streams = []
        for k in range(1, n + 1):
            sname = "clone-%d" % k
            marker = "[parallel-clone-%d]" % k
            clones = [
                dict(tc, id="%s@c%d" % (tc["id"], k), stream=sname, clone_marker=marker)
                for tc in main
            ]
            streams.append({"name": sname, "after_id": None, "cases": clones})
        return streams, mode

    by_stream = {}
    order = []
    for idx, tc in enumerate(cases):
        sname = tc.get("stream") or "main"
        if sname not in by_stream:
            after_id = cases[idx - 1]["id"] if idx > 0 else None
            by_stream[sname] = {"name": sname, "after_id": after_id, "cases": []}
            order.append(sname)
        by_stream[sname]["cases"].append(tc)
    return [by_stream[s] for s in order], mode


def all_stream_cases(streams):
    """Flat list of all cases across streams in stream order."""
    return [tc for s in streams for tc in s["cases"]]


def _next_ready(pending, completed, active):
    """Index of the first pending stream ready to launch, or 0 if nothing is active (deadlock guard), else None."""
    for i, s in enumerate(pending):
        if s["after_id"] is None or s["after_id"] in completed:
            return i
    if active == 0 and pending:
        return 0
    return None


def _run_stream_worker(stream, shared, run_case, on_done, notify_progress):
    """Execute one stream's cases strictly sequentially inside a worker thread."""
    stop, done_ids, state, t_run0 = shared["stop"], shared["done_ids"], shared["state"], shared["t_run0"]
    lock = shared["lock"]
    try:
        for tc in stream["cases"]:
            if stop.is_set():
                break
            with lock:
                state["in_flight"] += 1
                req_in_flight = state["in_flight"]
                started_ms = round((time.monotonic() - t_run0) * 1000) + shared["offset_ms"]
                notify_progress()
            try:
                metrics = run_case(tc, req_in_flight)
            finally:
                with lock:
                    finished_ms = round((time.monotonic() - t_run0) * 1000) + shared["offset_ms"]
                    state["in_flight"] -= 1
            metrics["started_at_ms"] = started_ms
            metrics["finished_at_ms"] = finished_ms
            metrics["in_flight"] = req_in_flight
            with lock:
                if shared["closed"]:  # the stop gave up waiting: the report and the state are final, drop it from both
                    break
                on_done(tc, metrics)
                done_ids.add(tc["id"])
                state["done"] += 1
                state["tokens"] += metrics.get("tokens") or 0
                notify_progress()
    except Exception as e:  # noqa: BLE001 propagate worker failure to main thread
        with lock:
            if state["error"] is None:
                state["error"] = e
            stop.set()
    finally:
        with lock:
            state["active_streams"] -= 1
            notify_progress()


def _join_and_close(threads, shared):
    """Wait for the workers under one shared deadline, then close the run under the lock: a worker that finishes later
    records nothing, so what the caller reads afterwards (report, state) no longer changes."""
    deadline = time.monotonic() + STOP_JOIN_S
    for t in threads:
        t.join(timeout=max(0.0, deadline - time.monotonic()))
    with shared["lock"]:
        shared["closed"] = True


def resume_offset_ms(loaded):
    """Where a resumed parallel run's clock starts: the last finish among the loaded results (0 when none is timed)."""
    return max((m.get("finished_at_ms") or 0 for m in loaded.values()), default=0)


def run_streams(streams, n, run_case, on_done, completed=None, stop_event=None, on_progress=None,
                offset_ms=0):
    """Run streams concurrently up to N in flight; requests within one stream stay strictly sequential.

    `run_case(tc, in_flight)` sends and grades one case; `on_done(tc, metrics)` records the result under the lock.
    Attaches `started_at_ms`, `finished_at_ms` (relative to run start, plus `offset_ms`) and `in_flight` (at start) to
    each metrics dict. A resumed run passes `resume_offset_ms` of the loaded results, so its times follow theirs and
    the pause between the invocations is not run time.
    """
    stop = stop_event or threading.Event()
    done_ids = set(completed or ())
    pending = [dict(s, cases=[tc for tc in s["cases"] if tc["id"] not in done_ids]) for s in streams]
    pending = [s for s in pending if s["cases"]]
    if not pending:
        return

    lock = threading.Lock()
    t_run0 = time.monotonic()
    state = {"active_streams": 0, "in_flight": 0, "done": len(done_ids), "tokens": 0, "error": None}
    shared = {"lock": lock, "stop": stop, "done_ids": done_ids, "state": state, "t_run0": t_run0,
              "closed": False,
              "offset_ms": offset_ms}
    threads = []

    def notify_progress():
        if on_progress:
            elapsed = max(0.001, time.monotonic() - t_run0)
            on_progress(state["in_flight"], state["done"], state["tokens"] / elapsed)

    try:
        while True:
            with lock:
                while pending and state["active_streams"] < n and not stop.is_set():
                    idx = _next_ready(pending, done_ids, state["active_streams"])
                    if idx is None:
                        break
                    stream = pending.pop(idx)
                    state["active_streams"] += 1
                    t = threading.Thread(target=_run_stream_worker,
                                         args=(stream, shared, run_case, on_done, notify_progress), daemon=True)
                    threads.append(t)
                    t.start()
                busy = (pending or state["active_streams"] > 0) and not stop.is_set()
            if not busy:
                break
            # The main thread, where Ctrl+C lands, never waits on the condition: Condition.wait releases the lock
            # before its own try block, so an interrupt there left it released and `with cond:` raised "release
            # unlocked lock" instead of KeyboardInterrupt. A sleep outside the lock has no such window.
            time.sleep(SCHEDULER_TICK_S)
    except KeyboardInterrupt:
        stop.set()
        _join_and_close(threads, shared)
        raise
    _join_and_close(threads, shared)
    if state["error"] is not None:
        raise state["error"]


def _cache_switch_misses(results):
    """Count requests with in_flight > 1 whose cache hit rate dropped sharply below the previous turn in the stream."""
    prev_hit = {}
    misses = 0
    for m in sorted(results, key=lambda r: r.get("started_at_ms") or 0):
        pt = m.get("prompt_tokens") or 0
        ct = m.get("cached_tokens")
        if not pt or ct is None:
            continue
        hit = ct / pt
        s = m.get("stream")
        if (m.get("in_flight") or 1) > 1 and s in prev_hit and prev_hit[s] >= 0.5 and hit < prev_hit[s] - 0.25:
            misses += 1
        prev_hit[s] = hit
    return misses


def _busy_stats(results):
    """(load_errors, busy_retries) across results."""
    load_errors = 0
    busy_retries = 0
    for m in results:
        busy_retries += m.get("busy_retries") or 0
        err = m.get("error")
        if err and is_busy_error(err):
            load_errors += 1
    return load_errors, busy_retries


def load_summary(results, parallel_cfg):
    """Compute Load section metrics from a parallel run's results list."""
    timed = [m for m in results if m.get("started_at_ms") is not None and m.get("finished_at_ms") is not None]
    if timed:
        wall_ms = max(m["finished_at_ms"] for m in timed) - min(m["started_at_ms"] for m in timed)
    else:
        wall_ms = sum(m.get("total_ms") or 0 for m in results)
    wall_s = max(0.001, wall_ms / 1000.0)
    seq_ms = sum(m.get("total_ms") or 0 for m in results)
    seq_s = seq_ms / 1000.0
    speedup = seq_s / wall_s if wall_s > 0 else 0.0

    total_out = sum(m.get("tokens") or 0 for m in results if not m.get("error") and m.get("eval_result") != "SKIP")
    total_new = sum(R.new_tokens(m) or 0 for m in results if not m.get("error") and m.get("eval_result") != "SKIP")
    agg_out_tps = total_out / wall_s
    agg_prompt_tps = total_new / wall_s

    groups = defaultdict(list)
    for m in results:
        if m.get("eval_result") == "SKIP":
            continue
        k = m.get("in_flight") or 1
        groups[k].append(m)

    by_in_flight = {}
    for k in sorted(groups):
        grp = groups[k]
        ok = [m for m in grp if not m.get("error")]
        dec = [m["native_decode_tps"] if m.get("native_decode_tps") else (
            m["tokens"] / ((m["total_ms"] - m["ttft_ms"]) / 1000.0)
            if (m.get("tokens") or 0) > 0 and (m.get("total_ms") or 0) > (m.get("ttft_ms") or 0) else None
        ) for m in ok]
        dec = [v for v in dec if v is not None and v > 0]
        ttfts = [m["ttft_ms"] for m in ok if m.get("ttft_ms") is not None]
        pts = [m["prompt_tokens"] for m in ok if m.get("prompt_tokens") and m.get("cached_tokens") is not None]
        cts = [m["cached_tokens"] for m in ok if m.get("prompt_tokens") and m.get("cached_tokens") is not None]
        cache_pct = (100.0 * sum(cts) / sum(pts)) if pts else None
        by_in_flight[k] = {
            "count": len(grp),
            "decode_tps_p50": F.p50(dec) if dec else None,
            "ttft_p50_ms": F.p50(ttfts) if ttfts else None,
            "cache_pct": cache_pct,
        }

    load_errors, busy_retries = _busy_stats(results)
    return {
        "n": parallel_cfg.get("n"),
        "streams": parallel_cfg.get("streams"),
        "wall_s": round(wall_s, 3),
        "seq_s": round(seq_s, 3),
        "speedup": round(speedup, 2),
        "agg_output_tps": round(agg_out_tps, 1),
        "agg_prompt_tps": round(agg_prompt_tps, 1),
        "by_in_flight": by_in_flight,
        "cache_switch_misses": _cache_switch_misses(results),
        "load_errors": load_errors,
        "busy_retries": busy_retries,
    }


def load_blocks(results, parallel_cfg, salted=False):
    """Render the `### Load` section blocks for a parallel run. `salted`: the run isolates each stream's cache with
    a `cache_salt` (Splash), so a clone's prompt is unchanged and its quality figures are comparable."""
    s = load_summary(results, parallel_cfg)
    blocks = [
        Note("Wall %.1fs vs sequential sum %.1fs (%.2fx speedup) · aggregate %.1f out tok/s, %.1f new prompt tok/s"
             % (s["wall_s"], s["seq_s"], s["speedup"], s["agg_output_tps"], s["agg_prompt_tps"])),
    ]
    if s["by_in_flight"]:
        rows = []
        for k, row in sorted(s["by_in_flight"].items()):
            rows.append([
                str(k),
                str(row["count"]),
                ("%.1f" % row["decode_tps_p50"]) if row["decode_tps_p50"] is not None else "—",
                F.ms(row["ttft_p50_ms"]) if row["ttft_p50_ms"] is not None else "—",
                ("%.1f%%" % row["cache_pct"]) if row["cache_pct"] is not None else "—",
            ])
        blocks.append(Table(["In flight", "Requests", "Decode p50 (tok/s)", "TTFT p50", "Cache hit %"], rows,
                            aligns="rrrrr"))
    notes = []
    if s["cache_switch_misses"]:
        notes.append("%d cache miss(es) after a stream switch" % s["cache_switch_misses"])
    if s["load_errors"] or s["busy_retries"]:
        notes.append("Load errors (HTTP 429/503): %d failed, %d retried" % (s["load_errors"], s["busy_retries"]))
    if notes:
        blocks.append(Note("; ".join(notes) + "."))
    if s["streams"] == "clone":
        if salted:
            blocks.append(Note("Clone mode gives each stream its own `cache_salt` and leaves the prompt unchanged, "
                               "so quality figures of clones are comparable with normal runs."))
        else:
            blocks.append(Note("Clone mode adds a short first-line marker to each stream's system prompt so caches "
                               "stay separate; quality figures of clones are not comparable with normal runs."))
    else:
        blocks.append(Note("Quality under load should match the sequential run's; any difference at temperature 0 "
                           "indicates a server bug (compare with --reference)."))
    return blocks
