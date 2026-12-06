"""Unit tests for --parallel load mode: CLI, stream scheduling, clone markers, retries, report, ref exclusion."""

import json
import os
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from unittest import mock

import replay_bench
from bench import parallel, runner, state, transport
from bench.cases import context_checks
from bench.cases import replay as replay_cases
from bench.progress import ProgressAnimation
from tools import add_ref, build_checks


def _fake_fixture():
    """Minimal in-memory fixture with main + subagent streams."""
    msgs = [
        {"role": "system", "content": "You are an agent."},
        {"role": "user", "content": "turn 1"},
        {"role": "assistant", "content": "ans 1"},
        {"role": "user", "content": "turn 2"},
        {"role": "system", "content": "Subagent system."},
        {"role": "user", "content": "sub 1"},
    ]
    turns = [
        {"id": "M01", "label": "main_1", "stream": "main", "kind": "turn", "epoch": 0, "turn": 1, "time": 100,
         "params": {"model": "m"}, "messages": [0, 1], "prompt_tokens": 10},
        {"id": "S01", "label": "sub1_1", "stream": "sub1", "kind": "turn", "epoch": 0, "turn": 1, "time": 110,
         "params": {"model": "m"}, "messages": [4, 5], "prompt_tokens": 10},
        {"id": "M02", "label": "main_2", "stream": "main", "kind": "turn", "epoch": 0, "turn": 2, "time": 120,
         "params": {"model": "m"}, "messages": [0, 1, 2, 3], "prompt_tokens": 20},
    ]
    return {"messages": msgs, "turns": turns}


class TestParallelCLI(unittest.TestCase):
    def test_parallel_requires_at_least_two(self):
        parser = replay_bench.build_parser()
        with self.assertRaises(SystemExit) as ctx:
            parser.parse_args(["--suite", "coding", "--parallel", "1"])
        self.assertEqual(ctx.exception.code, 2)

    def test_parallel_refused_on_case_suites(self):
        with self.assertRaises(SystemExit) as ctx:
            replay_bench._main(["--suite", "smoke", "--parallel", "2"])
        self.assertEqual(ctx.exception.code, 2)

    def test_parallel_streams_needs_parallel(self):
        with self.assertRaises(SystemExit) as ctx:
            replay_bench._main(["--suite", "coding", "--parallel-streams", "clone"])
        self.assertEqual(ctx.exception.code, 2)


class TestParallelStreamsAndClones(unittest.TestCase):
    def test_clone_markers_differ_and_do_not_mutate_fixture(self):
        fx = _fake_fixture()
        orig_sys = fx["messages"][0]["content"]
        cases = [replay_cases.make_case(fx, i, e) for i, e in enumerate(fx["turns"])]
        streams, mode = parallel.build_streams(cases, n=3, streams_mode="clone")
        self.assertEqual(mode, "clone")
        self.assertEqual(len(streams), 3)
        first_msgs = []
        for s in streams:
            payload = replay_cases.build_payload(s["cases"][0], "mock-model")
            first_msgs.append(payload["messages"][0]["content"])
        self.assertEqual(len(set(first_msgs)), 3, "each clone must have a distinct system prompt marker")
        self.assertEqual(fx["messages"][0]["content"], orig_sys, "fixture message pool must stay immutable")

    def test_recorded_mode_dependency_order(self):
        fx = _fake_fixture()
        cases = [replay_cases.make_case(fx, i, e) for i, e in enumerate(fx["turns"])]
        streams, mode = parallel.build_streams(cases, n=2, streams_mode=None)
        self.assertEqual(mode, "recorded")
        by_name = {s["name"]: s for s in streams}
        self.assertIsNone(by_name["main"]["after_id"])
        self.assertEqual(by_name["sub1"]["after_id"], by_name["main"]["cases"][0]["id"])


class TestParallelScheduler(unittest.TestCase):
    def test_respects_n_and_serializes_within_stream(self):
        streams = [
            {"name": "s%d" % i, "after_id": None,
             "cases": [{"id": "s%d_t%d" % (i, t), "stream": "s%d" % i} for t in range(3)]}
            for i in range(4)
        ]
        lock = threading.Lock()
        active_total = [0]
        max_total = [0]
        active_per_stream = {}
        stream_overlap = [False]

        def run_case(tc, in_flight):
            s = tc["stream"]
            with lock:
                active_total[0] += 1
                max_total[0] = max(max_total[0], active_total[0])
                if active_per_stream.get(s, 0) > 0:
                    stream_overlap[0] = True
                active_per_stream[s] = active_per_stream.get(s, 0) + 1
            time.sleep(0.03)
            with lock:
                active_per_stream[s] -= 1
                active_total[0] -= 1
            return {"id": tc["id"], "eval_result": "PASS", "total_ms": 30, "ttft_ms": 10, "tokens": 5}

        recorded = []
        parallel.run_streams(streams, n=2, run_case=run_case, on_done=lambda tc, m: recorded.append(m))
        self.assertEqual(len(recorded), 12)
        self.assertFalse(stream_overlap[0], "two requests of one stream ran concurrently")
        self.assertEqual(max_total[0], 2, "scheduler must respect N=2 concurrency")
        self.assertTrue(all("started_at_ms" in m and "finished_at_ms" in m and "in_flight" in m for m in recorded))


class TestParallelStop(unittest.TestCase):
    def _interrupted_run(self, n_streams, on_done):
        """Run n_streams blocked workers, interrupt the main thread once all started; returns (elapsed s, release
        event, started threads)."""
        streams = [{"name": "s%d" % i, "after_id": None, "cases": [{"id": "s%d_t0" % i, "stream": "s%d" % i}]}
                   for i in range(n_streams)]
        streams.append({"name": "late", "after_id": "never", "cases": [{"id": "late_t0", "stream": "late"}]})
        release = threading.Event()
        started = threading.Semaphore(0)
        threads = []
        real_thread = threading.Thread

        class Rec(real_thread):
            def __init__(self, *a, **kw):
                super().__init__(*a, **kw)
                threads.append(self)

        def run_case(tc, in_flight):
            started.release()
            release.wait(10)
            return {"id": tc["id"], "eval_result": "PASS", "tokens": 1}

        calls = [0]

        def next_ready(pending, completed, active):
            calls[0] += 1
            if calls[0] > n_streams:
                raise KeyboardInterrupt
            return 0

        t0 = time.monotonic()
        with mock.patch.object(parallel.threading, "Thread", Rec), \
                mock.patch.object(parallel, "_next_ready", next_ready), \
                mock.patch.object(parallel, "STOP_JOIN_S", 0.3, create=True):
            with self.assertRaises(KeyboardInterrupt):
                parallel.run_streams(streams, n=n_streams + 1, run_case=run_case, on_done=on_done)
        return time.monotonic() - t0, release, threads

    def test_stop_waits_one_shared_deadline_not_per_worker(self):
        elapsed, release, threads = self._interrupted_run(5, lambda tc, m: None)
        release.set()
        for t in threads:
            t.join(5)
        self.assertLess(elapsed, 0.3 * 5 * 0.7, "joins must share one deadline, not wait per worker")

    def test_a_worker_finishing_after_the_stop_records_nothing(self):
        recorded = []
        _, release, threads = self._interrupted_run(2, lambda tc, m: recorded.append(tc["id"]))
        release.set()
        for t in threads:
            t.join(5)
        self.assertEqual(recorded, [], "a result after the stop must not reach the report or the state")


class TestCtrlCWhileTheSchedulerWaits(unittest.TestCase):
    """A Ctrl+C must reach the caller as KeyboardInterrupt. The main thread used to wait in Condition.wait, which
    releases the scheduler lock before its own try block: an interrupt landing there left the lock released, and
    `with cond:` then raised "release unlocked lock", reported as an error (exit 1) instead of an interrupt (130)."""

    def test_a_ctrl_c_while_the_scheduler_waits_is_a_keyboard_interrupt(self):
        recorded = threading.Event()
        release = threading.Event()
        streams = [{"name": "s0", "after_id": None,
                    "cases": [{"id": "s0_t0", "stream": "s0"}, {"id": "s0_t1", "stream": "s0"}]}]

        def run_case(tc, _in_flight):
            if tc["id"] == "s0_t1":  # still in flight when Ctrl+C comes, as in the terminal test
                release.wait(2)
            return {"id": tc["id"], "eval_result": "PASS", "tokens": 1}

        real_sleep = time.sleep

        def sleep(seconds):  # the main thread's wait between scheduling steps: Ctrl+C arrives here
            if recorded.is_set() and threading.current_thread() is threading.main_thread():
                threading.Timer(0.2, release.set).start()
                raise KeyboardInterrupt
            real_sleep(seconds)

        with mock.patch.object(parallel.time, "sleep", sleep):
            with self.assertRaises(KeyboardInterrupt):
                parallel.run_streams(streams, n=1, run_case=run_case, on_done=lambda tc, m: recorded.set())
        release.set()


class TestLoadRetryAndReport(unittest.TestCase):
    def test_busy_503_retries_with_short_backoff(self):
        calls = [0]

        def send():
            calls[0] += 1
            if calls[0] < 3:
                return transport._error("HTTP 503: busy", "http", status=503)
            return {"text": "ok", "tokens": 5, "ttft_ms": 10, "total_ms": 20}

        t0 = time.monotonic()
        res = transport.query_with_retry(send, "http://127.0.0.1:1/v1/chat/completions", load_mode=True)
        elapsed = time.monotonic() - t0
        self.assertNotIn("error", res)
        self.assertEqual(res.get("busy_retries"), 2)
        self.assertLess(elapsed, 2.0)

    def test_a_busy_error_out_of_retries_still_counts_as_a_load_error(self):
        with mock.patch.object(transport.time, "sleep"):
            res = transport.query_with_retry(lambda: transport._error("HTTP 429: busy", "http", status=429),
                                             "http://127.0.0.1:1/v1/chat/completions", load_mode=True)
        self.assertTrue(res["error"].startswith("server: HTTP 429"))
        res["eval_result"] = "FAIL"
        self.assertEqual(parallel.load_summary([res], {"n": 2, "streams": "clone"})["load_errors"], 1)

    def test_load_report_metrics(self):
        results = [
            {"id": "a", "eval_result": "PASS", "started_at_ms": 0, "finished_at_ms": 1000, "in_flight": 1,
             "total_ms": 1000, "ttft_ms": 100, "tokens": 50, "prompt_tokens": 100, "cached_tokens": 50},
            {"id": "b", "eval_result": "PASS", "started_at_ms": 100, "finished_at_ms": 1100, "in_flight": 2,
             "total_ms": 1000, "ttft_ms": 200, "tokens": 50, "prompt_tokens": 100, "cached_tokens": 20},
        ]
        summary = parallel.load_summary(results, {"n": 2, "streams": "clone"})
        self.assertAlmostEqual(summary["wall_s"], 1.1, places=2)
        self.assertAlmostEqual(summary["seq_s"], 2.0, places=2)
        self.assertGreater(summary["speedup"], 1.5)
        self.assertIn(1, summary["by_in_flight"])
        self.assertIn(2, summary["by_in_flight"])
        blocks = parallel.load_blocks(results, {"n": 2, "streams": "clone"})
        self.assertTrue(blocks)


class TestRefAndBuildChecksExclusion(unittest.TestCase):
    def test_add_ref_refuses_parallel_without_sample(self):
        header = {"type": "run", "schema": 1, "suite": "coding", "parallel": {"n": 2, "streams": "recorded"}}
        text = json.dumps(header) + "\n"
        self.assertTrue(add_ref.parallel_run(text))

    def test_build_checks_skips_parallel_state(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "par.jsonl")
            with open(p, "w", encoding="utf-8") as f:
                f.write(json.dumps({"type": "run", "schema": 1, "suite": "coding",
                                    "parallel": {"n": 2, "streams": "clone"}}) + "\n")
            self.assertTrue(state.parallel_run(p))
            _, _, blocks = build_checks.read_header(p)
            self.assertEqual(blocks, [])


class TestConcurrentContextCache(unittest.TestCase):
    def test_alternating_views_keep_separate_cursors(self):
        fx = _fake_fixture()
        entry = fx["turns"][0]
        ov_a = {1: {"role": "user", "content": "see src/alpha.py"}}
        ov_b = {1: {"role": "user", "content": "see src/beta.py"}}
        idx_a = context_checks.index_for(fx, entry, ov_a)
        idx_b = context_checks.index_for(fx, entry, ov_b)
        cache = context_checks._cache_for(fx)
        self.assertEqual(len(cache.cursors), 2, "each overlay view must keep its own cursor without clearing")
        self.assertIsNot(idx_a, idx_b)

    def test_parallel_spinner_formatter_signature(self):
        formatted = []

        class StubSpinner:
            def start(self, label, state=None, formatter=None):
                formatted.append(formatter(label, state))

            def stop(self):
                pass

        ctx = SimpleNamespace(
            test_cases=[], spinner=StubSpinner(), resume=None,
            parallel_streams=[], parallel_cfg={"n": 2, "streams": "clone"},
        )
        tr = SimpleNamespace(target={"name": "m"}, seed=None)
        runner._run_target_parallel(ctx, tr, {}, {}, {}, None, False, None)
        self.assertEqual(len(formatted), 1)
        self.assertIn("in flight", formatted[0])
        self.assertIn("tok/s total", formatted[0])


class TestResumeAndDepthParallel(unittest.TestCase):
    def test_resumed_run_times_continue_after_the_loaded_ones(self):
        loaded = {"a": {"started_at_ms": 0, "finished_at_ms": 4000},
                  "b": {"started_at_ms": 100, "finished_at_ms": 5000}}
        offset = parallel.resume_offset_ms(loaded)
        self.assertEqual(offset, 5000)
        self.assertEqual(parallel.resume_offset_ms({"x": {"tokens": 1}}), 0)
        streams = [{"name": "s", "after_id": None, "cases": [{"id": "c", "stream": "s"}]}]
        new = []
        parallel.run_streams(streams, n=2, run_case=lambda tc, k: {"id": tc["id"], "total_ms": 10},
                             on_done=lambda tc, m: new.append(m), offset_ms=offset)
        self.assertGreaterEqual(new[0]["started_at_ms"], 5000)
        wall = parallel.load_summary(list(loaded.values()) + new, {"n": 2, "streams": "clone"})["wall_s"]
        self.assertLess(wall, 5.5, "the time between the invocations must not count as run time")

    def test_a_parallel_depth_run_flags_a_warm_prefill(self):
        tc = {"id": "depth-1", "stream": "main", "cold_prefill": True, "validator": lambda text, metrics: (True, "ok")}
        sent = {"text": "ok", "tokens": 1, "prompt_tokens": 1000, "cached_tokens": 900}
        streams = [{"name": "main", "after_id": None, "cases": [tc]}]
        ctx = SimpleNamespace(
            test_cases=[tc], spinner=ProgressAnimation(), resume=None,
            parallel_streams=streams, parallel_cfg={"n": 2, "streams": "clone"}, max_context=None, thinking=None,
            reference=None, writer=None)
        tr = SimpleNamespace(target={"name": "m"}, seed=None)
        got = {}
        with mock.patch.object(runner, "_send_case_parallel", return_value=dict(sent)), \
                mock.patch.object(runner, "_record_case",
                                  lambda ctx_, tr_, tc_, metrics, *a: got.update(metrics)):
            runner._run_target_parallel(ctx, tr, {}, {"last": {}}, {}, None, False, None)
        self.assertEqual(got["eval_result"], "WARN")
        self.assertIn("warm_prefill", [n["code"] for n in got["notes"]])

    def test_a_parallel_depth_run_flags_a_cold_probe(self):
        tc = {"id": "depth-1", "stream": "main", "warm_probe": True, "validator": lambda text, metrics: (True, "ok")}
        sent = {"text": "ok", "tokens": 1, "prompt_tokens": 1000, "cached_tokens": 0}
        streams = [{"name": "main", "after_id": None, "cases": [tc]}]
        ctx = SimpleNamespace(
            test_cases=[tc], spinner=ProgressAnimation(), resume=None,
            parallel_streams=streams, parallel_cfg={"n": 2, "streams": "clone"}, max_context=None, thinking=None,
            reference=None, writer=None)
        tr = SimpleNamespace(target={"name": "m"}, seed=None)
        got = {}
        with mock.patch.object(runner, "_send_case_parallel", return_value=dict(sent)), \
                mock.patch.object(runner, "_record_case",
                                  lambda ctx_, tr_, tc_, metrics, *a: got.update(metrics)):
            runner._run_target_parallel(ctx, tr, {}, {"last": {}}, {}, None, False, None)
        self.assertEqual(got["eval_result"], "WARN")
        self.assertIn("cold_probe", [n["code"] for n in got["notes"]])


if __name__ == "__main__":
    unittest.main()
