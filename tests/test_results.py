"""bench/results.py: the formatting helpers of the results tables.

    python3 -m unittest tests.test_results
"""

import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import isolation  # noqa: F401 imported for its effect on every test

from bench import results as R
from bench import state


def splash_result(new, cached=192, prompt_per_second=None):
    """A Splash-like result with `new` uncached tokens, as a live run stores it and a reload sees it."""
    m = {"id": "C", "eval_result": "PASS", "prompt_tokens": cached + new, "cached_tokens": cached,
         "ttft_ms": 400, "total_ms": 2000, "tokens": 50, "native_decode_tps": 50.0}
    if prompt_per_second is not None:
        m["native_prefill_tps"] = prompt_per_second
        m["timings"] = {"cache_n": cached, "prompt_n": cached + new, "prompt_ms": new / prompt_per_second * 1000,
                        "prompt_per_second": prompt_per_second}
    return m


class PrefillThresholdTest(unittest.TestCase):
    """One rule for a prefill speed: at least MIN_NEW_TOKENS (17) new tokens, exact server figure or client estimate.
    Under it the cell is a dim dash (nothing to time), not a warning, and the request is out of every median."""

    def prefill_cell(self, m):
        layout = R.CaseLayout(True)
        return layout.cells(m)[layout.header.index("Prefill")]

    def test_the_threshold_applies_to_server_figures_and_estimates(self):
        for new, timed in ((3, False), (9, False), (12, False), (16, False), (17, True), (400, True)):
            exact = splash_result(new, prompt_per_second=80.0)
            self.assertEqual(R.request_prefill_speed(exact), (80.0, False) if timed else (None, False), new)
            self.assertEqual(R.server_prefill_tps(exact), 80.0 if timed else None, new)
            estimate = splash_result(new)
            self.assertEqual(R.request_prefill_speed(estimate)[0] is not None, timed, new)

    def test_a_cache_hit_is_a_dim_dash_and_a_missing_speed_is_still_a_warning(self):
        for new in (3, 9, 16):
            cell = self.prefill_cell(splash_result(new, prompt_per_second=37.0))
            self.assertEqual((str(cell), cell.style), ("–", "dim"), new)
        gap = splash_result(400)
        gap["ttft_ms"] = 0  # a real prefill, and no speed for it from either source
        cell = self.prefill_cell(gap)
        self.assertEqual((str(cell), cell.style), ("⚠", "warn"))
        self.assertEqual(str(self.prefill_cell(splash_result(400, prompt_per_second=450.0))), "450.0")

    def test_cache_hits_are_left_out_of_the_prefill_medians(self):
        ran = [splash_result(3, prompt_per_second=37.0), splash_result(12, prompt_per_second=96.5),
               splash_result(500, prompt_per_second=400.0), splash_result(600, prompt_per_second=420.0)]
        self.assertEqual(R.median_server_prefill(ran), 410.0)
        self.assertEqual(R.run_totals(ran)["prefill"], 410.0)
        self.assertIsNone(R.median_server_prefill(ran[:2]))  # a fully cached run has no prefill speed at all

    def test_a_reloaded_state_shows_what_the_live_run_showed(self):
        live = [splash_result(new, prompt_per_second=pps) for new, pps in ((3, 37.0), (9, 81.8), (12, 96.5),
                                                                           (17, 110.0))]
        for i, m in enumerate(live):
            m["id"] = "C%d" % i
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "s.jsonl")
            with open(path, "w", encoding="utf-8") as f:
                f.write(json.dumps({"type": "run", "schema": 1, "suite": "toolcall", "model": "m",
                                    "endpoint": "http://h:1/v1", "backend": "h:1"}) + "\n")
                for m in live:
                    f.write(json.dumps(state.result_record(m)) + "\n")
            (loaded_block,) = state.load_state(path)[0].values()
            loaded = list(loaded_block.values())
        self.assertEqual([R.request_prefill_speed(m) for m in loaded], [R.request_prefill_speed(m) for m in live])
        self.assertEqual([R.request_prefill_speed(m)[0] for m in live], [None, None, None, 110.0])


class CodeNamesTest(unittest.TestCase):
    # passes-at-base: moved here unchanged from test_polish or test_review_fixes
    def test_no_leading_space_in_markdown_tool_names(self):
        self.assertEqual(R.code_names("bash, read"), "`bash`, `read`")
        self.assertEqual(R.code_names("bash,read"), "`bash`, `read`")
        self.assertEqual(R.code_names("none"), "none")


if __name__ == "__main__":
    unittest.main()
