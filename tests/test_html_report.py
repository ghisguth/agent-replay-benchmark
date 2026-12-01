"""Tests for self-contained HTML report (`--report-format html`, `--html FILE`) and SVG chart helpers."""

import io
import os
import re
import sys
import tempfile
import unittest
from html.parser import HTMLParser
from unittest.mock import patch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import isolation  # noqa: E402,F401 sys.path setup for test helpers
from test_replay import synthetic_fixture, write_fixture  # noqa: E402 sys.path setup for test helpers
from test_state import SplashLike, behaviour  # noqa: E402 sys.path setup for test helpers

import replay_bench  # noqa: E402 sys.path setup for repo root
from bench import html_report, svg  # noqa: E402 sys.path setup for repo root

REFS_DIR = os.path.join(REPO, "fixtures", "refs")
SAMPLE_A = os.path.join(
    REFS_DIR,
    "splash-37c550ac_MBP-M2Max-64GB_unsloth-Qwen3.8-27B-GGUF-Q8_0_coding-large_t0_20261110-113106.jsonl.gz",
)
SAMPLE_B = os.path.join(
    REFS_DIR,
    "splash-37c550ac_MBP-M2Max-64GB_unsloth-Qwen3.8-27B-GGUF-UD-Q8_K_XL_coding-large_t0_20261110-101551.jsonl.gz",
)

VOID_TAGS = frozenset({
    "area", "base", "br", "col", "embed", "hr", "img", "input",
    "link", "meta", "param", "source", "track", "wbr",
})


class TagBalanceParser(HTMLParser):
    """Minimal HTML5 tag-balance checker; tracks unclosed or mismatched tags."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack = []
        self.errors = []
        self.svg_count = 0

    def handle_starttag(self, tag, attrs):
        t = tag.lower()
        if t == "svg":
            self.svg_count += 1
        if t not in VOID_TAGS:
            self.stack.append(t)

    def handle_startendtag(self, tag, attrs):
        if tag.lower() == "svg":
            self.svg_count += 1

    def handle_endtag(self, tag):
        t = tag.lower()
        if t in VOID_TAGS:
            return
        if not self.stack:
            self.errors.append("unexpected </%s> with empty stack" % t)
            return
        if self.stack[-1] == t:
            self.stack.pop()
        else:
            self.errors.append("mismatched </%s>, expected </%s>" % (t, self.stack[-1]))


def parse_html(text):
    """Parse HTML text and return (TagBalanceParser, errors list)."""
    p = TagBalanceParser()
    p.feed(text)
    p.close()
    errs = list(p.errors)
    if p.stack:
        errs.append("unclosed tags: %s" % ", ".join(p.stack))
    return p, errs


def run_cli(*argv):
    """Run replay_bench.main(argv) capturing stdout, stderr, and exit code."""
    out, err = io.StringIO(), io.StringIO()
    code = 0
    with patch("sys.stdout", out), patch("sys.stderr", err):
        try:
            replay_bench.main(list(argv))
        except SystemExit as exc:
            code = exc.code if isinstance(exc.code, int) else 1
    return out.getvalue(), err.getvalue(), code


class TestSvgHelpers(unittest.TestCase):
    def test_nice_ticks_ranges(self):
        for lo, hi in [(0, 100), (0.0, 1.0), (12, 87), (0, 240000), (-5, 5), (42, 42)]:
            ticks = svg.nice_ticks(lo, hi, count=5)
            self.assertGreaterEqual(len(ticks), 2)
            self.assertEqual(ticks, sorted(ticks))
            self.assertLessEqual(ticks[0], lo)
            self.assertGreaterEqual(ticks[-1], hi)

    def test_empty_series_do_not_crash(self):
        for markup in (
            svg.scatter_chart("Empty scatter", "x", "y", []),
            svg.scatter_chart("Empty points", "x", "y", [{"label": "a", "points": []}]),
            svg.line_chart("Empty line", "x", "y", []),
            svg.step_chart("Empty step", "x", "y", []),
            svg.verdict_strip("Empty strip", []),
        ):
            self.assertIn("<svg", markup)
            self.assertIn("</svg>", markup)

    def test_single_point_renders(self):
        s = svg.scatter_chart(
            "Single", "prompt", "decode (tok/s)",
            [{"label": "m1", "points": [(1024, 42.5, False, "t1")]}],
        )
        self.assertIn("<circle", s)
        ln = svg.line_chart(
            "Single line", "band", "share (%)",
            [{"label": "m1", "points": [(0, 80.0, None, None)]}],
            x_categories=["0-32k"],
        )
        self.assertIn("<circle", ln)
        st = svg.step_chart(
            "Single step", "request", "cache (%)",
            [{"label": "m1", "points": [(0, 50.0)]}],
        )
        self.assertIn("<svg", st)


class TestHtmlReport(unittest.TestCase):
    def test_delta_colour_follows_significance(self):
        def tiles(ttft, cache):
            run_obj = {
                "summary": {"metrics": {"ttft_p50": 4.0, "cache": 90.0}},
                "comparison": {
                    "baseline": {"summary": {"metrics": {"ttft_p50": 5.0, "cache": 89.9991}}},
                    "deltas": {"ttft_p50": ttft, "cache": cache},
                },
            }
            return html_report._tiles_html(run_obj)

        quiet = tiles({"pct": -18.8, "ci_pct": [-30.0, 11.0], "significant": False}, {"pt": 0.0009})
        self.assertNotIn("delta-good", quiet)
        self.assertNotIn("delta-bad", quiet)
        self.assertIn("-30..+11", quiet)  # the interval
        self.assertIn("5.0 s", quiet)  # the baseline's value
        loud = tiles({"pct": -18.8, "ci_pct": [-30.0, -5.0], "significant": True}, {"pt": 0.0009})
        self.assertIn("delta-good", loud)

    def test_shipped_sample_renders_valid_html(self):
        out, _err, code = run_cli("--state", SAMPLE_A, "--report-format", "html")
        self.assertEqual(code, 0)
        self.assertTrue(out.lstrip().startswith("<!DOCTYPE html>"))
        p, errs = parse_html(out)
        self.assertEqual(errs, [], "HTML parse errors: %s" % errs)
        # Verdict strip + decode + prefill + TTFT + agreement + cache = 6 charts
        self.assertGreaterEqual(p.svg_count, 6)
        self.assertNotIn("No data", out)
        self.assertIn("Splash 37c550ac", out)
        self.assertIn("<h3>Metrics</h3>", out)
        self.assertIn("32.3 tok/s", out)
        self.assertIn("97.0%", out)
        self.assertIn("4439.6 s", out)
        self.assertIn("38.5 tok/s", out)
        self.assertIn("<td>WARN</td><td class=\"num\">2</td>", out)
        self.assertIsNone(re.search(r"https?://", out), "HTML report must not contain external URLs")
        self.assertNotIn("<script src", out)
        self.assertNotIn("<link href", out)

    def test_canary_table_renders_rows_and_nothing_without_them(self):
        row = {"category": "Math base", "pass": 18, "warn": 0, "fail": 2, "pass_pct": 90.0, "ci_low": 70.0,
               "ci_high": 97.0, "ttft_p50_ms": 400.0, "time_p50_ms": 9000.0, "token_ratio_median": 1.3,
               "over_1_5": 4, "token_cut": True}
        ratio = {"baseline": {"model": "org/Foo-7B", "shipped": True, "family": "foo-7b", "request_mismatch": []},
                 "median": 1.3, "p90": 2.1, "over_1_5": 4, "pairs": 20, "cut": 1, "inflated": False}
        out = html_report._canary_table_html({"canary": [row], "token_ratio": ratio})
        for text in ("Math base", "18/0/2", "90.0% (70–97%)", "≥x1.30", "tokens vs baseline: median x1.30, p90 x2.10",
                     "(1 cut, counted at the cap)", "baseline: Foo-7B (shipped, same family foo-7b)"):
            self.assertIn(text, out)
        self.assertNotIn("token inflation", out)
        self.assertIn("token inflation", html_report._canary_table_html(
            {"canary": [row], "token_ratio": dict(ratio, inflated=True)}))
        self.assertNotIn("Tok x", html_report._canary_table_html({"canary": [row]}))
        self.assertEqual(html_report._canary_table_html({"canary": None}), "")

    def test_compare_state_and_html_file_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            html_file = os.path.join(tmp, "report.html")
            out, _err, code = run_cli(
                "--state", SAMPLE_A,
                "--compare-state", SAMPLE_B,
                "--report-format", "markdown",
                "--no-mdcat",
                "--html", html_file,
            )
            self.assertEqual(code, 0)
            self.assertIn("## ", out)
            self.assertTrue(os.path.isfile(html_file))
            with open(html_file, encoding="utf-8") as f:
                html_text = f.read()
            p, errs = parse_html(html_text)
            self.assertEqual(errs, [])
            self.assertGreaterEqual(p.svg_count, 6)
            self.assertNotIn("No data", html_text)
            self.assertTrue("delta-good" in html_text or "delta-bad" in html_text)
            self.assertIsNone(re.search(r"https?://", html_text))

    def test_escapes_planted_script_in_reason(self):
        doc = {
            "format": 1,
            "tool": {"name": "replay-bench", "version": "test"},
            "runs": [
                {
                    "run": {
                        "suite": "coding",
                        "model": "<script>alert('model')</script>",
                        "model_info": {},
                        "server": {},
                        "device": "test",
                        "n_ctx": 32768,
                        "request": {},
                        "selection": {},
                        "note": "<b>note</b>",
                        "started_at": "2026-11-10T10:00:00",
                        "interrupted": False,
                        "state_file": "run.jsonl",
                    },
                    "summary": {
                        "requests": 1,
                        "verdicts": {"PASS": 0, "WARN": 0, "FAIL": 1, "SKIP": 0, "error": 0},
                        "same_tools_pct": 0.0,
                        "in_line": None,
                        "accepted_tool": None,
                        "on_target": None,
                        "context": None,
                        "totals": {"wall_s": 1.0, "prompt_tokens": 100, "cached_tokens": 0, "tokens": 10},
                        "metrics": {},
                        "cache_misses": None,
                        "reference": None,
                        "anomaly_kinds": [],
                    },
                    "by_context": [],
                    "append": [],
                    "cases": [
                        {
                            "id": "R001_t000",
                            "stream": "main",
                            "kind": "turn",
                            "verdict": "FAIL",
                            "reason": "<script>alert('xss')</script>",
                            "ttft_ms": 100.0,
                            "ttfa_ms": 100.0,
                            "total_ms": 500.0,
                            "prompt_tokens": 100,
                            "cached_tokens": 0,
                            "tokens": 10,
                            "decode_tps": 25.0,
                            "decode_estimated": False,
                            "prefill_tps": 1000.0,
                            "prefill_estimated": False,
                            "tool_names": [],
                            "matches_recorded": False,
                            "in_line": False,
                            "accepted_tool": None,
                            "on_target": None,
                            "ref": None,
                            "compaction": None,
                        }
                    ],
                    "comparison": None,
                }
            ],
        }
        rendered = html_report.render(doc)
        self.assertNotIn("<script>alert('xss')</script>", rendered)
        self.assertNotIn("<script>alert('model')</script>", rendered)
        self.assertIn("&lt;script&gt;alert(&#x27;xss&#x27;)&lt;/script&gt;", rendered)
        _, errs = parse_html(rendered)
        self.assertEqual(errs, [])


class TestHtmlIntegration(unittest.TestCase):
    def test_mock_run_html_stdout_clean(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = write_fixture(synthetic_fixture(), tmp)
            with SplashLike(behaviour) as srv:
                out, _err, code = run_cli(
                    "--suite", "coding",
                    "--fixture", fx,
                    "--endpoint", srv.url,
                    "--no-save-state",
                    "--report-format", "html",
                )
            self.assertEqual(code, 0)
            self.assertTrue(out.lstrip().startswith("<!DOCTYPE html>"))
            self.assertTrue(out.rstrip().endswith("</html>"))
            p, errs = parse_html(out)
            self.assertEqual(errs, [])
            self.assertGreaterEqual(p.svg_count, 5)
            self.assertIsNone(re.search(r"https?://", out))


if __name__ == "__main__":
    unittest.main()
