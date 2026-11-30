"""Noise floor measurement (`bench/noise.py`, `tools/noise_floor.py`) and `--noise-floor` report integration."""

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import isolation  # noqa: F401 imported for its side effect (test isolation)

import replay_bench
from bench import noise, reference, report, stats
from bench.utils import UserError
from tools import noise_floor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _call(name, **args):
    return {"id": "c", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def _res(cid, calls=(), content="", verdict="PASS", prompt_tokens=1000, kind="turn", stream="main", error=None):
    out = {
        "id": cid,
        "stream": stream,
        "kind": kind,
        "epoch": 0,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": 0,
        "ttft_ms": 100,
        "total_ms": 200,
        "tokens": 10,
        "content": content,
        "tool_calls": list(calls),
        "eval_result": verdict,
        "fail_reason": "boom" if verdict == "FAIL" else "",
    }
    if error is not None:
        out["error"] = error
    return out


def _write_state(path, results, model="m-ref", quant=None, server_kind="splash", server_version="1.0",
                 temperature=0.6, thinking=None, reasoning_effort=None, suite="coding",
                 fixture_file="fx.json.gz", fixture_sha="aaaabbbbccccdddd", selection=None):
    with open(path, "w", encoding="utf-8") as f:
        hdr = {
            "type": "run",
            "schema": 1,
            "suite": suite,
            "fixture": {"file": fixture_file, "sha256": fixture_sha} if fixture_sha is not None else None,
            "backend": "h:1",
            "model": model,
            "server": {"kind": server_kind, "version": server_version},
            "request": {
                "temperature": temperature,
                "thinking": thinking,
                "reasoning_effort": reasoning_effort,
            },
        }
        if quant is not None:
            hdr["model_info"] = {"quant": quant}
        if selection is not None:
            hdr["selection"] = selection
        f.write(json.dumps(hdr) + "\n")
        for r in results:
            f.write(json.dumps({"type": "result", **r}) + "\n")
        f.write(json.dumps({"type": "end", "interrupted": False}) + "\n")


class NoiseMeasurement(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(lambda: report.configure("tui", io.StringIO()))

    def _p(self, name):
        return os.path.join(self.tmp.name, name)

    def _run_tool(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = noise_floor.main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def test_label_by_stem_of_a_gzipped_state(self):
        refs = os.path.join(ROOT, "fixtures", "refs")
        src = os.path.join(refs, sorted(f for f in os.listdir(refs) if f.endswith(".jsonl.gz"))[0])
        with tempfile.TemporaryDirectory() as tmp:
            dst = os.path.join(tmp, "mine.jsonl.gz")
            with open(src, "rb") as f, open(dst, "wb") as g:
                g.write(f.read())
            runs = noise.read_run_blocks([dst])
            self.assertEqual(runs[0]["stem"], "mine")
            noise.assign_run_labels(runs, {"mine": "NAME"})
            self.assertEqual(runs[0]["label"], "NAME")

    def test_three_identical_runs_give_full_agreement_and_all_stable(self):
        base = [
            _res("R001_main_e0_t000", [_call("read", path="a.py")], prompt_tokens=1000),
            _res("R002_main_e0_t001", [_call("bash", command="ls")], prompt_tokens=40000),
            _res("R003_main_e0_t002", content="done", prompt_tokens=70000),
        ]
        paths = [self._p("r%d.jsonl" % i) for i in range(3)]
        for p in paths:
            _write_state(p, base, temperature=0.0)
        code, out, err = self._run_tool("--format", "json", *paths)
        self.assertEqual(code, 0, err)
        data = json.loads(out)
        self.assertEqual(data["pairs"], 3)
        self.assertEqual(data["turns"], 3)
        for lvl in noise.LEVELS:
            lv = data["levels"][lvl]
            self.assertEqual(lv["mean"], 100.0)
            self.assertEqual(lv["stable"], 3)
            self.assertEqual(lv["contested"], 0)
            lo, hi = stats.wilson(3, 3)
            self.assertAlmostEqual(lv["ci"][0], lo)
            self.assertAlmostEqual(lv["ci"][1], hi)
        for cid in ("R001_main_e0_t000", "R002_main_e0_t001", "R003_main_e0_t002"):
            self.assertEqual(data["cases"][cid], dict.fromkeys(noise.LEVELS, 1.0))

        code, tui, err = self._run_tool(*paths)
        self.assertEqual(code, 0, err)
        self.assertIn("Temperature 0: all 3 turns identical across all 3 runs.", tui)
        self.assertNotIn("2 runs give 1 pair", tui)

    def test_known_differences_across_three_runs_and_breakdowns(self):
        # T1 (0-32k, read): all 3 agree completely -> stability 1.0 everywhere
        # T2 (0-32k, bash): run2 uses different command args (same program ls) -> step/tools/targets 1.0, calls 1/3
        # T3 (32-64k, read): run0 read(a), run1 read(b), run2 edit(a) ->
        #   step: read vs read vs edit -> look/look/change -> 1/3 agree
        #   tools: read/read/edit -> 1/3 agree
        #   targets: a vs b vs edit(a) -> 0/3 agree
        #   calls: 0/3 agree
        # T4 (excluded: FAIL in run1)
        # T5 (compaction: omitted from turns and excluded count)
        r0 = [
            _res("T1", [_call("read", path="a.py")], prompt_tokens=1000),
            _res("T2", [_call("bash", command="ls -la")], prompt_tokens=2000),
            _res("T3", [_call("read", path="a.py")], prompt_tokens=35000),
            _res("T4", [_call("read", path="x.py")], prompt_tokens=36000),
            _res("T5", content="summary", kind="compaction", prompt_tokens=50000),
        ]
        r1 = [
            _res("T1", [_call("read", path="a.py")], prompt_tokens=1000),
            _res("T2", [_call("bash", command="ls -la")], prompt_tokens=2000),
            _res("T3", [_call("read", path="b.py")], prompt_tokens=35000),
            _res("T4", verdict="FAIL", prompt_tokens=36000),
            _res("T5", content="other summary", kind="compaction", prompt_tokens=50000),
        ]
        r2 = [
            _res("T1", [_call("read", path="a.py")], prompt_tokens=1000),
            _res("T2", [_call("bash", command="ls -1")], prompt_tokens=2000),
            _res("T3", [_call("edit", path="a.py", old_string="x", new_string="y")], prompt_tokens=35000),
            _res("T4", [_call("read", path="x.py")], prompt_tokens=36000),
            _res("T5", content="third summary", kind="compaction", prompt_tokens=50000),
        ]
        paths = [self._p("a.jsonl"), self._p("b.jsonl"), self._p("c.jsonl")]
        for p, rs in zip(paths, (r0, r1, r2)):
            _write_state(p, rs, temperature=0.6)

        code, out, err = self._run_tool("--format", "json", *paths)
        self.assertEqual(code, 0, err)
        data = json.loads(out)
        self.assertEqual(data["turns"], 3)
        self.assertEqual(data["excluded"], 1)
        self.assertEqual(data["excluded_ids"], ["T4"])
        self.assertEqual(data["compactions"], 1)

        self.assertEqual(data["cases"]["T1"], {"step": 1.0, "tools": 1.0, "targets": 1.0, "calls": 1.0})
        self.assertAlmostEqual(data["cases"]["T2"]["targets"], 1.0)
        self.assertAlmostEqual(data["cases"]["T2"]["calls"], 1 / 3)
        self.assertAlmostEqual(data["cases"]["T3"]["step"], 1 / 3)
        self.assertAlmostEqual(data["cases"]["T3"]["tools"], 1 / 3)
        self.assertEqual(data["cases"]["T3"]["targets"], 0.0)
        self.assertEqual(data["cases"]["T3"]["calls"], 0.0)

        # Means: step (3+3+1)/3 = 7/3 over 3 turns = 77.78%, calls (3+1+0)/3 = 4/3 over 3 turns = 44.44%
        self.assertAlmostEqual(data["levels"]["step"]["mean"], 100.0 * (7 / 3) / 3)
        self.assertEqual((data["levels"]["step"]["stable"], data["levels"]["step"]["contested"]), (2, 1))
        self.assertAlmostEqual(data["levels"]["calls"]["mean"], 100.0 * (4 / 3) / 3)
        self.assertEqual((data["levels"]["calls"]["stable"], data["levels"]["calls"]["contested"]), (1, 2))

        by_band = {b["band"]: b for b in data["by_band"]}
        self.assertEqual(by_band["0-32k"]["turns"], 2)
        self.assertEqual(by_band["0-32k"]["levels"]["calls"]["stable"], 1)
        self.assertEqual(by_band["32-64k"]["turns"], 1)
        self.assertEqual(by_band["32-64k"]["levels"]["step"]["stable"], 0)

        by_tool = {t["tool"]: t for t in data["by_tool"]}
        self.assertEqual(by_tool["read"]["turns"], 2)
        self.assertEqual(by_tool["read"]["levels"]["calls"]["stable"], 1)
        self.assertEqual(by_tool["bash"]["turns"], 1)
        self.assertEqual(by_tool["bash"]["levels"]["targets"]["stable"], 1)
        self.assertEqual(by_tool["bash"]["levels"]["calls"]["stable"], 0)

    def test_two_runs_note_and_t0_diff_table(self):
        r0 = [_res("T1", [_call("read", path="a.py")]), _res("T2", [_call("bash", command="ls")])]
        r1 = [_res("T1", [_call("read", path="a.py")]), _res("T2", [_call("read", path="b.py")])]
        p0, p1 = self._p("t0a.jsonl"), self._p("t0b.jsonl")
        _write_state(p0, r0, temperature=0.0)
        _write_state(p1, r1, temperature=0.0)

        code, out, err = self._run_tool(p0, p1)
        self.assertEqual(code, 0, err)
        self.assertIn("2 runs give 1 pair", out)
        self.assertIn("run 3 or more repeats", out)
        self.assertIn("Determinism (temperature 0)", out)
        self.assertIn("T2", out)
        self.assertNotIn("T1", out)

    def test_mixed_configurations_refused_unless_forced(self):
        rs = [_res("T1", [_call("read", path="a.py")])]
        base = self._p("base.jsonl")
        _write_state(base, rs, model="m-a", quant="Q8_0", server_version="1.0", temperature=0.0, thinking="on")

        same = {"model": "m-a", "quant": "Q8_0", "server_version": "1.0", "temperature": 0.0, "thinking": "on"}
        variants = [
            ("model.jsonl", {**same, "model": "m-b"}),
            ("quant.jsonl", {**same, "quant": "Q4_0"}),
            ("server.jsonl", {**same, "server_version": "2.0"}),
            ("temp.jsonl", {**same, "temperature": 0.6}),
            ("think.jsonl", {**same, "thinking": "off"}),
            ("effort.jsonl", {**same, "reasoning_effort": "low"}),
            ("suite.jsonl", {**same, "suite": "judge"}),
            ("sha.jsonl", {**same, "fixture_sha": "deadbeef"}),
        ]
        for fname, kw in variants:
            other = self._p(fname)
            _write_state(other, rs, **kw)
            code, _, err = self._run_tool(base, other)
            self.assertEqual(code, 2, fname)
            self.assertIn("different configurations", err, fname)

        # --force overrides configuration mismatch (using temp mismatch, same fixture)
        temp_other = self._p("temp.jsonl")
        code, out, _ = self._run_tool("--force", base, temp_other)
        self.assertEqual(code, 0)
        self.assertIn("100% (21-100)", out)

        # Fewer than 2 runs refused
        code, _, err = self._run_tool(base)
        self.assertEqual(code, 2)
        self.assertIn("at least two runs", err)


class NoiseFloorReportIntegration(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(lambda: report.configure("tui", io.StringIO()))

    def _p(self, name):
        return os.path.join(self.tmp.name, name)

    def _cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        code = 0
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                replay_bench.main(list(argv))
            except SystemExit as e:
                code = e.code or 0
        return code, out.getvalue(), err.getvalue()

    def _build_fixture(self):
        # Create a 4-turn floor + reference + candidate + baseline states.
        # Turn stability on calls:
        #   T1: stable (all 3 repeats agree on read(a.py))
        #   T2: stable (all 3 repeats agree on bash("ls"))
        #   T3: contested (repeat 2 has bash("pwd") instead of bash("ls"))
        #   T4: contested (repeat 2 has write("x.py") instead of read("b.py"))
        # Self-agreement of repeats (3 pairs per turn):
        #   step:    (3+3+3+1)/3 / 4 = 10/12 = 83.33%
        #   tools:   (3+3+3+1)/3 / 4 = 10/12 = 83.33%
        #   targets: (3+3+1+1)/3 / 4 =  8/12 = 66.67%
        #   calls:   (3+3+1+1)/3 / 4 =  8/12 = 66.67%
        # Stable turns on calls: {T1, T2} (2 turns).
        rep0 = [
            _res("T1", [_call("read", path="a.py")]),
            _res("T2", [_call("bash", command="ls")]),
            _res("T3", [_call("bash", command="ls")]),
            _res("T4", [_call("read", path="b.py")]),
        ]
        rep1 = list(rep0)
        rep2 = [
            _res("T1", [_call("read", path="a.py")]),
            _res("T2", [_call("bash", command="ls")]),
            _res("T3", [_call("bash", command="pwd")]),
            _res("T4", [_call("write", path="x.py", content="")]),
        ]
        for i, rs in enumerate((rep0, rep1, rep2)):
            _write_state(self._p("rep%d.jsonl" % i), rs, model="m-ref", temperature=0.6)

        floor_path = self._p("floor.json")
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            rc = noise_floor.main(["--write", floor_path, self._p("rep0.jsonl"), self._p("rep1.jsonl"),
                                   self._p("rep2.jsonl")])
        self.assertEqual(rc, 0)

        # Candidate matches rep0 on T1 (stable) and T3/T4 (contested), differs on T2 (stable).
        # Overall calls: 3/4 = 75% (75 / 66.67 = 112.5% -> 113% of 67%).
        # Stable turns only (T1, T2): 1/2 = 50% (NOT 75%!).
        cand = [
            _res("T1", [_call("read", path="a.py")]),
            _res("T2", [_call("bash", command="pwd")]),
            _res("T3", [_call("bash", command="ls")]),
            _res("T4", [_call("read", path="b.py")]),
        ]
        cand_path = self._p("cand.jsonl")
        _write_state(cand_path, cand, model="m-q4", temperature=0.6)

        # Baseline matches rep0 on T1 and T2 (stable = 2/2 = 100%), differs on T3 and T4 (overall calls = 2/4 = 50%).
        base = [
            _res("T1", [_call("read", path="a.py")]),
            _res("T2", [_call("bash", command="ls")]),
            _res("T3", [_call("read", path="z.py")]),
            _res("T4", [_call("write", path="y.py", content="")]),
        ]
        base_path = self._p("base.jsonl")
        _write_state(base_path, base, model="m-q6", temperature=0.6)

        return self._p("rep0.jsonl"), cand_path, base_path, floor_path

    def test_single_run_with_noise_floor_tui_and_markdown(self):
        ref_path, cand_path, _, floor_path = self._build_fixture()
        with mock.patch.dict(os.environ, {"COLUMNS": "150"}):
            code, out, err = self._cli("--state", cand_path, "--reference", ref_path, "--match", "calls",
                                       "--noise-floor", floor_path, "--no-mdcat")
        self.assertEqual(code, 0, err)
        self.assertNotIn("--noise-floor:", err)
        self.assertIn("same calls 75% · 113% of the self-agreement 67%", out)
        self.assertIn("same calls on stable turns 50% (2 turns)", out)
        row = " ".join(next(ln for ln in out.splitlines() if "Same calls on stable turns %" in ln).split())
        self.assertIn("50% (9-91)", row)
        calls_row = " ".join(next(ln for ln in out.splitlines() if "Same calls %" in ln).split())
        self.assertIn("75% (30-95) · 113% of 67%", calls_row)
        self.assertIn(
            "Noise floor: floor.json (self-agreement: step 83%, tools 83%, targets 67%, calls 67%; "
            "2/4 turns stable on calls).",
            out,
        )

        code_md, out_md, err_md = self._cli("--state", cand_path, "--reference", ref_path, "--match", "calls",
                                             "--noise-floor", floor_path, "--report-format", "markdown", "--no-mdcat")
        self.assertEqual(code_md, 0, err_md)
        self.assertIn("| Same calls on stable turns %", out_md)
        self.assertIn("50% (9-91)", " ".join(out_md.split()))
        self.assertIn("113% of 67%", out_md)

    def test_compare_state_with_noise_floor_fits_150_columns(self):
        ref_path, cand_path, base_path, floor_path = self._build_fixture()
        with mock.patch.dict(os.environ, {"COLUMNS": "150"}):
            code, out, err = self._cli("--state", cand_path, "--compare-state", base_path,
                                       "--reference", ref_path, "--match", "calls",
                                       "--noise-floor", floor_path, "--no-mdcat")
        self.assertEqual(code, 0, err)
        metrics_block = out.split("▸ Metrics")[1].split("Noise floor:")[0]
        table_lines = [ln for ln in metrics_block.splitlines() if ln.startswith(("┌", "│", "├", "└"))]
        self.assertTrue(table_lines)
        self.assertTrue(all(report.vlen(ln) <= 150 for ln in table_lines),
                        [(report.vlen(ln), ln) for ln in table_lines if report.vlen(ln) > 150])
        calls_row = " ".join(next(ln for ln in table_lines if "Same calls %" in ln).split())
        self.assertIn("50% (15-85) · 75% of 67%", calls_row)
        self.assertIn("75% (30-95) · 113% of 67%", calls_row)
        row = next(ln for ln in table_lines if "Same calls on stable turns %" in ln)
        cells = [" ".join(c.split()) for c in row.strip("│").split("│")]
        # Baseline got 2/2 = 100%, candidate got 1/2 = 50% -> delta -50.0 pt
        self.assertEqual(cells[0], "Same calls on stable turns %")
        self.assertEqual(cells[1], "100% (34-100)")
        self.assertEqual(cells[2], "50% (9-91)")
        self.assertEqual(cells[3], "-50.0 pt")

    def test_floor_share_text_omits_100_and_formats_below_100(self):
        self.assertIsNone(noise.floor_share_text(95.0, 100.0))
        self.assertIsNone(noise.floor_share_text(95.0, 100.0, short=True))
        self.assertEqual(noise.floor_share_text(94.8276, 87.931, short=True), "108% of 88%")
        self.assertEqual(noise.floor_share_text(94.8276, 87.931), "108% of the self-agreement 88%")

        # An 88% floor renders "· 108% of 88%" in the Metrics cell
        ref_path, cand_path, _, floor_path = self._build_fixture()
        with open(floor_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        data["levels"]["step"]["mean"] = 87.931
        data["levels"]["calls"]["mean"] = 100.0
        mixed_floor = self._p("mixed_floor.json")
        with open(mixed_floor, "w", encoding="utf-8") as f:
            json.dump(data, f)
        with mock.patch.dict(os.environ, {"COLUMNS": "150"}):
            code, out, _ = self._cli("--state", cand_path, "--reference", ref_path, "--match", "calls",
                                     "--noise-floor", mixed_floor, "--no-mdcat")
        self.assertEqual(code, 0)
        step_row = " ".join(next(ln for ln in out.splitlines() if "Same first step %" in ln).split())
        self.assertIn("100% (51-100) · 114% of 88%", step_row)
        calls_row = " ".join(next(ln for ln in out.splitlines() if "Same calls %" in ln).split())
        self.assertIn("75% (30-95)", calls_row)
        self.assertNotIn("of 100%", calls_row)
        self.assertIn("calls 100%", next(ln for ln in out.splitlines() if ln.startswith("Noise floor:")))

    def test_a_floor_carries_the_condition_it_was_measured_under(self):
        """A floor of own-compaction runs measures the noise of a run that continues on the summary it wrote itself;
        a teacher-forced floor measures something else. The written floor therefore says which it is, and loading
        the other kind is refused: the shares would be compared between two conditions."""
        own_rep = [
            [_res("T1", [_call("read", path="a.py")]), _res("T2", [_call("bash", command="ls")])],
            [_res("T1", [_call("read", path="a.py")]), _res("T2", [_call("bash", command="ls")])],
            [_res("T1", [_call("bash", command="pwd")]), _res("T2", [_call("bash", command="ls")])],
        ]
        for i, rs in enumerate(own_rep):
            _write_state(self._p("own%d.jsonl" % i), rs, model="m-ref", temperature=0.6,
                         selection={"own_compaction": True})
        own_floor = self._p("own_floor.json")
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            rc = noise_floor.main(["--write", own_floor, self._p("own0.jsonl"), self._p("own1.jsonl"),
                                   self._p("own2.jsonl")])
        self.assertEqual(rc, 0)
        with open(own_floor, encoding="utf-8") as f:
            self.assertTrue(json.load(f)["own_compaction"])
        floor = noise.load_floor(own_floor, suite="coding", sha="aaaabbbbccccdddd")  # own=None loads either kind
        self.assertTrue(floor.own)
        with self.assertRaises(UserError) as got:
            noise.load_floor(own_floor, suite="coding", sha="aaaabbbbccccdddd", own=False)
        msg = str(got.exception)
        self.assertIn(own_floor, msg)                     # the file is named
        self.assertIn("own compaction", msg)              # both sides are named
        self.assertIn("teacher-forced", msg)
        self.assertIn("summary the model wrote", msg)     # and the reason
        self.assertTrue(noise.load_floor(own_floor, suite="coding", sha="aaaabbbbccccdddd", own=True).own)
        # a floor written teacher-forced is refused for an own run, and one without the key is read as teacher-forced
        _, _, _, plain_floor = self._build_fixture()
        with self.assertRaises(UserError) as got:
            noise.load_floor(plain_floor, suite="coding", sha="aaaabbbbccccdddd", own=True)
        self.assertIn("was measured under teacher-forced", str(got.exception))
        with open(plain_floor, encoding="utf-8") as f:
            data = json.load(f)
        self.assertFalse(data["own_compaction"])
        legacy = self._p("legacy_floor.json")
        data.pop("own_compaction")
        with open(legacy, "w", encoding="utf-8") as f:
            json.dump(data, f)
        self.assertFalse(noise.load_floor(legacy, suite="coding", sha="aaaabbbbccccdddd").own)
        self.assertTrue(noise.load_floor(legacy, suite="coding", sha="aaaabbbbccccdddd", own=False))

    def test_config_warning_names_a_mismatched_condition(self):
        """The condition is one of the configuration differences a floor's header is compared on, so a run measured
        teacher-forced and judged against an own floor is warned about it like any other mismatch."""
        _, _, _, floor_path = self._build_fixture()
        floor = noise.load_floor(floor_path, suite="coding", sha="aaaabbbbccccdddd")
        own_run = reference.ReferenceRun({}, {
            "model": "m-ref", "server": {"kind": "splash", "version": "1.0"},
            "request": {"temperature": 0.6}, "selection": {"own_compaction": True},
        }, "r.jsonl", "REF")
        w = noise.config_warning(floor, own_run)
        self.assertIsNotNone(w)
        self.assertIn("condition (teacher-forced vs own compaction)", w)

    def test_validation_and_config_warnings(self):
        ref_path, cand_path, base_path, floor_path = self._build_fixture()
        # --noise-floor without --reference is rejected
        code, _, err = self._cli("--state", cand_path, "--noise-floor", floor_path)
        self.assertEqual(code, 2)
        self.assertIn("--noise-floor needs --reference", err)

        # Fixture sha mismatch is refused
        bad_floor = self._p("bad_floor.json")
        with open(floor_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        data["fixture"]["sha256"] = "9999999999999999"
        with open(bad_floor, "w", encoding="utf-8") as f:
            json.dump(data, f)
        with self.assertRaises(UserError) as cm:
            noise.load_floor(bad_floor, suite="coding", sha="aaaabbbbccccdddd")
        self.assertIn("another fixture", str(cm.exception))

        # Mismatched floor (different model and temperature vs reference) gives exactly one warning
        other_ref = self._p("other_ref.jsonl")
        _write_state(other_ref, [_res("T1", [_call("read", path="a.py")])], model="m-other", temperature=0.0)
        t0_cand = self._p("cand_t0.jsonl")
        _write_state(t0_cand, [_res("T1", [_call("read", path="a.py")])], model="m-q4", temperature=0.0)
        t0_base = self._p("base_t0.jsonl")
        _write_state(t0_base, [_res("T1", [_call("read", path="a.py")])], model="m-q6", temperature=0.0)
        code, _, err = self._cli("--state", t0_cand, "--compare-state", t0_base,
                                 "--reference", other_ref, "--match", "step",
                                 "--noise-floor", floor_path, "--no-mdcat")
        self.assertEqual(code, 0)
        nf_warns = [ln for ln in err.splitlines() if ln.startswith("warning: --noise-floor:")]
        self.assertEqual(len(nf_warns), 1, err)
        self.assertIn("model (m-ref vs m-other)", nf_warns[0])
        self.assertIn("temperature (0.6 vs 0)", nf_warns[0])

        # Floor config diffs cover quant, server, thinking, reasoning_effort, and unset temperature
        floor = noise.load_floor(floor_path, suite="coding", sha="aaaabbbbccccdddd")
        ref_run = reference.ReferenceRun({}, {
            "model": "m-ref",
            "model_info": {"quant": "Q4_0"},
            "server": {"kind": "llamacpp", "version": "b1"},
            "request": {"temperature": None, "thinking": "off", "reasoning_effort": "low"},
        }, "r.jsonl", "REF")
        w = noise.config_warning(floor, ref_run)
        self.assertIsNotNone(w)
        for needle in ("quant", "server", "not set (server default)", "thinking", "reasoning_effort"):
            self.assertIn(needle, w)

        # Matching floor (shipped UD-Q8_K_XL t=0 pair against UD-Q8_K_XL t=0 reference) gives zero warnings
        ud_ref = os.path.join(
            ROOT, "fixtures", "refs",
            "splash-37c550ac_MBP-M2Max-64GB_unsloth-Qwen3.8-27B-GGUF-UD-Q8_K_XL_coding-large_t0_20261110-101551.jsonl.gz",
        )
        ud_rep = os.path.join(
            ROOT, "fixtures", "samples",
            "splash-37c550ac_MBP-M2Max-64GB_unsloth-Qwen3.8-27B-GGUF-UD-Q8_K_XL_coding-large_t0_20261110-165042.jsonl.gz",
        )
        ud_cand = os.path.join(
            ROOT, "fixtures", "samples",
            "splash-37c550ac_MBP-M2Max-64GB_unsloth-Qwen3.8-27B-GGUF-UD-Q4_K_M_coding-large_t0_20261110-124535.jsonl.gz",
        )
        ud_floor = self._p("ud_t0_floor.json")
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            rc = noise_floor.main(["--write", ud_floor, ud_ref, ud_rep])
        self.assertEqual(rc, 0)
        with mock.patch.dict(os.environ, {"COLUMNS": "150"}):
            code, out, err = self._cli("--state", ud_cand, "--reference", ud_ref, "--match", "targets",
                                       "--noise-floor", ud_floor, "--no-mdcat")
        self.assertEqual(code, 0, err)
        self.assertEqual(err.strip(), "")
        self.assertNotIn("of 100%", out)
        self.assertNotIn("of the self-agreement 100%", out)
        self.assertIn("same calls on stable turns 19% (58 turns)", out)
        self.assertIn(
            "Noise floor: ud_t0_floor.json (self-agreement: step 100%, tools 100%, targets 100%, calls 100%; "
            "58/58 turns stable on calls).",
            out,
        )


if __name__ == "__main__":
    unittest.main()
