"""Multi-fixture plumbing: addressing a fixture by name, --list-fixtures, the presets and the checks sidecars of a
second fixture, and the state names it produces. Everything but the shipped fixtures runs on synthetic fixtures in a
temp dir; nothing is written into the repo.

    python3 -m unittest tests.test_fixtures
"""

import contextlib
import gzip
import io
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import add_ref  # noqa: E402 the repo root is put on sys.path above
import build_checks  # noqa: E402 the repo root is put on sys.path above
import isolation  # noqa: E402,F401 imported for its side effect (test isolation)
from test_replay import synthetic_fixture, write_fixture  # noqa: E402 the repo root is put on sys.path above

import replay_bench  # noqa: E402 the repo root is put on sys.path above
from bench import paths, presets, state  # noqa: E402 the repo root is put on sys.path above
from bench.cases import replay as replay_cases  # noqa: E402 the repo root is put on sys.path above
from bench.cases import vocabulary  # noqa: E402 the repo root is put on sys.path above
from bench.resume import resolve_state  # noqa: E402 the repo root is put on sys.path above
from bench.utils import UserError  # noqa: E402 the repo root is put on sys.path above

FIXTURE = os.path.join(ROOT, "fixtures", "conv-3.json.gz")
JUDGE = os.path.join(ROOT, "fixtures", "judge.json.gz")
CONV3_DESCRIPTION = ("Auto-wrong census (C# CLI) — omp's F-428 P12.13 session: 470 requests, 298 main "
                     "(incl. the compaction), 2 subagents (72 and 100), 1 compaction")


def without_compaction(fx):
    """A copy of a fixture with its compaction entry dropped."""
    out = json.loads(json.dumps(fx))
    out["turns"] = [e for e in out["turns"] if e.get("kind") != "compaction"]
    return out


def ref_state(path, header, results):
    """A state file of one block: `header`, then one result line per entry of `results` [(case id, tool, arguments)]."""
    with open(path, "w", encoding="utf-8") as f:
        f.write(json.dumps(header) + "\n")
        for cid, name, args in results:
            f.write(json.dumps({"type": "result", "id": cid, "content": "", "eval_result": "PASS",
                                "tool_calls": [{"id": "c", "type": "function",
                                                "function": {"name": name, "arguments": json.dumps(args)}}]}) + "\n")
    return path


def build_fx(fx, d, name="py-refactor-1.json.gz"):
    """Write `fx` as `name` in `d`; return (path, sha256)."""
    path = write_fixture(fx, d, name)
    return path, state.file_sha256(path)


def run(argv, argv2=None):
    """main(argv) with stdout/stderr captured: (exit code or None, stdout, stderr)."""
    out, err = io.StringIO(), io.StringIO()
    code = None
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            replay_bench.main(list(argv))
        except SystemExit as e:
            code = e.code
    return code, out.getvalue(), err.getvalue()


class Resolving(unittest.TestCase):
    def test_the_shipped_names(self):
        names = replay_cases.shipped_fixtures()
        self.assertIn("conv-3", names)
        self.assertIn("judge", names)
        self.assertNotIn("conv-3.checks", names)  # a sidecar is not a fixture

    def test_a_name_and_its_suffix_form_are_the_same_file(self):
        cwd = os.getcwd()
        os.chdir("/")  # nothing to find here: the name alone must resolve
        try:
            # realpath both sides: the resolver joins FIXTURES_DIR with a name, and a symlinked checkout (macOS
            # /tmp is /private/tmp) makes that join differ in text from the resolved fixture it stands for.
            self.assertEqual(os.path.realpath(replay_cases.resolve_fixture_arg("conv-3")), os.path.realpath(FIXTURE))
            self.assertEqual(os.path.realpath(replay_cases.resolve_fixture_arg("conv-3.json.gz")),
                             os.path.realpath(FIXTURE))
            self.assertEqual(os.path.realpath(replay_cases.resolve_fixture_arg("judge")), os.path.realpath(JUDGE))
            self.assertEqual(os.path.realpath(replay_cases.resolve_fixture_arg("judge.json")), os.path.realpath(JUDGE))
        finally:
            os.chdir(cwd)

    def test_a_path_is_used_as_it_stands(self):
        with tempfile.TemporaryDirectory() as d:
            fx, _ = build_fx(synthetic_fixture(), d, "my-fixture.json.gz")
            self.assertEqual(replay_cases.resolve_fixture_arg(fx), fx)
            self.assertEqual(replay_cases.resolve_fixture_arg("my/fixture.json.gz"), "my/fixture.json.gz")
            self.assertEqual(replay_cases.resolve_fixture_arg("builds/x.json"), "builds/x.json")
            self.assertEqual(replay_cases.resolve_fixture_arg(None), None)

    def test_an_unknown_name_says_what_is_shipped_and_how_a_path_looks(self):
        with self.assertRaises(UserError) as cm:
            replay_cases.resolve_fixture_arg("py-refactor-9")
        message = str(cm.exception)
        self.assertIn("no shipped fixture of that name", message)
        self.assertIn("conv-3", message)
        self.assertIn("--fixture my/fixture.json.gz", message)

    def test_the_cli_replays_a_shipped_fixture_named(self):
        code, out, err = run(["--fixture", "judge", "--dry-run"])
        self.assertEqual(code, 0, err)
        self.assertIn("fdc_get", out)  # the judge case, dry-run: no server was touched

    def test_the_cli_refuses_an_unknown_name(self):
        code, out, err = run(["--fixture", "nope-at-all", "--dry-run"])
        self.assertEqual(code, 2)
        self.assertIn("no shipped fixture of that name", err)
        self.assertEqual(out, "")


class Listing(unittest.TestCase):
    def test_the_shipped_fixtures_are_described(self):
        """conv-3's description, agent and language come from its sidecar; judge has neither fixture keys nor a
        sidecar, so it keeps the derived summary and shows `-` in the columns conv-3 fills."""
        by_name = {r["name"]: r for r in replay_cases.fixture_rows()}
        self.assertIn("conv-3", by_name)
        self.assertIn("judge", by_name)
        conv3 = by_name["conv-3"]
        self.assertEqual(conv3["title"], "Auto-wrong census (C# CLI)")
        self.assertEqual(conv3["description"], CONV3_DESCRIPTION)
        self.assertEqual(conv3["agent"], "omp")
        self.assertEqual(conv3["language"], "csharp")
        self.assertEqual(conv3["requests"], 470)
        self.assertEqual(conv3["max_prompt"], 236614)
        self.assertEqual(conv3["streams"], 3)
        self.assertEqual(conv3["model"], "unsloth/Qwen3.8-Flash-Next-GGUF")
        self.assertEqual(conv3["recorded_model"], conv3["model"])
        judge = by_name["judge"]
        self.assertIsNone(judge["description"])  # described by the derived counts instead
        self.assertIsNone(judge["agent"])
        self.assertEqual(judge["summary"], "main 6")
        table = replay_cases.fixtures_table()
        head = table.splitlines()[0]
        self.assertIn("agent", head)  # the columns appear because some fixture carries them
        self.assertIn("language", head)
        self.assertIn(conv3["description"], table)
        self.assertNotIn("main 298, 2 subagents 172, 1 compaction", table)  # no longer the row's description
        self.assertIn("main 6", table)  # judge still described by its derived counts
        self.assertEqual(table.splitlines()[2].split()[-2:], ["-", "-"])  # its two empty columns

    def test_a_fixture_with_metadata_is_shown_with_it(self):
        with tempfile.TemporaryDirectory() as d:
            fx = synthetic_fixture()
            fx["title"] = "Python refactor"
            fx["description"] = "a bug hunt over a small package"
            fx["agent"] = "omp"
            fx["language"] = "python"
            path = write_fixture(fx, d, "py-refactor-1.json.gz")
            meta = replay_cases.fixture_meta(path)
            self.assertEqual(meta["name"], "py-refactor-1")
            self.assertEqual(meta["title"], "Python refactor")
            self.assertEqual(meta["description"], "a bug hunt over a small package")
            self.assertEqual(meta["agent"], "omp")
            self.assertEqual(meta["language"], "python")
            self.assertEqual(meta["requests"], len(fx["turns"]))
            self.assertEqual(meta["max_prompt"], 4500)
            self.assertEqual(meta["streams"], 3)
            table = replay_cases.fixtures_table([meta])
            self.assertIn("a bug hunt over a small package", table)
            self.assertIn("agent", table.splitlines()[0])

    def test_metadata_in_a_sidecar_is_used_when_the_fixture_has_none(self):
        with tempfile.TemporaryDirectory() as d:
            path = write_fixture(synthetic_fixture(), d, "py-refactor-1.json.gz")
            with open(os.path.join(d, "py-refactor-1.checks.json"), "w", encoding="utf-8") as f:
                json.dump({"title": "Python refactor", "agent": "omp", "language": "python"}, f)
            meta = replay_cases.fixture_meta(path)
            self.assertEqual(meta["title"], "Python refactor")
            self.assertEqual(meta["agent"], "omp")
            self.assertEqual(meta["language"], "python")
            self.assertIsNone(meta["description"])  # nothing in the sidecar describes it further

    def test_the_fixture_own_keys_win_over_the_sidecar(self):
        meta = replay_cases.fixture_meta({"turns": [], "description": "the fixture says",
                                         "checks": {"description": "the sidecar says", "agent": "omp"}})
        self.assertEqual(meta["description"], "the fixture says")
        self.assertEqual(meta["agent"], "omp")
        meta = replay_cases.fixture_meta({"turns": []})  # no `checks` key at all: no crash, no metadata
        self.assertIsNone(meta["title"])
        self.assertIsNone(meta["agent"])

    def test_the_description_cell_falls_back_to_title_then_summary(self):
        rows = [{"name": "named", "title": "the title", "description": "the description", "summary": "main 1",
                 "requests": 1, "max_prompt": 10, "streams": 1, "model": "m", "agent": "omp", "language": "python"},
                {"name": "titled", "title": "only its title", "description": None, "summary": "main 2",
                 "requests": 2, "max_prompt": 20, "streams": 1, "model": None, "agent": None, "language": None},
                {"name": "bare", "title": None, "description": None, "summary": "main 3",
                 "requests": 3, "max_prompt": 30, "streams": 1, "model": None, "agent": None, "language": None}]
        table = replay_cases.fixtures_table(rows)
        self.assertIn("the description", table)
        self.assertIn("only its title", table)  # no description: the title, not the derived counts
        self.assertIn("main 3", table)          # no title either: the derived summary
        self.assertNotIn("main 2", table)

    def test_a_model_missing_from_a_fixture_still_shows_one(self):
        with tempfile.TemporaryDirectory() as d:
            fx = synthetic_fixture()
            fx.pop("model", None)
            path = write_fixture(fx, d, "no-model.json.gz")
            meta = replay_cases.fixture_meta(path)
            self.assertEqual(meta["model"], "recorded-model")  # read off the requests themselves
            self.assertIsNone(meta["recorded_model"])

    def test_the_cli_lists_the_shipped_fixtures(self):
        code, out, err = run(["--list-fixtures"])
        self.assertIsNone(code, err)
        self.assertIn("conv-3", out)
        self.assertIn("judge", out)
        self.assertIn("470", out)

    def test_the_cli_lists_a_temp_fixtures_folder(self):
        with tempfile.TemporaryDirectory() as d:
            fx = synthetic_fixture()
            fx["description"] = "the second fixture"
            fx["agent"] = "omp"
            fx["language"] = "python"  # only a fixture that carries them brings the columns up
            write_fixture(fx, d, "py-refactor-1.json.gz")
            with open(os.path.join(d, "broken.json.gz"), "w", encoding="utf-8") as f:  # a fixture that will not load
                f.write("not json")
            with mock.patch.object(paths, "FIXTURES_DIR", d):
                code, out, err = run(["--list-fixtures"])
            self.assertIsNone(code, err)
            self.assertIn("py-refactor-1", out)
            self.assertIn("the second fixture", out)
            header = out.splitlines()[1]  # the table's own header row, below the "fixtures:" line
            self.assertIn("agent", header)
            self.assertIn("language", header)  # those columns appear once a fixture carries them
            self.assertIn("broken.json.gz: skipped", err)  # present but unreadable says so instead of vanishing
            self.assertNotIn("broken", out)  # ... and it is still not a row, and not a crash


class Presets(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.fx, _ = build_fx(synthetic_fixture(), self.tmp.name)

    def counts(self, preset, fixture_path=None):
        p = presets.PRESETS[preset]
        fixture = replay_cases.load_fixture(fixture_path or self.fx)
        return replay_cases.select_entries(
            fixture, max_context=presets.parse_max_context(p["max_context"]), no_subagents=p["no_subagents"],
            turns=presets.selection_turns(preset, fixture_path or self.fx))

    def test_size_presets_apply_to_any_fixture(self):
        self.assertEqual(len(self.counts("small")), 4)  # the compaction and epoch 1 stay out, as everywhere
        self.assertEqual(len(self.counts("large")), 4)
        self.assertEqual(len(self.counts("quickstart")), 5)  # requests 1-5 of the selection, compaction included
        self.assertEqual(presets.preset_size("small", self.fx), (4, "3.9k"))
        self.assertIn("requests 1-5", presets.preset_line("quickstart", self.fx))
        self.assertIsNone(presets.selection_turns("large", self.fx))

    def test_the_compaction_preset_follows_another_fixture_to_its_compaction(self):
        turns = presets.selection_turns("compaction", self.fx)
        self.assertEqual(turns, (1, 7))  # its compaction is the 5th main request, and only 7 requests exist
        self.assertEqual(presets.preset_size("compaction", self.fx), (7, "4.4k"))
        self.assertIn("requests 1-7", presets.preset_line("compaction", self.fx))
        self.assertEqual(presets.selection_turns("compaction"), (1, 217))  # the shipped fixture keeps its landmark

    def test_a_fixture_without_a_compaction_says_which_preset_needs_one(self):
        fx, _ = build_fx(without_compaction(synthetic_fixture()), self.tmp.name, "no-compaction.json.gz")
        with self.assertRaises(UserError) as cm:
            presets.preset_size("compaction", fx)
        message = str(cm.exception)
        self.assertIn("no-compaction.json.gz", message)
        self.assertIn("runs up to the compaction call", message)
        self.assertIn("--preset main", message)
        with self.assertRaises(UserError) as cm:
            presets.preset_line("compaction", fx)
        self.assertIn("has none", str(cm.exception))


class Sidecars(unittest.TestCase):
    """tools/build_checks.py matches reference states to a fixture by the sha256 their header records."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = self.tmp.name
        self.fx, self.sha = build_fx(synthetic_fixture(), self.dir)
        self.fx2, self.sha2 = build_fx(without_compaction(synthetic_fixture()), self.dir, "other.json.gz")
        self.refs = os.path.join(self.dir, "refs")
        os.makedirs(self.refs)
        turns = replay_cases.load_fixture(self.fx)["turns"]
        self.cid = replay_cases.case_id(1, turns[0])
        self.r1 = self.make_ref("r1.jsonl", self.sha, "model-a")
        self.r2 = self.make_ref("r2.jsonl", self.sha, "model-b")
        self.r_other = self.make_ref("r-other.jsonl", self.sha2, "model-c")
        self.r_no_fixture = self.make_ref("r-no-fixture.jsonl", None, "model-d")

    def make_ref(self, name, sha, model):
        header = {"type": "run", "schema": 1, "suite": "coding", "model": model,
                  "started_at": "2026-11-20T10:00:00+00:00"}
        if sha:
            header["fixture"] = {"file": os.path.basename(self.fx), "sha256": sha}
        return ref_state(os.path.join(self.refs, name), header, [(self.cid, "read", {"path": "a.py"})])

    def run_main(self, *argv, checks=None):
        out, err = io.StringIO(), io.StringIO()
        args = list(argv)
        if checks:
            args += ["--checks", checks]
        args += sorted(os.path.join(self.refs, f) for f in os.listdir(self.refs) if f.endswith(".jsonl"))
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = build_checks.main(args)
        return rc, out.getvalue(), err.getvalue()

    def test_only_the_refs_on_the_fixture_are_used(self):
        checks = os.path.join(self.dir, "py-refactor-1.checks.json")
        rc, out, err = self.run_main("--fixture", self.fx, checks=checks)
        self.assertEqual(rc, 0, err)
        self.assertIn("from 2 reference runs", out)
        with open(checks, encoding="utf-8") as f:
            data = json.load(f)
        self.assertEqual(data["fixture_sha256"], self.sha)
        self.assertEqual(data["accepted_ref_files"], ["r1.jsonl", "r2.jsonl"])
        self.assertIn("look", data["accepted"]["main/0/turn/0"])  # two models read, so reading is accepted

    def test_a_fixture_with_too_few_reference_runs_of_its_own_is_an_error(self):
        with self.assertRaises(SystemExit) as cm:
            self.run_main("--fixture", self.fx2)
        self.assertEqual(cm.exception.code, 2)
        self.assertFalse(os.path.exists(replay_cases.checks_path(self.fx2)))

    def test_without_fixture_every_fixture_with_refs_of_its_own_writes_its_sidecar(self):
        with mock.patch.object(paths, "FIXTURES_DIR", self.dir):
            rc, out, err = self.run_main()
        self.assertEqual(rc, 0, err)
        self.assertIn(replay_cases.checks_path(self.fx), out)
        self.assertNotIn(replay_cases.checks_path(self.fx2), out)
        self.assertIn("other: 1 of 4 reference runs are on this fixture", err)
        self.assertFalse(os.path.exists(replay_cases.checks_path(self.fx2)))  # nothing was ever written for it
        with open(replay_cases.checks_path(self.fx), encoding="utf-8") as f:
            data = json.load(f)
        self.assertEqual(data["accepted_ref_files"], ["r1.jsonl", "r2.jsonl"])

    def test_the_sidecar_of_a_fixture_that_lost_its_refs_is_left_alone(self):
        sidecar = replay_cases.checks_path(self.fx2)
        with open(sidecar, "w", encoding="utf-8") as f:
            f.write("KEEP\n")
        with mock.patch.object(paths, "FIXTURES_DIR", self.dir):
            rc, _, err = self.run_main()
        self.assertEqual(rc, 0, err)
        with open(sidecar, encoding="utf-8") as f:
            self.assertEqual(f.read(), "KEEP\n")

    def test_one_unreadable_fixture_does_not_stop_the_others(self):
        """The `--fixture`-less rebuild (`make add-ref` runs it): a fixture whose bytes will not load, with reference
        runs of its own, is named on stderr and passed over, the fixtures after it still get their sidecars, and the
        run still exits non-zero."""
        broken = os.path.join(self.dir, "z-broken.json.gz")
        with gzip.open(broken, "wb") as f:  # half-written: it hashes fine and will not load
            f.write(b'{"turns": [{"label": "main/e0", "stream": "mai')
        broken_sha = state.file_sha256(broken)
        for i, model in enumerate(("model-e", "model-f")):
            self.make_ref("r-broken-%d.jsonl" % i, broken_sha, model)
        after, after_sha = build_fx(without_compaction(synthetic_fixture()), self.dir, "zz-after.json.gz")
        for i, model in enumerate(("model-g", "model-h")):
            self.make_ref("r-after-%d.jsonl" % i, after_sha, model)
        with mock.patch.object(paths, "FIXTURES_DIR", self.dir):
            rc, out, err = self.run_main()
        self.assertEqual(1, rc)
        self.assertIn("z-broken: no sidecar written", err)
        self.assertIn(replay_cases.checks_path(self.fx), out)  # the one before it was rewritten
        self.assertIn(replay_cases.checks_path(after), out)  # and the ones after it were not lost with it
        self.assertTrue(os.path.isfile(replay_cases.checks_path(after)))

    def test_add_ref_refuses_the_first_reference_run_of_a_new_fixture_without_copying_it(self):
        """A fixture's sidecar needs 2 reference runs of its own; adding the first run of a new fixture cannot get
        one, so the run is refused before the copy: nothing lands in the refs folder, the source stays the regular
        file it was, and the next try does not answer "already exists"."""
        _, sha = build_fx(without_compaction(synthetic_fixture()), self.dir, "solo.json.gz")
        src = os.path.join(self.dir, "solo-run.jsonl")
        ref_state(src, {"type": "run", "schema": 1, "suite": "coding", "model": "model-i", "backend": "localhost:1",
                        "endpoint": "http://localhost:1/v1", "argv": [],
                        "fixture": {"file": "solo.json.gz", "sha256": sha}},
                  [(self.cid, "read", {"path": "a.py"})])
        hosts = os.path.join(self.dir, "hosts.json")
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(paths, "FIXTURES_DIR", self.dir), mock.patch.object(state, "FIXTURES_DIR", self.dir):
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                rc = add_ref.main(["--hosts", hosts, "--refs-dir", self.refs, "--states-dir", self.dir, src])
        self.assertEqual(rc, 2, err.getvalue())
        self.assertIn("need at least 2 reference states on fixture solo", err.getvalue())
        self.assertFalse(os.path.exists(os.path.join(self.refs, "solo-run.jsonl")))  # not half-added
        self.assertFalse(os.path.islink(src))  # and the source was never made into a symlink
        self.assertFalse(os.path.isdir(os.path.join(self.dir, "review")))

    def test_add_ref_rebuilds_the_sidecar_of_the_fixture_the_run_was_on(self):
        src = os.path.join(self.dir, "run.jsonl")
        ref_state(src, {"type": "run", "schema": 1, "suite": "coding", "model": "model-e", "backend": "localhost:1",
                        "endpoint": "http://localhost:1/v1", "argv": [],
                        "fixture": {"file": "other.json.gz", "sha256": self.sha2}},
                  [(self.cid, "read", {"path": "a.py"})])
        hosts = os.path.join(self.dir, "hosts.json")
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(paths, "FIXTURES_DIR", self.dir), \
                mock.patch.object(state, "FIXTURES_DIR", self.dir):  # so the fixture the header names is found
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                rc = add_ref.main(["--hosts", hosts, "--refs-dir", self.refs, "--states-dir", self.dir, src])
        self.assertEqual(rc, 0, err.getvalue())
        sidecar = replay_cases.checks_path(self.fx2)
        self.assertTrue(os.path.isfile(sidecar), err.getvalue())
        with open(sidecar, encoding="utf-8") as f:
            data = json.load(f)
        self.assertEqual(data["fixture_sha256"], self.sha2)
        self.assertEqual(data["accepted_ref_files"], ["r-other.jsonl", "run.jsonl"])
        self.assertIn(replay_cases.checks_path(self.fx2), out.getvalue())  # the run's own fixture's sidecar moved
        self.assertNotIn(replay_cases.checks_path(self.fx), out.getvalue())  # and only that one

    def test_add_ref_refuses_to_guess_when_the_run_records_no_fixture_it_can_find(self):
        src = os.path.join(self.dir, "smoke.jsonl")
        ref_state(src, {"type": "run", "schema": 1, "suite": "smoke", "model": "model-f", "backend": "localhost:1",
                        "endpoint": "http://localhost:1/v1", "argv": []}, [(self.cid, "read", {"path": "a.py"})])
        hosts = os.path.join(self.dir, "hosts.json")
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = add_ref.main(["--hosts", hosts, "--refs-dir", os.path.join(self.dir, "refs2"),
                               "--states-dir", self.dir, src])
        self.assertEqual(rc, 1)
        self.assertIn("no fixture that can be found", err.getvalue())


class UnmappedToolWarning(unittest.TestCase):
    """tools/build_checks.py's line about the tools a recording calls that its fixture's vocabulary does not
    cover: the right names with the right counts, on the names the vocabulary covers (its aliases included),
    driven by the fixture's own block, and silent for the shipped fixtures."""

    def warning(self, names, checks=None, fixture_path=FIXTURE):
        fixture = {"turns": [{"kind": "turn", "recorded_answer": {"tool_calls": [
            {"function": {"name": n, "arguments": "{}"}} for n in names]}}]}
        vocab = vocabulary.Vocabulary.from_checks(checks or {})
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            build_checks._warn_unmapped(fixture, fixture_path, vocab, replay_cases.checks_path(fixture_path))
        return err.getvalue()

    def test_it_names_the_tools_with_their_call_counts(self):
        text = self.warning(["WebSearch", "WebSearch", "TaskOutput"])   # none of these is in omp's table
        self.assertIn("conv-3: 3 tool calls from tools this fixture's vocabulary does not cover", text)
        self.assertIn("WebSearch ×2, TaskOutput ×1", text)               # most called first
        self.assertIn('add them to the "vocabulary" block of', text)
        self.assertIn("conv-3.checks.json", text)
        self.assertEqual(self.warning([]), "")                          # a covered fixture says nothing

    def test_it_counts_canonical_names_and_never_asks_for_an_alias(self):
        # omp's table carries these as aliases of read/bash, so the builder must not ask for them by hand
        self.assertEqual(self.warning(["read_file", "read_file", "read", "run_shell_command"]), "")
        # and a vocabulary that names neither the tool nor the alias is asked for the names the recording used
        text = self.warning(["read_file", "read_file", "read", "run_shell_command"],
                            checks={"vocabulary": {"tools": {}}})
        self.assertIn("read_file ×2, read ×1, run_shell_command ×1", text)

    def test_it_follows_the_fixtures_own_block(self):
        # the built-in omp table covers `read`; a block that names other tools instead warns about it, and a
        # block that names `read` covers it
        text = self.warning(["read"], checks={"vocabulary": {"tools": {"Read": {"category": "look"}}}})
        self.assertIn("read ×1", text)
        self.assertEqual(self.warning(["read"], checks={"vocabulary": {"tools": {
            "read": {"category": "look"}}}}), "")

    def test_the_coding_fixture_warns_of_nothing(self):
        # conv-3's recording uses exactly omp's tools, so a rebuild of its sidecar is silent
        fixture = replay_cases.load_fixture(FIXTURE)
        vocab = vocabulary.Vocabulary.from_checks(fixture.get("checks") or {})
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            build_checks._warn_unmapped(fixture, FIXTURE, vocab, replay_cases.checks_path(FIXTURE))
        self.assertEqual(err.getvalue(), "")

    def test_a_fixture_with_another_agents_tools_names_them(self):
        # the judge fixture is a match-judge prompt with tools of its own; its sidecar names no vocabulary, so
        # the builder still says which calls it cannot classify
        fixture = replay_cases.load_fixture(JUDGE)
        vocab = vocabulary.Vocabulary.from_checks(fixture.get("checks") or {})
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            build_checks._warn_unmapped(fixture, JUDGE, vocab, replay_cases.checks_path(JUDGE))
        text = err.getvalue()
        self.assertIn("judge:", text)
        self.assertIn("vocabulary", text)
        for name in ("fdc_get", "fdc_search", "macro_variance_check"):
            self.assertIn("%s ×1" % name, text, text)


class StateNames(unittest.TestCase):
    INFO = {"kind": "splash", "version": "1a2b"}

    def name(self, suite="coding", **kw):
        return os.path.basename(state.default_path("/nonexistent", self.INFO, "m", suite, **kw))

    def test_a_run_on_the_suites_own_fixture_is_named_as_always(self):
        self.assertRegex(self.name(), r"^splash-1a2b_m_coding_\d{8}-\d{6}\.jsonl$")
        self.assertRegex(self.name(preset="large", request={"temperature": 0.6}),
                         r"^splash-1a2b_m_coding-large_t0\.6_\d{8}-\d{6}\.jsonl$")
        self.assertRegex(self.name(fixture=replay_cases.default_fixture("coding")),
                         r"^splash-1a2b_m_coding_\d{8}-\d{6}\.jsonl$")
        self.assertNotIn("@", self.name(suite="judge", fixture=replay_cases.default_fixture("judge")))

    def test_a_run_on_another_fixture_names_it(self):
        self.assertRegex(self.name(preset="large", fixture="/tmp/builds/py-refactor-1.json.gz"),
                         r"^splash-1a2b_m_coding-large@py-refactor-1_\d{8}-\d{6}\.jsonl$")
        self.assertRegex(self.name(fixture="/tmp/My Fixture v2.json"), r"^splash-1a2b_m_coding@My-Fixture-v2_\d{8}")
        self.assertRegex(self.name(suite="judge", fixture="/tmp/builds/py-refactor-1.json.gz"), r"@py-refactor-1_")


class ShippedRuns(unittest.TestCase):
    """A shipped reference run or sample is still a name away, and still shows clean."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def candidates(self, folder):
        """[(stem, name)] of the states in `folder` whose stem no other shipped state has as a substring."""
        names = sorted(n for n in os.listdir(folder) if n.endswith(".jsonl"))
        self.assertTrue(names, folder)
        others = [] if folder == paths.SAMPLES_DIR else sorted(
            n for n in os.listdir(paths.SAMPLES_DIR) if n.endswith(".jsonl"))
        for name in names:
            stem = name[:-len(".jsonl")]
            if sum(1 for n in names + others if stem in n) == 1:
                yield stem, name

    def first_candidate(self, folder):
        for pair in self.candidates(folder):
            return pair
        self.fail("no shipped state name in %s is unique without its suffix" % folder)

    def resolve(self, stem):
        return resolve_state(stem, states_dir=self.tmp.name, refs_dir=paths.REFS_DIR, samples_dir=paths.SAMPLES_DIR)

    def test_a_ref_resolves_by_its_stem(self):
        stem, name = self.first_candidate(paths.REFS_DIR)
        self.assertEqual(os.path.basename(self.resolve(stem)), name)

    def test_a_sample_resolves_by_its_stem(self):
        stem, name = self.first_candidate(paths.SAMPLES_DIR)
        self.assertEqual(os.path.basename(self.resolve(stem)), name)

    def quickstart_stem(self):
        """The name of a shipped quickstart sample, short enough to show in a test, minus its suffix."""
        for stem, name in self.candidates(paths.SAMPLES_DIR):
            if "quickstart" in name:
                return stem, name
        self.fail("no quickstart sample among the shipped ones")

    def test_showing_a_shipped_sample_by_its_name_is_clean(self):
        stem, name = self.quickstart_stem()
        code, out, err = run(["--state", stem, "--no-mdcat"])
        self.assertIsNone(code, err)
        self.assertTrue(out.strip())
        self.assertNotIn("warning:", err)  # its fixture is found, and re-grades without a complaint


class FixturesDirTest(unittest.TestCase):
    # passes-at-base: moved here unchanged from test_polish or test_review_fixes
    def test_default_fixtures_resolve_under_fixtures_dir(self):
        from unittest import mock

        from bench import paths, presets
        from bench.cases import replay
        with tempfile.TemporaryDirectory() as d, mock.patch.object(paths, "FIXTURES_DIR", d):
            for suite in ("coding", "judge"):
                self.assertEqual(os.path.dirname(replay.default_fixture(suite)), d)
            seen = []
            with mock.patch.object(replay, "load_fixture", side_effect=lambda p: seen.append(p) or {}):
                presets._FIXTURE_CACHE.clear()
                # The accessor pair a preset run uses: resolve the fixture path, then load it. Only through
                # _fixture_path does the patched paths.FIXTURES_DIR get into the path load_fixture is called with.
                presets._get_fixture(presets._fixture_path("large"))
                presets._FIXTURE_CACHE.clear()
            self.assertEqual(seen, [os.path.join(d, "conv-3.json.gz")])


if __name__ == "__main__":
    unittest.main()
