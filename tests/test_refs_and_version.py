"""--server-version, state-name resolution (states/ + fixtures/refs), add_ref symlinks, triage of reference
symlinks, and what the reference set behind a sidecar is worth (tools/ref_report.py)."""
import contextlib
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
import add_ref  # noqa: E402
import build_checks  # noqa: E402 needs sys.path set above
import isolation  # noqa: E402,F401
import ref_report  # noqa: E402 sys.path is set above
import triage_states  # noqa: E402
from test_fixtures import CONV3_DESCRIPTION  # noqa: E402 the shipped fixture's pinned description
from test_replay import call, synthetic_fixture, write_fixture  # noqa: E402 sys.path is set above
from test_state import SplashLike, behaviour, lines, run_main  # noqa: E402

import replay_bench  # noqa: E402
from bench import backend, paths, results, state, utils  # noqa: E402 the repo root is put on sys.path above
from bench.cases import replay, vocabulary  # noqa: E402 the repo root is put on sys.path above
from bench.resume import RESUME_PRESENTATION, resolve_state  # noqa: E402
from bench.utils import UserError  # noqa: E402


def touch(path, text="{}\n"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)
    return path


class ServerVersion(unittest.TestCase):
    def test_override_keeps_detected_as_build_id(self):
        info = {"kind": "splash", "version": "1a2b3c4d", "build": "src-x"}
        backend.apply_version_override(info, "1.6.0-m1")
        self.assertEqual((info["version"], info["build_id"]), ("1.6.0-m1", "1a2b3c4d"))

    def test_existing_build_id_and_same_value_and_none(self):
        info = {"version": "a", "build_id": "keep"}
        backend.apply_version_override(info, "2")
        self.assertEqual((info["version"], info["build_id"]), ("2", "keep"))
        info = {"version": "2"}
        backend.apply_version_override(info, "2")
        self.assertNotIn("build_id", info)
        info = {"version": None}
        backend.apply_version_override(info, "2")
        self.assertNotIn("build_id", info)
        self.assertIsNone(backend.apply_version_override(None, "2"))
        self.assertEqual(backend.apply_version_override({"version": "a"}, None), {"version": "a"})

    def test_classified_presentation(self):
        self.assertIn("server_version", RESUME_PRESENTATION)

    def test_bad_value_rejected(self):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            replay_bench.main(["--server-version", "a b"])

    def test_end_to_end_header_and_file_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = write_fixture(synthetic_fixture(), tmp)
            states = os.path.join(tmp, "states")
            with mock.patch.object(replay_bench, "STATES_DIR", states), SplashLike(behaviour) as srv:
                run_main("--suite", "coding", "--fixture", fixture, "--endpoint", srv.url, "--no-mdcat",
                         "--server-version", "1.6.0-m1")
            (name,) = os.listdir(states)
            self.assertTrue(name.startswith("splash-1.6.0-m1_"), name)
            server = lines(os.path.join(states, name))[0]["server"]
            self.assertEqual((server["version"], server["build_id"]), ("1.6.0-m1", "1a2b3c4d"))


class ResolveState(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.states = os.path.join(self.tmp.name, "states")
        self.refs = os.path.join(self.tmp.name, "fixtures", "refs")
        self.samples = os.path.join(self.tmp.name, "fixtures", "samples")
        os.makedirs(self.states)
        os.makedirs(self.refs)
        os.makedirs(self.samples)
        self.baselines = os.path.join(self.tmp.name, "fixtures", "baselines")
        os.makedirs(self.baselines)

    def res(self, name):
        return resolve_state(name, states_dir=self.states, refs_dir=self.refs, samples_dir=self.samples,
                             baselines_dir=self.baselines)

    def test_samples_are_searched_last(self):
        s = touch(os.path.join(self.samples, "sample-one.jsonl"))
        r = touch(os.path.join(self.refs, "same-name.jsonl"))
        touch(os.path.join(self.samples, "same-name.jsonl"))
        self.assertEqual(self.res("sample-one.jsonl"), s)
        self.assertEqual(self.res("sample-o"), s)
        self.assertEqual(self.res("same-name.jsonl"), r)  # exact names: states/, refs/, then samples/
        with self.assertRaises(UserError) as cm:
            self.res("same-")  # substring: every directory counts, ambiguity lists them
        self.assertIn("refs", str(cm.exception))
        self.assertIn("samples", str(cm.exception))

    def test_exact_names_in_both_dirs(self):
        a = touch(os.path.join(self.states, "a-one.jsonl"))
        r = touch(os.path.join(self.refs, "r-one.jsonl"))
        self.assertEqual(self.res("a-one.jsonl"), a)
        self.assertEqual(self.res("r-one.jsonl"), r)
        self.assertEqual(self.res(a), a)

    def test_unique_prefix_and_substring(self):
        touch(os.path.join(self.states, "llamacpp-b1_qwen_20261108.jsonl"))
        r = touch(os.path.join(self.refs, "splash-1.6.0-m1_glimmer_20261107.jsonl"))
        self.assertEqual(self.res("splash"), r)
        self.assertTrue(self.res("qwen").endswith("llamacpp-b1_qwen_20261108.jsonl"))

    def test_ambiguous_lists_candidates(self):
        touch(os.path.join(self.states, "x-1.jsonl"))
        touch(os.path.join(self.refs, "x-2.jsonl"))
        with self.assertRaises(UserError) as cm:
            self.res("x-")
        self.assertIn("ambiguous", str(cm.exception))
        self.assertIn("x-1.jsonl", str(cm.exception))
        self.assertIn("x-2.jsonl", str(cm.exception))

    @unittest.skipUnless(os.name == "posix", "os.symlink needs a privilege on Windows; tools/add_ref.py links on POSIX")
    def test_symlink_and_target_count_once(self):
        r = touch(os.path.join(self.refs, "ref-a.jsonl"))
        os.symlink(os.path.relpath(r, self.states), os.path.join(self.states, "ref-a.jsonl"))
        self.assertTrue(self.res("ref-a").endswith("ref-a.jsonl"))
        self.assertEqual(os.path.realpath(self.res("ref-")), os.path.realpath(r))

    def test_plain_and_gzipped_names_are_one_name(self):
        gz = touch(os.path.join(self.refs, "run-a_t0.jsonl.gz"))
        for name in ("run-a_t0", "run-a_t0.jsonl", "run-a_t0.jsonl.gz", "run-a"):
            self.assertEqual(self.res(name), gz, name)

    def test_both_extensions_present_the_plain_file_wins(self):
        plain = touch(os.path.join(self.refs, "run-b.jsonl"))
        touch(os.path.join(self.refs, "run-b.jsonl.gz"))
        for name in ("run-b", "run-b.jsonl", "run-b.jsonl.gz"):
            self.assertEqual(self.res(name), plain, name)

    def test_a_path_without_or_with_the_other_extension_resolves(self):
        gz = touch(os.path.join(self.refs, "run-d.jsonl.gz"))
        old = os.getcwd()
        os.chdir(self.tmp.name)
        self.addCleanup(os.chdir, old)
        rel = os.path.join("fixtures", "refs", "run-d")   # a relative path as typed before gzipping
        for typed in (rel + ".jsonl", rel):
            self.assertEqual(os.path.realpath(self.res(typed)), os.path.realpath(gz), typed)

    # passes-at-base: BASE had no .gz spellings to shadow or double
    def test_a_file_in_the_current_directory_does_not_shadow_the_states_folder(self):
        wanted = touch(os.path.join(self.states, "ghi.jsonl"))
        old = os.getcwd()
        os.chdir(self.tmp.name)
        self.addCleanup(os.chdir, old)
        touch(os.path.join(self.tmp.name, "ghi.jsonl.gz"))
        self.assertEqual(self.res("ghi.jsonl"), wanted)

    # passes-at-base: BASE had no .gz spellings to shadow or double
    def test_a_substring_matching_both_extensions_is_one_state_and_the_plain_one(self):
        plain = touch(os.path.join(self.refs, "run-c_t0_20261101.jsonl"))
        touch(os.path.join(self.refs, "run-c_t0_20261101.jsonl.gz"))
        self.assertEqual(self.res("run-c_t0"), plain)

    def test_a_missing_sample_says_it_may_be_in_the_checkout_only(self):
        touch(os.path.join(self.samples, "kept_coding-quickstart_t0.6.jsonl.gz"))
        with mock.patch.object(paths, "is_checkout", return_value=False):
            with self.assertRaises(UserError) as cm:
                self.res("some-coding-large_t0.6_2026.jsonl")
        self.assertIn("git checkout only", str(cm.exception))
        self.assertIn("github.com/ghisguth/agent-replay-benchmark/tree/main/fixtures/samples", str(cm.exception))

    def test_not_found_with_hint(self):
        touch(os.path.join(self.refs, "something.jsonl"))
        with self.assertRaises(UserError) as cm:
            self.res("nothing-like-it")
        self.assertIn("state file not found", str(cm.exception))
        with self.assertRaises(UserError) as cm:
            self.res("somethin.jsnl")
        self.assertIn("did you mean", str(cm.exception))


class AddRefLink(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.states = os.path.join(self.tmp.name, "states")
        self.refs = os.path.join(self.tmp.name, "fixtures", "refs")
        os.makedirs(self.refs)
        self.src = touch(os.path.join(self.states, "x.jsonl"), "orig\n")
        self.dest = touch(os.path.join(self.refs, "x.jsonl"), "scrubbed\n")

    @unittest.skipUnless(os.name == "posix", "os.symlink needs a privilege on Windows; tools/add_ref.py links on POSIX")
    def test_a_gzipped_copy_is_linked_under_its_own_name(self):
        gz = touch(os.path.join(self.refs, "x.jsonl.gz"), "gz\n")
        kept = add_ref.link_source(self.src, gz, self.states)
        link = os.path.join(self.states, "x.jsonl.gz")   # a link named x.jsonl would be read as plain text
        self.assertTrue(os.path.islink(link))
        self.assertFalse(os.path.exists(self.src))
        self.assertTrue(os.path.isfile(kept))

    @unittest.skipUnless(os.name == "posix", "os.symlink needs a privilege on Windows; tools/add_ref.py links on POSIX")
    def test_regular_file_is_replaced_by_relative_symlink(self):
        kept = add_ref.link_source(self.src, self.dest, self.states)
        self.assertEqual(kept, os.path.join(self.states, "review", "refs-originals", "x.jsonl"))
        self.assertTrue(os.path.islink(self.src))
        self.assertFalse(os.path.isabs(os.readlink(self.src)))
        with open(self.src) as f:
            self.assertEqual(f.read(), "scrubbed\n")
        with open(kept) as f:
            self.assertEqual(f.read(), "orig\n")

    @unittest.skipUnless(os.name == "posix", "os.symlink needs a privilege on Windows; tools/add_ref.py links on POSIX")
    def test_skips_symlink_and_outside_states(self):
        add_ref.link_source(self.src, self.dest, self.states)
        self.assertIsNone(add_ref.link_source(self.src, self.dest, self.states))
        out = touch(os.path.join(self.tmp.name, "elsewhere", "y.jsonl"))
        self.assertIsNone(add_ref.link_source(out, self.dest, self.states))
        self.assertFalse(os.path.islink(out))

    def test_main_dry_run_leaves_source(self):
        with contextlib.redirect_stdout(io.StringIO()):
            rc = add_ref.main(["--dry-run", "--hosts", os.path.join(self.tmp.name, "h.json"), "--refs-dir", self.refs,
                               "--states-dir", self.states, "--force", self.src])
        self.assertEqual(rc, 0)
        self.assertFalse(os.path.islink(self.src))

    def test_main_refuses_an_own_compaction_run(self):
        """Such a run continues after its compaction on a summary that run itself wrote, so the requests past it are
        another history than the fixture's: refused before anything is written, --force and an existing destination
        notwithstanding."""
        own = touch(os.path.join(self.states, "own.jsonl"),
                    json.dumps({"type": "run", "schema": 1, "suite": "coding", "model": "m", "preset": "full",
                                "selection": {"max_context": 200000, "own_compaction": True}}) + "\n" +
                    json.dumps({"type": "result", "id": "main/0/turn/0", "content": "", "eval_result": "PASS"}) + "\n")
        dest = touch(os.path.join(self.refs, "own.jsonl"), "left alone\n")
        checks = os.path.join(self.tmp.name, "fx.checks.json")
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            rc = add_ref.main(["--force", "--hosts", os.path.join(self.tmp.name, "h.json"), "--refs-dir", self.refs,
                               "--states-dir", self.states, "--checks", checks, own])
        self.assertEqual(rc, 1, err.getvalue())
        text = err.getvalue()
        self.assertIn("own compaction", text)
        self.assertIn("not a reference", text)
        self.assertIn("not added: %s" % own, text)
        with open(dest, encoding="utf-8") as f:
            self.assertEqual(f.read(), "left alone\n")     # --force does not reach a run that is never a reference
        self.assertFalse(os.path.islink(own))              # the source is left where it was, not symlinked
        self.assertFalse(os.path.exists(os.path.join(self.states, "review")))
        self.assertFalse(os.path.exists(checks))           # nothing was rebuilt

    def test_own_compaction_run_reads_the_header_only_and_never_raises(self):
        self.assertTrue(add_ref.own_compaction_run('{"selection": {"own_compaction": true}}\n'))
        self.assertFalse(add_ref.own_compaction_run('{"selection": {"own_compaction": false}}\n'))
        self.assertFalse(add_ref.own_compaction_run("orig\n"))                    # first line is not JSON at all
        self.assertFalse(add_ref.own_compaction_run("[1, 2]\n"))                  # JSON, but no header mapping
        self.assertFalse(add_ref.own_compaction_run('{"selection": "full"}\n'))   # the usual odd shape of it
        self.assertFalse(add_ref.own_compaction_run(""))


class TriageRefs(unittest.TestCase):
    @unittest.skipUnless(os.name == "posix", "os.symlink needs a privilege on Windows; tools/add_ref.py links on POSIX")
    def test_ref_symlink_shown_as_ref_and_review_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            states, refs = os.path.join(tmp, "states"), os.path.join(tmp, "refs")
            hdr = json.dumps({"type": "run", "suite": "smoke", "backend": "h:1", "model": "m"}) + "\n"
            r = touch(os.path.join(refs, "ref-a.jsonl"), hdr)
            os.makedirs(states)
            os.symlink(os.path.relpath(r, states), os.path.join(states, "ref-a.jsonl"))
            touch(os.path.join(states, "review", "refs-originals", "ref-a.jsonl"), hdr)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                triage_states.main(["--states-dir", states, "--refs-dir", refs])
            text = out.getvalue()
            self.assertIn("ref  ref-a.jsonl", text)
            self.assertNotIn("smoke", text)
            self.assertNotIn("unchanged", text)

    @unittest.skipUnless(os.name == "posix", "os.symlink needs a privilege on Windows; tools/add_ref.py links on POSIX")
    def test_sample_symlink_shown_as_sample(self):
        with tempfile.TemporaryDirectory() as tmp:
            states, samples = os.path.join(tmp, "states"), os.path.join(tmp, "samples")
            hdr = json.dumps({"type": "run", "suite": "smoke", "backend": "h:1", "model": "m"}) + "\n"
            r = touch(os.path.join(samples, "s-a.jsonl"), hdr)
            os.makedirs(states)
            os.symlink(os.path.relpath(r, states), os.path.join(states, "s-a.jsonl"))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                triage_states.main(["--states-dir", states, "--refs-dir", os.path.join(tmp, "refs"), "--samples-dir", samples])
            self.assertIn("sample  s-a.jsonl", out.getvalue())
            self.assertNotIn("smoke", out.getvalue())


class ShippedSidecarTargetsTests(unittest.TestCase):
    def test_shipped_sidecar_has_accepted_targets_and_rebuilds_byte_identically(self):
        """The hand-written display keys in `fixtures/conv-3.checks.json` are carried through a rebuild verbatim, in
        the order they were inserted: `build_checks` regenerates only the derived keys."""
        root = os.path.abspath(os.path.join(HERE, ".."))
        fx_path = os.path.join(root, "fixtures", "conv-3.json.gz")
        checks_path = os.path.join(root, "fixtures", "conv-3.checks.json")
        refs_dir = os.path.join(root, "fixtures", "refs")
        expected_ref_files = [utils.state_name(p) for p in utils.state_files(refs_dir)]

        checks = replay.load_checks(fx_path)
        self.assertIn("accepted_targets", checks)
        self.assertGreater(len(checks["accepted_targets"]), 400)
        self.assertEqual(checks.get("accepted_ref_files"), expected_ref_files)
        sample_entry = checks["accepted_targets"]["main/0/turn/0"]
        self.assertIn("tools", sample_entry)
        self.assertIn("bash", sample_entry["tools"])
        self.assertEqual(list(checks)[:4], ["title", "description", "agent", "language"])
        self.assertEqual(checks["title"], "Auto-wrong census (C# CLI)")
        self.assertEqual(checks["description"], CONV3_DESCRIPTION)
        self.assertEqual(checks["agent"], "omp")
        self.assertEqual(checks["language"], "csharp")

        with tempfile.TemporaryDirectory() as tmp:
            rebuilt = os.path.join(tmp, "conv-3.checks.json")
            with open(checks_path, "rb") as src, open(rebuilt, "wb") as dst:
                orig_bytes = src.read()
                dst.write(orig_bytes)
            with contextlib.redirect_stdout(io.StringIO()):
                rc = build_checks.main([
                    "--fixture", fx_path,
                    "--checks", rebuilt,
                    *utils.state_files(refs_dir),
                ])
            self.assertEqual(rc, 0)
            with open(rebuilt, "rb") as f:
                rebuilt_bytes = f.read()
            self.assertEqual(rebuilt_bytes, orig_bytes)
            self.assertEqual(list(json.loads(rebuilt_bytes))[:4], ["title", "description", "agent", "language"])

    def test_shipped_readme_numbers_block_is_the_generated_one(self):
        """The numbers block of fixtures/refs/README.txt is generated output: regenerating it from the shipped refs
        changes nothing, which is what keeps its disclosure line from drifting out of date."""
        root = os.path.abspath(os.path.join(HERE, ".."))
        fx_path = os.path.join(root, "fixtures", "conv-3.json.gz")
        refs_dir = os.path.join(root, "fixtures", "refs")
        paths = utils.state_files(refs_dir)
        rep = build_checks.report_of(fx_path, build_checks.read_refs(paths), build_checks.MIN_RUNS)
        with tempfile.TemporaryDirectory() as tmp:
            copy = os.path.join(tmp, "README.txt")
            shutil.copyfile(os.path.join(refs_dir, "README.txt"), copy)
            self.assertFalse(ref_report.write_readme(copy, rep))       # the shipped block is the generated one
        with open(os.path.join(refs_dir, "README.txt"), encoding="utf-8") as f:
            self.assertIn("is the recording's own", f.read())          # and it names the recording's model

    def test_add_ref_rebuilds_accepted_targets_and_ref_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            fx = write_fixture(synthetic_fixture(), tmp)
            fx_data = replay.load_fixture(fx)
            from bench import state
            fx_sha = state.file_sha256(fx)
            refs = os.path.join(tmp, "refs")
            hosts = os.path.join(tmp, "hosts.json")
            checks = os.path.join(tmp, "fx.checks.json")
            cids = [replay.case_id(i, e) for i, e in enumerate(fx_data["turns"], 1)]

            def make_ref(name, model):
                p = os.path.join(tmp, name)
                with open(p, "w", encoding="utf-8") as f:
                    f.write(json.dumps({
                        "type": "run", "schema": 1, "suite": "coding", "model": model,
                        "fixture": {"file": os.path.basename(fx), "sha256": fx_sha},
                    }) + "\n")
                    f.write(json.dumps({
                        "type": "result", "id": cids[0], "content": "", "eval_result": "PASS",
                        "tool_calls": [{"id": "c1", "type": "function",
                                        "function": {"name": "read", "arguments": '{"path": "a.py"}'}}],
                    }) + "\n")
                return p

            r1 = make_ref("r1.jsonl", "model-a")
            r2 = make_ref("r2.jsonl", "model-b")
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                rc = add_ref.main(["--hosts", hosts, "--refs-dir", refs, "--fixture", fx,
                                   "--checks", checks, r1, r2])
            self.assertEqual(rc, 0)
            with open(checks, encoding="utf-8") as f:
                data = json.load(f)
            self.assertEqual(data["accepted_ref_files"], ["r1.jsonl", "r2.jsonl"])
            self.assertIn("main/0/turn/0", data["accepted_targets"])
            self.assertIn("a.py", data["accepted_targets"]["main/0/turn/0"]["file"])


class RefSetReport(unittest.TestCase):
    """The report of a reference set on a synthetic fixture and its sidecar's `accepted_notes`."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = self.tmp.name
        fx = synthetic_fixture()
        fx["turns"][2]["prompt_tokens"] = 40000   # main_turn_2 into the 32-64k band, so the bands split
        for e in fx["turns"]:                     # a `change` call is a known tool, or a regrade fails it
            e["tools"].append({"type": "function", "function": {"name": "write", "description": "write",
                                                                "parameters": {"type": "object"}}})
        self.fx = write_fixture(fx, self.dir)
        self.fx_data = replay.load_fixture(self.fx)
        self.sha = state.file_sha256(self.fx)
        graded = [(pos, e) for pos, e in enumerate(self.fx_data["turns"], 1) if e.get("kind") != "compaction"]
        self.cids = [replay.case_id(pos, e) for pos, e in graded]

    def ref(self, name, model, ids, note=None, header=None, blocks=None):
        """A reference state file. `header` is merged over the default one (a file that records something odd there
        is a real thing to be robust about), `blocks` is a list of {case id: metrics} dicts written as one resume
        block each instead of the single all-PASS block `ids` builds."""
        path = os.path.join(self.dir, name)
        header_row = {"type": "run", "schema": 1, "suite": "coding", "model": model, "preset": "full",
                      "started_at": "2026-11-07T09:27:34+00:00", "request": {"temperature": 0.6},
                      "fixture": {"file": os.path.basename(self.fx), "sha256": self.sha}}
        if note:
            header_row["note"] = note
        if header:
            header_row.update(header)
        if blocks is None:
            blocks = [{cid: {"tool_calls": [call("read")]}} for cid in ids]
        lines = []                          # one header line per block: a resumed run holds one block per resume
        for block in blocks:
            lines.append(json.dumps(header_row))
            for cid, extra in block.items():
                row = {"type": "result", "id": cid, "content": "", "eval_result": "PASS"}
                row.update(extra)
                lines.append(json.dumps(row))
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        return path

    def own_ref(self, name, model="unsloth/Qwen3.8-Flash-Next-GGUF"):
        """A state file of this fixture whose header records `--own-compaction`. It reads a path no ordinary run
        reads, so a set that took it in is measurably different from one that did not."""
        blocks = [{cid: {"tool_calls": [call("read", '{"path": "from-own-run.py"}')]} for cid in self.cids}]
        return self.ref(name, model, self.cids, header={"selection": {"own_compaction": True}}, blocks=blocks)

    def run_blocks(self, name, model, verdicts):
        """One `matched` entry of `collect`, its blocks written by hand (no file, so nothing is re-graded):
        `verdicts` is one {case id: metrics} dict per block, exactly the shape `state.read_blocks` returns. The
        report's own classification is what this pins, and `state.read_blocks` would rewrite a stored WARN."""
        header = {"type": "run", "schema": 1, "suite": "coding", "model": model, "preset": "full",
                  "started_at": "2026-11-07T09:27:34+00:00", "request": {"temperature": 0.6},
                  "fixture": {"file": os.path.basename(self.fx), "sha256": self.sha}}
        return (name, header, [{"header": header, "results": v} for v in verdicts])

    def report(self, paths, min_runs=2):
        return self.report_runs(build_checks.read_refs(paths), min_runs)

    def report_runs(self, runs, min_runs=2):
        return ref_report.collect(self.fx, runs, vocabulary.Vocabulary.default(), min_runs,
                                  build_checks.model_key, build_checks.broken)

    def text(self, rep):
        """The printed report as text, for the lines that only exist once the numbers are said."""
        return "\n".join(str(b) for b in ref_report.blocks(rep))

    def snapshot(self):
        """{file: sha256} of everything under the scratch directory."""
        out = {}
        for root, _, names in os.walk(self.dir):
            for n in names:
                p = os.path.join(root, n)
                with open(p, "rb") as f:
                    out[os.path.relpath(p, self.dir)] = hashlib.sha256(f.read()).hexdigest()
        return out

    def test_coverage_buckets_models_per_turn(self):
        a = self.ref("a.jsonl", "Meta-Llama/Llama-3.3-70B:Q4_K_M", self.cids)              # covers everything
        b = self.ref("b.jsonl", "openai/gpt-5.1-codex", self.cids[3:])                     # misses the first three
        c = self.ref("c.jsonl", "anthropic/Claude-4-Sonnet", self.cids[6:])                # overlaps b on three
        rep = self.report([a, b, c])
        cov = rep["coverage"]
        self.assertEqual(rep["models"], ["claude-4-sonnet", "gpt-5.1-codex", "llama-3.3-70b"])
        self.assertEqual(rep["families"], ["claude", "gpt", "llama"])
        self.assertEqual(cov["total"]["turns"], 9)
        self.assertEqual((cov["total"]["0"], cov["total"]["1"], cov["total"]["2"], cov["total"]["3+"]),
                         (0, 3, 3, 3))
        self.assertEqual(cov["below_min"], 3)
        self.assertEqual(cov["at_least_min"], 6)
        self.assertEqual(cov["uncovered"], 0)
        self.assertEqual(cov["one_family"], 3)     # the three turns only the llama run answers
        self.assertEqual(cov["headline"], "3 of 9 turns are covered by fewer than 2 models: their accepted steps "
                                          "are the recording's only")
        cells = {(c["group"], c["band"]): c for c in cov["cells"]}
        self.assertEqual(sorted(cells), [("main", "0-32k"), ("main", "32-64k"), ("subagent", "0-32k")])
        self.assertEqual((cells[("main", "0-32k")]["turns"], cells[("main", "32-64k")]["turns"],
                          cells[("subagent", "0-32k")]["turns"]), (5, 1, 3))
        self.assertEqual(cov["total"]["post_compaction"], 2)          # the two main turns of epoch 1
        # the three turns only model a answers: one model, so the recording's step is all they can accept
        self.assertEqual([t["models"] for t in rep["turns"] if len(t["models"]) == 1],
                         [["llama-3.3-70b"], ["llama-3.3-70b"], ["llama-3.3-70b"]])

    def test_family_warning_one_family_present_two_absent(self):
        a = self.ref("a.jsonl", "unsloth/Qwen3.8-27B-GGUF:Q8_0", self.cids, note="MTP")
        b = self.ref("b.jsonl", "unsloth/Qwen3.8-Flash-Next-GGUF:UD-IQ1_S", self.cids)
        warn = "all reference models are of one family (qwen): accepted steps reflect that family's habits"
        matched = build_checks.read_refs([a, b])
        self.assertEqual(self.report([a, b])["warning"], warn)
        self.assertEqual(build_checks.family_notes(matched), [warn])
        c = self.ref("c.jsonl", "Meta-Llama/Llama-3.3-70B:Q4_K_M", self.cids)
        self.assertIsNone(self.report([a, c])["warning"])
        self.assertEqual(build_checks.family_notes(build_checks.read_refs([a, c])), [])
        for key, fam in (("qwen3.8-27b", "qwen"), ("qwen3.8-flash-next", "qwen"), ("llama-3.3-70b", "llama"),
                         ("chatglm-6b", "glm"), ("moonshot-k2", "kimi"), ("mixtral-8x22b", "mistral"),
                         ("codex-5.5-latest", "gpt"), ("some-model", "some")):
            self.assertEqual(ref_report.family(key), fam, key)

    def test_report_writes_nothing(self):
        a = self.ref("a.jsonl", "unsloth/Qwen3.8-27B-GGUF:Q8_0", self.cids)
        b = self.ref("b.jsonl", "unsloth/Qwen3.8-Flash-Next-GGUF:UD-IQ1_S", self.cids)
        checks = os.path.join(self.dir, "fx.checks.json")
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            build_checks.main(["--fixture", self.fx, "--checks", checks, a, b])
        before = self.snapshot()
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            rc = build_checks.main(["--report", "--fixture", self.fx, "--checks", checks, a, b])
        self.assertEqual(rc, 0)
        self.assertEqual(self.snapshot(), before)
        text = out.getvalue()
        needed = ["Runs", "Coverage by stream group and context band", "What the references add",
                  "Disagreement with the recording", "Discriminating power", "Raising coverage",
                  '"in line" can fail on', build_checks.family_notes(build_checks.read_refs([a, b]))[0]]
        for line in needed:
            self.assertIn(line, text)

    def test_report_json_is_the_same_data(self):
        a = self.ref("a.jsonl", "unsloth/Qwen3.8-27B-GGUF:Q8_0", self.cids)
        b = self.ref("b.jsonl", "unsloth/Qwen3.8-Flash-Next-GGUF:UD-IQ1_S", self.cids)
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            rc = build_checks.main(["--report", "--format", "json", "--fixture", self.fx, a, b])
        self.assertEqual(rc, 0)
        doc = json.loads(out.getvalue())
        rep = self.report([a, b])
        self.assertNotIn("turns", doc)
        self.assertEqual(doc["coverage"]["total"]["turns"], 9)
        self.assertEqual(doc["warning"], rep["warning"])
        self.assertEqual(len(doc["runs"]), 2)

    def test_accepted_notes_lands_and_derived_keys_do_not_move(self):
        a = self.ref("a.jsonl", "unsloth/Qwen3.8-27B-GGUF:Q8_0", self.cids)
        b = self.ref("b.jsonl", "unsloth/Qwen3.8-Flash-Next-GGUF:UD-IQ1_S", self.cids)
        c = self.ref("c.jsonl", "Meta-Llama/Llama-3.3-70B:Q4_K_M", self.cids)
        checks = os.path.join(self.dir, "fx.checks.json")
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            build_checks.main(["--fixture", self.fx, "--checks", checks, a, b])
        with open(checks, encoding="utf-8") as f:
            first = f.read()
        data = json.loads(first)
        self.assertEqual(data["accepted_notes"],
                         ["all reference models are of one family (qwen): accepted steps reflect that "
                          "family's habits"])
        derived = {k: json.dumps(data.get(k), sort_keys=True)
                   for k in ("accepted", "accepted_targets", "accepted_ref_files", "compaction")}
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            build_checks.main(["--fixture", self.fx, "--checks", checks, a, b])
        with open(checks, encoding="utf-8") as f:
            self.assertEqual(f.read(), first)                      # a rebuild does not move anything
        data = json.loads(first)
        self.assertEqual({k: json.dumps(data.get(k), sort_keys=True) for k in derived}, derived)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            build_checks.main(["--fixture", self.fx, "--checks", checks, a, b, c])
        with open(checks, encoding="utf-8") as f:
            data = json.load(f)
        self.assertNotIn("accepted_notes", data)                   # two families: the warning is gone again
        self.assertEqual(sorted(data["accepted_ref_files"]), ["a.jsonl", "b.jsonl", "c.jsonl"])

    def test_multi_block_run_counts_a_turn_once(self):
        """A resumed run holds one block per resume, and the same turn can be answered, failed and skipped across
        them: a turn counted in two of the four columns makes the row lie and `not_run` go negative."""
        broken = {"tool_calls": [{"id": "c1", "type": "function",
                                  "function": {"name": "read", "arguments": "{oops"}}]}   # regrades to FAIL
        answered = {cid: {"tool_calls": [call("read")]} for cid in self.cids[:3]}
        skipped = {cid: {"eval_result": "SKIP"} for cid in self.cids[:4]}
        a = self.ref("a.jsonl", "unsloth/Qwen3.8-27B-GGUF:Q8_0", self.cids,
                     blocks=[dict(answered, **{self.cids[3]: broken}), skipped])
        b = self.ref("b.jsonl", "unsloth/Qwen3.8-Flash-Next-GGUF", self.cids)
        rows = {r["file"]: r for r in self.report([a, b])["runs"]}
        first = rows["a.jsonl"]
        self.assertEqual((first["usable"], first["broken"], first["skipped"], first["not_run"]), (3, 1, 0, 5))
        self.assertGreaterEqual(first["not_run"], 0)
        for row in rows.values():
            self.assertEqual(row["usable"] + row["broken"] + row["skipped"] + row["not_run"], len(self.cids))
        # every one of its four turns failed or was skipped in one block and the other block never outranks it
        all_broken = {cid: dict(broken) for cid in self.cids}
        all_skipped = {cid: {"eval_result": "SKIP"} for cid in self.cids}
        c = self.ref("c.jsonl", "unsloth/Qwen3.8-Flash-Next-GGUF", self.cids,
                     blocks=[all_broken, all_skipped])
        row = {r["file"]: r for r in self.report([c])["runs"]}["c.jsonl"]
        self.assertEqual((row["usable"], row["broken"], row["skipped"], row["not_run"]), (0, 9, 0, 0))
        self.assertGreaterEqual(row["not_run"], 0)

    def test_warn_off_pattern_is_usable_and_warn_schema_is_broken(self):
        """The rule that carries the runs table: a WARN that is only off the pattern still counts as an answer, a
        WARN for anything else does not, and neither may be swept into the same column as a FAIL."""
        off = {"eval_result": "WARN", "notes": [{"code": "off_pattern"}], "tool_calls": [call("read")]}
        schema = {"eval_result": "WARN", "notes": [{"code": "schema"}], "tool_calls": [call("read")]}
        first = {cid: {"tool_calls": [call("read")]} for cid in self.cids}
        first[self.cids[0]] = dict(off)
        first[self.cids[1]] = dict(schema)
        a = self.run_blocks("a.jsonl", "unsloth/Qwen3.8-27B-GGUF:Q8_0", [first])
        b = self.run_blocks("b.jsonl", "unsloth/Qwen3.8-Flash-Next-GGUF",
                            [{cid: {"tool_calls": [call("read")]} for cid in self.cids}])
        rep = self.report_runs([a, b])
        row = {r["file"]: r for r in rep["runs"]}["a.jsonl"]
        self.assertEqual((row["usable"], row["broken"], row["skipped"], row["not_run"]),
                         (len(self.cids) - 1, 1, 0, 0))
        keys = sorted({build_checks.model_key("unsloth/Qwen3.8-27B-GGUF:Q8_0"),
                       build_checks.model_key("unsloth/Qwen3.8-Flash-Next-GGUF")})
        self.assertTrue(build_checks.broken(schema))
        self.assertFalse(build_checks.broken(off))
        self.assertEqual(rep["turns"][0]["models"], keys)          # the off_pattern WARN answers its turn
        self.assertEqual(rep["turns"][1]["models"], [keys[1]])     # the schema WARN answers nothing
        self.assertEqual(sorted(rep["turns"][0]["categories"]), keys)
        self.assertEqual(rep["turns"][0]["categories"][keys[0]], ["look"])
        cov = rep["coverage"]
        self.assertEqual((cov["total"]["0"], cov["total"]["1"], cov["total"]["2"], cov["total"]["3+"]),
                         (0, 1, 8, 0))                            # only the schema turn down to one model

    def test_discriminating_power_is_a_count_and_not_only_a_rule(self):
        """`can_fail` is the number the README quotes; the proxy behind it must be a counted number, not a rule
        that can quietly stop counting."""
        a = self.ref("a.jsonl", "unsloth/Qwen3.8-27B-GGUF:Q8_0", self.cids)
        b = self.ref("b.jsonl", "unsloth/Qwen3.8-Flash-Next-GGUF", self.cids)
        rep = self.report([a, b])
        disc = rep["discriminating"]
        self.assertEqual(disc["turns"], len(self.cids))
        looks = [c for c in disc["categories"] if c["category"] == ref_report.LOOK]
        self.assertEqual(len(looks), 1)
        self.assertEqual(looks[0]["can_fail"], 0)
        self.assertEqual(disc["can_fail"], sum(c["can_fail"] for c in disc["categories"]))
        self.assertEqual(disc["can_fail"], len([r for r in rep["turns"] if r["recorded"] != ref_report.LOOK]))
        self.assertEqual((disc["can_fail"], looks[0]["turns"]), (2, 7))    # 9 turns, 7 of them `look`

    def test_disagreement_is_turn_weighted_per_run_and_the_union_is_kept(self):
        """A model's share is its runs' differing turns over its runs' covered turns, so a short run weighs what it
        covers: a mean of the runs' shares (61%) and the union of the model's runs (22%) are other numbers."""
        change = {"tool_calls": [call("write", '{"path": "a.py", "content": "x"}')]}
        looks = {cid: {"tool_calls": [call("read")]} for cid in self.cids}
        short = {cid: dict(change) for cid in self.cids[:3]}           # three `look` turns, all taken as `change`
        a1 = self.run_blocks("a1.jsonl", "unsloth/Qwen3.8-27B-GGUF:Q8_0", [looks])          # differs on the 2 `<text>`
        a2 = self.run_blocks("a2.jsonl", "unsloth/Qwen3.8-27B-GGUF:Q4_K_M", [short])
        b1 = self.run_blocks("b1.jsonl", "unsloth/Qwen3.8-Flash-Next-GGUF", [looks])
        dis = self.report_runs([a1, a2, b1])["disagreement"]
        a = {d["model"]: d for d in dis["models"]}["qwen3.8-27b"]
        self.assertEqual((a["runs"], a["covered"], a["differs"], a["pct"]), (2, 12, 5, 42))
        self.assertEqual([(r["file"], r["covered"], r["differs"]) for r in a["per_run"]],
                         [("a1.jsonl", 9, 2), ("a2.jsonl", 3, 3)])
        self.assertNotEqual(a["pct"], round((100 * 2 / 9 + 100 * 3 / 3) / 2))
        self.assertEqual(a["union"], {"covered": 9, "differs": 2, "pct": 22})      # `change` or `look` is `look`
        b = {d["model"]: d for d in dis["models"]}["qwen3.8-flash-next"]
        self.assertEqual((b["runs"], b["covered"], b["differs"], b["union"]["differs"]), (1, 9, 2, 2))
        self.assertIn("25% (3/12) of those run-turns", self.text(self.report_runs([a1, a2, b1])))   # pair note

    def test_disagreement_pairs_put_one_run_of_each_model_against_the_other(self):
        """A pair is a run of one model against a run of the other on the turns both answered, summed over every
        such pair: runs of one model are never paired with each other, and the sets must be disjoint to differ."""
        change = {"tool_calls": [call("write", '{"path": "a.py", "content": "x"}')]}
        looks = {cid: {"tool_calls": [call("read")]} for cid in self.cids}
        first = dict(looks, **{cid: dict(change) for cid in self.cids[4:6]})   # `change` at two `look` turns
        short = {cid: dict(change) for cid in self.cids[:3]}
        a1 = self.run_blocks("a1.jsonl", "unsloth/Qwen3.8-27B-GGUF:Q8_0", [first])
        a2 = self.run_blocks("a2.jsonl", "unsloth/Qwen3.8-27B-GGUF:Q4_K_M", [short])
        b1 = self.run_blocks("b1.jsonl", "unsloth/Qwen3.8-Flash-Next-GGUF", [looks])
        dis = self.report_runs([a1, a2, b1])["disagreement"]
        self.assertEqual(len(dis["pairs"]), 1)
        pair = dis["pairs"][0]
        self.assertEqual(pair["models"], "qwen3.8-27b ↔ qwen3.8-flash-next")
        self.assertEqual((pair["run_pairs"], pair["covered"], pair["differs"], pair["pct"]), (2, 12, 5, 42))
        self.assertEqual(pair["per_run"], [{"files": ["a1.jsonl", "b1.jsonl"], "covered": 9, "differs": 2},
                                           {"files": ["a2.jsonl", "b1.jsonl"], "covered": 3, "differs": 3}])
        self.assertNotEqual(pair["pct"], round((100 * 2 / 9 + 100 * 3 / 3) / 2))
        self.assertEqual(pair["union"], {"covered": 9, "differs": 2, "pct": 22})   # a2 adds turns, not shared ones
        json.dumps(dis)                                                             # no set in the document

    def test_a_pair_of_runs_with_no_turn_in_common_is_not_counted(self):
        """A run pair exists only where the two runs answered a turn together."""
        look = {"tool_calls": [call("read")]}
        a1 = self.run_blocks("a1.jsonl", "unsloth/Qwen3.8-27B-GGUF:Q8_0", [{cid: dict(look) for cid in self.cids[:3]}])
        b1 = self.run_blocks("b1.jsonl", "unsloth/Qwen3.8-Flash-Next-GGUF",
                             [{cid: dict(look) for cid in self.cids[5:]}])
        pair = self.report_runs([a1, b1])["disagreement"]["pairs"][0]
        self.assertEqual((pair["run_pairs"], pair["covered"], pair["differs"], pair["per_run"]), (0, 0, 0, []))

    def test_two_runs_of_one_model_with_the_same_file_name_report(self):
        """States given from two folders can share a file name; sorting them must never compare their answers."""
        change = {"tool_calls": [call("write", '{"path": "a.py", "content": "x"}')]}
        look = {"tool_calls": [call("read")]}
        a1 = self.run_blocks("a.jsonl", "unsloth/Qwen3.8-27B-GGUF:Q8_0", [{self.cids[0]: dict(look)}])
        a2 = self.run_blocks("a.jsonl", "unsloth/Qwen3.8-27B-GGUF:Q8_0", [{self.cids[0]: dict(change)}])
        b1 = self.run_blocks("b.jsonl", "unsloth/Qwen3.8-Flash-Next-GGUF", [{self.cids[0]: dict(look)}])
        b2 = self.run_blocks("b.jsonl", "unsloth/Qwen3.8-Flash-Next-GGUF", [{self.cids[0]: dict(change)}])
        dis = self.report_runs([a1, a2, b1, b2])["disagreement"]
        self.assertEqual([(r["covered"], r["differs"]) for r in dis["models"][0]["per_run"]], [(1, 0), (1, 1)])
        self.assertEqual(dis["pairs"][0]["run_pairs"], 4)

    def test_a_run_with_two_categories_differs_only_without_the_recorded(self):  # passes-at-base: set rule pinned
        """The rule is on sets: a run holding `look` and `change` at a `look` turn agrees with the recording, and
        overlapping a run of the other model is not differing, though the sets are not equal."""
        change = {"tool_calls": [call("write", '{"path": "a.py", "content": "x"}')]}
        look = {"tool_calls": [call("read")]}
        a = self.run_blocks("a.jsonl", "unsloth/Qwen3.8-27B-GGUF:Q8_0",
                            [{self.cids[0]: dict(look)}, {self.cids[0]: dict(change)}])
        b = self.run_blocks("b.jsonl", "unsloth/Qwen3.8-Flash-Next-GGUF", [{self.cids[0]: dict(change)}])
        dis = self.report_runs([a, b])["disagreement"]
        self.assertEqual((dis["models"][0]["covered"], dis["models"][0]["differs"]), (1, 0))
        self.assertEqual((dis["models"][1]["covered"], dis["models"][1]["differs"]), (1, 1))
        self.assertEqual((dis["pairs"][0]["covered"], dis["pairs"][0]["differs"]), (1, 0))

    def test_accepted_sizes_match_the_sidecar_build(self):  # passes-at-base: pins existing arithmetic
        """Two models that take a category on a turn accept it there; one model alone does not, and the report's
        accepted sets are the ones the sidecar build writes for the same files."""
        change = {"tool_calls": [call("write", '{"path": "a.py", "content": "x"}')]}
        looks = {cid: {"tool_calls": [call("read")]} for cid in self.cids}
        a = self.ref("a.jsonl", "unsloth/Qwen3.8-27B-GGUF:Q8_0", self.cids,
                     blocks=[dict(looks, **{self.cids[0]: dict(change), self.cids[3]: dict(change)})])
        b = self.ref("b.jsonl", "unsloth/Qwen3.8-Flash-Next-GGUF", self.cids,
                     blocks=[dict(looks, **{self.cids[0]: dict(change)})])
        rep = self.report([a, b])
        by_key = {t["key"]: t["accepted"] for t in rep["turns"]}
        self.assertEqual(rep["turns"][0]["accepted"], ["change", "look"])    # both took `change` at a `look` turn
        self.assertEqual(rep["turns"][3]["accepted"], ["<text>"])            # `change` by one, `look` by the other
        self.assertEqual(rep["turns"][8]["accepted"], ["<text>", "look"])    # both took `look` at a `<text>` turn
        self.assertEqual(rep["adds"]["sizes"], {"1": 7, "2": 2, "3": 0, "4": 0})
        self.assertEqual(rep["adds"]["turns"], 2)
        built = build_checks._build_all(self.fx_data, [a, b], min_runs=2)[0]
        self.assertEqual(by_key, built)

    def test_turn_broken_in_one_block_counts_once(self):  # passes-at-base: pins existing arithmetic
        """The turn is covered once, with the category of the block that answered it, in the disagreement and in the
        accepted set."""
        change = {"tool_calls": [call("write", '{"path": "a.py", "content": "x"}')]}
        broken = {"eval_result": "FAIL", "tool_calls": [call("read")]}
        usable = {self.cids[0]: dict(change), self.cids[1]: {"tool_calls": [call("read")]}}
        a = self.run_blocks("a.jsonl", "unsloth/Qwen3.8-27B-GGUF:Q8_0", [{self.cids[0]: broken}, usable])
        b = self.run_blocks("b.jsonl", "unsloth/Qwen3.8-Flash-Next-GGUF", [dict(usable)])
        rep = self.report_runs([a, b])
        row = {r["file"]: r for r in rep["runs"]}["a.jsonl"]
        self.assertEqual((row["usable"], row["broken"]), (2, 0))
        dis = rep["disagreement"]
        self.assertEqual([(r["covered"], r["differs"]) for r in dis["models"][0]["per_run"]], [(2, 1)])
        self.assertEqual(dis["pairs"][0]["per_run"], [{"files": ["a.jsonl", "b.jsonl"], "covered": 2, "differs": 0}])
        self.assertEqual(rep["turns"][0]["categories"],
                         {"qwen3.8-27b": ["change"], "qwen3.8-flash-next": ["change"]})
        self.assertEqual(rep["turns"][0]["accepted"], ["change", "look"])

    def test_min_runs_above_three_counts_the_3plus_bucket(self):  # passes-at-base: pins existing arithmetic
        """Three models that all took `change` at a turn do not make it accepted under `--min-runs 4`, and the `3+`
        bucket is below the minimum there, because it cannot tell how far inside it a turn is."""
        change = {self.cids[0]: {"tool_calls": [call("write", '{"path": "a.py", "content": "x"}')]}}
        runs = [self.run_blocks("%s.jsonl" % n, m, [dict(change)]) for n, m in
                (("a", "unsloth/Qwen3.8-27B-GGUF"), ("b", "openai/gpt-5.1-codex"), ("c", "anthropic/Claude-4-Sonnet"))]
        four = self.report_runs(runs, min_runs=4)
        self.assertEqual(four["turns"][0]["accepted"], ["look"])
        self.assertEqual(four["coverage"]["total"]["3+"], 1)
        self.assertEqual(four["coverage"]["below_min"], 9)
        three = self.report_runs(runs, min_runs=3)
        self.assertEqual(three["turns"][0]["accepted"], ["change", "look"])
        self.assertEqual(three["coverage"]["below_min"], 8)

    def test_band_boundary_lands_in_the_upper_band(self):
        """A turn of exactly `BAND_STEP` tokens is the first turn of the higher band, and its neighbour the last of
        the lower one: off-by-one here quietly moves turns between rows of the coverage table."""
        fx = synthetic_fixture()
        fx["turns"][1]["prompt_tokens"] = results.BAND_STEP - 1     # S1_turn_0, the last token of 0-32k
        fx["turns"][2]["prompt_tokens"] = results.BAND_STEP        # main_turn_1, the first token of 32-64k
        fx_path = write_fixture(fx, self.dir, "boundary.json.gz")
        data = replay.load_fixture(fx_path)
        cids = [replay.case_id(pos, e) for pos, e in enumerate(data["turns"], 1) if e.get("kind") != "compaction"]
        a = self.ref("ba.jsonl", "unsloth/Qwen3.8-27B-GGUF:Q8_0", cids)
        b = self.ref("bb.jsonl", "unsloth/Qwen3.8-Flash-Next-GGUF", cids)
        rep = ref_report.collect(fx_path, build_checks.read_refs([a, b]), vocabulary.Vocabulary.default(), 2,
                                 build_checks.model_key, build_checks.broken)
        rows = {r["key"]: r for r in rep["turns"]}
        self.assertEqual(rows["S1/0/turn/0"]["band"], "0-32k")
        self.assertEqual(rows["main/0/turn/1"]["band"], "32-64k")
        self.assertEqual((rows["S1/0/turn/0"]["band_index"], rows["main/0/turn/1"]["band_index"]), (0, 1))
        cells = {(c["group"], c["band"]): c["turns"] for c in rep["coverage"]["cells"]}
        self.assertEqual(cells[("main", "0-32k")], 5)
        self.assertEqual(cells[("main", "32-64k")], 1)
        self.assertEqual(cells[("subagent", "0-32k")], 3)

    def test_recording_model_in_references_is_disclosed(self):
        """The recording's own model answering its own turns is the weakest thing about a reference set, and the
        report has to say it; a set without it must not say it either."""
        recorded = build_checks.model_key(synthetic_fixture()["model"])
        a = self.ref("a.jsonl", "unsloth/Recorded-Model-GGUF:Q8_0", self.cids)
        b = self.ref("b.jsonl", "unsloth/Qwen3.8-Flash-Next-GGUF", self.cids)
        rep = self.report([a, b])
        self.assertTrue(rep["fixture"]["model_in_references"])
        self.assertEqual(rep["fixture"]["model"], recorded)
        text = self.text(rep)
        self.assertIn("the recording's own model (%s) is one of the reference models" % recorded, text)
        c = self.ref("c.jsonl", "Meta-Llama/Llama-3.3-70B:Q4_K_M", self.cids)
        d = self.ref("d.jsonl", "openai/gpt-5.1-codex", self.cids)
        rep2 = self.report([c, d])
        self.assertFalse(rep2["fixture"]["model_in_references"])
        self.assertNotIn("the recording's own model", self.text(rep2))

    def test_one_vendor_line_is_one_family(self):
        """A vendor line written two ways — with the org as a name, with its version glued on — is one family, or a
        set that is really one family says nothing about diversity."""
        for key in ("meta-llama-3.1-70b", "llama3.3-70b", "llama-3.1-70b", "llama3-8b",
                    build_checks.model_key("unsloth/Meta-Llama-3.1-8B"),
                    build_checks.model_key("meta-ai/Meta-Llama-3.2-11B-Vision")):
            self.assertEqual(ref_report.family(key), "llama", key)
        for key, fam in (("qwen3.8-27b", "qwen"), ("qwen3-8b", "qwen"), ("gpt-5.1-codex", "gpt"),
                         ("gemma2-9b", "gemma"), ("gpt-oss-20b", "gpt")):
            self.assertEqual(ref_report.family(key), fam, key)
        a = self.ref("va.jsonl", "unsloth/Meta-Llama-3.1-8B:Q4_K_M", self.cids)
        b = self.ref("vb.jsonl", "meta-llama/Llama-3.1-70B", self.cids)
        rep = self.report([a, b])
        self.assertEqual(rep["families"], ["llama"])
        self.assertEqual(rep["warning"], "all reference models are of one family (llama): accepted steps reflect "
                                         "that family's habits")
        c = self.ref("vc.jsonl", "unsloth/Qwen3.8-27B-GGUF", self.cids)
        rep2 = self.report([a, c])
        self.assertEqual(rep2["families"], ["llama", "qwen"])
        self.assertIsNone(rep2["warning"])
        self.assertEqual(build_checks.family_notes(build_checks.read_refs([a, c])), [])
        d = self.ref("vd.jsonl", "openai/gpt-5.1-codex", self.cids)
        rep3 = self.report([c, d])
        self.assertEqual(rep3["families"], ["gpt", "qwen"])
        self.assertIsNone(rep3["warning"])
        self.assertEqual(build_checks.family_notes(build_checks.read_refs([c, d])), [])

    def test_family_is_the_base_lineage(self):
        """A family is the base lineage with version numbers stripped: qwen3, qwen3.8 and qwen2.5 are one family, a
        different line that merely starts like a lineage ('phind') is not."""
        table = (("qwen3.8-27b", "qwen"), ("qwen3-8b", "qwen"), ("qwen2.5-coder", "qwen"), ("qwq-32b", "qwq"),
                 ("llama3.3-70b", "llama"), ("meta-llama-3.1-70b", "llama"), ("gemma2-9b", "gemma"),
                 ("paligemma-3b", "gemma"), ("deepseek-v3", "deepseek"), ("deepseekcoder", "deepseek"),
                 ("mistral7b", "mistral"), ("phi4", "phi"), ("phind-codellama", "phind"),
                 ("gpt-5.1-codex", "gpt"), ("o3-mini", "o"), ("4o", "4o"), ("chatglm3-6b", "glm"),
                 ("c4ai-command-r", "command"), ("?", "?"), ("", "?"))
        for key, fam in table:
            self.assertEqual(ref_report.family(key), fam, key)

    def test_warning_and_accepted_notes_come_from_one_list(self):
        """The printed warning and the sidecar's `accepted_notes` read the same reference models, a run whose every
        answer is broken included: a family that only failed still says the set is not of one family."""
        broken = {"tool_calls": [{"id": "c1", "type": "function",
                                  "function": {"name": "read", "arguments": "{oops"}}]}   # regrades to FAIL
        a = self.ref("na.jsonl", "unsloth/Qwen3-8B-GGUF", self.cids)
        b = self.ref("nb.jsonl", "unsloth/Qwen3.8-27B-GGUF", self.cids)
        c = self.ref("nc.jsonl", "Meta-Llama/Llama-3.3-70B", self.cids,
                     blocks=[{cid: dict(broken) for cid in self.cids}])
        rep = self.report([a, b])
        warn = "all reference models are of one family (qwen): accepted steps reflect that family's habits"
        self.assertEqual(rep["families"], ["qwen"])
        self.assertEqual(rep["warning"], warn)
        self.assertEqual(build_checks.family_notes(build_checks.read_refs([a, b])), [warn])
        rep = self.report([a, b, c])
        self.assertEqual(rep["families"], ["llama", "qwen"])
        self.assertIsNone(rep["warning"])
        self.assertEqual(build_checks.family_notes(build_checks.read_refs([a, b, c])), [])
        checks = os.path.join(self.dir, "fx.checks.json")
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            build_checks.main(["--fixture", self.fx, "--checks", checks, a, b, c])
        with open(checks, encoding="utf-8") as f:
            self.assertNotIn("accepted_notes", json.load(f))
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            build_checks.main(["--fixture", self.fx, "--checks", checks, a, b])
        with open(checks, encoding="utf-8") as f:
            self.assertEqual(json.load(f)["accepted_notes"], [self.report([a, b])["warning"]])

    def test_report_and_sidecar_both_read_reference_models(self):
        """Both consumers take their models from `ref_report.reference_models`: when it names another set, the report's
        warning and the sidecar's note both follow it, so neither keeps a list of its own."""
        a = self.ref("ra.jsonl", "unsloth/Qwen3-8B-GGUF", self.cids)
        b = self.ref("rb.jsonl", "unsloth/Qwen3.8-27B-GGUF", self.cids)
        with mock.patch.object(ref_report, "reference_models", return_value=["gemma2-9b"]):
            warning = self.report([a, b])["warning"]
            notes = build_checks.family_notes(build_checks.read_refs([a, b]))
        self.assertIn("(gemma)", warning)
        self.assertEqual(notes, [warning])

    def test_unknown_model_id_is_never_a_relative(self):
        """A run that recorded no model id is of an unknown family: it may be of any family, so it neither joins the
        set's family nor lets the set claim it is alone."""
        known1 = self.ref("u1.jsonl", "unsloth/Qwen3.8-27B-GGUF", self.cids)
        known2 = self.ref("u2.jsonl", "unsloth/Qwen3.8-Flash-Next-GGUF", self.cids)
        blank = self.ref("u3.jsonl", "", self.cids)
        none = self.ref("u4.jsonl", None, self.cids)
        self.assertEqual(self.report([known1, known2])["warning"],
                         "all reference models are of one family (qwen): accepted steps reflect that family's "
                         "habits")
        self.assertIsNone(self.report([known1, known2, blank])["warning"])
        self.assertIsNone(self.report([blank, none])["warning"])
        self.assertEqual(ref_report.families_of(["?", ""]), ["?"])
        self.assertIsNone(ref_report.family_warning(["qwen3.8-27b", "qwen3.8-flash-next", "?"]))
        self.assertIsNone(ref_report.family_warning([]))

    def test_singular_and_min_runs_wording(self):
        """One of anything reads as one, and the count a turn needs comes from --min-runs, not from the word two."""
        a = self.ref("wa.jsonl", "unsloth/Qwen3.8-27B-GGUF:Q8_0", self.cids)
        b = self.ref("wb.jsonl", "unsloth/Qwen3.8-Flash-Next-GGUF", self.cids[1:])
        rep = self.report([a, b])
        self.assertEqual(rep["coverage"]["below_min"], 1)
        self.assertEqual(rep["coverage"]["headline"], "1 of 9 turns is covered by fewer than 2 models: its accepted "
                                                      "step is the recording's only")
        text = self.text(rep)
        self.assertIn("(1 compaction excluded)", text)
        self.assertNotIn("1 compactions excluded", text)
        self.assertIn("those need two such models", text)
        self.assertIn("a step needs 2 models", text)
        rep3 = self.report([a, b], min_runs=3)
        text3 = self.text(rep3)
        self.assertIn("those need three such models", text3)
        self.assertNotIn("those need two such models", text3)
        self.assertIn("a step needs 3 models", text3)

    def test_header_that_records_no_selection_mapping_still_reports(self):
        """A header may store a preset name or a list where the selection mapping belongs, and no request mapping at
        all. Those used to crash the report after the sidecar was already written; they read as no selection and no
        request now, and a rebuild through them still returns 0."""
        a = self.ref("sa.jsonl", "unsloth/Qwen3.8-27B-GGUF:Q8_0", self.cids,
                     header={"preset": None, "selection": "full"})
        b = self.ref("sb.jsonl", "unsloth/Qwen3.8-Flash-Next-GGUF", self.cids,
                     header={"selection": ["full"], "request": "t=0.6"})
        checks = os.path.join(self.dir, "fx.checks.json")
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            rc = build_checks.main(["--fixture", self.fx, "--checks", checks, a, b])
        self.assertEqual(rc, 0, out.getvalue())
        self.assertIn("accepted steps for", out.getvalue())
        self.assertIn("in line", out.getvalue())
        rep = self.report([a, b])
        self.assertEqual([r["selection"] for r in rep["runs"]], ["full", "full"])
        self.assertEqual([r["temperature"] for r in rep["runs"]], [0.6, None])

    def test_own_compaction_run_neither_enters_the_sidecar_nor_moves_its_targets(self):
        """Its steps after the compaction rest on a summary no other run has, so the sidecar of the two ordinary
        runs must not move when it is named beside them - and the skip must be said out loud."""
        a = self.ref("ka.jsonl", "unsloth/Qwen3.8-27B-GGUF:Q8_0", self.cids)
        b = self.ref("kb.jsonl", "Meta-Llama/Llama-3.3-70B:Q4_K_M", self.cids)
        own = self.own_ref("kown.jsonl")
        plain = os.path.join(self.dir, "plain.checks.json")
        given = os.path.join(self.dir, "given.checks.json")
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(build_checks.main(["--fixture", self.fx, "--checks", plain, a, b]), 0)
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            rc = build_checks.main(["--fixture", self.fx, "--checks", given, a, b, own])
        self.assertEqual(rc, 0, err.getvalue())
        with open(plain, encoding="utf-8") as f:
            without = json.load(f)
        with open(given, encoding="utf-8") as f:
            with_own = json.load(f)
        self.assertEqual(with_own["accepted"], without["accepted"])
        self.assertEqual(with_own["accepted_targets"], without["accepted_targets"])
        self.assertEqual(with_own["accepted_ref_files"], without["accepted_ref_files"])
        self.assertNotIn("kown.jsonl", with_own["accepted_ref_files"])
        self.assertNotIn("kown.jsonl", " ".join(with_own["accepted_refs"]))
        self.assertNotIn("from-own-run", json.dumps(with_own["accepted_targets"]))
        self.assertIn(own, err.getvalue())            # named on stderr, with the reason
        self.assertIn("own-compaction", err.getvalue())

    def test_matching_refs_and_the_shortfall_rule_do_not_count_it(self):
        """`refs_of_fixture` asks the same question `tools/add_ref.py` asks before it copies a run in, so a fixture
        cannot reach its minimum of reference runs with such a file in the count."""
        a = self.ref("fa.jsonl", "unsloth/Qwen3.8-27B-GGUF:Q8_0", self.cids)
        own = self.own_ref("fown.jsonl")
        refs = build_checks.read_refs([a, own])
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            paths = [p for p, _, _ in build_checks.matching_refs(self.fx, refs)]
            matched, problem = build_checks.refs_of_fixture(self.fx, refs)
        self.assertEqual(paths, [a])
        self.assertEqual([p for p, _, _ in matched], [a])
        self.assertIn("need at least 2 reference states on fixture fx", problem)
        self.assertIn("of 2 given, 1 are on it", problem)
        self.assertIn(own, err.getvalue())
        self.assertIn("own-compaction", err.getvalue())

    def targets(self, ref_paths):
        """The accepted targets a rebuild would write from these reference states."""
        return build_checks._build_all(self.fx_data, ref_paths, min_runs=build_checks.MIN_RUNS)[1]

    def test_accepted_targets_skip_it_when_the_paths_are_named_by_hand(self):
        """`_build_all` (behind `build` and the sidecar's accepted_targets) reads the state files itself, so the
        refusal is there too: an explicit path list cannot bring such a run's targets in behind `matching_refs`. The
        control says it is the flag that costs the run and not what it answers: the same calls from an ordinary run do
        move the targets."""
        own = self.own_ref("hown.jsonl")
        control = self.ref("hctl.jsonl", "openai/gpt-5.1-codex", self.cids,
                           blocks=[{cid: {"tool_calls": [call("read", '{"path": "from-own-run.py"}')]}}
                                   for cid in self.cids])
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            with_own = self.targets([own])
            without = self.targets([])
            with_control = self.targets([control])
        self.assertEqual(with_own, without)
        self.assertIn("from-own-run", json.dumps(with_control))
        self.assertIn(own, err.getvalue())
        self.assertIn("not a reference", err.getvalue())

    def test_rebuild_loop_says_the_report_failed_when_the_sidecar_is_written(self):
        """A failure after the write must not be reported as if nothing had been written."""
        a = self.ref("la.jsonl", "unsloth/Qwen3.8-27B-GGUF:Q8_0", self.cids)
        b = self.ref("lb.jsonl", "unsloth/Qwen3.8-Flash-Next-GGUF", self.cids)
        checks = os.path.join(self.dir, "fx.checks.json")
        err = io.StringIO()
        with mock.patch.object(replay, "shipped_fixtures", return_value=["fx"]), \
             mock.patch.object(replay, "shipped_fixture_path", return_value=self.fx), \
             mock.patch.object(replay, "checks_path", return_value=checks), \
             mock.patch.object(ref_report, "collect", side_effect=RuntimeError("the report broke")):
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
                rc = build_checks.main([a, b])
        self.assertEqual(rc, 1)
        text = err.getvalue()
        self.assertIn("fx: sidecar written, report failed (the report broke)", text)
        self.assertNotIn("no sidecar written", text)
        with open(checks, encoding="utf-8") as f:
            self.assertIn("accepted", json.load(f))          # and the sidecar really is there

    def test_report_reads_the_vocabulary_of_the_checks_file_named(self):
        """`--report --checks FILE` counts categories with FILE's vocabulary, not with the sidecar found next to
        the fixture; a sidecar that cannot be read is an error and not a silent fallback."""
        a = self.ref("ca.jsonl", "unsloth/Qwen3.8-27B-GGUF:Q8_0", self.cids)
        b = self.ref("cb.jsonl", "unsloth/Qwen3.8-Flash-Next-GGUF", self.cids)
        base = os.path.join(self.dir, "fx.checks.json")
        alt = os.path.join(self.dir, "alt.checks.json")
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            build_checks.main(["--fixture", self.fx, "--checks", base, a, b])
        with open(alt, "w", encoding="utf-8") as f:
            json.dump({"vocabulary": {"tools": {"read": {"category": "change"}}}}, f)

        def document(path):
            out = io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
                rc = build_checks.main(["--report", "--format", "json", "--fixture", self.fx, "--checks", path,
                                        a, b])
            self.assertEqual(rc, 0)
            return json.loads(out.getvalue())

        cats = lambda doc: {c["category"]: c["turns"] for c in doc["discriminating"]["categories"]}
        same, other = cats(document(base)), cats(document(alt))
        self.assertEqual(same[ref_report.LOOK], 7)                   # the default vocabulary: read is a look
        self.assertEqual(other.get(ref_report.LOOK, 0), 0)           # this sidecar calls `read` a `change`
        self.assertEqual(other["change"], 3)
        self.assertEqual(document(alt)["discriminating"]["can_fail"], 9)   # nothing is a `look` step there now

        missing = os.path.join(self.dir, "no-such.checks.json")
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            with self.assertRaises(SystemExit):
                build_checks.main(["--report", "--fixture", self.fx, "--checks", missing, a, b])
        self.assertIn("sidecar file not found: " + missing, err.getvalue())

    def test_readme_without_write_readme_is_an_error(self):
        """`--readme` only names the file `--write-readme` rewrites; on its own it used to be a silent no-op."""
        a = self.ref("oa.jsonl", "unsloth/Qwen3.8-27B-GGUF:Q8_0", self.cids)
        b = self.ref("ob.jsonl", "unsloth/Qwen3.8-Flash-Next-GGUF", self.cids)
        readme = os.path.join(self.dir, "README.txt")
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            with self.assertRaises(SystemExit):
                build_checks.main(["--fixture", self.fx, "--readme", readme, a, b])
        self.assertIn("--readme names the README --write-readme rewrites", err.getvalue())
        self.assertFalse(os.path.exists(readme))

    def test_readme_lines_disclose_the_recording_model(self):
        """The generated README block quotes "answers from two or more reference models"; when one of those models
        is the recording's own, the block has to say so, the way the report and README.md do."""
        recorded = build_checks.model_key(synthetic_fixture()["model"])
        a = self.ref("ma.jsonl", "unsloth/Recorded-Model-GGUF:Q8_0", self.cids)
        b = self.ref("mb.jsonl", "unsloth/Qwen3.8-Flash-Next-GGUF", self.cids)
        text = "\n".join(ref_report.readme_lines(self.report([a, b])))
        self.assertIn("One of these models (%s) is the recording's own" % recorded, text)
        self.assertIn("recording agreeing with itself", text)
        c = self.ref("mc.jsonl", "Meta-Llama/Llama-3.3-70B:Q4_K_M", self.cids)
        text2 = "\n".join(ref_report.readme_lines(self.report([b, c])))
        self.assertNotIn("recording's own", text2)

    def read(self, path):
        with open(path, encoding="utf-8") as f:
            return f.read()

    def test_write_readme_replaces_only_its_block(self):
        a = self.ref("a.jsonl", "unsloth/Qwen3.8-27B-GGUF:Q8_0", self.cids)
        b = self.ref("b.jsonl", "unsloth/Qwen3.8-Flash-Next-GGUF:UD-IQ1_S", self.cids)
        c = self.ref("c.jsonl", "Meta-Llama/Llama-3.3-70B:Q4_K_M", self.cids)
        readme = os.path.join(self.dir, "README.txt")
        with open(readme, "w", encoding="utf-8") as f:
            f.write("Hand-written rule text.\n")
        checks = os.path.join(self.dir, "fx.checks.json")
        args = ["--fixture", self.fx, "--checks", checks, "--write-readme", "--readme", readme]
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            rc = build_checks.main(args + [a, b])
        self.assertEqual(rc, 0)
        text = self.read(readme)
        self.assertTrue(text.startswith("Hand-written rule text."))
        self.assertIn("2 reference models, from 1 family (qwen).", text)
        self.assertIn(ref_report.README_END, text)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            build_checks.main(args + [a, b])
        self.assertEqual(self.read(readme), text)                          # rewriting the block is idempotent
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            build_checks.main(args + [a, b, c])
        text2 = self.read(readme)
        self.assertIn("3 reference models, from 2 families (llama, qwen).", text2)
        self.assertIn("Hand-written rule text.", text2)
        self.assertEqual(text2.count(ref_report.README_BEGIN), 1)
        self.assertEqual(text2.count(ref_report.README_END), 1)


if __name__ == "__main__":
    unittest.main()
