"""--server-version, state-name resolution (states/ + fixtures/refs), add_ref symlinks, triage of reference symlinks."""
import contextlib
import io
import json
import os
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
import triage_states  # noqa: E402
from test_replay import synthetic_fixture, write_fixture  # noqa: E402
from test_state import SplashLike, behaviour, lines, run_main  # noqa: E402

import replay_bench  # noqa: E402
from bench import backend  # noqa: E402
from bench.cases import replay  # noqa: E402 needs sys.path set above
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

    def res(self, name):
        return resolve_state(name, states_dir=self.states, refs_dir=self.refs, samples_dir=self.samples)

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

    def test_symlink_and_target_count_once(self):
        r = touch(os.path.join(self.refs, "ref-a.jsonl"))
        os.symlink(os.path.relpath(r, self.states), os.path.join(self.states, "ref-a.jsonl"))
        self.assertTrue(self.res("ref-a").endswith("ref-a.jsonl"))
        self.assertEqual(os.path.realpath(self.res("ref-")), os.path.realpath(r))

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

    def test_regular_file_is_replaced_by_relative_symlink(self):
        kept = add_ref.link_source(self.src, self.dest, self.states)
        self.assertEqual(kept, os.path.join(self.states, "review", "refs-originals", "x.jsonl"))
        self.assertTrue(os.path.islink(self.src))
        self.assertFalse(os.path.isabs(os.readlink(self.src)))
        with open(self.src) as f:
            self.assertEqual(f.read(), "scrubbed\n")
        with open(kept) as f:
            self.assertEqual(f.read(), "orig\n")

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


class TriageRefs(unittest.TestCase):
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
        root = os.path.abspath(os.path.join(HERE, ".."))
        fx_path = os.path.join(root, "fixtures", "conv-3.json.gz")
        checks_path = os.path.join(root, "fixtures", "conv-3.checks.json")
        refs_dir = os.path.join(root, "fixtures", "refs")
        expected_ref_files = sorted(f for f in os.listdir(refs_dir) if f.endswith(".jsonl"))

        checks = replay.load_checks(fx_path)
        self.assertIn("accepted_targets", checks)
        self.assertGreater(len(checks["accepted_targets"]), 400)
        self.assertEqual(checks.get("accepted_ref_files"), expected_ref_files)
        sample_entry = checks["accepted_targets"]["main/0/turn/0"]
        self.assertIn("tools", sample_entry)
        self.assertIn("bash", sample_entry["tools"])

        with tempfile.TemporaryDirectory() as tmp:
            rebuilt = os.path.join(tmp, "conv-3.checks.json")
            with open(checks_path, "rb") as src, open(rebuilt, "wb") as dst:
                orig_bytes = src.read()
                dst.write(orig_bytes)
            with contextlib.redirect_stdout(io.StringIO()):
                rc = build_checks.main([
                    "--fixture", fx_path,
                    "--checks", rebuilt,
                    *[os.path.join(refs_dir, f) for f in expected_ref_files],
                ])
            self.assertEqual(rc, 0)
            with open(rebuilt, "rb") as f:
                self.assertEqual(f.read(), orig_bytes)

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


if __name__ == "__main__":
    unittest.main()
