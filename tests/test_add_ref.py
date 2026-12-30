import contextlib
import gzip
import io
import json
import os
import re
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import add_ref  # noqa: E402 tools/ is put on sys.path above
import isolation  # noqa: E402,F401 imported for its side effect (test isolation)

from bench import state, utils  # noqa: E402 the repo root is put on sys.path above


def state_text(host="boxy.local", extra="", suite=None):
    header = {"type": "run", "suite": suite, "endpoint": "http://%s:8133/v1" % host, "backend": "%s:8133" % host,
              "argv": ["--endpoint", "http://%s:8133/v1" % host]}
    return json.dumps(header) + "\n" + json.dumps({"type": "result", "content": "ssh %s. and %s ok %s" % (host, host, extra)}) + "\n"


class AddRefTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.refs = os.path.join(self.tmp.name, "refs")
        self.hosts = os.path.join(self.tmp.name, "hosts.json")
        self.src = os.path.join(self.tmp.name, "x.jsonl")

    def write(self, text):
        with open(self.src, "w") as f:
            f.write(text)

    def run_main(self, *args):
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            rc = add_ref.main(["--hosts", self.hosts, "--refs-dir", self.refs, *args, self.src])
        return rc, err.getvalue()

    def test_replaces_with_and_without_trailing_dot(self):
        out, found = add_ref.scrub(state_text(), {"boxy.local": "host-7"})
        self.assertEqual(found, {"boxy.local": "host-7"})
        self.assertNotIn("boxy", out)
        self.assertIn("ssh host-7 and host-7 ok", out)
        self.assertIn("http://host-7:8133/v1", out)

    def test_hash_fallback_without_table(self):
        out, found = add_ref.scrub(state_text(), None)
        self.assertRegex(found["boxy.local"], r"^host-[0-9a-f]{8}$")
        self.assertNotIn("boxy", out)

    def test_next_free_number(self):
        aliases = {"a.local": "host-mbp1", "b.local": "host-1"}
        self.assertEqual(add_ref.assign("c.local", aliases), "host-2")
        self.assertEqual(aliases["c.local"], "host-2")

    def test_existing_placeholder_left_alone(self):
        text = state_text(host="host-mbp1")
        out, found = add_ref.scrub(text, {})
        self.assertEqual(out, text)
        self.assertEqual(found, {})

    def test_trailing_dot_host_is_the_same_host(self):
        aliases = {"boxy.local": "host-mbp1"}
        text = state_text(host="boxy.local.") + state_text(host="boxy.local")
        out, found = add_ref.scrub(text, aliases)
        self.assertEqual(found, {"boxy.local": "host-mbp1"})
        self.assertEqual(aliases, {"boxy.local": "host-mbp1"})
        self.assertIn("http://host-mbp1:8133/v1", out)
        self.assertNotIn("host-1", out)
        self.assertNotIn("host-mbp1.:", out)
        self.assertNotIn("boxy", out)

    def test_localhost_left_alone(self):
        text = state_text(host="localhost")
        self.assertEqual(add_ref.scrub(text, {})[0], text)

    def test_blocked_hit_exits_nonzero(self):
        self.write(state_text(extra="mail me@example.com"))
        with open(self.hosts, "w") as f:
            json.dump({}, f)
        rc, err = self.run_main("--dry-run")
        self.assertEqual(rc, 1)
        self.assertIn("pii:email", err)
        self.assertFalse(os.path.exists(self.refs))

    def test_allowed_hits_pass_dry_run(self):
        self.write(state_text(extra="/Users/standard.analyst " + "a" * 64 + " MacBook"))
        rc, _ = self.run_main("--dry-run")
        self.assertEqual(rc, 0)
        self.assertFalse(os.path.exists(self.refs))

    def test_recipe_words_are_not_host_names_but_a_macbook_air_host_is(self):
        self.assertEqual(add_ref.blocked_hits("diced tomatoes in jambalaya, sambal-olek key, sambal"), [])
        for host in ("bobs-mba", "jambalaya-mba", "mba-sambal"):
            self.assertEqual(add_ref.blocked_hits("ssh %s ok" % host), [("id:hostname", host, 1)])

    def test_sample_copies_without_rebuilding_checks(self):
        self.write(state_text())
        checks = os.path.join(self.tmp.name, "fx.checks.json")
        with mock.patch("add_ref.build_checks.main", side_effect=AssertionError("checks rebuilt")):
            rc, err = self.run_main("--sample", "--checks", checks)
        self.assertEqual(rc, 0, err)
        self.assertTrue(os.path.isfile(os.path.join(self.refs, "x.jsonl.gz")))
        self.assertFalse(os.path.exists(checks))

    def test_baseline_copies_a_case_suite_run_without_rebuilding_checks(self):
        self.write(state_text(suite="canary"))
        with mock.patch("add_ref.build_checks.main", side_effect=AssertionError("checks rebuilt")):
            rc, err = self.run_main("--baseline")
        self.assertEqual(rc, 0, err)
        self.assertTrue(os.path.isfile(os.path.join(self.refs, "x.jsonl.gz")))

    def test_baseline_refuses_a_replay_run_and_sample_exclusion(self):
        self.write(state_text(suite="coding"))
        rc, err = self.run_main("--baseline")
        self.assertEqual(rc, 1)
        self.assertIn("not a case-suite run", err)
        self.assertFalse(os.path.exists(self.refs))
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.run_main("--baseline", "--sample")

    def test_every_shipped_baseline_passes_the_pii_scan_and_holds_no_base64(self):
        names = utils.state_files(os.path.join(ROOT, "fixtures", "baselines"))
        self.assertGreaterEqual(len(names), 3)
        for path in names:
            text = state.read_state_text(path)
            self.assertEqual(add_ref.blocked_hits(text), [], path)
            self.assertIsNone(re.search(r"[A-Za-z0-9+/]{200,}={0,2}", text), path)
            self.assertTrue(utils.is_case_suite(json.loads(text.split("\n", 1)[0]).get("suite")), path)

    def test_baseline_default_folder_is_fixtures_baselines(self):
        args = add_ref.parse_args(["--baseline", self.src])
        self.assertEqual(args.refs_dir, os.path.join(add_ref.ROOT, "fixtures", "baselines"))

    def test_sample_is_copied_gzipped_with_the_same_bytes_every_time(self):
        self.write(state_text())
        with mock.patch("add_ref.build_checks.main", side_effect=AssertionError("checks rebuilt")):
            with mock.patch("gzip.time.time", return_value=1_700_000_000):
                self.assertEqual(self.run_main("--sample")[0], 0)
            dest = os.path.join(self.refs, "x.jsonl.gz")
            with open(dest, "rb") as f:
                first = f.read()
            with mock.patch("gzip.time.time", return_value=1_800_000_000):   # a later clock must not show in the bytes
                self.assertEqual(self.run_main("--sample", "--force")[0], 0)
        with open(dest, "rb") as f:
            self.assertEqual(f.read(), first)   # no name, no time in the gzip header
        with gzip.open(dest, "rt", encoding="utf-8") as f:
            self.assertIn("ssh host-", f.read())
        self.assertFalse(os.path.exists(os.path.join(self.refs, "x.jsonl")))

    def test_an_older_plain_copy_is_replaced_by_the_gzipped_one(self):
        self.write(state_text())
        os.makedirs(self.refs)
        plain = os.path.join(self.refs, "x.jsonl")
        with open(plain, "w", encoding="utf-8") as f:
            f.write("old")
        with mock.patch("add_ref.build_checks.main", side_effect=AssertionError("checks rebuilt")):
            self.assertEqual(self.run_main("--sample")[0], 1)    # the same name: refused without --force
            self.assertEqual(self.run_main("--sample", "--force")[0], 0)
        self.assertEqual(os.listdir(self.refs), ["x.jsonl.gz"])

    def test_refuses_overwrite(self):
        self.write(state_text())
        os.makedirs(self.refs)
        with open(os.path.join(self.refs, "x.jsonl.gz"), "w", encoding="utf-8") as f:
            f.write("old")
        rc, err = self.run_main()
        self.assertEqual(rc, 1)
        self.assertIn("already exists", err)
        with open(os.path.join(self.refs, "x.jsonl.gz"), encoding="utf-8") as f:
            self.assertEqual(f.read(), "old")

    def test_refuses_stored_reasoning_unless_allowed_and_still_scans_pii(self):
        hdr = {"type": "run", "endpoint": "http://localhost:8133/v1", "backend": "localhost:8133",
               "request": {"save_reasoning": True}, "argv": []}
        clean = json.dumps(hdr) + "\n" + json.dumps({
            "type": "result", "content": "ok", "reasoning": "checked /Users/standard.analyst/file.py",
        }) + "\n"
        self.write(clean)
        rc, err = self.run_main("--dry-run")
        self.assertEqual(rc, 1)
        self.assertIn("stored reasoning", err)

        rc_ok, err_ok = self.run_main("--dry-run", "--allow-reasoning")
        self.assertEqual(rc_ok, 0, err_ok)

        # Result-level reasoning without header flag is also refused unless allowed, and scanned for PII
        hdr_no_flag = {"type": "run", "endpoint": "http://localhost:8133/v1", "backend": "localhost:8133", "argv": []}
        with_pii = json.dumps(hdr_no_flag) + "\n" + json.dumps({
            "type": "result", "content": "ok", "reasoning": "contact secret-user@example.com",
        }) + "\n"
        self.write(with_pii)
        rc_blk, err_blk = self.run_main("--dry-run")
        self.assertEqual(rc_blk, 1)
        self.assertIn("stored reasoning", err_blk)

        rc_pii, err_pii = self.run_main("--dry-run", "--allow-reasoning")
        self.assertEqual(rc_pii, 1)
        self.assertIn("pii:email", err_pii)


class AddRefApiKeyTest(unittest.TestCase):
    # passes-at-base: moved here unchanged from test_polish or test_review_fixes
    def test_refuses_header_with_api_key(self):
        self.assert_blocked(["--api-key", "K"])

    def test_refuses_header_with_abbreviated_api_key(self):
        self.assert_blocked(["--api-k", "K"])
        self.assert_blocked(["--api=K"])

    def assert_blocked(self, argv):
        with tempfile.TemporaryDirectory() as d:
            src = os.path.join(d, "x.jsonl")
            with open(src, "w", encoding="utf-8") as f:
                f.write(json.dumps({"type": "run", "endpoint": "http://127.0.0.1:1/v1", "argv": argv}) + "\n")
            err = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
                rc = add_ref.main(["--hosts", os.path.join(d, "h.json"), "--refs-dir", os.path.join(d, "r"),
                                   "--dry-run", src])
            self.assertEqual(rc, 1)
            self.assertIn("--api-key", err.getvalue())


if __name__ == "__main__":
    unittest.main()
