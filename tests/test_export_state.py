import contextlib
import gzip
import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import add_ref  # noqa: E402 repo root and tools on sys.path above
import isolation  # noqa: E402,F401 test isolation side effect

import replay_bench  # noqa: E402 repo root on sys.path above
from bench import scrub, state  # noqa: E402 repo root on sys.path above
from bench.cases import smoke  # noqa: E402 repo root on sys.path above

PATH_OPTIONS = scrub.path_options(replay_bench.build_parser())


def _make_state(path, host="boxy.local", extra_content="", device=None,
                client_device=None, extra_argv=None, suite="coding",
                fixture=None, answers=True):
    if device is None:
        device = {"name": "Apple M2 Max"}
    if client_device is None:
        client_device = {"name": "Apple M2 Max"}
    argv = [
        "--endpoint", "http://%s:8133/v1" % host,
        "--ca-file", "/etc/ssl/private/my-ca.pem",
        "--state-file", "/tmp/work/runs/my-run.jsonl",
        "--compare-state", "/tmp/work/runs/base.jsonl",
        "--reference", "/tmp/work/runs/ref.jsonl",
        "--fixture", "/tmp/work/custom/my-fx.json.gz",
    ]
    if extra_argv:
        argv.extend(extra_argv)
    header = {
        "type": "run",
        "schema": 1,
        "suite": suite,
        "fixture": fixture or {"file": "conv-3.json.gz", "sha256": "a" * 64},
        "started_at": "2026-11-29T10:00:00Z",
        "endpoint": "http://%s:8133/v1" % host,
        "backend": "%s:8133" % host,
        "model": "test-model",
        "n_ctx": 32768,
        "device": device,
        "client_device": client_device,
        "request": {"temperature": 0.0, "reasoning_effort": None, "thinking": None, "seed": None},
        "argv": argv,
    }
    if not answers:
        header["answers"] = False
    res = {
        "type": "result",
        "id": "turn_001",
        "eval_result": "PASS",
        "fail_reason": "",
        "prompt_tokens": 1000,
        "output_tokens": 50,
        "ttft_ms": 120.0,
        "decode_tps": 45.0,
        "prefill_tps": 500.0,
        "tool_names": ["read"],
    }
    if answers:
        res["content"] = "Running on %s. and %s %s" % (host, host, extra_content)
        res["tool_calls"] = [{"function": {"name": "read", "arguments": "{\"path\": \"a.py\"}"}}]
    with open(path, "w", encoding="utf-8") as f:
        f.write(json.dumps(header) + "\n")
        f.write(json.dumps(res) + "\n")
    return path


def _run_cli(*args):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            replay_bench.main(list(args))
            rc = 0
        except SystemExit as e:
            rc = e.code if isinstance(e.code, int) else 1
    return rc, out.getvalue(), err.getvalue()


class ExportStateTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.src = os.path.join(self.tmp.name, "sample_run.jsonl")
        self.out = os.path.join(self.tmp.name, "exported.jsonl")

    def test_a_gzipped_state_is_exported_and_named_without_its_extensions(self):
        _make_state(self.src, host="boxy.local")
        gz = self.src + ".gz"
        with open(self.src, "rb") as f, gzip.open(gz, "wb") as g:
            g.write(f.read())
        self.assertEqual(scrub.default_export_path(gz), "sample_run.shared.jsonl")
        rc, _, err = _run_cli("--export-state", gz, "-o", self.out)
        self.assertEqual(rc, 0, err)
        with open(self.out, encoding="utf-8") as f:
            self.assertNotIn("boxy", f.read())

    def test_host_scrubbing_consistent_and_localhost_untouched(self):
        _make_state(self.src, host="boxy.local", extra_content="and http://localhost:8080/v1")
        with open(self.src, "rb") as f:
            before = f.read()
        rc, _, err = _run_cli("--export-state", self.src, "-o", self.out)
        self.assertEqual(rc, 0, err)
        # Source file is byte-identical
        with open(self.src, "rb") as f:
            self.assertEqual(f.read(), before)

        with open(self.out, encoding="utf-8") as f:
            out_text = f.read()
        lines = out_text.splitlines()
        header = json.loads(lines[0])
        result = json.loads(lines[1])

        ph = scrub.assign("boxy.local", None)
        self.assertRegex(ph, r"^host-[0-9a-f]{8}$")
        self.assertNotIn("boxy.local", out_text)
        self.assertEqual(header["endpoint"], "http://%s:8133/v1" % ph)
        self.assertEqual(header["backend"], "%s:8133" % ph)
        self.assertIn("http://%s:8133/v1" % ph, header["argv"])
        self.assertIn(ph, result["content"])
        self.assertIn("http://localhost:8080/v1", result["content"])
        self.assertIn("exported", header)
        self.assertTrue(header["exported"]["by"].startswith("replay-bench "))
        self.assertIn("hosts", header["exported"]["scrubbed"])
        self.assertIn("no findings", err)

    def test_argv_paths_shortened(self):
        _make_state(self.src)
        rc, _, err = _run_cli("--export-state", self.src, "-o", self.out)
        self.assertEqual(rc, 0, err)
        with open(self.out, encoding="utf-8") as f:
            header = json.loads(f.readline())
        argv = header["argv"]
        self.assertIn("my-ca.pem", argv)
        self.assertNotIn("/etc/ssl/private/my-ca.pem", argv)
        self.assertIn("my-run.jsonl", argv)
        self.assertIn("base.jsonl", argv)
        self.assertIn("ref.jsonl", argv)
        self.assertIn("my-fx.json.gz", argv)

    def test_export_drops_abbreviated_api_keys_in_header(self):
        key = "SECRETKEY"
        spellings = ["--ap", "--api", "--api-", "--api-k", "--api-ke", "--api-key", "--a"]
        extra = []
        for sp in spellings:
            extra += [sp, key + sp.lstrip("-"), sp + "=" + key + "eq"]
        _make_state(self.src, extra_argv=extra)
        with open(self.src, encoding="utf-8") as f:
            self.assertIn(key, f.read())
        rc, _, err = _run_cli("--export-state", self.src, "-o", self.out)
        self.assertEqual(rc, 0, err)
        with open(self.out, encoding="utf-8") as f:
            self.assertNotIn(key, f.read())

    def test_no_answers_loads_compares_and_blocks_reference(self):
        _make_state(self.src, suite="coding")
        rc, _, err = _run_cli("--export-state", self.src, "--no-answers", "-o", self.out)
        self.assertEqual(rc, 0, err)

        with open(self.out, encoding="utf-8") as f:
            lines = f.read().splitlines()
        header = json.loads(lines[0])
        result = json.loads(lines[1])
        self.assertIs(header.get("answers"), False)
        self.assertNotIn("content", result)
        self.assertNotIn("tool_calls", result)
        self.assertEqual(result["tool_names"], ["read"])
        self.assertEqual(result["eval_result"], "PASS")
        self.assertEqual(result["decode_tps"], 45.0)

        # Loads with --state
        rc, out, err = _run_cli("--state", self.out, "--report-format", "markdown", "--no-mdcat")
        self.assertEqual(rc, 0, err)
        self.assertIn("test-model", out)

        # Compares on speed with --compare-state
        rc, out, err = _run_cli("--state", self.out, "--compare-state", self.src,
                                "--report-format", "markdown", "--no-mdcat")
        self.assertEqual(rc, 0, err)

        # --reference on a --no-answers state says clearly why it cannot judge
        rc, _, err = _run_cli("--state", self.out, "--reference", self.src)
        self.assertEqual(rc, 2)
        self.assertIn("--no-answers", err)

        # --reference pointing to a --no-answers file also says clearly why it cannot judge
        rc, _, err = _run_cli("--state", self.src, "--reference", self.out)
        self.assertEqual(rc, 2)
        self.assertIn("--no-answers", err)

    def test_add_ref_dry_run_reports_nothing_to_replace(self):
        _make_state(self.src, host="boxy.local")
        rc, _, err = _run_cli("--export-state", self.src, "-o", self.out)
        self.assertEqual(rc, 0, err)

        out_buf, err_buf = io.StringIO(), io.StringIO()
        hosts_file = os.path.join(self.tmp.name, "hosts.json")
        refs_dir = os.path.join(self.tmp.name, "refs")
        with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
            add_rc = add_ref.main(["--dry-run", "--hosts", hosts_file, "--refs-dir", refs_dir, self.out])
        self.assertEqual(add_rc, 0, err_buf.getvalue())
        self.assertIn("no host names to replace", out_buf.getvalue())

    def test_never_overwrites_source(self):
        _make_state(self.src)
        rc, _, err = _run_cli("--export-state", self.src, "-o", self.src)
        self.assertEqual(rc, 2)
        self.assertIn("overwrite", err.lower())

    def test_stdout_and_no_device_and_findings(self):
        _make_state(self.src, extra_content="contact alice@example.com")
        rc, out, err = _run_cli("--export-state", self.src, "--no-device", "-o", "-")
        self.assertEqual(rc, 0, err)
        header = json.loads(out.splitlines()[0])
        self.assertNotIn("device", header)
        self.assertNotIn("client_device", header)
        self.assertIn("pii:email", err)
        self.assertIn("review before sharing", err)

    def test_help_lists_export_state_under_state_files(self):
        r = subprocess.run([sys.executable, os.path.join(ROOT, "replay_bench.py"), "--help"],
                           capture_output=True, text=True, check=True)
        idx_group = r.stdout.index("State files & resume")
        idx_flag = r.stdout.index("--export-state")
        idx_next = r.stdout.index("Comparison:")
        self.assertTrue(idx_group < idx_flag < idx_next)

    def test_sanitize_argv_shortens_extra_path_flags(self):
        sanitized = state.sanitize_argv([
            "--ca-file", "/etc/ssl/ca.pem",
            "--compare-state=/tmp/other/base.jsonl",
            "--reference", "/tmp/other/ref.jsonl",
        ], cwd=self.tmp.name)
        self.assertEqual(sanitized, [
            "--ca-file", "ca.pem",
            "--compare-state=base.jsonl",
            "--reference", "ref.jsonl",
        ])

    def test_home_user_and_device_hostname_scrubbed(self):
        fake_home = "/tmp/home/jdoe"
        _make_state(
            self.src,
            host="boxy.local",
            extra_content="failed in %s/work/app for jdoe" % fake_home,
            device={"name": "jdoe MacBook M2 Max"},
            client_device={"name": "myhost Apple M2 Max"},
        )
        with open(self.src, encoding="utf-8") as f:
            raw = f.read()
        out_text, counts, findings = scrub.export_state_text(
            raw, path_options=PATH_OPTIONS, home=fake_home, user="jdoe", hostname="myhost.local",
        )
        self.assertNotIn(fake_home, out_text)
        self.assertNotIn("jdoe", out_text)
        self.assertIn("/Users/standard.analyst/work/app", out_text)
        header = json.loads(out_text.splitlines()[0])
        self.assertEqual(header["device"]["name"], "MacBook M2 Max")
        self.assertEqual(header["client_device"]["name"], "Apple M2 Max")
        self.assertGreater(counts.get("home", 0), 0)
        self.assertGreater(counts.get("device", 0), 0)
        self.assertEqual(findings, [])

    def test_no_answers_regrade_preserves_stored_verdict(self):
        cid = smoke.SMOKE_CASES[0]["id"]
        block = {
            "header": {"type": "run", "suite": "smoke", "answers": False},
            "results": {cid: {"id": cid, "eval_result": "PASS", "fail_reason": ""}},
        }
        state.regrade(block)
        self.assertEqual(block["results"][cid]["eval_result"], "PASS")

    def _multi_block_text(self):
        """A state with two run headers, a resume record, a route record and a later result naming gpubox."""
        win = "C:\\Users\\jdoe\\work\\a.py"
        header1 = {
            "type": "run", "schema": 1, "suite": "coding", "endpoint": "http://localhost:8133/v1",
            "backend": "localhost:8133",
            "argv": ["--html", "/Volumes/secret/proj/r.html", "--state-f", "/Volumes/secret/s.jsonl",
                     "-o", "/Volumes/secret/o.jsonl", "--noise-floor=/Volumes/secret/nf.jsonl"],
        }
        header2 = {
            "type": "run", "schema": 1, "suite": "coding", "endpoint": "http://gpubox:8133/v1",
            "backend": "gpubox:8133", "device": "MacBook Pro (gpubox)",
            "argv": ["--endpoint=http://eqbox:1/v1"],
        }
        records = [
            header1,
            {"type": "result", "id": "t1", "eval_result": "PASS", "fail_reason": "", "content": win},
            {"type": "resume", "at": "2026-11-29T10:00:00Z",
             "argv": ["--resume", "/Volumes/secret/run.jsonl", "--endpoint", "http://resumebox:8133/v1"]},
            {"type": "route", "endpoint": "http://routebox:8133/v1"},
            header2,
            {"type": "result", "id": "t2", "eval_result": "FAIL",
             "fail_reason": "connection to gpubox:8133 refused"},
        ]
        return "\n".join(json.dumps(r) for r in records) + "\n"

    def test_hosts_of_every_header_resume_and_route_are_scrubbed(self):
        with open(self.src, "w", encoding="utf-8") as f:
            f.write(self._multi_block_text())
        rc, _, err = _run_cli("--export-state", self.src, "-o", self.out)
        self.assertEqual(rc, 0, err)
        with open(self.out, encoding="utf-8") as f:
            out_text = f.read()
        for host in ("gpubox", "eqbox", "resumebox", "routebox"):
            self.assertNotIn(host, out_text)
            self.assertIn(scrub.assign(host, None), out_text)
        self.assertNotIn("/Volumes/secret", out_text)
        for base in ("r.html", "s.jsonl", "o.jsonl", "nf.jsonl", "run.jsonl"):
            self.assertIn(base, out_text)
        self.assertIn("MacBook Pro", out_text)
        self.assertNotIn("()", out_text)
        self.assertEqual(scrub.header_hosts(self._multi_block_text()),
                         {"localhost", "gpubox", "eqbox", "resumebox", "routebox"})

    def test_a_run_manifest_or_non_state_file_is_refused(self):
        manifest = os.path.join(self.tmp.name, "x_run.json")
        with open(manifest, "w", encoding="utf-8") as f:
            f.write(json.dumps({"type": "run_manifest", "targets": []}) + "\n")
        other = os.path.join(self.tmp.name, "notes.jsonl")
        with open(other, "w", encoding="utf-8") as f:
            f.write('{"hello": "world"}\n')
        for src, words in ((manifest, "run manifest"), (other, "not a state file")):
            rc, _, err = _run_cli("--export-state", src, "-o", self.out)
            self.assertEqual(rc, 2, err)
            self.assertEqual(len([ln for ln in err.splitlines() if ln.startswith("error:")]), 1, err)
            self.assertIn(words, err)
            self.assertFalse(os.path.exists(self.out))

    def test_every_path_option_in_every_argv_is_shortened(self):
        parser = replay_bench.build_parser()
        options = scrub.path_options(parser)
        self.assertIn("--html", options)
        self.assertIn("-o", options)
        self.assertNotIn("--export-state", options)
        strings = {s for a in parser._actions for s in a.option_strings}
        for other in strings - set(options):
            if other.startswith("--") and len(other) > 2:
                self.assertFalse(any(p.startswith(other) for p in options), other)
        argv = []
        for i, opt in enumerate(list(options) + ["--state-f"]):
            argv += [opt, "/Volumes/secret/d%d/sep%d.ext" % (i, i), "%s=/Volumes/secret/e%d/eq%d.ext" % (opt, i, i)]
            argv += [opt, "C:\\Users\\jdoe\\w%d\\win%d.ext" % (i, i)]
        records = [{"type": "run", "schema": 1, "argv": argv}, {"type": "resume", "at": "x", "argv": argv}]
        text = "\n".join(json.dumps(r) for r in records) + "\n"
        out_text, counts, _ = scrub.export_state_text(text, path_options=options, home="", user="", hostname="")
        self.assertNotIn("/Volumes/secret", out_text)
        self.assertNotIn("jdoe", out_text)
        for i in range(len(options) + 1):
            for base in ("sep%d.ext", "eq%d.ext", "win%d.ext"):
                self.assertEqual(out_text.count(base % i), 2, base % i)
        self.assertGreater(counts["argv"], 0)

    def test_windows_home_paths_are_scrubbed_and_flagged(self):
        forward = "/".join(["C:", "Users", "jdoe", "b.py"])
        content = "C:\\Users\\jdoe\\a.py and %s and c:\\users\\JDOE\\c" % forward
        text = json.dumps({"type": "run", "schema": 1, "argv": []}) + "\n" + json.dumps(
            {"type": "result", "id": "t", "content": content}) + "\n"
        out_text, counts, findings = scrub.export_state_text(
            text, path_options=PATH_OPTIONS, home="C:\\Users\\jdoe", user="", hostname="")
        self.assertNotIn("jdoe", out_text.lower())
        self.assertEqual(out_text.count("/Users/standard.analyst"), 3)
        self.assertEqual(counts["home"], 3)
        self.assertEqual(findings, [])
        other = json.dumps({"c": "C:\\Users\\bob\\x"})
        self.assertEqual([h[1] for h in scrub.scan_lines(other)], ["id:home path"])
        _, _, findings = scrub.export_state_text(text, path_options=PATH_OPTIONS, home="", user="", hostname="")
        self.assertEqual({h[1] for h in findings}, {"id:home path"})
        self.assertEqual(scrub.scan_lines("see /Users/standard.analyst/x"), [])

    def test_unwritable_output_and_empty_device_brackets(self):
        _make_state(self.src)
        blocker = os.path.join(self.tmp.name, "afile")
        with open(blocker, "w", encoding="utf-8") as f:
            f.write("x")
        rc, _, err = _run_cli("--export-state", self.src, "-o", os.path.join(blocker, "sub", "out.jsonl"))
        self.assertEqual(rc, 2, err)
        errors = [ln for ln in err.splitlines() if ln.startswith("error:")]
        self.assertEqual(len(errors), 1, err)
        self.assertTrue(errors[0].startswith("error: cannot write exported state"), err)
        self.assertEqual(scrub._clean_device_str("MacBook Pro (gpubox)", {"gpubox"}), ("MacBook Pro", 1))
        self.assertEqual(scrub._clean_device_str("MacBook Pro [gpubox]", {"gpubox"}), ("MacBook Pro", 1))

    def test_exported_state_loads_with_unchanged_verdicts(self):
        name = ("splash-37c550ac_MBP-M2Max-64GB_unsloth-Qwen3.8-27B-GGUF-Q8_0_coding-large_t0_e-none_think-off_"
                "20261110-214433.jsonl.gz")
        listener = socket.socket()
        self.addCleanup(listener.close)
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        listener.setblocking(False)
        local = "127.0.0.1:%d" % listener.getsockname()[1]
        lines = []
        with gzip.open(os.path.join(ROOT, "fixtures", "refs", name), "rt", encoding="utf-8") as f:
            for raw in f:
                rec = json.loads(raw)
                if rec.get("type") == "run":
                    rec["endpoint"], rec["backend"] = "http://%s/v1" % local, local
                    rec["argv"] = [a.replace("localhost:8133", local) for a in rec["argv"]]
                lines.append(json.dumps(rec))
        lines.insert(-1, json.dumps({"type": "resume", "at": "2026-11-29T10:00:00Z", "argv": [
            "--resume", "/Volumes/secret/run.jsonl", "--html", "/Volumes/secret/r.html",
            "--endpoint", "http://gpubox:8133/v1", "--state-file", "C:\\Users\\jdoe\\s.jsonl"]}))
        with open(self.src, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        rc, _, err = _run_cli("--export-state", self.src, "-o", self.out)
        self.assertEqual(rc, 0, err)
        want = {k: v["eval_result"] for k, v in state.read_blocks(self.src)[0]["results"].items()}
        self.assertTrue(want)
        connects = []

        def refuse(sock, *a):
            connects.append(a)
            raise OSError("connect refused by the test")

        with mock.patch.object(socket.socket, "connect", refuse):
            got = {k: v["eval_result"] for k, v in state.read_blocks(self.out)[0]["results"].items()}
            rc, out, err = _run_cli("--state", self.out, "--report-format", "json")
        self.assertEqual(rc, 0, err)
        self.assertEqual(got, want)
        self.assertEqual(connects, [])
        with self.assertRaises(BlockingIOError):
            listener.accept()
        self.assertIn("{", out)


if __name__ == "__main__":
    unittest.main()
