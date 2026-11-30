"""Integration tests for --parallel load mode against tools/mock_server.py."""

import json
import os
import re
import select
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.request

try:  # POSIX only: the terminal tests need a pseudo-terminal, and are skipped on Windows
    import fcntl
    import pty
    import termios
except ImportError:
    fcntl = pty = termios = None

from tools import mock_server

# Popen.send_signal(SIGINT) raises ValueError on Windows, and there is no pty module there.
POSIX_ONLY = unittest.skipIf(os.name == "nt", "needs POSIX signals or a pseudo-terminal")

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class TestParallelIntegration(unittest.TestCase):
    def setUp(self):
        self.httpd = mock_server.make_server(flavor="generic", delay=0.15)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        self.endpoint = "http://127.0.0.1:%d/v1" % self.port

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def _stats(self):
        with urllib.request.urlopen("http://127.0.0.1:%d/mock/stats" % self.port, timeout=5) as r:
            return json.loads(r.read().decode())

    def test_parallel_clone_completes_and_writes_load_report(self):
        with tempfile.TemporaryDirectory() as d:
            sf = os.path.join(d, "par.jsonl")
            cmd = [sys.executable, os.path.join(ROOT, "replay_bench.py"),
                   "--suite", "judge", "--turns", "1-2", "--parallel", "3", "--parallel-streams", "clone",
                   "--endpoint", self.endpoint, "--state-file", sf, "--report-format", "markdown"]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertNotIn("Traceback", proc.stderr)
            self.assertIn("### Load", proc.stdout)
            stats = self._stats()
            self.assertGreaterEqual(stats["max_in_flight"], 2)
            with open(sf, encoding="utf-8") as f:
                lines = [json.loads(ln) for ln in f if ln.strip()]
            self.assertEqual(lines[0]["parallel"], {"n": 3, "streams": "clone"})
            self.assertEqual(lines[-1]["type"], "end")
            self.assertFalse(lines[-1]["interrupted"])
            results = [ln for ln in lines if ln["type"] == "result"]
            self.assertEqual(len(results), 6)

    @POSIX_ONLY
    def test_parallel_interrupt_and_resume(self):
        with tempfile.TemporaryDirectory() as d:
            sf = os.path.join(d, "par_int.jsonl")
            cmd = [sys.executable, os.path.join(ROOT, "replay_bench.py"),
                   "--suite", "coding", "--turns", "1-6", "--no-subagents",
                   "--parallel", "2", "--parallel-streams", "clone",
                   "--endpoint", self.endpoint, "--state-file", sf]
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            # Wait until at least one result is written, then send SIGINT
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline:
                if os.path.exists(sf):
                    with open(sf, encoding="utf-8") as f:
                        if any(json.loads(ln).get("type") == "result" for ln in f if ln.strip()):
                            break
                time.sleep(0.05)
            proc.send_signal(signal.SIGINT)
            _, err = proc.communicate(timeout=15)
            self.assertEqual(proc.returncode, 130, err)
            with open(sf, encoding="utf-8") as f:
                lines = [json.loads(ln) for ln in f if ln.strip()]
            self.assertEqual(lines[-1]["type"], "end")
            self.assertTrue(lines[-1]["interrupted"])

            # Now resume: must continue in parallel with the same settings and finish all 12 clone results
            res_cmd = [sys.executable, os.path.join(ROOT, "replay_bench.py"),
                       "--resume", sf, "--report-format", "markdown"]
            res = subprocess.run(res_cmd, capture_output=True, text=True, timeout=30)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("### Load", res.stdout)
            with open(sf, encoding="utf-8") as f:
                lines2 = [json.loads(ln) for ln in f if ln.strip()]
            self.assertEqual(lines2[-1]["type"], "end")
            self.assertFalse(lines2[-1]["interrupted"])
            result_ids = {ln["id"] for ln in lines2 if ln["type"] == "result"}
            self.assertEqual(len(result_ids), 12)


@POSIX_ONLY
class TestParallelOnATerminal(unittest.TestCase):
    """--parallel with stdout and stderr on one terminal, as a user runs it: the spinner only draws on a terminal, so
    only a pty shows how the report rows and the spinner line share the screen."""

    def _run(self, delay, sigint_after_rows=None):
        httpd = mock_server.make_server(flavor="generic", delay=delay)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        master, slave = pty.openpty()
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 40, 154, 0, 0))
        with tempfile.TemporaryDirectory() as d:
            cmd = [sys.executable, os.path.join(ROOT, "replay_bench.py"),
                   "--suite", "coding", "--turns", "1-2", "--no-subagents", "--parallel", "3",
                   "--parallel-streams", "clone", "--endpoint", "http://127.0.0.1:%d/v1" % httpd.server_address[1],
                   "--state-file", os.path.join(d, "p.jsonl")]
            env = dict(os.environ, NO_COLOR="1", COLUMNS="154")
            proc = subprocess.Popen(cmd, stdout=slave, stderr=slave, env=env)
            os.close(slave)
            buf, sent, deadline = b"", False, time.monotonic() + 60
            try:
                while time.monotonic() < deadline:
                    if (sigint_after_rows and not sent
                            and buf.decode("utf-8", "replace").count("│ R0") >= sigint_after_rows):
                        proc.send_signal(signal.SIGINT)
                        sent = True
                    ready, _, _ = select.select([master], [], [], 0.1)
                    if ready:
                        try:
                            data = os.read(master, 65536)
                        except OSError:
                            break
                        if not data:
                            break
                        buf += data
                    elif proc.poll() is not None:
                        break
                proc.wait(timeout=10)
            finally:
                if proc.poll() is None:
                    proc.kill()
                os.close(master)
                httpd.shutdown()
                httpd.server_close()
        return proc.returncode, re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", buf.decode("utf-8", "replace"))

    def test_report_rows_never_follow_the_spinner_text(self):
        code, text = self._run(delay=0.3)
        self.assertEqual(code, 0, text[-1500:])
        rows = re.findall(r"[^\r\n]*│ R0\d\d_main", text)
        self.assertEqual(len(rows), 6, text[-1500:])
        for row in rows:
            self.assertTrue(row.startswith("│"), "spinner text left in front of a row: %r" % row[:120])

    def test_the_first_ctrl_c_says_it_is_stopping(self):
        code, text = self._run(delay=1.5, sigint_after_rows=3)
        self.assertEqual(code, 130, text[-1500:])
        self.assertIn("Ctrl+C: stopping, waiting up to 2s", text)
        self.assertNotIn("second interrupt", text)


if __name__ == "__main__":
    unittest.main()
