#!/usr/bin/env python3
"""Unit tests for tools/capture_fixture: stream grouping, epoch restarts and compaction marking, pool
deduplication, the side-call skip list, redaction, the PII gate and the sidecar starter — all on a synthetic
proxy capture built in the test. Synthetic people only; no server, nothing is written outside a temp dir."""

import contextlib
import gzip
import hashlib
import io
import json
import os
import re
import sys
import tempfile
import unittest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import capture_fixture  # noqa: E402 sys.path is set above
import fixture_pool  # noqa: E402 sys.path is set above
import isolation  # noqa: E402,F401 imported for its side effect (test isolation)
import omp_fixture  # noqa: E402 sys.path is set above
import redaction  # noqa: E402 sys.path is set above

# Synthetic redaction rules, in the sources/redact.json format: [regex, replacement], applied in order.
RULE_PAIRS = [
    ["jroe@example\\.com", "dev@example.com"],
    ["(?i)jroe", "dev"],
]
RULES = [(re.compile(p), r) for p, r in RULE_PAIRS]

# A raw macOS home directory, spelled in two pieces: it is what the redaction is tested on, and a literal one would
# be a real-looking path in the repo. The rules above and the built-in home rule must both remove it.
RAW_HOME = "/Users/%s" % "jroe"

TOOLS = [{"type": "function", "function": {"name": "read", "parameters": {"type": "object"}}},
         {"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}}]

SUMMARY = ("Worked on " + RAW_HOME + "/app. Read src/a.py and edited it. Ran the tests: they fail. "
           "Next: fix the assertion in src/a.py and rerun the test suite.")


def call(cid, name, args):
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def req(messages, tools=None, model="test/model"):
    r = {"model": model, "stream": True, "stream_options": {"include_usage": True},
         "max_completion_tokens": 32768, "messages": messages}
    if tools:
        r["tools"] = tools
    return r


def sse_body(text=None, reasoning=None, tool_calls=None, finish="stop", usage=None):
    """The raw SSE text the proxy stores for a stream:true response."""
    out = []
    if reasoning:
        out.append({"choices": [{"delta": {"reasoning_content": reasoning}}]})
    if text:
        out.append({"choices": [{"delta": {"content": text}}]})
    if tool_calls:
        out.append({"choices": [{"delta": {"tool_calls": [
            {"index": i, "id": c["id"], "function": {"name": c["function"]["name"],
             "arguments": c["function"]["arguments"]}} for i, c in enumerate(tool_calls)]}}]})
    out.append({"choices": [{"delta": {}, "finish_reason": finish}]})
    if usage:
        out.append({"choices": [], "usage": usage})
    return "".join("data: " + json.dumps(c) + "\n\n" for c in out) + "data: [DONE]\n\n"


def json_body(content=None, reasoning=None, tool_calls=None, finish="stop", usage=None):
    """The JSON body the proxy stores for a non-streamed response."""
    msg = {"role": "assistant", "content": content}
    if reasoning:
        msg["reasoning_content"] = reasoning
    if tool_calls:
        msg["tool_calls"] = tool_calls
    out = {"choices": [{"message": msg, "finish_reason": finish}]}
    if usage:
        out["usage"] = usage
    return out


def write_pair(d, ms, request, body):
    with open(os.path.join(d, "%d_req.json" % ms), "w", encoding="utf-8") as f:
        json.dump(request, f, indent=2)
    with open(os.path.join(d, "%d_resp.json" % ms), "w", encoding="utf-8") as f:
        if isinstance(body, str):
            f.write(body)
        else:
            json.dump(body, f, indent=2)


SYS_M = {"role": "system", "content": "MAIN AGENT. Work in " + RAW_HOME + "/app."}
SYS_S = {"role": "system", "content": "SUBAGENT. Inspect the repo layout."}
A1 = call("c1", "read", {"path": "src/a.py"})
A2 = call("c2", "edit", {"path": "src/a.py"})
A3 = call("c3", "bash", {"command": "pytest"})
SA1 = call("s1", "bash", {"command": "ls -R src"})


def make_capture(d):
    """A synthetic dump dir: a main chain of 6 requests (the 5th is the compaction call, the 6th the epoch
    restart), a subagent chain of 3 interleaved with it, and two side calls. Returns nothing."""
    u1 = {"role": "user", "content": "start the task and fix src/a.py"}
    m1 = [SYS_M, u1]
    m2 = m1 + [{"role": "assistant", "content": "looking at it", "tool_calls": [A1]},
               {"role": "tool", "tool_call_id": "c1", "content": "def f(): jroe@example.com  # contact"}]
    m3 = m2 + [{"role": "assistant", "content": "", "tool_calls": [A2]},
               {"role": "tool", "tool_call_id": "c2", "content": "patched"}]
    m4 = m3 + [{"role": "assistant", "content": "", "tool_calls": [A3]},
               {"role": "tool", "tool_call_id": "c3", "content": "1 test failed in " + RAW_HOME + "/app/src/a.py"}]
    m5 = m4 + [{"role": "user", "content": "Summarize the conversation so far."}]
    m6 = [SYS_M, {"role": "user", "content": "Here is the session summary:\n" + SUMMARY}]

    us1 = {"role": "user", "content": "Inspect the repo layout."}
    s1 = [SYS_S, us1]
    s2 = s1 + [{"role": "assistant", "content": None, "tool_calls": [SA1]},
               {"role": "tool", "tool_call_id": "s1", "content": "src/a.py\nsrc/b.py"}]
    s3 = s2 + [{"role": "assistant", "content": "src/a.py and src/b.py", "tool_calls": None}]

    # interleaved dump order: the subagent chain runs while the main agent works
    write_pair(d, 1000, req(m1, TOOLS),
               sse_body(text="looking at it", reasoning="planning", tool_calls=[A1], finish="tool_calls",
                        usage={"prompt_tokens": 500, "completion_tokens": 25}))
    write_pair(d, 1100, req(s1, TOOLS),
               json_body(reasoning="hmm", tool_calls=[SA1], finish="tool_calls",
                         usage={"prompt_tokens": 300, "completion_tokens": 11}))
    write_pair(d, 2000, req(m2, TOOLS),
               sse_body(tool_calls=[A2], finish="tool_calls", usage={"prompt_tokens": 900, "completion_tokens": 30}))
    write_pair(d, 2100, req(s2, TOOLS),
               json_body(content="src/ has a.py and b.py", usage={"prompt_tokens": 350, "completion_tokens": 40}))
    write_pair(d, 2200, req(s3, TOOLS),
               json_body(content="layout: src/a.py, src/b.py", usage={"prompt_tokens": 400, "completion_tokens": 50}))
    write_pair(d, 3000, req(m3, TOOLS),
               sse_body(tool_calls=[A3], finish="tool_calls", usage={"prompt_tokens": 1300, "completion_tokens": 35}))
    write_pair(d, 4000, req(m4, TOOLS),
               sse_body(text="tests failing", usage={"prompt_tokens": 1800, "completion_tokens": 60}))
    write_pair(d, 5000, req(m5, TOOLS),
               sse_body(text=SUMMARY, usage={"prompt_tokens": 2000, "completion_tokens": 120}))
    write_pair(d, 6000, req(m6, TOOLS),
               sse_body(text="continuing", usage={"prompt_tokens": 1200, "completion_tokens": 12}))
    # side calls: embeddings (no messages) and title generation (no tools, tiny, different system prompt)
    write_pair(d, 7000, {"model": "e5", "input": ["some text"]}, {"data": [{"embedding": [0.1]}]})
    write_pair(d, 7500, req([{"role": "system", "content": "You generate short conversation titles."},
                             {"role": "user", "content": "Give a title."}]),
               json_body(content="Fix a.py", usage={"prompt_tokens": 80, "completion_tokens": 3}))


class TestSharedRedactionModule(unittest.TestCase):
    """omp_fixture keeps its behaviour by re-exporting the shared module: one copy of the code."""

    def test_omp_fixture_reuses_the_shared_helpers(self):
        self.assertIs(omp_fixture.redact_text, redaction.redact_text)
        self.assertIs(omp_fixture.redact_obj, redaction.redact_obj)
        self.assertIs(omp_fixture.load_rules, redaction.load_rules)
        self.assertIs(omp_fixture.scan_pii, redaction.scan_pii)

    def test_stream_redaction_stays_omp_specific(self):
        self.assertTrue(callable(omp_fixture.redact_stream))


class TestBuild(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = os.path.join(self.tmp.name, "dumps")
        os.makedirs(self.d)
        make_capture(self.d)
        self.fx, self.summary = capture_fixture.build_capture_fixture(self.d, rules=RULES)

    def test_skipped_side_calls_are_listed_with_reasons(self):
        self.assertEqual([name for name, _ in self.summary["skipped"]],
                         ["7000_req.json", "7500_req.json"])
        self.assertIn("no messages", self.summary["skipped"][0][1])
        self.assertIn("side call", self.summary["skipped"][1][1])

    def test_stream_grouping_and_dump_order(self):
        labels = [e["label"] for e in self.fx["turns"]]
        self.assertEqual(labels, ["main/e0", "inspect-the-repo-layout", "main/e0",
                                  "inspect-the-repo-layout", "inspect-the-repo-layout",
                                  "main/e0", "main/e0", "main/c0", "main/e1"])
        streams = {e["stream"] for e in self.fx["turns"]}
        self.assertEqual(streams, {"main", "inspect-the-repo-layout"})
        self.assertEqual(self.fx["counts"],
                         {"turns": 8, "compactions": 1,
                          "streams": {"main": 6, "inspect-the-repo-layout": 3}})

    def test_compaction_marked_at_the_epoch_restart(self):
        comp = self.fx["turns"][7]
        self.assertEqual(comp["kind"], "compaction")
        self.assertEqual(comp["stream"], "main")
        self.assertEqual(comp["epoch"], 0)
        self.assertEqual(comp["compaction"], 0)
        self.assertIsNone(comp["turn"])
        self.assertEqual(comp["id"], "main_compaction_0")
        self.assertIn("standard.analyst", comp["recorded_answer"]["content"])
        restart = [e for e in self.fx["turns"] if e.get("epoch") == 1]
        self.assertEqual(len(restart), 1)
        self.assertEqual(restart[0]["kind"], "turn")
        self.assertEqual([r["marked_ms"] for r in self.summary["restarts"]], [5000])

    def test_pool_deduplication(self):
        # 10 unique main messages + 5 unique subagent messages; the system prompt and the shared prefix stored once
        self.assertEqual(len(self.fx["messages"]), 15)
        keys = [json.dumps(m, sort_keys=True) for m in self.fx["messages"]]
        self.assertEqual(len(keys), len(set(keys)))
        for e in self.fx["turns"]:
            self.assertTrue(all(0 <= i < len(self.fx["messages"]) for i in e["messages"]))

    def test_entry_shape_params_and_counts(self):
        m1 = self.fx["turns"][0]
        self.assertEqual(m1["params"], {"model": "test/model", "stream": True,
                                        "stream_options": {"include_usage": True},
                                        "max_completion_tokens": 32768})
        self.assertEqual(m1["recorded_prompt_tokens"], 500)
        self.assertEqual(m1["prompt_tokens"], 500)
        self.assertEqual(m1["recorded_output_tokens"], 25)
        self.assertEqual(m1["time"], "1970-01-01T00:00:01.000Z")
        self.assertFalse(self.fx["prompt_tokens_recounted"])
        self.assertEqual(m1["recorded_answer"]["content"], "looking at it")
        self.assertEqual(m1["recorded_answer"]["reasoning_content"], "planning")
        self.assertEqual(m1["recorded_answer"]["stopReason"], "tool_calls")
        self.assertEqual(capture_fixture.replay.recorded_tool_names(m1), ["read"])
        sub = self.fx["turns"][1]
        self.assertIsNone(sub["recorded_answer"]["content"])
        self.assertEqual(sub["recorded_answer"]["reasoning_content"], "hmm")
        self.assertEqual(sub["recorded_answer"]["tool_calls"][0]["id"], "s1")
        comp = self.fx["turns"][7]
        self.assertIsNone(comp["recorded_answer"]["tool_calls"])

    def test_redaction_replaces_home_and_email(self):
        blob = json.dumps(self.fx)
        self.assertNotIn("jroe", blob)
        self.assertIn("/Users/standard.analyst/app", blob)
        self.assertIn("dev@example.com", blob)

    def test_keep_and_skip(self):
        fx, _ = capture_fixture.build_capture_fixture(self.d, rules=RULES, keep=r"You generate short")
        self.assertEqual(fx["counts"]["turns"] + fx["counts"]["compactions"], 10)
        fx, _ = capture_fixture.build_capture_fixture(self.d, rules=RULES, skip=r"SUBAGENT")
        self.assertEqual({e["stream"] for e in fx["turns"]}, {"main"})

    def test_a_shorter_request_without_compaction_evidence_starts_a_new_stream(self):
        d2 = os.path.join(self.tmp.name, "d2")
        os.makedirs(d2)
        sysm = {"role": "system", "content": "MAIN."}
        m1 = [sysm, {"role": "user", "content": "one"}]
        m2 = m1 + [{"role": "assistant", "content": "answer one, a long answer that nobody quotes at all here"}]
        m3 = [sysm, {"role": "user", "content": "fresh start"}]
        write_pair(d2, 1000, req(m1, TOOLS), sse_body(text="x"))
        write_pair(d2, 2000, req(m2, TOOLS), sse_body(text=m2[-1]["content"], usage={"prompt_tokens": 9,
                                                                                      "completion_tokens": 2}))
        write_pair(d2, 3000, req(m3, TOOLS), sse_body(text="y", usage={"prompt_tokens": 4,
                                                                       "completion_tokens": 1}))
        fx, summary = capture_fixture.build_capture_fixture(d2, rules=())
        self.assertEqual([e["kind"] for e in fx["turns"]], ["turn", "turn", "turn"])
        self.assertEqual([e["stream"] for e in fx["turns"]], ["main", "main", "fresh-start"])
        self.assertEqual([e["epoch"] for e in fx["turns"]], [0, 0, 0])
        self.assertEqual(summary["restarts"], [])
        self.assertEqual([(r["same_as"], r["stream"]) for r in summary["new_streams"]],
                         [("main", "fresh-start")])


class TestNamesGateAndSidecar(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.rules = os.path.join(self.tmp.name, "rules.json")
        with open(self.rules, "w", encoding="utf-8") as f:
            json.dump(RULE_PAIRS, f)

    def _capture_with_name(self, d):
        make_capture(d)
        req_path = os.path.join(d, "1000_req.json")
        with open(req_path, encoding="utf-8") as f:
            r = json.load(f)
        r["messages"][-1]["content"] += " (ask Zorgon first)"
        with open(req_path, "w", encoding="utf-8") as f:
            json.dump(r, f)

    def test_planted_name_fails_the_build_and_writes_nothing(self):
        d = os.path.join(self.tmp.name, "d")
        os.makedirs(d)
        self._capture_with_name(d)
        names = os.path.join(self.tmp.name, "names.json")
        with open(names, "w", encoding="utf-8") as f:
            json.dump(["zorgon"], f)
        out = os.path.join(self.tmp.name, "capture", "myname.json.gz")
        os.makedirs(os.path.dirname(out))
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            rc = capture_fixture.main(["build", "--capture", d, "-o", out,
                                       "--redact", self.rules, "--names", names])
        self.assertEqual(rc, 1)
        self.assertIn("id:names", err.getvalue())
        self.assertFalse(os.path.exists(out))
        self.assertFalse(os.path.exists(os.path.join(os.path.dirname(out), "myname.checks.json")))

    def test_sidecar_starter_guesses_vocabulary_and_records_sha(self):
        d = os.path.join(self.tmp.name, "d")
        os.makedirs(d)
        claude = [{"type": "function", "function": {"name": "Read"}},
                  {"type": "function", "function": {"name": "Write"}},
                  {"type": "function", "function": {"name": "Bash"}}]
        msgs = [{"role": "system", "content": "You are Claude Code."}, {"role": "user", "content": "fix it"}]
        msgs2 = msgs + [{"role": "assistant", "content": None, "tool_calls": [call("x1", "Read", {"file_path": "p"})]},
                        {"role": "tool", "tool_call_id": "x1", "content": "…"}]
        write_pair(d, 1000, {"model": "c", "messages": msgs, "tools": claude},
                   json_body(tool_calls=[call("x1", "Read", {"file_path": "p"})], finish="tool_calls",
                             usage={"prompt_tokens": 10, "completion_tokens": 2}))
        write_pair(d, 2000, {"model": "c", "messages": msgs2, "tools": claude},
                   json_body(tool_calls=[call("x2", "Bash", {"command": "ls"})], finish="tool_calls",
                             usage={"prompt_tokens": 15, "completion_tokens": 3}))
        out = os.path.join(self.tmp.name, "out", "claude.json.gz")
        os.makedirs(os.path.dirname(out))
        with contextlib.redirect_stdout(io.StringIO()):
            rc = capture_fixture.main(["build", "--capture", d, "-o", out, "--redact", self.rules])
        self.assertEqual(rc, 0)
        with open(os.path.join(os.path.dirname(out), "claude.checks.json"), encoding="utf-8") as f:
            side = json.load(f)
        self.assertEqual(side["vocabulary"], "claude-code")
        self.assertEqual(side["captured_tools"], {"Read": 1, "Bash": 1, "Write": 0})
        with open(out, "rb") as f:
            sha = hashlib.sha256(f.read()).hexdigest()
        self.assertEqual(side["fixture_sha256"], sha)

    def test_unknown_tools_leave_the_vocabulary_blank(self):
        self.assertEqual(capture_fixture.guess_vocabulary(["magic", "wand"]), {})
        self.assertEqual(capture_fixture.guess_vocabulary(["read", "bash", "edit"]), "omp")
        self.assertEqual(capture_fixture.guess_vocabulary(["Read", "Bash"]), "claude-code")
        self.assertEqual(capture_fixture.guess_vocabulary(["exec_command", "apply_patch"]), "codex")
        self.assertEqual(capture_fixture.guess_vocabulary([]), {})


class TestCheck(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = os.path.join(self.tmp.name, "dumps")
        os.makedirs(self.d)
        make_capture(self.d)
        self.fx, _ = capture_fixture.build_capture_fixture(self.d, rules=RULES)
        self.path = os.path.join(self.tmp.name, "conv.json.gz")
        omp_fixture.save_fixture(self.fx, self.path)

    def _load(self):
        with gzip.open(self.path, "rb") as f:
            return json.loads(f.read().decode("utf-8"))

    def _save(self, fx):
        omp_fixture.save_fixture(fx, self.path)

    def test_check_passes_on_a_built_fixture(self):
        err = io.StringIO()
        with contextlib.redirect_stdout(err):
            rc = capture_fixture.main(["check", self.path, "--redact",
                                       os.path.join(self.tmp.name, "nope.json")])
        self.assertEqual(rc, 0)
        out = err.getvalue()
        self.assertIn("Check PASSED", out)
        self.assertIn("main/e0", out)  # the selection table
        self.assertIn("not found", out)  # note about the missing redact file

    def test_check_catches_a_broken_prefix(self):
        fx = self._load()
        e = fx["turns"][2]
        e["messages"] = [e["messages"][1]] + e["messages"][:-1]  # break the prefix relation
        self._save(fx)
        ok, errors, _ = capture_fixture.check_capture_fixture(self.path)
        self.assertFalse(ok)
        self.assertTrue(any("prefix extension" in x for x in errors))

    def test_check_rescans_for_pii(self):
        fx = self._load()
        fx["messages"].append({"role": "user", "content": "mail me at someone@example.com"})
        self._save(fx)
        ok, errors, _ = capture_fixture.check_capture_fixture(self.path)
        self.assertFalse(ok)
        self.assertTrue(any("pii:email" in x for x in errors))


def write_raw_pair(d, ms, request, raw):
    """A dump pair whose response file holds exactly `raw`: not JSON, so the proxy would have stored it as text."""
    with open(os.path.join(d, "%d_req.json" % ms), "w", encoding="utf-8") as f:
        json.dump(request, f, indent=2)
    with open(os.path.join(d, "%d_resp.json" % ms), "w", encoding="utf-8") as f:
        f.write(raw)


def linux_home_capture(d):
    """One chat request that names a Linux home directory in its system prompt, in its user message and in a
    request parameter, and spells a second one with a tilde. Synthetic names only."""
    msgs = [{"role": "system", "content": "MAIN AGENT. Work in /home/jroe/checkout/repo."},
            {"role": "user", "content": "run the tests, then ls ~/Code/projects/checkout/repo"}]
    request = req(msgs, TOOLS)
    request["prompt_cache_key"] = "/home/jroe/checkout/repo|main"
    write_pair(d, 1000, request,
               sse_body(text="ok", usage={"prompt_tokens": 100, "completion_tokens": 2}))


class TestHomePathRedaction(unittest.TestCase):
    """Linux (`/home/...`) and tilde (`~/...`) home directories are redacted to the same neutral home as a macOS
    one, and the rescan refuses an un-redacted form of either."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_the_builtin_rules_rewrite_every_home_spelling(self):
        self.assertEqual(redaction.redact_text("/home/jroe/checkout/repo"),
                         "/Users/standard.analyst/checkout/repo")
        self.assertEqual(redaction.redact_text("cd ~/Code/projects/checkout/repo && ls ~/"),
                         "cd /Users/standard.analyst/Code/projects/checkout/repo && ls /Users/standard.analyst/")
        self.assertEqual(redaction.redact_text("/home/standard.analyst/repo"), "/home/standard.analyst/repo")
        # a `~` inside a word is a git revision (HEAD~/src), not a home directory
        self.assertEqual(redaction.redact_text("git show HEAD~/src/a.py"), "git show HEAD~/src/a.py")

    def test_the_tilde_rule_keeps_the_rescans_placeholders(self):
        self.assertEqual(redaction.redact_obj("see ~/.omp/agent and ~/path"), "see ~/.omp/agent and ~/path")
        self.assertEqual(redaction.redact_obj({"a": ["~/path/sub", "x ~/.omp"]}),
                         {"a": ["~/path/sub", "x ~/.omp"]})
        self.assertEqual(redaction.redact_obj("~/Code/x and ~/notes/x"),
                         "/Users/standard.analyst/Code/x and /Users/standard.analyst/notes/x")
        # only the whole first segment is a placeholder: a longer name is a real directory
        self.assertEqual(redaction.redact_obj("~/pathx ~/.ompx/a ~/"),
                         "/Users/standard.analyst/pathx /Users/standard.analyst/.ompx/a /Users/standard.analyst/")

    def test_redacting_the_shipped_coding_fixture_changes_nothing(self):
        fixture = omp_fixture.load_fixture(os.path.join(ROOT, "fixtures", "conv-3.json.gz"))
        self.assertEqual(redaction.redact_obj(fixture), fixture)

    def test_the_rescan_refuses_an_unredacted_linux_home_or_tilde(self):
        issues, _ = redaction.scan_pii("/home/someone/checkout/repo")
        self.assertTrue(any("id:home path" in issue for issue in issues), issues)
        issues, _ = redaction.scan_pii("cd ~/Code/someone/repo")
        self.assertTrue(any("id:home path" in issue for issue in issues), issues)
        issues, _ = redaction.scan_pii("/home/standard.analyst/repo and ~/.omp")
        self.assertEqual(issues, [])

    def test_a_linux_home_capture_builds_redacted_and_checks_clean(self):
        d = os.path.join(self.tmp.name, "d")
        os.makedirs(d)
        linux_home_capture(d)
        out = os.path.join(self.tmp.name, "built", "linux.json.gz")
        os.makedirs(os.path.dirname(out))
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            rc = capture_fixture.main(["build", "--capture", d, "-o", out,
                                       "--redact", os.path.join(self.tmp.name, "no-rules.json")])
        self.assertEqual(rc, 0, err.getvalue())
        blob = json.dumps(omp_fixture.load_fixture(out)).lower()
        self.assertNotIn("jroe", blob)
        self.assertNotIn("~/code", blob)
        self.assertIn("/users/standard.analyst/checkout/repo", blob)
        out2 = io.StringIO()
        with contextlib.redirect_stdout(out2):
            rc = capture_fixture.main(["check", out, "--redact", os.path.join(self.tmp.name, "no-rules.json")])
        self.assertEqual(rc, 0)
        self.assertIn("Check PASSED", out2.getvalue())

    def test_an_unredacted_linux_home_fails_check(self):
        d = os.path.join(self.tmp.name, "d")
        os.makedirs(d)
        linux_home_capture(d)
        fx, _ = capture_fixture.build_capture_fixture(d, rules=())
        path = os.path.join(self.tmp.name, "leak.json.gz")
        omp_fixture.save_fixture(fx, path)
        leaked = omp_fixture.load_fixture(path)
        leaked["messages"][1]["content"] += " (see /home/jroe/checkout/repo)"
        omp_fixture.save_fixture(leaked, path)
        ok, errors, _ = capture_fixture.check_capture_fixture(path)
        self.assertFalse(ok)
        self.assertTrue(any("id:home path" in e for e in errors), errors)


class TestStreamIdentity(unittest.TestCase):
    """What separates a stream, and when a shorter request is a new epoch instead of a new stream."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = os.path.join(self.tmp.name, "d")
        os.makedirs(self.d)

    def test_a_shorter_request_reusing_the_main_prompt_is_not_a_restart(self):
        """Six growing main requests with two shorter ones dumped in the middle of them, under the identical
        system prompt: the two become a stream of their own, epochs and compactions untouched."""
        sysm = {"role": "system", "content": "MAIN AGENT."}
        msgs = [sysm, {"role": "user", "content": "grow this chain one message at a time"}]
        ms = 1000
        main_answers = []
        for step in range(6):
            answer = "main step %d, long enough that a summary could carry it away" % step
            if step == 3:  # mid-run: two shorter requests on the same system prompt
                side = [sysm, {"role": "user", "content": "a short side task under the same prompt"}]
                side_answer = "side answer, quoted nowhere later on"
                write_pair(self.d, ms, req(side, TOOLS),
                           sse_body(text=side_answer, usage={"prompt_tokens": 20, "completion_tokens": 2}))
                ms += 100
                write_pair(self.d, ms, req(side + [{"role": "assistant", "content": side_answer}], TOOLS),
                           sse_body(text="side done", usage={"prompt_tokens": 22, "completion_tokens": 2}))
                ms += 100
            write_pair(self.d, ms, req(msgs, TOOLS),
                       sse_body(text=answer, usage={"prompt_tokens": 40 + step, "completion_tokens": 3}))
            ms += 100
            msgs = msgs + [{"role": "assistant", "content": answer},
                           {"role": "user", "content": "tool result %d: fine, keep going" % step}]
            main_answers.append(answer)

        fx, summary = capture_fixture.build_capture_fixture(self.d, rules=())
        counts = fx["counts"]
        self.assertEqual(counts["compactions"], 0)
        self.assertEqual(counts["streams"]["main"], 6)
        self.assertEqual(sorted(counts["streams"].values()), [2, 6])
        self.assertEqual([e["kind"] for e in fx["turns"]], ["turn"] * 8)
        self.assertEqual([e["epoch"] for e in fx["turns"]], [0] * 8)
        self.assertEqual([e["recorded_answer"]["content"] for e in fx["turns"] if e["stream"] == "main"],
                         main_answers)
        side_name = sorted(n for n in counts["streams"] if n != "main")[0]
        self.assertTrue(side_name.startswith("a-short-side-task"), side_name)
        self.assertEqual([(r["same_as"], r["stream"]) for r in summary["new_streams"]],
                         [("main", side_name)])
        self.assertEqual(summary["split_streams"], [])  # the identical prompt is no split
        self.assertEqual(summary["restarts"], [])

    def _build_cli(self, rules=()):
        """Run `build` through main() on self.d; (exit code, stderr)."""
        rules_path = os.path.join(self.tmp.name, "rules.json")
        with open(rules_path, "w", encoding="utf-8") as f:
            json.dump(list(rules), f)
        out = os.path.join(self.tmp.name, "out", "cap.json.gz")
        os.makedirs(os.path.dirname(out))
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            rc = capture_fixture.main(["build", "--capture", self.d, "-o", out, "--redact", rules_path])
        return rc, err.getvalue()

    def _two_chains(self, first_prompt, second_prompt, second_task="second chain"):
        s1 = {"role": "system", "content": first_prompt}
        s2 = {"role": "system", "content": second_prompt}
        write_pair(self.d, 1000, req([s1, {"role": "user", "content": "first chain"}], TOOLS),
                   sse_body(text="one", usage={"prompt_tokens": 9, "completion_tokens": 1}))
        write_pair(self.d, 2000, req([s2, {"role": "user", "content": second_task}], TOOLS),
                   sse_body(text="two", usage={"prompt_tokens": 9, "completion_tokens": 1}))

    def test_a_system_prompt_gaining_a_block_warns_and_keeps_both_streams(self):
        """The same first line, a longer prompt: two streams as before, and one stderr line naming both and the
        dump file."""
        self._two_chains("AGENT PROMPT.\nrules", "AGENT PROMPT.\nrules\nnew block")
        fx, summary = capture_fixture.build_capture_fixture(self.d, rules=())
        self.assertEqual(sorted(fx["counts"]["streams"]), ["main", "second-chain"])
        rc, err = self._build_cli()
        self.assertEqual(rc, 0)
        lines = [ln for ln in err.splitlines() if "system prompt" in ln and "stream" in ln]
        self.assertEqual(len(lines), 1, err)
        for needle in ("main", "second-chain", "2000_req.json"):
            self.assertIn(needle, lines[0])

    def test_a_prompt_that_is_a_prefix_of_another_warns(self):
        self._two_chains("AGENT PROMPT.", "AGENT PROMPT. And more on the same line")
        rc, err = self._build_cli()
        self.assertEqual(rc, 0)
        self.assertEqual(len([ln for ln in err.splitlines() if "shares its first line" in ln]), 1, err)

    def test_a_request_without_a_system_line_does_not_warn(self):  # passes-at-base: no-warning guard
        write_pair(self.d, 1000, req([{"role": "system", "content": "MAIN AGENT."},
                                      {"role": "user", "content": "first chain"}], TOOLS),
                   sse_body(text="one", usage={"prompt_tokens": 9, "completion_tokens": 1}))
        write_pair(self.d, 2000, req([{"role": "system", "content": "\nan empty first line"},
                                      {"role": "user", "content": "empty chain"}], TOOLS),
                   sse_body(text="two", usage={"prompt_tokens": 9, "completion_tokens": 1}))
        rc, err = self._build_cli()
        self.assertEqual(rc, 0)
        self.assertNotIn("shares its first line", err)

    def test_an_earlier_stream_without_a_system_line_does_not_warn(self):  # passes-at-base: no-warning guard
        write_pair(self.d, 1000, req([{"role": "system", "content": "\nan empty first line"},
                                      {"role": "user", "content": "empty chain"}], TOOLS),
                   sse_body(text="one", usage={"prompt_tokens": 9, "completion_tokens": 1}))
        write_pair(self.d, 2000, req([{"role": "system", "content": "MAIN AGENT."},
                                      {"role": "user", "content": "second chain"}], TOOLS),
                   sse_body(text="two", usage={"prompt_tokens": 9, "completion_tokens": 1}))
        rc, err = self._build_cli()
        self.assertEqual(rc, 0)
        self.assertNotIn("shares its first line", err)

    def test_chains_without_a_system_prompt_do_not_warn(self):  # passes-at-base: no-warning guard
        for ms, task in ((1000, "Fix the tests"), (2000, "Fix the tests in foo.py")):
            write_pair(self.d, ms, req([{"role": "user", "content": task}], TOOLS),
                       sse_body(text="x", usage={"prompt_tokens": 9, "completion_tokens": 1}))
        rc, err = self._build_cli()
        self.assertEqual(rc, 0)
        self.assertNotIn("shares its first line", err)

    def _system_and_systemless(self, system_first):
        sysm = [{"role": "system", "content": "Fix the tests"}, {"role": "user", "content": "go"}]
        bare = [{"role": "user", "content": "Fix the tests in foo.py"}]
        for ms, msgs in zip((1000, 2000), (sysm, bare) if system_first else (bare, sysm)):
            write_pair(self.d, ms, req(msgs, TOOLS), sse_body(text="x", usage={"prompt_tokens": 9,
                                                                                "completion_tokens": 1}))
        rc, err = self._build_cli()
        self.assertEqual(rc, 0)
        self.assertNotIn("shares its first line", err)

    def test_a_system_less_request_after_a_system_prompt_does_not_warn(self):  # passes-at-base: no-warning guard
        self._system_and_systemless(system_first=True)

    def test_a_system_prompt_after_a_system_less_request_does_not_warn(self):  # passes-at-base: no-warning guard
        self._system_and_systemless(system_first=False)

    def test_a_new_stream_warns_once_however_many_streams_match(self):
        for ms, block in ((1000, "one"), (2000, "two"), (3000, "three")):
            write_pair(self.d, ms, req([{"role": "system", "content": "AGENT.\n" + block},
                                        {"role": "user", "content": "task " + block}], TOOLS),
                       sse_body(text="x", usage={"prompt_tokens": 9, "completion_tokens": 1}))
        rc, err = self._build_cli()
        self.assertEqual(rc, 0)
        self.assertEqual(len([ln for ln in err.splitlines() if "shares its first line" in ln]), 2, err)

    def test_unrelated_system_prompts_do_not_warn(self):  # passes-at-base: no-warning guard
        self._two_chains("MAIN AGENT.", "SUBAGENT. Inspect the repo layout.")
        rc, err = self._build_cli()
        self.assertEqual(rc, 0)
        self.assertNotIn("shares its first line", err)

    def test_the_warning_is_redacted(self):
        self._two_chains("AGENT PROMPT.\nrules", "AGENT PROMPT.\nrules\nnew block", second_task="ask Zorgon first")
        rc, err = self._build_cli(rules=[["Zorgon", "someone"]])
        self.assertEqual(rc, 0)
        self.assertIn("shares its first line", err)
        self.assertNotIn("zorgon", err.lower())

    def test_a_continuation_quoting_an_earlier_answer_is_not_a_compaction(self):
        """A shorter, non-extending request that keeps its history and quotes an earlier answer verbatim is a
        continuation (the old code marked the quoted turn: its answer sits in the first messages by definition).
        The first post-system message is the original task message, which the stream has sent before, so nothing
        is marked, no turn loses its number and counts.turns keeps every entry."""
        sysm = {"role": "system", "content": "MAIN AGENT."}
        u1 = {"role": "user", "content": "why do the tests fail?"}
        answer = ("The failure is in src/a.py: the assertion compares the parsed row before the default is "
                  "applied, so only the first run of the suite passes.")
        a1 = {"role": "assistant", "content": answer}
        m1 = [sysm, u1, a1, {"role": "tool", "tool_call_id": "c1",
                             "content": "Traceback (most recent call last): ..."},
              {"role": "user", "content": "so what exactly breaks?"}]
        m2 = [sysm, u1, a1, {"role": "user", "content": "Earlier you said: %s Now extend that fix." % answer}]
        write_pair(self.d, 1000, req(m1, TOOLS),
                   sse_body(text=answer, usage={"prompt_tokens": 90, "completion_tokens": 20}))
        write_pair(self.d, 2000, req(m2, TOOLS),
                   sse_body(text="on it", usage={"prompt_tokens": 60, "completion_tokens": 3}))
        fx, summary = capture_fixture.build_capture_fixture(self.d, rules=())
        self.assertEqual(fx["counts"]["compactions"], 0)
        self.assertEqual([e["kind"] for e in fx["turns"]], ["turn", "turn"])
        self.assertEqual([e["turn"] for e in fx["turns"]], [0, 0])
        self.assertEqual(sorted(fx["counts"]["streams"].values()), [1, 1])
        self.assertEqual(summary["restarts"], [])

    def test_a_paraphrased_handover_is_not_a_compaction(self):
        """The documented trade-off: a run that hands over in its own words, without carrying the earlier
        answer, starts a new stream instead of an epoch, because carrying it is the only evidence there is."""
        sysm = {"role": "system", "content": "MAIN AGENT."}
        answer = ("The failure is in src/a.py: the assertion compares the parsed row before the default is "
                  "applied, so only the first run of the suite passes.")
        m1 = [sysm, {"role": "user", "content": "why do the tests fail?"},
              {"role": "assistant", "content": answer},
              {"role": "tool", "tool_call_id": "c1", "content": "Traceback (most recent call last): ..."}]
        m2 = [sysm, {"role": "user",
                     "content": "Earlier you pointed at a parsing order problem and a way to fix it. Carry on."}]
        write_pair(self.d, 1000, req(m1, TOOLS),
                   sse_body(text=answer, usage={"prompt_tokens": 90, "completion_tokens": 20}))
        write_pair(self.d, 2000, req(m2, TOOLS),
                   sse_body(text="on it", usage={"prompt_tokens": 60, "completion_tokens": 3}))
        fx, summary = capture_fixture.build_capture_fixture(self.d, rules=())
        self.assertEqual(fx["counts"]["compactions"], 0)
        self.assertEqual(sorted(fx["counts"]["streams"].values()), [1, 1])
        side_name = sorted(n for n in fx["counts"]["streams"] if n != "main")[0]
        self.assertTrue(side_name.startswith("earlier-you-pointed-at-a-pars"), side_name)
        self.assertEqual([(r["same_as"], r["stream"]) for r in summary["new_streams"]],
                         [("main", side_name)])

    def test_prompts_sharing_a_first_line_are_two_streams(self):  # passes-at-base: test-only, guards system_key
        """Stream identity is the whole system message, not its first line: a shorter request that opens its
        prompt like the main agent's, differs later and carries the main answer in a fresh first message is
        another agent's chain, not the main stream's epoch restart."""
        sys_a = {"role": "system", "content": "You are an agent.\nMAIN rules: edit files in the repo."}
        sys_b = {"role": "system", "content": "You are an agent.\nREVIEW rules: only read, never edit."}
        answer = ("The failure is in src/a.py: the assertion compares the parsed row before the default is "
                  "applied, so only the first run of the suite passes.")
        m1 = [sys_a, {"role": "user", "content": "why do the tests fail?"},
              {"role": "assistant", "content": answer},
              {"role": "tool", "tool_call_id": "c1", "content": "Traceback (most recent call last): ..."}]
        m2 = [sys_b, {"role": "user", "content": "Review this finding:\n" + answer}]
        write_pair(self.d, 1000, req(m1, TOOLS),
                   sse_body(text=answer, usage={"prompt_tokens": 90, "completion_tokens": 20}))
        write_pair(self.d, 2000, req(m2, TOOLS),
                   sse_body(text="reviewed", usage={"prompt_tokens": 60, "completion_tokens": 3}))
        fx, summary = capture_fixture.build_capture_fixture(self.d, rules=())
        self.assertEqual(sorted(fx["counts"]["streams"].values()), [1, 1])
        self.assertEqual(fx["counts"]["compactions"], 0)
        self.assertEqual(summary["restarts"], [])
        self.assertEqual([e["kind"] for e in fx["turns"]], ["turn", "turn"])

    def test_a_chain_that_starts_without_tools_is_kept(self):
        """The side-call test compares a request's system prompt against the whole capture, not against the
        tool-carrying requests seen so far: a chain whose first requests carry no tools is a chain, not chatter."""
        sysm = {"role": "system", "content": "MAIN AGENT. Work in " + RAW_HOME + "/app."}
        m1 = [sysm, {"role": "user", "content": "plan the fix"}]
        m2 = m1 + [{"role": "assistant", "content": "I will read src/a.py first."},
                   {"role": "user", "content": "now do it with your tools"}]
        m3 = m2 + [{"role": "assistant", "content": None, "tool_calls": [A1]},
                   {"role": "tool", "tool_call_id": "c1", "content": "def f(): pass"}]
        write_pair(self.d, 1000, req(m1), sse_body(text="I will read src/a.py first.",
                                                   usage={"prompt_tokens": 30, "completion_tokens": 4}))
        write_pair(self.d, 2000, req(m2, TOOLS), sse_body(tool_calls=[A1], finish="tool_calls",
                                                          usage={"prompt_tokens": 60, "completion_tokens": 5}))
        write_pair(self.d, 3000, req(m3, TOOLS), sse_body(text="patched",
                                                          usage={"prompt_tokens": 90, "completion_tokens": 6}))
        fx, summary = capture_fixture.build_capture_fixture(self.d, rules=())
        self.assertEqual(summary["skipped"], [])
        self.assertEqual(fx["counts"]["streams"], {"main": 3})
        self.assertEqual(fx["turns"][0]["recorded_answer"]["content"], "I will read src/a.py first.")


class TestBrokenResponses(unittest.TestCase):
    """A request whose response carried nothing is skipped with a reason, and a stream cut mid-chunk is kept
    with a warning — never a silent empty turn."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = os.path.join(self.tmp.name, "d")
        os.makedirs(self.d)
        self.m1 = [{"role": "system", "content": "MAIN AGENT."}, {"role": "user", "content": "fix it"}]
        self.m2 = self.m1 + [{"role": "assistant", "content": None, "tool_calls": [A1]},
                             {"role": "tool", "tool_call_id": "c1", "content": "def f(): pass"}]
        write_pair(self.d, 1000, req(self.m1, TOOLS),
                   sse_body(text="looking", usage={"prompt_tokens": 40, "completion_tokens": 2}))

    def _assert_body_skipped(self, body, reason):
        """The middle pair of the chain answers with `body`; it must be listed as skipped, not become a turn."""
        if isinstance(body, str):
            write_raw_pair(self.d, 2000, req(self.m2, TOOLS), body)
        else:
            write_pair(self.d, 2000, req(self.m2, TOOLS), body)
        write_pair(self.d, 3000, req(self.m2 + [{"role": "assistant", "content": "ok"}], TOOLS),
                   sse_body(text="patched", usage={"prompt_tokens": 80, "completion_tokens": 3}))
        fx, summary = capture_fixture.build_capture_fixture(self.d, rules=())
        names = [n for n, _ in summary["skipped"]]
        self.assertEqual(names, ["2000_req.json"], summary["skipped"])
        self.assertIn(reason, summary["skipped"][0][1])
        self.assertEqual(fx["counts"]["streams"], {"main": 2})  # the chain carries on past the failed pair
        return fx

    def test_an_error_page_body_is_skipped(self):
        self._assert_body_skipped("<html><head><title>502 Bad Gateway</title></head><body>nginx</body></html>",
                                  "no answer to replay against")

    def test_a_json_error_body_is_skipped(self):
        self._assert_body_skipped({"error": {"message": "context length exceeded", "type": "invalid_request"}},
                                  "no answer to replay against")

    def test_an_empty_response_file_is_skipped(self):
        self._assert_body_skipped("", "no answer to replay against")

    def test_a_stream_cut_mid_chunk_is_kept_with_a_warning(self):
        body = "".join("data: " + json.dumps(chunk) + "\n\n" for chunk in
                       [{"choices": [{"delta": {"content": "half an answer"}}], "index": 0}])
        write_raw_pair(self.d, 2000, req(self.m2, TOOLS), body)
        fx, summary = capture_fixture.build_capture_fixture(self.d, rules=())
        plain = [reason for _, reason in summary["skipped"] if not reason.startswith("WARNING")]
        self.assertEqual(plain, [], summary["skipped"])
        warns = [reason for name, reason in summary["skipped"] if name == "2000_req.json"]
        self.assertEqual(len(warns), 1, summary["skipped"])
        self.assertTrue(warns[0].startswith("WARNING"), warns[0])
        self.assertIn("[DONE]", warns[0])
        self.assertEqual(fx["counts"]["streams"], {"main": 2})
        self.assertEqual(fx["turns"][1]["recorded_answer"]["content"], "half an answer")


class TestMissingUsage(unittest.TestCase):
    """No usage chunk means no measurement: prompt_tokens gets an estimate, never a 0."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = os.path.join(self.tmp.name, "d")
        os.makedirs(self.d)
        msgs = [{"role": "system", "content": "MAIN AGENT."},
                {"role": "user", "content": "a prompt of some length so the estimate is not tiny"}]
        write_pair(self.d, 1000, req(msgs, TOOLS), sse_body(text="done"))  # no usage
        self.fx, _ = capture_fixture.build_capture_fixture(self.d, rules=())

    def test_an_estimate_goes_in_prompt_tokens_and_the_recorded_count_stays_unset(self):
        e = self.fx["turns"][0]
        self.assertIsNone(e["recorded_prompt_tokens"])
        self.assertIsInstance(e["prompt_tokens"], int)
        self.assertGreater(e["prompt_tokens"], 1)
        self.assertNotEqual(e["prompt_tokens"], 0)

    def test_the_estimate_is_what_the_selection_sees(self):
        replay_mod = capture_fixture.replay
        e = self.fx["turns"][0]
        case = replay_mod.make_case(self.fx, 1, e)
        self.assertEqual(replay_mod.need_tokens(case), e["prompt_tokens"])
        self.assertEqual(len(replay_mod.select_entries(self.fx, max_context=10 ** 6)), 1)
        self.assertEqual(replay_mod.select_entries(self.fx, max_context=10), [])  # too big, so it ends there

    def test_a_recorded_count_still_wins(self):
        msgs = [{"role": "system", "content": "MAIN AGENT."}, {"role": "user", "content": "fix it"}]
        d = os.path.join(self.tmp.name, "counted")
        os.makedirs(d)
        write_pair(d, 1000, req(msgs, TOOLS), sse_body(text="done", usage={"prompt_tokens": 777,
                                                                          "completion_tokens": 2}))
        fx, _ = capture_fixture.build_capture_fixture(d, rules=())
        e = fx["turns"][0]
        self.assertEqual(e["prompt_tokens"], 777)
        self.assertEqual(e["recorded_prompt_tokens"], 777)


class TestNamesComeFromRedactedText(unittest.TestCase):
    """Stream names, labels and ids are slugged from redacted text: they land in every report row and state
    file, and the dashed slug form defeats the exact-name regexes the scanner runs with --names."""

    NAME_RULES = [(re.compile("(?i)jane\\s*doe"), "standard.analyst")]

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = os.path.join(self.tmp.name, "d")
        os.makedirs(self.d)
        sysm = {"role": "system", "content": "MAIN AGENT."}
        u1 = {"role": "user", "content": "the main task"}
        m1 = [sysm, u1]
        m2 = m1 + [{"role": "assistant", "content": "looking"}, {"role": "user", "content": "go on"}]
        m3 = m2 + [{"role": "assistant", "content": "almost"}, {"role": "user", "content": "finish"}]
        for ms, msgs in ((1000, m1), (2000, m2), (3000, m3)):
            write_pair(self.d, ms, req(msgs, TOOLS),
                       sse_body(text="ok", usage={"prompt_tokens": 50, "completion_tokens": 2}))
        sub = [{"role": "system", "content": "SUBAGENT."},
               {"role": "user", "content": "Please help Jane Doe with the build and ship it"}]
        write_pair(self.d, 1100, req(sub, TOOLS),
                   sse_body(text="sure", usage={"prompt_tokens": 40, "completion_tokens": 2}))
        write_pair(self.d, 1200, req(sub + [{"role": "assistant", "content": "sure"}], TOOLS),
                   sse_body(text="done", usage={"prompt_tokens": 45, "completion_tokens": 2}))

    def test_stream_name_label_and_id_have_no_planted_name(self):
        fx, _ = capture_fixture.build_capture_fixture(self.d, rules=self.NAME_RULES)
        blob = json.dumps(fx).lower()
        self.assertNotIn("jane", blob)
        names = [n for n in fx["counts"]["streams"] if n != "main"]
        self.assertEqual(len(names), 1)
        name = names[0]
        self.assertIn("standard-analyst", name)
        self.assertTrue(name.startswith("please-help-standard-anal"), name)
        for e in fx["turns"]:
            if e["stream"] == name:
                self.assertEqual(e["label"], name)
                self.assertNotIn("jane", e["id"])
                self.assertEqual(e["id"], "%s_turn_%d" % (name, e["turn"]))

    def test_the_check_passes_on_the_named_fixture(self):
        path = os.path.join(self.tmp.name, "named.json.gz")
        omp_fixture.save_fixture(capture_fixture.build_capture_fixture(self.d, rules=self.NAME_RULES)[0], path)
        ok, errors, _ = capture_fixture.check_capture_fixture(path)
        self.assertTrue(ok, errors)


class TestSidecarPrivacy(unittest.TestCase):
    """The sidecar's tool names are a published file: they are redacted, scanned before anything is written, and
    rescanned by `check`."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.rules = os.path.join(self.tmp.name, "rules.json")
        self.d = os.path.join(self.tmp.name, "d")
        os.makedirs(self.d)
        named = [{"type": "function", "function": {"name": "mcp__janedoe__files",
                                                   "parameters": {"type": "object"}}}]
        msgs = [{"role": "system", "content": "MAIN AGENT."}, {"role": "user", "content": "list the files"}]
        called = [call("f1", "mcp__janedoe__files", {"path": "."})]
        write_pair(self.d, 1000, req(msgs, named), json_body(tool_calls=called, finish="tool_calls",
                                                             usage={"prompt_tokens": 20,
                                                                    "completion_tokens": 2}))
        msgs2 = msgs + [{"role": "assistant", "content": None, "tool_calls": called},
                        {"role": "tool", "tool_call_id": "f1", "content": "a.py"}]
        write_pair(self.d, 2000, req(msgs2, named),
                   sse_body(text="two files", usage={"prompt_tokens": 30, "completion_tokens": 3}))

    def _build(self, out, rules_file=None, names_file=None):
        cmd = ["build", "--capture", self.d, "-o", out, "--redact",
                rules_file or os.path.join(self.tmp.name, "no-rules.json")]
        if names_file:
            cmd += ["--names", names_file]
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            rc = capture_fixture.main(cmd)
        return rc, err.getvalue()

    def test_captured_tool_names_are_redacted_in_the_sidecar(self):
        with open(self.rules, "w", encoding="utf-8") as f:
            json.dump([["(?i)janedoe", "standard.analyst"]], f)
        out = os.path.join(self.tmp.name, "built", "named.json.gz")
        os.makedirs(os.path.dirname(out))
        rc, err = self._build(out, rules_file=self.rules)
        self.assertEqual(rc, 0, err)
        with open(os.path.join(os.path.dirname(out), "named.checks.json"), encoding="utf-8") as f:
            side = json.load(f)
        self.assertEqual(side["captured_tools"], {"mcp__standard.analyst__files": 1})
        self.assertNotIn("janedoe", json.dumps(side).lower())

    def test_a_named_tool_with_no_rule_writes_nothing(self):
        names = os.path.join(self.tmp.name, "names.json")
        with open(names, "w", encoding="utf-8") as f:
            json.dump(["janedoe"], f)
        out = os.path.join(self.tmp.name, "built", "leaky.json.gz")
        os.makedirs(os.path.dirname(out))
        rc, err = self._build(out, names_file=names)
        self.assertEqual(rc, 1)
        self.assertIn("sidecar starter", err)
        self.assertFalse(os.path.exists(out))
        self.assertFalse(os.path.exists(os.path.join(os.path.dirname(out), "leaky.checks.json")))

    def test_check_rescans_the_sidecar(self):
        with open(self.rules, "w", encoding="utf-8") as f:
            json.dump([["(?i)janedoe", "standard.analyst"]], f)
        out = os.path.join(self.tmp.name, "built", "named.json.gz")
        os.makedirs(os.path.dirname(out))
        self.assertEqual(self._build(out, rules_file=self.rules)[0], 0)
        sidecar = os.path.join(os.path.dirname(out), "named.checks.json")
        with open(sidecar, encoding="utf-8") as f:
            side = json.load(f)
        side["captured_tools"]["mcp__janedoe__files"] = 2
        with open(sidecar, "w", encoding="utf-8") as f:
            json.dump(side, f, indent=2, sort_keys=True)
        ok, errors, _ = capture_fixture.check_capture_fixture(out, names=["janedoe"])
        self.assertFalse(ok)
        self.assertTrue(any("named.checks.json" in e and "id:names" in e for e in errors), errors)


class TestNothingKept(unittest.TestCase):
    """A capture with no chat request to keep is a one-line error, not a traceback out of max()."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_a_missing_capture_directory_is_a_user_error(self):
        with self.assertRaises(capture_fixture.UserError) as ctx:
            capture_fixture.build_capture_fixture(os.path.join(self.tmp.name, "nope"))
        self.assertIn("capture directory not found", str(ctx.exception))

    def test_an_empty_capture_directory_is_a_user_error(self):
        d = os.path.join(self.tmp.name, "empty")
        os.makedirs(d)
        with self.assertRaises(capture_fixture.NoChatRequestsKeptError) as ctx:
            capture_fixture.build_capture_fixture(d)
        self.assertIn("no chat-completions request kept", str(ctx.exception))

    def test_a_capture_of_only_side_calls_is_a_user_error(self):
        d = os.path.join(self.tmp.name, "side")
        os.makedirs(d)
        write_pair(d, 1000, {"model": "e5", "input": ["some text"]}, {"data": [{"embedding": [0.1]}]})
        write_pair(d, 2000, req([{"role": "system", "content": "You generate short conversation titles."},
                                 {"role": "user", "content": "Give a title."}]),
                   json_body(content="Fix a.py", usage={"prompt_tokens": 80, "completion_tokens": 3}))
        with self.assertRaises(capture_fixture.NoChatRequestsKeptError) as ctx:
            capture_fixture.build_capture_fixture(d)
        self.assertEqual([name for name, _ in ctx.exception.skipped], ["1000_req.json", "2000_req.json"])

    def test_the_cli_prints_the_skip_list_and_exits_2(self):
        d = os.path.join(self.tmp.name, "side")
        os.makedirs(d)
        write_pair(d, 2000, req([{"role": "system", "content": "You generate short conversation titles."},
                                 {"role": "user", "content": "Give a title."}]),
                   json_body(content="Fix a.py", usage={"prompt_tokens": 80, "completion_tokens": 3}))
        err = io.StringIO()
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = capture_fixture.main(["build", "--capture", d, "-o", os.path.join(self.tmp.name, "o.json.gz"),
                                       "--redact", os.path.join(self.tmp.name, "no-rules.json")])
        self.assertEqual(rc, 2)
        self.assertIn("no chat-completions request kept", err.getvalue())
        self.assertIn("side call", out.getvalue())  # the skip list, above the error, as it says
        self.assertNotIn("Traceback", err.getvalue())


class TestArgumentErrors(unittest.TestCase):
    """A missing --names file or an unbalanced --keep/--skip regex is reported by name, on one line."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = os.path.join(self.tmp.name, "d")
        os.makedirs(self.d)
        make_capture(self.d)

    def _build(self, *extra):
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            rc = capture_fixture.main(["build", "--capture", self.d,
                                       "-o", os.path.join(self.tmp.name, "o.json.gz"),
                                       "--redact", os.path.join(self.tmp.name, "no-rules.json")] + list(extra))
        return rc, err.getvalue()

    def test_a_missing_names_file_is_named_on_build(self):
        rc, err = self._build("--names", os.path.join(self.tmp.name, "no-names.json"))
        self.assertEqual(rc, 2)
        self.assertIn("no-names.json", err)
        self.assertNotIn("Traceback", err)

    def test_a_bad_keep_regex_is_named(self):
        rc, err = self._build("--keep", "fix(this")
        self.assertEqual(rc, 2)
        self.assertIn("--keep", err)
        self.assertIn("fix(this", err)
        self.assertNotIn("Traceback", err)

    def test_a_missing_names_file_is_named_on_check(self):
        path = os.path.join(self.tmp.name, "fx.json.gz")
        omp_fixture.save_fixture(capture_fixture.build_capture_fixture(self.d, rules=RULES)[0], path)
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            rc = capture_fixture.main(["check", path, "--names", os.path.join(self.tmp.name, "no-names.json")])
        self.assertEqual(rc, 2)
        self.assertIn("no-names.json", err.getvalue())
        self.assertNotIn("Traceback", err.getvalue())


class TestSharedMessageKey(unittest.TestCase):
    """One message key for every fixture builder: two key functions would store one message twice."""

    def test_the_builders_all_use_the_one_helper(self):
        self.assertIs(capture_fixture.message_key, fixture_pool.message_key)
        self.assertIs(omp_fixture.message_key, fixture_pool.message_key)

    def test_a_single_tool_capture_still_gets_a_vocabulary_guess(self):
        self.assertEqual(capture_fixture.guess_vocabulary(["read"]), "omp")
        self.assertEqual(capture_fixture.guess_vocabulary(["Read"]), "claude-code")
        self.assertEqual(capture_fixture.guess_vocabulary(["apply_patch"]), "codex")
        self.assertEqual(capture_fixture.guess_vocabulary(["magic"]), {})


if __name__ == "__main__":
    unittest.main()
