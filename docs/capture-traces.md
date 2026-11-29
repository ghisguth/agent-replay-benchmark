Two ways in. Point *any* OpenAI-compatible agent at the capture proxy and build a fixture from what the proxy
recorded — a request seen on the wire is exact by definition, nothing is rebuilt (section 1). Or take a recorded
omp (oh-my-pi) session, which does not store its requests, and rebuild every request from it, exactly, with proof
(sections 2–6). Raw agent sessions, proxy dumps and server logs never go into git (`sources/` and `captures/` are
gitignored); only the redacted fixture is committed.

# Capturing sessions and building fixtures

## 1. Any agent: capture through the proxy

Any agent that can send OpenAI-compatible chat-completions requests to a base URL you control becomes a fixture
source: Claude Code, Codex, or whatever your compatibility layer can dress up. There is nothing to rebuild, so
there is nothing to prove — but everything the agent said and saw is in the dump, so the privacy rules below
matter even more.

Run the task with the agent pointed at the capture proxy instead of the server (same server and model you would
benchmark, or the proxy is useless):

```zsh
python3 tools/proxy.py --target http://localhost:8133 --port 18133 --host 127.0.0.1 --topic my-run -q
```

Put `http://127.0.0.1:18133/v1` in the agent's `OPENAI_BASE_URL` / provider settings and run the session. The
proxy stores every request/response *body* pair as `captures/dumps/my-run/<ms>_req.json` and `<ms>_resp.json`.
Two capture properties to know:

- **No headers are captured.** The proxy writes request and response bodies only, so an `Authorization` header,
  and with it the API key, never reaches the dump.
- **Bodies are stored as forwarded.** With `--gemini-thought-signatures`, the recorded request is the
  signature-restored body that went to the server, not what the agent sent. A `stream: true` response lands as
  raw SSE text; the builder assembles the recorded answer out of it.

Build a fixture from the dump (fixture v1, the same format `tools/omp_fixture.py` writes, so `--preset` rules
and grading carry over as they are):

```zsh
python3 tools/capture_fixture.py build --capture captures/dumps/my-run -o fixtures/my-agent-1.json.gz \
    --redact sources/redact.json --names sources/names.json
```

It keeps `POST …/chat/completions` payloads — side calls (embeddings, model listings, title generation) are
recognized by their body (no `messages`, or no `tools` with a tiny prompt under a system prompt no
tool-carrying request in the capture uses), skipped and listed with reasons; `--keep REGEX` / `--skip REGEX`
match the system prompt's first line to override. A request whose recorded answer carries nothing (an error
page, a JSON error body, an empty response file) is skipped with that reason, so a failed turn never becomes a
silent turn with an empty answer; a stream with no `data: [DONE]` and no usage chunk is kept as far as it goes
and listed as a warning. `--names FILE`, `--keep` / `--skip` and a capture with nothing to keep are reported as
one line, exit 2. The rest it derives:

- **Streams**: chains of requests where each one's messages extend the previous one's by prefix, separated by
  the request's *whole* system message (not a line of it: a prompt with an added block, or a second agent whose
  prompt opens the same way, is a different prompt). The longest chain is `main`, the others are subagents,
  labelled by a slug of their first user message or system prompt **after redaction**, in order of first
  appearance — the name goes into every entry id, label and report row, so naming it off the raw text would
  publish whatever the first message named. Parallel subagents stay interleaved in the dump order, because that
  is what makes cache behaviour realistic.
- **Compactions**: a request whose messages are no extension of its chain's previous one, that restarts shorter under
  the exact system prompt another stream already sent, is that stream's next epoch **only on evidence**: its first
  post-system message must be one that stream has never sent (a compaction replaces the history with a summary), and it
  must carry the text of one of that stream's earlier turns' answers — that turn is marked `kind: "compaction"` with its
  `epoch`, as `tools/omp_fixture.py` writes it. Without the evidence the request starts a new stream and the build
  prints the decision (`same system prompt as main, no compaction evidence -> new stream NAME`). The trade-off, stated
  up front: an agent that hands over with a *paraphrased* summary, or a continuation that quotes an earlier answer to
  carry on, shows up as another stream instead of an epoch boundary. Guessing an epoch is the worse error, because it
  moves every later request of the chain into another epoch and marks a working turn as the compaction call
  `--preset compaction` runs up to.
  A request whose system prompt is not the same as another stream's but opens with the same first line (or a prefix
  of it) — a block added mid-session, say — also becomes a stream of its own, and the build prints one stderr line
  naming both streams and the dump file (`shares its first line`); the grouping is unchanged.
  Not detected: a compaction done by a separate summariser request (its own system prompt, no tools, the whole
  history). It extends no chain and shares no system prompt with one, so it becomes a stream of one entry; the
  summary it wrote is not the answer of any earlier turn of the chain, so the chain's next epoch has no evidence
  and starts yet another stream. Detection is deferred until a real capture shows the shape.
- **Token counts**: the captured ones are kept (`recorded_prompt_tokens = prompt_tokens = usage.prompt_tokens`,
  `prompt_tokens_recounted: false`), since redaction moves them and there is no local tokenizer for an
  arbitrary model. A response with no usage chunk leaves `recorded_prompt_tokens` unset and writes an estimate
  of the whole request body into `prompt_tokens` — an estimate, never a measurement, and never a 0, because a 0
  makes `--max-context` and the size presets accept any prompt size. Re-count through a server as a separate
  explicit step — it *sends requests*, so ask before pointing it at a server someone else uses:

```zsh
python3 tools/capture_fixture.py build --capture captures/dumps/my-run -o fixtures/my-agent-1.json.gz --recount http://localhost:8133/v1
python3 tools/capture_fixture.py check fixtures/my-agent-1.json.gz --redact sources/redact.json --names sources/names.json
```

Redaction and the PII scan are the same as the omp path — one shared module (`tools/redaction.py`), one rules file
(`sources/redact.json`), one `--names` file, fail on any hit *before* anything is written; the tool never writes outside
`-o` and the `NAME.checks.json` sidecar beside it. The sidecar's own strings go through the same redaction and are
scanned with the fixture, because `captured_tools` survives every rebuild of the sidecar and a tool name can be a
person's name (`mcp__janedoe__files`). `check` rescans the stored fixture *and* the sidecar beside it. Redaction covers
every home-directory spelling into one neutral one: `/Users/…`, `/home/…` and `~/…` (not the rescan's allowlisted
placeholders `~/.omp` and `~/path`). The sidecar starter carries
`fixture_sha256`, the tool names with call counts (`captured_tools`) and a guessed `vocabulary` block: a built-in name
(`omp`, `claude-code`, `codex`) when every tool name seen matches that table, `{}` otherwise for you to fill in inline
(the `claude-code` and `codex` tables are read off public docs, not off a capture — correct the roles and argument keys
against your real agent). Accepted steps are not guessed: run the fixture and `make add-ref FILE=states/run.jsonl`
twice, from two models, and `tools/build_checks.py` fills the sidecar from the references.

A built fixture that is not in `fixtures/` is replayed by path —
`python3 replay_bench.py --preset full --fixture my/fixture.json.gz --endpoint ...`; once redacted, checked and put into
`fixtures/` it is a fixture of the checkout by name like any other, and `--list-fixtures` describes it. Note that
`params` of every entry carries `stream: true`: the replay always streams, so a captured non-streamed request replays
streamed and is graded against the recorded answer assembled from the body the server actually sent.

## 2. Record the omp session

An omp session plus a snapshot of what the session does not store (system prompt, tool schemas, request
parameters) is the second path. It covers the whole chain: record, snapshot, prove, build.

Run the task in omp as usual, on the model under test. Sessions are written to
`~/.omp/agent/sessions/<cwd-slug>/<timestamp>_<id>.jsonl`, where the slug is the working directory with `/` turned
into `-`. Subagent transcripts go in the sibling directory with the same name minus `.jsonl`
(`<timestamp>_<id>/`). Copy both into `sources/` before working on them; never edit the originals.

What a session holds:
- Main `.jsonl`: user, assistant (`thinking`, `text`, `toolCall`) and `toolResult` messages, `usage`,
  `contextSnapshot` (`promptTokens`, `nonMessageTokens`, `toolSchemaTokens`, `compactionEpoch`), `compaction` entries
  (summary, `firstKeptEntryId`, `tokensBefore`/`tokensAfter`), `custom_message` and `custom` entries (skill
  prompts, date/cwd reminders, `system-prompt-digest`, todo state). Entries form a tree (`id` / `parentId`).
- Subagent `.jsonl`: a `session_init` entry with the full system prompt blocks, the task text, the agent name and
  its tool names, then the turns.

What it does not hold: the main agent's system prompt text (only its digest), the tool schemas, the request
parameters, how omp turns entries into chat messages, requests omp dropped, and the compaction request itself.
The tools rebuild those from the snapshot (section 3) and omp's source.

Check what a session contains:
```zsh
python3 tools/omp_session.py sources/<session>.jsonl --turns
```

## 3. Snapshot: system prompt, tools, request parameters

One short omp session through the capture proxy gives the missing pieces. Use the same omp version and the same
checkout as the session you want to replay (the prompt carries the cwd, AGENTS.md and the skill list).

Start the proxy (it forwards to the real server and saves `<ms>_req.json` / `<ms>_resp.json` pairs under
`captures/dumps/<topic>/`):
```zsh
python3 tools/proxy.py --target http://localhost:8133 --port 18133 --host 127.0.0.1 --topic my-snapshot -q
```
Flags: `--target` backend base URL (default `http://localhost:8080`), `--port` (default 18080), `--host`,
`--topic` or `--dump-dir`, `--ca-cert` for an HTTPS target, `--ipv4`, `-q`. The proxy buffers streamed answers, so
omp shows each turn's text only when it ends.

Add a provider in `~/.omp/agent/models.yml` that is a copy of the real one (keep its `compat` block and model list,
they change the request format) with `baseUrl: http://127.0.0.1:18133/v1`, and enable it in
`~/.omp/agent/config.yml`. In the checkout, pick that provider with `/model` and send two messages:
1. `say ok` (main agent request)
2. `Use the task tool once with a single task: "Reply with the single word ok and stop." Then reply ok.`
   (a default subagent's request)

Stop omp and the proxy. Build the snapshot:
```zsh
python3 tools/omp_requests.py snapshot --capture captures/dumps/my-snapshot \
  --session sources/<snapshot-session>.jsonl --retarget PROVIDER/MODEL -o sources/snapshot.json
```
- `--capture` the proxy dump directory.
- `--session` the omp session that produced the capture. Without it the snapshot is built from the capture alone;
  then give `--subagent-agent NAME` (the capture's subagent agent name) and `--omp-version`.
- `--retarget PROVIDER/MODEL` rewrites the `Model:` line and the body model to the provider and model the session
  to be replayed used. The prompt names model and provider, so keep the recorded ones.
- `--digest HEX` splits the main prompt into blocks that give this `system-prompt-digest`; `--split-main-at N`
  splits it into two blocks at a `\n\n` offset. `-o` writes the snapshot JSON.

Request parameters seen in a capture: `stream: true`, `stream_options.include_usage`, `max_completion_tokens`,
`chat_template_kwargs`, no temperature unless omp was configured with one.

## 4. Prove the rebuild is exact

A fixture is built only from streams that rebuild exactly.

1. Golden test: rebuild the snapshot session's own turns and compare with the captured requests, JSON-equal.
   ```zsh
   python3 tools/omp_requests.py golden --capture captures/dumps/my-snapshot --session sources/<snapshot-session>.jsonl
   ```
   `--snapshot FILE` uses a snapshot instead of one built from the capture.
2. System prompt digest: the snapshot's main prompt must reproduce the digest omp recorded in the session
   (`system-prompt-digest` entries).
   ```zsh
   python3 tools/omp_requests.py digest --snapshot sources/snapshot.json
   bun tools/omp-prompt-digest.ts blocks.json     # independent check: JSON list of block strings, joined by "\n\n"
   ```
   `tools/omp-prompt-digest.ts` is omp's wyhash chain; the Python port in `omp_requests.py` agrees with it.
   Case-specific prompts (AGENTS.md, skills as they were then) may need rebuilding from the checkout's history
   until the digest matches. A session whose checkout differed from the capture's gets its own snapshot from an
   existing one: `snapshot --from SNAP --context-file PATH=FILE` (the AGENTS.md embedded as `<file path="PATH">`,
   e.g. `git show REV:AGENTS.md` at the session's commit), `--enable-tool find` / `--disable-tool NAME` (the
   project's `.omp/config.yml` tool switches; the prompt's and the other tools' find-dependent lines follow),
   `--agent-blocking NAME=on|off` (`.omp/agents/NAME.md` `blocking:`), then `--digest HEX` to prove and split it.
3. Rebuild every turn: `python3 tools/omp_requests.py build --session S --snapshot SNAP --all` reports errors;
   `--stream`, `--turn`, `--compaction N` print one request; `--tool-source POOL=TOOL` takes a subagent tool's
   schema from a snapshot pool when the subagent's own is unknown (for example `main=grep`).
4. Token counts: each rebuilt request's prompt token count must equal `contextSnapshot.promptTokens`. The check
   counts through the server's own request path, so run it under Splash's venv python with a Splash checkout, the
   model's GGUF, and optionally the server log of the session's day (compares tool signatures too):
   ```zsh
   ~/Code/splash/.venv/bin/python tools/omp_tokens.py check --session sources/<session>.jsonl \
     --snapshot sources/snapshot.json --splash ~/Code/splash --gguf PATH/TO/model.gguf \
     --splash-log sources/<splash-day>.log --default-reasoning-effort medium --json sources/check.json
   ```
   Other flags: `--family`, `--limit N` (mismatching turns to list), `--notes`, `--no-compactions`,
   `--tool-source`. Use the server's real default reasoning effort, or every request is off by a constant.
   It prints a per-stream table and the mismatching turns; compaction calls are checked against the log by
   value. `omp_tokens.py count REQUEST.json ...` counts built request bodies directly.

## 5. Build and check the fixture

Redaction rules are a JSON list of `[regex, replacement]` pairs, applied in order to every string. They contain
real names and paths, so the file lives in gitignored `sources/redact.json` and is never committed:
```json
[
  ["/Users/realname", "/Users/dev"],
  ["realname@example\\.org", "dev@example.com"],
  ["\\bmachine-[a-z0-9-]+\\b", "host-a"],
  ["PRIVATE-PROVIDER", "LOCAL-8133"]
]
```
Scan the raw session first for secrets and personal data. `--names FILE` is a JSON list of regexes (personal
names, user ids, project paths) reported as `<id>:names`; keep it out of the repo too:
```zsh
python3 tools/omp_session_pii_scan.py sources/<session>.jsonl --names sources/names.json
```
A session argument may also be a session directory (its `.jsonl` plus the sibling subagent files).

Build, then check:
```zsh
~/Code/splash/.venv/bin/python tools/omp_fixture.py build --session sources/<session>.jsonl \
  --snapshot sources/snapshot.json --redact sources/redact.json --names sources/names.json --recount
python3 tools/omp_fixture.py check --fixture fixtures/<name>.json.gz --redact sources/redact.json --names sources/names.json
```
Give `--output fixtures/<name>.json.gz` (the shipped coding fixture is `conv-3.json.gz`); `--suite` and `--case` label the fixture, and `--redact` defaults to `sources/redact.json`. `--recount` re-counts prompt tokens on the redacted requests (redaction changes them) through
the Splash counter, so it needs the Splash venv python and `--splash`, `--gguf`, `--family`, `--effort` if the
defaults do not apply; without it the recorded counts are kept. The build rescans the redacted fixture and fails on
any PII or redact-pattern hit. `check` validates the structure, reconstructs every entry and scans again (the
redact and names files are optional; a missing redact file is skipped with a note).

Fixtures are gzipped JSON with a shared message pool; keep them small (well under 50 MB). The user decides what
session content may be published, since transcripts quote the checked-out code.

## 6. Ship it

Put the built file in `fixtures/` (the build above writes it there) and it is a fixture of the checkout: addressed by
name from then on, never by path — `python3 replay_bench.py --fixture <name> --endpoint ...`,
`--fixture <name> --preset large`, `--state my_run.jsonl --fixture <name>`. A name is the file without its suffix, so
`--fixture py-refactor-1` is `fixtures/py-refactor-1.json.gz`. `python3 replay_bench.py --list-fixtures` prints every
fixture `fixtures/` holds with its request count, largest prompt, stream count and recorded model; it is the first thing
to run after a fixture lands there, and the second one is listed like `conv-3` and `judge` are.

A fixture may say what it is, in keys the tools only read for display (`turns` and `messages` stay the only required
ones):
```json
{"fixture_version": 1, "case": "py-refactor-1", "suite": "coding", "agent": "omp", "language": "python",
 "title": "Python refactor", "description": "a bug hunt over a small package: many reads, one grep",
 "turns": [...], "messages": [...]}
```
The same four keys may live in the sidecar `fixtures/<name>.checks.json` instead — that is how `conv-3` describes
itself without touching its bytes, since its sha is what matches it to its reference runs. A key the fixture carries
wins over the sidecar's; hand-written sidecar keys survive every rebuild.
`agent` and `language` matter to a comparison: a fixture recorded with a different agent, or in another language,
is what makes a second column of results mean something other than the first one again.

The presets are selection rules, not request counts, so they carry over as they are: the size presets stop at the
same prompt sizes, and `--preset compaction` runs up to *this* fixture's compaction call and 60 requests past it. A
fixture captured before its first compaction has none to run to: the command says so and suggests `--preset main`.

Reference runs go where they always go, `fixtures/refs/` — the folder is flat, because a run belongs to a fixture by
the fixture's sha256 in its header. `make add-ref FILE=states/run.jsonl` reads that and rebuilds the right sidecar,
`fixtures/<name>.checks.json`, from the runs that match it; it needs two of them from two different models, and says
so when there are fewer. `python3 tools/build_checks.py` on its own rebuilds every shipped fixture that has
reference runs of its own, so `conv-3`'s sidecar comes out byte for byte the same either way.

A fixture recorded with a *different* agent must also say which tools that agent has: the tool vocabulary block in
the sidecar is what turns `Read` and `Bash` into a look and a shell, names the argument keys
(`file_path` vs `path`), and picks how an edit's targets and a patch's changed files are matched. Without it the
tools grade as their own name with no target, which is why the builder warns, with counts, at the end of any run
that records tools the fixture's vocabulary does not cover. The built-in names `omp` (the default) and, for
starting points, `claude-code` and `codex` cover the common spellings — those two tables encode tool names and
argument keys read off those agents' public docs and upstream sources, not off a capture, so they are
**UNVERIFIED** until someone records against that agent's own vocabulary and corrects them. The block
survives every rebuild of the sidecar, like any other hand-written key:
```json
{"vocabulary": {"tools": {
  "Read": {"category": "look", "target": {"kind": "file", "arg": "file_path"}},
  "Write": {"category": "change", "content_arg": "content", "target": {"kind": "file", "arg": "file_path"}},
  "Edit": {"category": "change", "edit": {"old": "old_string", "new": "new_string", "all": "replace_all"},
           "target": {"kind": "file", "arg": "file_path"}},
  "Bash": {"category": "shell", "target": {"kind": "programs", "arg": "command"}},
  "Task": {"category": "delegate"},
  "TodoWrite": {"category": "plan"}}}}
```
The categories are a closed set — `look`, `wait`, `change`, `delegate`, `plan`, `shell` — and
`python3 -m unittest tests.test_vocabulary` shows the inline form, the built-in names, and the patch-target kind (for
agents that write files through one `apply_patch` blob) end to end.

A run on a fixture that is not its suite's own says which in its state file name
(`..._coding-large@py-refactor-1_t0.6_...`), so runs of the two fixtures never collect under one name. The names of
runs on `conv-3` and `judge` do not change, and `--state <name>` finds them as before.
