# Agent notes for agent-replay-benchmark

Replays real coding-agent sessions (main agent, subagents, compactions) against OpenAI-compatible local servers, turn
by turn, to compare models, quants and engines at long context. Each turn sends the recorded history and grades the
answer against the recording and reference runs. User documentation is `README.md` and `docs/`; the long form of
these notes (layout, flags, grading, redaction, servers) is `docs/design.md`.

## Layout
- `replay_bench.py`: the CLI (`replay-bench` launcher, same entry point). Suites: `smoke`, `sanity`, `toolcall`,
  `depth` (generated cases, validator-graded, no replay), `math`, `reasoning`, `canary` (30 + 30 GSM8K-Platinum and
  BIG-Bench-Hard exact-answer cases, base tier 01-20 and hard tier 21-30, 8192-token cap, from
  `bench/cases/canary_data.py`, made by `tools/build_canary_data.py`; thinking is not forced off), `vision`
  (synthetic PNG cases, `bench/cases/vision.py`; a refused image stops the run),
  `coding` (replays `fixtures/conv-3.json.gz`), `judge`.
- `bench/cases/vision_assets/`: the vision suite's real PNG/JPEG images (VS06-VS11), sha256-pinned in
  `bench/cases/vision_assets.py`, built from gitignored `sources/vision/` by `tools/build_vision_assets.py`.
  `--preset NAME` names a set of suite and selection options (`bench/presets.py`).
- `bench/`: runner, transport, state (JSONL), backend and discovery (server probes), telemetry, compare, reference,
  noise, stats, report, perf, export, leaderboard, gate, depth, token_baseline (case-suite token view against
  `fixtures/baselines/`); `bench/cases/` holds suites and grading
  (`grading.py`, `compaction.py`, `context_checks.py`, `vocabulary.py`, `replay.py`, ...).
- `tools/`: maintainer tools: results (`triage_states.py`, `add_ref.py`, `build_checks.py`, `replay_divergence.py`,
  `noise_floor.py`), testing (`mock_server.py`: llamacpp, splash, kapitsa, mtplx, ollama, lmstudio, omlx, mlx-dspark,
  mlx_lm, generic), capture and fixture build (`proxy.py`, `capture_fixture.py`, `omp_*.py`, `redaction.py`), and
  `check.py` behind `make check*`.
- `fixtures/`: redacted replay fixtures (`*.json.gz`) with one `<fixture>.checks.json` sidecar each; `refs/` the
  expected answers; `samples/` other runs, for comparison only; `baselines/` shipped high-precision case-suite runs
  (`make add-baseline`; never graded). All hold gzipped states (`*.jsonl.gz`, read like plain ones; the wheel carries
  every ref and baseline and only the `quickstart` samples). `sources/` is gitignored scratch for raw
  inputs.
- `tests/`: offline unit tests, `tests/integration/` against the mock server, `tests/data/` recorded responses.
- `docs/`: `methodology.md`, `results.md`, `comparing.md`, `states.md`, `fixtures.md`, `design.md`,
  `capture-traces.md`, `report-json.md`, `servers/` (one page per supported server).

Flags are documented in `README.md` and `--help`; the ones that shape a run: `--suite`, `--preset`, `--fixture`,
`--endpoint`, `--model`, `--first-model`, `--api-key`, `--turns`, `--max-context`, `--no-subagents`, `--depth-warm`,
`--thinking`, `--temperature`, `--seed`, `--repeat`, `--cache-salt`, `--parallel`, `--parallel-streams`,
`--own-compaction`, `--save-reasoning`, `--state`, `--state-file`, `--no-save-state`, `--resume` (with
`--resend-skipped`), `--export-state` (with `-o`, `--no-device`, `--no-answers`), `--compare-state`, `--reference`,
`--noise-floor`, `--gate`, `--leaderboard` (with `--sort`, `--latest`, `--common`, `--by-band`, `--metric`),
`--report-format`, `--html`, `--export-cases`, `--all-anomalies`, `--no-baseline`, `--list-fixtures`, `--discover`.

## Rules
- Small commits with plain messages (`replay: ...`, `fixture: ...`, `docs: ...`, `tools: ...`, `tests: ...`). Never
  force-push. Never push at all unless the user says so.
- **Never amend, rebase, squash or otherwise rewrite a commit unless explicitly asked to.** A fix to work already
  committed goes in `git commit --fixup=<sha of the commit it fixes>`, touching only code that commit introduced; the
  user autosquashes. Stage with `git add <paths>`, never `-A`.
- **No raw transcripts, no secrets, no personal data in commits.** Raw sessions stay outside the repo or in `sources/`.
  Only redacted fixtures are committed; the build rescans them and fails on any hit. Real names reach the scanner
  only through a gitignored `--names` file.
- **Ask before running against a server someone else is using** (one run at a time keeps timings honest, and
  `--parallel N` load runs saturate a shared server); never restart servers you do not own. Offline work (parsing,
  tests, the mock server) needs no permission.
- Python 3.9+, standard library only; match the style of `bench/`. Tests run without a server.
- Never guess a server's field names: base telemetry and detection on a recorded response (`tests/data/`,
  `docs/servers/`).
- Errors are one `error:` line with exit 2; `REPLAY_BENCH_DEBUG=1` gives tracebacks.

## Invariants
- **Fixtures are immutable ground truth.** Never build or edit one by hand; its sha256 is in every state file and
  keys the checks sidecar and the reference runs. Only a request that rebuilds exactly (golden test, prompt digest,
  prompt token count) goes in. A request is built from the fixture; nothing writes into it.
- **State files are JSONL, Schema 1 compatible.** One flushed line per finished case; older states re-grade on load.
  A replay header records the fixture by name and sha256, never a path.
- **Verdicts come from the closed `grading.CODES` table** (`bench/cases/grading.py`): one `CodeSpec` per note code
  (FAIL, WARN or validator); `README.md` documents the table and a test checks it. FAIL only for clearly broken
  answers; "same tools as recorded" is information, not a verdict. Every result carries `notes`.
- **Tool names and targets are data.** The fixture's `vocabulary` (sidecar key; built-in `omp`, `claude-code`,
  `codex` or an inline block) drives categories, targets, context checks and chat rendering; no tool-name literals in
  the code. Hand-written sidecar keys survive a rebuild.
- **`--own-compaction` is an overlay per (model, pass)** in `replay.build_payload` (`replay.OwnCompaction`), never in
  the fixture or the cases: one run's summary must never reach another run's requests. A compaction with no usable
  summary halts its dependents and the report says the mode did not run; the span is never approximated.
- **Estimates are marked `~`.** Unknown servers run as generic with the OpenAI `usage` block.
- A preset's `turns` is a rule, not a count; a missing landmark is a `UserError`, never a silent whole-suite run.
- `fixtures/refs/` are the expected answers and the only input of `tools/build_checks.py`; samples never grade.

## Design essentials
Detail and reasons for each are in `docs/design.md`.
- **Goal.** One run gives hundreds of paired samples instead of one end-to-end task score: the main agent at up to
  about 240k context, its subagents and the compaction call, each turn sent with exactly the history the model saw.
  Payload = recorded parameters, messages and tools with `model` swapped; no temperature, reasoning effort, thinking
  switch or seed unless given. Cutoffs: 32768 output tokens, 1800 s per request. A case is SKIP when prompt plus
  reserve exceeds the server's context.
- **Suites.** `smoke`, `sanity`, `toolcall`, `depth`, `math`, `reasoning`, `canary` and `vision`
  (`presets.CASE_SUITES`) take no fixture and default to temperature 0; `utils.is_case_suite` is the one predicate for
  them. `--turns`, `--fixture` and `--dry-run` refuse them; `depth` accepts `--max-context`.
  `replay.resolve_fixture_arg` is the one place that decides name versus path.
- **Selection.** `--max-context` keeps turns whose recorded prompt plus the 4096-token output reserve fits; subagents
  run interleaved in the recorded order so prefix-cache behaviour matches the real run. One send per case; for drift
  compare two saved states or use `--repeat N` (separate state files `_r1`, `_r2`, ...; `--seed N` is not combined
  with `--resume`, `--state` or `--dry-run`).
- **State.** `--resume FILE` re-sends only missing or failed cases (`--resend-skipped` also the SKIPs);
  `--save-reasoning` stores reasoning text, never stored otherwise (the transport keeps only repetition numbers).
  Regrading finds the fixture in `--fixture`,
  `fixtures/`, the state file's folder, then the current directory: none found keeps the stored verdicts, a sha256
  mismatch says changed, and a `--fixture` that is not the run's is refused. A live run may cover several models,
  each saved to its own file, with a run manifest (`<stamp>_run.json` or `<stem>.manifest.json`, index only: deleting
  it leaves every state file valid alone) for `--resume MANIFEST`.
- **Output.** `--report-format json` puts one document on stdout (`docs/report-json.md`), chatter on stderr, and
  carries no answer content or tool-call arguments. `--gate RULE` (`bench/gate.py`, `GATE_METRICS` is the one name
  table) exits 3 on a failed rule; usage errors exit 2. `--leaderboard` groups runs by
  `(suite, fixture_sha256, selection)` and, for case suites, the token cap.
- **Grading.** FAIL: cut at the token cap, empty, invalid tool-call JSON, unknown tool, tool call written as text,
  repeated calls or text, looped thinking before a cutoff, broken compaction (fact retention below 0.30). WARN: schema
  problems, early stops, off-pattern first steps, invalid syntax in written files. Codes marked
  `compares_with_recording` are the ones a `--reference` run filters; a first action category is accepted when the
  recording or at least two distinct reference models took it (several quants of one model count once). Target-level
  agreement (`on_target`, `accepted_tool`) is information and never raises a WARN.
- **Compaction facts.** `tools/build_checks.py` stores conservative identifiers (`path`, `id`, `commit`, `cmd`,
  `branch`, `count`) from the recorded summary in the sidecar; retention below 0.70 warns, below 0.30 fails, and
  invented `path`/`id` identifiers are scored against the prompt haystack.
- **`--reference STATE`** replaces the recording and the accepted steps with one run as the yardstick; it is a
  post-pass view over the normal grading, stored verdicts stay the normal ones and FAIL stays FAIL.
  `--match step|targets|calls|exact` says what counts as the same answer; `targets`, `calls` and `exact` warn when a
  side was not run at temperature 0. Leave-one-out: loading a reference run in the sidecar clears `on_target` and
  `accepted_tool`.
- **Own compaction.** The overlay replaces only pool slots whose compaction precedes the case, splices the answer in
  raw and runs the replaced part through `bench/prompt_format.py`. The recorded summary must appear between omp's
  frame tags (`SUMMARY_FRAME_TAGS`) verbatim; a near miss reports the closest pool index and stops. A compaction that
  was never sent halts its dependents too; on `--resume` a stored `FAIL`/`SKIP` compaction is final and a stored
  `error` is re-decided. With a baseline the paired table is dropped when the mode did not run.
- **Vocabulary.** The category vocabulary is closed (`look`, `wait`, `change`, `delegate`, `plan`, `shell`); a tool
  the block does not name returns its own name (never `unknown_tool`); `Vocabulary.canonical_name` resolves
  `aliases`; `claude-code` and `codex` tables are read off documentation and **UNVERIFIED** until a real recording
  exists. A malformed block warns once and keeps the default.
- **Bash corpus.** `tests/data/bash_corpus.jsonl.gz` and `tests/data/conv3_tool_categories.json` pin bash parsing and
  conv-3 categories; regenerate with `.venv/bin/python tools/bash_corpus.py --update` and explain each diff class in
  the commit.
- **Redaction.** Every string passes through rules kept outside git (`sources/redact.json`) via `tools/redaction.py`,
  the one implementation shared by `tools/omp_fixture.py`, `tools/judge_fixture.py` and `tools/capture_fixture.py`:
  home paths to `/Users/standard.analyst`, e-mail addresses to `dev@example.com`, machine and provider names to
  neutral placeholders. The build rescans (`tools/pii_patterns.py`) and fails on any hit; token counts are re-counted
  afterwards. Host names in state files are scrubbed by `tools/add_ref.py` before a run is added. The user decides
  what session content may be published, since transcripts quote code.
- **Servers.** Detection, telemetry and prefill progress are in `bench/backend.py`, `bench/telemetry.py` and
  `bench/transport.py`, documented in `docs/servers/`. `ttfa_ms` and the inter-chunk `gaps` are information only.
  Per-run cache isolation on Splash: each run, `--repeat` pass and clone stream sends its own `cache_salt`
  (`transport.SALT_BACKENDS`; `--cache-salt`, on by default), so every pass starts cold; other servers ignore the
  field and get none.
- **Fixture format.** Gzipped JSON: a shared message pool plus per-entry index lists in chronological order; only
  `turns` and `messages` are required, and `title`, `description`, `agent`, `language` are metadata for
  `--list-fixtures` only, never for grading or selection (a sidecar may carry them for a fixture whose sha256 must not
  change). A fixture is matched to its sidecar by name, then by sha256; a sidecar is built from at least 2 reference
  runs whose header records the fixture's sha256.
- **Depth suite.** Sizes are character-count estimates (3.2 chars per token); `depth.answer_budget(thinking)` gives
  `(max_tokens, reserve)`, `(64, 512)` with thinking off and `(4096, 4096)` with `--thinking on`, and `--max-context`
  skips the sizes that do not fit. The cap is sent from the run's `request_settings`, never written into a case.
- **Anomalies.** `Anomalies by kind` shows only above `ANOMALY_KIND_MIN` WARN or FAIL requests and shortens the list
  to every FAIL plus the first three of each WARN kind; `--all-anomalies` keeps it whole. README's label table is
  checked against `CODES`.
- **Capture.** `docs/capture-traces.md` covers `tools/capture_fixture.py` and `tools/proxy.py`; `build` and `check`
  rebuild payloads, check prefix consistency and rescan for personal data. Never build or edit a fixture by hand.
- **Not built.** Token-level agreement via logprobs (research and capture commands in `docs/logprobs.md`),
  `--only-subagents`, `--all-fixtures`.

## Agent workflow
Skills in `.claude/skills/` (Antigravity reads them through `.agents/skills`, OMP natively): `/arb-brief`,
`/arb-implement`, `/arb-falsify` (the reviewer), `/arb-orchestrate` (one item at a time). Each item has a tier: T0
prose docs and comments only (no `.py`, nothing under `.agents/`, `.claude/` or `.omp/`, no config files; no brief,
no falsifier), T1 a small fix or a small, mechanical harness edit (no brief, no falsifier), T2 spec items, workflow
behaviour changes and invariant changes. There is no RESULT pass: `make check-task` and the Done-when commands verify
results. A spec brief is read by a fresh falsifier before its task starts (BRIEF pass; `make start-task` asks for its GO
in `briefs/<run id>.review.md`). A CODE falsifier pass runs only for new spec items or when asked: two probes of the
rule
itself (an input nobody listed, old against new), then mutations. It is stamped only for the commit that it reviewed,
and
the sixth `CODE-NO-GO` stops the item, never the batch. `CODE-NO-GO` is for wrong behaviour or
missing proof; wording nits go under Observations. Up to 4 consecutive fix items form one implementer run whatever
their `--fixup` target, one commit each: `make check` and the item's tests per item, `make check-task` per group and at
batch end. Subagent definitions: `.claude/agents/`, `.agents/agents/`, `.omp/agents/` (Antigravity mechanics live only
in `.agents/agents/*/agent.md`). `make start-task NAME=<run id>` starts every task: clean tree, HEAD recorded as
BASE, the last task's markers cleared, stale `falsify-*`/`undo-*` worktrees swept, folders made, the run dir printed
as `R=`. Run files, briefs and worktrees
live in `/tmp/agent-replay-benchmark/<checkout>/` (`runs/`, `briefs/`, `worktrees/`; `cache/` is shared), stamps
in `$(git rev-parse --git-path arb)` (RED gate reports in `arb/red/`).

Check levels (`tools/check.py`; style, history and content checks look only at lines added since BASE, so old code
is grandfathered and new code must be clean):
- `make check` (seconds): ruff, the strict ruff pass of `tools/ruff-strict.toml`, Markdown wrapping
  (`tools/check.py wrap`), aliases, test-only code, duplicate constants and functions, fixture vocabulary in `bench/`,
  commit subjects, fixups that cannot autosquash, undocumented flags, personal data, a non-comment `bench/` or
  `replay_bench.py` change without a test change, AGENTS.md over 24,000 bytes, and new tests failing at BASE.
- `make check-task` (minutes, before a task is done): `check`, all tests with zero failures (also under the system
  Python 3.9 when present), integration, a clean tree after the tests, verdict, reason and JSON invariants against BASE
  (`EXPECT_CHANGES=verdicts,reasons,json,cases` to allow them), and the autosquash.
- `make check-docker` (about 10 minutes, needs Docker): the Linux CI container job on a fresh clone of HEAD (lint, unit,
  integration, ASCII console, wheel check, install) in the same `python:3.9-slim` and `python:3.13-slim` images; CI and
  it both run `tools/ci_container.sh`. Part of `make check-release`; a task never runs it (by hand it is fine). macOS
  and Windows have no local run.
- `make check-release` (before shipping): `check-task` from `main`, no fixups left, versions, then the Docker CI job.
There are no warnings: a finding fails or is an INFO note, and an old problem on a line you touch is yours. A
`# noqa: CODE` needs a reason after the code; a test that passes at BASE needs `# passes-at-base: <reason>`; a
deliberate exception to C901 or dup-func (on the def line) or getattr-default (on its line) is
`# arb-allow: <check> <reason>`, and one without a reason or with another check name fails. `make check V=1` shows
every finding, not 10 per check.
