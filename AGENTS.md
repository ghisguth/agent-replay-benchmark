# Agent notes for agent-replay-benchmark

Replays real coding-agent sessions (main agent, subagents, compactions) against OpenAI-compatible local servers, turn
by turn, to compare models, quants and engines at long context. This file is the one place for contributor and agent
notes: layout, rules and the design decisions below. User documentation is `README.md` and `docs/`.

## Layout
- `replay_bench.py`: the CLI. `--suite NAME`: `smoke` (the first four sanity cases), `sanity` (ten generic cases
  graded by validators, no replay), `toolcall` (sixteen generic tool-call cases graded by validators, no replay),
  `depth` (eighteen generated needle prompts from 8k to 192k nominal tokens, graded on the planted code, no replay;
  sizes are character-count estimates, 3.2 chars per token with digits under 6% of the haystack, and
  `--max-context` skips the ones that do not fit), `coding` (replay
  `fixtures/conv-3.json.gz`, 470 requests), `judge` (one recorded match-judge case, `fixtures/judge.json.gz`);
  `--fixture NAME|FILE` overrides the suite's fixture (a name is a file in `fixtures/` without its suffix), and with
  `--state` names the saved run's fixture. `--preset NAME` (quickstart = coding turns 1-5, small, medium, large = the
  default, xlarge, compaction, main, full, judge, smoke, sanity, toolcall, depth) is a named set of suite and
  selection options (`bench/presets.py`). `--list-fixtures` prints the fixtures `fixtures/` holds, with what each one
  is. One send per case, results keyed by case id. Servers: `--endpoint URL` (repeatable, `http(s)://host:port/v1`,
  default `http://localhost:8080/v1`), `--model SUBSTRING` filter, `--first-model`, `--api-key KEY`. `--discover`
  (alias `--list`) probes servers and prints models, quant, context, version, device and prefill-progress support
  without a chat request (exit 1 when nothing matched). Results go to stdout; state files are written by default to
  the states folder (`bench/paths.py` `user_states_dir()`: `REPLAY_BENCH_STATES_DIR`, else the checkout's `states/`,
  else `$XDG_DATA_HOME/replay-bench/states` / `~/.local/share/replay-bench/states` /
  `%LOCALAPPDATA%\replay-bench\states`; created on first write) (or `--state-file FILE`, `--no-save-state`). Read back
  with `--state FILE` and compare with `--compare-state FILE` or `tools/replay_divergence.py`; both take a path or a
  name found in the states folder, `./states` (0.1.0 back-compat), `fixtures/refs/`, `fixtures/samples/`.
- `replay-bench`: POSIX sh launcher (finds the checkout through symlinks and a Python 3.9+, `.venv` first); same as `python3 replay_bench.py`. `pip install -e .` installs the same entry point as `replay-bench`.
- `bench/`: runner, transport, outputs, live line, display, telemetry, state (JSONL; a `route` line records an
  LM Studio /api/v0 to /v1 switch after the header), endpoint parsing, `backend.py` (server and model probes),
  `discovery.py`, `compare.py` (comparison against a baseline), `reference.py` (`--reference`: one answer against
  another run's answer, the agreement numbers), `noise.py` (noise floor measurement and `--noise-floor` support),
  `stats.py` (Wilson intervals, paired significance tests, logistic depth trends), `report.py` (markdown & TUI
  tables), `perf.py` (context, append breakdown, cache efficiency / miss tables), `export.py` (`--report-format json`
  document and `--export-cases` CSV writer), `leaderboard.py` (`--leaderboard` multi-run grouped rankings and
  `--by-band` tables), `depth.py` (the depth suite's report block: found-at per size and position, the cold prefill
  speed and the cached probe's time to first token, called from `compare.run_blocks` for a depth suite);
  `bench/cases/` suites and grading (`smoke.py`, `sanity.py`, `toolcall.py`, `depth.py`, `replay.py`, `grading.py`,
  `compaction.py`, `context_checks.py`, `vocabulary.py`, `tools.py`, `judge.py`).
- `tools/`: maintainer tools.
  - Results: `triage_states.py` (incremental triage of states/), `add_ref.py` (scrubs and adds a reference run, or a
    sample with `--sample`; refuses stored reasoning unless `--allow-reasoning`; without `--fixture` it rebuilds the
    sidecar of the fixture the added runs record, and refuses to guess when they record none it can find),
    `build_checks.py` (rebuilds a fixture's sidecar from the reference states whose header records that fixture, at
    least 2 of them; counts distinct models; `--fixture NAME|FILE`, or every shipped fixture to its own sidecar;
    `--report` — and, after a rebuild, the same report — prints what the set is worth through `tools/ref_report.py`:
    the runs behind the sidecar, coverage per stream group and context band, what the references add, where they
    disagree with the recording, and the warning when all the reference models are of one family (a family is the base
    lineage, version numbers stripped: qwen3 and qwen3.8 are qwen; a rebuild also stores it as the sidecar's derived
    `accepted_notes`); `--format tui|markdown|json`, `--write-readme`,
    `--readme FILE`),
    `replay_divergence.py` (divergence matrix and split
    turns), `noise_floor.py` (pairwise noise floor across repeated runs of one configuration).
  - Testing: `mock_server.py` (llamacpp, mtplx, generic, ollama, lmstudio, mlx-dspark, mlx_lm flavours on 127.0.0.1,
    used by `make integration`; `--break escape|markup|extra-key` makes one named `toolcall` case answer wrongly).
  - Capture and fixture build (`docs/capture-traces.md`): `proxy.py` (records request/response pairs),
    `capture_fixture.py` (proxy capture of any OpenAI-compatible agent → fixture v1; `build` groups the dump into
    streams, marks the compaction call where an epoch restart is evidenced, keeps the captured token counts, and writes
    a redacted `NAME.checks.json` sidecar starter; `check` rebuilds payloads, checks prefix consistency and rescans
    fixture and sidecar for PII), `redaction.py` (redaction rules and the PII rescan, shared by `omp_fixture.py`,
    `judge_fixture.py` and `capture_fixture.py`), `fixture_pool.py` (the one message key those three build their pools
    with), `omp_session.py`, `omp_requests.py`, `omp_tokens.py`, `omp_fixture.py` (session to fixture),
    `judge_fixture.py` (the `judge` fixture), `omp_session_pii_scan.py` with `pii_patterns.py` (PII scan),
    `omp-prompt-digest.ts` (independent check of omp's prompt digest).
- `fixtures/`: built replay fixtures (`conv-3.json.gz` for `coding`, `judge.json.gz` for `judge`), redacted, committed;
  any `*.json.gz` here is a shipped fixture, addressed on the command line by name (`--fixture judge`), and
  `--list-fixtures` lists them. One `<fixture>.checks.json` sidecar per fixture, built from the reference runs whose
  header records that fixture's sha256 (at least 2 of them); a fixture is matched to a sidecar by name first, then by
  its own sha256 among the `*.checks.json` files here, and a fixture no sidecar matches grades without expectations,
  saying so once on stderr (never for `judge` or the case suites). `fixtures/refs/` (flat, shared by every fixture): the
  expected answers (host names scrubbed before adding); a run is a reference *of a fixture* by that sha256, so a
  second fixture's references change nothing about the first. `fixtures/samples/` (same, never used for grading):
  shipped runs of other models and engines, among them the quickstart run of every engine on an M2 Max 64GB, to
  compare with `--compare-state`. `sources/` is gitignored scratch for raw inputs; never build or edit a fixture.
- `tests/`: offline unit tests (`make test`), `tests/integration/` runs the CLI against the mock server (`make integration`), `tests/data/` holds recorded server responses.
- `docs/`: `capture-traces.md` (capturing sessions and building fixtures), `report-json.md` (`--report-format json` and
  `--export-cases` CSV schema), `servers/` (one page per supported server: detection, telemetry, flags;
  `servers/captures/` holds the quickstart reports).

## Rules
- Small commits with plain messages (`replay: …`, `fixture: …`, `docs: …`, `tools: …`, `tests: …`). Never force-push.
- **Never amend, rebase, squash or otherwise rewrite a commit unless explicitly asked to.** A fix to work already
  committed, review follow-ups included, goes in `git commit --fixup=<sha of the commit it fixes>`, touching only
  code that commit introduced; the user autosquashes when they choose to. Stage with `git add <paths>`, never `-A`.
- **No raw transcripts, no secrets, no personal data in commits.** Raw agent sessions stay outside the repo or in
  `sources/` (gitignored). Only redacted fixtures are committed; the build rescans them and fails on any hit (see
  Redaction below). Host names in state files are scrubbed by `tools/add_ref.py` before a run is added.
- **Ask before running against a server someone else is using** (one run at a time keeps timings honest); never restart servers you do not own. Offline work
  (parsing, tokenizing, tests, the mock server) needs no permission.
- Python 3.9+, standard library only; match the existing code style in `bench/`. Keep tests runnable without a server
  (`make test lint integration`).
- Never guess a server's field names: base telemetry and detection on a recorded response (`tests/data/`, the server
  pages in `docs/servers/`).

## Design decisions

### Goal
Replay real coding-agent (omp) sessions turn by turn against OpenAI-compatible servers and compare models, quants and
engines on them: the main agent at up to about 240k context, its subagents and the compaction call. Each turn sends the
recorded history (exactly what the model saw then) and grades the answer against what the recorded model and the
reference models did. One run gives hundreds of paired samples instead of one end-to-end task score, and the context
is realistic, so speed and cache behaviour at depth are measured too.

### CLI decisions
- `--suite smoke|sanity|toolcall|depth|coding|judge`; `--preset NAME` is a named set of suite and selection options
  (`bench/presets.py`; the default is `large`); `--fixture NAME|FILE` replaces the suite's fixture, a bare name being a
  file in `fixtures/` without its suffix (`--fixture judge`, `--fixture conv-3`); `replay.resolve_fixture_arg` is the
  one resolver, and name-vs-path is decided nowhere else. `presets.CASE_SUITES`
  (`smoke`, `sanity`, `toolcall`, `depth`) are the suites of generic validator-graded cases: they take no fixture and
  default to temperature 0, and `utils.is_case_suite` is the one predicate the regrade, fixture, `--test`, `--reference`
  and `--noise-floor` paths use. `--turns`/`--fixture`/`--dry-run` still refuse all of them; `depth` is the exception on
  `--max-context`, which is how its generated sizes get cut off (`presets.CASE_SUITE_FLAGS` and `suite_accepts_flag` /
  `case_suites_refusing` carry that, so the help text stays right per flag).
- Selection: `--max-context LIMIT` keeps turns whose recorded prompt plus the 4096-token output reserve fits (k = 1024;
  below the first compaction a stream simply ends at the limit), `--no-subagents`, `--turns A-B` (1-based).
  Subagents run interleaved in the recorded order, so prefix-cache behaviour matches the real run. The same
  prompt-plus-reserve test skips the depth sizes that do not fit (`replay_cases.skip_reason` takes the limit for the
  generated suites, where the prompt size is estimated, not recorded) with the reserve of the answer the request
  allows: `depth.answer_budget(thinking)` gives `(max_tokens, reserve)`, `(64, 512)` with thinking off and
  `(4096, 4096)` with `--thinking on`, on both the server-context and the `--max-context` test and for the `DW_`
  cases. The cap is sent from the run's `request_settings` (never written into the memoised case), so the header
  records what was sent; replay suites keep `SKIP_RESERVE`. `--depth-warm` (depth only) adds the `DW_`
  family: a second question about each size's prompt, to measure the cached time to first token (its own column).
- A preset's `turns` is a rule, not a count. A range measured from the start of the selection (`quickstart`,
  `xlarge`/`236k` with `max_context` instead) is the same on any fixture; `compaction` is marked
  `landmark` and derived per fixture by `presets.selection_turns` (first compaction request of its own selection,
  then `COMPACTION_TAIL` requests past it), so it keeps the shape it was named for on a session captured at another
  depth. A fixture with no compaction says so and names `--preset main` instead. A preset whose landmark is not
  there, or that has no compaction to run to, is a `UserError` from `resolve_selection`, never a silent whole-suite
  run.
- One send per case; to see run-to-run drift, compare two saved states or use `--repeat N` (N >= 1), which runs the
  whole selection N times per model into separate state files (`_r1`, `_r2`, ...; with `--state-file run.jsonl`:
  `run_r1.jsonl`, ...) with header `repeat: {"index": i, "of": N}`. Warmup runs once per model; passes after the first
  mark `cache_warm_start: true` in the header and show a warm-cache note so their first request's C% and prefill are
  not read as cold figures. `--seed N` sends `seed: N` (with `--repeat N`, pass i sends `S + i - 1`), records `_s<N>`
  in the default path and `seed` in `request` / `RESUME_MATCH`. Not with `--resume`, `--state`, `--dry-run`; works with
  `--compare-state` and `--reference` per pass. At the end `bench/noise.py` summarizes per-pass P/W/F, shares, pairwise
  agreement (`step`, `tools`, `targets`, `calls`), and prints `deterministic: yes/no (...)` when temperature is 0
  (`N >= 2`).
- State: JSONL, one flushed line per finished case (`bench/state.py`); `--resume FILE` re-sends only missing or failed
  cases; `--state FILE` shows a run; `--compare-state FILE` compares with another run of the same suite and fixture
  digest (no `--baseline`). `--save-reasoning` stores reasoning text (including inline `<think>...</think>`) in the
  state file (header `request.save_reasoning: true`; shown dimmed and collapsed in `--report-format chat`, and in
  `RESUME_MATCH`). Names resolve in the states folder, `./states`, `fixtures/refs/` and `fixtures/samples/`.
  A replay header records the fixture by name and sha256 only, never a path, so regrading looks for it, in order, in
  `--fixture` (a name or a path), `fixtures/`, the state file's folder and the current directory: none found says so
  and keeps the stored verdicts, a sha256 mismatch says changed, and a `--fixture` given with `--state` that is
  not the run's is refused.
- A live run may cover several models; each is saved to its own file.
- `--report-format json` emits one structured JSON document (`docs/report-json.md`) on stdout (chatter and live lines
  go to stderr) using the same calculation helpers as the tables, without answer content or tool-call arguments.
  `--export-cases FILE.csv` exports the per-case rows as CSV (overwriting existing files; works with `--state` and
  live runs).
- `--all-anomalies` keeps the whole anomaly list under the `Anomalies by kind` table; by default that table takes the
  overview and the list keeps every `FAIL` plus the first three requests of each `WARN` kind. Display state like
  `--icons` (set through `report.set_all_anomalies`), so it is in `RESUME_PRESENTATION`.
- `--leaderboard [NAME ...]` (`bench/leaderboard.py`) loads saved runs (paths, dirs, globs, or substrings; default: the
  states folder), groups comparable runs by `(suite, fixture_sha256, selection)`, ranks them (`--sort`), supports
  `--latest`, `--common`, `--reference FILE --match RULE`, `--by-band [--metric ...]`, and emits `tui`, `markdown`, or
  `json`.
- `--gate RULE` (`bench/gate.py`, repeatable, comma-separated) checks a run's rules: `GATE_METRICS` is the one name
  table (a verdict count, a paired share with its `compare.metric_deltas` row, or a `compare.stats` figure in points
  or percent), `evaluate` takes the run's results and the baseline `Comparison` and returns `(lines, failed)`, with
  the figures of a model computed once (`compare.stats` and `metric_deltas` over the requests both runs share, which
  are the Metrics table's columns and Δ). A count change shows as `+1`, a share change as points, a speed change as
  percent; `!` fails only when the paired test says the change is significant, and says so otherwise; `?` skips a
  metric with no value. `display.print_gate_blocks` shows the blocks after the run's final output (stdout in tui,
  stderr in the document formats), one per model headed by its label, and `run_benchmark` returns whether any failed
  so `replay_bench` exits 3; an interrupted run keeps its own code and is not gated. Usage errors (exit 2): a
  relative rule without `--compare-state`, `same_targets_pct` or `same_calls_pct` without `--reference`, and `!` on
  anything but a relative speed rule. Rules: `fail<=0`, `warn<=5`, `skip<=0`, `pass_pct>=95`, `same_tools_pct>=40`,
  `in_line_pct>=95`, `same_targets_pct>=80`, `same_calls_pct>=60`, `decode_tps>=30`, `prefill_tps>=100`,
  `ttft_p50<=15`, `cache_pct>=90`, `cache_efficiency_pct>=95`, `fail<=+0`, `pass_pct>=-2pt`,
  `cache_efficiency_pct>=-2pt`, `decode_tps>=-5%!`, `prefill_tps>=-5%`, `ttft_p50<=+10%`, `wall<=+10%`.
- Errors are one `error:` line with exit 2; `REPLAY_BENCH_DEBUG=1` gives tracebacks.

### Fixture format
Gzipped JSON: a shared message pool plus per-entry index lists, entries in chronological order (turns and compactions).
Each entry holds the stream, the message count, the recorded request parameters, the recorded answer and the recorded
prompt and output token counts. Payload = recorded parameters, messages and tools with `model` swapped; no temperature,
reasoning effort, thinking switch or seed unless given (omp sent `enable_thinking: true`; `--thinking off` overrides it;
`--seed N` sends `"seed": N`, servers that ignore it give unseeded sampling).
Cutoffs: 32768 output tokens, 1800 s per request. A case is SKIP when prompt plus reserve exceeds the server's context.

Only `turns` and `messages` are required. `fixture_version`, `case`, `suite`, `model`, `provider`, `session_id` and
`counts` come out of the build; `title`, `description`, `agent` and `language` are optional metadata, read only for
`--list-fixtures` and `fixture_meta` (`replay.py`), never for grading or selection — a fixture built before them is
described by the derived counts (`counts.streams`, a `main 298, 2 subagents 172, 1 compaction` summary) instead. The
same four keys may also sit in the fixture's `.checks.json` sidecar, which is how a fixture whose sha must not change
(`conv-3`) carries them; the fixture's own keys win, and hand-written sidecar keys survive a rebuild.

### Proof that a rebuilt request is exact
A fixture is built only from streams that rebuild exactly (`docs/capture-traces.md`):
1. Golden test: rebuilding the snapshot session's turns equals the captured requests, JSON-equal.
2. The rebuilt system prompt reproduces the digest omp recorded.
3. Each rebuilt request's prompt token count equals `contextSnapshot.promptTokens`, counted through the server's own
   request path (the server's default reasoning effort matters: without it every count is off by a constant).
The shipped coding fixture (`conv-3`) rebuilds 470 of 470 requests exactly; the redacted re-count differs from the
recorded count by a few tokens.

### Continuing on the model's own summary (`--own-compaction`)
The overlay lives where a request is built (`replay.build_payload`), not in the fixture and not rewritten into the
cases: `replay.OwnCompaction` locates each compaction's recorded summary once and keeps the message copies that carry
the model's answer. One overlay belongs to one (model, pass): `_run_target` builds it from the run's plan and
`with_own_overlay` hangs it on shallow copies of the selection, because the summary it carries is that run's own
answer — one process running two models or `--repeat 2` must never send one run's history into another's requests.
A fixture is immutable ground truth (its sha256 is in every state file and the checks sidecar keys off it), so writing
the replacement into `fixture["messages"]` would let one run's model change the next run's requests. The answer is
spliced in raw and the whole replaced part runs through `bench/prompt_format.py`, the post-render format pass
`tools/omp_requests.py` renders an omp summary frame with: an answer ending in spaces or blank lines reaches the
model as omp would have sent it, and a recorded frame is already that text, which is what keeps putting the recorded
summary back byte-identical. Only pool slots whose compaction precedes the case are replaced, the same rule
`dependents` uses, so a request that came before a compaction is never built on that compaction's summary.
The reference-free context checks of an own run read the summary off the same case (`own.context_view`) and only for
the cases `own.affects` reaches — the same position rule `dependents` applies, because a case that carries the slot
before its compaction was never sent that summary — and the per-fixture fact cache keys on the message it parsed, so
a path the model's own summary lost is counted against the history that run had, and a teacher-forced view of the
same fixture is not answered from that run's index. (`--parallel`, spec 28: those cursors and `state._fixture_cache`
are shared per fixture object, so they must key on the overlay view, or become per-worker caches, before targets run
concurrently.)
A compaction with no usable summary halts the requests that carried its slot, and that includes one that was **never
sent**: `runner._record_case` feeds `after_case` from the same place the SKIP placeholder is built, so a compaction the
context check refuses before sending cannot leave the run going on with the recorded summary while the report still says
the mode ran. On `--resume`, a stored `FAIL`/`SKIP` compaction is final and keeps its dependents halted, while a stored
`error` is re-decided by the run that re-sends it, and the dependents it halted are re-sent with it
(`OwnCompaction.halted_by`, matched on the `OWN_HALT_SKIP` reasons). The halt note names the prompt and the server's
context, the `### Own compaction` line says `0 of N requests ran` with that reason, and with a baseline the paired table
is dropped and the block says the mode did not run — a row of `+0.0 pt` on every line would read as "its own summaries
are indistinguishable from the recording's", which is the one conclusion this mode exists to refuse. The span is never
approximated: the recorded summary must appear between omp's frame tags (`SUMMARY_FRAME_TAGS`) verbatim, which is also
why `tests/test_own_compaction.py` checks those tags against `tools/omp_requests.py`'s own templates. A near miss —
redaction, a format pass that trimmed line ends — reports the closest pool index and stops, because a guessed span means
reporting the model as continuing from history it never had.

### Redaction
The fixtures are published, so every string passes through redaction rules kept outside git (`sources/redact.json`, a
list of `[regex, replacement]`): every home-path spelling (`/Users/…`, `/home/…`, `~/…`, except the rescan's allowlisted
placeholders `~/.omp` and `~/path`) to `/Users/standard.analyst` (`tools/redaction.py`, the one redaction and rescan
implementation shared by `tools/omp_fixture.py`, `tools/judge_fixture.py` and `tools/capture_fixture.py`, which key
their message pools with the one `fixture_pool.message_key`), e-mail addresses to `dev@example.com` or
`noreply@example.com`, machine and provider names to neutral placeholders, omp's base64 parse trees dropped. The build
rescans the redacted fixture and fails on any hit (`tools/pii_patterns.py`, with a tight allowlist). Redaction changes
token counts, so prompt tokens are re-counted afterwards. Real names are only ever given to the scanner through a
gitignored `--names` file. The user decides what session content may be published, since transcripts quote code.

### Grading (`bench/cases/grading.py`, `fixtures/conv-3.checks.json`)
- FAIL only for clearly broken answers: cut at the token cap (`metrics["cut_in"]` set to `"thinking"`, `"text"`, or
  `"a tool call"`, and `"thinking"` on empty responses with only reasoning), empty, invalid tool-call JSON, unknown
  tool, tool call written as text, repeated calls or text, looped thinking before a token-cap cutoff or empty answer
  (`repeat_thinking`), or a broken compaction (including fact retention below `COMPACTION_FACT_FAIL_RATIO = 0.30`).
- Transport (`bench/transport.py` `_StreamAcc.finish()`) computes `reasoning_repeat` via `bench/utils.py`
  `measure_repetition` on `self.reasoning` plus inline `<think>...</think>` blocks and stores only the numbers when
  length >= `REPEAT_MIN_CHARS` (never reasoning text unless `--save-reasoning`). `grade()` flags `repeat_thinking` on
  `thinking` cutoffs/empties and `thinking_repeat` (`WARN`) when thinking looped before recovering.
- Each replay result carries `recorded_output_tokens` (backfilled on load from the fixture in `state.regrade` for older
  states). `compare.stats` summarizes `output_vs_recorded` (requiring at least 5 requests with both counts),
  `reasoning_share_pct` / `reasoning_tok_p50` / `reasoning_tok_p90` (reported `reasoning_tokens`, falling back to
  `reasoning_chars / 3.5` marked `~`), `cut_by_thinking`, and `long_answers_note` (>5× recorded output and >2,000
  tokens, up to 5 requests); `results.breakdown_data` / `breakdown_table` adds per-band `Reasoning share`.
- WARN for schema problems, early stops, off-pattern first steps and invalid syntax in written files.
- PASS otherwise. "Same tools as recorded" is information, not a verdict.
- Every result carries `notes` (`[{"code": ..., "text": ...}]`; `[]` on PASS/SKIP), and `fail_reason` is joined from
  them with `"; "`. A note may carry `"items"`: the individual problems a `schema` note joins (`make_note` keeps them;
  `grade` passes all the problems it found, even the ones the text folds into "(+N more)"), and for a `ref_diff` note
  the kind of difference (`other tool`, `bash command differs`, ...). Closed code table in `grading.CODES`, one
  `CodeSpec(verdict, compares_with_recording, description, label)` per code; the `label` is the human kind name the
  "Anomalies by kind" table shows, which `README.md` documents (a test checks its table against `CODES`):
  - FAIL: `error`, `length`, `empty`, `bad_json`, `unknown_tool`, `markup_text`, `repeat_calls`, `repeat_text`,
    `repeat_thinking`, `compaction_calls`, `compaction_short`, `compaction_headings`, `compaction_facts_low`,
    `judge_verdict`.
  - WARN: `intent_long`, `markup_args`, `path_dir`, `path_glob`, `write_syntax`, `schema`, `call_twice`,
    `thinking_repeat`, `reported_early`*, `stopped`*, `text_for_call`*, `report_parts`, `off_pattern`*,
    `compaction_heading`, `compaction_preamble`, `compaction_long`, `compaction_facts`, `edit_no_match`,
    `edit_unseen_file`, `path_unknown` (count only, no note), `edit_noop`, `ref_diff` (`--reference`),
    `warm_prefill` (depth cold case with over 10% cached; a missed code stays FAIL and carries the note too).
  - FAIL/WARN: `validator` (smoke/sanity/toolcall).
  - Codes marked `*` have `compares_with_recording=True`; `reference._kept_notes` filters by this flag while
    `build_checks.broken()` keeps only `off_pattern` WARNs usable (`code != "off_pattern"`). Legacy state files
    without `notes` fall back via `grading.notes_from_reason()`; it derives `items` from the joined text, so a problem
    the text folded into "(+N more)" cannot be read back (shipped replay states re-grade on load and get real `items`).
- Compaction fact retention (`bench/cases/compaction.py`): `tools/build_checks.py` populates `compaction.facts` in
  `fixtures/conv-3.checks.json` with conservative identifiers (`path`, `id`, `commit`, `cmd`, `branch`, `count`)
  present in the recorded compaction summary and either a reference summary or the next 20 epoch-1 follow-up tool
  calls. `grade()` scores retention (`COMPACTION_FACT_WARN_RATIO = 0.70`, `COMPACTION_FACT_FAIL_RATIO = 0.30`) and
  invented `path`/`id` identifiers against a lazily-cached prompt haystack (`fixture["_compaction_haystack"]`),
  storing `metrics["compaction"] = {"required", "found", "missing", "invented"}`.
- The first action category (`look`, `wait`, `change`, `delegate`, `plan`, `<text>`) is accepted at a turn when the
  recording took it or at least two distinct reference models did. Several quants or runs of one model count once.
- Target-level agreement in default grading (`accepted_targets` in the sidecar, built from the recording plus any
  usable reference answer, `min = 1` run) computes informational `metrics["accepted_tool"]` (first call's tool name in
  `tools`) and `metrics["on_target"]` (first call's target via `grading.target()` matches an accepted target of the same
  kind: equal normalized path via `grading.normalize_target_path()` for `file`, equal or subset/superset program set for
  `programs`, equal or parent/child path for `path`; `None` for text answers or tools without targets, never raises
  `WARN`). For leave-one-out honesty, `state.regrade` checks `accepted_ref_files` (falling back to `accepted_refs`) and
  clears `on_target` and `accepted_tool` to `None` when loading a reference run in the sidecar, showing a `Note` in
  `compare.run_blocks`.
- Tool vocabulary (`bench/cases/vocabulary.py`, sidecar key `vocabulary`): the first-action category, the target kinds
  (`--match targets`, `accepted_targets`), the context-check roles, the chat call renderers and the chat-compact
  summaries all come from the fixture's vocabulary block, never from tool-name literals in the code. No block = the
  built-in `omp` one (it encodes today's behaviour exactly, so every shipped fixture is unchanged);
  `"vocabulary": "claude-code"` / `"codex"` select those built-in tables, which encode the tool names and argument keys
  those agents' public docs and upstream sources give — they are read off documentation, not off a capture
  (**UNVERIFIED** — task 25 supplies the first real recordings); an object is the inline form,
  `{"tools": {name: entry}}`, where an entry is
  `{category, role?, target {kind: file|programs|path|patch, arg}, content_arg, edit {old, new, all}, collect_paths?,`
  `primary_arg?, render?, summary?, aliases?}`, plus optional `wait` (job-wait rules, data) and `scratch_prefixes`
  (scratch names are data; `/tmp`, `$TMPDIR` stay global). `aliases` lists the other names the agent called the tool
  by; `Vocabulary.canonical_name` is the one place that resolves them (grading, context checks, chat renderers,
  `build_checks`), omp's table carries Qwen Code's names (`read_file`, `run_shell_command`, ...) and no other table
  or inline block gets any implicitly. `role` is derived when the entry omits it: shell category or a programs
  target → `shell`, `content_arg` → `writer`, `edit` → `editor`, a file target → `reader` (the `searcher` role, which
  parses omp-style grep output, is never derived). The category vocabulary is closed (`look`, `wait`, `change`,
  `delegate`, `plan`, `shell`; a `change` call on a scratch name becomes `look`); a tool the block does not name returns
  its own name (never `unknown_tool`). `target.kind: "patch"` extracts the changed paths from apply_patch-style text
  (`*** Update File:` and the like, plus the destination of a `*** Move to:`, git's `rename from`/`rename to` and
  `diff --git a/x b/y` lines, and the `--- a/x`/`+++ b/x` kind, with git quoting undone) and compares them as a sorted
  path set; the entry may name no `arg`, which takes the freeform patch text out of the call's raw `arguments`. A
  patch-kind entry collects paths by default, so a file a patch creates is known to the context index.
  `Vocabulary.from_checks(checks)` memoizes per sidecar dict; the vocabulary is threaded by optional argument
  (`vocab=None` → the built-in omp one) through
  `grading.tool_category`/`target`/`check_accepted_target`/`_path_notes`/`grade`, `reference.judge`/
  `targets_difference`/`Reference`/`load_reference`, `noise.measure`, `leaderboard` (`--leaderboard --reference`),
  `state.fixture_vocab`, `context_checks.ContextIndex` and `tools/build_checks.py`. A malformed block warns once and
  keeps the default; `build_checks.py` prints to stderr which recorded tools the fixture's vocabulary does not cover
  with their call counts. Hand-written sidecar keys — the `vocabulary` block above all — survive a rebuild.
- `--reference STATE` (`bench/reference.py`) replaces the recording and the accepted steps with one run as the
  yardstick, `--match step|targets|calls|exact` says what is the same answer (first step category; same tools in
  order on the same targets: file without line range, set of bash programs, path; same calls in order, `i` ignored,
  whitespace-normalised text; exact text and `i`). It is a post-pass view over the normal grading, like
  `--compare-state`: stored verdicts stay the normal ones (the header records `reference`), FAIL stays FAIL, a
  compaction or a turn the reference has no usable answer to keeps its normal verdict. It applies to a live run, to
  `--state` and to the `--compare-state` baseline. Per-turn agreement (first step, tools, calls, text, args
  similarity, tokens, broken, loops; same targets for every level, and calls/targets by the reference's first tool)
  feeds a `vs reference` line, Metrics rows, and per-band shares (`Same targets %`, `Same calls %`, plus `Same step %`
  with `--match step`) in `pct% (lo-hi) · k/n` format with main-agent logistic depth-trend tests (requiring
  `TREND_MIN_EVENTS = 5`; `min(k, n - k) < 5` prints `too few events to test (k/n)` and omits the baseline difference
  test; otherwise reporting the average marginal effect over the run's requests with a delta-method CI, fitted min/max
  depth rates, and Wald `p`, since the effect at the mean hides declines toward 0%) and `run × depth` LRT under
  `--compare-state` in `By context`. `targets`,
  `calls` and `exact` warn when a side was not run at temperature 0. `--noise-floor FILE` (`bench/noise.py`, written by
  `tools/noise_floor.py --write`) adds share-of-floor figures and `Same calls on stable turns %` to `--reference`
  reports, validating fixture sha256 and warning when the floor's config (model, quant, server, temperature, thinking,
  reasoning effort) differs from the reference. A share above 100% indicates sampling noise at small `n` or a floor from
  another configuration.
- References (`fixtures/refs/`) are the expected answers and the only input of `tools/build_checks.py`. Samples
  (`fixtures/samples/`) are for comparison only.
- `bench/results.py` turns the notes into the report's `Anomalies by kind` table: `anomaly_kinds` groups the WARN and
  FAIL requests by `(note code, verdict)` with per-band and per-stream-group counts (band and stream groups come from
  the requests that ran, so a column always matches the other tables; a request with two notes counts in both rows),
  `anomaly_kind_table` draws it with a `Base`/`Δ` pair when `--compare-state` gives it the baseline's results, and
  `anomaly_detail_blocks` draws the recurring problems out of the notes' `items`. The table gives a band or stream
  group no column when no anomaly falls in it and shows `First seen` as the case number (`R013`); a narrow terminal
  narrows the label column only as far as it must before band, stream, baseline and id columns give way right to
  left, and `report.dropped_columns_note` (`Table.dropped_columns`) names the ones that did not fit under the table.
  `compare.run_blocks` shows both only
  when more than `ANOMALY_KIND_MIN` requests are WARN or FAIL, and then shortens the anomaly list to every FAIL plus
  the first `ANOMALY_KIND_SHOWN` requests of each WARN kind (`short_anomalies`, closed by `anomaly_more_note`:
  `… and 43 more (schema 24 · off_pattern 16)`); `--all-anomalies` (`report.set_all_anomalies`) keeps the whole list,
  and chat formats list their WARNs under the transcript turns anyway, so nothing is shortened there.
  `anomaly_kind_summary` is the same grouping as one line for `tools/triage_states.py`, and
  `summary.anomaly_kinds` is it as data for `--report-format json`.

### Servers
Detection, telemetry and prefill progress per server are in `bench/backend.py`, `bench/telemetry.py` and
`bench/transport.py`, documented in `docs/servers/`. Unknown servers run as generic with the OpenAI `usage` block and
client-side timing. Estimates are marked `~` in reports. `_StreamAcc` also records `ttfa_ms` (first non-empty
`content` outside `<think>...</think>` or tool-call delta, `None` if reasoning-only) and per-chunk inter-chunk `gaps`
(`{"n", "p50_ms", "p99_ms", "max_ms", "over_1s"}` from a 24-bucket log-spaced histogram, ignoring keepalives and
unchanged progress heartbeats); `perf.stalled_note` lists requests with `max_ms > max(5000, 50 * p50_ms)` under Metrics
for information only.

### Not built
- Teacher-forced token agreement (prompt logprobs) needs a Splash scoring path.
- `--only-subagents`: not needed so far.
- `--all-fixtures`: deferred until a second coding fixture exists.

## Agent workflow
Skills in `.claude/skills/` (Antigravity reads them through the `.agents/skills` symlink, OMP natively):
`/arb-brief` (one-page brief to `/tmp/agent-replay-benchmark/briefs/`), `/arb-implement` (one task: red test,
code, `make check`, CODE-GO falsifier pass, `make check-task`, RESULT falsifier pass, report), `/arb-falsify` (the
reviewer, spawned by arb-implement), `/arb-orchestrate` (spec files or "fix issues 1..N", one item at a time).
Each item has a tier: T0 docs only (no brief, no falsifier), T1 small fix (no brief, CODE pass only), T2 the full
process (every spec item); every tier runs `make check-task`, and T0/T1 rerun their Done-when commands themselves.
Subagent definitions: `.claude/agents/`, `.agents/agents/`, `.omp/agents/`; `.omp/config.yml` caps OMP at 3
concurrent subagents. Run files live in `/tmp/agent-replay-benchmark/runs/`, stamps in the per-checkout folder
`$(git rev-parse --git-path arb)`.

Check levels (`tools/check.py`; style, history and content checks look only at lines added since BASE, so old code
is grandfathered and new code must be clean):
- `make check` (seconds): ruff, the strict ruff pass of `tools/ruff-strict.toml`, Markdown wrapping, aliases,
  test-only code, duplicate constants and functions, fixture vocabulary in `bench/`, commit subjects, fixups that
  cannot autosquash, undocumented flags, personal data.
- `make check-task` (minutes, before a task is done): `check`, all tests with zero failures (also under the system
  Python 3.9 when present), integration, a clean tree after the tests, new tests failing at BASE, verdict, reason
  and JSON invariants against BASE (`EXPECT_CHANGES=verdicts,reasons,json` to allow them), and the autosquash.
- `make check-release` (before shipping): `check-task` from `main`, no fixups left, versions and sizes.
There are no warnings: a finding fails or is an INFO note, and an old problem on a line you touch is yours. A
`# noqa: CODE` needs a reason after the code; a test that passes at BASE needs `# passes-at-base: <reason>`; a
deliberate exception to C901 or dup-func (on the def line) or getattr-default (on its line) is
`# arb-allow: <check> <reason>`, and one without a reason or with another check name fails. Each check prints what it
runs as it starts (a live timer on a terminal) and its result when it ends; every FAIL prints what it means and what
to do; `make check V=1` shows every finding, not 10 per check.
