# agent-replay-benchmark

[![CI](https://github.com/ghisguth/agent-replay-benchmark/actions/workflows/ci.yml/badge.svg)](https://github.com/ghisguth/agent-replay-benchmark/actions/workflows/ci.yml)

Turn-by-turn replay of real coding-agent sessions against local OpenAI-compatible inference servers
(llama.cpp, Splash, Kapitsa, MTPLX, OMLX, mlx-dspark, mlx_lm.server, LM Studio, Ollama, ...). Evaluates model quality,
tool-calling discipline, and inference speed at realistic long contexts (prompts up to about 236k tokens, so a server
with a 256k context runs every preset).

<!-- demo: record a quickstart run, convert to GIF, save as docs/images/demo.gif -->
![replay-bench running the quickstart preset](docs/images/demo.gif)

---

## Before you start

- **Tool calling.** The server must support tool calling (OpenAI `tools` / `tool_calls`): the replayed session is a
  coding agent that calls tools every turn.
- **Context.** A request is skipped when its prompt plus a 4,096-token output reserve exceeds the server's context.
  Load the model with at least: `quickstart` about 28k (largest prompt 23,729 tokens plus the reserve), `small` 32k,
  `medium` 64k, `large` (the default) 128k, `xlarge` 236k (each is the preset's maximum context, which already
  includes the reserve); `compaction`, `main` and `full` need about 236k as well (largest prompt 231.1k plus the reserve).
- **Time.** On an M2 Max 64GB the shipped samples took about 2-5 minutes for `quickstart` and about 1 hour for `large`
  (roughly 50 minutes to 1.5 hours depending on the engine and model); `full` takes many hours.
- **Comparing with the shipped samples.** All of them were run with `--temperature 0.6`; use the same setting for a
  comparable run.
- **omp** is oh-my-pi, the coding agent the replayed session was recorded with.
- **Maintainer tools.** The capture and maintainer tools in `tools/` (and the `make` workflows around them) need a git
  checkout, not a `pipx` install.
- **State files** record the endpoint host, the client device, the command line (argv) and the model's answers
  (including tool-call arguments). Run `replay-bench --export-state NAME` before sharing one: it replaces host names,
  shortens paths in `argv`, strips your home path and login name, and scans for leftover PII (`-o FILE` or `-o -` for
  stdout; `--no-device` drops hardware names; `--no-answers` drops model content and tool calls while keeping timings
  and verdicts).

---

## What it is and why

Most LLM agent evaluations run full agent loops end-to-end. While valuable, end-to-end evaluations have major drawbacks for model and quant benchmarking:
- **Trajectory compounding**: A minor formatting difference or tool choice on turn 3 sends two runs down completely divergent trajectories, making comparisons across quants, engines, or model sizes noisy and unreplicable.
- **Enormous latency & cost**: Running full multi-hour agent sessions repeatedly takes days.
- **Unrealistic context depth**: Small synthetic benchmarks rarely test models at 64k, 128k, or 230k tokens with real-world tool call outputs, command results, and code edits.

**`agent-replay-benchmark`** uses **teacher-forced replay**:
- **Real agent sessions**: Replays every turn of real recorded coding-agent sessions (main agent turns, subagent turns, compaction calls), each sent with the actual recorded history up to that point. The server always sees realistic long context.
- **Turn-by-turn grading**: Each model response is graded against what the agent did and what verified reference models did at that exact turn.
- **Comprehensive metrics**: Measures time to first token (TTFT), prefill speed, decode speed, prompt cache hit rate, and structural failures per request.
- **Consistency & fairness**: Every model is tested on the identical prompt history under identical conditions.

---

## Quick start

### Installation

Requires Python 3.9+. Standard library only (no runtime dependencies). Pick one:

```bash
# Install the replay-bench command straight from GitHub
pipx install git+https://github.com/ghisguth/agent-replay-benchmark    # or: pip install git+https://...

# Or clone and run from the checkout, nothing to install
git clone https://github.com/ghisguth/agent-replay-benchmark.git
cd agent-replay-benchmark
./replay-bench --help   # same as: python3 replay_bench.py --help
```

Update an installed copy with `pipx upgrade agent-replay-benchmark` (or `pipx install --force git+...`).

`./replay-bench` picks the checkout's `.venv` if there is one, else the first Python 3.9+ it finds (`python3`,
`python3.13`, ...), and says how to get one when there is none. Symlink it onto your `PATH` to run it from anywhere,
e.g. `ln -s "$PWD/replay-bench" ~/.local/bin/replay-bench`.

`make` is only needed for development (tests, lint, maintainer workflows): `make bootstrap` creates `.venv` with the
dev extras, or use `pip install -e '.[dev]'`.

Below, `replay-bench` and `python3 replay_bench.py` are interchangeable.

### Running checks

```bash
# First try of a server or model: the first 5 requests of the coding session (prompts up to 23k tokens)
# (./replay-bench --preset quickstart ... is the same as python3 replay_bench.py --preset quickstart ...)
python3 replay_bench.py --preset quickstart --endpoint http://localhost:8080/v1

# Quick sanity check against a running server (4 generic cases; `--suite sanity` runs all 10)
python3 replay_bench.py --suite smoke --endpoint http://localhost:8080/v1

# Inspect what a preset would send without contacting a server (offline)
python3 replay_bench.py --preset small --dry-run

# Quick replay run with small context (9 requests, prompts up to 32k tokens)
python3 replay_bench.py --preset small --endpoint http://localhost:8080/v1

# Standard benchmark run (preset large: main agent up to 128k context)
python3 replay_bench.py --endpoint http://localhost:8080/v1
```

---

## Presets and selection options

`--preset NAME` selects a predefined benchmark slice (default: `large`).

| Preset | Replays | Requests | Max prompt | Use |
|---|---|---:|---:|---|
| `quickstart` | coding, main agent, requests 1–5 | 5 | 23.2k | first try of a server or model |
| `small` | coding, main agent up to 32k | 9 | 27.5k | quick checks, slow machines |
| `medium` | coding, main agent up to 64k | 24 | 59.2k | quick checks, slow machines |
| `large` *(alias `128k`)* | coding, main agent up to 128k | 58 | 123.9k | everyday model comparison (default) |
| `xlarge` *(alias `236k`)* | coding, main agent up to the compaction | 156 | 230.4k | long-context quality |
| `compaction` | coding, main agent, requests 1–217 | 217 | 231.1k | compaction call and the restart after it |
| `main` | coding, whole main session | 298 | 231.1k | the whole main session |
| `full` | coding, everything incl. subagents | 470 | 231.1k | everything, many hours |
| `judge` | one recorded match-judge case | 6 | 12.6k | match-judge case |
| `smoke` | 4 generic cases | 4 | – | quick server check |
| `sanity` | 10 generic cases (format, JSON, tools, math, recall) | 10 | – | does the model work at all |
| `toolcall` | 16 tool-call cases (exact arguments, schema, restraint, results) | 16 | – | does the tool path work |
| `depth` | 18 generated needle cases, 8k–192k nominal, one cold prefill each | 18 | – | recall at depth, cold prefill speed |

Requests and Max prompt are what `conv-3` gives. A preset is a selection rule, not a request count: on another
fixture the same preset replays however many requests that fixture has where the rule says to stop (`--dry-run`
prints that count, and the size presets apply to any fixture). `compaction` counts to the fixture's own first
compaction call and 60 requests past it, so it is the same shape of run on a session captured at another depth; a
fixture without a compaction says so and suggests `--preset main` instead.

### Custom selection flags

Custom selection options apply to replay suites (`coding` and `judge`); the case suites (`smoke`, `sanity`,
`toolcall`, `depth`) take none of them except that `depth` takes `--max-context` (its sizes are generated, so the
limit decides which of them run). Passing selection options that contradict an explicit preset produces an error.

- `--max-context LIMIT`: Filter turns that fit within this context limit (choices: `32k`, `64k`, `128k`, `236k`, `full`,
  or an integer token count; k = 1024). Requests needing more prompt tokens plus a 4096-token reserve are omitted. With
  `--suite depth` it skips the generated sizes above the limit the same way, with a 512-token reserve while thinking
  is off (see the depth suite).
- `--no-subagents`: Replay only main agent requests, skipping subagent turns.
- `--turns A-B`: Replay requests A through B (inclusive, 1-based index).
- `--test ID`: Run a specific case of a case suite by id (not with replay suites). A selection of only `DP_`/`DW_` ids
  is a depth run by itself; ids from several suites run as the suite the selection resolved to.
- `--warmup-first-test`: Warm up with the suite's first scored case instead of a generic one (not with replay suites).
- `--depth-warm`: With the depth suite only (or a `--test` selection of depth ids): after each case, ask a second
  question about the same prompt (the `DW_` family) to measure the cached time to first token at that depth (off by
  default, because it doubles the run).

### Sampling and repeat options

- `--temperature T` / `--no-temperature`: Sampling temperature to send (`0.0` by default for the case suites
  (`smoke`, `sanity`, `toolcall`, `depth`), not sent by default for replay suites so the server default applies).
- `--reasoning-effort LEVEL`: `reasoning_effort` value to send (default: not sent).
- `--thinking on|off`: Sets `chat_template_kwargs.enable_thinking` (default: as recorded; `off` for `depth`, so its
  time to first token measures the prefill and not a thinking phase). `--thinking on` with `depth` sends `max_tokens`
  4096 and keeps the 4096 reserve, and its time to first token includes the thinking phase.
- `--seed N`: Sampling seed sent as `seed` (servers that ignore it give unseeded sampling). With `--repeat N`, pass
  `i` sends `S + i - 1`.
- `--repeat N`: Run the whole selection `N` times per model into separate state files (`_r1`, `_r2`, ...). Warms up
  once per model and prints a summary across passes, with a determinism check at temperature 0 (not with `--resume`,
  `--state`, or `--dry-run`).

---

## Reading the results

### Verdicts

- **`PASS`**: The model produced a valid, well-formed response that advances the task without breaking tool schemas or task patterns.
- **`WARN`**: Recoverable issue or pattern anomaly that does not break execution:
  - *Schema warnings*: Missing required field, unknown key in a tool schema (which the agent framework drops or repairs), wrong parameter type.
  - *Off-pattern*: `off pattern: change (reference models: look)` when the model attempts to write or edit files before reading or investigating (where all reference models investigated).
  - *Early finish / stopped*: The model generated text where the agent framework expected continued tool calls, or a subagent concluded prematurely.
  - *Syntactic validation*: A write to a `.json`, `.py`, or `.csproj` file that produces invalid syntax.
  - *Recovered thinking loop*: Reasoning looped (`thinking_repeat`) before the model recovered and produced text or
    tool calls.
  - *Reference-free context checks*: Checks each tool call against what the agent has seen in its prompt history (with
    no reference model needed; post-compaction epochs inherit earlier epochs of the same stream):
    - `edit_no_match`: `edit old_string not found in seen text` (after undoing read/edit/grep/bash rendering, with a
      95% fuzzy line-window fallback matching omp's threshold; fuzzy matches are counted in
      `metrics["context"]["edit_fuzzy"]`).
    - `edit_unseen_file`: `edit target not read or written in history` (never read, written, or created in the session).
    - `edit_noop`: `edit is a no-op (old_string == new_string)`.
    - `path_unknown` *(count only, no `WARN` note)*: counted in `metrics["context"]`, the `Paths known %` Metrics row,
      and `Ctx ok %` in By context; counts paths not seen in history (unverified paths), so a correct guess (such as a
      file inferred from abbreviated `git --stat` output or repository naming conventions) can lower `Paths known %`.
- **`FAIL`**: Fatal error or unusable generation:
  - Empty response or reasoning only with no completion.
  - Generation cut off by token limit (`finish_reason: length`).
  - Tool arguments that fail JSON parsing.
  - Leaked markup written as raw text (e.g., `<tool_call>`, `<|im_start|>`) instead of native tool calls.
  - Infinite loops or runaway repetition (identical call repeated 3+ times, repetitive text, or looping in thinking
    before a token-cap cutoff or empty answer).
  - Broken compaction (compaction call emitting tool calls, missing mandatory summary sections, or retaining under 30%
    of required facts).
- **`SKIP`**: Request prompt plus the 4096-token output reserve (depth: 512 with thinking off) exceeded the
  model's configured context window.

### Anomaly kinds

Every `WARN` or `FAIL` request carries one or more reason codes, and `Anomalies by kind` groups the run's notes by
them: one row per code with its request count, its share of the requests that ran (`<1%` shows a nonzero share below
one percent), a column for every context band and stream group an anomaly falls in (a band with no anomaly gets no
column) and the first case that showed it, as its case number (`R013`). `Base` and `Δ` columns appear against the
`--compare-state` baseline. `--report-format json` writes the same grouping to `runs[].summary.anomaly_kinds`. The
names:

| Code | Meaning |
|---|---|
| `error` | request or server error |
| `length` | cut at the token cap |
| `empty` | empty answer |
| `bad_json` | unparsable tool call |
| `unknown_tool` | unknown tool called |
| `markup_text` | tool call as text |
| `repeat_calls` | same call 3+ times |
| `repeat_text` | repeated text |
| `repeat_thinking` | looped in thinking |
| `compaction_calls` | calls in a compaction |
| `compaction_short` | compaction too short |
| `compaction_headings` | compaction headings missing |
| `compaction_facts_low` | compaction facts very low |
| `judge_verdict` | judge verdict wrong |
| `intent_long` | intent argument too long |
| `markup_args` | markup in arguments |
| `path_dir` | path is a directory |
| `path_glob` | glob in a path |
| `write_syntax` | invalid syntax written |
| `schema` | schema problem in arguments |
| `call_twice` | same call twice |
| `thinking_repeat` | thinking looped |
| `reported_early` | subagent reported early |
| `stopped` | stopped before the calls |
| `text_for_call` | text where a call was due |
| `report_parts` | report parts missing |
| `off_pattern` | off first-step pattern |
| `compaction_heading` | compaction heading missing |
| `compaction_preamble` | compaction preamble |
| `compaction_long` | compaction 3x too long |
| `compaction_facts` | compaction facts or invented |
| `edit_no_match` | edit misses seen text |
| `edit_unseen_file` | edit on an unseen file |
| `path_unknown` | path not seen in history |
| `edit_noop` | edit is a no-op |
| `ref_diff` | differs from reference |
| `warm_prefill` | cache hit on a cold prefill |
| `validator` | validator failed |

- A request with two notes counts in both rows, so the rows' requests add up to more than the `WARN` + `FAIL` count.
  `path_unknown` raises no note, so it never shows.
- Under the table, a second table lists the individual problems behind the kinds: a `schema` note's separate problems
  (`read unknown key 'limit' (omp drops it)`), and the kind of difference behind a `ref_diff` note (`other tool`,
  `other programs`, `bash command differs`, …) when the run is judged with `--reference`.
- A context band or stream group with no anomaly gets no column at all, and one that does not fit the terminal is
  dropped with `3 band and stream columns shown on wider terminals: 128-160k, 160-192k, 192-224k` under the table;
  markdown has no width limit, so it shows every column.
- The anomaly list below the tables then keeps every `FAIL` and the first three requests of each `WARN` kind, ending
  with `… and 43 more (schema 24 · off_pattern 16 · edit_no_match 5)`; one hidden kind names itself, as in
  `… and 24 more (ref_diff)`. `--all-anomalies` lists every `WARN` and `FAIL` request again.

### Agreement rates

- **`same tools as recorded`**: Percentage of turns where the evaluated model called the same tool names with the same
  counts as the original recorded agent (in any order, arguments ignored).
- **`in line with reference models`**: Percentage of turns where the model's first action matches an accepted action
  category (`look`, `wait`, `change`, `delegate`, `plan`, `<text>`).
  - *The two-model rule*: An action category is accepted for a given turn if the original recording took that kind of
    step, or at least two distinct reference models did (Qwen3.8-27B and Qwen3.8-Flash-Next: several quants or runs of
    one model count once). `look` (reading, searching, inspecting) is always accepted.
- **`Accepted tool %`**: Percentage of tool-calling turns whose first tool name appears in the sidecar's
  `accepted_targets` for that turn (collected from the recording and any usable reference run, `min = 1` run;
  informational only, no `WARN`).
- **`on target`**: Percentage of comparable first tool calls whose target matches an accepted target of the same kind in
  `accepted_targets` (recording + any usable reference run; informational only, no `WARN`): the same normalised path
  for `read`/`write`/`edit`, equal or subset/superset program set for `bash`, or equal/parent/child directory for
  `grep`/`find`/`glob`/`ls`. Omitted when viewing one of the reference runs listed in the sidecar.

**How strong is the reference set**: The shipped set is **2 models** (Qwen3.8-27B and Qwen3.8-Flash-Next, plus quants
and repeated runs of them), **one family**; the recording is of the second of the two, so a two-model agreement is one
family's habit counted twice. **468 of the 469** graded turns have usable answers from two or more reference models, and
the check can fail on **224** of them: on the other 245 the recording took a `look` step, and `look` is accepted
everywhere. `python3 tools/build_checks.py --report` prints the whole set — the runs behind the sidecar, coverage by
stream group and context band, what the references add to the recording (`57` turns accept more than the recording's own
step, `412` accept exactly one), where the reference models differ from the recording (`12%` and `13%` of the turns each
run answered, counted run by run, and `10%` between a run of one model and a run of the other), and the diversity
warning. A rebuild prints the same report and stores the warning in the sidecar as `accepted_notes`; `--format markdown`
and `--format json` give the same numbers as a document. See `fixtures/refs/README.txt`.

### Reading the numbers

- **Intervals on shares (`50% (38-62)`)**: Every percentage over a set of requests (`PASS %`, `Not FAIL %`,
  `Same tools as recorded %`, `In line %`, `Accepted tool %`, `On target %`, the `--reference` shares,
  `Edits that match seen text %`, `Paths known %`, and the per-band shares in `By context`) shows its 95% Wilson score
  interval in parentheses; context-check Metrics rows and all `By context` share cells use the same
  `pct% (lo-hi) · k/n` form (e.g. `100% (57-100) · 5/5`). On the default 58-request `large` preset, a 50% rate has an
  interval of roughly ±12–13 points, so small differences between runs are usually within sampling noise. On narrow
  terminals the interval tail drops off first so the percentage stays readable.
- **Depth trend test (`By context`)**: Under `By context`, each shown per-request share gets a trend line from logistic
  regression of the 0/1 outcome on prompt tokens across main-agent turns (compactions and subagents excluded),
  requiring at least 5 events in each class (`min(k, n - k) >= 5`; otherwise `too few events to test`).
  Significant trends (`p < 0.05` on the slope) show the fitted rates at the shallowest and deepest requests
  (`57% → 0% (18k → 124k)`), the average marginal effect (AME) over the run's requests in percentage points per 32k
  with a 95% delta-method interval, and the Wald `p` value; non-significant trends show `no trend`. The average
  effect over the run's requests is reported instead of the slope at the mean depth because the effect at the mean hides
  steep declines where the fitted rate is already near 0%. With `--compare-state`, the baseline's trend appears
  alongside a `run × depth` likelihood-ratio test (`depth trend differs from baseline: yes/no (p = ...)`).
- **Paired tests (`--compare-state`)**: Both runs are compared on the same request ids, which removes per-request
  difficulty differences.
  - Share rows test the discordant pairs (requests where only one run succeeded) with an exact two-sided McNemar test
    (`p < 0.05`). Context rows count calls, not requests: no paired test; their `Δ` stays an unmarked dim change.
  - Speed rows (`Wall time`, `TTFT`, `Request time`, `Decode tok/s`, `End-to-end tok/s`, `Native decode`,
    `Native prefill`) report the exact change between the two columns and resample the paired requests (2,000
    resamples, fixed seed) to recompute each row's displayed statistic on both sides (median for p50 rows, sum of
    tokens ÷ sum of time for client tok/s rows, sum for wall time) and take the 95% interval of their ratio. Requests
    where either side lacks the value, paused, or mixes native server telemetry with a client-clock estimate are left
    out and counted under the table.
- **Significance marker (`*`)**: In the terminal, a change in color (green/red) with `*` means statistically
  significant at 95% (McNemar `p < 0.05` for shares; bootstrap interval excluding zero change for speeds), while dim
  means within noise. In `--report-format markdown`, significant changes carry `*` and bold/italic styling.

### Symbols in the tables

- `–`: no value: the server does not report it, or the figure does not apply to the row (for example the cache share on LM Studio, or the prompt size of a generic case).
- `~`: an estimate, not a figure the server reported: the client-side prefill progress of servers that report none
  (Ollama, LM Studio, vLLM, OMLX), reasoning share and token counts estimated from `reasoning_chars / 3.5` when
  `reasoning_tokens` is unreported, and a change between an estimate and a server figure (shown dim, never as better or
  worse).

### Limits

Compaction fact retention (`Compaction facts kept`) is an identifier-overlap floor check, not a test of understanding:
a summary can list every path and ticket id and still misstate the plan. It catches truncated, generic, or hallucinated
summaries.

### Output tables

1. **Case Table**:
   - `Case`: Request ID (e.g. `R001_main_e0_t000`).
   - `Stream`: Session stream (`main/e0`, subagent ID, or `main/c0` for compaction).
   - `TTFT`: Time to first token (client wall-clock).
   - `Time`: Total request latency.
   - `In` / `Out`: Prompt tokens and generated output tokens.
   - `C%`: Prompt cache hit percentage (`cached_tokens / prompt_tokens`).
   - `Decode`: Generation speed in tokens/second (server reported if available, else client clock).
   - `Prefill`: Prompt processing speed in tokens/second.
   - `Verdict`: `PASS`, `WARN`, `FAIL`, or `SKIP`.
   - `Reason / Preview`: Failure/warning details or a preview snippet of the generation.
2. **Metrics Table**:
   - Wall time, median (p50) and 90th percentile (p90) for TTFT, time to first answer (`Time to first answer p50 / p90`,
     shown when reasoning shifts the first visible text or tool call past TTFT) and total latency, total
     prompt/output/cached tokens, cache hit rate (`cached ÷ prompt`) and cache efficiency (`cached ÷ cacheable`, clamped
     at 100% per request), `Output vs recorded` (`Σ output ÷ Σ recorded_output_tokens` across requests where both exist,
     shown from 5+ requests; a relative yardstick between runs rather than a target, since the recording was made by one
     model at temperature 0.6 with thinking on), `Reasoning share of output` (`Σ reasoning ÷ Σ output`, or estimated
     from `reasoning_chars / 3.5` marked `~`), `Reasoning tokens per request p50 / p90`, `Answers cut by thinking`
     (omitted when no reasoning is present), `Compaction facts kept` (`K/N (pct%)`, shown when a run includes a
     compaction), end-to-end client tok/s, stream smoothness
     (`Chunk gap p50 / p99 (median over requests)`, `Longest gap`, `Requests with a gap over 1 s`, plus an
     informational note under Metrics listing requests whose longest gap exceeds `max(5 s, 50 × p50 gap)`), server
     native decode and prefill speeds, plus `Edits that match seen text %` and `Paths known %` (`k/n`) with a footnote
     giving the recorded session's own rate as the yardstick (for example `recorded: 97% (140/145)`). An informational
     `long answers:` note under Metrics lists up to 5 requests over 5× recorded output and 2,000 tokens. The paths row
     counts unverified paths (paths not seen in history), and a correct guess can lower it without raising a `WARN`.
   - *Chunk gaps*: measured per SSE token-bearing chunk (not per token, since servers batch tokens per chunk),
     client-observed (including network and JSON parsing), so they are comparable between runs from the same client
     machine; keepalives and unchanged progress heartbeats are excluded, and old states without gap data omit the gap
     rows.
3. **By Context Breakdown Table**:
   - Aggregates cases in 32k token context bands (`0-32k`, `32-64k`, `64-96k`, etc.; k = 1024). Shows verdict counts,
     agreement rates (`Same tools %`, `In line %`, and `On target`, or with `--reference`: `Same targets %`,
     `Same calls %`, and `Same step %` when `--match step`), `Edit no-match` when any edit missed seen text, `Ctx ok %`,
     `Reasoning share` (when reasoning is present), decode and prefill speeds, with `pct% (lo-hi) · k/n` share cells and
     main-agent AME depth trend tests below the table.
4. **Performance Tables**:
   - **Prefill by append size**: breaks down prefill performance by newly appended (uncached) tokens: `< 1k`, `1-5k`,
     `>= 5k`.
   - **Cache efficiency**: counts cache misses (`expected >= 4096` and `cached < 0.5 * expected`, also marked `!` in
     the `C%` column), lists missed cases with what ran just before (`after main`, `after subagent ...`,
     `after compaction`), and splits same-stream vs cross-stream efficiency when subagents are interleaved (shows
     `–` when a server reports no cache counts).
5. **Anomalies by kind Table** (runs with more than five `WARN` or `FAIL` requests):
   - One row per reason code (`Anomaly kinds` above): label, verdict, request count, share of the requests that ran
     (`<1%` under one percent), the context band and stream group columns an anomaly falls in, the first case that
     showed it (its case number), and `Base` / `Δ` against the `--compare-state` baseline. Below it, the recurring
     individual problems (a `schema` note's separate problems, the kind of difference behind a `ref_diff` note). The
     anomaly list after it keeps every `FAIL` and the first three
     requests of each `WARN` kind, unless `--all-anomalies` is given.

---

## Comparing runs

Saved benchmark runs can be compared without contacting a server using `--state` and `--compare-state`.

```bash
# Compare a test run against a saved baseline run
python3 replay_bench.py --state states/run_candidate.jsonl --compare-state states/run_baseline.jsonl

# Compare a live run against a saved baseline run (the shipped samples used --temperature 0.6)
python3 replay_bench.py --endpoint http://localhost:8080/v1 --temperature 0.6 --compare-state states/run_baseline.jsonl
```

### How comparison works

- **File resolution**: A path passed to `--state`, `--compare-state` or `--reference` is used as given; a name is
  looked up in the states folder, `./states` (when it differs), `fixtures/refs/` and `fixtures/samples/`.
- **Baseline matching**: The baseline state must match the candidate run's suite and fixture SHA-256 digest.
- **Common cases**: Comparison evaluates the intersection of cases present in both files.
- **Delta columns**:
  - `ΔTime`: Percentage difference in request duration (`+` red/slower, `-` green/faster).
  - `ΔDecode`: Percentage difference in generation speed (`+` green/faster, `-` red/slower).
  - `ΔPrefill`: Percentage difference in prompt prefill speed.
  - `Base`: Baseline action: `=` when the first action matches the baseline; otherwise shows a verdict glyph and the baseline's action (e.g. `✅ todo`, `⚠️ bash`).
- **Summary delta rows**: The case table, Metrics table, and context breakdown tables display a `Δ` row or column comparing the candidate to the baseline.

---

## Leaderboard

Compare many saved runs side by side without a server:

```bash
# All runs in the states folder
python3 replay_bench.py --leaderboard

# Shipped samples and references, ranked against the Q8_K_XL greedy reference
python3 replay_bench.py --leaderboard fixtures/samples fixtures/refs \
    --reference UD-Q8_K_XL_coding-large_t0_20261110-101551.jsonl --match targets
```

Each argument resolves as a file path, directory, glob, or substring in the states folder, `./states`,
`fixtures/refs/`, and `fixtures/samples/` (with no names, every state in the states folder is loaded). Comparable runs
(same suite, fixture SHA-256, and selection) share a table headed by the selection and request count; runs that differ
in temperature or thinking stay in the same table with a note that agreement figures across sampling settings are not
comparable.

- `--sort quality|decode|prefill|ttft|date|model`: sort order (`quality` default: `FAIL %` ascending, main agreement
  share descending, decode speed descending). Under `quality`, runs whose 95% Wilson intervals on `FAIL %` and the main
  agreement share overlap the first run in their tie block are ranked as tied (`=`), or by exact McNemar (`p >= 0.05`)
  under `--common`.
- `--latest`: keep only the newest run per `(model, server, sampling, note)`.
- `--common`: restrict every run in each group to their shared request IDs.
- `--reference FILE --match RULE`: judge every matching-fixture group against `FILE`, adding `Targets %` and `Calls %`
  (plus `Step %` when `--match step`). When the reference run itself is in a group, it is marked `ref` and excluded from
  ranking and ties.
- `--by-band [--metric decode|prefill|ttft|targets|calls|fail]`: add a main-agent runs-by-context-band table per group
  (`decode` default).
- `--report-format tui|markdown|json`: supports terminal tables (dropping rightmost/secondary columns to fit narrow
  terminals), markdown, and JSON (`runs[].summary` objects grouped under `groups[]`).

---

## Comparing quants against one reference

By default an answer is judged against the recorded session and the accepted first steps of the reference models. To
measure how far a quant moves from its own model (like KLD against the full-precision weights), judge every answer
against one other run instead: `--reference FILE`. The run, a saved run (`--state`) and the `--compare-state` baseline
can all be judged against it. The reference must be a run of the same suite and fixture.

Use temperature 0 for the reference and for every run you compare with it. omp's recorded requests set
`enable_thinking: true`, so `--reasoning-effort none` alone does not turn thinking off on Splash; use `--thinking off`
(it sets `chat_template_kwargs.enable_thinking`, default: as recorded):

```bash
# 1. The reference: the highest quant, greedy
python3 replay_bench.py --model exact:unsloth/Qwen3.8-27B-GGUF:UD-Q8_K_XL --temperature 0

# 2. Each quant, greedy, judged against the reference
python3 replay_bench.py --model exact:mlx-community/Qwen3.8-27B-4bit --temperature 0 \
    --reference states/<reference run>.jsonl --match targets

# 3. Two quants side by side, both judged against the reference (no server needed)
python3 replay_bench.py --state quant_a.jsonl --compare-state quant_b.jsonl \
    --reference reference.jsonl --match targets
```

`--match` says what counts as the same answer at a request:

- `step` (default): the same kind of first action (`look`, `change`, `wait`, `delegate`, `plan`, text).
- `targets`: the same tools in the same order, each on the same target: the file of `read`/`write`/`edit` (a `:N-M`
  line range and whitespace ignored), the set of programs a `bash` command runs (the first word of each segment split on
  `;`, `&&`, `||`, `|`), the `path` of `grep`/`find`/`glob`/`ls` (without one, the tool name alone), the tool name alone
  for any other tool. Wording of the arguments does not matter, so this is the level that ranks quants at temperature 0,
  where one flipped token changes the thinking and the arguments. Text answers compare as under `calls`.
- `calls`: the same tool calls in the same order with the same arguments (key order and JSON whitespace do not
  matter, the free-text intent argument `i` is ignored); a text answer must be the same text after whitespace is
  normalised.
- `exact`: like `calls`, with the intent argument and the exact text. Reasoning text is never compared, and is
  stored only when `--save-reasoning` is passed.

A match is PASS; anything else is WARN and names the first difference (`call 2 bash: command differs`,
`call 2 read: other file (a.cs vs b.cs)`, `call 1 bash: other programs (grep, ls vs cat)`, `3 calls vs 2`, `text differs`). Broken answers stay FAIL (empty, cut at the cap, invalid tool call, loops), and a
request the reference has no answer to (it failed, was skipped or is missing) keeps its normal verdict, marked
`(no reference answer)`. Compactions keep their normal grading. The stored verdicts of a run are not changed: the
reference is a view, and the state header records its file, sha256 and `--match`.

Under the summary line a `vs reference` line gives the per-turn agreement, and the same numbers are rows of Metrics
(with the baseline and the change when `--compare-state` is used): same first step, same tools (the ordered tool
names), same targets, same calls, same text (turns where the reference answered in text), args similarity (1.00 =
identical, over turns whose tools match; "same targets" is computed for every `--match`), output tokens as a ratio of
the reference's, broken calls and loops. Two heading rows, `Same calls by first tool` and `Same targets by first tool`,
expand into indented per-tool sub-rows (top 5 by turn count, the rest folded into `other`) showing `k/n (pct%)` and,
with `--compare-state`, McNemar significance. `By context` breaks down `Same targets %` and `Same calls %` (plus
`Same step %` when `--match step`) across 32k context bands with 95% Wilson intervals and tests whether each agreement
share trends with depth (and whether the trend differs from the baseline under `--compare-state`).

Above temperature 0 sampling noise dominates: on the shipped 58-request `large` pairs, `Q8_0` at temperature 0.6
(`llama.cpp b12117`, two runs with different speculative decoders — run notes `MTP` and `DFlash2`, so this floor mixes
sampling noise with any decoder effect) agrees with itself on 88% (`77-94%`) of first steps, 48% (`36-61%`) of tool
lists, 28% (`18-40%`) of targets, and 14% (`7-25%`) of full calls (only 8/58 turns agree on calls). At temperature 0,
both shipped `UD-Q8_K_XL` pairs (with thinking and with `--thinking off`) are 100% (`94-100%`) identical across all
58 turns at every level. `--match targets`, `calls`, and `exact` therefore warn when the run or the reference was not
sent at temperature 0.

To measure self-agreement from repeated runs of a configuration and normalize `--reference` reports against it:

```bash
python3 replay_bench.py --temperature 0.6 --seed 1 --repeat 3 --state-file run.jsonl
python3 tools/noise_floor.py --write states/floor.json run_r1.jsonl run_r2.jsonl run_r3.jsonl
python3 replay_bench.py --state quant.jsonl --reference ref.jsonl --match targets \
    --noise-floor states/floor.json
```

`--repeat N` runs the selection `N` times per model into separate state files (`..._r1`, `..._r2`, ...; with
`--state-file run.jsonl`: `run_r1.jsonl`, `run_r2.jsonl`, ...), warming up once per model. With `--seed S`, pass `i`
sends `seed = S + i - 1` so passes differ while the set stays reproducible (sent as `seed`; servers that ignore it give
unseeded sampling). To check whether the server honours `seed`, run the same
`--seed S --repeat N --state-file run.jsonl` command again with another `--state-file` (e.g. `other.jsonl`) and compare
matching passes with `--state run_r1.jsonl --compare-state other_r1.jsonl`; a server ignoring `seed` shows differences
at temperature > 0.
Passes after the first start with the server's cache warm from the previous pass, which is marked in the header
(`cache_warm_start: true`) and noted in the report so the first request's `C%` and prefill are not read as cold
figures. At the end, a repeat summary prints per-pass `P/W/F` and agreement shares plus pairwise agreement across
passes on `step`, `tools`, `targets`, and `calls`, and when `--temperature 0` (`N >= 2`), prints
`deterministic: yes (N/N identical calls)` or `deterministic: no (K/N; first difference at ...)`.

`--noise-floor FILE` adds the share of the self-agreement floor next to each level (`step`, `tools`, `targets`, `calls`)
in `vs reference` and Metrics, and inserts a `Same calls on stable turns %` row restricted to turns where every repeat
of the reference configuration produced the same calls. A share of the floor above 100% reflects sampling noise at small
`n`, or a floor measured on a different configuration (which emits a warning).

---

## Testing a model's own compaction

The replay suites are teacher-forced: every request goes out with the recorded history, so the turns after a
compaction run on the summary the *previous* model wrote. `--own-compaction` changes that one thing. After the
compaction request is answered and graded, the requests whose prompt carried the recorded summary are built with
**the model's own summary** in its place, inside the same frame omp put it in. Everything before the compaction, and
every subagent stream, is still the recorded history.

```
replay_bench.py --endpoint http://localhost:8080/v1 --preset compaction --own-compaction
replay_bench.py --state run_owncomp.jsonl --compare-state run.jsonl
```

The mode needs a selection that reaches a compaction and has requests after it (so `--preset compaction`, `main` or
`full`), and it is refused for the case suites, with `--state` and with `--leaderboard`. `--dry-run` checks the
selection without sending anything.

Where the recorded summary sits is found once at run start: its text has to appear verbatim between omp's
`<summary>` or `<handoff>` frame tags in the fixture's message pool. If it does not, the run stops and says exactly
what it searched for — inserting the model's summary into a guessed span would report the model carrying on from
history it never had. The fixture is never modified: the replacement lives in an overlay the request builder
consults, so the same fixture can be replayed teacher-forced straight afterwards, and `--resume` and `--state` build
the same bodies again from the summary the state file already holds. A prompt that now fits (or no longer fits,
because the model wrote a longer summary) is judged against the same context limit, adjusted by that length
difference.

If the compaction itself FAILs, or was skipped before it could be sent (its prompt did not fit the server's context
window), the turns after it are `SKIPped` naming what happened to it: continuing them on the recorded summary would
show a session the model could not have had. The run says so at the line where the compaction was refused and in the
report's own block; a compaction skipped before it was sent names the size of its prompt and the server's context, so
the reason the mode did not run is on the page, not something to work backwards from a row of zeros.

Every request whose prompt would have carried the model's summary is marked `own_summary: true`, the ones a halt or a
context skip kept back included; their verdict is `SKIP`, and the reason says which. They are reported apart, under
`### Own compaction`, with their own counts line. The count says how many of them were really sent: the ones a halt or
a context skip kept back are named under it, not counted, and when none of them ran the count line names what stopped
the mode and the block against the teacher-forced twin says the mode did not run instead of showing a table that came
out even. Their prompt counts are the fixture's exact count plus an estimate of the summary that replaced the
recorded one, and a skip caused by that sum is marked `~` for the same reason.

> **This is the only non-teacher-forced mode, and it is the only one whose numbers are not comparable across
> models.** After the compaction the model is working from a context no other model saw, so a run's own figures
> (and its difference against another model's own-compaction run) say nothing on their own. Read them only as the
> paired difference against **the same model's normal run over the same selection**:

```
replay_bench.py --state run_owncomp.jsonl --compare-state run.jsonl
```

That report pairs the turns both runs have and shows what the model lost or gained by working from its own summary:
in line with the reference models, FAILs, and the reference-free rates (edits that match seen text, paths known)
which surface the paths a bad summary invented.

Such a run is never a reference for another one, either: `tools/add_ref.py` refuses to add it to `fixtures/refs/` and
`tools/build_checks.py` skips one it finds there, because the accepted steps it would contribute are answers to a
history only it had.

---

## Load mode

`--parallel N` (with `N >= 2`, replay suites only) runs up to `N` streams concurrently to measure how a server handles
concurrent load: batching throughput, slot contention, and cache eviction between slots. **It is not the default**;
sequential runs remain the basis for model comparison.

Two stream sources are available via `--parallel-streams`:

- `recorded` (default when the selection has subagents): replays the fixture's main and subagent streams concurrently,
  starting each stream once the request before its first entry in recorded order has completed. Within each stream,
  requests stay strictly ordered so prefix caches remain valid.
- `clone` (default when there are no subagents): runs `N` copies of the main stream, each given a distinct first-line
  marker in the system prompt so they do not share a cache prefix. Because this alters the prompt by a few tokens,
  quality figures of clone runs are not comparable with normal runs.

```
replay_bench.py --endpoint http://localhost:8080/v1 --preset full --parallel 3
replay_bench.py --endpoint http://localhost:8080/v1 --suite judge --parallel 3 --parallel-streams clone
```

A parallel run adds a `### Load` section to the report with wall time vs sequential sum (speedup), aggregate output and
new-prompt throughput, a contention curve (decode tok/s p50, TTFT p50, and cache hit rate by in-flight count), and
HTTP 429/503 load errors and retries. Comparing a parallel state against a sequential one with `--compare-state` is
allowed with a note that per-request speeds reflect concurrent load. Parallel runs are excluded from `build_checks.py`
references and `add_ref.py` refuses them without `--sample`.

---

## Using it in CI

`--gate RULE` (repeatable, comma-separated) evaluates a run against its rules and prints a gate block, then exits with
code 3 when any rule is violated. A live run can be gated against a saved baseline of a good run:

```bash
# One live run against the server under test, gated against the saved baseline
python3 replay_bench.py --endpoint http://localhost:8080/v1 --preset quickstart --compare-state baseline.jsonl \
    --gate decode_tps>=-5% --gate fail<=0

# A saved run, gated against a baseline of a good run
python3 replay_bench.py --state states/cand.jsonl --compare-state states/base.jsonl --gate decode_tps>=-5%
```

The GitHub Actions snippet that starts a server, runs the quickstart preset against it, and fails the job on exit 3:

```yaml
- uses: actions/checkout@v4
# Start the inference server under test, e.g. an LM Studio or Ollama action or a service container
- run: |
    python3 replay_bench.py --endpoint http://localhost:8080/v1 --preset quickstart --compare-state baseline.jsonl \
        --gate decode_tps>=-5% --gate fail<=0
  # exit 3 when a --gate rule fails
```

Rules are `metric OP value`. Counts (`fail<=0`, `warn<=5`, `skip<=0`) compare the run's verdicts, shares
(`pass_pct>=95`, `same_tools_pct>=40`, `in_line_pct>=95`, ...) the run's summary, and speed/cache figures
(`decode_tps>=30`, `prefill_tps>=100`, `ttft_p50<=15`, `cache_pct>=90`, `cache_efficiency_pct>=95`) the run's absolute
figures. Against a baseline a rule reads a change instead: `fail<=+0` counts FAILs, `pass_pct>=-2pt` and
`cache_efficiency_pct>=-2pt` percentage points, and `decode_tps>=-5%`, `prefill_tps>=-5%`, `ttft_p50<=+10%`,
`wall<=+10%` percent, so a rule and the Metrics table's Δ column read the same numbers. A relative change needs
`--compare-state`; an agreement share
(`same_targets_pct>=80`, `same_calls_pct>=60`) needs `--reference`. A rule ending in `?` skips when the metric has no
value, and the `!` suffix on a relative speed rule fails only when the change is significant. The block prints at the
end of the run, after the tables and the run's final output (stdout in `tui`, stderr in `markdown`, `json` and
`chat`), one block per model with several models, and names the violated rules:

```
gate: 4 rules, 1 failed
    ok    fail<=0            0
    ok    ttft_p50<=+10%     +3.1%
    FAIL  decode_tps>=-5%    -12.4% (34.5 → 30.2)
    ok    prefill_tps>=-5%!  -8.0% (not significant)
```

Exit codes: 0 done, 2 usage or input error, 1 unexpected error, 3 when a `--gate` rule fails, or `--list` found no
model.

## Report formats

The output format is controlled with `--report-format`:

### `tui` (default)
Interactive terminal table with color badges, progress display, and box-drawing borders:
```text
Agent replay · suite coding (58 requests) · Splash 1.6.0-m1 · MacBook Pro M2 Max 64GB · ctx 256k

unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M · localhost:8080
┌────────────────────┬─────────┬────────┬────────┬────────────┬───────────┬──────┬────────┬─────────┬─────────┬──────────────────────────────────────────────────────────────┐
│ Case               │ Stream  │   TTFT │   Time │         In │       Out │   C% │ Decode │ Prefill │ Verdict │ Reason / Preview                                             │
├────────────────────┼─────────┼────────┼────────┼────────────┼───────────┼──────┼────────┼─────────┼─────────┼──────────────────────────────────────────────────────────────┤
│ R001_main_e0_t000  │ main/e0 │  1m22s │  1m25s │     18,107 │       165 │   0% │   57.4 │   221.3 │ ✅ PASS │ call bash, bash                                              │
│ R002_main_e0_t001  │ main/e0 │  3.33s │  4.42s │     18,686 │        68 │  97% │   61.8 │   182.4 │ ✅ PASS │ call read                                                    │
│ R003_main_e0_t002  │ main/e0 │  16.7s │  26.8s │     21,901 │       417 │  85% │   41.1 │   194.8 │ ✅ PASS │ call todo, bash                                              │
│ R004_main_e0_t003  │ main/e0 │  3.78s │  12.0s │     22,531 │       321 │  97% │   39.1 │   171.0 │ ✅ PASS │ src is unchanged since 'e8a3b6714'. While traces run, readi… │
│ R005_main_e0_t004  │ main/e0 │  7.20s │  15.8s │     23,733 │       361 │  95% │   42.0 │   172.4 │ ✅ PASS │ call bash                                                    │
│ …                  │         │        │        │            │           │      │        │         │         │ …                                                            │
```

### `markdown`
Clean GitHub Flavored Markdown (pipes directly to a file via `> report.md` or renders via `mdcat`/`glow` in terminal):
```markdown
# Agent replay — suite coding

## Run

| Field     | Value                                       |
|-----------|---------------------------------------------|
| Server    | Splash 1.6.0-m1                             |
| Device    | MacBook Pro M2 Max 64GB                     |
| Endpoint  | localhost:8080                              |
| Model     | `unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M`        |
| Context   | 262,144 tokens (256k)                       |
| Suite     | coding, 58 requests                         |
| Selection | max context 128k, no subagents              |
| Sampling  | temperature 0.6, reasoning effort none sent |


## unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M

### Results

56 PASS · 2 WARN · 0 FAIL · 0 SKIP · same tools as recorded 43% · in line with reference models 57/58 (98%)

| Case                  | Stream    |  TTFT |     Time |        In |      Out |   C% | Decode | Prefill | Verdict    | Reason / Preview                                         |
|-----------------------|-----------|------:|---------:|----------:|---------:|-----:|-------:|--------:|------------|----------------------------------------------------------|
| **R001_main_e0_t000** | `main/e0` | 1m22s |  *1m25s* |    18,107 |    *165* |   0% |   57.4 |   221.3 | ✅ PASS    | call `bash`, `bash`                                     |
| **R002_main_e0_t001** | `main/e0` | 3.33s |  *4.42s* |    18,686 |     *68* |  97% |   61.8 |   182.4 | ✅ PASS    | call `read`                                              |
| **R003_main_e0_t002** | `main/e0` | 16.7s |  *26.8s* |    21,901 |    *417* |  85% |   41.1 |   194.8 | ✅ PASS    | call `todo`, `bash`                                     |
| **R004_main_e0_t003** | `main/e0` | 3.78s |  *12.0s* |    22,531 |    *321* |  97% |   39.1 |   171.0 | ✅ PASS    | *src is unchanged since 'e8a3b6714'. Whi…*               |
| **R005_main_e0_t004** | `main/e0` | 7.20s |  *15.8s* |    23,733 |    *361* |  95% |   42.0 |   172.4 | ✅ PASS    | call `bash`                                              |
```

### `json` and CSV export
`--report-format json` emits a single structured JSON document (`format: 1`) on stdout (`> report.json`), sending
discovery and live per-case progress to stderr. It works for live runs, `--state`, `--compare-state`, `--reference`,
and `--dry-run`, using the same helpers that feed the tables without including answer text or tool-call arguments. See
[`docs/report-json.md`](docs/report-json.md) for the schema.

`--export-cases FILE.csv` writes per-request metrics as a UTF-8 CSV (with `model` and `state_file` columns so multiple
files concatenate), overwriting any existing file. It works with both `--state` and live runs.

### `html`
`--report-format html` emits one self-contained HTML5 report on stdout (`> report.html`), with inline CSS, inline SVG
charts (verdict strip, decode/prefill/TTFT vs context, agreement by context band, cache hit share), and light/dark
theme support — no external libraries, fonts, or network requests. `--html FILE` writes the same HTML report to `FILE`
alongside any other `--report-format` (works for live runs, `--state`, `--compare-state`, `--reference`, and multiple
models). An HTML report carries the same header fields as the state file and omits answer text and tool-call arguments.

![Self-contained HTML report](docs/images/html-report.png)

### `chat`
Full conversational transcript formatted like a live agent UI, showing tool calls, inputs, diffs, and timing stats:
```text
Agent replay · suite coding (58 requests) · Splash 1.6.0-m1 · MacBook Pro M2 Max 64GB · ctx 256k

unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M · localhost:8080

── main/e0 · main agent ────────────────────────────────────────────────────────────────────────────────────────────────

 ❯ [IMPORTANT: User invoked the "f428-implement" skill; follow its instructions. Full skill below.]
   
   You are implementing ONE task of feature F-428 on LetUsCook.
   
   ## 0. The gate on starting — check this before anything else
   
   ```bash
   ./.venv/bin/python3 tools/f428.py show <ID>
   … (223 more lines)

╭──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╮
│ $ ./.venv/bin/python3 tools/f428.py show P12.13                                                                      │
╰──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╯
  recorded: bash: ./.venv/bin/python3 tools/f428.py show P12.13; ls -l Resources/features/f-428/briefs/P12.13.md

╭──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╮
│ $ ls -l Resources/features/f-428/briefs/P12.13.md                                                                    │
╰──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╯
  recorded: (no call)

 2026-11-07 22:24:30    Δ 1m24s     18K     165           81.8s     1.9/s   PASS  R001_main_e0_t000

  Read Resources/features/f-428/briefs/P12.13.md  · Reading P12.13 brief
  → # Brief — P12.13 · Auto-wrong census (C# CLI): relation and site of every auto-wrong debug/batch li… (171 lines)
```

Both chat formats use plain Unicode by default. On a color terminal with a [Nerd Font](https://www.nerdfonts.com/), `--icons` (or `REPLAY_BENCH_NERD_FONT=1`) replaces label words with icons; a terminal cannot tell whether its font has them, so they are opt-in. `--no-nerd-font` forces them off.

### `chat-compact`
Compact summary transcript collapsing consecutive tool invocations:
```text
Agent replay · suite coding (58 requests) · Splash 1.6.0-m1 · MacBook Pro M2 Max 64GB · ctx 256k

unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M · localhost:8080

── main/e0 · main agent ────────────────────────────────────────────────────────────────────────────────────────────────

  [IMPORTANT: User invoked the "f428-implement" skill; follow its instructions. Full skill below.]
  
  You are implementing ONE task of feature F-428 on LetUsCook.
  
  ## 0. The gate on starting — check this before anything else
  
  ```bash
  ./.venv/bin/python3 tools/f428.py show <ID>
  … (223 more lines)

● Updated todo list, ran 3 shell commands, read 1 file

● src is unchanged since e8a3b6714. While traces run, reading the P12.7 report and the production helpers the brief
  names.

  ⎿ Ran 4 shell commands, read 1 file

● Census confirmed: 57 auto-wrong debug lines, 44 window/compound+other rows for --pairs. Loading the CLI skill, then
  reading the production helpers.

  ⎿ Read 5 files, ran 4 shell commands, searched 1 time

  ⚠ R013_main_e0_t012 WARN: schema: bash unknown key 'description' (omp drops it)
```

### Comparison output
Side-by-side table with relative deltas against a baseline run (here a state from `fixtures/refs/` against one from `fixtures/samples/`, captured with `NO_COLOR=1 COLUMNS=150`; wider terminals add the In, Out and C% columns). Excerpt:
```text
Agent replay · suite coding (58 requests) · llama.cpp b12117 · MTP · MacBook Pro M2 Max 64GB · ctx 256k

unsloth/Qwen3.8-27B-GGUF:Q8_0 · localhost:8080
compared with: Splash 1.6.0-m1 · unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M (splash-1.6.0-m1_MBP-M2Max-64GB_unsloth-Qwen3.8-27B-GGUF-UD-Q4_K_M_coding-large_t0.6_20261107-222306.jsonl, 58 common requests)
┌────────────────────┬─────────┬──────────┬──────────┬──────────┬──────────┬─────────┬──────────┬───────────┬─────────┬─────────────┬──────────────┐
│ Case               │ Stream  │     TTFT │     Time │   Decode │  Prefill │   ΔTime │  ΔDecode │  ΔPrefill │ Verdict │ Base        │ Reason       │
├────────────────────┼─────────┼──────────┼──────────┼──────────┼──────────┼─────────┼──────────┼───────────┼─────────┼─────────────┼──────────────┤
│ R001_main_e0_t000  │ main/e0 │    1m43s │    1m52s │     26.9 │    176.6 │  +31.9% │   -53.2% │    -20.2% │ ✅ PASS │ =           │ call bash,…  │
│ R002_main_e0_t001  │ main/e0 │    4.32s │    6.84s │     27.8 │    145.7 │  +54.8% │   -55.0% │    -20.1% │ ✅ PASS │ =           │ call read    │
│ R003_main_e0_t002  │ main/e0 │    21.4s │    49.1s │     22.3 │    152.9 │  +83.2% │   -45.7% │    -21.5% │ ⚠️ WARN │ ⚠ todo      │ off pattern… │
│ …                  │         │          │          │          │          │         │          │           │         │             │              │
├────────────────────┼─────────┼──────────┼──────────┼──────────┼──────────┼─────────┼──────────┼───────────┼─────────┼─────────────┼──────────────┤
│ Baseline           │         │   16m19s │   52m16s │     34.5 │    120.3 │         │          │           │ 55/3/0  │             │ Splash 1.6.… │
│ This run           │         │   21m18s │    1h35m │     15.4 │     93.9 │         │          │           │ 56/2/0  │             │              │
│ Δ                  │         │   +30.6% │   +82.0% │   -55.5% │   -21.9% │         │          │           │         │             │              │
└────────────────────┴─────────┴──────────┴──────────┴──────────┴──────────┴─────────┴──────────┴───────────┴─────────┴─────────────┴──────────────┘

56 PASS · 2 WARN · 0 FAIL · 0 SKIP · same tools as recorded 50% · in line with reference models 56/58 (97%)

▸ Metrics

┌─────────────────────────────────────┬──────────────────────────────────┬────────────────────┬──────────────────────┐
│ Metric                              │ Splash 1.6.0-m1 · unsloth/Qwen3… │           This run │                    Δ │
├─────────────────────────────────────┼──────────────────────────────────┼────────────────────┼──────────────────────┤
│ Requests                            │                               58 │                 58 │                      │
│ P/W/F                               │                           55/3/0 │             56/2/0 │                      │
│ PASS %                              │                      95% (86-98) │        97% (88-99) │              +1.7 pt │
│ Not FAIL %                          │                    100% (94-100) │      100% (94-100) │              +0.0 pt │
│ Same tools as recorded %            │                      43% (31-56) │        50% (38-62) │              +6.9 pt │
│ In line %                           │                      97% (88-99) │        97% (88-99) │              +0.0 pt │
│ Wall time (sum of requests)         │                           52m16s │              1h35m │  +82.0%* (+43..+134) │
│ TTFT p50 / p90                      │                    10.8s / 35.1s │      14.4s / 46.2s │   +33.1%* (+15..+35) │
│ Request time p50 / p90              │                    30.8s / 2m01s │      1m04s / 4m01s │ +106.3%* (+39..+157) │
│ Prompt tokens                       │                        4,323,252 │          4,325,456 │                +0.1% │
│ Cache hit (cached ÷ prompt)         │                            97.0% │              97.1% │              +0.0 pt │
│ Output tokens                       │                           67,855 │             64,897 │                -4.4% │
│ Output per request                  │                            1,170 │              1,119 │                -4.4% │
│ Decode tok/s (client)               │                             31.5 │               14.7 │   -53.4%* (-56..-50) │
│ End-to-end tok/s                    │                             21.6 │               11.4 │   -47.5%* (-52..-42) │
│ Native decode tok/s p25 / p50 / p75 │               28.8 / 34.5 / 40.4 │ 14.0 / 15.4 / 18.1 │   -55.5%* (-59..-50) │
│ Native prefill tok/s p50            │                              120 │                 94 │   -21.9%* (-26..-16) │
│ Draft acceptance                    │                            44.2% │                  – │                    – │
└─────────────────────────────────────┴──────────────────────────────────┴────────────────────┴──────────────────────┘
Baseline: Splash 1.6.0-m1 · unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M.
Δ in color (*): significant at 95% (paired by request, 58 common requests); dim: within noise

… (the By context, Verdict changes, Anomalies and Prefill by append size tables follow)
```

---

## State files and resume

Runs are automatically persisted to JSONL state files in the states folder. Each line is appended, flushed, and `fsync`ed immediately after each case finishes.

Where that folder is: the checkout's `states/` when you run from a source checkout; when installed (pipx/pip),
`$XDG_DATA_HOME/replay-bench/states` (default `~/.local/share/replay-bench/states`, also on macOS) or
`%LOCALAPPDATA%\replay-bench\states` on Windows. `REPLAY_BENCH_STATES_DIR` overrides both. The folder is created with the
first run; `--help` and `--discover` show the active one, and the end-of-run `state:` line shows the file. Runs saved
by 0.1.0 under `./states` are still found by `--state NAME` from that directory.

### Naming convention

By default, files are named:
```text
states/<backend>-<version>[_<device>]_<model-slug>_<preset or suite>[@<fixture-slug>]
      [_t<temp>][_e-<effort>][_think-on|off][_s<seed>][_<run note>]_<timestamp>[_r<pass>].jsonl
```
Example:
`states/splash-1.6.0-m1_MBP-M2Max-64GB_qwen3.8-27b_coding-large_t0.6_20261108-161443.jsonl`

The `@<fixture-slug>` part is there only when the run was not on its suite's own fixture, so two fixtures' runs of
one model and preset never look like the same run (`..._coding-large@py-refactor-1_t0.6_...`); it never appears on a
run of `conv-3` or `judge`, so `--state <name>` finds the shipped runs as before.

### State file options

- `--state-file FILE`: Specify an explicit output path instead of the automatic path (`run_r1.jsonl`, `run_r2.jsonl`,
  ... with `--repeat N`).
- `--no-save-state`: Run without writing a state file.
- `--save-reasoning`: Store each request's reasoning text (including inline `<think>…</think>` blocks) in the state
  file; off by default. Shown dimmed (collapsed to the first and last 3 lines) above the answer in
  `--report-format chat`. `tools/add_ref.py` refuses state files with stored reasoning unless `--allow-reasoning` is
  given. Numeric `reasoning_repeat` stats are always computed and stored for long reasoning even without this flag.
- `--run-note TEXT`: Attach a custom note (1–60 chars, e.g. `MTP`, `DFlash2`, or `spec-v2`). Recorded in the state header, displayed in tables, and included in the filename.
- `--server-version VERSION`: Override detected server version string.

### Resuming interrupted runs

If a run is aborted (Ctrl+C, crash, or server timeout), it can be seamlessly resumed:
```bash
# Single-model run:
python3 replay_bench.py --resume states/interrupted_run.jsonl

# Multi-model run (the interrupt message prints this command):
python3 replay_bench.py --resume states/20260401_120000_run.json
```
- Cases that already completed with a valid grade are not re-sent.
- Re-executes any failed or uncompleted requests.
- Multi-model runs write a small run manifest (`<states>/<stamp>_run.json`, or `<stem>.manifest.json` next to
  `--state-file`) indexing each model's planned state file and status (`pending`, `running`, `done`, `interrupted`,
  `failed`). Resuming the manifest loads finished models without re-sending them, continues any interrupted model,
  runs pending models from scratch, skips targets no longer served with a warning, and prints the full cross-model
  comparison at the end. Resuming a single `.jsonl` state file from a multi-model run still works and prints a hint
  pointing to the manifest.
- All original run settings (suite, fixture, model, sampling) are preserved and verified. Presentation options
  (`--report-format`, `--export-cases`, `--no-mdcat`, `--all-anomalies`) may be adjusted freely.

---

## Supported servers

Any OpenAI-compatible `/v1/chat/completions` server works (vLLM and others without a page below run as "generic"). The
runner probes the server to recognise it and to read what it reports; an unknown server runs as "generic" with the
OpenAI `usage` block and client-side timing. One page per
server (detection, telemetry, flags, a quickstart report) is in [`docs/servers/`](docs/servers/README.md).

| Server | Page | Detected by | Prefill progress | Native timings |
|---|---|---|---|---|
| llama.cpp | [llamacpp.md](docs/servers/llamacpp.md) | `/props` | real (`return_progress`) | `timings` |
| Splash | [splash.md](docs/servers/splash.md) | `/status` | real (`return_progress`) | `timings`, `metrics` |
| Kapitsa | [kapitsa.md](docs/servers/kapitsa.md) | `/cluster` | real (request header) | `usage.kapitsa` |
| MTPLX | [mtplx.md](docs/servers/mtplx.md) | `/health` | real (polled snapshot) | `mtplx_stats` |
| Ollama | [ollama.md](docs/servers/ollama.md) | `/api/version` | estimate (`~`) | `timings`, cached tokens |
| LM Studio | [lmstudio.md](docs/servers/lmstudio.md) | `/api/v0/models` | estimate (`~`) | `stats` via `/api/v0` |
| OMLX | [omlx.md](docs/servers/omlx.md) | `owned_by`, `/admin/api/stats` | estimate (`~`) | `usage` timings, cached tokens |
| mlx-dspark | [mlx-dspark.md](docs/servers/mlx-dspark.md) | `Server` header, `/doctor` | estimate (`~`) | `x_mlx_dspark` |
| mlx_lm.server | [mlx_lm.md](docs/servers/mlx_lm.md) | weak: `Server: BaseHTTP`, `/health` | estimate (`~`) | client clock, real cache counts |

LM Studio chat requests go to `/api/v0/chat/completions`, the route that carries the `stats` object; `/v1` leaves it
out. When that route rejects the first request (HTTP 404, 400 or 405, or an empty answer) the benchmark switches to
`/v1/chat/completions` for the rest of the run, says so on stderr and records the route in the state file.

`REPLAY_BENCH_DEBUG=1` logs every request URL and the keys of the last stream chunk to stderr, for finding out why a
server shows no native speeds.

### Checking a server

```bash
python3 replay_bench.py --discover --endpoint http://localhost:8080/v1
python3 replay_bench.py --discover --endpoint http://localhost:8080/v1 --model Qwen3.8-27B
```

`--discover` (alias `--list`) sends no chat request. It prints the models the server serves (the ones `--model` and
`--first-model` select are ticked) and, for those, what the server reports: kind, version, build, device and whether
prefill progress is real per server, quant, context size, family and runner per model (Ollama and LM Studio only). Exit
code 0 when at least one model matched, 1 when none did, so it works in scripts.

`--model` is a case-insensitive substring; `--model exact:NAME` matches the whole id (`exact:Foo` selects `Foo` but not
`Foo:xxx`). The flag repeats.

### Authentication and TLS

- `--api-key KEY`: bearer token (or `$OPENAI_API_KEY`).
- `--ca-file FILE`: extra CA bundle for `https://` endpoints.
- `--insecure`: skip certificate verification.

---

## Sanity suite

`--suite sanity` (or `--preset sanity`) runs ten generic cases graded by validators only, with no judge model: a
conventional-commit line, routed JSON, one tool call, a tool conversation, a counting stop condition, two tool calls in
one turn, tool choice among three, a word problem, a code hidden in about 8k tokens of notes, and a Unicode echo.
`smoke` is the first four. `tools/mock_server.py` answers all ten correctly. A saved sanity or smoke state is regraded
with the current validators when shown again.

---

## Tool-call suite

`--suite toolcall` (or `--preset toolcall`) runs sixteen generic cases on the tool-call path only: the chat template,
the server's call parser, JSON escaping of code inside arguments, restraint, parallel and dependent calls, and tool
results. Validators grade them, with no judge model, and a failure names the argument and the character that was
wrong (`content differs at char 173: expected '\\' got newline`). `tools/mock_server.py` answers all sixteen correctly;
`--break escape`, `--break markup` or `--break extra-key` makes exactly one of them answer in a named wrong way, so the
failing verdicts are covered offline too.

| Case | Passes when |
|---|---|
| `TL01_WRITE_EXACT` | `write_file.content` equals the prompt's 40-line file (quotes, `\n` escapes, f-string, regex) |
| `TL02_WRITE_WIN_JSON` | the same, at a Windows path, with a JSON snippet whose quotes and backslashes stay escaped |
| `TL03_UNICODE_ARGS` | accents, CJK, emoji, a zero-width joiner and a skin-tone modifier come back identical |
| `TL04_LONG_ARGUMENT` | a 300-line file arrives complete in one argument, not cut |
| `TL05_NESTED_SCHEMA` | an array of objects with an enum, an integer and an optional null, with the asked values |
| `TL06_ENUM_BY_DESCRIPTION` | the enum member whose description fits the ask, not free text in its place |
| `TL07_INTEGER_FIELD` | "port 8080" arrives as a JSON number, not the string |
| `TL08_NO_INVENTED_KEYS` | a boolean and omitted optionals, with no invented keys (any extra key is a WARN) |
| `TL09_TOOL_CHOICE_24` | one of 24 similarly named tools, with the right status |
| `TL10_NO_TOOL_NEEDED` | no tool call, and the answer right |
| `TL11_THREE_PARALLEL` | exactly three calls in one turn, with the three asked arguments |
| `TL12_SEQUENTIAL_DEPENDENCY` | one call only: the second call needs the first result, so a guessed argument fails |
| `TL13_TOOL_RESULT_VALUE` | the value from the tool result is in the answer and the call is not repeated |
| `TL14_TOOL_ERROR_CORRECTION` | "file not found: did you mean b.py?" gives the corrected call, not a repeat |
| `TL15_LARGE_RESULT_ANSWER` | one line out of about 6k tokens of tool result is quoted, with no new call for it |
| `TL16_NO_MARKUP_LEAK` | the call comes through natively, with no `<tool_call>` markup in the content |

Temperature defaults to 0 as for `smoke`, and a saved toolcall state is regraded with the current validators when shown
again. The suite has only ever been run against the mock server: it wants one real run per engine to shake out
validator strictness, and `TL10_NO_TOOL_NEEDED` and `TL12_SEQUENTIAL_DEPENDENCY` are the likely over-strict ones.

---

## Depth suite

`--suite depth` (or `--preset depth`) answers two questions a replay can only answer indirectly — the replay
prefills are about 97% cache hits — with generated prompts and no fixture: **does the model still find things at
depth**, and **how fast is cold prefill**.

The 18 cases are one generated operations log at each of six nominal sizes (8k, 16k, 32k, 64k, 128k, 192k tokens),
with a handover code planted in a single line at 10%, 50% or 90% of the text, and a question that asks for that code
and nothing else. `--test DP_064K_P50` runs one case, as a depth run: a selection of only depth ids is this suite
without `--suite depth`. Temperature defaults to 0 as for the other case suites, `max_tokens` is capped at 64 and
`enable_thinking` is sent false, so time to first token measures the prefill. `--thinking on` sends `max_tokens`
4096 instead (a 64-token cap would cut every thinking model off) and its time to first token includes the thinking
phase; the header's `request.max_tokens` records the value sent.

**The sizes are nominal.** There is no tokenizer in the standard library, so a prompt is sized by characters at
3.2 characters per token, 10% under the nominal size, and the table reports the prompt tokens the server
actually sent back. The ratio is below the usual 3.5 because some tokenizers (Qwen) count one token per digit, so
the haystack's lines are mostly words and digits stay under 6% of the text. The size label in the report is nominal;
the token column is the truth. Depth runs made before this sizing, at 3.5 characters per token, sent longer prompts
and are not comparable size for size.

**Each case is a cold prefill on purpose.** Consecutive prompts share no prefix: every case opens with a different
sentence and is generated from a different seed, so the server's prefix cache cannot hide the prefill. If the server
does report a warm prefix — more than 10% of the prompt cached — the case is a WARN with a `warm_prefill` note,
`cache hit, not a cold prefill (cached N of M prompt tokens)` (a missed code stays a FAIL and carries the note too),
and the depth table marks that size's prefill with `!`: the number measures nothing. `--max-context` and the
server's own context window skip the sizes that do not fit, with a prompt + reserve rule: the reserve is 512 tokens
with thinking off (the 64-token answer plus tokenizer overshoot, since the prompt size is an estimate) and the
replay turn's 4096 with `--thinking on`. So `--max-context 32k` runs the 8k, 16k and 32k sizes with thinking off;
the 32k size fits only by the character estimate, and a tokenizer that counts more tokens than that makes a 32k
server reject it.

The time the suite needs at each size is not a number to write down: it is prompt tokens ÷ your prefill speed —
measure it on the machine you run it on, then compare the two answers against the recall columns.

| Size     | Found 10% | Found 50% | Found 90% | Prompt | TTFT p50 | Cold prefill tok/s | Cached TTFT p50 |
|----------|-----------|-----------|-----------|-------:|---------:|-------------------:|----------------:|
| **8k**   | ✓         | ✓         | ✓         |  7,362 |   0.61s |             12060 |         0.04s |
| **16k**  | ✓         | ✓         | ✓         | 14,729 |   1.18s |             12480 |         0.05s |
| **32k**  | ✓         | ✓         | ✗         | 29,461 |   2.46s |             11980 |         0.06s |
| **64k**  | ✓         | ✓         | ✗         | 58,926 |   5.05s |             11660 |         0.08s |
| **128k** | –         | –         | –         |      – |        – |                  – |               – |
| **192k** | –         | –         | –         |      – |        – |                  – |               – |

*sizes are nominal (the prompt is generated by character count, cases/depth.py); Prompt is what the server reported,*
*and a prefill marked ~ is the client clock, not the server's number.*

`✓` / `✗` say whether the code came back at each of the three needle positions (a cache-hit WARN still shows `✓`),
`–` is a SKIP. `Cached TTFT p50` appears only with
`--depth-warm`, which sends a second question about the same prompt right after each case (the `DW_` family): that
request is a full cache hit, so its time to first token is the floor the cold number above it is measured against.
Warm probes are never counted in the recall or prefill columns. With `--compare-state` the table gains the
baseline's prefill and the change per size.

Like the tool-call suite, `depth` has only ever been run against the mock server; the haystack style wants one real
run per engine to check that the needle is neither found trivially nor missed for formatting reasons.

---

## Fixtures, references and samples

- `fixtures/conv-3.json.gz`: the `coding` fixture, a 470-request coding-agent session (298 main-agent requests
  including the compaction, and two subagents with 72 and 100 requests). `fixtures/judge.json.gz` is the `judge` case.
- `fixtures/conv-3.checks.json`: expectations per turn (required compaction headings, subagent report patterns,
  accepted action categories). Built by `tools/build_checks.py` from the references.
- `fixtures/refs/` (10 runs, see [`fixtures/refs/README.txt`](fixtures/refs/README.txt)): the expected answers, runs of high-fidelity models (Qwen3.8-27B at
  UD-Q8_K_XL, Q8_0 and mlx 4bit, Qwen3.8-Flash-Next at GSQ-RCO and UD-IQ1_S, on llama.cpp and Splash; the UD-Q8_K_XL and
  Q8_0 `large` runs at temperature 0, with thinking and with `--thinking off`, are the yardstick for `--reference`). Steps are counted per distinct model, not per
  run.
- `fixtures/samples/` (34 runs): shipped runs to compare with, never used for grading. They include the quickstart run
  of every supported engine on an M2 Max 64GB with Qwen3.8-27B, larger runs of several models and quants, the
  temperature-0 `large` runs of the 4-bit Qwen3.8-27B quants (UD-Q4_K_M, Q4_0, mlx 4bit, GPTQ; with thinking and with
  `--thinking off`) to judge with `--reference`, and a second UD-Q8_K_XL run of each, identical to the reference.
- `docs/capture-traces.md`: how to capture a session and build a fixture (needs raw session sources).

A fixture is a file, but you rarely type its path. `--fixture` takes a name or a path: `--fixture judge` replays
`fixtures/judge.json.gz`, `--fixture conv-3` replays the coding fixture, and `--fixture /tmp/builds/scratch-1.json.gz`
replays a fixture you built. A name is a file in `fixtures/` without its suffix; a name that is not shipped and does not
look like a path is refused with the names that are shipped. `python3 replay_bench.py --list-fixtures` prints the
fixtures `fixtures/` holds — name, what it is, request count, biggest prompt, stream count, and the model the session
was recorded on — which is where a second fixture shows up the moment it is installed there.

A reference or a sample says which fixture it ran on with that fixture's sha256, so the same folders serve all
fixtures: `tools/build_checks.py` takes only the runs whose recorded sha256 matches the fixture it is rebuilding,
and needs two of them. A second fixture gets its own `fixtures/<name>.checks.json` once it has two reference runs
of its own; nothing about `conv-3` moves because of it.

A fixture's sidecar is matched by its content, not only by its name: the file named after the fixture is used when it
has no `fixture_sha256` or that digest is the fixture's; otherwise the first `fixtures/*.checks.json` whose
`fixture_sha256` equals the fixture's is used, so `cp fixtures/conv-3.json.gz /tmp/conv-3-copy.json.gz` grades with
the same expectations as the shipped fixture. When no sidecar fits, the run says so once on stderr —
`warning: <fixture>: no sidecar matches its sha256 (…); grading without expectations` — and stdout keeps only the
report. `judge` keeps its expectations in the fixture itself and the case suites have none, so neither ever says this.

```bash
# your run against the quickstart run of Splash with the GGUF model, no server needed for the sample
python3 replay_bench.py --state states/my_run.jsonl --compare-state coding-quickstart_t0.6_gguf
```

A name given to `--state`, `--compare-state` or `--reference` is a path, a file name or a unique substring of one,
searched in the states folder, `./states` (when it differs), `fixtures/refs/` and `fixtures/samples/`. An ambiguous
name lists the matches, an unknown one suggests the closest names.

A state records the fixture it ran on by name and sha256, never by path (paths are personal data). Shown again
with `--state`, that fixture is looked for in `fixtures/`, then in the state file's folder, then in the current
directory, and the run is regraded with the current grading and the transcript shown when one of them has that
sha256. A fixture you built is usually in none of them: give it on the command line,
`--state run.jsonl --fixture my/fixture.json.gz` (it applies to the `--compare-state` and `--reference` files too,
with `--state` or in a live run). Without it the run keeps its stored verdicts and one line says the fixture was
not found; a file of that name with another sha256 says it changed since the run, and a `--fixture` whose sha256 is
not the run's is refused, naming both digests.

### Tools

These need a git checkout (see "Before you start").

- `make triage` (`tools/triage_states.py`): what is new in `states/` since the last triage.
- `make add-ref FILE=states/run.jsonl` (`tools/add_ref.py`): scrubs host names, scans for personal data, copies the run
  into `fixtures/refs/` and rebuilds `conv-3.checks.json`.
- `make add-sample FILE=states/run.jsonl`: the same into `fixtures/samples/`, checks untouched.
- `tools/replay_divergence.py`: tool-choice divergence matrix across saved runs.
- `tools/noise_floor.py`: self-agreement noise floor across repeated runs of one configuration (`--write` feeds
  `--noise-floor`).
- `tools/mock_server.py`: mock servers (llama.cpp, MTPLX, Ollama, LM Studio, mlx-dspark, mlx_lm, generic) on 127.0.0.1 for tests.
- `tools/proxy.py`, `tools/capture_fixture.py`, `tools/omp_*.py`, `tools/redaction.py`, `tools/pii_patterns.py`: capture
  proxy and fixture build pipeline — a recorded omp session, or a proxy capture of any OpenAI-compatible agent
  (`tools/capture_fixture.py build --capture captures/dumps/TOPIC -o fixtures/NAME.json.gz`), see
  `docs/capture-traces.md`.

---

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md), [AGENTS.md](AGENTS.md) and [CHANGELOG.md](CHANGELOG.md).

```bash
make bootstrap    # .venv with ruff (needs network)
make test         # unit tests, offline
make integration  # the CLI against tools/mock_server.py on 127.0.0.1
make lint         # ruff
make smoke ENDPOINT=http://localhost:8080/v1   # smoke suite against a server
```

---

## License

MIT, see [LICENSE](LICENSE). The replay fixtures contain material derived from oh-my-pi (also MIT); see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
