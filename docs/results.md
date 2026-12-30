# Reading the results

### Verdicts

- **`PASS`**: The model produced a valid, well-formed response that advances the task without breaking tool schemas or
  task patterns.
- **`WARN`**: Recoverable issue or pattern anomaly that does not break execution:
  - *Schema warnings*: Missing required field, unknown key in a tool schema (which the agent framework drops or
    repairs), wrong parameter type.
  - *Off-pattern*: `off pattern: change (reference models: look)` when the model attempts to write or edit files
    before reading or investigating (where all reference models investigated).
  - *Early finish / stopped*: The model generated text where the agent framework expected continued tool calls, or a
    subagent concluded prematurely.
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
| `cold_probe` | probe was a cold prefill |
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
    step, or at least two distinct reference models did (Qwen3.8-27B, Qwen3.8-Flash-Next, Qwen4-35B-A3B,
    Inkling-2-Mini, Ornith-1.5-122B, Muse-Glimmer-1.5-30B and NemoChonk-Nano-95B-A7B-Preview: several quants or runs of
    one model count once). `look` (reading, searching, inspecting) is always accepted.
- **`Accepted tool %`**: Percentage of tool-calling turns whose first tool name appears in the sidecar's
  `accepted_targets` for that turn (collected from the recording and any usable reference run, `min = 1` run;
  informational only, no `WARN`).
- **`on target`**: Percentage of comparable first tool calls whose target matches an accepted target of the same kind in
  `accepted_targets` (recording + any usable reference run; informational only, no `WARN`): the same normalised path
  for `read`/`write`/`edit`, equal or subset/superset program set for `bash`, or equal/parent/child directory for
  `grep`/`find`/`glob`/`ls`. Omitted when viewing one of the reference runs listed in the sidecar.

**How strong is the reference set**: The shipped set is **7 models** (Qwen3.8-27B, Qwen3.8-Flash-Next, Qwen4-35B-A3B,
Inkling-2-Mini, Ornith-1.5-122B, Muse-Glimmer-1.5-30B and NemoChonk-Nano-95B-A7B-Preview, plus quants and repeated runs
of them) of **5 families**; the recording is of Qwen3.8-Flash-Next, so a two-model agreement there can count the
recording agreeing with itself. No turn draws all its reference answers from one family. **469 of the 469** graded turns
have usable answers from two or more
reference models, and the check can fail on **224** of them: on the other 245 the recording took a `look` step, and
`look` is accepted everywhere. `python3 tools/build_checks.py --report` prints the whole set — the runs behind the
sidecar, coverage by stream group and context band, what the references add to the recording (`119` turns accept more
than the recording's own step, `350` accept exactly one), where the reference models differ from the recording (`12%` to
`16%` of the turns each model answered, counted run by run, and `9%` to `23%` between a run of one model and a run of
another), and the diversity warning. A rebuild prints the same report and stores the warning in the sidecar as
`accepted_notes`; `--format markdown` and `--format json` give the same numbers as a document. See
`fixtures/refs/README.txt`.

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

- `–`: no value: the server does not report it, or the figure does not apply to the row (for example the cache share
  on LM Studio, or the prompt size of a generic case).
- `~`: an estimate, not a figure the server reported: the client-side prefill progress of servers that report none
  (Ollama, LM Studio, vLLM, OMLX), reasoning share and token counts estimated from `reasoning_chars / 3.5` when
  `reasoning_tokens` is unreported, and a change between an estimate and a server figure (shown dim, never as better or
  worse).

### Limits

Compaction fact retention (`Compaction facts kept`) is an identifier-overlap floor check, not a test of understanding:
a summary can list every path and ticket id and still misstate the plan. It catches truncated, generic, or hallucinated
summaries.

### Qwen3.8-27B canary quant ladder

The shipped samples `fixtures/samples/splash-1.7.4-m1_unsloth-Qwen3.8-27B-GGUF-*_canary_t0_*` run the 60-case canary
suite (temperature 0, 8192-token cap) on one engine across quants. Samples never grade; the token columns compare each
case with the shipped `fixtures/baselines` 27B UD-Q8_K_XL run (output tokens per case divided by the baseline's).

| Quant | Size | P/60 | Output tokens | Tok × median | p90 | >1.5× |
|---|---|---|---|---|---|---|
| UD-Q8_K_XL (baseline) | | 60 | 27,602 | 1.00 | 1.00 | 0 |
| Q4_0 | | 60 | 28,392 | 1.01 | 1.44 | 3 |
| UD-Q4_K_M | | 59 | 28,611 | 1.01 | 1.33 | 1 |
| UD-IQ3_XXS | 10.2G | 60 | 29,488 | 1.04 | 1.44 | 5 |
| UD-Q2_K_XL | 9.3G | 60 | 26,994 | 0.99 | 1.24 | 2 |
| UD-IQ2_XXS | 6.7G | 60 | 26,505 | 0.99 | 1.28 | 1 |
| UD-IQ1_M | 6.3G | 55 | 50,644 | 1.36 | 2.51 | 26 (1 cut) |
| UD-IQ1_S | | 38 | 94,580 | 1.97 | 11.38 | 45 (7 cut) |

UD-Q4_K_M misses RS02 on every engine. On this canary the cliff for 27B sits between UD-IQ2_XXS (6.7G) and UD-IQ1_M
(6.3G); above it accuracy and token use stay flat.

### Output tables

1. **Case Table**:
   - `Case`: Request ID (e.g. `R001_main_e0_t000`).
   - `Stream`: Session stream (`main/e0`, subagent ID, or `main/c0` for compaction).
   - `TTFT`: Time to first token (client wall-clock).
   - `Time`: Total request latency.
   - `In` / `Out`: Prompt tokens and generated output tokens.
   - `C%`: Prompt cache hit percentage (`cached_tokens / prompt_tokens`).
   - `Decode`: Generation speed in tokens/second (server reported if available, else client clock).
   - `Prefill`: Prompt processing speed in tokens/second, over the new (uncached) tokens. A dim `–` means fewer
     than 17 new tokens (a cache hit): too few to time, so the request is left out of every prefill median;
     `⚠` means a real prefill with no speed from either the server or the client clock.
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
   - Aggregates cases in 32k token context bands (`0-32k`, `32-64k`, `64-96k`, etc.; k = 1024). A SKIP counts in the
     band of the prompt it would have sent (the recorded size of a replay case, the counted or estimated size of a
     depth case), not in `0-32k`. Shows verdict counts,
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
[`docs/report-json.md`](report-json.md) for the schema.

`--export-cases FILE.csv` writes per-request metrics as a UTF-8 CSV (with `model` and `state_file` columns so multiple
files concatenate), overwriting any existing file. It works with both `--state` and live runs.

### `html`
`--report-format html` emits one self-contained HTML5 report on stdout (`> report.html`), with inline CSS, inline SVG
charts (verdict strip, decode/prefill/TTFT vs context, agreement by context band, cache hit share), and light/dark
theme support — no external libraries, fonts, or network requests. `--html FILE` writes the same HTML report to `FILE`
alongside any other `--report-format` (works for live runs, `--state`, `--compare-state`, `--reference`, and multiple
models). An HTML report carries the same header fields as the state file and omits answer text and tool-call arguments.
With a baseline, each tile shows the change, its 95% interval and the baseline's value; the change is coloured and
starred only when it is significant, by the same rule as the Markdown and terminal Metrics table, and stays neutral
otherwise (the screenshot: a Q8_0 run against UD-Q8_K_XL, where only the TTFT change is significant).

![Self-contained HTML report](images/html-report.png)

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
Side-by-side table with relative deltas against a baseline run (here a state from `fixtures/refs/` against one from
`fixtures/samples/`, captured with `NO_COLOR=1 COLUMNS=150`; wider terminals add the In, Out and C% columns). Excerpt:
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

56 PASS · 2 WARN · 0 FAIL · 0 SKIP · same tools as recorded 50% · in line with reference models 56/58 (97%) · on target 56/56 (100%)

… (the By context table and the depth-trend lines)

▸ Metrics

┌────────────────────────────────────────┬──────────────────────────────────┬───────────────────────┬──────────────────────┐
│ Metric                                 │ Splash 1.6.0-m1 · unsloth/Qwen3… │              This run │                    Δ │
├────────────────────────────────────────┼──────────────────────────────────┼───────────────────────┼──────────────────────┤
│ Requests                               │                               58 │                    58 │                      │
│ P/W/F                                  │                           55/3/0 │                56/2/0 │                      │
│ PASS %                                 │                     95%  (86-98) │          97%  (88-99) │              +1.7 pt │
│ Not FAIL %                             │                    100% (94-100) │         100% (94-100) │              +0.0 pt │
│ Same tools as recorded %               │                     43%  (31-56) │          50%  (38-62) │              +6.9 pt │
│ In line %                              │                     97%  (88-99) │          97%  (88-99) │              +0.0 pt │
│ Accepted tool %                        │                    100% (94-100) │         100% (94-100) │              +0.0 pt │
│ On target %                            │                     89%  (79-95) │         100% (94-100) │            +10.7 pt* │
│ Edits that match seen text %           │            100% (82-100) · 17/17 │ 100% (72-100) · 10/10 │              +0.0 pt │
│ Paths known %                          │            100% (90-100) · 36/36 │ 100% (90-100) · 35/35 │              +0.0 pt │
│ Wall time (sum of requests)            │                           52m16s │                 1h35m │  +82.0%* (+43..+134) │
│ TTFT p50 / p90                         │                    10.8s / 35.1s │         14.4s / 46.2s │   +33.1%* (+15..+35) │
│ Request time p50 / p90                 │                    30.8s / 2m01s │         1m04s / 4m01s │ +106.3%* (+39..+157) │
│ Prompt tokens                          │                        4,323,252 │             4,325,456 │                +0.1% │
│ Cache hit (cached ÷ prompt)            │                            97.0% │                 97.1% │              +0.0 pt │
│ Cache efficiency (cached ÷ cacheable)  │                           100.0% │                100.0% │              +0.0 pt │
│ Output tokens                          │                           67,855 │                64,897 │                -4.4% │
│ Output per request                     │                            1,170 │                 1,119 │                -4.4% │
│ Output vs recorded                     │                            ×1.15 │                 ×1.10 │                -4.4% │
│ Reasoning share of output              │                            47.4% │                ~70.3% │            ~+22.9 pt │
│ Reasoning tokens per request p50 / p90 │                      128 / 1,521 │         ~180 / ~2,284 │              ~+40.8% │
│ Answers cut by thinking                │                                0 │                     0 │                    – │
│ Decode tok/s (client)                  │                             31.5 │                  14.7 │   -53.4%* (-56..-50) │
│ End-to-end tok/s                       │                             21.6 │                  11.4 │   -47.5%* (-52..-42) │
│ Native decode tok/s p25 / p50 / p75    │               28.8 / 34.5 / 40.4 │    14.0 / 15.4 / 18.1 │   -55.5%* (-59..-50) │
│ Native prefill tok/s p50               │                              120 │                    94 │   -21.9%* (-26..-16) │
│ Draft acceptance                       │                            44.2% │                     – │                    – │
└────────────────────────────────────────┴──────────────────────────────────┴───────────────────────┴──────────────────────┘
Baseline: Splash 1.6.0-m1 · unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M.
Δ in color (*): significant at 95% (paired by request, 58 common requests); dim: within noise; context rows count calls, not requests: no paired test

… (Verdict changes, Anomalies, Prefill by append size and Cache efficiency follow)
```
