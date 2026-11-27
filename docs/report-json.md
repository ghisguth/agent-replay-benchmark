# JSON and CSV report output

`--report-format json` writes a single UTF-8 JSON document to stdout (`indent=2`, `ensure_ascii=False`, trailing
newline). Discovery output, selection summaries, and live per-case progress lines go to stderr so stdout stays a valid
JSON document. `--export-cases FILE.csv` writes the per-request rows as UTF-8 CSV (overwriting any existing file).

Neither output includes model answer text, reasoning text (even when `--save-reasoning` is stored in the state file),
tool-call arguments, endpoints, host labels, command lines, or full filesystem paths. Those stay in the JSONL state
files.

## Versioning

The top-level `format` integer (currently `1`) increments on breaking schema changes (removed or renamed keys, changed
types). New keys may be added without incrementing `format`.

## Top-level document

| Field | Type | Description |
|---|---|---|
| `format` | integer | Schema version (`1`) |
| `tool` | object | `{"name", "version", "git_commit"}` (`git_commit` is `null` outside a checkout) |
| `runs` | array | One entry per target run (ordered as run or loaded) |

## `runs[].run`

| Field | Type | Description |
|---|---|---|
| `suite` | string \| null | Suite name (`smoke`, `sanity`, `coding`, `judge`) |
| `preset` | string \| null | Preset name when selected via `--preset` |
| `fixture` | object \| null | `{"file", "sha256"}` (basename and SHA-256 hex digest) |
| `model` | string \| null | Model ID |
| `model_info` | object | Model metadata (`quant`, `format`, `parameter_size`, `label`, ...) |
| `server` | object | Detected server metadata (`kind`, `version`, `build`, `details`) |
| `device` | string \| null | Server device name |
| `n_ctx` | integer \| null | Server context window in tokens |
| `request` | object | Sampling and capture parameters (`temperature`, `reasoning_effort`, `thinking`, `seed`, optional `save_reasoning`) |
| `selection` | object | Selection filters (`max_context`, `no_subagents`, `turns`) |
| `note` | string \| null | `--run-note` text |
| `started_at` | string \| null | ISO-8601 UTC timestamp when the run started |
| `interrupted` | boolean | Whether the run ended early (`Ctrl+C` or error) |
| `state_file` | string \| null | Basename of the state file (`null` with `--no-save-state`) |
| `repeat` | object | Optional `{"index", "of"}` when `--repeat` is used |
| `cache_warm_start` | boolean | Optional `true` on repeat passes after the first |

## `runs[].summary`

| Field | Type | Description |
|---|---|---|
| `requests` | integer | Total cases in the run (`sum(verdicts.values())`) |
| `verdicts` | object | Counts for `PASS`, `WARN`, `FAIL`, `SKIP` |
| `same_tools_pct` | float \| null | Share (0–100) of graded turns matching recorded tool multiset |
| `in_line` | object \| null | `{"k", "n", "pct"}` for turns in line with reference models |
| `accepted_tool` | object \| null | `{"k", "n", "pct"}` for turns with accepted first tool name (`null` if none) |
| `on_target` | object \| null | `{"k", "n", "pct"}` for turns matching an accepted target (`null` if none) |
| `context` | object \| null | Summed reference-free context check counts, or `null` if none checked |
| `totals` | object | Totals row numbers from `results.run_totals` (table below) |
| `metrics` | object | Summary statistics from `compare.stats` (table below) |
| `cache_misses` | object \| null | Cache miss summary (`count`, `checked`, `re_prefilled_tokens`, `ttft_s`, `cases`), or `null` |
| `reference` | object \| null | Output of `reference.stats` when `--reference` is set, else `null` |
| `anomaly_kinds` | array | `Anomalies by kind` rows (table below) |
| `own_compaction` | object \| null | Only with `--own-compaction` (`compare.own_compaction_split`): the requests whose prompt carried the summary this model wrote (`requests`, `verdicts`, `same_tools_pct`, `in_line`, `skipped_after_failure`, `context`). Absent from a teacher-forced run, so the document is otherwise unchanged |

With `--own-compaction`, `runs[].cases[].own_summary` is `true` on every request whose prompt would have carried the
summary this model wrote at the compaction (the requests after a compaction; the compaction request itself and
everything before it never carry it), skipped ones included — a halt or a context skip after the compaction keeps a
request from being sent and it carries the mark too. `own_compaction.requests` counts the marked requests and
`skipped_after_failure` those of them that were skipped; the report's `### Own compaction` counts line names those
that ran. A `--compare-state` document adds `runs[0].comparison.this.own_compaction`, the same split paired with the
baseline over the requests both runs have (`paired_requests`, `paired.in_line`, `paired.not_fail`, `paired.fail`,
`paired.context`). When none of the marked requests ran, the report's `### Own compaction` counts line names what
stopped the mode and the paired table is not printed at all, so a run whose mode never ran cannot read as a tie with
its teacher-forced twin; the JSON document still writes `comparison.this.own_compaction.paired` (`this_n: 0`,
`in_line.this: null`).

### `runs[].summary.totals`

Non-SKIP, non-error requests; `ttft` and `time` exclude server-paused requests.

| Key | Type | Unit | Meaning |
|---|---|---|---|
| `ttft` | float | s | Sum of time to first token |
| `time` | float | s | Sum of total request wall durations |
| `in` | integer | tokens | Sum of prompt tokens |
| `out` | integer | tokens | Sum of output tokens |
| `cache` | float \| null | percent (0–100) | Cached share (`cached / prompt * 100`) on cache-reporting calls |
| `decode` | float \| null | tok/s | Median per-request decode speed |
| `decode_est` | boolean | — | `true` if any request used the client clock for `decode` |
| `prefill` | float \| null | tok/s | Median per-request prefill speed |
| `prefill_est` | boolean | — | `true` if any request used the client clock for `prefill` |

### `runs[].summary.metrics`

All non-SKIP requests (`wall_s`, `ttft_*`, `e2e_*`, `client_tps`, `e2e_tps` exclude server-paused requests).

| Key | Type | Unit | Meaning |
|---|---|---|---|
| `requests` | integer | requests | Non-SKIP requests |
| `pass` | integer | requests | `PASS` count |
| `warn` | integer | requests | `WARN` count |
| `fail` | integer | requests | `FAIL` count |
| `skip` | integer | requests | `SKIP` count |
| `paused_note` | string \| null | — | Summary of requests excluded due to server pauses |
| `stalled_note` | string \| null | — | Informational list of requests that stalled mid-stream |
| `long_answers_note` | string \| null | — | Up to 5 requests over 5× recorded output and 2,000 tokens |
| `wall_s` | float | s | Sum of request wall durations |
| `ttft_p50` | float \| null | s | Median time to first token |
| `ttft_p90` | float \| null | s | 90th-percentile time to first token |
| `ttfa_p50` | float \| null | s | Median time to first answer token |
| `ttfa_p90` | float \| null | s | 90th-percentile time to first answer token |
| `ttfa_differs` | boolean | — | `true` when any non-paused request had `ttfa_ms != ttft_ms` |
| `e2e_p50` | float \| null | s | Median total request duration |
| `e2e_p90` | float \| null | s | 90th-percentile total request duration |
| `gap_p50_ms` | float \| null | ms | Median across requests of per-request median chunk gap |
| `gap_p99_ms` | float \| null | ms | Median across requests of per-request p99 chunk gap |
| `gap_max_ms` | integer \| null | ms | Longest inter-chunk gap across non-paused requests |
| `gap_over_1s_reqs` | integer \| null | requests | Count of requests with at least one gap over 1 s |
| `in` | integer | tokens | Sum of prompt tokens |
| `cached` | integer \| null | tokens | Sum of cached prompt tokens (`null` when unreported) |
| `out` | integer | tokens | Sum of output tokens |
| `cache` | float \| null | percent (0–100) | Cached share (`cached / reported_in * 100`) |
| `cache_efficiency_pct` | float \| null | percent (0–100) | Cache efficiency (`sum(min(cached, expected)) / sum(expected) * 100`) |
| `out_per_req` | float \| null | tokens | Mean output tokens per non-SKIP request |
| `output_vs_recorded` | float \| null | ratio | `sum(tokens) / sum(recorded_output_tokens)` across 5+ paired requests |
| `reasoning_share_pct` | float \| null | percent (0–100) | Reasoning share (`0.0` if none, `null` if no output) |
| `reasoning_share_est` | boolean | — | `true` when reasoning share and token percentiles used `reasoning_chars / 3.5` |
| `reasoning_tok_p50` | float \| null | tokens | Median reasoning tokens (`0.0` if none, `null` if no requests) |
| `reasoning_tok_p90` | float \| null | tokens | p90 reasoning tokens (`0.0` if none, `null` if no requests) |
| `cut_by_thinking` | integer | requests | `FAIL` requests cut in thinking (`cut_in == "thinking"`) |
| `compaction_facts_found` | integer \| null | facts | Sum of retained compaction facts across non-SKIP compactions (`null` if none) |
| `compaction_facts_required` | integer \| null | facts | Sum of required compaction facts across non-SKIP compactions (`null` if none) |
| `compaction_facts_pct` | float \| null | percent (0–100) | Compaction fact retention share (`found / required * 100`, `null` if none) |
| `compaction_invented` | integer \| null | identifiers | Sum of invented identifiers across non-SKIP compactions (`null` if none) |
| `client_tps` | float \| null | tok/s | Client decode rate (`out / generation_s`) |
| `e2e_tps` | float \| null | tok/s | End-to-end client rate (`out / wall_s`) |
| `drops` | integer | requests | Non-FAIL requests missing native decode speed |
| `native_dec_p25` | float \| null | tok/s | 25th-percentile native decode speed |
| `native_dec_p50` | float \| null | tok/s | Median native decode speed |
| `native_dec_p75` | float \| null | tok/s | 75th-percentile native decode speed |
| `native_pre_p50` | float \| null | tok/s | Median native prefill speed |
| `draft_acc` | float \| null | percent (0–100) | Draft acceptance (`accepted / drafted * 100`) |

### `runs[].summary.anomaly_kinds`

One object per `(note code, verdict)` carried by a `WARN` or `FAIL` request (`results.anomaly_kinds`), most frequent
first (FAIL kinds before WARN kinds on a tie, then by code). A request that carries two notes appears in both
objects, so the request counts add up to more than the `WARN` + `FAIL` total.

| Key | Type | Unit | Meaning |
|---|---|---|---|
| `code` | string | — | Note code, the `Anomaly kinds` name in `README.md` |
| `label` | string | — | Human kind name the table shows |
| `verdict` | string | — | `WARN` or `FAIL` of the requests carrying the code |
| `requests` | integer | requests | Requests carrying the code |
| `share_pct` | float | percent (0–100) | `requests` over the requests that ran (non-SKIP) |
| `bands` | object | requests | Count per 32k context band label, `0` where the kind did not appear |
| `streams` | object | requests | Count per stream group present in the run (`main`, `compaction`, `subagent`) |
| `first` | string \| null | — | Case id of the first request of this kind |

## `runs[].by_context[]`

One object per non-empty `(stream, band)` group (`results.breakdown_data`), ordered by `main`, `compaction`,
`subagent` and ascending 32k context band. Each share object (`same_tools`, `in_line`, `accepted_tool`, `on_target`,
`edit_no_match`, `context_ok`, and `ref.*`) has `{"k", "n", "pct", "ci"}` where `ci` is a two-element 95% Wilson
interval `[low, high]` or `null` when `n == 0`.

| Field | Type | Description |
|---|---|---|
| `stream` | string | Stream group (`main`, `compaction`, `subagent`) |
| `band` | string | 32k context band (`0-32k`, `32-64k`, ...) |
| `requests` | integer | Cases in this group |
| `verdicts` | object | Counts for `PASS`, `WARN`, `FAIL`, `SKIP` |
| `same_tools` | object | Share object for recorded tool multiset agreement |
| `in_line` | object | Share object for reference-model action agreement |
| `accepted_tool` | object | Share object for accepted first-tool agreement |
| `on_target` | object | Share object for accepted target-level agreement |
| `edit_no_match` | object | Share object for turns with `edit_no_match` context failures |
| `context_ok` | object | Share object for `edit_ok + path_ok` over `edits + paths` |
| `reasoning_share_pct` | float \| null | Share (0–100) of reasoning in output (`0.0` if none, `null` if no output) |
| `reasoning_share_est` | boolean | `true` when `reasoning_share_pct` used the `reasoning_chars / 3.5` estimate |
| `decode_tps_p50` | float \| null | Median `native_decode_tps` (tok/s) across non-SKIP cases |
| `prefill_tps_p50` | float \| null | Median `native_prefill_tps` (tok/s) across non-SKIP cases |
| `tok_per_cycle` | float \| null | Speculation tokens per cycle (`1 + accepted / cycles`) |
| `cycles_per_s` | float \| null | Speculation cycles per second (`>= 50` output tokens) |
| `ms_per_cycle` | float \| null | Milliseconds per speculation cycle |
| `ref` | object \| null | `{"step", "targets", "calls"}` share objects with `--reference`, else `null` |

## `runs[].append[]`

Prefill speed by uncached append size (`perf.append_rows`), for non-paused completed requests with more than 16 new
tokens.

| Field | Type | Description |
|---|---|---|
| `bucket` | string | Append bucket (`< 1k`, `1–5k`, `≥ 5k`) |
| `requests` | integer | Requests in the bucket |
| `sum_new` | integer | Sum of new (uncached) prompt tokens |
| `ttft_s` | float | Sum of client TTFT in seconds |
| `tps` | float \| null | `sum_new / ttft_s` (tok/s) |

## `runs[].cases[]`

One object per request in run order.

| Field | Type | Description |
|---|---|---|
| `id` | string | Case identifier |
| `stream` | string \| null | Stream name (`main`, subagent id, or `null` for smoke/sanity) |
| `kind` | string \| null | `turn` or `compaction` (`null` for smoke/sanity) |
| `verdict` | string | `PASS`, `WARN`, `FAIL`, or `SKIP` |
| `reason` | string \| null | Grading reason or note text, else `null` |
| `ttft_ms` | float \| null | Client time to first token in ms |
| `ttfa_ms` | integer \| null | Client time to first answer token in ms (`null` if reasoning-only or legacy) |
| `total_ms` | float \| null | Client total request duration in ms |
| `prompt_tokens` | integer \| null | Prompt token count |
| `cached_tokens` | integer \| null | Cached prompt token count (`null` when unreported) |
| `tokens` | integer \| null | Output token count |
| `reasoning_tokens` | integer \| null | Server-reported reasoning token count (`null` when unreported) |
| `reasoning_repeat` | object \| null | Reasoning repetition stats `{"zlib_ratio", "top_line_count", "top_line_share"}`, else `null` |
| `recorded_output_tokens` | integer \| null | Recorded output token count from the fixture (`null` if unavailable) |
| `gaps` | object \| null | Inter-chunk gap summary `{"n", "p50_ms", "p99_ms", "max_ms", "over_1s"}`, else `null` |
| `decode_tps` | float \| null | Decode speed in tok/s (`results.request_decode_speed`) |
| `decode_estimated` | boolean | `true` when `decode_tps` uses the client clock |
| `prefill_tps` | float \| null | Prefill speed in tok/s (`results.request_prefill_speed`) |
| `prefill_estimated` | boolean | `true` when `prefill_tps` uses the client clock |
| `tool_names` | array \| null | Ordered tool names called by the model (`null` for smoke/sanity) |
| `matches_recorded` | boolean \| null | Whether tool multiset matched the recording |
| `in_line` | boolean \| null | Whether first step matched accepted reference actions |
| `accepted_tool` | boolean \| null | Whether first tool name matched `accepted_targets` |
| `on_target` | boolean \| null | Whether first call matched an accepted target in `accepted_targets` |
| `ref` | object \| null | Per-turn `--reference` comparison dict, else `null` |
| `compaction` | object \| null | Compaction fact retention `{"required", "found", "missing", "invented"}`, else `null` |

## `runs[].comparison`

Present on each run when `--compare-state` is passed; `null` otherwise.

| Field | Type | Description |
|---|---|---|
| `common_requests` | integer | Number of request IDs present in both runs |
| `baseline_requests` | integer | Total requests in the baseline run |
| `run_requests` | integer | Total requests in this run |
| `baseline` | object | `{"run", "summary"}` for the baseline over common requests |
| `this` | object | `{"summary"}` for this run over common requests |
| `deltas` | object | Per-metric deltas and significance tests (table below) |
| `verdict_changes` | array | `[{"id", "baseline", "verdict"}]` where verdicts differ |

### `runs[].comparison.deltas`

Relative entries have `{"pct", ...}`; speed rows add `ci_pct` (`[lo, hi]` in percent), `significant` (boolean), and
`excluded` (paired-request count). Point entries have `{"pt", ...}`; paired shares add `mcnemar_p` and `significant`.

| Key | Type | Unit | Meaning |
|---|---|---|---|
| `wall_s` | object | percent | Relative change in total wall time (with CI) |
| `ttft_p50` | object | percent | Relative change in median TTFT (with CI) |
| `ttfa_p50` | object | percent | Relative change in median TTFA (present when `ttfa_differs` is `true`) |
| `e2e_p50` | object | percent | Relative change in median request duration (with CI) |
| `in` | object | percent | Relative change in total prompt tokens |
| `cache` | object | percentage points | Change in cache hit share (`pt`) |
| `cache_efficiency_pct` | object | percentage points | Change in cache efficiency (`pt`) |
| `out` | object | percent | Relative change in total output tokens |
| `out_per_req` | object | percent | Relative change in mean output tokens per request |
| `output_vs_recorded` | object | percent | Relative change in `output_vs_recorded` (omitted when absent) |
| `reasoning_share_pct` | object | percentage points | Change in reasoning share (`pt`, omitted when absent) |
| `reasoning_tok_p50` | object | percent | Relative change in median reasoning tokens (omitted when absent) |
| `cut_by_thinking` | object | percent | Relative change in `cut_by_thinking` (omitted when no reasoning/cuts) |
| `compaction_facts_pct` | object | percentage points | Change in `Compaction facts kept` (`pt`, omitted when absent) |
| `client_tps` | object | percent | Relative change in client decode tok/s (with CI) |
| `e2e_tps` | object | percent | Relative change in end-to-end client tok/s (with CI) |
| `gap_p50_ms` | object | percent | Relative change in median chunk gap p50 |
| `gap_max_ms` | object | percent | Relative change in longest chunk gap |
| `gap_over_1s_reqs` | object | percent | Relative change in requests with a gap over 1 s |
| `native_dec_p50` | object | percent | Relative change in median native decode tok/s (with CI) |
| `native_pre_p50` | object | percent | Relative change in median native prefill tok/s (with CI) |
| `draft_acc` | object | percentage points | Change in draft acceptance (`pt`) |
| `pass_pct` | object | percentage points | Change in `PASS` share with McNemar test |
| `not_fail_pct` | object | percentage points | Change in non-`FAIL` share with McNemar test |
| `same_tools_pct` | object | percentage points | Change in recorded tool-multiset share with McNemar test |
| `in_line_pct` | object | percentage points | Change in reference-model in-line share with McNemar test |
| `accepted_tool_pct` | object | percentage points | Change in accepted first-tool share with McNemar test |
| `on_target_pct` | object | percentage points | Change in on-target share with McNemar test |
| `edit_ok_pct` | object | percentage points | Change in `Edits that match seen text %` (omitted if 0/0) |
| `path_ok_pct` | object | percentage points | Change in `Paths known %` (omitted if 0/0) |
| `reference` | object | mixed | `--reference` deltas (`pt` + McNemar, ratio/count `diff`, `calls_stable`) |

When `--reference` is active, `deltas.reference` holds `step`, `tools`, `targets`, `calls`, `text` (and `calls_stable`
with `--noise-floor`) as percentage-point + McNemar objects, `sim` and `tokens` as ratio `{"diff"}`, and `broken`
and `loops` as count `{"diff"}`.

## `--export-cases FILE.csv`

Writes one header row plus one row per request across all targets (`model` and `state_file` identify each row so files
can be concatenated). Missing values are empty strings, booleans are `true`/`false`, and `tool_names` is
comma-separated.

Columns: `model`, `state_file`, `id`, `stream`, `kind`, `verdict`, `reason`, `ttft_ms`, `total_ms`, `prompt_tokens`,
`cached_tokens`, `tokens`, `decode_tps`, `decode_estimated`, `prefill_tps`, `prefill_estimated`, `tool_names`,
`matches_recorded`, `in_line`, `ref_ok`, `ref_step`, `ref_tools`, `ref_targets`, `ref_calls`, `ref_sim`.

With a `--own-compaction` row in the export, one more column follows: `own_summary`, `true` on every request whose
prompt would have carried the summary the model wrote at the compaction — the ones a halt or a context skip kept back
included, which the `verdict` column then says is `SKIP`. A run without it writes exactly these columns.

## `--leaderboard --report-format json`

With `--leaderboard`, the top-level document has `format`, `tool`, `leaderboard`
(`{"sort", "latest", "common", "reference", "match", "by_band", "metric"}`), and `groups[]`. Each group object carries
`suite`, `preset`, `fixture`, `selection`, `mode_requests`, `max_requests`, `min_requests`, `common_requests`,
`sampling_differs`, `reference_applied`, `tie_rule`, optional `bands` (when `--by-band` is passed), and `runs[]`. Each
item in `runs[]` contains `rank` (integer or `null` for the reference run), `tied`, `is_reference`, `model_label`,
`server_label`, `sampling`, `partial`, `req_marker` (`"*"`, `"+"`, or `null`), `run` (`runs[].run` metadata), `summary`
(`runs[].summary`), and optional `by_band` (when `--by-band` is passed).
