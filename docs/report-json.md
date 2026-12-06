# JSON and CSV report output

`--report-format json` writes a single UTF-8 JSON document to stdout (`indent=2`, `ensure_ascii=False`, trailing
newline). Discovery output, selection summaries, and live per-case progress lines go to stderr so stdout stays a valid
JSON document. `--export-cases FILE.csv` writes the per-request rows as UTF-8 CSV (overwriting any existing file).

Neither output includes model answer text, reasoning text (even when `--save-reasoning` is stored in the state file),
tool-call arguments, endpoints, host labels, command lines, or full filesystem paths. Those stay in the JSONL state
files.

`reason` and `problem` are grader messages: they name tools, argument keys and compared targets, and a schema problem
may quote a rejected enum value; neither carries answer text, reasoning or whole arguments.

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

`server.details` holds what the probe found, and its keys depend on the server (`bench/backend.py`): `owned_by` (the
first `/v1/models` entry's owner, omlx and mlx-dspark), and for splash `schema_version` (of its `/v1/identity`
answer), `model`, `kv_format` (the KV cache format) and `server` (the `Server` response header), among others.

`request.cache_salt` holds the per-run isolation string a Splash run sent (`--cache-salt on`, the default); it is
absent on every other run, so old and unsalted states are unchanged. A salted run marks no repeat pass
`cache_warm_start` (each pass starts cold on its own salt).

## `runs[].summary`

| Field | Type | Description |
|---|---|---|
| `requests` | integer | Total cases in the run (`sum(verdicts.values())`) |
| `verdicts` | object | Counts for `PASS`, `WARN`, `FAIL`, `SKIP` |
| `same_tools_pct` | float \| null | Share (0–100) of graded turns matching recorded tool multiset |
| `in_line` | object \| null | `{"k", "n", "pct", "ci"}` for turns in line with reference models |
| `accepted_tool` | object \| null | `{"k", "n", "pct", "ci"}` for turns with accepted first tool name (`null` if none) |
| `on_target` | object \| null | `{"k", "n", "pct", "ci"}` for turns matching an accepted target (`null` if none) |
| `shares` | object | The share rows of the report's Metrics table (see below) |
| `reference_shares` | object \| null | The `vs reference` share rows with `--reference` (see below), else `null` |
| `speculation` | object \| null | Run-level `{"tok_per_cycle", "cycles_per_s", "ms_per_cycle"}` (`results.speculation_stats`), `null` when the server reports no speculation |
| `anomaly_problems` | array | Every problem behind the anomaly kinds, unclipped (see below) |
| `context` | object \| null | Summed reference-free context check counts (keys below), or `null` if none checked |
| `totals` | object | Totals row numbers from `results.run_totals` (table below) |
| `metrics` | object | Summary statistics from `compare.stats` (table below) |
| `cache_misses` | object \| null | Cache miss summary (`count`, `checked`, `re_prefilled_tokens`, `ttft_s`, `cases`), or `null` |
| `reference` | object \| null | Output of `reference.stats` when `--reference` is set, else `null` |
| `anomaly_kinds` | array | `Anomalies by kind` rows (table below) |
| `load` | object | Only with `--parallel`: the Load section (`parallel.load_summary`, see below). Absent from a sequential run |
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

### `runs[].summary.shares` and `reference_shares`

Each value is a share object `{"k", "n", "pct", "ci"}` (95% Wilson interval `[low, high]`, `pct` and `ci` are `null`
when `n == 0`), the numbers behind the `(lo-hi)` cells of the Metrics table. `shares` has `pass`, `not_fail`,
`same_tools`, `in_line`, `accepted_tool`, `on_target`, then `edit_ok` and `path_ok` (over the checked edits and paths).
`reference_shares` has `step`, `tools`, `targets`, `calls` and `text`.

`runs[].summary.reference` (`reference.stats`) also holds `calls_by_tool` and `targets_by_tool`: lists of
`[first tool of the reference, same, turns]` over the judged turns, most turns first (`<text>` for text answers), the
rows behind `Same calls by first tool` and `Same targets by first tool`.

`runs[].summary.context` and `recorded_context` (`context_checks`) count:

| Key | Meaning |
|---|---|
| `checked` | Tool calls with a path or an edit that could be checked |
| `edits`, `edit_ok` | Edit calls, and those whose old text matches text the model saw in its history |
| `edit_fuzzy` | The edits in `edit_ok` that matched only by fuzzy match, not verbatim |
| `edit_no_match` | Edits whose old text matches nothing the model saw (WARN `edit_no_match`) |
| `edit_unseen_file` | Edits of a file never read or written in the history (WARN `edit_unseen_file`) |
| `edit_noop` | Edits whose old and new text are identical (WARN `edit_noop`) |
| `paths`, `path_ok` | Read, edit and search paths, and those that appear in the history |
| `path_unknown` | Paths that appear nowhere in the history (WARN `path_unknown`) |

### `runs[].summary.load`

Only in a `--parallel` run (`parallel.load_summary`), the numbers of the report's `### Load` section. Times come from
each result's `started_at_ms` and `finished_at_ms`; a resumed run's clock continues from the last finish of the loaded
results, so the pause between invocations does not count as wall time.

| Key | Type | Meaning |
|---|---|---|
| `n` | integer | `--parallel N` |
| `streams` | string | `--parallel-streams` used (`recorded` or `clone`) |
| `wall_s` | float | First start to last finish, in seconds |
| `seq_s` | float | Sum of the request times, in seconds |
| `speedup` | float | `seq_s / wall_s` |
| `agg_output_tps`, `agg_prompt_tps` | float | Output tokens and new prompt tokens per wall second |
| `by_in_flight` | object | Keyed by the number of requests in flight when the request started: `count`, `decode_tps_p50`, `ttft_p50_ms`, `cache_pct` (cached ÷ prompt, `null` when unreported) |
| `cache_switch_misses` | integer | Requests sent while others were in flight whose cache hit rate fell more than 25 points below the previous request of the same stream (from at least 50%) |
| `load_errors` | integer | Requests that failed with HTTP 429 or 503, retries exhausted included |
| `busy_retries` | integer | Retries after HTTP 429 or 503 |

### `runs[].summary.anomaly_problems`

The rows of the report's problem table (`results.anomaly_problems`), most frequent first, with none left out.

| Key | Type | Meaning |
|---|---|---|
| `code` | string | Note code of the problem |
| `label` | string | Human kind name the table shows |
| `problem` | string | The grader's message (a difference kind or a schema problem) |
| `requests` | integer | Distinct requests that name it |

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
| `long_answers` | array | — | All of them, worst first: `[{"id", "ratio", "tokens", "recorded"}]` (`[]` when none) |
| `paused` | array | — | Requests behind `paused_note`: `[{"id", "ttft_ms", "native_ttft_ms", "paused_ms"}]` |
| `stalled` | array | — | Requests behind `stalled_note`: `[{"id", "max_gap_ms"}]` |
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
| `draft_acc` | float \| null | percent (0–100) | Draft acceptance (`accepted / drafted * 100`) from `metrics.speculation` (Splash, LM Studio) or `timings.draft_n` / `draft_n_accepted` (llama.cpp, MTPLX) |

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
| `base_decode_tps_p50` | float \| null | With `--compare-state`: the baseline's `decode_tps_p50` over the common requests of the band |
| `base_prefill_tps_p50` | float \| null | With `--compare-state`: the baseline's `prefill_tps_p50`, likewise |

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

## `runs[].depth_trends[]`

The depth-trend lines below the By context table (`results.depth_trend_data`): one item per trend that has a fit, `[]`
when none. `this` is the fit over this run's main requests (`results.depth_trend`, the `stats.logistic_trend` dict plus
`few_events`; keys below); with too few events it carries `few_events: true` and no slope. `baseline` and
`differs` are `null` without `--compare-state`.

| Field | Type | Description |
|---|---|---|
| `label` | string | Trend name (`same targets`, `same calls`, `in line`, ...) |
| `column` | string | The By context column it belongs to |
| `this` | object | The trend of this run (all its main requests) |
| `baseline` | object \| null | The same trend of the baseline over the common requests |
| `differs` | object \| null | `results.depth_trend_diff`: the test that the two trends differ (keys below) |

Keys of `this` and `baseline` (`stats.logistic_trend`, logit of the outcome on prompt tokens in 32k units, plus the
keys `results.depth_trend` adds):

| Key | Type | Meaning |
|---|---|---|
| `n`, `k` | integer | Requests fitted and those with the outcome |
| `b0`, `b1` | float \| null | Intercept and slope of the logit (`null` when the sample is separated or constant) |
| `se_b1` | float \| null | Standard error of `b1` |
| `se_slope` | float \| null | Standard error of `slope`, the average marginal effect in points per 32k |
| `slope`, `ci`, `p` | float, `[low, high]`, float | Slope, its 95% interval and the Wald p-value of `b1` |
| `x_min`, `x_max` | float | Smallest and largest depth fitted, in 32k units |
| `p_min`, `p_max` | float \| null | Fitted rate in percent at `x_min` and `x_max` |
| `single_x` | boolean | `true` when every request sits at one depth, so there is no trend to fit |
| `direction` | integer | `1` rising, `-1` falling, `0` flat |
| `significant` | boolean | `p < 0.05` |
| `constant` | boolean | Every request had the same outcome, so the slope is `0.0` and `p` is `1.0` |
| `separated` | boolean | The outcome splits cleanly by depth: no slope or interval, and `p` is a likelihood-ratio test |
| `ll` | float | Log-likelihood of the fit |
| `few_events` | boolean | Fewer than the minimum events on one side to fit a trend; the item then carries only `n`, `k`, the flags and the token range |
| `min_tokens`, `max_tokens` | integer | Smallest and largest prompt fitted, in tokens |
| `main_only` | boolean | `true` when only the main stream's requests were fitted |

`differs` carries `n_this` and `n_base` (requests of each run), `lrt` (likelihood-ratio statistic), `p`, `differs`
(`p < 0.05`), the paired `n` and `main_only`.

## `runs[].recorded_context`

The checks of the recorded answers (`context_checks.recorded_stats`: `edits`, `edit_ok`, `paths`, `path_ok`, ...) that
the `recorded:` note of the Metrics table shows, `null` when the fixture has none. It describes the fixture, not this
run's results.

## `runs[].token_ratio`

`null` for a run without a token baseline (no `--compare-state` file, no shipped baseline of its model family, or
`--no-baseline`), or with no case both runs answered. Otherwise the output tokens (reasoning included) of the run over
the baseline's, case by case; a case cut at its cap counts at the cap.

| Field | Type | Description |
|---|---|---|
| `baseline` | object | `{"model", "file", "family", "shipped", "full_precision", "request_mismatch", "assumed_effort"}`: the baseline's model id, its file name, the model family key, whether it is a shipped baseline (not a `--compare-state` file), whether its quant is 8 bits or wider, and how a `--compare-state` baseline asked differently from the run (`["reasoning_effort: high vs null", "max_tokens: 8192 vs 4096"]` over `thinking`, `max_tokens` and `reasoning_effort`, baseline vs run; `[]` when none, always for a shipped baseline), and `"medium"` in `assumed_effort` when a run that sent `reasoning_effort: "medium"` got a baseline that sent none (`null` otherwise), and `match` (`"exact"`, `"contains"`, `"partial"`, `"near"`, `"vendor"`, `"weak"` for how a shipped baseline's family matched the run's, in that order of preference, else `"compare-state"`) with `match_on`, the parts they share (`["qwen", "27b"]`; `[]` for exact and `--compare-state`) |
| `median` | float | Median ratio |
| `p90` | float | 90th percentile ratio |
| `over_1_5` | integer | Cases whose ratio is over 1.5 (`0` when none) |
| `pairs` | integer | Cases both runs answered |
| `cut` | integer | Cases of this run cut at the token cap |
| `inflated` | boolean | The run spends far more tokens than its baseline (the terminal's `token inflation` warning) |

## `runs[].canary`

`null` unless the run is a `canary`, `math` or `reasoning` suite run. Otherwise one row per tier row the Canary table
shows, in its order (Math base, Math hard, Reasoning base, Reasoning hard); a row is left out when the run holds no
case of that domain and tier, so a state from before the hard tier has two. Only graded cases count (a SKIP or an
error measures nothing). No answer content.

| Field | Type | Description |
|---|---|---|
| `category` | string | Row label (`Math base`, `Reasoning hard`, ...) |
| `pass`, `warn`, `fail` | integer | Graded cases per verdict |
| `pass_pct` | float \| null | PASS share in percent; `null` when no case of the row was graded |
| `ci_low`, `ci_high` | float \| null | 95% Wilson interval of `pass_pct` in percent |
| `ttft_p50_ms`, `time_p50_ms` | float \| null | Median time to first token and request time |
| `token_ratio_median` | float \| null | Median output-token ratio of the row's cases against the baseline; `null` without `runs[].token_ratio` |
| `over_1_5` | integer | Cases of the row over 1.5 times the baseline's tokens (`0` without a baseline) |
| `token_cut` | boolean | A case of the row was cut at the token cap (the table prints `≥` before the ratio) |

```json
"canary": [
  {"category": "Math base", "pass": 18, "warn": 0, "fail": 2, "pass_pct": 90.0, "ci_low": 69.9, "ci_high": 97.2,
   "ttft_p50_ms": 412.0, "time_p50_ms": 38100.0, "token_ratio_median": 1.34, "over_1_5": 6, "token_cut": false}
]
```

## `runs[].warnings`

What `--reference` said about judging this run, the text of the `warning:` lines on stderr without the prefix (`[]`
without a reference). The baseline's are in `comparison.baseline.warnings`. Other warnings stay on stderr only.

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
| `ref` | object \| null | Per-turn `--reference` comparison dict (keys below), else `null` |
| `compaction` | object \| null | Compaction fact retention `{"required", "found", "missing", "invented"}`, else `null` |
| `base` | object \| null | Only with `--compare-state`: the baseline's result of the same id (table below), `null` when it has none |

`ref` (`reference.judge`) has `ok` (`false` when the reference has no usable answer for this request, and then only
`label` and `match` follow), `label` (the reference run's model), `match` (the `--match` rule), `step`, `tools`,
`targets` and `calls` (booleans: the same first step, tool names, targets and calls as the reference), `first` (the
reference's first tool, `<text>` for a text answer), `text` (`true` when both answered in text and the text is the
same, `null` when the reference called tools), `tokens` (the reference's output tokens) and `sim` (argument similarity
0–1 when the tool names match, else `null`).

### `runs[].cases[].base`

The Base, ΔTime, ΔDecode and ΔPrefill columns of the report. It carries no reason or answer text.

| Field | Type | Description |
|---|---|---|
| `verdict` | string \| null | The baseline's verdict |
| `tool_names` | array \| null | Tool names the baseline called |
| `first_step` | string \| null | The baseline's first tool name, or `text` for a written answer |
| `same` | boolean | `true` when the Base column shows `=`: same verdict and the same tools |
| `total_ms` | float \| null | The baseline's total request duration in ms |
| `decode_tps` / `prefill_tps` | float \| null | The baseline's speeds in tok/s |
| `decode_estimated` / `prefill_estimated` | boolean | `true` when the speed uses the client clock |
| `delta_time_pct` | float \| null | This run's `total_ms` against the baseline's, percent |
| `delta_decode_pct` / `delta_prefill_pct` | float \| null | The same for the speeds, percent |
| `delta_decode_approx` / `delta_prefill_approx` | boolean | `true` when only one side's speed is an estimate (the report's `~`) |

## `runs[].comparison`

Present on each run when `--compare-state` is passed; `null` otherwise.

| Field | Type | Description |
|---|---|---|
| `common_requests` | integer | Number of request IDs present in both runs |
| `baseline_requests` | integer | Total requests in the baseline run |
| `run_requests` | integer | Total requests in this run |
| `baseline` | object | `{"run", "summary", "append", "warnings"}` for the baseline over common requests |
| `this` | object | `{"summary", "append"}` for this run over common requests |
| `deltas` | object | Per-metric deltas and significance tests (table below) |
| `verdict_changes` | array | `[{"id", "baseline", "verdict"}]` where verdicts differ |

`baseline.append` and `this.append` are the Prefill by append size rows of the report, over the common requests
(same keys as `runs[].append[]`; `runs[].append` keeps all of this run's requests).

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
| `tok_per_cycle` / `cycles_per_s` | object | percent | `{"pct"}` change of `summary.speculation` (no interval; omitted when a side has none) |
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
comma-separated. A row has no baseline: for the deltas join a baseline's own export on `id`.

Columns: `model`, `state_file`, `id`, `stream`, `kind`, `verdict`, `reason`, `ttft_ms`, `total_ms`, `prompt_tokens`,
`cached_tokens`, `tokens`, `decode_tps`, `decode_estimated`, `prefill_tps`, `prefill_estimated`, `tool_names`,
`matches_recorded`, `in_line`, `ref_ok`, `ref_step`, `ref_tools`, `ref_targets`, `ref_calls`, `ref_sim`.

With a `--own-compaction` row in the export, one more column follows: `own_summary`, `true` on every request whose
prompt would have carried the summary the model wrote at the compaction — the ones a halt or a context skip kept back
included, which the `verdict` column then says is `SKIP`. A run without it writes exactly these columns.

## `--leaderboard --report-format json`

With `--leaderboard`, the top-level document has `format`, `tool`, `leaderboard`
(`{"sort", "latest", "common", "reference", "match", "by_band", "metric"}`), and `groups[]`. Each group object carries
`suite`, `preset`, `fixture`, `selection`, `max_tokens` (the case suites' token cap, else `null`), `mode_requests`,
`max_requests`, `min_requests`, `common_requests`, `sampling_differs`, `reference_applied`, `tie_rule`, optional
`bands` (when `--by-band` is passed), and `runs[]`. Each item in `runs[]` contains `rank` (integer or `null` for the
reference run), `tied`, `is_reference`, `model_label`, `server_label`, `sampling`, `partial`, `req_marker` (`"*"`,
`"+"`, or `null`), `run` (`runs[].run` metadata), `summary` (`runs[].summary`), and optional `by_band` (when
`--by-band` is passed).
