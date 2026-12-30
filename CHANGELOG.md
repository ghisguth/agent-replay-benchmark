# Changelog

All notable changes to `agent-replay-benchmark` are documented here. Entries cover public behaviour (CLI flags, output
and state formats, fixtures).

## [0.2.8] - 2026-12-30

- Two more reference runs, both `coding-full` and each the first of a new model family: Muse-Glimmer-1.5-30B Q8_0 at
  reasoning effort xhigh, and NemoChonk-Nano-95B-A7B-Preview UD-Q8_K_XL. `fixtures/refs/` holds 18 runs of 7 models from
  5 families, and no turn draws all its reference answers from one family any more (9 did).
- Accepted first steps (behaviour change): 21 turns accept one or two more steps, so 119 of 469 turns accept more than
  the recording's own step (98 before). Compaction facts are 55 (were 56). Regrading the 89 runs shipped in 0.2.7 moves
  21 verdicts from WARN to PASS and changes 3 reasons; no PASS becomes WARN and no FAIL appears or disappears.
- Eleven more samples:
  - `coding-full`: Muse-Glimmer-1.5-30B UD-Q4_K_XL, Qwen4-35B-A3B UD-Q8_K_XL and its fine-tune ThinkingCap Q8_0 (all
    three at effort xhigh), the fine-tune Swift Q8_K_XL, and Qwen4-35B-A3B GSQ-RCO Q2_K_XL.
  - `coding-large`: Muse-Glimmer-1.5-30B Q8_0 and UD-Q4_K_XL (effort xhigh) and Q4_K (MacBook Air M4 32GB),
    NemoChonk-Nano-95B-A7B-Preview UD-Q8_K_XL, UD-Q4_K_XL and UD-IQ3_XXS.

## [0.2.7] - 2026-12-13

- Maintainer tools and CI: `make check` gains Markdown wrapping (`tools/check.py wrap`) and a tests-fail-at-base
  gate; RED check-task logs are kept in `arb/red/`; the arb-* agent workflow (skills, subagent definitions and
  AGENTS.md) is updated for OMP.
- Discovery and `--discover` round the context size the way the run header does (an 868,000-token window shows
  `848k` in both, not `847k` in discovery).
- A `depth-1m-full` sample run: Qwen4-35B-A3B UD-Q8_K_XL on Splash 1.7.7, 33 PASS up to 793,333 real tokens, cold
  prefill from 1,125 tok/s at 8k to 719 tok/s at 1M, 2 h 47 min of requests.

## [0.2.6] - 2026-12-06

- The depth suite reaches 1M tokens:
  - Five more sizes beside the base six: 256k, 384k, 512k, 768k and 1M nominal (`DP_1024K_P50`; the Depth table says
    `1M`). Fifteen more opening lines keep every case's first line unique.
  - New presets `depth-1m` (the 11 sizes from 8k to 1M, needle at 50%) and `depth-1m-full` (all 33 cases). A bare
    `--suite depth` and `--preset depth` still run the same 18 base cases with the same verdicts and header. A size
    above the server's context or `--max-context` is a SKIP row with its reason.
  - A 1m-tier run records `depth_tier` in its header's `selection`, and `--leaderboard` groups the tiers apart.
  - A case over 1 MiB of prompt text is generated on demand and not kept in memory (the 1M prompts are about 3 MB).
- Depth time budget per size, with the prefill outside the runaway clock (behaviour change): a depth case gets a
  prefill allowance of its size estimate at 100 tok/s, times 1.5, never under 600 s (1M: 3.9 h). The answer clock
  starts at the first token: 120 s with thinking off (was 600 s counted from the request) and 1800 s with
  `--thinking on`. A prefill past its allowance ends as a timeout. Replays and other suites keep their clocks.
- Exact prompt counts for depth cases: when the server offers a counting route, every depth case is counted before it
  is sent (Splash `/v1/chat/completions/count_tokens`, llama.cpp `/v1/chat/completions/input_tokens`, else
  `/apply-template` + `/tokenize`). One dim line above each model's table says which:
  `prompt tokens of <model>: counted by the server (<endpoint>)`, or `~ estimate (...)` with the reason. With a count,
  the SKIP check and the prefill allowance use it, SKIP reasons drop the `~`, and the result line stores
  `prompt_tokens_counted` (Schema 1 compatible). This adds one or two count requests per depth case.
- `--depth-warm` probes are now a follow-up turn (the cold messages, an assistant `Noted.`, then the warm question), so
  the server can serve the whole cold prompt from cache; the old probe recomputed everything on 14 of the 33 cases on
  Splash with a hybrid model. A probe under 80% cached is a WARN with a new `cold_probe` note and is left out of the
  Cached TTFT column. An older `--depth-warm` state regraded with this build can gain `cold_probe` WARNs; no shipped
  state holds probes.
- Per-run cache isolation on Splash, on by default (behaviour change against older Splash states): every run, every
  `--repeat` pass and every `--parallel` clone stream sends its own `cache_salt`, so each starts as cold as a fresh
  server while requests inside one run still share cache. New `--cache-salt on|off`. The header records
  `request.cache_salt` (also in the JSON report's `runs[].run.request`), the Run section's Sampling line says
  `cache isolated`, and `--resume` sends the salt the header recorded (none when it recorded none). On Splash a
  salted `--repeat` pass is no longer marked a warm cache start, and a clone stream's prompt is no longer changed by a
  marker line, so its quality figures are comparable with normal runs. No other server gets the field: llama.cpp
  accepts and ignores it.
- On llama.cpp the depth cold cases (`DP_`) send `cache_prompt: false`, so they compute their whole prompt; the warm
  probes, the warmup, the count requests, replays and other suites never send it.
- Recorded server responses for the count routes (Splash and llama.cpp) and for `cache_salt` / `cache_prompt`
  (Splash 1.7.6-m1 and 1.7.7, llama.cpp b12881) are in `tests/data/` and documented in `docs/servers/`.
- `tools/mock_server.py` gains `--n-ctx` and `--count-tokens`.
- Draft acceptance is now shown for llama.cpp (and MTPLX) runs, read from `timings.draft_n` and `draft_n_accepted`;
  stored states regrade with no change.
- Five more `coding-large` sample runs (conv-3): Qwen4-35B-A3B UD-IQ1_S (58 PASS, 0 WARN, 0 FAIL), UD-Q4_K_XL
  (57/1/0) and UD-Q8_K_XL on llama.cpp (57/0/1, one runaway answer; the same quant as the Splash reference),
  mlx-community 3bit (37/21/0, invented tool arguments and repeated thinking, kept as a negative example),
  and Ternary-Bonsai-2.5-27B PQ2_0 (57/1/0, a new model family).
- A SKIP counts in the `By context` band of the prompt it would have sent, not in `0-32k` (a fix; behaviour change for
  the table and the JSON by-band figures of a state with SKIPs). A replay SKIP uses its recorded size; a generated
  case's SKIP now stores `prompt_tokens_counted` or `prompt_tokens_est`, and an older depth SKIP is banded by the
  estimate of its nominal size. Verdicts and reasons do not change.

## [0.2.5] - 2026-12-04

- The release build of 0.2.4 failed on the wheel size guard: `tools/check_wheel.py` now allows 7 MB (the wheel is
  5.8 MB; it ships every reference run and baseline). The Docker release job (`tools/ci_container.sh install`) now
  builds the wheel and checks it with `check_wheel.py` before installing it. No change to the package content, grading
  or formats.

## [0.2.4] - 2026-12-04

- New `--resend-skipped` (with `--resume`): sends the cases stored as SKIP again, for instance after restarting the
  server with more context, and leaves every other graded case alone. Not with `--own-compaction`.
- Baseline matching by family, for the token view of a canary, math or reasoning run:
  - A baseline of another model version is never a near match: `near` needs one side to name no version
    (`Qwen-27B`, `Ornith-122B`), so `Qwen3.6-27B` no longer finds the `qwen3.8-27b` baseline, and Qwen3.6-35B-A3B and
    Qwen4-35B-A3B no longer find each other.
  - New tier `partial`, between `contains` and `near`: a run that names only some of a baseline's sizes
    (`Qwen4-35B` for `qwen4-35b-a3b`) finds the baseline of its own version before another version's near match.
  - New tier `vendor`, between `near` and `weak`: a run that names no model size (`Ornith`, `Ornith-1.5`) finds the
    shipped baseline of its vendor when only one family of that vendor is shipped.
  - A near or weak match with several families of one vendor takes the vendor's highest version (`Qwen-35B` and `35B`
    find `qwen4-35b-a3b`).
  - JSON `runs[].token_ratio.baseline.match` can now be `"partial"` or `"vendor"` (`format` stays 1).
- An oMLX `oQ` quant tag (`oQ2`, `oQ3e`, `oQ4`, `oQ8`) is the quant, not part of the model family:
  `mlx-community/Qwen4-35B-A3B-oQ3e-mtp` is family `qwen4-35b-a3b-mtp` with quant `oQ3e`, and its canary run finds the
  Qwen4-35B-A3B baseline (tier `contains`).
- `make bootstrap` upgrades pip inside `.venv` before the editable install.
- References: `fixtures/refs/` holds 16 runs (was 12), 7 of them `coding-full` (was 4), of 5 models (was 3) from 3
  families (was 2): Qwen3.8-27B, Qwen3.8-Flash-Next, Inkling-2-Mini and the new Qwen4-35B-A3B and Ornith-1.5-122B.
  `fixtures/conv-3.checks.json` is rebuilt from them:
  - Qwen4-35B-A3B UD-Q8_K_XL on `coding-large` (conv-3, 58 requests: 58 PASS) and `coding-full` (470 requests: 466
    PASS, 4 WARN, 0 FAIL; the compaction keeps 50 of 56 facts, none invented). It is a model of its own, voting apart
    from `qwen3.8-27b` and the others; the second run adds turns, not a model.
  - Ornith-1.5-122B UD-IQ3_XXS on `coding-full` (470 requests: 448 PASS, 21 WARN, 1 FAIL; the compaction keeps 48 of
    56 facts). It is the first reference of a third family: the turns whose reference answers all come from one
    family fall from 411 to 9. A reference FAIL or broken WARN never widens a step.
  - Qwen3.8-Flash-Next Q8_0 on `coding-full` (470 requests: 455 PASS, 15 WARN, 0 FAIL; 262144 context, temperature
    not sent). It is the recording's own model, so it adds turns, not a model.
  - Effect on grading, measured by regrading the 78 state files shipped in v0.2.3 (references, baselines and samples)
    with both trees: 38 verdicts go from WARN to PASS (a second model took a step the recording did not) and 9 reasons
    change; no PASS becomes WARN and no FAIL appears or disappears. The turns that accept more than the recording's
    own step rise from 58 to 98 of 469. The compaction facts fall from 60 to 56 (`count` facts 12 to 7), so shipped
    compaction runs now score against 56 facts.
- Canary baselines (`fixtures/baselines/` holds 15 runs, was 10): Qwen4-35B-A3B UD-Q8_K_XL, no effort sent (60/60
  PASS, the model's default, high) and at reasoning effort low, high and xhigh (60/60 PASS each), so a Qwen4 run that
  sent an effort finds the baseline of that effort; output tokens: low 14,298, default 18,694, high 18,857, xhigh
  18,823. Ornith-1.5-122B UD-IQ3_XXS (60/60 PASS, no effort sent), which is not full precision, so the report says so;
  the UD-Q2_K_XL run is kept as a sample. No shipped run's baseline changes.
- New samples (`fixtures/samples/` holds 67 runs, was 56), for comparison only:
  - Qwen4-35B-A3B on `coding-large`: unsloth MLX 4bit on an M2 Max 64GB (58 requests: 56 PASS, 2 WARN, 0 FAIL; decode
    79 tok/s p50, about 18% above the UD-Q8_K_XL reference on the same server) and on a 32 GB MacBook Air (57 PASS,
    1 WARN, 0 FAIL); oQ3e-mtp on the M2 Max (58 PASS) and on the Air (55 PASS, 3 WARN, 0 FAIL: decode about 57% and
    prefill about 76% below the M2 Max); mlx-community 4bit on the M2 Max (55 PASS, 3 WARN, 0 FAIL; decode 86 tok/s
    p50, the fastest of the Qwen4 quants on that server).
  - Qwen4-35B-A3B on `canary` (MLX 4bit on the Air, 60/60 PASS) and `vision` (UD-Q8_K_XL, 11/11 PASS).
  - Ornith-1.5-122B on `coding-large`: UD-Q2_K_XL (57 PASS, 1 WARN, 0 FAIL) and UD-IQ3_XXS (56 PASS, 2 WARN, 0 FAIL),
    and UD-Q2_K_XL on `canary` (60/60 PASS).
  - Qwen3.8-Flash-Next Q8_0 on `vision` (11/11 PASS), the full-precision comparison for the low-quant Flash-Next
    vision samples (IQ1_S, Q2_0) through `--compare-state`.

## [0.2.3] - 2026-12-01

- New reference run: Qwen3.8-Flash-Next Q8_0 on `coding-large` (conv-3, 131072 context, no subagents; 55 PASS, 3 WARN
  off pattern, 0 FAIL). `fixtures/refs/` now holds 12 runs and `fixtures/conv-3.checks.json` is rebuilt from them.
- Effect on grading: a single turn changes verdict. `R033_main_e0_t032` accepts a `plan` first step now (a
  `todo` call after the recorded `bash`), so one shipped Qwen3.8-27B Q8_0 run moves from WARN off pattern to PASS. The
  reason text of five other shipped runs now lists `look/plan` as the reference steps. No FAIL appears or disappears.

## [0.2.2] - 2026-12-01

- `--leaderboard` keeps case-suite runs of another token cap in separate groups (a canary run at the 4096 cap of
  0.2.1 and one at 8192 are no longer ranked together); the group title names the cap (`canary · cap 8192`) and the
  JSON group carries `max_tokens`.
- Canary suites: 10 harder cases per domain. `math` is now 30 cases (`MT21`-`MT30`: the longest GSM8K-Platinum
  solutions with a whole-number answer) and `reasoning` 30 (`RS21`-`RS30`: seven-object tracking and logical deduction,
  and multistep arithmetic from BIG-Bench Hard); `canary` is 60. `MT01`-`RS20` are unchanged (a test pins their
  text). Option answers now accept `(A)`-`(G)`, and multistep arithmetic is graded as an integer that may be negative.
- The canary block has a row per domain and tier (Math base, Math hard, Reasoning base, Reasoning hard) and also shows
  under `--suite math` and `--suite reasoning`; states from before the hard tier render their two base rows.
- The answer cap of every canary case is 8192 tokens (was 4096), whatever `--thinking` says, recorded in the header's
  `request`. 0.2.1 results at the 4096 cap are not comparable for cases that were cut off at it.
- The hard tier has not been calibrated against real engines yet.
- The canary reads an answer wrapped in one tag pair (`FINAL: <answer>False</answer>`), and a reply cut at the token
  cap before any `FINAL:` line says `cut at N tokens before a FINAL line` instead of `no FINAL answer found`.
- Token inflation against a baseline: a canary, math or reasoning run (live or `--state`) finds a shipped
  high-precision run of the same model family in the new `fixtures/baselines/` by itself and reports its output
  tokens against it: `Tok x` and `>1.5x` columns, a `tokens vs baseline: ...`
  line and a warning at a median of x1.20 or more than a quarter of the cases over x1.5. Information only: no
  verdict changes. `--no-baseline` turns the lookup off; a `--compare-state` file is the baseline instead, so
  existing `--compare-state` canary runs gain the columns too. A baseline of another `--thinking` setting,
  reasoning effort or token cap is not picked; a `--compare-state` one warns. New: gate metric `token_ratio`
  (absolute rules), JSON `runs[].token_ratio` (`format` stays 1),
  `make add-baseline FILE=states/run.jsonl` (`tools/add_ref.py --baseline`), and the model family key
  (`state.model_key`) now also drops `UD-*`, `IQ*`/`PQ*` quants and `mixed-N` tags (`flint-mixed-3-4bit` is `flint`).
  Shipped baselines, all full precision: Qwen3.8-27B, Inkling-2-Mini and Qwen3.6-35B-A3B at UD-Q8_K_XL, and
  Qwen3.8-Flash-Next and flint at Q8_0.
- New samples: the first `depth` run (Qwen3.8-Flash-Next UD-IQ1_S, thinking off), a Qwen3.8-27B UD-Q8_K_XL canary
  run, and a Qwen3.8-27B canary quant ladder of seven runs (see `docs/results.md`): accuracy and tokens stay flat down
  to UD-IQ2_XXS and fall off at UD-IQ1_M.
- The HTML report shows the canary tiers and the token view (baseline, median, p90, cases over x1.5, warning) of a
  canary, math or reasoning run; the JSON report has them as `runs[].canary` (`format` stays 1).
- The automatic baseline of the token view matches by tiers when no shipped baseline has the run's family: contains
  (`ukisai/Swift-1.5-Qwen3.8-27b` finds `qwen3.8-27b`), near (same vendor, another version: `qwen3.6-27b` finds
  `qwen3.8-27b`) and weak (only a size or the variant words in common: `Ternary-Bonsai-2-27B` finds `qwen3.8-27b`,
  used only when one shipped family qualifies, else the report says `no baseline: ambiguous weak match (...)`). The
  baseline line names the tier, and JSON `runs[].token_ratio.baseline` gains `match` and `match_on`. The model family
  key reads a Hugging Face cache id (`mlx-community--Qwen3.8-27B-4bit`) and an Ollama size tag
  (`qwen3.8:27b-mlx-256k`) as `qwen3.8-27b`.
- Added `coding-large` samples of Qwen3.6-35B-A3B (UD-Q8_K_XL) and flint (Q8_0) (temperature 0, no subagents,
  131072 context).

## [0.2.1] - 2026-11-30

- Suites: `math` (GSM8K-Platinum), `reasoning` (BIG-Bench Hard) and `canary` (both), each with a preset of the same
  name. They are exact-answer cases graded by validators, meant as a quick smoke check for quantisation damage (the
  baseline still needs calibration: most quants of a model score 39 or 40 of 40). The report gains a canary breakdown
  block, and the model's answer is read from its last `FINAL:` line; for yes/no and True/False tasks a right answer
  followed by its reason (`FINAL: No, she lies.`) counts, unless the reason holds the opposite word. The data and its
  licences are in `THIRD_PARTY_NOTICES.md` (GSM8K-Platinum, BBH: MIT).

- Suite `vision` (`--suite vision`, preset `vision`): five cases drawn in pure Python (OCR, colour count, bar chart,
  grid, two-image diff) and six real photo and screenshot cases `VS06` to `VS11`, one of them stored with an EXIF
  orientation (`VS08`). It checks a small set of facts, not general perception. A server that refuses images ends the
  suite with `vision not supported by server/model: ...` and the rest skipped; the llama.cpp wording was observed from
  b12881. Error messages never carry image data. `tools/mock_server.py` gains `--no-vision`.

- Grading and output: `toolcall` `TC01` accepts the breaking-change `!` of Conventional Commits, and `TL01`, `TL02`
  and `TL04` no longer fail every model; a run says when `--thinking off` was ignored; `depth` stops with a message
  when the model thinks despite thinking off, instead of grading an hour of empty answers; the prefill speed is shown
  only from 17 new tokens and a cache hit shows a dash, in the live run and a reloaded state alike.

- Fixes: Ctrl+C under `--parallel` ends as an interrupt (exit 130), and `--ca-file` expands `~`, a bad CA file is an
  error instead of a server that looks down.

- References and samples: the Inkling-2-Mini UD-Q8_K_XL `large` run is a reference, the first non-Qwen family, and
  eleven canary and vision sample runs join `fixtures/samples` (comparison only).

- Maintainer tools and CI: `make start-task` and `make check-docker`, `tools/build_canary_data.py` and
  `tools/build_vision_assets.py`; Windows runs in CI again.

## [0.2.0] - 2026-11-29

- Suites: `toolcall` (a tool-call stress suite, validator-graded) and `depth` (generated needle cases at six sizes from
  8k to 192k with the code planted at 10%, 50% and 90%, graded by validators alone; `--depth-warm` adds a cached-TTFT
  probe, `--max-context` skips the sizes that do not fit). The haystack is sized at 3.2 characters per token with at
  most two short numbers per line, so a one-token-per-digit tokenizer no longer pushes the 32k case past 32768; depth
  states made before this change are not comparable size for size. Every case has a validator, a cache-hit cold
  prefill is a depth WARN, and leap-year prose is accepted in `TL10`.

- Reports and grading: `Anomalies by kind`, intervals and paired significance in Metrics, a depth trend test, reasoning
  share and loop detection (`--save-reasoning` stores the reasoning text), stream chunk gaps and time to first answer,
  cache efficiency and cache-miss reporting, reference-free context checks (edits against seen text, paths), accepted
  first-tool and target-level agreement, and compaction fact retention and invented identifiers (WARN below 0.70,
  FAIL below 0.30).

- Run control: `--seed N` and `--repeat N` (separate `_r1`, `_r2`, ... state files, a repeat summary and a
  `deterministic: yes/no` line at temperature 0), `--noise-floor FILE` (self-agreement of repeated runs, with
  `tools/noise_floor.py`), `--gate RULE` (exit code 3 on a failed rule), `--leaderboard` with `--sort`, `--latest`,
  `--common`, `--by-band` and `--metric`, `--own-compaction` (continue on the model's own compaction summary, never
  the recorded one), and `--report-format json` with `--export-cases FILE.csv` (`docs/report-json.md`). The JSON
  document is at parity with the TUI report, additive keys only (`format` stays `1`): per-case baseline columns,
  `depth_trends`, `anomaly_problems`, shares with Wilson intervals, `reference_shares`, `speculation`,
  `recorded_context` and the judging warnings.

- Fixtures and vocabulary: fixtures are addressed by name (`--fixture`, `--list-fixtures`), and tool categories,
  targets, context checks and chat rendering come from a `vocabulary` block of the checks sidecar (built-in `omp`,
  `claude-code` and `codex`; the last two are unverified until a real recording exists). `tools/build_checks.py` keeps
  hand-written sidecar keys and warns about recorded tools the vocabulary does not cover; the shipped sidecar of
  `conv-3` describes it, and `--reference` reports the reference set and warns when it is one model family.

- Load mode: `--parallel N` runs up to N streams concurrently (replay suites only) with `--parallel-streams`, and the
  report gains a Load section on batching throughput, slot contention and cache behaviour.

- HTML report: `--html` writes a self-contained report with SVG charts.

- `--export-state NAME` (with `-o`, `--no-device`, `--no-answers`) writes a scrubbed copy of a saved state for sharing:
  host names replaced, argv paths shortened, every header and resume record and every path option scrubbed, Windows
  home paths included, then a PII scan; it refuses a run manifest and never overwrites its source.

- Run manifest: a live run over several models writes `<stamp>_run.json` (an index only, every state file stays valid
  alone) and `--resume MANIFEST` re-sends only what is missing or failed in each model's state. A `--repeat` manifest
  names its pass files; a missing one warns, and an old `--repeat` manifest warns and skips finished passes instead of
  rerunning them.

- `--api-key` in every spelling is dropped from the argv saved in state headers, resume records, run manifests and
  `--export-state` output: argparse abbreviations such as `--api-k KEY`, `--api=KEY` and `--a` no longer reach a saved
  file, and states written by earlier releases lose their key on load. `tools/add_ref.py` refuses a header with any
  spelling.

- Shell parsing: one tolerant scanner, `bench/shell.py`, serves the vocabulary and the context checks. Redirects such
  as `2>/dev/null` no longer count as a written path, shell keywords and comment leaders are no longer programs, and
  commands inside `$(...)`, `xargs`, `find -exec` and `bash -c` are now seen. A golden corpus pins the parsing and the
  conv-3 tool categories.

- Docs: the README is split into `docs/` (`methodology.md`, `results.md`, `comparing.md`, `states.md`, `fixtures.md`,
  `design.md`, `capture-traces.md`, `report-json.md`, one page per server in `docs/servers/`), a logprob agreement
  research doc, and a shorter `AGENTS.md`.

- Mock server flavours: `tools/mock_server.py` answers as splash, kapitsa and omlx as well, so detection and telemetry
  can be tried offline; `--vary-on N` makes it vary its answers.

- Development: CI tests Linux on Python 3.9 to 3.14, macOS and Windows, once with an ASCII console, and checks the
  built wheel (contents, size, a clean install); `make coverage` prints a per-module coverage table (coverage.py is a
  pinned dev extra, never a runtime dependency); tests share `tests/helpers.py` and live in the file of the module they
  exercise. stdout and stderr now replace characters their encoding cannot carry instead of raising.

- `--noise-floor` labels stem gzipped states (`.jsonl.gz`) like plain ones.

- Smaller install: the shipped reference runs and samples are gzipped (`*.jsonl.gz`), so an installed copy takes about
  3.6 MB instead of 15 MB, and the wheel (3.8 MB before) carries every reference run but only the `quickstart` samples
  (2.7 MB); the `large` and `full` samples stay in the git repository. States are read from `.jsonl` or `.jsonl.gz`
  alike (`name`, `name.jsonl` and `name.jsonl.gz` are one name, a plain file beside a gzipped one wins); the sha256
  a header records for a gzipped reference is that of its decompressed content; writing and `--resume` stay plain JSONL
  (a gzipped state is refused there with a hint to gunzip it). `tools/add_ref.py` gzips what it adds, the same bytes
  every time. A name missing in an installed copy points at the repository's `fixtures/samples/`. The source
  distribution now carries `tools/`, `docs/` and `Makefile`, never `states/` or `sources/`; `docs/images/demo.gif` was
  re-encoded from 6.0 MB to 1.4 MB.

- Sidecars found by sha256: a fixture's `.checks.json` is looked for by name first, then among the sidecars in
  `fixtures/` for one whose `fixture_sha256` is the fixture's, so a renamed copy of a shipped fixture grades with the
  expectations of its content. A fixture no sidecar matches grades without expectations and says so once on stderr
  (`warning: <fixture>: no sidecar matches its sha256 (…); grading without expectations`), never for `judge` or the
  case suites; a sidecar under the fixture's own name carrying another fixture's sha256 is no longer read in part.

- Capture any agent: `tools/capture_fixture.py` builds fixture v1 from a `tools/proxy.py` capture directory — chat
  payloads only (side calls and requests whose response carried no answer at all listed with reasons, `--keep` /
  `--skip` on the system prompt's first line, a missing `--names` file or a bad regex reported on one line), streams
  separated by the request's whole system message and grouped by prefix extension of the message list (longest chain
  = `main`, the rest named by a slug of their redacted first message), an epoch restart declared only where the new
  epoch's first message carries an earlier turn's answer — a paraphrased handover starts a new stream instead —
  `prompt_tokens` an estimate of the request body when the response carried no usage, captured token counts kept with
  `--recount ENDPOINT` as an explicit step, and a redacted `NAME.checks.json` sidecar starter (tool names with call
  counts, a guessed `vocabulary` block, `fixture_sha256`); `check` rebuilds every payload, verifies prefix
  consistency and rescans the fixture and the sidecar beside it. Redaction and the PII rescan are one shared module
  now, `tools/redaction.py`, used by all fixture builders, and its rules rewrite every home-directory spelling —
  `/Users/…`, `/home/…` and `~/…`, except the rescan's allowlisted placeholders `~/.omp` and `~/path` — into one
  neutral one; the message pool key those builders share is
  `tools/fixture_pool.message_key`. `docs/capture-traces.md` opens with the proxy path; the omp session path is its
  second section. `tools/omp_fixture.py build-proxy` is retired: it prints one `error:` line pointing to
  `tools/capture_fixture.py build` and exits 2.

- `Anomalies by kind` table above the anomaly list (runs with six or more `WARN`/`FAIL` requests): one row per reason
  code with its request count, its share of the requests that ran, the context bands and stream groups it falls in and
  the first case that showed it, plus `Base` and `Δ` columns against the `--compare-state` baseline, and a second table
  of the recurring problems behind the kinds (a `schema` note's individual problems, the kind of difference behind a
  `--reference` `ref_diff` note). A band or stream group with no anomaly gets no column, and the ones the terminal is
  too narrow for are named in a `3 band and stream columns shown on wider terminals: 128-160k, …` note (markdown has
  no width limit and shows every column). The anomaly list then keeps every `FAIL` and the first three requests of
  each `WARN` kind; `--all-anomalies` lists them all again. `--report-format json` gains `runs[].summary.anomaly_kinds`
  and `tools/triage_states.py` a per-kind line under each file's verdicts.
- `--reference`: emit per-target temperature warnings, warn when `thinking` or `reasoning_effort` differs from the
  picked reference, and add a coverage note under `vs reference` when more than 10% of judged turns lack a reference
  answer.
- Saved-run fixture lookup: search `--fixture FILE`, `fixtures/`, the state file's directory, and the current directory
  by fixture name and SHA-256, with separate warnings for missing vs changed fixtures; `--fixture` also applies to
  `--compare-state` and `--reference` runs, and a SHA-256 mismatch with `--state` is refused naming both digests.
- Token fallback and runaway cap: count tool-call argument characters when a server omits completion token counts or
  generates a runaway tool call.

## [0.1.1] - 2026-11-11

- Added `--reference FILE` and `--match step|targets|calls|exact` to judge a live run, `--state` run, or
  `--compare-state` baseline against a single reference run, adding a `vs reference` summary line and per-turn
  agreement rows (including `Same calls by first tool` and `Same targets by first tool`) to Metrics.
- Added `--thinking on|off` to send `chat_template_kwargs.enable_thinking` (overriding the recorded
  `enable_thinking: true`).
- Changed the default states directory for installed runs (`pipx`/`pip`) to `$XDG_DATA_HOME/replay-bench/states`
  (`~/.local/share/replay-bench/states`, or `%LOCALAPPDATA%\replay-bench\states` on Windows) while keeping `states/` in
  a source checkout, added `REPLAY_BENCH_STATES_DIR`, and added `./states` as a name-lookup fallback for 0.1.0 runs.
- Added Qwen3.8-27B temperature-0 reference runs (`UD-Q8_K_XL` and `Q8_0`, thinking on and off) to `fixtures/refs/`
  (updating `fixtures/conv-3.checks.json`) and matching 4-bit quant runs to `fixtures/samples/`.

## [0.1.0] - 2026-11-09

- Initial public release of `agent-replay-benchmark` (`replay-bench` / `replay_bench.py`, Python 3.9+, standard library
  only).
- Suites and presets: `smoke`, `sanity`, `coding` (`fixtures/conv-3.json.gz`, 470 requests up to 231.1k prompt tokens),
  and `judge` (`fixtures/judge.json.gz`); presets `quickstart`, `small`, `medium`, `large` (`128k`, default), `xlarge`
  (`236k`), `compaction`, `main`, `full`, `judge`, `smoke`, `sanity`; selection flags `--max-context`,
  `--no-subagents`, `--turns`, `--test`, `--fixture`, `--dry-run`.
- Report formats (`--report-format`): `tui`, `markdown`, `chat`, `chat-compact`, with `--icons`, `--no-nerd-font`, and
  `--no-mdcat`.
- Schema 1 JSONL state files with `--state`, `--compare-state`, `--resume`, `--state-file`, `--no-save-state`,
  `--run-note`, and `--server-version`.
- Server detection, native telemetry, and prefill progress for llama.cpp, Splash, Kapitsa, MTPLX, Ollama, LM Studio,
  OMLX, mlx-dspark, mlx_lm.server, and generic OpenAI-compatible servers (`--discover` / `--list`, `--endpoint`,
  `--model`, `--first-model`, `--api-key`, `--ca-file`, `--insecure`).
- Initial reference runs in `fixtures/refs/` (6 runs) and sample runs in `fixtures/samples/` (24 runs).

[Unreleased]: https://github.com/ghisguth/agent-replay-benchmark/compare/v0.1.1...HEAD
[0.1.1]: https://github.com/ghisguth/agent-replay-benchmark/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/ghisguth/agent-replay-benchmark/releases/tag/v0.1.0
