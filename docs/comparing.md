# Comparing runs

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
  - `Base`: Baseline action: `=` when the first action matches the baseline; otherwise shows a verdict glyph and the
    baseline's action (e.g. `✅ todo`, `⚠️ bash`).
- **Summary delta rows**: The case table, Metrics table, and context breakdown tables display a `Δ` row or column
  comparing the candidate to the baseline.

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

(An installed copy carries the references and the `quickstart` samples only; for the `large` samples use a git
checkout.)

Each argument resolves as a file path, directory, glob, or substring in the states folder, `./states`,
`fixtures/refs/`, and `fixtures/samples/` (with no names, every state in the states folder is loaded). Comparable runs
(same suite, fixture SHA-256, and selection, and for case suites the token cap) share a table headed by the
selection and request count; runs that differ in temperature or thinking stay in the same table with a note that
agreement figures across sampling settings are not comparable.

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
`call 2 read: other file (a.cs vs b.cs)`, `call 1 bash: other programs (grep, ls vs cat)`, `3 calls vs 2`,
`text differs`). Broken answers stay FAIL (empty, cut at the cap, invalid tool call, loops), and a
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
figures. Runs that isolate with `cache_salt` (Splash; `docs/servers/splash.md`) are the exception: each pass carries
its own salt and starts cold, so no pass is marked a warm start. At the end, a repeat summary prints per-pass
`P/W/F` and agreement shares plus pairwise agreement across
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
- `clone` (default when there are no subagents): runs `N` copies of the main stream. A server that isolates by
  `cache_salt` (Splash; `docs/servers/splash.md`) gives each copy its own salt and leaves the prompt unchanged, so
  quality figures of clone runs are comparable with normal runs. Other servers give each copy a distinct first-line
  marker in the system prompt so they do not share a cache prefix; because this alters the prompt by a few tokens,
  quality figures of clone runs on them are not comparable with normal runs.

```
replay_bench.py --endpoint http://localhost:8080/v1 --preset full --parallel 3
replay_bench.py --endpoint http://localhost:8080/v1 --suite judge --parallel 3 --parallel-streams clone
```

A parallel run adds a `### Load` section to the report with wall time vs sequential sum (speedup), aggregate output and
new-prompt throughput, a contention curve (decode tok/s p50, TTFT p50, and cache hit rate by in-flight count), and
HTTP 429/503 load errors and retries (a request that still got 429/503 after its last retry counts as a load error),
and the count of cache switch misses: requests sent while others were in flight whose cache hit rate fell sharply below
the previous request of the same stream. `--report-format json` carries the same numbers as `runs[].summary.load`.

`--resume` of a parallel run continues the clock from the last finished request of the loaded results, so the pause
between the two invocations does not count as wall time. Ctrl+C stops every stream within one shared deadline (about
2 s); a request that finishes after that is left out of both the report and the state file, and `--resume` sends it
again.

Comparing a parallel state against a sequential one with `--compare-state` is allowed with a note that per-request
speeds reflect concurrent load. Parallel runs are excluded from `build_checks.py` references and `add_ref.py` refuses
them without `--sample`.

---

## Token inflation against a baseline

A damaged quant often still answers correctly but thinks for longer. A canary, math or reasoning run (live or `--state`)
therefore compares its output tokens (reasoning included) with a baseline run of the same cases: the `--compare-state`
file when given, else a shipped high-precision run of the same model family in `fixtures/baselines/`, found by itself.
The family is the model id without org, `:tag`, format and quant words (`unsloth/Qwen3.8-27B-GGUF:UD-IQ1_S` and
`mlx-community/Qwen3.8-27B-4bit` are both `qwen3.8-27b`; so are the Hugging Face cache id
`mlx-community--Qwen3.8-27B-4bit` and the Ollama tag `qwen3.8:27b-mlx-256k`). When no shipped baseline has the run's
own family, the lookup tries looser matches by the parts of the family key (vendor, version, size tokens such as `27b`,
and variant words such as `flash next`), best first, and the first tier with a candidate wins:

| Tier | Rule | Example run -> baseline |
|---|---|---|
| exact | the same family key | `Qwen3.8-27B-4bit` -> `qwen3.8-27b` |
| contains | the run's name holds every part of the baseline's family (the vendor with its version may stand anywhere) | `ukisai/Swift-1.5-Qwen3.8-27b` -> `qwen3.8-27b` |
| partial | the same vendor and version, and a run that names only some of the baseline's sizes (`35b` of `35b-a3b`), so the run's own version beats another version | `Qwen4-35B` -> `qwen4-35b-a3b` (not `qwen3.6-35b-a3b-mtp`) |
| near | the same vendor, one side naming no version (two different versions are two models and never match), and a shared size or the baseline's variant words | `Qwen-27B` -> `qwen3.8-27b` |
| vendor | the same vendor, the same version or one side without, and a run that names no size | `Ornith-1.5` -> `ornith-1.5-122b` |
| weak | another or no vendor, and a shared size or the baseline's variant words | `Ternary-Bonsai-2-27B` -> `qwen3.8-27b` |

A vendor or weak match is used only when exactly one shipped family qualifies (a weak match whose families share a
vendor also takes the one family that holds that vendor's highest version: `35B` finds `qwen4-35b-a3b` over
`qwen3.6-35b-a3b-mtp`, and so does a near match: `Qwen-35B`); with several the baseline line says
`no baseline: ambiguous weak match (a, b)` (`vendor` for a vendor match) and the run has no token view. A looser
tier shows in the baseline line (`(shipped, contains qwen3.8-27b)`,
`(shipped, partial match qwen4-35b ~ qwen4-35b-a3b)`, `(shipped, near match qwen-27b ~ qwen3.8-27b)`,
`(shipped, vendor match ornith-1.5 ~ ornith-1.5-122b)`,
`(shipped, weak match on 27b)`) and in JSON
`runs[].token_ratio.baseline.match` and `match_on`. The request rules below apply at every tier.
No baseline is picked when the run is the baseline's own model, when its `--thinking` setting, its token cap or its
reasoning effort differ from the baseline's (a think-off run against a think-on baseline would read as deflation; an
effort that was not sent matches only a baseline that sent none, temperature is ignored; the one exception is a run
that sent `medium` with no `medium` baseline: it takes a baseline that sent none, since medium is the usual server
default, and the baseline line says so), or when no family matches; `--no-baseline` turns the lookup off, and an
explicit `--compare-state` is still the baseline of the token view, even when it asked differently: the baseline line
is then followed by `warning: baseline asked differently: max_tokens: 4096 vs 8192` (baseline vs run, an unset value is
`null`). The picked baseline never becomes the comparison of the Base and Δ columns or the Metrics table: those stay
`--compare-state` features.

The canary block gains two columns per row, `Tok x` (the median of the ratio run tokens ÷ baseline tokens over the cases
both answered; a `≥` in front when a case of the row was cut at the cap, which counts at the cap) and `>1.5x` (cases
over 1.5 times the baseline). Under it, the baseline line, the summary and, when the median is at least x1.20 or more
than 25% of the cases are over x1.5, a warning:

```
baseline: Qwen3.8-27B-GGUF:UD-Q8_K_XL canary (shipped, same family qwen3.8-27b)
tokens vs baseline: median x1.36, p90 x2.51, 26/60 cases over 1.5x (1 cut, counted at the cap)
token inflation: this run thinks much longer than its baseline (possible quant or kernel damage)
```

A baseline whose quant is narrower than 8 bits adds `baseline is not full precision (Q2_0)` to the first line. It is
information only: no verdict changes. `--gate token_ratio<=1.2` gates the median (absolute rules only; a run without a
baseline has no value, so the rule fails unless it ends in `?`). Existing `--compare-state` canary runs gain the
columns too. The JSON report has it as `runs[].token_ratio`.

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
figures, and `token_ratio<=1.2` the median output-token ratio against the baseline (absolute only: it is already a
ratio). Against a baseline a rule reads a change instead: `fail<=+0` counts FAILs, `pass_pct>=-2pt` and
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

---

## Selection and sampling options

### Custom selection flags

Custom selection options apply to replay suites (`coding` and `judge`); the case suites (`smoke`, `sanity`,
`toolcall`, `depth`, `math`, `reasoning`, `canary`) take none of them except that `depth` takes `--max-context` (its
sizes are generated, so the limit decides which of them run). Passing selection options that contradict an explicit
preset produces an error.

- `--max-context LIMIT`: Filter turns that fit within this context limit (choices: `32k`, `64k`, `128k`, `236k`, `full`,
  or an integer token count; k = 1024). Requests needing more prompt tokens plus a 4096-token reserve are omitted. With
  `--suite depth` it skips the generated sizes above the limit the same way, with a 512-token reserve while thinking
  is off (see the depth suite). The larger depth tiers are presets: `--preset depth-1m` (the eleven sizes from 8k to
  1M, needle at 50%) and `--preset depth-1m-full` (all thirty-three cases); `--max-context` with them still SKIPs the
  sizes that do not fit instead of dropping them.
- `--no-subagents`: Replay only main agent requests, skipping subagent turns.
- `--turns A-B`: Replay requests A through B (inclusive, 1-based index).
- `--test ID`: Run a specific case of a case suite by id (not with replay suites). A selection of only `DP_`/`DW_` ids
  is a depth run by itself; ids from several suites run as the suite the selection resolved to.
- `--warmup-first-test`: Warm up with the suite's first scored case instead of a generic one (not with replay suites).
- `--depth-warm`: With the depth suite only (or a `--test` selection of depth ids): after each case, send the cached
  probe (the `DW_` family) to measure the cached time to first token at that depth (off by default, because it
  doubles the run). The probe is a follow-up turn on the cold case — the cold messages unchanged, an assistant
  "Noted.", then the warm question — so it contains the whole cold prompt and the server's replay page with it. A
  probe the server did not serve from cache (under 80% cached) is a WARN with a `cold_probe` note and is left out of
  the Cached TTFT column.

### Sampling and repeat options

- `--temperature T` / `--no-temperature`: Sampling temperature to send (`0.0` by default for the case suites
  (`smoke`, `sanity`, `toolcall`, `depth`, `math`, `reasoning`, `canary`), not sent by default for replay suites so the
  server default applies).
- `--reasoning-effort LEVEL`: `reasoning_effort` value to send (default: not sent).
- `--thinking on|off`: Sets `chat_template_kwargs.enable_thinking` (default: as recorded; `off` for `depth`, so its
  time to first token measures the prefill and not a thinking phase). `--thinking on` with `depth` sends `max_tokens`
  4096 and keeps the 4096 reserve, and its time to first token includes the thinking phase. A model that reasons
  although thinking is off spends the 64-token answer thinking: the first such answer is graded "Cut at 64 tokens in
  thinking", and the rest of the depth run is not sent (SKIP, with the reason); run it again with `--thinking on`.
- `--seed N`: Sampling seed sent as `seed` (servers that ignore it give unseeded sampling). With `--repeat N`, pass
  `i` sends `S + i - 1`.
- `--repeat N`: Run the whole selection `N` times per model into separate state files (`_r1`, `_r2`, ...). Warms up
  once per model and prints a summary across passes, with a determinism check at temperature 0 (not with `--resume`,
  `--state`, or `--dry-run`).
- `--cache-salt on|off`: per-run cache isolation, on by default. On Splash each run, each `--repeat` pass and each
  clone stream gets its own `cache_salt` no earlier run used, so each starts as cold as a fresh server while requests
  inside one run still share cache. The salt is recorded in the state header (`request.cache_salt`) and `--resume`
  reuses it; a state with no recorded salt resumes with none. Servers that ignore the field (llama.cpp, and
  everything not detected) get none; `off` sends none anywhere. See `docs/servers/splash.md`.
