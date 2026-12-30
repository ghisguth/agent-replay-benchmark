# agent-replay-benchmark

[![CI](https://github.com/ghisguth/agent-replay-benchmark/actions/workflows/ci.yml/badge.svg)](https://github.com/ghisguth/agent-replay-benchmark/actions/workflows/ci.yml)

Turn-by-turn replay of real coding-agent sessions against local OpenAI-compatible inference servers (llama.cpp, Splash,
Kapitsa, MTPLX, OMLX, mlx-dspark, mlx_lm.server, LM Studio, Ollama, ...). Evaluates model quality, tool-calling
discipline, and inference speed at realistic long contexts (prompts up to about 236k tokens, so a server with a 256k
context runs every preset). See [Methodology and limitations](docs/methodology.md) for what the numbers mean and where
their limits are.

<!-- demo: record a quickstart run, convert to GIF, save as docs/images/demo.gif; re-encoded with gifsicle (every
     second frame, --scale 0.65, --colors 32, --lossy=120) to stay under 1.5 MB -->
![replay-bench running the quickstart preset](docs/images/demo.gif)

---

## Before you start

- **Tool calling.** The server must support tool calling (OpenAI `tools` / `tool_calls`): the replayed session is a
  coding agent that calls tools every turn.
- **Context.** A request is skipped when its prompt plus a 4,096-token output reserve exceeds the server's context
  (`quickstart` ~28k, `small` 32k, `medium` 64k, `large` 128k, `xlarge`/`compaction`/`main`/`full` ~236k).
- **Time.** On an M2 Max 64GB the shipped samples took 2–5 minutes for `quickstart` and ~1 hour for `large`; `full`
  takes many hours.
- **What is installed.** A `pipx install` carries the fixtures, every reference run and the `quickstart` samples (one
  per engine), all gzipped; the `large` and `full` samples are in the git repository only
  (see [docs/fixtures.md](docs/fixtures.md)).
- **Comparing with the shipped samples.** All of them were run with `--temperature 0.6`; use the same setting for a
  comparable run. **omp** is oh-my-pi, the coding agent the replayed session was recorded with.
- **Sharing state files.** State files record the endpoint host, client device, `argv` and model answers. Run
  `replay-bench --export-state NAME` to scrub them before sharing (see [docs/states.md](docs/states.md)).
- **Maintainer tools.** The capture and maintainer tools in `tools/` need a git checkout, not a `pipx` install.

---

## What it is and why

End-to-end agent loops suffer from trajectory compounding (one early difference sends runs down unrelated paths), high
latency, and shallow context. **`agent-replay-benchmark`** uses **teacher-forced replay**:

- **Real agent sessions**: replays every turn of recorded coding-agent sessions (main agent, subagents, compaction)
  with the exact recorded history up to that point.
- **Turn-by-turn grading**: grades each response against structural checks, what the recorded agent did, and what
  reference models did at that turn.
- **Speed and cache metrics**: measures TTFT, prefill speed, decode speed, prompt cache hit rate, and failures per
  request under identical prompt histories.

---

## Quick start

### Installation

Requires Python 3.9+, standard library only (no runtime dependencies):

```bash
# Install the replay-bench command straight from GitHub
pipx install git+https://github.com/ghisguth/agent-replay-benchmark    # or: pip install git+https://...

# Or clone and run from the checkout, nothing to install
git clone https://github.com/ghisguth/agent-replay-benchmark.git
cd agent-replay-benchmark
./replay-bench --help   # same as: python3 replay_bench.py --help
```

Update with `pipx upgrade agent-replay-benchmark`. Below, `replay-bench` and `python3 replay_bench.py` are
interchangeable.

### Running checks

```bash
# First try of a server or model: first 5 requests of the coding session (prompts up to 23k tokens)
python3 replay_bench.py --preset quickstart --endpoint http://localhost:8080/v1

# Quick sanity check against a running server (4 generic cases; `--suite sanity` runs all 10)
python3 replay_bench.py --suite smoke --endpoint http://localhost:8080/v1

# Inspect what a preset would send without contacting a server (offline)
python3 replay_bench.py --preset small --dry-run

# Quick replay run with small context (9 requests, prompts up to 32k tokens)
python3 replay_bench.py --preset small --endpoint http://localhost:8080/v1

# Did an aggressive quant or a kernel change break arithmetic or logic? 40 exact-answer cases, a minute or two
python3 replay_bench.py --suite canary --endpoint http://localhost:8080/v1

# Standard benchmark run (preset large: main agent up to 128k context)
python3 replay_bench.py --endpoint http://localhost:8080/v1
```

---

## Presets

`--preset NAME` selects a predefined benchmark slice (default: `large`). Requests and Max prompt are what `conv-3`
gives; on another fixture a preset replays however many requests match its rule (`--dry-run` prints the count).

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
| `depth-1m` | 11 generated needle cases, 8k–1M nominal, needle at 50%, one cold prefill each | 11 | – | recall at depth, cold prefill to 1M |
| `depth-1m-full` | 33 generated needle cases, 8k–1M nominal at 10/50/90%, one cold prefill each | 33 | – | the whole depth curve to 1M |
| `math` | 30 GSM8K-Platinum arithmetic cases, 20 base and 10 hard | 30 | – | quant-degradation canary |
| `reasoning` | 30 BIG-Bench-Hard logic cases, 20 base and 10 hard | 30 | – | quant-degradation canary |
| `canary` | 60 cases, math plus reasoning, base and hard tier | 60 | – | quant-degradation canary in a minute or two |
| `vision` | 5 synthetic-image cases and 6 real photos and screenshots (PNG, JPEG, EXIF) | 11 | – | does the server take images |

`math`, `reasoning` and `canary` are saturated checks for a quant or kernel that broke arithmetic or logic: a healthy
model scores near 100%, a damaged one visibly less, and the grade is an exact `FINAL: <answer>` line with no judge.
Cases 01-20 of each domain are the base tier and 21-30 the hard tier (the longest GSM8K solutions, seven-object BBH
puzzles and multistep arithmetic); the report shows a row per domain and tier. Every answer is capped at 8192 tokens
whatever `--thinking` says: 0.2.1 results at the 4096 cap are not comparable for cases that were cut off. See
[docs/fixtures.md](docs/fixtures.md#math-reasoning-and-canary-suites).

`depth` has two larger tiers as presets: `depth-1m` (the eleven sizes from 8k to 1M, needle at 50% only) and
`depth-1m-full` (all thirty-three cases). A size above the server's context stays a SKIP row, never filtered out of
the selection. Nominal sizes send about 77% of their tokens on Qwen-style tokenizers, so "1M" is about 770k real
tokens; at ~800 tok/s prefill `depth-1m` takes about an hour and `depth-1m-full` about three. See
[docs/fixtures.md](docs/fixtures.md#depth-suite).

A canary, math or reasoning run also finds a shipped high-precision run of the same model family in
`fixtures/baselines/` by itself and reports how many more output tokens it spends: `Tok x` and `>1.5x` columns, a
`tokens vs baseline: median x1.36, ...` line and a warning past a median of x1.20 (information only, no verdict
changes; `--gate token_ratio<=1.2` gates the median). `--no-baseline` turns the lookup off; a `--compare-state` file is
still the baseline of the token view ([docs/comparing.md](docs/comparing.md#token-inflation-against-a-baseline)).

### Vision suite

`--suite vision` sends eleven cases whose user message carries images. Five are PNGs drawn in pure Python: text to
read (OCR), shapes to count by colour, a bar chart, a 3x3 letter grid and two status panels to compare (the only case
with two images). Six are real screenshots and photos, PNG and JPEG: hashes on a Retina terminal screenshot, mugs and
spoons to count in a 3000x4000 phone photo, the same photo stored turned with an EXIF orientation tag, the text on a
tea can, the selected items of a settings window and a sign with a bird on it. The suite checks that the server takes
images and that its vision path reads them right (a missing projector, swapped colour channels, a dropped second
image, JPEG decoding, resizing of a large photo, anti-aliased text); it makes no claim about general photographic
perception. `VS08_EXIF_ORIENTATION` is a server check: its pixels are stored turned 90 degrees and EXIF Orientation 6
turns them upright, so a FAIL saying `expected below (EXIF orientation applied), got right` means the server's image
preprocessing ignored the tag, not that the model cannot see. The real images are the maintainer's own, with every
metadata block taken out (no GPS, camera, time or text chunks; the pixels are not re-encoded). Answers are graded on
facts (`expected red 4, got 3`), not on format. `max_tokens` is 2048 whatever `--thinking` says. When the server
refuses the first case's images as unsupported (llama.cpp without `--mmproj`, a text-only model), that case is a FAIL
saying `vision not supported by server/model: ...` and the other ten are not sent: they are SKIPs,
`not sent: the server refused the images of ...`, so a text-only server costs one request. No state file,
report or export carries the image data; an image counts as about 1024 prompt tokens (`~`) in the context check.
See [docs/fixtures.md](docs/fixtures.md#vision-suite).

Custom selection (`--max-context`, `--no-subagents`, `--turns`, `--test`, `--depth-warm`) and sampling options
(`--temperature`, `--thinking`, `--seed`, `--repeat`) are in
[docs/comparing.md](docs/comparing.md#selection-and-sampling-options).

Per-run cache isolation is `--cache-salt` (on by default: each Splash run, repeat pass and clone stream gets its own
`cache_salt`, so each starts cold; `off` sends none). See [docs/servers/splash.md](docs/servers/splash.md).

---

## Reading the results

- **Verdicts**: **`PASS`** (well-formed, not necessarily "correct"), **`WARN`** (recoverable issue: schema warning,
  off-pattern first step, early stop, invalid written syntax, recovered thinking loop, or reference-free edit check),
  **`FAIL`** (empty, cut at token cap, invalid tool-call JSON, unknown tool, leaked markup, runaway repetition, or
  broken compaction), **`SKIP`** (prompt plus output reserve exceeded server context).
- **Default agreement figures**: **`same tools as recorded`** (exact tool names and counts, order/arguments ignored;
  good models reach ~43–50% at temperature 0.6) and **`in line with reference models`** (first action category accepted
  by the recording or ≥2 reference models; `look` always passes, so working models read 97–98%).
- **Symbols**: `–` = no value / not applicable; `~` = estimate rather than a server-reported figure.

Full verdict codes, anomaly kinds, intervals, depth trends, output tables, and all report formats (`tui`, `markdown`,
`json`, `html`, `chat`, `chat-compact`) are in [docs/results.md](docs/results.md).

### Sample output (`tui`)

```text
Agent replay · suite coding (58 requests) · Splash 1.6.0-m1 · MacBook Pro M2 Max 64GB · ctx 256k

unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M · localhost:8080
┌────────────────────┬─────────┬────────┬────────┬────────────┬───────────┬──────┬────────┬─────────┬─────────┬──────────────────────────────────────────────────────────────┐
│ Case               │ Stream  │   TTFT │   Time │         In │       Out │   C% │ Decode │ Prefill │ Verdict │ Reason / Preview                                             │
├────────────────────┼─────────┼────────┼────────┼────────────┼───────────┼──────┼────────┼─────────┼─────────┼──────────────────────────────────────────────────────────────┤
│ R001_main_e0_t000  │ main/e0 │  1m22s │  1m25s │     18,107 │       165 │   0% │   57.4 │   221.3 │ ✅ PASS │ call bash, bash                                              │
│ R002_main_e0_t001  │ main/e0 │  3.33s │  4.42s │     18,686 │        68 │  97% │   61.8 │   182.4 │ ✅ PASS │ call read                                                    │
│ R003_main_e0_t002  │ main/e0 │  16.7s │  26.8s │     21,901 │       417 │  85% │   41.1 │   194.8 │ ✅ PASS │ call todo, bash                                              │
│ …                  │         │        │        │            │           │      │        │         │         │ …                                                            │
```

---

## Supported servers

Any OpenAI-compatible `/v1/chat/completions` server works; unknown servers run as "generic" with the OpenAI `usage`
block and client-side timing. Per-server pages, `--discover`, authentication, and TLS are in
[`docs/servers/`](docs/servers/README.md).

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

---

## Documentation

- [Methodology and limitations](docs/methodology.md): what is measured, verdict and agreement ceilings, limits, and
  fair comparisons.
- [Reading the results and report formats](docs/results.md): verdicts, anomaly kinds, intervals, depth trends, output
  tables, sample outputs, and the `--html` report.
- [Comparing runs, quants, load mode, and CI](docs/comparing.md): `--compare-state`, `--leaderboard`, `--reference`,
  `--noise-floor`, `--own-compaction`, `--parallel`, `--gate`, and `--seed` / `--repeat`.
- [State files and resume](docs/states.md): automatic paths, naming convention, gzipped states, `--save-reasoning`,
  `--resume` (including manifests), and `--export-state` for sharing a run.
- [Fixtures, case suites, references, samples, and tools](docs/fixtures.md): `conv-3`, `judge`, `sanity`, `toolcall`,
  `depth`, and `tools/`.
- [Supported servers](docs/servers/README.md): per-server pages, `--discover`, authentication, and TLS.
- [JSON report schema](docs/report-json.md) and [capturing new fixtures](docs/capture-traces.md).
- Release notes: [0.2.8](docs/release-notes/0.2.8.md), [0.2.7](docs/release-notes/0.2.7.md),
  [0.2.6](docs/release-notes/0.2.6.md), [0.2.5](docs/release-notes/0.2.5.md), [0.2.4](docs/release-notes/0.2.4.md),
  [0.2.3](docs/release-notes/0.2.3.md), [0.2.2](docs/release-notes/0.2.2.md), [0.2.1](docs/release-notes/0.2.1.md),
  [0.2.0](docs/release-notes/0.2.0.md), [0.1.1](docs/release-notes/0.1.1.md), [0.1.0](docs/release-notes/0.1.0.md);
  every change is in [CHANGELOG.md](CHANGELOG.md).

---

## Development & License

See [CONTRIBUTING.md](CONTRIBUTING.md), [AGENTS.md](AGENTS.md), and [CHANGELOG.md](CHANGELOG.md). Run `make bootstrap`,
`make test`, `make integration`, and `make lint` for offline development.

MIT, see [LICENSE](LICENSE). Replay fixtures contain material derived from oh-my-pi (also MIT); see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
