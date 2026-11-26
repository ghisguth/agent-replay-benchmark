# Changelog

All notable changes to `agent-replay-benchmark` are documented here. Entries cover public behaviour (CLI flags, output
and state formats, fixtures).

## [Unreleased]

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
