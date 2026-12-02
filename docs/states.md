# State files and resume

Runs are automatically persisted to JSONL state files in the states folder. Each line is appended, flushed, and
`fsync`ed immediately after each case finishes.

Where that folder is: the checkout's `states/` when you run from a source checkout; when installed (pipx/pip),
`$XDG_DATA_HOME/replay-bench/states` (default `~/.local/share/replay-bench/states`, also on macOS) or
`%LOCALAPPDATA%\replay-bench\states` on Windows. `REPLAY_BENCH_STATES_DIR` overrides both. The folder is created with
the first run; `--help` and `--discover` show the active one, and the end-of-run `state:` line shows the file. Runs
saved by 0.1.0 under `./states` are still found by `--state NAME` from that directory.

A state may also be gzipped (`*.jsonl.gz`, as the shipped reference runs and samples are). Every option that reads a
state (`--state`, `--compare-state`, `--reference`, `--leaderboard`, `--export-state`, ...) reads it like a plain one,
and `name`, `name.jsonl` and `name.jsonl.gz` are one name (a plain file beside a gzipped one wins). Writing stays plain
JSONL: `--resume` and `--state-file` refuse a `.jsonl.gz` before any request is sent; gunzip it first.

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
- `--run-note TEXT`: Attach a custom note (1–60 chars, e.g. `MTP`, `DFlash2`, or `spec-v2`). Recorded in the state
  header, displayed in tables, and included in the filename.
- `--server-version VERSION`: Override detected server version string.
- `--device TEXT`: The server's hardware, e.g. `"MacBook Pro M2 Max 64GB"`, recorded in the header and the file name.
  By default it is detected when the server runs on this machine.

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
- A SKIP (the prompt did not fit the server's context) counts as done, so a resume keeps it. `--resend-skipped` sends
  those cases again, for instance after restarting the server with more context, and nothing else: the graded cases
  after them are not re-sent, and a case that still does not fit is a SKIP again. It is an option of that invocation
  only, and not with `--own-compaction`.
- Multi-model runs write a small run manifest (`<states>/<stamp>_run.json`, or `<stem>.manifest.json` next to
  `--state-file`) with one entry per (model, pass) naming the state file it writes and its status (`pending`,
  `running`, `done`, `interrupted`, `failed`). Resuming the manifest loads finished models without re-sending them,
  continues any interrupted model, runs pending models from scratch, skips targets no longer served with a warning,
  and prints the full cross-model comparison at the end. A named state file that is missing warns (unless the entry
  is `pending`): a `done` pass is skipped, any other is sent again from the start. Resuming a single `.jsonl` state
  file from a multi-model run still works and prints a hint pointing to the manifest.
- All original run settings (suite, fixture, model, sampling) are preserved and verified. Presentation options
  (`--report-format`, `--export-cases`, `--no-mdcat`, `--all-anomalies`) may be adjusted freely.

### Sharing a state file

A state file records the endpoint host, the client device, the command line (`argv`) and the model's answers
(including tool-call arguments). Run `replay-bench --export-state NAME` before sharing one (`NAME` resolves like
`--state`). It writes a scrubbed copy: host names are replaced, paths in `argv` are shortened, your home path and login
name are stripped, and the result is scanned for leftover personal data.

- The default output is `<name>.shared.jsonl` in the current directory. `-o FILE` names another path and `-o -` writes
  to stdout. It never overwrites the source file.
- `--no-device` drops `device` and `client_device` from the header, so hardware names do not leave the machine.
- `--no-answers` drops the model's content and tool calls from every result and keeps timings and verdicts. Such a
  state cannot be used as a `--reference`.
- `-o`, `--no-device` and `--no-answers` need `--export-state`.
