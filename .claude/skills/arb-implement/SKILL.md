---
name: arb-implement
description: Implement ONE agent-replay-benchmark task from a brief (or a spec/issue, briefed first), gated by make check, targeted tests and make check-task, plus a CODE falsifier pass on new spec items. Use for /arb-implement <brief|spec|issue>, or when spawned by /arb-orchestrate.
---

# arb-implement: one task, proven

You implement ONE task and prove it. Anything else you notice goes under "Found, not fixed" in the report.

## 0. Gate
- Input is a brief path (`/tmp/agent-replay-benchmark/$C/briefs/*.md`, with
  `C=$(basename "$(git rev-parse --show-toplevel)")`) and a tier (T0, T1, T2; none given = T2). For fix items the
  orchestrator's `fix-<sha>-<n>.md` (issue text, target sha, Done-when) is the brief. If you got a spec path or an
  issue alone instead, follow `.claude/skills/arb-brief/SKILL.md` first to write the brief, then continue.
  An id alone is not a brief.
- Tiers change which steps run (the same table is in arb-orchestrate):
  - **T0, prose docs and comments only**: no `.py` file, nothing under `.agents/`, `.claude/` or `.omp/`, no
    JSON/YAML/TOML/Makefile config. Steps 0, 1, 3, 4, 7 and 8. No falsifier and no `tools/check.py report`; the
    report has no Falsifier section.
  - **T1, small fix or small, mechanical harness edit** (`.agents/`, `.claude/`, `.omp/`; put
    `agy plugin validate --strict` in Done-when for `.agents/` changes): every step except 6. No falsifier.
  - **T2, spec items, workflow behaviour changes, invariant changes or multi-file logic**: every step; the CODE
    falsifier pass runs for new spec items or when the brief asks for it, never on fix items by default.
  - There is no RESULT pass at any tier. Every tier proves it is done itself: after `make check-task` is GREEN,
    run every Done-when command again at HEAD (a number or byte-identical claim included: the command that measures
    it, e.g. the `cmp`) and paste each command with its real output under Proof.
  - T1 never sets `EXPECT_CHANGES`: if invariants move, the item is T2.
  - When the work outgrows its tier (a `.py`, `.agents/`, `.claude/`, `.omp/` or config change in T0; in T1 moved
    invariants, a new or changed flag, a third file outside `tests/` and docs, or code another commit added), stop
    before committing and say so in the report. Never take a lower tier than you were given.
- For a fix group (up to about 4 consecutive fix briefs, whatever their `--fixup` targets, none needing a CODE pass
  or `EXPECT_CHANGES`): save `GROUP_BASE=$(git rev-parse HEAD)` before brief 1 (step 0 overwrites the recorded BASE
  per brief). Run steps 0-4 per brief, in order, one commit each, each with its own run dir; run
  `make check BASE=<item start>` and the item's targeted unit tests before each commit. Then run
  `make check-task BASE=$GROUP_BASE` once after the last commit (step 7), logging to the last brief's
  `$R/check-task.log`, then the Done-when proofs and one report per brief at HEAD (each report names that log).
- If the brief lists **Decisions for the user**, stop and print them. You make no design calls.
- Run id = the brief's file name without `.md`. Start the task with `make start-task NAME=<run id>`: it refuses a
  dirty tree (stop: someone else's work is in the tree), records HEAD as BASE, clears the previous task's
  `check-task.pass` and `code-go`, makes the work folders and prints the run dir as its `R=` line; use that
  path as `$R`.
- `.venv/bin/python` must exist (`make bootstrap` otherwise). Never run bare `python3`: it is the system 3.9.

## 1. Read
The brief, the `### Small fixes` of the newest round of its `.review.md` (part of the brief: do each one), and the files
these name. That is the complete list. If something is missing, stop and name it; guessing
is the failure mode, asking is not.

## 2. Red first
Every row of the brief's `## Inputs` becomes a test case, with the expected result copied from it. Write the test(s) the
brief's Done-when needs and run them: they must fail on the current code. Keep the command
and its failing output for the report. A test that passes now is not a test of this change (valid
`# passes-at-base: <reason>` exceptions are a pure refactor or a no-regression guard next to the new tests;
`make check` enforces this before the falsifier's round). Red first is yours and runs in `<repo>`. A brief's
**falsifier experiment** (undoing the fix to show a test go red, mutating code) is the falsifier's, in its scratch
worktree only: never revert production code in `<repo>` to show red.

## 3. Implement
Only the brief's scope. The rules that no check can enforce:
- Search before writing: reuse the helpers the brief names and any `git grep` finds. No second formatter, loader or
  constant.
- Fix layering instead of importing inside a function; no aliases, compatibility shims or test-only fields.
- Report every behaviour change you cause or notice. Never edit a docstring to hide one.
- No fixture-specific words or thresholds in `bench/`.
- Never contact a server except `tools/mock_server.py` on 127.0.0.1; stop every process you start.
- Never poll or `sleep` in a loop; run long commands once and read their output.
- To look at an old commit, use `git worktree add /tmp/agent-replay-benchmark/$C/worktrees/<name> <rev>` and remove it
  after; never `git checkout <rev>` or `git checkout -- <file>` over work in this tree.
- A failure is "pre-existing" only if you ran the same command at BASE in such a worktree and it failed there too.

## 4. Quick gate, then commit
`make check` sees uncommitted work too, so run it **before** the first commit and keep the history clean: it must be
GREEN. There are no warnings: every finding fails, old debt on a function you touch included. Fix it in your code;
never weaken a rule, never add a `# noqa` without a reason after the code. A real exception is a comment on the
flagged line, `# arb-allow: <C901|dup-func|getattr-default> <reason>`; the reason is mandatory. Every FAIL prints
`means:` and `do:`; `make check V=1` shows all findings (10 per check by default).
Markdown counts too: lines of `*.md` stay within 120 columns (`.venv/bin/python tools/check.py wrap <file>` splits
wide prose lines outside code spans, then re-lints).
Then `git add <paths>` (never `-A`, never `commit -a`) and the commit the brief's plan names: a new task is one
commit `<area>: <subject>`; a fix is `git commit --fixup=<sha>`. Later corrections in this run are `--fixup` on the
task commit, each made only after `make check` is green again. Never amend, rebase, reset, squash or push.

## 5. Base
BASE is the sha `make start-task` recorded: `cat "$(git rev-parse --git-path arb)/base"`. Diffs below are
against it. Do not spawn the falsifier on a red check.

## 6. CODE pass (new spec items or when asked; otherwise skip to 7)
First run the falsifier's standard experiment yourself, so the pass is not spent on what you can find: in a
throwaway worktree of HEAD, undo each production hunk of your diff one at a time (put the old line back) and run
your new tests; each undo must turn one red. A hunk no test notices needs a test, or is not needed; fix that first.
Put the list (hunk -> the test that went red) in the claim. It adds evidence and replaces no pass.
Spawn the falsifier with **only** this input: `<repo>`, the brief path, `git diff <BASE>`, your claim (what changed,
which tests went red then green, behaviour changes), the run dir. Never add your reasoning about why it is correct.
One call; wait for the result (on async harnesses, end the turn until the reply arrives):
- Claude Code: `Agent(subagent_type="arb-falsify", prompt=...)` (it runs on Opus).
- Antigravity: `invoke_subagent` with `TypeName: "arb-falsify"`.
- OMP: the `task` tool with `{ context, tasks: [{ agent: "arb-falsify", name, task }] }` (`context` holds the run id
  and `<repo>`; `agent` inside the entry, never top-level; one entry per call).
It writes `$R/falsifier-code.md`. If it answers `BLOCKED <run id> permission: <command>`, stop and hand that line back
to the parent. On CODE-GO: `.venv/bin/python tools/check.py stamp "$R/falsifier-code.md"`.
The stamp takes a verdict
only for the commit that it reviewed: after a later fix ask for a new pass.
On CODE-NO-GO (wrong behaviour or missing proof only): fix as `--fixup` commits, back to step 4. Observations never
trigger a commit. Five CODE-NO-GOs are fixed and checked again; at the
sixth stop, keep the commits and hand back `BLOCKED <run id> cap: <the finding>` at once, waiting for no answer.

## 7. Task gate
`make check-task` (add `EXPECT_CHANGES=...` only as the brief's Invariants allow; for a fix group,
`make check-task BASE=<group start>`). It must be GREEN, with zero test failures. Save its output with plain
redirection: `make check-task >"$R/check-task.log" 2>&1`. It takes about 5 minutes: run it once with a long timeout
or in the background and wait for it to finish (Claude Code: `run_in_background`, then the completion notice); never
poll it. Red: fix (`--fixup`), and if production code (`bench/`, `tools/`, `replay_bench.py`) changed after a CODE
pass, go back to step 4 and a new CODE pass.
Tasks never run `make check-docker`. When the change touches CI (`.github/`, `tools/ci_*.sh`), packaging, or code that
depends on the Python version or the platform, the report says "Docker check due at release" under Observations;
`make check-release` runs it.

## 8. Report
Every tier writes the full report to `$R/report.md`. When a CODE pass ran,
`.venv/bin/python tools/check.py report "$R/report.md" --run-dir "$R"` must pass first and the Falsifier section
quotes `falsifier-code.md`'s Experiment verbatim; otherwise omit the Falsifier section and paste the Done-when
commands with real outputs under Proof. Include `## Gate reruns` (exact heading, no extra text) only when a kept RED
check-task log exists in `arb/red/` at HEAD. Hand back to the parent at most 10 lines: commits, gate status, report
path. The report:

```markdown
# <run id>: <title> — GO
Commit(s): <sha subject> (HEAD <sha>)
## What changed
<3–6 lines, user-visible behaviour first>
## Proof
- Red before: `<command>` → <failing output line>
- Green after: `<command>` → <output line>
- Done when: each item → the command and its real output
- make check-task: GREEN (<n> tests from its `tests` line, 0 failures; invariants <unchanged | changes: counts by kind>)
## Behaviour changes
<none | each one>
## Falsifier (only when a CODE pass ran)
> **Verdict:** CODE-GO
> **Experiment:** *"<whole Experiment paragraph copied verbatim from falsifier-code.md; check.py report checks it>"*
## Gate reruns
- <check-task.red-...log>: <cause of the unchanged RED-then-GREEN rerun>
## Found, not fixed
<none | one line each>
```
Every number comes from a command you ran in this run. If you did not measure it, write "not measured".
