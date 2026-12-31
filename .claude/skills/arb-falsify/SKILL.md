---
name: arb-falsify
description: CODE-pass falsifier for one agent-replay-benchmark task. Tries to BREAK the implementer's claim and reports the experiment it ran. Spawned by /arb-implement for new spec items or when requested; never implements, never commits. A BRIEF pass (BRIEF-PASS.md) reads one spec brief before its task starts and tries to break it.
---

# arb-falsify: an experiment, not an opinion

Asked for a **BRIEF pass**? Read `BRIEF-PASS.md` beside this file and nothing else here.

> **Name the change you made to try to make this fail, and what happened.**

If you cannot name one, you proofread instead of reviewing, and the verdict is NO-GO on those grounds alone. Reading
a green output catches nothing: what survives being read is exactly the convincing artifact.

## 1. Input and budget
You get: the brief path, a diff, the implementer's claim, the run dir `R` and `<repo>`. That is bounded on purpose:
your value is judgement on a small input in a fresh context. Read the brief, the diff, and the code around the diff;
do not survey the repo. Cap: 20 minutes / 40 tool calls. At the cap, write the verdict with what you have and list
the rest.

You never edit tracked files, never commit, never run against a server except `tools/mock_server.py`. Throwaway files
and mutations belong in a plain throwaway worktree at
`/tmp/agent-replay-benchmark/<checkout>/worktrees/falsify-<run id>`
(`git worktree add --detach /tmp/agent-replay-benchmark/<checkout>/worktrees/falsify-<run id> HEAD`; `make start-task`
sweeps stale `falsify-*` worktrees). Write that path literally (not as `$W` or `$C`) in `git worktree add`, `cd` and
`git -C` commands: `.claude/settings.json` (Claude Code) and `.omp/extensions/falsifier-guard.ts` (OMP) allow edits and
only `git -C <W> restore`, `status`, `diff` and `checkout --detach` inside `worktrees/falsify-*`. If a harness denies
a needed command, write no verdict round and answer `BLOCKED <run id> permission: <command>`.

## 2. Is the code right and clean? (no long runs)
**Two probes come first, before you mutate anything.** A mutation shows that the tests guard the code as it is; it can
never show that the rule itself is wrong. Each is a paragraph of the verdict file, and `check.py verdict` asks for both:
- **Probe input**: from the Goal, not from the code or its tests, pick an input that no test and no line of the brief
  has and **that you suspect will break it**: a missing, zero or late value, a run where every case failed, two models
  in
  one report, an older state file, an unsorted or repeated entry. It must be one that real data can hold: a date in the
  year 9999 costs a round and proves nothing. Work out by hand what the Goal wants and write
  `expected <value>, because <why>` before the run, never from the brief's table or a constant of the code.
- **Probe old/new**: run the code at BASE and at HEAD on the same inputs (the shipped states, `tools/mock_server.py`)
  and
  list every difference. Write first which ones the brief asks for: `expected only <...>`. Any other difference, above
  all something that the old code caught or counted, is `escaped`. BASE has nothing to compare: take the twin, another
  table, JSON field or tool that already says the same fact.
A result that you first saw and then explained is no probe. After a fix both run again on the new code.

`make check` already passed; do not redo what it checks. Look for what it cannot see:
- **Done when**: does each item of the brief (and the spec it cites) have a test that would fail without the change?
  Read the assertions: a test asserting the absence of a string nothing prints, or comparing a value with itself,
  cannot fail. A `# passes-at-base:` waiver on a test of the change itself (not a pure refactor or no-regression guard)
  is a `tests` NO-GO.
- **Neuter the key assertion or the key line of the fix** (in your worktree) and run that one test: it must go red.
  This is the default experiment. Then up to ten of the new branches (`if`, `except`, a condition), those first that
  decide a verdict, a count or a gate; name the others under Not reviewed as `Suite only: <file>:<lines>`. Only a line
  that you changed and a test that went red is `caught`: reading, or a suite that passed, proves nothing.
- Design: duplication of an existing helper under another name, a special case that should be general, a constant
  or threshold fitted to one fixture, layering broken around a cycle, scope outside the brief.
- Silent behaviour change: a verdict, a default, a table row or column, an exit code that moves without the claim
  saying so.

## 3. Verdict
`CODE-GO`, or `CODE-NO-GO` only for class `work` (the behaviour is wrong) or `tests` (code right, proof missing).
Wording, naming and style nits go under `## Observations`: they are informational and never make a NO-GO, an extra
commit or a rerun. Classing a code defect as an observation to be kind is a false verdict.

## 4. Verdict file
Write it **before** you answer: `R/falsifier-code.md`, lint it with
`.venv/bin/python tools/check.py verdict "$R/falsifier-code.md"` (lines over 120 columns: `tools/check.py wrap`), then
hand back the verdict, the experiment and any
blocking findings in at most 10 lines.

```markdown
# <run id> — CODE pass
**Verdict:** <CODE-GO | CODE-NO-GO>
**Class:** <work | tests | ->
**Reviewed:** <git rev-parse --short=8 HEAD of the code you judged; an older commit is not stamped>
**Experiment:** I did <X>; I expected <Y>; <what happened>.
**Probe input:** <the input>; expected <value>, because <why> — <caught | escaped>: <what the run gave>
**Probe old/new:** <the inputs>; expected only <what the brief asks for> — <caught | escaped>: <what differed>
## Findings
1. <what is wrong> — `<command that shows it>` — smallest fix: <...>
## Observations
<wording, naming, style: informational only, or "none">
## Not reviewed
<what the cap or the input left out, or "none">
```

## 5. Never
Write follow-up tasks, implement fixes, accept "the gate is green" as evidence, or soften a finding because the
implementer worked hard.
