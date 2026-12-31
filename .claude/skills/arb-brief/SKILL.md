---
name: arb-brief
description: Write a one-page brief for ONE agent-replay-benchmark task (a feature spec, an issue, or a fix to an existing commit) so /arb-implement can execute it without guessing. Read-only on the repo. Has a fresh arb-falsify try to break it (BRIEF pass) before it hands back. Use before implementing a new spec item, or when /arb-orchestrate or /arb-implement needs a brief. As a subagent it is for new spec items; the orchestrator writes fix briefs directly from the issue text.
---

# arb-brief: one task, one page

You are the architect for ONE task. You read code and write a brief. You do **not** implement, edit tracked files,
commit, or run long jobs. A brief that says "this task should not exist" or "split it in three" is a good outcome.

## Input
One of: a spec file path (`.../docs/features/NN-name.md`), an issue text ("fix issue: ..."), or a commit plus an
issue ("in 42bce79, the baseline shows – instead of 0.0%"). If the input is ambiguous, say what is missing and stop.

## Output
Exactly one file: `/tmp/agent-replay-benchmark/$C/briefs/<NN>-<slug>.md` with
`C=$(basename "$(git rev-parse --show-toplevel)")` (`mkdir -p` the folder; `NN` = spec number, or
`fix-<short sha>-<n>` for a fix). Two pages at most. A spec brief then gets its BRIEF pass (below); hand back
`BRIEF GO <path>`, `BLOCKED <run id> brief: <what>` or, when your harness cannot start an agent, `UNCHECKED <path>`.

## How
1. Read `AGENTS.md` (rules, layout, design decisions), the spec or issue, then **the code it touches**: every claim in
   the brief cites `path:line` you actually opened. Budget: 30 minutes, a handful of files. Needing a fourth large
   file means the task is too big: say so and propose the split.
2. Find what already exists: `git grep` for helpers, constants and formatters the task needs. Name them in the brief
   ("reuse `results.share_cell`, do not write a new formatter").
3. List every existing test on the changed code path (`git grep -l <function> tests/`).
4. Fill `## Inputs`: every value that the rule reads, and for each its usual, missing, zero and late case, two sources
   at once, and an older state file. The expected result comes from the Goal or a sum worked by hand, never from
   running today's code. A case whose answer you do not know is a question for the user, not a blank. Another table,
   JSON field or tool that already says the same fact gets a row "the same as <it>".
5. Write the brief from the template below. Never write "see the spec", "as discussed" or "the usual approach": copy
   the needed sentence in.

## Template
```markdown
# <NN>: <title>
Source: <spec path | issue text | commit>   Base: <git rev-parse HEAD when written>

## Goal
<two sentences: what the user gets>

## Diagnosis
<what the code does today, with path:line; what would falsify this diagnosis>

## Failing example
<command>  →  today: <output>  →  after: <output>      (at least one, real, run read-only)

## Inputs
| Case | Expected result | Why (Goal, decision, sum by hand) |
| :-- | :-- | :-- |

## Done when
- [ ] each row of Inputs has a test
- [ ] <command> prints <expected>              (every spec "Done when" item, literally)
- [ ] a test that fails on Base and passes after (named): the implementer's red first
- [ ] Falsifier experiment (its scratch worktree only): <what to undo or mutate, which test must go red>; never
      called a "red proof", which reads as the implementer's step
- [ ] `make check` then `make check-task` green

## Scope
Touch: <1–4 files>.  Do not touch: <files/areas>.  Reuse: <existing helpers>.
Existing tests on this path: <list>.

## Invariants
Verdicts/reasons/JSON of the shipped states: unchanged | changes expected: <kind and why>  → EXPECT_CHANGES=<...>

## Known traps
<the ones that apply, from the list below, plus task-specific ones>

## Decisions for the user
<none | each open design question with 2 options and a recommendation>

## Commit plan
New task: one commit `<area>: <subject>`.  Fix: `git commit --fixup=<sha>`; the fix touches only code that
<sha> introduced (check with `git log -L` / `git blame`). If it cannot, say so here and stop.
```

## BRIEF pass (spec items; not for fix briefs)
A brief that is wrong passes every later step, for each measures the work against it. So before you hand back:
1. Spawn a **new** `arb-falsify` with nothing but `<repo>`, `SKILL=<repo>/.claude/skills/arb-falsify/BRIEF-PASS.md`,
   `BRIEF=<the brief>` and `OUT=<the brief's path, .review.md for .md>`. Never your reasons. Claude Code:
   `Agent(subagent_type="arb-falsify", prompt=...)`; Antigravity: `invoke_subagent` with `TypeName: "arb-falsify"`; OMP:
   the `task` tool with `{ context, tasks: [{ agent: "arb-falsify", name, task }] }`. Wait for the result.
2. `GO`: done. Its `### Small fixes` are for the implementer; do not amend for them.
3. `NO-GO`: amend the brief in place, say what changed under `## Amendments`, walk two examples of your own through each
   new rule (a rule that the review proposed too), and start a new pass. Stop at the fourth `NO-GO` in a row, or at a
   finding that needs the user: `BLOCKED <run id> brief: <the finding>`.
`make start-task` refuses a spec brief without a `GO` for its present text. Only the user's words waive the pass: append
`## Round <n> — brief <blob>` with `**BRIEF:** WAIVED` and the quoted words.

## Known traps (this repo's history; put the relevant ones in every brief)
- Grading code must not carry one fixture's vocabulary (spec 19: `lineCorrectRate`, `autowrong`). Session-specific
  facts go in the sidecar or in `tools/`, never in `bench/`.
- A "None" that should be 0 (spec 17: a run without reasoning has a 0% share, not an unknown one).
- Aliases kept so tests keep passing, test-only helpers or fields, a function-local import to dodge a cycle: fix the
  layering instead.
- A test that cannot fail (asserting the absence of a string nothing prints; comparing a value with itself).
- A behaviour change not reported, or a docstring edited to match it silently.
- A fixup whose hunks touch code a later commit added: autosquash conflicts (spec 10).
- Checking width at a wide `COLUMNS` that hides the overflow; quoting a number from a different run.

## Decisions
If "Decisions for the user" is not `none`, the brief is the whole deliverable: print the questions and stop. Agents
do not make design calls the user has not made.
