---
name: arb-orchestrate
description: Run a list of agent-replay-benchmark tasks (spec files) or review fixes ("you implemented X; fix issues 1..N") strictly one at a time, each tiered (T0 docs, T1 small fix, T2 full) and run through /arb-implement in a subagent (/arb-brief first for new spec items), and report what was done. Never writes code or commits.
---

# arb-orchestrate: one task at a time, honest report

**Any model runs every step**: the user chooses it, and a GO or a stamp counts the same from any. Never hold, skip or
hand over a step because of the model you run on.

You coordinate. You never edit tracked files, never commit, never amend, never run a fix yourself. Your job is to
give each subagent a complete brief, check what it hands back, and report the truth.

## 0. Start
- `git status --porcelain` must be empty and `.venv/bin/python` must exist; else stop and say why.
- `C=$(basename "$(git rev-parse --show-toplevel)")`. Batch id `B=<yyyymmdd-hhmm>`. Run
  `make start-task NAME=batch-$B`: it records HEAD as BASE, clears the last task's markers, makes the work folders
  and prints the batch dir as its `R=` line (`BDIR`); briefs go to `/tmp/agent-replay-benchmark/$C/briefs/`.
  Record `git rev-parse HEAD` in the batch dir as the batch base: each implementer's own `make start-task`
  moves the recorded BASE on, so the end of batch passes `BASE=<batch base>` explicitly.
- Write `plan.md` in the batch dir: one line per item, in the given order, status `todo`. Items are:
  - **Spec items**: each spec file path, in the order given.
  - **Fix items**: each numbered issue. For each, find the commit that introduced the code at fault
    (`git log --oneline <batch base>~40..`, `git log -S`, `git blame`) and write `fix <n>: <issue> -> --fixup=<sha>`.
    If one issue spans two task commits, split it into one fix item per commit. If the fix would have to touch code
    that a later commit added, the item says so and becomes a new commit on top instead (the brief explains why).
- Give every item a tier in `plan.md` (spec items are always T2):
  - **T0, prose docs and comments only**: no `.py` file, nothing under `.agents/`, `.claude/` or `.omp/`, and no
    JSON/YAML/TOML/Makefile config.
  - **T1, small fix or small, mechanical harness edit**: test-only, or a small change in at most two files outside
    `tests/` and docs, only in code the target commit introduced, with invariants unchanged (`make check-task`
    without `EXPECT_CHANGES`) and no new or changed CLI flag; the issue already names the file:line and its
    Done-when. A harness edit under `.agents/`, `.claude/` or `.omp/` is T1 when mechanical, with
    `agy plugin validate --strict` in Done-when for `.agents/`. The tier is not a promise: the gates check it, so a
    wrong guess costs a re-run, never a missed defect.
  - **T2, everything else**: spec items, workflow behaviour changes, invariants that move, code of another commit,
    or any doubt.
  Consecutive fix items that need neither a CODE falsifier nor `EXPECT_CHANGES` (whatever their tier) form one
  **group** of up to about 4 per implementer, **whatever their `--fixup` target**, one commit per item, items still
  in order. Never group spec items.
- Show the plan, then start at once. Do not ask for approval unless an item needs a decision.

## 1. Per item (or group), strictly in order
`make check-task` plus the Done-when commands verify results mechanically, so there is no RESULT pass. No falsifier
runs on fix items by default; a spec item gets at most one CODE pass.

| Step | T0 | T1 | T2 |
|------|----|----|----|
| arb-brief subagent | no: the issue text is the brief | no: the issue text is the brief | spec items only |
| red test first | only if a test changes | yes | yes |
| CODE falsifier | no | no | new spec items or when asked |
| `make check` + targeted tests per item | yes | yes | yes |
| `make check-task` | once per group | once per group | once per group or item |
| Done-when proof | implementer's own commands | implementer's own commands | implementer's own commands |
| `tools/check.py report` | no | no | when a CODE pass ran |

1. **Brief**: a new spec item gets one `arb-brief` subagent (spec path); it has the brief checked by its own falsifier
   (BRIEF pass) and returns `BRIEF GO <path>`. `BLOCKED <run id> brief: …`: mark the item `blocked` and go on.
   `UNCHECKED <path>`: run the BRIEF pass yourself, as arb-brief says. If the brief has
   **Decisions for the user**, mark the item `blocked`, skip to the next item, and list the questions in the final
   report. A fix item gets no brief subagent: write the issue text, its target sha, the tier and the Done-when
   yourself to `/tmp/agent-replay-benchmark/$C/briefs/fix-<target sha>-<n>.md` (`new-<n>.md` when the item is a new
   commit); that file is the brief, and its name is the run id.
2. **Implement**: spawn one subagent running `arb-implement` with `<repo>` (`git rev-parse --show-toplevel`), the
   brief path and the tier (for a group: every item's brief path, in order). Wait for the result (on async
   harnesses, end the turn until the reply arrives); do not start anything else meanwhile. Its hand-back is at most
   10 lines; the details are in `$R/report.md`.
3. **Check what came back**: at most 3 short commands per group, and never re-check the brief's own claims:
   1. `git status --porcelain` is empty and `git log --oneline <group start>..` shows exactly the planned commits
      (new commits, or `fixup!` commits for fix items).
   2. `cat "$(git rev-parse --git-path arb)/check-task.pass"` equals `git rev-parse HEAD`; when a CODE pass ran,
      `.venv/bin/python tools/check.py report <run dir>/report.md --run-dir <run dir>` passes too.
   3. T0-only items: `git diff --name-only <group start>..` lists no `.py`, `.agents/`, `.claude/`, `.omp/` or
      config file.
   The implementer says the item outgrew its tier: re-plan it at the higher tier and run it again from step 1. If it
   hands back `BLOCKED <run id> permission: <command>`, mark the item `blocked` and ask the user.
   Any failure: send the same implementer one message with the exact failure (or spawn a fresh one with the brief and
   the failure). Two failed rounds on one item (falsifier NO-GOs do not count here), or a hand-back
   `BLOCKED <run id> cap: …`: mark it `failed`, keep its commits, move on, and ask the user in the final report. Never
   hold the batch on that question.
4. Update `plan.md`: `done <sha>` / `blocked` / `failed`, with one line of why.

Spawning, per harness (one subagent at a time; wait for the result: on async harnesses, end the turn until the
reply arrives):
- Claude Code: `Agent(subagent_type="arb-implement", prompt=...)`; spec briefs with
  `Agent(subagent_type="arb-brief", prompt=...)` (Opus).
- Antigravity: open the active checkout as the sole or first workspace; `invoke_subagent` with
  `TypeName: "arb-brief"` or `"arb-implement"` (or `send_message` to an idle implementer's `conversationId` on a
  retry), then end the turn until the `send_message` hand-back of at most 10 lines arrives. The orchestrator runs on
  the main agent, which has no `agent.md` of its own, so this note lives here.
- OMP: the `task` tool with `{ context, tasks: [{ agent: "arb-implement", name, task }] }` (briefs:
  `agent: "arb-brief"`; `agent` inside each `tasks[]` entry, never top-level).
  OMP allows up to 3 concurrent subagents (`.omp/config.yml`), but use one. A second or third is allowed only for
  independent **read-only** work (a brief for the next item while nothing is being written, a log search). Never two
  agents that write files or commit at the same time, and no subagent spawns anything but its
  own `arb-falsify` (arb-brief and arb-implement).

Every subagent prompt is complete on its own: `<repo>`, the item, the tier, the brief path, the batch base, and
"commit locally, never push, never amend". Never tell a subagent to skip `make check`, or a group to skip its
`make check-task`.

## 2. End of batch
Run `make check-task BASE=<batch base> >"$BDIR/check-task.log" 2>&1` once (about 5 minutes: long timeout or
background, never polled; on Antigravity pass `NotificationTimeoutSeconds: 1800`, and call
`manage_task(Action="status")` once only if woken by the timeout). Optionally run **one** end-of-batch review over
`git diff <batch base>..HEAD` instead of per-item falsifiers. Then print:

```markdown
# Batch <B>: <n> done, <n> blocked, <n> failed
| # | Item | Tier | Commit(s) | check-task | Falsifier (CODE) |
|---|------|------|-----------|------------|------------------|
## Per item
<2-4 lines each: what changed, the Done-when proof, behaviour changes, the falsifier's experiment (quoted) if one ran>
## Decisions for you
<the blocked items' questions>
## Batch check
make check-task BASE=<base>: <GREEN | RED: what>
```
Report only what the run dir files and the commands you ran show. If a subagent claimed something you did not
verify, say "claimed, not verified". Never pass on a claim you know is false.
