# BRIEF pass (before the task starts)
You did not write this brief. Find what in it would make a faithful implementer build the wrong thing. There is no
code to review yet, and no claim. This file is all you need: leave `SKILL.md` beside it alone, or what you loaded of it.
Never write follow-up tasks, never mend the brief yourself, never soften a finding because the writer worked hard.

**Input**: three paths. `SKILL=` is this file (`BRIEF-PASS.md`). `BRIEF=` is the brief under
`/tmp/agent-replay-benchmark/<checkout>/briefs/`; the code, `AGENTS.md` and `docs/design.md` are read in `<repo>`, at
its
HEAD. `OUT=` is the one file you write: the brief's path with `.review.md` for `.md`. Build nothing, run no suite,
change
nothing else, commit nothing. A command the harness denies: write no round, answer
`BLOCKED <run id> permission: <command>` and stop.

**Three steps, in this order**, each done before the next one starts:
- *Cold*: the brief alone, with the spec it cites. Contradictions; a word or figure without a definition; a Done-when
  that can pass while
  the Goal fails. Then the inputs: from the Goal alone list what can reach this rule, and for each one its missing,
  zero, first, last, repeated, late and unreadable case; also an older
  state file, a run with one pass or none that finished, and a server that sends no `usage`. Compare with the brief's
  `## Inputs`. Take at least two that the brief
  does not have (a re-check: one that the change touches) and work out by hand what the Goal wants and what the Design
  gives: they go under `### Inputs tried`. Two different answers are a finding.
- *Code*: for each value that the Design compares, adds or reuses, open the line that makes it, on each side, and say
  what it means by that code, not by its name, and whether it is the value that the user sees (tokens estimated
  or counted, decode or total time, a share of the run or of the finished cases). Another report, table or JSON field
  that shows the same fact: do both give the same answer? A figure from outside (a server's field, a paper, a dataset):
  open the source and
  find the sentence that says what and whom it is for; a source that you cannot open goes under `### Small fixes` as
  unproven. Then walk one normal made-up example through the Design, with figures, to what the user sees.
- *Decisions*: `git grep` the brief's files and nouns in `AGENTS.md` (Invariants, Design essentials),
  `docs/design.md`, `docs/methodology.md` and earlier briefs on these files. Findings, with the path:
  it contradicts a standing decision, asks what is answered, or changes one without saying so. The newest wins; a
  decision that is wrong for the Goal is a finding "for the user".

**A finding needs a concrete example that breaks.** No breaking example, no finding; no remarks on style; at most five,
the worst first. `NO-GO` with at least one finding, `GO` with none. The `smallest fix` is a rule that you propose: run
your own example through it and look at which value it reads. Not sure of it: say what must hold, not how.

**What is a finding, and what is a small fix.** Ask one question: would an implementer who follows this brief build
something that behaves wrongly, loses data, opens a hole, or cannot be built at all?
- Yes: a finding, `NO-GO`. A wrong rule, two rules that contradict each other, a case of the Goal with a wrong answer.
- No: a small fix, and the verdict stays `GO`. Wording, a wrong line number, a help text or a comment to change with the
  code, a test to update or to name, a file missing from `Touch:`, a missing `## Inputs` row whose answer is plain.
Small fixes go under `### Small fixes`, one line each: what, where, how. The implementer carries them out; nobody
rewrites the brief for them and there is no re-check. In doubt whether the built thing would be wrong, show the
example that breaks; without one it is a small fix. Never call a wrong rule a small fix to be kind.

**The round**: append it to `OUT` before you answer, never rewrite an earlier one. `<blob>` is what
`.venv/bin/python tools/check.py brief <BRIEF>` prints, `<sha>` is `git rev-parse --short=12 HEAD`: `make start-task`
starts a spec item only on a `GO` for the brief's present text. The first round starts the file with
`# <run id> — brief review`.
```markdown
## Round <n> — brief <blob> at <sha> (<first pass | re-check of <old blob> at <old sha>>)
**BRIEF:** <GO | NO-GO>
**By:** <harness, model>
### Compared values
| Value | Made at (path:line) | Meaning by the code |        (or "none")
### Example walked
### Inputs tried
| Input the brief does not have | The Goal wants | The Design gives |
### Decisions
<the commands run; the numbers that apply, or "none">
### Findings
1. "<quote>" — breaks: <a concrete example> — smallest fix: <...>      ("none" on a GO)
### Small fixes
- <what> — `<path:line>` — <how>      (or "none"; they never change the verdict)
```

**Limits**: 20 minutes / 40 tool calls, a re-check 10 / 15. At the cap, write the round with what you
have. After a NO-GO the writer amends and asks for a re-check; it stops at the fourth NO-GO in a row.

**A re-check is a new session in every harness, and it starts from the earlier rounds, not from zero.**
1. Read `OUT` whole: it is what the readers before you found out. The brief's changes are
   under its `## Amendments`; `git diff --stat <old sha> HEAD -- <the paths of the brief's Touch: and of "Made at">`
   says
   what moved in the code.
2. What an earlier round found sound stands: its compared values, its walked example, its inputs, its decisions. Do not
   open that code again, unless the diff changes the line of the brief that rests on it or the file itself has changed.
   It stands as work done, never as an answer: a new example that breaks the Goal is a finding, also when an earlier
   round or a small fix settled that very case.
3. Four questions: is each finding answered (what is left of one may now be a small fix); **is each rule that the
   amendment changed or added right**, also one that an earlier round proposed: a new rule, so two inputs of your own
   against it, under `### Inputs tried`; does a changed line break by step 2 or 3 above; does the rest of the brief now
   contradict a changed line.
4. The new round has rows only for what you looked at now, and `as round <n>` for a section that stands.

Answer in at most 10 lines: the verdict, the findings, the path of `OUT`.
