# Methodology and limitations

This page explains what `agent-replay-benchmark` measures, what its numbers mean, and where its limits are. Read it
before trusting a table or publishing a comparison.

## What is measured

The benchmark uses **teacher-forced replay**. Every request in a replay suite is the exact prompt history and tool
definitions that a real coding agent (`omp`) sent at that turn. The model under test answers once; nothing is executed,
and the next turn sends the recorded history again rather than the model's previous answer.

- **Main stream**: turns of the primary coding-agent session (`main/e0`, `main/e1`, ...), growing from 18.1k tokens to
  about 231.1k tokens before compaction.
- **Subagents**: interleaved tool-using subagent sessions recorded inside the same run (72 and 100 requests in
  `conv-3`), sent in their original chronological order so prefix-cache evictions match the real session.
- **Compaction**: the summarization turn (`main/c0`) where the agent compresses its history before continuing on a fresh
  epoch.

The one exception to teacher-forcing is `--own-compaction`, which replaces the recorded summary with the model's own
summary for turns after compaction; its numbers are comparable only against the same model's normal run over the same
selection (see [comparing.md](comparing.md#testing-a-models-own-compaction)).

## What a verdict means

Every request receives one verdict from the closed `grading.CODES` table (see [results.md](results.md#verdicts)):

- **FAIL**: the answer would have broken the agent loop — a request or server error, generation cut at the token cap
  (`length`), an empty answer, unparsable tool-call JSON (`bad_json`), an unknown tool name, tool-call markup leaked as
  raw text (`markup_text`), runaway repetition (same call 3+ times, repeated text, or looping in thinking before a
  cutoff), or a broken compaction (tool calls in a compaction, missing mandatory headings, too short, or retaining under
  30% of required facts).
- **WARN**: a recoverable or unusual response — schema problems the agent can drop or repair, an off-pattern first step,
  stopping early or emitting text where a call was due, invalid syntax written to a file, a recovered thinking loop, or
  a reference-free context check failure (`edit_no_match`, `edit_unseen_file`, `edit_noop`).
- **PASS**: a well-formed response that avoids those failures and warnings. **PASS does not mean the answer is
  correct**; it means the answer is structurally valid and plausible for the turn.
- **SKIP**: the request's prompt plus the output reserve (4,096 tokens for replay; 512 tokens for `depth` with thinking
  off) exceeded the server's configured context window.

## What the agreement figures mean

Agreement figures compare a model's response against a yardstick. Each has a different ceiling:

- **Same tools as recorded**: the share of turns where the model called the exact same tool names with the same counts
  as the recorded agent (order and arguments ignored). Because the recording is a single sampled trajectory at
  temperature 0.6, good models reach only about half (roughly 43–50% on the shipped 58-request `large` runs). It is
  informational and never raises a WARN.
- **In line with reference models**: the share of turns whose first action category (`look`, `wait`, `change`,
  `delegate`, `plan`, `<text>`) matches either the recording or at least two distinct reference models. `look` is
  always accepted, so the check can fail on only 224 of the 469 graded turns in `conv-3` (on the other 245 the recording
  took a `look` step). Any working model reads 97–98% here; a drop below that points to off-pattern behaviour rather
  than fine-grained quality differences.
- **Accepted tool % and On target**: informational shares comparing the first tool name and its normalised target
  against the recording and usable reference runs (never raises a WARN; omitted when viewing a reference run listed in
  the sidecar).
- **Reference-free context checks**: `Edits that match seen text %` and `Paths known %` check tool arguments against
  what the agent has seen in its prompt history, with no reference model needed. `path_unknown` is a count only (no
  WARN) because a model can correctly infer a path from abbreviated output or naming conventions.
- **`--reference` levels (`step`, `targets`, `calls`, `exact`)**: judge one run directly against another saved run.
  These require `--temperature 0` on both runs. Above temperature 0, sampling noise dominates: on the shipped 58-request
  `large` pairs, `Q8_0` at temperature 0.6 (two runs with different speculative decoders, `MTP` and `DFlash2`) agrees
  with itself on 88% (77–94%) of first steps, 48% (36–61%) of tool lists, 28% (18–40%) of targets, and 14% (7–25%) of
  full calls. At temperature 0, both shipped `UD-Q8_K_XL` pairs (with thinking and with `--thinking off`) are 100%
  (94–100%) identical across all 58 turns at every level.

## Limits

1. **No recovery is measured.** A model never sees the consequences of its own answer. A model that makes a mistake and
   fixes it two turns later looks the same as one that never notices. End-to-end task success is not measured at all.
2. **One session.** The default `coding` fixture (`conv-3`) is one C# task, one agent (`omp`), recorded on one model
   (`qwen3.8-flash-next`). Differences observed here may not carry over to other languages, agents, or task shapes.
3. **The recording is not ground truth.** It is one working trajectory; the recorded model also made mistakes and took
   detours.
4. **A small reference set.** The shipped reference set is seven models of five families (`Qwen3.8-27B`,
   `Qwen3.8-Flash-Next` and `Qwen4-35B-A3B`, all `qwen`; `Inkling-2-Mini`; `Ornith-1.5-122B`; `Muse-Glimmer-1.5-30B`;
   `NemoChonk-Nano-95B-A7B-Preview`), and one of them (`Qwen3.8-Flash-Next`) is the recording's own model. All 469
   graded turns have usable answers from two or more reference models of at least two families, but only 9 of 18 shipped
   reference runs cover `full`, and 14 of the 18 are of the `qwen` family.
5. **Sample sizes.** The default `large` preset has 58 requests. Every share prints a 95% Wilson score interval; at 50%
   over 58 requests the margin is roughly ±12–13 percentage points (38–62%), so small differences between runs are
   usually within sampling noise.
6. **Requests are not independent.** Consecutive turns share almost all of their context and belong to the same task.
   The effective sample size is smaller than the request count, so intervals and tests that assume independence (Wilson
   intervals, McNemar tests, logistic depth trends) are somewhat too narrow.
7. **Speed and cache behaviour.** Replay prefills are mostly cache hits (about 97% in `conv-3`), so cold prefill rests
   on very few requests (use `--suite depth` for cold prefill). Client-clock timings include the network and JSON
   parsing. Thermal state and background load are not controlled; run one benchmark at a time on an idle server.
   Estimates are marked `~`.
8. **Redaction.** Prompts were scrubbed for personal data before publication, which changed prompt lengths by a few
   tokens compared to the original session.
9. **Thinking text is not stored by default.** Reasoning text is saved only when `--save-reasoning` is passed, so
   reasoning quality is not judged (numeric repetition stats are still computed to catch thinking loops).

## What it is good for

Within those limits, the benchmark is well suited to:

- **Finding broken tool calling and template problems fast** (especially with `smoke`, `sanity`, `toolcall`, and
  `quickstart`).
- **Ranking quants of one model against its best quant** using `--temperature 0` and `--reference FILE --match targets`.
- **Measuring an engine's speed and cache behaviour** on a realistic long-context coding session, plus cold prefill and
  needle recall with `--suite depth`.
- **Catching regressions between server builds** with `--compare-state` and `--gate`.

## How to make a fair comparison

- Use the **same preset** (or selection), **same temperature**, and **same `--thinking` setting** on every run.
- Run from the **same client machine** against a **loaded-and-idle server**, one run at a time.
- Use **`--temperature 0` with `--reference`** when comparing quants of the same model.
- Run **repeats (`--repeat N`, `--noise-floor`)** before believing a small difference at temperature > 0.
