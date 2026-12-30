# Fixtures, references and samples

- `fixtures/conv-3.json.gz`: the `coding` fixture, a 470-request coding-agent session (298 main-agent requests
  including the compaction, and two subagents with 72 and 100 requests). `fixtures/judge.json.gz` is the `judge` case.
- `fixtures/conv-3.checks.json`: expectations per turn (required compaction headings, subagent report patterns,
  accepted action categories). Built by `tools/build_checks.py` from the references.
- States in `fixtures/refs/` and `fixtures/samples/` are stored gzipped (`name.jsonl.gz`, about a quarter of the
  size). Any command that takes a state reads `.jsonl` and `.jsonl.gz` alike and `name`, `name.jsonl` and
  `name.jsonl.gz` are one name (a plain file beside a gzipped one wins); only writing and `--resume` need plain JSONL
  (`gunzip` a state first). The sha256 a header records for a reference run is that of its content, so it does not
  change with the compression.
- What an installed copy (`pipx install`) carries: the fixtures, the sidecar, every reference run and the `quickstart`
  samples (one per engine, 5 requests each). The `large` and `full` samples are in the git checkout only
  (`https://github.com/ghisguth/agent-replay-benchmark/tree/main/fixtures/samples`); naming one there says so.
- `fixtures/refs/` (18 runs, see [`fixtures/refs/README.txt`](../fixtures/refs/README.txt)): the expected answers, runs
  of high-fidelity models (Qwen3.8-27B at UD-Q8_K_XL, Q8_0 and mlx 4bit, Qwen3.8-Flash-Next at GSQ-RCO and UD-IQ1_S and
  Q8_0, Qwen4-35B-A3B at UD-Q8_K_XL, Inkling-2-Mini at UD-Q8_K_XL, Ornith-1.5-122B at UD-IQ3_XXS, Muse-Glimmer-1.5-30B
  at Q8_0, NemoChonk-Nano-95B-A7B-Preview at UD-Q8_K_XL, on llama.cpp and Splash; the UD-Q8_K_XL and Q8_0 `large` runs
  at temperature 0, with thinking and with `--thinking off`, are the
  yardstick for `--reference`). Steps are counted per distinct model, not per run.
- `fixtures/samples/` (84 runs): shipped runs to compare with, never used for grading. They include the quickstart run
  of every supported engine on an M2 Max 64GB with Qwen3.8-27B, larger runs of several models and quants, the
  temperature-0 `large` runs of the 4-bit Qwen3.8-27B quants (UD-Q4_K_M, Q4_0, mlx 4bit, GPTQ; with thinking and with
  `--thinking off`) to judge with `--reference`, and a second UD-Q8_K_XL run of each, identical to the reference.
  The canary quant ladder of Qwen3.8-27B (Q4_0 down to UD-IQ1_S) is there too, see `docs/results.md`, and the
  first `depth-1m-full` run: Qwen4-35B-A3B UD-Q8_K_XL on Splash 1.7.7, all 33 cases found up to 793k real tokens.
  Qwen4-35B-A3B (MLX 4bit and oQ3e-mtp on an M2 Max and a 32 GB MacBook Air) and Ornith-1.5-122B (UD-Q2_K_XL and
  UD-IQ3_XXS) `coding-large` runs are there too.
  Qwen3.6-35B-A3B (UD-Q8_K_XL) and flint (Q8_0) each have a temperature-0 `coding-large` run too (no subagents,
  131072 context), samples only, not references.
  Muse-Glimmer-1.5-30B (UD-Q4_K_XL `coding-full`; Q8_0, UD-Q4_K_XL and Q4_K `coding-large`) and
  NemoChonk-Nano-95B-A7B-Preview (UD-Q8_K_XL, UD-Q4_K_XL and UD-IQ3_XXS `coding-large`) are there to compare with their
  reference runs. Two fine-tunes of Qwen4-35B-A3B, ThinkingCap (Q8_0) and Swift (Q8_K_XL), have a `coding-full` run each
  and stay samples: their names count as models of their own, so as references they would let Qwen4 agree with itself.
- `docs/capture-traces.md`: how to capture a session and build a fixture (needs raw session sources).

A fixture is a file, but you rarely type its path. `--fixture` takes a name or a path: `--fixture judge` replays
`fixtures/judge.json.gz`, `--fixture conv-3` replays the coding fixture, and `--fixture /tmp/builds/scratch-1.json.gz`
replays a fixture you built. A name is a file in `fixtures/` without its suffix; a name that is not shipped and does not
look like a path is refused with the names that are shipped. `python3 replay_bench.py --list-fixtures` prints the
fixtures `fixtures/` holds — name, what it is, request count, biggest prompt, stream count, and the model the session
was recorded on — which is where a second fixture shows up the moment it is installed there.

A reference or a sample says which fixture it ran on with that fixture's sha256, so the same folders serve all
fixtures: `tools/build_checks.py` takes only the runs whose recorded sha256 matches the fixture it is rebuilding,
and needs two of them. A second fixture gets its own `fixtures/<name>.checks.json` once it has two reference runs
of its own; nothing about `conv-3` moves because of it.

A fixture's sidecar is matched by its content, not only by its name: the file named after the fixture is used when it
has no `fixture_sha256` or that digest is the fixture's; otherwise the first `fixtures/*.checks.json` whose
`fixture_sha256` equals the fixture's is used, so `cp fixtures/conv-3.json.gz /tmp/conv-3-copy.json.gz` grades with
the same expectations as the shipped fixture. When no sidecar fits, the run says so once on stderr —
`warning: <fixture>: no sidecar matches its sha256 (…); grading without expectations` — and stdout keeps only the
report. `judge` keeps its expectations in the fixture itself and the case suites have none, so neither ever says this.

```bash
# your run against the quickstart run of Splash with the GGUF model, no server needed for the sample
python3 replay_bench.py --state states/my_run.jsonl --compare-state coding-quickstart_t0.6_gguf
```

- `fixtures/baselines/` (15 runs): shipped high-precision runs of a case suite, one per model family (and reasoning
  effort), that a canary, math or reasoning run finds by itself for its token view (`docs/comparing.md`, Token
  inflation). They never change a verdict and are not graded against; the wheel carries all of them.
  `fixtures/baselines/README.txt` says what a baseline is and how to add one; all of them are full precision except
  Ornith-1.5-122B (UD-IQ3_XXS).

A name given to `--state`, `--compare-state` or `--reference` is a path, a file name or a unique substring of one,
searched in the states folder, `./states` (when it differs), `fixtures/refs/`, `fixtures/samples/` and
`fixtures/baselines/`. An ambiguous
name lists the matches, an unknown one suggests the closest names.

A state records the fixture it ran on by name and sha256, never by path (paths are personal data). Shown again
with `--state`, that fixture is looked for in `fixtures/`, then in the state file's folder, then in the current
directory, and the run is regraded with the current grading and the transcript shown when one of them has that
sha256. A fixture you built is usually in none of them: give it on the command line,
`--state run.jsonl --fixture my/fixture.json.gz` (it applies to the `--compare-state` and `--reference` files too,
with `--state` or in a live run). Without it the run keeps its stored verdicts and one line says the fixture was
not found; a file of that name with another sha256 says it changed since the run, and a `--fixture` whose sha256 is
not the run's is refused, naming both digests.

### Tools

These need a git checkout (see "Before you start").

- `make triage` (`tools/triage_states.py`): what is new in `states/` since the last triage.
- `make add-ref FILE=states/run.jsonl` (`tools/add_ref.py`): scrubs host names, scans for personal data, copies the run
  into `fixtures/refs/` and rebuilds `conv-3.checks.json`.
- `make add-sample FILE=states/run.jsonl`: the same into `fixtures/samples/`, checks untouched.
- `make add-baseline FILE=states/run.jsonl`: the same into `fixtures/baselines/` (case-suite runs only, see
  `fixtures/baselines/README.txt`), checks untouched.
- `tools/replay_divergence.py`: tool-choice divergence matrix across saved runs.
- `tools/noise_floor.py`: self-agreement noise floor across repeated runs of one configuration (`--write` feeds
  `--noise-floor`).
- `tools/mock_server.py`: mock servers (llama.cpp, Splash, Kapitsa, MTPLX, Ollama, LM Studio, OMLX, mlx-dspark,
  mlx_lm, generic) on 127.0.0.1 for tests.
- `tools/proxy.py`, `tools/capture_fixture.py`, `tools/omp_*.py`, `tools/redaction.py`, `tools/pii_patterns.py`: capture
  proxy and fixture build pipeline — a recorded omp session, or a proxy capture of any OpenAI-compatible agent
  (`tools/capture_fixture.py build --capture captures/dumps/TOPIC -o fixtures/NAME.json.gz`), see
  `docs/capture-traces.md`.


---

## Sanity suite

`--suite sanity` (or `--preset sanity`) runs ten generic cases graded by validators only, with no judge model: a
conventional-commit line, routed JSON, one tool call, a tool conversation, a counting stop condition, two tool calls in
one turn, tool choice among three, a word problem, a code hidden in about 8k tokens of notes, and a Unicode echo.
`smoke` is the first four. `tools/mock_server.py` answers all ten correctly. A saved sanity or smoke state is regraded
with the current validators when shown again.

---

## Tool-call suite

`--suite toolcall` (or `--preset toolcall`) runs sixteen generic cases on the tool-call path only: the chat template,
the server's call parser, JSON escaping of code inside arguments, restraint, parallel and dependent calls, and tool
results. Validators grade them, with no judge model, and a failure names the argument and the character that was
wrong (`content differs at char 173: expected '\\' got newline`). `tools/mock_server.py` answers all sixteen correctly;
`--break escape`, `--break markup` or `--break extra-key` makes exactly one of them answer in a named wrong way, so the
failing verdicts are covered offline too.

| Case | Passes when |
|---|---|
| `TL01_WRITE_EXACT` | `write_file.content` equals the prompt's 40-line file (quotes, `\n` escapes, f-string, regex); a copy without the final newline counts as the same file |
| `TL02_WRITE_WIN_JSON` | the same, at a Windows path, with a JSON snippet whose quotes and backslashes stay escaped (its `path` field takes the path as given, not workspace-relative) |
| `TL03_UNICODE_ARGS` | accents, CJK, emoji, a zero-width joiner and a skin-tone modifier come back identical |
| `TL04_LONG_ARGUMENT` | a 300-line file arrives complete in one argument, not cut (runaway cap 32768 tokens, not the default 8192) |
| `TL05_NESTED_SCHEMA` | an array of objects with an enum, an integer and an optional null, with the asked values |
| `TL06_ENUM_BY_DESCRIPTION` | the enum member whose description fits the ask, not free text in its place |
| `TL07_INTEGER_FIELD` | "port 8080" arrives as a JSON number, not the string |
| `TL08_NO_INVENTED_KEYS` | a boolean and omitted optionals, with no invented keys (any extra key is a WARN) |
| `TL09_TOOL_CHOICE_24` | one of 24 similarly named tools, with the right status |
| `TL10_NO_TOOL_NEEDED` | no tool call, and the answer right |
| `TL11_THREE_PARALLEL` | exactly three calls in one turn, with the three asked arguments |
| `TL12_SEQUENTIAL_DEPENDENCY` | one call only: the second call needs the first result, so a guessed argument fails |
| `TL13_TOOL_RESULT_VALUE` | the value from the tool result is in the answer and the call is not repeated |
| `TL14_TOOL_ERROR_CORRECTION` | "file not found: did you mean b.py?" gives the corrected call, not a repeat |
| `TL15_LARGE_RESULT_ANSWER` | one line out of about 6k tokens of tool result is quoted, with no new call for it |
| `TL16_NO_MARKUP_LEAK` | the call comes through natively, with no `<tool_call>` markup in the content |

Temperature defaults to 0 as for `smoke`, and a saved toolcall state is regraded with the current validators when shown
again. The suite has only ever been run against the mock server: it wants one real run per engine to shake out
validator strictness, and `TL10_NO_TOOL_NEEDED` and `TL12_SEQUENTIAL_DEPENDENCY` are the likely over-strict ones.

---

## Depth suite

`--suite depth` (or `--preset depth`) answers two questions a replay can only answer indirectly — the replay
prefills are about 97% cache hits — with generated prompts and no fixture: **does the model still find things at
depth**, and **how fast is cold prefill**.

The 18 cases are one generated operations log at each of six nominal sizes (8k, 16k, 32k, 64k, 128k, 192k tokens),
with a handover code planted in a single line at 10%, 50% or 90% of the text, and a question that asks for that code
and nothing else. `--test DP_064K_P50` runs one case, as a depth run: a selection of only depth ids is this suite
without `--suite depth`. Temperature defaults to 0 as for the other case suites, `max_tokens` is capped at 64 and
`enable_thinking` is sent false, so time to first token measures the prefill. `--thinking on` sends `max_tokens`
4096 instead (a 64-token cap would cut every thinking model off) and its time to first token includes the thinking
phase; the header's `request.max_tokens` records the value sent.

Two larger tiers are presets: `depth-1m` runs the eleven sizes from 8k to 1M with the needle at 50% only, and
`depth-1m-full` all thirty-three cases (10%, 50% and 90%). A size above the server's context stays a SKIP row, never
filtered out of the selection. Nominal sizes send about 77% of their tokens on Qwen-style tokenizers, so "1M" is
about 770k real tokens: at ~800 tok/s prefill `depth-1m` takes about an hour and `depth-1m-full` about three (the
prefill ceilings are sized for a 100 tok/s server, so a slower one is not cut off).

**The sizes are nominal.** There is no tokenizer in the standard library, so a prompt is sized by characters at
3.2 characters per token, 10% under the nominal size, and the table reports the prompt tokens the server
actually sent back. The ratio is below the usual 3.5 because some tokenizers (Qwen) count one token per digit, so
the haystack's lines are mostly words and digits stay under 6% of the text. The size label in the report is nominal;
the token column is the truth. The exact count below never resizes the prompt: every model is sent the same text, so
a size compares across models and tokenizers, and its In column differs by tokenizer. Depth runs made before this
sizing, at 3.5 characters per token, sent longer prompts and are not comparable size for size.

When the server offers one, the run asks for the exact prompt count, trying in order: Splash's
`/v1/chat/completions/count_tokens` (see `docs/servers/splash.md`), llama.cpp's
`/v1/chat/completions/input_tokens` (see `docs/servers/llamacpp.md`), then the server root's
`/apply-template` + `/tokenize` pair (one token short on llama.cpp — the BOS token). Before each model's table
opens, a depth run prints `prompt tokens of <model>: counted by the server (<endpoint>)` above it — or `~ estimate`
when no route answers — and works the SKIP check and the prefill ceiling from the count (the result line stores it
as `prompt_tokens_counted`); without a counting route the estimate stays, marked `~`.

**Each case is a cold prefill on purpose.** Consecutive prompts share no prefix: every case opens with a different
sentence and is generated from a different seed, so the server's prefix cache cannot hide the prefill. On llama.cpp,
which has no cache salt, the cold cases (`DP_`) also carry `cache_prompt: false`, so they compute the whole prompt
even if the slot still holds it (see `docs/servers/llamacpp.md`). If the server does report a warm prefix —
more than 10% of the prompt cached — the case is a WARN with a `warm_prefill` note,
`cache hit, not a cold prefill (cached N of M prompt tokens)` (a missed code stays a FAIL and carries the note too),
and the depth table marks that size's prefill with `!`: the number measures nothing. `--max-context` and the
server's own context window skip the sizes that do not fit, with a prompt + reserve rule: the reserve is 512 tokens
with thinking off (the 64-token answer plus room for tokenizer overshoot when the prompt size is an estimate) and the
replay turn's 4096 with `--thinking on`. So `--max-context 32k` runs the 8k, 16k and 32k sizes with thinking off.
With an exact count the rule uses it; without one the 32k size fits only by the character estimate, and a tokenizer
that counts more tokens than that makes a 32k server reject it.

The time the suite needs at each size is not a number to write down: it is prompt tokens ÷ your prefill speed —
measure it on the machine you run it on, then compare the two answers against the recall columns.

A depth case also carries a prefill allowance (`prefill_seconds`: the size estimate at a 100 tok/s floor with a ×1.5
safety factor, never under 600 s), so a slow prefill is never cut as a runaway: the seconds cap counts the generation
from the first token, and a prefill past the allowance ends as a timeout. The answer clock is 120 s with thinking off
and the replay reserve (1800 s) with it on.

| Size     | Found 10% | Found 50% | Found 90% | Prompt | TTFT p50 | Cold prefill tok/s | Cached TTFT p50 |
|----------|-----------|-----------|-----------|-------:|---------:|-------------------:|----------------:|
| **8k**   | ✓         | ✓         | ✓         |  7,362 |   0.61s |             12060 |         0.04s |
| **16k**  | ✓         | ✓         | ✓         | 14,729 |   1.18s |             12480 |         0.05s |
| **32k**  | ✓         | ✓         | ✗         | 29,461 |   2.46s |             11980 |         0.06s |
| **64k**  | ✓         | ✓         | ✗         | 58,926 |   5.05s |             11660 |         0.08s |
| **128k** | –         | –         | –         |      – |        – |                  – |               – |
| **192k** | –         | –         | –         |      – |        – |                  – |               – |

*sizes are nominal (the prompt is generated by character count, cases/depth.py); Prompt is what the server reported,*
*and a prefill marked ~ is the client clock, not the server's number.*

`✓` / `✗` say whether the code came back at each of the three needle positions (a cache-hit WARN still shows `✓`),
`–` is a SKIP. `Cached TTFT p50` appears only with `--depth-warm`, which sends the probe family (`DW_`) right
after each cold case. A probe is not a re-asked question but a follow-up turn: the cold messages unchanged, an
assistant "Noted.", then the warm question as a new user message — so the probe contains the whole cold prompt, the
server's replay page and all, and a hybrid server can resume from cache instead of recomputing. The shape matters on
hybrid models served by Splash, which resume only from a saved recurrent state: replacing only the question diverges
before the last replay page on 14 of the 33 cases. This was found by tokenizing every case on Splash 1.7.7 with
Qwen4-35B-A3B; on the other 19 the shared prefix reaches the page. A probe that diverges there recomputes everything
(live: 8k P10 17.4 s and 8k P50 16 s, 0 cached; 64k P50 198 s against the cold 158 s); one that does not is a hit
(live: 32k P50, 0.6 s, 24,768 cached). The follow-up shape, tested live on 8k P10: 0.6 s, 6,272 cached, `prefix_end`,
the right code. A probe the server did not serve from cache (under 80% cached) is a WARN with a `cold_probe` note and
is left out of Cached TTFT: it measured a second cold prefill, not the cached floor. Warm probes are never counted in
the recall or prefill columns. With `--compare-state` the table gains the baseline's prefill and the change per size.

Like the tool-call suite, `depth` has only ever been run against the mock server; the haystack style wants one real
run per engine to check that the needle is neither found trivially nor missed for formatting reasons.


## Math, reasoning and canary suites

`--suite math` runs 30 word problems from GSM8K-Platinum, `--suite reasoning` 30 BIG-Bench-Hard questions, and
`--suite canary` both, so the 95% Wilson interval at 60/60 is 94-100%. Each domain has two tiers, which the report shows
as separate rows. The base tier (cases 01-20, unchanged since 0.2.1) is `MT01`-`MT20` (6 of 2-3 recorded solution steps,
8 of 4-5, 6 of 6 or more) and `RS01`-`RS20` (four each of `boolean_expressions`, `navigate`, `web_of_lies`,
`tracking_shuffled_objects_five_objects` and `logical_deduction_five_objects`). The hard tier (cases 21-30) is
`MT21`-`MT30`, the ten GSM8K-Platinum consensus rows with a whole-number answer and the most solution lines (ties by
lowest row index; rows 628, 454, 871, 254, 603, 746, 756, 807, 881, 924), and `RS21`-`RS30`: the first four
`tracking_shuffled_objects_seven_objects`, three `logical_deduction_seven_objects` and three `multistep_arithmetic_two`
examples. The tier follows from the case number and is not in the data module. They exist to show an aggressive quant
(2-bit, 3-bit) or a kernel change breaking core arithmetic or logic: a healthy model sits near 100%. No fixture and no
judge model; they take none of the replay selection options.

Each prompt ends with `End your reply with a single line: FINAL: <answer>`, and the last such line is the answer.
Numbers ignore `$`, thousands commas and a zero fraction (`$1,250.00` is `1250`); two different numbers on the line
fail. Options take `Yes`/`No`, `True`/`False` in any case and `(A)`-`(G)` with or without brackets; a multistep
arithmetic answer is an integer that may be negative. Without a `FINAL` line, a `\boxed{}` (math) or a last line that is
only the answer is read, and a correct one is a WARN (`no FINAL line, answer read from ...`); a wrong answer is a FAIL
that says `expected 42, got 48`, no answer at all `no FINAL answer found`, and a reply cut at the cap before a
`FINAL` line `cut at 8192 tokens before a FINAL line`. One tag pair around the whole answer
(`<answer>False</answer>`) is dropped. Thinking is not forced off, because the
model needs its scratchpad; the answer is capped at 8192 tokens whatever `--thinking` says, since a server may ignore
the switch (recorded in the state header's `request`); 0.2.1 states were capped at 4096, so their cut cases are not
comparable. Temperature defaults to 0. The canary suites add a table with a row for Math base, Math hard, Reasoning base
and Reasoning hard (`--suite math` and `--suite reasoning` show the two rows of their domain, and a state from before
the hard tier two rows) with P/W/F, PASS % and its Wilson interval, and with `--compare-state` the baseline and the
change. A run of a lower quant also gets the token view against a shipped baseline (below).

The questions are in `bench/cases/canary_data.py`, written by `tools/build_canary_data.py` from the upstream datasets
(downloaded once, cached under `sources/canary/`, the same module byte for byte on every run); each case records its
upstream row. Licences are in `THIRD_PARTY_NOTICES.md`. `tools/mock_server.py` answers all of them correctly and
`--break canary` spoils `MT01` (a wrong number) and `RS01` (no `FINAL` line). The pass floor, the hard tier and the
token budgets have only been checked against the mock server: they need a real run per engine (Q8 against Q2/Q4,
thinking on and off) to confirm; the hard tier is not calibrated yet.


## Vision suite

`--suite vision` runs eleven cases whose user message is a text part plus `image_url` parts (data URLs,
`data:image/png;base64,...` or `data:image/jpeg;base64,...`), built only when a case is first built, never at import.
`VS01`-`VS05` are drawn by `bench/cases/vision_img.py` in pure Python (an 8-bit RGB encoder over `zlib` and a
hand-written 5x7 glyph table), the same bytes on every build:

| Case | Image | Asks for |
|---|---|---|
| `VS01_OCR_CODE` | 560x280 alert screenshot | the error code and the port (`ERR-7492`, `8443`) |
| `VS02_COLOR_COUNT` | 448x448, nine filled shapes | a JSON count by colour (red 4, blue 3, green 2) |
| `VS03_BAR_CHART` | 560x364 bar chart | the tallest and shortest bar and one bar's value (`CACHE`, `AUTH`, `QUEUE` 60) |
| `VS04_GRID_LETTERS` | 448x448 3x3 letter grid | the top-right letter and the letter left of `R` (`T`, `H`) |
| `VS05_MULTI_IMAGE_DIFF` | two 336x224 status panels | the service that changed and its new status (`BILLING`, `FAIL`) |

`VS06`-`VS11` send real images, files in `bench/cases/vision_assets/` shipped in the wheel and read when the case is
first built:

| Case | Image | Asks for |
|---|---|---|
| `VS06_TERMINAL_OCR` | 2558x1488 PNG, Retina terminal, `git log` | two short hashes (`d04f206`, `c5f7ea9`) |
| `VS07_PHOTO_COUNT` | 3000x4000 JPEG, mugs and spoons | how many mugs and spoons (3, 2) |
| `VS08_EXIF_ORIENTATION` | that photo stored turned, EXIF Orientation 6 | where the spoons are (`below` the mugs) |
| `VS09_SCENE_TEXT` | 1024x1024 JPEG, the lid of a tea can | brand mark and words (`M21`, `LUXURY TEA`) |
| `VS10_UI_STATE` | 1540x1030 PNG, settings window | selections (`Application`, `Behavior`, `System`) |
| `VS11_SIGN_AND_BIRD` | 1024x1024 JPEG, a bird above a sign | sign, bird (`DANGER KEEP BACK OF FENCE`, crow/raven) |

The real images are the maintainer's own photos and screenshots. `tools/build_vision_assets.py` makes them from the raw
files in the gitignored `sources/vision/` by dropping segments and chunks, never re-encoding: a JPEG keeps its JFIF
APP0, tables, frame and scans and loses every other APPn (EXIF, XMP, ICC) and comment; a PNG keeps IHDR, PLTE, tRNS,
IDAT, IEND, sRGB, gAMA and iCCP and loses text, time, EXIF and density chunks. For `VS08` it adds one APP1 that carries
only Orientation 6. Its output is the same bytes on every run, and `bench/cases/vision_assets.py` pins each file's
sha256 and size: a file that differs is refused with one `error:` line. `VS08` tests the server rather than the model:
a server that applies EXIF before resizing shows the spoons below the mugs, one that ignores it shows them to the right,
and the FAIL says `expected below (EXIF orientation applied), got right`. The suite makes no claim about general
photographic perception.

The expected answers are constants in `bench/cases/vision.py`, read by the drawing, the validators and the mock server.
Validators ignore case, spacing, punctuation and markdown around the labels and values, take a JSON answer inside a
fence, a number word for a count and a sign split over lines; a wrong value is a FAIL that says
`expected blue 3, got 4` (a hash read as `d04f2O6` or a brand read as `M2l` is wrong). The answer is capped at 2048
tokens whatever `--thinking` says (the header's `request`); temperature defaults to 0. Like every case suite it takes
no `--parallel`.

A server that cannot take images answers an HTTP error; when its text says so (`transport.vision_refusal`: llama.cpp's
`image input is not supported`, or a 400/415/422/500 saying the model does not support images or vision) the case is
a FAIL with `vision not supported by server/model: <the server's message>`, and the cases left are SKIPs
(`not sent: the server refused the images of VS01_OCR_CODE`), so the run takes one request. Any other error stays the
usual `HTTP ...` FAIL. Error messages are scrubbed of base64 image data, nothing stores or prints a request body, and
the context check counts an image as about 1024 tokens, never its base64 text (a 3000x4000 photo included).

`tools/mock_server.py` answers a vision case right only when its images arrive as data URLs of the case's media type
whose bytes start with that type's magic (PNG `89 50 4E 47`, JPEG `FF D8 FF`), as many as the case sends, and answers
`VS08` as a server that applies EXIF only when the JPEG says Orientation 6 (else `SPOONS: right`); `--no-vision`
refuses every request with an image part the way llama.cpp does without a projector, and `--break vision` spoils
`VS02` only (one blue too many). The refusal wordings and the image path have only been run against the mock server.
