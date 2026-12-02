Baselines: shipped high-precision runs of case suites (canary, math, reasoning), one per (model family, suite).
A run of a lower quant of the same family finds its baseline by itself and reports how many more output tokens it
spends (the token view of the canary block, the `token_ratio` of the JSON report, the `token_ratio` gate metric).
A baseline never changes a verdict and is never used for grading; refs/ (replay grading input) and samples/ (other
runs, for comparison only) are separate folders.
The family is the model id without org, :tag, format and quant words (bench.state.model_key). With no baseline of the
run's own family, a looser match by the parts of the family key is tried (token_baseline.find): the run's name contains
the baseline's family (Swift-1.5-Qwen3.8-27b -> qwen3.8-27b), some of its sizes of the same version (Qwen4-35B -> qwen4-35b-a3b), the same vendor when one side names no version (qwen-27b ->
qwen3.8-27b; another version is another model and never matches), the same vendor for a run that names no size (Ornith-1.5 -> ornith-1.5-122b), or a weak match on a shared size or the variant words (Ternary-Bonsai-2-27B -> qwen3.8-27b), the weak
one only while a single family here qualifies (or one holds its vendor's highest version). Keep the families here distinct in size and variant words: a second
27B family makes every weak 27B match ambiguous. A baseline is skipped
for a run of the same model id, and for a run with another thinking setting, reasoning effort or max_tokens cap
(not sent matches only not sent; a run that sent "medium" may use a baseline that sent none). Capture baselines at the same effort as the runs they serve; the canary preset
sends none, so the shipped baselines record null.
A baseline should be full precision (8-bit or wider). One that is not is used all the same and the
report says "baseline is not full precision (<quant>)".
Runs here are stored gzipped (x.jsonl.gz, deterministic, written by tools/add_ref.py); the wheel carries them all.
Add a run with: make add-baseline FILE=states/x.jsonl   (tools/add_ref.py --baseline: scrubs host names, scans for
personal data, copies the file here; a replay run is refused; --dry-run first shows what would be replaced).
`--compare-state NAME` finds a file here by name like one in fixtures/refs or fixtures/samples.
Reasoning-effort baselines (canary, Q8_K_XL): Qwen3.8-27B has low and xhigh; Inkling-2-Mini and Qwen4-35B-A3B have low,
high and xhigh, and a run with another effort finds none (the effort-less run of each model is the older file; for
Qwen4-35B-A3B it is the model's default, high).
Effort-less canary baselines also exist for Qwen3.6-35B-A3B (UD-Q8_K_XL), Qwen4-35B-A3B (UD-Q8_K_XL), flint (Q8_0) and Qwen3.8-Flash-Next (Q8_0).
Ornith-1.5-122B (UD-IQ3_XXS, effort-less canary) is also here: it is not full precision. The UD-Q2_K_XL run of it
is kept as a sample in fixtures/samples/.
