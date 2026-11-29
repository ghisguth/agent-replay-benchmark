Reference runs (state files) of high-fidelity models = the expected answers; tools/build_checks.py reads every *.jsonl.gz (or *.jsonl) here (and nothing in fixtures/samples/) to build "accepted". A step is accepted when 2 distinct models (model id without org/quant/format tags) took it, or the recorded agent did.
Other shipped runs (to compare against, never graded against or used for grading) live in fixtures/samples/: make add-sample FILE=states/x.jsonl.
Runs here are stored gzipped (x.jsonl.gz, deterministic, written by tools/add_ref.py); the wheel carries them all.
The wheel carries only the quickstart samples; the large and full ones are in the git repository.
Add a run with: make add-ref FILE=states/x.jsonl   (tools/add_ref.py: scrubs host names, scans for personal data,
copies the file here, rebuilds fixtures/conv-3.checks.json; --dry-run first shows what would be replaced).
The host alias table is sources/hosts.json (gitignored, never committed); without it hosts become host-<sha1 prefix>.
An --own-compaction run is never a reference: after its compaction it continues on a summary that run wrote, so its
steps past that point are not the fixture's steps. tools/add_ref.py refuses such a file before it copies anything, and
tools/build_checks.py skips one if it finds it here.
Rebuild the sidecar alone with: python3 tools/build_checks.py

Answers that are FAIL, or WARN for anything but "off pattern", do not add to "accepted" (tools/build_checks.py broken()).
A run note (--run-note, e.g. MTP, DFlash2) is part of the header and stays when a file is added; the two llama.cpp Q8_0 runs carry MTP and DFlash2.

### Reference set in numbers (written by tools/build_checks.py --write-readme; do not edit this block)
2 reference models, from 1 family (qwen).

All reference models are of one family (qwen): accepted steps reflect that family's habits.

One of these models (qwen3.8-flash-next) is the recording's own: its runs re-answer turns the recording has already
answered, so a turn below with answers from two or more reference models may have the recording's model as one of
them, and the two-model rule there counts the recording agreeing with itself.

468 of 469 graded turns have answers from two or more reference models, so only those can accept a step the recording
did not take; 0 have no reference answer at all.

469 of the 469 graded turns get all their reference answers from one family, so the two-model rule there counts that
family twice.

"in line with reference models" can fail on 224 of 469 turns: on the rest the recording took a `look` step, and `look`
is accepted everywhere.

4 of 10 runs cover the whole fixture (`full`); the rest stop at a context limit, so they never reach the subagent
turns or the 141 turns after the compaction.

### End of the reference set numbers
