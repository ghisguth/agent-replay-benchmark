"""Add the accepted first steps of reference runs to a fixture's checks sidecar.

Usage: build_checks.py [--fixture NAME|FILE] [--checks FILE] [--min-runs N] [--report] [STATE ...]
  STATE ...   reference state files (JSONL, gzipped or not; default: fixtures/refs/*.jsonl.gz and
              *.jsonl; fixtures/samples/ is never read)
  --fixture   the fixture to rebuild the sidecar of: a shipped name (conv-3) or a file path. Only the states whose
              header records that fixture's sha256 are used. Without it every fixture in fixtures/ is rebuilt: the
              ones with at least two reference runs of their own get a sidecar, the others are counted and skipped.
  --checks    sidecar to update (default: next to the fixture); needs --fixture. With --report it is the sidecar
              whose "vocabulary" block the report counts categories and targets with.
  --min-runs  a first-step category is accepted at a turn only if at least N distinct MODELS took it there
              (default MIN_RUNS = 2; the recorded agent's own step is always accepted; FAILs and WARNs other than
              "off pattern" do not count as a run taking the step). A model is the model id without organisation,
              quant and format tags (model_key()), so several quants or repeated runs of one model count once.
  --report    print the reference-set report (tools/ref_report.py) and write nothing; a rebuild prints the same
              report after its summary line. --format tui|markdown|json picks how it looks; --write-readme (with
              --fixture, not with --report) also rewrites the numbers block of the refs README (fixtures/refs/
              README.txt, or --readme FILE, which --write-readme needs).
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import ref_report  # noqa: E402 sys.path is set above

from bench import report, state, utils  # noqa: E402 sys.path is set above
from bench.cases import compaction, grading, replay, vocabulary  # noqa: E402 sys.path is set above

MIN_RUNS = 2   # distinct reference models that must have taken a step at a turn for it to be accepted there
DEFAULT_REFS_DIR = os.path.join(ROOT, "fixtures", "refs")
DEFAULT_README = os.path.join(ROOT, "fixtures", "refs", "README.txt")


class ReportAfterWriteError(ValueError):
    """The sidecar was written and only the reference-set report printed after it failed. The no-`--fixture` rebuild
    loop prints this as `sidecar written, report failed (...)`: after the write it can no longer claim no sidecar
    was written."""

    def __init__(self, path, cause):
        super().__init__("%s (after %s was written)" % (cause, path))
        self.path = path
        self.cause = cause


# Tokens at the end of a model id that name a quantisation or format, not the model.
_TAGS = {"gguf", "mlx", "4bit", "8bit", "gptq", "awq", "fp16", "bf16", "gsq", "rco"}


def model_key(model_id):
    """The model behind a model id, lower case, without organisation, quant (after ':') and format tags:
    'unsloth/Qwen3.8-27B-GGUF:Q8_0', 'mlx-community/Qwen3.8-27B-GPTQ-4bit' and 'qwen3.8-27b' all give 'qwen3.8-27b';
    '...Qwen3.8-Flash-Next-GSQ-RCO-GGUF' and 'unsloth/Qwen3.8-Flash-Next-GGUF:UD-IQ1_S' give 'qwen3.8-flash-next'."""
    name = str(model_id or "?").strip().lower().rsplit("/", 1)[-1].split(":", 1)[0]
    parts = name.split("-")
    if "mtplx" in parts:   # '-MTPLX-Optimized-Speed-FP16': everything from the engine tag on
        parts = parts[:parts.index("mtplx")]
    while len(parts) > 1 and parts[-1] in _TAGS:
        parts.pop()
    return "-".join(parts) or "?"


def broken(m):
    """True for a reference answer that must not widen "accepted": a FAIL, or a WARN for anything but being off the
    pattern (a schema problem, leaked markup, an early report): one weaker reference run would otherwise teach every
    later run that its broken step is fine."""
    if m.get("eval_result") == "FAIL":
        return True
    if m.get("eval_result") != "WARN":
        return False
    return any(n.get("code") != "off_pattern" for n in grading.result_notes(m))


# Key conv-3 counts formatted as ``key=val`` in the recorded summary (e.g. ``lineCorrectRate=88.8%``,
# ``autoWrong=57``, ``emitted=44``) so generic ``N noun`` extraction does not pick them up; graded generically.
_CONV3_COUNT_FACTS = (
    ("count", "44 pair"),
    ("count", "57 auto-wrong"),
    ("count", "74 auto-wrong"),
    ("count", "linecorrectrate=88.8%"),
)


def _followup_blob(turns, comp_idx, followup_limit):
    """The arguments of the first `followup_limit` recorded tool calls of the stream's next epoch, joined."""
    comp = turns[comp_idx]
    comp_epoch = (comp.get("epoch") or 0) + 1
    followup_args = []
    for e in turns[comp_idx + 1:]:
        if e.get("stream") == comp.get("stream") and (e.get("epoch") or 0) == comp_epoch:
            for tc in (e.get("recorded_answer") or {}).get("tool_calls") or ():
                followup_args.append((tc.get("function") or {}).get("arguments") or "")
                if len(followup_args) >= followup_limit:
                    break
        if len(followup_args) >= followup_limit:
            break
    return "\n".join(followup_args)


def _reference_summaries(ref_blocks_list, comp_cid):
    """The usable compaction summaries the reference runs gave at case `comp_cid`."""
    out = []
    for blocks in ref_blocks_list:
        for b in blocks:
            m = (b.get("results") or {}).get(comp_cid)
            if m and not m.get("error") and m.get("eval_result") != "SKIP" and m.get("content"):
                out.append(m["content"])
    return out


def build_compaction_facts(fixture, ref_blocks_list, followup_limit=20):
    """Build deterministic ``compaction.facts`` entries from recorded summary, reference runs, and follow-up calls.

    Identifier facts (``path``, ``id``, ``commit``, ``cmd``, ``branch``) are required when in the recorded summary and
    in at least one reference summary or the next ``followup_limit`` epoch-1 tool calls. Generic ``count`` facts
    require all reference summaries (or follow-up calls) to extract them to avoid prose coincidences.
    """
    turns = fixture.get("turns") or []
    comp_indices = [i for i, e in enumerate(turns) if e.get("kind") == "compaction"]
    if not comp_indices:
        return []

    comp_idx = comp_indices[0]
    comp = turns[comp_idx]
    comp_cid = replay.case_id(comp_idx + 1, comp)
    cwd = grading.entry_cwd(fixture, comp)
    rec_text = (comp.get("recorded_answer") or {}).get("content") or ""
    if not rec_text:
        return []

    followup_blob = _followup_blob(turns, comp_idx, followup_limit)
    rec_facts = compaction.extract_facts(rec_text, cwd=cwd)
    rec_paths = {v for k, v in rec_facts if k == "path"}
    rec_lower = rec_text.lower()
    foll_facts = compaction.extract_facts(followup_blob, cwd=cwd)
    foll_paths = {v for k, v in foll_facts if k == "path"}
    foll_lower = followup_blob.lower()

    ref_extracted = []
    for txt in _reference_summaries(ref_blocks_list, comp_cid):
        rf = compaction.extract_facts(txt, cwd=cwd)
        ref_extracted.append((rf, {v for k, v in rf if k == "path"}, txt.lower()))

    required = set()
    for kind, val in rec_facts:
        in_foll = compaction.fact_present(kind, val, foll_facts, foll_paths, foll_lower, allow_stem=False)
        if kind == "count":
            in_ref = bool(ref_extracted) and all((kind, val) in rf for rf, _, _ in ref_extracted)
        else:
            in_ref = any(
                compaction.fact_present(kind, val, rf, rp, rl, allow_stem=False)
                for rf, rp, rl in ref_extracted
            )
        if in_foll or in_ref:
            required.add((kind, val))

    for kind, val in _CONV3_COUNT_FACTS:
        if not compaction.fact_present(kind, val, rec_facts, rec_paths, rec_lower, allow_stem=False):
            continue
        in_foll = compaction.fact_present(kind, val, foll_facts, foll_paths, foll_lower, allow_stem=False)
        in_ref = any(
            compaction.fact_present(kind, val, rf, rp, rl, allow_stem=False)
            for rf, rp, rl in ref_extracted
        )
        if in_foll or in_ref:
            required.add((kind, val))

    return [{"kind": k, "value": v, "weight": 1} for k, v in sorted(required)]


def read_header(path):
    """(header of the first run block, its fixture sha256 or None, all blocks) of a state file. An `--own-compaction`
    or `--parallel` run is answered from its header line alone, with no blocks: it is never a reference."""
    if state.own_compaction_run(path) or state.parallel_run(path):
        header = state.first_header(path) or {}
        fx = header.get("fixture")
        return header, (fx.get("sha256") if isinstance(fx, dict) else None), []
    blocks = state.read_blocks(path)
    header = (blocks[0].get("header") or {}) if blocks else {}
    fx = header.get("fixture")
    return header, (fx.get("sha256") if isinstance(fx, dict) else None), blocks


def skip_own_compaction(path):
    """Say (stderr) once why an `--own-compaction` run is not read as a reference, whichever side of the read found
    it: after its compaction it continues on a summary that run wrote, so the requests past it are not comparable
    with the recording's steps. `tools/add_ref.py` refuses such a run at the door; this covers a state file that
    reaches here because it was put in the folder or named on the command line by hand."""
    print("%s: skipped, not a reference: it was made with --own-compaction, so the requests after its compaction "
          "continue on a summary that run wrote and not on the fixture's recorded history" % path, file=sys.stderr)


def _usable_results(blocks, fixture):
    """Yield ``(entry_key, metrics)`` for usable non-compaction results in `blocks`."""
    key_of = {replay.case_id(pos, e): grading.entry_key(e) for pos, e in enumerate(fixture["turns"], 1)}
    for b in blocks:
        for cid, m in b["results"].items():
            if cid in key_of and not (m.get("error") or m.get("eval_result") == "SKIP" or broken(m)):
                yield key_of[cid], m


def first_tools(blocks, fixture, vocab=None):
    """{entry key: first-step category} of the usable answers in a state file's blocks (results are keyed by
    case id)."""
    return {ek: grading.tool_category(grading.calls_from(m), vocab) for ek, m in _usable_results(blocks, fixture)}


def _add_target(buckets, calls, cwd, vocab=None):
    """Record the first call's tool name and normalized target into `buckets`."""
    if not calls:
        return
    first = calls[0]
    name = (first.get("function") or {}).get("name") or ""
    if name:
        buckets["tools"].add(name)
    kind, val = grading.target(first, vocab)
    if kind == "file":
        nv = grading.normalize_target_path(val, cwd=cwd)
        if nv:
            buckets["file"].add(nv)
    elif kind == "programs":
        if val:
            buckets["programs"].add(tuple(val))
    elif kind == "path":
        nv = grading.normalize_target_path(val, cwd=cwd)
        if nv:
            buckets["path"].add(nv)
    elif kind == "patch":
        nv = sorted({grading.normalize_target_path(p, cwd=cwd) for p in val if p})
        if nv:
            buckets["patch"].add(tuple(nv))


def _build_all(fixture, ref_paths, min_runs=MIN_RUNS, vocab=None):
    """Collect `(accepted, accepted_targets, refs)` from the fixture's recording and the reference states, with
    the categories and targets classified by `vocab` (the fixture's tool vocabulary; omp's built-in one)."""
    vocab = vocab or vocabulary.Vocabulary.default()
    turns = [e for e in fixture["turns"] if e.get("kind") != "compaction"]
    accepted_by_key = {grading.entry_key(e):
                       {grading.tool_category((e.get("recorded_answer") or {}).get("tool_calls"), vocab)}
                       for e in turns}
    taken = {ek: {} for ek in accepted_by_key}   # {entry key: {category: model keys that took it}}
    cwds = {grading.entry_key(e): grading.entry_cwd(fixture, e) for e in turns}
    target_buckets = {grading.entry_key(e): {"file": set(), "programs": set(), "path": set(), "patch": set(),
                                             "tools": set()}
                      for e in turns}
    for e in turns:
        ek = grading.entry_key(e)
        calls = (e.get("recorded_answer") or {}).get("tool_calls") or []
        _add_target(target_buckets[ek], calls, cwds[ek], vocab)
    refs = []
    for p in ref_paths:
        header, _, blocks = read_header(p)
        if state.own_compaction_flag(header):   # a path list given by hand cannot bring such a run in either
            skip_own_compaction(p)
            continue
        if state.parallel_info(header):
            print("%s: skipped, not a reference: parallel load-mode run" % p, file=sys.stderr)
            continue
        mk = model_key(header.get("model"))
        for ek, m in _usable_results(blocks, fixture):
            if ek in accepted_by_key:
                cat = grading.tool_category(grading.calls_from(m), vocab)
                taken[ek].setdefault(cat, set()).add(mk)
                _add_target(target_buckets[ek], grading.calls_from(m), cwds[ek], vocab)
        label = state.with_note(header.get("model") or "?", header.get("note"))
        refs.append("%s (%s, %s)" % (label, utils.state_name(p), (header.get("started_at") or "?")[:10]))
    for ek, counts in taken.items():
        accepted_by_key[ek].update(c for c, ms in counts.items() if len(ms) >= min_runs)
    accepted_targets = {}
    for ek, b in target_buckets.items():
        item = {}
        if b["file"]:
            item["file"] = sorted(b["file"])
        if b["programs"]:
            item["programs"] = sorted([list(x) for x in b["programs"]])
        if b["path"]:
            item["path"] = sorted(b["path"])
        if b["patch"]:
            item["patch"] = sorted([list(x) for x in b["patch"]])
        if b["tools"]:
            item["tools"] = sorted(b["tools"])
        if item:
            accepted_targets[ek] = item
    return {ek: sorted(cats) for ek, cats in accepted_by_key.items()}, accepted_targets, refs


def build(fixture, ref_paths, min_runs=MIN_RUNS, vocab=None):
    """(accepted {entry_key: [category]}, refs [description]) from the fixture's recording and the reference states.
    A category taken by a reference run counts once per distinct model (model_key); it is accepted at a turn when
    min_runs models took it there. The recorded agent's category is always accepted."""
    accepted, _, refs = _build_all(fixture, ref_paths, min_runs=min_runs, vocab=vocab)
    return accepted, refs


def _format_checks_json(checks):
    """Format `checks` as JSON with indent=2, except `accepted_targets` gets sorted keys and one turn per line."""
    if not checks:
        return "{}\n"
    parts = []
    for k, v in checks.items():
        head = "  %s: " % json.dumps(k, ensure_ascii=False)
        if k == "accepted_targets" and v:
            items = [
                "    %s: %s" % (json.dumps(tk, ensure_ascii=False), json.dumps(v[tk], ensure_ascii=False))
                for tk in sorted(v)
            ]
            parts.append(head + "{\n" + ",\n".join(items) + "\n  }")
        else:
            body = json.dumps(v, indent=2, ensure_ascii=False).replace("\n", "\n  ")
            parts.append(head + body)
    return "{\n" + ",\n".join(parts) + "\n}\n"


def fixture_sha_of(header):
    """The fixture sha256 a state header records, or None (a run with no fixture recorded)."""
    fx = (header or {}).get("fixture")
    return fx.get("sha256") if isinstance(fx, dict) else None


def read_refs(ref_paths):
    """[(path, header, blocks)] of reference state files; ValueError on one that cannot be read."""
    out = []
    for p in ref_paths:
        try:
            header, _, blocks = read_header(p)
        except Exception as e:
            raise ValueError("cannot read %s: %s" % (p, e)) from e
        out.append((p, header, blocks))
    return out


def matching_refs(fixture_path, refs):
    """The reference runs of `refs` (read_refs output) whose header records `fixture_path`'s sha256. An
    `--own-compaction` run of the right fixture is dropped all the same: it is never a reference, so it must neither
    enter the sidecar nor count toward the minimum a reference set needs (`refs_of_fixture`)."""
    sha = state.file_sha256(fixture_path)
    out = []
    for path, header, blocks in refs:
        if fixture_sha_of(header) != sha:
            continue
        if state.own_compaction_flag(header):
            skip_own_compaction(path)
            continue
        if state.parallel_info(header):
            print("%s: skipped, not a reference: parallel load-mode run" % path, file=sys.stderr)
            continue
        out.append((path, header, blocks))
    return out


def refs_of_fixture(fixture_path, refs, min_runs=MIN_RUNS):
    """(matched, message): the reference runs of `refs` (read_refs output) that are on `fixture_path`, and the
    message to refuse with when there are fewer than `min_runs` of them (None when there are enough). A first step
    is only accepted at a turn when `min_runs` distinct models took it there, so a fixture with fewer reference runs
    of its own has no sidecar to rebuild: `main` refuses it, and `tools/add_ref.py` asks the same question before it
    copies the run in."""
    matched = matching_refs(fixture_path, refs)
    if len(matched) >= min_runs:
        return matched, None
    return matched, ("need at least %d reference states on fixture %s (its sha256 %s): of %d given, %d are on it"
                     % (min_runs, replay.fixture_stem(fixture_path), state.file_sha256(fixture_path)[:8],
                        len(refs), len(matched)))


def _warn_unmapped(fixture, fixture_path, vocab, out_path):
    """Print (stderr) the tools a fixture's recording calls that its vocabulary does not cover, with call counts.
    The name is the one the recording used; the vocabulary covers its own aliases (omp's table covers `read_file`),
    so a covered alias is never asked for. An unmapped tool grades with its own name as
    category and no target; whoever builds a fixture for another agent completes the sidecar's "vocabulary" block
    from this line."""
    unmapped = {}
    for e in fixture["turns"]:
        if e.get("kind") == "compaction":
            continue
        for tc in (e.get("recorded_answer") or {}).get("tool_calls") or []:
            name = (tc.get("function") or {}).get("name") or "?"
            if not vocab.covers(name):
                unmapped[name] = unmapped.get(name, 0) + 1
    if not unmapped:
        return
    shown = ", ".join("%s ×%d" % kv for kv in sorted(unmapped.items(), key=lambda kv: (-kv[1], kv[0])))
    print("%s: %d tool call%s from tools this fixture's vocabulary does not cover (%s): add them to the "
          '"vocabulary" block of %s' % (replay.fixture_stem(fixture_path), sum(unmapped.values()),
                                        "" if sum(unmapped.values()) == 1 else "s", shown, out_path),
          file=sys.stderr)


def family_notes(matched):
    """The sidecar's `accepted_notes`: one line when every reference model of a fixture is of one family, else [].
    Derived, so it goes away again when a reference of another family is added."""
    warning = ref_report.family_warning(ref_report.reference_models(matched, model_key))
    return [warning] if warning else []


def report_of(fixture_path, matched, min_runs, fixture=None, fixture_sha=None, vocab=None):
    """The reference-set report of one fixture (`tools/ref_report.py`): what its runs contribute, where the accepted
    set is thin, and whether all the reference models are of one family."""
    fixture = fixture if fixture is not None else replay.load_fixture(fixture_path)
    if vocab is None:
        vocab = vocabulary.Vocabulary.from_checks(fixture.get("checks") or replay.load_checks(fixture_path))
    return ref_report.collect(fixture_path, matched, vocab, min_runs, model_key, broken,
                              fixture=fixture, fixture_sha=fixture_sha or state.file_sha256(fixture_path))


def print_report(rep, fmt="tui"):
    """Print a collected report: `bench.report` tables in the terminal or as markdown, or the same numbers as one
    JSON document on stdout (`--format json`, the way `--report-format json` makes its document)."""
    if fmt == "json":
        print(json.dumps(ref_report.document(rep), indent=2))
        return
    print(report.blocks_markdown(ref_report.blocks(rep)) if fmt == "markdown"
          else report.blocks_tui(ref_report.blocks(rep)))


def write_sidecar(fixture_path, matched, out_path, min_runs=MIN_RUNS, report_format="tui"):
    """Rebuild `out_path` from a fixture and the reference runs of it in `matched`; print the summary line and the
    reference-set report. The existing sidecar is loaded first: hand-written keys (a "vocabulary" block) survive the
    rebuild, and that block is what classifies this fixture's categories and targets."""
    fixture = replay.load_fixture(fixture_path)
    fixture_sha = state.file_sha256(fixture_path)
    paths = [p for p, _, _ in matched]

    try:
        with open(out_path, encoding="utf-8") as f:
            checks = json.load(f)
    except FileNotFoundError:
        checks = {}
    vocab = vocabulary.Vocabulary.from_checks(checks)
    _warn_unmapped(fixture, fixture_path, vocab, out_path)

    accepted, accepted_targets, refs = _build_all(fixture, paths, min_runs, vocab)
    comp_facts = build_compaction_facts(fixture, [blocks for _, _, blocks in matched])

    checks["fixture_sha256"] = fixture_sha
    checks["accepted"] = accepted
    checks["accepted_targets"] = accepted_targets
    checks["accepted_refs"] = refs
    checks["accepted_ref_files"] = sorted({utils.state_name(p) for p in paths})
    notes = family_notes(matched)
    if notes:
        checks["accepted_notes"] = notes
    else:
        checks.pop("accepted_notes", None)
    if comp_facts:
        comp_cfg = dict(checks.get("compaction") or {})
        comp_cfg["facts"] = comp_facts
        checks["compaction"] = comp_cfg

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(_format_checks_json(checks))

    models = len({model_key(header.get("model")) for _, header, _ in matched})
    summary = ("accepted steps for %d turns (compactions excluded) from %d reference runs of %d models, "
               "a step needs %d models -> %s" % (len(accepted), len(refs), models, min_runs, out_path))
    report.info(summary)
    try:
        rep = report_of(fixture_path, matched, min_runs, fixture=fixture, fixture_sha=fixture_sha, vocab=vocab)
        print_report(rep, report_format)
    except Exception as e:      # the sidecar is on disk; only the report after it failed
        raise ReportAfterWriteError(out_path, e) from e
    return rep


def _reported_fixture(name, fixture, refs, min_runs, fmt, vocab=None):
    """One fixture's `--report`: print what its reference runs of its own amount to, and True when there was a
    report to print. A fixture with too few runs of its own is a note and not a failure, the way the rebuild loop
    treats it. `vocab` is the vocabulary of a sidecar given with `--checks`; without it, the fixture's own."""
    matched, problem = refs_of_fixture(fixture, refs, min_runs)
    if not matched:
        print("%s: no reference runs of this fixture: nothing to report" % name, file=sys.stderr)
        return False
    if problem:
        report.info("%s: %s; the report uses the %d reference runs it has" % (name, problem, len(matched)))
    print_report(report_of(fixture, matched, min_runs, vocab=vocab), fmt)
    return True


def vocab_from_checks(path):
    """The tool vocabulary of a sidecar given with `--checks`: `--report` reads its categories and targets off the
    sidecar named, exactly as `write_sidecar` reads the one it is about to update, rather than the one found next
    to the fixture. ValueError for one that cannot be read."""
    try:
        with open(path, encoding="utf-8") as f:
            checks = json.load(f)
    except FileNotFoundError:
        raise ValueError("sidecar file not found: %s" % path)
    except OSError as e:
        raise ValueError("cannot read sidecar %s: %s" % (path, e.strerror or e))
    except ValueError as e:
        raise ValueError("sidecar %s is not JSON: %s" % (path, e))
    return vocabulary.Vocabulary.from_checks(checks)


def _parser():
    """The command-line parser."""
    ap = argparse.ArgumentParser(description="Add the accepted first steps of reference runs to a checks sidecar.")
    ap.add_argument("states", nargs="*", help="reference state files (default: fixtures/refs/*.jsonl and *.jsonl.gz)")
    ap.add_argument("--fixture", metavar="NAME|FILE",
                    help="the fixture to rebuild the sidecar of: a shipped name (conv-3) or a file path; "
                         "default: every fixture in fixtures/ that has reference runs of its own")
    ap.add_argument("--checks", help="sidecar to update (default: next to the fixture); needs --fixture")
    ap.add_argument("--min-runs", type=int, default=MIN_RUNS, metavar="N",
                    help="distinct reference models that must have taken a step at a turn to accept it "
                         "(default: %d)" % MIN_RUNS)
    ap.add_argument("--report", action="store_true",
                    help="print the reference-set report (the runs behind the sidecar, coverage by stream group and "
                         "context band, what the references add, where they disagree with the recording, how often "
                         "the check can fail, and the family warning) and write nothing")
    ap.add_argument("--format", choices=("tui", "markdown", "json"), default="tui", metavar="FMT",
                    help="report format: terminal tables, markdown, or the same numbers as one JSON document on "
                         "stdout with the chatter on stderr (default: tui)")
    ap.add_argument("--write-readme", action="store_true",
                    help="after a rebuild, rewrite the numbers block of the refs README (%s by default); needs "
                         "--fixture, not with --report" % report.rel_path(DEFAULT_README))
    ap.add_argument("--readme", metavar="FILE",
                    help="which refs README to rewrite with --write-readme (default: %s)"
                         % report.rel_path(DEFAULT_README))
    return ap


def _check_args(ap, args):
    """Refuse option combinations that would do nothing or the wrong thing."""
    if args.min_runs < 1:
        ap.error("--min-runs must be at least 1")
    if args.checks and not args.fixture:
        ap.error("--checks needs --fixture")
    if args.readme and not args.write_readme:
        ap.error("--readme names the README --write-readme rewrites; without --write-readme it would write nothing")
    if args.write_readme and not args.fixture:
        ap.error("--write-readme needs --fixture: the numbers are one fixture's")
    if args.write_readme and args.report:
        ap.error("--write-readme writes; --report writes nothing")


def _report_only(ap, args, refs):
    """--report: print the reference-set report of one fixture or of every shipped one, write nothing."""
    report_vocab = None
    if args.checks:
        try:
            report_vocab = vocab_from_checks(args.checks)
        except ValueError as e:
            ap.error(str(e))
    if args.fixture:
        fixture = replay.resolve_fixture_arg(args.fixture)
        if not os.path.isfile(fixture):
            ap.error("fixture file not found: %s" % fixture)
        _reported_fixture(replay.fixture_stem(fixture), fixture, refs, args.min_runs, args.format,
                          vocab=report_vocab)
        return 0
    for name in replay.shipped_fixtures():
        fixture = replay.shipped_fixture_path(name)
        if fixture:
            _reported_fixture(name, fixture, refs, args.min_runs, args.format)
    return 0


def _one_fixture(ap, args, refs):
    """--fixture: rebuild that fixture's sidecar (and the README numbers with --write-readme)."""
    fixture = replay.resolve_fixture_arg(args.fixture)
    if not os.path.isfile(fixture):
        ap.error("fixture file not found: %s" % fixture)
    matched, problem = refs_of_fixture(fixture, refs, args.min_runs)
    if problem:
        ap.error(problem)
    rep = write_sidecar(fixture, matched, args.checks or replay.checks_path(fixture), args.min_runs,
                        report_format=args.format)
    if args.write_readme:
        readme = args.readme or DEFAULT_README
        if ref_report.write_readme(readme, rep):
            report.info("rewrote the numbers block of %s" % report.rel_path(readme))
    return 0


def _every_fixture(args, refs):
    """No --fixture: every shipped fixture gets the reference runs of its own, and only those write a sidecar. One
    fixture that will not load is named on stderr and passed over: the fixtures after it still get their sidecars
    (this loop is what `make add-ref` runs), and the run still exits non-zero, so it is not silent."""
    failed = 0
    for name in replay.shipped_fixtures():
        fixture = replay.shipped_fixture_path(name)
        if not fixture:
            continue
        try:
            matched, shortfall = refs_of_fixture(fixture, refs)
            if shortfall:
                print("%s: %d of %d reference runs are on this fixture, at least %d are needed: no sidecar written"
                      % (name, len(matched), len(refs), MIN_RUNS), file=sys.stderr)
                continue
            write_sidecar(fixture, matched, replay.checks_path(fixture), args.min_runs, report_format=args.format)
        except ReportAfterWriteError as e:     # the sidecar is there; only its report was not
            print("%s: sidecar written, report failed (%s)" % (name, e.cause), file=sys.stderr)
            failed += 1
        except replay.FIXTURE_ERRORS as e:  # a broken fixture or sidecar is this one's problem alone
            print("%s: no sidecar written (%s)" % (name, e), file=sys.stderr)
            failed += 1
    return 1 if failed else 0


def main(argv=None):
    utils.degrade_stdio()
    ap = _parser()
    args = ap.parse_args(argv)
    report.configure(args.format)
    _check_args(ap, args)

    given = list(args.states) or utils.state_files(DEFAULT_REFS_DIR)
    if not given:
        ap.error("no reference states found")
    try:
        refs = read_refs(given)
    except ValueError as e:
        ap.error(str(e))
    if args.report:
        return _report_only(ap, args, refs)
    if args.fixture:
        return _one_fixture(ap, args, refs)
    return _every_fixture(args, refs)

if __name__ == "__main__":
    sys.exit(main())
