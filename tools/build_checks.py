"""Add the accepted first steps of reference runs to a fixture's checks sidecar.

Usage: build_checks.py [--fixture FILE] [--checks FILE] [--min-runs N] [STATE ...]
  STATE ...   reference state files (JSONL; default: fixtures/refs/*.jsonl; fixtures/samples/ is never read)
  --min-runs  a first-step category is accepted at a turn only if at least N distinct MODELS took it there
              (default MIN_RUNS = 2; the recorded agent's own step is always accepted; FAILs and WARNs other than
              "off pattern" do not count as a run taking the step). A model is the model id without organisation,
              quant and format tags (model_key()), so several quants or repeated runs of one model count once.
"""
import argparse
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bench import state  # noqa: E402
from bench.cases import compaction, grading, replay  # noqa: E402 needs sys.path set above

MIN_RUNS = 2   # distinct reference models that must have taken a step at a turn for it to be accepted there
DEFAULT_FIXTURE = os.path.join(ROOT, "fixtures", "conv-3.json.gz")
DEFAULT_REFS_GLOB = os.path.join(ROOT, "fixtures", "refs", "*.jsonl")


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
    """(header of the first run block, its fixture sha256 or None, all blocks) of a state file."""
    blocks = state.read_blocks(path)
    header = (blocks[0].get("header") or {}) if blocks else {}
    fx = header.get("fixture")
    return header, (fx.get("sha256") if isinstance(fx, dict) else None), blocks


def _usable_results(blocks, fixture):
    """Yield ``(entry_key, metrics)`` for usable non-compaction results in `blocks`."""
    key_of = {replay.case_id(pos, e): grading.entry_key(e) for pos, e in enumerate(fixture["turns"], 1)}
    for b in blocks:
        for cid, m in b["results"].items():
            if cid in key_of and not (m.get("error") or m.get("eval_result") == "SKIP" or broken(m)):
                yield key_of[cid], m


def first_tools(blocks, fixture):
    """{entry key: first-step category} of the usable answers in a state file's blocks (results are keyed by
    case id)."""
    return {ek: grading.tool_category(grading.calls_from(m)) for ek, m in _usable_results(blocks, fixture)}


def _add_target(buckets, calls, cwd):
    """Record the first call's tool name and normalized target into `buckets`."""
    if not calls:
        return
    first = calls[0]
    name = (first.get("function") or {}).get("name") or ""
    if name:
        buckets["tools"].add(name)
    kind, val = grading.target(first)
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


def _build_all(fixture, ref_paths, min_runs=MIN_RUNS):
    """Collect `(accepted, accepted_targets, refs)` from the fixture's recording and the reference states."""
    turns = [e for e in fixture["turns"] if e.get("kind") != "compaction"]
    accepted_by_key = {grading.entry_key(e): {grading.tool_category((e.get("recorded_answer") or {}).get("tool_calls"))}
                       for e in turns}
    taken = {ek: {} for ek in accepted_by_key}   # {entry key: {category: model keys that took it}}
    cwds = {grading.entry_key(e): grading.entry_cwd(fixture, e) for e in turns}
    target_buckets = {grading.entry_key(e): {"file": set(), "programs": set(), "path": set(), "tools": set()}
                      for e in turns}
    for e in turns:
        ek = grading.entry_key(e)
        calls = (e.get("recorded_answer") or {}).get("tool_calls") or []
        _add_target(target_buckets[ek], calls, cwds[ek])
    refs = []
    for p in ref_paths:
        header, _, blocks = read_header(p)
        mk = model_key(header.get("model"))
        for ek, m in _usable_results(blocks, fixture):
            if ek in accepted_by_key:
                cat = grading.tool_category(grading.calls_from(m))
                taken[ek].setdefault(cat, set()).add(mk)
                _add_target(target_buckets[ek], grading.calls_from(m), cwds[ek])
        refs.append("%s (%s, %s)" % (state.with_note(header.get("model") or "?", header.get("note")), os.path.basename(p),
                                     (header.get("started_at") or "?")[:10]))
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
        if b["tools"]:
            item["tools"] = sorted(b["tools"])
        if item:
            accepted_targets[ek] = item
    return {ek: sorted(cats) for ek, cats in accepted_by_key.items()}, accepted_targets, refs


def build(fixture, ref_paths, min_runs=MIN_RUNS):
    """(accepted {entry_key: [category]}, refs [description]) from the fixture's recording and the reference states.
    A category taken by a reference run counts once per distinct model (model_key); it is accepted at a turn when
    min_runs models took it there. The recorded agent's category is always accepted."""
    accepted, _, refs = _build_all(fixture, ref_paths, min_runs=min_runs)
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


def main(argv=None):
    ap = argparse.ArgumentParser(description="Add the accepted first steps of reference runs to a checks sidecar.")
    ap.add_argument("states", nargs="*", help="reference state files (default: fixtures/refs/*.jsonl)")
    ap.add_argument("--fixture", default=DEFAULT_FIXTURE, help="fixture file path (default: conv-3.json.gz)")
    ap.add_argument("--checks", help="sidecar to update (default: next to the fixture)")
    ap.add_argument("--min-runs", type=int, default=MIN_RUNS, metavar="N",
                    help="distinct reference models that must have taken a step at a turn to accept it (default: %d)" % MIN_RUNS)
    args = ap.parse_args(argv)
    if args.min_runs < 1:
        ap.error("--min-runs must be at least 1")

    out_path = args.checks or replay.checks_path(args.fixture)
    paths = list(args.states) or sorted(glob.glob(DEFAULT_REFS_GLOB))

    if not paths:
        ap.error("no reference states found")
    if len(paths) < 2:
        ap.error("need at least 2 reference states (got %d)" % len(paths))

    fixture = replay.load_fixture(args.fixture)
    fixture_sha = state.file_sha256(args.fixture)

    ref_shas = []
    ref_blocks = []
    for p in paths:
        try:
            _, rsha, blocks = read_header(p)
            ref_shas.append((p, rsha))
            ref_blocks.append(blocks)
        except Exception as e:
            ap.error("cannot read %s: %s" % (p, e))

    first_sha = ref_shas[0][1]
    for p, s in ref_shas:
        if s != first_sha:
            ap.error("reference states must all have the same fixture sha256 (%s has %s, %s has %s)"
                     % (ref_shas[0][0], str(first_sha)[:8], p, str(s)[:8]))
    if first_sha and fixture_sha and first_sha != fixture_sha:
        ap.error("reference fixture sha256 (%s) does not match %s (%s)"
                 % (str(first_sha)[:8], os.path.basename(args.fixture), str(fixture_sha)[:8]))

    accepted, accepted_targets, refs = _build_all(fixture, paths, args.min_runs)
    comp_facts = build_compaction_facts(fixture, ref_blocks)

    try:
        with open(out_path, encoding="utf-8") as f:
            checks = json.load(f)
    except FileNotFoundError:
        checks = {}

    checks["fixture_sha256"] = fixture_sha
    checks["accepted"] = accepted
    checks["accepted_targets"] = accepted_targets
    checks["accepted_refs"] = refs
    checks["accepted_ref_files"] = sorted({os.path.basename(p) for p in paths})
    if comp_facts:
        comp_cfg = dict(checks.get("compaction") or {})
        comp_cfg["facts"] = comp_facts
        checks["compaction"] = comp_cfg

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(_format_checks_json(checks))

    models = len({model_key(read_header(p)[0].get("model")) for p in paths})
    print("accepted steps for %d turns (compactions excluded) from %d reference runs of %d models, a step needs %d models -> %s"
          % (len(accepted), len(refs), models, args.min_runs, out_path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
