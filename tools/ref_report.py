"""What a fixture's reference set is actually worth: the runs behind its accepted steps, how many turns two
reference models really cover, what the references add to the recording, how far they disagree with the recording
and with each other, and the warning when all of them come from one model family.

Read only. `tools/build_checks.py --report` prints it, `--write-readme` puts the headline numbers in a refs
README, and a rebuild prints it after its summary line and stores `accepted_notes`. The accepted-set arithmetic
mirrors `build_checks._build_all` (the recording's own step, plus any category at least `min_runs` distinct models
took) for reading, never for writing; `model_key` and `broken` are passed in so that the model identity and the
usable-answer rule stay in `build_checks` alone.
"""

import os
import re
import sys
import textwrap

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from bench import report, results  # noqa: E402 the repo root is put on sys.path above
from bench.cases import grading, replay  # noqa: E402 the repo root is put on sys.path above
from bench.report import Note, Table  # noqa: E402 the repo root is put on sys.path above

# The leading name token of model_key() -> the family to call it by: chatglm is glm, mixtral is mistral.
# Two spellings of one vendor's line (an old brand, a name that carried its org, a renamed line) share a
# name; a token not listed is its own family, so a model this table has never seen is never counted as a relative
# of another one. meta-llama/Llama-3.1-70B and unsloth/Meta-Llama-3.1-8B are one line, so the vendor's own name
# points at the line it sells.
FAMILY_ALIASES = {
    "chatglm": "glm",
    "moonshot": "kimi",
    "mixtral": "mistral",
    "paligemma": "gemma",
    "codex": "gpt",
    "c4ai": "command",
    "meta": "llama",
    "meta-ai": "llama",
}

# The lineages whose ids carry a version on the name ("qwen3", "qwen3.8", "llama3.3", "deepseekcoder"): every id
# whose alphabetic name starts with one is of that family, so two lines of one vendor are never counted as two
# families. Only these named lines fold; a generic prefix rule would fold "phind" into "phi".
FAMILY_LINEAGES = ("qwen", "llama", "gemma", "deepseek")

UNKNOWN = "?"          # the family of a model id that records no name token at all: never joins another family

LOOK = "look"          # always accepted, whatever the sidecar says (bench/cases/grading.py `in_line`)
BUCKETS = ("0", "1", "2", "3+")
README_BEGIN = "### Reference set in numbers (written by tools/build_checks.py --write-readme; do not edit this block)"
README_END = "### End of the reference set numbers"


def family(model_key_value):
    """Family name of a model key: the base lineage of its leading name token, version numbers stripped
    ('qwen3.8-27b' -> 'qwen', 'llama3.3-70b' -> 'llama', 'chatglm3-6b' -> 'glm'), through FAMILY_ALIASES and
    FAMILY_LINEAGES. An id that records no name token (empty, or one that `model_key` could not read) has no
    family: it gets UNKNOWN, which never merges with another model's."""
    token = str(model_key_value or "").strip().lower().split("-")[0]
    if not token or token == UNKNOWN:
        return UNKNOWN
    if token in FAMILY_ALIASES:
        return FAMILY_ALIASES[token]
    letters = re.match(r"[a-z]+", token)
    name = letters.group(0) if letters else token
    if name in FAMILY_ALIASES:
        return FAMILY_ALIASES[name]
    for lineage in FAMILY_LINEAGES:
        if name.startswith(lineage):
            return lineage
    return name


def reference_models(matched, model_key):
    """The distinct model keys of the matched reference runs, sorted: every run counts, a run whose answers are all
    broken included. The one list the printed warning and the sidecar's `accepted_notes` are both made from."""
    return sorted({model_key(header.get("model")) for _, header, _ in matched})


def families_of(model_keys):
    """The distinct families of a list of model keys, sorted (UNKNOWN for one that records no name token)."""
    return sorted({family(k) for k in model_keys})


def family_warning(model_keys):
    """The one-line diversity warning when every reference model is of one family, None when they are not, None
    when there are no reference models at all (nothing to say about an empty set), and None when any model is
    UNKNOWN: a run that recorded no model id may be of any family, so it neither joins the set nor lets the set
    claim it is alone."""
    fams = families_of(model_keys)
    if UNKNOWN in fams or len(fams) != 1:
        return None
    return "all reference models are of one family (%s): accepted steps reflect that family's habits" % fams[0]


def _quant_of(header):
    """What a run's model id and note add to the model key: its quant after the ':', the quant or format tags in
    the name, and the run note ('Q8_0', '4bit', 'UD-IQ1_S', 'gg MTP')."""
    model = str((header or {}).get("model") or "")
    name, _, quant = model.rsplit("/", 1)[-1].partition(":")
    tags = [t.lower() for t in name.split("-") if t.lower() in {"4bit", "8bit", "gptq", "awq", "fp16", "bf16"}]
    bits = ([quant] if quant else []) + tags + [str((header or {}).get("note") or "").strip()]
    return " ".join(b for b in bits if b) or "\u2013"


def _temperature_of(header):
    """The sampling temperature a run's header records, None when it recorded no request mapping (a header that
    wrote a string, a list, anything else, reads as no request, as `_selection_of` reads no selection)."""
    req = (header or {}).get("request")
    return req.get("temperature") if isinstance(req, dict) else None


def _selection_of(header):
    """How much of the fixture a run sent: its preset, or a description of its selection ('large', 'full',
    'ctx 131072, no-subagents'). A header that recorded something other than a mapping there (a preset name, say)
    reads as no selection at all, the way `fixture_sha_of` reads a header that recorded no fixture: the report is
    read-only, so a stranger's state file must never crash it after the sidecar is already written."""
    h = header or {}
    sel = h.get("selection")
    sel = sel if isinstance(sel, dict) else {}
    preset = h.get("preset")
    if preset:
        return "%s%s" % (preset, " turns %s" % sel["turns"] if sel.get("turns") else "")
    parts = []
    if sel.get("max_context"):
        parts.append("ctx %d" % sel["max_context"])
    if sel.get("no_subagents"):
        parts.append("no-subagents")
    if sel.get("turns"):
        parts.append("turns %s" % sel["turns"])
    return ", ".join(parts) or "full"


def _pct(part, whole):
    return round(100.0 * part / whole) if whole else 0


def collect(fixture_path, matched, vocab, min_runs, model_key, broken, fixture=None, fixture_sha=None):
    """Everything the report reads as plain dicts: one row per reference run, one per graded turn, and the
    aggregates. `matched` is `build_checks.refs_of_fixture` output; `model_key` and `broken` are `build_checks`' so
    the model identity and the rule for a usable answer are read from one place. Graded turns are the fixture's
    turns without the compaction calls, exactly as `_build_all` counts them."""
    fixture = fixture if fixture is not None else replay.load_fixture(fixture_path)
    positions = list(enumerate(fixture["turns"], 1))
    graded = [(pos, e) for pos, e in positions if e.get("kind") != "compaction"]
    keys = [(pos, grading.entry_key(e)) for pos, e in graded]
    graded_keys = {ek for _, ek in keys}
    cid_to_key = {replay.case_id(pos, e): grading.entry_key(e) for pos, e in positions}

    cats_by_model = {}   # {model key: {entry key: {first-step categories its usable answers took}}}
    runs = []
    run_cats = []        # [(file, model key, {entry key: categories its usable answers took})], one per run
    for path, header, blocks in matched:
        mk = model_key(header.get("model"))
        cats, bad, skipped = {}, set(), set()
        for b in blocks:
            for cid, m in (b.get("results") or {}).items():
                ek = cid_to_key.get(cid)
                if ek not in graded_keys:
                    continue
                if m.get("error") or m.get("eval_result") == "SKIP":
                    skipped.add(ek)
                elif broken(m):
                    bad.add(ek)
                else:
                    cats.setdefault(ek, set()).add(grading.tool_category(grading.calls_from(m), vocab))
        # One verdict per turn, in the order that decides it: an answer usable in one block makes the turn usable
        # however another block scored it, and a broken one makes it broken however another block skipped it. A
        # resumed run holds one block per resume and can answer, fail and skip the same turn in turn; subtracting
        # only against `cats` double-counted a FAIL-then-SKIP turn in both, which pushed `not_run` negative.
        bad -= set(cats)
        skipped -= set(cats) | bad
        run_cats.append((os.path.basename(path), mk, cats))
        merged = cats_by_model.setdefault(mk, {})
        for ek, cs in cats.items():
            merged.setdefault(ek, set()).update(cs)
        runs.append({
            "file": os.path.basename(path),
            "model": mk,
            "family": family(mk),
            "quant": _quant_of(header),
            "selection": _selection_of(header),
            "temperature": _temperature_of(header),
            "usable": len(cats),
            "broken": len(bad),
            "skipped": len(skipped),
            "not_run": len(graded_keys) - len(cats) - len(bad) - len(skipped),
            "date": (header.get("started_at") or "?")[:10],
        })

    turns = []
    for pos, ek in keys:
        entry = fixture["turns"][pos - 1]
        recorded = grading.tool_category((entry.get("recorded_answer") or {}).get("tool_calls"), vocab)
        coverers = {mk: sorted(cs[ek]) for mk, cs in cats_by_model.items() if ek in cs}
        by_cat = {}
        for mk, cs in coverers.items():
            for c in cs:
                by_cat.setdefault(c, set()).add(mk)
        accepted = {recorded} | {c for c, ms in by_cat.items() if len(ms) >= min_runs}
        turns.append({
            "key": ek,
            "group": results.stream_group(entry),
            "band": results.band_label(replay.recorded_prompt_tokens(entry)),
            "band_index": replay.recorded_prompt_tokens(entry) // results.BAND_STEP,
            "epoch": entry.get("epoch") or 0,
            "recorded": recorded,
            "models": sorted(coverers),
            "families": sorted({family(mk) for mk in coverers}),
            "categories": coverers,
            "accepted": sorted(accepted),
        })

    models = reference_models(matched, model_key)
    fams = families_of(models)
    recording = model_key((fixture.get("model") or ""))
    rep = {
        "fixture": {
            "file": report.rel_path(fixture_path),
            "name": replay.fixture_stem(fixture_path),
            "sha256": (fixture_sha or "")[:8],
            "model": recording,
            "model_in_references": recording in cats_by_model,
            "graded_turns": len(turns),
            "compactions": len(positions) - len(graded),
            "min_runs": min_runs,
        },
        "runs": sorted(runs, key=lambda r: r["file"]),
        "turns": turns,
        "models": models,
        "families": fams,
        "warning": family_warning(models),
    }
    rep["coverage"] = _coverage(turns, min_runs)
    rep["adds"] = _adds(turns)
    rep["disagreement"] = _disagreement(turns, models, run_cats)
    rep["discriminating"] = _discriminating(turns)
    return rep


def _bucket(n_models):
    return "3+" if n_models >= 3 else str(n_models)


def _coverage(turns, min_runs):
    """How many reference *models* have a usable answer at each turn, per stream group and context band. A turn
    below `min_runs` models can never gain a category, so the count of those is the report's headline number."""
    cells, groups = {}, {}
    for r in turns:
        cell = cells.setdefault((r["group"], r["band_index"]), {"group": r["group"], "band": r["band"],
                                                                "turns": 0, **dict.fromkeys(BUCKETS, 0)})
        cell["turns"] += 1
        cell[_bucket(len(r["models"]))] += 1
        group = groups.setdefault(r["group"], {"group": r["group"], "turns": 0, "post_compaction": 0,
                                               "one_family": 0, **dict.fromkeys(BUCKETS, 0)})
        group["turns"] += 1
        group[_bucket(len(r["models"]))] += 1
        if r["epoch"]:
            group["post_compaction"] += 1
        if len(r["families"]) == 1:
            group["one_family"] += 1
    order = {g: i for i, g in enumerate(results.STREAM_GROUPS)}
    rows = [cells[k] for k in sorted(cells, key=lambda k: (order.get(k[0], len(order)), k[1]))]
    per_group = [groups[g] for g in sorted(groups, key=lambda g: order.get(g, len(order)))]

    def below_min(g):
        """Turns of one group with fewer than `min_runs` reference models. The `3+` bucket is a floor, so a
        `min_runs` above 3 cannot tell how far inside it a turn is."""
        return (sum(n for b, n in g.items() if b.isdigit() and int(b) < min_runs)
                + (g["3+"] if min_runs > 3 else 0))

    for g in per_group:
        g["below_min"] = below_min(g)
    total = {"group": "total", "turns": len(turns), "post_compaction": sum(g["post_compaction"] for g in per_group),
             "one_family": sum(g["one_family"] for g in per_group), "below_min": sum(g["below_min"] for g in per_group),
             **{b: sum(g[b] for g in per_group) for b in BUCKETS}}
    fewer = total["below_min"]
    one = fewer == 1          # "1 of 469 turns is covered … its accepted step is the recording's only"
    return {"cells": rows, "by_group": per_group, "total": total, "turns": len(turns),
            "below_min": fewer, "at_least_min": len(turns) - fewer, "min_runs": min_runs,
            "one_family": total["one_family"],
            "covered": sum(g["1"] + g["2"] + g["3+"] for g in per_group),
            "uncovered": total["0"],
            "headline": "%d of %d turns %s covered by fewer than %d model%s: %s accepted %s the recording's only"
                        % (fewer, len(turns), "is" if one else "are", min_runs,
                           "" if min_runs == 1 else "s", "its" if one else "their",
                           "step is" if one else "steps are")}


def _adds(turns):
    """Turns where the references widen the recording's own step, grouped by the category pair that ends up
    accepted together (the two-model rule adds `look` to a `change` turn 21 times on the shipped fixture)."""
    pairs = {}
    for r in turns:
        for c in r["accepted"]:
            if c != r["recorded"]:
                key = (r["recorded"], c)
                pairs[key] = pairs.get(key, 0) + 1
    return {"turns": sum(1 for r in turns if len(r["accepted"]) > 1),
            "pairs": [{"recorded": a, "also": b, "turns": n} for (a, b), n in
                      sorted(pairs.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))],
            "sizes": {str(n): sum(1 for r in turns if len(r["accepted"]) == n) for n in (1, 2, 3, 4)}}


def _tally(pairs):
    """Sum a list of (covered, differs) into the figures a disagreement row carries; the share is the sum's own,
    never a mean of the rows' shares."""
    covered = sum(c for c, _ in pairs)
    differs = sum(d for _, d in pairs)
    return {"covered": covered, "differs": differs, "pct": _pct(differs, covered)}


def _disagreement(turns, models, run_cats):
    """How often a single reference run takes another first step than the recording, and how often a run of one
    model takes another than a run of the other. A run's step at a turn is the set of categories its usable
    answers took there; it differs from the recording when the recorded category is not in that set. A pair is one
    run of each of two models, on the turns both answered, and differs where their sets share no category. Every
    figure sums turns over runs (or run pairs), so a longer run weighs more. `union` is the figure for a model's
    runs merged per turn, which counts a model as agreeing when any of its runs did and so falls as runs are
    added."""
    recorded = {r["key"]: r["recorded"] for r in turns}
    per_model = []
    for mk in models:
        mine = sorted(((f, cats) for f, m, cats in run_cats if m == mk), key=lambda t: t[0])
        per_run = [{"file": f, "covered": len(cats),
                    "differs": sum(1 for ek, cs in cats.items() if recorded[ek] not in cs)} for f, cats in mine]
        covered = [r for r in turns if mk in r["categories"]]
        union = _tally([(len(covered), sum(1 for r in covered if r["recorded"] not in r["categories"][mk]))])
        per_model.append({"model": mk, "runs": len(per_run),
                          **_tally([(r["covered"], r["differs"]) for r in per_run]), "union": union,
                          "per_run": per_run})
    pairs = []
    for i, a in enumerate(models):
        for b in models[i + 1:]:
            per_run = []
            for fa, ca in sorted(((f, c) for f, m, c in run_cats if m == a), key=lambda t: t[0]):
                for fb, cb in sorted(((f, c) for f, m, c in run_cats if m == b), key=lambda t: t[0]):
                    shared = [ek for ek in ca if ek in cb]
                    if shared:
                        per_run.append({"files": [fa, fb], "covered": len(shared),
                                        "differs": sum(1 for ek in shared if not ca[ek] & cb[ek])})
            shared = [r for r in turns if a in r["categories"] and b in r["categories"]]
            union = _tally([(len(shared), sum(1 for r in shared
                                              if not set(r["categories"][a]) & set(r["categories"][b])))])
            pairs.append({"models": "%s \u2194 %s" % (a, b), "run_pairs": len(per_run),
                          **_tally([(r["covered"], r["differs"]) for r in per_run]), "union": union,
                          "per_run": per_run})
    return {"models": per_model, "pairs": pairs}


def _discriminating(turns):
    """Where "in line with reference models" can say anything at all. Simplest honest proxy: a `look` turn can
    never fail it, because `look` is accepted everywhere, so only the other turns can."""
    can = [r for r in turns if r["recorded"] != LOOK]
    cats = {}
    for r in turns:
        row = cats.setdefault(r["recorded"], {"category": r["recorded"], "turns": 0, "can_fail": 0,
                                              "own_category_only": 0})
        row["turns"] += 1
        row["can_fail"] += r["recorded"] != LOOK
        row["own_category_only"] += len(r["accepted"]) == 1
    return {"turns": len(turns), "can_fail": len(can),
            "can_fail_and_single": sum(1 for r in can if len(r["accepted"]) == 1),
            "categories": sorted(cats.values(), key=lambda c: (-c["turns"], c["category"]))}


def _share(part, whole):
    return "%d%%" % _pct(part, whole)


def _share_of(row):
    """`12% \u00b7 150/1269`: a disagreement row's share with the counts it is made of (no interval: runs re-answer
    the same turns, so run-turns are not independent trials)."""
    return "%s \u00b7 %d/%d" % (_share(row["differs"], row["covered"]), row["differs"], row["covered"])


def _need(models):
    """How a line says the number of reference models a turn must have before the two-model rule can widen it, so
    it stays true under --min-runs: 'two such models', 'one such model', '12 such models'."""
    words = ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")
    n = words[models - 1] if 1 <= models <= len(words) else str(models)
    return "%s such model%s" % (n, "" if models == 1 else "s")


def blocks(rep):
    """The report as `bench.report` blocks: `--report` prints these, markdown and the terminal build them out of
    the same numbers `collect` returned."""
    fx, cov = rep["fixture"], rep["coverage"]
    out = [Note("fixture %s (sha256 %s), %d graded turn%s (%d compaction%s excluded), %d reference run%s of "
                "%d %s of %d %s, a step needs %d model%s"
                % (fx["file"], fx["sha256"] or "?", fx["graded_turns"], "" if fx["graded_turns"] == 1 else "s",
                   fx["compactions"], "" if fx["compactions"] == 1 else "s", len(rep["runs"]),
                   "" if len(rep["runs"]) == 1 else "s", len(rep["models"]),
                   "model" if len(rep["models"]) == 1 else "models", len(rep["families"]),
                   "family" if len(rep["families"]) == 1 else "families", fx["min_runs"],
                   "" if fx["min_runs"] == 1 else "s"))]
    if rep["warning"]:
        out.append(Note(rep["warning"]))
    if fx["model_in_references"]:
        out.append(Note("the recording's own model (%s) is one of the reference models: its runs re-answer turns the "
                        "recording has already answered" % fx["model"]))

    out.append("## Runs")
    out.append(Table(
        ["file", "model", "quant/note", "selection", "temp", "usable", "broken", "skip", "not run", "date"],
        [[r["file"], r["model"], r["quant"], r["selection"],
          ("%g" % r["temperature"]) if r["temperature"] is not None else "?",
          r["usable"], r["broken"], r["skipped"], r["not_run"], r["date"]] for r in rep["runs"]],
        aligns=["l", "l", "l", "l", "r", "r", "r", "r", "r", "l"]))
    out.append(Note("usable = graded turns with an answer that counts (no FAIL, no WARN but off pattern, no SKIP), "
                    "not run = turns this selection never sent."))

    one_model = sum(g["1"] for g in cov["by_group"])
    out.append("## Coverage by stream group and context band")
    out.append(Table(["group", "band", "turns", "0 models", "1 model", "2 models", "3+ models"],
                     [[c["group"], c["band"], c["turns"], c["0"], c["1"], c["2"], c["3+"]] for c in cov["cells"]]
                     + [["total", "", cov["total"]["turns"], cov["total"]["0"], cov["total"]["1"],
                         cov["total"]["2"], cov["total"]["3+"]]]))
    out.append(Note(cov["headline"]))
    out.append(Note("%d of %d turns have no reference answer at all, %d exactly one model, %d two or more."
                    % (cov["uncovered"], cov["turns"], one_model, cov["at_least_min"])))

    out.append("## What the references add")
    adds = rep["adds"]
    if adds["pairs"]:
        out.append(Table(["recorded", "also accepted", "turns"],
                         [[p["recorded"], p["also"], p["turns"]] for p in adds["pairs"]],
                         aligns=["l", "l", "r"]))
        out.append(Note("%d of %d turns accept more than the recording's own step (%d accept one, %d two, %d three or "
                        "more). The recording's step is accepted at its own turn and `look` is accepted everywhere, "
                        "whatever this table says."
                        % (adds["turns"], cov["turns"], adds["sizes"]["1"], adds["sizes"]["2"],
                           sum(n for k, n in adds["sizes"].items() if int(k) >= 3))))
    else:
        out.append(Note("the references add nothing: every turn accepts the recording's step alone."))

    out.append("## Disagreement with the recording")
    dis = rep["disagreement"]
    rows = [[d["model"], d["runs"], d["covered"], d["differs"], _share_of(d), "(%s)" % _share_of(d["union"])]
            for d in dis["models"]]
    rows += [[p["models"], p["run_pairs"], p["covered"], p["differs"], _share_of(p), "(%s)" % _share_of(p["union"])]
             for p in dis["pairs"]]
    out.append(Table(["model", "runs", "covered turns", "differs", "differs %", "union"],
                     rows, aligns=["l", "r", "r", "r", "r", "r"], dim_cols=(1, 2, 3)))
    if dis["pairs"]:
        top = max(dis["pairs"], key=lambda p: p["pct"])
        out.append(Note("Pair lines put one run of each model against the other on the turns both answered: %d%% "
                        "(%d/%d) of those run-turns take a different first step. The union in parentheses counts a "
                        "model as agreeing when any of its runs did, so it falls as runs are added."
                        % (top["pct"], top["differs"], top["covered"])))
        out.append(Note("The rows of each run and each run pair are in `--format json`, under `disagreement`."))
    else:
        out.append(Note("Only one reference model: no natural-variation figure, so `in line` has nothing to "
                        "calibrate against."))

    out.append("## Discriminating power")
    disc = rep["discriminating"]
    out.append(Table(["recorded", "turns", "a wrong step is possible", "only its own category accepted"],
                     [[c["category"], c["turns"], c["can_fail"], c["own_category_only"]] for c in disc["categories"]],
                     aligns=["l", "r", "r", "r"]))
    out.append(Note('"in line" can fail on %d of %d turns' % (disc["can_fail"], disc["turns"])))
    out.append(Note("On the %d `look` turns a wrong step is not possible: `look` is accepted everywhere, so those "
                    "turns always score in line." % (disc["turns"] - disc["can_fail"])))

    out.append("## Raising coverage")
    out.append(Table(["group", "turns", "no answer", "1 model", "2+ models", "one family", "after the compaction"],
                     [[g["group"], g["turns"], g["0"], g["1"], g["2"] + g["3+"], g["one_family"], g["post_compaction"]]
                      for g in cov["by_group"]],
                     aligns=["l", "r", "r", "r", "r", "r", "r"]))
    full = [r for r in rep["runs"] if not r["not_run"]]
    out.append(Note("Turns covered by exactly one model: %d (one more model that answers them lifts them to two). "
                    "Turns with no reference answer: %d (those need %s). The full preset is what "
                    "reaches the subagents and the turns after the compaction (%d graded turns are after it): %d of "
                    "the %d reference runs here are full."
                    % (one_model, cov["uncovered"], _need(fx["min_runs"]), cov["total"]["post_compaction"],
                       len(full), len(rep["runs"]))))
    out.append(Note("A turn whose two models are of one family gains nothing from a third run of that family; what "
                    "adds resolution is a second family. %d turns get all their reference answers from exactly one "
                    "family, so `full` runs of two models of other families would put the turns they answer under two "
                    "independent families instead." % cov["one_family"]))
    return out


def document(rep):
    """The same numbers for `--format json`: every aggregate, without the one-row-per-turn detail."""
    return {k: v for k, v in rep.items() if k != "turns"}


def readme_lines(rep):
    """The headline numbers a refs README should carry: how many models, how many turns two or more of them
    cover, and how many turns the check can actually fail on."""
    cov, disc = rep["coverage"], rep["discriminating"]
    n_models, fams = len(rep["models"]), rep["families"]
    lines = ["%d reference %s, from %d %s (%s)."
             % (n_models, "model" if n_models == 1 else "models", len(fams),
                "family" if len(fams) == 1 else "families", ", ".join(fams) or "none")]
    if rep["warning"]:
        lines.append("%s." % (rep["warning"][0].upper() + rep["warning"][1:]))
    fx = rep["fixture"]
    if fx["model_in_references"]:
        lines.append("One of these models (%s) is the recording's own: its runs re-answer turns the recording has "
                     "already answered, so a turn below with answers from two or more reference models may have the "
                     "recording's model as one of them, and the two-model rule there counts the recording agreeing "
                     "with itself." % fx["model"])
    lines.append("%d of %d graded turns have answers from two or more reference models, so only those can accept a "
                 "step the recording did not take; %d have no reference answer at all."
                 % (cov["at_least_min"], cov["turns"], cov["uncovered"]))
    if cov["one_family"]:
        lines.append("%d of the %d graded turns get all their reference answers from one family, so the two-model "
                     "rule there counts that family twice." % (cov["one_family"], cov["turns"]))
    lines.append('"in line with reference models" can fail on %d of %d turns: on the rest the recording took a '
                 "`look` step, and `look` is accepted everywhere."
                 % (disc["can_fail"], disc["turns"]))
    full = sum(1 for r in rep["runs"] if not r["not_run"])
    lines.append("%d of %d runs cover the whole fixture (`full`); the rest stop at a context limit, so they never "
                 "reach the subagent turns or the %d turns after the compaction."
                 % (full, len(rep["runs"]), cov["total"]["post_compaction"]))
    return lines


def write_readme(path, rep):
    """Replace the numbers block of a refs README with the current one, appending it when there is none. Returns
    True when the file changed."""
    block = "%s\n%s\n\n%s\n" % (README_BEGIN, "\n\n".join(textwrap.fill(l, 118) for l in readme_lines(rep)),
                                README_END)
    try:
        with open(path, encoding="utf-8") as f:
            old = f.read()
    except FileNotFoundError:
        old = ""
    start = old.find(README_BEGIN)
    if start < 0:
        new = (old.rstrip("\n") + "\n\n" if old.strip() else "") + block
    else:
        end = old.find(README_END, start)
        if end < 0:
            raise ValueError("%s has the numbers block but not its end marker" % path)
        new = old[:start] + block + old[end + len(README_END):].lstrip("\n")
    if new == old:
        return False
    directory = os.path.dirname(os.path.abspath(path))
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(new)
    return True
