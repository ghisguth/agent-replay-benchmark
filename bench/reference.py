"""--reference: grade a run against one other run (the reference) instead of against the recording.

The reference is a saved state of the same suite and fixture (for a quant study: the highest quant at temperature 0).
Per request the answer is compared with the reference's answer at that request; judge() gives the result copy with the
verdict of that comparison and a `ref` dict of the per-turn agreement, stats() sums those into the numbers of the
`vs reference` line and the Metrics rows. Stored verdicts are never changed: the reference is a view, like --compare-state.

--match picks what counts as the same answer: `step` (the first action category), `targets` (the same tool calls in the
same order, each on the same target: file, set of programs, path), `calls` (the same tool calls in the same order with
the same arguments, the same text), `exact` (also the intent argument and the exact text).
"""

import collections
import difflib
import json
import os

from . import fmt as F
from . import noise
from .baseline import check_baseline, load_baseline
from .cases import grading, vocabulary
from .state import file_sha256, model_label, own_compaction_flag, with_note
from .utils import UserError, is_case_suite

MATCHES = ("step", "targets", "calls", "exact")
INTENT = "i"  # omp's free-text intent argument, ignored unless --match exact
_LOOP_CODES = frozenset(("repeat_calls", "repeat_text", "repeat_thinking"))


class ReferenceRun:
    """The reference of one run target: `results` {case id: metrics}, the state `header`, the `path` and the `label`."""

    def __init__(self, results, header, path, label):
        self.results, self.header, self.path, self.label = results, header or {}, path, label

    @property
    def temperature(self):
        return (self.header.get("request") or {}).get("temperature")


class Reference:
    """A loaded --reference file and the --match rule: run_for() picks the reference block of a run, judge_all()
    applies it. `vocab` (optional) is the fixture's tool vocabulary, used for the first-step and target rules."""

    def __init__(self, baseline, match, vocab=None):
        self.baseline, self.match = baseline, match
        self.vocab = vocab or vocabulary.Vocabulary.default()
        self.path = baseline.path

    def info(self):
        """What the state header records: the file, its sha256 and the match rule."""
        return {"file": os.path.basename(self.path), "sha256": file_sha256(self.path), "match": self.match}

    def run_for(self, backend_label, model):
        """The ReferenceRun for a run of `model` on `backend_label` (same pick rule as --compare-state), None when the
        file holds no run."""
        block = self.baseline.pick(backend_label, model)
        if block is None:
            return None
        h = block.header or {}
        label = with_note(model_label(h.get("model"), h.get("model_info")), block.note)
        return ReferenceRun(block, h, self.path, label)

    def judge_all(self, results, backend_label, model):
        """A copy of `results` ({case id: metrics}) judged against the reference of that run."""
        ref = self.run_for(backend_label, model)
        if ref is None:
            return dict(results)
        return {cid: judge(m, ref.results.get(cid), self.match, ref.label, vocab=self.vocab)
                for cid, m in results.items()}


def check_answers(header, label):
    """Raise UserError when a run was exported with --no-answers and cannot be judged with --reference."""
    if (header or {}).get("answers") is False:
        raise UserError("--reference: %s was exported with --no-answers and has no answers to compare" % label)


def load_reference(path, suite=None, sha=None, match="step", name=None, vocab=None):
    """The Reference of a state file, checking suite and fixture when given; a UserError for a case suite (smoke,
    sanity, toolcall) or an empty file. `name` names this run's fixture in the message of a mismatch; `vocab` is
    the fixture's tool vocabulary for target matching (omp's built-in one when not given)."""
    baseline = load_baseline(path)
    target_suite = suite or baseline.identity[0]
    if is_case_suite(target_suite):
        raise UserError(
            "--reference compares replay answers; the %s suite has none (use --suite coding or judge)" % target_suite
        )
    if suite is not None or sha is not None:
        check_baseline(baseline, suite, sha, flag="--reference", name=name)
    if not baseline.models:
        raise UserError("--reference: %s holds no run" % path)
    for block in baseline.models.values():
        check_answers(block.header, path)
    return Reference(baseline, match, vocab=vocab)


def run_label(header):
    """The state label of a run header (model label with note, if any)."""
    h = header or {}
    return with_note(model_label(h.get("model"), h.get("model_info")), h.get("note"))


def baseline_name(base_run):
    """Role label for a --compare-state baseline run in reference warnings."""
    return "the baseline (%s)" % os.path.basename(base_run.path) if base_run.path else "the baseline"


def _temp_clause(who, temp, plural=False):
    """Describe why `who` was not sent at temperature 0 (`temp` is None for server default or a non-zero number)."""
    if temp is None:
        return "%s had temperature not set (server default)" % who
    return "%s %s sent at temperature %g" % (who, "were" if plural else "was", temp)


def temperature_warning(ref_run, run_header, match, run_name=None):
    """One line when `--match targets|calls|exact` compares a run, or the picked reference, that was not sent at
    temperature 0 (sampling noise then dominates the differences); None otherwise."""
    if match == "step" or ref_run is None:
        return None
    run_t = ((run_header or {}).get("request") or {}).get("temperature")
    ref_t = ref_run.temperature
    if run_t == 0 and ref_t == 0:
        return None
    who = run_name or "this run"
    if run_t == ref_t:
        detail = _temp_clause("%s and the reference" % who, run_t, plural=True)
    else:
        sides = [(who, run_t), ("the reference", ref_t)]
        detail = " and ".join(_temp_clause(w, t) for w, t in sides if t != 0)
    return ("--match %s: %s, so sampling noise dominates the differences "
            "(use --temperature 0 for both)" % (match, detail))


_UNSET_REQUEST = {"thinking": "as recorded", "reasoning_effort": "server default"}


def _req_value(req, key):
    """Readable value of a request setting (`thinking` or `reasoning_effort`), naming unset defaults clearly."""
    v = req.get(key)
    return _UNSET_REQUEST[key] if v is None else str(v)


def thinking_warning(ref_run, run_header, run_name=None):
    """One line when `request.thinking` or `request.reasoning_effort` differ between the run and the picked reference;
    None otherwise."""
    if ref_run is None:
        return None
    run_req = (run_header or {}).get("request") or {}
    ref_req = (ref_run.header or {}).get("request") or {}
    who = run_name or "this run"
    diffs = []
    for key in ("thinking", "reasoning_effort"):
        if run_req.get(key) != ref_req.get(key):
            diffs.append("%s (%s: %s, reference: %s)"
                         % (key.replace("_", " "), who, _req_value(run_req, key), _req_value(ref_req, key)))
    if not diffs:
        return None
    return "--reference: different %s" % "; ".join(diffs)


def own_condition_warning(ref_run, run_header, run_name=None):
    """One line when either side of the comparison is an `--own-compaction` run: after the compaction the own side
    continued on the summary it wrote itself and the other on the recorded one, so from that request on the two
    sides answer from different histories; None when neither side is."""
    if ref_run is None:
        return None
    run_own, ref_own = own_compaction_flag(run_header), own_compaction_flag(ref_run.header)
    if not run_own and not ref_own:
        return None
    who = run_name or "this run"
    run_side = ("%s continued after the compaction on the summary it wrote itself" % who if run_own
                else "%s continued after the compaction on the recorded summary" % who)
    ref_side = ("the reference continued on the summary it wrote itself" if ref_own
                else "the reference continued on the recorded summary")
    return ("--reference: %s, while %s: the requests after the compaction were answered from different histories, "
            "so the target and step agreement below does not compare two runs of the same history"
            % (run_side, ref_side))


def warnings(ref_run, run_header, match, run_name=None):
    """All warnings for judging a run against `ref_run`."""
    return [w for w in (temperature_warning(ref_run, run_header, match, run_name=run_name),
                        thinking_warning(ref_run, run_header, run_name=run_name),
                        own_condition_warning(ref_run, run_header, run_name=run_name)) if w]


def judging_warnings(ref_run, run_header, match, floor, run_name=None):
    """What `--reference` says about judging one run (or the baseline) against `ref_run`: `warnings` plus the noise
    floor's config warning, in the order they are printed."""
    fw = noise.config_warning(floor, ref_run)
    return warnings(ref_run, run_header, match, run_name=run_name) + ([fw] if fw else [])


# -- one answer against another ------------------------------------------------------------------------------

def _text(m):
    return grading._content(m)


def _flat(text):
    return " ".join((text or "").split())


def _name(call):
    return (call.get("function") or {}).get("name") or "?"


def _args(call, exact):
    """The comparable arguments of a call: the parsed dict (intent left out unless `exact`), else the raw string."""
    _, args, _ = grading._call_args(call)
    if args is None:
        return (call.get("function") or {}).get("arguments")
    return args if exact else {k: v for k, v in args.items() if k != INTENT}


def _show_target(kind, value):
    return ", ".join(value) if kind in ("programs", "patch") else str(value)


# A difference between an answer and the reference answer: `kind` is the short kind name the "Anomalies by kind"
# detail table groups by (it goes into the note's `items`), `text` is the reason shown in the report.
Diff = collections.namedtuple("Diff", "kind text")


def targets_difference(m, ref, vocab=None):
    """`Diff` (kind, reason) of why the answer `m` is not on the same targets as `ref`'s (same tool names in order,
    same target per call; text answers compare as under `calls`), or None when they are the same."""
    calls, rcalls = grading.calls_from(m), grading.calls_from(ref)
    if not calls and not rcalls:
        return None if _flat(_text(m)) == _flat(_text(ref)) else Diff("text differs", "text differs")
    if not calls or not rcalls:
        return Diff("text answer vs tool calls", "reference: %s, this: %s" % (_summary(rcalls), _summary(calls)))
    for i, (c, rc) in enumerate(zip(calls, rcalls), 1):
        if _name(c) != _name(rc):
            return Diff("other tool", "call %d: %s, reference %s" % (i, _name(c), _name(rc)))
        (kind, a), (_, b) = grading.target(c, vocab), grading.target(rc, vocab)
        if a != b:
            what = {"file": "other file", "programs": "other programs", "path": "other path",
                    "patch": "other patch"}.get(kind, "other target")
            return Diff(what, "call %d %s: %s (%s vs %s)"
                        % (i, _name(c), what, _show_target(kind, a), _show_target(kind, b)))
    if len(calls) != len(rcalls):
        return Diff("different number of calls", "%d calls vs %d" % (len(calls), len(rcalls)))
    return None


def _summary(calls):
    return ",".join(_name(c) for c in calls) if calls else "text"


def difference(m, ref, match):
    """`Diff` (kind, reason) of why the answer `m` is not the same as `ref`'s under `match` ("calls" or "exact"),
    or None when they are the same."""
    exact = match == "exact"
    calls, rcalls = grading.calls_from(m), grading.calls_from(ref)
    if not calls and not rcalls:
        a, b = _text(m), _text(ref)
        same = a.strip() == b.strip() if exact else _flat(a) == _flat(b)
        return None if same else Diff("text differs", "text differs")
    if not calls or not rcalls:
        return Diff("text answer vs tool calls", "reference: %s, this: %s" % (_summary(rcalls), _summary(calls)))
    for i, (c, rc) in enumerate(zip(calls, rcalls), 1):
        if _name(c) != _name(rc):
            return Diff("other tool", "call %d: %s, reference %s" % (i, _name(c), _name(rc)))
        a, b = _args(c, exact), _args(rc, exact)
        if a != b:
            name = _name(c)
            if isinstance(a, dict) and isinstance(b, dict):
                keys = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
                shown, plural = ", ".join(keys[:3]), "" if len(keys) != 1 else "s"
                return Diff("%s %s differ%s" % (name, shown, plural),
                            "call %d %s: %s differ%s" % (i, name, shown, plural))
            return Diff("%s arguments differ" % name, "call %d %s: arguments differ" % (i, name))
    if len(calls) != len(rcalls):
        return Diff("different number of calls", "%d calls vs %d" % (len(calls), len(rcalls)))
    if exact and _text(m).strip() != _text(ref).strip():
        return Diff("text differs before the calls", "text before the calls differs")
    return None


def _canonical(call):
    args = _args(call, False)
    return args if isinstance(args, str) else json.dumps(args, sort_keys=True, ensure_ascii=False)


def args_similarity(calls, rcalls):
    """Mean similarity (1.0 identical) of the arguments of two call lists with the same tool names in the same order."""
    ratios = []
    for c, rc in zip(calls, rcalls):
        a, b = _canonical(c), _canonical(rc)
        ratios.append(1.0 if a == b else difflib.SequenceMatcher(None, a, b).ratio())
    return sum(ratios) / len(ratios) if ratios else None


def usable(ref):
    """Whether a reference result is an answer to compare with (not missing, an error, a SKIP or a FAIL)."""
    return bool(ref) and not ref.get("error") and ref.get("eval_result") in ("PASS", "WARN")


def _kept_notes(m):
    """The notes of a normal WARN result that do not compare with the recording (schema, markup, path, write notes)."""
    return [n for n in grading.result_notes(m) if not grading.compares_with_recording(n.get("code"))]


def judge(m, ref, match, label="", vocab=None):
    """A copy of the result `m` with its verdict set by the comparison with the reference result `ref` and a `ref` dict
    (`ok`, `step`, `tools`, `calls`, `text`, `sim`, `tokens`). A broken answer stays a FAIL, a compaction and a request
    the reference has no answer to keep the normal verdict (the latter marked `(no reference answer)`). `vocab` is the
    fixture's tool vocabulary (omp's built-in one when not given)."""
    out = dict(m)
    if m.get("eval_result") == "SKIP" or m.get("error"):
        return out
    if m.get("kind") == "compaction":
        return out
    if not usable(ref):
        out["ref"] = {"ok": False, "label": label, "match": match}
        if m.get("eval_result") != "SKIP":
            out["fail_reason"] = ((m.get("fail_reason") or "") + " (no reference answer)").strip()
        return out
    calls, rcalls = grading.calls_from(m), grading.calls_from(ref)
    names, rnames = [_name(c) for c in calls], [_name(c) for c in rcalls]
    cat, rcat = grading.tool_category(calls, vocab), grading.tool_category(rcalls, vocab)
    calls_diff = difference(m, ref, "calls")
    targets_diff = targets_difference(m, ref, vocab)
    text = None
    if not rcalls:
        text = not calls and _flat(_text(m)) == _flat(_text(ref))
    out["ref"] = {
        "ok": True, "label": label, "match": match,
        "step": cat == rcat, "tools": names == rnames, "targets": targets_diff is None,
        "calls": calls_diff is None, "first": rnames[0] if rnames else grading.TEXT_ONLY,
        "text": text, "tokens": ref.get("tokens"),
        "sim": args_similarity(calls, rcalls) if calls and names == rnames else None,
    }
    if m.get("eval_result") == "FAIL":
        return out
    if match == "step":
        diff = None if cat == rcat else Diff("other first step", "reference: %s, this: %s" % (rcat, cat))
    elif match == "targets":
        diff = targets_diff
    elif match == "exact":
        diff = difference(m, ref, "exact")  # not calls_diff: exact also compares the intent argument and the text
    else:
        diff = calls_diff
    notes = _kept_notes(m) if m.get("eval_result") == "WARN" else []
    if diff is not None:
        notes.insert(0, grading.make_note("ref_diff", diff.text, items=[diff.kind]))
    if notes:
        deduped = grading.dedupe_notes(notes)
        out["eval_result"] = "WARN"
        out["notes"] = deduped
        out["fail_reason"] = grading.notes_text(deduped)
    else:
        out["eval_result"] = "PASS"
        out["notes"] = []
        out["fail_reason"] = ("same step as reference: %s" % cat if match == "step"
                              else "same targets as reference: %s" % _summary(calls) if match == "targets"
                              else "same calls as reference: %s" % _summary(calls))
    return out


# -- the numbers -----------------------------------------------------------------------------------------------

def by_tool(ok, key):
    """[(first tool of the reference, same, turns)] of judged results, most turns first (`<text>` for text answers)."""
    groups = {}
    for r in ok:
        g = groups.setdefault(r["ref"].get("first") or grading.TEXT_ONLY, [0, 0])
        g[1] += 1
        g[0] += bool(r["ref"][key])
    return [(t, g[0], g[1]) for t, g in sorted(groups.items(), key=lambda kv: (-kv[1][1], kv[0]))]


def by_tool_text(groups, limit=6):
    """`read 8/12 · bash 8/27 · ...` of by_tool() (the `limit` most frequent tools, then `+N more`); a dash when empty."""
    if not groups:
        return F.DASH
    shown = ["%s %d/%d" % g for g in groups[:limit]]
    if len(groups) > limit:
        shown.append("+%d more" % (len(groups) - limit))
    return " \u00b7 ".join(shown)


def stats(results, floor=None):
    """The agreement of a list of judged results with their reference, or None when none was judged: `turns` (answers
    compared, compactions and turns without a reference answer left out), `missing` (turns without one), `step`, `tools`,
    `targets`, `calls`, `text` (percent), `sim` (mean arguments similarity), `tokens` (output tokens as a ratio of the reference's),
    `broken` (FAIL answers) and `loops` (FAILs for repeated calls or text). With `floor`, also `calls_stable` and
    `calls_stable_turns` over turns stable in the noise floor."""
    judged = [r for r in results if r.get("ref") is not None]
    if not judged:
        return None
    ok = [r for r in judged if r["ref"].get("ok")]
    share = lambda key, rs: 100 * sum(1 for r in rs if r["ref"][key]) / len(rs) if rs else None
    texts = [r for r in ok if r["ref"].get("text") is not None]
    sims = [r["ref"]["sim"] for r in ok if r["ref"].get("sim") is not None]
    ref_tokens = sum(r["ref"].get("tokens") or 0 for r in ok)
    fails = [r for r in results if r.get("eval_result") == "FAIL" and r.get("kind") != "compaction"]
    out = {"label": judged[0]["ref"].get("label") or "reference", "turns": len(ok), "missing": len(judged) - len(ok),
           "step": share("step", ok), "tools": share("tools", ok), "targets": share("targets", ok),
           "calls": share("calls", ok), "text": share("text", texts),
           "calls_by_tool": by_tool(ok, "calls"), "targets_by_tool": by_tool(ok, "targets"),
           "sim": sum(sims) / len(sims) if sims else None,
           "tokens": sum(r.get("tokens") or 0 for r in ok) / ref_tokens if ref_tokens else None,
           "broken": len(fails),
           "loops": sum(1 for r in fails if any(n.get("code") in _LOOP_CODES for n in grading.result_notes(r)))}
    if floor is not None:
        stable_ok = [r for r in ok if floor.is_stable(r.get("id"), "calls")]
        out["calls_stable"] = share("calls", stable_ok)
        out["calls_stable_turns"] = len(stable_ok)
    return out


BY_TOOL_ROWS = (
    ("Same calls by first tool", "calls_by_tool", "calls"),
    ("Same targets by first tool", "targets_by_tool", "targets"),
)
ROWS = (("Same first step %", "step", "pct"), ("Same tools %", "tools", "pct"), ("Same targets %", "targets", "pct"),
        ("Same calls %", "calls", "pct"),
        ("Same text %", "text", "pct"), ("Args similarity", "sim", "ratio"), ("Output tokens vs reference", "tokens", "ratio"),
        ("Broken calls", "broken", "count"), ("Loops", "loops", "count"))


def value_text(v, kind):
    if v is None:
        return F.DASH
    return F.pct(v) if kind == "pct" else "%.2f" % v if kind == "ratio" else str(v)


def delta_text(t, b, kind):
    if t is None or b is None:
        return ""
    return F.signed_pt(t, b) if kind == "pct" else "%+.2f" % (t - b) if kind == "ratio" else "%+d" % (t - b)


def line(st, floor=None):
    """The `vs reference <label>: ...` summary line of stats(), with self-agreement ratios when `floor` is set."""
    parts = []
    for name, key, kind in ROWS:
        label = name.lower().replace(" %", "").replace("output tokens vs reference", "output tokens")
        val = value_text(st[key], kind) if kind != "ratio" or key == "sim" else "x" + value_text(st[key], kind)
        if floor is not None and key in noise.LEVELS and st[key] is not None:
            share = noise.floor_share_text(st[key], floor.level_mean(key))
            if share:
                val += " \u00b7 " + share
        parts.append("%s %s" % (label, val))
        if floor is not None and key == "calls" and st.get("calls_stable_turns"):
            parts.append("same calls on stable turns %s (%d turns)"
                         % (value_text(st.get("calls_stable"), "pct"), st["calls_stable_turns"]))
    tail = " (%d turns%s)" % (st["turns"], ", %d without a reference answer" % st["missing"] if st["missing"] else "")
    return "vs reference %s: %s%s" % (st["label"], " · ".join(parts), tail)


def coverage_note(st):
    """A note when more than 10% of judged turns have no reference answer (the percentages then describe a subset);
    None otherwise."""
    total = st["turns"] + st["missing"]
    if not total or st["missing"] * 10 <= total:
        return None
    return ("%d of %d judged turns (%s) had no reference answer; the percentages above describe the %d covered turns"
            % (st["missing"], total, F.pct(100 * st["missing"] / total), st["turns"]))
