"""Structured report export: JSON document (`--report-format json`) and per-case CSV (`--export-cases`)."""

import csv
import json
import os

from . import canary_block, compare, parallel, perf, token_baseline, utils
from . import reference as ref
from . import results as R
from .utils import UserError

FORMAT = 1

CASES_CSV_FIELDS = (
    "model", "state_file", "id", "stream", "kind", "verdict", "reason",
    "ttft_ms", "total_ms", "prompt_tokens", "cached_tokens", "tokens",
    "decode_tps", "decode_estimated", "prefill_tps", "prefill_estimated",
    "tool_names", "matches_recorded", "in_line",
    "ref_ok", "ref_step", "ref_tools", "ref_targets", "ref_calls", "ref_sim",
)


def header_metadata(header, state_path=None, model_fallback=None, interrupted=False):
    """Build sanitized run metadata dict from a state header without endpoint, backend, argv, or full paths."""
    h = header or {}
    dev = h.get("device")
    out = {
        "suite": h.get("suite"),
        "preset": h.get("preset"),
        "fixture": dict(h["fixture"]) if isinstance(h.get("fixture"), dict) else None,
        "model": h.get("model") or model_fallback,
        "model_info": dict(h["model_info"]) if isinstance(h.get("model_info"), dict) else {},
        "server": dict(h["server"]) if isinstance(h.get("server"), dict) else {},
        "device": dev.get("name") if isinstance(dev, dict) else dev,
        "n_ctx": h.get("n_ctx"),
        "request": dict(h["request"]) if isinstance(h.get("request"), dict) else {},
        "selection": dict(h["selection"]) if isinstance(h.get("selection"), dict) else {},
        "note": h.get("note"),
        "started_at": h.get("started_at"),
        "interrupted": bool(interrupted),
        "state_file": os.path.basename(state_path) if state_path else None,
    }
    if h.get("repeat"):
        out["repeat"] = h["repeat"]
    if h.get("cache_warm_start"):
        out["cache_warm_start"] = True
    return out


def case_record(r):
    """Build a per-request metrics dict excluding answer content, tool-call arguments, and raw server telemetry."""
    dec, dec_est = R.request_decode_speed(r)
    pre, pre_est = R.request_prefill_speed(r)
    names = r.get("tool_names")
    ref_d = r.get("ref")
    gaps = r.get("gaps")
    rep = r.get("reasoning_repeat")
    comp = r.get("compaction")
    rec = {
        "id": r.get("id"),
        "stream": r.get("stream"),
        "kind": r.get("kind"),
        "verdict": r.get("eval_result"),
        "reason": r.get("fail_reason") or None,
        "ttft_ms": r.get("ttft_ms"),
        "ttfa_ms": r.get("ttfa_ms"),
        "total_ms": r.get("total_ms"),
        "prompt_tokens": r.get("prompt_tokens"),
        "cached_tokens": r.get("cached_tokens"),
        "tokens": r.get("tokens"),
        "reasoning_tokens": r.get("reasoning_tokens"),
        "reasoning_repeat": dict(rep) if isinstance(rep, dict) else None,
        "recorded_output_tokens": r.get("recorded_output_tokens"),
        "gaps": dict(gaps) if isinstance(gaps, dict) else None,
        "decode_tps": dec,
        "decode_estimated": dec_est,
        "prefill_tps": pre,
        "prefill_estimated": pre_est,
        "tool_names": list(names) if names is not None else None,
        "matches_recorded": r.get("matches_recorded"),
        "in_line": r.get("in_line"),
        "accepted_tool": r.get("accepted_tool"),
        "on_target": r.get("on_target"),
        "ref": dict(ref_d) if isinstance(ref_d, dict) else None,
        "compaction": dict(comp) if isinstance(comp, dict) else None,
    }
    if r.get("own_summary"):  # --own-compaction: only this request ran on the summary the model wrote
        rec["own_summary"] = True
    return rec


def base_record(m, b):
    """A request against the baseline's result of the same id: the baseline's verdict, tools, first step (a tool name
    or `text`), speeds and total time, `same` as the Base column's `=`, and the `delta_*_pct` of the ΔTime, ΔDecode and
    ΔPrefill columns (`*_approx` when only one side's speed is an estimate); None without a baseline result."""
    if not b:
        return None
    dec, dec_est = R.request_decode_speed(b)
    pre, pre_est = R.request_prefill_speed(b)
    d = R.request_deltas(m, b)
    return {
        "verdict": b.get("eval_result"),
        "tool_names": list(b["tool_names"]) if b.get("tool_names") is not None else None,
        "first_step": R.first_step(b),
        "same": R.base_same(m, b)[0],
        "total_ms": b.get("total_ms"),
        "decode_tps": dec,
        "decode_estimated": dec_est,
        "prefill_tps": pre,
        "prefill_estimated": pre_est,
        "delta_time_pct": R.rel_pct(*d["time"][:2]),
        "delta_decode_pct": R.rel_pct(*d["decode"][:2]),
        "delta_decode_approx": d["decode"][2],
        "delta_prefill_pct": R.rel_pct(*d["prefill"][:2]),
        "delta_prefill_approx": d["prefill"][2],
    }


def summary_data(results, floor=None, parallel_cfg=None):
    """Compute run summary numbers from the same helpers that feed the report tables."""
    res_list = list(results.values()) if isinstance(results, dict) else list(results or ())
    il = R.in_line_share(res_list)
    at = R.accepted_tool_share(res_list)
    ot = R.on_target_share(res_list)
    ctx = compare.context_totals(res_list)
    spec = R.speculation_stats(res_list)
    out = {
        "requests": len(res_list),
        "verdicts": R.verdict_counts(res_list),
        "same_tools_pct": R.tools_agreement(res_list),
        "in_line": R.share_dict(il[0], il[1]) if il is not None else None,
        "accepted_tool": R.share_dict(at[0], at[1]) if at is not None else None,
        "on_target": R.share_dict(ot[0], ot[1]) if ot is not None else None,
        "shares": compare.share_data(res_list),
        "reference_shares": compare.reference_share_data(res_list),
        "speculation": spec if any(v is not None for v in spec.values()) else None,
        "anomaly_problems": [{"code": c, "label": lab, "problem": p, "requests": n}
                             for c, lab, p, n in R.anomaly_problems(res_list)],
        "context": ctx if (ctx["edits"] or ctx["paths"]) else None,
        "totals": {k: v for k, v in R.run_totals(res_list).items() if k != "pwf"},
        "metrics": compare.stats(res_list),
        "cache_misses": perf.cache_misses_data(res_list),
        "reference": ref.stats(res_list, floor=floor),
        "anomaly_kinds": R.anomaly_kinds(res_list)["rows"],
    }
    own = compare.own_compaction_split(res_list)
    if own is not None:  # the split of --own-compaction: the epoch the model's own summary reaches
        out["own_compaction"] = own
    if parallel_cfg:
        out["load"] = parallel.load_summary(res_list, parallel_cfg)
    return out


def append_data(label, results):
    """Return prefill-by-append-size bucket dicts matching ``perf.append_rows``."""
    return [
        {
            "bucket": r["bucket"],
            "requests": r["requests"],
            "sum_new": r["sum_new"],
            "ttft_s": r["ttft_s"],
            "tps": r["tps"],
        }
        for r in perf.append_rows([(label, results)])
    ]


def run_data(target, entry, comparison=None, base_run=None, interrupted=False):
    """Assemble the complete JSON run object for one target, comparison entry, and optional baseline comparison."""
    all_res = list(entry["results"].values())
    cmp_obj = (
        comparison_data(base_run, comparison, floor=entry.get("noise_floor"))
        if (base_run is not None and comparison is not None)
        else None
    )
    base_by_id = dict(zip(comparison.ids, comparison.base_results)) if cmp_obj is not None else {}
    bres = comparison.base_results if cmp_obj is not None and comparison else None  # what the report shows
    cases = [case_record(r) for r in all_res]
    recorded = entry.get("recorded_context")
    if cmp_obj is not None:
        for rec, r in zip(cases, all_res):
            rec["base"] = base_record(r, base_by_id.get(r.get("id")))
    return {
        "run": header_metadata(
            target.get("header"),
            state_path=target.get("state_path"),
            model_fallback=target.get("name"),
            interrupted=interrupted,
        ),
        "summary": summary_data(all_res, floor=entry.get("noise_floor"), parallel_cfg=entry.get("parallel")),
        "by_context": R.breakdown_data(all_res, base_results=bres),
        "depth_trends": R.depth_trend_data(all_res, base_results=bres),
        "append": append_data(entry["label"], all_res),
        "recorded_context": dict(recorded) if isinstance(recorded, dict) else None,
        "warnings": list(target.get("warnings") or ()),
        "cases": cases,
        "comparison": cmp_obj,
        "token_ratio": token_baseline.data(entry.get("token_view")),
        "canary": canary_block.data(entry["results"], entry.get("token_view"))
        if canary_block.is_canary_suite(entry.get("suite")) else None,
    }


def comparison_data(base_run, comparison, floor=None):
    """Build the ``comparison`` object for ``--compare-state`` over common requests."""
    base_sum = summary_data(comparison.base_results, floor=floor)
    this_sum = summary_data(comparison.this_results, floor=floor)
    deltas = (
        compare.metric_deltas(
            comparison.this_results,
            comparison.base_results,
            s=this_sum["metrics"],
            b=base_sum["metrics"],
            floor=floor,
        )
        if comparison
        else {}
    )
    this_spec, base_spec = this_sum["speculation"] or {}, base_sum["speculation"] or {}
    for key in ("tok_per_cycle", "cycles_per_s"):  # no interval: a paired one would be a new statistic
        pct = R.rel_pct(this_spec.get(key), base_spec.get(key))
        if pct is not None:
            deltas[key] = {"pct": pct}
    changes = [
        {"id": cid, "baseline": bv, "verdict": v}
        for cid, bv, v in R.verdict_changes(comparison.this_results, comparison.base_results)
    ]
    out = {
        "common_requests": len(comparison.ids),
        "baseline_requests": comparison.n_base,
        "run_requests": comparison.n_this,
        "baseline": {
            "run": header_metadata(
                base_run.header,
                state_path=base_run.path,
                interrupted=base_run.interrupted,
            ),
            "summary": base_sum,
            "append": append_data(comparison.base["label"], comparison.base_results),
            "warnings": list(base_run.warnings),
        },
        "this": {"summary": this_sum, "append": append_data(comparison.this["label"], comparison.this_results)},
        "deltas": deltas,
        "verdict_changes": changes,
    }
    own = compare.own_compaction_split(comparison.this_results, comparison.base_results)
    if own is not None:  # --own-compaction against another run: the paired difference over the turns it reaches
        out["this"]["own_compaction"] = own
    return out


def report_document(runs):
    """Wrap run objects into the top-level JSON report envelope."""
    return {
        "format": FORMAT,
        "tool": utils.tool_info(),
        "runs": runs,
    }


def json_dumps(doc):
    """Serialize ``doc`` as formatted UTF-8 JSON without ASCII escaping."""
    return json.dumps(doc, indent=2, ensure_ascii=False)


def _csv_val(v):
    """Format a scalar field for CSV: None becomes empty string and booleans become lowercase strings."""
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    return v


def _csv_row(model, state_file, r, fieldnames=CASES_CSV_FIELDS):
    """Build one flat CSV dict matching `fieldnames` (default `CASES_CSV_FIELDS`) from a result dict."""
    rec = case_record(r)
    ref_d = rec["ref"] or {}
    names = rec["tool_names"]
    row = {
        "model": model,
        "state_file": state_file,
        "id": rec["id"],
        "stream": rec["stream"],
        "kind": rec["kind"],
        "verdict": rec["verdict"],
        "reason": rec["reason"],
        "ttft_ms": rec["ttft_ms"],
        "total_ms": rec["total_ms"],
        "prompt_tokens": rec["prompt_tokens"],
        "cached_tokens": rec["cached_tokens"],
        "tokens": rec["tokens"],
        "decode_tps": rec["decode_tps"],
        "decode_estimated": rec["decode_estimated"],
        "prefill_tps": rec["prefill_tps"],
        "prefill_estimated": rec["prefill_estimated"],
        "tool_names": ",".join(names) if names is not None else "",
        "matches_recorded": rec["matches_recorded"],
        "in_line": rec["in_line"],
        "ref_ok": ref_d.get("ok"),
        "ref_step": ref_d.get("step"),
        "ref_tools": ref_d.get("tools"),
        "ref_targets": ref_d.get("targets"),
        "ref_calls": ref_d.get("calls"),
        "ref_sim": ref_d.get("sim"),
    }
    if rec.get("own_summary"):  # --own-compaction: this row ran on the summary the model wrote at the compaction
        row["own_summary"] = True
    return {k: _csv_val(row.get(k)) for k in fieldnames}


def _csv_fieldnames(rows):
    """`CASES_CSV_FIELDS`, plus `own_summary` when any row carries it: a run without --own-compaction writes exactly
    the CSV it always wrote, an own run names which of its rows ran on the model's own summary."""
    if any(r.get("own_summary") for r in rows):
        return CASES_CSV_FIELDS + ("own_summary",)
    return CASES_CSV_FIELDS


def export_cases_csv(path, targets, raw_results):
    """Write per-case rows for all targets as UTF-8 CSV to `path`, overwriting any existing file."""
    dirname = os.path.dirname(path)
    fieldnames = _csv_fieldnames([r for res in raw_results.values() for r in res.values() if isinstance(r, dict)])
    try:
        if dirname:
            os.makedirs(dirname, exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
            writer.writeheader()
            for t in targets:
                h = t.get("header") or {}
                model = h.get("model") or t.get("name") or ""
                state_file = os.path.basename(t["state_path"]) if t.get("state_path") else ""
                for r in (raw_results.get(t["key"]) or {}).values():
                    writer.writerow(_csv_row(model, state_file, r, fieldnames))
    except OSError as e:
        raise UserError("cannot write CSV %s: %s" % (path, e.strerror or e))
