"""Noise floor measurement from repeated runs of the same configuration, and --noise-floor report support."""

import json
import os

from . import backend, reference, report, resume, state, stats
from . import fmt as F
from . import results as R
from .cases import grading
from .colors import Clr
from .report import Cell, Line, Note, Table
from .utils import UserError, is_case_suite, same_suite

# Version of the noise-floor file format (`--noise-floor FILE`), independent of the state file schema.
FLOOR_SCHEMA = 1
LEVELS = ("step", "tools", "targets", "calls")


def parse_state_args(paths_or_args, user_labels=None):
    """Parse positional `PATH` or `LABEL=PATH` arguments; returns `(files, labels)` without mutating `user_labels`."""
    labels = dict(user_labels or {})
    files = []
    for item in paths_or_args:
        if "=" in item and not os.path.exists(item):
            lbl, path = item.split("=", 1)
            labels[path] = lbl
            labels[os.path.basename(path)] = lbl
            files.append(path)
        else:
            files.append(item)
    return files, labels


def _build_run_entry(path, stem, index, header, results):
    """Build a normalized run entry dict from header metadata and a results mapping."""
    h = header or {}
    model = h.get("model") or "unknown"
    dev_raw = h.get("device")
    dev = ((dev_raw.get("name") or "") if isinstance(dev_raw, dict)
           else (dev_raw if isinstance(dev_raw, str) else ""))
    server = h.get("server") or {}
    server_version = (server.get("version") if isinstance(server, dict)
                      else (server if isinstance(server, str) else None))
    fixture = h.get("fixture") or {}
    fixture_sha = fixture.get("sha256") if isinstance(fixture, dict) else None
    fixture_file = (fixture.get("file") if isinstance(fixture, dict)
                    else (fixture if isinstance(fixture, str) else None))
    return {
        "path": path,
        "stem": stem,
        "index": index,
        "header": h,
        "results": results or {},
        "model": model,
        "device": dev,
        "server_version": server_version,
        "suite": h.get("suite"),
        "fixture_sha": fixture_sha,
        "fixture_file": fixture_file,
    }


def run_from_target(target, results, path=""):
    """Build a run entry for `measure()` from an in-memory target dict and its results."""
    h = target.get("header") or {}
    stem = os.path.splitext(os.path.basename(path))[0] if path else (target.get("name") or "run")
    entry = _build_run_entry(path or "", stem, 0, h, results)
    entry["label"] = R.pass_label(target.get("repeat")) or h.get("model") or target.get("name") or "run"
    return entry


def read_run_blocks(paths_or_args, user_labels=None, on_error=None):
    """Load run blocks from state files or names; skips errors via `on_error(path, exc)` or raises UserError."""
    files, _ = parse_state_args(paths_or_args, user_labels)
    raw_runs = []
    for path in files:
        try:
            p = resume.resolve_state(path)
            blocks = state.read_blocks(p)
        except Exception as e:
            if on_error is not None:
                on_error(path, e)
                continue
            if isinstance(e, UserError):
                raise
            raise UserError(str(e))
        stem = os.path.splitext(os.path.basename(p))[0]
        for idx, b in enumerate(blocks):
            raw_runs.append(_build_run_entry(p, stem, idx, b.get("header"), b.get("results")))
    return raw_runs


def assign_run_labels(runs, user_labels=None):
    """Assign unique human-readable `label` keys onto `runs` in place and return `runs`."""
    user_labels = dict(user_labels or {})
    for r in runs:
        override = (user_labels.get(r["path"]) or user_labels.get(os.path.basename(r["path"]))
                    or user_labels.get(r["stem"]))
        if override:
            r["label"] = f"{override} #{r['index'] + 1}" if r["index"] > 0 else override
        else:
            r["label"] = f"{r['model']}@{r['device']}" if r["device"] else r["model"]

    counts = {}
    for r in runs:
        counts[r["label"]] = counts.get(r["label"], 0) + 1

    for r in runs:
        override = (user_labels.get(r["path"]) or user_labels.get(os.path.basename(r["path"]))
                    or user_labels.get(r["stem"]))
        if not override and counts[r["label"]] > 1:
            r["label"] = f"{r['stem']} #{r['index'] + 1}" if r["index"] > 0 else r["stem"]

    seen = {}
    for r in runs:
        n = seen.get(r["label"], 0) + 1
        seen[r["label"]] = n
        if n > 1:
            r["label"] = f"{r['label']} #{n}"
    return runs


def config_of(header):
    """Normalized configuration identity dict extracted from a state header."""
    h = header or {}
    srv = h.get("server") if isinstance(h.get("server"), dict) else {}
    req = h.get("request") if isinstance(h.get("request"), dict) else {}
    fix = h.get("fixture") if isinstance(h.get("fixture"), dict) else {}
    mi = h.get("model_info") if isinstance(h.get("model_info"), dict) else {}
    return {
        "model": state.decoded_model(h.get("model"), mi) or h.get("model") or "unknown",
        "quant": mi.get("quant"),
        "server": backend.label(srv) if srv else None,
        "server_kind": srv.get("kind"),
        "server_version": srv.get("version"),
        "temperature": req.get("temperature"),
        "reasoning_effort": req.get("reasoning_effort"),
        "thinking": req.get("thinking"),
        "suite": h.get("suite"),
        "fixture_file": fix.get("file") if fix else (h.get("fixture") if isinstance(h.get("fixture"), str) else None),
        "fixture_sha256": fix.get("sha256"),
        # the condition the run was made under: a floor measured on teacher-forced runs says nothing about an own
        # run, whose requests after the compaction follow the summary that run wrote itself.
        "own_compaction": state.own_compaction_flag(h),
    }


def _fmt_temp(t):
    """Format a temperature value for warnings and summaries, naming unset as server default."""
    if t is None:
        return "not set (server default)"
    return "%g" % t


def _fmt_val(v):
    """Format an optional config field for mismatch messages."""
    return "none" if v is None else str(v)


def _own_words(flag):
    """One configuration's compaction condition in words, for the messages that have to say what a floor was
    measured under: an own run continues on the summary it wrote itself, a teacher-forced run on the recorded one."""
    return "own compaction" if flag else "teacher-forced"


def _config_diffs(a, b):
    """Differences between two `config_of` dicts on model, quant, server, sampling, and the compaction condition;
    empty when matching."""
    diffs = []
    if bool(a.get("own_compaction")) != bool(b.get("own_compaction")):
        diffs.append("condition (%s vs %s)" % (_own_words(a.get("own_compaction")),
                                               _own_words(b.get("own_compaction"))))
    if a.get("model") != b.get("model"):
        diffs.append("model (%s vs %s)" % (_fmt_val(a.get("model")), _fmt_val(b.get("model"))))
    if a.get("quant") != b.get("quant"):
        diffs.append("quant (%s vs %s)" % (_fmt_val(a.get("quant")), _fmt_val(b.get("quant"))))
    if (a.get("server_kind"), a.get("server_version")) != (b.get("server_kind"), b.get("server_version")):
        diffs.append("server (%s vs %s)" % (_fmt_val(a.get("server")), _fmt_val(b.get("server"))))
    if a.get("temperature") != b.get("temperature"):
        diffs.append("temperature (%s vs %s)" % (_fmt_temp(a.get("temperature")), _fmt_temp(b.get("temperature"))))
    if a.get("thinking") != b.get("thinking"):
        diffs.append("thinking (%s vs %s)" % (_fmt_val(a.get("thinking")), _fmt_val(b.get("thinking"))))
    if a.get("reasoning_effort") != b.get("reasoning_effort"):
        diffs.append("reasoning_effort (%s vs %s)" % (
            _fmt_val(a.get("reasoning_effort")), _fmt_val(b.get("reasoning_effort"))))
    return diffs


def check_config(runs):
    """Return mismatch descriptions between run 0 and the remaining runs; empty when all match."""
    if len(runs) < 2:
        return []
    base = config_of(runs[0]["header"])
    mismatches = []
    for r in runs[1:]:
        cfg = config_of(r["header"])
        who = os.path.basename(r["path"])
        if base["suite"] and cfg["suite"] and not same_suite(base["suite"], cfg["suite"]):
            mismatches.append("%s: suite %s vs %s" % (who, base["suite"], cfg["suite"]))
        if base["fixture_sha256"] != cfg["fixture_sha256"]:
            mismatches.append("%s: fixture sha256 %s vs %s" % (
                who, (base["fixture_sha256"] or "none")[:8], (cfg["fixture_sha256"] or "none")[:8]))
        for d in _config_diffs(base, cfg):
            mismatches.append("%s: %s" % (who, d))
    return mismatches


def load_runs(paths_or_args, user_labels=None, force=False):
    """Load 2+ runs of the same configuration (unless `force=True`), assign labels, and return the run list."""
    files, labels = parse_state_args(paths_or_args, user_labels)
    runs = read_run_blocks(files)
    if len(runs) < 2:
        raise UserError("need at least two runs to measure noise floor (got %d)" % len(runs))
    mismatches = check_config(runs)
    if mismatches and not force:
        raise UserError("runs have different configurations (pass --force to override):\n  " + "\n  ".join(mismatches))
    return assign_run_labels(runs, labels)


def _first_tool_name(r):
    """First tool name of a result dict, or grading.TEXT_ONLY when none was called."""
    calls = grading.calls_from(r)
    if calls:
        return (calls[0].get("function") or {}).get("name") or "?"
    return grading.TEXT_ONLY


def _modal_tool(tools):
    """Most common tool name in `tools`, breaking ties by first appearance."""
    counts = {}
    first_idx = {}
    for i, t in enumerate(tools):
        counts[t] = counts.get(t, 0) + 1
        if t not in first_idx:
            first_idx[t] = i
    return min(counts, key=lambda t: (-counts[t], first_idx[t]))


def _group_summary(cids, cases):
    """Summarize turn counts, stable/contested counts, and mean agreement per level over `cids`."""
    n = len(cids)
    levels = {}
    for lvl in LEVELS:
        stable = sum(1 for c in cids if cases[c][lvl] == 1.0)
        levels[lvl] = {
            "stable": stable,
            "contested": n - stable,
            "mean": 100.0 * sum(cases[c][lvl] for c in cids) / n if n else None,
        }
    return levels


def _runs_vocab(runs):
    """The tool vocabulary of the fixture the runs were made on (read through its checks sidecar, the same way the
    regrade finds it), or None for the built-in one: the levels the floor measures are the ones `--reference`
    judges, so they must be judged with the fixture's own vocabulary."""
    for r in runs:
        vocab = state.fixture_vocab(r.get("header"), r.get("path"))
        if vocab is not None:
            return vocab
    return None


def measure(runs, vocab=None):
    """Compute pairwise agreement, Wilson intervals, per-turn stability, band/tool breakdowns, and t=0 diffs.
    `vocab` is the fixture's tool vocabulary for the per-level agreement (omp's built-in one when not given and
    the runs name no fixture that is there)."""
    if len(runs) < 2:
        raise UserError("need at least two runs to measure noise floor (got %d)" % len(runs))
    if vocab is None:
        vocab = _runs_vocab(runs)
    ordered_cids = list(runs[0]["results"].keys())
    seen_cids = set(ordered_cids)
    extra_cids = sorted(set().union(*(r["results"].keys() for r in runs[1:])) - seen_cids)
    all_cids = ordered_cids + extra_cids

    n_runs = len(runs)
    n_pairs = n_runs * (n_runs - 1) // 2
    cfg = config_of(runs[0]["header"])

    cases = {}
    turn_meta = {}
    excluded_ids = []
    compactions = 0
    total_agree = dict.fromkeys(LEVELS, 0)
    stable_counts = dict.fromkeys(LEVELS, 0)
    differing_t0 = []

    for cid in all_cids:
        if any(r["results"][cid].get("kind") == "compaction" for r in runs if cid in r["results"]):
            compactions += 1
            continue
        if not all(cid in r["results"] and reference.usable(r["results"][cid]) for r in runs):
            excluded_ids.append(cid)
            continue

        agree = dict.fromkeys(LEVELS, 0)
        for i in range(n_runs):
            ri = runs[i]["results"][cid]
            for j in range(i + 1, n_runs):
                rj = runs[j]["results"][cid]
                ref_info = reference.judge(ri, rj, "calls", vocab=vocab)["ref"]
                for lvl in LEVELS:
                    if ref_info.get(lvl):
                        agree[lvl] += 1

        stab = {lvl: agree[lvl] / n_pairs for lvl in LEVELS}
        cases[cid] = stab
        for lvl in LEVELS:
            total_agree[lvl] += agree[lvl]
            if agree[lvl] == n_pairs:
                stable_counts[lvl] += 1

        per_run_tools = [_first_tool_name(r["results"][cid]) for r in runs]
        pt = R.prompt_tokens(runs[0]["results"][cid])
        band_idx = pt // R.BAND_STEP
        band_lbl = R.band_label(pt)
        turn_meta[cid] = {
            "band_idx": band_idx,
            "band": band_lbl,
            "tool": _modal_tool(per_run_tools),
        }

        if cfg["temperature"] == 0 and any(agree[lvl] < n_pairs for lvl in LEVELS):
            differing_t0.append({
                "id": cid,
                "band": band_lbl,
                "first_tools": {r["label"]: t for r, t in zip(runs, per_run_tools)},
                "levels": [lvl for lvl in LEVELS if agree[lvl] < n_pairs],
                "stability": stab,
            })

    n_turns = len(cases)
    levels = {}
    for lvl in LEVELS:
        k = total_agree[lvl] / n_pairs
        mean = 100.0 * k / n_turns if n_turns else None
        ci = stats.wilson(k, n_turns) if n_turns else None
        levels[lvl] = {
            "mean": mean,
            "ci": [ci[0], ci[1]] if ci is not None else None,
            "stable": stable_counts[lvl],
            "contested": n_turns - stable_counts[lvl],
            "agree_pairs": total_agree[lvl],
            "total_pairs": n_turns * n_pairs,
        }

    band_groups = {}
    tool_groups = {}
    for cid, meta in turn_meta.items():
        band_groups.setdefault((meta["band_idx"], meta["band"]), []).append(cid)
        tool_groups.setdefault(meta["tool"], []).append(cid)

    by_band = [
        {"band": lbl, "turns": len(cids), "levels": _group_summary(cids, cases)}
        for (_, lbl), cids in sorted(band_groups.items(), key=lambda kv: kv[0][0])
    ]
    by_tool = [
        {"tool": tool, "turns": len(cids), "levels": _group_summary(cids, cases)}
        for tool, cids in sorted(tool_groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    ]

    runs_meta = [
        {
            "label": r.get("label") or r["stem"],
            "file": os.path.basename(r.get("path") or ""),
            "model": r["model"],
            "device": r["device"],
            "server_version": r["server_version"],
            "note": (r["header"] or {}).get("note"),
        }
        for r in runs
    ]

    return {
        "schema": FLOOR_SCHEMA,
        "suite": cfg["suite"],
        "fixture": {"file": cfg["fixture_file"], "sha256": cfg["fixture_sha256"]},
        "config": cfg,
        "runs": n_runs,
        "runs_meta": runs_meta,
        "pairs": n_pairs,
        "turns": n_turns,
        "excluded": len(excluded_ids),
        "excluded_ids": excluded_ids,
        "compactions": compactions,
        "levels": levels,
        "cases": cases,
        "by_band": by_band,
        "by_tool": by_tool,
        "differing_t0": differing_t0,
    }


def floor_payload(analysis):
    """Compact serializable dict saved by `--write FILE` and read by `--noise-floor FILE`."""
    return {
        "schema": FLOOR_SCHEMA,
        "suite": analysis["suite"],
        "fixture": analysis["fixture"],
        "config": analysis["config"],
        # at the top level so the written file names its own condition; a floor file without this key predates it
        # and was measured teacher-forced.
        "own_compaction": bool(analysis["config"].get("own_compaction")),
        "runs": analysis["runs"],
        "pairs": analysis["pairs"],
        "turns": analysis["turns"],
        "excluded": analysis["excluded"],
        "levels": {
            lvl: {k: analysis["levels"][lvl][k] for k in ("mean", "ci", "stable", "contested")}
            for lvl in LEVELS
        },
        "cases": analysis["cases"],
    }


def write_floor(path, analysis):
    """Write the noise-floor JSON file to `path`."""
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(floor_payload(analysis), f, indent=2)
        f.write("\n")


def to_json_dict(analysis):
    """Full JSON-serializable report dict for `tools/noise_floor.py --format json`."""
    return {
        "schema": analysis["schema"],
        "suite": analysis["suite"],
        "fixture": analysis["fixture"],
        "config": analysis["config"],
        "runs": analysis["runs_meta"],
        "pairs": analysis["pairs"],
        "turns": analysis["turns"],
        "excluded": analysis["excluded"],
        "excluded_ids": analysis["excluded_ids"],
        "compactions": analysis["compactions"],
        "levels": analysis["levels"],
        "by_band": analysis["by_band"],
        "by_tool": analysis["by_tool"],
        "cases": analysis["cases"],
        "differing_t0": analysis["differing_t0"],
    }


def _agree_cell(lv):
    """Format mean pairwise agreement with rounded 95% Wilson bounds, or dash when empty."""
    mean, ci = lv["mean"], lv["ci"]
    if mean is None or ci is None:
        return F.DASH
    return Cell(F.pct(mean), tail=" (%d-%d)" % (round(ci[0]), round(ci[1])))


def _group_stable_cell(lv, turns):
    """Format `stable/turns (pct%)` for a context-band or tool-group row."""
    if not turns:
        return F.DASH
    st = lv["stable"]
    return "%d/%d (%s)" % (st, turns, F.pct(100.0 * st / turns))


def _config_summary(analysis):
    """One-line description of the measured configuration, run count, pair count, and turn count."""
    cfg = analysis["config"]
    parts = [cfg["model"]]
    if cfg.get("quant") and cfg["quant"].lower() not in (cfg["model"] or "").lower():
        parts.append(cfg["quant"])
    if cfg.get("server"):
        parts.append(cfg["server"])
    parts.append("temperature %s" % _fmt_temp(cfg.get("temperature")))
    if cfg.get("thinking"):
        parts.append("thinking %s" % cfg["thinking"])
    if cfg.get("reasoning_effort"):
        parts.append("reasoning %s" % cfg["reasoning_effort"])
    return "%s · %d runs (%d %s) · %d turns" % (
        " · ".join(parts), analysis["runs"], analysis["pairs"],
        "pair" if analysis["pairs"] == 1 else "pairs", analysis["turns"],
    )


def _omitted_note(analysis):
    """One-line Note listing excluded turns and compactions in `analysis`, or None when empty."""
    omitted = []
    if analysis["excluded"]:
        omitted.append("%d turns missing or unusable (SKIP/error/FAIL) in at least one run" % analysis["excluded"])
    if analysis["compactions"]:
        omitted.append("%d compactions" % analysis["compactions"])
    return Note("Excluded: %s." % "; ".join(omitted)) if omitted else None


def _levels_table(analysis):
    """Pairwise agreement Table across the four levels (`step`, `tools`, `targets`, `calls`)."""
    n_turns = analysis["turns"]
    sum_rows = []
    for lvl in LEVELS:
        lv = analysis["levels"][lvl]
        sum_rows.append([
            Cell(lvl, "code"),
            _agree_cell(lv),
            F.num(lv["stable"]),
            F.num(lv["contested"]),
            F.num(analysis["pairs"]),
            F.num(n_turns),
        ])
    return Table(
        ["Level", "Agreement", "Stable", "Contested", "Pairs", "Turns"],
        sum_rows,
        aligns=["l", "r", "r", "r", "r", "r"],
    )


def first_calls_difference(runs, analysis):
    """Return `(case_id, reason)` for the first turn with differing `calls` across `runs`, or None."""
    for cid, stab in analysis["cases"].items():
        if stab["calls"] >= 1.0:
            continue
        for i in range(len(runs)):
            ri = runs[i]["results"][cid]
            for j in range(i + 1, len(runs)):
                diff = reference.difference(runs[j]["results"][cid], ri, "calls")
                if diff is not None:
                    return cid, diff.text
    return None


def determinism_status(runs, analysis):
    """Return determinism summary dict when `temperature == 0` and `len(runs) >= 2`, else None."""
    if analysis["config"].get("temperature") != 0 or len(runs) < 2 or not analysis["turns"]:
        return None
    identical = analysis["levels"]["calls"]["stable"]
    turns = analysis["turns"]
    diff = None if identical == turns else first_calls_difference(runs, analysis)
    return {
        "deterministic": diff is None and identical == turns,
        "identical": identical,
        "turns": turns,
        "first_diff": diff,
    }


def determinism_line(det):
    """Format a `determinism_status` dict as a `report.Line` (`deterministic: yes/no ...`)."""
    if det["deterministic"]:
        plain = "deterministic: yes (%d/%d identical calls)" % (det["identical"], det["turns"])
        tui = "deterministic: %syes%s (%d/%d identical calls)" % (Clr.BGRN, Clr.RST, det["identical"], det["turns"])
        return Line(plain, md=plain, tui=tui)
    cid, reason = det["first_diff"] or ("?", "calls differ")
    plain = "deterministic: no (%d/%d; first difference at %s: %s)" % (det["identical"], det["turns"], cid, reason)
    tui = "deterministic: %sno%s (%d/%d; first difference at %s: %s)" % (
        Clr.BYEL, Clr.RST, det["identical"], det["turns"], cid, reason)
    return Line(plain, md=plain, tui=tui)


def repeat_summary_blocks(runs, model_label=None):
    """Renderable summary blocks across `len(runs) >= 2` repeat passes of one model."""
    heading = "## Repeat summary" if not model_label else "## Repeat summary \u2014 %s" % model_label
    blocks = [heading]
    pass_rows_data = []
    for idx, r in enumerate(runs, 1):
        h = r.get("header") or {}
        rep = h.get("repeat") if isinstance(h.get("repeat"), dict) else {}
        pass_str = "%d/%d" % (rep.get("index") or idx, rep.get("of") or len(runs))
        seed = (h.get("request") or {}).get("seed")
        res_list = list((r.get("results") or {}).values())
        c = R.verdict_counts(res_list)
        pass_rows_data.append({
            "pass": pass_str,
            "seed": seed,
            "pwf": "%d/%d/%d" % (c["PASS"], c["WARN"], c["FAIL"]),
            "tools_agr": R.tools_agreement(res_list),
            "in_line": R.in_line_share(res_list),
            "ref_st": reference.stats(res_list),
        })
    has_seed = any(d["seed"] is not None for d in pass_rows_data)
    has_tools = any(d["tools_agr"] is not None for d in pass_rows_data)
    has_in_line = any(d["in_line"] is not None for d in pass_rows_data)
    has_ref = any(d["ref_st"] is not None for d in pass_rows_data)

    header = ["Pass"]
    if has_seed:
        header.append("Seed")
    header.append("P/W/F")
    if has_tools:
        header.append("Same tools %")
    if has_in_line:
        header.append("In line %")
    if has_ref:
        header += ["Ref step", "Ref tools", "Ref targets", "Ref calls"]

    rows = []
    for d in pass_rows_data:
        row = [Cell(d["pass"], "id")]
        if has_seed:
            row.append(str(d["seed"]) if d["seed"] is not None else F.DASH)
        row.append(d["pwf"])
        if has_tools:
            row.append(F.pct(d["tools_agr"]) if d["tools_agr"] is not None else F.DASH)
        if has_in_line:
            row.append(F.pct(d["in_line"][2]) if d["in_line"] is not None else F.DASH)
        if has_ref:
            rst = d["ref_st"]
            for lvl in LEVELS:
                v = rst.get(lvl) if rst else None
                row.append(F.pct(v) if v is not None else F.DASH)
        rows.append(row)
    blocks.append(Table(header, rows, aligns=["l"] + ["r"] * (len(header) - 1)))

    analysis = measure(runs)
    omitted = _omitted_note(analysis)
    if omitted is not None:
        blocks.append(omitted)
    if analysis["turns"]:
        blocks.append(_levels_table(analysis))
        det = determinism_status(runs, analysis)
        if det is not None:
            blocks.append(determinism_line(det))
    else:
        blocks.append(Note("No common usable turns across all passes."))
    return blocks


def report_blocks(analysis):
    """Renderable report blocks (`Table`, `Note`, headings) for `tools/noise_floor.py`."""
    blocks = ["## Noise floor", Note(_config_summary(analysis))]
    n_turns = analysis["turns"]

    omitted = _omitted_note(analysis)
    if omitted is not None:
        blocks.append(omitted)

    if not n_turns:
        blocks.append(Note("No common usable turns across all runs."))
        return blocks

    if analysis["pairs"] == 1:
        widths = {lvl: analysis["levels"][lvl]["ci"][1] - analysis["levels"][lvl]["ci"][0] for lvl in LEVELS}
        calls_w = widths["calls"]
        max_w = max(widths.values())
        blocks.append(Note(
            "2 runs give 1 pair (calls 95%% interval width: %.0f pt, widest level: %.0f pt); "
            "run 3 or more repeats for tighter intervals and finer per-turn stability." % (calls_w, max_w)
        ))

    blocks.append(_levels_table(analysis))

    if analysis["by_band"]:
        band_rows = [
            [
                g["band"],
                F.num(g["turns"]),
                *[_group_stable_cell(g["levels"][lvl], g["turns"]) for lvl in LEVELS],
            ]
            for g in analysis["by_band"]
        ]
        blocks += [
            "## By context band",
            Table(
                ["Band", "Turns", "Step stable", "Tools stable", "Targets stable", "Calls stable"],
                band_rows,
                aligns=["l", "r", "r", "r", "r", "r"],
            ),
        ]

    if analysis["by_tool"]:
        tool_rows = [
            [
                Cell(g["tool"], "code"),
                F.num(g["turns"]),
                *[_group_stable_cell(g["levels"][lvl], g["turns"]) for lvl in LEVELS],
            ]
            for g in analysis["by_tool"]
        ]
        blocks += [
            "## By first tool",
            Table(
                ["Tool", "Turns", "Step stable", "Tools stable", "Targets stable", "Calls stable"],
                tool_rows,
                aligns=["l", "r", "r", "r", "r", "r"],
            ),
            Note("First tool = majority across runs (first run on ties)."),
        ]

    if analysis["config"].get("temperature") == 0:
        blocks.append("## Determinism (temperature 0)")
        diffs = analysis["differing_t0"]
        if diffs:
            labels = [r["label"] for r in analysis["runs_meta"]]
            diff_rows = [
                [
                    Cell(d["id"], "id"),
                    d["band"],
                    *[Cell(d["first_tools"][lbl], "code") for lbl in labels],
                    ", ".join(d["levels"]),
                ]
                for d in diffs
            ]
            blocks.append(Table(
                ["Case", "Band"] + labels + ["Differing levels"],
                diff_rows,
                aligns=["l", "l"] + ["l"] * len(labels) + ["l"],
            ))
        else:
            blocks.append(Note(
                "Temperature 0: all %d turns identical across all %d runs." % (n_turns, analysis["runs"])
            ))
    return blocks


class NoiseFloor:
    """Loaded noise-floor JSON used by `--noise-floor` in `--reference` reports."""

    def __init__(self, path, data):
        self.path = path
        self.suite = data.get("suite")
        fix = data.get("fixture") if isinstance(data.get("fixture"), dict) else {}
        self.fixture_file = fix.get("file")
        self.fixture_sha256 = fix.get("sha256")
        self.config = data.get("config") if isinstance(data.get("config"), dict) else {}
        own = data.get("own_compaction")
        if own is None:  # a floor file that predates the key was measured on teacher-forced runs
            own = self.config.get("own_compaction")
        self.own = bool(own)
        self.runs = data.get("runs")
        self.pairs = data.get("pairs")
        self.turns = data.get("turns")
        self.excluded = data.get("excluded") or 0
        self.levels = data.get("levels") if isinstance(data.get("levels"), dict) else {}
        self.cases = data.get("cases") if isinstance(data.get("cases"), dict) else {}

    @property
    def temperature(self):
        """Sampling temperature at which the noise floor was measured, or None if server default."""
        return self.config.get("temperature")

    def level_mean(self, level):
        """Mean pairwise agreement percent (0..100) for `level`, or None if unavailable."""
        lv = self.levels.get(level)
        if isinstance(lv, dict) and lv.get("mean") is not None:
            return float(lv["mean"])
        vals = [c.get(level) for c in self.cases.values() if isinstance(c, dict) and c.get(level) is not None]
        return 100.0 * sum(vals) / len(vals) if vals else None

    def is_stable(self, case_id, level="calls"):
        """True when `case_id` is in the floor and all pairs agreed (`stability == 1.0`) at `level`."""
        entry = self.cases.get(case_id)
        return isinstance(entry, dict) and entry.get(level) == 1.0

    def stable_count(self, level="calls"):
        """Number of turns in the floor with `stability == 1.0` at `level`."""
        return sum(1 for entry in self.cases.values() if isinstance(entry, dict) and entry.get(level) == 1.0)


def load_floor(path, suite=None, sha=None, *, own=None):
    """Load and validate a noise-floor JSON file against the run's suite, fixture sha256 and compaction condition.
    `own` is the run's condition (read its header with `state.own_compaction_flag`); left as None it loads a floor
    of either kind, given it a floor measured under the other condition is refused."""
    if is_case_suite(suite):
        raise UserError("--noise-floor applies to replay suites; %s has none" % suite)
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except OSError as e:
        raise UserError("--noise-floor: cannot read %s: %s" % (path, e.strerror or e))
    except (ValueError, UnicodeDecodeError) as e:
        raise UserError("--noise-floor: %s is not valid JSON (%s)" % (path, e))
    if not isinstance(data, dict) or not isinstance(data.get("cases"), dict):
        raise UserError("--noise-floor: %s is not a noise-floor JSON file (missing cases)" % path)
    floor = NoiseFloor(path, data)
    if floor.suite and suite and not same_suite(floor.suite, suite):
        raise UserError("--noise-floor: %s is suite %s, this run is %s" % (path, floor.suite, suite))
    if floor.fixture_sha256 and sha and floor.fixture_sha256 != sha:
        raise UserError("--noise-floor: %s was measured on another fixture (%s, this run %s)"
                        % (path, floor.fixture_sha256[:8], sha[:8]))
    if sha and not floor.fixture_sha256:
        report.warn("--noise-floor: %s records no fixture sha256; cannot verify fixture match" % path)
    if own is not None and bool(own) != floor.own:
        raise UserError("--noise-floor: %s was measured under %s, this run is %s: the two conditions are not "
                        "comparable, because after the compaction one of them continues on the summary the model "
                        "wrote" % (path, _own_words(floor.own), _own_words(own)))
    return floor


def config_warning(floor, ref_run):
    """One-line warning when `floor`'s config differs from `ref_run`'s header; None when matching or unset."""
    if floor is None or ref_run is None:
        return None
    diffs = _config_diffs(floor.config, config_of(ref_run.header))
    if not diffs:
        return None
    return "--noise-floor: floor config differs from reference: " + "; ".join(diffs)


def floor_share_text(pct, floor_pct, short=False):
    """Format `pct` as a share of `floor_pct`; None if unset, non-positive, or >= 100%."""
    if pct is None or floor_pct is None or floor_pct <= 0 or floor_pct >= 100.0:
        return None
    ratio, fl = F.pct(100.0 * pct / floor_pct), F.pct(floor_pct)
    if short:
        return "%s of %s" % (ratio, fl)
    return "%s of the self-agreement %s" % (ratio, fl)


def floor_note(floor):
    """One-line summary footnote describing the loaded `--noise-floor` file."""
    parts = []
    for lvl in LEVELS:
        mean = floor.level_mean(lvl)
        if mean is not None:
            parts.append("%s %s" % (lvl, F.pct(mean)))
    n_tot = floor.turns if floor.turns is not None else len(floor.cases)
    n_st = floor.stable_count("calls")
    return "Noise floor: %s (self-agreement: %s; %d/%d turns stable on calls)." % (
        os.path.basename(floor.path), ", ".join(parts), n_st, n_tot
    )
