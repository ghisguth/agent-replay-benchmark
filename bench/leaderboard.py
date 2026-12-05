"""Leaderboard across many saved state files, grouped by comparable fixture and selection."""

import glob
import json
import os
import zlib

from . import (
    backend,
    baseline,
    cli_args,
    compare,
    export,
    paths,
    presets,
    report,
    resume,
    state,
    utils,
)
from . import fmt as F
from . import reference as ref
from . import results as R
from . import stats as S
from .cases import depth as depth_cases
from .report import Cell, Line, Note, Table
from .utils import UserError, add_new, is_gz_twin, is_state_name, open_state_text, state_files

SORT_KEYS = ("quality", "decode", "prefill", "ttft", "date", "model")
BAND_METRICS = ("decode", "prefill", "ttft", "targets", "calls", "fail")
BAND_METRIC_TITLES = {
    "decode": "Decode tok/s p50",
    "prefill": "Prefill tok/s p50",
    "ttft": "TTFT p50",
    "targets": "Same targets %",
    "calls": "Same calls %",
    "fail": "FAIL %",
}
REF_BAND_METRICS = frozenset(("targets", "calls"))

_SHARE_COLS = (
    "FAIL %", "Tools %", "In line %", "Step %", "Targets %", "Calls %", "Edits %",
)
_SORT_PROTECTED_COL = {
    "decode": "Decode",
    "prefill": "Prefill",
    "ttft": "TTFT",
    "date": "Date",
}


def _append_unique(out, seen, path):
    """Append ``path`` to ``out`` unless its ``realpath`` is already in ``seen``."""
    if add_new(seen, os.path.realpath(path)):
        out.append(path)


def _glob_files(name, expanded, dirs):
    """The state files a glob ``expanded`` matches (a bare pattern also searches ``dirs``); a UserError when none."""
    matches = sorted(glob.glob(expanded))
    if not matches and "/" not in expanded and os.sep not in expanded:
        for d in dirs:
            matches.extend(sorted(glob.glob(os.path.join(d, expanded))))
    files = []
    for m in matches:
        if os.path.isdir(m):
            files.extend(state_files(m))
        elif os.path.isfile(m):
            files.append(m)
    if not files:
        raise UserError("no state files matched: %s" % name)
    return files


def _named_files(name, dirs):
    """The state files ``name`` stands for in the search ``dirs``: an exact file or folder, else a filename
    substring; a ``state_not_found`` error when nothing matches."""
    for d in dirs:
        cand = os.path.join(d, name)
        found = next((c for c in utils.state_spellings(cand) if os.path.isfile(c)), None)
        if found:
            return [found]
        if os.path.isdir(cand):
            files = state_files(cand)
            if not files:
                raise UserError("no state files found in %s" % name)
            return files
    typed = next((c for c in utils.state_spellings(name) if os.path.isfile(c)), None)
    if typed:   # a path as it was typed before the run was gzipped
        return [typed]

    sub_matches, sub_seen = [], set()
    for d in dirs:
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            full = os.path.join(d, fn)
            if is_state_name(fn) and name in fn and not is_gz_twin(d, fn) and os.path.isfile(full):
                _append_unique(sub_matches, sub_seen, full)
    if sub_matches:
        return sub_matches
    raise resume.state_not_found(name, dirs)


def _name_files(name, dirs):
    """The state files one ``--leaderboard`` argument stands for (a folder, a glob, a file or a name)."""
    expanded = os.path.expanduser(name)
    if os.path.isdir(expanded):
        files = state_files(expanded)
        if not files:
            raise UserError("no state files found in %s" % name)
        return files
    if glob.has_magic(expanded):
        return _glob_files(name, expanded, dirs)
    if os.path.isfile(expanded):
        return [expanded]
    return _named_files(name, dirs)


def resolve_paths(names, states_dir=None, refs_dir=None, samples_dir=None, baselines_dir=None):
    """Resolve ``--leaderboard`` arguments (paths, dirs, globs, or substrings) to ordered unique state file paths."""
    states_dir = states_dir or paths.default_states_dir()
    refs_dir = refs_dir or paths.REFS_DIR
    samples_dir = samples_dir or paths.SAMPLES_DIR
    baselines_dir = baselines_dir or paths.BASELINES_DIR
    dirs = resume.search_dirs(states_dir, refs_dir, samples_dir, baselines_dir)

    out, seen = [], set()
    if not names:
        if os.path.isdir(states_dir):
            for p in state_files(states_dir):
                _append_unique(out, seen, p)
        if not out:
            raise UserError("no state files found in %s" % report.rel_path(states_dir))
        return out

    for name in names:
        for p in _name_files(name, dirs):
            _append_unique(out, seen, p)
    return out


def _peek_fixture_sha(path):
    """Return the first run header's fixture sha256 without loading the whole file, or ``None``."""
    try:
        with open_state_text(path) as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if isinstance(rec, dict):
                    fx = rec.get("fixture")
                    return fx.get("sha256") if isinstance(fx, dict) else None
                return None
    except (OSError, EOFError, zlib.error, ValueError, UnicodeDecodeError):  # BadGzipFile is an OSError
        return None
    return None


def load_runs(state_paths):
    """Load and regrade all blocks from ``state_paths``, grouped by fixture sha256 to keep the fixture cache hot."""
    indexed = [(idx, _peek_fixture_sha(p) or "", p) for idx, p in enumerate(state_paths)]
    indexed.sort(key=lambda item: (item[1], item[0]))
    loaded = []
    for orig_idx, _, path in indexed:
        for b_idx, block in enumerate(state.read_blocks(path)):
            loaded.append({
                "path": path,
                "header": block["header"] or {},
                "results": block["results"],
                "end": block["end"],
                "interrupted": bool((block["end"] or {}).get("interrupted")),
                "order": (orig_idx, b_idx),
            })
    loaded.sort(key=lambda r: r["order"])
    return loaded


def canonical_suite(header):
    """Return canonical suite name for a state header via ``utils.SUITE_ALIASES``."""
    suite = (header or {}).get("suite")
    return utils.SUITE_ALIASES.get(suite, suite)


def header_depth_tier(header):
    """The depth tier a header's run belongs to: the selection's `depth_tier` when it records one, "base" for any
    other depth run, and None for every other suite."""
    suite = canonical_suite(header)
    if not utils.same_suite(suite, depth_cases.SUITE):
        return None
    sel = (header or {}).get("selection")
    return (sel.get("depth_tier") if isinstance(sel, dict) else None) or "base"


def _preset_norm_selection(preset_name):
    """Return normalized ``(max_context, no_subagents, turns_tuple)`` for a known preset, or ``None``."""
    p = presets.PRESETS.get(preset_name)
    if not p:
        return None
    mc = cli_args.parse_max_context(p["max_context"])
    turns = tuple(p["turns"]) if p.get("turns") else None
    return (mc, bool(p.get("no_subagents")), turns)


def normalize_selection(header):
    """Return canonical ``(max_context, no_subagents, turns_tuple)`` selection tuple for a run header."""
    h = header or {}
    sel = h.get("selection")
    if isinstance(sel, dict):
        mc = sel.get("max_context")
        no_sub = bool(sel.get("no_subagents"))
        turns = tuple(sel["turns"]) if sel.get("turns") else None
        return (mc, no_sub, turns)
    preset = h.get("preset")
    if preset in presets.PRESETS:
        return _preset_norm_selection(preset)
    return (None, False, None)


def selection_dict(norm_sel):
    """Convert normalized selection tuple ``(max_context, no_subagents, turns)`` back to header dict form."""
    mc, no_sub, turns = norm_sel
    return {
        "max_context": mc,
        "no_subagents": no_sub,
        "turns": list(turns) if turns else None,
    }


def matching_preset(suite, norm_sel, tier, runs):
    """Return matching preset name for ``(suite, norm_sel, tier)``, preferring a preset named in ``runs``. A preset
    matches only when its depth tier equals ``tier``; a non-depth suite (``tier`` None) matches as it always did."""
    def fits(name):
        p = presets.PRESETS[name]
        psuite = utils.SUITE_ALIASES.get(p["suite"], p["suite"])
        return (psuite == suite and _preset_norm_selection(name) == norm_sel
                and (tier is None or presets.depth_tier(name) == tier))
    for r in runs:
        p = r["header"].get("preset")
        if p in presets.PRESETS and fits(p):
            return p
    for name in presets.PRESETS:
        if fits(name):
            return name
    return None


def sampling_key(header):
    """Return full sampling key ``(temperature, thinking, reasoning_effort, seed)`` from a run header."""
    req = (header or {}).get("request") or {}
    return (req.get("temperature"), req.get("thinking"), req.get("reasoning_effort"), req.get("seed"))


def sampling_comparability_key(header):
    """Return comparability key ``(temperature, thinking, reasoning_effort)`` for agreement warnings."""
    req = (header or {}).get("request") or {}
    return (req.get("temperature"), req.get("thinking"), req.get("reasoning_effort"))


def sampling_text(header):
    """Format compact sampling descriptor (`t=0 think=off eff=none seed=1` or `default`)."""
    req = (header or {}).get("request") or {}
    parts = []
    if req.get("temperature") is not None:
        parts.append("t=%g" % req["temperature"])
    if req.get("thinking") is not None:
        parts.append("think=%s" % req["thinking"])
    if req.get("reasoning_effort") is not None:
        parts.append("eff=%s" % req["reasoning_effort"])
    if req.get("seed") is not None:
        parts.append("seed=%d" % req["seed"])
    return " ".join(parts) if parts else "default"


def group_key(header):
    """Return comparability grouping key ``(canonical_suite, fixture_sha256, normalized_selection, depth_tier,
    own_compaction, token_cap)`: runs are ranked only against runs of the same condition
    (`bench.state.own_compaction_flag` is the one reader of the flag; a run that continued on its own summary is not
    comparable with one that continued on the recorded one). `token_cap` is the header's `request.max_tokens` for a
    case suite (a canary run at the 4096 cap and one at 8192 are different sets) and None for a replay run or a
    header that records none. `depth_tier` separates the depth tiers (see header_depth_tier)."""
    fx = (header or {}).get("fixture")
    sha = fx.get("sha256") if isinstance(fx, dict) else None
    suite = canonical_suite(header)
    cap = ((header or {}).get("request") or {}).get("max_tokens") if utils.is_case_suite(suite) else None
    return (suite, sha, normalize_selection(header), header_depth_tier(header), state.own_compaction_flag(header),
            cap)


def _run_model_label(header):
    """Return ``state.model_label`` for a run header."""
    return state.model_label(header.get("model"), header.get("model_info")) or ""


def _run_server_label(header):
    """Return ``backend.label`` for a run header, or empty string when absent."""
    srv = header.get("server")
    return backend.label(srv) if srv else ""


def duplicate_key(run):
    """Return deduplication key ``(model_label, server_label, sampling_key, note)`` for ``--latest``."""
    h = run["header"]
    return (_run_model_label(h), _run_server_label(h), sampling_key(h), h.get("note") or "")


def filter_latest(runs):
    """Keep only the newest run (by ``started_at``, then load order) per ``duplicate_key``."""
    best = {}
    for run in runs:
        key = duplicate_key(run)
        stamp = (run["header"].get("started_at") or "", run["order"])
        prev = best.get(key)
        if prev is None or stamp > prev[0]:
            best[key] = (stamp, run)
    kept = [pair[1] for pair in best.values()]
    kept.sort(key=lambda r: r["order"])
    return kept


def restrict_common(runs):
    """Restrict each run's ``results`` dict to request IDs present in every run of the group."""
    if not runs:
        return [], []
    common_set = set.intersection(*(set(r["results"]) for r in runs))
    common_ids = [cid for cid in runs[0]["results"] if cid in common_set]
    out = []
    for r in runs:
        copy = dict(r)
        copy["orig_requests"] = len(r["results"])
        copy["results"] = {cid: r["results"][cid] for cid in common_ids}
        out.append(copy)
    return out, common_ids


def _opt_asc(val):
    """Sort key putting ``None`` after numeric values in ascending order."""
    return (1, 0.0) if val is None else (0, float(val))


def _opt_desc(val):
    """Sort key putting ``None`` after numeric values in descending order."""
    return (1, 0.0) if val is None else (0, -float(val))


def _share_pct(pair):
    """Return percentage ``100 * k / n`` from a ``(k, n)`` tuple, or ``None`` when ``n == 0``."""
    k, n = pair
    return 100.0 * k / n if n else None


def _agreement_spec(matches_ref, match, rows_shares):
    """Return ``(share_key, pred_fn, label)`` for the primary agreement column in quality sorting and tie checks."""
    if matches_ref:
        if match == "step":
            return "ref_step", R.pred_ref("step"), "Same step %"
        if match == "targets":
            return "ref_targets", R.pred_ref("targets"), "Same targets %"
        return "ref_calls", R.pred_ref("calls"), "Same calls %"
    if any(sh["in_line"][1] > 0 for sh in rows_shares):
        return "in_line", R.pred_in_line, "In line %"
    if any(sh["same_tools"][1] > 0 for sh in rows_shares):
        return "same_tools", R.pred_same_tools, "Same tools %"
    return "pass", R.pred_pass, "PASS %"


def _mode_request_ids(runs):
    """Return the most common request-ID set in ``runs``, preferring non-interrupted and larger sets on ties."""
    counts = {}
    non_int = {}
    for r in runs:
        ids = frozenset(r["results"])
        counts[ids] = counts.get(ids, 0) + 1
        if not r["interrupted"]:
            non_int[ids] = non_int.get(ids, 0) + 1
    return max(counts, key=lambda ids: (counts[ids], non_int.get(ids, 0), len(ids)))


def _is_reference_run(run, ref_obj):
    """Return True when ``run`` is the exact block from the ``--reference`` file."""
    if ref_obj is None or os.path.realpath(run["path"]) != os.path.realpath(ref_obj.path):
        return False
    h = run["header"]
    ref_run = ref_obj.run_for(h.get("backend"), h.get("model"))
    if ref_run is None:
        return False
    rh = ref_run.header
    return (
        h.get("backend"), h.get("model"), h.get("started_at"), h.get("note"),
    ) == (
        rh.get("backend"), rh.get("model"), rh.get("started_at"), rh.get("note"),
    )


def _build_row(run, ref_obj, mode_ids, common):
    """Compute metrics, summary, and share counts for one run inside a leaderboard group."""
    h = run["header"]
    res_list = list(run["results"].values())
    if ref_obj is not None:
        judged = ref_obj.judge_all(run["results"], h.get("backend"), h.get("model"))
        res_list = list(judged.values())
    summary = export.summary_data(res_list)
    m = summary["metrics"]
    totals = summary["totals"]
    ctx = summary["context"] or {}
    il = summary["in_line"]
    n_ran = m["requests"]
    shares = {
        "fail": (m["fail"], n_ran),
        "pass": (m["pass"], n_ran),
        "same_tools": R.bool_counts(res_list, R.pred_same_tools),
        "in_line": (il["k"], il["n"]) if il is not None else (0, 0),
        "edits": (ctx.get("edit_ok", 0), ctx.get("edits", 0)),
    }
    if ref_obj is not None:
        shares["ref_step"] = R.bool_counts(res_list, R.pred_ref("step"))
        shares["ref_targets"] = R.bool_counts(res_list, R.pred_ref("targets"))
        shares["ref_calls"] = R.bool_counts(res_list, R.pred_ref("calls"))

    n_stored = len(run["results"])
    if common:
        req_marker = ""
    else:
        ids = frozenset(run["results"])
        if run["interrupted"] or bool(mode_ids - ids):
            req_marker = "*"
        elif bool(ids - mode_ids):
            req_marker = "+"
        else:
            req_marker = ""
    return {
        "path": run["path"],
        "header": h,
        "res_list": res_list,
        "interrupted": run["interrupted"],
        "partial": req_marker == "*",
        "req_marker": req_marker,
        "is_reference": _is_reference_run(run, ref_obj),
        "orig_requests": run.get("orig_requests", n_stored),
        "model_label": _run_model_label(h),
        "server_label": _run_server_label(h),
        "note": h.get("note") or "",
        "sampling": sampling_text(h),
        "sampling_cmp": sampling_comparability_key(h),
        "started_at": h.get("started_at") or "",
        "date": (h.get("started_at") or "")[:10],
        "summary": summary,
        "shares": shares,
        "decode": totals.get("decode"),
        "decode_est": bool(totals.get("decode_est")),
        "prefill": totals.get("prefill"),
        "prefill_est": bool(totals.get("prefill_est")),
    }


def _sort_rows(rows, sort_key, agree_key):
    """Sort group rows in place according to ``sort_key`` with deterministic tie-breakers."""
    tie = lambda r: (r["model_label"].lower(), r["server_label"].lower(), r["started_at"], r["path"])
    if sort_key == "date":
        rows.sort(key=lambda r: (r["model_label"].lower(), r["server_label"].lower(), r["sampling"], r["path"]))
        rows.sort(key=lambda r: r["started_at"], reverse=True)
        return
    if sort_key == "model":
        rows.sort(key=lambda r: r["started_at"], reverse=True)
        rows.sort(key=lambda r: (
            r["model_label"].lower(), r["server_label"].lower(), r["note"].lower(), r["sampling"], r["path"],
        ))
        return
    if sort_key == "decode":
        rows.sort(key=lambda r: (_opt_desc(r["decode"]), _opt_asc(_share_pct(r["shares"]["fail"])), tie(r)))
        return
    if sort_key == "prefill":
        rows.sort(key=lambda r: (_opt_desc(r["prefill"]), _opt_asc(_share_pct(r["shares"]["fail"])), tie(r)))
        return
    if sort_key == "ttft":
        rows.sort(key=lambda r: (_opt_asc(r["summary"]["metrics"]["ttft_p50"]),
                                 _opt_asc(_share_pct(r["shares"]["fail"])), tie(r)))
        return
    rows.sort(key=lambda r: (
        _opt_asc(_share_pct(r["shares"]["fail"])),
        _opt_desc(_share_pct(r["shares"][agree_key])),
        _opt_desc(r["decode"]),
        tie(r),
    ))


def _shares_tied(row_a, row_b, share_key, pred, common):
    """Return True when two rows are statistically tied on ``share_key`` (McNemar with ``--common``, else Wilson)."""
    if common:
        b_disc, c_disc = S.discordant(row_b["res_list"], row_a["res_list"], pred)
        p = S.mcnemar(b_disc, c_disc)
        return p is not None and p >= 0.05
    ka, na = row_a["shares"][share_key]
    kb, nb = row_b["shares"][share_key]
    if na == 0 and nb == 0:
        return True
    if na == 0 or nb == 0:
        return False
    ca, cb = S.wilson(ka, na), S.wilson(kb, nb)
    return ca is not None and cb is not None and ca[0] <= cb[1] and cb[0] <= ca[1]


def _assign_ranks(rows, sort_key, agree_key, agree_pred, common):
    """Populate ``rank`` and ``tied`` fields on sorted rows (``ref`` unranked; ties vs tie-block head)."""
    for row in rows:
        if row["is_reference"]:
            row["rank"] = None
            row["tied"] = False
    ranked = [r for r in rows if not r["is_reference"]]
    if not ranked:
        return None
    if sort_key != "quality":
        for i, row in enumerate(ranked, 1):
            row["rank"] = i
            row["tied"] = False
        return None
    block_start = 0
    ranks = [1]
    for i in range(1, len(ranked)):
        tied_first = (
            _shares_tied(ranked[block_start], ranked[i], "fail", R.pred_fail, common)
            and _shares_tied(ranked[block_start], ranked[i], agree_key, agree_pred, common)
        )
        if tied_first:
            ranks.append(ranks[block_start])
        else:
            block_start = i
            ranks.append(i + 1)
    for i, row in enumerate(ranked):
        row["rank"] = ranks[i]
        row["tied"] = (i > 0 and ranks[i - 1] == ranks[i]) or (i + 1 < len(ranked) and ranks[i + 1] == ranks[i])
    return "mcnemar" if common else "wilson"


def _group_matches_ref(g_suite, g_sha, ref_suite, ref_sha):
    """Return True when a leaderboard group has the same suite and fixture sha256 as the loaded reference."""
    if ref_suite and g_suite and ref_suite != g_suite:
        return False
    return bool(ref_sha and g_sha and ref_sha == g_sha)


def _group_reference(ref_obj, g_runs, match):
    """The `--reference` view of one leaderboard group: the already-loaded reference judging with the fixture's own
    tool vocabulary, so the first-step and target agreement columns and the agreement rank move with the sidecar's
    `vocabulary` block exactly as they do for `--state --reference` (the file stays parsed once; only the vocabulary
    is per group)."""
    vocab = state.runs_vocab(g_runs)
    return ref_obj if vocab is None else ref.Reference(ref_obj.baseline, match, vocab=vocab)


def build_leaderboard(state_paths, sort_key="quality", latest=False, common=False, reference_path=None, match="step"):
    """Load state files, group comparable runs, apply reference/common/latest filters, sort and rank each group."""
    if sort_key not in SORT_KEYS:
        raise UserError("invalid --sort %r (choose from %s)" % (sort_key, ", ".join(SORT_KEYS)))
    runs = load_runs(state_paths)
    if not runs:
        raise UserError("no runs found in the selected state files")

    ref_obj = ref_suite = ref_sha = None
    if reference_path:
        ref_obj = ref.load_reference(reference_path, suite=None, sha=None, match=match)
        raw_suite, ref_sha = baseline.baseline_identity(ref_obj.baseline)
        ref_suite = canonical_suite({"suite": raw_suite})

    grouped = {}
    for run in runs:
        grouped.setdefault(group_key(run["header"]), []).append(run)

    groups = []
    any_ref_match = False
    for gkey, group_runs in grouped.items():
        suite, sha, norm_sel, tier, own, cap = gkey
        g_runs = filter_latest(group_runs) if latest else group_runs
        max_req = max(len(r["results"]) for r in g_runs)
        min_req = min(len(r["results"]) for r in g_runs)
        mode_ids = _mode_request_ids(g_runs)
        common_ids = None
        if common:
            g_runs, common_ids = restrict_common(g_runs)

        matches_ref = bool(ref_obj and _group_matches_ref(suite, sha, ref_suite, ref_sha))
        group_ref = None
        if matches_ref:
            any_ref_match = True
            group_ref = _group_reference(ref_obj, g_runs, match)

        rows = [_build_row(r, group_ref, mode_ids, common) for r in g_runs]
        agree_key, agree_pred, agree_label = _agreement_spec(matches_ref, match, [r["shares"] for r in rows])
        _sort_rows(rows, sort_key, agree_key)
        tie_rule = _assign_ranks(rows, sort_key, agree_key, agree_pred, common)

        fx_file = next(
            ((r["header"].get("fixture") or {}).get("file")
             for r in g_runs if isinstance(r["header"].get("fixture"), dict) and r["header"]["fixture"].get("file")),
            None,
        )
        preset = matching_preset(suite, norm_sel, tier, g_runs)
        group_sel = dict(selection_dict(norm_sel), own_compaction=True) if own else selection_dict(norm_sel)
        if tier and tier != "base":  # the 1m tiers record their tier in the group's selection
            group_sel["depth_tier"] = tier
        groups.append({
            "suite": suite,
            "preset": preset,
            "fixture": {"file": fx_file, "sha256": sha} if (fx_file or sha) else None,
            "selection": group_sel,
            "max_tokens": cap,
            "mode_requests": len(common_ids) if common else len(mode_ids),
            "max_requests": max_req,
            "min_requests": min_req,
            "common_requests": len(common_ids) if common else None,
            "sampling_differs": len({r["sampling_cmp"] for r in rows}) > 1,
            "reference_applied": matches_ref,
            "match": match if matches_ref else None,
            "agree_key": agree_key,
            "agree_label": agree_label,
            "tie_rule": tie_rule,
            "rows": rows,
        })

    if ref_obj is not None and not any_ref_match:
        raise UserError("--reference %s does not match any loaded run's suite/fixture" % reference_path)

    groups.sort(key=lambda g: (g["suite"] or "", -len(g["rows"]), -g["max_requests"],
                               (g["fixture"] or {}).get("sha256") or ""))
    return {
        "sort": sort_key,
        "latest": bool(latest),
        "common": bool(common),
        "reference": os.path.basename(reference_path) if reference_path else None,
        "match": match if reference_path else None,
        "groups": groups,
    }


def _group_heading(group):
    """Format the section heading for a leaderboard group with suite, preset, selection, and request count."""
    suite = group["suite"] or "unknown"
    preset_part = (" (%s)" % group["preset"]) if group["preset"] else ""
    if suite in presets.CASE_SUITES:
        sel_str = "%s \u00b7 cap %d" % (suite, group["max_tokens"]) if group["max_tokens"] else suite
    else:
        sel_str = R.selection_text(group["selection"])
    if group["common_requests"] is not None:
        req_str = "%d common requests" % group["common_requests"]
    elif group["min_requests"] == group["max_requests"]:
        req_str = "%d requests" % group["max_requests"]
    else:
        req_str = "%d-%d requests" % (group["min_requests"], group["max_requests"])
    n_runs = len(group["rows"])
    return "## %s%s \u2014 %s (%s, %d %s)" % (
        suite, preset_part, sel_str, req_str, n_runs, "run" if n_runs == 1 else "runs",
    )


def _speed_cell(val, estimated, spec, floors):
    """Format a speed value as a styled ``Cell``, prefixing ``~`` when estimated or ``–`` when missing."""
    if val is None:
        return Cell(F.DASH, "dim")
    text = ("~" if estimated else "") + F.flt(val, spec)
    return Cell(text, F.speed_style(val, floors))


def _short_model_labels(rows):
    """Strip common model-name prefix across ``rows`` via ``F.short_names``."""
    return F.short_names([r["model_label"] for r in rows])


def _disambiguated_run_labels(rows):
    """Return short per-row labels for ``--by-band``, adding server/note/sampling only when models repeat."""
    short_models = _short_model_labels(rows)
    groups = {}
    for idx, (row, short_m) in enumerate(zip(rows, short_models)):
        groups.setdefault(short_m, []).append((idx, row))
    labels = [""] * len(rows)
    for model_lbl, items in groups.items():
        if len(items) == 1:
            labels[items[0][0]] = model_lbl
            continue
        fields = [k for k in ("server_label", "note", "sampling") if len({r[k] for _, r in items}) > 1]
        seen = {}
        for idx, row in items:
            parts = [row[k] for k in fields if row[k]]
            lbl = " \u00b7 ".join([model_lbl] + parts) if parts else model_lbl
            n = seen[lbl] = seen.get(lbl, 0) + 1
            if n > 1:
                lbl += " #%d" % n
            labels[idx] = lbl
    return labels


def _rank_cell(row):
    """Format rank cell as dim ``ref`` for the reference run, ``N=`` when tied, or ``N``."""
    if row["is_reference"]:
        return Cell("ref", "dim")
    return Cell("%d=" % row["rank"] if row["tied"] else str(row["rank"]), "dim" if row["tied"] else "")


def _fail_share_cell(k, n):
    """Format FAIL share ``(k, n)`` as a ``Cell`` styled ``fail`` when ``k > 0``, or dim dash when ``n == 0``."""
    if not n:
        return Cell(F.DASH, "dim")
    raw = R.share_cell(k, n)
    return Cell(raw.head, "fail" if k else "", tail=raw.tail, parts=raw.parts)


def _main_columns(group):
    """The optional-column switches of a group's main table and its header."""
    rows = group["rows"]
    has_ref = group["reference_applied"]
    show = {
        "note": any(r["note"] for r in rows),
        "same_tools": any(r["shares"]["same_tools"][1] > 0 for r in rows),
        "in_line": any(r["shares"]["in_line"][1] > 0 for r in rows),
        "edits": any(r["shares"]["edits"][1] > 0 for r in rows),
        "ref": has_ref,
        "ref_step": has_ref and group["match"] == "step",
    }
    header = ["#", "Model", "Server"]
    if show["note"]:
        header.append("Note")
    header += ["Sampling", "Reqs", "P/W/F", "FAIL %"]
    for key, col in (("same_tools", "Tools %"), ("in_line", "In line %"), ("ref_step", "Step %")):
        if show[key]:
            header.append(col)
    if has_ref:
        header += ["Targets %", "Calls %"]
    if show["edits"]:
        header.append("Edits %")
    header += ["Decode", "Prefill", "TTFT", "Cache %", "Wall", "Date"]
    return show, header


def _main_row_cells(row, short_model, show):
    """The cells of one run's row in the main table, in the order of ``_main_columns``."""
    s = row["summary"]["metrics"]
    v = row["summary"]["verdicts"]
    sh = row["shares"]
    req_text = F.num(s["requests"]) + row["req_marker"]
    if row["req_marker"] == "*":
        req_cell = Cell(req_text, "warn")
    elif row["req_marker"] == "+":
        req_cell = Cell(req_text, "dim")
    else:
        req_cell = req_text

    cells = [_rank_cell(row), Cell(short_model, "id"), row["server_label"] or Cell(F.DASH, "dim")]
    if show["note"]:
        cells.append(row["note"] or Cell(F.DASH, "dim"))
    cells += [
        row["sampling"],
        req_cell,
        "%d/%d/%d" % (v["PASS"], v["WARN"], v["FAIL"]),
        _fail_share_cell(*sh["fail"]),
    ]
    for key in ("same_tools", "in_line", "ref_step"):
        if show[key]:
            cells.append(R.share_cell(*sh[key]))
    if show["ref"]:
        cells.append(R.share_cell(*sh["ref_targets"]))
        cells.append(R.share_cell(*sh["ref_calls"]))
    if show["edits"]:
        cells.append(R.share_cell(*sh["edits"]))
    cells += [
        _speed_cell(row["decode"], row["decode_est"], ".1f", F.DECODE_TPS),
        _speed_cell(row["prefill"], row["prefill_est"], ".0f", F.PREFILL_TPS),
        F.secs(s["ttft_p50"]),
        Cell(F.pct(s["cache"]), F.cache_style(s["cache"])),
        F.secs(s["wall_s"]),
        Cell(row["date"] or F.DASH, "dim"),
    ]
    return cells


def _main_col_drops(group, header, has_req_marker, sort_key):
    """The order in which narrow terminals drop the main table's columns (the sorted-by column goes last)."""
    base_drops = [
        "Date", "Wall", "Cache %", "TTFT", "Prefill", "Edits %", "Tools %",
        "P/W/F", "Calls %", "Targets %", "Step %", "In line %",
    ]
    if not has_req_marker:
        base_drops.append("Reqs")
    base_drops.append("Decode")
    if has_req_marker:
        base_drops.append("Reqs")
    base_drops += ["Sampling", "Note", "Server"]
    agree_col = {
        "ref_step": "Step %",
        "ref_targets": "Targets %",
        "ref_calls": "Calls %",
        "in_line": "In line %",
        "same_tools": "Tools %",
    }.get(group.get("agree_key"))
    if agree_col and agree_col in base_drops:
        base_drops.remove(agree_col)
        srv_idx = base_drops.index("Server")
        base_drops.insert(srv_idx, agree_col)
    protected = _SORT_PROTECTED_COL.get(sort_key)
    col_drops = [c for c in base_drops if c in header and c != protected]
    if protected and protected in header:
        col_drops.append(protected)
    return col_drops


def _main_table(group, sort_key):
    """Build the main ``Table`` for one leaderboard group with droppable Wilson intervals and narrow-terminal fit."""
    rows = group["rows"]
    show, header = _main_columns(group)
    left = {"Model", "Server", "Note", "Sampling"}
    aligns = ["l" if col in left else "r" for col in header]
    table_rows = [_main_row_cells(row, short, show) for row, short in zip(rows, _short_model_labels(rows))]

    shrink_spec = (("Model", 28), ("Server", 15), ("Note", 8), ("Sampling", 13))
    late_spec = (("Server", 10), ("Sampling", 8), ("Note", 6), ("Model", 16))
    shrink = tuple((c, w) for c, w in shrink_spec if c in header)
    late = tuple((c, w) for c, w in late_spec if c in header)
    tail_drops = [
        (c, report.col_no_tail(table_rows, header.index(c), c))
        for c in reversed(_SHARE_COLS) if c in header
    ]
    col_drops = _main_col_drops(group, header, any(r["req_marker"] for r in rows), sort_key)
    return Table(
        header, table_rows, aligns=aligns,
        shrink=shrink, drop=tuple(tail_drops + col_drops), late=late, mid=("Model",),
    )


def _band_cell(part, metric):
    """Compute and format one context-band cell for ``--by-band --metric <metric>``."""
    if not part:
        return Cell(F.DASH, "dim")
    if metric == "decode":
        t = R.run_totals(part)
        return _speed_cell(t["decode"], t["decode_est"], ".1f", F.DECODE_TPS)
    if metric == "prefill":
        t = R.run_totals(part)
        return _speed_cell(t["prefill"], t["prefill_est"], ".0f", F.PREFILL_TPS)
    if metric == "ttft":
        return F.secs(compare.stats(part)["ttft_p50"])
    if metric in ("targets", "calls"):
        return R.share_cell(*R.bool_counts(part, R.pred_ref(metric)))
    s = compare.stats(part)
    return _fail_share_cell(s["fail"], s["requests"])


def _band_json_value(part, metric):
    """Return machine-readable JSON value for one context band under ``--by-band --metric <metric>``."""
    if not part:
        return None
    if metric == "decode":
        return R.run_totals(part)["decode"]
    if metric == "prefill":
        return R.run_totals(part)["prefill"]
    if metric == "ttft":
        return compare.stats(part)["ttft_p50"]
    if metric in ("targets", "calls"):
        return R.share_dict(*R.bool_counts(part, R.pred_ref(metric)))
    s = compare.stats(part)
    return R.share_dict(s["fail"], s["requests"]) if s["requests"] else None


def _by_band_data(group, metric, for_json=False):
    """Return ``(band_labels, [{band_label: cell_or_json_value}])`` for main-agent bands via ``R.breakdown_groups``."""
    band_order = {}
    per_row_parts = []
    for row in group["rows"]:
        by_b = {}
        for sg, label, part in R.breakdown_groups(row["res_list"]):
            if sg != "main":
                continue
            ran = [r for r in part if r.get("eval_result") != "SKIP"]
            if not ran:
                continue
            band_order.setdefault(label, R.prompt_tokens(ran[0]) // R.BAND_STEP)
            by_b[label] = ran
        per_row_parts.append(by_b)
    band_labels = sorted(band_order, key=lambda lb: band_order[lb])
    cell_fn = _band_json_value if for_json else _band_cell
    return band_labels, [{lb: cell_fn(by_b.get(lb, ()), metric) for lb in band_labels} for by_b in per_row_parts]


def _by_band_table(group, metric):
    """Build the runs-by-context-band ``Table`` for one group, or ``None`` if there are no non-SKIP results."""
    band_labels, per_row = _by_band_data(group, metric)
    if not band_labels:
        return None
    run_labels = _disambiguated_run_labels(group["rows"])
    header = ["#", "Run"] + band_labels
    aligns = ["r", "l"] + ["r"] * len(band_labels)
    rows = [
        [_rank_cell(row), Cell(lbl, "id")] + [bmap[b] for b in band_labels]
        for row, lbl, bmap in zip(group["rows"], run_labels, per_row)
    ]
    drop = []
    if metric in ("targets", "calls", "fail"):
        drop.extend((b, report.col_no_tail(rows, header.index(b), b)) for b in reversed(band_labels))
    drop.extend(reversed(band_labels))
    return Table(
        header, rows, aligns=aligns,
        shrink=(("Run", 42),), drop=tuple(drop), late=(("Run", 16),),
    )


def _group_notes(group, tbl, board):
    """Return ``Note`` blocks explaining reference, coverage, sampling, partial runs, common filter, and tie rules."""
    notes = []
    rows = group["rows"]
    short_models = _short_model_labels(rows)
    if group["reference_applied"]:
        ref_lbl = next((r["summary"]["reference"]["label"] for r in rows if r["summary"]["reference"]),
                       board["reference"])
        msg = "Reference: %s (--match %s)." % (ref_lbl, group["match"])
        if group["match"] != "step":
            non_t0 = sum(1 for r in rows if (r["header"].get("request") or {}).get("temperature") != 0)
            if non_t0:
                msg += " %d %s not sent at temperature 0." % (non_t0, "run" if non_t0 == 1 else "runs")
        notes.append(Note(msg))
        if any(r["is_reference"] for r in rows):
            notes.append(Note("ref = the reference run itself."))
        cov_by_msg = {}
        for r, sm in zip(rows, short_models):
            cov = ref.coverage_note(r["summary"]["reference"]) if r["summary"]["reference"] else None
            if cov:
                cov_by_msg.setdefault(cov, []).append(sm)
        for cov_msg, who in cov_by_msg.items():
            if len(who) == len(rows):
                notes.append(Note(cov_msg))
            else:
                notes.append(Note("%s: %s" % (", ".join(who), cov_msg)))
    if group["sampling_differs"]:
        notes.append(Note("Sampling settings differ across runs; agreement figures across sampling settings are not "
                          "comparable."))
    if any(r["req_marker"] for r in rows):
        notes.append(Note(
            "* interrupted or fewer requests than the group's %d-request set; + extra requests; "
            "rates are over what each ran (--common evens them out)." % group["mode_requests"]
        ))
    if group["common_requests"] is not None and any(r["orig_requests"] != group["common_requests"] for r in rows):
        notes.append(Note("Restricted to %d common requests across all runs in this group." % group["common_requests"]))
    if any(r["summary"]["metrics"]["skip"] > 0 for r in rows):
        notes.append(Note("SKIP requests are excluded from Reqs and rates."))
    ranked_count = sum(1 for r in rows if not r["is_reference"])
    if group["tie_rule"] and ranked_count >= 2:
        if group["tie_rule"] == "mcnemar":
            notes.append(Note(
                "Ranks: runs with exact McNemar p >= 0.05 against the first run in their tie block on FAIL %% and "
                "%s over the %d common requests are tied (=)." % (group["agree_label"], group["common_requests"] or 0)
            ))
        else:
            notes.append(Note(
                "Ranks: runs whose 95%% Wilson intervals on FAIL %% and %s overlap the first run in their tie block "
                "are tied (=)." % group["agree_label"]
            ))
    notes.append(report.wider_terminals_note(tbl))
    return notes


def leaderboard_blocks(board, by_band=False, metric="decode"):
    """Build report blocks (headings, tables, notes, optional ``--by-band`` tables) for ``board``."""
    blocks = ["# Leaderboard"]
    for group in board["groups"]:
        blocks.append(_group_heading(group))
        if group["common_requests"] == 0:
            blocks.append(Line("no common requests across all %d runs in this group" % len(group["rows"])))
            continue
        tbl = _main_table(group, board["sort"])
        blocks.append(tbl)
        blocks.extend(_group_notes(group, tbl, board))
        if by_band and not (metric in REF_BAND_METRICS and not group["reference_applied"]):
            btbl = _by_band_table(group, metric)
            if btbl is not None:
                blocks.append("### By context (main agent) \u2014 %s" % BAND_METRIC_TITLES[metric])
                blocks.append(btbl)
                blocks.append(report.wider_terminals_note(btbl))
    return blocks


def leaderboard_json(board, by_band=False, metric="decode"):
    """Build the JSON-serializable leaderboard document matching ``docs/report-json.md``."""
    groups_out = []
    for group in board["groups"]:
        include_band = by_band and not (metric in REF_BAND_METRICS and not group["reference_applied"])
        band_labels, band_rows = _by_band_data(group, metric, for_json=True) if include_band else ([], [])
        runs_out = []
        for idx, row in enumerate(group["rows"]):
            item = {
                "rank": row["rank"],
                "tied": row["tied"],
                "is_reference": row["is_reference"],
                "model_label": row["model_label"],
                "server_label": row["server_label"] or None,
                "sampling": row["sampling"],
                "partial": row["partial"],
                "req_marker": row["req_marker"] or None,
                "run": export.header_metadata(
                    row["header"],
                    state_path=row["path"],
                    interrupted=row["interrupted"],
                ),
                "summary": row["summary"],
            }
            if include_band:
                item["by_band"] = band_rows[idx]
            runs_out.append(item)
        g_obj = {
            "suite": group["suite"],
            "preset": group["preset"],
            "fixture": group["fixture"],
            "selection": group["selection"],
            "max_tokens": group["max_tokens"],
            "mode_requests": group["mode_requests"],
            "max_requests": group["max_requests"],
            "min_requests": group["min_requests"],
            "common_requests": group["common_requests"],
            "sampling_differs": group["sampling_differs"],
            "reference_applied": group["reference_applied"],
            "tie_rule": group["tie_rule"],
            "runs": runs_out,
        }
        if include_band:
            g_obj["bands"] = band_labels
        groups_out.append(g_obj)
    return {
        "format": export.FORMAT,
        "tool": utils.tool_info(),
        "leaderboard": {
            "sort": board["sort"],
            "latest": board["latest"],
            "common": board["common"],
            "reference": board["reference"],
            "match": board["match"],
            "by_band": bool(by_band),
            "metric": metric if by_band else None,
        },
        "groups": groups_out,
    }


def run_leaderboard(names, sort_key="quality", latest=False, common=False, reference_path=None, match="step",
                    by_band=False, metric="decode", mdcat=True, states_dir=None):
    """Resolve, load, rank, and emit the leaderboard in the configured report format."""
    if metric not in BAND_METRICS:
        raise UserError("invalid --metric %r (choose from %s)" % (metric, ", ".join(BAND_METRICS)))
    if metric in REF_BAND_METRICS and not reference_path:
        raise UserError("--metric %s needs --reference" % metric)
    state_paths = resolve_paths(names, states_dir=states_dir)
    board = build_leaderboard(
        state_paths,
        sort_key=sort_key,
        latest=latest,
        common=common,
        reference_path=reference_path,
        match=match,
    )
    if report.is_json():
        print(export.json_dumps(leaderboard_json(board, by_band=by_band, metric=metric)))
        return board
    blocks = leaderboard_blocks(board, by_band=by_band, metric=metric)
    compare.emit(blocks, mdcat=mdcat)
    return board
