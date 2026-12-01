"""State display, per-model finishing, final run reporting, and resume hints."""

import os
import shlex

from . import compare, export, html_report, manifest, noise, perf, report, token_baseline
from . import gate as gate_mod
from . import reference as reference_mod
from . import results as R
from . import state as state_mod
from .baseline import Comparison, check_baseline, fixture_name, load_baseline
from .outputs import output
from .state import load_state
from .utils import CASE_SUITES_TEXT, UserError, add_new, is_case_suite


def finish_target(out, target, ordered_targets, raw_results, base_run, has_stats, mdcat, interrupted=None,
                   rules=None, no_baseline=False):
    """A model's tables once its cases are done. Its baseline is the `--compare-state` run (`base_run`, a
    BaselineRun) if there is one, else, in a run of several models, the first model (unless this is it).

    With `rules` and a run that finished, the gate rules are evaluated for this model and the block returned for
    `print_gate_blocks` to show at the end: `(label, lines, failed)`, or None when nothing was evaluated.

    A case-suite run also gets its token view (token_baseline): against the `--compare-state` run, else against the
    shipped baseline of its model family unless `no_baseline`. It is kept on the target, so the HTML report and the
    JSON output see it too."""
    results = raw_results.get(target["key"], {})
    target["token_view"] = token_baseline.view(results, target.get("header"),
                                               token_baseline.resolve(target, base_run, no_baseline))
    entries = compare.entries_from_run(ordered_targets, raw_results)
    i = ordered_targets.index(target)
    if base_run is not None:
        base_e = compare.baseline_entry(base_run)
    elif target.get("repeat"):
        base_e = None  # repeat passes compare at the end in the repeat summary, not pass-by-pass deltas
    else:
        base_e = entries[0] if i and entries[0]["results"] else None
    comparison = Comparison(entries[i], base_e) if base_e else None
    gate = None
    if rules and not interrupted:
        lines, failed = gate_mod.evaluate(rules, entries[i]["results"], comparison, target["token_view"])
        gate = (entries[i]["label"], lines, failed)
    out.target_done(target, entries[i], comparison, has_stats, mdcat, interrupted)
    return gate


def print_gate_blocks(blocks):
    """The gate blocks at the end of a run, after the model's tables and the run's final output (stdout in tui,
    stderr in the document formats): one per model, headed by its label when the run had several. `blocks`: the
    `(label, lines, failed)` of `finish_target`. Returns whether any rule failed."""
    failed = False
    for label, lines, f in blocks:
        failed = failed or f
        report.info("\n" + "\n".join([label] + lines if len(blocks) > 1 else lines))
    return failed


def resume_hint(state_paths, argv0, total=None, manifest_path=None):
    """The last lines of an interrupted run that saved state: how to continue each file (or the run manifest when
    several models ran). Empty string when there is nothing to resume."""
    script = argv0 if argv0 else "replay_bench.py"
    cwd = os.getcwd()
    launcher = "python3 " + shlex.quote(script) if script.endswith(".py") else shlex.quote(script)
    if manifest_path:
        try:
            mf = manifest.load_manifest(manifest_path)
        except UserError:
            mf = None
        shown = (os.path.relpath(manifest_path) if os.path.abspath(manifest_path).startswith(cwd + os.sep)
                 else os.path.abspath(manifest_path))
        if mf is not None:
            done = sum(1 for t in mf["targets"] if t.get("status") == "done")
            unit = "passes" if any(t.get("repeat") for t in mf["targets"]) else "models"
            count = "%d of %d %s done" % (done, len(mf["targets"]), unit)
        else:
            count = "multi-model run"
        return "interrupted: %s. To continue:\n    %s --resume %s" % (count, launcher, shlex.quote(shown))
    lines = []
    for path in dict.fromkeys(state_paths):
        try:
            blocks = state_mod.read_blocks(path)
        except Exception:
            continue
        shown = os.path.relpath(path) if os.path.abspath(path).startswith(cwd + os.sep) else os.path.abspath(path)
        if len(blocks) != 1:
            lines.append("interrupted: %s holds %d models; --resume takes single-model state files, so it cannot "
                         "be resumed (run each model into its own file)" % (shown, len(blocks)))
            continue
        done = sum(1 for m in blocks[0]["results"].values() if not m.get("error"))
        count = "%d of %d cases done" % (done, total) if total else "%d cases done" % done
        lines.append("interrupted: %s. To continue:\n    %s --resume %s" % (count, launcher, shlex.quote(shown)))
    return "\n".join(lines)


def print_final(out, ordered_targets, raw_results, base_runs, mdcat, state_paths, interrupted,
                export_cases_path=None, html_path=None):
    """End of a run: the comparison of the models (several), the two perf tables (the --compare-state baselines join them
    as runs, first, so the deltas are against them), repeat summary across passes when `--repeat N >= 2`, then the done
    line. `base_runs`: {target key: BaselineRun}."""
    entries = compare.entries_from_run(ordered_targets, raw_results)
    saved, seen_base = [], set()
    for t in ordered_targets:
        if t["key"] not in base_runs:
            continue
        br = base_runs[t["key"]]
        bh = br.header or {}
        bkey = (br.path, bh.get("backend"), bh.get("model"))
        if bkey not in seen_base:
            seen_base.add(bkey)
            saved.append(compare.baseline_entry(br, name=t["name"] + " (baseline)"))
    repeat_groups = {}
    for t in ordered_targets:
        if t.get("repeat"):
            repeat_groups.setdefault((t["backend"], t["name"]), []).append(t)
    single_model_repeat = bool(repeat_groups) and len({(t["backend"], t["name"]) for t in ordered_targets}) == 1
    if not (report.is_json() or report.is_html()):
        if not single_model_repeat:
            compare.print_summary(entries, mdcat)
        compare.print_perf(saved + entries, mdcat)
        for (_, model), group_targets in repeat_groups.items():
            if len(group_targets) < 2:
                continue
            pass_runs = [noise.run_from_target(t, raw_results.get(t["key"], {}), path=t.get("state_path") or "")
                         for t in group_targets]
            lbl = None if len(repeat_groups) == 1 else state_mod.model_label(model, group_targets[0].get("model_info"))
            compare.emit(noise.repeat_summary_blocks(pass_runs, model_label=lbl), mdcat)
    if export_cases_path:
        export.export_cases_csv(export_cases_path, ordered_targets, raw_results)
    if html_path:
        runs = []
        for i, (t, entry) in enumerate(zip(ordered_targets, entries)):
            br = base_runs.get(t["key"])
            if br is not None:
                base_e = compare.baseline_entry(br)
            elif i and entries[0]["results"] and not t.get("repeat"):
                base_e = entries[0]
            else:
                base_e = None
            cmp_obj = Comparison(entry, base_e) if base_e else None
            runs.append(export.run_data(t, entry, comparison=cmp_obj, base_run=br, interrupted=bool(interrupted)))
        html_report.write_html(html_path, export.report_document(runs))
    out.done(state_paths, mdcat, interrupted,
             shows_delta=bool(saved) or (len(entries) > 1 and not single_model_repeat),
             spec=perf.has_spec(saved + entries), est=perf.has_new_estimate(saved + entries))


def _narrow_and_check(load_state_path, raw_results, targets, target_test_ids, baseline):
    """Narrow each block to the --test ids (case suites only) and check the baseline matches its suite."""
    for t in targets:
        h = t.get("header") or {}
        if target_test_ids:
            if not is_case_suite(h.get("suite")):
                raise UserError("--test selects %s cases; %s is a %s state (use --turns with a replay)"
                                % (CASE_SUITES_TEXT, load_state_path, h.get("suite") or "replay"))
            missing = [i for i in target_test_ids if i not in raw_results[t["key"]]]
            if missing:
                raise UserError("test ID(s) not found in %s: %s" % (load_state_path, ", ".join(missing)))
            raw_results[t["key"]] = {i: raw_results[t["key"]][i] for i in target_test_ids}
        if baseline:
            check_baseline(baseline, h.get("suite"), (h.get("fixture") or {}).get("sha256"),
                           name=fixture_name(h))


def warn_judging(warnings, warned_floor):
    """Print the warnings of reference_mod.judging_warnings; the noise floor's config warning once per distinct text."""
    for w in warnings:
        if not w.startswith(noise.CONFIG_WARNING_PREFIX) or add_new(warned_floor, w):
            report.warn(w)


def _judge_by_reference(reference_path, noise_floor_path, raw_results, targets, match, warned_floor,
                        load_state_path):
    """--reference: judge every block against the reference run. Returns (reference, noise floor or None)."""
    h = targets[0].get("header") or {} if targets else {}
    suite = h.get("suite")
    sha = (h.get("fixture") or {}).get("sha256")
    reference = reference_mod.load_reference(reference_path, suite, sha, match,
                                             name=fixture_name(h),
                                             vocab=state_mod.fixture_vocab(h, load_state_path))
    floor = None
    if noise_floor_path:
        floor = noise.load_floor(noise_floor_path, suite=suite, sha=sha, own=state_mod.own_compaction_flag(h))
    for t in targets:
        th = t.get("header") or {}
        reference_mod.check_answers(th, load_state_path or reference_mod.run_label(th))
        t["noise_floor"] = floor
        ref_run = reference.run_for(t["backend"], t["name"])
        raw_results[t["key"]] = reference.judge_all(raw_results[t["key"]], t["backend"], t["name"])
        run_name = None if len(targets) == 1 else reference_mod.run_label(th)
        t["warnings"] = reference_mod.judging_warnings(ref_run, th, match, floor, run_name=run_name)
        warn_judging(t["warnings"], warned_floor)
    return reference, floor


def _judge_baseline(base_run, reference, floor, match, warned_floor):
    """Judge the --compare-state baseline against the same reference run."""
    bh = base_run.header
    reference_mod.check_answers(bh, base_run.path or reference_mod.baseline_name(base_run))
    base_ref = reference.run_for(bh.get("backend"), bh.get("model"))
    base_run.results = reference.judge_all(base_run.results, bh.get("backend"), bh.get("model"))
    base_name = reference_mod.baseline_name(base_run)
    base_run.warnings = reference_mod.judging_warnings(base_ref, bh, match, floor, run_name=base_name)
    warn_judging(base_run.warnings, warned_floor)


def display_state(load_state_path, target_test_ids=None, compare_state_path=None, mdcat=True, reference_path=None,
                  match="step", noise_floor_path=None, export_cases_path=None, rules=None, html_path=None,
                  no_baseline=False):
    """Show a saved run again (no server): each model block of the file as a finished run, compared case by case with
    the --compare-state file when given (`no_baseline`: no shipped baseline for the token view). `target_test_ids`
    narrows a case-suite state (smoke, sanity, toolcall) to those cases. With `reference_path` (--reference) the run
    and its baseline are both judged against that run by `match`."""
    if noise_floor_path and not reference_path:
        raise UserError("--noise-floor needs --reference")
    raw_results, targets = load_state(load_state_path)
    baseline = load_baseline(compare_state_path) if compare_state_path else None
    _narrow_and_check(load_state_path, raw_results, targets, target_test_ids, baseline)
    reference = None
    floor = None
    warned_floor = set()
    if reference_path:
        reference, floor = _judge_by_reference(reference_path, noise_floor_path, raw_results, targets, match,
                                               warned_floor, load_state_path)
    out = output()
    ids = sorted({i for results in raw_results.values() for i in results})
    gate_blocks = []
    infos = [R.run_info("smoke", t) for t in targets]
    out.begin(infos, targets, len(ids), mdcat)
    base_runs = {}
    for target, info in zip(targets, infos):
        key = target["key"]
        results = raw_results[key]
        has_stats = any((r.get("prompt_tokens") or 0) > 0 for r in results.values())
        shown = list(results.values())  # the run's order (a sanity state is not alphabetical)
        base_run = baseline.run_for(target, info) if baseline else None
        if base_run:
            if reference:
                _judge_baseline(base_run, reference, floor, match, warned_floor)
            base_runs[key] = base_run
        out.target_start(target, has_stats, shown, base_run)
        for metrics in shown:
            out.case_done(target, metrics, has_stats)
        end = target.get("end") or {}
        block = finish_target(out, target, targets, raw_results, base_run, has_stats, mdcat, rules=rules,
                              no_baseline=no_baseline,
                              interrupted=(end.get("reason") or "interrupted") if end.get("interrupted") else None)
        if block:
            gate_blocks.append(block)
    print_final(out, targets, raw_results, base_runs, mdcat, [], None, export_cases_path=export_cases_path,
                html_path=html_path)
    interrupted = any((t.get("end") or {}).get("interrupted") for t in targets)
    return print_gate_blocks([] if interrupted else gate_blocks)
