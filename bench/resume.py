"""Resume interrupted benchmark runs."""

import argparse
import difflib
import os
import re
import shlex
import sys

from . import manifest, paths, report
from . import state as state_mod
from .cases import replay as replay_cases
from .endpoints import resolve_endpoints
from .presets import CASE_SUITES, SUITES, resolve_selection
from .utils import UserError, is_gz_twin, is_state_name, state_spellings

# --resume: every option of the parser is in exactly one class (tests/test_resume.py checks it, so a new flag cannot be
# forgotten). Keys are argparse dests.
RESUME_MATCH = {  # change what is sent or how it is graded: a given value must equal the recorded one
    "suite", "preset", "fixture", "max_context", "no_subagents", "turns", "test", "endpoint", "model", "first_model",
    "warmup_first_test", "reasoning_effort", "thinking", "temperature", "no_temperature", "seed", "device",
    "save_reasoning", "depth_warm", "own_compaction", "parallel", "parallel_streams", "cache_salt",
}
RESUME_PRESENTATION = {  # how the report looks or how the server is reached: the given value wins
    "api_key", "ca_file", "insecure", "no_prompt_progress", "run_note", "report_format", "export_cases", "html_path",
    "no_mdcat", "no_nerd_font", "icons", "server_version", "all_anomalies", "no_baseline",
    "resend_skipped",  # this invocation only: the header's argv is what a later --resume reads
}
RESUME_INCOMPATIBLE = {
    "load_state", "state_file", "no_save_state", "compare_state", "reference", "match", "noise_floor",
    "repeat", "dry_run", "list", "list_fixtures",
    "export_state", "export_output", "no_device", "no_answers",
    "leaderboard", "sort", "latest", "common", "by_band", "metric",
    "gate",
}
RESUME_OWN = {"resume", "version"}  # plus -h/--help, which exits before any of this
# Flags taking a value that are dropped from the recorded command on --resume
_STATE_FLAGS = {
    "--state", "--state-file", "--compare-state", "--reference", "--match", "--noise-floor", "--repeat",
    "--sort", "--metric",
}
_NOT_GIVEN = object()


def _tokens_without(argv, flags, bare=()):
    """argv without the given options (`--flag VALUE` and `--flag=VALUE` for `flags`, `--flag` for `bare`)."""
    out, skip = [], False
    for t in argv:
        if skip:
            skip = False
        elif t in flags:
            skip = True
        elif t.split("=", 1)[0] in flags and "=" in t or t in bare:
            pass
        else:
            out.append(t)
    return out


def given_options(parser, argv):
    """{dest: parsed value} of the options explicitly present in argv (defaults are not applied)."""
    ns = argparse.Namespace()
    for a in parser._actions:
        setattr(ns, a.dest, None if isinstance(a, argparse._AppendAction) else _NOT_GIVEN)
    parser.parse_args(argv, namespace=ns)
    appended = {a.dest for a in parser._actions if isinstance(a, argparse._AppendAction)}
    return {d: v for d, v in vars(ns).items() if v is not _NOT_GIVEN and not (d in appended and v is None)}


def _effective_temperature(ns):
    suite = resolve_selection(ns)[1]
    if ns.no_temperature:
        return None
    return ns.temperature if ns.temperature is not None else (None if suite not in CASE_SUITES else 0.0)


def canonical(ns, dest):
    """A comparable form of one result-affecting option of a parsed namespace (64k == 65536, aliases resolved)."""
    if dest in ("temperature", "no_temperature"):
        return _effective_temperature(ns)
    v = getattr(ns, dest)
    if dest in ("suite", "preset", "max_context", "no_subagents", "turns"):  # preset values laid under the explicit ones
        sel = resolve_selection(ns)
        if dest == "suite":
            return SUITES[sel[1]]
        if dest == "preset":
            return sel[0]
        v = {"max_context": sel[2], "no_subagents": sel[3], "turns": sel[4]}[dest]
        return list(v) if dest == "turns" and v else v
    if dest == "fixture":
        # compared as the file it stands for, so `--fixture conv-3` resumes a run recorded as a path
        return os.path.realpath(replay_cases.resolve_fixture_arg(v)) if v else None
    if dest == "endpoint":
        return sorted((e["base_url"] for e in resolve_endpoints(v)))
    if dest == "model":
        return sorted(m.lower() for m in v) if v else None
    if dest == "test":
        return sorted(v) if v else None
    if dest == "reasoning_effort":
        return v or None
    return (v or None) if dest == "device" else v


def _show(v):
    return "none" if v is None or v == [] else ("[%s]" % ", ".join(map(str, v)) if isinstance(v, list) else str(v))


SAMPLES_URL = "https://github.com/ghisguth/agent-replay-benchmark/tree/main/fixtures/samples"


def search_dirs(states_dir, refs_dir, samples_dir, baselines_dir):
    """The folders a state name is looked up in, in order: the states folder, ./states (runs saved by 0.1.0 when
    installed) when it differs, fixtures/refs, fixtures/samples, fixtures/baselines."""
    dirs = [states_dir]
    legacy = paths.legacy_states_dir()
    if legacy and os.path.abspath(legacy) != os.path.abspath(states_dir):
        dirs.append(legacy)
    dirs += [refs_dir, samples_dir, baselines_dir]
    return dirs


def resolve_state(path, states_dir=None, refs_dir=None, samples_dir=None, baselines_dir=None):
    """A state file given by name: as is when it exists, else looked up in the states folder, ./states (when it
    differs), fixtures/refs, fixtures/samples and then fixtures/baselines (a bare file name, or a path relative to
    any); else a unique substring (so also prefix) of one name among the *.jsonl and *.jsonl.gz files there (`x`,
    `x.jsonl` and `x.jsonl.gz` are one name; both files present: the plain one) (a symlink and its target count
    once).
    Several matches: a UserError listing them; none: a UserError that lists the folders searched and points at the
    closest names. Symlinks are followed."""
    if os.path.exists(path):
        return path
    if states_dir is None:
        states_dir = paths.default_states_dir()
    if refs_dir is None:
        refs_dir = paths.REFS_DIR
    if samples_dir is None:
        samples_dir = paths.SAMPLES_DIR
    if baselines_dir is None:
        baselines_dir = paths.BASELINES_DIR
    dirs = search_dirs(states_dir, refs_dir, samples_dir, baselines_dir)
    for d in dirs:
        for cand in state_spellings(os.path.join(d, path)):
            if os.path.isfile(cand):
                return cand
    typed = next((c for c in state_spellings(path) if os.path.isfile(c)), None)
    if typed:   # a path as it was typed before the run was gzipped (fixtures/refs/x.jsonl for x.jsonl.gz)
        return typed
    found = {}  # realpath -> path, in search order
    for d in dirs:
        names = sorted(os.listdir(d)) if os.path.isdir(d) else []
        for n in names:
            full = os.path.join(d, n)
            if is_state_name(n) and path in n and not is_gz_twin(d, n) and os.path.isfile(full):
                found.setdefault(os.path.realpath(full), full)
    if len(found) == 1:
        return next(iter(found.values()))
    if found:
        raise UserError("state name %r is ambiguous, it matches:\n  %s" % (path, "\n  ".join(
            os.path.relpath(p, paths.ROOT) if p.startswith(paths.ROOT + os.sep) else paths.tilde(p) for p in found.values())))
    raise state_not_found(path, dirs)


def state_not_found(name, dirs):
    """Return a ``UserError`` naming ``name``, closest state filenames in ``dirs``, and searched folders."""
    names = sorted({n for d in dirs if os.path.isdir(d) for n in os.listdir(d)})
    near = suggest_names(os.path.basename(name), names)
    hint = " (did you mean %s?)" % " or ".join(near) if near else ""
    searched = ", ".join(report.rel_path(d) for d in dirs)
    where = "" if paths.is_checkout() else "; a sample missing here may be in the git checkout only: %s" % SAMPLES_URL
    return UserError("state file not found: %s%s (searched: %s%s)" % (name, hint, searched, where))


def _tokens(text):
    return [t for t in re.split(r"[^a-z0-9]+", text.lower()) if t]


def suggest_names(query, names, n=3):
    """The closest file names to a misspelled state name: the share of the query's words (split at - _ . and spaces)
    that appear, possibly misspelled, among a name's words; whole-name similarity breaks ties and catches the rest."""
    q = _tokens(query)
    scored = []
    for name in names:
        words = _tokens(name)
        hits = sum(1 for t in q if any(t == w or difflib.SequenceMatcher(None, t, w).ratio() >= 0.8 for w in words))
        share = hits / len(q) if q else 0.0
        whole = difflib.SequenceMatcher(None, query.lower(), name.lower()).ratio()
        if share >= 0.6 or whole >= 0.5:
            scored.append((-share, -whole, name))
    return [name for _, _, name in sorted(scored)[:n]]


def _print_manifest_hint(state_path, run_name):
    """When a single-model state belongs to a multi-model manifest, print a one-line hint to stderr."""
    mf_path = os.path.join(os.path.dirname(os.path.abspath(state_path)), run_name)
    shown = report.rel_path(mf_path) if os.path.isfile(mf_path) else run_name
    n = None
    if os.path.isfile(mf_path):
        try:
            n = len({manifest.entry_group(t) for t in manifest.load_manifest(mf_path)["targets"]})
        except UserError:
            n = None
    prefix = "part of a %d-model run" % n if n else "part of a multi-model run"
    print("%s: --resume %s continues all of it" % (prefix, shlex.quote(shown)), file=sys.stderr)


def apply_resume(parser, args, argv, resolve_state=resolve_state):
    """--resume FILE: the namespace to run (the recorded command with the given presentation options laid over it)
    and the state path (or run manifest path). A UserError when an incompatible option is given or a result-affecting
    one differs."""
    given = given_options(parser, sys.argv[1:] if argv is None else argv)
    flag = lambda d: next(a.option_strings[0] for a in parser._actions if a.dest == d)
    bad = sorted(flag(d) for d in given if d in RESUME_INCOMPATIBLE)
    if bad:
        raise UserError("--resume cannot be combined with %s" % ", ".join(bad))
    path = resolve_state(args.resume)
    state_mod.refuse_gzipped(path)  # before the recorded endpoint is probed
    if manifest.is_manifest(path):
        header = manifest.load_manifest(path)
    else:
        header, _, _ = state_mod.load_resume(path)
        if header.get("run"):
            _print_manifest_hint(path, header["run"])
    recorded_argv = header.get("argv")
    if recorded_argv is None:
        raise UserError("%s records no command line (its header has no argv); give the options and start a new run" % path)
    recorded_argv = _tokens_without(recorded_argv, _STATE_FLAGS, bare={"--no-save-state"})
    rec = parser.parse_args(recorded_argv)
    if header.get("repeat") and (header.get("request") or {}).get("seed") is not None:
        rec.seed = header["request"]["seed"]
    # Compare what was given with the recorded run, option by option.
    merged = argparse.Namespace(**vars(rec))
    for d, v in given.items():
        if d in RESUME_MATCH or d in RESUME_PRESENTATION:
            setattr(merged, d, v)
    seen, diffs = set(), []
    for d in sorted(d for d in given if d in RESUME_MATCH):
        key = "temperature" if d in ("temperature", "no_temperature") else d
        if key in seen:
            continue
        seen.add(key)
        before, now = canonical(rec, d), canonical(merged, d)
        if before != now:
            names = [flag(x) for x in sorted(given) if x in RESUME_MATCH and
                     ("temperature" if x in ("temperature", "no_temperature") else x) == key]
            diffs.append("%s: recorded %s, given %s" % (" / ".join(names), _show(before), _show(now)))
    if diffs:
        raise UserError("--resume: options differ from the recorded run in %s:\n  %s\n(start a new run to change them)"
                        % (path, "\n  ".join(diffs)))
    if merged.resend_skipped and merged.own_compaction:
        raise UserError("--resend-skipped does not work with --own-compaction: a SKIP compaction is final")
    for d in ("state_file", "no_save_state", "compare_state", "load_state", "resume", "reference", "match",
              "noise_floor", "repeat"):
        setattr(merged, d, None if d != "no_save_state" else False)
    given_tokens = _tokens_without(sys.argv[1:] if argv is None else argv, {"--resume"})
    shown = state_mod.sanitize_argv(recorded_argv + given_tokens)  # never echo an API key
    prog = os.path.basename(sys.argv[0] or "")
    prog = "replay-bench" if not prog or prog.endswith(".py") else prog
    print("resuming with: %s " % prog + " ".join(shlex.quote(t) for t in shown),
          file=sys.stderr)
    return merged, path
