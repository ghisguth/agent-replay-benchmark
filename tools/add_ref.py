"""Add runs to the reference set (or, with --sample, to the shipped samples, or with --baseline to the shipped
baselines): scrub host names, scan for personal data, copy to fixtures/refs, rebuild checks.

Usage: add_ref.py [--sample | --baseline] [--dry-run] [--force] [--hosts FILE] [--fixture NAME|FILE] STATE ...
  STATE ...   state files (JSONL, from states/)
  --sample    a sample, not a reference: the same scrub and scan, the copy goes to fixtures/samples/ and the checks are
              not rebuilt (samples are never graded against or used for grading); same states/ symlink convention
  --baseline  a baseline, not a reference: the same as --sample into fixtures/baselines/ (the yardstick of the token
              view of a case-suite run); only a run of a case suite is added
  --fixture   rebuild the sidecar of this fixture instead of the one the added runs were made on

Per file: host names (the header's endpoint, backend and argv URLs other than localhost, plus any NAME.local / .lan /
.home / .localdomain token) are replaced everywhere, with or without a trailing dot, by a placeholder. The alias table
(host -> placeholder) is read from sources/hosts.json (gitignored: host names are personal data and are never
committed); without it a placeholder is host-<first 8 hex of sha1(host)>. With a table, a new host gets host-<n>, the
next free number, and is added to it. The scrubbed text is scanned with tools/pii_patterns.py; only ALLOWED hits pass,
anything else is printed and the file is not added (exit 1). A run whose header records --own-compaction is not added
either, --force or not: after its compaction it continues on a summary that run wrote, so the requests past it are not
comparable with the fixture's recorded steps and such a run is never a reference. Then the file is copied to
fixtures/refs/ (refused when it is already there, unless --force) and the checks sidecar of its fixture is rebuilt
(tools/build_checks.py): the fixture
the added runs record in their header, found by that name, so a second fixture gets its own sidecar. --dry-run stops
after the scan and prints what would be replaced.

Afterwards a regular source file under states/ is replaced by a relative symlink (named `x.jsonl.gz`) to its
fixtures/refs (or samples) copy and the
original is moved to states/review/refs-originals/ (not with --dry-run, for a symlink, or for a file outside states/).
"""
import argparse
import gzip
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
import build_checks  # noqa: E402

from bench import scrub as scrub_mod  # noqa: E402 the repo root is put on sys.path above
from bench import state, utils  # noqa: E402 the repo root is put on sys.path above
from bench.cases import replay  # noqa: E402 the repo root is put on sys.path above
from bench.scrub import (  # noqa: E402,F401 the repo root is put on sys.path above
    LOCAL_HOSTS,
    LOCAL_NAME_RX,
    PLACEHOLDER_RX,
    assign,
    collect_hosts,
    header_hosts,
    scrub,
)

REFS_DIR = os.path.join(ROOT, "fixtures", "refs")
SAMPLES_DIR = os.path.join(ROOT, "fixtures", "samples")
BASELINES_DIR = os.path.join(ROOT, "fixtures", "baselines")
STATES_DIR = os.path.join(ROOT, "states")
HOSTS_FILE = os.path.join(ROOT, "sources", "hosts.json")

# Allowed scan hits, by pattern name: a predicate on the matched value.
FOOD_WORDS = {"jambalaya", "sambal", "sambal-olek"}  # recipe words of conv-3; "mba" in them reads as a MacBook Air host
ALLOWED = {
    "secret:hex40+": lambda v: True,  # the fixture sha256, build ids
    "id:home path": lambda v: v == "/Users/standard.analyst",  # the fixture's redacted home
    "id:hostname": lambda v: bool(PLACEHOLDER_RX.match(v)) or v.lower() == "macbook" or v.lower() in FOOD_WORDS,
}


def load_aliases(path):
    """(alias table or None when the file is missing)."""
    try:
        with open(path, encoding="utf-8") as f:
            return {k.lower(): v for k, v in json.load(f).items()}
    except FileNotFoundError:
        return None


def save_aliases(path, aliases):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(aliases, f, indent=2, sort_keys=True)
        f.write("\n")


def blocked_hits(text):
    """[(pattern name, value, count)] of scan hits that are not allowed."""
    _, examples = scrub_mod.scan_text(text, scrub_mod.patterns())
    out = []
    for name, values in examples.items():
        ok = ALLOWED.get(name)
        out += [(name, v, n) for v, n in values.items() if not (ok and ok(v))]
    return out


def accepted_of(checks_path):
    try:
        with open(checks_path, encoding="utf-8") as f:
            return json.load(f).get("accepted") or {}
    except (FileNotFoundError, ValueError):
        return {}


def header_fixture_path(text):
    """The fixture file a state's header says it ran on, found by its recorded name (`state.find_fixture`: the
    shipped folder first), or None: a run of no fixture, or of one that is not to be found here."""
    try:
        header = json.loads(text.split("\n", 1)[0])
    except ValueError:
        return None
    fx = header.get("fixture")
    if not isinstance(fx, dict) or not fx.get("file"):
        return None
    return state.find_fixture(fx["file"])


def ref_paths_after(refs_dir, dests):
    """The state files (`.jsonl` or `.jsonl.gz`) in `refs_dir` that are still there once `dests` are written: what is
    added now, plus the ones a plan does not replace (a file counts as replaced by a plan of the same name, plain or
    gzipped). The folder need not exist yet (`--sample` into a fresh one, a first run ever)."""
    replaced = {utils.state_stem(os.path.basename(d)) for d in dests}
    kept = [p for p in utils.state_files(refs_dir) if utils.state_stem(os.path.basename(p)) not in replaced]
    return sorted(kept + sorted(d for d in dests if utils.is_state_name(d)))


def known_refs(ref_paths, plans):
    """[(path, header, blocks)] of the runs in `ref_paths` (from `ref_paths_after`), read the way
    `tools/build_checks.py` reads them, with the pending ones (a plan's own destination, not on disk yet) taken from
    the text they will be written with instead. The same files the rebuild is asked to use after the copy, so the
    count before the copy and the one build_checks makes after it cannot disagree."""
    pending = {dest: text for dest, text, _ in plans}
    out = build_checks.read_refs([p for p in ref_paths if p not in pending])
    for path in ref_paths:
        text = pending.get(path)
        if text is None:
            continue
        try:
            header = json.loads(text.split("\n", 1)[0])
        except ValueError:
            header = {}
        out.append((path, header if isinstance(header, dict) else {}, []))
    return out


def fixtures_of_runs(plans, fixture_arg):
    """(fixtures, None): the fixtures the sidecars to rebuild stand for - `fixture_arg` when the command line names
    one, else the fixture each added run was made on (several of them: several sidecars). (None, message) when that
    is not to be known."""
    if fixture_arg:
        fixture = replay.resolve_fixture_arg(fixture_arg)
        if not os.path.isfile(fixture):
            return None, "fixture file not found: %s" % fixture
        return [fixture], None
    out = []
    for _, text, src in plans:
        fixture = header_fixture_path(text)
        if fixture is None:
            return None, ("%s records no fixture that can be found, so it is not to be known which checks to "
                          "rebuild (pass --fixture NAME|FILE)" % os.path.basename(src))
        if fixture not in out:
            out.append(fixture)
    return out, None


def link_source(src, dest, states_dir):
    """Replace the regular file src (under states_dir) by a relative symlink to dest, named like dest (`x.jsonl.gz`:
    a link read as `x.jsonl` would be taken for plain text); the original goes to states_dir/review/refs-originals/.
    Returns the new location of the original, or None when src is skipped."""
    real_states = os.path.realpath(states_dir)
    if os.path.islink(src) or not os.path.isfile(src) or os.path.dirname(os.path.realpath(src)) != real_states:
        return None
    keep_dir = os.path.join(states_dir, "review", "refs-originals")
    os.makedirs(keep_dir, exist_ok=True)
    kept = os.path.join(keep_dir, os.path.basename(src))
    os.replace(src, kept)
    link = os.path.join(os.path.dirname(os.path.abspath(src)), os.path.basename(dest))
    os.symlink(os.path.relpath(dest, os.path.dirname(link)), link)
    return kept


def _header_dict(text):
    """First JSONL line of `text` parsed as a dict, else None."""
    try:
        header = json.loads(text.split("\n", 1)[0])
    except ValueError:
        return None
    return header if isinstance(header, dict) else None


def own_compaction_run(text):
    """True when a state file's header records an `--own-compaction` run (`bench.state.own_compaction_flag` on the
    first JSONL line alone): the requests after its compaction ran on a summary that run wrote, so they are not
    comparable with the fixture's recorded steps and the run is never a reference. Never raises: a file whose first
    line is not a JSON object is not such a run."""
    return state.own_compaction_flag(_header_dict(text))


def parallel_run(text):
    """True when a state file's header records a `--parallel` load run."""
    return bool(state.parallel_info(_header_dict(text)))


def has_stored_reasoning(text):
    """True when any JSONL record in `text` marks `request.save_reasoning` or stores a `reasoning` field."""
    for ln in text.splitlines():
        if not ln.strip():
            continue
        try:
            rec = json.loads(ln)
        except ValueError:
            continue
        if not isinstance(rec, dict):
            continue
        if rec.get("type") == "run" and (rec.get("request") or {}).get("save_reasoning"):
            return True
        if rec.get("type") == "result" and "reasoning" in rec:
            return True
    return False


def parse_args(argv):
    ap = argparse.ArgumentParser(description="Add runs to the reference set (fixtures/refs) or, with --sample, to fixtures/samples.")
    ap.add_argument("states", nargs="+", help="state files")
    ap.add_argument("--dry-run", action="store_true", help="scrub and scan only; print what would be replaced")
    ap.add_argument("--force", action="store_true", help="overwrite a file already in the target directory")
    ap.add_argument("--hosts", default=HOSTS_FILE, help="host alias table (default: sources/hosts.json, gitignored)")
    ap.add_argument("--sample", action="store_true",
                    help="add to fixtures/samples/ instead of fixtures/refs/; the checks are not rebuilt")
    ap.add_argument("--baseline", action="store_true",
                    help="add to fixtures/baselines/ (case-suite runs only); the checks are not rebuilt")
    ap.add_argument("--allow-reasoning", action="store_true",
                    help="allow state files that contain stored reasoning text (still PII-scanned)")
    ap.add_argument("--refs-dir", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--states-dir", default=STATES_DIR, help=argparse.SUPPRESS)
    ap.add_argument("--fixture", metavar="NAME|FILE",
                    help="rebuild the checks sidecar of this fixture; default: the fixture the added runs were made on")
    ap.add_argument("--checks", help="sidecar to rebuild (default: next to the fixture)")
    args = ap.parse_args(argv)
    if args.sample and args.baseline:
        ap.error("--sample and --baseline are exclusive")
    args.copy_only = args.sample or args.baseline   # a sample or a baseline is never graded against: no sidecar
    if args.refs_dir is None:   # --refs-dir names the target directory, whichever kind it is
        args.refs_dir = SAMPLES_DIR if args.sample else BASELINES_DIR if args.baseline else REFS_DIR
    return args


def header_passes_api_key(text):
    """True when the run header's recorded command line passes --api-key, in any spelling."""
    try:
        argv_in_header = json.loads(text.split("\n", 1)[0]).get("argv") or []
    except ValueError:
        argv_in_header = []
    return any(isinstance(a, str) and state.api_key_spelling(a) for a in argv_in_header)


def plan_run(args, path, aliases):
    """((destination, scrubbed text, source path), 0) for one state file, or (None, exit code) when it is blocked."""
    text = state.read_state_text(path)
    if own_compaction_run(text):      # asked before anything else is done with the file: no scrub, no copy, no link
        print("%s: BLOCKED own compaction: an --own-compaction run continues after its compaction on a summary "
              "that run wrote, which no other run has, so the requests past it are not comparable with the "
              "fixture's recorded steps and such a run is not a reference" % os.path.basename(path),
              file=sys.stderr)
        print("not added: %s" % path, file=sys.stderr)
        return None, 1
    if args.baseline and not utils.is_case_suite(_header_dict(text).get("suite")):
        print("%s: BLOCKED not a case-suite run: a baseline is a canary, math or reasoning run, never a replay"
              % os.path.basename(path), file=sys.stderr)
        print("not added: %s" % path, file=sys.stderr)
        return None, 1
    if parallel_run(text) and not args.copy_only:
        print("%s: BLOCKED parallel run: load-mode runs are excluded from references (pass --sample to add to "
              "fixtures/samples/)" % os.path.basename(path), file=sys.stderr)
        print("not added: %s" % path, file=sys.stderr)
        return None, 1
    text, found = scrub(text, aliases)
    if found:
        for host, ph in sorted(found.items()):
            print("%s: %s -> %s" % (os.path.basename(path), host, ph))
    else:
        print("%s: no host names to replace" % os.path.basename(path))
    if header_passes_api_key(text):
        print("%s: BLOCKED header argv contains --api-key (remove the key from the header first)"
              % os.path.basename(path), file=sys.stderr)
        print("not added: %s" % path, file=sys.stderr)
        return None, 1
    if has_stored_reasoning(text) and not args.allow_reasoning:
        print("%s: BLOCKED state contains stored reasoning (pass --allow-reasoning to add anyway)"
              % os.path.basename(path), file=sys.stderr)
        print("not added: %s" % path, file=sys.stderr)
        return None, 1
    bad = blocked_hits(text)
    if bad:
        for name, v, n in bad:
            print("%s: BLOCKED %s %r x%d" % (os.path.basename(path), name, v, n), file=sys.stderr)
        print("not added: %s" % path, file=sys.stderr)
        return None, 1
    dest = os.path.join(args.refs_dir, utils.state_stem(os.path.basename(path)) + utils.STATE_GZ)
    twins = [d for d in (dest, dest[:-len(".gz")]) if os.path.exists(d)]
    if not args.dry_run and twins and not args.force:
        print("%s already exists (use --force to overwrite)" % twins[0], file=sys.stderr)
        return None, 1
    return (dest, text, path), 0


def plan_rebuilds(args, plans):
    """([(fixture, sidecar)], reference paths, exit code or None): which sidecars to rebuild, one per fixture the
    added runs were made on (their header says), unless --fixture names it. A sample is never graded against, so
    its checks are not rebuilt. The exit code is set when the add is blocked."""
    if args.copy_only:
        return [], None, None
    fixtures, problem = fixtures_of_runs(plans, args.fixture)
    if problem:
        print("BLOCKED %s" % problem, file=sys.stderr)
        print("not added: %s" % " ".join(args.states), file=sys.stderr)
        return None, None, 1
    if len(fixtures) > 1 and args.checks:
        print("BLOCKED --checks names one sidecar, but the added runs are on %d fixtures "
              "(%s): rebuild them one fixture at a time, or pass --checks with --fixture"
              % (len(fixtures), ", ".join(replay.fixture_stem(f) for f in fixtures)), file=sys.stderr)
        print("not added: %s" % " ".join(args.states), file=sys.stderr)
        return None, None, 1
    rebuilds = [(fixture, args.checks or replay.checks_path(fixture)) for fixture in fixtures]

    # A fixture's sidecar is rebuilt from at least two reference runs of its own (tools/build_checks.py); asked
    # here, before anything is written, because adding the first reference run of a new fixture is the ordinary
    # case: refusing after the copy leaves the run in fixtures/refs/ with its source never symlinked, and the
    # next try answers "already exists".
    ref_paths = ref_paths_after(args.refs_dir, [dest for dest, _, _ in plans])
    try:
        known = known_refs(ref_paths, plans)
    except ValueError as e:  # a reference run already in the folder cannot be read
        print("BLOCKED %s" % e, file=sys.stderr)
        print("not added: %s" % " ".join(args.states), file=sys.stderr)
        return None, None, 2
    for fixture in fixtures:
        shortfall = build_checks.refs_of_fixture(fixture, known)[1]
        if shortfall:
            print("BLOCKED %s" % shortfall, file=sys.stderr)
            print("not added: %s" % " ".join(args.states), file=sys.stderr)
            return None, None, 2
    return rebuilds, ref_paths, None


def write_gzip(dest, text):
    """Write `text` to `dest` gzipped, the same bytes every time (no file name or time in the gzip header), so a
    reference run added twice is one file for git. An older plain copy of the same run is removed: the pair would be
    one name twice."""
    with open(dest, "wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=9, mtime=0) as f:
            f.write(text.encode("utf-8"))
    plain = dest[:-len(".gz")]
    if os.path.isfile(plain):
        os.unlink(plain)


def write_plans(args, plans, aliases):
    """Copy the scrubbed runs into the target directory and save the host alias table."""
    os.makedirs(args.refs_dir, exist_ok=True)
    for dest, text, _ in plans:
        write_gzip(dest, text)
        try:
            note = json.loads(text.split("\n", 1)[0]).get("note")  # the run note stays in the header, as written
        except ValueError:
            note = None
        print("added %s%s" % (dest, " (note: %s)" % note if note else ""))
    if aliases is not None:
        save_aliases(args.hosts, aliases)


def rebuild_checks(rebuilds, ref_paths):
    """Rebuild the sidecars; the exit code of the rebuilds."""
    rc = 0
    for fixture, checks_path in rebuilds:
        before = accepted_of(checks_path)
        rc = build_checks.main(["--fixture", fixture, "--checks", checks_path] + ref_paths) or rc
        after = accepted_of(checks_path)
        changed = sum(1 for k in set(before) | set(after) if before.get(k) != after.get(k))
        print("%d accepted entries changed (of %d)%s"
              % (changed, len(after), " for %s" % checks_path if len(rebuilds) > 1 else ""))
    return rc


def main(argv=None):
    args = parse_args(argv)
    aliases = load_aliases(args.hosts)
    plans = []
    for path in args.states:
        plan, rc = plan_run(args, path, aliases)
        if plan is None:
            return rc
        plans.append(plan)
    if args.dry_run:
        return 0
    rebuilds, ref_paths, rc = plan_rebuilds(args, plans)
    if rc is not None:
        return rc
    write_plans(args, plans, aliases)
    rc = rebuild_checks(rebuilds, ref_paths)
    if rc == 0:
        for dest, _, src in plans:
            kept = link_source(os.path.abspath(src), dest, args.states_dir)
            if kept:
                print("linked %s -> %s (original moved to %s)" % (
                    os.path.join(os.path.dirname(src), os.path.basename(dest)),
                    os.path.relpath(dest, os.path.dirname(os.path.abspath(src))), kept))
    if args.copy_only:
        print("%s added, checks not rebuilt" % ("baseline" if args.baseline else "sample"))
        return rc
    return rc


if __name__ == "__main__":
    sys.exit(main())
