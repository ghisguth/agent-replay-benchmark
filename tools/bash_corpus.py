"""Build and update the golden corpus for bash parsing (tests/data/bash_corpus.jsonl.gz) and conv-3 tool_category
(tests/data/conv3_tool_categories.json).

Usage:
  python3 tools/bash_corpus.py [--update]
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from bench import scrub, state  # noqa: E402 sys.path is set above
from bench.cases import grading, replay, vocabulary  # noqa: E402 sys.path is set above

CORPUS_PATH = os.path.join(ROOT, "tests", "data", "bash_corpus.jsonl.gz")
CATEGORIES_PATH = os.path.join(ROOT, "tests", "data", "conv3_tool_categories.json")
FIXTURES_GLOB = os.path.join(ROOT, "fixtures", "*.json.gz")
REFS_GLOB = os.path.join(ROOT, "fixtures", "refs", "*.jsonl")
SAMPLES_GLOB = os.path.join(ROOT, "fixtures", "samples", "*.jsonl")
CONV3_PATH = os.path.join(ROOT, "fixtures", "conv-3.json.gz")
MAX_CORPUS_BYTES = 300 * 1024


def _shell_commands(calls, vocab):
    out = []
    for call in calls:
        fn = call.get("function") or {}
        name = fn.get("name") or ""
        entry = vocab.entry(name)
        if not entry or entry.get("category") != "shell":
            continue
        try:
            args = json.loads(fn.get("arguments") or "")
        except (json.JSONDecodeError, TypeError):
            continue
        if not isinstance(args, dict):
            continue
        cmd = vocab.command_of(name, args)
        if isinstance(cmd, str) and cmd:
            out.append(cmd)
    return out


def _commands_from_fixtures(paths):
    cmds = set()
    vocab = vocabulary.default()
    for path in sorted(paths):
        fixture = replay.load_fixture(path)
        for entry in fixture.get("turns") or ():
            ans = entry.get("recorded_answer") or {}
            cmds.update(_shell_commands(grading.calls_from(ans), vocab))
    return cmds


def _commands_from_states(paths, vocab):
    cmds = set()
    for path in sorted(paths):
        for block in state.read_blocks(path):
            for metrics in (block.get("results") or {}).values():
                cmds.update(_shell_commands(grading.calls_from(metrics), vocab))
    return cmds


def _scan_commands(commands):
    hits = scrub.scan_lines("\n".join(commands))
    if hits:
        sample = "; ".join("%s (%r)" % (kind, val) for _, kind, val in hits[:5])
        raise ValueError("personal-data scan failed on %d hit(s): %s" % (len(hits), sample))


def _encode_corpus(commands):
    lines = []
    for cmd in commands:
        row = {
            "command": cmd,
            "changes": vocabulary.bash_changes_files(cmd),
            "programs": list(vocabulary.programs(cmd)),
        }
        lines.append(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
    payload = ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")
    return gzip.compress(payload, mtime=0)


def build_corpus(fixture_paths=None, ref_paths=None, sample_paths=None, max_bytes=MAX_CORPUS_BYTES):
    """Collect, scan, and gzip-encode the golden bash corpus. Returns (commands, gz_bytes)."""
    vocab = vocabulary.default()
    primary = _commands_from_fixtures(glob.glob(FIXTURES_GLOB) if fixture_paths is None else fixture_paths)
    primary |= _commands_from_states(glob.glob(REFS_GLOB) if ref_paths is None else ref_paths, vocab)
    sample_only = sorted(
        _commands_from_states(glob.glob(SAMPLES_GLOB) if sample_paths is None else sample_paths, vocab) - primary
    )
    commands = sorted(primary | set(sample_only))
    _scan_commands(commands)
    gz = _encode_corpus(commands)
    if len(gz) > max_bytes and sample_only:
        step = 2
        while len(gz) > max_bytes and step <= len(sample_only):
            kept = sample_only[::step]
            commands = sorted(primary | set(kept))
            gz = _encode_corpus(commands)
            step += 1
    return commands, gz


def build_conv3_categories(conv3_path=CONV3_PATH):
    """Return [[entry_key, tool_category], ...] for every recorded turn of conv-3."""
    fixture = replay.load_fixture(conv3_path)
    vocab = vocabulary.from_checks(replay.load_checks(conv3_path))
    return [
        [grading.entry_key(e), grading.tool_category(grading.calls_from(e.get("recorded_answer") or {}), vocab)]
        for e in fixture["turns"]
    ]


def main(argv=None):
    ap = argparse.ArgumentParser(description="Build or update the golden bash parsing corpus.")
    ap.add_argument("--update", action="store_true", help="Rewrite the golden files under tests/data/.")
    args = ap.parse_args(argv)
    try:
        commands, gz = build_corpus()
        categories = build_conv3_categories()
    except ValueError as e:
        print("error: %s" % e, file=sys.stderr)
        return 2
    if args.update:
        with open(CORPUS_PATH, "wb") as f:
            f.write(gz)
        with open(CATEGORIES_PATH, "w", encoding="utf-8") as f:
            json.dump(categories, f, indent=2)
            f.write("\n")
        print("updated %s (%d commands, %d bytes) and %s (%d turns)"
              % (os.path.relpath(CORPUS_PATH, ROOT), len(commands), len(gz),
                 os.path.relpath(CATEGORIES_PATH, ROOT), len(categories)))
    else:
        print("corpus: %d commands, %d bytes; conv-3 categories: %d turns (pass --update to write)"
              % (len(commands), len(gz), len(categories)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
