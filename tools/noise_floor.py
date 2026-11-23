#!/usr/bin/env python3
"""Measure the noise floor from repeated runs of the same configuration.

Usage:
  python3 tools/noise_floor.py [OPTIONS] STATE1.jsonl STATE2.jsonl ...
  python3 tools/noise_floor.py [OPTIONS] RUN1=state1.jsonl RUN2=state2.jsonl ...
"""

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from bench import noise, report  # noqa: E402 the repo root is put on sys.path above
from bench.utils import UserError  # noqa: E402 the repo root is put on sys.path above


def main(argv=None):
    """CLI entry point: load compatible runs, measure stability, optionally write floor JSON, print report."""
    if argv is None:
        argv = sys.argv[1:]

    ap = argparse.ArgumentParser(
        description="Measure self-agreement noise floor across repeated runs of the same configuration."
    )
    ap.add_argument("states", nargs="*", help="State files (or names in states/, fixtures/refs/, fixtures/samples/)")
    ap.add_argument("--label", action="append", default=[], help="Override label for a state file (FILE=NAME)")
    ap.add_argument("--format", choices=["tui", "markdown", "json"], default=None,
                    help="Output format (tui, markdown, json)")
    ap.add_argument("--md", action="store_true", help="Alias for --format markdown")
    ap.add_argument("--write", metavar="FILE", default=None,
                    help="Write compact noise-floor JSON for --noise-floor")
    ap.add_argument("--force", action="store_true",
                    help="Measure even when the runs differ in model, quant, server, or sampling")

    args = ap.parse_args(argv)
    user_labels = {}
    for item in args.label:
        if "=" in item:
            f, lbl = item.split("=", 1)
            user_labels[f] = lbl

    try:
        runs = noise.load_runs(args.states, user_labels=user_labels, force=args.force)
        analysis = noise.measure(runs)
        if args.write:
            noise.write_floor(args.write, analysis)
    except UserError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    fmt = "markdown" if args.md else (args.format or "tui")
    if fmt == "json":
        print(json.dumps(noise.to_json_dict(analysis), indent=2))
        return 0

    report.configure(fmt)
    blocks = noise.report_blocks(analysis)
    if fmt == "markdown":
        print(report.blocks_markdown(blocks))
    else:
        print(report.blocks_tui(blocks))
    return 0


if __name__ == "__main__":
    sys.exit(main())
