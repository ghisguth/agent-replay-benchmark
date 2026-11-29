"""Check a built wheel: what must be inside, what must not, and how big it may get.

Usage: check_wheel.py WHEEL [--max-bytes N] [--print-sample]
  --max-bytes N    fail above N bytes (default MAX_BYTES: today's size plus about 20%)
  --print-sample   print the file name of one shipped sample on stdout (for `replay-bench --state NAME` afterwards)

Exit 0 when the wheel is as expected, 1 with one `wheel:` line per problem. Standard library only.
"""

import argparse
import os
import sys
import zipfile

MAX_BYTES = 4_600_000   # the wheel was 3.8 MB when this was set; lower it when the shipped samples shrink

REQUIRED = ("bench/fixtures/conv-3.json.gz", "bench/fixtures/judge.json.gz", "bench/fixtures/conv-3.checks.json",
            "replay_bench.py")
REQUIRED_DIRS = ("bench/fixtures/refs/", "bench/fixtures/samples/")   # at least one file in each
FORBIDDEN_TOP = ("tests", "tools", "docs", "states", "sources")
ENTRY_POINT = "replay-bench = replay_bench:main"


def problems(wheel, max_bytes=MAX_BYTES):
    """The list of things wrong with `wheel` (empty when it is fine)."""
    found = []
    size = os.path.getsize(wheel)
    if size > max_bytes:
        found.append("size %d bytes is above the limit of %d" % (size, max_bytes))
    with zipfile.ZipFile(wheel) as z:
        names = z.namelist()
        found += ["missing %s" % n for n in REQUIRED if n not in names]
        found += ["no file under %s" % d for d in REQUIRED_DIRS if not any(n.startswith(d) and n != d for n in names)]
        found += ["%s must not be shipped" % n for n in names if n.split("/")[0] in FORBIDDEN_TOP]
        entry = [n for n in names if n.endswith(".dist-info/entry_points.txt")]
        if not entry or ENTRY_POINT not in z.read(entry[0]).decode("utf-8"):
            found.append("entry point %r not declared" % ENTRY_POINT)
    return found


def sample_name(wheel):
    """The file name of the first shipped sample, or None."""
    with zipfile.ZipFile(wheel) as z:
        names = sorted(n for n in z.namelist() if n.startswith("bench/fixtures/samples/") and n.endswith(".jsonl"))
    return os.path.basename(names[0]) if names else None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("wheel")
    ap.add_argument("--max-bytes", type=int, default=MAX_BYTES)
    ap.add_argument("--print-sample", action="store_true")
    args = ap.parse_args(argv)
    found = problems(args.wheel, args.max_bytes)
    for p in found:
        print("wheel: %s" % p, file=sys.stderr)
    if found:
        return 1
    if args.print_sample:
        print(sample_name(args.wheel))
    return 0


if __name__ == "__main__":
    sys.exit(main())
