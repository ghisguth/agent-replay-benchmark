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

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bench.cases.vision_assets import PINS

# the wheel is about 5.8 MB: 1.8 MB of vision images (PNG and JPEG that do not compress), 2.1 MB of reference runs,
# 0.3 MB of baselines and 0.03 MB of samples, the rest code, fixtures and checks; every ref and baseline ships, so it
# grows with them (it was 4.6 MB before 0.2.4 added three coding-full references and five canary baselines)
MAX_BYTES = 7_000_000

REQUIRED = ("bench/fixtures/conv-3.json.gz", "bench/fixtures/judge.json.gz", "bench/fixtures/conv-3.checks.json",
            "replay_bench.py") + tuple("bench/cases/vision_assets/" + name for name in sorted(PINS))
# at least one file in each
REQUIRED_DIRS = ("bench/fixtures/refs/", "bench/fixtures/samples/", "bench/fixtures/baselines/")
FORBIDDEN_TOP = ("tests", "tools", "docs", "states", "sources")
SAMPLE_MARK = "quickstart"   # the wheel carries the quickstart samples only; large and full ones stay in the repository
ENTRY_POINT = "replay-bench = replay_bench:main"


SAMPLES = "bench/fixtures/samples/"


def _is_run(name):
    """True for a shipped state (a file under refs/, samples/ or baselines/ that is not a directory entry)."""
    return name.startswith(("bench/fixtures/refs/", SAMPLES, "bench/fixtures/baselines/")) and not name.endswith("/")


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
        found += ["%s must be gzipped (.jsonl.gz)" % n for n in names if _is_run(n) and not n.endswith(".jsonl.gz")]
        found += ["%s is a repository-only sample (only %s ones ship)" % (n, SAMPLE_MARK) for n in names
                  if n.startswith(SAMPLES) and not n.endswith("/") and SAMPLE_MARK not in n]
        entry = [n for n in names if n.endswith(".dist-info/entry_points.txt")]
        if not entry or ENTRY_POINT not in z.read(entry[0]).decode("utf-8"):
            found.append("entry point %r not declared" % ENTRY_POINT)
    return found


def sample_name(wheel):
    """The file name of the first shipped sample, or None."""
    with zipfile.ZipFile(wheel) as z:
        names = sorted(n for n in z.namelist() if n.startswith(SAMPLES) and n.endswith(".jsonl.gz"))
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
