#!/usr/bin/env python3
"""Build bench/cases/canary_data.py, the questions of the math and reasoning suites, from their upstream datasets.

    python tools/build_canary_data.py [--source-dir sources/canary] [-o bench/cases/canary_data.py]

Sources (both MIT licensed, see THIRD_PARTY_NOTICES.md):
  madrylab/gsm8k-platinum   test split, via the Hugging Face datasets server (1209 rows); only rows whose
                            `cleaning_status` is "consensus" are used
  suzgunmirac/BIG-Bench-Hard   bbh/<task>.json on GitHub

Selection is a rule, not a sample: the first N matching rows in index order per stratum, then the HARD_MATH longest
solutions (ties by index) and the first examples of the hard BBH tasks, so the output is the same on every run.
Downloads are cached in --source-dir (the network is used only for a file that is not there; copies placed there by hand
work the same), and the module is written byte for byte the same from the same inputs.
Names of the cache files: gsm8k_platinum_<offset>.json and bbh_<task>.json."""

import argparse
import json
import os
import re
import sys
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_SOURCE_DIR = os.path.join(ROOT, "sources", "canary")
DEFAULT_OUT = os.path.join(ROOT, "bench", "cases", "canary_data.py")

GSM_URL = ("https://datasets-server.huggingface.co/rows?dataset=madrylab/gsm8k-platinum&config=main&split=test"
           "&offset=%d&length=100")
GSM_ROWS = 1209
GSM_PAGE = 100
BBH_URL = "https://raw.githubusercontent.com/suzgunmirac/BIG-Bench-Hard/main/bbh/%s.json"

# (name, lowest step count, highest step count, how many): the strata of the math suite, in case order
MATH_STRATA = (("short", 2, 3, 6), ("medium", 4, 5, 8), ("long", 6, 99, 6))
BBH_TASKS = ("boolean_expressions", "navigate", "web_of_lies", "tracking_shuffled_objects_five_objects",
             "logical_deduction_five_objects")
BBH_PER_TASK = 4
# the hard tier: appended after the base cases, so those keep their text and their place (tier = case number > 20)
HARD_MATH = 10
BBH_HARD_TASKS = (("tracking_shuffled_objects_seven_objects", 4), ("logical_deduction_seven_objects", 3),
                  ("multistep_arithmetic_two", 3))
WHOLE_RE = re.compile(r"^-?\d+$")
NUMBER_RE = re.compile(r"^-?\d+(\.\d+)?$")
CHUNK = 96  # characters of a string literal per source line, so the module keeps to 120 columns


def _read(path, url):
    """The text of a cached download, fetched from `url` first when `path` does not exist."""
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        print("fetching %s" % url, file=sys.stderr)
        with urllib.request.urlopen(url, timeout=120) as resp:
            data = resp.read()
        with open(path, "wb") as f:
            f.write(data)
    with open(path, encoding="utf-8") as f:
        return f.read()


def gsm_rows(source_dir):
    """[(upstream row index, question, answer text)] of the consensus rows, in index order."""
    rows = []
    for offset in range(0, GSM_ROWS, GSM_PAGE):
        text = _read(os.path.join(source_dir, "gsm8k_platinum_%d.json" % offset), GSM_URL % offset)
        for item in json.loads(text)["rows"]:
            row = item["row"]
            if row.get("cleaning_status") == "consensus":
                rows.append((item["row_idx"], row["question"], row["answer"]))
    return rows


def math_cases(rows):
    """The math entries: per stratum the first rows with a plain numeric answer and the stratum's step count."""
    picked = []
    for name, low, high, count in MATH_STRATA:
        taken = 0
        for idx, question, answer in rows:
            solution, sep, gold = answer.rpartition("####")
            gold = gold.strip()
            steps = len([ln for ln in solution.splitlines() if ln.strip()])
            if not sep or not NUMBER_RE.match(gold) or not low <= steps <= high:
                continue
            if any(p["source"] == "madrylab/gsm8k-platinum:%d" % idx for p in picked):
                continue
            picked.append({"source": "madrylab/gsm8k-platinum:%d" % idx, "question": question, "answer": gold,
                           "steps": steps})
            taken += 1
            if taken == count:
                break
        if taken < count:
            raise SystemExit("error: only %d of %d %s math rows found" % (taken, count, name))
    return picked


def hard_math_cases(rows, base):
    """The HARD_MATH rows with the most solution lines (ties: lowest row index) that have a whole-number answer and
    are not among the `base` entries."""
    used = {p["source"] for p in base}
    found = []
    for idx, question, answer in rows:
        solution, sep, gold = answer.rpartition("####")
        gold = gold.strip()
        source = "madrylab/gsm8k-platinum:%d" % idx
        if not sep or not WHOLE_RE.match(gold) or source in used:
            continue
        steps = len([ln for ln in solution.splitlines() if ln.strip()])
        found.append({"source": source, "question": question, "answer": gold, "steps": steps, "idx": idx})
    found.sort(key=lambda p: (-p["steps"], p["idx"]))
    if len(found) < HARD_MATH:
        raise SystemExit("error: only %d of %d hard math rows found" % (len(found), HARD_MATH))
    return [{k: v for k, v in p.items() if k != "idx"} for p in found[:HARD_MATH]]


def reasoning_cases(source_dir):
    """The reasoning entries: the first BBH_PER_TASK examples of each task, then those of each hard task."""
    picked = []
    for task, count in tuple((t, BBH_PER_TASK) for t in BBH_TASKS) + BBH_HARD_TASKS:
        examples = json.loads(_read(os.path.join(source_dir, "bbh_%s.json" % task), BBH_URL % task))["examples"]
        for idx, ex in enumerate(examples[:count]):
            picked.append({"source": "BIG-Bench-Hard/%s:%d" % (task, idx), "task": task, "question": ex["input"],
                           "answer": ex["target"].strip()})
    return picked


def bbh_canary(source_dir):
    """The canary line the BBH files carry, copied as it is."""
    first = json.loads(_read(os.path.join(source_dir, "bbh_%s.json" % BBH_TASKS[0]), BBH_URL % BBH_TASKS[0]))
    return first["canary"]


def literal(text, indent):
    """A Python string literal of `text` as implicit concatenation of lines of at most CHUNK characters."""
    parts = [json.dumps(text[i:i + CHUNK], ensure_ascii=False) for i in range(0, len(text), CHUNK)] or ['""']
    if len(parts) == 1:
        return parts[0]
    pad = " " * indent
    return "(\n" + "\n".join(pad + "    " + p for p in parts) + "\n" + pad + ")"


def render(math, reasoning, canary_line):
    """The text of the data module."""
    out = ['"""Questions and gold answers of the math and reasoning suites (bench/cases/canary.py).',
           "",
           "Generated by tools/build_canary_data.py from madrylab/gsm8k-platinum and suzgunmirac/BIG-Bench-Hard (both",
           "MIT licensed, see THIRD_PARTY_NOTICES.md); do not edit by hand. `source` is the dataset and the upstream",
           "row or example index.",
           "",
           canary_line,
           '"""',
           "",
           "MATH_DATA = ["]
    for entry in math:
        out += ["    {", '        "source": %s,' % json.dumps(entry["source"]),
                '        "question": %s,' % literal(entry["question"], 8),
                '        "answer": %s,' % json.dumps(entry["answer"]),
                '        "steps": %d,' % entry["steps"], "    },"]
    out += ["]", "", "REASONING_DATA = ["]
    for entry in reasoning:
        out += ["    {", '        "source": %s,' % json.dumps(entry["source"]),
                '        "task": %s,' % json.dumps(entry["task"]),
                '        "question": %s,' % literal(entry["question"], 8),
                '        "answer": %s,' % json.dumps(entry["answer"]), "    },"]
    out += ["]", ""]
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--source-dir", default=DEFAULT_SOURCE_DIR,
                    help="where downloads are cached, and where local copies are read from (default %(default)s)")
    ap.add_argument("-o", "--output", default=DEFAULT_OUT, help="the module to write (default %(default)s)")
    args = ap.parse_args(argv)
    rows = gsm_rows(args.source_dir)
    math = math_cases(rows)
    math += hard_math_cases(rows, math)
    reasoning = reasoning_cases(args.source_dir)
    text = render(math, reasoning, bbh_canary(args.source_dir))
    with open(args.output, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print("wrote %s: %d math, %d reasoning" % (args.output, len(math), len(reasoning)), file=sys.stderr)


if __name__ == "__main__":
    main()
