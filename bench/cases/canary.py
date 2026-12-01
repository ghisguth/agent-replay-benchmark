"""The math, reasoning and canary suites (--suite math | reasoning | canary): saturated checks for a quant or a kernel
that breaks arithmetic or logic. A healthy model scores near 100%, a damaged one visibly less, and the grade is an
exact answer, so no judge model is involved.

`math` is 30 GSM8K-Platinum word problems, `reasoning` 30 BIG-Bench-Hard questions, `canary` is both. Each domain has a
base tier (cases 01-20: the longest-standing set, five BBH tasks four each) and a hard tier (21-30: the longest GSM8K
solutions, and the seven-object and multistep-arithmetic BBH tasks); `tier(case_id)` says which. The questions and gold
answers are in canary_data.py, written by tools/build_canary_data.py from the upstream datasets (MIT licensed,
THIRD_PARTY_NOTICES.md); this module only wraps them as cases and grades the answers.

Every prompt asks to end the reply with `FINAL: <answer>`. The last such line is the answer. Without one, a
`\\boxed{...}` (math) or a last line that is nothing but the answer is read instead and a correct one is a WARN: the
model knew the answer and ignored the format. An option task answered with the option's text (`FINAL: Jamie` for
`(A) Jamie`) counts as that letter when exactly one option has that text.
One XML-like tag pair wrapping the whole FINAL value (`FINAL: <answer>False</answer>`) is dropped first. A reply cut
at the token cap before any FINAL line says `cut at N tokens before a FINAL line`.
Anything else is a FAIL, and a wrong answer says `expected X, got Y`.
The thinking switch is not forced (the model needs its scratchpad); `CANARY_ANSWER_CAP` is the token cap (8192)."""

import re
from decimal import Decimal, InvalidOperation

from ..utils import WARN
from . import smoke
from .canary_data import MATH_DATA, REASONING_DATA

MATH_SUITE, REASONING_SUITE, CANARY_SUITE = "math", "reasoning", "canary"
CANARY_SUITES = (MATH_SUITE, REASONING_SUITE, CANARY_SUITE)

MATH_PREFIX, REASONING_PREFIX = "MT", "RS"
TIER_BASE, TIER_HARD = "base", "hard"
BASE_PER_DOMAIN = 20  # cases 01-20 of a domain are the base tier, the rest the hard tier

# max_tokens of every request, whatever --thinking says: a server or chat template may ignore the switch, and a cap
# that cuts a reasoning model off would then read as damage to it. It goes in the run's `request_settings`, never
# into a case.
CANARY_ANSWER_CAP = 8192

CASE_SYSTEM = "You are a careful assistant. Work through the problem step by step, then give the final answer."
INSTRUCTION = "End your reply with a single line: FINAL: <answer>"

# the answer form of each BIG-Bench-Hard task
KIND_BOOL, KIND_YESNO, KIND_OPTION, KIND_NUMBER = "bool", "yesno", "option", "number"
TASK_KINDS = {
    "boolean_expressions": KIND_BOOL,
    "navigate": KIND_YESNO,
    "web_of_lies": KIND_YESNO,
    "tracking_shuffled_objects_five_objects": KIND_OPTION,
    "logical_deduction_five_objects": KIND_OPTION,
    "tracking_shuffled_objects_seven_objects": KIND_OPTION,
    "logical_deduction_seven_objects": KIND_OPTION,
    "multistep_arithmetic_two": KIND_NUMBER,
}
WORDS = {KIND_BOOL: ("true", "false"), KIND_YESNO: ("yes", "no")}

FINAL_RE = re.compile(r"^[\s*_`>#-]*final(?:\s+answer)?\s*:\s*(.*)$", re.IGNORECASE)
TAG_RE = re.compile(r"<([A-Za-z][\w:.-]*)>\s*([^<>]*?)\s*</\1\s*>", re.IGNORECASE)
BOXED_RE = re.compile(r"\\boxed\{([^{}]*)\}")
NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")
OPTION_RE = re.compile(r"\(([A-Ga-g])\)")
OPTION_LINE_RE = re.compile(r"^\(([A-Ga-g])\)[ \t]+(.+?)[ \t]*$", re.MULTILINE)
NOISE = "*_`$.\u2019'\" \t"


def final_answer(text):
    """The text after the last `FINAL:` line of `text`, or None."""
    found = None
    for line in text.splitlines():
        m = FINAL_RE.match(line)
        if m:
            found = m.group(1).strip()
    return found


def _untag(value):
    """`value` without one XML-like tag pair that wraps all of it (`<answer>False</answer>` -> `False`); a value with
    nested, unbalanced or only partly wrapping tags comes back as it is."""
    m = TAG_RE.fullmatch(value.strip())
    return m.group(2) if m else value


def normalize_number(raw):
    """The number in `raw` as a plain string (`$1,250.00` -> `1250`, `-3.0` -> `-3`), None when there is none, and
    ValueError when there are two different ones."""
    found = {_plain(n) for n in NUMBER_RE.findall(raw.replace(",", ""))}
    if len(found) > 1:
        raise ValueError(", ".join(sorted(found)))
    return found.pop() if found else None


def _plain(number):
    """`number` (digits with an optional fraction) without a zero fraction and without trailing zeros."""
    try:
        d = Decimal(number)
    except InvalidOperation:
        return number
    text = format(d, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


def normalize_choice(raw, kind):
    """The canonical answer in `raw` for a bool, yes/no or option `kind` (`True`, `No`, `(C)`), None when it is not
    one, and ValueError when it is two of them."""
    text = raw.strip(NOISE)
    if kind == KIND_OPTION:
        letters = {m.upper() for m in OPTION_RE.findall(text)}
        if len(letters) > 1:
            raise ValueError(", ".join("(%s)" % c for c in sorted(letters)))
        if letters:
            return "(%s)" % letters.pop()
        return "(%s)" % text.upper() if re.fullmatch(r"[A-Ga-g]", text) else None
    words = WORDS[kind]
    if text.lower() in words:
        return text.capitalize()
    # a right answer followed by its reason ("No, she lies"), unless the reason holds the opposite word
    m = re.match(r"[*_`]*(%s)(?!\w)(.*)$" % "|".join(words), text, re.IGNORECASE | re.DOTALL)
    if m:
        other = words[1 - words.index(m.group(1).lower())]
        if not re.search(r"\b%s\b" % other, m.group(2), re.IGNORECASE):
            return m.group(1).capitalize()
    return None


def _normalize(raw, kind):
    return normalize_number(raw) if kind == KIND_NUMBER else normalize_choice(raw, kind)


def _lone_answer(text, kind):
    """The answer a reply without a FINAL line gives anyway, with where it was read: a `\\boxed{}` of a number, or a
    last line that is nothing but the answer. (None, None) when there is none."""
    if kind == KIND_NUMBER:
        boxed = BOXED_RE.findall(text)
        if boxed:
            return boxed[-1], "\\boxed"
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if lines:
        last = lines[-1].strip(NOISE)
        if kind == KIND_NUMBER and re.fullmatch(r"\$?-?[\d,]+(?:\.\d+)?", last):
            return last, "the last line"
        if kind != KIND_NUMBER and _clean(last, kind) is not None:
            return last, "the last line"
    return None, None


def _clean(raw, kind):
    try:
        return normalize_choice(raw, kind)
    except ValueError:
        return None


def option_texts(question):
    """The `Options:` block of a question as `{"(A)": "jamie", ...}` (lower case), empty when it has none."""
    return {"(%s)" % letter.upper(): label.strip(NOISE).lower() for letter, label in OPTION_LINE_RE.findall(question)}


def _option_by_text(raw, options):
    """The letter of the one option whose text is `raw` (case, spaces and a final period ignored), else None."""
    text = raw.strip(NOISE).lower()
    hits = [letter for letter, label in options.items() if label and label == text]
    return hits[0] if len(hits) == 1 else None


def check_answer(text, expected, kind, options=None, metrics=None):
    """The validator's result for a reply: True, `(WARN, reason)` or `(False, reason)`. For an option task, a FINAL
    answer that is the text of exactly one of `options` counts as that option's letter. `metrics` (the request's)
    lets a reply cut at the cap before any FINAL line say so."""
    given = final_answer(text)
    where = None
    if given is None:
        given, where = _lone_answer(text, kind)
        if given is None:
            if (metrics or {}).get("finish_reason") == "length":
                return False, "cut at %s before a FINAL line" % (
                    "%s tokens" % metrics["tokens"] if metrics.get("tokens") else "the token cap")
            return False, "no FINAL answer found"
    given = _untag(given)
    try:
        got = _normalize(given, kind)
    except ValueError as e:
        return False, "expected %s, got conflicting answers %s" % (expected, e)
    if got is None and options:
        got = _option_by_text(given, options)
    if got is None:
        return False, "expected %s, got %s" % (expected, given[:40] or "an empty answer")
    if got != expected:
        return False, "expected %s, got %s" % (expected, got)
    if where:
        return WARN, "no FINAL line, answer read from %s" % where
    return True, ""


def _case(case_id, type_, kind, entry, number):
    expected = entry["answer"]
    options = option_texts(entry["question"]) if kind == KIND_OPTION else None
    return {
        "id": case_id,
        "type": type_,
        "system": CASE_SYSTEM,
        "prompt": "%s\n\n%s" % (entry["question"], INSTRUCTION),
        "is_json": False,
        "source": entry["source"],
        "tier": TIER_BASE if number <= BASE_PER_DOMAIN else TIER_HARD,
        "expected": expected,
        "validator": lambda text, metrics=None, e=expected, k=kind, o=options: check_answer(text, e, k, o, metrics),
    }


MATH_CASES = [_case("%s%02d" % (MATH_PREFIX, i), "Math (GSM8K-Platinum)", KIND_NUMBER, entry, i)
              for i, entry in enumerate(MATH_DATA, 1)]
REASONING_CASES = [_case("%s%02d" % (REASONING_PREFIX, i), "Reasoning (BBH %s)" % entry["task"],
                         TASK_KINDS[entry["task"]], entry, i)
                   for i, entry in enumerate(REASONING_DATA, 1)]
CANARY_CASES = MATH_CASES + REASONING_CASES

CASES_BY_ID = {tc["id"]: tc for tc in CANARY_CASES}


def category(case_id):
    """`MATH_SUITE` or `REASONING_SUITE` for the id of one of these cases, else None."""
    tc = CASES_BY_ID.get(case_id)
    if tc is None:
        return None
    return MATH_SUITE if case_id.startswith(MATH_PREFIX) else REASONING_SUITE


def tier(case_id):
    """`TIER_BASE` or `TIER_HARD` for the id of one of these cases, else None."""
    tc = CASES_BY_ID.get(case_id)
    return tc["tier"] if tc else None


def regrade(results):
    """Grade the stored results of these suites again (see smoke.regrade_cases)."""
    smoke.regrade_cases(CASES_BY_ID, results)
