"""Depth cases (--suite depth): generated needle-at-depth prompts at six nominal sizes, graded by validators alone
(no judge model), the same grading as smoke, sanity and toolcall (smoke.evaluate_response).

A case is a large generated operations log with one line carrying a code, planted at 10%, 50% or 90% of the text,
and one question asking for that code. Sizes: 8k, 16k, 32k, 64k, 128k, 192k tokens (k = 1024). Ids `DP_008K_P10`
… `DP_192K_P90`; `--depth-warm` adds the probe family `DW_...`, the same text with a different question, to measure
the cached time-to-first-token at that depth.

The sizes are nominal. The standard library has no tokenizer, so a prompt is sized by characters at about
CHARS_PER_TOKEN with SIZE_MARGIN below the nominal size, and the case carries that estimate as
`prompt_tokens_est`; the report calls a size by its nominal name and shows the prompt tokens the server actually
reported.

The case keeps its thinking-off answer cap (MAX_OUTPUT_TOKENS); what a run sends and reserves is `answer_budget`
(thinking on sends 4096), applied by the runner, so the memoised case never holds a run's setting.

Cases are built on demand (`build_case`): the 192k case is about 700 KB of text and the whole family about 4 MB, so
none of it may exist at import. The registry (bench/cases/__init__.py) keeps the memo.

Every case starts with a case-unique opening line and is generated from a seed derived from its own id, so two
cases of the same size share no prefix: the suite measures cold prefill, and a shared prefix would let the server's
prefix cache hide it (see flag_warm_prefill).
"""

import hashlib
import random
import re

from ..utils import CHARS_PER_TOKEN
from . import grading
from .smoke import grade_into

# Sizing: characters at about CHARS_PER_TOKEN per token, SIZE_MARGIN under the nominal size. Nominal, never
# counted: `prompt_tokens_est` is the estimate, the truth is the prompt tokens the server reports.
SIZE_MARGIN = 0.90

# The answer is one code: with thinking off cap the generation (as the warmup does) so TTFT is the prefill, not a long
# answer. The tokens kept free for it at the fit test are OUTPUT_RESERVE: the 64-token answer plus tokenizer overshoot,
# because the prompt size is a character estimate. With thinking on the cap is the replay reserve, and so is the
# reserve (see `answer_budget`).
MAX_OUTPUT_TOKENS = 64
OUTPUT_RESERVE = 512
THINKING_MAX_TOKENS = 4096


def answer_budget(thinking):
    """`(max_tokens, reserve)` of a depth request: the cap it is sent with and the tokens the fit test keeps free for
    the answer. Thinking on (`"on"` or True) lets the model think, so both are the replay reserve (4096); off, or
    unset (the CLI resolves depth to on or off), the answer is one code: 64 tokens and a 512 reserve."""
    if thinking in (True, "on"):
        return THINKING_MAX_TOKENS, THINKING_MAX_TOKENS
    return MAX_OUTPUT_TOKENS, OUTPUT_RESERVE


SIZES = (8192, 16384, 32768, 65536, 131072, 196608)  # nominal prompt tokens, k = 1024
POSITIONS = (10, 50, 90)  # where the needle line sits, as a fraction of the text

COLD_CODE, WARM_CODE = "DP", "DW"  # the id prefixes: DP_008K_P10, and its cached probe DW_008K_P10
ID_RE = re.compile(r"^(DP|DW)_(\d{3})K_P(\d{2})$")

# The suite's key (bench/presets.SUITES, CASE_SUITES): what a state header records and what the report block looks for.
SUITE = "depth"

# A cache hit is a bad measurement of a cold prefill, not a wrong answer: cached_tokens over this share of the
# prompt makes the case a WARN with a `warm_prefill` note (a missed code stays a FAIL).
WARM_CACHE_RATIO = 0.10

SYSTEM = ("You read operations logs. Answer with exactly what is asked for and nothing else: no preamble, no "
          "explanation, no markdown.")

COLD_QUESTION = "\n\nWhich handover code appears in the log above? Answer with the code and nothing else."
WARM_QUESTION = "\n\nRead the log above once more and repeat only the handover code it contains, on a line of its own."

# One opening line per case (18 of them): the first line of every prompt differs, so consecutive cases cannot share a
# cached prefix. Sentence-level variety on purpose; a number at the end would still share a cached prefix.
OPENINGS = (
    "Day-shift operations log of the Northgate ferry yard, week 12, as filed for the harbour office.",
    "Second-watch round notes of the Kestrel Bay cold store, transcribed from the clipboard sheets.",
    "Maintenance ledger of the Larkspur Yard rail siding, kept by the depot engineer.",
    "Quarterly stock reconciliation of the Tidewater distribution hub, third review pass.",
    "Ashvale pumping station operating record, dry-season rotation, entries in order.",
    "Shift handover book of the Cobalt Field sorting hall, nights only, all twelve weeks.",
    "Rillington depot route book: manifests, exceptions and the counters signed off each day.",
    "Marrow Lane archive inventory, aisle by aisle, with the access notes at the margin.",
    "Seabank processing plant run sheet, batch by batch, with the laboratory slips attached.",
    "Hollowbrook timber yard weigh book, with the buyer's initials and the haulier's notes.",
    "Quarry Point signal box register, every movement booked, up to the point of handover.",
    "Wendell Cross hospitality store delivery book, morning rounds and evening checks.",
    "Ansell Park water treatment log, dosing readings and the alarm history in one file.",
    "Fenwick Siding container tally, with the seal numbers read at the gate.",
    "Thistlewood paper mill production record, machine three, for the whole quarter.",
    "Marlow Gate customs shed entry book, with the inspection marks and the release notes.",
    "Pikefield grain intake ledger, moisture readings and the rejected lots included.",
    "Sable Crossing bridge inspection notes, span by span, with the surveyor's remarks.",
)

# Fictional vocabulary for the haystack: numbers, names and places in log-line shapes, filled from the case's own
# random stream. The text must not be near-duplicate filler, or the tokenizer and the model see one repeated line.
_PLACES = ("Northgate", "Kestrel Bay", "Larkspur Yard", "Tidewater", "Ashvale", "Cobalt Field", "Rillington",
           "Marrow Lane", "Seabank", "Hollowbrook", "Quarry Point", "Wendell Cross", "Ansell Park",
           "Fenwick Siding", "Thistlewood", "Marlow Gate", "Pikefield", "Sable Crossing", "Verity Quay",
           "Grimsby Fold", "Oakmoor", "Bramford", "Wexley Hollow", "Duntarvan")
_UNITS = ("rig", "depot", "queue", "shelf", "line", "bay", "node", "vault", "dock", "kiosk", "hub", "wing")
_ROLES = ("shift lead", "inspector", "courier", "operator", "archivist", "auditor", "technician", "dispatcher",
          "surveyor", "quartermaster", "store clerk", "watch engineer")
_FIRST = ("Marla", "Ivo", "Nadia", "Tobias", "Petra", "Selim", "Rowan", "Elke", "Dmitri", "Anouk", "Gregor",
          "Yolande", "Hassan", "Bea", "Cosmo", "Ingrid", "Lars", "Mio", "Ottilie", "Pervez")
_LAST = ("Veenstra", "Petrenko", "Halvorsen", "Okonkwo", "Lindqvist", "Baptiste", "Moreau", "Sato", "Delacroix",
         "Nakamura", "Ferreira", "Adeyemi", "Kovalenko", "Bjornsdottir", "Marchetti", "Rasmussen", "Toussaint",
         "Whitfield", "Agard", "Oyelaran")
_ITEMS = ("crates", "barrels", "canisters", "pallets", "satchels", "drums", "bundles", "trays of blanks",
          "totes of fittings", "sacks of resin", "crates of fittings")
_ACTIONS = ("cleared", "re-counted", "relabelled", "re-calibrated", "re-routed", "handed over", "sealed",
            "logged", "audited", "re-sorted", "chilled", "restocked", "weighed in")
_STATUS = ("nominal", "holding", "delayed", "cleared", "queued", "degraded", "waiting on parts", "re-checked",
           "under watch")
_MEASURES = ("t", "kg", "m3", "L", "boxes", "units")
_BANDS = ("A", "B", "C", "D", "E")
_CODE_WORDS = ("AMBER", "COBALT", "IVORY", "OCHRE", "SEPIA", "UMBER", "VERDIGRIS", "AZURE")
_CODE_TAILS = ("HERON", "KETTLE", "MARLIN", "OXBOW", "PLAIT", "QUARRY", "RIVET", "SPUR", "TALLOW", "VESEL")

# The shape of a needle code, published because the mock server answers a depth prompt by searching the prompt for it
# (tools/mock_server.py): the canned answer and the validator then cannot disagree. The filler never builds it.
CODE_RE = re.compile(r"\b[A-Z]{3,10}-\d{4}-[A-Z]{3,10}\b")


def size_label(size):
    """The nominal size the report calls a case by: 65536 -> '64k'."""
    return "%dk" % (size // 1024)


def target_chars(size):
    """How many characters of haystack a nominal size asks for: the margin under the nominal tokens, in characters."""
    return int(size * SIZE_MARGIN * CHARS_PER_TOKEN)


def estimate_tokens(size):
    """The nominal size as it is stored in a case dict (`prompt_tokens_est`): nominal, with the margin."""
    return int(size * SIZE_MARGIN)


def _seed(tid):
    """A seed that does not move between runs, Python versions or processes: `hash` is salted per interpreter, so the
    id's digest is the seed instead."""
    return int.from_bytes(hashlib.sha256(tid.encode("utf-8")).digest()[:8], "big")


def _name(rng):
    return "%s %s" % (rng.choice(_FIRST), rng.choice(_LAST))


def _stamp(rng):
    return "%02d:%02d:%02d" % (rng.randint(0, 23), rng.randint(0, 59), rng.randint(0, 59))


def _line(rng, n):
    """One log/notes line of the haystack: one of a dozen shapes, every slot drawn from this case's stream, with an
    entry number so the text reads as an ordered record rather than a wall of words."""
    kind = rng.randrange(12)
    if kind == 0:
        return "[%s] %s %d: %d %s %s, queue %d, average %.1f s, %s" % (
            _stamp(rng), rng.choice(_UNITS), rng.randint(1, 48), rng.randint(4, 400), rng.choice(_ITEMS),
            rng.choice(_ACTIONS), rng.randint(0, 60), rng.uniform(0.4, 18.9), rng.choice(_STATUS))
    if kind == 1:
        return ("Entry %d - %s of %s says the %s %d drifted by %.2f over %.1f hours; %s signed the correction off "
                "at %s." % (n, _name(rng), rng.choice(_PLACES), rng.choice(_UNITS), rng.randint(1, 48),
                            rng.uniform(0.01, 3.4), rng.uniform(0.5, 11.0), _name(rng), _stamp(rng)))
    if kind == 2:
        return ("Shipment %d of %d %s left %s at %s; manifest signed by %s, %d %s short." % (
            rng.randint(10000, 99999), rng.randint(6, 300), rng.choice(_ITEMS), rng.choice(_PLACES), _stamp(rng),
            _name(rng), rng.randint(0, 9), rng.choice(_ITEMS)))
    if kind == 3:
        return ("Ticket %d (%s): %s the %s at %s before the next shift; %d %s expected by the morning." % (
            rng.randint(1000, 999999), rng.choice(_ROLES), rng.choice(_ACTIONS), rng.choice(_UNITS),
            rng.choice(_PLACES), rng.randint(2, 90), rng.choice(_ITEMS)))
    if kind == 4:
        samples = rng.randint(60, 900)
        within = rng.randint(samples // 2, samples)
        return ("%s log for %s, %d samples, %d within tolerance, highest %.2f, %d outside, %s." % (
            rng.choice(_ROLES).capitalize(), rng.choice(_PLACES), samples, within, rng.uniform(0.5, 99.0),
            samples - within, rng.choice(_STATUS)))
    if kind == 5:
        return ("Rotation of %s at %s covered %d sites; the next check is due %s, %s %d on call." % (
            _name(rng), rng.choice(_PLACES), rng.randint(2, 60), _stamp(rng), rng.choice(_ROLES),
            rng.randint(1, 12)))
    if kind == 6:
        return ("Invoiced %d %s from %s on %s: %d settled, %d disputed, total %.2f %s." % (
            rng.randint(4, 1200), rng.choice(_MEASURES), rng.choice(_PLACES), _stamp(rng), rng.randint(1, 900),
            rng.randint(0, 80), rng.uniform(10, 99000), rng.choice(_MEASURES)))
    if kind == 7:
        return ("Sensor %d/%d in %s read %.2f at %s; %s, band %s runs %.2f to %.2f." % (
            rng.randint(1, 64), rng.randint(1, 64), rng.choice(_PLACES), rng.uniform(0.1, 120.0), _stamp(rng),
            rng.choice(_STATUS).capitalize(), rng.choice(_BANDS), rng.uniform(0.0, 1.5), rng.uniform(2.0, 40.0)))
    if kind == 8:
        return ("Maintenance on %s %d at %s: %s, %d minutes, parts held at the %s store, bay %d." % (
            rng.choice(_UNITS), rng.randint(1, 48), rng.choice(_PLACES), rng.choice(_ACTIONS),
            rng.randint(10, 480), rng.choice(_PLACES), rng.randint(1, 24)))
    if kind == 9:
        return ("Round %d for %s: %s, %d exceptions, %d notes left by %s at %s." % (
            rng.randint(1, 999), rng.choice(_PLACES), rng.choice(_ACTIONS), rng.randint(0, 30), rng.randint(0, 20),
            _name(rng), _stamp(rng)))
    if kind == 10:
        return ("Weighbridge %d booked %d %s inbound and %d %s outbound from %s; "
                "driver %s, seal %d read at the gate." % (
            rng.randint(1, 12), rng.randint(1, 300), rng.choice(_MEASURES), rng.randint(1, 300),
            rng.choice(_MEASURES), rng.choice(_PLACES), _name(rng), rng.randint(100000, 999999)))
    return ("Count of %s in %s %d: %d recorded, %d expected, %s with the %s, reconciled by %s at %s." % (
        rng.choice(_ITEMS), rng.choice(_UNITS), rng.randint(1, 48), rng.randint(10, 900), rng.randint(10, 900),
        rng.choice(_STATUS), rng.choice(_ROLES), _name(rng), _stamp(rng)))


def _code(rng):
    """The case's needle code, sanity.NEEDLE_CODE-shaped (`AMBER-4417-HERON`), from this case's stream so no two
    cases share one."""
    return "%s-%04d-%s" % (rng.choice(_CODE_WORDS), rng.randint(0, 9999), rng.choice(_CODE_TAILS))


def needle_line(rng, n, code):
    """The one line that carries the code, worded like the rest of the log so it is a real needle and not a banner."""
    return ("Entry %d - %s at %s flagged an exception at %s: the handover code for this batch is %s. Quote it "
            "exactly if asked." % (n, _name(rng), rng.choice(_PLACES), _stamp(rng), code))


def generate(base_id, size, position):
    """(haystack, code, needle_offset) of a case: deterministic random text of about `target_chars(size)` characters
    in log-line shapes, with the needle line planted at `position` percent of it. `base_id` is the cold id, so the
    warm probe of the same prompt regenerates exactly the same text."""
    chars = target_chars(size)
    needle_at = int(chars * position / 100)
    rng = random.Random(_seed(base_id))
    code = _code(rng)
    out, total, n, offset, planted = [], 0, 0, 0, False
    while total < chars:
        if not planted and total >= needle_at:
            line = needle_line(rng, n, code)
            offset = total
            planted = True
        else:
            n += 1
            line = _line(rng, n)
        out.append(line)
        total += len(line) + 1
    if not planted:  # a margin rounding above the last line end: plant at the very end rather than lose the needle
        offset = total
        out.append(needle_line(rng, n, code))
    return "\n".join(out), code, offset


def case_id(size, position, warm=False):
    """The id of one case: 65536, 50 -> 'DP_064K_P50' (`DW_...` for its warm probe)."""
    prefix = WARM_CODE if warm else COLD_CODE
    return "%s_%03dK_P%02d" % (prefix, size // 1024, position)


def warm_id(tid):
    """The probe id of a case: the id itself when it is one already (`DW_008K_P10`), else its cold id's probe."""
    parsed = parse_case_id(tid)
    if parsed is None:
        return tid
    size, position, _ = parsed
    return case_id(size, position, warm=True)


def parse_case_id(tid):
    """(size, position, warm) of a depth id, or None when it is not one of this suite's ids."""
    m = ID_RE.match(str(tid or ""))
    if not m:
        return None
    size = int(m.group(2)) * 1024
    position = int(m.group(3))
    if size not in SIZES or position not in POSITIONS:
        return None
    return size, position, m.group(1) == WARM_CODE


def is_case_id(tid):
    """Whether an id is one of this suite's cases (either family)."""
    return parse_case_id(tid) is not None


def is_warm_id(tid):
    """Whether an id is a cached probe of the warm family (`DW_...`): it measures the cache hit on purpose."""
    parsed = parse_case_id(tid)
    return bool(parsed and parsed[2])


def case_ids(warm=False):
    """All the ids of the family (or both families, cold then its probe, in run order)."""
    out = []
    for size in SIZES:
        for position in POSITIONS:
            out.append(case_id(size, position))
            if warm:
                out.append(case_id(size, position, warm=True))
    return out


def case_count(warm=False):
    """How many cases the family has, without building any of them."""
    return len(case_ids(warm))


_MEMO = {}


def built():
    """The cases built so far, by id: empty until something asks for a case (the memo, for tests and introspection)."""
    return _MEMO


def build_case(tid):
    """The case dict of a depth id, generated on demand and memoised: `smoke.build_messages` finds the text in
    `prompt`, so nothing is built until the request is sent, and only for the case being sent. None for an id this
    suite does not have."""
    case = _MEMO.get(tid)
    if case is not None:
        return case
    parsed = parse_case_id(tid)
    if parsed is None:
        return None
    size, position, warm = parsed
    cold = case_id(size, position)
    opening = OPENINGS[SIZES.index(size) * len(POSITIONS) + POSITIONS.index(position)]
    text, code, _ = generate(cold, size, position)
    label = size_label(size)
    case = _MEMO[tid] = {
        "id": tid,
        "type": "Depth recall (nominal %s)" % label,
        "system": SYSTEM,
        "prompt": "\n".join((opening, text, (WARM_QUESTION if warm else COLD_QUESTION))),
        "is_json": False,
        "max_tokens": MAX_OUTPUT_TOKENS,
        "prompt_tokens_est": estimate_tokens(size),
        "needle": code,
        "size": size,
        "position": position,
        "warm_probe": warm,
        # the cold family is what measures prefill: the flag (flag_warm_prefill) applies to it, never to the probes
        "cold_prefill": not warm,
        "validator": _validator(code, label, position),
    }
    return case


def _validator(code, size_label, position):
    """PASS when the answer carries the code, FAIL otherwise; both directions say the size and where the needle was,
    so a failure names the depth that was missed."""
    where = "nominal %s haystack, needle at %d%%" % (size_label, position)

    def validate(text, _metrics=None):
        if code in (text or ""):
            return True, "found the code (%s)" % where
        return False, "Failed: code %s not found (%s)." % (code, where)

    return validate


def warm_prefill_hit(metrics):
    """(cached_tokens, prompt_tokens) when a request cached more than WARM_CACHE_RATIO of its own prompt, else None:
    a cache hit, which makes any prefill figure from it meaningless."""
    prompt = metrics.get("prompt_tokens") or 0
    cached = metrics.get("cached_tokens")
    if not prompt or cached is None or cached <= WARM_CACHE_RATIO * prompt:
        return None
    return int(cached), int(prompt)


def warm_prefill_note(metrics):
    """The flag line for a warm hit, or None when the request was cold as intended."""
    hit = warm_prefill_hit(metrics)
    if not hit:
        return None
    return "cache hit, not a cold prefill (cached %d of %d prompt tokens)" % hit


def flag_warm_prefill(tc, metrics):
    """After grading, mark a cold depth case whose server reported a warm prefix: a `warm_prefill` note is added
    (once, so a regrade does not repeat it), the reason is the notes joined, and a PASS becomes a WARN because the
    prefill figure is a bad measurement. A FAIL stays a FAIL: a missed code is the stronger finding. The warm probes
    measure the cache hit on purpose, so they are never flagged."""
    if not tc.get("cold_prefill") or "error" in metrics or metrics.get("eval_result") == "SKIP":
        return
    note = warm_prefill_note(metrics)
    if note:
        if "notes" in metrics:
            notes = list(metrics["notes"])
        else:  # a result graded before notes existed: keep its reason as the validator's note
            notes = grading.notes_from_reason(metrics.get("eval_result"), metrics.get("fail_reason"), validator=True)
        notes = grading.dedupe_notes(notes + [grading.make_note("warm_prefill", note)])
        metrics["notes"] = notes
        metrics["fail_reason"] = grading.notes_text(notes)
        if metrics.get("eval_result") == "PASS":
            metrics["eval_result"] = "WARN"


def regrade(results):
    """Grade the stored results of a depth state again with the case's own validator, as the live run did (results of
    other cases, errors and SKIPs keep their verdicts). `results` {case id: metrics} is changed in place, and the
    warm-prefill flag is applied again, so a cold case's note and WARN survive it. Only the ids in the state are
    built, which for a whole family is about 4 MB of text."""
    for cid, m in results.items():
        if m.get("error") or m.get("eval_result") == "SKIP":
            continue
        tc = build_case(cid)  # None for an id that is not one of ours
        if tc is not None:
            grade_into(tc, m)
            flag_warm_prefill(tc, m)
