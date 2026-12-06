"""Depth cases (--suite depth): generated needle-at-depth prompts at eleven nominal sizes, graded by validators alone
(no judge model), the same grading as smoke, sanity and toolcall (smoke.evaluate_response).

A case is a large generated operations log with one line carrying a code, planted at 10%, 50% or 90% of the text,
and one question asking for that code. Sizes: 8k, 16k, 32k, 64k, 128k, 192k, 256k, 384k, 512k, 768k and 1M tokens
(k = 1024). Ids `DP_008K_P10` … `DP_1024K_P90`; `--depth-warm` adds the probe family `DW_...`: a follow-up turn
on each cold case — the cold messages unchanged, an assistant "Noted.", then the warm question — whose time to
first token is the cached floor at that depth. The follow-up shape is deliberate: a hybrid server resumes only from
its saved replay page, so a probe that diverged before the page would recompute the whole prompt and measure a
second cold prefill instead (PROBE_CACHE_RATIO and cold_probe_note flag those).

The sizes are nominal. The standard library has no tokenizer, so a prompt is sized by characters at
HAYSTACK_CHARS_PER_TOKEN (3.2) with SIZE_MARGIN below the nominal size, and the case carries that estimate as
`prompt_tokens_est`; the report calls a size by its nominal name and shows the prompt tokens the server actually
reported.

The case keeps its thinking-off answer cap (MAX_OUTPUT_TOKENS); what a run sends and reserves is `answer_budget`
(thinking on sends 4096), applied by the runner, so the memoised case never holds a run's setting.

Cases are built on demand (`build_case`): the 192k case is about 700 KB of text and 1M is about 3 MB, so none of it
may exist at import, and a case over MEMO_MAX_PROMPT_CHARS is generated, returned and dropped instead of kept. The
registry (bench/cases/__init__.py) keeps the memo.

Every case starts with a case-unique opening line and is generated from a seed derived from its own id, so two
cases of the same size share no prefix: the suite measures cold prefill, and a shared prefix would let the server's
prefix cache hide it (see flag_warm_prefill).
"""

import hashlib
import math
import random
import re

from . import grading
from .smoke import grade_into

# Sizing: characters at HAYSTACK_CHARS_PER_TOKEN per token, SIZE_MARGIN under the nominal size. Nominal, never
# counted: `prompt_tokens_est` is the estimate, the truth is the prompt tokens the server reports. 3.2, below the
# generic ratio, because a tokenizer that counts one token per digit (Qwen) turns a numeric log into more tokens than
# 3.5 characters each; the haystack's lines keep digits under 6% of the text for the same reason.
HAYSTACK_CHARS_PER_TOKEN = 3.2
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


# A depth request's prefill is the measurement, and at 1M nominal it is hours on a slow server: the transport's fixed
# caps would cut it as a runaway. The case carries the seconds its prompt may take (`prefill_seconds`, read by
# bench/transport.time_budget): the size estimate at PREFILL_FLOOR_TOK_S with PREFILL_SAFETY over it, never under
# MIN_PREFILL_SECONDS -- a floor far below any real server, so the cap catches a request that never answers and
# nothing else. The answer clock is a run setting (ANSWER_SECONDS with thinking off, the replay reserve with it on,
# picked by the runner); the memoised case never holds it.
PREFILL_FLOOR_TOK_S = 100
PREFILL_SAFETY = 1.5
MIN_PREFILL_SECONDS = 600
ANSWER_SECONDS = 120


def prefill_seconds(tokens):
    """The seconds a request of `tokens` prompt tokens is allowed to prefill before its first token."""
    return max(MIN_PREFILL_SECONDS, math.ceil(tokens * PREFILL_SAFETY / PREFILL_FLOOR_TOK_S))


BASE_SIZES = (8192, 16384, 32768, 65536, 131072, 196608)  # the default depth run's six sizes, 18 cases
SIZES = BASE_SIZES + (262144, 393216, 524288, 786432,
                      1048576)  # + the large tier up to 1M (the depth-1m presets); nominal prompt tokens, k = 1024
POSITIONS = (10, 50, 90)  # where the needle line sits, as a fraction of the text

# The three tiers the depth presets run: base is the default 18-case selection, 1m the 11 sizes at 50% only,
# 1m-full all 33 cases. A context limit never filters a size out of a tier: it is a SKIP row at run time.
DEPTH_TIERS = {
    "base": (BASE_SIZES, POSITIONS),
    "1m": (SIZES, (50,)),
    "1m-full": (SIZES, POSITIONS),
}

COLD_CODE, WARM_CODE = "DP", "DW"  # the id prefixes: DP_008K_P10, and its cached probe DW_008K_P10
ID_RE = re.compile(r"^(DP|DW)_(\d{3,4})K_P(\d{2})$")  # 1024K is four digits; every shipped id is three

# The suite's key (bench/presets.SUITES, CASE_SUITES): what a state header records and what the report block looks for.
SUITE = "depth"

# A cache hit is a bad measurement of a cold prefill, not a wrong answer: cached_tokens over this share of the
# prompt makes the case a WARN with a `warm_prefill` note (a missed code stays a FAIL).
WARM_CACHE_RATIO = 0.10

# A probe is a bad measurement of the cached floor when the server did not serve it from cache: cached_tokens
# under this share of the prompt makes the probe a WARN with a `cold_probe` note (a missed code stays a FAIL).
# No cache figures at all (cached_tokens None) flags nothing: there is nothing to judge.
PROBE_CACHE_RATIO = 0.80

SYSTEM = ("You read operations logs. Answer with exactly what is asked for and nothing else: no preamble, no "
          "explanation, no markdown.")

COLD_QUESTION = "\n\nWhich handover code appears in the log above? Answer with the code and nothing else."
WARM_QUESTION = "\n\nRead the log above once more and repeat only the handover code it contains, on a line of its own."

# The probe's assistant turn: the cold case ends with the cold question, and the probe answers it with this
# before asking the warm question, so the cold prompt stays a complete prefix of the probe.
PROBE_REPLY = "Noted."

# One opening line per case (33 of them): the first line of every prompt differs, so consecutive cases cannot share a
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
    "Verity Quay ferry office duty log, tide by tide, with the mooring notes.",
    "Grimsby Fold warehouse dispatch book, one page per departure, signatures included.",
    "Oakmoor clinic supply register, cold chain items and the temperature checks.",
    "Bramford canal lock keeper's book, passages, waits and the gate repairs.",
    "Wexley Hollow farm store account book, seed, feed and the deliveries signed for.",
    "Duntarvan mine surface ledger, shifts, haulage and the incident notes at the back.",
    "Northgate cold store temperature rounds, every hour of the week, initials required.",
    "Kestrel Bay fish market auction sheet, lots, weights and the unsold lines kept.",
    "Larkspur Yard brake and signal test book, weekly, with the failed items listed.",
    "Tidewater returns desk log, what came back, why, and where it was sent.",
    "Ashvale substation switching sheet, operations in order, with the permits noted.",
    "Cobalt Field packing hall daily sheet, lines, output and the rejects by reason.",
    "Rillington fuel depot gauging book, tanks, dips and the deliveries reconciled.",
    "Marrow Lane records centre accession list, boxes, dates and the condition notes.",
    "Seabank water bus timetable book, amendments, cancellations and the staff notes.",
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
_WATCHES = ("first watch", "morning watch", "forenoon watch", "afternoon watch", "dog watch", "evening watch",
            "middle watch", "night watch", "early shift", "late shift", "dawn watch")
_REMARKS = ("nothing to add", "nothing more", "lead was told", "see next round", "all put back", "papers in the tray",
            "usual gate delay", "quiet by the end", "put aside")
_BANDS = ("A", "B", "C", "D", "E")
_CODE_WORDS = ("AMBER", "COBALT", "IVORY", "OCHRE", "SEPIA", "UMBER", "VERDIGRIS", "AZURE")
_CODE_TAILS = ("HERON", "KETTLE", "MARLIN", "OXBOW", "PLAIT", "QUARRY", "RIVET", "SPUR", "TALLOW", "VESEL")

# The shape of a needle code, published because the mock server answers a depth prompt by searching the prompt for it
# (tools/mock_server.py): the canned answer and the validator then cannot disagree. The filler never builds it.
CODE_RE = re.compile(r"\b[A-Z]{3,10}-\d{4}-[A-Z]{3,10}\b")


def size_label(size):
    """The nominal size the report calls a case by: 65536 -> '64k', 1048576 -> '1M'."""
    k = size // 1024
    return "%dM" % (k // 1024) if k >= 1024 and k % 1024 == 0 else "%dk" % k


def target_chars(size):
    """How many characters of haystack a nominal size asks for: the margin under the nominal tokens, in characters."""
    return int(size * SIZE_MARGIN * HAYSTACK_CHARS_PER_TOKEN)


def estimate_tokens(chars):
    """The tokens a prompt of `chars` characters (system text included) is estimated at (`prompt_tokens_est`)."""
    return math.ceil(chars / HAYSTACK_CHARS_PER_TOKEN)


def _seed(tid):
    """A seed that does not move between runs, Python versions or processes: `hash` is salted per interpreter, so the
    id's digest is the seed instead."""
    return int.from_bytes(hashlib.sha256(tid.encode("utf-8")).digest()[:8], "big")


def _name(rng):
    return "%s %s" % (rng.choice(_FIRST), rng.choice(_LAST))


def _stamp(rng):
    return "%02d:%02d:%02d" % (rng.randint(0, 23), rng.randint(0, 59), rng.randint(0, 59))


def _watch(rng):
    return rng.choice(_WATCHES)


def _line(rng, n):
    """One log/notes line of the haystack: one of a dozen shapes, every slot drawn from this case's stream, with an
    entry number so the text reads as an ordered record rather than a wall of words. Each shape carries at most two
    short numbers and the rest is words, so digits stay a few percent of the text (see HAYSTACK_CHARS_PER_TOKEN)."""
    kind = rng.randrange(12)
    pick = rng.choice
    if kind == 0:
        return "In the %s, %s %d %s %s, queue %s; %s" % (
            _watch(rng), pick(_UNITS), rng.randint(1, 48), pick(_ITEMS), pick(_ACTIONS), pick(_STATUS),
            pick(_REMARKS))
    if kind == 1:
        return "Rotation of %s at %s covered the site; next check in the %s, %s on call." % (
            _name(rng), pick(_PLACES), _watch(rng), pick(_ROLES))
    if kind == 2:
        return "Weighbridge at %s booked %s in and %s out in the %s; %s, seal checked." % (
            pick(_PLACES), pick(_ITEMS), pick(_ITEMS), _watch(rng), pick(_STATUS))
    if kind == 3:
        return "Ticket from the %s: %s the %s at %s by next shift; %s." % (
            pick(_ROLES), pick(_ACTIONS), pick(_UNITS), pick(_PLACES), pick(_REMARKS))
    if kind == 4:
        return "Maintenance on the %s at %s: %s, parts at the %s store; bay %d free." % (
            pick(_UNITS), pick(_PLACES), pick(_ACTIONS), pick(_PLACES), rng.randint(1, 24))
    if kind == 5:
        return "Entry %d - %s of %s says the %s drifted in the %s; %s signed off." % (
            n, _name(rng), pick(_PLACES), pick(_UNITS), _watch(rng), _name(rng))
    if kind == 6:
        return "Invoiced %s from %s in the %s: most settled, %d disputed, %s signed the rest." % (
            pick(_ITEMS), pick(_PLACES), _watch(rng), rng.randint(1, 9), _name(rng))
    if kind == 7:
        return "Count of %s in the %s %d agrees, %s, reconciled by %s in the %s." % (
            pick(_ITEMS), pick(_UNITS), rng.randint(1, 48), pick(_STATUS), _name(rng), _watch(rng))
    if kind == 8:
        return "%s log for %s, %d samples in the %s, within tolerance, %s." % (
            pick(_ROLES).capitalize(), pick(_PLACES), rng.randint(2, 90), _watch(rng), pick(_STATUS))
    if kind == 9:
        return "Round for %s in the %s: %s, notes left by %s for the %s." % (
            pick(_PLACES), _watch(rng), pick(_ACTIONS), _name(rng), pick(_ROLES))
    if kind == 10:
        return "Shipment of %s left %s in the %s; signed by %s, %d %s short." % (
            pick(_ITEMS), pick(_PLACES), _watch(rng), _name(rng), rng.randint(0, 9), pick(_ITEMS))
    return "Sensor in %s read steady in the %s; %s, band %s, read by %s." % (
        pick(_PLACES), _watch(rng), pick(_STATUS), pick(_BANDS), _name(rng))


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


def case_ids(warm=False, tier="base"):
    """All the ids of the tier's family (or both families, cold then its probe, in run order)."""
    sizes, positions = DEPTH_TIERS[tier]
    out = []
    for size in sizes:
        for position in positions:
            out.append(case_id(size, position))
            if warm:
                out.append(case_id(size, position, warm=True))
    return out


def case_count(warm=False, tier="base"):
    """How many cases the tier's family has, without building any of them."""
    return len(case_ids(warm, tier))


_MEMO = {}

# The memo keeps a case for the life of the process and a run sends every case once, so a case whose prompt is longer
# than this is generated, returned and dropped instead of kept: the large tier is 3 MB of text at 1M nominal and a
# whole family of them would pile up in a regrade for no second use. The base tier (about 700 KB at 192k) is kept.
MEMO_MAX_PROMPT_CHARS = 1 << 20


def built():
    """The cases built so far, by id: empty until something asks for a case (the memo, for tests and introspection)."""
    return _MEMO


def build_case(tid):
    """The case dict of a depth id, generated on demand: `smoke.build_messages` finds the text in `prompt` (the
    cold case) or in `messages` (the warm probe, a follow-up turn on it), so nothing is built until the request is
    sent, and only for the case being sent. Memoised, unless it is longer than MEMO_MAX_PROMPT_CHARS (see the
    constant). None for an id this suite does not have."""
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
    prompt = "\n".join((opening, text, COLD_QUESTION))
    case = {
        "id": tid,
        "type": "Depth recall (nominal %s)" % label,
        "system": SYSTEM,
        "is_json": False,
        "max_tokens": MAX_OUTPUT_TOKENS,
        "prefill_seconds": prefill_seconds(estimate_tokens(target_chars(size))),
        "needle": code,
        "size": size,
        "position": position,
        "warm_probe": warm,
        # the cold family is what measures prefill: the flag (flag_warm_prefill) applies to it, never to the probes
        "cold_prefill": not warm,
        "validator": _validator(code, label, position),
    }
    if warm:
        # The probe is a follow-up turn on the cold case, not a re-asked question: the cold prompt is a user
        # message of its own (byte for byte, the replay page included), then the reply, then the warm question.
        # A server that resumes from its saved state can then serve the probe from cache; a probe that only
        # swapped the question diverges before the page and recomputes everything (flag_cold_probe says so).
        messages = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": PROBE_REPLY},
                    {"role": "user", "content": WARM_QUESTION.strip()}]
        case["messages"] = messages
        case["prompt_tokens_est"] = estimate_tokens(sum(len(m["content"]) for m in messages))
        memo_chars = sum(len(m["content"]) for m in messages)
    else:
        case["prompt"] = prompt
        case["prompt_tokens_est"] = estimate_tokens(len(SYSTEM) + len(prompt))
        memo_chars = len(prompt)
    if memo_chars <= MEMO_MAX_PROMPT_CHARS:
        _MEMO[tid] = case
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


def _cache_figures(metrics):
    """(cached_tokens, prompt_tokens) when the server reported both, else None: the two depth cache flags judge the
    same figures from opposite ends — a cold prefill is a bad measurement when it cached a lot, a probe when it
    cached little."""
    prompt = metrics.get("prompt_tokens") or 0
    cached = metrics.get("cached_tokens")
    if not prompt or cached is None:
        return None
    return cached, prompt


def warm_prefill_hit(metrics):
    """(cached_tokens, prompt_tokens) when a request cached more than WARM_CACHE_RATIO of its own prompt, else None:
    a cache hit, which makes any prefill figure from it meaningless."""
    figs = _cache_figures(metrics)
    if figs is None or figs[0] <= WARM_CACHE_RATIO * figs[1]:
        return None
    return int(figs[0]), int(figs[1])


def warm_prefill_note(metrics):
    """The flag line for a warm hit, or None when the request was cold as intended."""
    hit = warm_prefill_hit(metrics)
    if not hit:
        return None
    return "cache hit, not a cold prefill (cached %d of %d prompt tokens)" % hit


def cold_probe_note(metrics):
    """The flag line for a warm probe the server served cold, or None when it was served from cache or the server
    reported no cache figures at all (nothing can be judged then)."""
    figs = _cache_figures(metrics)
    if figs is None:
        return None
    cached, prompt = figs
    if cached >= PROBE_CACHE_RATIO * prompt:
        return None
    return "probe not served from cache (cached %d of %d prompt tokens)" % (int(cached), int(prompt))


def _flag(tc, metrics, family_key, note_fn, code):
    """Apply one depth cache flag after grading: the family's note once (a regrade does not repeat it), the reason
    is the notes joined, and a PASS becomes a WARN because the measurement behind the note is a bad one. A FAIL
    stays a FAIL: a missed code is the stronger finding."""
    if not tc.get(family_key) or "error" in metrics or metrics.get("eval_result") == "SKIP":
        return
    note = note_fn(metrics)
    if note:
        if "notes" in metrics:
            notes = list(metrics["notes"])
        else:  # a result graded before notes existed: keep its reason as the validator's note
            notes = grading.notes_from_reason(metrics.get("eval_result"), metrics.get("fail_reason"), validator=True)
        notes = grading.dedupe_notes(notes + [grading.make_note(code, note)])
        metrics["notes"] = notes
        metrics["fail_reason"] = grading.notes_text(notes)
        if metrics.get("eval_result") == "PASS":
            metrics["eval_result"] = "WARN"


def flag_cold_probe(tc, metrics):
    """After grading, mark a depth warm probe the server did not serve from cache: a `cold_probe` note is added
    (once, so a regrade does not repeat it), the reason is the notes joined, and a PASS becomes a WARN because the
    cached figure is a second cold prefill in disguise. A FAIL stays a FAIL: a missed code is the stronger finding.
    The cold cases measure prefill on purpose, so flag_warm_prefill is their flag, never this one."""
    _flag(tc, metrics, "warm_probe", cold_probe_note, "cold_probe")


def thinking_stop(tc, metrics, thinking):
    """The reason to send no more depth cases, or None. Thinking off (the suite's default) caps the answer at
    MAX_OUTPUT_TOKENS for one code; a model that reasons anyway spends the cap thinking, and every later case would end
    the same way after its whole prefill (an hour by 128k). So the first answer cut in thinking stops the run, and the
    cases left say what to change instead of being sent."""
    if "needle" not in tc or thinking in (True, "on") or metrics.get("cut_in") != "thinking":
        return None
    used = metrics.get("reasoning_tokens") or metrics.get("tokens")
    return "not sent: %s reasoned with thinking off (%s of %s tokens); run with --thinking on" % (
        tc["id"], used if used is not None else "?", metrics.get("tokens") or MAX_OUTPUT_TOKENS)


def flag_warm_prefill(tc, metrics):
    """After grading, mark a cold depth case whose server reported a warm prefix: a `warm_prefill` note is added
    (once, so a regrade does not repeat it), the reason is the notes joined, and a PASS becomes a WARN because the
    prefill figure is a bad measurement. A FAIL stays a FAIL: a missed code is the stronger finding. The warm probes
    measure the cache hit on purpose, so they are never flagged."""
    _flag(tc, metrics, "cold_prefill", warm_prefill_note, "warm_prefill")


def regrade(results):
    """Grade the stored results of a depth state again with the case's own validator, as the live run did (results of
    other cases, errors and SKIPs keep their verdicts). `results` {case id: metrics} is changed in place, and the
    warm-prefill and cold-probe flags are applied again, so a cold case's note and a probe's note and WARN survive
    it. Only the ids in the state are built, one at a time, and a large case is not kept (MEMO_MAX_PROMPT_CHARS)."""
    for cid, m in results.items():
        if m.get("error") or m.get("eval_result") == "SKIP":
            continue
        tc = build_case(cid)  # None for an id that is not one of ours
        if tc is not None:
            grade_into(tc, m)
            flag_warm_prefill(tc, m)
            flag_cold_probe(tc, m)
