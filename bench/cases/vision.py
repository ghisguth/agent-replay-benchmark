"""The vision suite (--suite vision): five cases whose user message carries synthetic PNG images (bench/cases/
vision_img.py), so a server or a model that takes no images, a missing projector, swapped colour channels or a
dropped second image shows up as one clear FAIL, or as one "vision not supported" refusal.

VS01 reads text (OCR), VS02 counts shapes by colour, VS03 reads a bar chart, VS04 a 3x3 letter grid, VS05 compares
two images. The images are flat, synthetic and deterministic: they check the image path and basic reading, not
photographic perception. Every expected answer is data in this module, read by the drawing, the validator and the
mock server alike. Validators are lenient on format (case, markdown, a fenced JSON) and strict on facts: a wrong
value is `expected X, got Y`.

The PNGs are drawn when a case is first built (`build_case`, memoised), never at import. After the first request the
server refuses for lack of image support (`transport.vision_refusal`), `refusal_stop` stops the run from sending the
others: they are SKIPs that say why. `ANSWER_CAP` is the token cap."""

import re

from ..utils import CHARS_PER_TOKEN, VISION_REFUSAL, safe_json, strip_code_fence
from . import smoke
from .vision_img import Canvas, data_uri, text_width

VISION_SUITE = "vision"

# max_tokens of every request, whatever --thinking says: a server may ignore the switch, and an answer cut in thinking
# would look like a vision bug. It goes in the run's `request_settings`, never into a case.
ANSWER_CAP = 2048

# The prompt-size estimate counts each image as this many tokens (marked `~` where shown), never its base64 text:
# above what common projectors spend on a picture this size, so the context check errs on the safe side.
IMAGE_TOKENS_EST = 1024

VISION_SYSTEM = "You look at images and answer exactly what is asked, in the format asked for."
BRIEF = "Answer briefly, with no preamble."

INK = (20, 20, 20)
PAPER = (246, 246, 242)
RED, BLUE, GREEN = (214, 39, 40), (31, 87, 214), (36, 160, 64)

# VS01: an alert screenshot with an error code and a port
OCR_CODE, OCR_PORT = "ERR-7492", "8443"

# VS02: nine filled shapes (kind, colour, centre x, centre y) on a 448x448 canvas
COLORS = {"red": RED, "blue": BLUE, "green": GREEN}
SHAPES = (
    ("circle", "red", 75, 75), ("square", "blue", 224, 75), ("triangle", "red", 373, 75),
    ("triangle", "green", 75, 224), ("circle", "blue", 224, 224), ("square", "red", 373, 224),
    ("square", "green", 75, 373), ("circle", "red", 224, 373), ("triangle", "blue", 373, 373),
)
COLOR_COUNTS = {c: sum(1 for s in SHAPES if s[1] == c) for c in COLORS}  # red 4, blue 3, green 2

# VS03: a bar chart, values on a 0-100 axis with a grid line every 20
BARS = (("AUTH", 20), ("DB", 45), ("CACHE", 90), ("QUEUE", 60), ("MAIL", 35))
ASKED_BAR = "QUEUE"
HIGHEST = max(BARS, key=lambda b: b[1])[0]
LOWEST = min(BARS, key=lambda b: b[1])[0]
ASKED_VALUE = dict(BARS)[ASKED_BAR]

# VS04: the letters of a 3x3 grid, row by row from the top. Only glyphs of the 5x7 font that cannot be taken for
# another (no W, M, N, Q, O, D, B, I, nothing like a digit), so a wrong answer is a layout error, not a misread glyph.
GRID = ("KAT", "ZEL", "HRY")
GRID_ANCHOR = "R"  # the second question asks for the letter left of this one
TOP_RIGHT = GRID[0][2]
LEFT_OF_ANCHOR = next(row[row.index(GRID_ANCHOR) - 1] for row in GRID if GRID_ANCHOR in row)

# VS05: one status panel at two moments; one service changes
SERVICES = (("AUTH", "OK"), ("BILLING", "OK"), ("SEARCH", "OK"))
CHANGED_SERVICE, CHANGED_STATUS = "BILLING", "FAIL"

PROMPTS = {
    "VS01_OCR_CODE": "The image is a screenshot of an alert. Reply with exactly two lines:\n"
                     "CODE: <the error code shown>\nPORT: <the port number shown>\n" + BRIEF,
    "VS02_COLOR_COUNT": "Count the filled shapes in the image by colour (circles, squares and triangles all count). "
                        "Reply with only a JSON object of the form {\"red\": <n>, \"blue\": <n>, \"green\": <n>}. "
                        + BRIEF,
    "VS03_BAR_CHART": "The image is a bar chart. Reply with exactly three lines:\n"
                      "HIGHEST: <label of the tallest bar>\nLOWEST: <label of the shortest bar>\n"
                      "%s: <the value of the %s bar, read off the axis>\n" % (ASKED_BAR, ASKED_BAR) + BRIEF,
    "VS04_GRID_LETTERS": "The image is a 3x3 grid with one letter in each cell. Reply with exactly two lines:\n"
                         "TOP RIGHT: <the letter in the top-right cell>\n"
                         "LEFT OF %s: <the letter in the cell directly left of the letter %s>\n"
                         % (GRID_ANCHOR, GRID_ANCHOR) + BRIEF,
    "VS05_MULTI_IMAGE_DIFF": "The two images show the same status panel at two moments: image 1 first, image 2 "
                             "later. Exactly one service changed. Reply with exactly two lines:\n"
                             "SERVICE: <name of the service that changed>\nSTATUS: <its status in image 2>\n" + BRIEF,
}
CASE_IDS = tuple(PROMPTS)

# The image sizes of each case (width, height), in the order they are sent: multiples of 28 and 32 pixels.
IMAGE_SIZES = {
    "VS01_OCR_CODE": ((560, 280),),
    "VS02_COLOR_COUNT": ((448, 448),),
    "VS03_BAR_CHART": ((560, 364),),
    "VS04_GRID_LETTERS": ((448, 448),),
    "VS05_MULTI_IMAGE_DIFF": ((336, 224), (336, 224)),
}

# The right reply to each case, in the format its prompt asks for (the mock server sends these).
ANSWERS = {
    "VS01_OCR_CODE": "CODE: %s\nPORT: %s" % (OCR_CODE, OCR_PORT),
    "VS02_COLOR_COUNT": "{%s}" % ", ".join('"%s": %d' % kv for kv in COLOR_COUNTS.items()),
    "VS03_BAR_CHART": "HIGHEST: %s\nLOWEST: %s\n%s: %d" % (HIGHEST, LOWEST, ASKED_BAR, ASKED_VALUE),
    "VS04_GRID_LETTERS": "TOP RIGHT: %s\nLEFT OF %s: %s" % (TOP_RIGHT, GRID_ANCHOR, LEFT_OF_ANCHOR),
    "VS05_MULTI_IMAGE_DIFF": "SERVICE: %s\nSTATUS: %s" % (CHANGED_SERVICE, CHANGED_STATUS),
}

TYPES = {
    "VS01_OCR_CODE": "Vision (OCR)",
    "VS02_COLOR_COUNT": "Vision (colour count)",
    "VS03_BAR_CHART": "Vision (bar chart)",
    "VS04_GRID_LETTERS": "Vision (3x3 grid)",
    "VS05_MULTI_IMAGE_DIFF": "Vision (two images)",
}


def is_case_id(tid):
    return tid in PROMPTS


# --- drawing ---------------------------------------------------------------------------------------------------

def _draw_ocr():
    c = Canvas(560, 280, PAPER)
    c.rect(0, 0, 560, 64, RED)
    c.text(40, 18, "SERVICE ALERT", 4, PAPER)
    c.text(40, 110, "ERROR CODE: " + OCR_CODE, 4, INK)
    c.text(40, 180, "PORT: " + OCR_PORT, 4, INK)
    return [c]


def _draw_colors():
    c = Canvas(448, 448, PAPER)
    for kind, color, x, y in SHAPES:
        rgb = COLORS[color]
        if kind == "circle":
            c.circle(x, y, 46, rgb)
        elif kind == "square":
            c.rect(x - 44, y - 44, x + 44, y + 44, rgb)
        else:
            c.triangle((x, y - 48), (x - 52, y + 44), (x + 52, y + 44), rgb)
    return [c]


def _draw_chart():
    c = Canvas(560, 364, PAPER)
    left, right, top, bottom = 70, 540, 30, 310
    per_unit = (bottom - top) / 100.0
    for v in range(0, 101, 20):
        y = bottom - round(v * per_unit)
        c.rect(left, y, right, y + 1, (190, 190, 190))
        c.text(60 - text_width(str(v), 2), y - 7, str(v), 2, INK)
    c.rect(left, top, left + 2, bottom + 1, INK)
    c.rect(left, bottom, right, bottom + 2, INK)
    slot = (right - left) // len(BARS)
    for i, (label, value) in enumerate(BARS):
        mid = left + i * slot + slot // 2
        c.rect(mid - 25, bottom - round(value * per_unit), mid + 25, bottom, BLUE)
        c.text(mid - text_width(label, 2) // 2, bottom + 12, label, 2, INK)
    return [c]


def _draw_grid():
    c = Canvas(448, 448, PAPER)
    cell = 140
    c.grid(14, 14, 3, 3, cell, INK, 4)
    for row, letters in enumerate(GRID):
        for col, ch in enumerate(letters):
            c.text(14 + col * cell + (cell - text_width(ch, 10)) // 2, 14 + row * cell + 37, ch, 10, INK)
    return [c]


def _panel(n, services):
    c = Canvas(336, 224, PAPER)
    c.text(20, 14, "STATUS [%d]" % n, 3, INK)
    for i, (name, status) in enumerate(services):
        y = 64 + 52 * i
        c.rect(20, y, 44, y + 24, GREEN if status == "OK" else RED)
        c.text(56, y + 2, name, 3, INK)
        c.text(220, y + 2, status, 3, INK)
    return c


def _draw_diff():
    later = tuple((name, CHANGED_STATUS if name == CHANGED_SERVICE else status) for name, status in SERVICES)
    return [_panel(1, SERVICES), _panel(2, later)]


DRAW = {
    "VS01_OCR_CODE": _draw_ocr,
    "VS02_COLOR_COUNT": _draw_colors,
    "VS03_BAR_CHART": _draw_chart,
    "VS04_GRID_LETTERS": _draw_grid,
    "VS05_MULTI_IMAGE_DIFF": _draw_diff,
}


def images(tid):
    """The PNG bytes of a case's images, in the order they are sent (drawn now, not memoised)."""
    return [canvas.png() for canvas in DRAW[tid]()]


# --- grading -----------------------------------------------------------------------------------------------------

_SEP = r"[\s:=*_`'\"]*"


def _labelled(text, label, value):
    """The value after the last `label` in `text` (case and markdown around the label do not matter), or None."""
    found = re.findall(r"\b%s\b%s(%s)" % (label, _SEP, value), text, re.IGNORECASE)
    return found[-1] if found else None


def _compare(name, expected, got):
    """None when `got` is `expected` (ignoring case), else `expected <name> X, got Y`."""
    if got is not None and got.upper() == str(expected).upper():
        return None
    return "expected %s %s, got %s" % (name, expected, got if got is not None else "nothing")


def _result(errors):
    errors = [e for e in errors if e]
    return (False, "; ".join(errors)) if errors else (True, "")


def check_ocr(text, _metrics=None):
    code_re = r"[A-Z]{2,5}[ \t]*-[ \t]*\d{2,6}"
    code = _labelled(text, "code", code_re)
    if code is None:  # no CODE label: any code-shaped word
        found = re.findall(r"\b%s\b" % code_re, text, re.IGNORECASE)
        code = found[-1] if found else None
    code = re.sub(r"\s", "", code).upper() if code else None
    return _result([_compare("code", OCR_CODE, code), _compare("port", OCR_PORT, _labelled(text, "port", r"\d+"))])


def _json_object(text):
    for candidate in (text, strip_code_fence(text)):
        obj = safe_json(candidate.strip())
        if isinstance(obj, dict):
            return {str(k).strip().lower(): v for k, v in obj.items()}
    return None


def check_colors(text, _metrics=None):
    obj = _json_object(text)
    if obj is None:
        return False, "expected a JSON object with the red, blue and green counts, got %r" % text.strip()[:40]
    errors = []
    for color, n in COLOR_COUNTS.items():
        got = obj.get(color)
        errors.append(_compare(color, n, None if got is None or isinstance(got, bool) else str(got).strip()))
    return _result(errors)


def check_chart(text, _metrics=None):
    word = r"[A-Za-z]+"
    return _result([
        _compare("highest", HIGHEST, _labelled(text, "highest", word)),
        _compare("lowest", LOWEST, _labelled(text, "lowest", word)),
        _compare(ASKED_BAR, ASKED_VALUE, _labelled(text, ASKED_BAR, r"\d+")),
    ])


def check_grid(text, _metrics=None):
    letter = r"[A-Za-z](?![A-Za-z])"
    return _result([
        _compare("top right", TOP_RIGHT, _labelled(text, r"top[\s-]*right", letter)),
        _compare("left of %s" % GRID_ANCHOR, LEFT_OF_ANCHOR,
                 _labelled(text, r"left[\s-]+of[\s-]+%s" % GRID_ANCHOR, letter)),
    ])


def check_diff(text, _metrics=None):
    word = r"[A-Za-z]+"
    return _result([_compare("service", CHANGED_SERVICE, _labelled(text, "service", word)),
                    _compare("status", CHANGED_STATUS, _labelled(text, "status", word))])


VALIDATORS = {
    "VS01_OCR_CODE": check_ocr,
    "VS02_COLOR_COUNT": check_colors,
    "VS03_BAR_CHART": check_chart,
    "VS04_GRID_LETTERS": check_grid,
    "VS05_MULTI_IMAGE_DIFF": check_diff,
}


def estimate_tokens(tid):
    """The prompt tokens of a case, estimated: its text at CHARS_PER_TOKEN plus IMAGE_TOKENS_EST per image."""
    text = len(VISION_SYSTEM) + len(PROMPTS[tid])
    return int(text / CHARS_PER_TOKEN) + IMAGE_TOKENS_EST * len(IMAGE_SIZES[tid])


# A case without its messages: what grading needs, built at import without drawing anything.
SPECS = {tid: {
    "id": tid,
    "type": TYPES[tid],
    "system": VISION_SYSTEM,
    "prompt": PROMPTS[tid],  # the text part only: nothing that shows a prompt shows an image
    "is_json": False,  # the validator reads fenced JSON itself, so a fence is not a WARN
    "images": IMAGE_SIZES[tid],
    "prompt_tokens_est": estimate_tokens(tid),
    "validator": VALIDATORS[tid],
} for tid in CASE_IDS}

_BUILT = {}


def built():
    """The cases built so far, by id (the memo: empty until a case is asked for)."""
    return _BUILT


def build_case(tid):
    """The case dict of a vision id with its `messages` (system, then one user message of the text part and the
    image parts), drawn on first use and memoised; None for an id this suite does not have."""
    case = _BUILT.get(tid)
    if case is None and tid in SPECS:
        parts = [{"type": "text", "text": PROMPTS[tid]}]
        parts += [{"type": "image_url", "image_url": {"url": data_uri(png)}} for png in images(tid)]
        case = _BUILT[tid] = dict(SPECS[tid], messages=[{"role": "system", "content": VISION_SYSTEM},
                                                       {"role": "user", "content": parts}])
    return case


def refusal_stop(tc, metrics):
    """The reason to send no more vision cases, or None: the server refused this case's images as unsupported
    (`transport.vision_refusal`), and every other case would be refused the same way."""
    if tc.get("id") not in SPECS or not str(metrics.get("error") or "").startswith(VISION_REFUSAL):
        return None
    return "not sent: the server refused the images of %s" % tc["id"]


def regrade(results):
    """Grade the stored results of a vision state again (see smoke.regrade_cases); draws nothing."""
    smoke.regrade_cases(SPECS, results)
