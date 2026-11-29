"""Report output: the two formats (`tui` box-drawing tables with colors, `markdown`), as blocks that both render.

A block is a markdown-ish string (a `#`/`##`/`###` heading, a paragraph, a `- ` list), a `Line` (a paragraph with
its own markdown and terminal forms), a `Note` (a one-line footnote), or a `Table`. `blocks_markdown` joins them into
valid markdown (tables have a header separator row); `blocks_tui` draws the tables with box characters and the
headings colored.

Table cells are strings or `Cell`s, a string with a style: `id` (bold in markdown, white in the terminal), `bold`,
`dim` (italic / dim: secondary values, units), `code` (inline code / cyan), `good` and `bad` (a delta: bold /
italic in markdown, green / red in the terminal), `pass` `warn` `fail` `skip` (verdicts). A `Cell` may carry a
separate markdown form (`md=`), e.g. tool names in code.

Colors follow the usual rules: none when the output is not a terminal, none with NO_COLOR set, none in markdown.
"""

import os
import re
import shutil
import sys

from . import colors, glyphs, paths
from .colors import Clr
from .fmt import (
    cw,
    fit,
    term_limit,
    vlen,
)

_cw = cw
CHAT_FORMATS = ("chat", "chat-compact")  # a transcript of the replay, then the tables
FORMATS = ("tui", "markdown", "json", "html") + CHAT_FORMATS
STDERR_CHATTER = ("markdown", "json", "html") + CHAT_FORMATS  # formats whose stdout is a document: chatter to stderr
_format = "tui"


_nerd_font = None  # None: follow REPLAY_BENCH_NERD_FONT (off when unset)


def set_nerd_font(on):
    """--icons: True turns Nerd Font icons on, --no-nerd-font: False keeps plain Unicode, None follows the environment."""
    global _nerd_font
    _nerd_font = None if on is None else bool(on)


_all_anomalies = False  # --all-anomalies: the anomaly list keeps every WARN under the kinds table


def set_all_anomalies(on):
    """--all-anomalies: True keeps the whole anomaly list when the "Anomalies by kind" table shows."""
    global _all_anomalies
    _all_anomalies = bool(on)


def all_anomalies():
    """Whether the anomaly list shows every WARN and FAIL request instead of the kinds table's examples."""
    return _all_anomalies


def _icons_wanted():
    if _nerd_font is not None:
        return _nerd_font
    return bool(glyphs.env_setting())


def configure(fmt="tui", stream=None):
    """Select the report format and set colors (and Nerd Font icons) for `stream` (default stdout)."""
    global _format
    if fmt not in FORMATS:
        raise ValueError("unknown report format %r (choose from %s)" % (fmt, ", ".join(FORMATS)))
    _format = fmt
    stream = stream if stream is not None else sys.stdout
    colors.configure(fmt not in ("markdown", "json", "html") and color_ok(stream))
    glyphs.configure(fmt in CHAT_FORMATS and _icons_wanted() and color_ok(stream))
    colors.configure_live(color_ok(sys.stderr))
    glyphs.configure_live(_icons_wanted() and color_ok(sys.stderr))


def color_ok(stream):
    """True when `stream` is a terminal and NO_COLOR is not set."""
    if os.environ.get("NO_COLOR"):
        return False
    try:
        return bool(stream.isatty())
    except (AttributeError, ValueError):
        return False


REPO = paths.ROOT


def rel_path(path):
    """A path relative to the repository when it is inside it (states/x.jsonl), else as given with home shown as ~."""
    ap = os.path.abspath(path)
    return os.path.relpath(ap, REPO) if ap.startswith(REPO + os.sep) else paths.tilde(path)


def current_format():
    return _format


def is_markdown():
    return _format == "markdown"


def is_json():
    """Return True when the configured report format is ``json``."""
    return _format == "json"


def is_html():
    """Return True when the configured report format is ``html``."""
    return _format == "html"


def is_chat():
    return _format in CHAT_FORMATS


def error(msg):
    """A user-facing error: one line on stderr."""
    print(f"error: {msg}", file=sys.stderr)


def warn(msg):
    """A warning that does not stop the run: one line on stderr."""
    print(f"warning: {msg}", file=sys.stderr)


def info(text="", **kw):
    """Chatter that is not part of the report (discovery, state path, errors): stdout in tui, stderr in markdown so
    that stdout stays a clean markdown document."""
    print(text, file=sys.stderr if _format in STDERR_CHATTER else sys.stdout, **kw)


DASH = "\u2013"
_STYLE_TUI = {"id": lambda: Clr.BLD + Clr.WHT, "bold": lambda: Clr.BLD, "dim": lambda: Clr.DIM,
              "code": lambda: Clr.CYN, "good": lambda: Clr.BGRN, "bad": lambda: Clr.BRED,
              "pass": lambda: Clr.BGRN, "warn": lambda: Clr.BYEL, "fail": lambda: Clr.BRED,
              "skip": lambda: Clr.DIM,
              "speed_good": lambda: Clr.BCYN, "speed_ok": lambda: Clr.BYEL, "speed_slow": lambda: Clr.RED,
              "cache_hi": lambda: Clr.BGRN, "cache_mid": lambda: Clr.BYEL, "cache_low": lambda: Clr.YEL,
              "cache_bad": lambda: Clr.RED}
_STYLE_MD = {"id": "**%s**", "bold": "**%s**", "dim": "*%s*", "code": "`%s`", "good": "**%s**", "bad": "*%s*",
             "fail": "**%s**", "skip": "*%s*"}



def table_width(w):
    """Display columns of a boxed table with column widths `w` (None: a dropped column)."""
    w = [x for x in w if x is not None]
    return sum(w) + 3 * len(w) + 1


def col_no_tail(rows, col_i, header_text):
    """Display width needed for column `col_i` after dropping dim cell tails."""
    return max([vlen(header_text)]
               + [vlen(r[col_i].head if isinstance(r[col_i], Cell) else str(r[col_i])) for r in rows])


def _squeeze(names, base, order, limit):
    """Narrow each (name, minimum) of `order` towards its minimum, in turn, until the table fits `limit`."""
    cur = list(base)
    for name, lo in order:
        for i in range(len(names)):
            if names[i] != name or cur[i] is None:
                continue
            over = table_width(cur) - limit
            if over > 0:
                cur[i] = max(min(lo, cur[i]), cur[i] - over)
    return cur


def _drop_entry(item, names, w, cur, limit, shrink):
    """Apply one `drop` entry to the widths `w` (in place): a (name, min) tuple narrows matching columns right to left
    while the table is too wide, a name drops matching columns right to left until it fits. Returns (the squeezed
    widths, whether they fit)."""
    if isinstance(item, tuple):
        name, lo = item
        for i in range(len(names) - 1, -1, -1):
            if names[i] == name and w[i] is not None and table_width(cur) > limit and w[i] > lo:
                w[i] = lo
                cur = _squeeze(names, w, shrink, limit)
        return cur, False
    for i in range(len(names) - 1, -1, -1):
        if names[i] == item and w[i] is not None:
            w[i] = None
            cur = _squeeze(names, w, shrink, limit)
            if table_width(cur) <= limit:
                return cur, True
    return cur, False


def _shave_widest(cur, limit):
    """Last resort: take one column at a time off the widest column until the table fits."""
    while table_width(cur) > limit:
        live = [i for i, x in enumerate(cur) if x is not None and x > 1]
        if not live:
            break
        cur[max(live, key=lambda i: cur[i])] -= 1
    return cur


def fit_columns(header, w, limit, shrink=(), drop=(), late=()):
    """Column widths `w` made to fit `limit` display columns, never wider: each (name, minimum) of `shrink` is narrowed
    towards its minimum in turn; when that is not enough the `drop` entries run one by one — a `(name, min)` tuple
    shrinks matching columns (dropping dim tails) and a column name drops matching columns from right to left (width
    None), the `shrink` columns getting their room back after each; only then `late` shrinks. Last resort: shave the
    widest column."""
    w = list(w)
    if not limit:
        return w
    names = list(header)
    cur = _squeeze(names, w, shrink, limit)
    for item in drop:
        if table_width(cur) <= limit:
            return cur
        cur, fits = _drop_entry(item, names, w, cur, limit, shrink)
        if fits:
            return cur
    return _shave_widest(_squeeze(names, cur, late, limit), limit)


class Cell(str):
    """A table cell: the plain text, a style, optionally its own markdown form, an optional droppable `tail`
    rendered dim in the terminal and omitted when the column narrows, and optional `parts` for column alignment."""

    def __new__(cls, text="", style="", md=None, tail="", parts=None):
        head, tail = str(text), str(tail or "")
        obj = super().__new__(cls, head + tail)
        obj.head, obj.tail = head, tail
        obj.style, obj.md_text = style, md
        obj.parts = parts
        return obj

    def parts_text(self, pw):
        """Return ``(head, tail)`` padded to column part widths ``pw`` = ``(pct_w, ci_w, extra_w, k_w, n_w)``."""
        pct_w, ci_w, extra_w, k_w, n_w = pw
        pct, ci, extra, count = self.parts
        head = pct.rjust(pct_w)
        tail = (" " + ci.rjust(ci_w)) if ci else ""
        if extra:
            tail += " \u00b7 " + extra.rjust(extra_w)
        if count is not None:
            k, n = count
            tail += " \u00b7 " + k.rjust(k_w) + "/" + n.ljust(n_w)
        return head, tail

    def markdown(self, pw=None):
        if self.md_text is not None:
            return self.md_text.replace("|", "\\|").replace("\n", " ")
        head, tail = self.parts_text(pw) if (pw and self.parts) else (self.head, self.tail)
        esc = lambda s: s.replace("|", "\\|").replace("\n", " ").replace("*", "\\*")
        fmt = _STYLE_MD.get(self.style)
        if fmt and head.strip() not in ("", DASH, "-"):
            lead = len(head) - len(head.lstrip(" "))
            styled = head[:lead] + (fmt % esc(head[lead:]))
        else:
            styled = esc(head)
        if tail:
            styled += esc(tail)
        return styled

    def tui(self, text):
        col = _STYLE_TUI.get(self.style, lambda: "")()
        return f"{col}{text}{Clr.RST}" if col else text

    def tui_fitted(self, width, align="l", mid=False, pw=None):
        head, tail = self.parts_text(pw) if (pw and self.parts) else (self.head, self.tail)
        if tail:
            hw, tw = vlen(head), vlen(tail)
            if hw + tw <= width:
                gap = " " * (width - hw - tw)
                lead = len(head) - len(head.lstrip(" "))
                head_s = head[:lead] + self.tui(head[lead:])
                tail_s = f"{Clr.DIM}{tail}{Clr.RST}" if Clr.DIM else tail
                return (gap + head_s + tail_s) if align == "r" else (head_s + tail_s + gap)
            return self.tui(fit(self.head, width, "r" if (pw and self.parts) else align, mid))
        if pw and self.parts:
            return self.tui(fit(self.head, width, "r", mid))
        return self.tui(fit(str(self), width, align, mid))


class Line(str):
    """A paragraph block with its own markdown and terminal forms (both default to the plain text)."""

    def __new__(cls, text="", md=None, tui=None):
        obj = super().__new__(cls, text)
        obj.md_text, obj.tui_text = md, tui
        return obj

    def markdown(self):
        return str(self) if self.md_text is None else self.md_text

    def tui(self):
        return str(self) if self.tui_text is None else self.tui_text


class Note(Line):
    """A one-line footnote or legend: italic in markdown, dim in the terminal. `tui` may be a zero-argument
    callable evaluated at render time."""

    def markdown(self):
        if self.md_text is not None:
            return self.md_text
        text = str(self).replace("*", "\\*")
        if "\n" not in text:
            return "*%s*" % text
        return "\n".join("*%s*" % l if l.strip() else "" for l in text.split("\n"))

    def tui(self):
        text = self.tui_text() if callable(self.tui_text) else (str(self) if self.tui_text is None else self.tui_text)
        return f"{Clr.DIM}{text}{Clr.RST}" if text else ""


WIDER_TERMINALS_NOTE = "intervals shown on wider terminals"


def wider_terminals_note(table, text="", md=None):
    """Callable ``Note`` appending ``WIDER_TERMINALS_NOTE`` in terminals when ``table.tails_dropped()``."""
    sep = "; " if text else ""
    return Note(
        text,
        md="" if (md is None and not text) else md,
        tui=lambda: text + (sep + WIDER_TERMINALS_NOTE if table.tails_dropped() else ""),
    )


def dropped_columns_note(table, what="columns", limit=None):
    """A ``Note`` naming the columns `table.fitted` drops at `limit` (default the terminal width): their counts leave
    the table silently, so a reader can otherwise read the remaining ones as the whole picture. "3 band and stream
    columns shown on wider terminals: 96-128k, 128-160k, subagent". Empty in markdown, where no column is dropped, and
    empty when the table fits. `what` names the kind of column, with a trailing "columns" read as singular for one."""
    def tui():
        names = table.dropped_columns(limit)
        if not names:
            return ""
        word = what[:-len("columns")] + "column" if len(names) == 1 and what.endswith("columns") else what
        return "%d %s shown on wider terminals: %s" % (len(names), word, ", ".join(names))
    return Note("", md="", tui=tui)


_NUM = re.compile(r"^(base|[-+\u00b1\u2265<>\u2264]?\s*[\d.,]+\s*[a-zA-Z%]{0,3}(\s*pt)?|[-\u2013\u2014])$")
_SIGNED = re.compile(r"^[+\-\u2212]\d")
_ZERO = re.compile(r"^[+\-\u2212]0(\.0*)?\s*(%|pt)?$")


class Table:
    """header: column names; rows: lists of cells (strings or Cells); aligns: per column 'l'/'r' (default: right when
    every cell looks numeric); dirs: {column index: 'up' | 'down'} styles a delta column good/bad by sign (up: + is
    good); dim_cols: columns of secondary values (dim)."""

    def __init__(self, header, rows, aligns=None, dirs=None, dim_cols=(), shrink=None, drop=None, late=None, mid=None):
        self.header = [str(h) for h in header]
        self.dirs = dirs or {}
        self.rows = [[self._cell(i, c) for i, c in enumerate(r)] for r in rows]
        self.dim_cols = set(dim_cols)
        if aligns is None:
            aligns = ["r" if self.rows and all(_NUM.match(r[i].strip()) for r in self.rows) else "l"
                      for i in range(len(self.header))]
        self.aligns = aligns
        self.shrink = shrink
        self.drop = drop
        self.late = late
        self.mid = self.MID_COLS if mid is None else tuple(mid)
        self._pws = self._part_widths()

    def _part_widths(self):
        out = [None] * len(self.header)
        for i in range(len(self.header)):
            ps = [r[i].parts for r in self.rows if isinstance(r[i], Cell) and r[i].parts]
            if not ps:
                continue
            counts = [p[3] for p in ps if p[3] is not None]
            out[i] = (
                max(vlen(p[0]) for p in ps),
                max(vlen(p[1]) for p in ps),
                max(vlen(p[2]) for p in ps),
                max(vlen(k) for k, _ in counts) if counts else 0,
                max(vlen(n) for _, n in counts) if counts else 0,
            )
        return out

    def _cell(self, i, c):
        if isinstance(c, Cell) and c.style:
            return c
        text = str(c)
        t = text.strip()
        d = self.dirs.get(i)
        if i < len(self.header) and (d or self.header[i].startswith("\u0394")):
            if d and _SIGNED.match(t) and not _ZERO.match(t):
                good = (t[0] == "+") == (d == "up")
                return Cell(text, "good" if good else "bad")
            return Cell(text, "dim")
        return c if isinstance(c, Cell) else Cell(text)

    def _style(self, i, c):
        if c.style or c.md_text is not None:
            return c
        if i in self.dim_cols:
            return Cell(c.head, "dim", tail=c.tail, parts=c.parts)
        return c

    def widths(self, markdown=False):
        cells = lambda r: [self._style(i, c) for i, c in enumerate(r)]

        def cell_w(c, pw):
            if markdown:
                return vlen(c.markdown(pw=pw))
            if pw and c.parts:
                head, tail = c.parts_text(pw)
                return vlen(head) + vlen(tail)
            return vlen(str(c))

        return [
            max([vlen(h)] + [cell_w(cells(r)[i], self._pws[i]) for r in self.rows])
            for i, h in enumerate(self.header)
        ]

    def markdown(self):
        w = self.widths(markdown=True)
        cell = lambda t, i: (" " * (w[i] - vlen(t)) + t) if self.aligns[i] == "r" else (t + " " * (w[i] - vlen(t)))
        esc = lambda c: c.replace("|", "\\|").replace("\n", " ")
        line = lambda cells: "| " + " | ".join(cell(c, i) for i, c in enumerate(cells)) + " |"
        sep = "|" + "|".join(("-" * (x + 1) + ":") if a == "r" else ("-" * (x + 2)) for x, a in zip(w, self.aligns)) + "|"
        body = [line([self._style(i, c).markdown(pw=self._pws[i]) for i, c in enumerate(r)]) for r in self.rows]
        return "\n".join([line([esc(h) for h in self.header]), sep] + body)

    # -- terminal: whole table, or the parts of a table whose rows arrive one by one ------------------------
    MID_COLS = ("Case", "Stream")
    SHRINK = (("Reason / Preview", 24), ("Stream", 10))
    LATE = (("Reason / Preview", 8), ("Case", 14))  # after every droppable column is gone
    # after the reason column has shrunk, the baseline columns go first: the prefill delta, then the baseline's verdict
    DROP = ("\u0394Prefill", "Base", "C%", "Out", "Toks", "Prefill", "In", "Model", "Time", "\u0394Time", "Stream")

    def fitted(self, w, limit=None):
        """Column widths `w` narrowed to the terminal (`limit`, default stdout's): the reason column first, then the
        Stream and Case ids (ellipsis in the middle), then columns drop (DROP) and the last resort. Never wider."""
        limit = term_limit() if limit is None else limit
        if self.drop is not None or self.shrink is not None:
            return fit_columns(self.header, w, limit, self.shrink or (), self.drop or (), self.late or ())
        if "Reason / Preview" in self.header:
            return fit_columns(self.header, w, limit, self.SHRINK, self.DROP, self.LATE)
        text = [i for i, a in enumerate(self.aligns) if a == "l"]
        wide = max(text, key=lambda i: w[i]) if text else None  # any other table: its widest text column gives way
        return fit_columns(self.header, w, limit, [(self.header[wide], 12)] if wide is not None else ())

    def _rule(self, w, l, m, r):
        line = m.join("\u2500" * (x + 2) for x in w if x is not None)
        return f"{Clr.BLD}{Clr.CYN}{l}{line}{r}{Clr.RST}"

    def tui_top(self, w):
        return self._rule(w, "\u250c", "\u252c", "\u2510")

    def tui_head(self, w):
        bar = f"{Clr.BLD}{Clr.CYN}\u2502{Clr.RST}"
        short = lambda h, x: "Reason" if h == "Reason / Preview" and x < vlen(h) else h
        cells = [f" {Clr.BLD}{fit(short(h, w[i]), w[i], self.aligns[i])}{Clr.RST} "
                 for i, h in enumerate(self.header) if w[i] is not None]
        return bar + bar.join(cells) + bar + "\n" + self._rule(w, "\u251c", "\u253c", "\u2524")

    def tui_row(self, row, w):
        bar = f"{Clr.BLD}{Clr.CYN}\u2502{Clr.RST}"
        cells = []
        for i, c in enumerate(row):
            if w[i] is None:
                continue
            cell = self._style(i, c if isinstance(c, Cell) else Cell(str(c)))
            if not cell.style and i == 0:
                cell = Cell(cell.head, "id", md=cell.md_text, tail=cell.tail, parts=cell.parts)
            mid = i < len(self.header) and self.header[i] in self.mid
            pw = self._pws[i] if i < len(self._pws) else None
            cells.append(" " + cell.tui_fitted(w[i], self.aligns[i], mid, pw=pw) + " ")
        return bar + bar.join(cells) + bar

    def tui_sep(self, w):
        return self._rule(w, "\u251c", "\u253c", "\u2524")

    def tui_bottom(self, w):
        return self._rule(w, "\u2514", "\u2534", "\u2518")

    def dropped_columns(self, limit=None):
        """The header names `fitted` drops when this table is drawn at `limit` (default the terminal width), in header
        order: a dropped column shows nothing, so a caller can name it in a note."""
        return [name for name, x in zip(self.header, self.fitted(self.widths(), limit=limit)) if x is None]

    def tails_dropped(self, limit=None):
        """True when fitting this table to `limit` (default terminal width) drops any cell's `tail`."""
        w = self.fitted(self.widths(), limit=limit)
        for r in self.rows:
            for i, c in enumerate(r):
                if w[i] is None or not isinstance(c, Cell) or not c.tail:
                    continue
                pw = self._pws[i]
                head, tail = c.parts_text(pw) if (pw and c.parts) else (c.head, c.tail)
                if vlen(head) + vlen(tail) > w[i]:
                    return True
        return False

    def tui(self, w=None):
        w = self.fitted(w or self.widths())
        return "\n".join([self.tui_top(w), self.tui_head(w)] + [self.tui_row(r, w) for r in self.rows]
                         + [self.tui_bottom(w)])


def blocks_markdown(blocks):
    parts = [b.markdown() if hasattr(b, "markdown") else str(b) for b in blocks]
    return "\n\n".join(p for p in parts if p)


def _rule_width():
    try:
        return max(40, min(120, shutil.get_terminal_size((100, 24)).columns))
    except (ValueError, OSError):
        return 100


def _tui_text(b):
    """A block as terminal text: markdown headings become TUI headings (`# Title` a double rule, `## Section` a bold
    rule, `### Part` a cyan marker), never markdown syntax."""
    if isinstance(b, Line):
        return b.tui()
    b = str(b)
    m = re.match(r"^(#{1,3}) (.*)$", b)
    if m:
        n, title = len(m.group(1)), m.group(2)
        w = _rule_width()
        if n == 1:
            bar = "\u2550" * w
            return f"{Clr.BLD}{Clr.MAG}{title}{Clr.RST}\n{Clr.MAG}{bar}{Clr.RST}"
        if n == 2:
            head = "\u2501\u2501 %s " % title
            bar = "\u2501" * max(3, w - vlen(head))
            return f"{Clr.BLD}{Clr.MAG}{head}{bar}{Clr.RST}"
        return f"{Clr.BLD}{Clr.CYN}\u25b8 {title}{Clr.RST}"
    return b


def blocks_tui(blocks):
    """The blocks as terminal text; a footnote sits directly under what it explains."""
    out = ""
    for b in blocks:
        text = b.tui() if isinstance(b, Table) else _tui_text(b)
        if not text:
            continue
        out += (("\n" if isinstance(b, Note) else "\n\n") if out else "") + text
    return out
