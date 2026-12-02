"""The token view of a case-suite run: how many more output tokens it spends than a baseline run of the same cases.

The baseline is the `--compare-state` run when one is given, else a shipped run of a matching model family in
fixtures/baselines/ (`find`: the same family, else one that contains it, else a near or a weak match by the parts of
the family key; `--no-baseline` turns that off). Information only: it changes no verdict and never feeds the paired
comparison tables.

A case's ratio is the run's output tokens (reasoning included) over the baseline's, over the cases both answered; a
case cut at the token cap counts at its own run's cap. `view` returns the ratios and their summary, `lines` the
report lines, `data` the JSON object."""

import json
import os
import re
from collections import namedtuple

from . import fmt as F
from . import paths, state
from .baseline import load_baseline
from .cases import canary
from .report import Line
from .utils import open_state_text, same_suite, state_files

INFLATION_MEDIAN = 1.20   # a median at or above this, or more than OVER_SHARE of the cases over OVER_RATIO, warns
OVER_RATIO = 1.5
OVER_SHARE = 0.25
FULL_BITS = 8             # a baseline quant narrower than this is "not full precision"
_WIDE = re.compile(r"(?<![a-z\d])(?:bf|fp|f)(?:16|32)(?!\d)")
TIERS = ("exact", "contains", "partial", "near", "vendor", "weak")   # best first
_SIZE = re.compile(r"^[ea]?\d+(?:\.\d+)?b$")           # 27b, e4b, a3b (an active-parameter size counts as a size)
_VENDOR_VERSION = re.compile(r"^([a-z]+)(\d+(?:\.\d+)*)$")   # qwen3.8
_NUMBER = re.compile(r"^\d+(?:\.\d+)*$")
_NOISE = frozenset({"gguf", "it", "qat", "instruct"})   # words of a name that tell no family from another
_BITS = re.compile(r"(?<![a-z\d])(?:i?q|pq)(\d+)|(\d+)bit|(?<![a-z\d])fp(8)(?!\d)|(?<![a-z\d])(?:nv|mx)fp(\d+)")


class TokenBaseline:
    """A baseline run for the token view: its `results` {case id: metrics}, state `header`, `path`, and whether it is
    `shipped` (found in fixtures/baselines/) or the `--compare-state` file. `request_mismatch` lists how a
    `--compare-state` baseline asked differently from the run (`request_mismatch`); empty for a shipped one.
    `assumed_effort` is "medium" when a run that sent that effort was given a baseline that sent none, else None.
    `match` is how the baseline was found (TIERS, or "compare-state"), `match_on` the parts the run shares with it
    (empty for exact), `run_family` the run's own family key. `ambiguous` lists the families of a weak match that
    several shipped baselines qualified for: no baseline then (no results)."""

    def __init__(self, results, header, path, shipped, request_mismatch=(), assumed_effort=None,
                 match="compare-state", match_on=(), run_family=None, ambiguous=()):
        self.results, self.header, self.path, self.shipped = results, header or {}, path, shipped
        self.request_mismatch = list(request_mismatch)
        self.assumed_effort = assumed_effort
        self.match, self.match_on, self.run_family = match, list(match_on), run_family
        self.ambiguous = list(ambiguous)

    @property
    def model(self):
        return self.header.get("model") or "?"

    @property
    def family(self):
        return state.model_key(self.model)

    @property
    def cap(self):
        return (self.header.get("request") or {}).get("max_tokens")

    @property
    def quant(self):
        return state.model_quant(self.model)

    @property
    def full_precision(self):
        """False when the baseline's quant names fewer than 8 bits; a quant that names none is taken as full."""
        quant = (self.quant or "").lower()
        if _WIDE.search(quant):
            return True
        found = _BITS.search(quant)
        return found is None or int(next(g for g in found.groups() if g)) >= FULL_BITS


def suite_family(suite):
    """The suites whose cases pair: math, reasoning and canary share ids; any other suite pairs with itself."""
    return canary.CANARY_SUITE if suite in canary.CANARY_SUITES else suite


def _header(path):
    """The run header of a state file (its first line) as a dict, or None when it does not read as one."""
    try:
        with open_state_text(path) as f:
            head = json.loads(f.readline())
    except (OSError, ValueError):
        return None
    return head if isinstance(head, dict) and head.get("type") == "run" else None


REQUEST_KEYS = ("thinking", "max_tokens", "reasoning_effort")   # what changes how long a model thinks; temperature
                                                                # is ignored


def request_mismatch(base, run):
    """How the baseline header `base` asked differently from the run header `run`, in the order of REQUEST_KEYS:
    `["reasoning_effort: high vs null", ...]` (baseline vs run, an unset value is `null`). Empty when the same."""
    rb, rr = base.get("request") or {}, run.get("request") or {}
    return ["%s: %s vs %s" % (k, "null" if rb.get(k) is None else rb[k], "null" if rr.get(k) is None else rr[k])
            for k in REQUEST_KEYS if rb.get(k) != rr.get(k)]


def _same_request(a, b, assume_medium=False):
    """Whether two run headers asked the same thing: the thinking switch, the output cap and the reasoning effort
    (strict: not sent, so the server default applies, matches only not sent, never an explicit value). A run that
    thinks with another setting, effort or cap would read as inflation or deflation against the baseline.
    `assume_medium` lets the baseline `a` that sent no effort stand for the run `b` that sent "medium" (the server
    default of Splash and OpenAI-style APIs), never the other way round and never for another effort."""
    rb, rr = a.get("request") or {}, b.get("request") or {}
    if assume_medium and rb.get("reasoning_effort") is None and rr.get("reasoning_effort") == "medium":
        rr = dict(rr, reasoning_effort=None)
    return not request_mismatch(a, dict(b, request=rr))


Family = namedtuple("Family", "vendor version sizes variants")


def family_parts(key):
    """The parts of a family key (`state.model_key`): `Family(vendor, version, sizes, variants)`.
    The vendor is the letters of the first token that is letters glued to a version number, wherever it stands
    (`qwen3.8` in `swift-1.5-qwen3.8-27b`), else the first token when it is all letters (`ternary`, `inkling`); the
    version is that glued number, else a bare number right after the vendor (`inkling-2-mini`), else None, and any
    other bare number is no part. Sizes are the `27b`, `e4b`, `a3b` tokens; variants the other words
    (`flash`, `next`, `bonsai`, `swift`) without the vendor token and the noise words (`gguf`, `it`, `qat`,
    `instruct`)."""
    tokens = [t for t in str(key).split("-") if t]
    sizes = frozenset(t for t in tokens if _SIZE.match(t))
    rest = [t for t in tokens if t not in sizes]
    at = next((i for i, t in enumerate(rest) if _VENDOR_VERSION.match(t)), None)
    version = None
    if at is not None:
        vendor, version = _VENDOR_VERSION.match(rest[at]).groups()
    elif rest and rest[0].isalpha():
        at, vendor = 0, rest[0]
        if len(rest) > 1 and _NUMBER.match(rest[1]):
            version = rest[1]
    else:
        vendor = None
    variants = frozenset(t for i, t in enumerate(rest) if i != at and not _NUMBER.match(t) and t not in _NOISE)
    return Family(vendor, version, sizes, variants)


def _tier(base, run):
    """`(tier, shared parts)` of the baseline family `base` for the run family `run` (both Family), or None.
    contains: the baseline's vendor, version, sizes and variants all occur in the run's name. partial: the same
    vendor and version, the run's sizes a non-empty subset of the baseline's and its variants a subset too (`35b` of
    `35b-a3b`), so the run's own version beats another version's near match. near: the same
    vendor, one side naming no version (two different versions are two models: no match), and a shared size or the
    baseline's variants. vendor: the same
    vendor, the same version or one side without, a run that names no size, and the same variants as the
    baseline or none. weak: another or no vendor, and a shared size or the baseline's variants. The
    parts they share come back in the order vendor, sizes, variants."""
    sizes, variants = sorted(base.sizes & run.sizes), sorted(base.variants) if base.variants <= run.variants else []
    same_vendor = base.vendor is not None and base.vendor == run.vendor
    if same_vendor and base.version == run.version and base.sizes <= run.sizes and base.variants <= run.variants:
        return "contains", []
    if (same_vendor and base.version == run.version and run.sizes and run.sizes <= base.sizes
            and run.variants <= base.variants):
        return "partial", [base.vendor] + sorted(run.sizes) + sorted(run.variants)
    if same_vendor:
        if (sizes or variants) and base.version != run.version and None in (base.version, run.version):
            return "near", [base.vendor] + sizes + variants
        if (not run.sizes and (base.variants == run.variants or not run.variants)
                and (base.version == run.version or None in (base.version, run.version))):
            return "vendor", [base.vendor] + ([base.version] if base.version and base.version == run.version else [])
        return None
    if not sizes and not variants:
        return None
    return "weak", sizes + variants


def _newest_family(families):
    """The one family among `families` that carries its vendor's strictly highest version, or None: the families
    must share a vendor, all have a version, and exactly one holds the highest."""
    parts = {f: family_parts(f) for f in families}
    if len({p.vendor for p in parts.values()}) != 1 or None in {p.vendor for p in parts.values()}:
        return None
    if any(p.version is None for p in parts.values()):
        return None
    versions = {f: tuple(int(n) for n in p.version.split(".")) for f, p in parts.items()}
    top = max(versions.values())
    best = [f for f, v in versions.items() if v == top]
    return best[0] if len(best) == 1 else None


def _candidates(model_id, wanted, header, folder):
    """The shipped baselines a run can use by request, as `{tier: {"exact": [...], "assumed": [...]}}`, each entry
    `(same suite, started_at, path, family key, shared parts)`."""
    run_family = state.model_key(model_id)
    run_parts = family_parts(run_family)
    tiers = {}
    for path in state_files(folder or paths.BASELINES_DIR):
        head = _header(path)
        if (head is None or suite_family(head.get("suite")) != wanted
                or str(head.get("model")).lower() == str(model_id).lower()):
            continue
        family = state.model_key(head.get("model"))
        found = ("exact", []) if family == run_family else _tier(family_parts(family), run_parts)
        if found is None:
            continue
        entry = (same_suite(head.get("suite"), header.get("suite")), head.get("started_at") or "", path, family,
                 found[1])
        if _same_request(head, header):
            tiers.setdefault(found[0], {"exact": [], "assumed": []})["exact"].append(entry)
        elif _same_request(head, header, assume_medium=True):
            tiers.setdefault(found[0], {"exact": [], "assumed": []})["assumed"].append(entry)
    return tiers


def find(model_id, suite, header, folder=None):
    """The shipped baseline (a TokenBaseline) for a run of `model_id` in `suite` with this run `header`, or None.
    A baseline's family is matched in tiers (TIERS, `_tier`; the first tier with a candidate wins) and then must have
    the same suite family, not be the run's own model, and the same thinking switch, token cap and reasoning effort
    (not sent matches only not sent; a run that sent "medium" falls back to a baseline that sent none when no
    baseline sent "medium", and the TokenBaseline says so in `assumed_effort`). Several matches in a tier: the
    exact suite first, then the newest. A vendor or weak tier with more than one family gives no baseline: the
    TokenBaseline has no results and lists them in `ambiguous`, except a weak tier whose families share a vendor and
    where exactly one holds the vendor's highest version (`35B` finds `qwen4-35b-a3b`, not `qwen3.6-35b-a3b-mtp`);
    a near tier with several families of the vendor takes that family too, else the exact suite and the newest.
    Only the headers of the files are read to choose."""
    if suite not in canary.CANARY_SUITES:
        return None
    tiers = _candidates(model_id, suite_family(suite), dict(header, suite=suite), folder)
    tier = next((t for t in TIERS if t in tiers), None)
    if tier is None:
        return None
    pool = tiers[tier]
    run_family = state.model_key(model_id)
    families = sorted({e[3] for e in pool["exact"] + pool["assumed"]})
    newest = _newest_family(families) if tier in ("near", "weak") and len(families) > 1 else None
    if newest:
        pool = {k: [e for e in v if e[3] == newest] for k, v in pool.items()}
        families = [newest]
    found = pool["exact"] or pool["assumed"]
    if tier in ("vendor", "weak") and len(families) > 1:
        return TokenBaseline({}, {}, None, True, match=tier, run_family=run_family, ambiguous=families)
    entry = max(found)
    block = load_baseline(entry[2]).blocks()[0]
    return TokenBaseline(block, block.header, entry[2], True, assumed_effort=None if pool["exact"] else "medium",
                         match=tier, match_on=entry[4], run_family=run_family)


def resolve(target, base_run, no_baseline):
    """The TokenBaseline of one run target: the `--compare-state` run (`base_run`, a baseline.BaselineRun) when there
    is one (kept even when it asked differently: `TokenBaseline.request_mismatch` says how), else the shipped baseline
    `find` picks unless `no_baseline`. None for a run that is not of a canary suite
    (math, reasoning, canary)."""
    header = target.get("header") or {}
    if header.get("suite") not in canary.CANARY_SUITES:
        return None
    if base_run is not None:
        return TokenBaseline(base_run.results, base_run.header, base_run.path, False,
                             request_mismatch(base_run.header or {}, header))
    if no_baseline:
        return None
    return find(header.get("model") or target.get("name"), header.get("suite"), header)


def _output_tokens(metrics, cap):
    """(output tokens, cut) of one result: None when it has no count; a case cut at the cap, or stopped as a runaway
    (which writes no count), counts at `cap`."""
    tokens = metrics.get("tokens")
    if metrics.get("finish_reason") == "length" and tokens:
        return max(tokens, cap or 0), True
    if str(metrics.get("error") or "").startswith("runaway") and cap:
        return max(tokens or 0, cap), True
    return (tokens, False) if tokens else None


class TokenView:
    """The token ratios of one run against one TokenBaseline: `ratios` {case id: (ratio, cut)} over the cases both
    answered, `cut` marking a run case cut at its cap."""

    def __init__(self, baseline, ratios):
        self.baseline, self.ratios = baseline, ratios
        values = [r for r, _ in ratios.values()]
        self.pairs = len(values)
        self.median = F.p50(values)
        self.p90 = F.quantile(values, 0.9)
        self.over = sum(1 for r in values if r > OVER_RATIO)
        self.cut = sum(1 for _, c in ratios.values() if c)

    @property
    def inflated(self):
        return bool(self.pairs) and (self.median >= INFLATION_MEDIAN or self.over > OVER_SHARE * self.pairs)

    def of(self, ids):
        """(median, cases over the ratio, any cut) over the ratios of `ids`; None for the median when none paired."""
        got = [self.ratios[i] for i in ids if i in self.ratios]
        return F.p50([r for r, _ in got]), sum(1 for r, _ in got if r > OVER_RATIO), any(c for _, c in got)


def view(results, header, baseline):
    """The TokenView of a run's `results` against `baseline`, or None without a baseline or without a paired case."""
    if baseline is None:
        return None
    if baseline.ambiguous:
        return TokenView(baseline, {})
    cap = ((header or {}).get("request") or {}).get("max_tokens")
    ratios = {}
    for case_id, metrics in results.items():
        base = baseline.results.get(case_id)
        mine = _output_tokens(metrics, cap)
        theirs = _output_tokens(base, baseline.cap) if base else None
        if mine and theirs:
            ratios[case_id] = (mine[0] / theirs[0], mine[1])
    return TokenView(baseline, ratios) if ratios else None


def _origin(baseline):
    """What the baseline line says about how the baseline was found, by tier."""
    if not baseline.shipped:
        return "--compare-state"
    if baseline.match == "contains":
        return "shipped, contains %s" % baseline.family
    if baseline.match == "partial":
        return "shipped, partial match %s ~ %s" % (baseline.run_family, baseline.family)
    if baseline.match == "near":
        return "shipped, near match %s ~ %s" % (baseline.run_family, baseline.family)
    if baseline.match == "vendor":
        return "shipped, vendor match %s ~ %s" % (baseline.run_family, baseline.family)
    if baseline.match == "weak":
        return "shipped, weak match on %s" % ", ".join(baseline.match_on)
    return "shipped, same family %s" % baseline.family


def _baseline_line(baseline):
    """`baseline: <model> <suite> (shipped, same family <key>)`, with the not-full-precision remark."""
    name = baseline.model.rsplit("/", 1)[-1]
    origin = _origin(baseline)
    text = "baseline: %s %s (%s)" % (name, baseline.header.get("suite") or "", origin)
    if baseline.shipped and not baseline.full_precision:
        text += "; baseline is not full precision (%s)" % baseline.quant
    if baseline.assumed_effort:
        text += " (sent no effort; server default assumed %s)" % baseline.assumed_effort
    return Line(text)


def lines(tv):
    """The report lines of a TokenView: the baseline, the summary and, when it is inflated, the warning."""
    if tv.baseline.ambiguous:
        return [Line("no baseline: ambiguous %s match (%s)" % (tv.baseline.match, ", ".join(tv.baseline.ambiguous)))]
    out = [_baseline_line(tv.baseline)]
    if tv.baseline.request_mismatch:
        out.append(Line("warning: baseline asked differently: " + ", ".join(tv.baseline.request_mismatch)))
    cut = " (%d cut, counted at the cap)" % tv.cut if tv.cut else ""
    out.append(Line("tokens vs baseline: median x%.2f, p90 x%.2f, %d/%d cases over %sx%s"
                    % (tv.median, tv.p90, tv.over, tv.pairs, F.flt(OVER_RATIO, ".1f"), cut)))
    if tv.inflated:
        out.append(Line("token inflation: this run thinks much longer than its baseline (possible quant or kernel "
                        "damage)"))
    return out


def data(tv):
    """The `token_ratio` object of the JSON report: None without a view or with an ambiguous weak match."""
    if tv is None or tv.baseline.ambiguous:
        return None
    b = tv.baseline
    return {"baseline": {"model": b.model, "file": os.path.basename(b.path or "") or None, "family": b.family,
                         "shipped": b.shipped, "full_precision": b.full_precision,
                         "request_mismatch": b.request_mismatch, "assumed_effort": b.assumed_effort,
                         "match": b.match, "match_on": [] if b.match == "exact" else b.match_on},
            "median": tv.median, "p90": tv.p90, "over_1_5": tv.over, "pairs": tv.pairs, "cut": tv.cut,
            "inflated": tv.inflated}
