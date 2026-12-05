"""Test-case registry: the generic case suites, and the subsets of them to run.

smoke, sanity and toolcall are lists built at import: their prompts are short. The depth suite's prompts are
generated, and the biggest is about 3 MB of text at 1M nominal, so `SUITE_CASES["depth"]` is a lazy source
(`_LazyCases`): its size is known without building anything, and a case is generated on first use and memoised in
the module that generates it (`bench/cases/depth.py`), which keeps only the cases short enough to be worth keeping.
`ALL_TEST_CASES` and `_BY_ID` therefore hold no depth prompt either, and a `--test DP_064K_P50` run builds that one
case and nothing else. The vision suite is lazy the same way: its images are drawn or read on first use
(`bench/cases/vision.py`)."""

from . import canary as canary_cases
from . import depth as depth_cases
from . import vision as vision_cases
from .sanity import SANITY_CASES
from .smoke import SMOKE_CASES
from .toolcall import TOOLCALL_CASES

# SMOKE_CASES are the first four of SANITY_CASES: one definition of each case.
ALL_TEST_CASES = list(SANITY_CASES) + TOOLCALL_CASES + canary_cases.CANARY_CASES


class _LazyCases:
    """A suite whose case dicts are built on first use and memoised by the module that generates them: `len` answers
    without building anything (the preset table asks for it), iteration and indexing build in order."""

    def __init__(self, ids, build):
        self.ids = tuple(ids)
        self._build = build

    def __len__(self):
        return len(self.ids)

    def __iter__(self):
        return (self._build(tid) for tid in self.ids)

    def __getitem__(self, item):
        if isinstance(item, slice):
            return [self._build(tid) for tid in self.ids[item]]
        return self._build(self.ids[item])


SUITE_CASES = {
    "smoke": SMOKE_CASES,
    "sanity": SANITY_CASES,
    "toolcall": TOOLCALL_CASES,
    # the run order of a --depth-warm family: a cold case and its cached probe right after it
    "depth": _LazyCases(depth_cases.case_ids(), depth_cases.build_case),
    "math": canary_cases.MATH_CASES,
    "reasoning": canary_cases.REASONING_CASES,
    "canary": canary_cases.CANARY_CASES,
    # images are drawn when a case is first built, so importing this module draws nothing
    "vision": _LazyCases(vision_cases.CASE_IDS, vision_cases.build_case),
}

# Default warmup case: small and generic on purpose. Warming up with the real
# first scored test would prime its exact prompt into the KV cache, so that
# test would then run as a spurious ~100% cache hit with no measurable (cold)
# prefill. TC01 is short and standalone.
DEFAULT_WARMUP_ID = "TC01_GIT_COMMIT"

_BY_ID = {t["id"]: t for t in ALL_TEST_CASES}


def _case_by_id(tid):
    """The case of one id: from the built-in lists, or generated for a depth or vision id (only that case is built).
    None when the id belongs to no suite."""
    case = _BY_ID.get(tid)
    if case is None and depth_cases.is_case_id(tid):
        case = depth_cases.build_case(tid)
    if case is None and vision_cases.is_case_id(tid):
        case = vision_cases.build_case(tid)
    return case


def case_count(suite, tier="base"):
    """How many cases a suite has, without building any of them (the lazy ones answer from their ids). The depth
    suite counts the given tier (bench/cases/depth.DEPTH_TIERS)."""
    if suite == depth_cases.SUITE:
        return depth_cases.case_count(tier=tier)
    return len(SUITE_CASES[suite])


def get_warmup_case(test_id=None):
    """Return the case used to warm up a target before the scored run (None if the id is unknown)."""
    return _case_by_id(test_id or DEFAULT_WARMUP_ID)


def select_cases(test_ids=None, suite="smoke", warm=False, tier="base"):
    """The cases of `suite` (one of SUITE_CASES) in order, or only the given ids (in that order, from any suite);
    unknown ids raise ValueError naming them.

    `warm` (--depth-warm) runs the depth suite's probe family as well: after every cold case comes `DW_...` of the
    same prompt, which measures the cached time to first token at that depth. Ignored by the other suites, which
    have no prompt to re-ask; with `--test`, the probe of each cold id given is added after it. `tier` selects the
    depth suite's tier (bench/cases/depth.DEPTH_TIERS) and is ignored by the other suites."""
    if test_ids:
        ids = []
        for tid in test_ids:
            if tid in ids:  # an id given twice, or a probe given directly after its cold case, runs once
                continue
            ids.append(tid)
            if warm and depth_cases.is_case_id(tid) and not depth_cases.is_warm_id(tid):
                probe = depth_cases.warm_id(tid)
                if probe not in ids:
                    ids.append(probe)
        cases = [_case_by_id(tid) for tid in ids]
        missing = [tid for tid, c in zip(ids, cases) if c is None]
        if missing:
            raise ValueError(", ".join(missing))
        return cases
    if suite == depth_cases.SUITE:
        return _LazyCases(depth_cases.case_ids(warm=warm, tier=tier), depth_cases.build_case)
    suite_cases = SUITE_CASES[suite]
    return suite_cases if isinstance(suite_cases, _LazyCases) else list(suite_cases)
