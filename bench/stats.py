"""Pure statistical functions (standard library only, deterministic) for intervals and paired tests.

Every function returns ``None`` on empty or invalid inputs rather than raising.
"""

import math
import operator
import random

from .fmt import quantile

_g0, _g1 = operator.itemgetter(0), operator.itemgetter(1)


def wilson(k, n, z=1.96):
    """Wilson score interval ``(low, high)`` in percent ``[0.0, 100.0]`` for ``k`` successes in ``n`` trials.

    Formula:
        p = k / n, denom = 1 + z^2 / n
        center = (p + z^2 / (2n)) / denom
        half   = z * sqrt(p(1 - p)/n + z^2 / (4n^2)) / denom
        interval = (max(0, center - half) * 100, min(100, center + half) * 100)

    Edge cases:
        - Returns ``None`` if ``n <= 0``, ``k < 0``, ``k > n``, ``z <= 0``, or any argument is ``None``.
        - ``k = 0`` gives ``low = 0.0``; ``k = n`` gives ``high = 100.0``.
    """
    if k is None or n is None or z is None or n <= 0 or k < 0 or k > n or z <= 0:
        return None
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n)) / denom
    low = 0.0 if k == 0 else max(0.0, (center - half) * 100.0)
    high = 100.0 if k == n else min(100.0, (center + half) * 100.0)
    return low, high


def _exact_binomial_two_sided(k, n):
    """Exact two-sided p-value for Binomial(n, 0.5): 2 * sum_{i=0}^{k} C(n, i) / 2^n, capped at 1.0."""
    if n <= 0:
        return 1.0
    k = min(k, n - k)
    numer = sum(math.comb(n, i) for i in range(k + 1))
    return min(1.0, numer / (1 << (n - 1)))


def mcnemar(b, c):
    """Exact two-sided McNemar p-value from discordant pair counts ``(b, c)``.

    ``b`` is the number of pairs where baseline is yes and this run is no; ``c`` is where baseline is no
    and this run is yes.

    Formula:
        Conditioned on ``n = b + c`` discordant pairs, ``min(b, c) ~ Binomial(n, 0.5)`` under the null:
        ``p = min(1.0, 2 * sum_{i=0}^{min(b, c)} C(n, i) / 2^n)``.

    Edge cases:
        - Returns ``None`` if ``b`` or ``c`` is ``None`` or negative.
        - When ``b + c == 0`` (all ties, no discordant pairs), returns ``1.0``.
    """
    if b is None or c is None or b < 0 or c < 0:
        return None
    n = b + c
    if n == 0:
        return 1.0
    return _exact_binomial_two_sided(min(b, c), n)


def ratio_of_sums(pairs):
    """``sum(a) / sum(b)`` over pairs ``(a, b)`` with non-None values; ``None`` if empty or ``sum(b) <= 0``."""
    sa = sb = 0.0
    for a, b in pairs:
        if a is not None and b is not None:
            sa += a
            sb += b
    return sa / sb if sb > 0 else None


def ratio_of_medians(pairs):
    """``median(a) / median(b)`` over pairs ``(a, b)`` with non-None values; ``None`` if empty or ``median(b) <= 0``."""
    a = [x for x, y in pairs if x is not None and y is not None]
    n = len(a)
    if not n:
        return None
    b = [y for x, y in pairs if x is not None and y is not None]
    a.sort()
    b.sort()
    mid = n >> 1
    if n & 1:
        mb = b[mid]
        return a[mid] / mb if mb > 0 else None
    mb = b[mid - 1] + b[mid]
    return (a[mid - 1] + a[mid]) / mb if mb > 0 else None


def ratio_of_rates(pairs):
    """``(sum(a_num) / sum(a_den)) / (sum(b_num) / sum(b_den))`` over ``((a_num, a_den), (b_num, b_den))`` pairs."""
    ta = da = tb = db = 0.0
    for pair in pairs:
        a, b = pair
        if a is None or b is None:
            continue
        a0, a1 = a
        b0, b1 = b
        if a0 is None or a1 is None or b0 is None or b1 is None:
            continue
        ta += a0
        da += a1
        tb += b0
        db += b1
    if da <= 0 or db <= 0 or tb <= 0:
        return None
    return (ta / da) / (tb / db)


def paired_bootstrap(pairs, stat, n=2000, seed=0, alpha=0.05):
    """Percentile bootstrap interval ``(low, high)`` of ``stat`` over paired per-request observations.

    Formula:
        Draws ``n`` bootstrap resamples of size ``len(pairs)`` with replacement using ``random.Random(seed)``,
        evaluates ``stat(sample)`` on each, and returns the ``alpha/2`` and ``1 - alpha/2`` quantiles.

    Edge cases:
        - Returns ``None`` if ``pairs`` is empty, ``n <= 0``, ``alpha`` is outside ``(0, 1)``, or ``stat``
          returns ``None`` on every resample.
        - Identical pairs (e.g. ``(x, x)`` for ratio statistics) yield ``(1.0, 1.0)`` containing ``1.0``.
    """
    pairs = list(pairs)
    if not pairs or n <= 0 or not (0.0 < alpha < 1.0):
        return None
    rng = random.Random(seed)
    k = len(pairs)
    vals = []
    for _ in range(n):
        v = stat(rng.choices(pairs, k=k))
        if v is not None:
            vals.append(v)
    if not vals:
        return None
    return quantile(vals, alpha / 2.0), quantile(vals, 1.0 - alpha / 2.0)


def common_pairs(this_results, base_results):
    """Yield ``(this, base)`` for request ids present in both runs where neither is SKIP."""
    base_by_id = {r["id"]: r for r in base_results or [] if isinstance(r, dict) and "id" in r}
    for t in this_results or []:
        cid = t.get("id") if isinstance(t, dict) else None
        if not cid or cid not in base_by_id:
            continue
        b = base_by_id[cid]
        if t.get("eval_result") == "SKIP" or b.get("eval_result") == "SKIP":
            continue
        yield t, b


def _coerce_value(v):
    """Validate a positive scalar or a non-negative 2-tuple rate pair ``(num, den)``."""
    if v is None:
        return None
    if isinstance(v, tuple):
        if len(v) != 2 or v[0] is None or v[1] is None or v[0] < 0 or v[1] < 0:
            return None
        return float(v[0]), float(v[1])
    return float(v) if v > 0 else None


def paired_values(this_results, base_results, getter):
    """Extract paired values ``(this_val, base_val)`` for common non-SKIP requests.

    ``getter(result)`` returns ``(value, is_estimate)`` where ``value`` is a positive scalar or a
    non-negative ``(num, den)`` rate tuple. Pairs where either side is missing/invalid or where one side
    is an estimate and the other is native telemetry (``est_t != est_b``) are left out and counted in
    ``excluded``. Returns ``(pairs, excluded)``.
    """
    pairs = []
    excluded = 0
    for t, b in common_pairs(this_results, base_results):
        vt, est_t = getter(t)
        vb, est_b = getter(b)
        ct, cb = _coerce_value(vt), _coerce_value(vb)
        if ct is None or cb is None or bool(est_t) != bool(est_b):
            excluded += 1
            continue
        pairs.append((ct, cb))
    return pairs, excluded


def speed_comparison(pairs, stat=ratio_of_medians, n=2000, seed=0):
    """Summarize paired speed ratios: ``ratio``, 95% bootstrap ``ci``, and ``significant``.

    Significant when at least 2 pairs exist and the 95% bootstrap interval of the ratio excludes ``1.0``.
    Returns ``None`` when ``pairs`` is empty.
    """
    pairs = list(pairs)
    if not pairs:
        return None
    ratio = stat(pairs)
    ci = paired_bootstrap(pairs, stat, n=n, seed=seed)
    sig = bool(len(pairs) >= 2 and ci is not None and (ci[0] > 1.0 or ci[1] < 1.0))
    return {"n": len(pairs), "ratio": ratio, "ci": ci, "significant": sig}
