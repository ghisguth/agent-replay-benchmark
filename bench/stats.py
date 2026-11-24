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


def discordant(this_results, base_results, pred):
    """Return ``(b, c)`` discordant pair counts by request id: ``b`` base-only yes, ``c`` this-only yes."""
    b_cnt = c_cnt = 0
    for t, b in common_pairs(this_results, base_results):
        vt, vb = pred(t), pred(b)
        if vt is None or vb is None:
            continue
        if vb and not vt:
            b_cnt += 1
        elif vt and not vb:
            c_cnt += 1
    return b_cnt, c_cnt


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


def _sigmoid(eta):
    """Numerically stable logistic sigmoid ``1 / (1 + exp(-eta))``."""
    if eta >= 0.0:
        return 1.0 / (1.0 + math.exp(-eta))
    e = math.exp(eta)
    return e / (1.0 + e)


def _bernoulli_ll(k, n):
    """Exact Bernoulli log-likelihood ``k*log(p) + (n-k)*log(1-p)`` at ``p = k / n``; ``0.0`` when pure."""
    if n <= 0 or k <= 0 or k >= n:
        return 0.0
    p = k / n
    return k * math.log(p) + (n - k) * math.log(1.0 - p)


def _solve_linear(a_mat, rhs):
    """Solve dense linear system ``a_mat @ x = rhs`` by partial-pivoted elimination; ``None`` if singular."""
    m = len(rhs)
    aug = [list(a_mat[i]) + [float(rhs[i])] for i in range(m)]
    for col in range(m):
        piv = max(range(col, m), key=lambda r: abs(aug[r][col]))
        if abs(aug[piv][col]) < 1e-12:
            return None
        if piv != col:
            aug[col], aug[piv] = aug[piv], aug[col]
        pv = aug[col][col]
        for j in range(col, m + 1):
            aug[col][j] /= pv
        for r in range(m):
            if r != col:
                f = aug[r][col]
                for j in range(col, m + 1):
                    aug[r][j] -= f * aug[col][j]
    return [aug[i][m] for i in range(m)]


def _glm_loglik(design, ys, beta):
    """Log-likelihood of the logistic model at ``beta`` (numerically stable)."""
    ll = 0.0
    for row, y in zip(design, ys):
        eta = sum(bi * xi for bi, xi in zip(beta, row))
        if eta > 0.0:
            ll += y * eta - (eta + math.log1p(math.exp(-eta)))
        else:
            ll += y * eta - math.log1p(math.exp(eta))
    return ll


def _glm_hessian(design, beta):
    """Information matrix ``X' W X`` of the logistic model at ``beta``."""
    m = len(beta)
    hess = [[0.0] * m for _ in range(m)]
    for row in design:
        p = _sigmoid(sum(bi * xi for bi, xi in zip(beta, row)))
        w = p * (1.0 - p)
        for a in range(m):
            for b in range(a, m):
                hess[a][b] += w * row[a] * row[b]
    for a in range(m):
        for b in range(a):
            hess[a][b] = hess[b][a]
    return hess


def _glm_gradient(design, ys, beta):
    """Score vector ``X' (y - p)`` of the logistic model at ``beta``."""
    grad = [0.0] * len(beta)
    for row, y in zip(design, ys):
        diff = y - _sigmoid(sum(bi * xi for bi, xi in zip(beta, row)))
        for a, xa in enumerate(row):
            grad[a] += diff * xa
    return grad


def _glm_line_search(design, ys, beta, step, cur_ll):
    """Halve the Newton ``step`` until the log-likelihood does not drop; ``None`` when no step size works."""
    alpha = 1.0
    while alpha > 1e-6:
        cand = [bi + alpha * di for bi, di in zip(beta, step)]
        if max(abs(alpha * di) for di in step) > 5.0 or max(abs(c) for c in cand) > 30.0:
            alpha *= 0.5
            continue
        cand_ll = _glm_loglik(design, ys, cand)
        if cand_ll >= cur_ll - 1e-12:
            return cand, cand_ll, alpha
        alpha *= 0.5
    return None


def _fit_logit_glm(design, ys, max_iter=50, tol=1e-9):
    """Fit logistic regression ``logit(P(y=1)) = X @ beta`` via Newton-Raphson with backtracking line search.

    Returns ``(beta, log_likelihood, hessian)`` at the MLE, or ``None`` if singular or non-convergent.
    """
    n = len(ys)
    pbar = sum(ys) / n
    beta = [0.0] * len(design[0])
    if 0.0 < pbar < 1.0:
        beta[0] = math.log(pbar / (1.0 - pbar))

    cur_ll = _glm_loglik(design, ys, beta)
    for _ in range(max_iter):
        step = _solve_linear(_glm_hessian(design, beta), _glm_gradient(design, ys, beta))
        if step is None:
            return None
        found = _glm_line_search(design, ys, beta, step, cur_ll)
        if found is None:
            return None
        beta, cur_ll, alpha = found
        if max(abs(alpha * di) for di in step) < tol:
            return beta, cur_ll, _glm_hessian(design, beta)
    return None


def _coerce_xy(xs, ys):
    """Validate paired numeric ``xs`` and binary ``ys`` (length >= 2); returns ``(xs, ys)`` or ``None``."""
    if xs is None or ys is None:
        return None
    x_list = list(xs)
    y_list = list(ys)
    if len(x_list) != len(y_list) or len(x_list) < 2:
        return None
    out_x, out_y = [], []
    for x, y in zip(x_list, y_list):
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
            return None
        if isinstance(y, bool):
            out_y.append(1 if y else 0)
        elif isinstance(y, int) and y in (0, 1):
            out_y.append(y)
        elif isinstance(y, float) and y in (0.0, 1.0):
            out_y.append(int(y))
        else:
            return None
        out_x.append(float(x))
    return out_x, out_y


def _separated_result(n, k, ll_sup, direction, x_min, x_max):
    """Build ``logistic_trend`` result dict for a completely or quasi-completely separated sample."""
    lrt = max(0.0, 2.0 * (ll_sup - _bernoulli_ll(k, n)))
    p = math.erfc(math.sqrt(lrt / 2.0))
    return {
        "n": n, "k": k, "b0": None, "b1": None, "se_b1": None,
        "slope": None, "se_slope": None, "ci": None,
        "x_min": x_min, "x_max": x_max, "p_min": None, "p_max": None,
        "p": p, "significant": p < 0.05,
        "constant": False, "single_x": False, "separated": True,
        "direction": direction, "ll": ll_sup,
    }


def logistic_trend(xs, ys, z=1.96):
    """Logistic regression of binary outcomes ``ys`` on depth ``xs`` (e.g. prompt tokens / 32768).

    Chosen over Cochran-Armitage over band labels because it uses each request's exact token count rather
    than discretizing into 32k bins, yields a continuous effect size in percentage points per unit of ``x``,
    and extends directly to the two-run ``run x depth`` interaction likelihood-ratio test.

    Reports ``slope`` as the average marginal effect (AME) over the run's requests — ``mean_i(b1 * p_i *
    (1 - p_i)) * 100`` — with a 95% delta-method confidence interval from the exact AME gradient w.r.t.
    ``(b0, b1)`` and the inverse Hessian, plus fitted endpoint rates ``p_min`` and ``p_max`` at ``x_min``
    and ``x_max``. AME is used instead of the effect at the mean depth because evaluating the slope only at
    the mean hides steep declines where the fitted rate is already near 0% at mid/high depth.

    Returns a dict with ``n``, ``k``, ``b0``, ``b1``, ``se_b1``, ``slope`` (AME in percentage points per
    unit of ``x``), ``se_slope``, delta-method ``ci`` ``(low, high)``, ``x_min``, ``x_max``, ``p_min``,
    ``p_max`` (fitted rates in percent), two-sided Wald ``p`` on ``b1``, ``significant``, ``constant``,
    ``single_x``, ``separated``, ``direction`` (``-1``, ``0``, or ``1``), and ``ll``.

    Edge cases:
        - Returns ``None`` if ``xs``/``ys`` have length < 2, mismatched lengths, non-finite ``x``, non-binary
          ``y``, or invalid ``z <= 0``.
        - All-ones/all-zeros outcomes or constant ``x`` return ``constant=True``, ``slope=0.0``, ``p=1.0``.
        - Complete or quasi-complete separation returns ``separated=True``, ``slope=None``, ``ci=None``, and
          a 1-df likelihood-ratio ``p`` against the intercept-only null.
    """
    if z is None or isinstance(z, bool) or not isinstance(z, (int, float)) or not math.isfinite(z) or z <= 0:
        return None
    coerced = _coerce_xy(xs, ys)
    if coerced is None:
        return None
    out_x, out_y = coerced
    n = len(out_x)
    k = sum(out_y)
    x_min, x_max = min(out_x), max(out_x)
    if k in (0, n):
        return {
            "n": n, "k": k, "b0": None, "b1": 0.0, "se_b1": None,
            "slope": 0.0, "se_slope": None, "ci": None,
            "x_min": x_min, "x_max": x_max, "p_min": None, "p_max": None,
            "p": 1.0, "significant": False,
            "constant": True, "single_x": False, "separated": False,
            "direction": 0, "ll": 0.0,
        }
    mx = sum(out_x) / n
    zs = [x - mx for x in out_x]
    if max(zs) == min(zs):
        return {
            "n": n, "k": k, "b0": None, "b1": 0.0, "se_b1": None,
            "slope": 0.0, "se_slope": None, "ci": None,
            "x_min": x_min, "x_max": x_max, "p_min": None, "p_max": None,
            "p": 1.0, "significant": False,
            "constant": True, "single_x": True, "separated": False,
            "direction": 0, "ll": _bernoulli_ll(k, n),
        }
    z1 = [zi for zi, yi in zip(zs, out_y) if yi]
    z0 = [zi for zi, yi in zip(zs, out_y) if not yi]
    if max(z1) <= min(z0) or max(z0) <= min(z1):
        if max(z1) <= min(z0):
            direction, hi_lo, lo_hi = -1, max(z1), min(z0)
        else:
            direction, hi_lo, lo_hi = 1, max(z0), min(z1)
        if hi_lo == lo_hi:
            nc = sum(1 for zi in zs if zi == hi_lo)
            kc = sum(yi for zi, yi in zip(zs, out_y) if zi == hi_lo)
            ll_sup = _bernoulli_ll(kc, nc)
        else:
            ll_sup = 0.0
        return _separated_result(n, k, ll_sup, direction, x_min, x_max)

    fit = _fit_logit_glm([[1.0, zi] for zi in zs], out_y)
    if fit is None:
        m1, m0 = sum(z1) / len(z1), sum(z0) / len(z0)
        direction = 1 if m1 > m0 else (-1 if m1 < m0 else 0)
        return _separated_result(n, k, 0.0, direction, x_min, x_max)
    beta, ll, hess = fit
    det = hess[0][0] * hess[1][1] - hess[0][1] * hess[0][1]
    if det <= 1e-15:
        m1, m0 = sum(z1) / len(z1), sum(z0) / len(z0)
        direction = 1 if m1 > m0 else (-1 if m1 < m0 else 0)
        return _separated_result(n, k, ll, direction, x_min, x_max)
    b0, b1 = beta
    se_b1 = math.sqrt(hess[0][0] / det)
    ps = [_sigmoid(b0 + b1 * zi) for zi in zs]
    ws = [pi * (1.0 - pi) for pi in ps]
    ame = 100.0 * b1 * sum(ws) / n
    g0 = 100.0 * b1 * sum(w * (1.0 - 2.0 * pi) for w, pi in zip(ws, ps)) / n
    g1 = 100.0 * sum(w + b1 * w * (1.0 - 2.0 * pi) * zi for w, pi, zi in zip(ws, ps, zs)) / n
    var_ame = (hess[1][1] * g0 * g0 - 2.0 * hess[0][1] * g0 * g1 + hess[0][0] * g1 * g1) / det
    se_slope = math.sqrt(max(0.0, var_ame))
    half = z * se_slope
    p_min = 100.0 * _sigmoid(b0 + b1 * (x_min - mx))
    p_max = 100.0 * _sigmoid(b0 + b1 * (x_max - mx))
    p = math.erfc(abs(b1 / se_b1) / math.sqrt(2.0))
    return {
        "n": n, "k": k, "b0": b0, "b1": b1, "se_b1": se_b1,
        "slope": ame, "se_slope": se_slope, "ci": (ame - half, ame + half),
        "x_min": x_min, "x_max": x_max, "p_min": p_min, "p_max": p_max,
        "p": p, "significant": p < 0.05,
        "constant": False, "single_x": False, "separated": False,
        "direction": 1 if b1 > 0 else (-1 if b1 < 0 else 0),
        "ll": ll,
    }


def logistic_trend_diff(xs_this, ys_this, xs_base, ys_base):
    """Test whether two depth trends differ using a 1-df likelihood-ratio test of ``run x depth``.

    Compares the two separate logistic fits (``logit(p) = b0 + b1*z + b2*run + b3*run*z``) against the
    shared-slope null (``b3 = 0``). Returns ``{"n_this", "n_base", "lrt", "p", "differs"}``.

    Edge cases:
        - Returns ``None`` if either input is invalid for ``logistic_trend`` or has constant ``x``.
        - Identical inputs, both constant outcomes, or both separated in the same direction return ``lrt=0.0``,
          ``p=1.0``, ``differs=False``.
        - If one side has constant outcomes (0% or 100%, probability slope identically 0), tests whether the
          varying side's slope differs from 0 via 1-df LRT so an all-1s reference does not drive ``b2 -> inf``.
    """
    ft = logistic_trend(xs_this, ys_this)
    fb = logistic_trend(xs_base, ys_base)
    if ft is None or fb is None or ft["single_x"] or fb["single_x"]:
        return None
    ct, cb = _coerce_xy(xs_this, ys_this), _coerce_xy(xs_base, ys_base)
    if (ft["constant"] and fb["constant"]) or (ct == cb):
        return {"n_this": ft["n"], "n_base": fb["n"], "lrt": 0.0, "p": 1.0, "differs": False}
    if ft["constant"] or fb["constant"]:
        var = fb if ft["constant"] else ft
        lrt = max(0.0, 2.0 * (var["ll"] - _bernoulli_ll(var["k"], var["n"])))
        p = math.erfc(math.sqrt(lrt / 2.0))
        return {"n_this": ft["n"], "n_base": fb["n"], "lrt": lrt, "p": p, "differs": p < 0.05}
    if ft["separated"] and fb["separated"] and ft["direction"] == fb["direction"]:
        return {"n_this": ft["n"], "n_base": fb["n"], "lrt": 0.0, "p": 1.0, "differs": False}

    xt, yt = ct
    xb, yb = cb
    xs_pool = xb + xt
    mx = sum(xs_pool) / len(xs_pool)
    design_null = [[1.0, x - mx, 0.0] for x in xb] + [[1.0, x - mx, 1.0] for x in xt]
    fit_null = _fit_logit_glm(design_null, yb + yt)
    if fit_null is None:
        return None
    lrt = max(0.0, 2.0 * (ft["ll"] + fb["ll"] - fit_null[1]))
    p = math.erfc(math.sqrt(lrt / 2.0))
    return {"n_this": ft["n"], "n_base": fb["n"], "lrt": lrt, "p": p, "differs": p < 0.05}
