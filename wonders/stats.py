"""Small statistics helpers (no SciPy needed): t and normal quantiles, chi-square tail, Wilson intervals,
and summaries that treat the deal (seed) as the unit of replication."""
import math

import numpy as np
import pandas as pd


def _betacf(a, b, x):
    tiny = 1e-300
    c, d = 1.0, 1.0 - (a + b) * x / (a + 1.0)
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 400):
        for aa in (m * (b - m) * x / ((a - 1.0 + 2 * m) * (a + 2 * m)),
                   -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 1.0 + 2 * m))):
            d = 1.0 + aa * d
            d = 1.0 / (d if abs(d) > tiny else tiny)
            c = 1.0 + aa / c
            c = c if abs(c) > tiny else tiny
            h *= d * c
        if abs(d * c - 1.0) < 1e-15:
            break
    return h


def betainc(a, b, x):
    """Regularized incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def t_cdf(t, df):
    tail = 0.5 * betainc(df / 2.0, 0.5, df / (df + t * t))
    return 1.0 - tail if t >= 0 else tail


def _bisect(f, target, lo, hi):
    for _ in range(200):
        mid = (lo + hi) / 2.0
        if f(mid) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def t_ppf(q, df):
    """Quantile of Student's t with `df` degrees of freedom."""
    if q == 0.5:
        return 0.0
    if q < 0.5:
        return -t_ppf(1.0 - q, df)
    return _bisect(lambda t: t_cdf(t, df), q, 0.0, 1e6)


def norm_ppf(q):
    if q < 0.5:
        return -norm_ppf(1.0 - q)
    return _bisect(lambda z: 0.5 * (1.0 + math.erf(z / math.sqrt(2.0))), q, 0.0, 40.0)


def chi2_sf(x, k):
    """P(X > x) for a chi-square variable with k degrees of freedom (upper regularized gamma Q(k/2, x/2))."""
    a, x = k / 2.0, x / 2.0
    if x <= 0:
        return 1.0
    log_front = -x + a * math.log(x) - math.lgamma(a)
    if x < a + 1.0:  # series for P
        term = total = 1.0 / a
        ap = a
        for _ in range(1000):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) < abs(total) * 1e-16:
                break
        return max(0.0, 1.0 - total * math.exp(log_front))
    tiny = 1e-300  # continued fraction for Q
    b = x + 1.0 - a
    c, d = 1.0 / tiny, 1.0 / b
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = b + an / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        if abs(d * c - 1.0) < 1e-16:
            break
    return min(1.0, math.exp(log_front) * h)


def wilson(p, n, level=0.95):
    """Wilson score interval for a proportion p observed with (effective) sample size n."""
    if not n or n <= 0 or np.isnan(p):
        return float("nan"), float("nan")
    z = norm_ppf(0.5 + level / 2.0)
    z2n = z * z / n
    centre = (p + z2n / 2.0) / (1.0 + z2n)
    half = z / (1.0 + z2n) * math.sqrt(max(p * (1.0 - p), 0.0) / n + z * z / (4.0 * n * n))
    return max(0.0, min(p, centre - half)), min(1.0, max(p, centre + half))


def cluster_means(values, clusters):
    """Mean of `values` within each cluster (e.g. the seat rotations of one deal)."""
    return pd.Series(np.asarray(values, dtype=float)).groupby(np.asarray(clusters), sort=True).mean()


def cluster_ci(values, clusters, level=0.95):
    """(mean, lo, hi): t interval over cluster means, so rotations of the same deal are not treated as
    independent. The mean is the mean of cluster means (equal to the plain mean in balanced designs)."""
    means = cluster_means(values, clusters)
    g = len(means)
    mean = float(means.mean()) if g else float("nan")
    if g < 2:
        return mean, float("nan"), float("nan")
    half = t_ppf(0.5 + level / 2.0, g - 1) * float(means.std(ddof=1)) / math.sqrt(g)
    return mean, mean - half, mean + half


def win_rate_interval(shares, clusters, level=0.95):
    """(rate, lo, hi, effective n) for win shares in [0, 1] clustered by deal.

    The effective sample size is the number of independent Bernoulli trials with the same variance as the
    deal-clustered estimate, n_eff = p(1-p) / Var(mean of deal means), capped at the number of games. When that
    variance is zero (e.g. no wins at all) it falls back to the number of deals. A Wilson interval with n_eff is
    then bounded inside [0, 1] and never has zero width, also at 0% or 100%.
    """
    shares = np.asarray(shares, dtype=float)
    means = cluster_means(shares, clusters)
    n, g = len(shares), len(means)
    p = float(means.mean()) if g else float("nan")
    var = float(means.var(ddof=1)) / g if g > 1 else 0.0
    if var > 0 and 0 < p < 1:
        n_eff = min(float(n), p * (1.0 - p) / var)
    elif 0 < p < 1:
        n_eff = float(n)
    else:
        n_eff = float(g)
    lo, hi = wilson(p, n_eff, level)
    return p, lo, hi, n_eff
