r"""Minimum detectable effect and required sample size on *independent units*.

The design-effect study shows how many rows a benchmark really has.  This
module answers the question that follows: with that many independent units,
what is the smallest improvement the benchmark can actually resolve?

Everything is computed for the paired unit-level test that the protocol uses
(exact Wilcoxon in practice; a paired t-test on unit means is the planning
approximation, since a power formula needs a variance).  The planning input is
the standard deviation ``s_d`` of the per-unit paired differences -- i.e. the
between-trajectory (or between-zone) heterogeneity of the *difference*, which
is what paired inference is up against.

    MDE   = (t_{n-1, 1-alpha/2} + ... ) * s_d / sqrt(n)      (noncentral t)
    n_req = smallest n such that MDE(s_d, n) <= delta

For comparison the module also returns the MDE a row-level (naive) analysis
would advertise, which replaces ``s_d / sqrt(n_units)`` by the pooled row
standard error.  The ratio of the two is, to first order, ``sqrt(DEFF)`` --
the factor by which a benchmark overstates what it can resolve.
"""
from __future__ import annotations

import math
from typing import Optional

__all__ = [
    "mde_paired",
    "required_units",
    "row_level_mde",
    "power_at",
]


def _nct_power(ncp: float, df: int, t_crit: float) -> float:
    from scipy import stats

    if ncp <= 0.0:
        return float(stats.t.cdf(t_crit, df) - stats.t.cdf(-t_crit, df))
    return float(stats.nct.sf(t_crit, df, ncp) + stats.nct.cdf(-t_crit, df, ncp))


def power_at(delta: float, sd_diff: float, n_units: int,
             alpha: float = 0.05) -> float:
    """Two-sided power of the paired t-test on ``n_units`` unit-level pairs."""
    from scipy import stats

    if n_units < 2 or sd_diff <= 0.0:
        return 0.0
    df = n_units - 1
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df))
    ncp = abs(delta) * math.sqrt(n_units) / sd_diff
    return _nct_power(ncp, df, t_crit)


def mde_paired(sd_diff: float, n_units: int, alpha: float = 0.05,
               power: float = 0.8) -> Optional[float]:
    """Smallest |delta| detectable with the paired test at the given power."""
    from scipy import stats

    if n_units < 2 or sd_diff <= 0.0:
        return None
    df = n_units - 1
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df))
    lo, hi = 0.0, 1.0
    while _nct_power(hi, df, t_crit) < power and hi < 1e6:
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _nct_power(mid, df, t_crit) < power:
            lo = mid
        else:
            hi = mid
    ncp = 0.5 * (lo + hi)
    return ncp * sd_diff / math.sqrt(n_units)


def required_units(sd_diff: float, delta: float, alpha: float = 0.05,
                   power: float = 0.8, max_n: int = 200000) -> Optional[int]:
    """Smallest number of paired units that detects ``delta`` with ``power``."""
    from scipy import stats

    if sd_diff <= 0.0 or delta == 0.0:
        return None
    z = float(stats.norm.ppf(1.0 - alpha / 2.0) + stats.norm.ppf(power))
    guess = max(2, int(math.ceil((z * sd_diff / abs(delta)) ** 2)))
    n = max(2, guess - 2)
    while n <= max_n:
        mde = mde_paired(sd_diff, n, alpha=alpha, power=power)
        if mde is not None and mde <= abs(delta):
            return n
        n += 1
        if n > guess * 4 + 50:
            return None
    return None


def row_level_mde(se_row: float, alpha: float = 0.05,
                  power: float = 0.8) -> Optional[float]:
    """MDE a row-level (naive) analysis would advertise, in the same units.

    ``se_row`` is the standard error of the naive mean difference computed by
    pooling rows (e.g. Welch).  Uses the normal approximation; with hundreds
    of rows the t correction is negligible.
    """
    from scipy import stats

    if se_row <= 0.0:
        return None
    z = float(stats.norm.ppf(1.0 - alpha / 2.0) + stats.norm.ppf(power))
    return z * se_row
