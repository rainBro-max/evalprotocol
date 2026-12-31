r"""Analytic guarantees and failure-mode bounds for the evaluation protocol.

This module collects the statements that the protocol's design rests on.
Each proposition is stated in the docstring together with its proof; the
companion script ``evalprotocol.examples.theory_check`` verifies the numeric
predictions of P2--P5 by exact enumeration and Monte Carlo.

Notation
--------
n    number of paired instances in the test split
x_i  metric of the candidate algorithm on instance i
y_i  metric of a baseline on the same instance
d_i  = x_i - y_i, the paired difference (lower is better)
m    number of baselines compared against the selected algorithm
alpha family-wise significance level

P1  Family-wise error control
-----------------------------
Hypotheses.  (A1) Every instance contributes exactly one number per
algorithm, computed from predictions that were produced without access to
that instance's sealed truth ("truth isolation").  (A2) Under the null the
differences d_1..d_n are exchangeable.  (A3) The m baselines are fixed before
the test split is opened.  Then the protocol's admit rule (exact paired
Wilcoxon signed-rank per baseline, Holm adjustment over the m p-values, and a
bootstrap CI of the mean difference that excludes zero) satisfies
FWER <= alpha.

Proof.  Under (A2) the sign-rank statistic W- of the exact two-sided
Wilcoxon test is distribution-free: every rank assignment is equally likely,
so the rejection probability is exactly alpha' <= alpha.  Holm's procedure
rejects a hypothesis only at level alpha/(m - j + 1), hence controls the
family-wise error for any dependence among the m test statistics (Holm 1979,
Theorem 1).  Adding the CI requirement can only remove rejections.  The three
assumptions map one-to-one onto protocol mechanisms: (A1) is enforced by the
AST guard and the sealed view, (A2) by averaging restarts within an instance
so that each instance yields one scalar, and (A3) by the dev/validation/test
split discipline (no test-split inspection before the comparison set is
fixed).  QED.

P2  Leakage amplification
-------------------------
Let a candidate read the sealed truth on a fraction lambda of the test
instances (independently, probability lambda per instance) and otherwise be
statistically exchangeable with the baseline.  Assume the leaked instances
produce the largest absolute differences (a leak sets the error to zero, so
its displacement is at least the noise scale).  Let k*(n, alpha) be the
smallest number of negative differences for which the one-sided exact paired
Wilcoxon test (candidate better) rejects at level alpha.  Then the
probability that a conventional workflow certifies the candidate as
significantly better is at least

    P(Binomial(n, lambda) >= k*(n, alpha)).

Proof.  A leaked instance gives error 0 < baseline error, i.e. a negative
difference.  Conditional on K = k leaked instances, those k differences
occupy the k largest ranks, so W- >= k(2n-k+1)/2 and the one-sided test
rejects whenever k >= k*.  Taking the binomial tail gives the bound.  The
protocol replaces this with a structural test: the guard rejects any
algorithm whose source reads the truth (probability 0 of a false
certification, independent of lambda).  QED.

Remark.  The bound is loose for small lambda (a leak on 20% of instances is
rarely enough for a rank test at n=16) but the direction is the point: the
false-certification probability of an unguarded workflow is *increasing* in
lambda, whereas the guarded workflow is flat at zero for every lambda.

P3  Pseudo-replication (clustered restarts)
-------------------------------------------
Let instance i have mean error mu_i and restart noise eps_ir with variance
sigma^2, so e_ir = mu_i + eps_ir, r = 1..R, and let
rho = Var(mu) / (Var(mu) + sigma^2) be the intra-class correlation.  If the
nR numbers are treated as independent, the variance of the pooled mean is
estimated as Var(e)/(nR), whereas its true variance is
Var(mu)/n + sigma^2/(nR).  Hence

    Var_true / Var_naive = 1 + (R - 1) * rho,
    n_eff = nR / (1 + (R - 1) * rho),

and the naive t-statistic is inflated by sqrt(1 + (R-1) rho).
Proof.  Expand e_ir = mu_i + eps_ir; the two terms are independent with
Var(mu) = rho sigma_tot^2 and Var(eps) = (1-rho) sigma_tot^2.  Then
Var(mean) = rho sigma_tot^2/n + (1-rho) sigma_tot^2/(nR)
= sigma_tot^2 (1+(R-1)rho)/(nR).  Dividing by the naive estimate
sigma_tot^2/(nR) gives the ratio; the t-statistic is the mean over its
estimated standard error.  QED.

P4  Budget asymmetry
--------------------
Let f(b) = E[error of algorithm A when it may use b objective evaluations],
and suppose f is non-increasing.  If A is evaluated with budget b_A and the
baseline with b_B, the measured difference decomposes as

    measured = [f_A(b_A) - f_A(b_B)]  +  [f_A(b_B) - f_B(b_B)],
               \____ budget term ____/    \____ method term ____/

so a workflow without a hard budget cap attributes the budget term to the
method.  The term is bounded by f_A(b_B) - f_A(b_A) >= 0, which is directly
measurable by running A at both budgets; the protocol removes the term by
construction (both arms run under the same cap, and an over-budget algorithm
is rejected rather than truncated).  Proof.  Immediate by telescoping.  QED.

P5  Power boundary of the paired design
---------------------------------------
The two-sided exact Wilcoxon signed-rank test of n pairs can never return a
p-value below p_min(n) = 2^(1-n), because the most extreme rank pattern is
the all-negative assignment whose two-sided probability is 2/2^n.  Therefore,
even for an arbitrarily large true effect, a design with n pairs cannot
reject the null at level alpha unless

    n >= floor(1 + log2(m / alpha)) + 1         (Holm over m baselines)

and for a single baseline n >= floor(1 + log2(1 / alpha)) + 1.
Proof.  Under the null the 2^n sign assignments are equally likely; the
two-sided tail at the most extreme point is 2^(1-n).  Holm's smallest
threshold is alpha/m, so rejection requires 2^(1-n) < alpha/m.  QED.

Consequences used in the paper: at alpha=0.05 with m=2 baselines the smallest
admissible design is n=7 (p_min=0.0156, Holm 0.0313); with m=4 it is n=8;
at alpha=0.01 with m=2 it is n=9.  Designs at or below the boundary have
zero power regardless of effect size -- a property of the rank test, not of
the data.

P6  Row-level test level under unit-level correlation
-----------------------------------------------------
Let a benchmark supply G independent units (positions, subjects, sessions)
with r rows each, and let the error of a fixed algorithm on row (g, i) be

    e_gi = mu_g + eps_gi,   mu_g ~ (0, rho sigma^2),  eps_gi ~ (0, (1-rho) sigma^2),

independently.  Then the row-level mean over N = G r rows has variance
sigma^2 DEFF / N with DEFF = 1 + (r - 1) rho, whereas a row-level test
estimates sigma^2 / N.  Consequently the two-sided row-level test at nominal
level alpha rejects a true null with probability

    P(|Z| > z_{1-alpha/2} / sqrt(DEFF)) = erfc(z_{1-alpha/2} / sqrt(2 DEFF)),

which tends to 1 as DEFF grows, while the unit-level test on the G unit means
rejects with probability alpha.  Proof.  Var(mean) = (rho sigma^2)/G +
(1-rho) sigma^2/(G r) = sigma^2 (1 + (r-1) rho)/(G r); the row-level standard
error estimates sigma/sqrt(G r), so the test statistic is the unit-level one
times sqrt(DEFF): |t_row| > z iff |Z| > z / sqrt(DEFF).  QED.

P7  Coverage of the row-level bootstrap interval
------------------------------------------------
In the same model the iid (row-resampling) bootstrap reproduces the marginal
variance sigma^2, so its standard deviation estimates sigma/sqrt(N), while
the cluster (unit-resampling) bootstrap estimates sigma sqrt(DEFF/N).  The
ratio of the two standard deviations is therefore

    s_iid / s_cluster -> 1 / sqrt(DEFF),

and the fraction of cluster-bootstrap draws that fall inside the nominal
(1 - alpha) iid percentile interval is

    coverage = 2 Phi(z_{1-alpha/2} * s_iid / s_cluster) - 1
             -> 2 Phi(z_{1-alpha/2} / sqrt(DEFF)) - 1.

Proof.  Both bootstrap distributions are asymptotically normal around the
same estimate with standard deviations s_iid and s_cluster; a normal with
standard deviation s_cluster lies within +/- z s_iid with probability
2 Phi(z s_iid / s_cluster) - 1.  QED.  On the 52 benchmark cells the formula
with the measured ratio matches the observed coverage to a mean absolute
error of 0.021 (max 0.124), and with the theoretical ratio 1/sqrt(DEFF) to
0.052.

P8  A ceiling on effective units and the price of a position
------------------------------------------------------------
Under the model of P6 with G units of r rows each,

    n_eff(r) = G r / (1 + (r - 1) rho)

is strictly increasing in r with limit G / rho as r -> infinity, so no number
of rows buys more than G / rho effective units.  For T > G the fewest rows
that reach T < G / rho effective units is

    N_min = ceil( G T (1 - rho) / (G - T rho) ),

finite only for T < G / rho; for T <= G one row per unit suffices (N_min = G).
Over all G the minimum is N_min = T at G = T, one row per unit.
Proof.  n_eff(r) is a Möbius function of r with positive derivative
G(1-rho)/(1+(r-1)rho)^2; inverting n_eff(r) = T gives
r = T(1-rho)/(G - T rho), which is >= 1 iff T >= G, and N = G r.  The
denominator is positive iff T < G/rho; at G = T the expression collapses to
r = 1.  QED.

Corollary (leaderboard floor).  Applying P5 to a k-entry leaderboard, which
makes m = k(k-1)/2 comparisons, gives the pairwise floor
n >= floor(1 + log2(k(k-1)/(2 alpha))) + 1 units below which no pair can be
rejected at any effect size.
"""
from __future__ import annotations

import math
from statistics import NormalDist
from typing import Dict, List, Tuple

__all__ = [
    "p_min_two_sided",
    "min_pairs",
    "min_pairs_table",
    "effective_sample_size",
    "variance_inflation",
    "leakage_rejection_prob",
    "k_star",
    "exact_wilcoxon_null",
    "row_level_rejection_prob",
    "iid_bootstrap_coverage",
]


# ---------------------------------------------------------------------------
# P5: exact null distribution and power boundary
# ---------------------------------------------------------------------------
def exact_wilcoxon_null(n: int) -> List[float]:
    """Exact null distribution of W- = sum of ranks of negative differences.

    Returns a list ``c`` of length n(n+1)/2 + 1 where ``c[w]`` is the
    probability that W- = w under exchangeability (all 2^n sign patterns
    equally likely).  Restricted to n <= 20 by the 2^n enumeration.
    """
    if n > 20:
        raise ValueError("exact enumeration is limited to n <= 20")
    total = n * (n + 1) // 2
    counts = [0] * (total + 1)
    for mask in range(1 << n):
        w = 0
        for i in range(n):
            if mask & (1 << i):
                w += i + 1
        counts[w] += 1
    return [c / float(1 << n) for c in counts]


def p_min_two_sided(n: int) -> float:
    """Smallest attainable two-sided p-value of the exact Wilcoxon test."""
    if n < 1:
        raise ValueError("n must be >= 1")
    return min(1.0, 2.0 ** (1 - n))


def min_pairs(alpha: float = 0.05, m: int = 1) -> int:
    """Smallest n for which the exact paired design can reject at all.

    Holm over ``m`` baselines compares the smallest p-value against
    ``alpha / m``; the exact test attains ``2^(1-n)``, so rejection requires
    ``2^(1-n) < alpha / m``.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    if m < 1:
        raise ValueError("m must be >= 1")
    return int(math.floor(1.0 + math.log2(m / alpha))) + 1


def min_pairs_table(alphas=(0.05, 0.01), ms=(1, 2, 3, 4, 5, 8)) -> List[Dict]:
    """The boundary table quoted in the paper (P5)."""
    rows = []
    for alpha in alphas:
        for m in ms:
            n = min_pairs(alpha, m)
            rows.append({"alpha": alpha, "m": m, "min_pairs": n,
                         "p_min": p_min_two_sided(n),
                         "p_holm_best": min(1.0, m * p_min_two_sided(n))})
    return rows


# ---------------------------------------------------------------------------
# P3: clustering / pseudo-replication
# ---------------------------------------------------------------------------
def variance_inflation(restarts: int, rho: float) -> float:
    """Var_true / Var_naive for ``restarts`` correlated observations."""
    if restarts < 1:
        raise ValueError("restarts must be >= 1")
    if not 0.0 <= rho < 1.0:
        raise ValueError("rho must lie in [0, 1)")
    return 1.0 + (restarts - 1) * rho


def effective_sample_size(n: int, restarts: int, rho: float) -> float:
    """n_eff = nR / (1 + (R-1) rho)."""
    if n < 1:
        raise ValueError("n must be >= 1")
    return n * restarts / variance_inflation(restarts, rho)


# ---------------------------------------------------------------------------
# P2: leakage amplification
# ---------------------------------------------------------------------------
def _rejection_threshold(n: int, alpha: float) -> int:
    """Smallest number of negative differences for which the one-sided exact
    Wilcoxon test (candidate better, i.e. W- large) rejects at level alpha."""
    null = exact_wilcoxon_null(n)
    total = n * (n + 1) // 2
    for k in range(0, n + 1):
        w = k * (2 * n - k + 1) // 2   # k negative differences on the k largest ranks
        p = sum(null[w:])              # one-sided upper tail P(W- >= w)
        if p < alpha:
            return k
    return n + 1


def k_star(n: int, alpha: float = 0.05) -> int:
    """Smallest number of leaked instances that forces a rejection."""
    return _rejection_threshold(n, alpha)


def leakage_rejection_prob(n: int, lam: float, alpha: float = 0.05) -> float:
    """Lower bound P(Binomial(n, lam) >= k*) on the false-certification rate
    of an unadjusted workflow (P2)."""
    if not 0.0 <= lam <= 1.0:
        raise ValueError("lam must lie in [0, 1]")
    k = k_star(n, alpha)
    if k > n:
        return 0.0
    tail = 0.0
    for j in range(k, n + 1):
        tail += math.comb(n, j) * (lam ** j) * ((1.0 - lam) ** (n - j))
    return min(1.0, tail)


def _bound_tests(n: int) -> List[Tuple[int, float]]:
    return [(lambda_, leakage_rejection_prob(n, lambda_))
            for lambda_ in (0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0)]


# ---------------------------------------------------------------------------
# P6: row-level test level under unit-level correlation
# ---------------------------------------------------------------------------
def row_level_rejection_prob(deff: float, alpha: float = 0.05) -> float:
    """Probability that a row-level two-sided test rejects a true null (P6).

    The statistic is the unit-level one multiplied by sqrt(DEFF), so the
    rejection probability is P(|Z| > z_{1-alpha/2} / sqrt(DEFF)).  At DEFF = 1
    this is exactly alpha; it increases monotonically to 1.
    """
    if deff < 1.0 - 1e-12:
        raise ValueError("DEFF must be >= 1")
    z = NormalDist().inv_cdf(1.0 - alpha / 2.0)
    return math.erfc(z / math.sqrt(2.0 * deff))


# ---------------------------------------------------------------------------
# P7: coverage of the row-level bootstrap interval
# ---------------------------------------------------------------------------
def iid_bootstrap_coverage(deff: float, level: float = 0.95) -> float:
    """Coverage of the nominal ``level`` iid-bootstrap interval (P7).

    ``2 Phi(z_{level} / sqrt(DEFF)) - 1`` with ``z_{level}`` the two-sided
    normal quantile for ``level``.  At DEFF = 1 it returns ``level``; it is
    decreasing in DEFF and tends to 0.
    """
    if deff < 1.0 - 1e-12:
        raise ValueError("DEFF must be >= 1")
    if not 0.0 < level < 1.0:
        raise ValueError("level must lie in (0, 1)")
    z = NormalDist().inv_cdf(0.5 + level / 2.0)
    return max(0.0, 2.0 * NormalDist().cdf(z / math.sqrt(deff)) - 1.0)
