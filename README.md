# EvalProtocol

An executable, truth-isolated evaluation protocol for stochastic algorithm comparison.

EvalProtocol turns evaluation best practices into **enforced machinery** rather than
reporting guidelines. Rules are implemented as code paths: violating one either raises
an error or makes a manuscript claim inadmissible. It is decoupled from any particular
domain — the shipped examples cover localisation, but the protocol applies to any
comparison of stochastic algorithms over paired instances.

## Why this exists

Simulation-based algorithm comparisons repeatedly suffer from four failure modes:

1. **Truth leakage** — the candidate algorithm sees ground truth indirectly.
2. **Selection bias** — the same instances are used to design, select and report.
3. **Cost incomparability** — algorithms consume different evaluation budgets.
4. **Inference gaps** — a lower mean is reported without paired tests, multiplicity
   correction, effect sizes or intervals.

Existing guidelines treat these as recommendations. Recommendations can be violated
silently without changing the reported numbers. EvalProtocol makes them mandatory.

## Seven enforced rules

| # | Rule | On violation |
|---|---|---|
| 1 | Truth is unreachable: algorithms receive only `ProblemView(inputs)` | AST source guard rejects the algorithm; process isolation keeps truth out of the child entirely |
| 2 | Paired instances: all algorithms use identical seeds | Comparator aligns on seed; unmatched items are skipped, never compared unpaired |
| 3 | Three disjoint splits: dev designs, validation selects, test reports | Overlapping seed ranges raise a configuration error; the reporting entry point accepts test results only |
| 4 | Hard budget cap: every shared-objective evaluation is metered | Trial exceeding `cap x tolerance` is rejected |
| 5 | Two variance components: between-instance vs within-instance | Reported as separate fields; never collapsed into one standard deviation |
| 6 | Conditional metrics; coverage is a scenario property | Scorer uses an instance-level validity mask; coverage is identical for all algorithms |
| 7 | Full inference plus claim auditing | A "significant" claim failing Holm correction or whose interval crosses zero is rejected |

## Installation

```bash
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt   # Windows
# source .venv/bin/activate && pip install -r requirements.txt  # macOS / Linux
```

Requires Python 3.9+. `scipy` is optional: the framework falls back gracefully when it
is absent, but installing it enables exact Wilcoxon and Friedman tests.

## Reproduce the published results

```bash
# Synthetic demonstration (no external data, a few seconds)
python -m evalprotocol.examples.synthetic

# Public real-data case study (downloads ~2 MB on first run, SHA256-verified)
python -m evalprotocol.examples.acl_real

# Empirical validation of the protocol itself (6 scenarios x 100 replications)
# plus exact power-boundary and split-sensitivity analyses on ACL
python -m evalprotocol.examples.validation_study

# Multi-dataset case study: 4 public data sets x 8 algorithms each
# (downloads ~45 MB on first run for UJIIndoorLoc / UCI-402; ACL files are reused)
python -m evalprotocol.examples.multi_dataset

# Analytic guarantees P1-P5 verified numerically (~25 s)
python -m evalprotocol.examples.theory_check

# Audit of published comparisons on UJIIndoorLoc (~110 s, no download)
python -m evalprotocol.examples.published_audit

# Design effects and effective sample sizes of the four data sets
# (ICC, Kish DEFF, n_eff, MDE and bootstrap check per cell, ~4 min)
python -m evalprotocol.examples.design_effect_study

# Same analysis with reference implementations from scipy / scikit-learn
# (provenance pinned in the output JSON, ~7 min)
python -m evalprotocol.examples.design_effect_study --public

# Where the design effect comes from: granularity ladder (with cluster-bootstrap
# 95% intervals) and variance decomposition of ranging residuals and position errors (~70 s)
python -m evalprotocol.examples.granularity_icc

# Failure-mode attribution of every claimed improvement (author + public tracks, ~4 s)
python -m evalprotocol.examples.claim_diagnosis

# The five paper figures (~25 s, writes PDF + 300-dpi PNG to output/figures)
python -m evalprotocol.examples.make_figures

# Every headline number quoted in the text, recomputed from the JSON above
python -m evalprotocol.examples.headline_numbers

# Negative control for the solver caveat: drop the worst-residual anchor and
# re-solve (~1 min); ICC does not move
python -m evalprotocol.examples.filter_effect

# Design equation: attainable p-values, the effective level, the ceiling
# G / rho and the rows frontier, verified and applied to the four data sets (~45 s)
python -m evalprotocol.examples.design_equation

# Positive control on UJIIndoorLoc: a 92% improvement certified at 65 units,
# unresolvable once the same data is truncated to 8 units (~5 min)
python -m evalprotocol.examples.positive_case

# Leaderboard resolution: average ranks, Nemenyi CD, pairwise exact Wilcoxon +
# Holm, bootstrap rank stability and the pairwise floor (~11 min; --public ~11 min)
python -m evalprotocol.examples.ranking_study
python -m evalprotocol.examples.ranking_study --public

# Propositions P6-P8 and the leaderboard-floor corollary: simulation and
# closed-form checks (~10 s)
python -m evalprotocol.examples.propositions_check

# Cross-domain check on UCI HAR (30 subjects; 9 test subjects, 2,947 rows,
# eight scikit-learn classifiers, ~50 s once the 61 MB archive is extracted)
python -m evalprotocol.examples.cross_domain

# Full test suite
python -m pytest tests/ -q
```

Outputs are written to `output/evalprotocol_demo/`, `output/evalprotocol_acl/`,
`output/evalprotocol_validation/`, `output/evalprotocol_multi/`,
`output/evalprotocol_theory/`, `output/evalprotocol_audit/` and
`output/evalprotocol_design/`,
including the main and inference tables, the auto-generated methods paragraph, the
claim audit, the manifest, per-instance raw results, and `case_study.json` / `summary.json` — the
machine-readable source of every number quoted in the paper.  Copies of the
headline result JSON files are committed under `docs/results-json/` so that every
quoted number can be checked without running the code.

### Key results

In the synthetic demonstration the validation-selected candidate has 44% lower mean
RMSE on the test split, yet the Holm-adjusted p-value is 0.6787, Cliff's delta is -0.12
and the paired bootstrap 95% interval is [-3.25, 0.06]. The protocol refuses to label
it a significant improvement.

In the real-data case (ACL UWB data set), a robust variant reduces test RMSE by 8.1%
with a paired interval entirely below zero and Friedman p = 0.028, but the
Holm-adjusted p = 0.0625 at n = 7 keeps the significance claim inadmissible. A loose
row-level unpaired Welch test on the same predictions finds nothing (p = 0.32 / 0.16):
the two analyses disagree in opposite directions.

In the controlled validation matrix (100 replications per scenario), a conventional
workflow issued 126 false significance claims across 400 defect-injected comparisons,
whereas the enforced protocol issued 6 (all consistent with the nominal 5% level),
while preserving detection power for genuine improvements (58/100 versus 59/100).
An exact Wilcoxon analysis shows that with n = 7 test positions and two baselines
under Holm correction, significance is attainable only for fully concordant improvement
(W- = 0, p_Holm = 0.03125); a single smallest-rank reversal raises p_Holm to 0.0625.

Across four public data sets and eight algorithms per data set (28 winner-versus-baseline
pairs), the loose row-level Welch analysis declares 11 pairs significant, whereas the
paired Wilcoxon + Holm gate accepts none. The disagreement is concentrated in the two
ranging data sets (4/7 and 7/7 loose claims, 0/7 protocol claims); on the fingerprint
data sets neither rule finds an effect that survives correction.

Those 11 claims do not all die for the same reason, and two different defects are at
work (`design_effect_study.py`). Counting the independent units behind each benchmark
gives ICC(1) 0.015-1.000 (median 0.705) and Kish design effects of 6.5-607 (median 21.8):
the 259-4,289 test rows carry the information of 7.1-414.5 independent units (median
19.1), so a row-level standard error is 2.5-24.6 times too small (median 4.7).  For 31 of
the 32 cells the range is 7.1-86.3; the single exception is RANSAC on ACL BLE (ICC 0.015,
DEFF 10.3, n_eff 414.5), and that cell is a warning rather than a remedy: its RMSE is
305.3 m against 1.9-8.2 m for the other seven solvers, so the near-zero correlation comes
from erratic, essentially random failures, not from cleaner measurements.  A design effect
must therefore be quoted with the solver that produced the rows; a degenerate chain can
make it vanish without the rows becoming informative.  It does not vanish under ordinary
per-row cleaning: in a controlled check (`filter_effect.py`), taking least squares and
then dropping the single worst-residual anchor before re-solving leaves ICC at 0.62 vs
0.51 on ACL UWB and 0.71 vs 0.74 on ACL BLE (mean error 7.84 -> 6.73 m on BLE).  For
every non-degenerate solver the design effect stays between 6.5 and 607 (25-607 on the
two ranging sets), so 4,289 rows remain worth tens, not thousands.

Bootstrapping
the same 32 cells on the real data reproduces the formula rather than merely
illustrating it: a row-level (iid) bootstrap quotes an interval that covers only
6.8-74.5% of the unit-resampling distribution (nominal 95%, median 35.3%), and its
standard deviation is 0.04-0.56 of the unit-level one, i.e. 0.92-1.58 times the predicted
1/sqrt(DEFF). The paired-row standard error -- the most generous naive analysis, same
pairing but the row as the unit -- is still 1.3-27 times too small.

Paying the design effect removes 4 of the 11 claims, all on ACL UWB where the improvements
are 6.5-28%: p moves from 0.000-0.038 to 0.27-0.76. The remaining 7 (all ACL BLE, centroid
baseline 65-98% better) are large enough that a paired t-test on the 7 unit means certifies
them after Holm (p = 0.0027-0.029; one UCI-402 pair, 9.2%, also passes, p = 0.041). They
fail only because the pre-specified distribution-free exact Wilcoxon test cannot go below
p = 0.0156 with 7 units while Holm's threshold is 0.0073. The two defects are therefore
distinct: pseudo-replication kills 4 claims, the resolution of a rank test at n = 7 kills 7.
A protocol has to fix both; when an exact rank test is pre-specified, the only remedy is
more independent units.

### What the claims die of

`diagnose.py` turns that ladder into a four-way attribution for every comparison --
supported, pseudo-replicated, resolution-limited, unresolved -- and states the
shortfall in units.  On the author track (28 pairs) the counts are 0 supported, 4
pseudo-replicated (all ACL UWB, 6.5-28% improvements), 8 resolution-limited (seven
ACL BLE pairs at 65-98% plus one UCI-402 pair at 9.2%) and 16 unresolved; the public
track (16 pairs) gives 0 / 5 / 5 / 6.  The boundary is closed-form
(`theory.min_pairs`): at alpha = 0.05 with m baselines the exact two-sided Wilcoxon
test needs n >= floor(1 + log2(m/alpha)) + 1 independent units before rejection is
possible at all.  At m = 7 that is n = 9; ACL UWB, ACL BLE and UCI-402 supply 7 and
are short by 2 (resolvability ratio 0.46).  UJIIndoorLoc supplies 65 units, is
resolvable, and simply has no claim that survives.  A design below the boundary has
zero power at *every* effect size, so neither more rows nor a better algorithm can
rescue it -- only additional independent units can.  This is the operational
conclusion a benchmark designer can act on, and it is finer than "the test was not
significant": it says which repair, if any, makes the claim testable.

How many more is a planning question, and the design effect answers it (`power.py`). With
the observed between-unit dispersion of the paired difference, the smallest improvement
detectable at 80% power is 45.8% (median, ACL UWB), 59.8% (ACL BLE), 6.0% (UJIIndoorLoc,
65 spatial units) and 9.5% (UCI-402, 7 zones); the same rows read as independent advertise
0.6-7.5%. Reaching a 20% improvement needs a median of 18 independent units across the 28
pairs (medians 28, 46, 8.5 and 4 per data set) where the two ranging benchmarks supply 7.
The interval on ICC itself is wide when there are 7 measurement positions -- cluster-bootstrap 95%
CI 0.02-0.79 against point estimates 0.47-0.66 on ACL UWB -- and tight with 65 spatial
units (0.69-1.00 on UJIIndoorLoc): the design effect is an order-of-magnitude statement,
and even its lower bound is far above one.

### The conclusion does not depend on our implementations

The multi-dataset study uses solvers written for this project, which invites the
objection that the design effect is an artefact of those solvers.  The same
protocol, instances and analysis were therefore re-run with five reference
implementations per data set: `scipy.optimize.least_squares` with linear, weighted,
Huber, soft-L1 and Cauchy losses for ranging, and scikit-learn
`KNeighborsRegressor` / `NearestNeighbors` / `Ridge` for fingerprinting
(`public_baselines.py`; library versions and exact calls are written to
`output/evalprotocol_design_public/design_effect.json`; run with
`python -m evalprotocol.examples.design_effect_study --public`).  The 20 cells
(five per data set), compared as 16 winner-versus-baseline pairs, reproduce every
feature of the 28-pair author track: ICC 0.16-0.87, DEFF 6.5-480,
SE inflation 2.5-21.9x, n_eff 8.9-86.3, paired-row SE 1.5-22.7x too small, and an
iid-bootstrap 95% interval covering 4.3-76.9% of the unit-level distribution.  Of
the 16 pairs, 8 are row-level significant, 1 survives the design-effect correction,
5 a paired t-test, and none the exact Wilcoxon + Holm gate.  The minimum
detectable improvement is 34.2% (ACL UWB), 28.7% (ACL BLE), 6.5% (UJIIndoorLoc) and
14.1% (UCI-402), and 20% needs a median of 11 independent units -- 7 on the two
ranging sets.  The conclusion belongs to the design of the benchmarks, not to our
implementation choices.

### Where the design effect comes from

`granularity_icc.py` and `variance_components.py` split the variance of the
outcome into the levels of the design.  The ranging residuals decompose (balanced
row x anchor two-way model) as 4% row / 3% anchor / 94% interaction for UWB and 6%
/ 20% / 74% for BLE: anchor identity matters more for BLE, where the five anchors
over-report distance by 2.7-7.5 m on average against 0.38-0.96 m for the eight UWB
anchors.  These are mean biases; the squared-error variance is dominated by the
heavy-tailed row-by-anchor interaction, which is why the anchor component of the
variance is smaller than the biases suggest.  The position error is far more
structured: the nested shares are 46.3% between measurement positions, 18.4%
between ten-row time blocks, 35.4% within block for UWB and 84.3% / 9.6% / 6.1% for
BLE; on UJIIndoorLoc 10.0% building, 3.6% floor, 66.7% space, 19.6% position within
space, 0% within position (duplicate fingerprints give identical errors); on
UCI-402 39.1% zone and 60.9% position within zone.  In other words the error is
mostly a property of *where you are* -- geometry and persistent obstruction -- not
of the individual sample.

The granularity ladder makes the same point from the other side: the ICC belongs
to the unit, not to the data.  UJIIndoorLoc errors give ICC 0.17 with building as
the unit (3 buildings), 0.15 with floor (13), 0.80 with space (193) and 0.97 with
position (679); UWB ranging residuals give 0.02 with anchor as the unit, 0.07 with
position, 0.20 with position x anchor; BLE gives 0.20 / 0.19 / 0.86.  Cluster-bootstrap
95% intervals (whole units resampled) show the ladder is separated by more than point
estimates where it matters: on UJIIndoorLoc building 0.17 [0.00, 0.56] and floor 0.15
[0.06, 0.32] sit far below space 0.80 [0.69, 0.89] and position 0.97 [0.93, 0.99] -- the
building rung rests on three clusters, hence its interval reaches zero; on UCI-402 zone 0.39
[0.24, 0.46] sits above position 0.03 [0.00, 0.28]; on ACL the position level is
0.47 [0.25, 0.71] for UWB and 0.85 [0.76, 0.90] for BLE.  For the ranging
residuals the intervals overlap (UWB anchor 0.02 [0.01, 0.04] versus position x
anchor 0.20 [0.14, 0.48]; BLE 0.20 [0.01, 0.26] versus 0.86 [0.80, 0.90]), so
there the ladder is a point-ordering of fine interaction structure, not a
separation of levels.  A design effect quoted without its unit is therefore
meaningless: what makes a benchmark's row count an illusion is that the meaningful
unit -- the measurement position (19 on ACL), the space (193 on UJIIndoorLoc), the
zone (21 on UCI-402) -- supplies tens or hundreds of independent observations, not
thousands of rows.  On UCI-402 the position level adds no further clustering
(ICC 0.03, DEFF 1.0), so there the zone is the unit that matters.

The analytic guarantees (`evalprotocol/theory.py`, verified by `theory_check`) pin the
protocol's behaviour at the boundaries: with two baselines the exact paired design needs
`n >= 7` pairs before any claim is possible at all, and at `n = 7` only fully concordant
differences admit a claim; pseudo-replication inflates the variance by
`1 + (R-1) rho` (measured 1.55 against 1.50 at `rho = 0.5`); a 4x budget buys a 0.4%
apparent gain for a converged grid search but 34.1% for a random search.

The audit of eight open-access UJIIndoorLoc papers (`audit_corpus.py`,
`published_audit.py`) finds no statistical test and no dispersion measure in any of them,
six different partitions of the same benchmark, the same-named baselines differing by
43.5-196.8% across papers, and eight reversed method rankings. Under the protocol the
paired-difference dispersion on the same benchmark is 1.21 m (18.6% of the mean), so a
20% improvement would be detectable with about ten paired units. The gap is therefore
not only comparability: most of the audited benchmarks also supply fewer independent
units than any corrected test needs.  The corpus is an illustrative sample -- eight
papers from one benchmark, screened by hand -- not a prevalence estimate for the
field, and the claims here are scoped to it.

### The propositions the numbers rest on

Every empirical statement below is the finite-sample instance of a proposition
stated with its proof in `evalprotocol/theory.py`; `propositions_check.py`
verifies the numeric predictions (P1-P5 by `theory_check.py`):

| | statement | numeric check |
|---|---|---|
| P6 | a row-level two-sided test of a true null rejects with probability `erfc(z / sqrt(2 DEFF))` | simulation at G = 7, r = 40: DEFF 4.9 -> 0.364 against 0.376 predicted; 12.7 -> 0.584 / 0.582; 20.5 -> 0.688 / 0.665; 32.2 -> 0.750 / 0.730 (max error 0.023), while the unit-level test stays at 0.045-0.048 |
| P7 | the iid bootstrap interval covers with probability `2 Phi(z s_iid / s_cluster) - 1`, i.e. `2 Phi(z / sqrt(DEFF)) - 1` | simulation matches the ratio form to 0.046; on the 52 benchmark cells the closed form matches observed coverage to 0.021 (measured ratio) and 0.052 (DEFF) |
| P8 | `n_eff(r) = G r / (1 + (r - 1) rho)` rises to the ceiling `G / rho`; for T > G reaching T < G / rho takes `ceil(G T (1 - rho) / (G - T rho))` rows, for T <= G one row per unit, and the minimum over G is N = T at G = T | monotonicity, the bound, the closed form and its minimality verified numerically |
| Cor. | `pairwise_floor(k) = min_pairs(alpha, k(k - 1) / 2)` | holds for k = 2..12 |

P6 is the statement behind "row-level tests reject almost everything": at
DEFF = 20 a true null is rejected 69% of the time at the nominal 5%.  P7 is
the statement behind the coverage column of the bootstrap check.  P8 is the
ceiling: rows buy less and less, positions buy the rest.

### The design equation: a floor, a ceiling, and the price of a position

The resolution ladder and the MDE are two halves of one planning statement
(`design.py`, `design_equation.py`).  The **floor** is the exact test's own
discreteness: with `n` units the two-sided Wilcoxon p-value can only take
attainable values whose minimum is `2^(1-n)`, so against a Holm threshold
`alpha/m` the level the test actually realises is zero below
`floor(1 + log2(m/alpha)) + 1` units and, being discrete, conservative just
above it -- at `n = 9, m = 7` the realised level is 0.0039 against a 0.0073
threshold; at `n = 7` with one baseline it is 0.0469 against 0.05.  The
**ceiling** is the design's: with `G` positions and `r` rows each,
`n_eff = G r / (1 + (r-1) rho)` increases with `r` but stays below `G / rho`,
so no number of rows lets a benchmark resolve an effect smaller than
`MDE(sd, G / rho)`; the rows needed to reach `T` effective units are
`N_min = G T (1 - rho) / (G - T rho)`, finite only for `T < G / rho` and
cheapest at one row per position.  On the four benchmarks the observed `n_eff`
already sits at 96-100% of `G / rho` (ACL UWB 12.5 of 12.6, ACL BLE 7.0 of
7.0, UJIIndoorLoc 86.0 of 87.2, UCI-402 18.3 of 19.2): the rows are spent,
and what remains is positions.  The design equation therefore asks a benchmark
for `max(floor(1 + log2(m/alpha)) + 1, n_power)` independent units -- 22
positions for a 10% improvement on UJIIndoorLoc, 25 / 39 on ACL UWB / BLE for
20%, and 9 on UCI-402 where the floor binds (it supplies 7).

A positive control shows the diagnostic in both directions (`positive_case.py`,
a 60 m offset predictor, 92.1% worse than the best learner on UJIIndoorLoc):

| units | rows | exact Wilcoxon p | Holm p (m = 8) | row-level Welch p | verdict |
|---|---|---|---|---|---|
| 5 | 131 | 0.0625 | 0.50 | < 1e-300 | unresolved |
| 7 | 197 | 0.0156 | 0.125 | < 1e-300 | resolution-limited |
| 8 | 235 | 0.0078 | 0.0625 | < 1e-300 | resolution-limited |
| 9 | 273 | 0.0039 | 0.0313 | < 1e-300 | supported |
| 65 | 1,598 | 5.4e-20 | 4.3e-19 | < 1e-300 | supported |

The same 92% effect switches from "cannot be resolved" to "supported" at 9
units -- exactly the closed-form boundary for m = 8 -- while the row-level test
calls every rung significant, including the 5-unit design with 131 rows.
Below the boundary a benchmark is not reporting a weak effect; it is blind.

### Leaderboard resolution: a ranking needs 11 units before it can reject anything

A leaderboard of `k` algorithms makes `m = k (k - 1) / 2` pairwise comparisons.
With Holm's smallest threshold `alpha / m` and the exact test's floor
`2^(1 - n)`, no pair can be rejected at all below

    n >= ceil(1 + log2(m / alpha))        (pairwise_floor(k, alpha))

units: 11 for `k = 8` (`m = 28`) at `alpha = 0.05`, 8 for `k = 4`, 7 for
`k = 2`.  Three of the four benchmarks supply 7.  Running the protocol's
paired exact Wilcoxon + Holm on every pair of the leaderboard (`ranking.py`,
`ranking_study.py`) leaves **0 of 112 pairwise differences resolvable** in the
author track, and 0 of 40 in the public track (k = 5, m = 10, floor 9):

| data set | G | k | m | floor | resolvable | cliques | Friedman p | rank-1 conf. |
|---|---|---|---|---|---|---|---|---|
| ACL UWB | 7 | 8 | 28 | 11 | 0/28 | 1 | 0.202 | 0.60 |
| ACL BLE | 7 | 8 | 28 | 11 | 0/28 | 2 | 1.4e-06 | 1.00 |
| UJIIndoorLoc | 65 | 8 | 28 | 11 | 0/28 | 1 | 0.018 | 0.66 |
| UCI-402 | 7 | 8 | 28 | 11 | 0/28 | 1 | 0.0024 | 0.42 |
| **total** | | | | | **0/112** | | | |

Three things make the table more than a null result:

* **A 40-fold error is not resolvable at 7 units.**  On ACL BLE, RANSAC has a
  mean unit error of 329 m against 8.17 m for least squares; the gap is 3,931%
  and still cannot be called significant after Holm, because with 7 units the
  exact test's smallest p-value (0.0156) is above the Holm threshold (0.0018).
  The limit is the design, not the effect.
* **Omnibus significant, pairwise blind.**  Friedman rejects "all equal" on
  UJIIndoorLoc (p = 0.018) and ACL BLE (p = 1.4e-06), yet no pair survives;
  the Nemenyi critical difference on UJIIndoorLoc is 1.84 ranks and puts all
  eight algorithms in a single clique (Fig. 7a).  A significant Friedman test
  is not evidence that the ranking is resolved.
* **Rank stability is not resolvability.**  Resampling the 65 UJIIndoorLoc
  units puts the leader (RIDGE) first in 66% of resamples, with COS and NN1 at
  19% each (Fig. 7b); a bootstrap rank interval can look informative while the
  pairwise test can reject nothing.

The same statement can be read forwards as a design target: a benchmark that
wants to resolve its own leaderboard needs at least 11 independent positions
for eight entries, and the design equation above says what each further
comparison costs.

### Cross-domain check: the same diagnostic on UCI HAR

To test whether the finding is a property of localisation rather than of
benchmarking in general, the same machinery is applied unchanged to a
classification benchmark: UCI HAR (30 subjects, 561 features, 6 activities),
using the released subject-disjoint split (21 training subjects, 9 test
subjects, 2,947 test windows) and eight scikit-learn classifiers
(`cross_domain.py`, Fig. 9):

| | localisation (4 benchmarks) | UCI HAR |
|---|---|---|
| independent units G | 7-65 | 9 |
| test rows | 259-4,289 | 2,947 |
| ICC(1) | 0.015-1.000 | 0.009-0.064 |
| DEFF | 6.5-607 | 3.9-21.9 |
| n_eff | 7.1-414.5 | 135-757 |
| SE inflation | 2.5-24.6 | 2.0-4.7 |
| iid bootstrap coverage (nominal 95%) | 4.3-76.9% | 35-71% |

Accuracies span 77.0% (GNB) to 96.2% (LSVC). Against LSVC three of seven
comparisons are supported after Holm (KNN5, GNB, CENTROID), one is unresolved
(LOGREG) and three are pseudo-replicated: RF is 3.6 points behind with a
row-level p of 1.6e-9, but the DEFF-corrected p is 0.13 and the exact Holm p
0.078; ET (4.7e-4 -> 0.25) and HGB (2.8e-7 -> 0.15) behave the same way. On
the leaderboard the eight classifiers need 11 units before any pair can be
rejected; with 9 test subjects **0 of 28 pairs are resolvable**, while
Friedman rejects equality (p = 4.4e-6), the Nemenyi CD (4.95) leaves a single
clique and the bootstrap puts LSVC first in 95% of resamples. The unit-level
paired test can also be *more* sensitive than the row-level one: LSVC against
LOGREG has exact p = 0.039 against a row-level p of 0.133, because pairing
removes the between-subject variance; it is simply not below the Holm
threshold (0.0071).

The failure modes travel -- a 2,947-row table is worth 135-757 independent
rows, and the leaderboard floor (11) is above the number of test subjects (9)
even though the split is subject-disjoint and row-level p-values reach
1e-106 -- and the diagnostic is not a blanket veto: on the same data it
certifies three differences, flags three as pseudo-replicated and calls one
unresolved.

## Figures

Nine vector figures (PDF + 300-dpi PNG) are produced by
`python -m evalprotocol.examples.make_figures` into `output/figures`; a copy with
full captions sits in `docs/figures/`.

| file | content |
|---|---|
| `fig1_design_effect` | per-cell DEFF for both tracks; n_eff against test rows |
| `fig2_granularity` | ICC ladder with cluster-bootstrap 95% intervals, six panels |
| `fig3_bootstrap` | coverage of a row-level 95% CI; observed sd ratio against 1/sqrt(DEFF) |
| `fig4_resolvability` | region of (n units, m baselines) where the exact paired test can reject at all |
| `fig5_mde` | minimum detectable improvement against number of independent units |
| `fig6_design_equation` | rows-versus-positions frontier; positive control across k units |
| `fig7_leaderboard` | Nemenyi critical-difference diagram and bootstrap rank stability |
| `fig8_nomogram` | design nomogram (MDE vs units) and units available vs required |
| `fig9_cross_domain` | UCI HAR: n_eff per classifier; row-level, DEFF-corrected and exact p |

![Design effects](docs/figures/fig1_design_effect.png)
![Granularity ladder](docs/figures/fig2_granularity.png)
![Design equation and positive control](docs/figures/fig6_design_equation.png)
![Leaderboard resolution](docs/figures/fig7_leaderboard.png)
![Design nomogram](docs/figures/fig8_nomogram.png)
![Cross-domain check](docs/figures/fig9_cross_domain.png)

## Public data sets

The multi-dataset study uses four public data sets. None is redistributed here; each
loader downloads the files on first use and verifies SHA256 checksums.

| Data set | Modality | Rows | Instances | Source |
|---|---|---|---|---|
| ACL UWB | range-based, 8 anchors | 2,210 | 19 measurement positions | [doi:10.5281/zenodo.18373850](https://doi.org/10.5281/zenodo.18373850), CC BY 4.0 |
| ACL BLE | range-based, 5 anchors | 11,166 | 19 measurement positions | same release |
| UJIIndoorLoc | WiFi fingerprint, 520 WAPs | 21,048 | 195 spatial units | [UCI 310](https://archive.ics.uci.edu/dataset/310/ujiindoorloc), doi:10.24432/C5MS59 |
| UCI-402 | WiFi fingerprint, 31 APs | 1,539 | 21 zones | [UCI 402](https://archive.ics.uci.edu/dataset/402/), doi:10.24432/C55K6K |

The ACL loader discards the four truth-bearing columns and audits the released split:
all 660 rows of the released test file also appear in the training file, so the case
study partitions by measurement position (``mess_id``) instead.  Each ACL
``mess_id`` is a fixed spot in the cabin measured repeatedly over time (98-164 rows
for UWB, 405-1,022 for BLE), not a moving track; the loader keeps the variable
name ``trajectories`` for backward compatibility, but the unit is a position.

The cross-domain check uses UCI HAR (archive id 240, 61 MB).  The archive is
not redistributed here: download
`human+activity+recognition+using+smartphones.zip` from
<https://archive.ics.uci.edu/dataset/240/> into `data/public/har/har.zip`;
`evalprotocol.datasets.har` extracts it on first use and reads only the
released training and test files.  The released split is subject-disjoint
(21 training subjects, 9 test subjects).

## Benchmark card: your table, one command

`evalprotocol.card` turns a long-format results table (one row per measurement,
`algorithm,unit,value`) into the same report the paper builds by hand:

```bash
python -m evalprotocol.card results.csv --boot 400 --json card.json
```

It prints, for every algorithm, rows, mean, ICC(1), DEFF, n_eff and SE
inflation; the exact-test floor for the `m` comparisons and whether the
benchmark clears it; the best algorithm against every other one with the naive
row-level p, the DEFF-corrected p, the paired exact Wilcoxon p after Holm, the
minimum detectable improvement and the attribution label; and the leaderboard
floor for `k` entries.  The `unit` column is the independent replicate --
a measurement position, a subject, a session -- not the row.

## Using the protocol with your own algorithms

```python
from evalprotocol import EvaluationProtocol, ProtocolConfig, Instance

def make_instance(seed: int, split: str) -> Instance:
    # inputs: visible to the algorithm; truth: sealed; valid: judgeable targets
    return Instance(seed, split, inputs=..., truth=..., valid=...)

def score(instance: Instance, prediction) -> dict:
    # evaluated in a context that holds the sealed truth
    return {"rmse": ..., "mean_all": ..., "coverage": ...}

def my_algorithm(view, budget):
    # only view.inputs is accessible; each objective call consumes budget
    ...
    return prediction

cfg = ProtocolConfig(
    splits={"dev": [1, 15], "validation": [2001, 15], "test": [1001, 50]},
    restarts=2, budget=9000, alpha=0.05, isolate=True)
study = EvaluationProtocol(cfg, make_instance, score).study(
    {"BASE": baseline_algorithm, "PROP": my_algorithm})
```

An external simulator can inject precomputed scores via `evaluate_batch()`;
`evalprotocol.adapters.wsn` maps a `config.yaml` to `ProtocolConfig` for the original
MATLAB/WSN testbed.

## Paper

The repository is the artefact behind a finding paper in preparation: *Rows are not
replicates: design effects, effective sample sizes and the resolution limit of paired
tests in indoor-localisation benchmarks*.  `docs/positioning.md` holds the positioning
draft (working title, abstract, contribution list, section-figure map).  The earlier
protocol paper `paper/methodology_en.tex` is superseded: it does not contain the design
effect, resolvability or attribution results on which the current claims rest.

## Citation

`CITATION.cff` (version 0.5.0) carries the software metadata and a `preferred-citation`
for the paper in preparation.  Archive a release on Zenodo and cite the DOI:
<https://doi.org/10.5281/zenodo.25049786>.

## License

MIT — see [LICENSE](LICENSE). The ACL data set is third-party (CC BY 4.0) and is not
redistributed here; see `evalprotocol/datasets/acl.py` for its source and checksums.
