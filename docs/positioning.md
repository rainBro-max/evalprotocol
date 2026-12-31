# TIM positioning draft (not the full manuscript)

Status: working draft for discussion. The paper is not "we propose a protocol"
(prescriptive); it is a *finding* paper about what benchmark row counts can and
cannot support, plus the operational rules that follow.

## Working title

1. **Rows are not replicates: design effects, effective sample sizes and the
   resolution limit of paired tests in indoor-localisation benchmarks**
2. What a benchmark's row count measures: design effects and test resolvability
   in UWB/BLE/Wi-Fi localisation studies
3. The effective sample size of an accuracy table (shorter, less specific)

Preferred: 1. Fits an instrumentation/measurement-science venue (TIM reads
"measurement", "effective sample size", "resolution limit" as its own vocabulary).

## Abstract (draft, 250 words)

Accuracy tables in indoor-localisation papers are compared row by row: hundreds
or thousands of test measurements enter significance tests as if independent.
They are not. Using four public benchmarks (two ranging, two fingerprinting),
eight algorithms each and two implementation tracks (project code,
scipy/scikit-learn), we measure how much of a benchmark's row count is real. Intra-class correlation ranges 0.015-1.000 and the design
effect 6.5-607: 259-4,289 test rows carry the information of 7.1-414.5
independent units, and row-level standard errors are 2.5-24.6 times too small,
which bootstrap on the same data confirms. Of 28 baseline comparisons, 16 are
unresolved, 4 pseudo-replicated and 8 resolution-limited: the exact paired
test cannot return a p-value below 2^(1-n), so with 7 units the Holm threshold
(0.0073) is below the attainable floor (0.0156). Applied to leaderboards, a
k-entry ranking needs at least
ceil(1 + log2(k(k-1)/(2 alpha))) units before any pair can be rejected: with
11 required for eight algorithms, 0 of 112 pairwise differences are
resolvable, even a 40-fold error. Two bounds close the design: a benchmark
needs at least max(floor(1 + log2(m/alpha)) + 1, n_power) independent units,
and with G positions no number of rows buys more than G/rho effective units. A
positive control on 65 units certifies a 92% effect that the same data at 8
units cannot resolve; on UCI HAR, 2,947 test rows from 9
subjects are worth 135-757, and the same floor blocks all 28 pairwise
comparisons. We recommend reporting independent units, n_eff, DEFF and the
minimum detectable improvement with any accuracy comparison.

## Contributions

1. **Magnitude, not anecdote.** Design-effect quantification for every
   (data set, algorithm) cell on four public benchmarks, replicated with
   reference implementations (scipy / scikit-learn) under the same protocol, so
   the result does not depend on our solvers.
2. **A diagnostic attribution.** Each claimed significance is attributed to one
   of four causes (supported / pseudo-replicated / resolution-limited /
   unresolved), separating two defects that the literature conflates:
   row-level pseudo-replication and the finite resolution of a rank test at
   small n. The public track reproduces the same mix (0 / 5 / 5 / 6 on 16 pairs).
3. **A closed-form resolvability boundary.** n >= floor(1 + log2(m/alpha)) + 1
   independent units are needed before the exact two-sided paired test can
   reject at all; below it power is zero for every effect size. At alpha = 0.05
   and m = 7 the boundary is n = 9, while three of the four benchmarks supply 7.
4. **A ceiling, and a design equation that closes the loop.**  With G
   independent positions, n_eff = G r / (1 + (r - 1) rho) is increasing in the
   rows per position r but bounded by G / rho, so no number of rows lets a
   design resolve an effect smaller than MDE(G / rho); the rows needed to
   reach T effective units are N_min = G T (1 - rho) / (G - T rho), finite only
   for T < G / rho and cheapest at one row per position.  Combined with the
   floor, a benchmark must supply at least max(floor(1 + log2(m/alpha)) + 1,
   n_power) independent units; the discrete attainable p-values also make the
   exact test conservative just above the boundary (at 9 units and m = 7 the
   realised level is 0.0039 against a 0.0073 threshold).  A positive control
   shows the diagnostic in both directions: on 65 real units a 92% improvement
   is certified (Holm p = 4.3e-19); truncating the same data to 8 units
   (235 rows) makes the exact test blind to it (Holm p = 0.0625) while the
   row-level test still reports p < 0.001.  The switch happens at 9 units, the
   closed-form boundary.
5. **Leaderboard resolution and the pairwise floor.** A `k`-entry leaderboard
   makes `m = k(k-1)/2` comparisons, so the floor becomes
   `n >= ceil(1 + log2(m/alpha))` units before any pair can be rejected: 11
   for eight algorithms, while three of the four benchmarks supply 7.  Run on
   every pair of the leaderboard, the exact Wilcoxon + Holm test resolves 0 of
   112 differences in the author track (0 of 40 in the public track).  On ACL
   BLE an algorithm 40 times worse (329 m against 8.17 m) is not resolvable,
   because the exact test's smallest p-value at 7 units (0.0156) is above the
   Holm threshold (0.0018); on UJIIndoorLoc Friedman rejects equality
   (p = 0.018) and the Nemenyi CD (1.84) still puts all eight algorithms in
   one clique, while bootstrap resampling puts the leader first in only 66%
   of resamples.  Rank stability is therefore not resolvability, and a
   significant omnibus test is not a resolved ranking.
6. **Where the effect comes from.** Granularity ladder and variance
   decomposition locate the correlation in the measurement position / space
   (39-84% of position-error variance) and in the row-by-anchor interaction
   (94% of UWB ranging-residual variance), i.e. the error is a property of where
   the receiver is, not of the individual sample.  One cell is an outlier worth
   a warning rather than an exception to the finding: RANSAC on ACL BLE has ICC
   0.015 and n_eff 414.5 of 4,289 rows, but its RMSE is 305.3 m against 1.9-8.2 m
   for the other seven solvers, so the near-zero correlation comes from erratic
   solutions, not from cleaner measurements.  A controlled check does not
   reproduce it: dropping the worst-residual anchor and re-solving leaves ICC at
   0.62 vs 0.51 (ACL UWB) and 0.71 vs 0.74 (ACL BLE), mean error 7.84 -> 6.73 m.
   DEFF is therefore a property of the data-solver pair and must be reported with
   the solver; a degenerate chain can make it vanish without the rows becoming
   informative, while ordinary per-row cleaning does not move it.
7. **Propositions, and a cross-domain check.**  P6-P8 state the row-level
   rejection probability `erfc(z / sqrt(2 DEFF))`, the iid-bootstrap coverage
   `2 Phi(z / sqrt(DEFF)) - 1` and the ceiling / rows frontier with proofs; each
   is verified numerically (max error 0.023 and 0.021 on 52 cells).  Applied
   unchanged to UCI HAR (30 subjects; 9 test subjects, 2,947 windows, eight
   scikit-learn classifiers) the diagnostic reproduces: n_eff 135-757 of 2,947
   rows, 3 of 7 comparisons supported, 3 pseudo-replicated (RF: row-level
   p = 1.6e-9, Holm 0.078) and 0 of 28 leaderboard pairs resolvable at 9 units
   against a floor of 11, while Friedman p = 4.4e-6 and the bootstrap puts the
   leader first in 95% of resamples.
8. **Reporting rules.** Report the number of independent units, n_eff, DEFF and
   the minimum detectable improvement at the observed unit count (table in
   README); a claim below the resolvability boundary should be reported as
   unresolved, not as "no difference".

## Relation to existing effective-sample-size work

The statistical machinery is not new.  Kish's design effect (1965) and ICC(1)
for clustered data are textbook, and machine-learning evaluation now imports the
same instrument:

- Anglin, K. (2026). Estimating Uncertainty in Classifier Performance with
  Applications to Large Language Models and Nested Data. arXiv:2606.26422
  [cs.AI]. Evaluates interval methods when texts are nested within individuals
  and shows that adjustment for effective N and degrees of freedom is needed.
- Noonan, A. (2026). The Exceedance Design Effect: Effective Sample Size for
  Thresholds under Clustering. arXiv:2608.21262 [stat.ML]. Shows that a data set
  has no single effective sample size: for a quantile threshold the count
  depends on the level asked for, with a closed form for 1 + (m - 1) rho_I(p).

What this study adds, and what a reviewer should be asked to judge, is narrower:

- **magnitude in this sub-field** -- DEFF 6.5-607 on four public benchmarks,
  i.e. 1-2 orders more than the ML-evaluation reports above cite, so the
  correction is not a rounding error but changes every published ranking that
  ignored it;
- **a closed-form resolvability boundary usable before data collection**
  (n >= floor(1 + log2(m/alpha)) + 1), which turns "not significant" into a
  planning statement about how many independent positions the campaign needs;
- **the solver caveat** -- within one data set (ACL BLE) eight solvers give ICC
  0.015-1.000 and DEFF 10.3-607, because one of them fails erratically (RMSE
  305 m); DEFF therefore belongs to the data-solver pair, and the low end is a
  diagnostic of failure, not a sign of information.  (That the effective sample
  size is not a single dataset constant is itself argued by Noonan 2026 for
  threshold estimands; the granularity ladder here reproduces the unit
  dependence for position errors and adds the solver dependence.)

## Section map and figure placement

| section | content | figure / table |
|---|---|---|
| 1 Introduction | row counts read as n; 11 -> 7 -> 8 -> 0 headline | Fig. 4 (boundary) |
| 2 Theory | P1-P8 with proofs (FWER, leakage, clustering, budget, power boundary, row-level level, coverage, ceiling) | — |
| 2 Data and protocol | 4 data sets, 8 algorithms, two implementation tracks, truth isolation | Table 1 (data sets) |
| 3 Design effect | ICC(1), Kish DEFF, n_eff, bootstrap check on real data | Fig. 1, Fig. 3 |
| 4 What claims die of | four-way attribution, public-track replication | Table 2 (ladder), Table 3 (attribution) |
| 5 Resolvability boundary | p_min(n) = 2^(1-n), min_pairs(alpha, m), shortfall in units | Fig. 4 |
| 6 Planning | MDE vs n curves, units needed for 15/20% | Fig. 5 |
| 7 Where the effect comes from | granularity ladder with bootstrap CIs, variance shares | Fig. 2 |
| 8 Design equation | floor, ceiling, effective level; positive control on 65 vs 8 units | Table 4 (design targets), Fig. 8 |
| 9 Leaderboard resolution | pairwise floor, CD cliques, rank stability vs resolvability | Fig. 7 |
| 10 Cross-domain check | UCI HAR: n_eff, attribution, leaderboard floor at 9 subjects | Fig. 9 |
| 11 Discussion | reporting rules; limits (illustrative audit sample; sub-domain) | — |

## Open decisions for the author

- Audit corpus: currently 8 open-access papers, all UJIIndoorLoc; expanding to
  30+ across two more benchmarks is the largest remaining upgrade.
- Cross-domain evidence currently rests on one benchmark (UCI HAR, 9 test
  subjects); a second non-localisation set would make the generalisation claim
  harder to dismiss.
- Authorship/affiliation: single author with no institutional affiliation is a
  screening risk at TIM; a co-author with an affiliation would change it.
- Whether the protocol machinery (the seven rules) stays as a secondary section
  or moves to a companion software note; the paper's claim no longer needs it.