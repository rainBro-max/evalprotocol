# Committed result files

These JSON files are copies of what the scripts write to `output/` (which is
not tracked).  They are here so that every number quoted in the paper and the
README can be checked without re-running the pipeline; each one is regenerated
by the command in the second column.

| file | produced by | what it holds |
|---|---|---|
| `design_effect.json` | `python -m evalprotocol.examples.design_effect_study` | author track: per-cell ICC, DEFF, n_eff, bootstrap check; per-pair tests, MDE, units needed (4 data sets, 8 algorithms, 28 pairs) |
| `design_effect_public.json` | `python -m evalprotocol.examples.design_effect_study --public` | reference-implementation track (scipy / scikit-learn), 20 cells, 16 pairs, pinned library versions |
| `claim_diagnosis.json` | `python -m evalprotocol.examples.claim_diagnosis` | four-way attribution per pair (supported / pseudo-replicated / resolution-limited / unresolved) for both tracks |
| `granularity_icc.json` | `python -m evalprotocol.examples.granularity_icc` | granularity ladder with cluster-bootstrap intervals, nested variance shares, row-by-anchor decomposition |
| `filter_effect.json` | `python -m evalprotocol.examples.filter_effect` | negative control: drop the worst-residual anchor and re-solve; ICC does not move |
| `design_equation.json` | `python -m evalprotocol.examples.design_equation` | attainable p-values and realised level, ceiling `G/rho`, rows frontier, design targets for the four data sets |
| `positive_case.json` | `python -m evalprotocol.examples.positive_case` | positive control: 92% effect on UJIIndoorLoc, supported at 65 units, unresolvable at 8 |
| `ranking.json` | `python -m evalprotocol.examples.ranking_study` | leaderboard resolution per data set: average ranks, Friedman, Nemenyi CD and cliques, pairwise exact Wilcoxon + Holm, bootstrap rank stability, pairwise floor; per-unit scores included |
| `ranking_public.json` | `python -m evalprotocol.examples.ranking_study --public` | same leaderboard-resolution report for the reference-implementation track (5 algorithms per data set, 10 pairs each, 0 of 40 resolvable) |
| `propositions.json` | `python -m evalprotocol.examples.propositions_check` | numeric verification of P6-P8 and the leaderboard-floor corollary: simulated row-level rejection rates against `erfc(z/sqrt(2 DEFF))`, bootstrap coverage against the closed form (simulation and the 52 benchmark cells), the ceiling and rows frontier |
| `cross_domain.json` | `python -m evalprotocol.examples.cross_domain` | UCI HAR cross-domain check: per-classifier ICC/DEFF/n_eff/coverage, seven comparisons (row-level, DEFF-corrected, exact Holm), leaderboard floor at 9 test subjects |
| `audit.json` | `python -m evalprotocol.examples.published_audit` | audit of eight open-access UJIIndoorLoc papers (reporting, cross-paper dispersion, reversals, noise floor) |

Timestamps and paths are not stored in these files, so a re-run on the same
data reproduces them byte-for-byte apart from floating-point formatting.
