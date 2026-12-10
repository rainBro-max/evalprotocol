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

# Full test suite
python -m pytest tests/ -q
```

Outputs are written to `output/evalprotocol_demo/` and `output/evalprotocol_acl/`,
including the main and inference tables, the auto-generated methods paragraph, the
claim audit, the manifest, per-instance raw results, and `case_study.json` — the
machine-readable source of every number quoted in the paper.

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

## Public data set

The real-data case uses the Aircraft Cabin Localization (ACL) data set
([doi:10.5281/zenodo.18373850](https://doi.org/10.5281/zenodo.18373850), CC BY 4.0),
2,210 UWB measurements from eight anchors along 19 trajectories. The data are **not**
redistributed here. `evalprotocol/datasets/acl.py` downloads four CSV files on first
use and verifies their SHA256 checksums. The loader discards the four truth-bearing
columns and audits the released split: all 660 rows of the released test file also
appear in the training file, so the case study partitions by trajectory instead.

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

`paper/methodology_en.tex` is the IMRaD methods paper describing the protocol.
It reports both demonstrations above; every number is traceable to the generated
`case_study.json` artifacts.

## Citation

A `CITATION.cff` file is provided. Once this repository is archived on Zenodo, use the
Zenodo-issued DOI to cite the software; until then, cite the paper and this repository
URL. Please replace the placeholder author fields in `CITATION.cff` before archiving.

## License

MIT — see [LICENSE](LICENSE). The ACL data set is third-party (CC BY 4.0) and is not
redistributed here; see `evalprotocol/datasets/acl.py` for its source and checksums.
