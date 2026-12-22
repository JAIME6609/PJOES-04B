# Reproducing the urban water allocation study

This package contains the synthetic inputs, the revised allocation model, the
search and selection algorithms, and the numerical results for the manuscript.
The original system is held fixed. The experiment asks how the choice of a plan
changes when persistent homology is used to select among solutions with similar
objective values. All computations run locally after installation.

## Start here

Extract the complete archive into a writable folder. In that folder, open a
terminal with Python 3.12 activated. A new environment keeps the study's
dependencies separate from those of other projects. The following example uses Conda.

```shell
conda create -n water-study python=3.12 pip
conda activate water-study
python -m pip install -r requirements.txt
python run_all.py --quick
```

The quick check reads the supplied results without replacing them. It verifies
the original source digest, runs the decoder and persistence tests, regenerates
three annual totals per scenario, checks the counts and hard bounds recorded
for 216,000 trial allocations, and recomputes all 450 final objective values.
It also checks the selection tolerance and the size of the paired test family.
It ends with `Quick check passed` on success. This check uses the stored plans
and skips the full set of optimisation and sensitivity runs.

To repeat the **complete experiment with 30 search seeds per scenario**, run

```shell
python run_all.py
```

This creates `rerun/` next to the launcher, copies only the program files and
instructions, then builds `rerun/results/` from source. The supplied `results/`
remains intact. Each full run needs a new destination. For a second run with
two worker processes, use

```shell
python run_all.py --output-dir second_run --workers 2
```

Primary searches run serially. Only the sensitivity and robustness stages use
worker processes, up to four by default. The launcher limits numerical library
threads to one per process and selects a noninteractive plotting backend.
Run with assertions enabled. On error, the launcher stops and leaves the
partial run available for inspection. Individual scripts write directly into
the `results/` folder beside them, so run them in a working copy if needed.

## Software and timing

The reference run used CPython 3.12.16 on Linux x86-64 with an Intel Xeon
Platinum 8573C and GCC 14.2.0. Direct Python dependencies are pinned in
`requirements.txt`. The actual platform and numerical backends are recorded in
`results/environment.json` and in the two validation reports.

For a full run, a C++17 compiler is strongly recommended. Make `g++` available
on the command path before launching Python. On Windows, a Linux environment
under WSL or a MinGW-w64 toolchain can provide it. The reference platform was
Linux. The modules build local libraries from `allocation.cpp` and
`topology_core.cpp` in `__pycache__/` on first import. The topology module can
also use `clang++`. If compilation or loading fails, the affected module
falls back to Python. To request both fallbacks explicitly, set the environment
variables `WATER_PURE_PYTHON=1` and `WATER_TOPOLOGY_PYTHON=1` before launch.
The many repeated persistence calculations can then take considerably longer.
Inspect `native` and `backend` in the quick check before a long run.

Floating-point reductions and random-number implementations can differ across
software versions and platforms. Even small differences can change rankings
during a search. Use the reference versions and compare unrounded values
before interpreting discrepancies. Search time excludes compilation and the
subsequent statistical analysis. TFHO shares the FHO search time and adds
the archive audit time. The `search_s`, `audit_s` and `total_s` columns are
in seconds. Local timings, the corresponding plot and rendered graphics can
differ from the supplied copies.

## Data provenance and decision rules

`original.py` preserves the [source program cited in the manuscript](https://github.com/JAIME6609/WATER-MODELS/blob/main/CODIGO-PJOES-04-01.py).
The archived file has Git blob identifier
`0d1d955d52ce7be6d2f9cde805ca85888197c9b0`. The SHA-256 digest appears in
`results/inputs/manifest.json`. The revised programs import the original
generator. Running the legacy file on its own invokes the earlier experiment.

The generator uses seed 42 for one synthetic year. Each of the six periods
sums two monthly volumes and averages monthly unit costs and risk scores.
Scenario adjustments precede triangular defuzzification. The compound case
retains both original factors of 1.08 on imports in periods 3–5, giving
1.1664 together. A separate sensitivity run keeps only the year-round
factor. The complete transformation from months to centroids is documented
in `results/inputs/README.txt`, `monthly.csv` and `triangles.csv` in that folder.
Volumes are in thousands of cubic metres. Risk scores are dimensionless.

`model.py` limits each redistribution to the smaller of unmet demand and
available residual capacity. Non-negativity, source–sector compatibility,
availability and demand are enforced in the repaired decoder. Withdrawal
caps, expenditure, coverage floors, quality, annual aquifer use and reuse
are penalised targets. A low objective value can coexist with violations.
For final plans, `violations.csv` reports counts, maxima and means of positive
excesses including zeros. Hard bounds use volume units and a tolerance of
10⁻⁷. Soft excesses use relative units except for coverage shortfalls, which
are fractional differences. Their counting tolerance is 10⁻¹⁰.

Three scenarios share search seeds 1–30. The multistart heuristic (MS), differential evolution (DE), genetic algorithm (GA) and FHO each make 600
objective evaluations per seed and scenario. The population is 24 where
applicable. FHO trial allocations are sorted by objective, and duplicates
are removed by rounding the allocation tensor to eight decimal places.
The main audit considers up to 80 distinct plans within 3% of the best
objective. TFHO minimises the structural index, then landscape area, then
objective value. The first 160 distinct plans are stored for sensitivity
analysis. Archive controls select by objective, coverage, reuse, lower median
objective, random draw or minimum worst shortfall. The random control
averages 100 draws per seed.

## Locating the evidence

Paths below are relative to `results/`. CSV files have headers. Numeric
fractions such as coverage and reuse are stored on a zero-to-one scale.

| Program | Main output and interpretation |
| --- | --- |
| `export_inputs.py` | `inputs/` contains monthly inputs, triangular numbers, scenario factors, limits, weights and reconstruction checks. |
| `validate_model.py`, `validate_topology.py` | `model_validation.json` and `topology_validation.json` record decoder comparisons, budget checks, known geometric examples and 205 comparisons with explicit simplex reduction. |
| `study.py` | `main.csv` contains the 450 final plans' metrics. `history.csv` tracks the best objective to date at each call. `hard_constraint_checks.csv` records the largest excess over all trials in each search. |
| `study.py` | `allocations.npz`, `archives/`, `archive.csv`, `selectors.csv`, `intervals.csv` and `violations.csv` give the allocation tensors, ranked candidates, selection controls, finite H₁ intervals and constraint diagnostics. |
| `statistics_report.py` | `stats/` contains summaries, paired differences, adjusted tests, rank correlations, individual pairs and `analysis_protocol.txt`. |
| `sensitivity.py` | `budget_population.csv` covers 600, 1,200 and 5,000 calls and population sizes 12, 24 and 48. MS has no population. `weight_sensitivity.csv` changes one coefficient by ±20% and renormalises the three objective weights when one changes. `single_import.csv` and `nitrate_screen.csv` report separate scenarios. |
| `robustness.py` | `tolerance.csv` varies archive size and tolerance. `geometry.csv` and `coordinate_ranges.csv` document representation, scaling, grid and filtration changes. `null.csv`, `null_envelopes.csv` and `perturbation.csv` examine permutations and noise. |
| `plots.py`, `export_tables.py` | `figures/` contains Figures 1–7 in PNG and PDF. `tables/` contains the numerical material for Tables 1–5, 3a and A1–A5. |
| `repair_check.py` | `repair_check.csv` compares the original and repaired allocation routines on seeds 1–5. Search-wide counts repeat for both selections. Sum over FHO rows alone for each version. |
| `check_results.py` | `duplicates.csv` audits the archives. `reconstruction.csv` checks scores and source ties. `service_balance.csv` compares minimum required volume with withdrawal caps. `screen_comparison.csv` compares the two illustrative quality thresholds. |

For example, the following code reads one final plan and its search archive
from the delivered package.

```python
import numpy as np

with np.load("results/allocations.npz", allow_pickle=False) as plans:
    x = plans["compound_2_TFHO"]
    print(x.shape, x[:, 0, 4])  # Residential volumes by source in period 5.
with np.load("results/archives/compound_2.npz", allow_pickle=False) as archive:
    print(archive["x"].shape, archive["f"][:5])
```

The axes of a final plan are source, sector and period. Sources are reservoir,
aquifer, reclaimed water and imports. Sectors are residential, industrial,
commercial, public services and urban green space. An archive adds a leading
axis for objective rank. `F` is the penalised objective. `phi` compares finite
loop and component persistence. `area` integrates the first three persistence
landscape levels. `switches` counts changes of the dominant source, and
`distance` averages Euclidean changes in four-source shares over 15 transitions.

## Interpretation and inference

Each statistical replicate is a search seed within one scenario. Reusing the
same seeds across scenarios preserves pairing. The study has a single water
system. The 95% percentile intervals use 10,000 whole-seed bootstrap draws
and are pointwise. The 18 two-sided paired tests use 99,999 random sign
assignments with a plus-one correction and Holm adjustment. They assume
exchangeability of the two labels within pairs under the reference null.
Differences in `stats/paired.csv` are left minus right. Percentage changes
use the mean on the right as the denominator.

The best FHO plan remains eligible. Selection therefore fixes the directions
of changes in the objective and structural index. Their paired contrasts are
descriptive. Area shares the same loops and enters the tie-break. Spearman
correlations use the FHO plan before selection. The permutation experiment
shuffles whole source-share vectors across periods within each group, sharing
each permutation across the archive and repeating selection 199 times per
seed. Perturbations apply 100 multiplicative draws at each log standard
deviation, 0.01 and 0.05. These exercises assess the geometry of a fixed
set of plans. They cannot establish reliability in service or environmental
benefit.

Holding the synthetic inputs fixed isolates the effect of search and selection.
The experiment supplies no city calibration, hydraulic network simulation or
field validation. The separate quality screen removes reclaimed water from
residential and public-service allocations and assigns an illustrative scale
of 11 mg N/L to a risk score of 0.45. The conversion is hypothetical. The
screen provides no evidence of measured nitrate, water safety or regulatory
compliance.

## Results supplied with this revision

A second, complete execution was run from source in a separate directory on
the reference machine. All 450 allocation tensors and 90 archives matched
element by element. The comparison of 32 CSV files omits elapsed time.
The machine-readable record is in `results/repeatability.json`. To apply
the same strict check to the default new run, use the following command in
the original extracted folder after `python run_all.py` has finished.

```shell
python compare_results.py rerun
```

For a run launched with a custom destination, replace `rerun` by that folder.
A different machine, numerical backend or package version can yield a different
search trajectory. The comparison stops at the first mismatch.

The two editable English Word files are in `documents/`. The response includes
a location index for the manuscript. References to page numbers use the
rendered layout, which can vary with Word and font availability.
`results/tables/` includes all eleven table numbers, sometimes split into
separate panels and extended to full precision. The seven scientific figures
are in `results/figures/` as vector PDFs and 450 dpi PNG files. The article's
input values are independent of the separate experimental quality screen.

For the illustrative nitrate reference, see Mexican Official Standard
[NOM-127-SSA1-2021, clause 5.1 and Table 2](https://sidof.segob.gob.mx/notas/docFuente/5650705).
`screen_comparison.csv` counts the two threshold definitions on precisely the
same twelve residential and public-service blends per plan. The remaining
three sectors are excluded from this comparison.
