#!/usr/bin/env python3
"""Seed-level inference for the synthetic urban water allocation case study.

All uncertainty estimates condition on one synthetic input instance. The analysis
uses search seeds as blocks. No source, period, archive entry or scenario is
counted as an independent replicate of the water system.

Run from any directory with Python 3.10+, NumPy, pandas and SciPy installed.
Read results/stats/analysis_protocol.txt for interpretation and limitations.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
BOOTSTRAP_DRAWS = 10_000
SIGN_DRAWS = 99_999
BOOTSTRAP_SEED = 260_107
SIGN_SEED = 260_108
SCENARIOS = ("baseline", "pollution", "compound")


def ci(draws: np.ndarray) -> tuple[float, float]:
    """Pointwise two-sided percentile interval, ignoring undefined resamples."""
    valid = draws[np.isfinite(draws)]
    if valid.size < 2:
        return np.nan, np.nan
    low, high = np.quantile(valid, (0.025, 0.975), method="linear")
    return float(low), float(high)


def describe(values: np.ndarray, blocks: np.ndarray) -> dict[str, float]:
    """Sample dispersion and percentile bootstrap intervals for mean and median."""
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("Expected one finite observation for each seed.")
    resamples = values[blocks]
    mean_lo, mean_hi = ci(resamples.mean(axis=1))
    med_lo, med_hi = ci(np.median(resamples, axis=1))
    return {
        "n": len(values), "mean": values.mean(), "sd": values.std(ddof=1),
        "mean_ci_low": mean_lo, "mean_ci_high": mean_hi,
        "median": np.median(values), "median_ci_low": med_lo, "median_ci_high": med_hi,
        "q25": np.quantile(values, 0.25), "q75": np.quantile(values, 0.75),
        "min": values.min(), "max": values.max(),
    }


def paired_summary(left: np.ndarray, right: np.ndarray, blocks: np.ndarray) -> dict[str, float]:
    """Differences use left minus right. Relative changes divide by the right mean."""
    delta = left - right
    result = describe(delta, blocks)
    tol = 1e-12 * max(1.0, np.abs(left).max(), np.abs(right).max())
    result.update({
        "left_mean": left.mean(), "right_mean": right.mean(),
        "left_below_right": int(np.count_nonzero(delta < -tol)),
        "left_equal_right": int(np.count_nonzero(np.abs(delta) <= tol)),
        "left_above_right": int(np.count_nonzero(delta > tol)),
    })
    den = right.mean()
    ratio = 100 * delta.mean() / den if abs(den) > tol else np.nan
    denominators = right[blocks].mean(axis=1)
    boot_ratio = np.divide(
        100 * delta[blocks].mean(axis=1), denominators,
        where=np.abs(denominators) > tol, out=np.full(len(blocks), np.nan),
    )
    low, high = ci(boot_ratio)
    result.update({"pct_change": ratio, "pct_ci_low": low, "pct_ci_high": high,
                   "pct_valid_resamples": np.isfinite(boot_ratio).sum()})
    return result


def spearman_rows(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Re-rank each row, including ties created by bootstrap resampling."""
    x_rank = rankdata(x, method="average", axis=1)
    y_rank = rankdata(y, method="average", axis=1)
    x_rank -= x_rank.mean(axis=1, keepdims=True)
    y_rank -= y_rank.mean(axis=1, keepdims=True)
    scale = np.sqrt((x_rank ** 2).sum(axis=1) * (y_rank ** 2).sum(axis=1))
    return np.divide((x_rank * y_rank).sum(axis=1), scale, where=scale > 0,
                     out=np.full(len(scale), np.nan))


def correlate(x: np.ndarray, y: np.ndarray, blocks: np.ndarray) -> dict[str, float]:
    """The correlation unit is a pre-selection FHO plan, one per search seed."""
    rho = spearman_rows(x[None, :], y[None, :])[0]
    distribution = spearman_rows(x[blocks], y[blocks])
    low, high = ci(distribution)
    return {"n": len(x), "spearman_rho": rho, "ci_low": low, "ci_high": high,
            "valid_bootstrap_draws": np.isfinite(distribution).sum()}


def paired_permutations(deltas: np.ndarray, n_draws: int = SIGN_DRAWS) -> np.ndarray:
    """Two-sided paired sign permutations of the mean difference by scenario.

    Columns are separate contrasts. Each row is a complete search seed.
    Common Monte Carlo signs across columns preserve the seed grouping. The
    columns are never pooled, and Holm requires no independence across them.
    Per comparison, the reference null is within-seed label exchangeability,
    equivalently sign invariance of the paired differences under the null.
    """
    if deltas.ndim != 2 or not np.isfinite(deltas).all() or n_draws <= 0:
        raise ValueError("Invalid permutation matrix or number of draws.")
    rng = np.random.default_rng(SIGN_SEED)
    observed = np.abs(deltas.mean(axis=0))
    tie_tol = 64 * np.finfo(float).eps * np.abs(deltas).mean(axis=0)
    hits = np.zeros(deltas.shape[1], dtype=np.int64)
    for start in range(0, n_draws, 4096):
        count = min(n_draws - start, 4096)
        signs = 2 * rng.integers(0, 2, (count, len(deltas)), dtype=np.int8) - 1
        null = np.abs(signs @ deltas / len(deltas))
        hits += (null >= observed - tie_tol).sum(axis=0)
    return (hits + 1.0) / (n_draws + 1.0)


def holm(p: np.ndarray) -> np.ndarray:
    """Holm step-down adjusted p-values returned in the input order."""
    if p.ndim != 1 or not np.all((p >= 0) & (p <= 1)):
        raise ValueError("Expected a vector of p-values in [0, 1].")
    order = np.argsort(p, kind="stable")
    adjusted = np.empty_like(p, dtype=float)
    adjusted[order] = np.minimum(
        np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)), 1.0,
    )
    return adjusted


SEARCH_METHODS = ("MS", "DE", "GA", "FHO", "TFHO")
RULES = ("FHO", "TFHO", "Coverage", "Reuse", "Median", "Random", "Shortfall")
COMMON = ("F", "phi", "area", "switches", "distance", "coverage", "reuse", "shortage")
COMMON += ("p0", "p1", "worst", "import_share")
MAIN_METRICS = COMMON + ("cost_norm", "vulnerability", "environment", "penalty",
                        "search_s", "audit_s", "total_s", "direct_cost", "gw_use")
# Fixed family chosen before reading outcome values. No tests on selection-ordered
# FHO/TFHO comparisons for the objective or the topological structural index.
TESTS = (("TFHO", "area"), ("TFHO", "switches"), ("TFHO", "distance"),
         ("DE", "F"), ("GA", "F"), ("MS", "F"))


def read_complete(path: Path, methods: tuple[str, ...],
                  metrics: tuple[str, ...]) -> pd.DataFrame:
    """Prevent row duplication, hidden seed exclusion and unmatched comparisons."""
    data = pd.read_csv(path, float_precision="round_trip")
    keys = ["scenario", "method", "seed"]
    missing = set([*keys, *metrics]) - set(data.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    data = data.set_index(keys, verify_integrity=True)
    expected = pd.MultiIndex.from_product([SCENARIOS, methods, range(1, 31)], names=keys)
    absent = expected.difference(data.index)
    extra = data.index.difference(expected)
    if len(absent) or len(extra):
        raise ValueError(f"{path}: incomplete or unexpected design. "
                         f"First missing records {absent[:4].tolist()}. "
                         f"First unexpected records {extra[:4].tolist()}.")
    data = data.loc[expected, list(metrics)].sort_index().astype(float)
    if not np.isfinite(data.to_numpy()).all():
        raise ValueError(f"{path}: non-finite value. No seeds may be silently removed.")
    return data


def summary_table(data: pd.DataFrame, methods: tuple[str, ...],
                  blocks: np.ndarray) -> pd.DataFrame:
    """One row per scenario, method and outcome, with pointwise 95% intervals."""
    rows = []
    for scenario in SCENARIOS:
        for method in methods:
            panel = data.loc[(scenario, method)]
            for metric, values in panel.items():
                rows.append({"scenario": scenario, "method": method, "metric": metric,
                             **describe(values.to_numpy(), blocks)})
    return pd.DataFrame(rows)


def contrasts(data: pd.DataFrame, comparisons: list[tuple[str, str]],
              blocks: np.ndarray) -> pd.DataFrame:
    """Paired summaries for all outcomes. The 18-test family is handled separately."""
    rows = []
    for scenario in SCENARIOS:
        for left, right in comparisons:
            for metric in data:
                x = data.loc[(scenario, left)][metric].to_numpy()
                y = data.loc[(scenario, right)][metric].to_numpy()
                rows.append({"scenario": scenario, "left": left, "right": right,
                             "metric": metric, **paired_summary(x, y, blocks)})
    return pd.DataFrame(rows)


def test_family(data: pd.DataFrame, paired: pd.DataFrame) -> pd.DataFrame:
    """All 18 contrasts, including the nominal and multiplicity-adjusted p-values."""
    metadata, columns = [], []
    cols = ["scenario", "left", "right", "metric"]
    lookup = paired.set_index(cols, verify_integrity=True)
    for scenario in SCENARIOS:
        for method, metric in TESTS:
            key = (scenario, method, "FHO", metric)
            record = lookup.loc[key]
            delta = data.loc[(scenario, method)][metric] - data.loc[(scenario, "FHO")][metric]
            columns.append(delta.to_numpy())
            metadata.append({**dict(zip(cols, key)), "n": len(delta),
                             "mean": record["mean"], "mean_ci_low": record["mean_ci_low"],
                             "mean_ci_high": record["mean_ci_high"]})
    tests = pd.DataFrame(metadata)
    tests["p_raw"] = paired_permutations(np.column_stack(columns))
    tests["p_holm"] = holm(tests["p_raw"].to_numpy())
    tests["family_size"] = len(tests)
    tests["reject_at_0.05"] = tests["p_holm"] <= 0.05
    return tests


def correlations(data: pd.DataFrame, blocks: np.ndarray) -> pd.DataFrame:
    """Two external measures computed on the FHO optimum before topological filtering."""
    rows = []
    for scenario in SCENARIOS:
        primary = data.loc[(scenario, "FHO")]
        for metric in ("switches", "distance"):
            rows.append({"scenario": scenario, "method": "FHO", "metric": metric,
                         **correlate(primary["phi"].to_numpy(), primary[metric].to_numpy(), blocks)})
    return pd.DataFrame(rows)


def seed_pairs(data: pd.DataFrame) -> pd.DataFrame:
    """Wide table of matched FHO and TFHO outcomes at the original seed resolution."""
    rows = []
    for scenario in SCENARIOS:
        fho, tfho = (data.loc[(scenario, m)] for m in ("FHO", "TFHO"))
        frame = pd.DataFrame({"scenario": scenario, "seed": fho.index.to_numpy()})
        for metric in COMMON:
            frame[f"{metric}_FHO"] = fho[metric].to_numpy()
            frame[f"{metric}_TFHO"] = tfho[metric].to_numpy()
            frame[f"{metric}_difference"] = (tfho[metric] - fho[metric]).to_numpy()
        rows.append(frame)
    return pd.concat(rows, ignore_index=True)


PROTOCOL = f"""Statistical protocol for the fixed synthetic instance

The unit of replication is a search seed, conditional on a single system generated
with synthetic seed 42. The same 30 search seeds, 1 through 30, are used for each
method and scenario. Each paired analysis is stratified by scenario. The three
scenarios never supply 90 independent system observations. All outcome and
interval estimates describe variation across repeated searches on this instance.

Summary and paired tables
summary.csv and selector_summary.csv give scenario-specific arithmetic means,
sample standard deviations (ddof=1), medians, quartiles and extreme values.
Each paired comparison is left minus right within seed. Its median is the median
of the paired differences. Percentage change is 100 times the difference of
the two sample means divided by the mean on the right. A negative percentage
denotes a reduction. Percentage changes are omitted if the denominator is
numerically zero. With very small denominators, prefer absolute differences.
The numerical tie threshold for counts is 1e-12 times the greater of one and
the largest absolute input in the two series. Estimates use unrounded data.
Random summarises one within-archive mean over 100 random draws per seed.
These draws never enter the bootstrap or permutation analysis as new seeds.

Pointwise intervals
For each CI the 2.5th and 97.5th percentiles of {BOOTSTRAP_DRAWS:,} bootstrap estimates
use linear quantile interpolation. The same complete-seed index matrix is used
for all outcomes, scenarios and methods (NumPy default_rng, seed {BOOTSTRAP_SEED}).
Indices are drawn uniformly with replacement and paired values move together.
These are marginal 95% intervals, not simultaneous confidence regions. The
reported standard deviation is the spread of observed seeds, not a standard
error. Runtime intervals additionally reflect the execution environment.

Paired permutation comparisons
tests.csv records a single 18-comparison Holm family fixed for this revision.
Within each of the three scenarios, TFHO is contrasted with FHO on landscape
area, dominant-source switches and mean consecutive share distance. MS, DE
and GA are each contrasted with FHO on the primary objective. The statistic
is the absolute paired mean difference. Under within-pair exchangeability,
swap labels by independent equiprobable signs on seed differences. A common
sign vector is used for each Monte Carlo draw across all columns, preserving
the seed pairing. There are {SIGN_DRAWS:,} draws (NumPy default_rng, seed {SIGN_SEED}).
Count ties in the tail, add one to the extreme count and to the draw count,
then apply Holm's step-down correction across all 18 p-values. The smallest
attainable Monte Carlo p-value is 0.00001. The chosen adjusted threshold is 0.05.
Holm control does not require the tests to be independent. Exchangeability is
an assumption of the reference null. These paired tests do not guard against
departures from that assumption, nor do they establish differences in cities.

The rule mechanically orders the FHO/TFHO comparison on the structural index
and objective. Both receive descriptive intervals only. Landscape area is a
secondary tie-breaker and shares the same H1 intervals as the index. Its paired
test describes a selection effect, not an independent validation of the index.
The remaining archive-rule contrasts and their intervals are descriptive.

External checks and seed-level table
correlations.csv describes Spearman correlations on the FHO best-objective
plan before selection in each scenario. The two external measures are switch
count and mean Euclidean distance between successive source-share vectors.
Each bootstrap draw is reranked, assigning average ranks to ties. Constant
resamples have undefined correlations and are counted separately via the
reported number of valid draws. Intervals are exploratory and pointwise.
a4_pairs.csv gives the seed-level FHO and TFHO outcomes and their paired
differences in the direction TFHO minus FHO.
"""


def generate(results_dir: Path, output_dir: Path | None = None) -> None:
    results_dir = Path(results_dir)
    out = Path(output_dir) if output_dir is not None else results_dir / "stats"
    main = read_complete(results_dir / "main.csv", SEARCH_METHODS, MAIN_METRICS)
    rules = read_complete(results_dir / "selectors.csv", RULES, COMMON)
    for name in ("FHO", "TFHO"):
        for sc in SCENARIOS:
            np.testing.assert_allclose(
                main.loc[(sc, name)][list(COMMON)].to_numpy(),
                rules.loc[(sc, name)].to_numpy(), rtol=1e-8, atol=1e-10,
                err_msg=f"Main and selector outcomes must match for {sc}, {name}",
            )
    blocks = np.random.default_rng(BOOTSTRAP_SEED).integers(0, 30, size=(BOOTSTRAP_DRAWS, 30))
    main_comparisons = [(m, "FHO") for m in SEARCH_METHODS if m != "FHO"]
    rule_comparisons = [("TFHO", m) for m in RULES if m != "TFHO"]
    paired = contrasts(main, main_comparisons, blocks)
    tables = {
        "summary": summary_table(main, SEARCH_METHODS, blocks),
        "paired": paired,
        "tests": test_family(main, paired),
        "correlations": correlations(main, blocks),
        "a4_pairs": seed_pairs(main),
        "selector_summary": summary_table(rules, RULES, blocks),
        "selector_pairs": contrasts(rules, rule_comparisons, blocks),
    }
    out.mkdir(exist_ok=True, parents=True)
    for name, values in tables.items():
        tmp = out / f".{name}.csv.tmp"
        values.to_csv(tmp, index=False, float_format="%.15g")
        tmp.replace(out / f"{name}.csv")
    (out / "analysis_protocol.txt").write_text(PROTOCOL, encoding="utf-8")
    print(tables["tests"].to_string(index=False))
    print(tables["correlations"].to_string(index=False))
    print(f"Wrote {len(tables)} statistical tables to {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=HERE / "results",
                        help="Directory containing main.csv and selectors.csv.")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Output directory. Defaults to the stats subdirectory.")
    args = parser.parse_args()
    generate(args.results_dir, args.output_dir)


if __name__ == "__main__":
    main()
