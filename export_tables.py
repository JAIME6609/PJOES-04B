"""Write the numerical tables that accompany the revised study.

Run after study.py and statistics_report.py. All paths are relative to this
module. The CSVs in results/tables use decimal points and 15 significant
digits. The suffix _1000m3 denotes thousands of cubic metres. USD is the
synthetic cost unit used in original.py. A period spans two months.
"""
from pathlib import Path

import numpy as np
import pandas as pd

import model
import original as source

ROOT = Path(__file__).resolve().parent / "results"
OUT = ROOT / "tables"
SCENARIOS = ("baseline", "pollution", "compound")
METHODS = ("MS", "DE", "GA", "FHO", "TFHO")
KEYS = ["scenario", "seed", "method"]
SEEDS = range(1, 31)
HARD = ("negative", "compatibility", "supply", "demand")
SOFT = ("withdrawal", "budget", "floor", "quality", "aquifer", "reuse")
CELLS = dict(zip(HARD + SOFT, (120, 120, 24, 30, 24, 6, 30, 30, 1, 1)))
W = dict(zip(model.NAMES, model.DEFAULT))


def check(condition, detail):
    if not condition:
        raise ValueError(detail)


def check_close(actual, expected, detail, tolerance=1.e-10):
    if not np.allclose(actual, expected, rtol=1.e-12, atol=tolerance):
        raise ValueError(detail)


def load(name):
    file = ROOT / (name + ".csv")
    if not file.exists():
        raise FileNotFoundError(f"Missing {file}. Run study.py, then statistics_report.py.")
    return pd.read_csv(file, float_precision="round_trip")


def save(name, rows, columns=None):
    frame = pd.DataFrame(rows, columns=columns)
    check(len(frame) > 0 and not frame.columns.duplicated().any(), name)
    for column in frame.select_dtypes(include="object"):
        check(not frame[column].map(callable).any(), f"Invalid value in {name}.{column}")
    values = frame.select_dtypes(include="number").to_numpy()
    check(not np.isinf(values).any(), f"Unexpected infinity in {name}")
    frame.to_csv(OUT / (name + ".csv"), index=False, float_format="%.15g")
    print(f"{name}.csv  {len(frame)} rows")


def baseline_tables(data, modal):
    """Compute the means of period modes separately from centroid totals."""
    for key, name, names, lo, hi in (
        ("A", "table_1_sources", source.SOURCE_NAMES, source.A_LOW, source.A_UP),
        ("D", "table_2_sectors", source.SECTOR_NAMES, source.D_LOW, source.D_UP),
    ):
        x = modal[key]
        central = data[key]
        check_close(source.defuzzify_tri(lo * x, x, hi * x), central, name)
        rows = []
        for i, label in enumerate(names):
            m = x[i].mean()
            row = {"source" if key == "A" else "sector": label,
                   "periods": x.shape[1], "lower_factor": lo[i, 0], "upper_factor": hi[i, 0],
                   "mean_lower_1000m3_per_period": lo[i, 0] * m,
                   "mean_mode_1000m3_per_period": m,
                   "mean_upper_1000m3_per_period": hi[i, 0] * m,
                   "mean_centroid_1000m3_per_period": central[i].mean(),
                   "annual_modal_1000m3": x[i].sum(),
                   "annual_centroid_1000m3": central[i].sum()}
            if key == "A":
                row.update(mean_modal_risk=modal["R"][i].mean(),
                           mean_modal_cost_USD_per_1000m3=modal["C"][i].mean(),
                           mean_centroid_risk=data["R"][i].mean(),
                           mean_centroid_cost_USD_per_1000m3=data["C"][i].mean(),
                           annual_withdrawal_target_1000m3=data["L"][i].sum())
            else:
                row.update(quality_limit=data["quality_limits"][i],
                           policy_coverage_floor=data["min_coverage"][i],
                           repair_priority=1 + data["priority_order"].index(i),
                           in_reuse_denominator=int(i in data["nonpotable_idx"]))
            rows.append(row)
        save(name, rows)


def scenario_tables(cases):
    """Report source and sector factors before defuzzification, including both import multipliers."""
    base = source.build_case_data("baseline", False, 42)
    annual, periods, factors = [], [], []
    for scenario, d in cases.items():
        # The single-factor sensitivity changes only imported availability.
        sc = d["scenario"]
        modal = source.build_case_data(sc, False, 42)
        if scenario == "compound_single_import":
            modal["A"][3, 2:5] /= 1.08
        a, demand, limit = [d[k].sum(axis=0) for k in ("A", "D", "L")]
        check_close(d["budget"], 165 * demand, "Period budget")
        check_close(d["annual_gw_cap"], 0.92 * d["A"][1].sum(), "Annual groundwater target")
        check_close(d["L"], d["A"] * source.CAP_FACTOR, "Withdrawal targets")
        annual.append(dict(scenario=scenario, data_seed=d["seed"],
                           main_case=int(sc == scenario),
                           modal_availability_1000m3=modal["A"].sum(),
                           modal_demand_1000m3=modal["D"].sum(),
                           availability_1000m3=a.sum(), demand_1000m3=demand.sum(),
                           withdrawal_target_1000m3=limit.sum(),
                           demand_minus_availability_1000m3=demand.sum() - a.sum(),
                           demand_minus_target_1000m3=demand.sum() - limit.sum(),
                           imported_availability_1000m3=d["A"][3].sum(),
                           annual_aquifer_target_1000m3=d["annual_gw_cap"],
                           minimum_reuse_share=d["reuse_min_share"],
                           sum_period_budgets_USD=d["budget"].sum()))
        for j in range(6):
            row = dict(scenario=scenario, period=j+1, availability_1000m3=a[j],
                       demand_1000m3=demand[j], withdrawal_target_1000m3=limit[j],
                       demand_minus_availability_1000m3=demand[j]-a[j],
                       demand_minus_target_1000m3=demand[j]-limit[j],
                       budget_USD=d["budget"][j])
            for s, label in enumerate(source.SOURCE_NAMES):
                row[label + "_withdrawal_fraction"] = source.CAP_FACTOR[s, j]
                row[label + "_target_1000m3"] = d["L"][s, j]
            periods.append(row)
        for key, quantity, low, high, unit in (
                ("A", "availability", source.A_LOW, source.A_UP, "1000 m3"),
                ("R", "risk", source.R_LOW, source.R_UP, "index"),
                ("C", "unit_cost", source.C_LOW, source.C_UP, "USD/1000 m3"),
                ("D", "demand", source.D_LOW, source.D_UP, "1000 m3")):
            names = source.SECTOR_NAMES if key == "D" else source.SOURCE_NAMES
            for i, entity in enumerate(names):
                for t in range(6):
                    ref = base[key][i, t]
                    mode = modal[key][i, t]
                    # Distinguish a common factor from the additional period/entity factor.
                    common = 1.
                    if sc == "compound" and key == "D":
                        common = [1., 1., 1.02, 1.04, 1.03, 1.][t]
                    if sc == "compound" and key == "A" and i == 3:
                        common = 1.08
                    lower = low[i, 0] * mode
                    upper = high[i, 0] * mode
                    if key == "R":
                        upper = min(1.60, upper)
                    check_close((lower + mode + upper) / 3, d[key][i, t], "Centroid mismatch")
                    factors.append(dict(scenario=scenario, period=t+1, quantity=quantity,
                                        entity=entity, unit=unit, baseline_mode=ref,
                                        common_factor=common, additional_factor=mode/ref/common,
                                        net_factor=mode/ref, lower_factor=low[i, 0],
                                        upper_factor_before_risk_cap=high[i, 0],
                                        lower=lower, mode=mode, upper=upper, centroid=d[key][i, t]))
    save("table_3_scenario_totals", annual[:len(SCENARIOS)])
    save("table_A2_annual_totals", annual)
    save("table_A2_period_totals_and_budgets", periods)
    save("table_A2_scenario_factors", factors)


def parameter_tables(d):
    """All weights are the primary experimental settings, not empirical estimates."""
    save("table_A1_compatibility", [
        {"source": name, **dict(zip(source.SECTOR_NAMES, d["compatibility"][i]))}
        for i, name in enumerate(source.SOURCE_NAMES)])
    save("table_A1_nomenclature", [
        ("s, j, t", "Source, demand sector, two-month period", "4, 5, 6"),
        ("x_sjt", "Allocated volume", "1000 m3"),
        ("A_st, D_jt, L_st", "Available supply, demand, withdrawal target", "1000 m3"),
        ("U_sj", "Maximum fraction of sector demand from one source", "fraction"),
        ("c_st, B_t", "Unit cost, two-month budget", "USD/1000 m3, USD"),
        ("r_st, q_j_max", "Source risk score, sector limit", "dimensionless"),
        ("cov_jt, gamma_j", "Delivered volume divided by demand, policy floor", "fraction"),
        ("G_max", "Annual aquifer target, 0.92 times annual availability", "1000 m3"),
        ("N, r_min", "Industrial and urban green sectors, minimum reuse share of their deliveries", "set, fraction"),
        ("rho_jt, psi_st", "Delivered risk divided by sector limit, withdrawal divided by target", "ratio"),
        ("C_n, V, E, P", "Normalised cost, vulnerability, environmental score, penalty", "dimensionless"),
        ("F", "Primary objective to minimise", "dimensionless"),
        ("eta_L, eta_B, eta_gamma, eta_q, eta_G, eta_r", "Positive violations as specified in the constraints table", "fraction or relative excess"),
        ("Pi_k", "Sum of finite persistence lifetimes in dimension k", "normalised distance"),
        ("phi", "100 times Pi_1 divided by (Pi_0 + 1e-9)", "structural index"),
        ("lambda_k, area", "Landscape level k, integral of summed first three H1 levels", "normalised distance, squared distance"),
        ("epsilon", "Relative objective allowance for post-selection", "0.03")],
        ["symbol", "definition", "unit_or_value"])
    bounds = [
        ("negative", "x_sjt >= 0", "Non-negative delivery"),
        ("compatibility", "x_sjt <= U_sj * D_jt", "Admissible source share"),
        ("supply", "sum_j x_sjt <= A_st", "Physical source availability"),
        ("demand", "sum_s x_sjt <= D_jt", "No excess supply to a sector"),
        ("withdrawal", "sum_j x_sjt / L_st - 1", "Limit pressure on sources"),
        ("budget", "sum_sj c_st * x_sjt / B_t - 1", "Control period cost, B_t = 165 * sum_j D_jt"),
        ("floor", "gamma_j - cov_jt", "Limit service deficits"),
        ("quality", "delivered_risk_jt / q_j_max - 1", "Limit relative risk"),
        ("aquifer", "sum_jt x_aquifer,jt / G_max - 1", "Limit annual pumping"),
        ("reuse", "1 - reuse_share / r_min", "Encourage non-potable reuse, r_min = 0.18")]
    save("table_A1_constraints", [
        dict(constraint=k, status="hard" if k in HARD else "soft",
             bound_or_signed_violation=expression,
             treatment="repair" if k in HARD else "weight * mean(square(max(0, signed violation)))",
             cells_per_plan=CELLS[k], penalty_weight=W.get(k, ""), rationale=reason)
        for k, expression, reason in bounds])
    save("table_3a_weights", [
        dict(component=k, block="linear objective" if k not in SOFT else "squared penalty",
             weight=w) for k, w in W.items()] + [
        dict(component=k, block=block, weight=w)
        for block, components in (
            ("vulnerability", [("shortage", .56), ("normalised concentration", .24),
                               ("source stress capped at 1.5", .20)]),
            ("environment before division by 2", [("supply-weighted risk ratio capped at 2", .58),
                                                   ("mean withdrawal ratio capped at 2", .42)]))
        for k, w in components])


def algorithm_tables(hard_checks, selected, raw):
    """Separate calls spent on a search from calls shared with its post-selector."""
    save("table_A3_algorithm_settings", [
        ("MS", "none", "Cycle through balanced, cost, risk and reuse in blocks of 8",
         "Template perturbation with Gaussian SD 0.08, then normalised preferences with additive SD 0.04",
         "No local search, take lowest F"),
        ("DE", "24", "Four noisy templates (SD 0.05), remainder uniform",
         "DE/rand/1/bin, scale 0.65 and CR 0.85 initially, redraw in [0.55,0.80) and [0.75,0.95) every 10 generations",
         "One forced coordinate, strict improvement, immediate update"),
        ("GA", "24", "Four noisy templates (SD 0.05), remainder uniform",
         "Rank selection, 2 elites, single cut for each child, mutation probability 0.08 per variable with SD 0.18",
         "Probability 0.25 of mixing in 15% balanced template"),
        ("FHO", "24", "Half templates, SD 0.07 for first four then 0.18, half uniform",
         "Top six parents, two retained, differential (0.40, scale 0.62, SD 0.03), blend (0.35, SD 0.04), restart (0.25), extra noise probability 0.30 with SD 0.12",
         "Every 8 generations refine top two. Per elite count one re-evaluation and up to two trials, initial SD 0.10"),
        ("TFHO", "shared FHO", "Use the same FHO evaluation history",
         "Keep top 80 distinct allocations by F, deduplicated at 8 decimals. For sensitivity retain up to 160",
         "Filter F <= 1.03 * best F, then minimise (phi, area, F) lexicographically")],
        ["method", "population", "initialisation", "operators", "selection_or_refinement"])
    check((hard_checks.calls == 600).all(), "Evaluation budget mismatch")
    check((hard_checks[list(HARD)].max() <= 1e-7).all(), "Hard-bound violation")
    selectors = selected[selected.method == "TFHO"].set_index(["scenario", "seed"])
    # A 24-member initial population plus 8 generations between each
    # refinement. Two elites each use one current score and two trials.
    remaining = 600 - 24
    refinement_calls = 0
    while remaining > 8 * 24:
        remaining -= 8 * 24
        step = min(remaining, 2 * (1 + 2))
        remaining -= step
        refinement_calls += step
    records = []
    for sc in SCENARIOS:
        for method in METHODS:
            shared = method == "TFHO"
            calls = hard_checks[(hard_checks.scenario == sc) &
                                (hard_checks.method == ("FHO" if shared else method))]
            check(sorted(calls.seed.tolist()) == list(SEEDS), "Missing search counts")
            plans = raw.loc[(sc, slice(None), method), :]
            pool = selectors.loc[sc, "eligible"]
            records.append(dict(scenario=sc, method=method, search_seeds=len(plans),
                                search_calls_per_seed=int(calls.calls.iloc[0]),
                                shared_search_with="FHO" if shared else "",
                                additional_objective_calls_for_postselection=0,
                                included_local_calls_per_search=refinement_calls if method in ("FHO", "TFHO") else 0,
                                independently_charged_calls_total=0 if shared else int(calls.calls.sum()),
                                max_hard_excess_1000m3=calls[list(HARD)].to_numpy().max(),
                                min_plans_audited=int(pool.min()) if shared else 0,
                                max_plans_audited=int(pool.max()) if shared else 0,
                                mean_search_s=plans.search_s.mean(),
                                mean_audit_s=plans.audit_s.mean(),
                                mean_total_s=plans.total_s.mean()))
    check(sum(r["independently_charged_calls_total"] for r in records) == hard_checks.calls.sum(),
          "Search calls counted twice")
    save("table_A3_evaluations_and_timing", records)


def performance_tables(raw, stats, pairs, tests):
    """Use the bootstrap results directly and verify alignment with the plan records."""
    summaries, decomposed, estimates, paired = [], [], [], []
    for sc in SCENARIOS:
        ref = raw.loc[(sc, slice(None), "FHO"), :].mean()
        for method in METHODS:
            block = raw.loc[(sc, slice(None), method), :]
            avg = block.mean()
            out = dict(scenario=sc, method=method, n=len(block))
            for metric in ("F", "phi", "area", "coverage", "reuse", "direct_cost", "total_s"):
                s = stats.loc[(sc, method, metric)]
                check_close(s["mean"], avg[metric], "Stale summary for " + metric, 1e-9)
                check(int(s.n) == len(block), "Stale seed count")
                for field in ("mean", "sd", "mean_ci_low", "mean_ci_high"):
                    out[metric + "_" + field] = s[field]
            estimates.append(out)
            # Average scores and average contributions are distinct quantities.
            linear = block[["cost_norm", "vulnerability", "environment"]].to_numpy() @ model.DEFAULT[:3]
            reconstructed = linear + block.penalty.to_numpy()
            check_close(reconstructed, block.F, "Objective decomposition")
            decomposed.append(dict(scenario=sc, method=method, n=len(block),
                                   cost_norm=avg.cost_norm, vulnerability=avg.vulnerability,
                                   environment=avg.environment, penalty=avg.penalty,
                                   weighted_cost=avg.cost_norm * W["cost"],
                                   weighted_vulnerability=avg.vulnerability * W["vulnerability"],
                                   weighted_environment=avg.environment * W["environment"],
                                   recorded_F=avg.F, reconstructed_F=reconstructed.mean(),
                                   max_abs_error_per_seed=np.abs(reconstructed - block.F).max()))
            row = dict(scenario=sc, method=method, n=len(block))
            row.update({"mean_" + k: v for k, v in avg.items()})
            row.update({"pct_change_" + k + "_vs_FHO": 100 * (avg[k] - ref[k]) / ref[k]
                        for k in ("F", "phi", "area", "direct_cost")})
            row.update({"delta_" + k + "_vs_FHO": avg[k] - ref[k]
                        for k in ("coverage", "reuse", "switches", "distance")})
            summaries.append(row)
        for metric in ("F", "phi", "area", "coverage", "reuse", "switches", "distance", "direct_cost"):
            diff = pairs.loc[(sc, "TFHO", "FHO", metric)]
            test_key = (sc, "TFHO", "FHO", metric)
            result = dict(scenario=sc, metric=metric, n=int(diff.n), FHO_mean=diff.right_mean,
                          TFHO_mean=diff.left_mean, TFHO_minus_FHO=diff["mean"],
                          difference_ci_low=diff.mean_ci_low, difference_ci_high=diff.mean_ci_high,
                          pct_change_vs_FHO=diff["pct_change"], pct_ci_low=diff.pct_ci_low,
                          pct_ci_high=diff.pct_ci_high)
            check_close(result["pct_change_vs_FHO"],
                        100 * result["TFHO_minus_FHO"] / result["FHO_mean"],
                        "Incorrect paired percentage")
            if test_key in tests.index:
                result.update(p_raw=tests.loc[test_key, "p_raw"], p_holm=tests.loc[test_key, "p_holm"])
            paired.append(result)
    save("table_3_benchmark_with_95pct_intervals", estimates)
    save("table_3a_objective_decomposition", decomposed)
    save("table_4_performance_means", summaries)
    save("table_4_paired_changes", paired)


def coverage_tables(data, raw, violations, allocations):
    sc, seed = "compound", 2
    cov, annual, metrics = {}, {}, []
    for method in ("FHO", "TFHO"):
        x = allocations[f"{sc}_{seed}_{method}"]
        cov[method] = x.sum(axis=0) / data["D"]
        annual[method] = x.sum(axis=2)
        plan = raw.loc[(sc, seed, method)]
        check_close(cov[method].mean(), plan.coverage, "Compound coverage")
        check_close(model.evaluate_primary(x, data)["objective"], plan.F, "Compound seed 2")
        check((cov[method] < data["min_coverage"][:, None] - 1e-10).sum() ==
              violations.loc[(sc, seed, method), "floor_count"], "Policy floor count")
    rows, periods, volumes = [], [], []
    for j, label in enumerate(source.SECTOR_NAMES):
        floor = data["min_coverage"][j]
        a, b = cov["FHO"][j], cov["TFHO"][j]
        rows.append(dict(scenario=sc, seed=seed, sector=label, policy_coverage_floor=floor,
                         FHO_mean=a.mean(), TFHO_mean=b.mean(), TFHO_minus_FHO=b.mean()-a.mean(),
                         delta_percentage_points=100*(b.mean()-a.mean()),
                         FHO_periods_below_floor=int((a < floor-1.e-10).sum()),
                         TFHO_periods_below_floor=int((b < floor-1.e-10).sum()),
                         periods=len(a), FHO_min=a.min(), TFHO_min=b.min()))
        for t in range(len(a)):
            periods.append((sc, seed, label, t+1, floor, a[t], b[t], b[t]-a[t]))
        for s, origin in enumerate(source.SOURCE_NAMES):
            left, right = annual["TFHO"][s, j], annual["FHO"][s, j]
            volumes.append((sc, seed, origin, label, right, left, left-right))
    for k in raw.columns:
        f, tf = [raw.loc[(sc, seed, method), k] for method in ("FHO", "TFHO")]
        metrics.append((sc, seed, k, f, tf, tf-f))
    save("table_5_coverage", rows)
    save("table_5_period_detail", periods, ["scenario", "seed", "sector", "period", "policy_floor",
                                            "FHO", "TFHO", "TFHO_minus_FHO"])
    save("table_5_annual_allocations", volumes, ["scenario", "seed", "source", "sector", "FHO_1000m3",
                                               "TFHO_1000m3", "TFHO_minus_FHO_1000m3"])
    save("table_5_plan_metrics", metrics, ["scenario", "seed", "metric", "FHO", "TFHO", "TFHO_minus_FHO"])


def appendix_tables(raw, stats, pairs, violations):
    rows, checks = [], []
    for sc in SCENARIOS:
        for metric in ("phi", "area"):
            for plan in ("FHO", "TFHO", "TFHO minus FHO"):
                s = (stats.loc[(sc, plan, metric)] if plan in METHODS
                     else pairs.loc[(sc, "TFHO", "FHO", metric)])
                rows.append(dict(scenario=sc, metric=metric, estimate=plan, n=int(s.n),
                                 **{key: s[key] for key in ("mean", "mean_ci_low", "mean_ci_high",
                                                             "median", "median_ci_low", "median_ci_high")}))
        for method in METHODS:
            z = violations.loc[(sc, slice(None), method), :]
            for bound in HARD + SOFT:
                count = z[bound + "_count"]
                checks.append(dict(scenario=sc, method=method, constraint=bound, n=len(z),
                                   plans_violating=int((count > 0).sum()), cells_violating=int(count.sum()),
                                   cells_examined=len(z) * CELLS[bound],
                                   mean_positive_part_all_cells=z[bound + "_mean"].mean(),
                                   max_positive_part=z[bound + "_max"].max(),
                                   unit="1000 m3" if bound in HARD else ("fractional gap" if bound == "floor" else "relative"),
                                   count_threshold=1.e-7 if bound in HARD else 1.e-10))
    save("table_A1_violations", checks)
    save("table_A4_topology_with_95pct_intervals", rows)
    seed_pairs = load("stats/a4_pairs").set_index(["scenario", "seed"], verify_integrity=True)
    check(len(seed_pairs) == 90, "Incomplete paired data")
    for method in ("FHO", "TFHO"):
        for metric in ("phi", "area"):
            actual = raw.xs(method, level="method")[metric]
            check_close(seed_pairs.loc[actual.index, metric+"_"+method], actual, "Stale A4 pairs")
    save("table_A4_seed_pairs", seed_pairs.reset_index()[[
        "scenario", "seed", "phi_FHO", "phi_TFHO", "phi_difference",
        "area_FHO", "area_TFHO", "area_difference"]])
    compound = raw.loc[["compound"]].copy()
    counts = [k + "_count" for k in HARD + SOFT]
    save("table_A5_compound_by_seed", compound.join(violations[counts]).reset_index())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    index = pd.MultiIndex.from_product([SCENARIOS, SEEDS, METHODS], names=KEYS)
    raw = load("main").set_index(KEYS, verify_integrity=True)
    vio = load("violations").set_index(KEYS, verify_integrity=True)
    for frame in (raw, vio):
        check(len(frame) == len(index) and index.isin(frame.index).all(), "Expected 450 matched plans")
        check(np.isfinite(frame.to_numpy()).all(), "Non-finite plan data")
    raw, vio = raw.reindex(index), vio.reindex(index)
    check_close(100*raw.p1 / (raw.p0 + 1.e-9), raw.phi, "Structural index")
    check_close(raw.audit_s + raw.search_s, raw.total_s, "Timing")
    summary = load("stats/summary").set_index(["scenario", "method", "metric"], verify_integrity=True)
    contrast_keys = ["scenario", "left", "right", "metric"]
    paired = load("stats/paired").set_index(contrast_keys, verify_integrity=True)
    tests = load("stats/tests").set_index(contrast_keys, verify_integrity=True)
    cases = {sc: model.case(sc) for sc in SCENARIOS}
    cases["compound_single_import"] = model.case("compound", "single")
    baseline_tables(cases["baseline"], source.build_case_data("baseline", False, 42))
    scenario_tables(cases)
    parameter_tables(cases["baseline"])
    algorithm_tables(load("hard_constraint_checks"), load("selectors"), raw)
    performance_tables(raw, summary, paired, tests)
    with np.load(ROOT / "allocations.npz") as allocations:
        coverage_tables(cases["compound"], raw, vio, allocations)
    appendix_tables(raw, summary, paired, vio)
    print("Validated 450 plans, 90 matched pairs and 150 compound-scenario records.")


if __name__ == "__main__":
    main()
