"""Recreate the synthetic inputs and verify all steps against original.py.

Run python export_inputs.py. The exported primary inputs exclude sensitivity
variants. The monthly random generator is the one supplied by the authors.
Aggregation, scenario factors, triangular defuzzification and policy bounds
are reconstructed independently below and checked before the files are saved.
"""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

import original as src
import model

OUT = Path(__file__).resolve().parent / 'results' / 'inputs'
SEED = 42
SCENARIOS = ('baseline', 'pollution', 'compound')
S, J = src.SOURCE_NAMES, src.SECTOR_NAMES
KINDS = {'A': ('avail_m', S, '1000 m3', 'sum'),
         'D': ('demands_m', J, '1000 m3', 'sum'),
         'R': ('risk_m', S, 'dimensionless', 'mean'),
         'C': ('cost_m', S, 'USD per 1000 m3', 'mean')}
VOLUME = '1000m3'


def factor_tables(scenario, base):
    """First-stage, within-stage sector, and additional availability multipliers."""
    f, g, h = [{k: np.ones_like(v) for k, v in base.items()} for _ in range(3)]
    if scenario == 'pollution':
        f['R'][0, 2:4] = 1.28
        f['R'][2, 2:4] = 1.15
        f['C'][0, 2:4] = 1.06
        f['C'][2, 2:4] = 1.05
        f['A'][0, 2:4] = .96
    elif scenario == 'compound':
        f['A'][0, 1:5] = [.96, .90, .86, .88]
        f['A'][1, 1:5] = [.95, .92, .90, .92]
        f['A'][3, 2:5] = 1.08
        h['A'][2, 1:4] = 1.05
        h['A'][3, :] = 1.08
        f['D'][:, 2:5] = [1.02, 1.04, 1.03]
        g['D'][0, 2:5] = 1.03
        g['D'][4, 2:5] = 1.07
        f['R'][0, 2:5] = [1.18, 1.24, 1.15]
        f['R'][2, 2:5] = [1.08, 1.10, 1.07]
        f['C'][3, 2:5] = 1.04
        f['C'][2, 2:5] = 1.03
    elif scenario != 'baseline':
        raise ValueError(scenario)
    return f, g, h


def controls():
    """Units for hard and soft constraints, objective and penalty definitions."""
    soft = [
        ('withdrawal', 'source-period', 'source use <= L', 'L', 'mean of squared relative excesses'),
        ('budget', 'period', 'total cost <= B', 'B', 'mean of squared relative excesses'),
        ('floor', 'sector-period', 'coverage >= coverage floor', '1', 'mean of squared shortfalls'),
        ('quality', 'sector-period', 'delivered risk <= quality limit', 'quality limit', 'mean of squared relative excesses'),
        ('aquifer', 'year', 'aquifer use <= Gmax', 'Gmax', 'squared relative excess'),
        ('reuse', 'year', 'reclaimed share for nonpotable set >= rmin', 'rmin', 'squared relative shortfall')]
    hard = [
        ('nonnegativity', 'source-sector-period', 'x >= 0'),
        ('compatibility', 'source-sector-period', 'x <= U * D'),
        ('availability', 'source-period', 'sum over sectors of x <= A'),
        ('demand', 'sector-period', 'sum over sources of x <= D')]
    if [r[0] for r in soft] != list(model.NAMES[3:]):
        raise ValueError('Unexpected penalty order')
    limits = [(key, 'hard', level, rule, 'none', 'bounded repair', 0)
              for key, level, rule in hard]
    limits += [(key, 'soft', level, rule, denominator, statistic, weight)
               for (key, level, rule, denominator, statistic), weight in zip(soft, model.DEFAULT[3:])]
    weights = [('F', k, w) for k, w in zip(model.NAMES[:3], model.DEFAULT[:3])]
    weights += [('F', 'total penalty', 1), ('vulnerability', 'mean shortage', .56),
                ('vulnerability', 'normalised mean HHI', .24),
                ('vulnerability', 'mean stress capped at 1.5', .20),
                ('environment before division by 2', 'supply-weighted mean risk ratio capped at 2', .58),
                ('environment before division by 2', 'mean withdrawal pressure capped at 2', .42)]
    return (pd.DataFrame(limits, columns=['constraint', 'type', 'scope', 'condition',
                                          'normaliser', 'aggregation_or_enforcement', 'penalty_weight']),
            pd.DataFrame(weights, columns=['block', 'term', 'weight']))


def export():
    OUT.mkdir(parents=True, exist_ok=True)
    checks, counts = [], {}
    def verify(sc, stage, name, actual, ref):
        a, b = np.asarray(actual), np.asarray(ref)
        if a.shape != b.shape or not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
            raise ValueError((sc, stage, name, a.shape, b.shape))
        np.testing.assert_allclose(a, b, rtol=1e-13, atol=1e-12)
        checks.append((sc, stage, name, int(a.size), float(np.abs(a - b).max()), 'pass'))

    def save(name, data):
        df = pd.DataFrame(data)
        if df.empty or df.isnull().any().any():
            raise ValueError('Missing data: ' + name)
        path = OUT / (name + '.csv')
        df.to_csv(path, index=False)
        result = pd.read_csv(path, float_precision='round_trip', keep_default_na=False)
        pd.testing.assert_frame_equal(result, df, check_dtype=False, check_exact=True)
        counts[path.name] = len(df)

    raw = src.generate_synthetic_system(SEED)
    monthly = pd.DataFrame({'month': raw['months'], 'period': (raw['months']+1)//2,
                            'rain_mm': raw['rain'], 'air_temperature_C': raw['temp']})
    base = {}
    for k, (rawkey, labels, unit, op) in KINDS.items():
        blocks = raw[rawkey].reshape(6, 2, len(labels))
        for i, label in enumerate(labels):
            monthly[k+'_'+label.lower().replace(' ', '_')] = raw[rawkey][:, i]
        base[k] = getattr(blocks, op)(axis=1).T
        verify('all', 'two-month aggregation', k, base[k], src.aggregate_bimonthly(raw[rawkey], op).T)
    save('monthly', monthly)
    save('compatibility', pd.DataFrame(src.COMPATIBILITY, columns=J).assign(source=S)[['source', *J]])
    save('sector_policy', dict(sector=J, quality_limit=src.QUALITY_LIMITS,
         coverage_floor=src.MIN_COVERAGE, nonpotable=[int(j in src.NONPOTABLE_IDX) for j in range(5)],
         repair_priority=[1+list(src.PRIORITY_ORDER).index(j) for j in range(5)],
         topology_group=['Potable core','Economic','Economic','Potable core','Urban green'],
         group_code=[0., .5, .5, 0., 1.]))
    constraints, weights = controls()
    save('constraints', constraints)
    save('weights', weights)
    verify('all','objective and penalties','weights',model.DEFAULT,[.36,.34,.30,10,8,14,11,6,4])
    triangles, volumes, demands, periods, annual, summaries = [], [], [], [], [], []
    for sc in SCENARIOS:
        modal_ref = src.build_case_data(sc, False, SEED)
        final_ref = src.build_case_data(sc, True, SEED)
        revised = model.case(sc)
        for key, values in raw.items():
            verify(sc, 'monthly generator', key, values, final_ref['synthetic'][key])
        f, g, h = factor_tables(sc, base)
        transformed = src.apply_scenario(*[base[k] for k in KINDS], sc)
        y, mod = {}, {}
        for (k, (_, labels, unit, op)), stage1 in zip(KINDS.items(), transformed):
            z = base[k] * f[k] * g[k]
            verify(sc, 'apply_scenario', k, z, stage1)
            mod[k] = mode = z*h[k]
            verify(sc, 'modal after both adjustments', k, mode, modal_ref[k])
            lf, uf = getattr(src, k+'_LOW'), getattr(src, k+'_UP')
            low, high = lf*mode, uf*mode
            if k == 'R':
                high = np.minimum(high, 1.60)
            if not (np.all(low <= mode) and np.all(mode <= high)):
                raise ValueError('Unordered triangular number')
            y[k] = (low + mode + high)/3
            verify(sc, 'centroid', k, y[k], final_ref[k])
            for i, name in enumerate(labels):
                summaries.append(dict(scenario=sc, variable=k, entity=name, unit=unit,
                                      mean_modal=mode[i].mean(), mean_centroid=y[k][i].mean(),
                                      fuzzy_lower_factor=lf[i,0], fuzzy_upper_factor=uf[i,0]))
                for t in range(6):
                    triangles.append(dict(scenario=sc, period=t+1, variable=k, entity=name, unit=unit,
                        aggregation=op, baseline_modal=base[k][i,t], factor_primary=f[k][i,t],
                        factor_extra_demand=g[k][i,t], factor_extra_supply=h[k][i,t],
                        factor_net=f[k][i,t]*g[k][i,t]*h[k][i,t], fuzzy_lower_factor=lf[i,0],
                        fuzzy_upper_factor=uf[i,0], lower=low[i,t], modal=mode[i,t], upper=high[i,t],
                        centroid=y[k][i,t]))
        A, D, R, C = [y[k] for k in KINDS]
        L = A*src.CAP_FACTOR
        B = D.sum(axis=0)*165.
        G = .92*A[1].sum()
        for k, v in {'L':L,'budget':B,'annual_gw_cap':G,'reuse_min_share':.18}.items():
            verify(sc, 'policy reconstruction', k, v, final_ref[k])
        for k in ['A','D','R','C','L','budget','annual_gw_cap','reuse_min_share','compatibility',
                  'quality_limits','min_coverage','priority_order','nonpotable_idx']:
            verify(sc, 'revised vs original', k, revised[k], final_ref[k])
        # Compare both scoring functions at the same non-zero allocation.
        x = model.decode_preferences(np.linspace(.01,1.,120),revised)
        r1, r2 = src.evaluate_primary(x, final_ref), model.evaluate_primary(x, revised)
        for k in ['cost_norm', 'vulnerability','environment','penalty','objective']:
            verify(sc, 'fixed-plan score', k, r2[k], r1[k])
        for t in range(6):
            for s, name in enumerate(S):
                volumes.append(dict(scenario=sc, period=t+1, source=name, A_1000m3=A[s,t],
                    R_index=R[s,t], C_USD_per_1000m3=C[s,t], cap_factor=src.CAP_FACTOR[s,t],
                    L_1000m3=L[s,t]))
            for j, name in enumerate(J):
                demands.append(dict(scenario=sc, period=t+1, sector=name, D_1000m3=D[j,t],
                                    floor_volume_1000m3=D[j,t]*src.MIN_COVERAGE[j]))
            periods.append(dict(scenario=sc, period=t+1, month_from=2*t+1, month_to=2*t+2,
                time_coordinate=t/5, A_1000m3=A[:,t].sum(), D_1000m3=D[:,t].sum(),
                L_1000m3=L[:,t].sum(), budget_USD=B[t]))
        annual.append(dict(scenario=sc, A_modal_1000m3=mod['A'].sum(), D_modal_1000m3=mod['D'].sum(),
            A_centroid_1000m3=A.sum(), D_centroid_1000m3=D.sum(), L_1000m3=L.sum(),
            demand_minus_withdrawal_cap_1000m3=D.sum()-L.sum(), Gmax_1000m3=G,
            aquifer_cap_factor=.92, rmin=.18, budget_USD_per_1000m3_demand=165.,
            total_budget_USD=B.sum()))
    for key, rows in [('triangles', triangles), ('sources', volumes), ('demands', demands),
                      ('periods', periods), ('annual', annual), ('period_means', summaries)]:
        save(key, rows)
    save('verification',pd.DataFrame(checks, columns=['scenario','stage','variable','n_values','max_abs_error','result']))
    manifest = dict(synthetic_data_seed=SEED, original_sha256=hashlib.sha256(Path(src.__file__).read_bytes()).hexdigest(),
                    scenarios=SCENARIOS, rows=counts, csv_round_trip_check='pass', comparisons=len(checks),
                    max_absolute_discrepancy=max(v[4] for v in checks), rtol=1e-13, atol=1e-12)
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    (OUT/'README.txt').write_text("""Primary synthetic inputs. All source and sector labels follow original.py.
The monthly random stream uses NumPy default_rng(42). These are generated
values, without measurements or city calibration. Month and period start at 1.

monthly.csv contains all 12 monthly records. A and D are availability and
demand in 1,000 m3. R is a dimensionless risk index. C is USD per 1,000 m3.
Each pair of consecutive months contributes volume sums and mean cost and risk.
triangles.csv lists each scenario, variable, entity and period. Starting with
the baseline modal value, multiply by the primary, extra demand and extra
supply factors in order. The compound imported availability multiplier is
1.08 twice in periods 3–5. Apply the fuzzy factors to the adjusted mode.
The upper endpoint for R is capped at 1.60. The centroid averages the three
endpoints. Scenario factors precede defuzzification in the supplied code.

sources.csv, demands.csv and periods.csv give centroid inputs, withdrawal
caps L and budgets by period. annual.csv reconciles annual modal and centroid
volumes and reports the annual aquifer target Gmax and reuse minimum rmin.
period_means.csv reports means over six periods at both stages. No summation
of unit costs or dimensionless indices over time is implied.

compatibility.csv gives U by source and sector. sector_policy.csv gives quality
and service targets, group labels, repair priority (1 first), and membership
of the nonpotable reuse set (1 yes). constraints.csv and weights.csv specify
the base model. The hard constraints apply to revised allocations. Use only
the positive violation of each soft target before normalising and squaring.
The six penalty terms are additive. Regional or legal limits are not inferred.

verification.csv checks numerical agreement with original.py. The monthly
generator is reused. Aggregation, scenario factors, triangle centroids and
derived bounds are recalculated. The fixed-plan score check compares scorers
on a single common tensor in each scenario. It does not compare optimisers.
manifest.json records the source digest, CSV row counts and error tolerances.
""",encoding='utf-8')
    print(json.dumps(manifest,indent=2))
    print(pd.DataFrame(annual).to_string(index=False))


if __name__ == '__main__':
    export()
