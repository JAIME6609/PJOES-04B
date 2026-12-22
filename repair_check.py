"""Reproduce the original FHO experiment and audit the repair, seeds 1–5.

Run from the package directory with python repair_check.py. Each CSV row
represents one final plan. Search-wide counts are repeated for FHO and TFHO,
which share one search. Sum these counts over FHO rows only. Volume units
are 1,000 m3. The unmodified implementation keeps duplicates in its top 80.
The corrected search is shown both with the original archive rule and with
the distinct-plan archive used for the revised benchmark. A direct check
on the same preference tensors isolates the repair from search changes.
"""
from pathlib import Path

import numpy as np
import pandas as pd

import original as old
import model
from study import SC, violations

OUT = Path(__file__).resolve().parent / 'results'
HARD = ('negative', 'compatibility', 'supply', 'demand')
ATOL = 1e-7
SEEDS = range(1, 6)


def audit(x, data):
    """Return violations in the original volume units, using the benchmark tolerance."""
    return {key: v for key, v in violations(x, data).items() if key in HARD}


def describe(x, data):
    """Use the original scorer and topology code for both versions."""
    a = audit(x, data)
    y = old.evaluate_primary(x, data)
    cloud = old.scenario_topology18(x, data)
    u = a['compatibility'][0].reshape(4, 5, 6)
    s, j, t = np.unravel_index(u.argmax(), u.shape)
    fail = u.max() > ATOL
    return {
        'hard_fail': int(any(v.max() > ATOL for v in a.values())),
        **{k + '_count': int((v > ATOL).sum()) for k, v in a.items()},
        **{k + '_max_1000m3': v.max() for k, v in a.items()},
        'compatibility_total_excess_1000m3': u[u > ATOL].sum(),
        'worst_compatibility_source': data['source_names'][s] if fail else '',
        'worst_compatibility_sector': data['sector_names'][j] if fail else '',
        'worst_compatibility_period': t+1 if fail else '',
        'worst_compatibility_volume_1000m3': x[s,j,t] if fail else '',
        'worst_compatibility_limit_1000m3': data['compatibility'][s,j]*data['D'][j,t] if fail else '',
        'F': y['objective'], 'phi': old.topo_fragility_from_topo(cloud),
        'area': old.landscape_area(cloud['h1'], 3), 'n_H1': len(cloud['h1']),
        'coverage': y['coverage_mean'], 'reuse': y['reuse_share'],
        **{'coverage_'+name.lower().replace(' ', '_'): val for name, val in
           zip(data['sector_names'], y['coverage'].mean(axis=1))}
    }


def search_audit(x, data):
    v = audit(x, data)
    return dict(calls=len(x),
                calls_with_any_hard_failure=int(np.logical_or.reduce(
                    [p.max(axis=1) > ATOL for p in v.values()]).sum()),
                calls_with_compatibility_failure=int((v['compatibility'].max(axis=1) > ATOL).sum()),
                largest_search_compatibility_excess_1000m3=v['compatibility'].max())


def replay(sc, seed):
    data = old.build_case_data(sc, True, 42)
    source, selected = old.run_fho_with_tfho(data, seed, 600, 24, 1.03)
    old_all = np.stack([r['x'] for r in source.archive])
    oldchecks = search_audit(old_all, data)
    if len(old_all) != 600:
        raise ValueError('Unexpected original number of calls')
    corrected_data = model.case(sc)
    for key in ('A','D','C','R','L','compatibility','quality_limits','min_coverage','budget',
                'annual_gw_cap','reuse_min_share'):
        np.testing.assert_array_equal(corrected_data[key], data[key])
    for method, r in [('FHO', source.best), ('TFHO', selected)]:
        row = describe(r['x'], data)
        fixed = model.decode_preferences(r['z'], corrected_data)
        check = audit(fixed, data)
        if any(v.max() > ATOL for v in check.values()):
            raise ArithmeticError('Corrected decoder violated a hard constraint')
        yield dict(scenario=sc, seed=seed, version='original', method=method,
                   **row, **oldchecks, same_preference_after_fix_max_excess_1000m3=max(
                       v.max() for v in check.values()))

    new, _ = model.search(corrected_data, 'FHO', seed, 600, 24)
    newchecks = search_audit(new.volumes, data)
    if newchecks['calls_with_any_hard_failure']:
        raise ArithmeticError('Corrected search violated a hard constraint')
    ranked = np.argsort(new.scores, kind='stable')[:80]
    for version, (f, x) in [('bounded_repair', (new.scores[ranked], new.volumes[ranked])),
                            ('revised', model.top(new, 600, 80))]:
        candidates = [dict(objective=score, x=v) for score, v in zip(f, x)]
        chosen = old.select_topological_elite(candidates, data, 1.03)
        for method, vol in [('FHO', x[0]), ('TFHO', chosen['x'])]:
            yield dict(scenario=sc, seed=seed, version=version, method=method,
                       **describe(vol, data), **newchecks,
                       same_preference_after_fix_max_excess_1000m3='')


def main():
    OUT.mkdir(exist_ok=True)
    rows = pd.DataFrame(r for sc in SC for seed in SEEDS for r in replay(sc, seed))
    if len(rows) != 90:
        raise ArithmeticError('Missing seed or scenario')
    main_csv = OUT / 'main.csv'
    if main_csv.is_file():
        keys = ['scenario', 'seed', 'method']
        cols = ['F', 'phi', 'area', 'coverage', 'reuse']
        matched = rows.loc[rows.version == 'revised'].set_index(keys)
        study = pd.read_csv(main_csv).set_index(keys).loc[matched.index]
        np.testing.assert_allclose(study[cols], matched[cols], rtol=1e-8, atol=1e-10)
        print('Revised plans agree with the first five study seeds.')
    rows.to_csv(OUT / 'repair_check.csv', index=False)
    print(rows.groupby(['version','scenario','method']).hard_fail.sum())
    print(rows.loc[rows.method.eq('FHO')].groupby('version').calls_with_any_hard_failure.sum())
    print(rows.loc[rows.scenario.eq('compound') & rows.seed.eq(2)].to_string(index=False))


if __name__ == '__main__':
    main()
