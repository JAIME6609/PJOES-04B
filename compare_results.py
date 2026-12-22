"""Compare the distributed numerical results with a new full run. No stored results are modified."""
from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
TABLES = (
    'main', 'history', 'duplicates', 'reconstruction', 'stats/summary',
    'stats/a4_pairs', 'stats/paired', 'stats/tests', 'stats/correlations',
    'selectors', 'archive', 'violations', 'geometry', 'perturbation',
    'null', 'tolerance', 'budget_population', 'weight_sensitivity',
    'single_import', 'nitrate_screen', 'screen_comparison', 'repair_check',
    'inputs/monthly', 'inputs/triangles', 'service_balance', 'intervals',
    'null_envelopes', 'coordinate_ranges', 'hard_constraint_checks',
    'stats/selector_summary', 'stats/selector_pairs', 'tables/table_A5_compound_by_seed',
)
TIMINGS = ('search_s', 'audit_s', 'total_s')

def values(file):
    table = pd.read_csv(file)
    if 'metric' in table.columns:
        table = table[~table.metric.isin(TIMINGS)]
    return table.drop(columns=list(TIMINGS), errors='ignore').reset_index(drop=True)

def compare(reference, repeat):
    if reference.resolve() == repeat.resolve():
        raise ValueError('The supplied run and the new run must be in different folders.')
    log = {}
    for key in TABLES:
        name = key + '.csv'
        x, y = values(reference / name), values(repeat / name)
        pd.testing.assert_frame_equal(x, y, check_exact=True, obj=name)
        log[name] = len(x)
    archives = sorted(Path('archives') / file.name for file in (reference/'archives').glob('*.npz'))
    if len(archives) != 90:
        raise ValueError('The reference experiment must contain 90 archives.')
    for name in [Path('allocations.npz'), *archives]:
        with np.load(reference / name, allow_pickle=False) as a, np.load(repeat / name, allow_pickle=False) as b:
            if sorted(a.files) != sorted(b.files):
                raise ValueError(f'Plan identifiers differ in {name}')
            if name.name == 'allocations.npz' and len(a.files) != 450:
                raise ValueError('Expected 450 allocations.')
            for key in a.files:
                if not np.array_equal(a[key], b[key]):
                    raise ValueError(f'Difference in {name}, array {key}')
    return dict(status='passed', comparison='Exact equality of CSV values as parsed by pandas and all arrays. Elapsed time fields and summaries are excluded.', matched_archives=90, matched_final_allocations=450, matched_rows_by_file=log)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path,nargs='?',default=ROOT/'rerun',help='Run directory containing results/')
    args = parser.parse_args()
    try:
        report = compare(ROOT/'results',args.folder/'results')
    except (OSError,ValueError,AssertionError) as error:
        parser.exit(1,f'Comparison failed. {error}\\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    main()
