"""Check water-allocation persistence calculations against explicit simplex reduction.

Run as 'python validate_topology.py' in the project folder. No project output is
modified. The report includes the backend in use and the largest absolute
numerical discrepancy. This test does not use or change the study's random seeds.
"""
from __future__ import annotations

import json
import math
import numpy as np

if __package__:
    from . import topology as topo
    from . import original
else:
    import topology as topo
    import original


def validate():
    rng = np.random.default_rng(33419)
    square = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)
    full = topo.compute(square)
    np.testing.assert_allclose(full['h1'], [[1 / math.sqrt(2), 1]], atol=2e-14)
    np.testing.assert_allclose(full['p0'], 3 / math.sqrt(2), atol=2e-14)
    np.testing.assert_allclose(full['area'], (1 - 1 / math.sqrt(2))**2 / 4,
                               rtol=0, atol=(1.05 / 299)**2)
    middle = topo.compute(square, cutoff=0.8)
    if middle['censored'] != 1 or middle['h1'] or middle['area'] != 0:
        raise AssertionError('Expected one right-censored square loop at cutoff 0.8.')
    if topo.compute(square, cutoff=0.6)['censored'] != 0:
        raise AssertionError('The square loop cannot be born by cutoff 0.6.')
    if topo.compute(np.zeros((18, 9)))['phi'] != 0:
        raise AssertionError('Identical points should produce no positive persistence.')
    # Nine orthogonal simplex vertices in each of two orthogonal spaces.
    # All 81 cross edges appear before internal edges, giving K(9,9).
    simplex = np.eye(9) - np.ones((9, 9)) / 9
    blocks = np.kron(np.eye(2), simplex)
    extreme = topo.compute(blocks)
    if len(extreme['h1']) != 64 or topo.compute(blocks, cutoff=0.97)['censored'] != 64:
        raise AssertionError('The complete bipartite example must have 64 loops.')
    example_data = original.build_case_data('compound', use_fuzzy=True, seed=42)
    preference = original.heuristic_candidate(example_data, mode='balanced', rng=rng)
    allocation = original.decode_preferences(preference, example_data)
    source = original.scenario_topology18(allocation, example_data)
    sample = topo.compute(source['pts'])
    np.testing.assert_allclose([sample['phi'], sample['area']],
                               [original.topo_fragility_from_topo(source),
                                original.landscape_area(source['h1'])],
                               rtol=1e-12, atol=2e-13)
    records = [square, blocks, np.zeros((18, 9)), np.zeros((1, 2)), source['pts']]
    for i in range(200):
        n = 18 if i % 3 else rng.integers(2, 18)
        d = rng.choice([2, 4, 7, 8, 9, 11])
        if i % 4 == 0:
            points = rng.integers(0, 3, size=(n, d)).astype(float)
        else:
            points = rng.standard_normal((n, d))
        if i % 5 == 1:
            points[-1] = points[0]
        records.append(points)
    maximum = np.zeros(4)
    keys = ('phi', 'area', 'p0', 'p1')
    for i, points in enumerate(records):
        cutoff = (1.0, 0.8, 0.5, 1.0, 0.37, 0.95)[i % 6]
        grid = (150, 300, 600)[(i // 3) % 3]
        test = topo.compute(points, grid=grid, cutoff=cutoff)
        reference = topo._python(points, grid, cutoff)
        actual = np.array([test[key] for key in keys])
        expected = np.array([reference[key] for key in keys])
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=2e-13)
        np.testing.assert_allclose(sorted(test['h1']), sorted(reference['h1']),
                                   rtol=1e-12, atol=2e-13)
        if test['censored'] != reference['censored']:
            raise AssertionError(f'Censoring mismatch on cloud {i}.')
        rows = topo.batch(np.stack((points, points[::-1])), grid, cutoff)
        np.testing.assert_allclose(rows, np.stack((expected, expected)), rtol=1e-12,
                                   atol=2e-13)
        maximum = np.maximum(maximum, np.abs(actual - expected))
    return {'backend': topo.BACKEND, 'status': 'pass', 'random_seed': 33419,
            'comparisons_against_full_simplex_reduction': len(records),
            'maximum_absolute_error': dict(zip(keys, maximum.tolist())),
            'unit_square_h1': full['h1'], 'square_censored_at_0.8': middle['censored'],
            'bipartite_finite_bars': len(extreme['h1'])}


if __name__ == '__main__':
    print(json.dumps(validate(), indent=2))
