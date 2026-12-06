"""Check saved figures/tables against numerical models and raw simulation data."""

import argparse
import csv
import json
from pathlib import Path
import numpy as np

from market import Market
from output_utils import DEFAULT_OUTPUT
from task2 import policy_iteration
from task3 import RUNS


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def verify(output):
    m = Market()
    summaries = [read_json(output / f'task{i}_summary.json') for i in (1, 2, 3)]
    assert summaries[0]['market'] == summaries[1]['market'] == summaries[2]['market']
    optimal = policy_iteration(m)
    benchmark = float(optimal['value'][m.x0_index])
    assert abs(summaries[2]['benchmark_x0'] - benchmark) < 1e-12
    assert summaries[1]['max_vi_pi_difference'] < 1e-8
    vi = np.load(output / 'task1_arrays.npz')
    pi = np.load(output / 'task2_arrays.npz')
    np.testing.assert_allclose(vi['value'], pi['value'], atol=1e-8, rtol=0)
    assert vi['changes'][-1] <= summaries[0]['tolerance']
    for name in ('value_iteration', 'policy_iteration', 'exploration_sensitivity'):
        for suffix in ('.pdf', '.png'):
            assert (output / (name + suffix)).stat().st_size > 1000

    with (output / 'table1.csv').open() as f:
        table1 = list(csv.DictReader(f))
    for row in table1:
        s = int(row['wealth']) - m.L
        for field, index in [('initial_portfolio', 0), ('after_first_improvement', 1),
                             ('final_portfolio', -1)]:
            assert row[field] == m.action_names[int(pi['policies'][index, s])]

    with (output / 'task3_checkpoints.csv').open() as f:
        history = list(csv.DictReader(f))
    for name, epsilon, _ in RUNS:
        data = np.load(output / f'{name}.npz')
        rows = [r for r in history if r['run'] == name]
        assert len(rows) >= 3
        assert len(rows) == len(data['checkpoint_policies'])
        assert np.all(data['counts'][~m.feasible] == 0)
        assert np.all(data['counts'][m.feasible] > 0)
        assert data['training_lengths'].size == summaries[2]['training_episodes_per_run']
        np.testing.assert_array_equal(data['greedy'], m.greedy(data['q']))
        for row, policy in zip(rows, data['checkpoint_policies']):
            v = float(m.evaluate_policy(m.policy_probabilities(policy, epsilon))[m.x0_index])
            assert abs(v - float(row['value_x0'])) < 1e-12
            assert abs(benchmark - v - float(row['optimality_gap'])) < 1e-12
            assert row['greedy_portfolio_x0'] == m.action_names[int(policy[m.x0_index])]

    with (output / 'table2.csv').open() as f:
        table = list(csv.DictReader(f))
    assert len(table) == 2 and table[0]['episodes'] == table[1]['episodes']
    for row in table:
        name, n = row['policy'], int(row['episodes'])
        raw = np.load(output / f'test_{name}.npz')
        assert len(raw['weeks']) == n and np.all(raw['weeks'] > 0)
        assert np.all(np.isin(raw['terminal_states'], [m.LOW, m.HIGH]))
        lower = float(np.mean(raw['terminal_states'] == m.LOW))
        upper = float(np.mean(raw['terminal_states'] == m.HIGH))
        weeks = float(raw['weeks'].mean())
        assert (lower, upper, weeks) == (float(row['lower_fraction']),
                                        float(row['upper_fraction']), float(row['mean_weeks']))
        assert abs(lower + upper - 1) < 1e-14
        diagnostic = summaries[2]['exit_diagnostics'][name]
        exact = diagnostic['known_law']
        # Compare simulated statistics within six standard errors.
        se_probability = np.sqrt(exact['lower_fraction'] * exact['upper_fraction'] / n)
        assert abs(lower - exact['lower_fraction']) < 6 * se_probability
        assert abs(weeks - exact['mean_weeks']) < 6 * exact['sd_weeks'] / np.sqrt(n)
        print(f"{name}: simulated/exact mean weeks = {weeks:.4f}/{exact['mean_weeks']:.4f}")
    print('Verified all three figures, both tables, all checkpoint values, and raw exit samples.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--reference', type=Path,
                        help='Also compare regenerated CSVs and numerical arrays to this directory.')
    args = parser.parse_args()
    verify(args.output)
    if args.reference:
        reference_files = sorted(args.reference.glob('*.csv')) + sorted(args.reference.glob('*.npz'))
        assert reference_files, 'No reference data files found.'
        for reference in reference_files:
            regenerated = args.output / reference.name
            if reference.suffix == '.csv':
                assert regenerated.read_bytes() == reference.read_bytes(), reference.name
            else:
                with np.load(reference) as left, np.load(regenerated) as right:
                    assert set(left.files) == set(right.files)
                    for key in left.files:
                        np.testing.assert_array_equal(left[key], right[key], err_msg=reference.name + ':' + key)
        print(f'Reproduced {len(reference_files)} data files exactly (CSV contents / NPZ arrays).')


if __name__ == '__main__':
    main()
