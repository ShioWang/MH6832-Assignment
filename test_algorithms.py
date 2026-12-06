"""Regression checks for the assignment's numerically sensitive requirements."""

from contextlib import redirect_stdout
from decimal import Decimal, ROUND_FLOOR
import io
import unittest
import numpy as np

from market import Market
from task1 import value_iteration
from task2 import policy_iteration
from task3 import first_visit_returns, train, update_from_episode


class AssignmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.market = Market()

    def test_projection_at_both_boundaries_and_fractional_wealth(self):
        m = self.market
        ticks = np.array([149, 150, 153, 200, 203, 249, 250, 270])
        np.testing.assert_array_equal(m.project_ticks(ticks),
                                     [m.LOW, 0, 0, 10, 10, 19, m.HIGH, m.HIGH])
        self.assertGreater(m.utility(40.6), m.utility(40))

    def test_all_trade_outcomes_against_decimal_arithmetic(self):
        # Decimal arithmetic checks exact grid boundaries.
        m = self.market
        for a, allocation in enumerate(m.portfolios):
            for o, up in enumerate(m.up_outcomes):
                gain = sum(Decimal(int(amount)) * (Decimal('0.2') if u else Decimal('-0.2'))
                           for amount, u in zip(allocation, up))
                for s, x in enumerate(m.grid):
                    if not m.feasible[s, a]:
                        continue
                    y = Decimal(int(x)) + gain
                    expected = (m.LOW if y < m.L else m.HIGH if y >= m.H
                                else int(y.to_integral_value(rounding=ROUND_FLOOR)) - m.L)
                    self.assertEqual(int(m.next_state[s, a, o]), expected)
                    self.assertAlmostEqual(m.reward[s, a, o], float(m.utility(float(y))), places=14)

    def test_feasibility_probabilities_and_risk_return(self):
        m = self.market
        self.assertEqual(len(m.feasible_pairs), 50)
        self.assertFalse(m.feasible[9, 2])  # x=39 cannot invest $40
        self.assertTrue(m.feasible[10, 2])
        np.testing.assert_allclose(m.transition.sum(axis=2)[m.feasible], 1, atol=1e-14)
        gains = m.gain_ticks / 5
        mean = m.outcome_probabilities @ gains
        variance = m.outcome_probabilities @ (gains - mean) ** 2
        np.testing.assert_allclose(mean, [0.44, 1.52, 0.88], atol=1e-12)
        np.testing.assert_allclose(variance, [1.53312, 13.6896, 6.13248], atol=1e-12)
        self.assertGreater(mean[1], mean[0])
        self.assertGreater(variance[1], variance[0])

    def test_terminal_reward_is_included_but_continuation_is_zero(self):
        m = self.market
        value = np.arange(m.n_states, dtype=float) + 100
        continuation = np.r_[value, 0, 0]
        q = m.action_values(value)
        for s, a in m.feasible_pairs:
            direct = m.outcome_probabilities @ (m.reward[s, a] + m.gamma * continuation[m.next_state[s, a]])
            self.assertAlmostEqual(q[s, a], direct, places=12)
        self.assertEqual(m.next_state[19, 1, -1], m.HIGH)
        self.assertAlmostEqual(m.reward[19, 1, -1], m.utility(53))
        self.assertEqual(m.next_state[0, 1, 0], m.LOW)
        self.assertAlmostEqual(m.reward[0, 1, 0], m.utility(26))

    def test_value_iteration_is_synchronous_and_stops_at_tolerance(self):
        m = self.market
        result = value_iteration(m)
        np.testing.assert_array_equal(result['history'][0], np.zeros(m.n_states))
        np.testing.assert_allclose(result['history'][1],
            np.where(m.feasible, m.expected_reward, -np.inf).max(axis=1))
        self.assertTrue(np.all(np.diff(result['history'], axis=0) >= -1e-13))
        self.assertLessEqual(result['changes'][-1], 1e-10)
        self.assertGreater(result['changes'][-2], 1e-10)

    def test_policy_iteration_agrees_with_vi_at_every_state(self):
        m = self.market
        vi, pi = value_iteration(m), policy_iteration(m)
        np.testing.assert_allclose(vi['value'], pi['value'], atol=1e-8, rtol=0)
        self.assertLess(max(pi['evaluation_residuals']), 1e-12)
        self.assertTrue(np.all(np.diff(pi['values'], axis=0) >= -1e-12))
        np.testing.assert_array_equal(m.greedy(m.action_values(pi['value']), pi['policy'], 1e-12),
                                      pi['policy'])

    def test_tie_rules(self):
        m = self.market
        q = np.zeros(m.feasible.shape)
        current = np.ones(m.n_states, dtype=int)
        np.testing.assert_array_equal(m.greedy(q, current, 1e-12), current)
        np.testing.assert_array_equal(m.greedy(q), np.zeros(m.n_states, dtype=int))
        q[:, 0] = 5e-13
        np.testing.assert_array_equal(m.greedy(q, current, 1e-12), current)
        q[:, 0] = 2e-12
        np.testing.assert_array_equal(m.greedy(q, current, 1e-12), np.zeros(m.n_states))

    def test_epsilon_explores_all_feasible_actions_including_greedy(self):
        m = self.market
        pi = m.policy_probabilities(np.zeros(m.n_states, dtype=int), 0.2)
        np.testing.assert_allclose(pi[0], [0.9, 0.1, 0])
        np.testing.assert_allclose(pi[10], [0.8 + 0.2/3, 0.2/3, 0.2/3])
        p, r = m.policy_model(pi)
        v = m.evaluate_policy(pi)
        np.testing.assert_allclose(v, r + m.gamma * p @ v, atol=1e-12)

    def test_first_visit_is_not_last_visit(self):
        result = first_visit_returns([0, 1, 0], [1.0, 2.0, 3.0], 0.5)
        self.assertEqual(result, {0: 2.75, 1: 3.5})

    def test_sample_means_and_unvisited_policy_retention(self):
        m = self.market
        q = np.zeros(m.feasible.shape)
        counts = np.zeros_like(q, dtype=int)
        greedy = np.ones(m.n_states, dtype=int)
        update_from_episode(m, q, counts, greedy, [0, 1, 0], [1, 2, 3])
        self.assertEqual(counts[0, 0], 1)
        self.assertAlmostEqual(q[0, 0], 1 + m.gamma * 2 + m.gamma**2 * 3)
        self.assertEqual(greedy[1], 1)  # Unvisited state.
        old_q = q[0, 0]
        update_from_episode(m, q, counts, greedy, [0], [10])
        self.assertEqual(counts[0, 0], 2)
        self.assertAlmostEqual(q[0, 0], (old_q + 10)/2)

    def test_small_training_is_reproducible_and_evaluation_keeps_epsilon(self):
        m = self.market
        benchmark = float(policy_iteration(m)['value'][m.x0_index])
        with redirect_stdout(io.StringIO()):
            left = train(m, 'epsilon_greedy', 0.2, 123, 100, [50, 100], benchmark)
            right = train(m, 'epsilon_greedy', 0.2, 123, 100, [50, 100], benchmark)
        for key in ('q', 'counts', 'greedy', 'training_lengths'):
            np.testing.assert_array_equal(left[key], right[key])
        v = m.evaluate_policy(m.policy_probabilities(left['greedy'], 0.2))
        self.assertAlmostEqual(left['history'][-1]['value_x0'], v[m.x0_index])
        self.assertTrue(np.all(left['counts'][~m.feasible] == 0))

    def test_known_law_absorption_statistics(self):
        m = self.market
        pi = m.policy_probabilities(np.zeros(m.n_states, dtype=int))
        stats = m.exact_exit_statistics(pi)
        self.assertAlmostEqual(stats['lower_fraction'] + stats['upper_fraction'], 1, places=12)
        self.assertGreater(stats['mean_weeks'], 0)
        self.assertGreater(stats['sd_weeks'], 0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
