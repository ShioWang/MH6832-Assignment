"""Shared binomial market with dollar allocations.

With +/-1/5 returns, integer fifth-dollar wealth avoids grid-rounding errors.
"""

from __future__ import annotations

from itertools import product
import numpy as np


class Market:
    """20 trading states and absorbing Low/High states.

    Arrays use (state, action, outcome) or (state, action, next_state) axes.
    """

    def __init__(self):
        self.L, self.x0, self.H = 30, 40, 50
        self.alpha, self.gamma = 0.025, 0.95
        self.grid = np.arange(self.L, self.H, dtype=np.int64)
        self.p = np.arange(42, 70, 3, dtype=np.int64) / 100.0
        self.d = len(self.p)
        self.r_up = np.full(self.d, 0.2)
        self.r_down = np.full(self.d, -0.2)
        self.action_names = ("A", "B", "C")
        # A: $2 per stock; B: $20 in stock 10; C: $4 per stock.
        self.portfolios = np.array([[2] * 10, [0] * 9 + [20], [4] * 10])
        self.budgets = self.portfolios.sum(axis=1)
        self.n_states, self.n_actions = len(self.grid), len(self.portfolios)
        self.LOW, self.HIGH = self.n_states, self.n_states + 1
        self.x0_index = int(np.flatnonzero(self.grid == self.x0)[0])
        self.feasible = self.budgets[None, :] <= self.grid[:, None]
        self.feasible_actions = [np.flatnonzero(row) for row in self.feasible]
        self.feasible_pairs = np.argwhere(self.feasible)

        self.up_outcomes = np.array(list(product((0, 1), repeat=self.d)))
        self.outcome_weights = 2 ** np.arange(self.d - 1, -1, -1)
        self.outcome_probabilities = np.prod(
            np.where(self.up_outcomes, self.p, 1.0 - self.p), axis=1
        )
        # Gains in integer fifth-dollar units.
        self.gain_ticks = (2 * self.up_outcomes - 1) @ self.portfolios.T
        self.wealth_ticks = (
            5 * self.grid[:, None, None] + self.gain_ticks.T[None, :, :]
        )
        self.next_state = self.project_ticks(self.wealth_ticks)
        self.reward = self.utility(self.wealth_ticks / 5.0)
        self.expected_reward = self.reward @ self.outcome_probabilities

        self.transition = np.zeros(
            (self.n_states, self.n_actions, self.n_states + 2)
        )
        for s, a in self.feasible_pairs:
            self.transition[s, a] = np.bincount(
                self.next_state[s, a], weights=self.outcome_probabilities,
                minlength=self.n_states + 2,
            )
        # Terminal continuation values are zero.
        self.P = self.transition[:, :, :self.n_states]
        self.validate()

    def utility(self, wealth):
        """CARA utility of pre-projection wealth, including the exit trade."""
        return -np.expm1(-self.alpha * np.asarray(wealth))

    def project_ticks(self, ticks):
        """Project integer fifth-dollar amounts; L continues, H terminates."""
        ticks = np.asarray(ticks)
        if not np.issubdtype(ticks.dtype, np.integer):
            raise TypeError("Projection expects integer fifth-dollar ticks.")
        return np.where(
            ticks < 5 * self.L, self.LOW,
            np.where(ticks >= 5 * self.H, self.HIGH, ticks // 5 - self.L),
        ).astype(np.int64)

    def action_values(self, value):
        """Known-law Bellman action values, masking infeasible portfolios."""
        q = self.expected_reward + self.gamma * np.einsum("sak,k->sa", self.P, value)
        return np.where(self.feasible, q, -np.inf)

    def greedy(self, q, current=None, tie_tolerance=0.0):
        """Break ties in A/B/C order.

        If supplied, retain the current action within tie_tolerance of the best.
        """
        masked = np.where(self.feasible, q, -np.inf)
        best = np.argmax(masked, axis=1)
        if current is not None:
            current = np.asarray(current, dtype=int)
            rows = np.arange(self.n_states)
            keep = masked[rows, best] - masked[rows, current] <= tie_tolerance
            best[keep] = current[keep]
        return best

    def policy_probabilities(self, greedy, epsilon=0.0):
        """Uniform exploration includes the greedy feasible action."""
        if not 0 <= epsilon <= 1:
            raise ValueError("epsilon must lie in [0, 1].")
        greedy = np.asarray(greedy)
        if greedy.shape != (self.n_states,) or not np.issubdtype(greedy.dtype, np.integer):
            raise ValueError("Expected one integer action index per state.")
        if np.any((greedy < 0) | (greedy >= self.n_actions)):
            raise ValueError("Action index outside the portfolio menu.")
        rows = np.arange(self.n_states)
        if not np.all(self.feasible[rows, greedy]):
            raise ValueError("Policy selects an infeasible action.")
        pi = epsilon * self.feasible / self.feasible.sum(axis=1, keepdims=True)
        pi[rows, greedy] += 1.0 - epsilon
        return pi

    def policy_model(self, policy):
        pi = np.asarray(policy, dtype=float)
        if pi.shape != self.feasible.shape or not np.all(np.isfinite(pi)):
            raise ValueError("Invalid policy shape or nonfinite probabilities.")
        if np.any(pi < 0) or np.any(pi[~self.feasible] != 0):
            raise ValueError("Policy assigns mass to invalid actions.")
        if not np.allclose(pi.sum(axis=1), 1, atol=1e-12, rtol=0):
            raise ValueError("Each policy row must sum to one.")
        p = np.einsum("sa,sak->sk", pi, self.P)
        r = np.sum(pi * self.expected_reward, axis=1)
        return p, r

    def evaluate_policy(self, policy):
        """Solve (I - gamma P_pi) v = r_pi."""
        p, r = self.policy_model(policy)
        return np.linalg.solve(np.eye(self.n_states) - self.gamma * p, r)

    def exact_exit_statistics(self, policy):
        """Known-law exit probabilities and duration moments."""
        p, _ = self.policy_model(policy)
        exits = np.einsum("sa,sak->sk", policy, self.transition[:, :, self.n_states:])
        system = np.eye(self.n_states) - p
        probabilities = np.linalg.solve(system, exits)
        mean_weeks = np.linalg.solve(system, np.ones(self.n_states))
        second_moment = np.linalg.solve(system, 1 + 2 * p @ mean_weeks)
        s = self.x0_index
        return {
            "lower_fraction": float(probabilities[s, 0]),
            "upper_fraction": float(probabilities[s, 1]),
            "mean_weeks": float(mean_weeks[s]),
            "sd_weeks": float(np.sqrt(max(0, second_moment[s] - mean_weeks[s] ** 2))),
        }

    def summary(self):
        means = self.portfolios @ (0.2 * (2 * self.p - 1))
        variances = self.portfolios ** 2 @ (0.16 * self.p * (1 - self.p))
        return {
            "L": self.L, "x0": self.x0, "H": self.H, "grid": self.grid.tolist(),
            "alpha": self.alpha, "gamma": self.gamma, "up_probabilities": self.p.tolist(),
            "up_returns": self.r_up.tolist(), "down_returns": self.r_down.tolist(),
            "portfolio_names": self.action_names, "portfolios": self.portfolios.tolist(),
            "budgets": self.budgets.tolist(), "mean_gains": means.tolist(),
            "gain_variances": variances.tolist(), "outcomes": len(self.up_outcomes),
            "feasible_pairs": len(self.feasible_pairs),
            "representation": "integer fifth-dollar wealth; floor to whole dollars",
        }

    def validate(self):
        assert self.d >= 10 and len(np.unique(self.p)) == self.d
        assert np.all((self.p > 0) & (self.p < 1))
        assert self.feasible.all(axis=1).any() and self.feasible.any(axis=1).all()
        assert np.allclose(self.outcome_probabilities.sum(), 1, atol=1e-14)
        assert np.allclose(self.transition.sum(axis=2)[self.feasible], 1, atol=1e-14)
        assert np.all(self.wealth_ticks[self.feasible] >= 0)
        # Three all-up weeks with A: 40 -> 44 -> 48 -> High.
        s = self.x0_index
        for _ in range(3):
            s = int(self.next_state[s, 0, -1])
        assert s == self.HIGH


class ReturnSampler:
    """Batch independent stock returns into indices for trade-outcome lookup."""

    def __init__(self, market, rng, batch_size=8192):
        self.market, self.rng, self.batch_size = market, rng, batch_size
        self.buffer = np.empty(0, dtype=int)
        self.position = 0

    def draw(self):
        if self.position == len(self.buffer):
            up = self.rng.random((self.batch_size, self.market.d)) < self.market.p
            self.buffer = up @ self.market.outcome_weights
            self.position = 0
        outcome = int(self.buffer[self.position])
        self.position += 1
        return outcome
