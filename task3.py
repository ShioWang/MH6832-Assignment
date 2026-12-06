"""Task 3: first-visit MC control, exact checkpoints and fresh exit simulations."""

import argparse
from pathlib import Path
import numpy as np

from market import Market, ReturnSampler
from task2 import policy_iteration
from output_utils import (DEFAULT_OUTPUT, action_labels, environment, output_directory,
                          plt, save_figure, write_csv, write_json)

DEFAULT_EPISODES = 50_000
DEFAULT_CHECKPOINTS = (100, 1000, 5000, 10_000, 50_000)
RUNS = (("exploring_starts", 0.0, 2026120501),
        ("epsilon_005", 0.05, 2026120502),
        ("epsilon_020", 0.20, 2026120503))


def first_visit_returns(pairs, rewards, gamma):
    """Discounted returns from each pair's first occurrence.

    Forward indices select first visits during the backward return calculation.
    """
    if len(pairs) != len(rewards):
        raise ValueError("One reward is required for each state-action pair.")
    first = {}
    for t, pair in enumerate(pairs):
        first.setdefault(pair, t)
    g = 0.0
    returns = {}
    for t in range(len(rewards) - 1, -1, -1):
        g = float(rewards[t]) + gamma * g
        if first[pairs[t]] == t:
            returns[pairs[t]] = g
    return returns


def update_from_episode(market, q, counts, greedy, pairs, rewards):
    """Update sample means and visited-state policies after a complete episode."""
    returns = first_visit_returns(pairs, rewards, market.gamma)
    visited_states = set()
    for pair, g in returns.items():
        s, a = divmod(pair, market.n_actions)
        counts[s, a] += 1
        q[s, a] += (g - q[s, a]) / counts[s, a]
        visited_states.add(s)
    improved = market.greedy(q)  # A/B/C tie order
    for s in visited_states:
        greedy[s] = improved[s]  # Leave unvisited states unchanged.


def train(market, mode, epsilon, seed, episodes, checkpoints, benchmark):
    """Sample returns for learning; known-law evaluation only at checkpoints."""
    if mode not in ("exploring_starts", "epsilon_greedy"):
        raise ValueError("Unknown MC mode.")
    if mode == "epsilon_greedy" and not 0 < epsilon < 1:
        raise ValueError("On-policy control requires a fixed epsilon in (0,1).")
    if mode == "exploring_starts" and epsilon != 0:
        raise ValueError("Exploring starts follows a deterministic policy after A0.")
    if episodes < 1 or not checkpoints or max(checkpoints) != episodes or min(checkpoints) < 1:
        raise ValueError("Positive checkpoints must include the final episode.")
    return_seed, action_seed = np.random.SeedSequence(seed).spawn(2)
    sampler = ReturnSampler(market, np.random.default_rng(return_seed))
    rng = np.random.default_rng(action_seed)
    q = np.zeros((market.n_states, market.n_actions))
    counts = np.zeros_like(q, dtype=np.int64)
    greedy = np.zeros(market.n_states, dtype=np.int64)
    history, snapshots, q_snapshots, count_snapshots = [], [], [], []
    lengths = np.empty(episodes, dtype=np.int64)
    checkpoint_set = set(checkpoints)
    actions = market.feasible_actions
    rewards_table, transitions = market.reward, market.next_state

    for n in range(1, episodes + 1):
        if mode == "exploring_starts":
            s, initial_a = map(int, market.feasible_pairs[rng.integers(len(market.feasible_pairs))])
        else:
            s, initial_a = market.x0_index, None
        pairs, rewards = [], []
        while s < market.n_states:
            if initial_a is not None:
                a = initial_a
                initial_a = None
            elif epsilon and rng.random() < epsilon:
                a = int(actions[s][rng.integers(len(actions[s]))])
            else:
                a = int(greedy[s])
            outcome = sampler.draw()
            pairs.append(s * market.n_actions + a)
            rewards.append(rewards_table[s, a, outcome])
            s = int(transitions[s, a, outcome])
        lengths[n - 1] = len(rewards)
        update_from_episode(market, q, counts, greedy, pairs, rewards)
        if n in checkpoint_set:
            # Evaluate ES greedily and retain each fixed epsilon.
            pi = market.policy_probabilities(greedy, epsilon)
            value = float(market.evaluate_policy(pi)[market.x0_index])
            gap = float(benchmark - value)
            if gap < -1e-8:
                raise AssertionError("A learned policy exceeds the PI benchmark.")
            history.append({
                "episodes": n, "value_x0": value, "optimality_gap": gap,
                "greedy_portfolio_x0": market.action_names[int(greedy[market.x0_index])],
                "epsilon": epsilon, "seed": seed,
                "visited_pairs": int(np.count_nonzero(counts[market.feasible])),
                "minimum_pair_visits": int(counts[market.feasible].min()),
                "mean_training_weeks": float(lengths[:n].mean()),
                "max_training_weeks": int(lengths[:n].max()),
            })
            snapshots.append(greedy.copy())
            q_snapshots.append(q.copy())
            count_snapshots.append(counts.copy())
            print(f"{mode}, epsilon={epsilon:.2f}, n={n}: gap={gap:.6f}, "
                  f"g(40)={history[-1]['greedy_portfolio_x0']}", flush=True)
    return {"q": q, "counts": counts, "greedy": greedy, "history": history,
            "checkpoint_policies": np.array(snapshots),
            "checkpoint_q": np.array(q_snapshots),
            "checkpoint_counts": np.array(count_snapshots), "training_lengths": lengths}


def simulate_exits(market, greedy, epsilon, episodes, seed):
    """Simulate fresh, complete episodes from x0 in vectorized batches."""
    if episodes < 1:
        raise ValueError("At least one test episode is required.")
    market.policy_probabilities(greedy, epsilon)  # Validate the frozen policy.
    return_seed, action_seed = np.random.SeedSequence(seed).spawn(2)
    return_rng = np.random.default_rng(return_seed)
    action_rng = np.random.default_rng(action_seed)
    states = np.full(episodes, market.x0_index, dtype=np.int64)
    weeks = np.zeros(episodes, dtype=np.int64)
    n_actions = market.feasible.sum(axis=1)
    action_lookup = np.zeros((market.n_states, market.n_actions), dtype=int)
    for s, feasible in enumerate(market.feasible_actions):
        action_lookup[s, :len(feasible)] = feasible
    while True:
        active = np.flatnonzero(states < market.n_states)
        if len(active) == 0:
            break
        s = states[active]
        a = greedy[s].copy()
        if epsilon:
            explore = action_rng.random(len(active)) < epsilon
            random_index = (action_rng.random(len(active)) * n_actions[s]).astype(int)
            a[explore] = action_lookup[s[explore], random_index[explore]]
        up = return_rng.random((len(active), market.d)) < market.p
        outcomes = up @ market.outcome_weights
        states[active] = market.next_state[s, a, outcomes]
        weeks[active] += 1
    return {"episodes": episodes, "seed": seed, "epsilon": epsilon,
            "lower_fraction": float(np.mean(states == market.LOW)),
            "upper_fraction": float(np.mean(states == market.HIGH)),
            "mean_weeks": float(weeks.mean()), "max_weeks": int(weeks.max()),
            "sd_weeks": float(weeks.std(ddof=1)) if episodes > 1 else 0.0}, weeks, states


def run(output=DEFAULT_OUTPUT, episodes=DEFAULT_EPISODES, test_episodes=10_000,
        checkpoints=None):
    output = output_directory(output)
    if episodes < 1 or test_episodes < 1:
        raise ValueError("Training and testing budgets must be positive.")
    if checkpoints is None:
        checkpoints = sorted(set([c for c in DEFAULT_CHECKPOINTS if c <= episodes] + [episodes]))
    else:
        checkpoints = sorted(set(checkpoints))
        if not checkpoints or checkpoints[-1] != episodes or checkpoints[0] <= 0:
            raise ValueError("Checkpoints must be positive and end at --episodes.")
    market = Market()
    optimal = policy_iteration(market)
    benchmark = float(optimal["value"][market.x0_index])

    pilot_rows = []
    for name, policy, seed in (("always_A", np.zeros(market.n_states, dtype=int), 2026120401),
                               ("optimal_PI", optimal["policy"], 2026120402)):
        stats, _, _ = simulate_exits(market, policy, 0, 1000, seed)
        pilot_rows.append({"policy": name, **stats})
    write_csv(output / "pilot.csv", pilot_rows)
    print("Pilot (1,000 fresh episodes per policy):", pilot_rows, flush=True)

    results, all_history, summaries = {}, [], {}
    for name, epsilon, seed in RUNS:
        mode = "exploring_starts" if epsilon == 0 else "epsilon_greedy"
        result = train(market, mode, epsilon, seed, episodes, checkpoints, benchmark)
        results[name] = result
        all_history.extend({"run": name, **row} for row in result["history"])
        np.savez_compressed(output / f"{name}.npz",
                            **{k: v for k, v in result.items() if k != "history"})
        write_csv(output / f"{name}_policy.csv", [
            {"wealth": int(x), "greedy_portfolio": market.action_names[int(result["greedy"][s])],
             **{f"probability_{a}": float(prob) for a, prob in zip(market.action_names, row)}}
            for s, (x, row) in enumerate(zip(market.grid,
                market.policy_probabilities(result["greedy"], epsilon)))
        ])
        summaries[name] = {
            "epsilon": epsilon, "seed": seed, "first_checkpoint": result["history"][0],
            "last_checkpoint": result["history"][-1],
            "final_greedy_policy": action_labels(market, result["greedy"]),
        }
    write_csv(output / "task3_checkpoints.csv", all_history)

    table, diagnostics = [], {}
    # Compare ES with the preselected epsilon=0.05 policy.
    for name, epsilon, seed in (("exploring_starts", 0.0, 2026120601),
                                ("epsilon_005", 0.05, 2026120602)):
        greedy = results[name]["greedy"]
        stats, weeks, states = simulate_exits(market, greedy, epsilon, test_episodes, seed)
        table.append({"policy": name, **stats})
        np.savez_compressed(output / f"test_{name}.npz", weeks=weeks, terminal_states=states)
        exact = market.exact_exit_statistics(market.policy_probabilities(greedy, epsilon))
        diagnostics[name] = {"simulation": stats, "known_law": exact}
    write_csv(output / "table2.csv", table)

    fig, ax = plt.subplots()
    for (name, epsilon, _), color in zip(RUNS, ("#2066A8", "#D97732", "#2A9D8F")):
        history = results[name]["history"]
        label = "Exploring starts" if not epsilon else rf"$\varepsilon={epsilon:.2f}$"
        ax.plot([r["episodes"] for r in history], [r["optimality_gap"] for r in history],
                marker="o", ms=4, lw=1.5, label=label, color=color)
    ax.axhline(0, color="grey", lw=0.6)
    ax.set(xscale="log", xlabel="Training episodes n (log scale)",
           ylabel=r"$v^*(40)-v_{\pi_n}(40)$")
    ax.legend(frameon=False, fontsize=9)
    save_figure(fig, output, "exploration_sensitivity")
    choices = "; ".join(
        f"{name}: {summary['first_checkpoint']['greedy_portfolio_x0']} -> "
        f"{summary['last_checkpoint']['greedy_portfolio_x0']}"
        for name, summary in summaries.items()
    )
    caption = (f"Figure 3. Known-law optimality gaps relative to PI v*(40)={benchmark:.10f}. "
               "Exploring starts is evaluated greedily; epsilon=0.05 and 0.20 retain exploration. "
               f"Greedy portfolios at x0, n={checkpoints[0]} -> n={checkpoints[-1]}: {choices}. "
               "Each curve is one seeded training run, not a multi-seed average.\n")
    (output / "figure3_caption.txt").write_text(caption, encoding="utf-8")
    write_json(output / "task3_summary.json", {
        "benchmark_x0": benchmark, "training_episodes_per_run": episodes,
        "test_episodes_per_policy": test_episodes, "checkpoints": checkpoints,
        "initial_q": 0, "initial_greedy_policy": "A at every state",
        "tie_rule": "first feasible action in A, B, C order; exact Q ties",
        "exploring_start_distribution": "uniform over all 50 feasible state-action pairs",
        "epsilon_start": "x0=40; epsilon-greedy from first action",
        "rng": "NumPy default_rng / PCG64; SeedSequence children 0=returns, 1=actions",
        "episode_truncation": None, "runs": summaries, "exit_diagnostics": diagnostics,
        "pilot": pilot_rows, "market": market.summary(), "environment": environment(),
    })
    print(caption.strip(), flush=True)
    print("Table 2:", table, flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--episodes", type=int, default=DEFAULT_EPISODES)
    parser.add_argument("--test-episodes", type=int, default=10_000)
    parser.add_argument("--checkpoints", type=int, nargs="+")
    args = parser.parse_args()
    run(args.output, args.episodes, args.test_episodes, args.checkpoints)


if __name__ == "__main__":
    main()
