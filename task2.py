"""Task 2: exact policy evaluation and improvement with current-action ties."""

import argparse
from pathlib import Path
import numpy as np

from market import Market
from task1 import value_iteration
from output_utils import (DEFAULT_OUTPUT, action_labels, environment, output_directory,
                          plt, save_figure, write_csv, write_json)


def policy_iteration(market, tie_tolerance=1e-12, max_rounds=1000):
    if not np.isfinite(tie_tolerance) or tie_tolerance < 0:
        raise ValueError("Tie tolerance must be nonnegative and finite.")
    policy = np.zeros(market.n_states, dtype=int)  # A is feasible everywhere
    policies, values, residuals = [], [], []
    for _ in range(max_rounds):
        pi = market.policy_probabilities(policy)
        value = market.evaluate_policy(pi)
        p, r = market.policy_model(pi)
        residuals.append(float(np.max(np.abs(value - r - market.gamma * p @ value))))
        policies.append(policy.copy())
        values.append(value.copy())
        improved = market.greedy(market.action_values(value), policy, tie_tolerance)
        if np.array_equal(improved, policy):
            break
        policy = improved
    else:
        raise RuntimeError("Policy iteration did not stabilize.")
    return {"value": value, "policy": policy, "policies": np.array(policies),
            "values": np.array(values), "evaluation_residuals": np.array(residuals)}


def run(output=DEFAULT_OUTPUT, tie_tolerance=1e-12):
    output = output_directory(output)
    market = Market()
    result = policy_iteration(market, tie_tolerance)
    vi = value_iteration(market)
    value, policy = result["value"], result["policy"]
    error = float(np.max(np.abs(value - vi["value"])))
    if error > 1e-8:
        raise AssertionError(f"VI and PI disagree: max error {error}")
    s = market.x0_index
    histories = [{"round": j, "value_x0": float(v[s]),
                  "portfolio_x0": market.action_names[int(pol[s])],
                  "evaluation_residual": float(residual)}
                 for j, (v, pol, residual) in enumerate(zip(
                     result["values"], result["policies"], result["evaluation_residuals"]))]
    write_csv(output / "task2_history.csv", histories)
    first = result["policies"][min(1, len(result["policies"])-1)]
    table = [{"wealth": int(x), "initial_portfolio": "A",
              "after_first_improvement": market.action_names[int(first[i])],
              "final_portfolio": market.action_names[int(policy[i])], "value": float(value[i])}
             for i, x in enumerate(market.grid)]
    write_csv(output / "task2_policy.csv", table)
    selected = [row for row in table if row["wealth"] in (30, 40, 45)]
    write_csv(output / "table1.csv", [{k: v for k, v in row.items() if k != "value"}
                                     for row in selected])
    differing = [int(market.grid[i]) for i in np.flatnonzero(policy != vi["policy"])]
    summary = {"initial_policy": "A at every state", "tie_tolerance": tie_tolerance,
               "evaluation_method": "numpy.linalg.solve(I - gamma P_pi, r_pi)",
               "policy_evaluations": len(histories), "policy_improvements": len(histories)-1,
               "value_x0": float(value[s]), "portfolio_x0": market.action_names[int(policy[s])],
               "max_evaluation_residual": float(max(result["evaluation_residuals"])),
               "bellman_residual": float(np.max(np.abs(market.action_values(value).max(axis=1)-value))),
               "vi_comparison_tolerance": 1e-8, "max_vi_pi_difference": error,
               "vi_pi_differing_policy_wealths": differing,
               "policy": action_labels(market, policy), "market": market.summary(),
               "environment": environment()}
    write_json(output / "task2_summary.json", summary)
    np.savez_compressed(output / "task2_arrays.npz", **result)
    fig, ax = plt.subplots()
    ax.plot(np.arange(len(histories)), result["values"][:, s], marker="o", color="#2A9D8F")
    ax.set(xlabel="Policy round j (initial policy: j = 0)", ylabel=r"$v_{\pi_j}(40)$")
    ax.set_xticks(np.arange(len(histories)))
    save_figure(fig, output, "policy_iteration")
    caption = (f"Figure 2. Known-law evaluation of successive policies, starting with A everywhere. "
               f"Final v*(40)={value[s]:.10f}; portfolio {summary['portfolio_x0']}. "
               f"Maximum VI/PI difference over all states: {error:.3e} (< 1e-8).\n")
    (output / "figure2_caption.txt").write_text(caption, encoding="utf-8")
    print(caption.strip(), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--tie-tolerance", type=float, default=1e-12)
    args = parser.parse_args()
    run(args.output, args.tie_tolerance)


if __name__ == "__main__":
    main()
