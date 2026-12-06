"""Task 1: synchronous value iteration starting at v_0 = 0."""

import argparse
from pathlib import Path
import numpy as np

from market import Market
from output_utils import (DEFAULT_OUTPUT, action_labels, environment, output_directory,
                          plt, save_figure, write_csv, write_json)


def value_iteration(market, tolerance=1e-10, max_sweeps=100_000):
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Tolerance must be positive and finite.")
    value = np.zeros(market.n_states)
    history = [value.copy()]
    changes = []
    for _ in range(max_sweeps):
        updated = market.action_values(value).max(axis=1)
        changes.append(float(np.max(np.abs(updated - value))))
        value = updated
        history.append(value.copy())
        if changes[-1] <= tolerance:
            break
    else:
        raise RuntimeError("Value iteration did not reach the requested tolerance.")
    q = market.action_values(value)
    residual = float(np.max(np.abs(q.max(axis=1) - value)))
    return {"value": value, "policy": market.greedy(q), "history": np.array(history),
            "changes": np.array(changes), "bellman_residual": residual,
            "error_bound": residual / (1 - market.gamma)}


def run(output=DEFAULT_OUTPUT, tolerance=1e-10):
    output = output_directory(output)
    market = Market()
    result = value_iteration(market, tolerance)
    value, policy = result["value"], result["policy"]
    s = market.x0_index
    rows = [{"sweep": k, "value_x0": float(v[s]),
             "max_change": 0.0 if k == 0 else float(result["changes"][k-1])}
            for k, v in enumerate(result["history"])]
    write_csv(output / "task1_history.csv", rows)
    write_csv(output / "task1_policy.csv", [
        {"wealth": int(x), "value": float(v), "portfolio": market.action_names[int(a)]}
        for x, v, a in zip(market.grid, value, policy)
    ])
    np.savez_compressed(output / "task1_arrays.npz", **result)
    summary = {"tolerance": tolerance, "sweeps": len(rows)-1, "value_x0": float(value[s]),
               "portfolio_x0": market.action_names[int(policy[s])],
               "final_change": float(result["changes"][-1]),
               "bellman_residual": result["bellman_residual"],
               "value_error_bound": result["error_bound"],
               "policy": action_labels(market, policy), "environment": environment(),
               "market": market.summary()}
    write_json(output / "task1_summary.json", summary)
    fig, ax = plt.subplots()
    ax.plot(np.arange(len(rows)), result["history"][:, s], color="#2066A8", lw=1.8)
    ax.set(xlabel="Value-iteration sweep k", ylabel=r"$v_k(40)$")
    save_figure(fig, output, "value_iteration")
    caption = (f"Figure 1. Value iteration from v_0=0, eta={tolerance:g}. "
               f"After {len(rows)-1} sweeps, v_k(40)={value[s]:.10f}; "
               f"the final greedy portfolio at x0 is {summary['portfolio_x0']}.\n")
    (output / "figure1_caption.txt").write_text(caption, encoding="utf-8")
    print(caption.strip(), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--tolerance", type=float, default=1e-10)
    args = parser.parse_args()
    run(args.output, args.tolerance)


if __name__ == "__main__":
    main()
