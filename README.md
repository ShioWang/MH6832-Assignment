# MH6832 Assignment 1 — Portfolio optimization in a binomial market

Python implementations of synchronous value iteration, policy iteration, and
first-visit Monte Carlo control. All tasks share the same market in `market.py`.
The repository contains the code, fixed seeds, and checks needed to reproduce
the experiments. Running the scripts generates the figures, tables, and raw
numerical arrays; precomputed output files are not included.

## Setup and execution

Download and extract the complete repository from GitHub, or clone it with Git.
Open a terminal in the extracted/cloned directory containing this `README.md`
and `task1.py`. Keep all repository files together: the tasks import shared
modules and functions from the other Python files.

Tested with Python **3.14.7**, NumPy **2.5.3**, and Matplotlib **3.11.1**.
The numerical experiments require only NumPy and Matplotlib; no GPU, SciPy,
or market data downloads are needed. Run commands from the repository root.
Python must already be installed. The commands below use `python3`; use
`python` instead if that is the command for your Python installation.

Install the pinned dependencies using the same Python that runs the scripts:

```bash
python3 -m pip install --disable-pip-version-check -r requirements.txt
```

Optionally create and activate a virtual environment before installing:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --disable-pip-version-check -r requirements.txt
```

Each task can be run independently, in any order. Task 2 recomputes its VI
comparison, and Task 3 computes its PI benchmark internally; neither requires
files produced by an earlier task.

```bash
python3 task1.py
python3 task2.py
python3 task3.py
```

Equivalently, reproduce all experiments with one command:

```bash
python3 run_all.py
```

The scripts create the default output directory `results/` next to the code.
This directory is ignored by Git. Existing results with the same names are
overwritten. Plotting uses a headless backend and does not open windows.
Machine-dependent runtime is recorded in
`results/timings.json`; the reference run took about 5 seconds on this machine.

After running `python3 run_all.py` (or all three individual task commands),
verify the algorithms and the generated data:

```bash
python3 -m unittest -v test_algorithms
python3 verify_results.py
```

For a second-run reproduction check, first generate `results/` using the
commands above. Then preserve that first run as the reference and regenerate
the data in another directory:

```bash
python3 task1.py --output reproduced_results
python3 task2.py --output reproduced_results
python3 task3.py --output reproduced_results
python3 verify_results.py --output reproduced_results --reference results
```

The last command checks CSV contents and saved NPZ arrays against the first
run in `results/`. It does not compare runtime measurements or PNG/PDF file bytes. Exact
array equality was checked in the tested environment; a different NumPy/BLAS
environment can differ in its last floating-point bits. The VI/PI mathematical
agreement check uses an absolute tolerance of `1e-8` across all states.

A short development run is available separately; its outputs are **not** the
reference assignment results:

```bash
python3 run_all.py --episodes 300 --test-episodes 1000 --output smoke_results
```

For custom checkpoints, use e.g. `python3 task3.py --episodes 300
--checkpoints 100 200 300 --test-episodes 1000 --output smoke_results` on one line.

## Files and deliverables

| File | Purpose |
| --- | --- |
| `README.md` | Setup, independent task commands, model details, and reference results |
| `market.py` | Market, dollar portfolios, exact projection, rewards, known-law transitions, return sampler |
| `task1.py` | Value iteration and Figure 1 |
| `task2.py` | Policy iteration, Figure 2, Table 1, VI/PI comparison |
| `task3.py` | Three MC runs, Figure 3, Table 2, episode-length pilots |
| `run_all.py` | Run the three tasks with their default parameters |
| `output_utils.py` | CSV/JSON writers and plotting settings |
| `test_algorithms.py` | 12 tests of the important mathematical and algorithmic requirements |
| `verify_results.py` | Re-evaluate checkpoint policies and check tables against raw samples |
| `requirements.txt` | Pinned dependencies |
| `.gitignore` | Exclude generated outputs, caches, and local environments from Git |

| Report item | Generated files under `results/` |
| --- | --- |
| Figure 1 | `value_iteration.pdf`, `.png`; `figure1_caption.txt`; `task1_history.csv` |
| Figure 2 | `policy_iteration.pdf`, `.png`; `figure2_caption.txt`; `task2_history.csv` |
| Table 1 | `table1.csv`; full policies in `task2_policy.csv` |
| Figure 3 | `exploration_sensitivity.pdf`, `.png`; `figure3_caption.txt`; `task3_checkpoints.csv` |
| Table 2 | `table2.csv`; raw test lengths and terminal states in `test_*.npz` |

`task*_summary.json` records parameters, numerical results, and environment
versions. The MC `.npz` files preserve Q estimates, first-visit counts, training
lengths, and policies/Q/counts at every checkpoint. `pilot.csv` records the
separate 1,000-episode pilots. All files in this output table are created by the
task scripts; run the relevant task before opening its outputs.

## Common market and mathematical model

There are 10 independent stocks with weekly returns `+0.20` and `-0.20` and
distinct up probabilities `(0.42, 0.45, 0.48, 0.51, 0.54, 0.57, 0.60, 0.63,
0.66, 0.69)`. Returns are also independent across weeks. Initial prices can all
be set to 100; price levels do not enter this dollar-allocation MDP.

`L=30`, `x0=40`, `H=50`, `G={30,...,49}`, `alpha=0.025`, `gamma=0.95`.
The compact 20-state grid makes exact policy evaluation inexpensive, and 10
stocks give only 1,024 outcomes to enumerate. The positive discount keeps
values finite; its effective scale is about 20 weekly rewards. The positive
CARA coefficient makes utility increasing and concave.

| Portfolio | Dollar allocation | Total | Mean gain | Gain variance |
| --- | --- | ---: | ---: | ---: |
| A | 2 in each of 10 stocks | 20 | 0.44 | 1.53312 |
| B | 20 in stock 10; 0 elsewhere | 20 | 1.52 | 13.68960 |
| C | 4 in each of 10 stocks | 40 | 0.88 | 6.13248 |

A and B are feasible everywhere, and C is feasible exactly when `x >= 40`.
B has both higher expected gain and higher variance than A, satisfying the
required nontrivial risk-return trade-off at `x0`. For independent returns:

```text
E[a.Z]   = sum_i a_i * 0.2 * (2*p_i - 1)
Var[a.Z] = sum_i a_i^2 * 0.16 * p_i * (1-p_i)
```

Three all-up weeks under A give `40 -> 44 -> 48 -> High`. Their probability
is `(product_i p_i)^3 > 0`, so High is reachable. Every all-down week loses at
least 4 dollars; five consecutive all-down weeks force exit from any trading
state under any feasible policy. Such a block has positive probability
independently of the policy, so episodes terminate almost surely and have
finite mean duration. No episode is truncated in either training or testing.

One trade produces `y = x + a.Z`, reward `1-exp(-alpha*y)`, and next state
Low if `y < 30`, High if `y >= 50`, or `floor(y)` otherwise. Fractional wealth
is discarded; rewards are scores and are never added to cash. The last trade
earns its reward, but terminal states have value zero and earn nothing later.

For this market, all allocations are whole dollars and returns are exactly
`+/-1/5`. The code therefore represents pre-projection wealth in **integer
fifths of a dollar** and applies integer division for the floor. This avoids
turning a mathematically exact integer into the preceding state through binary
floating-point roundoff. `market.py` is deliberately specific to this market;
changing return rates requires updating this representation as well.

## Task 1: value iteration

`value_iteration()` starts with the zero vector and uses a new vector on every
sweep. For each feasible action it computes `r(x,a) + gamma * P(x,a,:) @ v`;
`P` contains only the 20 trading-state columns, so terminal continuation is
zero. Stop at the first sweep with `max(abs(v_new-v_old)) <= 1e-10`.
The greedy policy uses fixed menu order A, B, C for exact ties.

Reference result: **358 sweeps**, `v(40)=11.4874837018`, greedy portfolio **A**.
Figure 1 includes the initial point `k=0, v_0(40)=0`. The summary also stores
the Bellman residual and the residual-based error bound `residual/(1-gamma)`.

## Task 2: policy iteration

Start with A at every wealth. Evaluate each policy by solving
`(I - gamma*P_pi) v = r_pi` with `numpy.linalg.solve`, then improve greedily.
If the current action is within `1e-12` of the best action, retain it.
Stop when the policy is unchanged. Round 0 is the initial policy.

Reference benchmark: **`v*(40)=11.487483703216476`**. The maximum VI/PI
difference over all 20 states is about **`1.479e-9`**, below the stated `1e-8`
comparison tolerance. Their final action choices agree at every state.

The optimal policy selects B at wealth **30, 31, 34**, and A at the remaining
wealth levels. C is not selected by the optimal deterministic policy.

| Wealth | Initial | After first improvement | Final |
| ---: | --- | --- | --- |
| 30 | A | B | B |
| 40 | A | A | A |
| 45 | A | A | A |

## Task 3: first-visit Monte Carlo control

Each run starts with its own zero Q array, zero visit counts, and initial
greedy policy A everywhere. Ties use the fixed order A, B, C. Only states
visited in the just-completed episode have their greedy action updated.

| Run | Starting distribution | Exploration during episode | Training seed |
| --- | --- | --- | ---: |
| Exploring starts | Uniform over all 50 feasible `(state, action)` pairs | Prescribed first action, then deterministic current policy | 2026120501 |
| epsilon=0.05 | Always state 40 | Fixed epsilon-greedy from the first action | 2026120502 |
| epsilon=0.20 | Always state 40 | Fixed epsilon-greedy from the first action | 2026120503 |

For epsilon-greedy policies the exploratory branch is uniform over **all**
feasible actions, including the greedy action. Thus greedy action probability
is `1-epsilon+epsilon/|A(x)|`; each other feasible action gets `epsilon/|A(x)|`.
Neither epsilon decreases during training or evaluation.

Each run uses **50,000 training episodes**, with checkpoints at **100, 1,000,
5,000, 10,000, 50,000**. Ten independent Bernoulli stock returns are sampled
per week. A buffer vectorizes these random draws; it does not use the known
transition law to update Q. NumPy `default_rng` uses PCG64, with independent
`SeedSequence(seed).spawn(2)` streams for returns and action selection.

An episode is completed before any update. The code records each pair's
first forward-time index, computes discounted returns backwards, and updates
each distinct visited pair once using its sample mean. Recording the first
index is essential: a reverse pass with a `seen` set alone would select the
last visit instead. Returns include the exit reward with no terminal bootstrap.

At each checkpoint the frozen policy is evaluated by the same known-law linear
solve used in Task 2. ES is evaluated deterministically; both epsilon-greedy
policies retain exploration. Figure 3 subtracts each value from the PI benchmark.

| Policy | Gap at n=100 | Gap at n=50,000 | Greedy portfolio at 40: first / last |
| --- | ---: | ---: | --- |
| Exploring starts | 0.096302 | 0.000000 | A / A |
| epsilon=0.05 | 1.805218 | 0.488774 | A / A |
| epsilon=0.20 | 3.118792 | 1.849711 | A / A |

ES reaches the PI policy by the 10,000-episode checkpoint in this seeded run.
The final epsilon=0.05 **greedy component** also matches PI, but its actual
stochastic policy loses value because exploration remains active. The larger
epsilon covers all 50 pairs earlier (100 episodes here), but has a larger final
gap. Between the 5,000 and 50,000 checkpoints, the epsilon=0.05 gap decreases
from 1.058506 to 0.488774, while the epsilon=0.20 gap stays at 1.849711.
Evaluating the latter's final greedy component without exploration gives a
gap of 0.027021. Each curve uses one training seed from the table above.

For Table 2, test the final ES policy and the preselected epsilon=0.05 policy
on **10,000 fresh episodes each**, always from 40. Testing seeds are 2026120601
and 2026120602; these differ from every training seed. There are no exploring
starts during ES testing, no Q updates, and epsilon remains 0.05 in its test.

| Final policy | Lower exit fraction | Upper exit fraction | Mean weeks |
| --- | ---: | ---: | ---: |
| Greedy after exploring starts | 0.1912 | 0.8088 | 93.2616 |
| epsilon=0.05 | 0.1513 | 0.8487 | 70.4376 |

At wealth 40 the optimal action A has lower gain variance than B or C.
The epsilon=0.05 policy sometimes chooses B or C despite having the same
greedy choices as ES. This changes its exit distribution and reduces its mean
duration. Here it reaches High more frequently but has a lower discounted
utility value: the objective rewards utility **each week**, not just reaching
High. At wealth 30, B offers an immediate four-dollar rise with probability
0.69, at the cost of a four-dollar fall that exits; PI values this choice over A.

As a separate simulation check, known-law mean durations are 93.2951 weeks
for ES and 70.4014 for epsilon=0.05. Table 2 itself uses only the fresh sampled
episodes. The 1,000-episode pilots (seeds 2026120401 and 2026120402) produced
mean lengths 83.142 for always-A and 92.820 for the PI policy, with both exits
observed. These pilot results are stored separately from the final Table 2 tests.

## Suggested code reading order

Begin with `market.py`. `portfolios` contains dollar amounts, `gain_ticks`
represents gains for each stock-return outcome, and `wealth_ticks` retains
pre-projection wealth. `project_ticks()` determines the next state, while
`reward` uses the pre-projection wealth. `transition` groups the 1,024 outcomes
by their next state, and `expected_reward` averages rewards under the market
law. These arrays define the finite MDP used throughout the project.

Next, read `value_iteration()` in `task1.py`: the value at a wealth state
estimates future cumulative discounted utility from that state. Each sweep
compares all feasible actions and updates the states synchronously. In
`task2.py`, evaluation first solves for a fixed policy's value, then improvement
uses that value to select actions until the policy stops changing.

In `task3.py`, `train()` collects complete episodes, `first_visit_returns()`
calculates the return from each pair's first occurrence, and
`update_from_episode()` updates Q through sample means. The action-value
estimates use sampled returns; the known-law linear solve is used only for checkpoint evaluation.
`simulate_exits()` generates the fresh samples for Table 2.

`test_algorithms.py` checks boundaries, numerical projection, terminal rewards,
first versus last visits, tie handling, retention of unvisited-state policies,
and epsilon-preserving evaluation. Start by running `python3 task1.py`, then
follow the policy-iteration and Monte Carlo implementations.
