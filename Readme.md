# Unit Commitment with Binary Grey Wolf Optimizer (BGWO1 / BGWO2) and a Comparison with the Marine Predators Algorithm

Final-year B.Tech project, Department of Electrical Engineering, SVNIT Surat (batch 2026-27).

This repository implements two binary versions of the Grey Wolf Optimizer, **BGWO1** (crossover-based) and **BGWO2** (direct sigmoid), for the **Unit Commitment (UC)** problem, following Panwar et al. (2018). It benchmarks them against the **Marine Predators Algorithm (MPA)** on systems of 4, 10, 20, 40, 80 and 100 generating units, using 20 independent trials per algorithm and system and formal statistical tests.

## What problem is solved

Unit commitment decides, for every generating unit and every hour, whether the unit is ON or OFF so that the total **fuel cost + start-up cost** over the horizon is minimum, subject to:

- load balance (met by economic dispatch),
- spinning reserve (10% for the 10-100 unit systems, 0% for the 4-unit system),
- generation limits (Pmin to Pmax),
- minimum up time and minimum down time, and
- initial unit status.

A candidate solution is a binary matrix of size `units x hours`, so the search space is 2^(units x hours) (2^240 for the 10-unit, 24-hour system). Fuel cost of a unit is `F(P) = a + b*P + c*P^2`; the coefficients `a`, `b`, `c` are fixed input data, and the optimizers search only the ON/OFF matrix.

## How a candidate schedule is evaluated

1. The optimizer proposes an ON/OFF matrix (one *wolf* or *prey*).
2. **Repair:** the matrix is made feasible hour by hour. Units locked by minimum up/down time are fixed, capacity is added if demand plus reserve is not met (largest unit first), and surplus units are switched off (smallest first) only when the minimum-down-time look-ahead still leaves enough capacity.
3. **Economic dispatch (Lambda-Iteration):** for each hour, the MW output of every ON unit is found by bisection on the common incremental cost lambda (tolerance 0.001 MW).
4. **Cost:** fuel cost plus hot/cold start-up cost. Infeasible schedules receive a large penalty.

Both BGWO variants and MPA use exactly the same repair, dispatch and cost function, so only the search strategy differs.

## Algorithms

| | Idea |
|---|---|
| **BGWO1** | For each of alpha, beta and delta, the pull is turned into a binary vote (sigmoid, random threshold, OR with the leader's bit). One of the three votes is then picked at random for every bit (crossover). |
| **BGWO2** | The three leader-guided positions are averaged first, then one sigmoid and one random threshold give the bit. |
| **MPA** | Three-phase Brownian/Levy search around an elite, with the FADs effect and a memory step. Continuous positions are converted to bits with the same sigmoid as BGWO2. |

Notes on the implementation:

- BGWO initial population: uniform random 0/1 matrices, then repaired. MPA starts from uniform random positions in [0, 1] converted with the sigmoid.
- BGWO replaces the worst wolf with the best schedule found so far in every iteration (elitism). This is an implementation choice and, to our knowledge, is not described in the original paper.
- Parameters are the published defaults and were not tuned: sigmoid `1/(1+exp(-10(x-0.5)))`, MPA `P = 0.5`, `FADs = 0.2`, Levy exponent 1.5.

## Experimental setup

Population size and iteration budget are identical for the three algorithms within a system.

| System | Units | Hours | Population | Iterations | Reserve |
|---|---|---|---|---|---|
| 4 unit | 4 | 8 | 20 | 60 | 0% |
| 10 unit | 10 | 24 | 30 | 60 | 10% |
| 20 unit | 20 | 24 | 30 | 150 | 10% |
| 40 unit | 40 | 24 | 30 | 120 | 10% |
| 80 unit | 80 | 24 | 25 | 80 | 10% |
| 100 unit | 100 | 24 | 25 | 60 | 10% |

- The 4-unit system is the small four-unit, 8-hour test system. The 10-unit system is the standard 24-hour benchmark of Kazarlis et al. (1996). The 20, 40, 80 and 100-unit systems are made by replicating the 10-unit system and scaling demand, as in the paper.
- **20 trials** per algorithm per system, so 20 x 3 x 6 = **360 runs**. A trial is one complete run from a random start to the last iteration.
- **Seeds:** BGWO1 uses `1000 + trial`, BGWO2 `2000 + trial`, MPA `3000 + trial` (trial = 0..19). The same seed always reproduces the same run. Different bases give the algorithms unrelated random streams, which is why unpaired tests are used.

## Results (mean total cost in dollars over 20 trials)

| Units | BGWO1 | BGWO2 | MPA | BGWO2 saving vs MPA | Mann-Whitney p (Holm) | Verdict |
|---|---|---|---|---|---|---|
| 4 | 73,732.71 | 73,732.71 | 73,732.71 | 0.00% | 1.0 | identical |
| 10 | 564,985.40 | 564,967.01 | 564,967.52 | 0.00% | 0.68 | not significant |
| 20 | 1,125,438.55 | 1,125,170.34 | 1,126,665.00 | 0.13% | 3.9e-07 | BGWO2 better (significant) |
| 40 | 2,268,543.68 | 2,262,075.19 | 2,288,980.04 | 1.18% | 3.9e-07 | BGWO2 better (significant) |
| 80 | 4,564,394.05 | 4,523,034.38 | 4,616,214.91 | 2.02% | 3.9e-07 | BGWO2 better (significant) |
| 100 | 5,696,122.25 | 5,661,657.37 | 5,835,582.82 | 2.98% | 3.9e-07 | BGWO2 better (significant) |

![Mean convergence curves](results/convergence_curves.png)

Main findings:

- BGWO2 gives the lowest mean cost on every system from 20 to 100 units, and the advantage over MPA grows with system size (up to about 3% at 100 units).
- BGWO2 is also the most repeatable: its standard deviation is a small fraction of BGWO1's and MPA's on the 40 to 100-unit systems.
- On the 4-unit system all algorithms reach the same cost; on the 10-unit system the differences are not significant.
- BGWO1 converges quickly but stalls early on a higher-cost plateau on large systems. MPA is still improving at the end of the 80 and 100-unit runs, so the comparison is *at equal budget*.
- All 360 final schedules are feasible: **zero minimum up/down-time and reserve violations** in every run.

### Closeness to the published reference (BGWO2, best of 20 trials)

| Units | Best cost found ($) | Paper BGWO2 ($) | Gap |
|---|---|---|---|
| 4 | 73,732.71 | 73,933.10 | -0.27% |
| 10 | 564,967.01 | 563,937.31 | +0.18% |
| 20 | 1,124,996.84 | 1,123,297.00 | +0.15% |
| 40 | 2,261,327.90 | 2,244,701.00 | +0.74% |
| 80 | 4,520,798.59 | 4,483,381.10 | +0.83% |
| 100 | 5,660,045.90 | 5,604,145.90 | +1.00% |

Costs found here are above the published values for 10 units and larger, as expected from a feasible schedule under this implementation's repair rules. The 4-unit cost equals the exact optimum of the data as implemented (see Validation) and is below the paper's reported value, which may reflect differences in model details; check against the paper's data before drawing conclusions.

## Statistical analysis

BGWO2 is compared with MPA on each system using the 20 final costs of each algorithm:

| Test | Question |
|---|---|
| Welch t-test | Do the mean costs differ? |
| Brown-Forsythe | Does the spread (consistency) differ? |
| Mann-Whitney U | Is one distribution shifted (rank-based, no normality assumption)? |
| Kolmogorov-Smirnov | Do the distributions differ in any way? |
| Fisher exact | Do the algorithms differ in how often they end within 0.05% of the best cost? |

- Holm correction is applied across the six systems; Cliff's delta gives the effect size.
- Confidence intervals are reported at 99, 95, 90, 80 and 70% (Welch and Fisher by formula, the others by a 5,000-resample bootstrap). Differences are **MPA minus BGWO2**, so positive values mean BGWO2 is cheaper.
- On 4 units every run is identical, so tests are undefined; p-values are set to 1 and intervals to zero width by convention.
- Very small p-values (for example 3.9e-07) occur because every BGWO2 run is cheaper than every MPA run; with 20 vs 20 runs that is the smallest value the Mann-Whitney test can reach in the table's approximation.

## Repository contents

```
unit_commitment_bgwo_mpa.py     single self-contained file: BGWO1/BGWO2, MPA, test systems, runner, statistics, CSV export
verify_4unit_dp.py              independent exact check (dynamic programming) for the 4-unit system
requirements.txt                numpy, scipy, pandas, matplotlib
results/
  results.jsonl                 raw checkpoint: one line per run (cost, seed, violations, full convergence curve)
  01_iterations_all_runs.csv    best-so-far cost at every iteration of every run
  02_iteration_mean_convergence.csv   mean/SD/min/max over trials at each iteration
  03_final_cost_all_trials.csv  final cost of each of the 360 runs
  04_summary_optimized_cost.csv best/mean/median/worst/SD, gap to paper, runtime, violations
  05_comparison_bgwo_vs_mpa.csv side-by-side comparison and percentage saving
  06_statistical_tests.csv      the five tests, Holm-adjusted p-values, Cliff's delta, verdict
  07_confidence_intervals.csv   all intervals at 99/95/90/80/70% (long format)
  08_tests_all_confidence_levels.csv    one row per system and test, all levels (numeric)
  09_tests_all_confidence_levels_for_report.csv   same, intervals written as [low, high]
  convergence_curves.png        mean convergence with +/- 1 SD for all systems
```

## Installation

Tested with Python 3.12.

```bash
git clone <your-repository-url>
cd <your-repository-folder>
python -m pip install -r requirements.txt
```

## Usage

```bash
# quick live demo: prints best cost per iteration for BGWO1, BGWO2 and MPA, then constraint checks
python unit_commitment_bgwo_mpa.py demo --system "20 unit" --iters 40 --every 5

# full experiment (20 trials x 3 algorithms x 6 systems); resumable via results/results.jsonl
python unit_commitment_bgwo_mpa.py run --trials 20 --out results

# rebuild all CSV tables and the figure from results/results.jsonl (takes seconds)
python unit_commitment_bgwo_mpa.py report --trials 20 --out results

# run and report together
python unit_commitment_bgwo_mpa.py all --trials 20 --out results

# independent exact check of the 4-unit system
python verify_4unit_dp.py
```

- The full experiment took about 50 minutes on a single CPU core; runtime depends on your hardware.
- The demo uses one run with fewer iterations, so its numbers will differ from the 20-trial tables.
- For the demo, prefer the 10 or 20-unit system: BGWO also prints the ON/OFF schedule table, which becomes very wide for 80 and 100 units.

## Validation

- **Exact optimum, 4-unit system:** `verify_4unit_dp.py` solves it exactly by dynamic programming and gets $73,732.71, the cost reached by all three algorithms in every trial.
- **Constraint checks:** the final schedule of every run is checked for minimum up/down-time and reserve violations; all 360 runs have zero (columns `updown_viol` and `reserve_viol` in `03_final_cost_all_trials.csv`).
- **Cost function:** the vectorised evaluator reproduces the original loop-based evaluator (kept in the file as `evaluate_legacy`) to about 1e-9.
- **Reproducibility:** fixed seeds reproduce every run exactly.

During development an early version of the repair step switched units without respecting minimum up/down time, which produced costs *below* the true optimum; this was found by the checks above and fixed, and two data-entry errors in the 4-unit system were corrected.

## Limitations

- 20 trials per case (the original paper used 30) and iteration budgets that differ between systems and were inherited from the project's first demo; MPA is still improving at the end of the large-system runs.
- Only BGWO vs MPA is tested formally; BGWO1 vs BGWO2 differences are described, not tested.
- Larger systems are copies of the 10-unit system; the 60-unit system of the original paper was not run.
- Ramp-rate limits and shut-down costs are not modelled.
- No optimality guarantee beyond the 4-unit system; larger-system results are good feasible solutions.
- The MPA update equations were implemented from the original paper and should be checked line by line against it before reuse.
- Runtimes are hardware-dependent and only comparable within this study.

## Team and acknowledgements

Project team: Ruchitaben Parmar, Boddu Sri Harshitha, Simran Dhirwani, Prajapati Palak and Sneha Hiwrale.

Project guide: Dr. Akanksha Shukla, Department of Electrical Engineering, Sardar Vallabhbhai National Institute of Technology (SVNIT), Surat.

## References

1. L. K. Panwar, S. Reddy K., A. Verma, B. K. Panigrahi and R. Kumar, "Binary grey wolf optimizer for large scale unit commitment problem," *Swarm and Evolutionary Computation*, vol. 38, pp. 251-266, 2018.
2. S. Mirjalili, S. M. Mirjalili and A. Lewis, "Grey wolf optimizer," *Advances in Engineering Software*, vol. 69, pp. 46-61, 2014.
3. A. Faramarzi, M. Heidarinasab, S. Mirjalili and A. H. Gandomi, "Marine Predators Algorithm: A nature-inspired metaheuristic," *Expert Systems with Applications*, vol. 152, art. 113377, 2020.
4. S. A. Kazarlis, A. G. Bakirtzis and V. Petridis, "A genetic algorithm solution to the unit commitment problem," *IEEE Transactions on Power Systems*, vol. 11, no. 1, pp. 83-92, 1996.

## License

No license has been chosen yet. Add a `LICENSE` file (for example MIT) before sharing the repository publicly if you want others to be able to reuse the code.