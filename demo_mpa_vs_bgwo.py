"""
demo_mpa_vs_bgwo.py
===================
Compares the Marine Predators Algorithm (MPA) with BGWO2 on the six
unit-commitment systems from the
BGWO demo: 4, 10, 20, 40, 80 and 100 units.

Fair-comparison rules (identical for every optimizer):
  * same system data (copied verbatim from demo_large_systems.py)
  * same population size and iteration budget per system
  * same reserve setting, repair chain and fitness function
  * same random seed for trial t of every optimizer (SEED_BASE + t)

Statistical tests on per-trial best costs (MPA vs BGWO2):
    1. Paired t-test                  -- do the mean best costs differ?
    2. Pitman-Morgan paired F-test    -- do the cost variances differ?
    3. Wilcoxon signed-rank           -- do paired cost differences differ?
    4. Exact sign test                -- which method wins more seed pairs?
    5. McNemar chi-square             -- do near-best hit rates differ?
Each test is judged at 95%, 90%, 99%, 80% and 66% confidence. Confidence
intervals for the mean difference are given at the same levels.

Completed seed pairs and convergence histories are checkpointed in
mpa_vs_bgwo_checkpoint.jsonl so an interrupted run resumes where it stopped.
"""
import sys
import csv
import math
import json
import os
import hashlib
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

from bgwo_uc import run_bgwo, generate_multi_unit_system
from mpa_uc import run_mpa

plt.rcParams.update({"font.family": "sans-serif", "font.size": 12})

# ---------------- base 10-unit / 24-hour system (same as demo_large_systems.py)
base_units = [
    dict(name='U1',  Pmax=455, Pmin=150, a=1000, b=16.19, c=0.00048, TMD=8, TMU=8, SUhot=4500, SUcold=9000,  Cs=5, init=8),
    dict(name='U2',  Pmax=455, Pmin=150, a=970,  b=17.26, c=0.00031, TMD=8, TMU=8, SUhot=5000, SUcold=10000, Cs=5, init=8),
    dict(name='U3',  Pmax=130, Pmin=20,  a=700,  b=16.60, c=0.00200, TMD=5, TMU=5, SUhot=550,  SUcold=1100,  Cs=4, init=-5),
    dict(name='U4',  Pmax=130, Pmin=20,  a=680,  b=16.50, c=0.00211, TMD=5, TMU=5, SUhot=560,  SUcold=1120,  Cs=4, init=-5),
    dict(name='U5',  Pmax=162, Pmin=25,  a=450,  b=19.70, c=0.00398, TMD=6, TMU=6, SUhot=900,  SUcold=1800,  Cs=4, init=-6),
    dict(name='U6',  Pmax=80,  Pmin=20,  a=370,  b=22.26, c=0.00712, TMD=3, TMU=3, SUhot=170,  SUcold=340,   Cs=2, init=-3),
    dict(name='U7',  Pmax=85,  Pmin=25,  a=480,  b=27.74, c=0.00079, TMD=3, TMU=3, SUhot=260,  SUcold=520,   Cs=2, init=-3),
    dict(name='U8',  Pmax=55,  Pmin=10,  a=660,  b=25.92, c=0.00413, TMD=1, TMU=1, SUhot=30,   SUcold=60,    Cs=0, init=-1),
    dict(name='U9',  Pmax=55,  Pmin=10,  a=665,  b=27.27, c=0.00222, TMD=1, TMU=1, SUhot=30,   SUcold=60,    Cs=0, init=-1),
    dict(name='U10', Pmax=55,  Pmin=10,  a=670,  b=27.79, c=0.00173, TMD=1, TMU=1, SUhot=30,   SUcold=60,    Cs=0, init=-1),
]
base_demand = [700, 750, 850, 950, 1000, 1100, 1150, 1200, 1300, 1400, 1450, 1500,
               1400, 1300, 1200, 1050, 1000, 1100, 1200, 1400, 1300, 1100, 900, 800]

# ---------------- 4-unit / 8-hour system (paper Table 2 / 3) ----------------
four_unit_units = [
    dict(name='U1', Pmax=300, Pmin=75, a=648.74, b=16.83, c=0.0021,  TMD=5, TMU=4, SUhot=500, SUcold=1100,  Cs=5, init=8),
    dict(name='U2', Pmax=250, Pmin=60, a=585.62, b=16.95, c=0.0042,  TMD=5, TMU=3, SUhot=170, SUcold=400,   Cs=5, init=8),
    dict(name='U3', Pmax=80,  Pmin=25, a=213.00, b=20.74, c=0.0018,  TMD=4, TMU=2, SUhot=150, SUcold=350,   Cs=4, init=-5),
    dict(name='U4', Pmax=60,  Pmin=20, a=252.00, b=23.60, c=0.0034,  TMD=1, TMU=1, SUhot=0,   SUcold=0.02,  Cs=0, init=-6),
]
four_unit_demand = [450, 530, 600, 540, 400, 280, 290, 500]

# ---------------- experiment settings ----------------
N_TRIALS = 10                     # paper used 30; reduce for a quicker run
SEED_BASE = 100
CONF_LEVELS = [0.95, 0.90, 0.99, 0.80, 0.66]
NEAR_BEST_TOL = 0.005             # chi-square: "near-best" = within 0.5% of best found
REPORT_PATH = 'mpa_vs_bgwo_report.txt'
PLOT_PATH = 'convergence_mpa_vs_bgwo.png'
ITERATION_PATH = 'mpa_vs_bgwo_iterations.csv'
CHECKPOINT_PATH = 'mpa_vs_bgwo_checkpoint.jsonl'

SYSTEMS = [
    dict(label='4 unit', units=four_unit_units, demand=four_unit_demand,
         NP=20, max_iter=60, reserve_frac=0.0),
    dict(label='10 unit', mult=1, NP=30, max_iter=60, reserve_frac=0.10),
    dict(label='20 unit', mult=2, NP=30, max_iter=150, reserve_frac=0.10),
    dict(label='40 unit', mult=4, NP=30, max_iter=120, reserve_frac=0.10),
    dict(label='80 unit', mult=8, NP=25, max_iter=80, reserve_frac=0.10),
    dict(label='100 unit', mult=10, NP=25, max_iter=60, reserve_frac=0.10),
]


class _Tee:
    """Write everything to the console and to the report file."""
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)

    def flush(self):
        for s in self.streams:
            s.flush()


def get_system(sysdef):
    if 'mult' in sysdef:
        return generate_multi_unit_system(base_units, base_demand, sysdef['mult'])
    return sysdef['units'], sysdef['demand']


def _run_paired_trial(units, demand, sysdef, trial):
    seed = SEED_BASE + trial
    kw = dict(NP=sysdef['NP'], max_iter=sysdef['max_iter'],
              reserve_frac=sysdef['reserve_frac'], seed=seed)
    return (trial,
            run_bgwo(units, demand, model='BGWO2', **kw),
            run_mpa(units, demand, **kw))


def _trial_signature(units, demand, sysdef, trial):
    data = json.dumps({'units': units, 'demand': demand}, sort_keys=True,
                      separators=(',', ':')).encode('utf-8')
    return {
        'system': sysdef['label'],
        'trial': trial + 1,
        'seed': SEED_BASE + trial,
        'NP': sysdef['NP'],
        'max_iter': sysdef['max_iter'],
        'reserve_frac': sysdef['reserve_frac'],
        'data_sha256': hashlib.sha256(data).hexdigest(),
    }


def load_checkpoint():
    """Load completed paired trials; malformed/incomplete lines are ignored."""
    records = {}
    if not os.path.exists(CHECKPOINT_PATH):
        return records
    with open(CHECKPOINT_PATH, 'r', encoding='utf-8') as source:
        for line in source:
            try:
                record = json.loads(line)
                signature = record['signature']
                key = (signature['system'], int(signature['trial']) - 1)
                records[key] = record
            except (ValueError, KeyError, TypeError):
                continue
    return records


def _pack_result(result):
    return {
        'best_cost': float(result['best_cost']),
        'elapsed_s': float(result['elapsed_s']),
        'convergence': [float(value) for value in result['convergence']],
    }


def _unpack_result(model, packed):
    return {
        'model': model,
        'best_cost': packed['best_cost'],
        'elapsed_s': packed['elapsed_s'],
        'convergence': packed['convergence'],
    }


def _append_checkpoint(record):
    with open(CHECKPOINT_PATH, 'a', encoding='utf-8') as output:
        output.write(json.dumps(record, separators=(',', ':'), allow_nan=False) + '\n')
        output.flush()
        os.fsync(output.fileno())


def run_system(sysdef, checkpoint):
    """Run missing BGWO2/MPA seed pairs, checkpointing each completed pair."""
    units, demand = get_system(sysdef)
    bgwo_results = [None] * N_TRIALS
    mpa_results = [None] * N_TRIALS
    pending = []
    for trial in range(N_TRIALS):
        record = checkpoint.get((sysdef['label'], trial))
        expected = _trial_signature(units, demand, sysdef, trial)
        if (record is not None and record.get('signature') == expected and
                len(record.get('BGWO2', {}).get('convergence', [])) == sysdef['max_iter'] + 1 and
                len(record.get('MPA', {}).get('convergence', [])) == sysdef['max_iter'] + 1):
            bgwo_results[trial] = _unpack_result('BGWO2', record['BGWO2'])
            mpa_results[trial] = _unpack_result('MPA', record['MPA'])
        else:
            pending.append(trial)

    if N_TRIALS - len(pending):
        print(f"  Resuming {N_TRIALS - len(pending)} saved trial(s); "
              f"{len(pending)} paired trial(s) remain.")

    max_workers = min(N_TRIALS, 4, os.cpu_count() or 1)
    if pending:
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            futures = {pool.submit(_run_paired_trial, units, demand, sysdef, trial): trial
                       for trial in pending}
            for future in as_completed(futures):
                trial, bgwo_result, mpa_result = future.result()
                bgwo_results[trial] = bgwo_result
                mpa_results[trial] = mpa_result
                record = {
                    'signature': _trial_signature(units, demand, sysdef, trial),
                    'BGWO2': _pack_result(bgwo_result),
                    'MPA': _pack_result(mpa_result),
                }
                _append_checkpoint(record)
                checkpoint[(sysdef['label'], trial)] = record
                print(f"  trial {trial+1:2d}/{N_TRIALS}  BGWO2=${bgwo_result['best_cost']:,.2f}  "
                      f"MPA=${mpa_result['best_cost']:,.2f}")

    if any(result is None for result in bgwo_results + mpa_results):
        raise RuntimeError(f"Incomplete paired results for {sysdef['label']}.")
    runs = {'BGWO2': bgwo_results, 'MPA': mpa_results}
    return runs


# ---------------- statistics ----------------
def run_tests(a, b):
    """Paired-seed tests: a = MPA costs and b = BGWO2 costs."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    differences = a - b
    n = len(differences)
    tests = []

    t_stat, t_p = stats.ttest_rel(a, b)
    tests.append(("Paired t-test (mean difference)", float(t_stat), float(t_p)))

    pair_sum = a + b
    pair_difference = a - b
    if n < 3 or np.var(pair_sum, ddof=1) == 0 or np.var(pair_difference, ddof=1) == 0:
        f_stat, f_p = float('nan'), float('nan')
    else:
        correlation = float(np.corrcoef(pair_sum, pair_difference)[0, 1])
        if not np.isfinite(correlation):
            f_stat, f_p = float('nan'), float('nan')
        elif abs(correlation) >= 1:
            f_stat, f_p = float('inf'), 0.0
        else:
            t_stat = correlation * math.sqrt((n - 2) / (1 - correlation ** 2))
            f_stat = t_stat ** 2
            f_p = float(stats.f.sf(f_stat, 1, n - 2))
    tests.append(("Pitman-Morgan paired F-test", float(f_stat), float(f_p)))

    if not np.any(differences):
        w_stat, w_p = 0.0, 1.0
    else:
        try:
            w_stat, w_p = stats.wilcoxon(differences, alternative='two-sided')
            w_stat, w_p = float(w_stat), float(w_p)
        except ValueError:
            w_stat, w_p = float('nan'), float('nan')
    tests.append(("Wilcoxon signed-rank", w_stat, w_p))

    non_ties = differences != 0
    wins = int(np.count_nonzero(differences[non_ties] > 0))
    losses = int(np.count_nonzero(differences[non_ties] < 0))
    sign_p = (float(stats.binomtest(wins, wins + losses, 0.5).pvalue)
              if wins + losses else float('nan'))
    tests.append(("Exact sign test", float(wins), sign_p))

    threshold = min(a.min(), b.min()) * (1 + NEAR_BEST_TOL)
    mpa_hit = a <= threshold
    bgwo_hit = b <= threshold
    mpa_only = int(np.count_nonzero(mpa_hit & ~bgwo_hit))
    bgwo_only = int(np.count_nonzero(bgwo_hit & ~mpa_hit))
    discordant = mpa_only + bgwo_only
    if discordant:
        chi2 = max(0, abs(mpa_only - bgwo_only) - 1) ** 2 / discordant
        chi_p = float(stats.chi2.sf(chi2, 1))
    else:
        chi2, chi_p = float('nan'), float('nan')
    tests.append(("McNemar chi-square (near-best)", float(chi2), chi_p))
    return tests


def mean_diff_ci(a, b, cl):
    """Paired t confidence interval for mean(MPA - BGWO2)."""
    differences = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    n = len(differences)
    diff = float(differences.mean())
    se = float(stats.sem(differences))
    if se == 0:
        return diff, diff
    tc = stats.t.ppf(1 - (1 - cl) / 2, n - 1)
    return diff - tc * se, diff + tc * se


def sig_label(p, cl):
    if not np.isfinite(p):
        return "undefined"
    return "SIG" if p < (1 - cl) else "not sig"


# ---------------- per-system report ----------------
def report_system(label, N, H, runs):
    cost = {k: np.array([r['best_cost'] for r in v]) for k, v in runs.items()}
    print("\n" + "=" * 100)
    print(f"{label.upper()} SYSTEM  ({N} units, {H} hours, {N_TRIALS} trials)")
    print("=" * 100)
    print(f"{'Method':<10}{'Best($)':>16}{'Mean($)':>16}{'Worst($)':>16}{'Std(%)':>10}{'Avg time(s)':>13}")
    for k in ['BGWO2', 'MPA']:
        c = cost[k]
        m = c.mean()
        std_pct = c.std(ddof=1) / m * 100 if m and len(c) > 1 else 0.0
        t_avg = np.mean([r['elapsed_s'] for r in runs[k]])
        print(f"{k:<10}{c.min():>16,.2f}{m:>16,.2f}{c.max():>16,.2f}{std_pct:>10.4f}{t_avg:>13.2f}")

    print("\nPer-trial best costs ($):")
    print(f"{'Trial':>5}{'Seed':>7}{'BGWO2':>16}{'MPA':>16}")
    for trial, (bgwo_result, mpa_result) in enumerate(zip(runs['BGWO2'], runs['MPA']), start=1):
        print(f"{trial:>5}{SEED_BASE + trial - 1:>7}"
              f"{bgwo_result['best_cost']:>16,.2f}{mpa_result['best_cost']:>16,.2f}")

    a, b = cost['MPA'], cost['BGWO2']
    tests = run_tests(a, b)
    print("\nStatistical tests: MPA vs BGWO2 (per-trial best cost)")
    for name, stat, p in tests:
        stat_text = f"{stat:.4f}" if np.isfinite(stat) else "undefined"
        p_text = f"{p:.4g}" if np.isfinite(p) else "undefined"
        print(f"  {name:<34} statistic = {stat_text:>12}   p = {p_text}")
        print("      " + "   ".join(f"{int(round(cl*100))}%: {sig_label(p, cl)}" for cl in CONF_LEVELS))

    print("\nConfidence intervals for mean difference (MPA - BGWO2), $:")
    for cl in CONF_LEVELS:
        lo, hi = mean_diff_ci(a, b, cl)
        verdict = "excludes 0" if (lo > 0 or hi < 0) else "contains 0"
        print(f"  {int(round(cl*100))}% CI: [{lo:>14,.2f}, {hi:>14,.2f}]  -> {verdict}")

    t_p = tests[0][2]
    mean_diff = float(a.mean() - b.mean())
    if np.isfinite(t_p) and t_p < 0.05 and mean_diff != 0:
        winner = "MPA" if mean_diff < 0 else "BGWO2"
        verdict = f"{winner} has significantly lower mean cost (95% level)"
    else:
        if np.isclose(mean_diff, 0):
            verdict = "no observed mean difference between MPA and BGWO2"
        else:
            winner = "MPA" if mean_diff < 0 else "BGWO2"
            verdict = f"no significant mean difference at 95%; {winner} has the lower mean"
    print(f"\nVerdict: {verdict}")
    print(f"Lowest best cost found: MPA ${a.min():,.2f} | BGWO2 ${b.min():,.2f}")

    return {'label': label, 'mpa_best': a.min(), 'b2_best': b.min(),
            'mpa_mean': a.mean(), 'b2_mean': b.mean(), 'tests': tests,
            'mpa_lower_mean': a.mean() < b.mean(), 'sig95': t_p < 0.05}


# ---------------- overall comparison ----------------
def overall_comparison(summaries):
    print("\n" + "=" * 100)
    print("OVERALL COMPARISON: MPA vs BGWO2 (all systems)")
    print("=" * 100)
    print(f"{'System':<10}{'MPA best($)':>16}{'BGWO2 best($)':>16}{'MPA mean($)':>16}"
          f"{'BGWO2 mean($)':>16}{'Diff(%)':>10}{'Lower mean':>13}")
    for s in summaries:
        diff_pct = (s['mpa_mean'] - s['b2_mean']) / s['b2_mean'] * 100
        lower = 'MPA' if s['mpa_lower_mean'] else 'BGWO2'
        print(f"{s['label']:<10}{s['mpa_best']:>16,.2f}{s['b2_best']:>16,.2f}"
              f"{s['mpa_mean']:>16,.2f}{s['b2_mean']:>16,.2f}{diff_pct:>10.3f}{lower:>13}")

    n = len(summaries)
    n_mpa = sum(s['mpa_lower_mean'] for s in summaries)
    print(f"\nLower mean cost: MPA in {n_mpa} of {n} systems, BGWO2 in {n - n_mpa} of {n}.")
    print("\nSystems where the paired t-test is significant (MPA vs BGWO2), by confidence level:")
    for cl in CONF_LEVELS:
        cnt = sum(1 for s in summaries if s['tests'][0][2] < (1 - cl))
        print(f"  {int(round(cl*100))}% : {cnt} of {n} systems")
    print("\nNote: the result above is whatever the data showed. If BGWO2 does not")
    print("lower the mean cost on a given system, that is reported as is.")


# ---------------- convergence plot ----------------
def make_plot(plot_data):
    n = len(plot_data)
    ncols = 3
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 4.5 * nrows))
    axes = np.array(axes).reshape(-1)
    for ax, (sysdef, runs) in zip(axes, plot_data):
        r2 = runs['BGWO2'][0]['convergence']
        rm = runs['MPA'][0]['convergence']
        it = range(len(rm))
        ax.plot(it, r2, '-', color='tab:blue', lw=1.5, label='BGWO2')
        ax.plot(it, rm, '-.', color='tab:green', lw=1.5, label='MPA')
        ax.set_title(f"{sysdef['label']} system")
        ax.set_xlabel('Iteration')
        ax.set_ylabel('Total cost ($)')
        ax.grid(alpha=0.3)
        ax.legend()
    for ax in axes[n:]:
        ax.axis('off')
    fig.suptitle('Convergence: MPA vs BGWO2 (trial 1)', y=1.0)
    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"\nSaved {PLOT_PATH}")


def save_iteration_data(plot_data):
    """Write best-so-far costs for every iteration and trial to a CSV."""
    with open(ITERATION_PATH, 'w', newline='', encoding='utf-8') as output:
        writer = csv.writer(output)
        writer.writerow(['system', 'trial', 'algorithm', 'iteration', 'best_cost'])
        for sysdef, runs in plot_data:
            for algorithm, trials in runs.items():
                for trial, result in enumerate(trials, start=1):
                    for iteration, cost in enumerate(result['convergence']):
                        writer.writerow([sysdef['label'], trial, algorithm,
                                         iteration, f"{cost:.8f}"])
    print(f"Saved per-iteration results to {ITERATION_PATH}")


# ---------------- main ----------------
def _run():
    print("=" * 100)
    print("MARINE PREDATORS ALGORITHM (MPA) vs BGWO2")
    print("Unit commitment: 4 / 10 / 20 / 40 / 80 / 100 unit systems")
    print("=" * 100)
    checkpoint = load_checkpoint()
    summaries, plot_data = [], []
    for sysdef in SYSTEMS:
        units, demand = get_system(sysdef)
        label = sysdef['label']
        print("\n" + "=" * 100)
        print(f"RUNNING {label.upper()} SYSTEM")
        print("=" * 100)
        runs = run_system(sysdef, checkpoint)
        summaries.append(report_system(label, len(units), len(demand), runs))
        plot_data.append((sysdef, runs))
        save_iteration_data(plot_data)
    save_iteration_data(plot_data)
    make_plot(plot_data)
    overall_comparison(summaries)


def main():
    report_file = open(REPORT_PATH, 'w', buffering=1)
    real_stdout = sys.stdout
    sys.stdout = _Tee(real_stdout, report_file)
    try:
        _run()
    finally:
        sys.stdout = real_stdout
        report_file.close()
        print(f"Full report saved to {REPORT_PATH}")


if __name__ == "__main__":
    main()