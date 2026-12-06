"""
BGWO Unit Commitment demo across SIX test systems: 4, 10, 20, 40, 80 and
100 units.

  - The 4-unit / 8-hour system uses the paper's own Table 2 data verbatim
    (a distinct, non-duplicated system -- this is the system the paper
    uses in Section 5.1 / Table 4, compared there against a plain "BGWO"
    figure rather than a separate BGWO1/BGWO2 split).
  - The 10/20/40/80/100-unit systems are all generated the same way the
    paper builds them (Section 5, Table 5): by replicating the base
    10-unit / 24-hour system (Kazarlis et al., 1996) and scaling demand
    by the same multiplier. This grows the combinatorial commitment
    search space while keeping the underlying per-unit economics
    identical to the paper's own 10 -> 100 unit comparison (Table 5,
    Fig. 8). 10 units = multiplier 1 (the base system itself).

Every run of this script:
  1. Recomputes everything from scratch (no cached/copied numbers) --
     unit tables, demand tables, a fully-traced single detailed run
     (Lambda-Iteration bisection, wolf repair, alpha/beta/delta
     checkpoints) and multi-trial Best/Mean/Worst/Std statistics, for
     BOTH BGWO1 and BGWO2, for ALL SIX systems.
  2. Writes a brand-new report file (REPORT_PATH, opened in 'w' mode, so
     it is fully regenerated -- never appended to a stale file).
  3. Unconditionally regenerates and saves the convergence plot
     (PLOT_PATH) at the very end of the run, every single time.

No optimization logic was changed to build this: every extra line
printed comes from purely additive, opt-in verbosity in bgwo_uc.py
(report_level, run_multi_trial, print_unit_table, print_demand_table,
print_final_schedule_report, print_summary_table). The actual BGWO1/
BGWO2 update equations, the repair heuristics, and the Lambda-Iteration
dispatch are identical to the non-verbose code path.

Paper's own reference best-costs, for comparison:
    4  units (Table 4)  : BGWO      = $73,933.1
    10 units (Table 5)  : BGWO1 = $563,976.64, BGWO2 = $563,937.31
    20 units (Table 5)  : BGWO1 = $1,125,546.4, BGWO2 = $1,123,297.0
    40 units (Table 5)  : BGWO1 = $2,252,475.1, BGWO2 = $2,244,701.0
    80 units (Table 5)  : BGWO1 = $4,495,173.4, BGWO2 = $4,483,381.1
    100 units (Table 5) : BGWO1 = $5,628,975.0, BGWO2 = $5,604,145.9
"""
import sys
import numpy as np
import matplotlib.pyplot as plt
from bgwo_uc import (
    run_bgwo, run_multi_trial, generate_multi_unit_system,
    print_unit_table, print_demand_table, print_run_settings,
    print_final_schedule_report, print_summary_table,
)

# ---------------- base 10-unit / 24-hour system (Kazarlis benchmark) --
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

# ---------------- 4-unit / 8-hour system (paper's own Table 2 / 3) ----
four_unit_units = [
    dict(name='U1', Pmax=300, Pmin=75, a=648.74, b=16.83, c=0.0021,  TMD=5, TMU=4, SUhot=500, SUcold=1100,  Cs=5, init=8),
    dict(name='U2', Pmax=250, Pmin=60, a=585.62, b=16.95, c=0.0042,  TMD=5, TMU=3, SUhot=170, SUcold=400,   Cs=5, init=8),
    dict(name='U3', Pmax=80,  Pmin=25, a=213.00, b=20.74, c=0.0018,  TMD=4, TMU=2, SUhot=150, SUcold=350,   Cs=4, init=-5),
    dict(name='U4', Pmax=60,  Pmin=20, a=252.00, b=23.60, c=0.0034,  TMD=1, TMU=1, SUhot=0,   SUcold=0.02,  Cs=0, init=-6),
]
four_unit_demand = [450, 530, 600, 540, 400, 280, 290, 500]

SEED = 7
N_TRIALS = 2                             # cf. paper's 30 trials -- reduced to keep runtime practical
REPORT_PATH = 'bgwo_full_report.txt'
PLOT_PATH = 'convergence_all_systems.png'

# Each system defines: label, NP, max_iter, reserve_frac, and how to build
# (units, demand) -- either 'mult' (replicate the 10-unit base) or a fixed
# 'units'/'demand' pair (the 4-unit system).
SYSTEMS = [
    dict(label='4 unit', units=four_unit_units, demand=four_unit_demand,
         NP=20, max_iter=60, reserve_frac=0.0,
         paper_reference={'BGWO (paper Table 4)':
                           {'best': 73_933.1, 'mean': 73_933.1, 'worst': 73_933.1, 'std_pct': 0.0}}),
    dict(label='10 unit', mult=1, NP=30, max_iter=60, reserve_frac=0.10,
         paper_bgwo1=563_976.64, paper_bgwo2=563_937.31),
    dict(label='20 unit', mult=2, NP=30, max_iter=150, reserve_frac=0.10,
         paper_bgwo1=1_125_546.4, paper_bgwo2=1_123_297.0),
    dict(label='40 unit', mult=4, NP=30, max_iter=120, reserve_frac=0.10,
         paper_bgwo1=2_252_475.1, paper_bgwo2=2_244_701.0),
    dict(label='80 unit', mult=8, NP=25, max_iter=80, reserve_frac=0.10,
         paper_bgwo1=4_495_173.4, paper_bgwo2=4_483_381.1),
    dict(label='100 unit', mult=10, NP=25, max_iter=60, reserve_frac=0.10,
         paper_bgwo1=5_628_975.0, paper_bgwo2=5_604_145.9),
]


class _Tee:
    """Duplicate everything written to stdout into the report file as
    well, so the console output and REPORT_PATH always match exactly."""
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)

    def flush(self):
        for s in self.streams:
            s.flush()


def _get_system_data(sysdef):
    if 'mult' in sysdef:
        return generate_multi_unit_system(base_units, base_demand, sysdef['mult'])
    return sysdef['units'], sysdef['demand']


def main():
    # Opened in 'w' (truncate) mode -- every run starts a brand-new report,
    # never appends to a previous one.
    report_file = open(REPORT_PATH, 'w')
    real_stdout = sys.stdout
    sys.stdout = _Tee(real_stdout, report_file)
    try:
        _run()
    finally:
        sys.stdout = real_stdout
        report_file.close()
        print(f"\nFull report saved to {REPORT_PATH}")
        print(f"Convergence plot saved to {PLOT_PATH}")


def _run():
    print("=" * 100)
    print("BGWO FOR UNIT COMMITMENT -- 4 / 10 / 20 / 40 / 80 / 100 UNIT SYSTEMS")
    print("Paper: Panwar et al., 'Binary Grey Wolf Optimizer for large scale unit")
    print("commitment problem', Swarm and Evolutionary Computation 38 (2018) 251-266.")
    print("=" * 100)

    plot_results = []   # (sysdef, r1_detailed, r2_detailed) for the convergence plot

    for sysdef in SYSTEMS:
        units, demand = _get_system_data(sysdef)
        reserve_frac = sysdef['reserve_frac']
        sys_name = f"{sysdef['label']} system"
        if 'mult' in sysdef:
            sys_name += f" (replicated {sysdef['mult']}x from the 10-unit base)"
        else:
            sys_name += " (paper Table 2/3, 8-hour horizon)"

        print("\n" + "=" * 100)
        print(f"TEST SYSTEM: {sysdef['label'].upper()}, {len(demand)}-HOUR")
        print("=" * 100)

        print_unit_table(units, system_name=sys_name)
        print_demand_table(demand, reserve_frac=reserve_frac, system_name=sys_name)
        print_run_settings(NP=sysdef['NP'], max_iter=sysdef['max_iter'], n_trials=N_TRIALS)

        model_stats = {}
        detailed = {}

        for model in ['BGWO1', 'BGWO2']:
            print("\n" + "=" * 100)
            print(f"{sysdef['label'].upper()} SYSTEM -- {model} SECTION")
            print("=" * 100)

            # ---- single detailed run (full checkpoint trace) ----
            print("\n" + "=" * 100)
            print(f" RUNNING {model} (single detailed run)")
            print("=" * 100)
            r = run_bgwo(units, demand, model=model, NP=sysdef['NP'], max_iter=sysdef['max_iter'],
                         reserve_frac=reserve_frac, seed=SEED, verbose=True, report_level=2,
                         system_name=sys_name, trace_hours=2)
            detailed[model] = r

            if 'paper_reference' in sysdef:
                paper_ref = {name: v['best'] for name, v in sysdef['paper_reference'].items()}
            else:
                key = 'paper_bgwo1' if model == 'BGWO1' else 'paper_bgwo2'
                paper_ref = {f'{model} (paper Table 5)': sysdef[key]}
            print_final_schedule_report(r['best_commit'], units, demand, model,
                                         elapsed_s=r['elapsed_s'], paper_reference=paper_ref)

            # ---- multi-trial statistics ----
            stats = run_multi_trial(units, demand, model=model, NP=sysdef['NP'],
                                     max_iter=sysdef['max_iter'], reserve_frac=reserve_frac,
                                     n_trials=N_TRIALS, seed_base=100, verbose=True,
                                     system_name=sys_name)
            model_stats[model] = stats

        if 'paper_reference' in sysdef:
            paper_reference = sysdef['paper_reference']
        else:
            paper_reference = {
                'BGWO1 (paper)': {'best': sysdef['paper_bgwo1'], 'mean': sysdef['paper_bgwo1'],
                                   'worst': sysdef['paper_bgwo1'], 'std_pct': 0.0},
                'BGWO2 (paper)': {'best': sysdef['paper_bgwo2'], 'mean': sysdef['paper_bgwo2'],
                                   'worst': sysdef['paper_bgwo2'], 'std_pct': 0.0},
            }
        print_summary_table(model_stats, paper_reference=paper_reference)

        plot_results.append((sysdef, detailed['BGWO1'], detailed['BGWO2']))

    # ---------------- Convergence subplots (Fig. 8 style), 2x3 grid ----
    # Always regenerated and saved at the end of every run.
    n = len(plot_results)
    ncols = 3
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 4.5 * nrows))
    axes = np.array(axes).reshape(-1)

    for ax, (sysdef, r1, r2) in zip(axes, plot_results):
        iters = range(0, sysdef['max_iter'] + 1)
        ax.plot(iters, r1['convergence'], linestyle='--', color='tab:orange',
                 linewidth=1.5, label='BGWO1 (crossover)')
        ax.plot(iters, r2['convergence'], linestyle='-', color='tab:blue',
                 linewidth=1.5, label='BGWO2 (direct sigmoid)')
        ax.set_title(f"{sysdef['label']} system")
        ax.set_xlabel('Iteration')
        ax.set_ylabel('Total cost ($)')
        ax.grid(alpha=0.3)
        ax.legend()

    for ax in axes[n:]:
        ax.axis('off')

    fig.suptitle('Convergence characteristics - 4 / 10 / 20 / 40 / 80 / 100 unit UC systems', y=1.0)
    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"\nSaved {PLOT_PATH}")

    # ---------------- Overall summary table across all systems -------------
    print("\n" + "=" * 100)
    print("OVERALL SUMMARY (all systems)")
    print("=" * 100)
    print(f"{'System':<10}{'BGWO1 best':>16}{'BGWO2 best':>16}{'Paper BGWO2':>16}")
    print("-" * 58)
    for sysdef, r1, r2 in plot_results:
        if 'paper_reference' in sysdef:
            paper_val = list(sysdef['paper_reference'].values())[0]['best']
        else:
            paper_val = sysdef['paper_bgwo2']
        print(f"{sysdef['label']:<10}{r1['best_cost']:>16,.1f}{r2['best_cost']:>16,.1f}{paper_val:>16,.1f}")


if __name__ == "__main__":
    main()
