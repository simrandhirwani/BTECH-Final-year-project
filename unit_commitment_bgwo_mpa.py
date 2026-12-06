#!/usr/bin/env python3
"""
unit_commitment_bgwo_mpa.py 
==============================================================================
Binary Grey Wolf Optimizer (BGWO1 / BGWO2) for the Unit Commitment problem, compared with the
Marine Predators Algorithm (MPA) on 4/10/20/40/80/100-unit systems.

Reference implementation: Panwar et al., "Binary Grey Wolf Optimizer for large scale unit commitment
problem", Swarm and Evolutionary Computation 38 (2018) 251-266.   MPA: Faramarzi et al. (2020).

Layout of this file
  PART 1  BGWO optimizer, constraint-aware repair, Lambda-Iteration dispatch, fast cost evaluation
          (the legacy repair/evaluate are kept as *_legacy only for reference; they are NOT used)
  PART 2  MPA optimizer (same fitness + same repair chain as BGWO, so both solve the same problem)
  PART 3  Test-system data (4-unit paper system, 10-unit Kazarlis base, replicated to 20/40/80/100)
  PART 4  Experiment runner, statistics (5 tests x 5 confidence levels), CSV export, convergence figure

Usage
  python unit_commitment_bgwo_mpa.py all --trials 20 --out results     # run + reports
  python unit_commitment_bgwo_mpa.py run --trials 20 --out results     # resumable (results.jsonl)
  python unit_commitment_bgwo_mpa.py report --trials 20 --out results  # rebuild CSVs only
  python unit_commitment_bgwo_mpa.py demo --system "10 unit" --iters 30 --every 5   # LIVE demo for viva
Requires: numpy, scipy, pandas, matplotlib.
"""
# ============================================================================
# PART 1 -- BGWO
# ============================================================================
import numpy as np


# ----------------------------------------------------------------------
# 1. Lambda-Iteration Economic Load Dispatch  (Section 2.1.1 / eq. 1)
# ----------------------------------------------------------------------
def economic_dispatch(committed_units, Pd, tol=1e-3, max_iter=60, trace=False, trace_indices=None):
    """
    Solve min sum_i (a_i + b_i*P_i + c_i*P_i^2)  s.t.  sum_i P_i = Pd,
    Pmin_i <= P_i <= Pmax_i,  using bisection on the incremental (lambda)
    cost -- the classical Lambda-Iteration technique used in the paper.
    Vectorized with NumPy so large (60-100 unit) systems stay fast.

    trace : if True, print every bisection step (lambda, sum(P), target,
            diff) plus the final converged lambda*, dispatch and fuel
            cost -- purely diagnostic printing, does not change the
            computation at all.
    trace_indices : optional list of unit indices, only used to label the
            printed "committed units=[...]" line.

    Returns (P_list, fuel_cost, feasible_bool)
    """
    if Pd <= 0 or not committed_units:
        return [], 0.0, (Pd <= 0)

    a = np.fromiter((u['a'] for u in committed_units), dtype=float, count=len(committed_units))
    b = np.fromiter((u['b'] for u in committed_units), dtype=float, count=len(committed_units))
    c = np.fromiter((u['c'] for u in committed_units), dtype=float, count=len(committed_units))
    Pmin = np.fromiter((u['Pmin'] for u in committed_units), dtype=float, count=len(committed_units))
    Pmax = np.fromiter((u['Pmax'] for u in committed_units), dtype=float, count=len(committed_units))

    Pmin_sum = Pmin.sum()
    Pmax_sum = Pmax.sum()
    if Pd < Pmin_sum - 1e-6 or Pd > Pmax_sum + 1e-6:
        if trace:
            print(f"    [Lambda-Iteration] INFEASIBLE: demand={Pd:.2f} MW outside "
                  f"[{Pmin_sum:.2f}, {Pmax_sum:.2f}] MW committed capacity range")
        return [], 0.0, False

    lam_lo = b.min() - 5.0                       
    lam_hi = (b + 2 * c * Pmax).max() + 5.0

    if trace:
        label = trace_indices if trace_indices is not None else list(range(len(committed_units)))
        print(f"    [Lambda-Iteration] committed units={label}, demand={Pd:.2f} MW, "
              f"search lambda in [{lam_lo:.3f}, {lam_hi:.3f}]")

    P = None
    for it in range(max_iter):
        lam = 0.5 * (lam_lo + lam_hi)
        P = np.clip((lam - b) / (2.0 * c), Pmin, Pmax)
        total = P.sum()
        if trace and it < 8:
            print(f"      iter {it+1:2d}: lambda={lam:9.4f}  sum(P)={total:9.3f}  "
                  f"target={Pd:9.3f}  diff={total - Pd:9.4f}")
        if abs(total - Pd) < tol:
            break
        if total < Pd:
            lam_lo = lam
        else:
            lam_hi = lam

    fuel_cost = float(np.sum(a + b * P + c * P ** 2))
    if trace:
        print(f"    [Lambda-Iteration] CONVERGED: lambda*={lam:.4f}, "
              f"dispatch={np.round(P, 2)}, fuel cost=${fuel_cost:,.2f}")
    return P.tolist(), fuel_cost, True


# ----------------------------------------------------------------------
# 2. Constraint repair heuristics  (Fig. 4, Fig. 5, Fig. 6)
# ----------------------------------------------------------------------
def repair_updown(commit, units):
    """Minimum up/down time repair (Fig. 4 logic)."""
    N, H = commit.shape
    commit = commit.copy()
    for i, u in enumerate(units):
        if u['init'] > 0:
            state, dur = 1, u['init']
        else:
            state, dur = 0, -u['init']
        for h in range(H):
            desired = int(commit[i, h])
            if desired != state:
                if state == 1 and dur < u['TMU']:
                    commit[i, h] = 1          # too early to shut down
                elif state == 0 and dur < u['TMD']:
                    commit[i, h] = 0          # too early to start up
                else:
                    state = desired
                    dur = 0
            dur += 1
    return commit


def repair_reserve(commit, units, demand, reserve_frac=0.0):
    """
    Load balance + spinning reserve repair (Fig. 5): if the committed
    capacity is insufficient, additional units are switched ON, largest
    Pmax first, until  sum(Pmax_committed) >= Pd + reserve.
    """
    N, H = commit.shape
    commit = commit.copy()
    order = sorted(range(N), key=lambda i: -units[i]['Pmax'])
    for h in range(H):
        need = demand[h] * (1.0 + reserve_frac)
        cap = sum(units[i]['Pmax'] for i in range(N) if commit[i, h] == 1)
        for i in order:
            if cap >= need:
                break
            if commit[i, h] == 0:
                commit[i, h] = 1
                cap += units[i]['Pmax']
    return commit


def repair_decommit_excess(commit, units, demand, reserve_frac=0.0):
    """
    De-commitment of excess reserve (Fig. 6): if a committed unit is not
    needed to satisfy demand+reserve, and shutting it down does not
    violate minimum-up-time (approximated: only units already committed
    for a while are considered), it is switched OFF -- smallest units
    first, to avoid unnecessarily costly commitments.
    """
    N, H = commit.shape
    commit = commit.copy()
    order = sorted(range(N), key=lambda i: units[i]['Pmax'])  # smallest first
    for h in range(H):
        need = demand[h] * (1.0 + reserve_frac)
        for i in order:
            if commit[i, h] == 1:
                cap_without = sum(units[k]['Pmax'] for k in range(N)
                                   if commit[k, h] == 1 and k != i)
                if cap_without >= need:
                    commit[i, h] = 0
    return commit


def repair_all_legacy(commit, units, demand, reserve_frac=0.0):
    """
    Ordered repair chain (Fig. 4 -> Fig. 5 -> Fig. 6):
      1) fix minimum up/down time violations on the raw bits
      2) commit extra units where capacity is short of demand+reserve
      3) de-commit unnecessary excess-reserve capacity
      4) FINAL load/reserve safety net -- feasibility (meeting demand)
         is guaranteed last, since an infeasible hour is far more
         costly (and physically meaningless) than a minor up/down-time
         approximation on a unit that was just forced back on.
    """
    commit = np.round(commit).astype(int)
    commit = repair_updown(commit, units)
    commit = repair_reserve(commit, units, demand, reserve_frac)
    commit = repair_decommit_excess(commit, units, demand, reserve_frac)
    commit = repair_reserve(commit, units, demand, reserve_frac)  # safety net
    return commit


# ----------------------------------------------------------------------
# 3. Fitness / total-cost evaluation  (eq. 2, eq. 3)
# ----------------------------------------------------------------------
BIG_PENALTY = 1e7


def evaluate_legacy(commit, units, demand, trace_hours=0):
    """
    Total operating cost (fuel + start-up) of a full commitment matrix.

    trace_hours : if > 0, print the Lambda-Iteration bisection detail for
        the first `trace_hours` hours (purely diagnostic; the returned
        cost is identical whether or not tracing is on).
    """
    N, H = commit.shape
    state = np.zeros(N, dtype=int)
    dur = np.zeros(N, dtype=int)
    for i, u in enumerate(units):
        if u['init'] > 0:
            state[i], dur[i] = 1, u['init']
        else:
            state[i], dur[i] = 0, -u['init']

    total_cost = 0.0
    for h in range(H):
        idx_on = [i for i in range(N) if commit[i, h] == 1]
        cu = [units[i] for i in idx_on]
        do_trace = trace_hours > 0 and h < trace_hours
        _, fuel_cost, feasible = economic_dispatch(cu, demand[h], trace=do_trace, trace_indices=idx_on)
        total_cost += fuel_cost if feasible else BIG_PENALTY

        for i in range(N):
            new_state = int(commit[i, h])
            if new_state == 1 and state[i] == 0:      # start-up event
                u = units[i]
                if dur[i] >= u['TMD'] + u['Cs']:
                    total_cost += u['SUcold']
                else:
                    total_cost += u['SUhot']
            if new_state != state[i]:
                state[i] = new_state
                dur[i] = 1
            else:
                dur[i] += 1
    return total_cost


def evaluate_breakdown(commit, units, demand):
    """
    Same computation as evaluate(), but returns a breakdown dict instead
    of a single number -- fuel cost total, start-up cost total, combined
    total, per-hour dispatch, feasibility. Used for the final report
    table; does not change how the cost is computed anywhere else.
    """
    N, H = commit.shape
    state = np.zeros(N, dtype=int)
    dur = np.zeros(N, dtype=int)
    for i, u in enumerate(units):
        if u['init'] > 0:
            state[i], dur[i] = 1, u['init']
        else:
            state[i], dur[i] = 0, -u['init']

    fuel_total = 0.0
    startup_total = 0.0
    feasible_all = True
    P_out = np.zeros((N, H))

    for h in range(H):
        idx_on = [i for i in range(N) if commit[i, h] == 1]
        cu = [units[i] for i in idx_on]
        P, fuel_cost, feasible = economic_dispatch(cu, demand[h])
        if feasible:
            fuel_total += fuel_cost
            for i, p in zip(idx_on, P):
                P_out[i, h] = p
        else:
            feasible_all = False

        for i in range(N):
            new_state = int(commit[i, h])
            if new_state == 1 and state[i] == 0:
                u = units[i]
                if dur[i] >= u['TMD'] + u['Cs']:
                    startup_total += u['SUcold']
                else:
                    startup_total += u['SUhot']
            if new_state != state[i]:
                state[i] = new_state
                dur[i] = 1
            else:
                dur[i] += 1

    return {
        'fuel_total': fuel_total,
        'startup_total': startup_total,
        'total_cost': fuel_total + startup_total,
        'dispatch': P_out,
        'feasible': feasible_all,
    }


def dispatch_schedule(commit, units, demand):
    """Return the MW output of every unit every hour for a given (feasible) commitment."""
    N, H = commit.shape
    P_out = np.zeros((N, H))
    for h in range(H):
        idx_on = [i for i in range(N) if commit[i, h] == 1]
        cu = [units[i] for i in idx_on]
        P, _, feasible = economic_dispatch(cu, demand[h])
        if feasible:
            for i, p in zip(idx_on, P):
                P_out[i, h] = p
    return P_out


def print_schedule(commit, units, demand=None, iteration=None, cost=None, show_mw=False, label=None):
    """
    Pretty-print the ON/OFF commitment schedule (and, optionally, the MW
    dispatch of every unit every hour). Used to inspect the best solution
    found at any point during the search -- e.g. called every iteration
    from run_bgwo(verbose=True) so you can watch the commitment schedule
    evolve generation by generation.

    label : optional short tag, e.g. 'ALPHA' -- when given, prints in the
            same transposed (units-as-rows, hours-as-columns) layout as
            print_raw_wolf_matrix(), headed '--- {label} wolf REPAIRED
            commitment matrix (iteration N) ---', to match the raw-wolf
            display used earlier in the report.
    """
    N, H = commit.shape
    unit_names = [u.get('name', f'U{i+1}') for i, u in enumerate(units)]

    if label is not None:
        title = f"--- {label} wolf REPAIRED commitment matrix (iteration {iteration})  (shape {N} units x {H} hours) ---"
        print(f"\n  {title}")
        print("       " + " ".join(f"h{h+1:<3}" for h in range(H)))
        for i in range(N):
            row = " ".join(f"{int(commit[i, h]):<4}" for h in range(H))
            print(f"  {unit_names[i]:<4} {row}")
        return

    title = f"Iteration {iteration}" if iteration is not None else "Commitment schedule"
    if cost is not None:
        title += f"  |  best cost so far: ${cost:,.2f}"
    print(title)
    print("-" * len(title))

    print("Hr | " + " ".join(f"{n:>5}" for n in unit_names))
    for h in range(H):
        row = " ".join(f"{int(commit[i, h]):>5}" for i in range(N))
        print(f"{h+1:2d} | {row}")

    if show_mw and demand is not None:
        P = dispatch_schedule(commit, units, demand)
        print("\nMW dispatch:")
        print("Hr | " + " ".join(f"{n:>7}" for n in unit_names) + "   | Demand")
        for h in range(H):
            row = " ".join(f"{P[i, h]:7.1f}" for i in range(N))
            print(f"{h+1:2d} | {row}   | {demand[h]:7.1f}")
    print()


def print_raw_wolf_matrix(wolf, units, wolf_num=1):
    """Print an un-repaired (raw random) commitment matrix, for illustrating
    what repair_all() starts from before any constraints are enforced."""
    N, H = wolf.shape
    title = f"Wolf #{wolf_num} initial commitment matrix Y_{wolf_num}^(k=0) (RAW, before repair)"
    print(f"\n  --- {title}  (shape {N} units x {H} hours) ---")
    unit_names = [u.get('name', f'U{i+1}') for i, u in enumerate(units)]
    print("       " + " ".join(f"h{h+1:<3}" for h in range(H)))
    for i in range(N):
        row = " ".join(f"{int(wolf[i, h]):<4}" for h in range(H))
        print(f"  {unit_names[i]:<4} {row}")


def print_repair_log(N, H):
    """Print the standard 3-step repair explanation (Fig. 4/5/6 of the paper)."""
    print(f"  [Fig.4 repair] minimum up/down time constraint enforced for all {N} units across {H} hours.")
    print("  [Fig.5 repair] reserve/load feasibility (Eq.6) enforced: committed units re-sorted by "
          "descending Pmax and extra units switched on wherever sum(Pmax of ON units) < load + spinning reserve.")
    print("  [Fig.6 repair] excess spinning reserve removed: units switched off (smallest Pmax first) "
          "wherever remaining committed capacity still covers load + reserve for the current hour AND for "
          "the mandatory minimum-down-time window that follows (look-ahead safeguard), without breaking "
          "minimum-up-time.")


def print_unit_table(units, system_name=""):
    """Print the generator/unit-data table (Pmax, Pmin, a, b, c, MUT, MDT,
    hot/cold start costs, cold-hours, initial status) plus a short note
    tying each column back to the paper's equations."""
    N = len(units)
    header = f"GENERATOR / UNIT DATA -- {system_name}  (N = {N} units)" if system_name \
        else f"GENERATOR / UNIT DATA  (N = {N} units)"
    print("=" * 100)
    print(header)
    print("=" * 100)
    print(f"{'Unit':<9}{'Pmax':>8}{'Pmin':>8}{'a($)':>10}{'b($/MWh)':>11}"
          f"{'c($/MW2h)':>11}{'MUT(h)':>8}{'MDT(h)':>8}{'HotSU($)':>10}"
          f"{'ColdSU($)':>11}{'ColdHrs':>9}{'Init':>7}")
    print("-" * 109)
    for i, u in enumerate(units):
        name = u.get('name', str(i + 1))
        print(f"{name:<9}{u['Pmax']:>8.1f}{u['Pmin']:>8.1f}{u['a']:>10.2f}{u['b']:>11.3f}"
              f"{u['c']:>11.5f}{u['TMU']:>8}{u['TMD']:>8}{u['SUhot']:>10.1f}"
              f"{u['SUcold']:>11.1f}{u['Cs']:>9}{u['init']:>7}")
    print()
    print("Why these values (as taken from the paper):")
    print(" - Pmax/Pmin bound Eq.(4): committed unit output must satisfy Pmin<=P<=Pmax.")
    print(" - a,b,c are the quadratic fuel-cost coefficients used in Eq.(1); they come")
    print("   directly from the benchmark test-system tables the paper reuses from")
    print("   literature (Table 2 for the 4-unit case; the standard 10-unit system,")
    print("   duplicated for 20/40/60/80/100-unit systems, per Section 5).")
    print(" - MUT/MDT enforce Eq.(7) so units cannot flicker on/off unrealistically")
    print("   (models thermal stress limits on a real boiler/turbine).")
    print(" - Hot/Cold start costs and cold_hours implement Eq.(2): a unit switched on")
    print("   after being off less than MDT+Tcold pays the cheaper hot-start cost;")
    print("   longer outages force an expensive cold start (boiler fully cooled).")
    print(" - initial_status models Section 2.2(F): carries the unit's on/off history")
    print("   into hour 1 so up/down-time constraints are correctly enforced from t=1.")
    print()


def print_demand_table(demand, reserve_frac=0.0, system_name=""):
    """Print the hourly load + spinning reserve table."""
    H = len(demand)
    header = f"HOURLY LOAD DEMAND & SPINNING RESERVE -- {system_name}" if system_name \
        else "HOURLY LOAD DEMAND & SPINNING RESERVE"
    print("=" * 100)
    print(header)
    print("=" * 100)
    print(f"{'Hour':<8}{'Load(MW)':>10}{'Reserve(MW)':>14}{'Load+Reserve':>15}")
    for h in range(H):
        r = demand[h] * reserve_frac
        print(f"{h+1:<8}{demand[h]:>10.1f}{r:>14.2f}{demand[h] + r:>15.2f}")
    print()
    print(f"Spinning reserve set to {reserve_frac*100:.1f}% of hourly load "
          f"(Eq. 6: sum_i(gamma_i^h * Pmax_i) > Pd^h + Rsp^h),")
    print("a standard literature setting used whenever the source paper does not")
    print("tabulate a separate reserve profile for a given test system.")
    print()


def print_run_settings(NP, max_iter, n_trials=1):
    """Print the population/iteration/trial run settings line."""
    print(f"Run settings: population={NP}, iterations={max_iter}, trials={n_trials}")
    print("(Paper's own Table 1/Fig.7 study on the 40-unit system finds cost gain")
    print("saturates around NP=30 while time keeps growing -- so NP=30 is used here;")
    print("iterations/trials are reduced from the paper's 500/30 purely to keep this")
    print("FYP demonstration's total runtime practical on ordinary hardware.)")
    print()


def print_final_schedule_report(commit, units, demand, model, elapsed_s=None, paper_reference=None):
    """
    Print the 'final result' block: best cost (+ optional paper comparison),
    the full committed schedule with per-unit MW, Load and Slack columns,
    and the fuel/start-up cost breakdown + feasibility flag.
    """
    bd = evaluate_breakdown(commit, units, demand)
    N, H = commit.shape
    unit_names = [u.get('name', f'U{i+1}') for i, u in enumerate(units)]

    print("\n--- FINAL RESULT for " + model + " ---")
    print(f"Best total cost found: ${bd['total_cost']:,.2f}")
    if paper_reference:
        ref_str = ", ".join(f"{k}=${v:,.2f}" for k, v in paper_reference.items())
        print(f"(Paper's reference: {ref_str})")

    print("\nFinal committed schedule + economic dispatch (repaired, feasible):")
    print("Hour  " + "".join(f"{n:>8}" for n in unit_names) + f"{'Load':>10}{'Slack':>10}")
    for h in range(H):
        row = "".join(f"{bd['dispatch'][i, h]:>8.1f}" for i in range(N))
        total_p = bd['dispatch'][:, h].sum()
        slack = total_p - demand[h]
        print(f"{h+1:<6}{row}{demand[h]:>10.1f}{slack:>10.2f}")

    print(f"\nFuel cost total     = ${bd['fuel_total']:,.2f}")
    print(f"Start-up cost total = ${bd['startup_total']:,.2f}")
    print(f"Feasible            = {bd['feasible']}")
    if elapsed_s is not None:
        print(f"Elapsed time        = {elapsed_s:.2f} s")
    print()


def print_summary_table(model_stats, paper_reference=None):
    """
    model_stats: dict of {model_name: {'best':.., 'mean':.., 'worst':.., 'std_pct':..}}
    paper_reference: dict of {method_name: {'best':.., 'mean':.., 'worst':.., 'std_pct':..}}
    """
    print("\n" + "=" * 100)
    print("SUMMARY TABLE (compare against paper's published results)")
    print("=" * 100)
    print(f"{'Method':<14}{'Best($)':>14}{'Mean($)':>14}{'Worst($)':>14}{'Std(%)':>10}")
    for name, s in model_stats.items():
        print(f"{name:<14}{s['best']:>14,.2f}{s['mean']:>14,.2f}{s['worst']:>14,.2f}{s['std_pct']:>10.4f}")
    if paper_reference:
        print("\nPaper's reference:")
        for name, s in paper_reference.items():
            print(f"{name:<14}{s['best']:>14,.2f}{s['mean']:>14,.2f}{s['worst']:>14,.2f}{s['std_pct']:>10.4f}")
    print()




# ----------------------------------------------------------------------
# 2b. CONSTRAINT-AWARE repair chain (replaces the legacy chain above)
# ----------------------------------------------------------------------
# The legacy chain ran the up/down repair FIRST and then switched units on
# and off for reserve with no regard to minimum up/down time, so final
# schedules violated MUT/MDT (and therefore beat the true optimum).
# This version walks forward hour by hour, tracks each unit's state and
# duration, and only ever switches a unit when its MUT/MDT allows it:
#   1) units locked ON (MUT not served) / locked OFF (MDT not served) are fixed
#   2) if capacity < load + reserve, start free-to-start units, largest Pmax first
#   3) shut down free-to-stop units not needed for reserve, smallest Pmax first,
#      but only if the capacity that stays available over the whole MDT
#      lock window still covers load + reserve (look-ahead safeguard)
import numpy as _np

_ARR_CACHE = {}


def _unit_arrays(units):
    key = id(units)
    ent = _ARR_CACHE.get(key)
    if ent is not None and ent[0] is units and ent[1] == len(units):
        return ent[2]
    arr = dict(
        a=_np.array([u['a'] for u in units], float), b=_np.array([u['b'] for u in units], float),
        c=_np.array([u['c'] for u in units], float), Pmin=_np.array([u['Pmin'] for u in units], float),
        Pmax=_np.array([u['Pmax'] for u in units], float), TMU=_np.array([u['TMU'] for u in units], int),
        TMD=_np.array([u['TMD'] for u in units], int), Cs=_np.array([u['Cs'] for u in units], int),
        SUhot=_np.array([u['SUhot'] for u in units], float), SUcold=_np.array([u['SUcold'] for u in units], float),
        init=_np.array([u['init'] for u in units], int))
    _ARR_CACHE[key] = (units, len(units), arr)
    return arr


def _init_state(A):
    state = (A['init'] > 0).astype(int)
    dur = _np.abs(A['init']).astype(int)
    return state, dur


def _shutdown_ok(i, h, H, x, state, dur, Pmax, TMD, need):
    """May unit i (currently ON, free to stop) be shut at hour h? Its MDT lock keeps it
    off for TMD[i] hours; the capacity still obtainable over that window (units that are
    ON now plus units whose own MDT will have been served) must cover load + reserve."""
    last = min(H - 1, h + int(TMD[i]) - 1)
    base = Pmax[x == 1].sum() - (Pmax[i] if x[i] == 1 else 0.0)
    off_now = (x == 0)
    off_now[i] = False
    for hp in range(h + 1, last + 1):
        k = hp - h
        offdur = _np.where(state == 1, k, dur + k)
        if base + Pmax[off_now & (offdur >= TMD)].sum() < need[hp]:
            return False
    return True


def repair_all(commit, units, demand, reserve_frac=0.0):
    A = _unit_arrays(units)
    desired = _np.round(commit).astype(int)
    N, H = desired.shape
    Pmax, TMU, TMD = A['Pmax'], A['TMU'], A['TMD']
    need = _np.asarray(demand, float) * (1.0 + reserve_frac)
    state, dur = _init_state(A)
    out = _np.zeros((N, H), dtype=int)
    order_desc = _np.argsort(-Pmax, kind='stable')
    order_asc = _np.argsort(Pmax, kind='stable')
    for h in range(H):
        on = state == 1
        must_on = on & (dur < TMU)
        must_off = (~on) & (dur < TMD)
        can_on = (~on) & (dur >= TMD)
        can_off = on & (dur >= TMU)
        x = desired[:, h].copy()
        x[must_on] = 1
        x[must_off] = 0
        # optimiser-requested shutdowns must pass the MDT look-ahead, else keep the unit ON
        for i in order_asc:
            if x[i] == 0 and can_off[i] and h < H - 1:
                if not _shutdown_ok(i, h, H, x, state, dur, Pmax, TMD, need):
                    x[i] = 1
        cap = Pmax[x == 1].sum()
        nd = need[h]
        if cap < nd:
            for i in order_desc:
                if x[i] == 0 and (can_on[i] or on[i]):   # start a free unit, or cancel a requested shutdown
                    x[i] = 1
                    cap += Pmax[i]
                    if cap >= nd:
                        break
        for i in order_asc:
            if x[i] == 1 and not must_on[i] and cap - Pmax[i] >= nd:
                if state[i] == 1 and not _shutdown_ok(i, h, H, x, state, dur, Pmax, TMD, need):
                    continue
                x[i] = 0
                cap -= Pmax[i]
        out[:, h] = x
        dur = _np.where(x == state, dur + 1, 1)
        state = x
    return out


def count_updown_violations(commit, units):
    """Number of minimum up/down time violations in a commitment matrix."""
    A = _unit_arrays(units)
    state, dur = _init_state(A)
    N, H = commit.shape
    v = 0
    for h in range(H):
        x = commit[:, h].astype(int)
        sw = x != state
        v += int(_np.sum(sw & (state == 1) & (dur < A['TMU'])))
        v += int(_np.sum(sw & (state == 0) & (dur < A['TMD'])))
        dur = _np.where(~sw, dur + 1, 1)
        state = x
    return v


def count_reserve_violations(commit, units, demand, reserve_frac=0.0):
    Pmax = _unit_arrays(units)['Pmax']
    cap = Pmax @ commit.astype(float)
    return int(_np.sum(cap < _np.asarray(demand) * (1 + reserve_frac) - 1e-9))


# ----------------------------------------------------------------------
# 3b'. Fast vectorised evaluate (same maths as evaluate_legacy: same
# Lambda-Iteration bisection, same tolerance, same start-up rule), with
# the bisection run for all hours at once.
# ----------------------------------------------------------------------
def _ed_all_hours(commit, A, demand, tol=1e-3, max_iter=60):
    on = commit.astype(bool)
    Pd = _np.asarray(demand, float)
    N, H = on.shape
    a, b, c, Pmin, Pmax = (A[k][:, None] for k in ('a', 'b', 'c', 'Pmin', 'Pmax'))
    Pmin_sum = (Pmin * on).sum(0)
    Pmax_sum = (Pmax * on).sum(0)
    feas = (Pd >= Pmin_sum - 1e-6) & (Pd <= Pmax_sum + 1e-6) & on.any(0)
    big = 1e18
    lam_lo = _np.where(on, b, big).min(0) - 5.0
    lam_hi = _np.where(on, b + 2 * c * Pmax, -big).max(0) + 5.0
    lam_lo = _np.where(feas, lam_lo, 0.0)
    lam_hi = _np.where(feas, lam_hi, 1.0)
    done = ~feas
    P = _np.zeros((N, H))
    lam = 0.5 * (lam_lo + lam_hi)
    for _ in range(max_iter):
        lam_try = 0.5 * (lam_lo + lam_hi)
        lam = _np.where(done, lam, lam_try)
        Pt = _np.where(on, _np.clip((lam - b) / (2.0 * c), Pmin, Pmax), 0.0)
        P = _np.where(done, P, Pt)
        total = P.sum(0)
        conv = _np.abs(total - Pd) < tol
        done_new = done | conv
        upd = ~done_new
        lam_lo = _np.where(upd & (total < Pd), lam, lam_lo)
        lam_hi = _np.where(upd & (total >= Pd), lam, lam_hi)
        done = done_new
        if done.all():
            break
    fuel = _np.where(on, a + b * P + c * P * P, 0.0).sum(0)
    return P, fuel, feas


def _startup_cost(commit, A):
    state, dur = _init_state(A)
    N, H = commit.shape
    total = 0.0
    TMD, Cs, SUc, SUh = A['TMD'], A['Cs'], A['SUcold'], A['SUhot']
    for h in range(H):
        x = commit[:, h].astype(int)
        su = (x == 1) & (state == 0)
        cold = su & (dur >= TMD + Cs)
        total += SUc[cold].sum() + SUh[su & ~cold].sum()
        same = x == state
        dur = _np.where(same, dur + 1, 1)
        state = x
    return total


def evaluate(commit, units, demand, trace_hours=0):
    if trace_hours > 0:
        return evaluate_legacy(commit, units, demand, trace_hours)
    A = _unit_arrays(units)
    _, fuel, feas = _ed_all_hours(commit, A, demand)
    total = float(_np.where(feas, fuel, BIG_PENALTY).sum())
    return total + float(_startup_cost(commit, A))


# ----------------------------------------------------------------------
# 3b. Large-scale test-system generator (paper Section 5 / Table 5)
# ----------------------------------------------------------------------
def generate_multi_unit_system(base_units, base_demand, multiplier):
    """
    Build the 20/40/60/80/100-unit test systems the way the paper (and the
    wider UC literature, following Kazarlis et al. 1996) builds them: the
    base 10-unit system is replicated `multiplier` times, and demand is
    scaled by the same factor. This preserves the per-unit economics while
    growing the combinatorial size of the commitment search space, which is
    exactly what Table 5 / Fig. 8 of the paper study (10 -> 100 units).
    """
    units = []
    for k in range(multiplier):
        for u in base_units:
            nu = dict(u)
            nu['name'] = f"{u['name']}_g{k + 1}"
            units.append(nu)
    demand = [d * multiplier for d in base_demand]
    return units, demand


# ----------------------------------------------------------------------
# 4. GWO position-update building blocks (eq. 10-13)
# ----------------------------------------------------------------------
def _gwo_terms(wolf, leader, a_param):
    """Return (A, D) matrices for a wolf moving towards `leader`."""
    r1 = np.random.rand(*wolf.shape)
    r2 = np.random.rand(*wolf.shape)
    A = 2 * a_param * r1 - a_param
    C = 2 * r2
    D = np.abs(C * leader - wolf)
    return A, D


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-10.0 * (x - 0.5)))


# ---- BGWO1 : binarize-then-crossover (eqs. 14-24) ----------------------
def bgwo1_update(wolf, alpha, beta, delta, a_param):
    r = np.random.rand(*wolf.shape)

    A1, D1 = _gwo_terms(wolf, alpha, a_param)
    p_a = _sigmoid(A1 * D1)
    q_a = (p_a >= np.random.rand(*wolf.shape)).astype(int)
    gamma1 = ((alpha + q_a) >= 1).astype(int)

    A2, D2 = _gwo_terms(wolf, beta, a_param)
    p_b = _sigmoid(A2 * D2)
    q_b = (p_b >= np.random.rand(*wolf.shape)).astype(int)
    gamma2 = ((beta + q_b) >= 1).astype(int)

    A3, D3 = _gwo_terms(wolf, delta, a_param)
    p_d = _sigmoid(A3 * D3)
    q_d = (p_d >= np.random.rand(*wolf.shape)).astype(int)
    gamma3 = ((delta + q_d) >= 1).astype(int)

    r_cross = np.random.rand(*wolf.shape)
    out = np.where(r_cross < 1.0 / 3.0, gamma1,
          np.where(r_cross <= 2.0 / 3.0, gamma2, gamma3))
    return out.astype(int)


# ---- BGWO2 : continuous update + direct sigmoid (eqs. 25-30) -----------
def bgwo2_update(wolf, alpha, beta, delta, a_param):
    A1, D1 = _gwo_terms(wolf, alpha, a_param)
    X1 = alpha - A1 * D1
    A2, D2 = _gwo_terms(wolf, beta, a_param)
    X2 = beta - A2 * D2
    A3, D3 = _gwo_terms(wolf, delta, a_param)
    X3 = delta - A3 * D3

    S = _sigmoid((X1 + X2 + X3) / 3.0)
    r = np.random.rand(*wolf.shape)
    out = (S > r).astype(int)
    return out


# ----------------------------------------------------------------------
# 5. Main BGWO driver
# ----------------------------------------------------------------------
def run_bgwo(units, demand, model='BGWO2', NP=30, max_iter=100,
             reserve_frac=0.0, seed=None, a_max=2.0,
             verbose=False, print_every=1, show_mw=False,
             store_schedule_history=False,
             report_level=0, checkpoint_iters=None, trace_hours=2,
             system_name=""):
    """
    model : 'BGWO1' (crossover) or 'BGWO2' (direct sigmoid)

    verbose : if True, print progress (master switch -- report_level and
              print_every only have any effect when verbose=True).
    print_every : (report_level=0 only) print the best-so-far schedule
              every N iterations (1 = every iteration).
    show_mw : if True (and verbose), also print the MW dispatch table
              (economic dispatch of the committed units), not just the
              0/1 commitment bits.
    store_schedule_history : if True, also return the list of best-so-far
              commitment matrices, one per iteration. Off by default
              because it uses O(max_iter * N * H) memory for large systems.

    report_level : extra, opt-in verbosity on top of print_every:
                0 -> unchanged original behaviour (default).
                1 -> also prints: population tensor shape, wolf #1's raw
                     (pre-repair) commitment matrix, the repair-chain
                     explanation, a Lambda-Iteration bisection trace for
                     the first `trace_hours` hours, the initial
                     alpha/beta/delta ranking, and a finish banner with
                     elapsed time. No per-iteration checkpoints.
                2 -> everything in level 1, PLUS a detailed checkpoint
                     (alpha/beta/delta costs, population mean, alpha's
                     repaired schedule) printed at each iteration listed
                     in `checkpoint_iters`.
    checkpoint_iters : list of 1-indexed iteration numbers to print
              detailed checkpoints at when report_level=2. Defaults to
              [1, max_iter // 2, max_iter] if not given.
    trace_hours : how many hours of Lambda-Iteration bisection detail to
              print for wolf #1's initial evaluation, when report_level>=1.
    system_name : optional label used in the report_level banners.

    Returns dict with best commitment, best cost, and the per-iteration
    convergence curve (best cost so far).
    """
    import time as _time
    t_start = _time.time()

    if seed is not None:
        np.random.seed(seed)

    N, H = len(units), len(demand)
    update_fn = bgwo1_update if model == 'BGWO1' else bgwo2_update

    if checkpoint_iters is None:
        checkpoint_iters = sorted(set([1, max(1, max_iter // 2), max_iter]))

    if verbose and report_level >= 1:
        sys_label = f"  on  {system_name}" if system_name else ""
        print("\n" + "#" * 100)
        print(f"# RUNNING {model}{sys_label}")
        print(f"# Population NP={NP}, Max Iterations={max_iter}, 'a' linearly decreasing {a_max} -> 0.0")
        print("#" * 100)
        print(f"\nSTEP 0: INITIAL POPULATION (Eq. 27)")
        print(f"Population tensor shape: ({NP}, {N}, {H})  (NP={NP} wolves, N={N} units, H={H} hours)")

    # Build the raw (pre-repair) population; keep wolf #1's raw copy around
    # purely so report_level>=1 can show what repair_all() starts from.
    raw_wolves = [np.random.randint(0, 2, (N, H)) for _ in range(NP)]
    if verbose and report_level >= 1:
        print_raw_wolf_matrix(raw_wolves[0], units, wolf_num=1)
        print_repair_log(N, H)

    wolves = [repair_all(rw, units, demand, reserve_frac) for rw in raw_wolves]

    if verbose and report_level >= 1:
        fitness = [evaluate(wolves[0], units, demand, trace_hours=trace_hours)] + \
                  [evaluate(w, units, demand) for w in wolves[1:]]
    else:
        fitness = [evaluate(w, units, demand) for w in wolves]

    # Track the best solution found so far (elitist bookkeeping). Plain GWO
    # has no elitism in its position update, so a given iteration's
    # population can occasionally lose its best wolf; the conventional
    # convergence curve reports the best-so-far, which is monotonically
    # non-increasing (as in Fig. 8 of the paper).
    best_idx0 = int(np.argmin(fitness))
    global_best_cost = fitness[best_idx0]
    global_best_commit = wolves[best_idx0].copy()

    convergence = [global_best_cost]
    schedule_history = [global_best_commit.copy()] if store_schedule_history else None

    if verbose and report_level >= 1:
        order0 = np.argsort(fitness)
        print(f"\nInitial ranking -> alpha=wolf#{order0[0]+1} (cost=${fitness[order0[0]]:,.2f}), "
              f"beta=wolf#{order0[1]+1} (cost=${fitness[order0[1]]:,.2f}), "
              f"delta=wolf#{order0[2]+1} (cost=${fitness[order0[2]]:,.2f})")
        print_schedule(wolves[order0[0]], units, demand, iteration=0, label="ALPHA")
    elif verbose:
        print(f"\n[{model}] Initial population (iteration 0)")
        print_schedule(global_best_commit, units, demand,
                        iteration=0, cost=global_best_cost, show_mw=show_mw)

    for it in range(max_iter):
        order = np.argsort(fitness)
        alpha = wolves[order[0]].astype(float)
        beta = wolves[order[1]].astype(float)
        delta = wolves[order[2]].astype(float)

        a_param = a_max - it * (a_max / max_iter)   # linearly decreases 2 -> 0

        new_wolves = []
        for w in wolves:
            wf = w.astype(float)
            g = update_fn(wf, alpha, beta, delta, a_param)
            g = repair_all(g, units, demand, reserve_frac)
            new_wolves.append(g)

        wolves = new_wolves
        fitness = [evaluate(w, units, demand) for w in wolves]

        # elitism: guarantee the best-known solution survives into the
        # next generation (standard practice to keep a stochastic binary
        # GWO from wandering away from a good optimum)
        worst_idx = int(np.argmax(fitness))
        wolves[worst_idx] = global_best_commit.copy()
        fitness[worst_idx] = global_best_cost

        cur_best_idx = int(np.argmin(fitness))
        if fitness[cur_best_idx] < global_best_cost:
            global_best_cost = fitness[cur_best_idx]
            global_best_commit = wolves[cur_best_idx].copy()

        convergence.append(global_best_cost)
        if store_schedule_history:
            schedule_history.append(global_best_commit.copy())

        if verbose and report_level >= 2 and (it + 1) in checkpoint_iters:
            order_now = np.argsort(fitness)
            print("\n" + "-" * 92)
            print(f"ITERATION {it + 1}/{max_iter}   (a = {a_param:.4f})")
            print("-" * 92)
            print(f"  alpha=wolf#{order_now[0]+1} cost=${fitness[order_now[0]]:,.2f} | "
                  f"beta=wolf#{order_now[1]+1} cost=${fitness[order_now[1]]:,.2f} | "
                  f"delta=wolf#{order_now[2]+1} cost=${fitness[order_now[2]]:,.2f} | "
                  f"population mean=${float(np.mean(fitness)):,.2f}")
            print_schedule(wolves[order_now[0]], units, demand, iteration=it + 1, label="ALPHA")
            print(f"  best-so-far (global best across all iterations) = ${global_best_cost:,.2f}")
        elif verbose and report_level == 0 and ((it + 1) % print_every == 0 or it == max_iter - 1):
            print(f"[{model}] Iteration {it + 1}/{max_iter}")
            print_schedule(global_best_commit, units, demand,
                            iteration=it + 1, cost=global_best_cost, show_mw=show_mw)

    elapsed_s = _time.time() - t_start

    if verbose and report_level >= 1:
        print("\n" + "#" * 100)
        print(f"# {model} FINISHED. Best cost = ${global_best_cost:,.2f} in {elapsed_s:.2f} s")
        print("#" * 100)

    result = {
        'model': model,
        'best_commit': global_best_commit,
        'best_cost': global_best_cost,
        'mean_cost': float(np.mean(fitness)),
        'worst_cost': float(np.max(fitness)),
        'convergence': convergence,
        'elapsed_s': elapsed_s,
    }
    if store_schedule_history:
        result['schedule_history'] = schedule_history
    return result


def run_multi_trial(units, demand, model='BGWO2', NP=30, max_iter=100,
                     reserve_frac=0.0, n_trials=2, seed_base=1,
                     verbose=True, system_name="", **kwargs):
    """
    Run run_bgwo() n_trials times (seeds seed_base, seed_base+1, ...),
    printing report_level=1 detail for every trial and a per-trial finish
    line, then a Best/Mean/Worst/Std% summary across trials -- mirrors the
    paper's own multi-trial statistics (Section 5.3), just with fewer
    trials by default to keep runtime practical.
    """
    if verbose:
        print("\n" + "=" * 100)
        print(f"MULTI-TRIAL STATISTICS ({n_trials} independent trials, cf. paper's 30 trials)")
        print("=" * 100)

    costs = []
    results = []
    for t in range(n_trials):
        r = run_bgwo(units, demand, model=model, NP=NP, max_iter=max_iter,
                      reserve_frac=reserve_frac, seed=seed_base + t,
                      verbose=verbose, report_level=1, system_name=system_name, **kwargs)
        costs.append(r['best_cost'])
        results.append(r)
        if verbose:
            print(f"  Trial {t+1}/{n_trials}: best cost = ${r['best_cost']:,.2f} "
                  f"(time {r['elapsed_s']:.2f}s)")

    best = min(costs)
    mean = float(np.mean(costs))
    worst = max(costs)
    std_pct = float(np.std(costs) / mean * 100) if mean else 0.0

    if verbose:
        print(f"  Best=${best:,.2f}  Mean=${mean:,.2f}  Worst=${worst:,.2f}  Std={std_pct:.4f}%")

    return {
        'results': results,
        'best': best,
        'mean': mean,
        'worst': worst,
        'std_pct': std_pct,
    }

# ============================================================================
# PART 2 -- MARINE PREDATORS ALGORITHM
# ============================================================================
import math
import time
import numpy as np

P_CONST = 0.5
FADS = 0.2
LEVY_BETA = 1.5


def levy_step(shape):
    b = LEVY_BETA
    sigma = (math.gamma(1 + b) * math.sin(math.pi * b / 2) /
             (math.gamma((1 + b) / 2) * b * 2 ** ((b - 1) / 2))) ** (1 / b)
    u = np.random.randn(*shape) * sigma
    v = np.random.randn(*shape)
    return u / np.abs(v) ** (1 / b)


def decode(X, units, demand, reserve_frac):
    prob_on = 1.0 / (1.0 + np.exp(-10.0 * (X - 0.5)))      # S-shaped transfer (same as BGWO2)
    bits = (prob_on > np.random.rand(*X.shape)).astype(int)
    return repair_all(bits, units, demand, reserve_frac)


def run_mpa(units, demand, NP=30, max_iter=100, reserve_frac=0.0, seed=None, verbose=False, print_every=1):
    t_start = time.time()
    if seed is not None:
        np.random.seed(seed)
    N, H = len(units), len(demand)

    X = np.random.rand(NP, N, H)
    bits = [decode(X[k], units, demand, reserve_frac) for k in range(NP)]
    fit = np.array([evaluate(b, units, demand) for b in bits])

    k0 = int(np.argmin(fit))
    best_cost = float(fit[k0])
    best_commit = bits[k0].copy()
    best_X = X[k0].copy()
    convergence = [best_cost]
    if verbose:
        print(f"[MPA] Initial population (iteration 0)  |  best cost: ${best_cost:,.2f}", flush=True)

    for it in range(max_iter):
        elite = np.broadcast_to(best_X, X.shape)
        CF = (1 - it / max_iter) ** (2 * it / max_iter)
        R = np.random.rand(*X.shape)

        if it < max_iter / 3:                                   # Phase 1: Brownian exploration
            RB = np.random.randn(*X.shape)
            X_new = X + P_CONST * R * (RB * (elite - RB * X))
        elif it < 2 * max_iter / 3:                             # Phase 2: Levy / Brownian mix
            half = NP // 2
            RL = 0.05 * levy_step(X.shape)
            RB = np.random.randn(*X.shape)
            X_new = X.copy()
            X_new[:half] = X[:half] + P_CONST * R[:half] * (RL[:half] * (elite[:half] - RL[:half] * X[:half]))
            X_new[half:] = elite[half:] + P_CONST * CF * (RB[half:] * (RB[half:] * elite[half:] - X[half:]))
        else:                                                   # Phase 3: Levy exploitation
            RL = 0.05 * levy_step(X.shape)
            X_new = elite + P_CONST * CF * (RL * (RL * elite - X))

        # Fish Aggregating Devices effect
        r = np.random.rand(NP, 1, 1)
        perm1, perm2 = np.random.permutation(NP), np.random.permutation(NP)
        U = (np.random.rand(*X.shape) < FADS).astype(float)
        fad_move = CF * np.random.rand(*X.shape) * U
        diff_move = (FADS * (1 - r) + r) * (X_new[perm1] - X_new[perm2])
        X_new = np.where(r <= FADS, X_new + fad_move, X_new + diff_move)
        X_new = np.clip(X_new, 0.0, 1.0)

        new_bits = [decode(X_new[k], units, demand, reserve_frac) for k in range(NP)]
        new_fit = np.array([evaluate(b, units, demand) for b in new_bits])

        # Marine memory saving: keep the old prey wherever the new one is not better
        better = new_fit < fit
        X = np.where(better[:, None, None], X_new, X)
        bits = [new_bits[k] if better[k] else bits[k] for k in range(NP)]
        fit = np.where(better, new_fit, fit)

        k = int(np.argmin(fit))
        if fit[k] < best_cost:
            best_cost = float(fit[k])
            best_commit = bits[k].copy()
            best_X = X[k].copy()
        convergence.append(best_cost)
        if verbose and ((it + 1) % print_every == 0 or it == max_iter - 1):
            print(f"[MPA] Iteration {it + 1}/{max_iter}  |  best cost so far: ${best_cost:,.2f}", flush=True)

    return {'model': 'MPA', 'best_commit': best_commit, 'best_cost': best_cost,
            'mean_cost': float(np.mean(fit)), 'worst_cost': float(np.max(fit)),
            'convergence': convergence, 'elapsed_s': time.time() - t_start}


# ============================================================================
# PART 3 -- TEST SYSTEMS
# ============================================================================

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

four_unit_units = [
    dict(name='U1', Pmax=300, Pmin=75, a=684.74, b=16.83, c=0.0021, TMU=5, TMD=4, SUhot=500, SUcold=1100, Cs=5, init=8),
    dict(name='U2', Pmax=250, Pmin=60, a=585.62, b=16.95, c=0.0042, TMU=5, TMD=3, SUhot=170, SUcold=400,  Cs=5, init=8),
    dict(name='U3', Pmax=80,  Pmin=25, a=213.00, b=20.74, c=0.0018, TMU=4, TMD=2, SUhot=150, SUcold=350,  Cs=4, init=-5),
    dict(name='U4', Pmax=60,  Pmin=20, a=252.00, b=23.60, c=0.0034, TMU=1, TMD=1, SUhot=0,   SUcold=0.02, Cs=0, init=-6),
]
four_unit_demand = [450, 530, 600, 540, 400, 280, 290, 500]

# label, mult (None -> 4-unit), NP, max_iter, reserve  (same settings as the original demo)
SYSTEMS = [
    ('4 unit', None, 20, 60, 0.0), ('10 unit', 1, 30, 60, 0.10), ('20 unit', 2, 30, 150, 0.10),
    ('40 unit', 4, 30, 120, 0.10), ('80 unit', 8, 25, 80, 0.10), ('100 unit', 10, 25, 60, 0.10),
]
PAPER_BGWO2 = {'4 unit': 73933.1, '10 unit': 563937.31, '20 unit': 1123297.0,
               '40 unit': 2244701.0, '80 unit': 4483381.1, '100 unit': 5604145.9}

def get_system(label):
    for lab, mult, NP, it, rf in SYSTEMS:
        if lab == label:
            if mult is None:
                return four_unit_units, four_unit_demand, NP, it, rf
            u, d = generate_multi_unit_system(base_units, base_demand, mult)
            return u, d, NP, it, rf


# =============================================================================
# PART 4 -- EXPERIMENT RUNNER, STATISTICS, CSV EXPORT, FIGURE
# =============================================================================
import os
import sys
import json
import argparse
import pandas as pd
from scipy import stats

ALGOS = ['BGWO1', 'BGWO2', 'MPA']
SEED_BASE = {'BGWO1': 1000, 'BGWO2': 2000, 'MPA': 3000}   # independent seeds -> no false pairing
NEAR_BEST_TOL = 0.0005                                    # "near-best" = within 0.05% of best cost on that system
CONF_LEVELS = [0.99, 0.95, 0.90, 0.80, 0.70]
N_BOOT = 5000


def run_experiments(out_dir, n_trials, system_labels=None):
    """Runs BGWO1, BGWO2 and MPA for every system and trial. Appends each finished run to
    results.jsonl, so an interrupted run resumes exactly where it stopped."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, 'results.jsonl')
    done = set()
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line)
            done.add((r['system'], r['algo'], r['trial']))
    labels = system_labels or [s[0] for s in SYSTEMS]
    with open(path, 'a') as f:
        for t in range(n_trials):
            for lab in labels:
                units, demand, NP, it, rf = get_system(lab)
                for algo in ALGOS:
                    if (lab, algo, t) in done:
                        continue
                    seed = SEED_BASE[algo] + t
                    if algo == 'MPA':
                        r = run_mpa(units, demand, NP=NP, max_iter=it, reserve_frac=rf, seed=seed)
                    else:
                        r = run_bgwo(units, demand, model=algo, NP=NP, max_iter=it,
                                     reserve_frac=rf, seed=seed)
                    c = r['best_commit']
                    rec = dict(system=lab, algo=algo, trial=t, seed=seed, best_cost=r['best_cost'],
                               updown_viol=count_updown_violations(c, units),
                               reserve_viol=count_reserve_violations(c, units, demand, rf),
                               elapsed_s=round(r['elapsed_s'], 2), convergence=r['convergence'])
                    f.write(json.dumps(rec) + '\n')
                    f.flush()
                    print(f"trial {t:>2} | {lab:<8} | {algo:<5} | cost {r['best_cost']:>14,.2f}", flush=True)


# ---------------------------------------------------------------- statistics helpers
def _cliffs_delta(a, b):
    """Positive => a (BGWO2) tends to have the LOWER cost than b (MPA)."""
    return (np.sum(a[:, None] < b[None, :]) - np.sum(a[:, None] > b[None, :])) / (len(a) * len(b))


def _holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for rank, idx in enumerate(order):
        run = max(run, (m - rank) * p[idx])
        adj[idx] = min(1.0, run)
    return adj


def _pct(v, lv):
    return np.percentile(v, [50 * (1 - lv), 100 - 50 * (1 - lv)])


def _tests_for_system(lab, x, y):
    """x = BGWO2 final costs, y = MPA final costs (lower is better).
    Returns (wide row dict, list of long CI rows). Differences are MPA minus BGWO2."""
    n1, n2 = len(x), len(y)
    thr = min(x.min(), y.min()) * (1 + NEAR_BEST_TOL)
    hx, hy = int((x <= thr).sum()), int((y <= thr).sum())
    ident = np.ptp(np.concatenate([x, y])) < 1e-6
    row = dict(system=lab, n_bgwo2=n1, n_mpa=n2, mean_bgwo2=x.mean(), mean_mpa=y.mean(),
               mean_diff_mpa_minus_bgwo2=y.mean() - x.mean(),
               pct_diff_mpa_vs_bgwo2=100 * (y.mean() - x.mean()) / x.mean(),
               near_best_threshold=thr, near_best_hits_bgwo2=hx, near_best_hits_mpa=hy)
    cis = []
    qty = {'Welch t-test': 'mean cost difference MPA-BGWO2 ($)',
           'Brown-Forsythe': 'SD difference MPA-BGWO2 ($)',
           'Mann-Whitney U': 'Hodges-Lehmann median shift MPA-BGWO2 ($)',
           'Kolmogorov-Smirnov': 'KS statistic D',
           'Fisher exact': 'odds ratio of near-best hit, MPA vs BGWO2'}
    tab = [[hy, n2 - hy], [hx, n1 - hx]]
    fo = stats.fisher_exact(tab)
    fo = (1.0 if np.isnan(fo[0]) else fo[0], fo[1])      # 20/20 vs 20/20 -> equal odds, ratio 1
    try:
        orr = stats.contingency.odds_ratio(tab)
    except Exception:
        orr = None

    def or_ci(lv):
        try:
            ci = orr.confidence_interval(lv)
            lo, hi = ci.low, ci.high
        except Exception:
            lo, hi = np.nan, np.nan
        if np.isnan(lo) or np.isnan(hi):
            lo, hi = 0.0, np.inf          # uninformative (a cell is zero in both groups)
        return lo, hi

    if ident:
        row.update(welch_t_stat=0.0, welch_t_p=1.0, brown_forsythe_stat=0.0, brown_forsythe_p=1.0,
                   mannwhitney_U=n1 * n2 / 2, mannwhitney_p=1.0, ks_stat=0.0, ks_p=1.0,
                   fisher_odds_ratio=1.0, fisher_p=1.0, cliffs_delta_bgwo2_better_positive=0.0,
                   note='all runs identical for both algorithms: no difference exists; '
                        'p-values set to 1.0 and intervals collapse to zero width by convention')
        for lv in CONF_LEVELS:
            for test, est, lo, hi in [('Welch t-test', 0.0, 0.0, 0.0), ('Brown-Forsythe', 0.0, 0.0, 0.0),
                                      ('Mann-Whitney U', 0.0, 0.0, 0.0), ('Kolmogorov-Smirnov', 0.0, 0.0, 0.0),
                                      ('Fisher exact', 1.0) + or_ci(lv)]:
                cis.append(dict(system=lab, test=test, quantity=qty[test], estimate=est,
                                p_value=1.0, confidence_level=int(round(lv * 100)), ci_low=lo, ci_high=hi))
        return row, cis

    w = stats.ttest_ind(x, y, equal_var=False)
    both_const = np.ptp(x) < 1e-9 and np.ptp(y) < 1e-9
    bf = (np.nan, np.nan) if both_const else tuple(stats.levene(x, y, center='median'))
    mw = stats.mannwhitneyu(x, y, alternative='two-sided')
    ks = stats.ks_2samp(x, y)
    row.update(welch_t_stat=w.statistic, welch_t_p=w.pvalue, brown_forsythe_stat=bf[0], brown_forsythe_p=bf[1],
               mannwhitney_U=mw.statistic, mannwhitney_p=mw.pvalue, ks_stat=ks.statistic, ks_p=ks.pvalue,
               fisher_odds_ratio=fo[0], fisher_p=fo[1],
               cliffs_delta_bgwo2_better_positive=_cliffs_delta(x, y), note='')

    rng = np.random.default_rng(12345)
    hl, ksb, sdd = [], [], []
    for _ in range(N_BOOT):
        xs, ys = rng.choice(x, n1), rng.choice(y, n2)
        hl.append(np.median(ys[:, None] - xs[None, :]))
        ksb.append(stats.ks_2samp(xs, ys).statistic)
        sdd.append(ys.std(ddof=1) - xs.std(ddof=1))
    vx, vy = x.var(ddof=1) / n1, y.var(ddof=1) / n2
    se = np.sqrt(vx + vy)
    dfw = se ** 4 / (vx ** 2 / (n1 - 1) + vy ** 2 / (n2 - 1))
    d = y.mean() - x.mean()
    hl_est = np.median(y[:, None] - x[None, :])
    for lv in CONF_LEVELS:
        L = int(round(lv * 100))
        tc = stats.t.ppf(1 - (1 - lv) / 2, dfw)
        cis.append(dict(system=lab, test='Welch t-test', quantity=qty['Welch t-test'], estimate=d,
                        p_value=w.pvalue, confidence_level=L, ci_low=d - tc * se, ci_high=d + tc * se))
        lo, hi = _pct(sdd, lv)
        cis.append(dict(system=lab, test='Brown-Forsythe', quantity=qty['Brown-Forsythe'],
                        estimate=y.std(ddof=1) - x.std(ddof=1), p_value=bf[1], confidence_level=L, ci_low=lo, ci_high=hi))
        lo, hi = _pct(hl, lv)
        cis.append(dict(system=lab, test='Mann-Whitney U', quantity=qty['Mann-Whitney U'], estimate=hl_est,
                        p_value=mw.pvalue, confidence_level=L, ci_low=lo, ci_high=hi))
        lo, hi = _pct(ksb, lv)
        cis.append(dict(system=lab, test='Kolmogorov-Smirnov', quantity=qty['Kolmogorov-Smirnov'],
                        estimate=ks.statistic, p_value=ks.pvalue, confidence_level=L, ci_low=lo, ci_high=hi))
        lo, hi = or_ci(lv)
        cis.append(dict(system=lab, test='Fisher exact', quantity=qty['Fisher exact'], estimate=fo[0],
                        p_value=fo[1], confidence_level=L, ci_low=lo, ci_high=hi))
    return row, cis


def make_reports(out_dir, n_trials, system_labels=None):
    rows = [json.loads(l) for l in open(os.path.join(out_dir, 'results.jsonl'))]
    rows = [r for r in rows if r['trial'] < n_trials]
    labels = [l for l in (system_labels or [s[0] for s in SYSTEMS])
              if sum(1 for r in rows if r['system'] == l) > 0]
    rows = [r for r in rows if r['system'] in labels]
    order = {l: i for i, l in enumerate(labels)}
    aord = {a: i for i, a in enumerate(ALGOS)}

    # ---- 01 every iteration of every run
    it_rows = []
    for r in rows:
        for k, c in enumerate(r['convergence']):
            it_rows.append((r['system'], r['algo'], r['trial'], r['seed'], k, c))
    it = pd.DataFrame(it_rows, columns=['system', 'algorithm', 'trial', 'seed', 'iteration', 'best_cost_so_far'])
    it['_s'] = it.system.map(order); it['_a'] = it.algorithm.map(aord)
    it = it.sort_values(['_s', '_a', 'trial', 'iteration']).drop(columns=['_s', '_a'])
    it.to_csv(os.path.join(out_dir, '01_iterations_all_runs.csv'), index=False, float_format='%.4f')

    # ---- 02 mean convergence per iteration
    g = it.groupby(['system', 'algorithm', 'iteration'])['best_cost_so_far']
    mc = g.agg(mean_cost='mean', std_cost='std', min_cost='min', max_cost='max', runs='count').reset_index()
    mc['_s'] = mc.system.map(order); mc['_a'] = mc.algorithm.map(aord)
    mc = mc.sort_values(['_s', '_a', 'iteration']).drop(columns=['_s', '_a'])
    mc.to_csv(os.path.join(out_dir, '02_iteration_mean_convergence.csv'), index=False, float_format='%.4f')

    # ---- 03 final cost of every run
    fin = pd.DataFrame([{k: v for k, v in r.items() if k != 'convergence'} for r in rows]).rename(columns={'algo': 'algorithm'})
    fin['_s'] = fin.system.map(order); fin['_a'] = fin.algorithm.map(aord)
    fin = fin.sort_values(['_s', '_a', 'trial']).drop(columns=['_s', '_a'])
    fin.to_csv(os.path.join(out_dir, '03_final_cost_all_trials.csv'), index=False, float_format='%.4f')

    # iterations needed to get within 0.1% of the run's own final cost
    conv_it = {}
    for r in rows:
        c = np.array(r['convergence'])
        conv_it[(r['system'], r['algo'], r['trial'])] = int(np.argmax(c <= c[-1] * 1.001))

    # ---- 04 summary of optimized cost
    summ = []
    for lab in labels:
        for a in ALGOS:
            sub = fin[(fin.system == lab) & (fin.algorithm == a)]
            v = sub.best_cost.values
            if len(v) == 0:
                continue
            sd = v.std(ddof=1) if len(v) > 1 else 0.0
            summ.append(dict(system=lab, algorithm=a, trials=len(v), best_cost=v.min(), mean_cost=v.mean(),
                             median_cost=np.median(v), worst_cost=v.max(), std_dev=sd, std_pct_of_mean=100 * sd / v.mean(),
                             paper_bgwo2_reference=PAPER_BGWO2[lab],
                             best_gap_to_paper_pct=100 * (v.min() - PAPER_BGWO2[lab]) / PAPER_BGWO2[lab],
                             mean_iter_to_within_0p1pct_of_final=np.mean([conv_it[(lab, a, t)] for t in sub.trial]),
                             mean_runtime_s=sub.elapsed_s.mean(), updown_violations=int(sub.updown_viol.sum()),
                             reserve_violations=int(sub.reserve_viol.sum())))
    summ = pd.DataFrame(summ)
    summ.to_csv(os.path.join(out_dir, '04_summary_optimized_cost.csv'), index=False, float_format='%.4f')

    # ---- 05 side-by-side comparison, 06 tests, 07 confidence intervals
    comp, tests, cis = [], [], []
    for lab in labels:
        s = {a: fin[(fin.system == lab) & (fin.algorithm == a)].sort_values('trial').best_cost.values for a in ALGOS}
        if min(len(v) for v in s.values()) < 2:
            continue
        x, y = s['BGWO2'], s['MPA']
        row, ci = _tests_for_system(lab, x, y)
        tests.append(row); cis += ci
        m = {a: s[a].mean() for a in ALGOS}
        win = 'tie' if abs(m['BGWO2'] - m['MPA']) < 1e-6 else ('BGWO2' if m['BGWO2'] < m['MPA'] else 'MPA')
        comp.append(dict(system=lab, trials=len(x),
                         best_bgwo1=s['BGWO1'].min(), best_bgwo2=x.min(), best_mpa=y.min(),
                         mean_bgwo1=m['BGWO1'], mean_bgwo2=m['BGWO2'], mean_mpa=m['MPA'],
                         worst_bgwo1=s['BGWO1'].max(), worst_bgwo2=x.max(), worst_mpa=y.max(),
                         bgwo2_saving_vs_mpa_pct_of_mean=100 * (m['MPA'] - m['BGWO2']) / m['MPA'],
                         bgwo2_saving_vs_bgwo1_pct_of_mean=100 * (m['BGWO1'] - m['BGWO2']) / m['BGWO1'],
                         bgwo2_saving_vs_mpa_dollars_mean=m['MPA'] - m['BGWO2'],
                         winner_by_mean_cost=win,
                         mean_iter_to_converge_bgwo2=np.mean([conv_it[(lab, 'BGWO2', t)] for t in range(len(x))]),
                         mean_iter_to_converge_mpa=np.mean([conv_it[(lab, 'MPA', t)] for t in range(len(y))])))
    comp = pd.DataFrame(comp)
    comp.to_csv(os.path.join(out_dir, '05_comparison_bgwo_vs_mpa.csv'), index=False, float_format='%.4f')

    tdf = pd.DataFrame(tests)
    for col in ['welch_t_p', 'mannwhitney_p', 'ks_p', 'fisher_p', 'brown_forsythe_p']:
        ok = tdf[col].notna().values
        adj = np.full(len(tdf), np.nan)
        adj[ok] = _holm(tdf[col].values[ok])
        tdf[col + '_holm'] = adj
    verdict = []
    for _, r in tdf.iterrows():
        if r['note']:
            verdict.append('tie (identical results)')
        else:
            better = 'BGWO2' if r['mean_bgwo2'] < r['mean_mpa'] else 'MPA'
            sig = r['mannwhitney_p_holm'] < 0.05
            verdict.append(f"{better} lower mean cost, " + ('statistically significant' if sig else 'NOT statistically significant')
                           + ' (Mann-Whitney, Holm-adjusted p<0.05)')
    tdf['verdict'] = verdict
    tdf.to_csv(os.path.join(out_dir, '06_statistical_tests.csv'), index=False, float_format='%.6g')
    pd.DataFrame(cis).to_csv(os.path.join(out_dir, '07_confidence_intervals.csv'), index=False, float_format='%.6g')

    # ---- figure
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ncols = 3
    nrows = int(np.ceil(len(labels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 4.4 * nrows))
    axes = np.array(axes).reshape(-1)
    style = {'BGWO1': ('tab:orange', '--'), 'BGWO2': ('tab:blue', '-'), 'MPA': ('tab:green', '-.')}
    for ax, lab in zip(axes, labels):
        for a in ALGOS:
            d = mc[(mc.system == lab) & (mc.algorithm == a)]
            ax.plot(d.iteration, d.mean_cost, color=style[a][0], ls=style[a][1], lw=1.6, label=a)
            ax.fill_between(d.iteration, d.mean_cost - d.std_cost.fillna(0), d.mean_cost + d.std_cost.fillna(0),
                            color=style[a][0], alpha=0.15)
        ax.set_title(f'{lab} system'); ax.set_xlabel('Iteration'); ax.set_ylabel('Best cost so far ($)')
        ax.grid(alpha=0.3); ax.legend()
    for ax in axes[len(labels):]:
        ax.axis('off')
    fig.suptitle(f'Mean convergence (+/- 1 SD over {n_trials} trials): BGWO1 vs BGWO2 vs MPA', y=1.0)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'convergence_curves.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'Reports written to {out_dir}')
    return summ, comp, tdf


def run_demo(system, iters, every):
    """Live demonstration: runs BGWO1, BGWO2 and MPA once on one system and prints progress as it happens."""
    units, demand, NP, _, rf = get_system(system)
    print(f"DEMO: {system} | {len(demand)} hours | population {NP} | {iters} iterations | reserve {rf:.0%}\n")
    res = {}
    for algo in ALGOS:
        print("=" * 90 + f"\n{algo}\n" + "=" * 90)
        if algo == 'MPA':
            res[algo] = run_mpa(units, demand, NP=NP, max_iter=iters, reserve_frac=rf,
                                seed=SEED_BASE[algo], verbose=True, print_every=every)
        else:
            res[algo] = run_bgwo(units, demand, model=algo, NP=NP, max_iter=iters, reserve_frac=rf,
                                 seed=SEED_BASE[algo], verbose=True, print_every=every)
    print("\n" + "=" * 90 + "\nRESULT AFTER %d ITERATIONS" % iters + "\n" + "=" * 90)
    for algo in ALGOS:
        c = res[algo]['best_commit']
        print(f"{algo:<6} best cost ${res[algo]['best_cost']:>14,.2f} | up/down violations "
              f"{count_updown_violations(c, units)} | reserve violations "
              f"{count_reserve_violations(c, units, demand, rf)} | {res[algo]['elapsed_s']:.1f}s")


def main():
    ap = argparse.ArgumentParser(description='BGWO vs MPA for Unit Commitment (4-100 units)')
    ap.add_argument('command', choices=['run', 'report', 'all', 'demo'],
                    help='run = execute experiments; report = build CSVs/figure from results.jsonl; all = both')
    ap.add_argument('--trials', type=int, default=20)
    ap.add_argument('--out', default='results')
    ap.add_argument('--system', default='10 unit', help='demo only: which system')
    ap.add_argument('--iters', type=int, default=30, help='demo only: iterations')
    ap.add_argument('--every', type=int, default=5, help='demo only: print every N iterations')
    ap.add_argument('--systems', default='', help='comma list, e.g. "4 unit,10 unit" (default: all six)')
    a = ap.parse_args()
    labels = [s.strip() for s in a.systems.split(',') if s.strip()] or None
    if a.command == 'demo':
        run_demo(a.system, a.iters, a.every)
        return
    if a.command in ('run', 'all'):
        run_experiments(a.out, a.trials, labels)
    if a.command in ('report', 'all'):
        make_reports(a.out, a.trials, labels)


if __name__ == '__main__':
    main()
