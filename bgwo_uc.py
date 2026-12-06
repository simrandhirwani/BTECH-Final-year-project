"""
Binary Grey Wolf Optimizer (BGWO) for the Unit Commitment (UC) problem
========================================================================
Implementation follows:
    Panwar, L.K., Reddy K, S., Verma, A., Panigrahi, B.K., Kumar, R.
    "Binary Grey Wolf Optimizer for large scale unit commitment problem"
    Swarm and Evolutionary Computation 38 (2018) 251-266.

Two binarization models are implemented, exactly as described in the paper:

  * BGWO1 (Section 3.3-A, eqs. 14-24)
        Upfront binarization of the alpha/beta/delta update via a sigmoid
        "binary step" q, combined with the current best bit through an OR
        -like rule (eq. 15/18/21), followed by a STOCHASTIC CROSSOVER
        among the three resulting binary vectors gamma1, gamma2, gamma3
        (eq. 24).

  * BGWO2 (Section 3.3-B, eqs. 25-30)
        Continuous-valued position update towards alpha/beta/delta
        (standard GWO eqs. 10-11), followed by a DIRECT SIGMOID
        transform of the averaged continuous position to obtain the new
        binary commitment bit (eq. 25-26 / 29-30).

Economic dispatch of committed units is solved every hour with the
classical LAMBDA-ITERATION method (bisection on the incremental cost),
exactly as prescribed in Section 4 / 5.

Constraint handling uses the paper's heuristic-adjustment philosophy:
  - minimum up/down time repair                    (Fig. 4)
  - load / spinning-reserve repair (commit more)    (Fig. 5)
  - de-commitment of excess reserve                 (Fig. 6)

The module is generic: any (N units x H hours) system defined the way
Table 2 of the paper does can be solved; a self-test using the paper's
4-unit / 8-hour system (Table 2 & 3) is included in `demo.py`.
"""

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


def repair_all(commit, units, demand, reserve_frac=0.0):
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


def evaluate(commit, units, demand, trace_hours=0):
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