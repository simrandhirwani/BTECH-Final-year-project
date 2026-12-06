"""
mpa_uc.py -- Marine Predators Algorithm (MPA) for the Unit Commitment problem.

Reference: Faramarzi, Heidarinejad, Mirjalili, Gandomi (2020), "Marine
Predators Algorithm: A nature-inspired metaheuristic", Expert Systems with
Applications 152, 113377.

Only the optimizer differs from BGWO. The fitness function (evaluate), the
constraint repair chain (repair_all) and the Lambda-Iteration economic
dispatch come unchanged from bgwo_uc.py, so both optimizers solve exactly
the same problem.

Binary handling: MPA moves continuous prey positions X in [0, 1]. Each
position is converted to an ON/OFF commitment matrix with an S-shaped
(sigmoid) transfer function, then repaired and costed. This is the same
transfer family BGWO2 uses, so binarization is not what separates them.
"""
import math
import time
import numpy as np
from bgwo_uc import evaluate, repair_all

P_CONST = 0.5       # MPA constant P (paper default)
FADS = 0.2          # Fish Aggregating Devices probability (paper default)
LEVY_BETA = 1.5     # Levy flight exponent (paper default)


def levy_step(shape):
    """Levy-distributed random steps (Mantegna's algorithm)."""
    b = LEVY_BETA
    sigma = (math.gamma(1 + b) * math.sin(math.pi * b / 2) /
             (math.gamma((1 + b) / 2) * b * 2 ** ((b - 1) / 2))) ** (1 / b)
    u = np.random.randn(*shape) * sigma
    v = np.random.randn(*shape)
    return u / np.abs(v) ** (1 / b)


def decode(X, units, demand, reserve_frac):
    """Continuous positions -> repaired binary commitment matrix."""
    prob_on = 1.0 / (1.0 + np.exp(-10.0 * (X - 0.5)))     # S-shaped transfer
    bits = (prob_on > np.random.rand(*X.shape)).astype(int)
    return repair_all(bits, units, demand, reserve_frac)


def run_mpa(units, demand, NP=30, max_iter=100, reserve_frac=0.0, seed=None):
    """
    Same arguments and same return keys as bgwo_uc.run_bgwo, so the demo
    can treat both optimizers identically.
    """
    t_start = time.time()
    if seed is not None:
        np.random.seed(seed)
    N, H = len(units), len(demand)

    # Initial prey positions (NP prey, like NP wolves in BGWO)
    X = np.random.rand(NP, N, H)
    bits = [decode(X[k], units, demand, reserve_frac) for k in range(NP)]
    fit = np.array([evaluate(b, units, demand) for b in bits])

    k0 = int(np.argmin(fit))
    best_cost = float(fit[k0])
    best_commit = bits[k0].copy()
    best_X = X[k0].copy()                 # top predator = elite
    convergence = [best_cost]

    for it in range(max_iter):
        elite = np.broadcast_to(best_X, X.shape)
        CF = (1 - it / max_iter) ** (2 * it / max_iter)   # confounding factor

        if it < max_iter / 3:
            # Phase 1: prey faster than predator -> exploration
            RB = np.random.randn(*X.shape)
            step = RB * (elite - RB * X)
            X = X + P_CONST * np.random.rand(*X.shape) * step

        elif it < 2 * max_iter / 3:
            # Phase 2: first half Levy-exploits around the elite,
            # second half moves Brownian-style (explores)
            half = NP // 2
            RL = 0.05 * levy_step(X.shape)
            RB = np.random.randn(*X.shape)
            X_new = X.copy()
            X_new[:half] = (elite[:half] + P_CONST * CF * RL[:half] *
                            (elite[:half] - RL[:half] * X[:half]))
            X_new[half:] = (X[half:] + P_CONST *
                            np.random.rand(*X[half:].shape) * RB[half:] *
                            (elite[half:] - RB[half:] * X[half:]))
            X = X_new

        else:
            # Phase 3: predator faster than prey -> exploitation
            RL = 0.05 * levy_step(X.shape)
            X = elite + P_CONST * CF * RL * (elite - RL * X)

        # Fish Aggregating Devices: occasional jumps that help escape local optima
        r = np.random.rand(NP, 1, 1)
        perm1 = np.random.permutation(NP)
        perm2 = np.random.permutation(NP)
        U = (np.random.rand(*X.shape) < FADS).astype(float)
        fad_move = CF * np.random.rand(*X.shape) * U          # Xmin=0, Xmax=1
        diff_move = (FADS * (1 - r) + r) * (X[perm1] - X[perm2])
        X = np.where(r <= FADS, X + fad_move, X + diff_move)
        X = np.clip(X, 0.0, 1.0)

        bits = [decode(X[k], units, demand, reserve_frac) for k in range(NP)]
        fit = np.array([evaluate(b, units, demand) for b in bits])
        k = int(np.argmin(fit))
        if fit[k] < best_cost:
            best_cost = float(fit[k])
            best_commit = bits[k].copy()
            best_X = X[k].copy()
        convergence.append(best_cost)

    return {
        'model': 'MPA',
        'best_commit': best_commit,
        'best_cost': best_cost,
        'mean_cost': float(np.mean(fit)),
        'worst_cost': float(np.max(fit)),
        'convergence': convergence,
        'elapsed_s': time.time() - t_start,
    }