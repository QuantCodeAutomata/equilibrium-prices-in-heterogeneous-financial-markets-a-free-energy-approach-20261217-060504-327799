"""Full coupled dynamics of the endogenous-valuation market (Sec. 6): trading + logit migration + implicit clearing."""

import numpy as np
from scipy.optimize import brentq

from src import camps as cp
from src import fokker_planck as fp


def trading_energy_per_camp(rho: np.ndarray, p: float, v: np.ndarray, omega: np.ndarray, m: cp.CampModel, q: np.ndarray) -> np.ndarray:
    """F_1a[rho] = int int (-U) rho mu + theta int int rho log rho mu for every camp, shape (K,)."""
    per_fibre = fp.trading_free_energy_per_fibre(rho, p, v, m.kappa, m.theta, q)
    return (omega * per_fibre).sum(axis=1)


def camp_mean_holdings(rho: np.ndarray, omega: np.ndarray, q: np.ndarray) -> np.ndarray:
    """E_rho[q | a] for every camp, shape (K,)."""
    return (omega * fp.fibre_expectation(rho, q[None, None, :], q)).sum(axis=1)


def camp_mean_reservation(rho: np.ndarray, v: np.ndarray, omega: np.ndarray, m: cp.CampModel, q: np.ndarray) -> np.ndarray:
    """E_rho[w | a] for every camp, shape (K,)."""
    return (omega * fp.fibre_expectation(rho, fp.reservation_price(q, v, m.kappa), q)).sum(axis=1)


def solve_clearing_price(
    f1_at_zero: np.ndarray, mean_q: np.ndarray, mean_w: np.ndarray, n: np.ndarray, m: cp.CampModel
) -> tuple[float, np.ndarray]:
    """Solve the implicit clearing equation (56) p = sum_a n E[w|a] + sum_a d_t n(a) E[q|a] by Brent root finding.

    F_1a depends on p through -U: F_1a(p) = F_1a(0) + p E[q|a]. Returns (price, d_t n at that price).
    """
    ew = float(np.sum(n * mean_w))

    def n_dot(p: float) -> np.ndarray:
        energy = cp.type_energy(f1_at_zero + p * mean_q, n, p, m)
        return cp.migration_rhs(n, energy, m.theta, m.lam)

    def residual(p: float) -> float:
        return p - ew - float(np.sum(n_dot(p) * mean_q))

    # Search outward from the average reservation price in growing steps; the nearest sign change is taken
    # (rates overflow far from the clearing price, so wide brackets are avoided).
    half = 0.02
    lo, hi = ew - half, ew + half
    while not (np.isfinite(residual(lo)) and np.isfinite(residual(hi)) and residual(lo) * residual(hi) <= 0):
        half *= 1.5
        if half > 50.0:
            raise RuntimeError("clearing equation (56) has no bracketed root")
        lo, hi = ew - half, ew + half
    p = brentq(residual, lo, hi, xtol=1e-14, rtol=1e-14)
    return p, n_dot(p)


def advance_types(n: np.ndarray, energy: np.ndarray, m: cp.CampModel, dt: float, max_out: float = 0.2) -> np.ndarray:
    """Advance the migration equation over dt with frozen energies, sub-cycling so that no camp loses more than
    a fraction max_out of its mass per sub-step (keeps n positive when the logit rates are large)."""
    rates = cp.logit_rates(energy, m.theta, m.lam)
    n_sub = max(1, int(np.ceil(dt * rates.sum(axis=1).max() / max_out)))
    h = dt / n_sub
    for _ in range(n_sub):
        n = n + h * (rates.T @ n - rates.sum(axis=1) * n)
    return n


def simulate_full_dynamics(
    m: cp.CampModel,
    v: np.ndarray,
    omega: np.ndarray,
    q: np.ndarray,
    rho0: np.ndarray,
    n0: np.ndarray,
    t_end: float,
    n_record: int,
    dt_fraction: float,
) -> dict[str, np.ndarray]:
    """Integrate trading (explicit finite volume), migration (explicit Euler) and the implicit price (56).

    At every step: solve p_t from (56), advance rho by the trading equation at p_t, advance n by the migration
    equation at the same state. Diagnostics per record: price, F_2, F_2^0, D_q, D_n, d_pF_2^0, mean holding,
    KL to the Boltzmann law, type law and the energy-balance right-hand side of Theorem 6.6 (i).
    """
    dt = fp.stable_dt(q, v, m.kappa, m.theta, p_bound=np.abs(v).max(), fraction=dt_fraction)
    n_steps = int(np.ceil(t_end / dt))
    dt = t_end / n_steps
    every = max(1, n_steps // (n_record - 1))
    rho, n = rho0.copy(), n0.copy()
    names = ("t", "price", "F2", "F2_zero", "D_q", "D_n", "dF2zero_dp", "mean_holding", "kl", "n_dot_max")
    rec: dict[str, list] = {k: [] for k in names}
    rec["n"] = []
    for step in range(n_steps + 1):
        mean_q = camp_mean_holdings(rho, omega, q)
        mean_w = camp_mean_reservation(rho, v, omega, m, q)
        f1_zero = trading_energy_per_camp(rho, 0.0, v, omega, m, q)
        p, n_dot = solve_clearing_price(f1_zero, mean_q, mean_w, n, m)
        energy_now = cp.type_energy(f1_zero + p * mean_q, n, p, m)
        if step % every == 0 or step == n_steps:
            energy = energy_now
            f2 = cp.free_energy(energy, n, m.theta)
            mean_hold = float(np.sum(n * mean_q))
            rec["t"].append(step * dt)
            rec["price"].append(p)
            rec["F2"].append(f2)
            rec["F2_zero"].append(f2 - p * mean_hold)
            rec["D_q"].append(fp.trading_dissipation(rho, p, v, m.kappa, m.theta, q, n, omega))
            rec["D_n"].append(cp.migration_dissipation(n, energy, m.theta, m.lam))
            rec["dF2zero_dp"].append(cp.dF2zero_dp(n, p, m))
            rec["mean_holding"].append(mean_hold)
            rec["kl"].append(fp.population_expectation(fp.kl_to_boltzmann_per_fibre(rho, p, v, m.kappa, m.theta, q), n, omega))
            rec["n_dot_max"].append(float(np.abs(n_dot).max()))
            rec["n"].append(n.copy())
        if step < n_steps:
            rho = fp.trading_step(rho, p, v, m.kappa, m.theta, q, dt)
            n = advance_types(n, energy_now, m, dt)
            if np.any(n <= 0):
                raise RuntimeError("type law left the open simplex; time step too large")
    out = {k: np.array(x) for k, x in rec.items()}
    out["rho"], out["dt"] = rho, np.array(dt)
    out["price_dot"] = np.gradient(out["price"], out["t"])
    out["F2_zero_dot"] = np.gradient(out["F2_zero"], out["t"])
    out["balance_rhs"] = -out["D_q"] - out["D_n"] + out["price_dot"] * out["dF2zero_dp"]
    return out
