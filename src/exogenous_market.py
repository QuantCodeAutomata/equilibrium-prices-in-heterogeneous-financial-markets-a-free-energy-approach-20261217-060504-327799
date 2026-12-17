"""Exogenous-valuation market (Part I): trading equation coupled to market clearing, with diagnostics (Exp 1)."""

import numpy as np

from src import fokker_planck as fp
from src.cara_gaussian import aggregate_demand, boltzmann_var, log_partition


def simulate_exogenous_market(
    v: np.ndarray,
    kappa: np.ndarray,
    omega: np.ndarray,
    n_type: np.ndarray,
    s_bar: float,
    theta: float,
    q: np.ndarray,
    rho0: np.ndarray,
    t_end: float,
    n_record: int,
) -> dict[str, np.ndarray]:
    """Integrate the trading equation with p_t = average reservation price (clearing for a cleared start).

    Returns diagnostics per record: ``t``, ``price``, ``free_energy`` (F_1^0), ``dissipation`` (D_q),
    ``kl`` (KL to the Boltzmann law at the current price, nu-averaged), ``mean_holding``, plus the final
    ``rho``.
    """
    if theta <= 0 or t_end <= 0 or n_record < 2:
        raise ValueError("theta, t_end must be positive and n_record >= 2")
    dt = fp.stable_dt(q, v, kappa, theta, p_bound=np.abs(v).max())
    n_steps = int(np.ceil(t_end / dt))
    dt = t_end / n_steps
    every = max(1, n_steps // (n_record - 1))
    rho = rho0.copy()
    keys = ("t", "price", "free_energy", "dissipation", "kl", "mean_holding")
    rec: dict[str, list[float]] = {k: [] for k in keys}
    for step in range(n_steps + 1):
        p = fp.mean_reservation_price(rho, v, kappa, q, n_type, omega)
        if step % every == 0 or step == n_steps:
            rec["t"].append(step * dt)
            rec["price"].append(p)
            rec["free_energy"].append(fp.zero_cost_free_energy(rho, v, kappa, theta, q, n_type, omega))
            rec["dissipation"].append(fp.trading_dissipation(rho, p, v, kappa, theta, q, n_type, omega))
            rec["kl"].append(fp.population_expectation(fp.kl_to_boltzmann_per_fibre(rho, p, v, kappa, theta, q), n_type, omega))
            rec["mean_holding"].append(fp.mean_holding(rho, q, n_type, omega))
        if step < n_steps:
            rho = fp.trading_step(rho, p, v, kappa, theta, q, dt)
    out = {k: np.array(x) for k, x in rec.items()}
    out["rho"] = rho
    out["dt"] = np.array(dt)
    return out


def demand_curve_checks(
    prices: np.ndarray,
    v: np.ndarray,
    kappa: np.ndarray,
    omega: np.ndarray,
    n_type: np.ndarray,
    theta: float,
    q: np.ndarray,
    fd_step: float,
) -> dict[str, float]:
    """Lemma 4.1 on the grid: strict decrease of aggregate demand and d/dp E[q|v,a] = -Var/theta (central differences)."""

    def demand_fibres(p: float) -> tuple[np.ndarray, np.ndarray]:
        rho_hat = fp.boltzmann_law(q, v, kappa, p, theta)
        return fp.fibre_moments(rho_hat, q)

    demand = np.array([fp.population_expectation(demand_fibres(p)[0], n_type, omega) for p in prices])
    p0 = float(np.median(prices))
    m_plus, _ = demand_fibres(p0 + fd_step)
    m_minus, _ = demand_fibres(p0 - fd_step)
    deriv = (m_plus - m_minus) / (2 * fd_step)
    _, var = demand_fibres(p0)
    closed = aggregate_demand(prices, kappa, (v * omega).sum(axis=1), n_type)
    return {
        "strictly_decreasing": float(np.all(np.diff(demand) < 0)),
        "max_abs_demand_error_vs_closed_form": float(np.abs(demand - closed).max()),
        "max_abs_derivative_identity_error": float(np.abs(deriv + var / theta).max()),
        "max_abs_variance_error_vs_theta_kappa": float(np.abs(var - boltzmann_var(kappa, theta)[:, None]).max()),
    }


def log_partition_check(q: np.ndarray, v: np.ndarray, kappa: np.ndarray, p: float, theta: float) -> float:
    """Max abs error between numerical log Z on the grid and the closed form of Definition 3.2."""
    h = q[1] - q[0]
    z = (np.exp(fp.utility(q, p, v, kappa) / theta).sum(axis=-1)) * h
    return float(np.abs(np.log(z) - log_partition(kappa[:, None], v, p, theta)).max())
