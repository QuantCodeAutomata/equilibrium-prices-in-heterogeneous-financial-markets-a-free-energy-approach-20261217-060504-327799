"""Exp 1: exogenous-valuation market. Trading Fokker-Planck equation under market clearing and convergence to the
Boltzmann equilibrium (Theorem 3.5, Lemma 4.1, Theorem 4.2 / Corollary 4.3).

Run: python -m exp.exp1
"""

import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.generate_synthetic import check_type_law, valuation_quadrature
from exp.common import save_figure, save_metrics, save_table
from src import config as C
from src import fokker_planck as fp
from src.cara_gaussian import boltzmann_mean, boltzmann_var, clearing_price, demand_crossing, is_attainable
from src.exogenous_market import demand_curve_checks, log_partition_check, simulate_exogenous_market


def run_theta(theta: float, v: np.ndarray, omega: np.ndarray, q: np.ndarray, n_type: np.ndarray) -> tuple[dict, dict]:
    """Simulate one temperature and return (summary row, full diagnostics)."""
    kappa = C.EXP1_KAPPA
    p_star = clearing_price(kappa, C.EXP1_V_MEAN, n_type, C.EXP1_S_BAR)
    rho0 = fp.gaussian_holding_law(q, C.EXP1_S_BAR + 0.0 * v, C.EXP1_INIT_STD)
    t0 = time.time()
    out = simulate_exogenous_market(v, kappa, omega, n_type, C.EXP1_S_BAR, theta, q, rho0, C.EXP1_T_END, C.EXP1_N_RECORD)
    mean_q, var_q = fp.fibre_moments(out["rho"], q)
    mean_target = boltzmann_mean(kappa[:, None], v, p_star)
    var_target = boltzmann_var(kappa, theta)[:, None]
    f = out["free_energy"]
    row = {
        "theta": theta,
        "p_star_closed_form": p_star,
        "p_final_simulated": out["price"][-1],
        "abs_price_error": abs(out["price"][-1] - p_star),
        "max_free_energy_increase": float(np.max(np.diff(f))),
        "free_energy_initial": f[0],
        "free_energy_final": f[-1],
        "dissipation_final": out["dissipation"][-1],
        "kl_initial": out["kl"][0],
        "kl_final": out["kl"][-1],
        "max_mean_holding_deviation": float(np.abs(out["mean_holding"] - C.EXP1_S_BAR).max()),
        "max_fibre_mean_error": float(np.abs(mean_q - mean_target).max()),
        "max_fibre_variance_error": float(np.abs(var_q - var_target).max()),
        "relative_fibre_variance_error": float(np.max(np.abs(var_q - var_target) / var_target)),
        "mean_fibre_variance_over_theta_kappa": float(np.mean(var_q / var_target)),
        "mean_fibre_std": float(np.sqrt(np.sum(n_type * var_q.mean(axis=1)))),
        "runtime_s": time.time() - t0,
    }
    return row, out


def main() -> None:
    n_type = check_type_law(C.EXP1_N_TYPE)
    assert is_attainable(C.EXP1_KAPPA, C.EXP1_V_MEAN, n_type, C.EXP1_S_BAR)
    v, omega = valuation_quadrature(C.EXP1_V_MEAN, C.EXP1_V_STD, C.EXP1_N_QUAD)
    q = fp.q_grid(C.EXP1_Q_HALF_WIDTH, C.EXP1_Q_SPACING)

    rows, runs = [], {}
    for theta in C.EXP1_THETAS:
        row, out = run_theta(float(theta), v, omega, q, n_type)
        rows.append(row)
        runs[float(theta)] = out
        print(
            f"theta={theta}: p_final={row['p_final_simulated']:.6f} p*={row['p_star_closed_form']:.6f} "
            f"KL_final={row['kl_final']:.2e} maxFincr={row['max_free_energy_increase']:.2e} ({row['runtime_s']:.0f}s)"
        )
    table = pd.DataFrame(rows)
    save_table(table, "exp1_theta_study")

    checks = demand_curve_checks(C.EXP1_PRICE_GRID, v, C.EXP1_KAPPA, omega, n_type, C.EXP1_THETA, q, C.EXP1_FD_STEP)
    demand = np.array([float(np.sum(C.EXP1_KAPPA * n_type * (C.EXP1_V_MEAN - p))) for p in C.EXP1_PRICE_GRID])
    root = demand_crossing(C.EXP1_KAPPA, C.EXP1_V_MEAN, n_type, C.EXP1_S_BAR, 0.0, float(np.max(C.EXP1_V_MEAN)))
    checks.update(
        {
            "demand_crossing_price_brentq": root,
            "p_star_closed_form": clearing_price(C.EXP1_KAPPA, C.EXP1_V_MEAN, n_type, C.EXP1_S_BAR),
            "log_partition_max_abs_error": log_partition_check(q, v, C.EXP1_KAPPA, root, C.EXP1_THETA),
            "price_theta_spread": float(table["p_final_simulated"].max() - table["p_final_simulated"].min()),
            "holding_std_ratio_largest_to_smallest_theta": float(table["mean_fibre_std"].iloc[-1] / table["mean_fibre_std"].iloc[0]),
            "dq_dt_grid_spacing": C.EXP1_Q_SPACING,
        }
    )
    save_metrics(checks, "exp1_checks")
    print(checks)

    main_run = runs[float(C.EXP1_THETA)]
    fig, ax = plt.subplots(2, 2, figsize=(10, 7))
    t = main_run["t"]
    ax[0, 0].plot(t, main_run["free_energy"])
    ax[0, 0].set(title="Zero-cost free energy $F_1^0$ (Thm 3.5)", xlabel="t", ylabel="$F_1^0$")
    ax[0, 1].semilogy(t, np.maximum(main_run["kl"], 1e-16), label="KL to Boltzmann")
    ax[0, 1].semilogy(t, np.maximum(main_run["dissipation"], 1e-16), label="dissipation $D_q$")
    ax[0, 1].set(title="KL and dissipation", xlabel="t")
    ax[0, 1].legend()
    for theta, run in runs.items():
        ax[1, 0].plot(run["t"], run["price"], label=f"$\\theta$={theta}")
    ax[1, 0].axhline(checks["p_star_closed_form"], color="k", ls="--", label="$p_*$")
    ax[1, 0].set(title="Price $p_t$ (independent of $\\theta$)", xlabel="t", ylabel="price")
    ax[1, 0].legend()
    ax[1, 1].plot(C.EXP1_PRICE_GRID, demand)
    ax[1, 1].axhline(C.EXP1_S_BAR, color="r", ls=":", label="$\\bar s$")
    ax[1, 1].axvline(root, color="k", ls="--", label="crossing")
    ax[1, 1].set(title="Aggregate demand (Lemma 4.1)", xlabel="p", ylabel="$E[\\hat\\rho_p][q]$")
    ax[1, 1].legend()
    fig.tight_layout()
    save_figure(fig, "exp1_diagnostics")

    fig, ax = plt.subplots(figsize=(6, 4))
    for i, theta in enumerate(C.EXP1_THETAS):
        k = 1  # middle type, central valuation node
        rho = runs[float(theta)]["rho"][k, C.EXP1_N_QUAD // 2]
        p_star = checks["p_star_closed_form"]
        ax.plot(q, rho, label=f"simulated $\\theta$={theta}")
        mu = boltzmann_mean(C.EXP1_KAPPA[k], v[k, C.EXP1_N_QUAD // 2], p_star)
        s2 = theta * C.EXP1_KAPPA[k]
        ax.plot(q, np.exp(-((q - mu) ** 2) / (2 * s2)) / np.sqrt(2 * np.pi * s2), "k:", lw=0.8)
    ax.set(xlim=(-4, 6), title="Equilibrium holding law on one fibre (dotted: Gaussian)", xlabel="q", ylabel="density")
    ax.legend()
    save_figure(fig, "exp1_equilibrium_law")


if __name__ == "__main__":
    main()
