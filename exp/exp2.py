"""Exp 2: endogenous-type market, full coupled dynamics of trading and logit migration under clearing
(Theorem 6.6: energy balance, descent without price chasing, rest points).

Run: python -m exp.exp2
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.generate_synthetic import valuation_quadrature
from exp.common import save_figure, save_metrics, save_table
from src import camps as cp
from src import config as C
from src import fokker_planck as fp
from src.cara_gaussian import boltzmann_mean, boltzmann_var
from src.full_dynamics import simulate_full_dynamics


def build_model(chasing: bool) -> cp.CampModel:
    """Camp primitives of the no-chasing (constant chartist target) or chasing (Phi(p,a)=p) regime."""
    k = len(C.EXP2_KAPPA)
    if chasing:
        c, phi0, phi1 = C.EXP2_C_CHASE, np.zeros(k), np.ones(k)
    else:
        c, phi0, phi1 = C.EXP2_C_NO_CHASE, C.EXP2_PHI_CONST, np.zeros(k)
    return cp.CampModel(
        C.EXP2_KAPPA,
        C.EXP2_V_MEAN,
        C.EXP2_V_STD,
        c,
        phi0,
        phi1,
        C.EXP2_IOTA,
        C.EXP2_FUND,
        C.EXP2_H,
        C.EXP2_THETA,
        C.EXP2_LAMBDA,
        C.EXP2_S_BAR,
    )


def run_regime(chasing: bool, v: np.ndarray, omega: np.ndarray, q: np.ndarray) -> tuple[dict, dict, cp.CampModel]:
    """Simulate one regime; return (summary metrics, diagnostics, model)."""
    m = build_model(chasing)
    n0 = C.EXP2_N0
    offset = C.EXP2_INIT_CAMP_OFFSET - np.sum(n0 * C.EXP2_INIT_CAMP_OFFSET)  # re-centred: market starts cleared
    rho0 = fp.gaussian_holding_law(q, C.EXP2_S_BAR + offset[:, None] + 0.0 * v, C.EXP2_INIT_STD)
    out = simulate_full_dynamics(m, v, omega, q, rho0, n0, C.EXP2_T_END, C.EXP2_N_RECORD, C.EXP2_DT_FRACTION)

    f0 = out["F2_zero"]
    n_final, p_final = out["n"][-1], out["price"][-1]
    # rest-point checks: Boltzmann holdings at the final price, logit fixed point of the final energies
    mean_q, var_q = fp.fibre_moments(out["rho"], q)
    mean_target = boltzmann_mean(m.kappa[:, None], v, p_final)
    var_target = boltzmann_var(m.kappa, m.theta)[:, None]
    n_logit, converged = cp.damped_logit_iteration(n_final, m)
    residual = out["F2_zero_dot"] - out["balance_rhs"]
    interior = slice(2, -2)
    metrics = {
        "regime": "chasing" if chasing else "no_chasing",
        "F2_zero_initial": f0[0],
        "F2_zero_final": f0[-1],
        "max_F2_zero_increase_per_record": float(np.max(np.diff(f0))),
        "fraction_of_records_with_increase": float(np.mean(np.diff(f0) > 1e-12)),
        "max_abs_F2_zero_dot": float(np.abs(out["F2_zero_dot"]).max()),
        "max_abs_balance_residual": float(np.abs(residual[interior]).max()),
        "median_abs_balance_residual": float(np.median(np.abs(residual[interior]))),
        "max_power_term": float(np.max(out["price_dot"] * out["dF2zero_dp"])),
        "min_power_term": float(np.min(out["price_dot"] * out["dF2zero_dp"])),
        "D_q_final": out["D_q"][-1],
        "D_n_final": out["D_n"][-1],
        "min_D_q": float(out["D_q"].min()),
        "min_D_n": float(out["D_n"].min()),
        "kl_final": out["kl"][-1],
        "p_final": p_final,
        "mean_holding_max_deviation": float(np.abs(out["mean_holding"] - C.EXP2_S_BAR).max()),
        "max_fibre_mean_error_vs_boltzmann": float(np.abs(mean_q - mean_target).max()),
        "max_fibre_variance_error_vs_theta_kappa": float(np.abs(var_q - var_target).max()),
        "logit_map_converged": bool(converged),
        "max_abs_n_final_minus_logit_fixed_point": float(np.abs(n_final - n_logit).max()),
        "max_abs_n_dot_final": float(out["n_dot_max"][-1]),
    }
    for a in range(len(n_final)):
        metrics[f"n_final_camp{a}"] = float(n_final[a])
        metrics[f"n_fixed_point_camp{a}"] = float(n_logit[a])
    return metrics, out, m


def main() -> None:
    v, omega = valuation_quadrature(C.EXP2_V_MEAN, C.EXP2_V_STD, C.EXP2_N_QUAD)
    q = fp.q_grid(C.EXP2_Q_HALF_WIDTH, C.EXP2_Q_SPACING)
    rows, runs = [], {}
    for chasing in (False, True):
        metrics, out, _ = run_regime(chasing, v, omega, q)
        rows.append(metrics)
        runs[metrics["regime"]] = out
        print({k: (round(x, 6) if isinstance(x, float) else x) for k, x in metrics.items()})
    table = pd.DataFrame(rows).set_index("regime").T.reset_index().rename(columns={"index": "metric"})
    save_table(table, "exp2_regimes")
    save_metrics({r["regime"]: r for r in rows}, "exp2_metrics")

    fig, ax = plt.subplots(2, 3, figsize=(14, 7))
    for col, (name, out) in enumerate(runs.items()):
        ax[0, col].plot(out["t"], out["F2_zero"], label="$F_2^0$")
        ax[0, col].set(title=f"{name}: zero-cost free energy", xlabel="t")
        ax[1, col].plot(out["t"], out["F2_zero_dot"], label="$dF_2^0/dt$")
        ax[1, col].plot(out["t"], out["balance_rhs"], "--", label="$-D_q-D_n+\\dot p\\,\\partial_pF_2^0$")
        ax[1, col].set(title=f"{name}: energy balance (Thm 6.6 i)", xlabel="t", ylim=(-1.5, 1.5))
        ax[1, col].legend(fontsize=7)
    for name, out in runs.items():
        ax[0, 2].plot(out["t"], out["price"], label=name)
    ax[0, 2].set(title="Clearing price $p_t$", xlabel="t")
    ax[0, 2].legend()
    for name, out in runs.items():
        for a in range(out["n"].shape[1]):
            ax[1, 2].plot(out["t"], out["n"][:, a], ls="-" if name == "no_chasing" else "--", color=f"C{a}")
    ax[1, 2].set(title="Type law (solid: no chasing, dashed: chasing)", xlabel="t")
    fig.tight_layout()
    save_figure(fig, "exp2_dynamics")

    fig, ax = plt.subplots(figsize=(6, 4))
    for name, out in runs.items():
        ax.semilogy(out["t"], np.maximum(out["D_q"], 1e-30), label=f"$D_q$ {name}")
        ax.semilogy(out["t"], np.maximum(out["D_n"], 1e-30), "--", label=f"$D_n$ {name}")
    ax.set(title="Trading and migration dissipations", xlabel="t", ylim=(1e-20, None))
    ax.legend(fontsize=7)
    save_figure(fig, "exp2_dissipations")


if __name__ == "__main__":
    main()
