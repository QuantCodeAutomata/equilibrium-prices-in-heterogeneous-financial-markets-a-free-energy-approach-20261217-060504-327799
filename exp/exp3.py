"""Exp 3: adiabatic limit, reduced migration equation on the type law, reduced free-energy descent and logit
fixed-point equilibria (Theorem 7.3, Theorem 8.1(ii)).

Run: python -m exp.exp3
"""

from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

from exp.common import save_figure, save_metrics, save_table
from src import camps as cp
from src import config as C

N_RECORD = 2000  # number of equally spaced records along a trajectory (diagnostics only)


def build_model(chasing: bool, h: float = C.EXP3_H) -> cp.CampModel:
    """Camp primitives: constant chartist target (no chasing) or Phi(p,a) = p (chasing)."""
    k = len(C.EXP3_KAPPA)
    if chasing:
        c, phi0, phi1 = C.EXP3_C_CHASE, np.zeros(k), np.ones(k)
    else:
        c, phi0, phi1 = C.EXP3_C, C.EXP3_PHI_CONST, np.zeros(k)
    return cp.CampModel(
        C.EXP3_KAPPA, C.EXP3_V_MEAN, C.EXP3_V_STD, c, phi0, phi1, C.EXP3_IOTA, C.EXP3_FUND, h, C.EXP3_THETA, C.EXP3_LAMBDA, C.EXP3_S_BAR
    )


def integrate_reduced(m: cp.CampModel, n0: np.ndarray, t_end: float, n_record: int = N_RECORD) -> dict[str, np.ndarray]:
    """Integrate the reduced migration equation (68) with a stiff solver and record the Theorem 7.3 diagnostics."""
    t_eval = np.linspace(0.0, t_end, n_record)
    sol = solve_ivp(lambda t, n: cp.reduced_migration_rhs(n, m), (0.0, t_end), n0, method="Radau", t_eval=t_eval, rtol=1e-11, atol=1e-14)
    assert sol.success
    n = sol.y.T
    price = np.array([cp.clearing_price_of_types(x, m) for x in n])
    f0 = np.array([cp.reduced_zero_cost_free_energy(x, m) for x in n])
    d_n = np.array([cp.reduced_dissipation(x, m) for x in n])
    dfdp = np.array([cp.dF2zero_dp(x, p, m) for x, p in zip(n, price)])
    # exact time derivatives along the flow (central differences in the direction of the vector field)
    eps = 1e-6
    rhs = np.array([cp.reduced_migration_rhs(x, m) for x in n])
    f0_dot = np.array(
        [
            (cp.reduced_zero_cost_free_energy(x + eps * r, m) - cp.reduced_zero_cost_free_energy(x - eps * r, m)) / (2 * eps)
            for x, r in zip(n, rhs)
        ]
    )
    price_dot = np.array(
        [(cp.clearing_price_of_types(x + eps * r, m) - cp.clearing_price_of_types(x - eps * r, m)) / (2 * eps) for x, r in zip(n, rhs)]
    )
    return {
        "t": t_eval,
        "n": n,
        "price": price,
        "F0": f0,
        "D_n": d_n,
        "dFdp": dfdp,
        "F0_dot": f0_dot,
        "price_dot": price_dot,
        "balance_rhs": -d_n + price_dot * dfdp,
    }


def descent_metrics(out: dict[str, np.ndarray], m: cp.CampModel, regime: str) -> dict:
    """Summary of Theorem 7.3 (i)-(iii) for one trajectory."""
    n_final = out["n"][-1]
    n_fp, converged = cp.damped_logit_iteration(n_final, m)
    resid = out["F0_dot"] - out["balance_rhs"]
    return {
        "regime": regime,
        "F0_initial": out["F0"][0],
        "F0_final": out["F0"][-1],
        "max_F0_increase_per_record": float(np.max(np.diff(out["F0"]))),
        "fraction_of_records_with_increase": float(np.mean(np.diff(out["F0"]) > 1e-12)),
        "min_D_n": float(out["D_n"].min()),
        "D_n_final": float(out["D_n"][-1]),
        "max_abs_balance_residual": float(np.abs(resid).max()),
        "max_abs_F0_dot": float(np.abs(out["F0_dot"]).max()),
        "max_power_term": float(np.max(out["price_dot"] * out["dFdp"])),
        "min_power_term": float(np.min(out["price_dot"] * out["dFdp"])),
        "p_final": float(out["price"][-1]),
        "logit_map_converged": bool(converged),
        "max_abs_n_final_minus_logit_fixed_point": float(np.abs(n_final - n_fp).max()),
        "max_abs_logit_map_residual_at_final": float(np.abs(cp.logit_map(n_final, m) - n_final).max()),
        **{f"n_final_camp{a}": float(n_final[a]) for a in range(len(n_final))},
        **{f"n_fixed_point_camp{a}": float(n_fp[a]) for a in range(len(n_final))},
    }


def fixed_point_table(m: cp.CampModel, rng: np.random.Generator, n_starts: int) -> pd.DataFrame:
    """Logit fixed points of the reduced energy found by multi-start root finding, with price and stability."""
    pts = cp.find_logit_fixed_points(m, n_starts, C.EXP3_FP_TOL, rng)
    rows = []
    for n in pts:
        eig = cp.jacobian_eigenvalues(n, m)
        row = {
            "p_star": cp.clearing_price_of_types(n, m),
            "max_re_eigenvalue": float(eig.real.max()),
            "stable": bool(eig.real.max() < 0),
            "residual": float(np.abs(cp.logit_map(n, m) - n).max()),
        }
        row.update({f"n{a}": float(n[a]) for a in range(len(n))})
        rows.append(row)
    return pd.DataFrame(rows)


def herd_sweep(rng: np.random.Generator) -> pd.DataFrame:
    """Existence of at least one equilibrium with positive price for every herd weight h (Theorem 8.1(ii))."""
    rows = []
    for h in C.EXP3_H_SWEEP:
        m = build_model(False, float(h))
        pts = cp.find_logit_fixed_points(m, C.EXP3_N_STARTS, C.EXP3_FP_TOL, rng)
        prices = np.array([cp.clearing_price_of_types(n, m) for n in pts])
        # plain iteration of the Brouwer map from the uniform law, independent of the root finder
        n_it, conv = cp.damped_logit_iteration(np.full(len(m.kappa), 1.0 / len(m.kappa)), m, damping=0.2, max_iter=50000)
        rows.append(
            {
                "h": float(h),
                "n_fixed_points": len(pts),
                "min_price": float(prices.min()) if len(pts) else np.nan,
                "all_prices_positive": bool(len(pts) > 0 and np.all(prices > 0)),
                "iteration_converged": bool(conv),
                "iteration_residual": float(np.abs(cp.logit_map(n_it, m) - n_it).max()),
            }
        )
    return pd.DataFrame(rows)


def multistart_rest_points(m: cp.CampModel, rng: np.random.Generator, n_runs: int = 12) -> pd.DataFrame:
    """Time integration from random initial type laws: the rest point of each run versus the map iteration."""
    rows = []
    for _ in range(n_runs):
        n0 = rng.dirichlet(np.ones(len(m.kappa)))
        out = integrate_reduced(m, n0, C.EXP3_T_END, 200)
        n_end = out["n"][-1]
        n_fp, _ = cp.damped_logit_iteration(n_end, m)
        rows.append(
            {
                "n0_camp0": n0[0],
                "n0_camp1": n0[1],
                "n0_camp2": n0[2],
                "p_final": out["price"][-1],
                "D_n_final": out["D_n"][-1],
                "max_abs_diff_to_logit_fixed_point": float(np.abs(n_end - n_fp).max()),
                "F0_monotone": bool(np.all(np.diff(out["F0"]) <= 1e-12)),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    rng = np.random.default_rng(0)
    runs, rows = {}, []
    for chasing in (False, True):
        m = build_model(chasing)
        out = integrate_reduced(m, C.EXP3_N0, C.EXP3_T_END)
        name = "chasing" if chasing else "no_chasing"
        runs[name] = out
        rows.append(descent_metrics(out, m, name))
        print({k: (round(x, 6) if isinstance(x, float) else x) for k, x in rows[-1].items()})
    table = pd.DataFrame(rows).set_index("regime").T.reset_index().rename(columns={"index": "metric"})
    save_table(table, "exp3_regimes")
    save_metrics({r["regime"]: r for r in rows}, "exp3_metrics")

    m = build_model(False)
    fps = fixed_point_table(m, rng, C.EXP3_N_STARTS)
    save_table(fps, "exp3_fixed_points")
    print(fps)
    ms = multistart_rest_points(m, rng)
    save_table(ms, "exp3_multistart_rest_points")
    print(ms[["max_abs_diff_to_logit_fixed_point", "F0_monotone"]].describe())
    sweep = herd_sweep(rng)
    save_table(sweep, "exp3_herd_sweep")
    print(sweep[["n_fixed_points", "all_prices_positive", "iteration_converged"]].agg(["min", "max"]))

    fig, ax = plt.subplots(2, 3, figsize=(14, 7))
    for col, (name, out) in enumerate(runs.items()):
        ax[0, col].plot(out["t"], out["F0"])
        ax[0, col].set(title=f"{name}: reduced zero-cost free energy", xlabel="t")
        ax[1, col].plot(out["t"], out["F0_dot"], label="$d\\hat F_2^0/dt$")
        ax[1, col].plot(out["t"], out["balance_rhs"], "--", label="$-\\hat D_n+\\dot p\\,\\partial_pF_2^0$")
        ax[1, col].set(title=f"{name}: energy balance (Thm 7.3 i)", xlabel="t")
        ax[1, col].legend(fontsize=7)
    for a in range(runs["no_chasing"]["n"].shape[1]):
        ax[0, 2].plot(runs["no_chasing"]["t"], runs["no_chasing"]["n"][:, a], label=f"camp {a}")
    ax[0, 2].set(title="Type law (no chasing)", xlabel="t")
    ax[0, 2].legend()
    ax[1, 2].plot(sweep["h"], sweep["n_fixed_points"], "o-")
    ax[1, 2].set(title="Number of logit fixed points vs herd weight", xlabel="h")
    fig.tight_layout()
    save_figure(fig, "exp3_reduced_dynamics")


if __name__ == "__main__":
    main()
