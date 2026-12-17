"""Exp 4: two-camp bull/bear bifurcation: tilt equation m = tanh(beta m + alpha), cusp catastrophe, phase diagram,
basins, pitchfork, cubic normal form and hysteresis of the fundamental sweep (Section 8.2, Lemma 8.2, Theorem 8.3).

Run: python -m exp.exp4
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

from exp.common import save_figure, save_metrics, save_table
from src import bifurcation as bf
from src import camps as cp
from src import config as C


def primitives_alpha_beta(f: float) -> tuple[float, float]:
    """(alpha, beta) of Lemma 8.2(i) from the market primitives of the config and the fundamental f."""
    return bf.bifurcation_parameters(C.EXP4_R, C.EXP4_KAPPA, C.EXP4_C, C.EXP4_IOTA, C.EXP4_H, C.EXP4_THETA, f, C.EXP4_V0, C.EXP4_S_BAR)


def count_roots_grid(alphas: np.ndarray, betas: np.ndarray, n_m: int = 4000) -> np.ndarray:
    """Number of roots of tanh(beta m + alpha) = m in (-1,1) on the (alpha, beta) grid (sign changes on an m grid)."""
    m = np.linspace(-1 + 1e-9, 1 - 1e-9, n_m)
    counts = np.empty((len(betas), len(alphas)), dtype=int)
    for i, b in enumerate(betas):
        val = np.tanh(b * m[None, :] + alphas[:, None]) - m[None, :]
        counts[i] = np.sum(val[:, :-1] * val[:, 1:] < 0, axis=1)
    return counts


def phase_diagram() -> tuple[dict, np.ndarray]:
    """Number of equilibria on the grid versus the three regimes of Theorem 8.3."""
    alphas, betas = C.EXP4_ALPHA_GRID, C.EXP4_BETA_GRID
    counts = count_roots_grid(alphas, betas)
    margin = 0.02  # cells within this distance of a fold are excluded from the comparison (grid resolution)
    expected = np.ones_like(counts)
    near_fold = np.zeros_like(counts, dtype=bool)
    for i, b in enumerate(betas):
        if b > 1:
            af = bf.alpha_fold(b)
            expected[i] = np.where(np.abs(alphas) < af, 3, 1)
            near_fold[i] = np.abs(np.abs(alphas) - af) < margin
        else:
            near_fold[i] = (np.abs(b - 1) < 0.02) & (np.abs(alphas) < margin)
    mask = ~near_fold
    metrics = {
        "grid_cells": int(counts.size),
        "cells_compared": int(mask.sum()),
        "fraction_count_matches_theorem_8_3": float(np.mean(counts[mask] == expected[mask])),
        "max_roots": int(counts.max()),
        "cells_with_three_roots": int(np.sum(counts == 3)),
    }
    return metrics, counts


def stability_and_basins() -> pd.DataFrame:
    """Stability criterion phi'(m*) < 0 versus time integration of the tilt ODE from a grid of initial tilts."""
    points = [(0.0, 0.5), (0.4, 0.5), (0.0, 2.0), (0.3, 2.0), (-0.3, 2.0), (0.8, 2.0), (-0.8, 2.0), (0.0, 3.0), (1.0, 3.0), (0.1, 1.0)]
    rows = []
    for alpha, beta in points:
        roots = bf.equilibria(alpha, beta)
        stable = bf.classify(roots, beta)
        finals = np.array([bf.integrate_tilt(m0, alpha, beta, C.EXP4_LAMBDA, C.EXP4_T_END) for m0 in C.EXP4_M0_GRID])
        dist_stable = np.abs(finals[:, None] - roots[stable][None, :]).min(axis=1) if stable.any() else np.full(len(finals), np.inf)
        row = {
            "alpha": alpha,
            "beta": beta,
            "regime": bf.regime(alpha, beta),
            "n_roots": len(roots),
            "n_stable": int(stable.sum()),
            "roots": ";".join(f"{r:.6f}" for r in roots),
            "stable_flags": ";".join(str(bool(s)) for s in stable),
            "max_distance_final_to_nearest_stable_root": float(dist_stable.max()),
            "n_distinct_attractors": int(len(np.unique(np.round(finals, 5)))),
        }
        if len(roots) == 3:
            unstable = roots[~stable][0]
            row["basin_boundary_equals_unstable_root"] = bool(np.all((C.EXP4_M0_GRID < unstable) == (finals < unstable)))
            row["unstable_root"] = float(unstable)
        rows.append(row)
    return pd.DataFrame(rows)


def pitchfork() -> pd.DataFrame:
    """Sweep beta through 1 along alpha = 0: equilibria, stability and the branch value m_pm."""
    rows = []
    for b in np.round(np.linspace(0.6, 1.6, 21), 4):
        roots = bf.equilibria(0.0, float(b))
        stable = bf.phi_prime(roots, float(b)) <= 1e-9  # linearisation vanishes at the degenerate point beta = 1
        rows.append(
            {
                "beta": b,
                "n_roots": len(roots),
                "n_stable": int(stable.sum()),
                "max_stable_tilt": float(roots[stable].max()),
                "min_stable_tilt": float(roots[stable].min()),
            }
        )
    return pd.DataFrame(rows)


def normal_form_check() -> pd.DataFrame:
    """Exact roots of the tilt equation versus the roots of m^3 - 3(beta-1) m - 3 alpha = 0 near the cusp."""
    rows = []
    for b in C.EXP4_NORMAL_FORM_BETAS:
        for frac in (0.0, C.EXP4_NORMAL_FORM_ALPHA_FRAC):
            alpha = frac * bf.alpha_fold(float(b))
            exact, approx = bf.equilibria(alpha, float(b)), bf.normal_form_roots(alpha, float(b))
            err = np.abs(exact - approx).max() if len(exact) == len(approx) else np.nan
            rows.append(
                {
                    "beta": float(b),
                    "alpha": alpha,
                    "alpha_fold_exact": bf.alpha_fold(float(b)),
                    "alpha_fold_cubic": 2.0 * (float(b) - 1.0) ** 1.5 / 3.0,
                    "n_roots_exact": len(exact),
                    "n_roots_cubic": len(approx),
                    "max_root_error": err,
                    "max_abs_root": float(np.abs(exact).max()),
                    "relative_error": err / float(np.abs(exact).max()) if np.isfinite(err) else np.nan,
                }
            )
    return pd.DataFrame(rows)


def hysteresis(beta: float) -> tuple[dict, dict]:
    """Slow sweep of alpha (equivalently of the fundamental f) up and down at the fixed beta > 1."""
    af = bf.alpha_fold(beta)
    a_max, rate = C.EXP4_SWEEP_ALPHA_MAX, C.EXP4_SWEEP_RATE
    t_end = 2 * a_max / rate
    t_eval = np.linspace(0.0, t_end, 20001)
    out = {}
    for name, sign in (("up", 1.0), ("down", -1.0)):
        a_of_t = lambda t, s=sign: -s * a_max + s * rate * t  # noqa: E731
        sol = solve_ivp(
            lambda t, y: [2 * C.EXP4_LAMBDA * np.cosh(beta * y[0] + a_of_t(t)) * (np.tanh(beta * y[0] + a_of_t(t)) - y[0])],
            (0.0, t_end),
            [float(np.tanh(-sign * a_max))],
            t_eval=t_eval,
            method="LSODA",
            rtol=1e-9,
            atol=1e-11,
        )
        alpha_t, m_t = a_of_t(sol.t), sol.y[0]
        out[name] = (alpha_t, m_t)
    res = {"beta": beta, "alpha_fold": af, "sweep_rate": rate}
    for name, (alpha_t, m_t) in out.items():
        cross = np.flatnonzero(m_t[:-1] * m_t[1:] < 0)[0]
        res[f"jump_alpha_{name}"] = float(alpha_t[cross])
    res["hysteresis_width_in_alpha"] = res["jump_alpha_up"] - res["jump_alpha_down"]
    res["predicted_width_in_alpha"] = 2 * af
    f_b = bf.balanced_fundamental(C.EXP4_V0, C.EXP4_KAPPA, C.EXP4_C, C.EXP4_IOTA, C.EXP4_S_BAR)
    res["f_balanced"] = f_b
    res["window_half_width_in_f"] = C.EXP4_THETA * af / (C.EXP4_IOTA * C.EXP4_R)
    res["price_jump_at_fold"] = float(C.EXP4_R * (bf.equilibria(af - 1e-3, beta).max() - bf.equilibria(af - 1e-3, beta).min()))
    return res, out


def cross_check_two_camp_model(alpha_target: float, beta: float) -> dict:
    """Equilibria of the general reduced camp model with two camps at v0 +- r against the tilt equation."""
    f = bf.fundamental_of_alpha(alpha_target, C.EXP4_R, C.EXP4_IOTA, C.EXP4_THETA, C.EXP4_V0, C.EXP4_KAPPA, C.EXP4_C, C.EXP4_S_BAR)
    a, b = primitives_alpha_beta(f)
    assert abs(a - alpha_target) < 1e-12 and abs(b - beta) < 1e-12
    two = lambda x: np.array([x, x])  # noqa: E731
    model = cp.CampModel(
        two(C.EXP4_KAPPA),
        np.array([C.EXP4_V0 - C.EXP4_R, C.EXP4_V0 + C.EXP4_R]),
        two(C.EXP4_V_STD),
        two(C.EXP4_C),
        np.zeros(2),
        np.ones(2),
        two(C.EXP4_IOTA),
        two(f),
        C.EXP4_H,
        C.EXP4_THETA,
        C.EXP4_LAMBDA,
        C.EXP4_S_BAR,
    )
    pts = cp.find_logit_fixed_points(model, 60, 1e-10, np.random.default_rng(1))
    tilts = np.sort(pts[:, 1] - pts[:, 0])  # m = n(+) - n(-)
    exact = bf.equilibria(a, b)
    return {
        "alpha": a,
        "beta": b,
        "n_fixed_points_camp_model": len(tilts),
        "n_roots_tilt_equation": len(exact),
        "max_abs_difference": float(np.abs(tilts - exact).max()) if len(tilts) == len(exact) else float("nan"),
    }


def main() -> None:
    f_b = bf.balanced_fundamental(C.EXP4_V0, C.EXP4_KAPPA, C.EXP4_C, C.EXP4_IOTA, C.EXP4_S_BAR)
    alpha_b, beta = primitives_alpha_beta(f_b)
    print("beta", beta, "alpha at f_b", alpha_b)
    assert abs(alpha_b) < 1e-12

    pd_metrics, counts = phase_diagram()
    print(pd_metrics)
    basins = stability_and_basins()
    save_table(basins, "exp4_stability_basins")
    fork = pitchfork()
    save_table(fork, "exp4_pitchfork")
    nf = normal_form_check()
    save_table(nf, "exp4_normal_form")
    hyst, paths = hysteresis(beta)
    print(hyst)
    cross = pd.DataFrame([cross_check_two_camp_model(a, beta) for a in (0.0, 0.2, -0.4, 0.8)])
    save_table(cross, "exp4_camp_model_cross_check")
    print(basins.drop(columns=["roots", "stable_flags"]))
    print(nf)
    print(cross)
    save_metrics(
        {
            "phase_diagram": pd_metrics,
            "hysteresis": hyst,
            "beta": beta,
            "alpha_at_balanced_fundamental": alpha_b,
            "attainability_bound_kappa_v0_minus_r": C.EXP4_KAPPA * (C.EXP4_V0 - C.EXP4_R),
            "s_bar": C.EXP4_S_BAR,
        },
        "exp4_metrics",
    )

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    ax[0].pcolormesh(C.EXP4_ALPHA_GRID, C.EXP4_BETA_GRID, counts, cmap="Blues", shading="auto", vmin=0, vmax=4)
    bb = np.linspace(1.0005, C.EXP4_BETA_GRID.max(), 400)
    af = np.array([bf.alpha_fold(b) for b in bb])
    ax[0].plot(af, bb, "r-", label=r"$\pm\alpha_{fold}(\beta)$")
    ax[0].plot(-af, bb, "r-")
    ax[0].plot(0, 1, "ko", label="cusp (0,1)")
    ax[0].set(xlabel=r"$\alpha$", ylabel=r"$\beta$", title="Number of equilibria (1 light, 3 dark)")
    ax[0].legend()
    mm = np.linspace(-0.999, 0.999, 2000)
    for b, ls in ((0.7, ":"), (1.0, "--"), (2.0, "-")):
        a_of_m = np.arctanh(mm) - b * mm
        ax[1].plot(a_of_m, mm, ls, label=rf"$\beta={b}$")
    ax[1].set(xlabel=r"$\alpha$", ylabel="equilibrium tilt m", title="Equilibrium tilts (all roots)", xlim=(-2, 2))
    ax[1].legend()
    for name, (alpha_t, m_t) in paths.items():
        ax[2].plot(alpha_t, m_t, label=f"sweep {name}")
    ax[2].axvline(hyst["alpha_fold"], color="gray", ls=":")
    ax[2].axvline(-hyst["alpha_fold"], color="gray", ls=":")
    ax[2].set(xlabel=r"$\alpha$ (fundamental $f$)", ylabel="tilt m", title=rf"Hysteresis, $\beta={beta:g}$")
    ax[2].legend()
    fig.tight_layout()
    save_figure(fig, "exp4_phase_diagram")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for alpha, c in ((0.0, "C0"), (0.3, "C1"), (0.8, "C2")):
        for m0 in C.EXP4_M0_GRID[::4]:
            sol = solve_ivp(
                lambda t, y, a=alpha: [bf.tilt_rhs(y[0], a, beta, C.EXP4_LAMBDA)],
                (0, 15),
                [m0],
                t_eval=np.linspace(0, 15, 200),
                method="LSODA",
            )
            ax[0].plot(sol.t, sol.y[0], color=c, alpha=0.6)
    ax[0].set(xlabel="t", ylabel="m", title=rf"Tilt dynamics, $\beta={beta:g}$, $\alpha=0,0.3,0.8$")
    ax[1].plot(fork["beta"], fork["max_stable_tilt"], "o-", label="stable (bull)")
    ax[1].plot(fork["beta"], fork["min_stable_tilt"], "s-", label="stable (bear)")
    ax[1].set(xlabel=r"$\beta$", ylabel="stable tilt", title=r"Pitchfork at $\alpha=0$")
    ax[1].legend()
    fig.tight_layout()
    save_figure(fig, "exp4_dynamics_pitchfork")


if __name__ == "__main__":
    main()
