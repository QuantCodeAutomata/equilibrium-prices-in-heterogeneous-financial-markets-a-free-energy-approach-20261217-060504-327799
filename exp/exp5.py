"""Exp 5: finite-N agent-based market with private inference noise; propagation of chaos to the Boltzmann limit
(Sec. 2.1, 2.3, Remark 2.2, Corollary 4.3).

Run: python -m exp.exp5 [--full]   (--full selects the paper-level ladder and repetitions of src/config.py)
"""

import argparse
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.generate_synthetic import sample_traders
from exp.common import save_figure, save_metrics, save_table
from src import cara_gaussian as cg
from src import config as C
from src import particles as pt

RECORD_EVERY = 10  # record the price and mean holding every RECORD_EVERY Euler-Maruyama steps


def run_one(n_traders: int, seed: int) -> tuple[dict, dict, float, np.ndarray]:
    """One finite-N market run: summary row, simulation output, population price, standardized final holdings."""
    rng = np.random.default_rng(seed)
    types, v, q0 = sample_traders(
        n_traders, C.EXP5_KAPPA, C.EXP5_V_MEAN, C.EXP5_V_STD, C.EXP5_N_TYPE, C.EXP5_S_BAR, C.EXP5_INIT_STD, rng
    )
    kappa_i = C.EXP5_KAPPA[types]
    p_pop = cg.clearing_price(C.EXP5_KAPPA, C.EXP5_V_MEAN, C.EXP5_N_TYPE, C.EXP5_S_BAR)
    p_emp = pt.empirical_clearing_price(kappa_i, v, C.EXP5_S_BAR)
    out = pt.simulate_finite_market(kappa_i, v, q0, C.EXP5_THETA, C.EXP5_DT, C.EXP5_T_END, rng, RECORD_EVERY)
    price = out["price"][out["t"] >= C.EXP5_T_BURN]
    z = pt.standardized_holdings(out["q"], kappa_i, v, p_emp, C.EXP5_THETA)
    row = {
        "N": n_traders,
        "seed": seed,
        "max_abs_mean_holding_minus_s_bar": float(np.abs(out["mean_holding"] - C.EXP5_S_BAR).max()),
        "price_rms_vs_empirical_p_star": float(np.sqrt(np.mean((price - p_emp) ** 2))),
        "price_std_in_time": float(price.std()),
        "abs_time_mean_price_minus_population_p_star": float(abs(price.mean() - p_pop)),
        "abs_empirical_p_star_minus_population_p_star": abs(p_emp - p_pop),
        "kl_to_boltzmann": pt.histogram_kl_to_normal(z, C.EXP5_N_BINS),
        "kl_perfect_sample_bias": (C.EXP5_N_BINS - 1) / (2.0 * n_traders),
        "z_mean": float(z.mean()),
        "z_var": float(z.var()),
    }
    for a in range(len(C.EXP5_KAPPA)):
        row[f"type{a}_mean_z"] = float(z[types == a].mean())
        row[f"type{a}_var_z"] = float(z[types == a].var())
    return row, out, p_pop, z


def slope(x: np.ndarray, y: np.ndarray) -> float:
    """Least-squares slope of log y on log x."""
    return float(np.polyfit(np.log(x), np.log(y), 1)[0])


def main(full: bool) -> None:
    ladder = C.EXP5_N_LADDER_PAPER if full else C.EXP5_N_LADDER_RUN
    n_seeds = C.EXP5_SEEDS_PAPER if full else C.EXP5_SEEDS_RUN
    rows, main_out, main_z, p_pop = [], None, None, None
    t0 = time.time()
    for n in ladder:
        for s in range(n_seeds):
            row, out, p_pop, z = run_one(int(n), C.SEED + 1000 * int(n) + s)
            rows.append(row)
            if n == C.EXP5_MAIN_N and s == 0:
                main_out, main_z = out, z
        print(f"N={n} done, elapsed {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    agg = df.drop(columns="seed").groupby("N").mean().reset_index()
    save_table(agg, "exp5_scaling_by_N")

    n_arr = agg["N"].to_numpy(float)
    rms = agg["price_rms_vs_empirical_p_star"].to_numpy()
    kl_excess = (agg["kl_to_boltzmann"] - agg["kl_perfect_sample_bias"]).to_numpy()
    big = n_arr >= 1000
    metrics = {
        "ladder": [int(n) for n in ladder],
        "n_seeds": n_seeds,
        "p_star_population": p_pop,
        "slope_price_rms_vs_N": slope(n_arr, rms),
        "slope_price_variance_vs_N": 2 * slope(n_arr, rms),
        "slope_price_std_in_time_vs_N": slope(n_arr, agg["price_std_in_time"].to_numpy()),
        "slope_time_mean_price_error_vs_N": slope(n_arr, agg["abs_time_mean_price_minus_population_p_star"].to_numpy()),
        "slope_kl_vs_N": slope(n_arr[big], agg["kl_to_boltzmann"].to_numpy()[big]),
        "slope_kl_excess_over_binning_bias_vs_N": slope(n_arr[big], kl_excess[big].clip(1e-12)),
        "max_abs_mean_holding_minus_s_bar": float(df["max_abs_mean_holding_minus_s_bar"].max()),
        "largest_N": int(n_arr.max()),
        "largest_N_price_rms": float(rms[-1]),
        "largest_N_kl": float(agg["kl_to_boltzmann"].iloc[-1]),
        "largest_N_kl_perfect_sample_bias": float(agg["kl_perfect_sample_bias"].iloc[-1]),
        "largest_N_z_mean": float(agg["z_mean"].iloc[-1]),
        "largest_N_z_var": float(agg["z_var"].iloc[-1]),
        "runtime_seconds": time.time() - t0,
    }
    save_metrics(metrics, "exp5_metrics")
    print(agg.to_string())
    print(metrics)

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    ax[0].loglog(n_arr, rms, "o-", label="RMS price fluctuation")
    ax[0].loglog(n_arr, rms[0] * np.sqrt(n_arr[0] / n_arr), "k--", label=r"$N^{-1/2}$")
    ax[0].set(xlabel="N", ylabel=r"RMS$(p_t-p_*^{N})$", title="Price fluctuations")
    ax[0].legend()
    ax[1].loglog(n_arr, agg["kl_to_boltzmann"], "o-", label="KL(empirical || Boltzmann)")
    ax[1].loglog(n_arr, agg["kl_perfect_sample_bias"], "k--", label="binning bias of an exact sample")
    ax[1].set(xlabel="N", ylabel="KL", title="Holding law vs Boltzmann")
    ax[1].legend()
    if main_out is not None:
        ax[2].plot(main_out["t"], main_out["price"], label=r"$\bar w_t$ (price)")
        ax[2].axhline(p_pop, color="k", ls="--", label=r"$p_*$")
        ax[2].plot(main_out["t"], main_out["mean_holding"], label="mean holding")
        ax[2].axhline(C.EXP5_S_BAR, color="gray", ls=":", label=r"$\bar s$")
        ax[2].set(xlabel="t", title=f"N={C.EXP5_MAIN_N}")
        ax[2].legend()
    fig.tight_layout()
    save_figure(fig, "exp5_scaling")

    if main_z is not None:
        fig, ax = plt.subplots(figsize=(5.5, 4))
        ax.hist(main_z, bins=80, range=(-4, 4), density=True, alpha=0.6, label=f"N={len(main_z)}")
        grid = np.linspace(-4, 4, 400)
        ax.plot(grid, np.exp(-(grid**2) / 2) / np.sqrt(2 * np.pi), "k-", label="N(0,1)")
        ax.set(xlabel=r"$(q-\kappa(v-p_*))/\sqrt{\theta\kappa}$", ylabel="density", title="Standardized final holdings")
        ax.legend()
        save_figure(fig, "exp5_equilibrium_law")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="use the paper-level configuration")
    main(parser.parse_args().full)
