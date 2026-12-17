# Results: Equilibrium Prices in Heterogeneous Financial Markets: A Free Energy Approach

Paper: Carlos García-Azpeitia, *Equilibrium Prices in Heterogeneous Financial Markets: A Free Energy Approach*
(arXiv:2612.26053, 2026).

The paper is analytical and reports no numerical tables; each experiment verifies a statement of the paper
(theorem, lemma, corollary) on a synthetic CARA–Gaussian population. A statement counts as *reproduced* when the
numerical check holds to the stated tolerance, with the parameters in `src/config.py`. All numbers below are
read from the files of `results/` written by the final run of `python -m exp.expN` (Exp 5 with `--full`).

## Exp 1 – Exogenous-valuation market (Theorem 3.5, Lemma 4.1, Theorem 4.2 / Corollary 4.3)

Setup: 3 types, Gaussian valuation laws (9 Gauss–Hermite nodes each), holdings grid `[-14, 14]` with spacing 0.08,
explicit-Euler finite-volume Fokker–Planck scheme with a Scharfetter–Gummel flux, price updated every step as the population mean
reservation price, cleared Gaussian start (mean `s_bar = 0.5`), `theta = 0.5`. Files: `exp1_checks.json`,
`exp1_theta_study.csv`, `exp1_diagnostics.png`, `exp1_equilibrium_law.png`.

| Check | Paper statement | Result (`theta` = 0.25 / 0.5 / 1.0) | Verdict |
|---|---|---|---|
| Free energy `F1°` decreases | `dF1°/dt = -D_q <= 0` | max per-record increase −2.2e−15 / −2.8e−14 / −3.3e−15 (none); `F1°` −0.386→−0.920 / −0.741→−1.149 / −1.450→−1.781 | reproduced |
| Dissipation vanishes at rest | `D_q -> 0` | final `D_q` ≈ 1.1e−15 for all `theta` | reproduced |
| KL to Boltzmann law at the current price | decays to 0 | 2.39→4.5e−15 / 0.94→2.3e−15 / 0.40→1.0e−15 | reproduced |
| Clearing price | `p_* = (Σ κ ṽ n − s̄)/Σ κ n` = 1.26087 | simulated final price 1.25964 / 1.26025 / 1.26056 (abs. error 1.2e−3 / 6.2e−4 / 3.1e−4, i.e. ≤ 0.1%) | reproduced |
| Price independent of `theta` | yes | closed form identical; simulated prices spread by 9.2e−4 across `theta` | reproduced |
| Fibre law Gaussian `N(κ(v−p_*), θκ)` | variance `θκ` | max fibre-variance relative error 1.1e−13 / 2.2e−15 / 8.8e−13; max fibre-mean error 2.5e−3 / 1.2e−3 / 6.2e−4 | reproduced |
| Spread grows with `theta` | yes | mean fibre std 0.536 / 0.758 / 1.072 (ratio largest/smallest `theta` = 2.000 = √4) | reproduced |
| Demand strictly decreasing, unique crossing | Lemma 4.1 | strictly decreasing on the 61-point price grid; brentq crossing 1.2608696 = closed form 1.2608696 | reproduced |
| Derivative identity `dE[q]/dp = −Var/θ` | Lemma 4.1 | max error 6.6e−13 (central difference, step 1e−3) | reproduced |
| Closed forms `Z`, demand | Def. 3.2, Cor. 4.3 | log-partition error 1.4e−15; demand error 6.7e−16 | reproduced |

## Exp 2 – Endogenous-type market: coupled trading, migration and clearing (Theorem 6.6)

Setup: 3 camps, frozen Gaussian valuation laws, implicit clearing price solved at each step (Eq. 56), operator
splitting of trading and logit migration. Two regimes: no chasing (constant chartist targets) and chasing
(`Phi(p,a) = p`, `c(a) = 3`). Files: `exp2_metrics.json`, `exp2_regimes.csv`, `exp2_dynamics.png`,
`exp2_dissipations.png`.

| Check | Paper statement | No chasing | Chasing | Verdict |
|---|---|---|---|---|
| (i) energy balance | `dF2°/dt = −D_q − D_n + ṗ ∂F2°/∂p` | median abs. residual 1.4e−14; max 3.2e−3 | median 1.1e−13; max 2.1e−2 | partially reproduced (the median residual is at round-off; the maximum is larger and its cause was not isolated) |
| (ii) monotone descent without chasing | `F2°` decreasing | max per-record increase 6.7e−16, fraction of records with an increase 0; `F2°` −0.953→−1.426 | — | reproduced |
| Power term | zero without chasing | 0 | max +1.21, min −0.069 | reproduced |
| Free energy can rise with chasing | possible | — | max per-record increase 8.97e−3 (1.2% of records), `F2°` −0.568→−0.619 | reproduced |
| (iii) rest point: dissipations | `D_q = D_n = 0` | 1.1e−29, 1.9e−28 | 4.7e−26, 9.5e−27 | reproduced |
| (iii) Boltzmann holding law | max fibre-mean error / variance error vs `θκ` | 6.4e−15 / 2.6e−15 | 3.1e−13 / 7.8e−15 | reproduced |
| (iii) logit fixed point (independent iteration) | `n ∝ exp(−E/θ)` | max abs. difference 1.8e−4 | 3.5e−5 | reproduced (`max |dn/dt|` at the end is 1.6e−14 without chasing and 9.5e−14 with chasing) |
| Clearing at the end | mean holding = `s_bar` | max deviation 5.6e−4 | 1.7e−4 | reproduced |
| Final price | — | 1.2917 | 0.8023 | — |

The chasing regime reaches a rest point (`D_q`, `D_n` ≈ 0, logit fixed point) in this run, with `F2°` rising along
the way; no periodic orbit was observed. Stability of the full dynamics is open in the paper, so this is an empirical
observation for one parameter set.

## Exp 3 – Adiabatic limit: reduced migration equation (Theorems 7.3, 8.1(ii))

Setup: 3 camps, reduced energy `Ê` at the clearing price `p_*(n)`, reduced migration equation (68), logit map
`T` (76). Files: `exp3_metrics.json`, `exp3_regimes.csv`, `exp3_fixed_points.csv`,
`exp3_multistart_rest_points.csv`, `exp3_herd_sweep.csv`, `exp3_reduced_dynamics.png`.

| Check | Paper statement | Result | Verdict |
|---|---|---|---|
| Energy balance | `dF̂2°/dt = −D̂_n + ṗ ∂F2°/∂p` | max abs. residual 2.2e−10 (no chasing), 1.4e−10 (chasing) | reproduced |
| Descent without chasing | monotone | max per-record increase 2.2e−16, no record with an increase; `F̂2°` −1.210→−1.425 | reproduced |
| Chasing | descent may fail | `F̂2°` increases in 27.2% of records (max 2.4e−3); max power term 1.04 | reproduced |
| Rest at logit fixed points | `n ∝ exp(−Ê/θ)` | `D̂_n` at the end 1.8e−31; difference to the logit fixed point 5.6e−16 (no chasing), 3.3e−16 (chasing) | reproduced |
| Multi-start rest points vs map `T` | coincide | 12 random starts reach the same rest point (price 1.29206), max difference to a fixed point 1.1e−15, monotone `F̂2°` in all 12 | reproduced |
| Equilibrium for every `h >= 0` | Theorem 8.1(ii) | on 49 herd weights in [0, 12] the fixed-point search found at least one equilibrium with positive price for all (29 values with 1 fixed point, 15 with 3, 5 with 5; min price 0.653; max residual 4.8e−13) | reproduced |
| Single equilibrium at `h = 1`, stable | — | one fixed point, price 1.29206, max real part of the Jacobian eigenvalues −2.35 | observation |

The number of equilibria for more than two camps is not characterized by the paper; the counts above are empirical.

## Exp 4 – Two-camp bull/bear bifurcation (Lemma 8.2, Theorem 8.3)

Setup: `v0 = 2`, `r = 0.5`, `κ = 1`, `c = 2`, `ι = 1`, `h = 3`, `θ = 0.5`, `s_bar = 0.5` (attainability bound
`κ(v0 − r) = 1.5`), so `β = 2`. Files: `exp4_metrics.json`, `exp4_stability_basins.csv`, `exp4_pitchfork.csv`,
`exp4_normal_form.csv`, `exp4_camp_model_cross_check.csv`, `exp4_phase_diagram.png`,
`exp4_dynamics_pitchfork.png`.

| Check | Paper statement | Result | Verdict |
|---|---|---|---|
| Number of equilibria on the (α, β) grid | 1 outside the cusp, 3 inside, per Theorem 8.3 | 401 × 301 grid, 119,116 of 120,701 cells compared (cells near a fold curve are excluded): agreement 100%; 22,820 cells with three roots | reproduced |
| Stability | stable iff `β(1−m²) − 1 < 0` | stable/unstable/stable triple in the three-root regime; ODE from 39 initial tilts reaches only stable roots, basin boundary equals the unstable root in every three-root case (5 of 5) | reproduced |
| Pitchfork at `β = 1`, `α = 0` | single `m = 0` for `β <= 1`, symmetric pair for `β > 1` | β ≤ 1.00: one root `m = 0`; β = 1.05: stable tilts ±0.371, rising to ±0.891 at β = 1.6 | reproduced |
| Fold curve | `α_fold = √(β(β−1)) − artanh(√(1−1/β))`, cusp (0, 1) | fold at β = 2: 0.5328; the phase diagram shows the curves meeting at (0, 1) | reproduced |
| Normal form `m³ − 3(β−1)m − 3α = 0` | leading order near the cusp | at β = 1.02 / 1.05 / 1.10 the relative root error is 1.8–2.0% / 4.5–4.9% / 8.9–9.8%, growing with `β − 1` as expected for a leading-order expansion | reproduced |
| Two-camp reduced model vs full camp model | `m = tanh(βm+α)` | max abs. difference of fixed points 8.0e−16 over the four cross-check points | reproduced |
| Hysteresis in the fundamental | jump at the fold when `f` is swept | sweep rate 0.002: jump at α = ±0.553 (fold 0.533), width in α 1.107 vs 1.066 predicted; balanced fundamental `f_b = 2.5`, price jump at the fold 0.856 | reproduced (the 3.8% excess over the quasi-static width is the finite sweep rate) |

## Exp 5 – Finite-N market with private inference noise (Section 2, Remark 2.2)

Setup: 3 types, `theta = 0.5`, Euler–Maruyama with `dt = 0.01` up to `T = 40` (price averaged after `T = 20`),
price set at each step by the finite-market clearing rule, `N` = 100 … 100,000 on a half-decade ladder, 20 seeds per
`N`. Files: `exp5_metrics.json`, `exp5_scaling_by_N.csv`, `exp5_scaling.png`, `exp5_equilibrium_law.png`. Runtime of
the full ladder: 199 s.

| Check | Paper statement | Result | Verdict |
|---|---|---|---|
| Mean holding stays at `s_bar` | cleared market | max abs. deviation over all runs and times 8.9e−16 | reproduced |
| Price fluctuations | `O(N^(−1/2))` | log–log slope of the price rms error vs `N`: −0.501; of the price std in time: −0.501; of the price variance: −1.002 | reproduced |
| Price converges to `p_*` | closed form 1.26087 | rms deviation from the empirical-type-weight `p_*`: 0.0357 (`N` = 100) → 0.00120 (`N` = 100,000); time-averaged price vs population `p_*`: slope −0.48 | reproduced |
| Per-fibre law converges to Boltzmann law | `N(κ(v−p_*), θκ)` | standardized holdings: mean 7.0e−5 and variance 1.004 at `N` = 100,000; KL (histogram) 0.148 → 1.85e−4, slope −0.997, against the finite-sample bias of a perfect Gaussian sample of 1.95e−4 at `N` = 100,000 | reproduced |

The KL divergence of the largest ladder values equals the binning/finite-sample bias of a perfect sample
(`kl_perfect_sample_bias`), so the Boltzmann-law mismatch is below what the sample size can resolve; the slope of the
excess over that bias is not informative (≈ 0, `exp5_metrics.json`).

## Deviations from the paper

- **Parameters.** The paper specifies no numerical values; all populations, temperatures, supplies, weights, initial
  laws, grids, horizons, time steps, ladders and seeds are illustrative choices that satisfy the paper's inequalities
  (positivity, attainability). They are listed with their roles in `src/config.py`.
- **Data.** All experiments use synthetic populations generated by `data/generate_synthetic.py`; the paper contains
  no market data, so no data provider is involved.
- **Exp 1 numerical scheme.** The Fokker–Planck equation is solved by an explicit finite-volume scheme (Scharfetter–Gummel flux) on a truncated grid with
  Gauss–Hermite nodes for the valuation laws. The simulated price differs from the closed form by up to 0.1% and the
  mean holding by up to 1.4e−3, shrinking with larger `theta`; the numerical cause was not identified.
- **Exp 2 energy balance.** The balance is verified with a time-stepped operator-splitting scheme; its maximum residual (3.2e−3 without
  chasing, 2.1e−2 with chasing) is larger than round-off; the cause was not isolated.
- **Exp 5 KL estimator.** The KL divergence between the empirical and Boltzmann holding laws is a histogram estimate
  with 40 bins on standardized, pooled holdings, so it has a positive finite-sample bias of about
  (bins − 1)/(2N); the bias of a perfect sample is reported next to it.
- **Chartist target.** Only the memoryless target `Phi(p,a)` is implemented (a moving-average target is left open
  in the paper).

## Not reproduced

- Stability of rest points under the full dynamics (Exp 2) is stated as open in the paper; only one empirical run
  per regime is reported, not a stability analysis.
- Utilities beyond CARA–Gaussian (behavioural shaping terms `B`) are not simulated, since the paper provides closed
  forms only for the CARA–Gaussian case.
- The optional comparison of the finite-N system with the deterministic population Fokker–Planck solution in Exp 5
  is not run; the closed-form Boltzmann law is the reference limit.
