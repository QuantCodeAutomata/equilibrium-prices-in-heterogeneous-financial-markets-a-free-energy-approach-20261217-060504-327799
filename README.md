# Equilibrium Prices in Heterogeneous Financial Markets: A Free Energy Approach

Replication of the numerical experiments of *Equilibrium Prices in Heterogeneous Financial Markets: A Free Energy
Approach*, Carlos García-Azpeitia (arXiv:2612.26053, 2026).

The paper models a market as a population of agents heterogeneous in holdings `q`, valuations `v` and types `a`,
coupled through one market-clearing price, and derives a free energy that the dynamics descends. This repository
checks its statements numerically in the CARA–Gaussian case (`U = q(v-p) - q²/(2κ)`, `w = v - q/κ`).
The paper gives no numerical parameter values; every parameter in `src/config.py` is an illustration chosen to
satisfy the inequalities stated in the paper. All experiments use synthetic populations, so no market data or API
key is needed.

| Experiment | Script | Content |
|---|---|---|
| 1 | `exp/exp1.py` | Exogenous-valuation market: trading Fokker–Planck equation under clearing, free-energy descent (Thm 3.5), Boltzmann equilibrium and closed-form price (Thm 4.2, Cor. 4.3), demand curve (Lemma 4.1), temperature study |
| 2 | `exp/exp2.py` | Endogenous-type market: coupled trading, logit migration and implicit clearing price; energy balance and rest points (Thm 6.6); no-chasing vs chasing |
| 3 | `exp/exp3.py` | Adiabatic limit: reduced migration equation, reduced free-energy descent (Thm 7.3), logit fixed points, herd-weight sweep (Thm 8.1(ii)) |
| 4 | `exp/exp4.py` | Two-camp bull/bear bifurcation: tilt equation `m = tanh(βm+α)`, fold curves, cusp, pitchfork, normal form, hysteresis (Thm 8.3) |
| 5 | `exp/exp5.py` | Finite-N market with private inference noise: propagation of chaos and `N^(-1/2)` price fluctuations (Sec. 2, Remark 2.2) |

## Layout

- `src/` – model code: `config.py` (all parameters), `cara_gaussian.py`, `fokker_planck.py`, `exogenous_market.py`,
  `camps.py`, `full_dynamics.py`, `bifurcation.py`, `particles.py`
- `data/generate_synthetic.py` – valuation quadrature, type laws and trader samples
- `exp/` – experiment scripts `exp1` … `exp5`, shared output helpers in `common.py`
- `tests/` – unit tests of `src/` (`test_src.py`) and tests of the experiment workflows (`test_experiments.py`)
- `results/` – aggregate tables, metrics, static figures, and `RESULTS.md` (comparison with the paper)

## Usage

```bash
pip install -r requirements.txt
python -m pytest                 # all tests (synthetic data only)
python -m exp.exp1               # likewise exp2, exp3, exp4
python -m exp.exp5 --full        # N = 10^2 … 10^5, 20 seeds per N (about 3.5 minutes)
bash reproduce.sh                # tests and all experiments
```

Every experiment runs its full configuration; `--full` for Exp 5 selects the same values as the default run.
Results are written to `results/`.
