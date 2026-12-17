# Guide for coding agents

Implements numerical checks of *Equilibrium Prices in Heterogeneous Financial Markets: A Free Energy Approach*
(C. García-Azpeitia, arXiv:2612.26053): trading Fokker–Planck dynamics under market clearing, logit migration of
types, the adiabatic reduction, the two-camp cusp bifurcation and a finite-N particle market, all in the
CARA–Gaussian case. Everything is synthetic; no market data and no API keys are used.

## Layout
- `src/` flat modules; `src/config.py` holds all parameters as module-level variables (paper-level and executed
  values of Exp 5 as `*_PAPER` / `*_RUN`)
- `data/generate_synthetic.py` synthetic populations (the only data code); `data/__init__.py` is empty
- `exp/exp1.py` … `exp/exp5.py` experiment scripts, `exp/common.py` output helpers
- `tests/` pytest files; `results/` aggregate tables, metrics, static `.png` figures and `RESULTS.md`

## Commands
- Setup: `pip install -r requirements.txt`
- Tests: `python -m pytest`; `python -m pytest -m "not market_data"` selects the same tests, since no test uses market data
- Experiments (from the repository root): `python -m exp.exp1`, `exp2`, `exp3`, `exp4`, and
  `python -m exp.exp5 --full` (the full paper-level configuration; the default run uses the same values)
- Everything: `bash reproduce.sh`

## Conventions
- Parameters only in `src/config.py`; no sys.path edits; experiments call `src/` functions with their signatures.
- Data only through `data/`; never write time series (.csv/.json/.npy/.html, etc.) to the repository, only
  aggregate metrics and static figures in `results/`.
- Experiment commands overwrite the files in `results/`; after a rerun, check the numbers and verdicts in
  `results/RESULTS.md` against the new files and update them by hand.
