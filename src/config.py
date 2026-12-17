"""All experiment parameters. The paper gives no numerical values; every value below is a
CARA-Gaussian illustration chosen to satisfy the paper's stated inequalities (positivity, attainability)."""

import numpy as np

SEED = 12345  # base random seed for all stochastic runs (not specified in the paper)

# ---------------------------------------------------------------- Exp 1: exogenous-valuation market (Part I)
EXP1_KAPPA = np.array([0.5, 1.0, 2.0])  # responsiveness kappa(a)=1/(gamma sigma^2), Sec. 4 (values not specified in the paper)
EXP1_V_MEAN = np.array([1.0, 1.5, 2.0])  # type-mean valuation v~(a) (not specified in the paper)
EXP1_V_STD = np.array([0.3, 0.4, 0.2])  # std of Gaussian valuation law mu(v|a) (not specified in the paper)
EXP1_N_TYPE = np.array([0.3, 0.4, 0.3])  # type law n(a), sums to 1 (not specified in the paper)
EXP1_S_BAR = 0.5  # net supply per trader s_bar > 0, below sum_a kappa v~ n = 1.95 (attainability, Sec. 4)
EXP1_THETA = 0.5  # temperature theta of the main run (not specified in the paper)
EXP1_THETAS = np.array([0.25, 0.5, 1.0])  # temperatures of the theta-invariance study (not specified in the paper)
EXP1_N_QUAD = 9  # Gauss-Hermite nodes per valuation law (numerical choice)
EXP1_Q_HALF_WIDTH = 14.0  # holdings grid is [-L, L] (numerical choice; decay H1 checked on the grid)
EXP1_Q_SPACING = 0.08  # holdings grid spacing dq (numerical choice)
EXP1_INIT_STD = 1.0  # std of the Gaussian initial holding law rho_0, mean s_bar (cleared start; not specified in the paper)
EXP1_T_END = 30.0  # integration horizon, in units of the relaxation time kappa (numerical choice)
EXP1_N_RECORD = 300  # number of diagnostic records along the run
EXP1_PRICE_GRID = np.linspace(0.0, 3.0, 61)  # prices for the demand curve (Lemma 4.1)
EXP1_FD_STEP = 1e-3  # step of the central finite difference in p for the derivative identity

# ---------------------------------------------------------------- Exp 2: endogenous-type market (Sec. 6)
EXP2_KAPPA = np.array([1.0, 1.2, 0.8])  # responsiveness kappa(a) per camp (not specified in the paper)
EXP2_V_MEAN = np.array([1.0, 1.6, 2.2])  # type-mean valuation v~(a) (not specified in the paper)
EXP2_V_STD = np.array([0.3, 0.3, 0.3])  # std of Gaussian valuation law mu(v|a), frozen (not specified in the paper)
EXP2_C_NO_CHASE = np.array([0.4, 0.8, 0.0])  # chartist weights c(a) when the target does not chase the price
EXP2_PHI_CONST = np.array([1.2, 1.8, 1.6])  # constant chartist targets Phi(p,a) in the no-chasing regime
EXP2_C_CHASE = np.array([0.4, 1.2, 0.0])  # chartist weights c(a) with Phi(p,a)=p (chasing regime)
EXP2_IOTA = np.array([0.5, 0.3, 0.4])  # fundamental weights iota(a) (not specified in the paper)
EXP2_FUND = np.array([1.4, 1.5, 1.7])  # fundamentals f(a) (not specified in the paper)
EXP2_H = 1.0  # herd weight h (not specified in the paper)
EXP2_THETA = 0.5  # temperature theta (not specified in the paper)
EXP2_LAMBDA = 1.0  # base switching rate lambda (not specified in the paper)
EXP2_S_BAR = 0.4  # net supply, below min_a kappa v~ = 1.0 (attainability, Sec. 6)
EXP2_N0 = np.array([0.6, 0.3, 0.1])  # initial type law n_0, positive on every camp (not specified in the paper)
EXP2_N_QUAD = 7  # Gauss-Hermite nodes per valuation law (numerical choice)
EXP2_Q_HALF_WIDTH = 10.0  # holdings grid half width (numerical choice)
EXP2_Q_SPACING = 0.1  # holdings grid spacing (numerical choice)
EXP2_INIT_STD = 0.8  # std of Gaussian initial holding law, mean s_bar (cleared start)
EXP2_T_END = 60.0  # integration horizon (numerical choice)
EXP2_N_RECORD = 3000  # number of diagnostic records
EXP2_DT_FRACTION = 0.5  # fraction of the explicit stability limit used as time step (numerical choice)
EXP2_INIT_CAMP_OFFSET = np.array([1.0, -0.5, -1.0])  # per-camp offsets of the initial mean holding, re-centred so the market starts cleared (not specified in the paper)
EXP2_PRICE_TOL = 1e-12  # tolerance of the implicit clearing-price solve, Eq. (56)

# ---------------------------------------------------------------- Exp 3: adiabatic limit (Sec. 7-8)
EXP3_KAPPA = np.array([1.0, 1.2, 0.8])  # responsiveness kappa(a) (not specified in the paper)
EXP3_V_MEAN = np.array([1.0, 1.6, 2.2])  # type-mean valuation v~(a) (not specified in the paper)
EXP3_V_STD = np.array([0.3, 0.3, 0.3])  # valuation-law std (not specified in the paper)
EXP3_C = np.array([0.4, 0.8, 0.0])  # chartist weights c(a), no chasing: Phi constant
EXP3_PHI_CONST = np.array([1.2, 1.8, 1.6])  # constant chartist targets (no-chasing regime)
EXP3_C_CHASE = np.array([0.4, 1.2, 0.0])  # chartist weights with Phi(p,a)=p
EXP3_IOTA = np.array([0.5, 0.3, 0.4])  # fundamental weights iota(a)
EXP3_FUND = np.array([1.4, 1.5, 1.7])  # fundamentals f(a)
EXP3_H = 1.0  # herd weight for the descent experiment
EXP3_THETA = 0.5  # temperature
EXP3_LAMBDA = 1.0  # base switching rate
EXP3_S_BAR = 0.4  # net supply, below min_a kappa v~ = 1.0
EXP3_N0 = np.array([0.6, 0.3, 0.1])  # initial type law
EXP3_T_END = 60.0  # integration horizon of the reduced migration equation
EXP3_H_SWEEP = np.linspace(0.0, 12.0, 49)  # herd weights for the existence sweep (Theorem 8.1(ii))
EXP3_N_STARTS = 60  # random starting points of the fixed-point search per herd weight
EXP3_FP_TOL = 1e-10  # residual tolerance of a logit fixed point

# ---------------------------------------------------------------- Exp 4: two-camp bull/bear bifurcation (Sec. 8.2)
EXP4_V0 = 2.0  # mean valuation v0, camps have v0 +- r (not specified in the paper)
EXP4_R = 0.5  # valuation half-gap r > 0
EXP4_KAPPA = 1.0  # shared responsiveness
EXP4_C = 2.0  # chartist weight (Phi(p,a)=p)
EXP4_IOTA = 1.0  # fundamental weight
EXP4_H = 3.0  # herd weight
EXP4_THETA = 0.5  # temperature
EXP4_LAMBDA = 1.0  # base switching rate
EXP4_S_BAR = 0.5  # net supply, below kappa (v0 - r) = 1.5
EXP4_BETA_GRID = np.linspace(0.0, 3.0, 301)  # beta axis of the phase diagram
EXP4_ALPHA_GRID = np.linspace(-2.0, 2.0, 401)  # alpha axis of the phase diagram
EXP4_M_GRID_POINTS = 20001  # grid on (-1,1) for root bracketing
EXP4_M0_GRID = np.linspace(-0.95, 0.95, 39)  # initial tilts of the basin study
EXP4_T_END = 60.0  # horizon of the tilt ODE
EXP4_NORMAL_FORM_BETAS = np.array([1.02, 1.05, 1.1])  # beta values of the normal-form comparison
EXP4_NORMAL_FORM_ALPHA_FRAC = 0.5  # alpha as a fraction of alpha_fold(beta) in the normal-form comparison
EXP4_SWEEP_RATE = 0.002  # |d alpha/dt| of the quasi-static fundamental sweep (slow compared with 1/lambda)

# ---------------------------------------------------------------- Exp 5: finite-N agent-based simulation (Sec. 2)
EXP5_KAPPA = EXP1_KAPPA  # responsiveness kappa(a), as in Exp 1
EXP5_V_MEAN = EXP1_V_MEAN  # type-mean valuations
EXP5_V_STD = EXP1_V_STD  # valuation-law std
EXP5_N_TYPE = EXP1_N_TYPE  # type law
EXP5_S_BAR = EXP1_S_BAR  # net supply
EXP5_THETA = EXP1_THETA  # temperature
EXP5_INIT_STD = 1.0  # std of initial holdings before re-centring
EXP5_N_LADDER = np.array([100, 300, 1000, 3000, 10000, 30000, 100000])  # number of traders N
EXP5_N_SEEDS = 20  # independent repetitions per N
EXP5_T_END = 40.0  # horizon (relaxation time is kappa <= 2)
EXP5_T_BURN = 20.0  # burn-in before time averages
EXP5_DT = 0.01  # Euler-Maruyama step
EXP5_PRICE_WINDOW = 1.0  # window over which the integrated price is averaged
