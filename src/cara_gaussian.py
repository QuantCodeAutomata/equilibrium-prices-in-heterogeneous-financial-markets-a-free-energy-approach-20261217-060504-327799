"""Closed forms of the CARA-Gaussian market (paper Sec. 4: U = q(v-p) - q^2/(2 kappa), w = v - q/kappa)."""

import numpy as np
from scipy.optimize import brentq


def clearing_price(kappa: np.ndarray, v_mean: np.ndarray, n_type: np.ndarray, s_bar: float) -> float:
    """Clearing price p_* = (sum_a kappa v~ n - s_bar) / (sum_a kappa n) (Corollary 4.3, Eq. 34)."""
    kappa, v_mean, n_type = map(np.asarray, (kappa, v_mean, n_type))
    return float((np.sum(kappa * v_mean * n_type) - s_bar) / np.sum(kappa * n_type))


def is_attainable(kappa: np.ndarray, v_mean: np.ndarray, n_type: np.ndarray, s_bar: float) -> bool:
    """Attainability s_bar < sum_a kappa v~ n, which makes the clearing price positive."""
    return bool(s_bar < np.sum(np.asarray(kappa) * np.asarray(v_mean) * np.asarray(n_type)))


def boltzmann_mean(kappa: np.ndarray, v: np.ndarray, p: float) -> np.ndarray:
    """Mean holding kappa(v - p) of the Boltzmann law on each fibre."""
    return np.asarray(kappa) * (np.asarray(v) - p)


def boltzmann_var(kappa: np.ndarray, theta: float) -> np.ndarray:
    """Variance theta*kappa of the Boltzmann law on each fibre."""
    return theta * np.asarray(kappa)


def log_partition(kappa: np.ndarray, v: np.ndarray, p: float, theta: float) -> np.ndarray:
    """log Z(p,v,a) = 0.5 log(2 pi theta kappa) + kappa (v-p)^2 / (2 theta) (Definition 3.2)."""
    kappa, v = np.asarray(kappa), np.asarray(v)
    return 0.5 * np.log(2 * np.pi * theta * kappa) + kappa * (v - p) ** 2 / (2 * theta)


def aggregate_demand(p: np.ndarray | float, kappa: np.ndarray, v_mean: np.ndarray, n_type: np.ndarray) -> np.ndarray:
    """Aggregate demand E[rho_hat_p][q] = sum_a kappa(a)(v~(a) - p) n(a) (linear in v)."""
    p = np.asarray(p, dtype=float)
    kappa, v_mean, n_type = map(np.asarray, (kappa, v_mean, n_type))
    return np.sum(kappa * (v_mean - p[..., None]) * n_type, axis=-1)


def demand_crossing(kappa: np.ndarray, v_mean: np.ndarray, n_type: np.ndarray, s_bar: float, p_lo: float, p_hi: float) -> float:
    """Unique price at which aggregate demand equals s_bar, by Brent root finding (Lemma 4.1)."""
    return brentq(lambda p: float(aggregate_demand(p, kappa, v_mean, n_type)) - s_bar, p_lo, p_hi, xtol=1e-14)
