"""Finite-N market of Section 2: holding SDE with private inference noise and the finite-market clearing price.

Paper references: trader SDE Eq. (9), finite-market clearing Eq. (11), Remark 2.2 (pairwise-drift form with common
noise of variance 2 theta dt / N), equilibrium law of Corollary 4.3.
"""

import numpy as np
from scipy.stats import norm


def empirical_clearing_price(kappa_i: np.ndarray, v: np.ndarray, s_bar: float) -> float:
    """p_* = (mean(kappa v) - s_bar) / mean(kappa) over the sampled fibres (CARA-Gaussian clearing price)."""
    return float((np.mean(kappa_i * v) - s_bar) / np.mean(kappa_i))


def simulate_finite_market(
    kappa_i: np.ndarray,
    v: np.ndarray,
    q0: np.ndarray,
    theta: float,
    dt: float,
    t_end: float,
    rng: np.random.Generator,
    record_every: int = 1,
) -> dict[str, np.ndarray]:
    """Euler-Maruyama integration of dq_i = (w_i - p_t) dt + sqrt(2 theta) dW_i, p_t dt = mean(w) dt + sqrt(2 theta) mean(dW).

    Equivalent to the pairwise form dq_i = (w_i - mean w) dt + sqrt(2 theta)(dW_i - mean dW), so the mean holding is
    conserved exactly. Returns ``t``, ``price`` (drift part mean_j w_j of the clearing price; the common-noise part
    of p_t dt has variance 2 theta dt / N per step), ``mean_holding`` and the final holdings ``q``.
    """
    if theta <= 0 or dt <= 0 or t_end <= 0 or len(kappa_i) != len(v) or len(v) != len(q0):
        raise ValueError("invalid finite-market inputs")
    n_steps = int(round(t_end / dt))
    inv_kappa = 1.0 / kappa_i
    noise_scale = np.sqrt(2.0 * theta * dt)
    q = q0.copy()
    t_rec, p_rec, m_rec = [], [], []
    for step in range(n_steps + 1):
        w = v - q * inv_kappa
        w_bar = w.mean()
        if step % record_every == 0:
            t_rec.append(step * dt)
            p_rec.append(w_bar)
            m_rec.append(q.mean())
        if step < n_steps:
            dw = noise_scale * rng.standard_normal(len(q))
            q += (w - w_bar) * dt + dw - dw.mean()
    return {"t": np.array(t_rec), "price": np.array(p_rec), "mean_holding": np.array(m_rec), "q": q}


def standardized_holdings(q: np.ndarray, kappa_i: np.ndarray, v: np.ndarray, p_star: float, theta: float) -> np.ndarray:
    """z_i = (q_i - kappa (v_i - p_*)) / sqrt(theta kappa): standard normal under the Boltzmann law (Corollary 4.3)."""
    return (q - kappa_i * (v - p_star)) / np.sqrt(theta * kappa_i)


def histogram_kl_to_normal(z: np.ndarray, n_bins: int, half_range: float = 4.0) -> float:
    """KL(empirical histogram || N(0,1)) on equal-width bins in [-half_range, half_range] (mass outside is dropped)."""
    edges = np.linspace(-half_range, half_range, n_bins + 1)
    counts, _ = np.histogram(z, bins=edges)
    p = counts / len(z)
    ref = np.diff(norm.cdf(edges))
    mask = p > 0
    return float(np.sum(p[mask] * np.log(p[mask] / ref[mask])))
