"""Synthetic populations for the free-energy market experiments (all experiments use synthetic data)."""

import numpy as np
from numpy.polynomial.hermite_e import hermegauss


def valuation_quadrature(v_mean: np.ndarray, v_std: np.ndarray, n_nodes: int) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Hermite discretisation of the Gaussian valuation laws mu(v|a).

    Returns nodes ``v`` of shape (K, J) and probability weights ``omega`` of shape (K, J) summing to one per type.
    """
    v_mean = np.asarray(v_mean, dtype=float)
    v_std = np.asarray(v_std, dtype=float)
    if n_nodes < 1 or np.any(v_std <= 0):
        raise ValueError("n_nodes must be >= 1 and valuation standard deviations positive")
    x, w = hermegauss(n_nodes)
    omega = w / w.sum()
    v = v_mean[:, None] + v_std[:, None] * x[None, :]
    return v, np.tile(omega, (len(v_mean), 1))


def check_type_law(n_type: np.ndarray) -> np.ndarray:
    """Validate that the type law is positive and sums to one."""
    n_type = np.asarray(n_type, dtype=float)
    if np.any(n_type <= 0) or not np.isclose(n_type.sum(), 1.0):
        raise ValueError("type law must be positive and sum to one")
    return n_type


def sample_traders(
    n_traders: int,
    kappa: np.ndarray,
    v_mean: np.ndarray,
    v_std: np.ndarray,
    n_type: np.ndarray,
    s_bar: float,
    init_std: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Draw N fibres (v_i, a_i) i.i.d. from nu = mu n and cleared initial holdings.

    Initial holdings are Gaussian around s_bar with std ``init_std`` and re-centred so that their
    empirical mean equals s_bar exactly. Returns (type index, valuations, holdings).
    """
    n_type = check_type_law(n_type)
    types = rng.choice(len(n_type), size=n_traders, p=n_type)
    v = np.asarray(v_mean)[types] + np.asarray(v_std)[types] * rng.standard_normal(n_traders)
    q0 = s_bar + init_std * rng.standard_normal(n_traders)
    q0 += s_bar - q0.mean()
    return types, v, q0
