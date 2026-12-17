"""Finite-volume solver of the trading equation (paper Eq. 2) on every fibre (v, a), with free-energy diagnostics.

Array layout: ``rho`` has shape (K, J, Nq): K types a, J valuation nodes v of mu(v|a), Nq holdings grid points.
``v`` is (K, J), ``kappa`` is (K,), ``omega`` is (K, J) (valuation-law weights), ``n_type`` is (K,).
The population law nu = mu n has weights ``n_type[:, None] * omega``.
"""

import numpy as np

_TINY = 1e-300


def q_grid(half_width: float, spacing: float) -> np.ndarray:
    """Uniform holdings grid on [-half_width, half_width]."""
    if half_width <= 0 or spacing <= 0:
        raise ValueError("half_width and spacing must be positive")
    n = int(round(2 * half_width / spacing)) + 1
    return np.linspace(-half_width, half_width, n)


def gaussian_holding_law(q: np.ndarray, mean: np.ndarray, std: float) -> np.ndarray:
    """Gaussian densities on the grid with fibre means ``mean`` (K, J), normalised so that sum(rho) dq = 1."""
    h = q[1] - q[0]
    rho = np.exp(-0.5 * ((q[None, None, :] - mean[:, :, None]) / std) ** 2)
    return rho / (rho.sum(axis=-1, keepdims=True) * h)


def reservation_price(q: np.ndarray, v: np.ndarray, kappa: np.ndarray) -> np.ndarray:
    """w(q,v,a) = v - q/kappa(a) (CARA-Gaussian, Sec. 4), shape (K, J, Nq)."""
    return v[:, :, None] - q[None, None, :] / kappa[:, None, None]


def utility(q: np.ndarray, p: float, v: np.ndarray, kappa: np.ndarray) -> np.ndarray:
    """U(q,p,v,a) = q(v-p) - q^2/(2 kappa)."""
    return q[None, None, :] * (v[:, :, None] - p) - q[None, None, :] ** 2 / (2 * kappa[:, None, None])


def _bernoulli(x: np.ndarray) -> np.ndarray:
    """Bernoulli function B(x) = x/(exp(x)-1), B(0)=1."""
    x = np.clip(x, -700.0, 700.0)
    small = np.abs(x) < 1e-8
    safe = np.where(small, 1.0, x)
    return np.where(small, 1.0 - x / 2.0, safe / np.expm1(safe))


def _face_drift(q: np.ndarray, p: float, v: np.ndarray, kappa: np.ndarray) -> np.ndarray:
    """Drift w - p at the cell faces, shape (K, J, Nq-1)."""
    qf = 0.5 * (q[1:] + q[:-1])
    return v[:, :, None] - qf[None, None, :] / kappa[:, None, None] - p


def flux(rho: np.ndarray, p: float, v: np.ndarray, kappa: np.ndarray, theta: float, q: np.ndarray) -> np.ndarray:
    """Scharfetter-Gummel flux J = rho (w-p) - theta d_q rho at the faces; its zero-flux state is the discrete Boltzmann law."""
    h = q[1] - q[0]
    x = _face_drift(q, p, v, kappa) * h / theta
    return (theta / h) * (_bernoulli(-x) * rho[..., :-1] - _bernoulli(x) * rho[..., 1:])


def stable_dt(q: np.ndarray, v: np.ndarray, kappa: np.ndarray, theta: float, p_bound: float, fraction: float = 0.9) -> float:
    """Largest explicit time step keeping the update positive: dt (theta/h^2)(2+|x|max) <= fraction."""
    h = q[1] - q[0]
    b_max = np.abs(v).max() + np.abs(p_bound) + np.abs(q).max() / kappa.min()
    return fraction / ((theta / h**2) * (2.0 + b_max * h / theta))


def trading_step(rho: np.ndarray, p: float, v: np.ndarray, kappa: np.ndarray, theta: float, q: np.ndarray, dt: float) -> np.ndarray:
    """One explicit Euler step of d_t rho = -d_q(rho (w-p)) + theta d_qq rho with zero-flux boundaries (mass conserving)."""
    h = q[1] - q[0]
    f = flux(rho, p, v, kappa, theta, q)
    new = rho.copy()
    new[..., :-1] -= dt / h * f
    new[..., 1:] += dt / h * f
    return new


def fibre_expectation(rho: np.ndarray, g: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Per-fibre integral of g * rho over q, shape (K, J)."""
    return (rho * g).sum(axis=-1) * (q[1] - q[0])


def population_expectation(per_fibre: np.ndarray, n_type: np.ndarray, omega: np.ndarray) -> float:
    """Integral over nu = mu n of a per-fibre quantity (K, J)."""
    return float(np.sum(n_type[:, None] * omega * per_fibre))


def mean_reservation_price(
    rho: np.ndarray, v: np.ndarray, kappa: np.ndarray, q: np.ndarray, n_type: np.ndarray, omega: np.ndarray
) -> float:
    """Population average of reservation prices, the clearing price p_t of Eq. (12) for a cleared market."""
    return population_expectation(fibre_expectation(rho, reservation_price(q, v, kappa), q), n_type, omega)


def mean_holding(rho: np.ndarray, q: np.ndarray, n_type: np.ndarray, omega: np.ndarray) -> float:
    """Population mean holding E_rho[q]."""
    return population_expectation(fibre_expectation(rho, q[None, None, :], q), n_type, omega)


def boltzmann_law(q: np.ndarray, v: np.ndarray, kappa: np.ndarray, p: float, theta: float) -> np.ndarray:
    """Discrete Boltzmann law exp(U/theta)/Z on the grid (Definition 3.2), normalised numerically."""
    u = utility(q, p, v, kappa) / theta
    u -= u.max(axis=-1, keepdims=True)
    e = np.exp(u)
    return e / (e.sum(axis=-1, keepdims=True) * (q[1] - q[0]))


def _xlogx(rho: np.ndarray) -> np.ndarray:
    return rho * np.log(np.maximum(rho, _TINY))


def trading_free_energy_per_fibre(rho: np.ndarray, p: float, v: np.ndarray, kappa: np.ndarray, theta: float, q: np.ndarray) -> np.ndarray:
    """F_1 on every fibre: integral of (-U) rho + theta rho log rho, shape (K, J)."""
    h = q[1] - q[0]
    return ((-utility(q, p, v, kappa)) * rho + theta * _xlogx(rho)).sum(axis=-1) * h


def zero_cost_free_energy(
    rho: np.ndarray, v: np.ndarray, kappa: np.ndarray, theta: float, q: np.ndarray, n_type: np.ndarray, omega: np.ndarray
) -> float:
    """F_1^0 = -int W rho nu + theta int rho log rho nu with W = int_0^q w = v q - q^2/(2 kappa) (Eq. 23)."""
    h = q[1] - q[0]
    w_pot = v[:, :, None] * q[None, None, :] - q[None, None, :] ** 2 / (2 * kappa[:, None, None])
    per_fibre = (-w_pot * rho + theta * _xlogx(rho)).sum(axis=-1) * h
    return population_expectation(per_fibre, n_type, omega)


def trading_dissipation(
    rho: np.ndarray, p: float, v: np.ndarray, kappa: np.ndarray, theta: float, q: np.ndarray, n_type: np.ndarray, omega: np.ndarray
) -> float:
    """D_q = int rho (d_q dF/drho)^2 nu (Eq. 20), evaluated at the faces as sum J^2/rho_face dq."""
    h = q[1] - q[0]
    f = flux(rho, p, v, kappa, theta, q)
    rho_face = 0.5 * (rho[..., :-1] + rho[..., 1:])
    per_fibre = np.where(rho_face > 1e-250, f**2 / np.maximum(rho_face, 1e-250), 0.0).sum(axis=-1) * h
    return population_expectation(per_fibre, n_type, omega)


def kl_to_boltzmann_per_fibre(rho: np.ndarray, p: float, v: np.ndarray, kappa: np.ndarray, theta: float, q: np.ndarray) -> np.ndarray:
    """KL(rho || Boltzmann at price p) on every fibre, shape (K, J)."""
    h = q[1] - q[0]
    rho_hat = boltzmann_law(q, v, kappa, p, theta)
    ratio = np.log(np.maximum(rho, _TINY)) - np.log(np.maximum(rho_hat, _TINY))
    return (rho * ratio).sum(axis=-1) * h


def fibre_moments(rho: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-fibre mean and variance of the holding law, shape (K, J) each."""
    h = q[1] - q[0]
    m = (rho * q).sum(axis=-1) * h
    var = (rho * (q - m[..., None]) ** 2).sum(axis=-1) * h
    return m, var
