"""Camps (types) of the endogenous-valuation market: type energies, logit migration, reduced (adiabatic) dynamics.

Paper references: type energy Eq. (47), field Eq. (48), logit fixed point Eq. (49), migration dissipation
Eqs. (51)-(52), balance Eq. (61), reduced energy Def. 7.1 Eqs. (62)-(64), reduced migration Eq. (68), map Eq. (76).
The chartist target is the linear form Phi(p,a) = phi0(a) + phi1(a) p: phi1 = 0 is a constant (no chasing),
phi0 = 0, phi1 = 1 is Phi(p,a) = p (chasing).
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import root


@dataclass(frozen=True)
class CampModel:
    """Primitives of a finite camp set A (all arrays have shape (K,))."""

    kappa: np.ndarray  # responsiveness kappa(a)
    v_mean: np.ndarray  # type-mean valuation v~(a)
    v_std: np.ndarray  # std of the Gaussian valuation law mu(v|a)
    c: np.ndarray  # chartist weight c(a)
    phi0: np.ndarray  # chartist target intercept
    phi1: np.ndarray  # chartist target slope in p (dPhi/dp)
    iota: np.ndarray  # fundamental weight iota(a)
    fund: np.ndarray  # fundamental f(a)
    h: float  # herd weight
    theta: float  # temperature
    lam: float  # base switching rate lambda
    s_bar: float  # net supply per trader

    def __post_init__(self) -> None:
        if self.theta <= 0 or self.lam <= 0 or self.h < 0 or np.any(self.kappa <= 0) or np.any(self.c < 0) or np.any(self.iota < 0):
            raise ValueError("invalid camp parameters")
        if self.s_bar >= np.min(self.kappa * self.v_mean):
            raise ValueError("attainability s_bar < min_a kappa v~ violated")


def grand_mean_valuation(n: np.ndarray, m: CampModel) -> float:
    """v_bar[n] = sum_a v~(a) n(a)."""
    return float(np.sum(m.v_mean * n))


def clearing_price_of_types(n: np.ndarray, m: CampModel) -> float:
    """p_*(n) = (sum kappa v~ n - s_bar) / (sum kappa n) (Eq. 34)."""
    return float((np.sum(m.kappa * m.v_mean * n) - m.s_bar) / np.sum(m.kappa * n))


def valuation_entropy(m: CampModel) -> np.ndarray:
    """S_mu(a) = 0.5 log(2 pi e sigma^2) of the Gaussian valuation law."""
    return 0.5 * np.log(2 * np.pi * np.e * m.v_std**2)


def chartist_target(p: float, m: CampModel) -> np.ndarray:
    """Phi(p,a) = phi0 + phi1 p."""
    return m.phi0 + m.phi1 * p


def non_trading_energy(n: np.ndarray, p: float, m: CampModel) -> np.ndarray:
    """Type energy (47) without the trading energy F_1a: pulls on valuations, entropy and dispersion terms."""
    vb = grand_mean_valuation(n, m)
    var = m.v_std**2
    return (
        0.5 * m.c * (m.v_mean - chartist_target(p, m)) ** 2
        + 0.5 * m.iota * (m.v_mean - m.fund) ** 2
        + 0.5 * m.h * (m.v_mean - vb) ** 2
        - m.theta * valuation_entropy(m)
        + 0.5 * (m.c + m.iota + m.h) * var
    )


def type_energy(trading_energy: np.ndarray, n: np.ndarray, p: float, m: CampModel) -> np.ndarray:
    """E(a) = F_1a[rho] + non-trading terms (Eq. 47)."""
    return trading_energy + non_trading_energy(n, p, m)


def free_energy(energy: np.ndarray, n: np.ndarray, theta: float) -> float:
    """F_2 = sum_a E(a) n(a) + theta sum_a n log n."""
    return float(np.sum(energy * n) + theta * np.sum(n * np.log(n)))


def field(energy: np.ndarray, n: np.ndarray, theta: float) -> np.ndarray:
    """Field delta F_2 / delta n(a) = E(a) + theta (1 + log n(a)) (Eq. 48)."""
    return energy + theta * (1.0 + np.log(n))


def logit_rates(energy: np.ndarray, theta: float, lam: float) -> np.ndarray:
    """Matrix R[a, a'] = lambda exp(-[E(a') - E(a)]/(2 theta)); the diagonal is unused (set to 0)."""
    e = energy - energy.mean()
    rates = lam * np.exp(-(e[None, :] - e[:, None]) / (2 * theta))
    np.fill_diagonal(rates, 0.0)
    return rates


def migration_rhs(n: np.ndarray, energy: np.ndarray, theta: float, lam: float) -> np.ndarray:
    """d_t n(a) = sum_a' [lambda_{a'->a} n(a') - lambda_{a->a'} n(a)] (Eq. 7)."""
    rates = logit_rates(energy, theta, lam)
    return rates.T @ n - rates.sum(axis=1) * n


def field_difference(energy: np.ndarray, n: np.ndarray, theta: float) -> np.ndarray:
    """Delta(a,a') = E(a) - E(a') + theta log(n(a)/n(a')) (Eq. 52)."""
    f = energy + theta * np.log(n)
    return f[:, None] - f[None, :]


def migration_dissipation(n: np.ndarray, energy: np.ndarray, theta: float, lam: float) -> float:
    """D_n = sum_{a,a'} lambda sqrt(n(a) n(a')) Delta sinh(Delta/(2 theta)) (Eq. 51); >= 0."""
    delta = field_difference(energy, n, theta)
    return float(np.sum(lam * np.sqrt(np.outer(n, n)) * delta * np.sinh(delta / (2 * theta))))


def dF2zero_dp(n: np.ndarray, p: float, m: CampModel) -> float:
    """Partial derivative of F_2^0 in p: -sum_a c(a)(v~ - Phi) dPhi/dp n(a) (Eq. 61)."""
    return float(-np.sum(m.c * (m.v_mean - chartist_target(p, m)) * m.phi1 * n))


def logit_fixed_point_of_energy(energy: np.ndarray, theta: float) -> np.ndarray:
    """n(a) proportional to exp(-E(a)/theta) (Eq. 49) for a given energy vector."""
    z = -(energy - energy.min()) / theta
    e = np.exp(z)
    return e / e.sum()


# ------------------------------------------------------------------------------------ reduced (adiabatic) quantities
def reduced_type_energy(n: np.ndarray, m: CampModel) -> np.ndarray:
    """E_hat(a) = eta(a) + zeta(a) at p = p_*(n) (Definition 7.1, Eqs. 62-64)."""
    p = clearing_price_of_types(n, m)
    vb = grand_mean_valuation(n, m)
    eta = (
        -0.5 * m.kappa * (m.v_mean - p) ** 2
        + 0.5 * m.c * (m.v_mean - chartist_target(p, m)) ** 2
        + 0.5 * m.iota * (m.v_mean - m.fund) ** 2
        + 0.5 * m.h * (m.v_mean - vb) ** 2
    )
    zeta = (
        -m.theta * valuation_entropy(m)
        + 0.5 * (m.c + m.iota + m.h - m.kappa) * m.v_std**2
        - 0.5 * m.theta * np.log(2 * np.pi * m.theta * m.kappa)
    )
    return eta + zeta


def reduced_free_energy(n: np.ndarray, m: CampModel) -> float:
    """F_hat_2[n] = sum E_hat n + theta sum n log n."""
    return free_energy(reduced_type_energy(n, m), n, m.theta)


def reduced_zero_cost_free_energy(n: np.ndarray, m: CampModel) -> float:
    """F_hat_2^0[n] = F_hat_2[n] - p_*(n) s_bar (Eq. 69)."""
    return reduced_free_energy(n, m) - clearing_price_of_types(n, m) * m.s_bar


def reduced_migration_rhs(n: np.ndarray, m: CampModel) -> np.ndarray:
    """Right-hand side of the reduced migration equation (68)."""
    return migration_rhs(n, reduced_type_energy(n, m), m.theta, m.lam)


def reduced_dissipation(n: np.ndarray, m: CampModel) -> float:
    """D_hat_n: Eq. (51) with the reduced energy."""
    return migration_dissipation(n, reduced_type_energy(n, m), m.theta, m.lam)


def logit_map(n: np.ndarray, m: CampModel) -> np.ndarray:
    """T(n)(a) = exp(-E_hat n(a)/theta) / sum_a' exp(-E_hat n(a')/theta) (Eq. 76)."""
    return logit_fixed_point_of_energy(reduced_type_energy(n, m), m.theta)


def damped_logit_iteration(
    n0: np.ndarray, m: CampModel, damping: float = 0.5, tol: float = 1e-13, max_iter: int = 200000
) -> tuple[np.ndarray, bool]:
    """Damped fixed-point iteration n <- (1-d) n + d T(n); returns (n, converged)."""
    n = n0.copy()
    for _ in range(max_iter):
        new = (1 - damping) * n + damping * logit_map(n, m)
        if np.abs(new - n).max() < tol:
            return new, True
        n = new
    return n, False


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()


def find_logit_fixed_points(m: CampModel, n_starts: int, tol: float, rng: np.random.Generator) -> np.ndarray:
    """All distinct logit fixed points found by multi-start root finding of T(n) = n in softmax coordinates.

    Returns an array (n_found, K); a point is kept when its residual max|T(n)-n| < tol.
    """
    k = len(m.kappa)
    found: list[np.ndarray] = []
    starts = [np.zeros(k)] + [3.0 * rng.standard_normal(k) for _ in range(n_starts)]
    for x0 in starts:
        sol = root(lambda x: logit_map(_softmax(x), m) - _softmax(x), x0, method="hybr", tol=1e-14)
        n = _softmax(sol.x)
        if np.abs(logit_map(n, m) - n).max() < tol and not any(np.abs(n - f).max() < 1e-6 for f in found):
            found.append(n)
    return np.array(found)


def jacobian_eigenvalues(n: np.ndarray, m: CampModel, eps: float = 1e-7) -> np.ndarray:
    """Eigenvalues of the reduced migration flow linearised on the simplex tangent space (stability, empirical)."""
    k = len(n)
    basis = np.eye(k)[:, : k - 1] - np.eye(k)[:, [k - 1]]  # tangent directions with zero sum
    cols = []
    for j in range(k - 1):
        d = basis[:, j]
        cols.append((reduced_migration_rhs(n + eps * d, m) - reduced_migration_rhs(n - eps * d, m)) / (2 * eps))
    jac = np.linalg.lstsq(basis, np.array(cols).T, rcond=None)[0]
    return np.linalg.eigvals(jac)
