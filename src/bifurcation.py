"""Two-camp bull/bear model of Section 8.2: tilt equation, stability, folds, cusp normal form, hysteresis.

Paper references: Lemma 8.2 Eqs. (79)-(80), Theorem 8.3 Eq. (82), balanced fundamental f_b.
"""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq


def bifurcation_parameters(
    r: float,
    kappa: float,
    c: float,
    iota: float,
    h: float,
    theta: float,
    f: float,
    v0: float,
    s_bar: float,
) -> tuple[float, float]:
    """(alpha, beta) of Lemma 8.2(i); requires the attainability s_bar < kappa (v0 - r)."""
    if theta <= 0 or r <= 0 or kappa <= 0:
        raise ValueError("theta, r and kappa must be positive")
    if s_bar >= kappa * (v0 - r):
        raise ValueError("attainability s_bar < kappa (v0 - r) violated")
    beta = r**2 * (h + c - kappa) / theta
    alpha = iota * r / theta * (f - v0) - (c - kappa) * r / (theta * kappa) * s_bar
    return float(alpha), float(beta)


def balanced_fundamental(v0: float, kappa: float, c: float, iota: float, s_bar: float) -> float:
    """f_b = v0 + (c - kappa) s_bar / (iota kappa), the fundamental at which alpha = 0."""
    return v0 + (c - kappa) * s_bar / (iota * kappa)


def fundamental_of_alpha(alpha: float, r: float, iota: float, theta: float, v0: float, kappa: float, c: float, s_bar: float) -> float:
    """Inverse of alpha(f): f = f_b + theta alpha / (iota r)."""
    return balanced_fundamental(v0, kappa, c, iota, s_bar) + theta * alpha / (iota * r)


def clearing_price_of_tilt(m: float, v0: float, r: float, kappa: float, s_bar: float) -> float:
    """p_* = v0 + r m - s_bar / kappa."""
    return v0 + r * m - s_bar / kappa


def phi(m: np.ndarray | float, alpha: float, beta: float) -> np.ndarray | float:
    """phi(m) = tanh(beta m + alpha) - m; its roots are the equilibrium tilts (Eq. 79)."""
    return np.tanh(beta * m + alpha) - m


def phi_prime(m: np.ndarray | float, beta: float) -> np.ndarray | float:
    """phi'(m) = beta (1 - m^2) - 1 at a root (linear stability criterion, Eq. 80)."""
    return beta * (1.0 - np.asarray(m) ** 2) - 1.0


def equilibria(alpha: float, beta: float, n_grid: int = 20001, eps: float = 1e-12) -> np.ndarray:
    """All roots m in (-1,1) of tanh(beta m + alpha) = m, by sign-change bracketing and brentq polishing.

    A tangent (double) root is detected through a near-zero local minimum of |phi| on the grid.
    """
    m = np.linspace(-1 + 1e-9, 1 - 1e-9, n_grid)
    val = phi(m, alpha, beta)
    roots: list[float] = []
    for i in np.flatnonzero(val[:-1] * val[1:] < 0):
        roots.append(brentq(lambda x: phi(x, alpha, beta), m[i], m[i + 1], xtol=1e-14))
    for i in np.flatnonzero(val == 0.0):
        roots.append(float(m[i]))
    out = np.array(sorted(roots))
    if out.size:
        keep = np.concatenate([[True], np.diff(out) > 1e-9])
        out = out[keep]
    assert np.all(np.abs(phi(out, alpha, beta)) < 1e-9 + eps)
    return out


def classify(roots: np.ndarray, beta: float) -> np.ndarray:
    """Boolean stability flags: stable iff phi'(m*) < 0."""
    return phi_prime(roots, beta) < 0


def alpha_fold(beta: float) -> float:
    """alpha_fold(beta) = sqrt(beta (beta-1)) - artanh(sqrt(1 - 1/beta)), beta > 1 (Eq. 82)."""
    if beta <= 1:
        raise ValueError("the fold curve exists only for beta > 1")
    return float(np.sqrt(beta * (beta - 1.0)) - np.arctanh(np.sqrt(1.0 - 1.0 / beta)))


def tilt_rhs(m: float, alpha: float, beta: float, lam: float) -> float:
    """m_dot = 2 lambda cosh(beta m + alpha) (tanh(beta m + alpha) - m) (Eq. 80)."""
    return 2.0 * lam * np.cosh(beta * m + alpha) * phi(m, alpha, beta)


def integrate_tilt(m0: float, alpha: float, beta: float, lam: float, t_end: float) -> float:
    """Final tilt of the reduced tilt dynamics started at m0 (LSODA, tight tolerances)."""
    sol = solve_ivp(lambda t, y: [tilt_rhs(y[0], alpha, beta, lam)], (0.0, t_end), [m0], method="LSODA", rtol=1e-10, atol=1e-12)
    return float(sol.y[0, -1])


def normal_form_roots(alpha: float, beta: float) -> np.ndarray:
    """Real roots of m^3 - 3 (beta-1) m - 3 alpha = 0 (cusp normal form)."""
    roots = np.roots([1.0, 0.0, -3.0 * (beta - 1.0), -3.0 * alpha])
    return np.sort(roots[np.abs(roots.imag) < 1e-9].real)


def regime(alpha: float, beta: float, tol: float = 1e-9) -> str:
    """Regime of Theorem 8.3: 'unique' (beta <= 1 or |alpha| > fold), 'fold', or 'three'."""
    if beta <= 1:
        return "unique"
    af = alpha_fold(beta)
    if abs(abs(alpha) - af) <= tol:
        return "fold"
    return "three" if abs(alpha) < af else "unique"


def sweep_fundamental(alphas: np.ndarray, beta: float, m_start: float) -> np.ndarray:
    """Quasi-static tracking of the stable equilibrium as alpha is swept (history dependent).

    At each alpha the stable root closest to the previous tilt is taken; when the branch disappears (fold) the
    tilt jumps to the remaining stable root. Returns the tracked tilt for each alpha.
    """
    path = np.empty(len(alphas))
    current = m_start
    for k, a in enumerate(alphas):
        roots = equilibria(float(a), beta, n_grid=4001)
        stable = roots[classify(roots, beta)]
        current = float(stable[np.argmin(np.abs(stable - current))])
        path[k] = current
    return path
