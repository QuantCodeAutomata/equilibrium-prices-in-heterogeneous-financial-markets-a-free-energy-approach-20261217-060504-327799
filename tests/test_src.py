"""Unit tests of the src/ components on small synthetic inputs."""

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from data.generate_synthetic import check_type_law, sample_traders, valuation_quadrature
from src import bifurcation as bf
from src import camps as cp
from src import cara_gaussian as cg
from src import fokker_planck as fp
from src import particles as pt
from src.exogenous_market import simulate_exogenous_market

KAPPA = np.array([0.5, 1.0, 2.0])
V_MEAN = np.array([1.0, 1.5, 2.0])
N_TYPE = np.array([0.3, 0.4, 0.3])
S_BAR = 0.5


def make_camps(c: np.ndarray, phi1: np.ndarray, h: float = 1.0) -> cp.CampModel:
    return cp.CampModel(
        np.array([1.0, 1.2, 0.8]), np.array([1.0, 1.6, 2.2]), np.full(3, 0.3), c, np.array([1.2, 1.8, 1.6]) * (phi1 == 0),
        phi1, np.array([0.5, 0.3, 0.4]), np.array([1.4, 1.5, 1.7]), h, 0.5, 1.0, 0.4,
    )


def test_clearing_price_closed_form_and_demand_crossing():
    p = cg.clearing_price(KAPPA, V_MEAN, N_TYPE, S_BAR)
    assert p == pytest.approx((np.sum(KAPPA * V_MEAN * N_TYPE) - S_BAR) / np.sum(KAPPA * N_TYPE))
    assert cg.demand_crossing(KAPPA, V_MEAN, N_TYPE, S_BAR, 0.0, 5.0) == pytest.approx(p)
    assert cg.aggregate_demand(p, KAPPA, V_MEAN, N_TYPE) == pytest.approx(S_BAR)


def test_aggregate_demand_strictly_decreasing_with_slope_minus_sum_kappa():
    prices = np.linspace(0, 3, 31)
    d = cg.aggregate_demand(prices, KAPPA, V_MEAN, N_TYPE)
    assert np.all(np.diff(d) < 0)
    assert np.allclose(np.diff(d) / np.diff(prices), -np.sum(KAPPA * N_TYPE))


def test_attainability_flag():
    assert cg.is_attainable(KAPPA, V_MEAN, N_TYPE, S_BAR)
    assert not cg.is_attainable(KAPPA, V_MEAN, N_TYPE, 10.0)


def test_log_partition_matches_numerical_integral():
    q = fp.q_grid(15.0, 0.02)
    theta, p, v, kappa = 0.5, 1.2, 1.7, 0.8
    z = np.exp(fp.utility(q, p, np.array([[v]]), np.array([kappa])) / theta).sum() * 0.02
    assert np.log(z) == pytest.approx(float(cg.log_partition(np.array(kappa), np.array(v), p, theta)), abs=1e-6)


def test_quadrature_moments_and_type_law_validation():
    v, omega = valuation_quadrature(V_MEAN, np.full(3, 0.3), 7)
    assert np.allclose(omega.sum(axis=1), 1.0)
    assert np.allclose((v * omega).sum(axis=1), V_MEAN)
    assert np.allclose((omega * (v - V_MEAN[:, None]) ** 2).sum(axis=1), 0.09)
    with pytest.raises(ValueError):
        check_type_law(np.array([0.5, 0.6]))
    with pytest.raises(ValueError):
        valuation_quadrature(V_MEAN, np.array([0.3, 0.0, 0.3]), 5)


def test_trading_step_conserves_mass_and_positivity():
    q = fp.q_grid(8.0, 0.1)
    v = np.array([[1.0, 2.0]])
    kappa = np.array([1.0])
    rho = fp.gaussian_holding_law(q, np.zeros((1, 2)), 1.0)
    dt = fp.stable_dt(q, v, kappa, 0.5, p_bound=2.0)
    for _ in range(50):
        rho = fp.trading_step(rho, 1.0, v, kappa, 0.5, q, dt)
    assert np.all(rho >= 0)
    assert np.allclose(rho.sum(axis=-1) * 0.1, 1.0)


def test_boltzmann_law_is_stationary_for_trading_equation():
    q = fp.q_grid(10.0, 0.05)
    v, kappa, p, theta = np.array([[1.5]]), np.array([1.0]), 1.0, 0.5
    rho = fp.boltzmann_law(q, v, kappa, p, theta)
    new = fp.trading_step(rho, p, v, kappa, theta, q, fp.stable_dt(q, v, kappa, theta, 2.0))
    assert np.abs(new - rho).max() < 1e-4
    mean, var = fp.fibre_moments(rho, q)
    assert mean[0, 0] == pytest.approx(1.0 * (1.5 - p), abs=1e-6)
    assert var[0, 0] == pytest.approx(theta * 1.0, abs=1e-6)


def test_exogenous_market_free_energy_descends_and_price_converges():
    v, omega = valuation_quadrature(V_MEAN, np.array([0.3, 0.4, 0.2]), 5)
    q = fp.q_grid(10.0, 0.1)
    rho0 = fp.gaussian_holding_law(q, S_BAR + 0.0 * v, 1.0)
    out = simulate_exogenous_market(v, KAPPA, omega, N_TYPE, S_BAR, 0.5, q, rho0, 25.0, 60)
    assert np.all(np.diff(out["free_energy"]) <= 1e-10)
    assert np.all(out["dissipation"] >= -1e-12)
    assert out["kl"][-1] < 1e-3 * out["kl"][0]
    assert out["price"][-1] == pytest.approx(cg.clearing_price(KAPPA, V_MEAN, N_TYPE, S_BAR), abs=5e-3)
    assert np.abs(out["mean_holding"] - S_BAR).max() < 5e-3


def test_logit_fixed_point_normalised_and_invariant():
    e = np.array([1.0, 0.2, -0.5])
    n = cp.logit_fixed_point_of_energy(e, 0.5)
    assert n.sum() == pytest.approx(1.0)
    assert n == pytest.approx(np.exp(-e / 0.5) / np.exp(-e / 0.5).sum())
    assert np.allclose(cp.migration_rhs(n, e, 0.5, 1.0), 0.0, atol=1e-12)


def test_migration_conserves_mass_and_dissipation_nonnegative():
    rng = np.random.default_rng(0)
    for _ in range(20):
        n = rng.dirichlet(np.ones(3))
        e = rng.normal(size=3)
        assert cp.migration_rhs(n, e, 0.5, 1.0).sum() == pytest.approx(0.0, abs=1e-12)
        assert cp.migration_dissipation(n, e, 0.5, 1.0) >= 0.0


def test_reduced_descent_without_chasing_and_balance_with_chasing():
    for chasing in (False, True):
        m = make_camps(np.full(3, 3.0) if chasing else np.array([0.4, 0.8, 0.0]), np.ones(3) if chasing else np.zeros(3))
        n0 = np.array([0.6, 0.3, 0.1])
        sol = solve_ivp(lambda t, n: cp.reduced_migration_rhs(n, m), (0, 40), n0, method="Radau", t_eval=np.linspace(0, 40, 400), rtol=1e-10, atol=1e-13)
        f0 = np.array([cp.reduced_zero_cost_free_energy(x, m) for x in sol.y.T])
        if not chasing:
            assert np.all(np.diff(f0) <= 1e-9)
        else:
            assert np.max(np.diff(f0)) > 1e-6
        n_end = sol.y[:, -1]
        assert np.abs(cp.logit_map(n_end, m) - n_end).max() < 1e-6
        assert cp.reduced_dissipation(n_end, m) < 1e-8


def test_energy_balance_of_reduced_free_energy_without_chasing():
    m = make_camps(np.array([0.4, 0.8, 0.0]), np.zeros(3))
    n = np.array([0.5, 0.3, 0.2])
    eps = 1e-6
    n_dot = cp.reduced_migration_rhs(n, m)
    fd = (cp.reduced_zero_cost_free_energy(n + eps * n_dot, m) - cp.reduced_zero_cost_free_energy(n - eps * n_dot, m)) / (2 * eps)
    assert fd == pytest.approx(-cp.reduced_dissipation(n, m), rel=1e-4)


def test_find_logit_fixed_points_are_fixed():
    m = make_camps(np.array([0.4, 0.8, 0.0]), np.zeros(3), h=3.0)
    fps = cp.find_logit_fixed_points(m, 15, 1e-10, np.random.default_rng(1))
    assert len(fps) >= 1
    for n in np.atleast_2d(fps):
        assert np.abs(cp.logit_map(n, m) - n).max() < 1e-8


def test_camp_model_validates_attainability():
    with pytest.raises(ValueError):
        cp.CampModel(np.ones(2), np.ones(2), np.ones(2), np.zeros(2), np.zeros(2), np.zeros(2), np.ones(2), np.ones(2), 1.0, 0.5, 1.0, 5.0)


def test_tilt_equation_regimes_and_fold_formula():
    assert len(bf.equilibria(0.0, 0.5)) == 1
    assert len(bf.equilibria(0.0, 2.0)) == 3
    beta = 2.0
    af = bf.alpha_fold(beta)
    assert af == pytest.approx(np.sqrt(beta * (beta - 1)) - np.arctanh(np.sqrt(1 - 1 / beta)))
    assert len(bf.equilibria(0.9 * af, beta)) == 3
    assert len(bf.equilibria(1.1 * af, beta)) == 1
    roots = bf.equilibria(0.0, 2.0)
    assert list(bf.classify(roots, 2.0)) == [True, False, True]
    assert bf.regime(0.0, 0.5) == "unique"


def test_tilt_dynamics_converge_to_stable_roots_with_basin_boundary():
    up = bf.integrate_tilt(0.1, 0.0, 2.0, 1.0, 100.0)
    down = bf.integrate_tilt(-0.1, 0.0, 2.0, 1.0, 100.0)
    assert up > 0.5 and down < -0.5 and up == pytest.approx(-down)
    assert abs(bf.integrate_tilt(0.0, 0.0, 2.0, 1.0, 50.0)) < 1e-9


def test_parameter_mapping_and_balanced_fundamental():
    alpha, beta = bf.bifurcation_parameters(0.5, 1.0, 2.0, 1.0, 3.0, 0.5, 2.2, 2.0, 0.5)
    assert beta == pytest.approx(0.25 * (3.0 + 2.0 - 1.0) / 0.5)
    fb = bf.balanced_fundamental(2.0, 1.0, 2.0, 1.0, 0.5)
    assert bf.bifurcation_parameters(0.5, 1.0, 2.0, 1.0, 3.0, 0.5, fb, 2.0, 0.5)[0] == pytest.approx(0.0, abs=1e-12)
    with pytest.raises(ValueError):
        bf.bifurcation_parameters(0.5, 1.0, 2.0, 1.0, 3.0, 0.5, 2.2, 2.0, 5.0)


def test_normal_form_close_to_exact_roots_near_cusp():
    beta, alpha = 1.02, 0.001
    exact = np.sort(bf.equilibria(alpha, beta))
    cubic = np.sort(bf.normal_form_roots(alpha, beta))
    assert len(exact) == len(cubic) == 3
    assert np.abs(exact - cubic).max() < 0.02


def test_finite_market_conserves_mean_holding_and_validates():
    rng = np.random.default_rng(3)
    types, v, q0 = sample_traders(500, KAPPA, V_MEAN, np.array([0.3, 0.4, 0.2]), N_TYPE, S_BAR, 1.0, rng)
    assert q0.mean() == pytest.approx(S_BAR, abs=1e-12)
    out = pt.simulate_finite_market(KAPPA[types], v, q0, 0.5, 0.01, 2.0, rng, 10)
    assert np.abs(out["mean_holding"] - S_BAR).max() < 1e-10
    with pytest.raises(ValueError):
        pt.simulate_finite_market(KAPPA[types], v, q0[:-1], 0.5, 0.01, 2.0, rng)


def test_finite_market_matches_boltzmann_moments_at_large_n():
    rng = np.random.default_rng(4)
    v_std = np.array([0.3, 0.4, 0.2])
    types, v, q0 = sample_traders(20000, KAPPA, V_MEAN, v_std, N_TYPE, S_BAR, 1.0, rng)
    kappa_i = KAPPA[types]
    out = pt.simulate_finite_market(kappa_i, v, q0, 0.5, 0.01, 30.0, rng, 100)
    p_emp = pt.empirical_clearing_price(kappa_i, v, S_BAR)
    z = pt.standardized_holdings(out["q"], kappa_i, v, p_emp, 0.5)
    assert abs(z.mean()) < 0.05 and z.var() == pytest.approx(1.0, abs=0.05)
    assert out["price"][-1] == pytest.approx(p_emp, abs=0.02)


def test_histogram_kl_zero_for_exact_normal_quantiles_and_positive_otherwise():
    from scipy.stats import norm

    z = norm.ppf((np.arange(100000) + 0.5) / 100000)
    assert pt.histogram_kl_to_normal(z, 40) < 1e-4
    assert pt.histogram_kl_to_normal(z + 1.0, 40) > 0.1
