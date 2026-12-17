"""Integration tests of the experiment workflows on reduced configurations (synthetic data only)."""

import numpy as np
import pytest

from data.generate_synthetic import valuation_quadrature
from exp import exp1, exp2, exp3, exp4, exp5
from src import bifurcation as bf
from src import camps as cp
from src import config as C
from src import fokker_planck as fp


@pytest.fixture
def reduced_exp1(monkeypatch):
    monkeypatch.setattr(C, "EXP1_T_END", 20.0)
    monkeypatch.setattr(C, "EXP1_N_RECORD", 60)
    v, omega = valuation_quadrature(C.EXP1_V_MEAN, C.EXP1_V_STD, 5)
    return v, omega, fp.q_grid(10.0, 0.1)


def test_exp1_descent_convergence_and_theta_invariance(reduced_exp1):
    v, omega, q = reduced_exp1
    rows = [exp1.run_theta(theta, v, omega, q, C.EXP1_N_TYPE)[0] for theta in (0.25, 1.0)]
    for row in rows:
        assert row["max_free_energy_increase"] <= 1e-7
        assert row["kl_final"] < 1e-3 * row["kl_initial"]
        assert row["abs_price_error"] < 1e-2
        assert row["mean_fibre_variance_over_theta_kappa"] == pytest.approx(1.0, abs=1e-3)
    assert abs(rows[0]["p_final_simulated"] - rows[1]["p_final_simulated"]) < 1e-2
    assert rows[1]["mean_fibre_std"] > 1.9 * rows[0]["mean_fibre_std"]


def test_exp2_no_chasing_descends_and_chasing_can_rise(monkeypatch):
    monkeypatch.setattr(C, "EXP2_T_END", 25.0)
    monkeypatch.setattr(C, "EXP2_N_RECORD", 400)
    monkeypatch.setattr(C, "EXP2_Q_HALF_WIDTH", 6.0)
    monkeypatch.setattr(C, "EXP2_Q_SPACING", 0.15)
    v, omega = valuation_quadrature(C.EXP2_V_MEAN, C.EXP2_V_STD, 3)
    q = fp.q_grid(C.EXP2_Q_HALF_WIDTH, C.EXP2_Q_SPACING)
    calm, calm_out, _ = exp2.run_regime(False, v, omega, q)
    chase, chase_out, _ = exp2.run_regime(True, v, omega, q)
    assert calm["max_F2_zero_increase_per_record"] < 1e-8
    assert np.all(calm_out["D_q"] >= -1e-12) and np.all(calm_out["D_n"] >= -1e-12)
    assert calm["mean_holding_max_deviation"] < 5e-3
    assert chase["max_power_term"] > 0.1
    assert chase["max_F2_zero_increase_per_record"] > 1e-4


def test_exp3_reduced_dynamics_rest_at_logit_fixed_point_and_descent():
    m = exp3.build_model(False)
    out = exp3.integrate_reduced(m, C.EXP3_N0, 40.0, 200)
    metrics = exp3.descent_metrics(out, m, "no_chasing")
    assert metrics["max_F0_increase_per_record"] < 1e-9
    assert metrics["max_abs_n_final_minus_logit_fixed_point"] < 1e-8
    chase = exp3.descent_metrics(exp3.integrate_reduced(exp3.build_model(True), C.EXP3_N0, 40.0, 200), exp3.build_model(True), "chasing")
    assert chase["max_F0_increase_per_record"] > 1e-5


def test_exp3_herd_sweep_has_equilibrium_for_every_h(monkeypatch):
    monkeypatch.setattr(C, "EXP3_H_SWEEP", np.array([0.0, 2.0, 6.0, 12.0]))
    monkeypatch.setattr(C, "EXP3_N_STARTS", 10)
    table = exp3.herd_sweep(np.random.default_rng(0))
    assert (table["n_fixed_points"] >= 1).all()
    assert table["all_prices_positive"].all()


def test_exp4_phase_diagram_counts_match_theorem_8_3(monkeypatch):
    monkeypatch.setattr(C, "EXP4_ALPHA_GRID", np.linspace(-1.5, 1.5, 61))
    monkeypatch.setattr(C, "EXP4_BETA_GRID", np.linspace(0.0, 3.0, 31))
    metrics, _ = exp4.phase_diagram()
    assert metrics["fraction_count_matches_theorem_8_3"] == pytest.approx(1.0)
    assert metrics["max_roots"] == 3


def test_exp4_market_primitives_map_to_bifurcation_parameters():
    fb = bf.balanced_fundamental(C.EXP4_V0, C.EXP4_KAPPA, C.EXP4_C, C.EXP4_IOTA, C.EXP4_S_BAR)
    alpha, beta = exp4.primitives_alpha_beta(fb)
    assert alpha == pytest.approx(0.0, abs=1e-12)
    assert beta > 1.0
    assert C.EXP4_S_BAR < C.EXP4_KAPPA * (C.EXP4_V0 - C.EXP4_R)


def test_exp4_two_camp_model_agrees_with_tilt_equation():
    row = exp4.cross_check_two_camp_model(0.2, 2.0)
    assert row["n_fixed_points_camp_model"] == row["n_roots_tilt_equation"] == 3
    assert row["max_abs_difference"] < 1e-6


def test_exp5_cleared_market_and_price_fluctuation_scaling(monkeypatch):
    monkeypatch.setattr(C, "EXP5_T_END", 8.0)
    monkeypatch.setattr(C, "EXP5_T_BURN", 4.0)
    small = np.mean([exp5.run_one(200, s)[0]["price_rms_vs_empirical_p_star"] for s in range(6)])
    large = np.mean([exp5.run_one(20000, s)[0]["price_rms_vs_empirical_p_star"] for s in range(3)])
    row = exp5.run_one(2000, 0)[0]
    assert row["max_abs_mean_holding_minus_s_bar"] < 1e-10
    assert small / large > 0.3 * np.sqrt(100)
    assert exp5.slope(np.array([1.0, 10.0, 100.0]), np.array([1.0, 0.1, 0.01])) == pytest.approx(-1.0)
