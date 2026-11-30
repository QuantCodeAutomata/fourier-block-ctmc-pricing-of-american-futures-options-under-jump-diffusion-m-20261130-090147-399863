"""Unit tests for the transformed-coordinate model primitives (paper Sec. 2.1)."""

from __future__ import annotations

import numpy as np
import pytest

from src.model import (
    a2_diff, b_drift, direct_put_payoff, eta2_v, model_kappa_J, mu_v, normalized_put_payoff,
)


def test_a2_diff_nonnegative_for_positive_variance():
    v = np.array([0.0001, 0.01, 0.1, 0.6])
    assert np.all(a2_diff(v, rho=-0.6) >= 0.0)


def test_a2_diff_scales_with_one_minus_rho_squared():
    v = 0.04
    assert a2_diff(v, rho=0.0) == pytest.approx(v)
    assert a2_diff(v, rho=-0.6) == pytest.approx((1.0 - 0.36) * v)


def test_mu_v_reverts_toward_theta():
    theta = 0.04
    assert mu_v(0.0, kappa=3.0, theta=theta) == pytest.approx(3.0 * theta)
    assert mu_v(theta, kappa=3.0, theta=theta) == pytest.approx(0.0)
    assert mu_v(1.0, kappa=3.0, theta=theta) < 0.0


def test_eta2_v_nonnegative():
    v = np.array([0.0, 0.04, 0.6])
    assert np.all(eta2_v(v, sigma=0.3) >= 0.0)


def test_b_drift_matches_closed_form():
    kappa_J = model_kappa_J(0.35, 25.0, 15.0)
    v, kappa, theta, sigma, rho, lam = 0.04, 3.0, 0.04, 0.3, -0.6, 0.25
    expected = -lam * kappa_J - v / 2.0 - rho * kappa * (theta - v) / sigma
    assert b_drift(v, kappa, theta, sigma, rho, lam, kappa_J) == pytest.approx(expected)


def test_direct_put_payoff_nonnegative_and_decreasing_in_futures_price():
    x = np.linspace(-1.5, 1.5, 51)
    v = np.linspace(1e-4, 0.6, 11)
    payoff = direct_put_payoff(x, v, F0=40.0, V0=0.04, K=40.0, rho=-0.6, sigma=0.3)
    assert payoff.shape == (11, 51)
    assert np.all(payoff >= 0.0)
    # payoff is non-increasing in x (higher x => higher futures price => lower put payoff)
    for row in payoff:
        assert np.all(np.diff(row) <= 1e-12)


def test_direct_put_payoff_zero_deep_in_the_money_futures():
    # Deep positive x => futures far above strike => payoff is zero.
    payoff = direct_put_payoff(np.array([5.0]), np.array([0.04]), F0=40.0, V0=0.04, K=40.0,
                                rho=-0.6, sigma=0.3)
    assert payoff[0, 0] == pytest.approx(0.0)


def test_normalized_put_payoff_matches_direct_payoff_shape():
    x = np.linspace(-1.0, 1.0, 21)
    v = np.linspace(1e-4, 0.6, 9)
    payoff = normalized_put_payoff(x, v, rho=-0.6, sigma=0.3, V0=0.04)
    assert payoff.shape == (9, 21)
    assert np.all(payoff >= 0.0)
