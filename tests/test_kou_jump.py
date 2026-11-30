"""Unit tests for the Kou double-exponential jump law (paper eq. 34-38)."""

from __future__ import annotations

import numpy as np
import pytest

from src.kou_jump import kou_cdf, kou_kappa_J, winding_cell_probabilities


def test_kou_cdf_is_nondecreasing_and_bounded():
    z = np.linspace(-5.0, 5.0, 2001)
    cdf = kou_cdf(z, p=0.35, eta_plus=25.0, eta_minus=15.0)
    assert np.all(np.diff(cdf) >= -1e-12)
    assert cdf.min() >= 0.0 - 1e-12
    assert cdf.max() <= 1.0 + 1e-12


def test_kou_cdf_limits():
    cdf = kou_cdf(np.array([-50.0, 50.0]), p=0.35, eta_plus=25.0, eta_minus=15.0)
    assert cdf[0] == pytest.approx(0.0, abs=1e-10)
    assert cdf[1] == pytest.approx(1.0, abs=1e-10)


def test_kou_cdf_continuity_at_zero():
    """F_Z(0-) must equal F_Z(0) since both branches give (1-p) at z=0."""
    left = kou_cdf(np.array([-1e-9]), 0.35, 25.0, 15.0)[0]
    right = kou_cdf(np.array([0.0]), 0.35, 25.0, 15.0)[0]
    assert left == pytest.approx(right, abs=1e-6)
    assert right == pytest.approx(1.0 - 0.35, abs=1e-8)


def test_kou_kappa_J_requires_eta_plus_above_one():
    with pytest.raises(ValueError):
        kou_kappa_J(p=0.5, eta_plus=1.0, eta_minus=10.0)


def test_kou_kappa_J_known_value():
    # kappa_J = p*eta_plus/(eta_plus-1) + (1-p)*eta_minus/(eta_minus+1) - 1
    p, eta_plus, eta_minus = 0.35, 25.0, 15.0
    expected = p * eta_plus / (eta_plus - 1.0) + (1.0 - p) * eta_minus / (eta_minus + 1.0) - 1.0
    assert kou_kappa_J(p, eta_plus, eta_minus) == pytest.approx(expected)


def test_winding_cell_probabilities_sum_to_one_within_tolerance():
    delta, N, L = 0.05, 64, 3.2
    p_ell, epsilon_w, w = winding_cell_probabilities(delta, N, L, p=0.35, eta_plus=25.0,
                                                       eta_minus=15.0, tol=1e-14)
    assert np.all(p_ell >= -1e-14)
    assert p_ell.sum() == pytest.approx(1.0, abs=1e-12)
    assert epsilon_w <= 1e-14
    assert w >= 1


def test_winding_radius_grows_with_tighter_tolerance():
    delta, N, L = 0.05, 64, 3.2
    _, _, w_loose = winding_cell_probabilities(delta, N, L, 0.35, 25.0, 15.0, tol=1e-3)
    _, _, w_tight = winding_cell_probabilities(delta, N, L, 0.35, 25.0, 15.0, tol=1e-14)
    assert w_tight >= w_loose
