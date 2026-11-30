"""Unit tests for the shared grid/exercise-mesh utilities and pricer factory
(paper Sec. 5.1), using small grids shared across every comparator."""

from __future__ import annotations

import numpy as np
import pytest

from src.pricing_common import (
    american_put_payoff_surface, build_pricer, cold_start_price, exercise_mesh,
    price_at_initial_state, uniform_grid,
)

SCEN_A = dict(kappa=3.00, theta=0.04, sigma=0.30, rho=-0.60,
              lam=0.25, p=0.35, eta_plus=25.0, eta_minus=15.0)


def test_exercise_mesh_sums_to_maturity():
    dt = exercise_mesh(T=5.0, M=1000)
    assert len(dt) == 1000
    assert dt.sum() == pytest.approx(5.0)


def test_uniform_grid_endpoints_and_count():
    grid = uniform_grid(1e-4, 0.6, 25)
    assert len(grid) == 25
    assert grid[0] == pytest.approx(1e-4)
    assert grid[-1] == pytest.approx(0.6)


def test_build_pricer_rejects_unknown_method():
    with pytest.raises(ValueError):
        build_pricer("not_a_method", -1.5, 1.5, 21, 1e-4, 0.6, 9, SCEN_A, r=0.05)


@pytest.mark.parametrize("method", ["fourier_block", "poly", "layer_split", "proj"])
def test_cold_start_price_is_nonnegative_and_finite(method):
    price, elapsed = cold_start_price(method, -1.5, 1.5, 25, 1e-4, 0.6, 9, SCEN_A, r=0.05,
                                       T=1.0, M=20, K=40.0, F0=40.0, V0=0.04, threads=1)
    assert np.isfinite(price)
    assert price >= 0.0
    assert elapsed >= 0.0


def test_american_put_payoff_surface_matches_direct_payoff_shape():
    x_nodes = np.linspace(-1.5, 1.5, 21)
    v_nodes = np.linspace(1e-4, 0.6, 9)
    payoff = american_put_payoff_surface(x_nodes, v_nodes, F0=40.0, V0=0.04, K=40.0,
                                          rho=-0.6, sigma=0.3)
    assert payoff.shape == (9, 21)
    assert np.all(payoff >= 0.0)


def test_price_at_initial_state_interpolates_within_payoff_bounds():
    x_nodes = np.linspace(-1.5, 1.5, 21)
    v_nodes = np.linspace(1e-4, 0.6, 9)
    payoff = american_put_payoff_surface(x_nodes, v_nodes, F0=40.0, V0=0.04, K=40.0,
                                          rho=-0.6, sigma=0.3)
    price = price_at_initial_state(payoff, x_nodes, v_nodes, 0.0, 0.04)
    assert 0.0 <= price <= 40.0
