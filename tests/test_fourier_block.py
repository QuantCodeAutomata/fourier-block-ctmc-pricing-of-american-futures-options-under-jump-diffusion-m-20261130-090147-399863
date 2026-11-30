"""Unit tests for the periodic Fourier-block CTMC and Algorithm 1 (paper Sec. 3-4).

Includes a small-grid regression of exp_1's algebraic equivalence claim
(dense matrix-exponential propagation versus the rFFT/block-exponential/irFFT
action), checked to double-precision roundoff.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.linalg import expm

from src.fourier_block import FourierBlockPricer, dense_periodic_generator, price_grid_periodic
from src.model import model_kappa_J

SCEN_A = dict(kappa=3.00, theta=0.04, sigma=0.30, rho=-0.60,
              lam=0.25, p=0.35, eta_plus=25.0, eta_minus=15.0)


def test_price_grid_periodic_ring_length_excludes_endpoint_duplication():
    x_nodes, delta, L = price_grid_periodic(-1.5, 1.5, 17)
    assert len(x_nodes) == 17
    assert delta == pytest.approx((1.5 - (-1.5)) / 16)
    assert L == pytest.approx(17 * delta)  # ring length is N*delta, not x_max-x_min


def test_fourier_block_matches_dense_propagation_to_machine_precision():
    nx, nv, dt, r = 17, 7, 1.0 / 12.0, 0.05
    v_nodes = np.linspace(1e-4, 0.60, nv)
    kappa_J = model_kappa_J(SCEN_A["p"], SCEN_A["eta_plus"], SCEN_A["eta_minus"])

    rng = np.random.default_rng(12345)
    U0 = rng.standard_normal((nv, nx))

    Q = dense_periodic_generator(-1.5, 1.5, nx, v_nodes, SCEN_A["kappa"], SCEN_A["theta"],
                                  SCEN_A["sigma"], SCEN_A["rho"], SCEN_A["lam"], SCEN_A["p"],
                                  SCEN_A["eta_plus"], SCEN_A["eta_minus"], kappa_J,
                                  winding_tol=1e-14, winding_max=10_000)
    ident = np.eye(nv * nx)
    U_dir = (expm(dt * (Q - r * ident)) @ U0.reshape(-1)).reshape(nv, nx)

    pricer = FourierBlockPricer(-1.5, 1.5, nx, v_nodes, SCEN_A["kappa"], SCEN_A["theta"],
                                 SCEN_A["sigma"], SCEN_A["rho"], SCEN_A["lam"], SCEN_A["p"],
                                 SCEN_A["eta_plus"], SCEN_A["eta_minus"], kappa_J, r)
    U_fft = pricer.step(U0, dt).real

    rel_err = np.max(np.abs(U_fft - U_dir)) / np.max(np.abs(U_dir))
    assert rel_err < 1e-10


def test_bermudan_recursion_dominates_payoff_everywhere():
    """The American/Bermudan value must never fall below the intrinsic payoff."""
    nx, nv = 41, 11
    v_nodes = np.linspace(1e-4, 0.60, nv)
    kappa_J = model_kappa_J(SCEN_A["p"], SCEN_A["eta_plus"], SCEN_A["eta_minus"])
    pricer = FourierBlockPricer(-1.5, 1.5, nx, v_nodes, SCEN_A["kappa"], SCEN_A["theta"],
                                 SCEN_A["sigma"], SCEN_A["rho"], SCEN_A["lam"], SCEN_A["p"],
                                 SCEN_A["eta_plus"], SCEN_A["eta_minus"], kappa_J, r=0.05)
    from src.model import direct_put_payoff
    payoff = direct_put_payoff(pricer.x_nodes, v_nodes, F0=40.0, V0=0.04, K=40.0, rho=-0.6, sigma=0.3)
    maturities_dt = np.full(20, 1.0 / 20.0)
    U = pricer.bermudan_price(payoff, maturities_dt)
    assert np.all(U >= payoff - 1e-10)


def test_propagator_is_cached_across_equal_dt_calls():
    nx, nv = 33, 9
    v_nodes = np.linspace(1e-4, 0.60, nv)
    kappa_J = model_kappa_J(SCEN_A["p"], SCEN_A["eta_plus"], SCEN_A["eta_minus"])
    pricer = FourierBlockPricer(-1.5, 1.5, nx, v_nodes, SCEN_A["kappa"], SCEN_A["theta"],
                                 SCEN_A["sigma"], SCEN_A["rho"], SCEN_A["lam"], SCEN_A["p"],
                                 SCEN_A["eta_plus"], SCEN_A["eta_minus"], kappa_J, r=0.05)
    prop1 = pricer.cached_propagator(0.01)
    prop2 = pricer.cached_propagator(0.01)
    assert prop1 is prop2
