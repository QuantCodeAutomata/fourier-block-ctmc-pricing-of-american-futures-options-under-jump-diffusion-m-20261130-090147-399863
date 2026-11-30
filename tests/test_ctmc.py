"""Unit tests for the nonperiodic endpoint-closed reference CTMC (paper Sec. 2.2)."""

from __future__ import annotations

import numpy as np
import pytest

from src.ctmc import (
    build_joint_generator_sparse, build_jump_generator_reference,
    build_price_diffusion_generator_reference, build_variance_generator,
)
from src.model import model_kappa_J

KAPPA_J = model_kappa_J(0.35, 25.0, 15.0)


def test_variance_generator_rows_sum_to_zero():
    v_nodes = np.linspace(1e-4, 0.6, 15)
    Q = build_variance_generator(v_nodes, kappa=3.0, theta=0.04, sigma=0.3)
    assert np.allclose(Q.sum(axis=1), 0.0, atol=1e-10)


def test_variance_generator_off_diagonal_nonnegative_and_diagonal_negative():
    v_nodes = np.linspace(1e-4, 0.6, 15)
    Q = build_variance_generator(v_nodes, kappa=3.0, theta=0.04, sigma=0.3)
    off_diag = Q - np.diag(np.diag(Q))
    assert np.all(off_diag >= -1e-12)
    assert np.all(np.diag(Q) <= 1e-12)


def test_price_diffusion_generator_rows_sum_to_zero():
    x_nodes = np.linspace(-1.5, 1.5, 31)
    Q = build_price_diffusion_generator_reference(x_nodes, v_j=0.04, kappa=3.0, theta=0.04,
                                                    sigma=0.3, rho=-0.6, lam=0.25, kappa_J=KAPPA_J)
    assert np.allclose(Q.sum(axis=1), 0.0, atol=1e-10)
    off_diag = Q - np.diag(np.diag(Q))
    assert np.all(off_diag >= -1e-12)


def test_jump_generator_rows_sum_to_zero_and_zero_on_diagonal_mass():
    x_nodes = np.linspace(-1.5, 1.5, 41)
    Q = build_jump_generator_reference(x_nodes, lam=0.25, p=0.35, eta_plus=25.0, eta_minus=15.0)
    assert np.allclose(Q.sum(axis=1), 0.0, atol=1e-8)
    off_diag = Q - np.diag(np.diag(Q))
    assert np.all(off_diag >= -1e-12)


def test_joint_generator_sparse_rows_sum_to_zero():
    x_nodes = np.linspace(-1.5, 1.5, 21)
    v_nodes = np.linspace(1e-4, 0.6, 9)
    Q = build_joint_generator_sparse(x_nodes, v_nodes, kappa=3.0, theta=0.04, sigma=0.3,
                                      rho=-0.6, lam=0.25, p=0.35, eta_plus=25.0, eta_minus=15.0,
                                      kappa_J=KAPPA_J)
    row_sums = np.asarray(Q.sum(axis=1)).ravel()
    assert np.allclose(row_sums, 0.0, atol=1e-7)
    assert Q.shape == (21 * 9, 21 * 9)
