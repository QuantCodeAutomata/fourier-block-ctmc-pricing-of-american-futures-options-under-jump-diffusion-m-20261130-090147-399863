"""Nonperiodic endpoint-closed reference CTMC (paper Sec. 2.2, eq. 8-19).

Custom implementation: this specific moment-matched birth-death/jump-cell
CTMC construction is the paper's own discretization, not available in any
quantitative library (verified: `hmmlearn` models hidden Markov chains with
given transition probabilities, not a generator built from local moment
matching of a diffusion-jump SDE; no equivalent in skfolio/pyportfoliopt).
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from src.kou_jump import winding_cell_probabilities
from src.model import a2_diff, b_drift, eta2_v, mu_v


def _interior_rates(drift: np.ndarray, diff2: np.ndarray, delta_minus: np.ndarray,
                     delta_plus: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Interior birth-death rates with second-moment rebalancing (eq. 8-10).

    Returns (q_down, q_up): the down- and up-neighbor rates at each interior
    node. `drift`, `diff2`, `delta_minus`, `delta_plus` are arrays of the same
    shape (broadcastable), one entry per interior node.
    """
    mu_plus = np.maximum(drift, 0.0)
    mu_minus = np.maximum(-drift, 0.0)
    eff_diff2 = np.maximum(diff2, mu_plus * delta_plus + mu_minus * delta_minus)  # eq. 8
    q_down = (eff_diff2 - delta_plus * drift) / (delta_minus * (delta_minus + delta_plus))  # eq. 9/10
    q_up = (eff_diff2 + delta_minus * drift) / (delta_plus * (delta_minus + delta_plus))
    return q_down, q_up


def _endpoint_rate(drift: float, diff2: float, delta: float, lower: bool) -> float:
    """One-sided endpoint closure (paper eq. 19, reducing to eq. 25 at v=0).

    Lower endpoint (single up-neighbor):  q = (diff2/delta^2 + drift/delta)^+
    Upper endpoint (single down-neighbor): q = (diff2/delta^2 - drift/delta)^+
    """
    if lower:
        return max(diff2 / delta ** 2 + drift / delta, 0.0)
    return max(diff2 / delta ** 2 - drift / delta, 0.0)


def build_variance_generator(v_nodes: np.ndarray, kappa: float, theta: float, sigma: float) -> np.ndarray:
    """Dense Nv x Nv variance generator Q_V^h (eq. 9, endpoint closure eq. 19/25)."""
    nv = len(v_nodes)
    Q = np.zeros((nv, nv))
    drift = mu_v(v_nodes, kappa, theta)
    diff2 = eta2_v(v_nodes, sigma)
    dm = np.diff(v_nodes)  # dm[j] = v[j+1]-v[j], length nv-1
    for j in range(1, nv - 1):
        d_minus, d_plus = dm[j - 1], dm[j]
        q_down, q_up = _interior_rates(drift[j], diff2[j], d_minus, d_plus)
        Q[j, j - 1] = q_down
        Q[j, j + 1] = q_up
        Q[j, j] = -(q_down + q_up)
    Q[0, 1] = _endpoint_rate(drift[0], diff2[0], dm[0], lower=True)
    Q[0, 0] = -Q[0, 1]
    Q[nv - 1, nv - 2] = _endpoint_rate(drift[nv - 1], diff2[nv - 1], dm[-1], lower=False)
    Q[nv - 1, nv - 1] = -Q[nv - 1, nv - 2]
    return Q


def build_price_diffusion_generator_reference(x_nodes: np.ndarray, v_j: float, kappa: float,
                                               theta: float, sigma: float, rho: float,
                                               lam: float, kappa_J: float) -> np.ndarray:
    """Dense Nx x Nx conditional price diffusion generator Q_X,D^{h,(j)} (eq. 10),
    with the nonperiodic one-sided endpoint closure (eq. 19) at both ends.
    """
    nx = len(x_nodes)
    Q = np.zeros((nx, nx))
    drift = b_drift(v_j, kappa, theta, sigma, rho, lam, kappa_J)
    diff2 = a2_diff(v_j, rho)
    dm = np.diff(x_nodes)
    for i in range(1, nx - 1):
        d_minus, d_plus = dm[i - 1], dm[i]
        q_down, q_up = _interior_rates(drift, diff2, d_minus, d_plus)
        Q[i, i - 1] = q_down
        Q[i, i + 1] = q_up
        Q[i, i] = -(q_down + q_up)
    Q[0, 1] = _endpoint_rate(drift, diff2, dm[0], lower=True)
    Q[0, 0] = -Q[0, 1]
    Q[nx - 1, nx - 2] = _endpoint_rate(drift, diff2, dm[-1], lower=False)
    Q[nx - 1, nx - 1] = -Q[nx - 1, nx - 2]
    return Q


def build_jump_generator_reference(x_nodes: np.ndarray, lam: float, p: float,
                                    eta_plus: float, eta_minus: float) -> np.ndarray:
    """Dense Nx x Nx nonlocal jump generator Q_J^h via nearest-cell projection
    (paper eq. 13-14): cells are half-open intervals around each node, and
    q_im^J = lam * nu_Z(C_m - x_i) for m != i.
    """
    from src.kou_jump import kou_cdf

    nx = len(x_nodes)
    mid = (x_nodes[:-1] + x_nodes[1:]) / 2.0  # cell boundaries between nodes
    edges = np.concatenate(([-np.inf], mid, [np.inf]))  # nx+1 edges -> nx cells
    Q = np.zeros((nx, nx))
    for i in range(nx):
        # cell boundaries relative to x_i
        rel_edges = edges - x_nodes[i]
        cdf_vals = kou_cdf(np.clip(rel_edges, -1e10, 1e10), p, eta_plus, eta_minus)
        cdf_vals[0], cdf_vals[-1] = 0.0, 1.0
        cell_mass = np.diff(cdf_vals)  # probability landing in each cell, length nx
        Q[i, :] = lam * cell_mass
        Q[i, i] = 0.0
        Q[i, i] -= Q[i, :].sum()
    return Q


def build_price_diffusion_bands(x_nodes: np.ndarray, v_nodes: np.ndarray, kappa: float,
                                 theta: float, sigma: float, rho: float, lam: float,
                                 kappa_J: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Banded (lower, diag, upper) representation of the conditional price
    diffusion generator Q_X,D^{h,(j)} (eq. 10, endpoint closure eq. 19) at
    every variance level j, shape (Nv, Nx) each.

    Algebraically identical to stacking the dense Nx x Nx matrices returned
    by `build_price_diffusion_generator_reference` for every v_j, but built
    with vectorized moment-matching formulas (no Nx x Nx dense allocation per
    v-level), so the "Poly" uniformization can apply this tridiagonal part as
    O(Nx*Nv) shifted-array arithmetic instead of O(Nx^2*Nv) dense/sparse
    matrix-vector products (same CTMC, faster linear algebra).
    """
    nx, nv = len(x_nodes), len(v_nodes)
    drift = b_drift(v_nodes, kappa, theta, sigma, rho, lam, kappa_J)  # (Nv,)
    diff2 = a2_diff(v_nodes, rho)  # (Nv,)
    dm = np.diff(x_nodes)  # (Nx-1,)
    lower = np.zeros((nv, nx))
    diag = np.zeros((nv, nx))
    upper = np.zeros((nv, nx))
    if nx > 2:
        d_minus, d_plus = dm[:-1][None, :], dm[1:][None, :]  # (1, Nx-2)
        mu_plus = np.maximum(drift[:, None], 0.0)
        mu_minus = np.maximum(-drift[:, None], 0.0)
        eff_diff2 = np.maximum(diff2[:, None], mu_plus * d_plus + mu_minus * d_minus)
        q_down = (eff_diff2 - d_plus * drift[:, None]) / (d_minus * (d_minus + d_plus))
        q_up = (eff_diff2 + d_minus * drift[:, None]) / (d_plus * (d_minus + d_plus))
        lower[:, 1:nx - 1] = q_down
        upper[:, 1:nx - 1] = q_up
        diag[:, 1:nx - 1] = -(q_down + q_up)
    upper[:, 0] = np.maximum(diff2 / dm[0] ** 2 + drift / dm[0], 0.0)
    diag[:, 0] = -upper[:, 0]
    lower[:, nx - 1] = np.maximum(diff2 / dm[-1] ** 2 - drift / dm[-1], 0.0)
    diag[:, nx - 1] = -lower[:, nx - 1]
    return lower, diag, upper


def build_joint_generator_sparse(x_nodes: np.ndarray, v_nodes: np.ndarray, kappa: float,
                                  theta: float, sigma: float, rho: float, lam: float,
                                  p: float, eta_plus: float, eta_minus: float,
                                  kappa_J: float) -> sp.csr_matrix:
    """Full nonperiodic joint generator Q_h^J (eq. 16), vectorized with
    variance-major ordering: state index = j*Nx + i. Returned as a sparse
    CSR matrix (used by the uniformization-propagated "Poly" pricer so that
    grids with tens of thousands of states remain memory-feasible).
    """
    nx, nv = len(x_nodes), len(v_nodes)
    Q_V = build_variance_generator(v_nodes, kappa, theta, sigma)
    Q_J = build_jump_generator_reference(x_nodes, lam, p, eta_plus, eta_minus)

    # Q_V (x) I_Nx : variance transitions act identically across all Nx price columns.
    blocks = []
    for j in range(nv):
        row_blocks = []
        for ell in range(nv):
            if Q_V[j, ell] != 0.0:
                row_blocks.append((ell, Q_V[j, ell] * sp.identity(nx, format="csr")))
        blocks.append(row_blocks)

    rows_sp = []
    for j in range(nv):
        row_mats = [sp.csr_matrix((nx, nx)) for _ in range(nv)]
        for ell, mat in blocks[j]:
            row_mats[ell] = row_mats[ell] + mat
        # conditional price diffusion + jumps live on the diagonal block j
        Q_X_j = build_price_diffusion_generator_reference(
            x_nodes, v_nodes[j], kappa, theta, sigma, rho, lam, kappa_J) + Q_J
        row_mats[j] = row_mats[j] + sp.csr_matrix(Q_X_j)
        rows_sp.append(sp.hstack(row_mats, format="csr"))
    Q = sp.vstack(rows_sp, format="csr")
    return Q
