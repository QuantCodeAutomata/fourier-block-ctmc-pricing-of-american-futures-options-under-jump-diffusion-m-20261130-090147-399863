"""Poly: unsplit endpoint-closed CTMC propagated by uniformization
(polynomial/Poisson-series semigroup approximation), paper Sec. 5.1
("Poly is the unsplit endpoint-closed CTMC propagated by the polynomial
semigroup approximation and provides a nonperiodic CTMC reference").

Custom implementation: standard uniformization (Jensen's method) applied to
the paper's own nonperiodic joint generator; not provided by a library for
this specific generator. The joint generator Q = Q_V(x)I_Nx + I_Nv(x)(Q_X,D+Q_J)
- rI (eq. 16) is Kronecker-structured: Q_V and the price-diffusion band are
applied as shifted-array arithmetic, and the shared Nx x Nx nonlocal jump
kernel Q_J is applied to all Nv variance layers at once as one dense BLAS
matrix product (U @ Q_J.T), algebraically identical to the sparse Kronecker
matrix-vector product of `build_joint_generator_sparse` but without ever
materializing or multiplying the full Nv*Nx-dimensional sparse matrix.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import poisson

from src.ctmc import build_jump_generator_reference, build_price_diffusion_bands, build_variance_generator


class PolyPricer:
    """Nonperiodic endpoint-closed joint CTMC, propagated by uniformization.

    exp(dt*(Q - rI)) U0 is approximated by the Poisson-weighted power series
    sum_{n=0}^{L} e^{-q dt} (q dt)^n / n! * P^n U0, with P = I + (Q-rI)/q and
    q = (1+32*eps_mach)*max_i(-(Q-rI)_ii) (config.POIS_TOL truncation).
    """

    def __init__(self, x_nodes: np.ndarray, v_nodes: np.ndarray, kappa: float, theta: float,
                 sigma: float, rho: float, lam: float, p: float, eta_plus: float,
                 eta_minus: float, kappa_J: float, r: float,
                 pois_tol: float = 2.0e-8, pois_max_degree: int = 512):
        self.x_nodes, self.v_nodes = x_nodes, v_nodes
        self.nx, self.nv = len(x_nodes), len(v_nodes)
        self.r = r

        self.Q_V = build_variance_generator(v_nodes, kappa, theta, sigma)  # (Nv, Nv)
        self.Q_J = build_jump_generator_reference(x_nodes, lam, p, eta_plus, eta_minus)  # (Nx, Nx)
        self.Q_J_T = np.ascontiguousarray(self.Q_J.T)
        lower, diag, upper = build_price_diffusion_bands(
            x_nodes, v_nodes, kappa, theta, sigma, rho, lam, kappa_J)
        self.band_lower, self.band_diag, self.band_upper = lower, diag, upper

        qv_diag = np.diag(self.Q_V)  # (Nv,)
        qj_diag = np.diag(self.Q_J)  # (Nx,)
        total_diag = qv_diag[:, None] + diag + qj_diag[None, :] - r  # (Nv, Nx)
        max_exit = float((-total_diag).max())
        eps = np.finfo(float).eps
        self.q = (1.0 + 32.0 * eps) * max_exit

        self.pois_tol = pois_tol
        self.pois_max_degree = pois_max_degree
        self._degree_cache: dict[float, int] = {}

    def _apply_Q(self, U: np.ndarray) -> np.ndarray:
        """(Q - rI) U for U shaped (Nv, Nx) (eq. 16), via the Kronecker-sum
        decomposition instead of a materialized Nv*Nx x Nv*Nx matrix."""
        out = self.Q_V @ U  # variance coupling, (Nv,Nv)@(Nv,Nx)
        out += self.band_diag * U
        out[:, 1:] += self.band_lower[:, 1:] * U[:, :-1]
        out[:, :-1] += self.band_upper[:, :-1] * U[:, 1:]
        out += U @ self.Q_J_T  # shared nonlocal jump kernel, one BLAS matmul for all Nv rows
        out -= self.r * U
        return out

    def _apply_P(self, U: np.ndarray) -> np.ndarray:
        """P = I + (Q-rI)/q, the uniformization transition operator."""
        return U + self._apply_Q(U) / self.q

    def _degree(self, dt: float) -> int:
        """Smallest L with P(Poisson(q*dt) > L) <= pois_tol, capped (Sec. 5.1)."""
        if dt in self._degree_cache:
            return self._degree_cache[dt]
        lam_pois = self.q * dt
        L = int(lam_pois)
        while poisson.sf(L, lam_pois) > self.pois_tol:
            L += 1
            if L > self.pois_max_degree:
                raise RuntimeError(
                    f"Poisson truncation degree exceeded POIS_MAX_DEGREE={self.pois_max_degree} "
                    f"at dt={dt}: increase the cap or coarsen the grid (Sec. 5.1 uniformization)."
                )
        self._degree_cache[dt] = L
        return L

    def step(self, U: np.ndarray, dt: float) -> np.ndarray:
        """Uniformized action of exp(dt*(Q-rI)) on a state shaped (Nv, Nx)."""
        L = self._degree(dt)
        lam_pois = self.q * dt
        weights = poisson.pmf(np.arange(L + 1), lam_pois)
        weights[-1] = 1.0 - weights[:-1].sum()  # absorb the tail mass at the cap
        out = weights[0] * U
        term = U.copy()
        for n in range(1, L + 1):
            term = self._apply_P(term)
            out = out + weights[n] * term
        return out

    def bermudan_price(self, payoff: np.ndarray, maturities_dt: np.ndarray) -> np.ndarray:
        """Backward Bermudan recursion on the (Nv, Nx) state surface."""
        U = payoff.copy()
        for dt in maturities_dt:
            C = self.step(U, dt)
            U = np.maximum(payoff, C.real)
        return U
