"""Poly: unsplit endpoint-closed CTMC propagated by uniformization
(polynomial/Poisson-series semigroup approximation), paper Sec. 5.1
("Poly is the unsplit endpoint-closed CTMC propagated by the polynomial
semigroup approximation and provides a nonperiodic CTMC reference").

Custom implementation: standard uniformization (Jensen's method) applied to
the paper's own nonperiodic joint generator; not provided by a library for
this specific generator. `scipy.sparse` supplies only the linear-algebra
primitives (matrix-vector products) used here, not the uniformization
semigroup approximation itself.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.stats import poisson

from src.ctmc import build_joint_generator_sparse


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
        Q = build_joint_generator_sparse(x_nodes, v_nodes, kappa, theta, sigma, rho,
                                          lam, p, eta_plus, eta_minus, kappa_J)
        self.Q = Q - r * sp.identity(Q.shape[0], format="csr")
        max_exit = float((-self.Q.diagonal()).max())
        eps = np.finfo(float).eps
        self.q = (1.0 + 32.0 * eps) * max_exit
        self.P = sp.identity(Q.shape[0], format="csr") + self.Q / self.q
        self.pois_tol = pois_tol
        self.pois_max_degree = pois_max_degree
        self._degree_cache: dict[float, int] = {}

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

    def step(self, U_flat: np.ndarray, dt: float) -> np.ndarray:
        """Uniformized action of exp(dt*(Q-rI)) on a flattened state vector."""
        L = self._degree(dt)
        lam_pois = self.q * dt
        weights = poisson.pmf(np.arange(L + 1), lam_pois)
        weights[-1] = 1.0 - weights[:-1].sum()  # absorb the tail mass at the cap
        out = weights[0] * U_flat
        term = U_flat.copy()
        for n in range(1, L + 1):
            term = self.P @ term
            out = out + weights[n] * term
        return out

    def bermudan_price(self, payoff: np.ndarray, maturities_dt: np.ndarray) -> np.ndarray:
        """Backward Bermudan recursion on the flattened (Nv*Nx) state vector."""
        payoff_flat = payoff.reshape(-1)
        U = payoff_flat.copy()
        for dt in maturities_dt:
            C = self.step(U, dt)
            U = np.maximum(payoff_flat, C.real)
        return U.reshape(self.nv, self.nx)
