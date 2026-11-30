"""Layer split: endpoint-closed price-variance operator-splitting comparator
(paper Sec. 5.1): "The layer-split implementation applies the conditional
price transition first to a backward value surface and then the variance
transition, once per exercise interval and without substeps. In operator
notation its continuation action is P_V(P_X U), with discounting included
once."

Custom implementation of this specific splitting comparator (directional
composition of the paper's own endpoint-closed generators); no standard
library offers this exact price-variance splitting scheme for a Heston
jump-diffusion CTMC.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import expm

from src.ctmc import build_price_diffusion_generator_reference, build_jump_generator_reference, build_variance_generator


class LayerSplitPricer:
    """P_V(P_X U) once per exercise interval, discounting included once (Sec. 5.1)."""

    def __init__(self, x_nodes: np.ndarray, v_nodes: np.ndarray, kappa: float, theta: float,
                 sigma: float, rho: float, lam: float, p: float, eta_plus: float,
                 eta_minus: float, kappa_J: float, r: float):
        self.x_nodes, self.v_nodes = x_nodes, v_nodes
        self.nx, self.nv = len(x_nodes), len(v_nodes)
        self.r = r
        self.Q_V = build_variance_generator(v_nodes, kappa, theta, sigma)
        Q_J = build_jump_generator_reference(x_nodes, lam, p, eta_plus, eta_minus)
        # conditional price generator Q_X^{(j)} = Q_{X,D}^{(j)} + Q_J, one per variance node
        self.Q_X = [
            build_price_diffusion_generator_reference(x_nodes, v_nodes[j], kappa, theta,
                                                        sigma, rho, lam, kappa_J) + Q_J
            for j in range(self.nv)
        ]
        self._px_cache: dict[float, list[np.ndarray]] = {}
        self._pv_cache: dict[float, np.ndarray] = {}

    def _price_propagators(self, dt: float) -> list[np.ndarray]:
        if dt not in self._px_cache:
            self._px_cache[dt] = [expm(dt * Qx) for Qx in self.Q_X]
        return self._px_cache[dt]

    def _variance_propagator(self, dt: float) -> np.ndarray:
        if dt not in self._pv_cache:
            self._pv_cache[dt] = expm(dt * self.Q_V)
        return self._pv_cache[dt]

    def step(self, U: np.ndarray, dt: float) -> np.ndarray:
        """U has shape (Nv, Nx): first the conditional price transition P_X
        (one generator per variance row), then the variance transition P_V,
        with the single discount factor exp(-r*dt) applied once overall."""
        Px = self._price_propagators(dt)
        after_x = np.vstack([U[j] @ Px[j].T for j in range(self.nv)])  # shape (Nv, Nx)
        Pv = self._variance_propagator(dt)
        after_v = Pv @ after_x
        return np.exp(-self.r * dt) * after_v

    def bermudan_price(self, payoff: np.ndarray, maturities_dt: np.ndarray) -> np.ndarray:
        U = payoff.copy()
        for dt in maturities_dt:
            C = self.step(U, dt)
            U = np.maximum(payoff, C)
        return U
