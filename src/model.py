"""Transformed-coordinate Heston jump-diffusion drift/diffusion (paper Sec. 2.1).

Custom implementation of the paper's specific decorrelating transform
X = log(F/F0) - (rho/sigma)(V - V0); no library implements this particular
futures-option transform.
"""

from __future__ import annotations

import numpy as np

from src.kou_jump import kou_kappa_J


def b_drift(v: np.ndarray | float, kappa: float, theta: float, sigma: float,
            rho: float, lam: float, kappa_J: float) -> np.ndarray:
    """Drift of the transformed price X (paper eq. between 1-5, Sec. 2.1):

    b(v) = -lam*kappa_J - v/2 - rho*kappa*(theta - v)/sigma
    """
    return -lam * kappa_J - np.asarray(v) / 2.0 - rho * kappa * (theta - np.asarray(v)) / sigma


def a2_diff(v: np.ndarray | float, rho: float) -> np.ndarray:
    """Diffusion coefficient of X: a^2(v) = (1-rho^2) v."""
    return (1.0 - rho ** 2) * np.asarray(v)


def mu_v(v: np.ndarray | float, kappa: float, theta: float) -> np.ndarray:
    """CIR drift of variance: mu(v) = kappa*(theta - v)."""
    return kappa * (theta - np.asarray(v))


def eta2_v(v: np.ndarray | float, sigma: float) -> np.ndarray:
    """CIR diffusion coefficient of variance: eta^2(v) = sigma^2 * v."""
    return sigma ** 2 * np.asarray(v)


def model_kappa_J(p: float, eta_plus: float, eta_minus: float) -> float:
    """Kou jump compensator kappa_J, reused from src.kou_jump."""
    return kou_kappa_J(p, eta_plus, eta_minus)


def normalized_put_payoff(x: np.ndarray, v: np.ndarray, rho: float, sigma: float, V0: float) -> np.ndarray:
    """Strike-normalized put payoff phi_1(y, v) = [1 - e^{y + rho(v-V0)/sigma}]^+.

    Here the grid variable plays the role of y = log(F/K) - rho(v-V0)/sigma
    (paper Sec. 4.1, "Strike normalization and off-grid evaluation").
    """
    x = np.asarray(x)[None, :]
    v = np.asarray(v)[:, None]
    return np.maximum(1.0 - np.exp(x + rho * (v - V0) / sigma), 0.0)


def direct_put_payoff(x: np.ndarray, v: np.ndarray, F0: float, V0: float, K: float,
                       rho: float, sigma: float) -> np.ndarray:
    """Direct (non-normalized) American put payoff on the (x, v) grid.

    Phi_K(x, v) = (K - F0 exp(x + rho(v - V0)/sigma))^+   (paper Sec. 2.1)
    Shape: (Nv, Nx).
    """
    x = np.asarray(x)[None, :]
    v = np.asarray(v)[:, None]
    futures = F0 * np.exp(x + rho * (v - V0) / sigma)
    return np.maximum(K - futures, 0.0)
