"""PROJ: regime-switching density-projection/FFT-convolution comparator
(paper Sec. 5.1): "PROJ follows the density-projection/FFT-convolution
framework of [22,23] ... PROJ implementation uses a linear projection basis
and N_dens = 2*Nx density coefficients, with frequency spacing
2*pi/(N_dens*Delta x). Its transformed-process regime-switching characteristic
exponent uses the same variance generator Q_V as the CTMC comparators, but
does not discretize the price generator with the CTMC price stencil."

The paper cites Kirkby [22] and Kirkby-Nguyen-Cui [23] for the PROJ
architecture itself (CTMC finite-state volatility + Fourier/density-projection
continuation); it does not restate PROJ's internal projection-kernel formula
in the text consulted for this replication. This module is our interpretation of that
architecture: at each variance regime the continuous Levy characteristic
exponent of the transformed-price SDE (diffusion + compensated Kou jumps)
replaces the discretized CTMC price generator used by Algorithm 1, the
regime-switching coupling uses the same Q_V as every other comparator, and
the projection onto piecewise-linear ("linear projection basis") density
elements is represented by the standard order-2 B-spline Fourier multiplier
sinc^2(u*Delta x/2) applied once per exercise step. This interpretation is
recorded as an assumption in results/RESULTS.md.

Custom implementation: no quantitative library (`arch`, `skfolio`,
`pyportfoliopt`) provides a CTMC-regime-switching PROJ pricer for an American
option; `scipy.fft` and `scipy.linalg.expm` supply only generic FFT and
matrix-exponential primitives, used here as in the other comparators.
"""

from __future__ import annotations

import numpy as np
import scipy.fft as spfft
from scipy.linalg import expm

from src.ctmc import build_variance_generator
from src.model import a2_diff, b_drift


def kou_characteristic_function(u: np.ndarray, p: float, eta_plus: float, eta_minus: float) -> np.ndarray:
    """phi_Z(u) = E[e^{iuZ}] for the Kou double-exponential jump law (eq. 34)."""
    return p * eta_plus / (eta_plus - 1j * u) + (1.0 - p) * eta_minus / (eta_minus + 1j * u)


class ProjPricer:
    """Regime-switching CTMC-PROJ comparator on an N_dens = ndens_factor*Nx
    zero-padded density grid, sharing the price grid spacing Delta x and the
    variance generator Q_V with every other comparator."""

    def __init__(self, x_nodes: np.ndarray, v_nodes: np.ndarray, kappa: float, theta: float,
                 sigma: float, rho: float, lam: float, p: float, eta_plus: float,
                 eta_minus: float, kappa_J: float, r: float, ndens_factor: int = 2):
        self.nx = len(x_nodes)
        self.delta = float(x_nodes[1] - x_nodes[0])
        self.nv = len(v_nodes)
        self.r = r
        self.ndens = ndens_factor * self.nx
        pad_total = self.ndens - self.nx
        self.pad_left = pad_total // 2
        self.pad_right = pad_total - self.pad_left
        self.nf = self.ndens // 2 + 1

        self.Q_V = build_variance_generator(v_nodes, kappa, theta, sigma)

        u = 2.0 * np.pi * np.arange(self.nf) / (self.ndens * self.delta)  # frequency spacing (Sec. 5.1)
        b = b_drift(v_nodes, kappa, theta, sigma, rho, lam, kappa_J)     # shape (nv,)
        a2 = a2_diff(v_nodes, rho)                                        # shape (nv,)
        phi_z = kou_characteristic_function(u, p, eta_plus, eta_minus)   # shape (nf,)
        # continuous Levy characteristic exponent per regime j, all frequencies k
        self.psi = (1j * np.outer(b, u) - 0.5 * np.outer(a2, u ** 2)
                    + lam * (phi_z - 1.0)[None, :])                      # shape (nv, nf)
        # order-2 (linear/hat) B-spline projection multiplier: sinc^2(u*delta/2),
        # with np.sinc(z) = sin(pi z)/(pi z) so sin(w)/w = np.sinc(w/pi)
        self.beta = np.sinc(u * self.delta / (2.0 * np.pi)) ** 2
        self._propagator_cache: dict[float, np.ndarray] = {}

    def _propagator(self, dt: float) -> np.ndarray:
        if dt in self._propagator_cache:
            return self._propagator_cache[dt]
        ident = np.eye(self.nv)
        prop = np.empty((self.nf, self.nv, self.nv), dtype=complex)
        for k in range(self.nf):
            Q_hat_k = self.Q_V + np.diag(self.psi[:, k])
            prop[k] = expm(dt * (Q_hat_k - self.r * ident)) * self.beta[k]
        self._propagator_cache[dt] = prop
        return prop

    def step(self, U: np.ndarray, dt: float) -> np.ndarray:
        """U has shape (Nv, Nx); zero-padded to N_dens, propagated per
        regime-switching frequency block, and cropped back to the Nx nodes."""
        prop = self._propagator(dt)
        U_pad = np.pad(U, ((0, 0), (self.pad_left, self.pad_right)))
        U_hat = spfft.rfft(U_pad, axis=1)
        C_hat = np.einsum("kvw,wk->vk", prop, U_hat)
        C_pad = spfft.irfft(C_hat, n=self.ndens, axis=1)
        return C_pad[:, self.pad_left:self.pad_left + self.nx]

    def bermudan_price(self, payoff: np.ndarray, maturities_dt: np.ndarray) -> np.ndarray:
        U = payoff.copy()
        for dt in maturities_dt:
            C = self.step(U, dt)
            U = np.maximum(payoff, C.real)
        return U
