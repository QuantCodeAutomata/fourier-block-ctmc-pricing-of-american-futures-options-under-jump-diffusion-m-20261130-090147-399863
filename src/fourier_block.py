"""Periodic Fourier-block CTMC construction and Algorithm 1 (paper Sec. 3-4).

Custom implementation of the paper's own Fourier-block diagonalization of the
periodic joint generator; this exact construction (circulant price blocks +
wrapped Kou jump coefficients + per-frequency Nv x Nv block exponentials) is
not available in any standard library. `scipy.fft.rfft`/`irfft` are used for
the DFT step and `scipy.linalg.expm` for the small Nv x Nv block exponentials,
exactly as specified in the paper (Sec. 5.1: "Fourier blocks are exponentiated
with SciPy matrix exponentials").
"""

from __future__ import annotations

import numpy as np
import scipy.fft as spfft
from scipy.linalg import expm

from src.ctmc import _endpoint_rate, _interior_rates, build_variance_generator
from src.kou_jump import winding_cell_probabilities
from src.model import a2_diff, b_drift


def price_grid_periodic(x_min: float, x_max: float, nx: int) -> tuple[np.ndarray, float, float]:
    """Uniform price nodes on a closed interval, periodic ring length L = N*delta
    (paper Sec. 3.1: "the ring length is N*delta, not x_max - x_min")."""
    x_nodes = np.linspace(x_min, x_max, nx)
    delta = (x_max - x_min) / (nx - 1)
    L = nx * delta
    return x_nodes, delta, L


def circulant_price_rates(delta: float, v_j: float, kappa: float, theta: float, sigma: float,
                           rho: float, lam: float, kappa_J: float) -> tuple[float, float, float]:
    """Translation-invariant interior rates (q_down, q_diag, q_up) of the
    circulant price block C_j on a uniform periodic grid (paper eq. 31, which
    reuses the reference-chain interior rates (10) with periodic wrapping).
    """
    drift = b_drift(v_j, kappa, theta, sigma, rho, lam, kappa_J)
    diff2 = a2_diff(v_j, rho)
    q_down, q_up = _interior_rates(drift, diff2, delta, delta)
    return q_down, -(q_down + q_up), q_up


def wrapped_jump_coeffs(delta: float, nx: int, L: float, lam: float, p: float,
                         eta_plus: float, eta_minus: float, tol: float, w_max: int
                         ) -> tuple[np.ndarray, float, int]:
    """Wrapped jump coefficients c_ell (paper eq. 32-33, 37) with truncated
    winding radius W. Returns (c, epsilon_w, W)."""
    p_ell, epsilon_w, w = winding_cell_probabilities(delta, nx, L, p, eta_plus, eta_minus, tol, w_max)
    c = lam * p_ell.copy()
    c[0] = -lam * p_ell[1:].sum()
    return c, epsilon_w, w


def _price_block_eigenvalues(q_down: float, q_diag: float, q_up: float, nx: int) -> np.ndarray:
    """Eigenvalues of the circulant C_j at every DFT frequency k=0..nx-1
    (paper Sec. 3.2): lambda_j(k) = q_down*e^{-i theta_k} + q_diag + q_up*e^{i theta_k},
    theta_k = 2*pi*k/nx."""
    k = np.arange(nx)
    theta_k = 2.0 * np.pi * k / nx
    return q_down * np.exp(-1j * theta_k) + q_diag + q_up * np.exp(1j * theta_k)


def _jump_block_eigenvalues(c: np.ndarray) -> np.ndarray:
    """Eigenvalues of the circulant jump operator C_J (eq. 33): since
    (C_J w)_i = sum_l c_l w_{i+l}, lambda(k) = sum_l c_l e^{i*2pi*k*l/N} = N*ifft(c)[k].
    """
    n = len(c)
    return n * np.fft.ifft(c)


class FourierBlockPricer:
    """Algorithm 1: FFT-block CTMC pricing with reusable half-spectrum propagators."""

    def __init__(self, x_min: float, x_max: float, nx: int, v_nodes: np.ndarray,
                 kappa: float, theta: float, sigma: float, rho: float, lam: float,
                 p: float, eta_plus: float, eta_minus: float, kappa_J: float, r: float,
                 winding_tol: float = 1e-14, winding_max: int = 10_000):
        self.x_nodes, self.delta, self.L = price_grid_periodic(x_min, x_max, nx)
        self.nx, self.nv = nx, len(v_nodes)
        self.v_nodes = v_nodes
        self.rho, self.sigma, self.r = rho, sigma, r
        self.Q_V = build_variance_generator(v_nodes, kappa, theta, sigma)

        c, self.epsilon_w, self.W = wrapped_jump_coeffs(
            self.delta, nx, self.L, lam, p, eta_plus, eta_minus, winding_tol, winding_max)
        self.jump_eig = _jump_block_eigenvalues(c)  # length nx, complex

        # circulant price-block rates per variance node j
        self.price_rates = [
            circulant_price_rates(self.delta, v_nodes[j], kappa, theta, sigma, rho, lam, kappa_J)
            for j in range(self.nv)
        ]
        self.price_eig = np.stack(
            [_price_block_eigenvalues(*self.price_rates[j], nx) for j in range(self.nv)], axis=1
        )  # shape (nx, nv)

        self.nf = nx // 2 + 1   # retained half-spectrum (rFFT), eq. in Sec. 3.2
        self._propagator_cache: dict[float, np.ndarray] = {}

    def frequency_blocks(self) -> np.ndarray:
        """Q_hat_k = Q_V + diag(price_eig[k,:] + jump_eig[k]), k=0..nf-1 (eq. 43)."""
        blocks = np.empty((self.nf, self.nv, self.nv), dtype=complex)
        for k in range(self.nf):
            diag_k = self.price_eig[k, :] + self.jump_eig[k]
            blocks[k] = self.Q_V + np.diag(diag_k)
        return blocks

    def cached_propagator(self, dt: float) -> np.ndarray:
        """exp(dt*(Q_hat_k - r*I)) for every retained frequency k, cached by dt
        (Algorithm 1, lines 3-5)."""
        if dt in self._propagator_cache:
            return self._propagator_cache[dt]
        blocks = self.frequency_blocks()
        prop = np.empty_like(blocks)
        ident = np.eye(self.nv)
        for k in range(self.nf):
            prop[k] = expm(dt * (blocks[k] - self.r * ident))
        self._propagator_cache[dt] = prop
        return prop

    def step(self, U: np.ndarray, dt: float) -> np.ndarray:
        """One continuation step: rFFT_X -> block exponential -> irFFT_X (eq. 45).
        U has shape (Nv, Nx); returns the continuation surface C of the same shape.
        """
        prop = self.cached_propagator(dt)
        U_hat = spfft.rfft(U, axis=1)            # shape (Nv, nf)
        C_hat = np.einsum("kvw,wk->vk", prop, U_hat)
        C = spfft.irfft(C_hat, n=self.nx, axis=1)
        return C

    def bermudan_price(self, payoff: np.ndarray, maturities_dt: np.ndarray) -> np.ndarray:
        """Backward Bermudan recursion (eq. 46 / Algorithm 1, lines 6-12).

        `payoff` has shape (Nv, Nx). `maturities_dt` lists the Delta_t of each
        exercise interval, from t_{M-1}->t_M down to t_0->t_1 order is not
        required by the caller: the recursion itself proceeds backward and
        expects `maturities_dt` ordered from the last interval to the first.
        """
        U = payoff.copy()
        for dt in maturities_dt:
            C = self.step(U, dt)
            U = np.maximum(payoff, C.real)
        return U


def dense_periodic_generator(x_min: float, x_max: float, nx: int, v_nodes: np.ndarray,
                              kappa: float, theta: float, sigma: float, rho: float,
                              lam: float, p: float, eta_plus: float, eta_minus: float,
                              kappa_J: float, winding_tol: float, winding_max: int
                              ) -> np.ndarray:
    """Dense (Nv*Nx) x (Nv*Nx) periodic joint generator Q_{h,per}^{[W]}
    (variance-major ordering: state index = j*Nx + i), built directly in real
    space from the circulant blocks and the wrapped jump operator. Used only
    for the small exp_1 verification grid where a dense matrix is feasible.
    """
    x_nodes, delta, L = price_grid_periodic(x_min, x_max, nx)
    nv = len(v_nodes)
    Q_V = build_variance_generator(v_nodes, kappa, theta, sigma)
    c, _, _ = wrapped_jump_coeffs(delta, nx, L, lam, p, eta_plus, eta_minus, winding_tol, winding_max)

    Q = np.zeros((nv * nx, nv * nx))
    # Q_V (x) I_Nx block
    for j in range(nv):
        for ell in range(nv):
            if Q_V[j, ell] != 0.0:
                rows = slice(j * nx, (j + 1) * nx)
                cols = slice(ell * nx, (ell + 1) * nx)
                Q[rows, cols] += Q_V[j, ell] * np.eye(nx)
    # diagonal price blocks C_j (circulant) + jump operator C_J (same for all j)
    C_J = np.zeros((nx, nx))
    for i in range(nx):
        for ell in range(nx):
            C_J[i, (i + ell) % nx] += c[ell]
    for j in range(nv):
        q_down, q_diag, q_up = circulant_price_rates(delta, v_nodes[j], kappa, theta, sigma, rho, lam, kappa_J)
        C_j = np.zeros((nx, nx))
        for i in range(nx):
            C_j[i, i] = q_diag
            C_j[i, (i - 1) % nx] += q_down
            C_j[i, (i + 1) % nx] += q_up
        block = slice(j * nx, (j + 1) * nx)
        Q[block, block] += C_j + C_J
    return Q
