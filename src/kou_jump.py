"""Kou double-exponential jump law (paper eq. 34-38).

Custom implementation: the Kou CDF, compensator kappa_J, and the periodic
winding sum are specific closed-form objects defined in the paper and are not
provided by a standard quantitative-finance library (verified: `arch`,
`scipy.stats` provide neither the compensator kappa_J nor the wrapped/winding
construction used by the Fourier-block method).
"""

from __future__ import annotations

import numpy as np


def kou_cdf(z: np.ndarray | float, p: float, eta_plus: float, eta_minus: float) -> np.ndarray:
    """CDF of the Kou double-exponential jump law (paper eq. 35).

    F_Z(z) = (1-p) e^{eta_minus z}            for z < 0
           = 1 - p e^{-eta_plus z}            for z >= 0
    """
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    neg = z < 0
    out[neg] = (1.0 - p) * np.exp(eta_minus * z[neg])
    out[~neg] = 1.0 - p * np.exp(-eta_plus * z[~neg])
    return out


def kou_kappa_J(p: float, eta_plus: float, eta_minus: float) -> float:
    """Jump compensator kappa_J = E[e^Z] - 1 for the Kou law (paper eq. 36).

    kappa_J = p*eta_plus/(eta_plus-1) + (1-p)*eta_minus/(eta_minus+1) - 1
    Requires eta_plus > 1 for E[e^Z] to be finite.
    """
    if eta_plus <= 1.0:
        raise ValueError("eta_plus must exceed 1 for the Kou compensator to be finite")
    return p * eta_plus / (eta_plus - 1.0) + (1.0 - p) * eta_minus / (eta_minus + 1.0) - 1.0


def winding_cell_probabilities(
    delta: float, N: int, L: float, p: float, eta_plus: float, eta_minus: float,
    tol: float = 1e-14, w_max: int = 10_000,
) -> tuple[np.ndarray, float, int]:
    """Truncated winding sum p_ell^[W] for the periodic jump cells (eq. 32, 37).

    I_ell = ((ell-1/2)*delta, (ell+1/2)*delta] for ell=0..N-1 (ring of length L).
    p_ell^[W] = sum_{z=-W}^{W} [F_Z((ell+1/2)*delta + z*L) - F_Z((ell-1/2)*delta + z*L)]

    The winding radius W is increased until the omitted probability mass
    epsilon_W = 1 - sum_ell p_ell^[W] is below `tol`, or `w_max` is reached
    (paper Sec. 3.1: "not the number of Fourier modes ... controls only the
    truncation of the wrapped jump law").

    Returns (p_ell, epsilon_w, W_used).
    """
    ell = np.arange(N)
    centered = ell - N * (ell > N // 2)  # map to (-N/2, N/2] for numerical symmetry
    lo = (centered - 0.5) * delta
    hi = (centered + 0.5) * delta

    w = 1
    while True:
        z = np.arange(-w, w + 1)
        shifts = z * L
        p_ell = np.zeros(N)
        for s in shifts:
            p_ell += kou_cdf(hi + s, p, eta_plus, eta_minus) - kou_cdf(lo + s, p, eta_plus, eta_minus)
        epsilon_w = abs(1.0 - p_ell.sum())
        if epsilon_w <= tol or w >= w_max:
            break
        w *= 2
    w = min(w, w_max)
    return p_ell, epsilon_w, w
