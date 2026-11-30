"""Multi-day alternating calibration and state-space extension (paper Sec. 7, App. F.3).

Custom implementation: scipy.optimize covers the two sub-solvers the paper
specifies (trust-region-reflective least squares and Brent scalar search),
but the alternating Stage A/B round structure, the Feller-scaled sigma
reparameterization, and the pooled-RMSPE objective are the paper's own
design and are implemented here (no option-calibration library reproduces
this exact protocol).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
from scipy.optimize import least_squares, minimize_scalar

# Search box, paper Sec. 7.1 / App. F.3 (kappa, theta, z, rho, lam, p, eta_plus, eta_minus)
STRUCTURAL_BOUNDS = {
    "kappa": (0.1, 100.0),
    "theta": (0.001, 0.5),
    "z": (0.04, 0.999),
    "rho": (-0.99, 0.99),
    "lam": (0.1, 8.0),
    "p": (0.01, 0.99),
    "eta_plus": (1.1, 50.0),
    "eta_minus": (0.5, 50.0),
}
STRUCTURAL_ORDER = ("kappa", "theta", "z", "rho", "lam", "p", "eta_plus", "eta_minus")
V0_BOUNDS = (0.005, 0.35)  # paper Sec. 7.1


def sigma_of_z(kappa: float, theta: float, z: float) -> float:
    """Feller-scaled vol-of-vol: sigma = z * sigma_bar(kappa, theta), Sec. 7.1.

    sigma_bar = min(2, sqrt(2*kappa*theta/1.01)) keeps chi_F = 2*kappa*theta/sigma^2 > 1.01
    at every evaluation point without rejecting candidate vectors.
    """
    sigma_bar = min(2.0, np.sqrt(2.0 * kappa * theta / 1.01))
    return z * sigma_bar


def unpack_structural(vec: np.ndarray) -> dict[str, float]:
    return dict(zip(STRUCTURAL_ORDER, vec))


def rmspe(model_prices: np.ndarray, market_prices: np.ndarray) -> float:
    """Pooled root-mean-square percentage error, in percent (paper Sec. 7.2)."""
    model_prices = np.asarray(model_prices, dtype=float)
    market_prices = np.asarray(market_prices, dtype=float)
    assert market_prices.size > 0, "rmspe requires at least one quote"
    rel = (model_prices - market_prices) / market_prices
    return 100.0 * np.sqrt(np.mean(rel ** 2))


@dataclass
class CalibrationQuote:
    """One American-put market quote to be matched by the pricer."""

    day_index: int
    maturity: float
    strike: float
    futures_price: float
    market_price: float


@dataclass
class CalibrationResult:
    structural: dict[str, float]
    v0_by_day: dict[int, float]
    rounds_run: int
    pooled_rmspe: float
    converged: bool


def _stage_a_residuals(
    structural_vec: np.ndarray,
    quotes: Sequence[CalibrationQuote],
    v0_by_day: dict[int, float],
    price_fn: Callable[[dict[str, float], float, CalibrationQuote], float],
) -> np.ndarray:
    params = unpack_structural(structural_vec)
    params["sigma"] = sigma_of_z(params["kappa"], params["theta"], params["z"])
    residuals = np.empty(len(quotes))
    for i, q in enumerate(quotes):
        model_price = price_fn(params, v0_by_day[q.day_index], q)
        residuals[i] = (model_price - q.market_price) / q.market_price
    return residuals


def _stage_b_objective(
    v0: float,
    day_quotes: Sequence[CalibrationQuote],
    params: dict[str, float],
    price_fn: Callable[[dict[str, float], float, CalibrationQuote], float],
) -> float:
    residuals = [
        ((price_fn(params, v0, q) - q.market_price) / q.market_price) ** 2
        for q in day_quotes
    ]
    return float(np.mean(residuals))


def alternating_calibration(
    quotes: Sequence[CalibrationQuote],
    price_fn: Callable[[dict[str, float], float, CalibrationQuote], float],
    v0_init: dict[int, float],
    structural_init: np.ndarray,
    max_rounds: int = 20,
    rel_tol: float = 1.0e-3,
    stage_a_max_nfev: int | None = None,
) -> CalibrationResult:
    """Stage A/B alternating calibration (paper Sec. 7.1, App. F.3).

    Stage A: bounded trust-region-reflective least squares on the pooled
    relative-price residuals, holding each day's V0 fixed.
    Stage B: bounded scalar Brent search of each day's V0, holding the
    structural vector fixed; a day's update is kept only if it improves
    that day's own objective.
    Rounds alternate until the relative improvement of the pooled
    mean-squared objective falls below ``rel_tol`` or ``max_rounds`` is hit.
    """
    days = sorted({q.day_index for q in quotes})
    quotes_by_day = {d: [q for q in quotes if q.day_index == d] for d in days}
    v0_by_day = dict(v0_init)
    lower = np.array([STRUCTURAL_BOUNDS[k][0] for k in STRUCTURAL_ORDER])
    upper = np.array([STRUCTURAL_BOUNDS[k][1] for k in STRUCTURAL_ORDER])

    def joint_mse(struct_vec: np.ndarray, v0s: dict[int, float]) -> float:
        res = _stage_a_residuals(struct_vec, quotes, v0s, price_fn)
        return float(np.mean(res ** 2))

    struct_vec = np.clip(structural_init, lower, upper)
    prev_obj = joint_mse(struct_vec, v0_by_day)
    converged = False
    rounds_run = 0
    for rounds_run in range(1, max_rounds + 1):
        fit = least_squares(
            _stage_a_residuals, struct_vec, bounds=(lower, upper),
            args=(quotes, v0_by_day, price_fn), method="trf",
            max_nfev=stage_a_max_nfev,
        )
        struct_vec = fit.x
        params = unpack_structural(struct_vec)
        params["sigma"] = sigma_of_z(params["kappa"], params["theta"], params["z"])

        for d in days:
            current_v0 = v0_by_day[d]
            current_obj = _stage_b_objective(current_v0, quotes_by_day[d], params, price_fn)
            opt = minimize_scalar(
                _stage_b_objective, bounds=V0_BOUNDS, method="bounded",
                args=(quotes_by_day[d], params, price_fn),
            )
            if opt.fun < current_obj:
                v0_by_day[d] = float(opt.x)

        new_obj = joint_mse(struct_vec, v0_by_day)
        if prev_obj > 0 and abs(prev_obj - new_obj) / prev_obj < rel_tol:
            prev_obj = new_obj
            converged = True
            break
        prev_obj = new_obj

    params = unpack_structural(struct_vec)
    params["sigma"] = sigma_of_z(params["kappa"], params["theta"], params["z"])
    model_prices = np.array([price_fn(params, v0_by_day[q.day_index], q) for q in quotes])
    market_prices = np.array([q.market_price for q in quotes])
    return CalibrationResult(
        structural=params, v0_by_day=v0_by_day, rounds_run=rounds_run,
        pooled_rmspe=rmspe(model_prices, market_prices), converged=converged,
    )
