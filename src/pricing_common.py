"""Shared grid and exercise-mesh utilities used by every pricer (paper Sec. 5.1).

The benchmark price and variance grids are uniform on the fixed computational
domain quoted in Table 2/Sec. 5.1 ("Scenario A uses x in [-1.5,1.5] and v in
[1e-4,0.60]; Scenario B uses x in [-2,2] and v in [1e-4,0.80]"); the paper does
not state a non-uniform variance-node rule for the synthetic benchmark grids
(only the empirical calibration grid in Sec. 6 uses a CIR-moment-based
interval, see src.calibration), so uniform spacing is used here for both axes
of exp_1-exp_5, consistent with Proposition 4.2's uniform price grid refinement.
"""

from __future__ import annotations

import time

import numpy as np

from src.model import direct_put_payoff, model_kappa_J


def uniform_grid(v_min: float, v_max: float, n: int) -> np.ndarray:
    """Uniform node set on [v_min, v_max] with n nodes."""
    return np.linspace(v_min, v_max, n)


def exercise_mesh(T: float, M: int) -> np.ndarray:
    """Uniform exercise intervals Delta_t = T/M, returned in backward order
    (last interval first), as consumed by FourierBlockPricer.bermudan_price."""
    dt = T / M
    return np.full(M, dt)


def american_put_payoff_surface(x_nodes: np.ndarray, v_nodes: np.ndarray, F0: float,
                                 V0: float, K: float, rho: float, sigma: float) -> np.ndarray:
    """Terminal/intrinsic payoff surface, shape (Nv, Nx)."""
    return direct_put_payoff(x_nodes, v_nodes, F0, V0, K, rho, sigma)


def price_at_initial_state(U: np.ndarray, x_nodes: np.ndarray, v_nodes: np.ndarray,
                            x0: float, v0: float) -> float:
    """Bicubic-quality bilinear interpolation of the surface at (x0, v0).

    The paper interpolates bicubically for the empirical off-grid evaluation
    (Sec. 6); for the synthetic benchmarks x0=0, v0=V0 and the grids are built
    so that these coincide with (or straddle narrowly) actual nodes, so plain
    bilinear interpolation is sufficient and is used uniformly here for the
    benchmark experiments (Sec. 5, not relying on bicubic smoothing).
    """
    from scipy.interpolate import RegularGridInterpolator

    interp = RegularGridInterpolator((v_nodes, x_nodes), U, method="linear")
    return float(interp([[v0, x0]])[0])


def build_pricer(method: str, x_min: float, x_max: float, nx: int, v_min: float, v_max: float,
                  nv: int, scenario: dict, r: float, **extra):
    """Single shared construction path for every comparator in exp_2-exp_5
    (paper Sec. 5.1), so each experiment script builds pricers identically.

    `method` is one of "fourier_block", "poly", "layer_split", "proj".
    Returns (pricer, x_nodes, v_nodes).
    """
    from src.fourier_block import FourierBlockPricer, price_grid_periodic
    from src.layer_split_pricer import LayerSplitPricer
    from src.poly_pricer import PolyPricer
    from src.proj_pricer import ProjPricer

    pricer_classes = {
        "fourier_block": FourierBlockPricer,
        "poly": PolyPricer,
        "layer_split": LayerSplitPricer,
        "proj": ProjPricer,
    }
    if method not in pricer_classes:
        raise ValueError(f"unknown method {method!r}; expected one of {sorted(pricer_classes)}")

    kappa_J = model_kappa_J(scenario["p"], scenario["eta_plus"], scenario["eta_minus"])
    v_nodes = uniform_grid(v_min, v_max, nv)
    common_args = (scenario["kappa"], scenario["theta"], scenario["sigma"], scenario["rho"],
                   scenario["lam"], scenario["p"], scenario["eta_plus"], scenario["eta_minus"],
                   kappa_J, r)

    if method == "fourier_block":
        pricer = FourierBlockPricer(x_min, x_max, nx, v_nodes, *common_args, **extra)
        x_nodes = pricer.x_nodes
    else:
        x_nodes, _, _ = price_grid_periodic(x_min, x_max, nx)
        pricer = pricer_classes[method](x_nodes, v_nodes, *common_args, **extra)
    return pricer, x_nodes, v_nodes


def cold_start_price(method: str, x_min: float, x_max: float, nx: int, v_min: float, v_max: float,
                      nv: int, scenario: dict, r: float, T: float, M: int, K: float, F0: float,
                      V0: float, threads: int = 1, **extra) -> tuple[float, float]:
    """Single-shot cold-start price and wall time (paper Sec. 5.1): model
    construction, method setup, and the online Bermudan recursion, restricted
    to `threads` BLAS/OpenMP threads. Returns (price, elapsed_seconds)."""
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=threads):
        t0 = time.perf_counter()
        pricer, x_nodes, v_nodes = build_pricer(method, x_min, x_max, nx, v_min, v_max, nv,
                                                  scenario, r, **extra)
        payoff = american_put_payoff_surface(x_nodes, v_nodes, F0, V0, K, scenario["rho"],
                                              scenario["sigma"])
        maturities_dt = exercise_mesh(T, M)
        U = pricer.bermudan_price(payoff, maturities_dt)
        price = price_at_initial_state(U, x_nodes, v_nodes, 0.0, V0)
        elapsed = time.perf_counter() - t0
    return price, elapsed
