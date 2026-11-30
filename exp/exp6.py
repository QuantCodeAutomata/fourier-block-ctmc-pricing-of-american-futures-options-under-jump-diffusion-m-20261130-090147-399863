"""exp_6: SHFE gold American-option empirical calibration and cross-date
pricing (paper Sec. 6-7, Table 9/10, p.37-47).

The paper calibrates an eight-parameter Heston-Kou futures model to Shanghai
Futures Exchange (SHFE) gold American put quotes (Sep 25 - Oct 16, 2023,
chains AU2312/AU2402/AU2404), extends the estimation to a 120-day panel
under a two-measure state-space specification, and evaluates cross-date
pricing on 15 out-of-sample dates.

This script first attempts the real data path documented in
``data/data_loader.py`` (Dataloader ``fetch-ohlcvs`` for the SHFE futures
series, Massive REST for the exchange/reference metadata). SHFE is not a
venue covered by the subscribed Massive/Dataloader entitlement or by the
Dataloader's Yahoo Finance backstop (which serves only U.S.-listed equities
and ETFs), so every attempt is recorded and the script stops there: no
empirical calibration number is produced from a source other than the
chains the paper specifies.

To still exercise the estimator described in Sec. 7.1/App. F.3 end to end,
the script then runs it on quotes generated from the pricer itself at a
known parameter vector (an implementation self-test, not a substitute for
the paper's market-based results). Only the recovered-vs-true parameter
table is written to results/; no simulated price series is persisted.

Run: python -m exp.exp6
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from data.data_loader import DataUnavailableError, load_shfe_gold_option_quotes
from src.calibration import (
    CalibrationQuote, STRUCTURAL_ORDER, alternating_calibration, sigma_of_z,
)
from src.config import (
    EXP6_CALIB_CHAINS, EXP6_CALIB_END, EXP6_CALIB_START, EXP6_EXPECTED_RMSPE,
    EXP6_MESH_PER_YEAR, EXP6_PRICING_GRID, R,
)
from src.pricing_common import (
    american_put_payoff_surface, build_pricer, exercise_mesh, price_at_initial_state,
)

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def attempt_real_data() -> dict:
    """Record the outcome of the documented real-data path for SHFE gold
    options; raises nothing, returns a JSON-serializable availability report.
    """
    try:
        load_shfe_gold_option_quotes(EXP6_CALIB_START, EXP6_CALIB_END, EXP6_CALIB_CHAINS)
        return {"available": True}
    except DataUnavailableError as exc:
        return {
            "available": False,
            "calibration_window": [EXP6_CALIB_START, EXP6_CALIB_END],
            "chains": list(EXP6_CALIB_CHAINS),
            "reason": str(exc),
        }


def price_american_put(params: dict, v0: float, maturity: float, strike: float,
                        futures_price: float, nx: int, nv: int) -> float:
    """Fourier-block price of one American put on the paper's calibration
    grid (Sec. 6: 500x60 states, exercise mesh of 100 dates per year)."""
    scenario = {
        "kappa": params["kappa"], "theta": params["theta"], "sigma": params["sigma"],
        "rho": params["rho"], "lam": params["lam"], "p": params["p"],
        "eta_plus": params["eta_plus"], "eta_minus": params["eta_minus"],
    }
    log_moneyness = np.log(futures_price / strike)
    half_width = max(0.8, 0.8 * np.sqrt(maturity / (30.0 / 365.0)))  # Sec. 6
    x_min = min(-half_width, log_moneyness - 0.05)
    x_max = max(half_width, log_moneyness + 0.05)
    v_mean = params["theta"] + (v0 - params["theta"]) * np.exp(-params["kappa"] * maturity / 2)
    v_var = (v0 * params["sigma"] ** 2 * params["kappa"]) * maturity  # order-of-magnitude CIR spread
    v_std = np.sqrt(max(v_var, 1e-8))
    v_min = max(1e-4, v_mean - 5.5 * v_std)
    v_max = max(v_mean + 5.5 * v_std, v0 * 1.2)
    pricer, x_nodes, v_nodes = build_pricer("fourier_block", x_min, x_max, nx, v_min, v_max,
                                             nv, scenario, R)
    payoff = american_put_payoff_surface(x_nodes, v_nodes, futures_price, v0, strike,
                                          scenario["rho"], scenario["sigma"])
    m_dates = max(1, int(np.ceil(EXP6_MESH_PER_YEAR * maturity)))
    U = pricer.bermudan_price(payoff, exercise_mesh(maturity, m_dates))
    price = price_at_initial_state(U, x_nodes, v_nodes, log_moneyness, v0)
    return max(price, max(strike - futures_price, 0.0))


def implementation_self_test(nx: int, nv: int, n_quotes: int, seed: int) -> dict:
    """Generate quotes from the pricer at a known parameter vector and check
    that the Sec. 7.1 alternating Stage A/B estimator recovers them.

    Only aggregate true-vs-recovered parameter values are returned; no
    simulated price series is written to disk.
    """
    rng = np.random.default_rng(seed)
    true_params = {
        "kappa": 3.0, "theta": 0.05, "z": 0.5, "rho": -0.4, "lam": 1.2,
        "p": 0.4, "eta_plus": 8.0, "eta_minus": 6.0,
    }
    true_params["sigma"] = sigma_of_z(true_params["kappa"], true_params["theta"], true_params["z"])
    futures_price = 400.0
    days = [0, 1]
    v0_true = {0: 0.045, 1: 0.052}

    def price_fn(params: dict, v0: float, q: CalibrationQuote) -> float:
        return price_american_put(params, v0, q.maturity, q.strike, q.futures_price, nx, nv)

    quotes = []
    maturities = rng.uniform(0.2, 0.6, n_quotes)
    moneyness = rng.uniform(-0.1, 0.1, n_quotes)
    for i in range(n_quotes):
        day = days[i % len(days)]
        strike = futures_price * np.exp(-moneyness[i])
        clean = CalibrationQuote(day, float(maturities[i]), float(strike), futures_price, 0.0)
        model_price = price_fn(true_params, v0_true[day], clean)
        noisy = model_price * (1.0 + rng.normal(0.0, 0.002))
        quotes.append(CalibrationQuote(day, clean.maturity, strike, futures_price, max(noisy, 1e-6)))

    structural_init = np.array([2.0, 0.04, 0.3, -0.2, 1.0, 0.5, 10.0, 8.0])
    v0_init = {d: 0.04 for d in days}
    result = alternating_calibration(
        quotes, price_fn, v0_init, structural_init, max_rounds=3,
        rel_tol=1e-3, stage_a_max_nfev=6,
    )
    recovered = {k: result.structural[k] for k in STRUCTURAL_ORDER}
    return {
        "true": {k: true_params[k] for k in STRUCTURAL_ORDER},
        "recovered": recovered,
        "true_v0": v0_true, "recovered_v0": result.v0_by_day,
        "rounds_run": result.rounds_run, "pooled_rmspe_percent": result.pooled_rmspe,
        "converged": result.converged, "n_quotes": n_quotes, "grid": [nx, nv],
    }


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)

    availability = attempt_real_data()
    availability_path = RESULTS_DIR / "exp6_data_availability.json"
    availability_path.write_text(json.dumps(availability, indent=2))
    print(f"Saved {availability_path}")

    if availability["available"]:
        raise NotImplementedError(
            "Real SHFE quotes became available but the market-calibration path "
            "is not implemented in this script."
        )
    print("SHFE gold-option data is unavailable through the Dataloader/Massive "
          "path (see results/exp6_data_availability.json); the empirical "
          "calibration of Sec. 6-7 is listed under Not reproduced.")

    nx, nv = 120, 30  # reduced grid for the implementation self-test, not Sec. 6's 500x60
    self_test = implementation_self_test(nx, nv, n_quotes=10, seed=0)
    self_test_path = RESULTS_DIR / "exp6_calibration_selftest.json"
    self_test_path.write_text(json.dumps({
        "description": (
            "Parameter recovery of the Sec. 7.1 alternating Stage A/B "
            "estimator on quotes generated by the Fourier-block pricer at a "
            "known parameter vector (implementation check, not an empirical result)."
        ),
        **self_test,
    }, indent=2))
    print(f"Saved {self_test_path}")
    print(f"Pooled RMSPE of the self-test fit: {self_test['pooled_rmspe_percent']:.3f}%")
    print(f"Paper's reported option-only RMSPE (Table 9/Sec 7.2, real SHFE "
          f"quotes, not reproduced here): {EXP6_EXPECTED_RMSPE['option_only']}%")


if __name__ == "__main__":
    main()
