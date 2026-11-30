"""exp_1: same-generator algebraic verification of the Fourier-block
representation (paper Sec. 5.5, p.29-30).

Builds the (17, 7) periodic joint CTMC directly in dense form and compares
one propagation step of ``exp(Delta*(Q - rI)) U0`` computed by
``scipy.linalg.expm`` against the rFFT/block-exponential/irFFT action of
Algorithm 1 (``src.fourier_block.FourierBlockPricer``), for Scenario A and
Scenario B, on a fixed-seed random test surface U0.

Run: python -m exp.exp1
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.linalg import expm

from src.config import (
    EXP1_DELTA, EXP1_EXPECTED_RELERR, EXP1_NV, EXP1_NX, EXP1_SEED, R,
    SCEN_A, SCEN_A_V_DOMAIN, SCEN_A_X_DOMAIN, SCEN_B, SCEN_B_V_DOMAIN, SCEN_B_X_DOMAIN,
)
from src.fourier_block import FourierBlockPricer, dense_periodic_generator, price_grid_periodic
from src.model import model_kappa_J

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def run_scenario(name: str, scenario: dict, x_domain: tuple[float, float],
                  v_domain: tuple[float, float]) -> dict:
    """Compare direct dense propagation with the Fourier-block action on the
    identical periodic generator, for one scenario (Sec. 5.5)."""
    x_min, x_max = x_domain
    v_min, v_max = v_domain
    v_nodes = np.linspace(v_min, v_max, EXP1_NV)
    kappa_J = model_kappa_J(scenario["p"], scenario["eta_plus"], scenario["eta_minus"])

    x_nodes, delta, L = price_grid_periodic(x_min, x_max, EXP1_NX)

    rng = np.random.default_rng(EXP1_SEED)
    U0 = rng.standard_normal((EXP1_NV, EXP1_NX))

    Q = dense_periodic_generator(
        x_min, x_max, EXP1_NX, v_nodes, scenario["kappa"], scenario["theta"], scenario["sigma"],
        scenario["rho"], scenario["lam"], scenario["p"], scenario["eta_plus"], scenario["eta_minus"],
        kappa_J, winding_tol=1e-14, winding_max=10_000,
    )
    n_state = EXP1_NV * EXP1_NX
    ident = np.eye(n_state)
    U_dir = (expm(EXP1_DELTA * (Q - R * ident)) @ U0.reshape(-1)).reshape(EXP1_NV, EXP1_NX)

    pricer = FourierBlockPricer(
        x_min, x_max, EXP1_NX, v_nodes, scenario["kappa"], scenario["theta"], scenario["sigma"],
        scenario["rho"], scenario["lam"], scenario["p"], scenario["eta_plus"], scenario["eta_minus"],
        kappa_J, R,
    )
    U_fft = pricer.step(U0, EXP1_DELTA).real

    denom = np.max(np.abs(U_dir))
    assert denom > 0.0
    rel_err = float(np.max(np.abs(U_fft - U_dir)) / denom)
    return {
        "scenario": name,
        "nx": EXP1_NX,
        "nv": EXP1_NV,
        "delta_t": EXP1_DELTA,
        "relative_discrepancy": rel_err,
        "expected_relative_discrepancy": EXP1_EXPECTED_RELERR[name],
        "winding_radius_W": pricer.W,
        "winding_epsilon": pricer.epsilon_w,
    }


def main() -> None:
    results = [
        run_scenario("A", SCEN_A, SCEN_A_X_DOMAIN, SCEN_A_V_DOMAIN),
        run_scenario("B", SCEN_B, SCEN_B_X_DOMAIN, SCEN_B_V_DOMAIN),
    ]
    for row in results:
        print(f"Scenario {row['scenario']}: relative discrepancy = "
              f"{row['relative_discrepancy']:.3e} "
              f"(paper: {row['expected_relative_discrepancy']:.3e})")
        assert row["relative_discrepancy"] < 1e-10, (
            f"Scenario {row['scenario']}: Fourier-block and dense propagation disagree "
            f"beyond machine-precision roundoff ({row['relative_discrepancy']:.3e})"
        )

    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / "exp1_fourier_block_verification.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
