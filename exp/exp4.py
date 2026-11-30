"""exp_4: exercise-mesh refinement study of Fourier-block and Layer split
(paper Sec. 5.3, Figures 3-4, p.27-28).

For Scenarios A and B on a fixed spatial grid of 700x120 states (T=1, K=40),
the number of exercise intervals M is varied over {500, 1000, 2000, 3000,
5000}. The periodic Fourier-block price (Algorithm 1) and the endpoint-closed
Layer-split price (one directional price-then-variance composition per
exercise interval, no substeps) are computed for each M, and the absolute
discrepancy |FFT - layer split| is recorded.

Run: python -m exp.exp4 [--full]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.config import (
    EXP4_GRID, EXP4_K, EXP4_M_LIST, EXP4_T, F0, R, SCEN_A, SCEN_A_V_DOMAIN,
    SCEN_A_X_DOMAIN, SCEN_B, SCEN_B_V_DOMAIN, SCEN_B_X_DOMAIN, V0,
    WINDING_MAX, WINDING_TOL,
)
from src.pricing_common import cold_start_price

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

SCENARIOS = {
    "A": (SCEN_A, SCEN_A_X_DOMAIN, SCEN_A_V_DOMAIN),
    "B": (SCEN_B, SCEN_B_X_DOMAIN, SCEN_B_V_DOMAIN),
}


def price_one(method: str, scenario_name: str, m: int) -> tuple[float, float]:
    scenario, (x_min, x_max), (v_min, v_max) = SCENARIOS[scenario_name]
    nx, nv = EXP4_GRID
    extra = dict(winding_tol=WINDING_TOL, winding_max=WINDING_MAX) if method == "fourier_block" else {}
    return cold_start_price(
        method, x_min, x_max, nx, v_min, v_max, nv, scenario, R,
        EXP4_T, m, EXP4_K, F0, V0, threads=1, **extra,
    )


def run(m_list: list[int]) -> dict:
    out = {}
    for scenario_name in ("A", "B"):
        rows = []
        for m in m_list:
            fft_price, fft_time = price_one("fourier_block", scenario_name, m)
            ls_price, ls_time = price_one("layer_split", scenario_name, m)
            diff = abs(fft_price - ls_price)
            rows.append({
                "M": m, "fft_price": fft_price, "layer_split_price": ls_price,
                "abs_discrepancy": diff,
                "fft_elapsed_seconds": fft_time, "layer_split_elapsed_seconds": ls_time,
            })
            print(f"[Scenario {scenario_name}] M={m:>5d} FFT={fft_price:.6f} "
                  f"layer_split={ls_price:.6f} |diff|={diff:.3e}")
        out[scenario_name] = {"grid": list(EXP4_GRID), "rows": rows}
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true",
                         help="Run the complete M in {500,1000,2000,3000,5000} sweep "
                              "(paper configuration); otherwise a reduced subset of M "
                              "values chosen to fit the available compute time.")
    args = parser.parse_args()

    if args.full:
        m_list = EXP4_M_LIST
    else:
        # Reduced configuration: drop the two costliest (largest-M) points so
        # the two-scenario sweep completes within the available time; the
        # method, grid, and domain are unchanged. See "Deviations from the paper".
        m_list = EXP4_M_LIST[:3]

    result = run(m_list)
    result["full_run"] = args.full
    result["m_list_used"] = m_list

    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / "exp4_exercise_mesh_refinement.json"
    out_path.write_text(json.dumps(result, indent=2))
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
