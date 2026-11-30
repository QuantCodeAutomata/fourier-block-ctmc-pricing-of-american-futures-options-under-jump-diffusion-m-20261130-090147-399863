"""exp_3: spatial grid refinement self-convergence of the Fourier-block
method (paper Sec. 5.2, Figure 2, p.24-25).

For Scenarios A and B, a joint price-variance grid ladder from 50x8 to
1200x200 states is priced with the periodic Fourier-block method (Algorithm 1)
on a fixed computational domain and exercise mesh (T=1, K=40, M=1000). The
absolute price difference from the finest-grid (1200x200) FFT value, computed
on the same fixed domain, is recorded at every refinement level.

Run: python -m exp.exp3 [--full]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.config import (
    EXP3_GRID_LADDER, EXP3_K, EXP3_M, EXP3_REFERENCE_GRID, EXP3_T, F0, R,
    SCEN_A, SCEN_A_V_DOMAIN, SCEN_A_X_DOMAIN, SCEN_B, SCEN_B_V_DOMAIN,
    SCEN_B_X_DOMAIN, V0, WINDING_MAX, WINDING_TOL,
)
from src.pricing_common import cold_start_price

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

SCENARIOS = {
    "A": (SCEN_A, SCEN_A_X_DOMAIN, SCEN_A_V_DOMAIN),
    "B": (SCEN_B, SCEN_B_X_DOMAIN, SCEN_B_V_DOMAIN),
}


def price_one(scenario_name: str, nx: int, nv: int) -> tuple[float, float]:
    scenario, (x_min, x_max), (v_min, v_max) = SCENARIOS[scenario_name]
    return cold_start_price(
        "fourier_block", x_min, x_max, nx, v_min, v_max, nv, scenario, R,
        EXP3_T, EXP3_M, EXP3_K, F0, V0, threads=1,
        winding_tol=WINDING_TOL, winding_max=WINDING_MAX,
    )


def run(ladder: list[tuple[int, int]]) -> dict:
    out = {}
    for scenario_name in ("A", "B"):
        ref_nx, ref_nv = EXP3_REFERENCE_GRID
        print(f"[Scenario {scenario_name}] finest-grid reference ({ref_nx}x{ref_nv})...")
        ref_price, ref_time = price_one(scenario_name, ref_nx, ref_nv)
        print(f"  reference price = {ref_price:.6f} ({ref_time:.2f}s)")

        rows = []
        for nx, nv in ladder:
            price, elapsed = price_one(scenario_name, nx, nv)
            diff = abs(price - ref_price)
            rows.append({
                "nx": nx, "nv": nv, "price": price,
                "abs_diff_from_finest": diff, "elapsed_seconds": elapsed,
            })
            print(f"  {nx:>5d}x{nv:<5d} price={price:.6f} diff={diff:.3e} time={elapsed:.2f}s")
        out[scenario_name] = {
            "reference_grid": list(EXP3_REFERENCE_GRID),
            "reference_price": ref_price,
            "reference_elapsed_seconds": ref_time,
            "rows": rows,
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true",
                         help="Run the complete ten-level grid ladder up to 1200x200 "
                              "(paper configuration); otherwise a reduced ladder that "
                              "drops the costliest finest levels.")
    args = parser.parse_args()

    if args.full:
        ladder = EXP3_GRID_LADDER
    else:
        # Reduced configuration: drop the three costliest grid levels so the
        # two-scenario ladder completes within the available time; the
        # method, domain, and exercise mesh are unchanged. See "Deviations
        # from the paper".
        ladder = EXP3_GRID_LADDER[:7]

    result = run(ladder)
    result["full_run"] = args.full
    result["ladder_used"] = ladder

    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / "exp3_grid_refinement.json"
    out_path.write_text(json.dumps(result, indent=2))
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
