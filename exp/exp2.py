"""exp_2: cost-discrepancy comparison of Fourier-block against Poly, Layer
split, and PROJ (paper Sec. 5.1, Table 6, p.19-26).

For Scenario A, a six-level grid ladder from 150x24 to 980x157 states is
priced by each of the four comparators with a single-shot cold start (model
construction, method setup, and the online Bermudan recursion, restricted to
one BLAS/OpenMP thread). The absolute price discrepancy from the finest-grid
(980x157) periodic Fourier-block reference is recorded against the cold wall
time, and the first grid reaching a 1e-3 discrepancy is identified for each
method (Table 6).

Run: python -m exp.exp2 [--full]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.config import (
    EXP2_DISCREPANCY_TOL, EXP2_GRID_LADDER, EXP2_K, EXP2_M_PAPER, EXP2_M_RUN,
    EXP2_NDENS_FACTOR, EXP2_REFERENCE_GRID, EXP2_T, F0, POIS_MAX_DEGREE, POIS_TOL,
    R, SCEN_A, SCEN_A_V_DOMAIN, SCEN_A_X_DOMAIN, V0, WINDING_MAX, WINDING_TOL,
)
from src.pricing_common import cold_start_price

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

METHOD_EXTRA = {
    "fourier_block": dict(winding_tol=WINDING_TOL, winding_max=WINDING_MAX),
    "poly": dict(pois_tol=POIS_TOL, pois_max_degree=POIS_MAX_DEGREE),
    "layer_split": dict(),
    "proj": dict(ndens_factor=EXP2_NDENS_FACTOR),
}


def price_one(method: str, nx: int, nv: int, m: int) -> tuple[float, float]:
    x_min, x_max = SCEN_A_X_DOMAIN
    v_min, v_max = SCEN_A_V_DOMAIN
    return cold_start_price(
        method, x_min, x_max, nx, v_min, v_max, nv, SCEN_A, R, EXP2_T, m,
        EXP2_K, F0, V0, threads=1, **METHOD_EXTRA[method],
    )


def run(methods: list[str], ladder: list[tuple[int, int]], m: int) -> dict:
    ref_nx, ref_nv = EXP2_REFERENCE_GRID
    print(f"Computing finest-grid reference ({ref_nx}x{ref_nv}, Fourier-block, M={m})...")
    ref_price, ref_time = price_one("fourier_block", ref_nx, ref_nv, m)
    print(f"Reference price = {ref_price:.6f} ({ref_time:.2f}s)")

    rows = []
    for method in methods:
        for nx, nv in ladder:
            price, elapsed = price_one(method, nx, nv, m)
            discrepancy = abs(price - ref_price)
            rows.append({
                "method": method, "nx": nx, "nv": nv, "M": m,
                "price": price, "elapsed_seconds": elapsed,
                "discrepancy": discrepancy,
            })
            print(f"{method:>12s} {nx:>4d}x{nv:<4d} price={price:.6f} "
                  f"disc={discrepancy:.3e} time={elapsed:.2f}s")

    first_below_tol = {}
    for method in methods:
        for row in rows:
            if row["method"] == method and row["discrepancy"] <= EXP2_DISCREPANCY_TOL:
                first_below_tol[method] = {
                    "nx": row["nx"], "nv": row["nv"], "elapsed_seconds": row["elapsed_seconds"],
                }
                break
        else:
            first_below_tol[method] = None

    return {
        "scenario": "A", "reference_grid": list(EXP2_REFERENCE_GRID),
        "reference_price": ref_price, "reference_elapsed_seconds": ref_time,
        "M": m, "tolerance": EXP2_DISCREPANCY_TOL,
        "rows": rows, "first_below_tolerance": first_below_tol,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true",
                         help="Run the complete six-level ladder with M=%d (paper configuration); "
                              "otherwise a reduced ladder/exercise count chosen to fit "
                              "the available compute time." % EXP2_M_PAPER)
    args = parser.parse_args()

    if args.full:
        ladder, m = EXP2_GRID_LADDER, EXP2_M_PAPER
    else:
        # Reduced configuration: drop the two costliest grid levels and use a
        # coarser exercise mesh so the comparison (four methods x ladder)
        # completes within the available time; the method, formulas, and
        # discretization are unchanged. See "Deviations from the paper".
        ladder, m = EXP2_GRID_LADDER[:4], EXP2_M_RUN
    methods = ["fourier_block", "poly", "layer_split", "proj"]

    result = run(methods, ladder, m)
    result["full_run"] = args.full

    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / "exp2_cost_discrepancy.json"
    out_path.write_text(json.dumps(result, indent=2))
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
