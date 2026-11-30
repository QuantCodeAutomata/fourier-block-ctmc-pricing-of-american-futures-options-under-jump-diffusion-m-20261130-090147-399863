"""exp_5: price-domain expansion sensitivity of the periodic boundary
(paper Sec. 5.5, Table 7, p.30-31).

For Scenarios A and B (T=1, M=1000, K=40, Nv=120, production variance
interval), the transformed-price domain is enlarged in two steps while
increasing Nx so that the local price spacing stays nearly constant. The
resulting periodic Fourier-block price and its absolute change from the
narrower domain are recorded, isolating sensitivity to the periodic boundary
closure from a change in local grid resolution.

Run: python -m exp.exp5
"""

from __future__ import annotations

import json
from pathlib import Path

from src.config import (
    EXP5_DOMAINS_A, EXP5_DOMAINS_B, EXP5_K, EXP5_M, EXP5_NV, EXP5_T, F0, R,
    SCEN_A, SCEN_A_V_DOMAIN, SCEN_B, SCEN_B_V_DOMAIN, V0, WINDING_MAX,
    WINDING_TOL,
)
from src.pricing_common import cold_start_price

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

SCENARIOS = {
    "A": (SCEN_A, SCEN_A_V_DOMAIN, EXP5_DOMAINS_A),
    "B": (SCEN_B, SCEN_B_V_DOMAIN, EXP5_DOMAINS_B),
}


def run() -> dict:
    out = {}
    for scenario_name in ("A", "B"):
        scenario, (v_min, v_max), domains = SCENARIOS[scenario_name]
        rows = []
        base_price = None
        prev_price = None
        for x_min, x_max, nx in domains:
            spacing = (x_max - x_min) / (nx - 1)
            price, elapsed = cold_start_price(
                "fourier_block", x_min, x_max, nx, v_min, v_max, EXP5_NV,
                scenario, R, EXP5_T, EXP5_M, EXP5_K, F0, V0, threads=1,
                winding_tol=WINDING_TOL, winding_max=WINDING_MAX,
            )
            if base_price is None:
                base_price = price
            # Methodology (Sec. 5.5, Table 7): "the absolute change from the
            # base domain", i.e. cumulative from the first (narrowest) domain,
            # not from the immediately preceding row.
            abs_change_from_base = abs(price - base_price)
            abs_change_from_previous = (
                None if prev_price is None else abs(price - prev_price)
            )
            rows.append({
                "x_min": x_min, "x_max": x_max, "nx": nx, "spacing": spacing,
                "price": price,
                "abs_change_from_base": abs_change_from_base,
                "abs_change_from_previous": abs_change_from_previous,
                "elapsed_seconds": elapsed,
            })
            print(f"[Scenario {scenario_name}] domain=[{x_min},{x_max}] nx={nx} "
                  f"spacing={spacing:.5f} price={price:.6f} "
                  f"change_from_base={abs_change_from_base:.3e}")
            prev_price = price
        out[scenario_name] = {"rows": rows}
    return out


def main() -> None:
    result = run()
    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / "exp5_domain_expansion.json"
    out_path.write_text(json.dumps(result, indent=2))
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
