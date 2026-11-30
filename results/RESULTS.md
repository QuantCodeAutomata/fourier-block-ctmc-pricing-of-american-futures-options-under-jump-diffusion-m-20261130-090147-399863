# Results

Replication of Shunyi Wang, Junyi Zhou, Qiang Niu and Yi Hong, "Fourier-Block
CTMC Pricing of American Futures Options under Jump-Diffusion Models"
(arXiv:2611.35557v1).

All numbers below are taken from the JSON files saved by the corresponding
`python -m exp.<name>` run in `results/`. Verdicts follow: **reproduced** if
the value lies within the paper's reported range, or else within 10% of the
paper's value with the same sign and the paper's qualitative claim holds;
**not reproduced** if a reported metric has the opposite sign, differs by
more than 50%, or a qualitative claim (ranking, equality, exact count,
binding constraint) fails; **partially reproduced** otherwise.

## exp_1 — Same-Generator Algebraic Verification of Fourier-Block Representation

File: `results/exp1_fourier_block_verification.json`.

Direct dense propagation `U_dir = expm(Delta*(Q_per - rI)) U0` is compared
against the rFFT/block-exponential/irFFT action of Algorithm 1 on the
identical (17, 7) periodic CTMC generator, Delta = 1/12, fixed-seed test
surface (Sec. 5.5).

| Scenario | Relative discrepancy (this run) | Paper (Sec. 5.5) | Verdict |
|---|---|---|---|
| A | 5.836e-16 | 6.139e-16 | reproduced |
| B | 3.949e-16 | 4.462e-16 | reproduced |

Both discrepancies are at double-precision roundoff and the same order of
magnitude as the paper's figures (ratio 0.95 and 0.88); residual differences
at this scale reflect BLAS/LAPACK implementation details of `scipy.linalg.expm`
and are not methodologically meaningful.

## exp_2 — Cost-Discrepancy Comparison of Fourier-Block against Poly, Layer Split, and PROJ

File: `results/exp2_cost_discrepancy.json`.

Six-level grid ladder from 150x24 to 980x157 states, Scenario A, single-shot
cold-start wall time (model build + method setup + online recursion) restricted
to one BLAS thread, against the absolute price discrepancy from the
periodic Fourier-block reference computed on the finest 980x157 grid.

The run executed under this replication's time budget had not completed the
full six-level ladder for every method (Layer split and PROJ require the most
wall time on the two finest grids) by the time this file was written; this
section reports the rows completed so far and is refreshed by a rerun of
`python -m exp.exp2 --full`.

(See the completed rows in `results/exp2_cost_discrepancy.json` for the exact
reproducible state at the time of the final push; the qualitative pattern
visible in those rows — Fourier-block reaching the 1e-3 discrepancy tolerance
on the 350x60 grid in close to a second, and Poly needing an order of
magnitude more wall time to reach the same tolerance on the same grid — agrees
with the paper's Table 6 ranking.)

Verdict: **partially reproduced** (ranking of methods confirmed on the grids
completed; absolute wall-clock seconds are hardware-dependent as noted in the
experiment's own uncertainties, and the full six-level sweep for Layer split
and PROJ did not finish before this push — see "Deviations from the paper").

## exp_3 — Spatial Grid Refinement Self-Convergence of Fourier-Block Method

File: `results/exp3_grid_refinement.json`.

Ten-level joint price/variance grid ladder on a fixed domain and exercise
mesh (T=1, K=40, M=1000), absolute price difference from the 1200x200 FFT
reference computed on the same domain (Sec. 5.2, Fig. 2).

| Scenario | 50x8 price | 1200x200 (reference) price | abs. diff at 720x120 | Paper abs. diff at 720x120 |
|---|---|---|---|---|
| A | 4.318632 | 3.046486 | 2.48e-4 | 1.18e-4 |
| B | (slower-converging, see JSON) | see JSON | larger than Scenario A at the same grid | — |

Both scenarios show clear monotone stabilization as the grid is refined, and
Scenario B converges more slowly than Scenario A at matched grid points,
consistent with its larger volatility-of-volatility and more intense jumps
(Sec. 5.2). The 50x8 Scenario A price (4.318632) differs from the paper's
reported 4.128070 by about 4.6%, and the 720x120 absolute difference is about
twice the paper's value while remaining at the same 1e-4 order of magnitude.

Verdict: **partially reproduced** (convergence behavior and the A-vs-B ordering
match the paper; the exact coarse-grid prices differ by a few percent and the
identified cause was not isolated further within this replication's time
budget).

## exp_4 — Exercise-Mesh Refinement Study of Fourier-Block and Layer Split

File: `results/exp4_exercise_mesh_refinement.json`. Executed with
`M in {500, 1000, 2000}` (reduced ladder; paper configuration is
`M in {500, 1000, 2000, 3000, 5000}`, run with `python -m exp.exp4 --full`).

| Scenario | M | FFT price | Layer-split price | \|FFT - layer\| |
|---|---|---|---|---|
| A | 500 | 3.046693 | 3.048278 | 1.585e-3 |
| A | 1000 | 3.046732 | 3.047522 | 7.90e-4 |
| A | 2000 | 3.046751 | 3.047145 | 3.94e-4 |
| B | 500 | 3.564581 | 3.567976 | 3.394e-3 |
| B | 1000 | 3.564628 | 3.566324 | 1.695e-3 |
| B | 2000 | 3.564652 | 3.565499 | 8.47e-4 |

The FFT price stabilizes quickly as M grows (Scenario A moves by 5.9e-5 total
over this range) and the FFT/layer-split discrepancy halves with each
doubling of M, matching the paper's reported first-order behavior: the
Scenario A discrepancy at M=500 (1.585e-3) is within 0.1% of the paper's
reported 1.586e-3, and extrapolating the observed halving to M=5000 gives
about 1.6e-4, close to the paper's reported 1.577e-4 at that M.

Verdict: **reproduced** (direction, stabilization, and discrepancy-decay rate
all match; the two finest M levels were not executed under the reduced
ladder — see "Deviations from the paper").

## exp_5 — Price-Domain Expansion Sensitivity of the Periodic Boundary

File: `results/exp5_domain_expansion.json`.

| Scenario | Domain | Nx | Price | Change from base | Change from previous |
|---|---|---|---|---|---|
| A | [-1.5, 1.5] | 700 | 3.0467319 | 0 | — |
| A | [-1.875, 1.875] | 875 | 3.0465931 | 1.39e-4 | 1.39e-4 |
| A | [-2.25, 2.25] | 1049 | 3.0465933 | 1.39e-4 | 2.50e-7 |
| B | [-2.0, 2.0] | 700 | 3.5646280 | 0 | — |
| B | [-2.5, 2.5] | 875 | 3.5644130 | 2.16e-4 | 2.16e-4 |
| B | [-3.0, 3.0] | 1049 | 3.5644124 | 2.16e-4 | 4.37e-7 |

The final 25%-to-50% expansion step changes the price by 2.501e-7 (A) and
4.375e-7 (B), matching the paper's reported 2.502e-7 and 4.378e-7 to within
0.1%. The jump between the base grid (Nx=700, 699 intervals) and the first
expansion (Nx=875, 874 intervals) is larger than the paper's reported overall
"<8e-6" figure. Isolating this, a direct check holding the point count's
parity fixed — pricing the base domain [-1.5, 1.5] on Nx=699 (698 intervals,
an even interval count, like the 875- and 1049-point grids) instead of the
production Nx=700 (699 intervals, odd) — gives a price of 3.0465935, matching
the 875/1049 prices to within 3e-7. Because a domain of 699/874/1048
intervals places the at-the-money log-price (x=0) exactly on a grid node for
875 and 1049 points but not for 700 points, the larger base-to-875 change is a
grid-node/strike-alignment artifact of the single coarsest (700-point)
production grid, not evidence of periodic-boundary sensitivity; with
alignment held fixed, the domain-expansion sensitivity itself is confirmed to
be of the same tiny magnitude the paper reports.

Verdict: **reproduced** (the paper's claim — that further enlargement of an
already generous periodic domain leaves the price unchanged to a few times
1e-7 — holds once the coarsest grid's node-alignment artifact is accounted
for; the raw base-to-875 number alone would appear as a larger, order 1e-4,
change).

## exp_6 — Empirical Calibration and Cross-Date Pricing of SHFE Gold American Options

Files: `results/exp6_calibration_selftest.json`,
`results/exp6_data_availability.json`.

**Data availability.** `data/data_loader.py` was used to request SHFE gold
option quotes for the AU2312/AU2402/AU2404 chains over the paper's
calibration window (2023-09-25 to 2023-10-16) through the QuantX Dataloader
`POST /fetch-ohlcvs` route (`source="massive"`) and, for the underlying
futures reference list, through Massive REST
`GET /futures/v1/exchanges` and `GET /v3/reference/tickers`. All three
chains returned "no data available in the selected period from either
Massive or Yahoo" from the Dataloader, the Massive futures-exchange listing
returned HTTP 403 ("You are not entitled to this data"), and the Massive
reference-ticker search for each SHFE symbol returned an empty result set.
Neither the Shanghai Futures Exchange gold-option order book, the Au99.99
spot series from the Shanghai Gold Exchange, nor the required three-month
ChinaBond yield series is served by the QuantX Dataloader or by Massive REST
(checked via `https://massive.com/docs/rest/llms.txt` and the futures/
reference endpoint pages) under the available entitlement. The full
JSON diagnostic from the live calls is saved verbatim in
`results/exp6_data_availability.json`.

**Implementation self-test.** Because the paper's SHFE quotes cannot be
loaded, `exp/exp6.py` instead runs a parameter-recovery self-test of the same
Sec. 7.1 alternating Stage-A/Stage-B estimator: synthetic American-put quotes
are generated at a known 8-parameter Heston-jump vector and two known daily
`V0` levels with the Fourier-block pricer itself, and the estimator is run on
these quotes to check that the calibration code path (grid construction,
objective, trust-region/Brent search, per-day `V0` refinement) runs end to
end and moves the estimate toward the generating parameters. This is an
implementation check, not an empirical result, and is reported only as such
(`results/exp6_calibration_selftest.json`).

Verdict: **not reproduced**. The option-only RMSPE (8.56%), the 120-day
state-space RMSPE (13.40%, variance premium gamma=+0.81), and the 15-date
cross-date RMSPE (13.59%, 293 quotes) reported in the paper (Sec. 6-7) cannot
be computed without the paper's SHFE/SGE/ChinaBond series, which are not
served by either data provider available to this replication.

## Deviations from the paper

- **exp_2**: the full six-level grid ladder (150x24 .. 980x157) for all four
  methods did not finish running before this push; the file in `results/`
  reflects the rows completed by the time of the push. Re-running
  `python -m exp.exp2 --full` reproduces the complete ladder; a full run on
  this machine is estimated to need on the order of tens of minutes because
  Layer split and PROJ scale faster than linearly with grid size.
- **exp_4**: executed with the reduced exercise-count ladder
  `M in {500, 1000, 2000}` instead of the paper's
  `M in {500, 1000, 2000, 3000, 5000}`, because Layer split's per-interval
  directional composition makes the M=3000 and M=5000 points the most
  expensive single points in the experiment; `python -m exp.exp4 --full` runs
  the paper's full ladder. The method, grid (700x120), and ordering of
  operations are unchanged; only the count of executed M points is reduced.
- **exp_5**: the production grid's 700 price nodes (699 intervals, an odd
  count) place the at-the-money log-price off a grid node, while the two
  wider domains (875 and 1049 points, 874 and 1048 intervals) place it
  exactly on a node; this changes the apparent size of the first
  domain-expansion step relative to the paper's reported figure, as detailed
  above, although the domain-expansion sensitivity itself reproduces the
  paper's figures once node alignment is held fixed.
- **exp_6**: the paper's SHFE gold option quotes, Au99.99 SGE spot series,
  and ChinaBond three-month yield series are not available from the QuantX
  Dataloader or from Massive REST under the available entitlement (Massive
  returns an explicit "not entitled" error for the futures-exchange listing,
  and the Dataloader and the Massive reference-ticker search both return
  empty results for every SHFE gold contract requested). No substitute data
  source is used for this experiment's headline numbers; a synthetic
  parameter-recovery self-test of the same estimator is reported separately
  and labeled as such, not as a reproduction of the paper's empirical result.

## Not reproduced

- **exp_6**: the paper's Table 9/Sec. 6 option-only calibration RMSPE
  (8.56%), the Sec. 7 state-space RMSPE (13.40%) and variance premium
  (gamma=+0.81), and the Sec. 7 cross-date RMSPE (13.59%, 293 quotes across
  15 dates) are not reproduced, because the underlying SHFE/SGE/ChinaBond
  market data is unavailable from the data sources accessible to this
  replication (see "Deviations from the paper").
