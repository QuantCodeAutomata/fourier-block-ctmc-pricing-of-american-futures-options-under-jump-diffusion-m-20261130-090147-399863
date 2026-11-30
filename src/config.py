"""Experiment parameters for the Fourier-block CTMC replication.

All parameters are module-level UPPER_CASE variables. Each is commented with
its meaning, its unit, and its source: a section/equation/table of
"Fourier-Block CTMC Pricing of American Futures Options under Jump-Diffusion
Models" (Wang, Zhou, Niu and Hong, arXiv:2611.35557), or "not specified in
the paper" when the paper leaves the value open.
"""

# ---------------------------------------------------------------------------
# Scenario A / Scenario B structural parameters (Table 2, Sec. 5.1)
# kappa: mean-reversion speed of variance (1/year)
# theta: long-run variance level (unitless, variance of log-futures returns)
# sigma: volatility of variance ("vol-of-vol", 1/sqrt(year))
# rho: correlation between futures and variance Brownian motions (unitless)
# lam: jump intensity (events/year)
# p: probability a jump is upward in the Kou double-exponential law (unitless)
# eta_plus, eta_minus: inverse mean up/down jump sizes (unitless, Kou law eq. 34)
SCEN_A = dict(kappa=3.00, theta=0.04, sigma=0.30, rho=-0.60,
              lam=0.25, p=0.35, eta_plus=25.0, eta_minus=15.0)
SCEN_B = dict(kappa=2.50, theta=0.06, sigma=0.45, rho=-0.70,
              lam=0.50, p=0.30, eta_plus=20.0, eta_minus=10.0)

# Benchmark domains (Sec. 5.1, Table 2): transformed-price interval [x_min, x_max]
# and variance interval [v_min, v_max] used for the production 700x120 grid.
SCEN_A_X_DOMAIN = (-1.5, 1.5)
SCEN_A_V_DOMAIN = (1.0e-4, 0.60)
SCEN_B_X_DOMAIN = (-2.0, 2.0)
SCEN_B_V_DOMAIN = (1.0e-4, 0.80)

# Common contract/market data for the synthetic benchmark (Sec. 5.1)
F0 = 40.0        # initial futures price (price units)
V0 = 0.04        # initial instantaneous variance (unitless)
R = 0.05         # continuously compounded discount rate (1/year)
T_BENCH = 5.0    # benchmark option maturity (years), Sec. 5.1
STRIKES_BENCH = (35.0, 40.0, 45.0)   # benchmark strikes (price units), Table 2
K_DEFAULT = 40.0  # at-the-money strike used in the smaller studies (price units)

# Jump-winding truncation (Sec. 3.1): tolerance on the omitted tail probability
# mass and a hard cap on the winding radius W (eq. 37-38).
WINDING_TOL = 1e-14   # target omitted winding probability mass, Sec. 3.1
WINDING_MAX = 10_000  # hard cap on the winding radius W, Sec. 3.1

# Uniformization settings for the nonperiodic endpoint-closed ("Poly") chain,
# Sec. 5.1: q = (1 + 32*eps_mach)*max_i(-Q_ii); series truncated at the first
# degree L with Poisson tail P(Pois(q*Delta) > L) <= POIS_TOL, capped at
# POIS_MAX_DEGREE (exceeding the cap raises an error, as stated in the paper).
POIS_TOL = 2.0e-8
POIS_MAX_DEGREE = 512

# ---------------------------------------------------------------------------
# exp_1: same-generator algebraic verification (Sec. 5.5, p.29-30)
EXP1_NX = 17          # price nodes, Sec. 5.5
EXP1_NV = 7           # variance nodes, Sec. 5.5
EXP1_DELTA = 1.0 / 12.0   # propagation interval (years), Sec. 5.5
EXP1_SEED = 20261005      # fixed seed for the test surface U0 (not individually
                          # specified in Sec. 5.5; the paper's SeedSequence(20261005)
                          # from the LSM appendix D.1 is reused for reproducibility)
EXP1_EXPECTED_RELERR = {"A": 6.139e-16, "B": 4.462e-16}  # Sec. 5.5 reported values

# ---------------------------------------------------------------------------
# exp_2: cost-discrepancy comparison against Poly / Layer split / PROJ
# (Sec. 5.1-5.2, Table 6, p.19-26). Six-level grid ladder, Scenario A only.
EXP2_GRID_LADDER = [(150, 24), (250, 40), (350, 60), (500, 80), (700, 112), (980, 157)]
EXP2_REFERENCE_GRID = (980, 157)   # finest grid used as the FFT reference, Table 6
EXP2_K = 40.0
EXP2_T = 5.0
EXP2_M_PAPER = 1000     # paper's production exercise count, Sec. 5.1
EXP2_M_RUN = 1000       # executed exercise count (unchanged: M defines the method,
                         # not a runtime-scalable count)
EXP2_DISCREPANCY_TOL = 1e-3   # target price-discrepancy threshold, Table 6
EXP2_NDENS_FACTOR = 2    # PROJ uses N_dens = 2*Nx density coefficients, Sec. 5.1
EXP2_PER_CALL_TIMEOUT_SECONDS = 120.0  # not specified in the paper; wall-clock guard so a
                         # single dense endpoint-closed comparator cell (Poly/PROJ on the
                         # largest grid) cannot stall the whole cost ladder

# ---------------------------------------------------------------------------
# exp_3: spatial grid refinement self-convergence (Sec. 5.2, Figure 2, p.24-25)
EXP3_T = 1.0
EXP3_K = 40.0
EXP3_M = 1000
EXP3_GRID_LADDER = [(50, 8), (100, 16), (200, 32), (300, 48), (400, 64),
                     (500, 80), (600, 96), (720, 120), (900, 150), (1200, 200)]
EXP3_REFERENCE_GRID = (1200, 200)

# ---------------------------------------------------------------------------
# exp_4: exercise-mesh refinement study (Sec. 5.3, Figure 3-4, p.27-28)
EXP4_T = 1.0
EXP4_K = 40.0
EXP4_GRID = (700, 120)
EXP4_M_LIST = [500, 1000, 2000, 3000, 5000]

# ---------------------------------------------------------------------------
# exp_5: price-domain expansion sensitivity (Sec. 5.5, Table 7, p.30-31)
EXP5_T = 1.0
EXP5_M = 1000
EXP5_K = 40.0
EXP5_NV = 120
# (x_min, x_max, Nx) triples per scenario preserving spacing (Table 7)
EXP5_DOMAINS_A = [(-1.5, 1.5, 700), (-1.875, 1.875, 875), (-2.25, 2.25, 1049)]
EXP5_DOMAINS_B = [(-2.0, 2.0, 700), (-2.5, 2.5, 875), (-3.0, 3.0, 1049)]

# ---------------------------------------------------------------------------
# exp_6: SHFE gold option empirical calibration (Sec. 6-7, p.37-47)
# Calibration (option-only) window: Sep 25 - Oct 16, 2023, three option chains.
EXP6_CALIB_START = "2023-09-25"
EXP6_CALIB_END = "2023-10-16"
EXP6_CALIB_CHAINS = ("AU2312", "AU2402", "AU2404")
EXP6_PRICING_GRID = (500, 60)     # calibration pricing grid, Sec. 6
EXP6_MESH_PER_YEAR = 100          # exercise dates per year, Sec. 5.1/6
# 120-day state-space panel window (Sec. 7)
EXP6_PANEL_START = "2023-01-30"
EXP6_PANEL_END = "2023-07-27"
# Cross-date out-of-sample window (Sec. 7)
EXP6_CROSS_START = "2023-10-17"
EXP6_CROSS_END = "2023-11-10"
EXP6_EXPECTED_RMSPE = {
    "option_only": 8.56,     # percent, Table 9/Sec. 6
    "state_space": 13.40,    # percent, Sec. 7
    "cross_date": 13.59,     # percent, Sec. 7 (293 quotes, 15 dates)
}
