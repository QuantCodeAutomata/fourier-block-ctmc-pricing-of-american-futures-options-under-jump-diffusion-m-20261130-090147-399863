# Fourier-Block CTMC Pricing of American Futures Options under Jump-Diffusion Models

Replication of:

Shunyi Wang, Junyi Zhou, Qiang Niu and Yi Hong,
"Fourier-Block CTMC Pricing of American Futures Options under Jump-Diffusion Models",
arXiv:2611.35557v1 [q-fin.CP], 26 Nov 2026.

The paper develops a Fourier-block continuous-time Markov chain (CTMC) method
for pricing American futures options under a Heston stochastic-volatility,
Kou double-exponential jump-diffusion model, and applies it to a multi-day
calibration and cross-date pricing study of Shanghai Futures Exchange (SHFE)
gold options.

## Repository layout

```
src/     Fourier-block CTMC, reference CTMC, Kou jump law, model primitives,
         comparator pricers (Poly, Layer split, PROJ), calibration routines,
         and src/config.py holding every experiment parameter.
exp/     One script per reproduced experiment, run as `python -m exp.<name>`.
tests/   Unit and (market-data) integration tests, run as `python -m pytest`.
data/    data_loader.py (SHFE/SGE/ChinaBond market data via Massive REST and
         the QuantX Dataloader).
results/ Aggregate metrics (.json/.csv) and static .png figures, plus
         results/RESULTS.md with the paper comparison.
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

For experiment 6 (real SHFE/SGE/ChinaBond market data), copy `.env.example`
to `.env` and fill in the two API keys.

## Running the tests

```bash
python -m pytest -m "not market_data"   # unit tests, no network access
python -m pytest                        # also runs the market-data tests
                                         # (needs DATALOADER_API_KEY / MASSIVE_API_KEY)
```

## Running the experiments

```bash
python -m exp.exp1    # Same-generator algebraic verification (Sec. 5.5)
python -m exp.exp2    # Cost-discrepancy comparison: Fourier-block vs Poly, Layer split, PROJ (Sec. 5.1)
python -m exp.exp3    # Spatial grid refinement self-convergence (Sec. 5.2)
python -m exp.exp4    # Exercise-mesh refinement study (Sec. 5.3)
python -m exp.exp5    # Price-domain expansion sensitivity (Sec. 5.5)
python -m exp.exp6    # SHFE gold option calibration and cross-date pricing (Sec. 6-7)
```

Every run overwrites its output files under `results/`; after a rerun, check
the numbers in `results/RESULTS.md` against the new files by hand.

See `results/RESULTS.md` for the comparison against the paper's reported
values, including every deviation and unresolved detail, and `AGENTS.md` for
a short guide to the repository conventions.
