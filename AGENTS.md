# AGENTS.md

Guide for coding agents and contributors working in this repository.

## What this repository implements

A replication of Shunyi Wang, Junyi Zhou, Qiang Niu and Yi Hong,
"Fourier-Block CTMC Pricing of American Futures Options under Jump-Diffusion
Models" (arXiv:2611.35557v1). It implements the Fourier-block CTMC pricer
(Algorithm 1), three comparator methods (endpoint-closed uniformized chain
"Poly", operator-splitting "Layer split", and the PROJ transform method), and
the multi-day SHFE gold option calibration and cross-date pricing study, and
reproduces six experiments from the paper (`exp/exp1.py` .. `exp/exp6.py`).

## Layout

- `src/` — flat library modules: `config.py` (every experiment parameter,
  module-level `UPPER_CASE` variables only), `model.py` (Heston drift/
  diffusion primitives), `kou_jump.py` (Kou double-exponential jump law and
  winding-cell probabilities), `ctmc.py` (dense periodic/non-periodic CTMC
  generator assembly), `fourier_block.py` (Algorithm 1), `poly_pricer.py`,
  `layer_split_pricer.py`, `proj_pricer.py` (comparator methods),
  `pricing_common.py` (shared grid/exercise-mesh utilities), and the SHFE
  calibration/state-space modules used by experiment 6.
- `exp/` — one script per experiment, run as `python -m exp.<name>`.
- `tests/` — all pytest tests, run as `python -m pytest`.
- `data/` — `data_loader.py` loads SHFE/SGE/ChinaBond market data through the
  QuantX Dataloader and Massive REST APIs for experiment 6.
- `results/` — aggregate metrics (`.json`/`.csv`) and static `.png` figures,
  plus `results/RESULTS.md`.

## Conventions

- Every experiment parameter lives in `src/config.py` as a module-level
  `UPPER_CASE` variable with a comment naming its meaning, unit and the
  paper's section/equation, or "not specified in the paper". No classes or
  parameter dicts.
- Market data is loaded only through `data/data_loader.py`; no module under
  `src/` or `exp/` fetches data on its own.
- Nothing under `results/`, `data/`, or anywhere else in the repository holds
  raw or market-derived time series or `.html` plots; only aggregate tables
  and static images are committed.
- API keys (`DATALOADER_API_KEY`, `MASSIVE_API_KEY`) are read from an
  uncommitted `.env` file (see `.env.example`); they are never written to
  code, logs, or results.

## Commands

```bash
pip install -r requirements.txt
python -m pytest -m "not market_data"      # unit tests, no network access
python -m pytest                           # all tests, needs API keys for exp_6 data
python -m exp.exp1                         # ... python -m exp.exp6
python -m exp.exp2 --full                  # full paper grid ladder, slower
```

## After a rerun

Every experiment script overwrites its files in `results/`. The numbers and
verdicts in `results/RESULTS.md` are not regenerated automatically: check
them against the new result files and update them by hand.
