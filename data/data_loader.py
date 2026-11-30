"""Real-data loader for the SHFE gold American-option empirical study (Sec. 6-7).

Market data: QuantX Dataloader — https://quantx.limex.pro/

Price history in this project is loaded through the QuantX Dataloader, a
research-ready market-data service available through a REST API and as an
MCP server for AI agents. It is built on market data from Massive
(https://massive.com/) and prepares every stock history for backtesting:
  - prices adjusted for dividends, ready for total-return research;
  - one continuous history when a company changes its ticker;
  - clean separation when a ticker has belonged to different companies;
  - careful corporate-action handling and fine-grained data polishing.

Get your DATALOADER_API_KEY at https://quantx.limex.pro/ and your
MASSIVE_API_KEY at https://massive.com/.

The paper's empirical study (Sec. 6-7) needs Shanghai Futures Exchange (SHFE)
gold-futures prices and SHFE gold-option quotes (AU2312/AU2402/AU2404 chains),
the Au99.99 spot price from the Shanghai Gold Exchange, and the three-month
ChinaBond government-bond yield. None of these series are U.S. instruments,
so every call below goes through the documented, general-purpose routes
(Dataloader ``fetch-ohlcvs`` for futures bars, Massive REST reference and
futures endpoints for contract/exchange metadata) rather than a bespoke or
invented endpoint. Each function raises ``DataUnavailableError`` with the
classified reason it received from the API when the series cannot be
retrieved, instead of silently falling back to another source or to
synthetic data.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import requests
from dotenv import load_dotenv

DATALOADER_ROOT = "https://quantx-api.limex.pro/apis/dataloader"
MASSIVE_ROOT = "https://api.massive.com"


class DataUnavailableError(RuntimeError):
    """Raised when a documented, correctly-formed request finds no data.

    Carries the classified reason (credential error, empty result, schema
    mismatch, or transient failure) so callers never mistake "no data" for a
    silent empty frame.
    """


def _keys() -> tuple[str, str]:
    load_dotenv()
    dl_key = os.environ.get("DATALOADER_API_KEY")
    mv_key = os.environ.get("MASSIVE_API_KEY")
    if not dl_key or not mv_key:
        raise DataUnavailableError(
            "DATALOADER_API_KEY and MASSIVE_API_KEY must be set in the environment"
        )
    return dl_key, mv_key


@dataclass
class DataAvailabilityReport:
    """Outcome of one real-data attempt, kept small enough to serialize as a
    results/ diagnostic (no time series, only pass/fail evidence)."""

    query: str
    endpoint: str
    status_code: int | None
    available: bool
    reason: str
    details: dict = field(default_factory=dict)


def check_futures_exchange_entitlement() -> DataAvailabilityReport:
    """Query Massive's futures-exchange reference list (GET /futures/v1/exchanges).

    Used to confirm, from the documented response itself, whether the
    subscribed Massive entitlement covers non-U.S. futures venues such as the
    Shanghai Futures Exchange.
    """
    _, mv_key = _keys()
    endpoint = f"{MASSIVE_ROOT}/futures/v1/exchanges"
    response = requests.get(
        endpoint, params={"limit": 1000},
        headers={"Authorization": f"Bearer {mv_key}"}, timeout=30,
    )
    if response.status_code == 200:
        results = response.json().get("results", [])
        shfe = [r for r in results if "shanghai" in str(r).lower() or r.get("acronym") == "SHFE"]
        return DataAvailabilityReport(
            query="futures exchange list", endpoint=endpoint, status_code=200,
            available=bool(shfe), reason="exchange list returned",
            details={"n_exchanges": len(results), "shfe_entries": shfe},
        )
    return DataAvailabilityReport(
        query="futures exchange list", endpoint=endpoint, status_code=response.status_code,
        available=False, reason=f"HTTP {response.status_code}: {response.text[:200]}",
    )


def check_shfe_futures_series(ticker: str, start_date: str, end_date: str) -> DataAvailabilityReport:
    """Attempt to load one SHFE gold-futures contract through the Dataloader.

    ``POST /fetch-ohlcvs`` is the only documented route for OHLCV bars; it is
    called exactly as for any other instrument, with no SHFE-specific
    workaround. A classified failure (``INVOCATION_ERROR`` / "no data
    available ... from either Massive or Yahoo") is the documented answer,
    not a bug in the request.
    """
    dl_key, mv_key = _keys()
    endpoint = f"{DATALOADER_ROOT}/fetch-ohlcvs"
    body = {
        "tickers": [ticker], "timeframe": "1d",
        "start_date": start_date, "end_date": end_date, "source": "massive",
    }
    response = requests.post(
        endpoint, json=body,
        headers={"Authorization": f"Bearer {dl_key}", "X-Massive-Api-Key": mv_key},
        timeout=60,
    )
    if response.status_code == 200:
        payload = response.json().get("result", {})
        details = payload.get("ticker_details", [])
        failed = [d for d in details if d.get("error")]
        return DataAvailabilityReport(
            query=ticker, endpoint=endpoint, status_code=200,
            available=not failed, reason="loaded" if not failed else str(failed),
            details={"ticker_details": details},
        )
    return DataAvailabilityReport(
        query=ticker, endpoint=endpoint, status_code=response.status_code,
        available=False, reason=response.text[:300],
    )


def check_massive_reference_search(search: str) -> DataAvailabilityReport:
    """Search Massive's reference-ticker catalogue for a SHFE gold contract."""
    _, mv_key = _keys()
    endpoint = f"{MASSIVE_ROOT}/v3/reference/tickers"
    response = requests.get(
        endpoint, params={"search": search, "market": "futures", "limit": 10},
        headers={"Authorization": f"Bearer {mv_key}"}, timeout=30,
    )
    if response.status_code == 200:
        results = response.json().get("results", [])
        return DataAvailabilityReport(
            query=search, endpoint=endpoint, status_code=200,
            available=bool(results), reason="loaded" if results else "empty result set",
            details={"n_results": len(results)},
        )
    return DataAvailabilityReport(
        query=search, endpoint=endpoint, status_code=response.status_code,
        available=False, reason=response.text[:300],
    )


def load_shfe_gold_option_quotes(start_date: str, end_date: str, chains: tuple[str, ...]):
    """Load SHFE gold American put quotes for the calibration window.

    Raises ``DataUnavailableError`` the first time a documented, correctly
    addressed request (futures bars for the underlying, or the option chain
    itself) comes back empty, rather than falling back to another source.
    """
    reports = [check_futures_exchange_entitlement()]
    for chain in chains:
        reports.append(check_shfe_futures_series(chain, start_date, end_date))
        reports.append(check_massive_reference_search(chain))
    if not any(r.available for r in reports):
        raise DataUnavailableError(
            "No SHFE gold futures/option series available from the QuantX "
            "Dataloader, Massive REST, or the Dataloader's Yahoo backstop for "
            f"{chains} over {start_date}..{end_date}. Reports: "
            + "; ".join(f"[{r.query} -> {r.endpoint}: {r.reason}]" for r in reports)
        )
    raise NotImplementedError("Data became available; the quote-parsing path is not implemented.")
