"""Shared pytest fixtures and marker registration."""

from __future__ import annotations

import pytest


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers", "market_data: tests that load real market data (skipped without API keys)"
    )
