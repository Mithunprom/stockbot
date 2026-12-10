"""Top-level pytest configuration.

Injects the minimum required env vars so that pydantic-settings can construct
Settings() inside unit tests that call SignalLoop() directly (e.g.
test_exit_calibration.py, test_kelly_entry_block.py).  Real credentials are
never used here — the Alpaca and DB calls are always mocked at the test level.
"""

from __future__ import annotations

import os


def pytest_configure(config):  # noqa: ARG001
    """Set dummy env vars before any test module is imported."""
    defaults = {
        "POLYGON_API_KEY": "test-polygon-key",
        "ALPACA_API_KEY": "test-alpaca-key",
        "ALPACA_SECRET_KEY": "test-alpaca-secret",
        "DATABASE_URL": "postgresql+asyncpg://test:test@localhost/test",
    }
    for key, val in defaults.items():
        os.environ.setdefault(key, val)
