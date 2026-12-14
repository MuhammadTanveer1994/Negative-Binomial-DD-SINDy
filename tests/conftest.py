"""Shared fixtures: the repository folder on the import path and the data loaded once per test session."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from simple_lyme import Settings, load_data  # noqa: E402


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: runs the whole pipeline on tiny grids (a few minutes)")


@pytest.fixture(scope="session")
def root():
    return ROOT


@pytest.fixture(scope="session")
def data():
    """The records used to choose and evaluate the model (data/), default settings (no trend)."""
    return load_data(Settings(n_jobs=1))


@pytest.fixture(scope="session")
def data_trend():
    """The same records with the linear trend in the baseline of every regression model (the sensitivity analysis)."""
    return load_data(Settings(n_jobs=1, trend=True))


@pytest.fixture(scope="session")
def data_notrend():
    """The same records without the trend (the main analysis, the default)."""
    return load_data(Settings(n_jobs=1, trend=False))
