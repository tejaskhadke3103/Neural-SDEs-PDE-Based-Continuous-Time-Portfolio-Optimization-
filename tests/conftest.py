"""Shared pytest fixtures. Tests always use the deterministic synthetic data set (no network)."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("NSPH_OFFLINE", "1")


@pytest.fixture(scope="session")
def synthetic_market():
    from src.data_loader import load_market_data

    return load_market_data(source="synthetic")


@pytest.fixture
def rng():
    return np.random.default_rng(42)
