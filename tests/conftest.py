"""Test isolation: every test gets its own throwaway data store.

Root-cause fix for store pollution — previously tests (test_data_layer, the old
test_determinism) wrote OHLCV into the live `data_store/`, corrupting it with
synthetic fixtures. The numeric core reads `Settings.store_path`, which derives
from `Settings.data.path`. Since `get_settings()` is `lru_cache`d, every caller
shares one Settings instance; mutating its `data.path` to a per-test tmp dir
redirects all reads/writes without monkeypatching each import site. An absolute
path on the right of `_REPO_ROOT / data.path` wins (pathlib semantics), so the
store lands in tmp, not the repo.
"""

from __future__ import annotations

import pytest

from signal_engine.config import get_settings


@pytest.fixture(autouse=True)
def isolated_store(tmp_path):
    settings = get_settings()
    original = settings.data.path
    store_dir = tmp_path / "store"
    store_dir.mkdir(parents=True, exist_ok=True)
    settings.data.path = str(store_dir)
    try:
        yield
    finally:
        settings.data.path = original
