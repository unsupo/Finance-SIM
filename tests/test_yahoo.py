from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import pytest

from finance_rsi.data import yahoo


def _fake_ohlcv(symbol: str, range_: str) -> pd.DataFrame:
    idx = pd.date_range("2020-01-01", periods=5, freq="D", tz="UTC")
    return pd.DataFrame(
        {
            "timestamp": idx,
            "open": [100.0] * 5,
            "high": [101.0] * 5,
            "low": [99.0] * 5,
            "close": [100.5] * 5,
            "volume": [1000] * 5,
        }
    )


def test_get_ohlcv_writes_and_reuses_disk_cache(tmp_path, monkeypatch):
    call_count = {"n": 0}

    def _counting_fetch(symbol: str, range_: str) -> pd.DataFrame:
        call_count["n"] += 1
        return _fake_ohlcv(symbol, range_)

    monkeypatch.setattr(yahoo, "fetch_adjusted_ohlcv", _counting_fetch)

    repo1 = yahoo.YahooFinancePriceRepository(range_="10y", cache_dir=tmp_path)
    df1 = repo1.get_ohlcv("AAA")
    assert call_count["n"] == 1
    assert (tmp_path / "AAA_10y.csv").exists()

    # A second, fresh repository instance (simulating a new process/worker
    # with an empty in-memory cache) must hit the disk cache, not the network.
    repo2 = yahoo.YahooFinancePriceRepository(range_="10y", cache_dir=tmp_path)
    df2 = repo2.get_ohlcv("AAA")
    assert call_count["n"] == 1  # still 1 -- no second fetch
    pd.testing.assert_frame_equal(df1.reset_index(drop=True), df2.reset_index(drop=True))


def test_get_ohlcv_refetches_when_disk_cache_is_stale(tmp_path, monkeypatch):
    call_count = {"n": 0}

    def _counting_fetch(symbol: str, range_: str) -> pd.DataFrame:
        call_count["n"] += 1
        return _fake_ohlcv(symbol, range_)

    monkeypatch.setattr(yahoo, "fetch_adjusted_ohlcv", _counting_fetch)
    monkeypatch.setattr(yahoo, "_DISK_CACHE_TTL_SECONDS", 0)  # instantly stale

    repo = yahoo.YahooFinancePriceRepository(range_="10y", cache_dir=tmp_path)
    repo.get_ohlcv("AAA")
    # Fresh instance so the in-memory cache doesn't short-circuit the disk check.
    yahoo.YahooFinancePriceRepository(range_="10y", cache_dir=tmp_path).get_ohlcv("AAA")

    assert call_count["n"] == 2


def test_get_ohlcv_in_memory_cache_avoids_even_the_disk_check(tmp_path, monkeypatch):
    call_count = {"n": 0}

    def _counting_fetch(symbol: str, range_: str) -> pd.DataFrame:
        call_count["n"] += 1
        return _fake_ohlcv(symbol, range_)

    monkeypatch.setattr(yahoo, "fetch_adjusted_ohlcv", _counting_fetch)

    repo = yahoo.YahooFinancePriceRepository(range_="10y", cache_dir=tmp_path)
    repo.get_ohlcv("AAA")
    repo.get_ohlcv("AAA")
    repo.get_ohlcv("AAA")

    assert call_count["n"] == 1


def test_get_ohlcv_falls_back_to_refetch_when_disk_cache_is_corrupted(tmp_path, monkeypatch):
    call_count = {"n": 0}

    def _counting_fetch(symbol: str, range_: str) -> pd.DataFrame:
        call_count["n"] += 1
        return _fake_ohlcv(symbol, range_)

    monkeypatch.setattr(yahoo, "fetch_adjusted_ohlcv", _counting_fetch)

    # Simulate exactly the corruption a write race produced in practice:
    # two writers' output interleaved into one file with a ragged row.
    cache_path = tmp_path / "AAA_10y.csv"
    cache_path.write_text("timestamp,open,high,low,close,volume\nnot,a,valid,csv,row,at,all,here\n")

    repo = yahoo.YahooFinancePriceRepository(range_="10y", cache_dir=tmp_path)
    df = repo.get_ohlcv("AAA")  # must not raise ParserError

    assert call_count["n"] == 1  # treated the corrupt file as a miss and refetched
    assert len(df) == 5


def test_get_ohlcv_concurrent_writers_never_corrupt_the_cache_file(tmp_path, monkeypatch):
    # Regression test for the exact bug this fix addresses: multiple
    # workers racing to cache the same never-before-seen ticker at once
    # used to interleave their writes into one broken CSV
    # ("Expected 6 fields in line 79, saw 10"). Every writer here uses its
    # own repository instance (no shared in-memory cache) targeting the
    # same cache_dir, so all of them race on the disk file -- exactly the
    # ProcessPoolExecutor/ThreadPoolExecutor scenario that broke before.
    monkeypatch.setattr(yahoo, "fetch_adjusted_ohlcv", lambda symbol, range_: _fake_ohlcv(symbol, range_))

    def _fetch_fresh() -> pd.DataFrame:
        return yahoo.YahooFinancePriceRepository(range_="10y", cache_dir=tmp_path).get_ohlcv("AAA")

    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(lambda _: _fetch_fresh(), range(8)))

    for df in results:
        assert len(df) == 5

    # The file on disk afterward must still be a single, valid, parseable CSV.
    final = pd.read_csv(tmp_path / "AAA_10y.csv")
    assert list(final.columns) == ["timestamp", "open", "high", "low", "close", "volume"]
    assert len(final) == 5
