from __future__ import annotations

from decimal import Decimal

import pytest

from finance_rsi.engine.data import generate_synthetic_ohlcv, make_instrument


def test_make_instrument_rejects_unsupported_currency():
    with pytest.raises(ValueError, match="Unsupported currency"):
        make_instrument("FOOBAR", "SIM", base_currency="ZZZ")


def test_make_instrument_base_and_quote_are_distinct():
    instrument = make_instrument("BTCUSDT", "SIM", base_currency="BTC", quote_currency="USDT")
    assert instrument.base_currency.code == "BTC"
    assert instrument.quote_currency.code == "USDT"
    assert instrument.base_currency != instrument.quote_currency


def test_make_instrument_stamps_maker_taker_fees():
    instrument = make_instrument(
        "BTCUSDT", "SIM", maker_fee_bps=Decimal("2.5"), taker_fee_bps=Decimal("7.5")
    )
    assert instrument.maker_fee == Decimal("0.00025")
    assert instrument.taker_fee == Decimal("0.00075")


def test_generate_synthetic_ohlcv_is_deterministic():
    df1 = generate_synthetic_ohlcv(n_bars=100, seed=1)
    df2 = generate_synthetic_ohlcv(n_bars=100, seed=1)
    assert df1.equals(df2)


def test_generate_synthetic_ohlcv_high_low_bounds():
    df = generate_synthetic_ohlcv(n_bars=200, seed=2)
    assert (df["high"] >= df[["open", "close"]].max(axis=1)).all()
    assert (df["low"] <= df[["open", "close"]].min(axis=1)).all()
