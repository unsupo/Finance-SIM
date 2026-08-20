from __future__ import annotations

from decimal import Decimal

import pytest

from nautilus_trader.model.objects import Quantity

from finance_rsi.engine.data import generate_synthetic_ohlcv, make_equity_instrument, make_instrument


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


def test_make_instrument_min_quantity_and_min_price_are_never_none():
    # Regression test: left unset, NautilusTrader defaults min_quantity/
    # min_price to None on every instrument -- a real, recurring source of
    # agent-generated-strategy crashes (None.as_decimal(), comparisons
    # against None) that kept getting rediscovered and patched into
    # nautilus_trader_guide.md one call site at a time instead of fixed at
    # the source.
    instrument = make_instrument("BTCUSDT", "SIM")
    assert instrument.min_quantity is not None
    assert instrument.min_price is not None


def test_make_equity_instrument_min_quantity_is_one_whole_share():
    # Equity trades in whole-share lots -- min_quantity must match
    # lot_size, not just "not None". NautilusTrader's Equity class hardcodes
    # min_price to None internally regardless of what's passed to it, so
    # that field staying None here is expected, not a regression.
    instrument = make_equity_instrument("VTI", "SIM")
    assert instrument.min_quantity == Quantity.from_int(1)


def test_generate_synthetic_ohlcv_is_deterministic():
    df1 = generate_synthetic_ohlcv(n_bars=100, seed=1)
    df2 = generate_synthetic_ohlcv(n_bars=100, seed=1)
    assert df1.equals(df2)


def test_generate_synthetic_ohlcv_high_low_bounds():
    df = generate_synthetic_ohlcv(n_bars=200, seed=2)
    assert (df["high"] >= df[["open", "close"]].max(axis=1)).all()
    assert (df["low"] <= df[["open", "close"]].min(axis=1)).all()
