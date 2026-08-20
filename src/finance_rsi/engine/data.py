"""Instrument construction and OHLCV -> NautilusTrader Bar conversion."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
from nautilus_trader.model.currencies import BTC, ETH, USD, USDT
from nautilus_trader.model.data import Bar, BarSpecification, BarType
from nautilus_trader.model.enums import AggregationSource, BarAggregation, PriceType
from nautilus_trader.model.identifiers import InstrumentId, Symbol, Venue
from nautilus_trader.model.instruments import CurrencyPair, Equity
from nautilus_trader.model.objects import Price, Quantity

_CURRENCIES = {"USD": USD, "USDT": USDT, "BTC": BTC, "ETH": ETH}

OHLCV_COLUMNS = ("timestamp", "open", "high", "low", "close", "volume")


def make_instrument(
    symbol: str,
    venue_name: str,
    *,
    base_currency: str = "BTC",
    quote_currency: str = "USDT",
    price_precision: int = 2,
    size_precision: int = 6,
    maker_fee_bps: Decimal = Decimal("2.0"),
    taker_fee_bps: Decimal = Decimal("5.0"),
) -> CurrencyPair:
    """Build a spot currency-pair instrument for the simulated venue.

    ``maker_fee_bps``/``taker_fee_bps`` are stamped onto the instrument for
    realism (some NautilusTrader components read them), but the actual
    exchange fee charged in a run is governed by ``FeeConfig`` via
    :class:`finance_rsi.engine.fees.CompositeFeeModel`, not by these
    instrument-level values -- keep them in sync if you rely on both.
    """
    venue = Venue(venue_name)
    instrument_id = InstrumentId(Symbol(symbol), venue)
    try:
        quote_ccy = _CURRENCIES[quote_currency]
        base_ccy = _CURRENCIES[base_currency]
    except KeyError as exc:
        raise ValueError(
            f"Unsupported currency {exc.args[0]!r}; supported: {sorted(_CURRENCIES)}"
        ) from exc

    price_increment = Price(Decimal(1).scaleb(-price_precision), price_precision)
    size_increment = Quantity(Decimal(1).scaleb(-size_precision), size_precision)

    return CurrencyPair(
        instrument_id=instrument_id,
        raw_symbol=Symbol(symbol),
        base_currency=base_ccy,
        quote_currency=quote_ccy,
        price_precision=price_precision,
        size_precision=size_precision,
        price_increment=price_increment,
        size_increment=size_increment,
        ts_event=0,
        ts_init=0,
        maker_fee=maker_fee_bps / Decimal(10000),
        taker_fee=taker_fee_bps / Decimal(10000),
        # Left unset, these default to None -- a real, recurring source of
        # agent-generated-strategy crashes (AttributeError/TypeError on
        # None.as_decimal(), None comparisons) that got rediscovered and
        # guide.md-patched one call site at a time. min_quantity/min_price
        # can't sensibly be smaller than one increment, so fix them at the
        # source instead of relying on every future generated strategy to
        # defensively null-check them.
        min_quantity=size_increment,
        min_price=price_increment,
    )


def make_equity_instrument(
    symbol: str,
    venue_name: str,
    *,
    currency: str = "USD",
    price_precision: int = 2,
) -> Equity:
    """Build a whole-share equity instrument (e.g. a listed stock or ETF).

    Unlike :func:`make_instrument` (spot currency pairs, fractional size),
    equities trade in whole-share lots -- ``size_precision`` is fixed at 0.
    """
    venue = Venue(venue_name)
    instrument_id = InstrumentId(Symbol(symbol), venue)
    try:
        ccy = _CURRENCIES[currency]
    except KeyError as exc:
        raise ValueError(
            f"Unsupported currency {exc.args[0]!r}; supported: {sorted(_CURRENCIES)}"
        ) from exc

    return Equity(
        instrument_id=instrument_id,
        raw_symbol=Symbol(symbol),
        currency=ccy,
        price_precision=price_precision,
        price_increment=Price(Decimal(1).scaleb(-price_precision), price_precision),
        lot_size=Quantity.from_int(1),
        ts_event=0,
        ts_init=0,
        # Whole-share trading -- can't buy less than one share, so
        # min_quantity == lot_size. Left unset, this defaults to None (a
        # real, recurring source of agent-generated-strategy crashes on
        # None.as_decimal()/None comparisons). NautilusTrader's Equity
        # class hardcodes min_price/max_price to None internally
        # regardless of what's passed here -- that part genuinely can't be
        # fixed at this layer, only min/max_quantity can.
        min_quantity=Quantity.from_int(1),
    )


def bar_type_1min(instrument_id: InstrumentId) -> BarType:
    return BarType(
        instrument_id,
        BarSpecification(1, BarAggregation.MINUTE, PriceType.LAST),
        AggregationSource.EXTERNAL,
    )


def bar_type_1day(instrument_id: InstrumentId) -> BarType:
    return BarType(
        instrument_id,
        BarSpecification(1, BarAggregation.DAY, PriceType.LAST),
        AggregationSource.EXTERNAL,
    )


def bar_type_1month(instrument_id: InstrumentId) -> BarType:
    return BarType(
        instrument_id,
        BarSpecification(1, BarAggregation.MONTH, PriceType.LAST),
        AggregationSource.EXTERNAL,
    )


def resample_to_monthly(df: pd.DataFrame) -> pd.DataFrame:
    """Resample a daily OHLCV DataFrame to monthly bars.

    For strategies published against monthly data (e.g. Meb Faber's
    10-month moving-average timing rule) -- running the same rule on daily
    closes checked every day is a materially different, faster-reacting
    (more whipsaw-prone) strategy than what was actually researched.
    """
    indexed = df.set_index("timestamp")
    monthly = indexed.resample("ME").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    )
    return monthly.dropna().reset_index()


def load_ohlcv_csv(path: str | Path) -> pd.DataFrame:
    """Load a CSV with columns: timestamp, open, high, low, close, volume.

    ``timestamp`` must be parseable by pandas (ISO-8601 or epoch seconds).
    """
    df = pd.read_csv(path)
    missing = set(OHLCV_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"OHLCV CSV missing required columns: {sorted(missing)}")
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df.sort_values("timestamp").reset_index(drop=True)


def ohlcv_to_bars(
    df: pd.DataFrame,
    bar_type: BarType,
    *,
    price_precision: int,
    size_precision: int,
) -> list[Bar]:
    """Convert an OHLCV DataFrame into a list of NautilusTrader Bars."""
    bars: list[Bar] = []
    for row in df.itertuples(index=False):
        ts_ns = int(pd.Timestamp(row.timestamp).value)
        bars.append(
            Bar(
                bar_type=bar_type,
                open=Price(row.open, price_precision),
                high=Price(row.high, price_precision),
                low=Price(row.low, price_precision),
                close=Price(row.close, price_precision),
                volume=Quantity(row.volume, size_precision),
                ts_event=ts_ns,
                ts_init=ts_ns,
            )
        )
    return bars


def generate_synthetic_ohlcv(
    n_bars: int = 2000,
    *,
    start: str = "2024-01-01T00:00:00Z",
    freq: str = "1min",
    start_price: float = 100.0,
    drift: float = 0.0,
    volatility: float = 0.15,
    seed: int = 42,
) -> pd.DataFrame:
    """Deterministic synthetic OHLCV series (geometric random walk).

    Used for reproducible smoke tests and Phase 4 verification runs where a
    real market data feed is not required.
    """
    rng = np.random.default_rng(seed)
    timestamps = pd.date_range(start=start, periods=n_bars, freq=freq, tz="UTC")

    log_returns = rng.normal(drift, volatility, n_bars)
    close = start_price * np.exp(np.cumsum(log_returns))
    open_ = np.empty(n_bars)
    open_[0] = start_price
    open_[1:] = close[:-1]

    intrabar_range = np.abs(rng.normal(0, volatility / 2, n_bars)) * close
    high = np.maximum(open_, close) + intrabar_range
    low = np.minimum(open_, close) - intrabar_range
    volume = rng.lognormal(mean=2.0, sigma=0.5, size=n_bars)

    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        }
    )
