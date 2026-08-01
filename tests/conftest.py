from __future__ import annotations

from decimal import Decimal

import pytest

from finance_rsi.engine.config import EngineConfig, FeeConfig, SlippageConfig, VenueConfig
from finance_rsi.engine.data import (
    bar_type_1min,
    generate_synthetic_ohlcv,
    make_instrument,
    ohlcv_to_bars,
)


@pytest.fixture
def instrument():
    return make_instrument("BTCUSDT", "SIM")


@pytest.fixture
def bar_type(instrument):
    return bar_type_1min(instrument.id)


@pytest.fixture
def small_bars(instrument, bar_type):
    df = generate_synthetic_ohlcv(n_bars=600, volatility=0.0015, seed=123)
    return ohlcv_to_bars(
        df,
        bar_type,
        price_precision=instrument.price_precision,
        size_precision=instrument.size_precision,
    )


@pytest.fixture
def engine_config():
    return EngineConfig(
        fees=FeeConfig(
            maker_fee_bps=Decimal(2),
            taker_fee_bps=Decimal(5),
            variable_commission_bps=Decimal(1),
            spread_bps=Decimal(3),
        ),
        slippage=SlippageConfig(prob_slippage=Decimal("0.1"), random_seed=7),
        venue=VenueConfig(account_type="MARGIN", max_leverage=Decimal(3)),
    )
