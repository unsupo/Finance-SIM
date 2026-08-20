#!/usr/bin/env python3
"""Fetch 10y data for ~100 tickers and run a buy-and-hold backtest on each
through the finance-rsi engine, then chart all of them together.

One-off broad-market scan, not an RSI-loop iteration -- results aren't
pushed through VersionStore (that would mean 100 git commits for a single
diagnostic chart). Uses viz.plot_many_equity_curves directly instead.
"""

from __future__ import annotations

import sys
import time
import traceback
from decimal import Decimal
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(_REPO_ROOT))

from finance_rsi.engine.buy_and_hold_strategy import BuyAndHoldConfig, BuyAndHoldStrategy  # noqa: E402
from finance_rsi.engine.config import (  # noqa: E402
    CommissionMode,
    EngineConfig,
    FeeConfig,
    SlippageConfig,
    VenueConfig,
)
from finance_rsi.engine.data import bar_type_1day, make_equity_instrument, ohlcv_to_bars  # noqa: E402
from finance_rsi.engine.runner import BacktestRunner  # noqa: E402
from finance_rsi.utils.metrics import compute_metrics  # noqa: E402
from finance_rsi.utils.viz import plot_many_equity_curves  # noqa: E402
from finance_rsi.data.yahoo import fetch_adjusted_ohlcv  # noqa: E402

ETFS = ["VTI", "AVUV", "VXUS", "VIG", "VBK"]
COMPANIES = (
    "AAPL MSFT GOOGL AMZN META NVDA TSLA NFLX ADBE CRM ORCL INTC CSCO IBM QCOM TXN AMD AVGO NOW INTU "
    "JPM BAC WFC GS MS V MA AXP BLK SCHW C "
    "JNJ UNH PFE MRK ABBV TMO ABT LLY BMY CVS "
    "WMT PG KO PEP COST MCD NKE SBUX HD LOW TGT DIS EL "
    "BA CAT GE HON MMM UPS LMT RTX "
    "XOM CVX COP SLB "
    "T VZ TMUS "
    "PYPL UBER SHOP F GM DE CL KHC MDLZ GIS "
    "HSY MO PM CMCSA CHTR COF USB PNC TFC ADP PAYX ACN BRK-B SPOT SQ ABNB"
).split()
TICKERS = ETFS + COMPANIES

ENGINE_CFG = EngineConfig(
    fees=FeeConfig(
        maker_fee_bps=Decimal("0"),
        taker_fee_bps=Decimal("0"),
        commission_mode=CommissionMode.FIXED,
        fixed_commission_per_fill=Decimal("0"),
        spread_bps=Decimal("2"),
    ),
    slippage=SlippageConfig(prob_slippage=Decimal("0.02"), random_seed=7),
    venue=VenueConfig(account_type="CASH", starting_balance=Decimal("10000"), currency="USD"),
)


def run_one(symbol: str) -> tuple[str, object, object] | None:
    try:
        df = fetch_adjusted_ohlcv(symbol, "10y")
        if len(df) < 30:
            print(f"  {symbol}: too little data ({len(df)} bars), skipping")
            return None

        instrument = make_equity_instrument(symbol, "SIM")
        bar_type = bar_type_1day(instrument.id)
        bars = ohlcv_to_bars(
            df, bar_type,
            price_precision=instrument.price_precision,
            size_precision=instrument.size_precision,
        )
        strategy = BuyAndHoldStrategy(
            config=BuyAndHoldConfig(instrument_id=instrument.id, bar_type=bar_type)
        )
        result = BacktestRunner(ENGINE_CFG).run(
            instrument=instrument, bar_type=bar_type, bars=bars, strategy=strategy
        )
        metrics = compute_metrics(result, periods_per_year=252)
        return symbol, result.equity_curve, metrics
    except Exception as exc:  # noqa: BLE001 -- broad scan, one bad ticker shouldn't kill the run
        print(f"  {symbol}: FAILED ({exc})")
        return None


def main() -> None:
    curves: dict[str, object] = {}
    metrics_by_symbol: dict[str, object] = {}
    failed: list[str] = []

    for i, symbol in enumerate(TICKERS, 1):
        print(f"[{i}/{len(TICKERS)}] {symbol}...")
        result = run_one(symbol)
        if result is None:
            failed.append(symbol)
            continue
        sym, curve, metrics = result
        curves[sym] = curve
        metrics_by_symbol[sym] = metrics
        time.sleep(0.15)  # be polite to Yahoo's endpoint across 100 requests

    print(f"\n{len(curves)}/{len(TICKERS)} succeeded. Failed: {failed}")

    import pickle

    with open("/tmp/hundred_tickers_cache.pkl", "wb") as f:
        pickle.dump({"curves": curves, "metrics": metrics_by_symbol}, f)

    ranked = sorted(metrics_by_symbol.items(), key=lambda kv: kv[1].net_return_pct, reverse=True)
    print("\nTop 10 by net return:")
    for sym, m in ranked[:10]:
        print(f"  {sym:<8}{m.net_return_pct:>10.1f}%")
    print("Bottom 10 by net return:")
    for sym, m in ranked[-10:]:
        print(f"  {sym:<8}{m.net_return_pct:>10.1f}%")

    highlight = ETFS + [sym for sym, _ in ranked[:3]] + [sym for sym, _ in ranked[-2:]]
    highlight = [s for s in highlight if s in curves]

    chart_path = plot_many_equity_curves(
        curves,
        title=f"10-Year Buy & Hold: {len(curves)} Tickers",
        subtitle="Highlighted: the 5 requested ETFs, top 3 and bottom 2 performers",
        output_path="runs/comparisons/100_buy_and_hold.png",
        highlight=highlight,
    )
    print(f"\nChart saved to {chart_path}")


if __name__ == "__main__":
    main()
