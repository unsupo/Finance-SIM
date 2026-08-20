"""Combines N independent (parallel, non-interacting) sleeve results into
one equal-weighted portfolio BacktestRunResult.

Distinct from ``rotation.py``'s ``RotationRunner``, which chains legs
*sequentially* (one capital pool moving through different instruments over
time). This module is for sleeves that run *simultaneously* and never
interact -- e.g. the GTAA-style "5 asset classes, each independently
trend-timed" strategy, or "5 sector picks, each independently rotated."

This combine logic (reindex equity curves to a common date range and sum,
concatenate positions/fills with collision-proof index labels) was
hand-rolled three separate times in analysis scripts before being
extracted here -- the same "should be handled automatically behind the
scenes" problem RotationRunner was built to fix for sequential legs.
"""

from __future__ import annotations

from decimal import Decimal

import pandas as pd

from finance_rsi.engine.runner import BacktestRunResult


def combine_sleeves(results: list[BacktestRunResult], total_capital: Decimal) -> BacktestRunResult:
    if not results:
        raise ValueError("combine_sleeves() needs at least one result")

    index = pd.date_range(
        min(r.equity_curve.index.min() for r in results),
        max(r.equity_curve.index.max() for r in results),
        freq="D",
        tz="UTC",
    )
    combined_equity = sum(r.equity_curve.reindex(index).ffill().fillna(0) for r in results)

    # Each sleeve is a fresh BacktestEngine, so position/order IDs restart
    # from "-000" independently in every sleeve -- concatenating naively
    # collides whenever two sleeves happen to trade the same ticker (this
    # broke calculate_tax_liability's row lookups the first time this
    # combine logic was hand-rolled, before RotationRunner's identical fix
    # was extracted the same way).
    positions_frames, fills_frames = [], []
    for i, r in enumerate(results):
        positions = r.positions_report.copy()
        positions.index = [f"sleeve{i}-{idx}" for idx in positions.index]
        positions_frames.append(positions)

        fills = r.fills_report.copy()
        fills.index = [f"sleeve{i}-{idx}" for idx in fills.index]
        fills_frames.append(fills)

    combined_cfg = results[0].engine_config.model_copy(
        update={"venue": results[0].engine_config.venue.model_copy(update={"starting_balance": total_capital})}
    )

    return BacktestRunResult(
        engine_config=combined_cfg,
        instrument=results[0].instrument,
        result=results[0].result,
        fills_report=pd.concat(fills_frames),
        positions_report=pd.concat(positions_frames),
        account_report=results[0].account_report,
        equity_curve=combined_equity,
    )
