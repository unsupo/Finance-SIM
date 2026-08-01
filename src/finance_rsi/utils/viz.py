"""Chart generation for versioned comparisons.

Every time results from two or more RSI-loop versions are compared, a
chart should be produced alongside the numbers -- this module is the one
place that happens, so every comparison looks the same regardless of which
part of the pipeline triggered it.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: this runs in scripts/tests, never a GUI session
import matplotlib.pyplot as plt
import pandas as pd

_COLORS = ["#3b82f6", "#f97316", "#10b981", "#a855f7", "#ef4444", "#14b8a6"]


def plot_equity_comparison(
    curves: dict[str, pd.Series],
    *,
    title: str,
    output_path: str | Path,
    normalize: bool = True,
    subtitle: str | None = None,
) -> Path:
    """Overlay equity curves for a versioned comparison and save a PNG.

    Parameters
    ----------
    curves : dict[str, pd.Series]
        label -> equity curve (datetime-indexed). Curves don't need to
        share a starting balance; with ``normalize=True`` (default) each
        is rescaled to start at 100 so different capital bases or
        instruments are visually comparable.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=150)

    for i, (label, curve) in enumerate(curves.items()):
        series = curve.dropna()
        if normalize and len(series):
            series = 100.0 * series / series.iloc[0]
        color = _COLORS[i % len(_COLORS)]
        ax.plot(series.index, series.values, label=label, color=color, linewidth=1.6)

    ax.set_title(title, fontsize=13, fontweight="bold", pad=(18 if subtitle else 10))
    if subtitle:
        ax.text(
            0.5, 1.02, subtitle, transform=ax.transAxes, ha="center", fontsize=9, color="#555555"
        )
    ax.set_ylabel("Equity (indexed to 100)" if normalize else "Equity")
    ax.set_xlabel("Date")
    ax.legend(loc="upper left", frameon=False)
    ax.grid(True, alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)

    return output_path
