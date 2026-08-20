"""Chart generation for versioned comparisons.

Every time results from two or more RSI-loop versions are compared, a
chart should be produced alongside the numbers -- this module is the one
place that happens, so every comparison looks the same regardless of which
part of the pipeline triggered it.
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: this runs in scripts/tests, never a GUI session
import matplotlib.pyplot as plt
import pandas as pd

_COLORS = ["#3b82f6", "#f97316", "#10b981", "#a855f7", "#ef4444", "#14b8a6"]
_HIGHLIGHT_COLORS = [
    "#3b82f6", "#f97316", "#10b981", "#a855f7", "#ef4444",
    "#14b8a6", "#eab308", "#ec4899", "#6366f1", "#84cc16",
]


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

    # fig.suptitle + ax.set_title (rather than hand-placed axes-fraction
    # text) so matplotlib reserves vertical space for a wrapped, multi-line
    # subtitle automatically instead of the two overlapping at fixed
    # offsets tuned for a single line.
    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.98)
    if subtitle:
        wrapped_subtitle = "\n".join(textwrap.wrap(subtitle, width=95))
        ax.set_title(wrapped_subtitle, fontsize=9, color="#555555", pad=10)

    ax.set_ylabel("Equity (indexed to 100)" if normalize else "Equity")
    ax.set_xlabel("Date")
    ax.legend(loc="upper left", frameon=False)
    ax.grid(True, alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.autofmt_xdate()
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(output_path)
    plt.close(fig)

    return output_path


def plot_return_distribution(
    returns: dict[str, float],
    *,
    highlight: str,
    title: str,
    output_path: str | Path,
    xlabel: str = "Net return (%)",
    bins: int = 25,
) -> Path:
    """Histogram of a metric across many tickers/versions, marking where one
    particular label falls in the distribution -- answers "how does X
    compare to the field" directly, rather than making the reader eyeball
    an overlay of dozens of curves.
    """
    import numpy as np

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    values = list(returns.values())
    highlight_value = returns[highlight]
    rank = sum(1 for v in values if v > highlight_value) + 1
    n = len(values)
    percentile = 100.0 * (n - rank) / (n - 1) if n > 1 else 100.0

    # Growth-factor log-x binning: a handful of >5000% outliers otherwise
    # crush every other bar into one indistinguishable spike near zero
    # (same issue as the equity-curve overlay -- see plot_many_equity_curves).
    growth = [1.0 + v / 100.0 for v in values]
    highlight_growth = 1.0 + highlight_value / 100.0
    log_bins = np.logspace(np.log10(max(min(growth), 0.05)), np.log10(max(growth)), bins)

    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=150)
    ax.hist(growth, bins=log_bins, color="#9ca3af", alpha=0.7, edgecolor="white", linewidth=0.5)
    ax.axvline(highlight_growth, color="#3b82f6", linewidth=2.2, zorder=3)
    ax.text(
        highlight_growth, ax.get_ylim()[1] * 0.95,
        f"  {highlight}: {highlight_value:+.1f}%  (#{rank}/{n}, {percentile:.0f}th pct)",
        color="#3b82f6", fontsize=10, fontweight="bold", va="top",
    )

    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(
        plt.FuncFormatter(lambda x, _: f"{x:.1f}x" if x < 10 else f"{x:.0f}x")
    )

    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel(xlabel.replace("Net return (%)", "Growth multiple (log scale, 1x = breakeven)"))
    ax.set_ylabel("Number of tickers")
    ax.grid(True, alpha=0.25, axis="y")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)

    return output_path


def plot_risk_return_scatter(
    points: dict[str, tuple[float, float]],
    *,
    highlight: str,
    title: str,
    output_path: str | Path,
    xlabel: str = "Max drawdown (%, worse to the right)",
    ylabel: str = "Net return (%)",
) -> Path:
    """Scatter of (risk, return) per ticker, shading the region strictly
    worse than ``highlight`` on both axes at once.

    ``points`` maps label -> (risk_x, return_y). Return alone doesn't
    settle "worse than a benchmark" -- a ticker with a higher return but
    much deeper drawdown isn't unambiguously better. This answers "how
    many were worse on *both* axes simultaneously" directly, by shading
    the dominated quadrant.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    hx, hy = points[highlight]
    others = {k: v for k, v in points.items() if k != highlight}

    fig, ax = plt.subplots(figsize=(9, 7), dpi=150)

    xmax = max(x for x, _ in points.values()) * 1.08
    ymin = min(y for _, y in points.values())
    ax.axvspan(hx, xmax, ymin=0, ymax=1, color="#ef4444", alpha=0.06, zorder=0)
    ax.axhspan(min(0, ymin * 1.1), hy, xmin=0, xmax=1, color="#ef4444", alpha=0.06, zorder=0)

    dominated = sum(1 for x, y in others.values() if x > hx and y < hy)

    xs = [v[0] for v in others.values()]
    ys = [v[1] for v in others.values()]
    ax.scatter(xs, ys, color="#6b7280", alpha=0.55, s=28, zorder=2, edgecolor="none")
    ax.scatter([hx], [hy], color="#3b82f6", s=220, zorder=3, marker="*", edgecolor="white", linewidth=0.8)
    ax.annotate(
        highlight, (hx, hy), textcoords="offset points", xytext=(10, 8),
        fontsize=11, fontweight="bold", color="#3b82f6",
    )

    ax.set_title(title, fontsize=13, fontweight="bold", pad=22)
    ax.text(
        0.5, 1.03,
        f"{dominated}/{len(others)} tickers ({100*dominated/len(others):.0f}%) had both a worse "
        f"return AND a deeper drawdown than {highlight} (shaded region)",
        transform=ax.transAxes, ha="center", fontsize=9, color="#555555",
    )
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_yscale("symlog")
    ax.grid(True, alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)

    return output_path


def plot_many_equity_curves(
    curves: dict[str, pd.Series],
    *,
    title: str,
    output_path: str | Path,
    highlight: list[str] | None = None,
    normalize: bool = True,
    subtitle: str | None = None,
    log_scale: bool = True,
) -> Path:
    """Overlay many (e.g. dozens to ~100) equity curves at once.

    A per-line legend doesn't scale past a handful of series, so the bulk
    of curves are drawn thin and semi-transparent in a neutral color, and
    only ``highlight`` labels get a distinct color, a thicker line, and a
    legend entry -- everything else is still visible as texture/context.

    ``log_scale`` defaults to True: growth-factor comparisons across dozens
    of tickers routinely span multiple orders of magnitude (a 100x winner
    next to a flat ETF), and on a linear axis the winner flattens
    everything else into an indistinguishable line near zero.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    highlight = highlight or []

    fig, ax = plt.subplots(figsize=(12, 7), dpi=150)

    normalized = {}
    for label, curve in curves.items():
        series = curve.dropna()
        if normalize and len(series):
            series = 100.0 * series / series.iloc[0]
        normalized[label] = series

    background_color = "#9ca3af"

    for label, series in normalized.items():
        if label in highlight:
            continue
        ax.plot(series.index, series.values, color=background_color, linewidth=0.7, alpha=0.35, zorder=1)

    for i, label in enumerate(highlight):
        if label not in normalized:
            continue
        series = normalized[label]
        color = _HIGHLIGHT_COLORS[i % len(_HIGHLIGHT_COLORS)]
        ax.plot(series.index, series.values, color=color, linewidth=2.0, label=label, zorder=3)

    ax.set_title(title, fontsize=14, fontweight="bold", pad=(20 if subtitle else 12))
    if subtitle:
        ax.text(
            0.5, 1.02, subtitle, transform=ax.transAxes, ha="center", fontsize=9, color="#555555"
        )
    if log_scale:
        ax.set_yscale("log")
    ylabel = "Equity (indexed to 100" + (", log scale)" if log_scale else ")") if normalize else "Equity"
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Date")
    if highlight:
        ax.legend(loc="upper left", frameon=False, fontsize=9, ncol=2)
    ax.grid(True, alpha=0.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)

    return output_path
