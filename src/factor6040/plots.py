"""Charts for the README."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .metrics import drawdown, wealth

COLORS = {"P1 60/40": "#4a5568", "P2 +10% FP": "#7aa6d6", "P3 +20% FP": "#1f5fa8"}


def growth_and_drawdown(series: pd.DataFrame, path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))
    for name, color in COLORS.items():
        ax1.plot(wealth(series[name]), color=color, label=name, lw=1.6)
        ax2.plot(drawdown(series[name]), color=color, label=name, lw=1.4)
    ax1.set_yscale("log")
    ax1.set_yticks([75, 100, 150, 200, 300, 400])
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"${y:.0f}"))
    ax1.yaxis.set_minor_formatter(plt.NullFormatter())
    ax1.set_title("Growth of $100 (log scale)")
    ax2.set_title("Drawdown from previous peak")
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    ax1.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def frontiers(with_fp: pd.DataFrame, without_fp: pd.DataFrame, points: dict, path):
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.plot(without_fp["Volatility"], without_fp["Return"], color="#a0aec0", lw=2,
            label="Stocks + bonds")
    ax.plot(with_fp["Volatility"], with_fp["Return"], color="#1f5fa8", lw=2,
            label="Stocks + bonds + factor portfolio")
    for name, (vol, ret) in points.items():
        ax.scatter(vol, ret, color=COLORS.get(name, "#c05621"), zorder=3)
        ax.annotate(name, (vol, ret), textcoords="offset points", xytext=(6, -10), fontsize=8)
    ax.set_xlabel("Annual volatility")
    ax.set_ylabel("Annual return")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    ax.set_title("Long-only efficient frontier, 2000-2025")
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
