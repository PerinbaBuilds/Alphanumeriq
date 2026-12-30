"""Charts: equity_curve.png (main run) and sweep_heatmap.png (bonus sweep)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt
import pandas as pd

STRAT, BENCH, FAST, SLOW = "#1f5fbf", "#9a9a9a", "#e08a1e", "#7b3fa0"


def plot_equity(equity: pd.DataFrame, trades: pd.DataFrame, benchmarks: dict,
                portfolio: pd.DataFrame, cfg, path: str) -> None:
    symbols = list(equity["symbol"].unique())
    fig, axes = plt.subplots(len(symbols) + 1, 2, figsize=(15, 3.6 * (len(symbols) + 1)),
                             gridspec_kw={"width_ratios": [1.15, 1]})
    if len(symbols) + 1 == 1:
        axes = [axes]
    for row, sym in zip(axes, symbols):
        e = equity[equity["symbol"] == sym]
        t = trades[trades["symbol"] == sym]
        ax = row[0]
        ax.plot(e["date"], e["close"], color="black", lw=0.9, label="Close")
        ax.plot(e["date"], e["fast_sma"], color=FAST, lw=1, label=f"SMA {cfg.fast}")
        ax.plot(e["date"], e["slow_sma"], color=SLOW, lw=1, label=f"SMA {cfg.slow}")
        ax.scatter(t["entry_date"], t["entry_price"], marker="^", color="#1a9850", s=45, zorder=3, label="Buy")
        sig_exits = t[t["exit_reason"] == "signal"]
        ax.scatter(sig_exits["exit_date"], sig_exits["exit_price"], marker="v", color="#d73027",
                   s=45, zorder=3, label="Sell")
        ax.set_title(f"{sym}: price, SMAs and trades", fontsize=10, loc="left")
        ax.legend(fontsize=7, loc="upper left", ncol=5)
        ax.grid(alpha=0.3)

        ax = row[1]
        ax.plot(e["date"], e["equity"], color=STRAT, lw=1.4, label="SMA strategy")
        b = benchmarks[sym]
        ax.plot(b.index, b.values, color=BENCH, lw=1.2, label="Buy & hold")
        ax.fill_between(e["date"], e["equity"].min() * 0.98, e["equity"].max() * 1.02,
                        where=e["in_market"], color=STRAT, alpha=0.06, step="mid", label="In market")
        ax.set_title(f"{sym}: equity ($)", fontsize=10, loc="left")
        ax.legend(fontsize=7, loc="upper left")
        ax.grid(alpha=0.3)
        ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))

    ax = axes[-1][1]
    ax.plot(portfolio["date"], portfolio["equity"], color=STRAT, lw=1.4, label="SMA strategy")
    ax.plot(portfolio["date"], portfolio["buy_and_hold"], color=BENCH, lw=1.2, label="Buy & hold")
    ax.set_title("Portfolio (all sleeves combined): equity ($)", fontsize=10, loc="left")
    ax.legend(fontsize=7, loc="upper left")
    ax.grid(alpha=0.3)
    ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))

    ax = axes[-1][0]
    peak = portfolio["equity"].cummax()
    bpeak = portfolio["buy_and_hold"].cummax()
    ax.fill_between(portfolio["date"], (portfolio["equity"] / peak - 1) * 100, 0, color=STRAT,
                    alpha=0.35, label="SMA strategy")
    ax.plot(portfolio["date"], (portfolio["buy_and_hold"] / bpeak - 1) * 100, color=BENCH,
            lw=1, label="Buy & hold")
    ax.set_title("Portfolio drawdown (%)", fontsize=10, loc="left")
    ax.legend(fontsize=7, loc="lower left")
    ax.grid(alpha=0.3)

    fig.suptitle(f"SMA {cfg.fast}/{cfg.slow} crossover vs buy & hold  "
                 f"(fee {cfg.fee_rate*100:.2f}%/side, fills at {cfg.execution})", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_sweep(grid: pd.DataFrame, summary: dict, path: str) -> None:
    symbols = list(grid["symbol"].unique())
    fig, axes = plt.subplots(1, len(symbols), figsize=(5.2 * len(symbols), 4.6), squeeze=False)
    for ax, sym in zip(axes[0], symbols):
        piv = grid[grid["symbol"] == sym].pivot(index="fast", columns="slow", values="is_sharpe")
        im = ax.imshow(piv.values, origin="lower", aspect="auto", cmap="RdYlGn", vmin=-1.5, vmax=1.5)
        ax.set_xticks(range(len(piv.columns)))
        ax.set_xticklabels(piv.columns, fontsize=6, rotation=90)
        ax.set_yticks(range(len(piv.index)))
        ax.set_yticklabels(piv.index, fontsize=7)
        best = summary["per_symbol"][sym]["best_in_sample"]
        ax.scatter(list(piv.columns).index(best["slow"]), list(piv.index).index(best["fast"]),
                   marker="*", s=180, color="black")
        ax.set_title(f"{sym}: in-sample Sharpe (star = pick)", fontsize=10)
        ax.set_xlabel("slow SMA")
        ax.set_ylabel("fast SMA")
    fig.colorbar(im, ax=axes[0].tolist(), shrink=0.8, label="Sharpe")
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)
