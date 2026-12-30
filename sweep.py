"""Bonus B3: parameter sweep over a grid of fast/slow SMA periods.

Picking the best parameters on the same data you report results on is curve-fitting:
with ~180 combinations, one will look good by luck. So the sweep is run twice:

  1. In-sample (IS): the first `split` share of the dates (default 67%). Every
     combination is ranked on IS Sharpe, and the winner is picked there.
  2. Out-of-sample (OOS): the remaining dates, which the picker never saw. The IS
     winner, the default 20/50 and buy-and-hold are all run on this window.
     SMAs may use IS history for warm-up (that's past data, so no look-ahead).

If the IS winner doesn't beat the default and buy-and-hold out-of-sample, the
"best" parameters were noise, and the report says so.
"""
from __future__ import annotations

import logging
from dataclasses import replace

import pandas as pd

from metrics import compute_metrics
from strategy import StrategyConfig, buy_and_hold, run_backtest

log = logging.getLogger(__name__)


def parse_grid(spec: str) -> list[int]:
    """'5:50:5' -> [5, 10, ..., 50]; '10,20,30' -> [10, 20, 30]."""
    spec = spec.strip()
    if ":" in spec:
        start, stop, step = (int(x) for x in spec.split(":"))
        if step <= 0 or start > stop:
            raise ValueError(f"bad grid '{spec}', expected start:stop:step")
        return list(range(start, stop + 1, step))
    return sorted({int(x) for x in spec.split(",") if x.strip()})


def _evaluate(prices, cfg, trade_start=None):
    trades, equity = run_backtest(prices, cfg, trade_start)
    bench = buy_and_hold(prices, cfg, trade_start)
    return compute_metrics(trades, equity, bench, cfg.initial_capital)


def run_sweep(prices: pd.DataFrame, base: StrategyConfig, fast_grid: list[int],
              slow_grid: list[int], split: float = 0.67,
              rank_by: str = "sharpe") -> tuple[pd.DataFrame, dict]:
    """Return (grid results for every symbol/combination, summary dict)."""
    if not 0.3 <= split <= 0.9:
        raise ValueError("split should be between 0.3 and 0.9")
    combos = [(f, s) for f in fast_grid for s in slow_grid if f < s]
    if not combos:
        raise ValueError("no valid (fast < slow) combinations in the grid")

    rows, summary = [], {"rank_by": rank_by, "split": split, "combinations": len(combos),
                         "fast_grid": fast_grid, "slow_grid": slow_grid, "per_symbol": {}}
    for symbol, px in prices.groupby("symbol"):
        px = px.sort_values("date").reset_index(drop=True)
        cut = px["date"].iloc[int(len(px) * split)]
        is_px = px[px["date"] < cut]
        log.info("Sweeping %s: %d combos, in-sample until %s", symbol, len(combos), cut.date())

        for f, s in combos:
            cfg = replace(base, fast=f, slow=s)
            if len(is_px) <= s + 2:
                continue
            m_is = _evaluate(is_px, cfg)
            m_full = _evaluate(px, cfg)
            rows.append({
                "symbol": symbol, "fast": f, "slow": s,
                "is_sharpe": m_is["sharpe"], "is_return_pct": m_is["total_return_pct"],
                "is_trades": m_is["num_trades"],
                "full_sharpe": m_full["sharpe"], "full_return_pct": m_full["total_return_pct"],
                "full_max_dd_pct": m_full["max_drawdown_pct"], "full_trades": m_full["num_trades"],
            })

        grid = pd.DataFrame([r for r in rows if r["symbol"] == symbol])
        key = f"is_{'sharpe' if rank_by == 'sharpe' else 'return_pct'}"
        # Require at least 2 in-sample trades so one lucky trade can't win.
        eligible = grid[grid["is_trades"] >= 2].dropna(subset=[key])
        best = eligible.sort_values([key, "is_return_pct"], ascending=False).iloc[0]
        best_cfg = replace(base, fast=int(best["fast"]), slow=int(best["slow"]))

        oos_best = _evaluate(px, best_cfg, trade_start=cut)
        oos_default = _evaluate(px, base, trade_start=cut)
        full_best = grid.sort_values("full_sharpe", ascending=False).iloc[0]
        summary["per_symbol"][symbol] = {
            "in_sample": {"start": px["date"].iloc[0].strftime("%Y-%m-%d"),
                          "end": is_px["date"].iloc[-1].strftime("%Y-%m-%d")},
            "out_of_sample": {"start": cut.strftime("%Y-%m-%d"),
                              "end": px["date"].iloc[-1].strftime("%Y-%m-%d")},
            "best_in_sample": {"fast": best_cfg.fast, "slow": best_cfg.slow,
                               "is_sharpe": best["is_sharpe"], "is_return_pct": best["is_return_pct"]},
            "oos_best_params": _slim(oos_best),
            "oos_default_params": {"fast": base.fast, "slow": base.slow, **_slim(oos_default)},
            "oos_buy_and_hold": oos_best["buy_and_hold"],
            "best_on_full_period_hindsight": {"fast": int(full_best["fast"]), "slow": int(full_best["slow"]),
                                              "sharpe": full_best["full_sharpe"],
                                              "return_pct": full_best["full_return_pct"]},
            "share_of_combos_beating_buy_and_hold_full_period_pct": None,  # filled below
        }
        bh_full = _evaluate(px, base)["buy_and_hold"]["total_return_pct"]
        summary["per_symbol"][symbol]["share_of_combos_beating_buy_and_hold_full_period_pct"] = round(
            float((grid["full_return_pct"] > bh_full).mean() * 100), 1)

    return pd.DataFrame(rows), summary


def _slim(m: dict) -> dict:
    keys = ["total_return_pct", "cagr_pct", "sharpe", "max_drawdown_pct", "num_trades", "win_rate_pct"]
    return {k: m[k] for k in keys}


def format_sweep(summary: dict) -> str:
    lines = ["", "PARAMETER SWEEP (bonus B3)  "
             f"{summary['combinations']} fast/slow combos, picked on in-sample {summary['rank_by']}, "
             f"tested out-of-sample", "-" * 96,
             f"{'Symbol':<7}{'IS pick':>9}{'IS Sharpe':>11}{'OOS ret':>10}{'OOS Shrp':>10}"
             f"{'20/50 OOS':>11}{'B&H OOS':>10}{'Hindsight best':>16}{'% grid>B&H':>12}"]
    for sym, s in summary["per_symbol"].items():
        b = s["best_in_sample"]
        h = s["best_on_full_period_hindsight"]
        pick = "%d/%d" % (b["fast"], b["slow"])
        hind = "%d/%d" % (h["fast"], h["slow"])
        oos_sharpe = s["oos_best_params"]["sharpe"]
        lines.append(
            f"{sym:<7}{pick:>9}{b['is_sharpe']:>11.2f}"
            f"{s['oos_best_params']['total_return_pct']:>9.2f}%"
            f"{(oos_sharpe if oos_sharpe is not None else float('nan')):>10.2f}"
            f"{s['oos_default_params']['total_return_pct']:>10.2f}%"
            f"{s['oos_buy_and_hold']['total_return_pct']:>9.2f}%"
            f"{hind:>16}"
            f"{s['share_of_combos_beating_buy_and_hold_full_period_pct']:>11.1f}%")
    lines.append("-" * 96)
    return "\n".join(lines)
