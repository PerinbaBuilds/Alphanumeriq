"""Performance metrics from a trade log and an equity curve.

Conventions (so anyone can reproduce the numbers):
  * Returns are daily, from the end-of-day equity curve.
  * Sharpe = mean(daily return - daily risk-free) / std(daily return) * sqrt(252),
    with daily risk-free = (1 + 4%)^(1/252) - 1 and sample std (ddof=1).
    Idle cash in the backtest earns 0%, so days in cash count against Sharpe.
  * CAGR uses calendar time: years = (last date - first date) / 365.25.
  * Max drawdown = worst fall from a running peak, reported with its peak date,
    trough date and recovery date (None if it never got back to the peak).
  * A trade is a "win" if its P&L after both fees is > 0.
  * Profit factor = gross profit / gross loss; None when there are no losing trades.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def _round(x, nd=2):
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return None
    return round(float(x), nd)


def sharpe_ratio(equity: pd.Series, risk_free: float = 0.04,
                 periods: int = TRADING_DAYS) -> float | None:
    rets = equity.pct_change().dropna()
    if len(rets) < 2 or rets.std(ddof=1) == 0:
        return None
    rf_daily = (1 + risk_free) ** (1 / periods) - 1
    return float((rets - rf_daily).mean() / rets.std(ddof=1) * math.sqrt(periods))


def max_drawdown(equity: pd.Series) -> dict:
    peak = equity.cummax()
    dd = equity / peak - 1
    trough_date = dd.idxmin()
    mdd = float(dd.min())
    if mdd == 0:
        return {"max_drawdown_pct": 0.0, "peak_date": None, "trough_date": None,
                "recovery_date": None, "drawdown_days": 0}
    peak_date = equity.loc[:trough_date].idxmax()
    after = equity.loc[trough_date:]
    recovered = after[after >= equity.loc[peak_date]]
    recovery_date = recovered.index[0] if len(recovered) else None
    end = recovery_date if recovery_date is not None else equity.index[-1]
    return {
        "max_drawdown_pct": mdd * 100,
        "peak_date": peak_date.strftime("%Y-%m-%d"),
        "trough_date": trough_date.strftime("%Y-%m-%d"),
        "recovery_date": recovery_date.strftime("%Y-%m-%d") if recovery_date is not None else None,
        "drawdown_days": int((end - peak_date).days),  # calendar days, peak to recovery (or end)
    }


def equity_metrics(equity: pd.Series, risk_free: float = 0.04) -> dict:
    """Return-based metrics that only need the daily equity curve."""
    start_val, end_val = float(equity.iloc[0]), float(equity.iloc[-1])
    # Use the capital that was put in on day 0, not day-0 equity (which already
    # includes the entry fee for buy-and-hold).
    years = (equity.index[-1] - equity.index[0]).days / 365.25
    return {"start_value": start_val, "end_value": end_val, "years": years,
            "sharpe": sharpe_ratio(equity, risk_free),
            "annual_volatility_pct": float(equity.pct_change().std(ddof=1) * math.sqrt(TRADING_DAYS) * 100),
            **max_drawdown(equity)}


def growth(initial_capital: float, end_value: float, years: float) -> tuple[float, float | None]:
    total = end_value / initial_capital - 1
    cagr = (end_value / initial_capital) ** (1 / years) - 1 if years > 0 and end_value > 0 else None
    return total * 100, (cagr * 100 if cagr is not None else None)


def trade_metrics(trades: pd.DataFrame) -> dict:
    n = len(trades)
    if n == 0:
        return {"num_trades": 0, "win_rate_pct": None, "avg_win_pct": None, "avg_loss_pct": None,
                "win_loss_ratio": None, "profit_factor": None, "gross_profit": 0.0,
                "gross_loss": 0.0, "best_trade_pct": None, "worst_trade_pct": None,
                "avg_holding_days": None}
    wins = trades[trades["pnl"] > 0]
    losses = trades[trades["pnl"] <= 0]
    gross_profit = float(wins["pnl"].sum())
    gross_loss = float(-losses["pnl"].sum())
    avg_win = float(wins["return_pct"].mean()) if len(wins) else None
    avg_loss = float(losses["return_pct"].mean()) if len(losses) else None
    return {
        "num_trades": n,
        "win_rate_pct": len(wins) / n * 100,
        "avg_win_pct": avg_win,
        "avg_loss_pct": avg_loss,
        "win_loss_ratio": abs(avg_win / avg_loss) if avg_win is not None and avg_loss else None,
        "profit_factor": gross_profit / gross_loss if gross_loss > 0 else None,
        "gross_profit": gross_profit,
        "gross_loss": gross_loss,
        "best_trade_pct": float(trades["return_pct"].max()),
        "worst_trade_pct": float(trades["return_pct"].min()),
        "avg_holding_days": float(trades["holding_days"].mean()),
    }


def compute_metrics(trades: pd.DataFrame, equity: pd.DataFrame, benchmark: pd.Series,
                    initial_capital: float, risk_free: float = 0.04) -> dict:
    """All metrics for one symbol (or the combined portfolio).

    equity: DataFrame with 'date', 'equity' and optionally 'in_market'.
    benchmark: buy-and-hold equity Series indexed by date over the same period.
    """
    eq = pd.Series(equity["equity"].to_numpy(float), index=pd.DatetimeIndex(equity["date"]))
    strat = equity_metrics(eq, risk_free)
    total, cagr = growth(initial_capital, strat["end_value"], strat["years"])
    bench = equity_metrics(benchmark, risk_free)
    b_total, b_cagr = growth(initial_capital, bench["end_value"], bench["years"])
    tm = trade_metrics(trades)

    exposure = float(equity["in_market"].mean() * 100) if "in_market" in equity else None
    r = _round
    return {
        "period": {"start": eq.index[0].strftime("%Y-%m-%d"), "end": eq.index[-1].strftime("%Y-%m-%d"),
                   "trading_days": len(eq), "years": r(strat["years"], 3)},
        "initial_capital": r(initial_capital),
        "final_equity": r(strat["end_value"]),
        "net_pnl": r(strat["end_value"] - initial_capital),
        "total_return_pct": r(total),
        "cagr_pct": r(cagr),
        "sharpe": r(strat["sharpe"]),
        "annual_volatility_pct": r(strat["annual_volatility_pct"]),
        "max_drawdown_pct": r(strat["max_drawdown_pct"]),
        "max_drawdown_peak_date": strat["peak_date"],
        "max_drawdown_trough_date": strat["trough_date"],
        "max_drawdown_recovery_date": strat["recovery_date"],
        "max_drawdown_days": strat["drawdown_days"],
        "time_in_market_pct": r(exposure),
        "num_trades": tm["num_trades"],
        "win_rate_pct": r(tm["win_rate_pct"]),
        "avg_win_pct": r(tm["avg_win_pct"]),
        "avg_loss_pct": r(tm["avg_loss_pct"]),
        "win_loss_size_ratio": r(tm["win_loss_ratio"]),
        "profit_factor": r(tm["profit_factor"]),
        "gross_profit": r(tm["gross_profit"]),
        "gross_loss": r(tm["gross_loss"]),
        "best_trade_pct": r(tm["best_trade_pct"]),
        "worst_trade_pct": r(tm["worst_trade_pct"]),
        "avg_holding_days": r(tm["avg_holding_days"], 1),
        "buy_and_hold": {
            "final_equity": r(bench["end_value"]),
            "total_return_pct": r(b_total),
            "cagr_pct": r(b_cagr),
            "sharpe": r(bench["sharpe"]),
            "max_drawdown_pct": r(bench["max_drawdown_pct"]),
        },
        "excess_return_vs_buy_and_hold_pct": r(total - b_total),
        "beat_buy_and_hold": bool(total > b_total),
    }


def _fmt(v, suffix="", nd=2):
    if v is None:
        return "n/a"
    return f"{v:,.{nd}f}{suffix}"


def format_summary(report: dict) -> str:
    """Plain-text table for the terminal (and summary.txt)."""
    cfg = report["config"]
    cols = list(report["per_symbol"].keys()) + ["PORTFOLIO"]
    data = {**report["per_symbol"], "PORTFOLIO": report["portfolio"]}

    rows = [
        ("Final equity ($)", lambda m: _fmt(m["final_equity"])),
        ("Net P&L ($)", lambda m: _fmt(m["net_pnl"])),
        ("Total return", lambda m: _fmt(m["total_return_pct"], "%")),
        ("CAGR", lambda m: _fmt(m["cagr_pct"], "%")),
        ("Sharpe (rf 4%)", lambda m: _fmt(m["sharpe"])),
        ("Max drawdown", lambda m: _fmt(m["max_drawdown_pct"], "%")),
        ("  DD peak -> trough", lambda m: f"{m['max_drawdown_peak_date']}..{m['max_drawdown_trough_date']}"
         if m["max_drawdown_peak_date"] else "n/a"),
        ("  DD recovered on", lambda m: m["max_drawdown_recovery_date"] or "not yet"),
        ("Time in market", lambda m: _fmt(m["time_in_market_pct"], "%")),
        ("Trades", lambda m: str(m["num_trades"])),
        ("Win rate", lambda m: _fmt(m["win_rate_pct"], "%")),
        ("Avg win / avg loss", lambda m: f"{_fmt(m['avg_win_pct'], '%')} / {_fmt(m['avg_loss_pct'], '%')}"),
        ("Profit factor", lambda m: _fmt(m["profit_factor"])),
        ("Buy & hold return", lambda m: _fmt(m["buy_and_hold"]["total_return_pct"], "%")),
        ("Buy & hold Sharpe", lambda m: _fmt(m["buy_and_hold"]["sharpe"])),
        ("Buy & hold max DD", lambda m: _fmt(m["buy_and_hold"]["max_drawdown_pct"], "%")),
        ("Strategy - B&H", lambda m: _fmt(m["excess_return_vs_buy_and_hold_pct"], " pp")),
    ]
    label_w = max(len(r[0]) for r in rows) + 2
    table = [[fn(data[c]) for c in cols] for _, fn in rows]
    col_w = [max(len(c), *(len(t[j]) for t in table)) + 2 for j, c in enumerate(cols)]

    period = report["portfolio"]["period"]
    lines = [
        "=" * (label_w + sum(col_w)),
        f"SMA CROSSOVER BACKTEST  fast={cfg['fast']}  slow={cfg['slow']}  "
        f"capital=${cfg['initial_capital']:,.0f}/stock  fee={cfg['fee_rate']*100:.2f}%/side  "
        f"fills={cfg['execution']}",
        f"Period {period['start']} -> {period['end']} ({period['years']} yrs)",
        "=" * (label_w + sum(col_w)),
        "".ljust(label_w) + "".join(c.rjust(w) for c, w in zip(cols, col_w)),
        "-" * (label_w + sum(col_w)),
    ]
    for (label, _), vals in zip(rows, table):
        lines.append(label.ljust(label_w) + "".join(v.rjust(w) for v, w in zip(vals, col_w)))
    lines.append("=" * (label_w + sum(col_w)))
    lines.append("PORTFOLIO = the three $%s sleeves added together (no rebalancing)."
                 % f"{cfg['initial_capital']:,.0f}")
    return "\n".join(lines)
