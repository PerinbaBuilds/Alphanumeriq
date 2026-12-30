"""SMA crossover strategy for one stock: long-only, all-in / all-out, with trading costs.

Rules (from the brief):
  * BUY  when the fast SMA crosses above the slow SMA.
  * SELL (go to cash) when the fast SMA crosses below the slow SMA.
  * Use all available cash on a buy, whole shares only, no shorting, no leverage.
  * 0.1% cost on every buy and every sell.

Timing (the main design choice): the crossover is only known once today's close is in,
so by default the order fills at the NEXT day's open ("next_open"). Filling at the same
close that created the signal ("close") is available as an option, but it is slightly
optimistic because you can't compute a closing SMA and trade at that same close.

A position still open on the last day is sold at the last close (with the fee) so that
every dollar of P&L shows up in the trade log. Those trades are tagged
exit_reason = "end_of_data".
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

EXECUTION_MODES = ("next_open", "close")

TRADE_COLUMNS = ["symbol", "entry_date", "entry_price", "exit_date", "exit_price", "shares",
                 "pnl", "return_pct", "entry_fee", "exit_fee", "holding_days", "exit_reason"]


@dataclass(frozen=True)
class StrategyConfig:
    fast: int = 20
    slow: int = 50
    initial_capital: float = 100_000.0
    fee_rate: float = 0.001           # 0.1% per side
    execution: str = "next_open"      # or "close"

    def validate(self) -> None:
        if not (isinstance(self.fast, int) and isinstance(self.slow, int)):
            raise ValueError("fast and slow must be whole numbers of days")
        if self.fast < 1 or self.slow < 2 or self.fast >= self.slow:
            raise ValueError(f"need 1 <= fast < slow, got fast={self.fast}, slow={self.slow}")
        if self.initial_capital <= 0:
            raise ValueError("initial_capital must be positive")
        if not 0 <= self.fee_rate < 0.1:
            raise ValueError("fee_rate looks wrong (expected e.g. 0.001 for 0.1%)")
        if self.execution not in EXECUTION_MODES:
            raise ValueError(f"execution must be one of {EXECUTION_MODES}")


def add_signals(prices: pd.DataFrame, fast: int, slow: int) -> pd.DataFrame:
    """Add fast_sma, slow_sma and signal (+1 = cross up, -1 = cross down, 0 = none).

    A cross needs both SMAs on the previous day too, so no signal fires until
    slow + 1 rows of history exist. If fast is already above slow when the SMAs
    first exist, that is NOT a buy; we wait for an actual crossover.
    """
    out = prices.sort_values("date").reset_index(drop=True).copy()
    out["fast_sma"] = out["close"].rolling(fast, min_periods=fast).mean()
    out["slow_sma"] = out["close"].rolling(slow, min_periods=slow).mean()
    above = out["fast_sma"] > out["slow_sma"]
    below = out["fast_sma"] < out["slow_sma"]
    prev_above = above.shift(1, fill_value=False)
    prev_below = below.shift(1, fill_value=False)
    valid = out["slow_sma"].notna() & out["slow_sma"].shift(1).notna()
    cross_up = valid & above & ~prev_above
    cross_down = valid & below & ~prev_below
    out["signal"] = np.select([cross_up, cross_down], [1, -1], default=0)
    return out


def run_backtest(prices: pd.DataFrame, cfg: StrategyConfig,
                 trade_start: pd.Timestamp | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Backtest one symbol.

    prices: clean rows for ONE symbol (symbol, date, open, high, low, close, ...).
    trade_start: optional. SMAs use all history, but trading and the equity curve
        start on this date (used for the out-of-sample test in --sweep).

    Returns (trades, equity):
      trades: one row per round trip, columns TRADE_COLUMNS.
      equity: one row per day: date, symbol, close, fast_sma, slow_sma, signal,
              shares, cash, equity, in_market.
    """
    cfg.validate()
    symbols = prices["symbol"].unique()
    if len(symbols) != 1:
        raise ValueError("run_backtest expects exactly one symbol")
    symbol = symbols[0]

    df = add_signals(prices, cfg.fast, cfg.slow)
    if trade_start is not None:
        df = df[df["date"] >= pd.Timestamp(trade_start)].reset_index(drop=True)
    if df.empty:
        raise ValueError(f"no price rows for {symbol} in the requested window")

    dates = df["date"].to_numpy()
    opens = df["open"].to_numpy(float)
    closes = df["close"].to_numpy(float)
    signals = df["signal"].to_numpy(int)
    n = len(df)

    cash = float(cfg.initial_capital)
    shares = 0
    open_trade: dict | None = None
    trades: list[dict] = []
    shares_eod = np.zeros(n, dtype=np.int64)
    cash_eod = np.zeros(n)
    equity_eod = np.zeros(n)

    def buy(i: int, price: float) -> None:
        nonlocal cash, shares, open_trade
        qty = math.floor(cash / (price * (1 + cfg.fee_rate)))
        if qty <= 0:
            return
        cost = qty * price
        fee = cost * cfg.fee_rate
        cash -= cost + fee
        shares = qty
        open_trade = {"entry_i": i, "entry_price": price, "shares": qty, "entry_fee": fee}

    def sell(i: int, price: float, reason: str) -> None:
        nonlocal cash, shares, open_trade
        proceeds = shares * price
        fee = proceeds * cfg.fee_rate
        cash += proceeds - fee
        t = open_trade
        invested = t["shares"] * t["entry_price"] + t["entry_fee"]
        pnl = (proceeds - fee) - invested
        trades.append({
            "symbol": symbol,
            "entry_date": pd.Timestamp(dates[t["entry_i"]]),
            "entry_price": t["entry_price"],
            "exit_date": pd.Timestamp(dates[i]),
            "exit_price": price,
            "shares": t["shares"],
            "pnl": pnl,
            "return_pct": pnl / invested * 100,
            "entry_fee": t["entry_fee"],
            "exit_fee": fee,
            "holding_days": int((dates[i] - dates[t["entry_i"]]) / np.timedelta64(1, "D")),
            "exit_reason": reason,
        })
        shares = 0
        open_trade = None

    for i in range(n):
        # 1) Fill yesterday's signal at today's open.
        if cfg.execution == "next_open" and i > 0:
            s = signals[i - 1]
            if s == 1 and shares == 0:
                buy(i, opens[i])
            elif s == -1 and shares > 0:
                sell(i, opens[i], "signal")
        # 2) Or fill today's signal at today's close.
        if cfg.execution == "close":
            s = signals[i]
            if s == 1 and shares == 0:
                buy(i, closes[i])
            elif s == -1 and shares > 0:
                sell(i, closes[i], "signal")
        # 3) Last day: liquidate so every trade is closed and counted.
        if i == n - 1 and shares > 0:
            sell(i, closes[i], "end_of_data")
        shares_eod[i] = shares
        cash_eod[i] = cash
        equity_eod[i] = cash + shares * closes[i]

    equity = pd.DataFrame({
        "date": df["date"],
        "symbol": symbol,
        "close": closes,
        "fast_sma": df["fast_sma"],
        "slow_sma": df["slow_sma"],
        "signal": signals,
        "shares": shares_eod,
        "cash": cash_eod,
        "equity": equity_eod,
    })
    # in_market = held shares at the close (the final liquidation day counts as held).
    held = pd.Series(shares_eod > 0)
    if trades and trades[-1]["exit_reason"] == "end_of_data":
        held.iloc[-1] = True
    equity["in_market"] = held.to_numpy()

    trades_df = pd.DataFrame(trades, columns=TRADE_COLUMNS)
    return trades_df, equity


def buy_and_hold(prices: pd.DataFrame, cfg: StrategyConfig,
                 trade_start: pd.Timestamp | None = None) -> pd.Series:
    """Benchmark: buy on day one with all cash, sell on the last day, same fees.

    Uses the same fill rule as the strategy (first open for next_open, first close
    for close) so the comparison is like-for-like. Returns daily equity by date.
    """
    df = prices.sort_values("date")
    if trade_start is not None:
        df = df[df["date"] >= pd.Timestamp(trade_start)]
    closes = df["close"].to_numpy(float)
    entry = df["open"].iloc[0] if cfg.execution == "next_open" else closes[0]
    qty = math.floor(cfg.initial_capital / (entry * (1 + cfg.fee_rate)))
    cash = cfg.initial_capital - qty * entry * (1 + cfg.fee_rate)
    equity = cash + qty * closes
    equity[-1] = cash + qty * closes[-1] * (1 - cfg.fee_rate)  # pay the exit fee
    return pd.Series(equity, index=pd.DatetimeIndex(df["date"]), name="buy_and_hold")
