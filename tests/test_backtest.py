"""Run with:  python -m pytest -q"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_loader import load_prices  # noqa: E402
from metrics import compute_metrics, max_drawdown, trade_metrics  # noqa: E402
from strategy import StrategyConfig, add_signals, buy_and_hold, run_backtest  # noqa: E402


# ---------- data loading ----------

MESSY = """symbol,date,open,high,low,close,volume
aapl ,2024-01-02,10,11,9,10.5,"1,000"
AAPL,01/03/2024,10.5,11.5,10,11,2000
AAPL,04-01-2024,11,12,10.5,-100,3000
AAPL,2024-01-05,11,12,10.5,55,
AAPL,2024-01-08,11,12,10.5,,4000
AAPL,2024-01-08,11,12,10.5,,4000
AAPL,2024-01-09,11,12,10.5,11.2,5000
"""


def test_loader_cleans_every_issue(tmp_path):
    f = tmp_path / "messy.csv"
    f.write_text(MESSY)
    df, rep = load_prices(str(f))
    assert list(df["symbol"].unique()) == ["AAPL"]                    # stripped + upper-cased
    assert df["date"].dt.strftime("%Y-%m-%d").tolist() == [
        "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08", "2024-01-09"]
    assert rep["duplicate_rows_dropped"] == 1
    assert rep["bad_close_fixed"] == {"missing": 1, "zero_or_negative": 1,
                                      "outside_day_range_spike": 1, "total": 3}
    # Every close now sits inside its own day's range.
    assert ((df["close"] >= df["low"]) & (df["close"] <= df["high"])).all()
    # Repairs use only the past: previous close (11) clipped into the day's [10.5, 12].
    assert df["close"].tolist()[2:5] == [11.0, 11.0, 11.0]
    assert df["volume"].iloc[0] == 1000 and np.isnan(df["volume"].iloc[3])


def test_real_file_has_no_bad_rows_after_cleaning():
    df, _ = load_prices(str(ROOT / "prices.csv"))
    assert not df.duplicated(["symbol", "date"]).any()
    assert ((df["close"] > 0) & (df["close"] <= df["high"]) & (df["close"] >= df["low"])).all()
    assert df.groupby("symbol")["close"].apply(lambda s: s.pct_change().abs().max()).max() < 0.2


# ---------- strategy ----------

def _synthetic(closes, opens=None):
    n = len(closes)
    closes = np.asarray(closes, float)
    opens = closes if opens is None else np.asarray(opens, float)
    return pd.DataFrame({"symbol": "TEST", "date": pd.bdate_range("2024-01-01", periods=n),
                         "open": opens, "high": np.maximum(opens, closes) + 1,
                         "low": np.minimum(opens, closes) - 1, "close": closes, "volume": 1.0})


def test_one_cross_up_then_down_gives_one_trade_with_correct_fees():
    closes = [10] * 5 + [20] * 5 + [5] * 5
    opens = [c + 0.5 for c in closes]  # make open != close so we can see which one was used
    px = _synthetic(closes, opens)
    cfg = StrategyConfig(fast=2, slow=4, initial_capital=1000, fee_rate=0.001)
    sig = add_signals(px, 2, 4)
    up_day = int(np.flatnonzero(sig["signal"] == 1)[0])
    down_day = int(np.flatnonzero(sig["signal"] == -1)[0])

    trades, equity = run_backtest(px, cfg)
    assert len(trades) == 1
    t = trades.iloc[0]
    assert t["entry_date"] == px["date"][up_day + 1]          # filled the NEXT day...
    assert t["entry_price"] == opens[up_day + 1]               # ...at the open
    assert t["exit_date"] == px["date"][down_day + 1]
    shares = math.floor(1000 / (opens[up_day + 1] * 1.001))
    assert t["shares"] == shares
    expected = shares * opens[down_day + 1] * 0.999 - shares * opens[up_day + 1] * 1.001
    assert t["pnl"] == pytest.approx(expected)
    assert equity["equity"].iloc[-1] == pytest.approx(1000 + expected)


def test_no_buy_if_fast_already_above_slow_at_start():
    px = _synthetic(np.linspace(10, 30, 40))  # steady uptrend: fast > slow from the start
    trades, _ = run_backtest(px, StrategyConfig(fast=3, slow=6))
    assert trades.empty


def test_open_position_is_closed_on_last_day():
    px = _synthetic([10] * 6 + list(np.linspace(11, 20, 10)))
    trades, equity = run_backtest(px, StrategyConfig(fast=2, slow=5, initial_capital=1000))
    assert trades["exit_reason"].tolist() == ["end_of_data"]
    assert trades["pnl"].sum() == pytest.approx(equity["equity"].iloc[-1] - 1000)


def test_no_look_ahead():
    """Changing prices after day k must not change anything up to day k-1."""
    df, _ = load_prices(str(ROOT / "prices.csv"))
    px = df[df["symbol"] == "MSFT"].reset_index(drop=True)
    k = 400
    shocked = px.copy()
    shocked.loc[k:, ["open", "high", "low", "close"]] *= 0.5
    cfg = StrategyConfig()
    _, e1 = run_backtest(px, cfg)
    _, e2 = run_backtest(shocked, cfg)
    pd.testing.assert_series_equal(e1["equity"].iloc[:k], e2["equity"].iloc[:k])


def test_pnl_ties_out_on_real_data():
    df, _ = load_prices(str(ROOT / "prices.csv"))
    for sym, px in df.groupby("symbol"):
        trades, equity = run_backtest(px, StrategyConfig())
        assert trades["pnl"].sum() == pytest.approx(equity["equity"].iloc[-1] - 100_000, abs=1e-6)
        assert (equity["cash"] >= -1e-9).all()  # never borrowed money


@pytest.mark.parametrize("fast,slow", [(50, 20), (20, 20), (0, 10)])
def test_bad_parameters_rejected(fast, slow):
    with pytest.raises(ValueError):
        StrategyConfig(fast=fast, slow=slow).validate()


# ---------- metrics ----------

def test_max_drawdown_dates():
    idx = pd.bdate_range("2024-01-01", periods=6)
    eq = pd.Series([100, 120, 90, 60, 130, 125], index=idx, dtype=float)
    dd = max_drawdown(eq)
    assert dd["max_drawdown_pct"] == pytest.approx(-50.0)
    assert dd["peak_date"] == "2024-01-02" and dd["trough_date"] == "2024-01-04"
    assert dd["recovery_date"] == "2024-01-05"


def test_trade_metrics_handle_no_losses():
    t = pd.DataFrame({"pnl": [10.0, 5.0], "return_pct": [1.0, 0.5], "holding_days": [3, 4]})
    m = trade_metrics(t)
    assert m["win_rate_pct"] == 100 and m["profit_factor"] is None and m["avg_loss_pct"] is None


def test_sharpe_matches_hand_calculation():
    px = _synthetic(20 + 3 * np.sin(np.arange(120) / 8) + np.arange(120) * 0.02)
    cfg = StrategyConfig(fast=3, slow=8, initial_capital=10_000)
    trades, equity = run_backtest(px, cfg)
    assert len(trades) >= 2
    m = compute_metrics(trades, equity, buy_and_hold(px, cfg), cfg.initial_capital)
    r = equity["equity"].pct_change().dropna()
    rf = 1.04 ** (1 / 252) - 1
    assert m["sharpe"] == pytest.approx(round((r - rf).mean() / r.std() * math.sqrt(252), 2))
