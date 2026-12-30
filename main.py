"""One command to run the whole pipeline: load -> clean -> strategy -> metrics -> report.

Examples:
    python main.py
    python main.py --fast 10 --slow 30 --capital 50000 --output output_10_30
    python main.py --symbols AAPL MSFT --start 2024-01-01
    python main.py --sweep                      # also run the bonus parameter sweep
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

from data_loader import load_prices
from metrics import compute_metrics, format_summary
from strategy import EXECUTION_MODES, StrategyConfig, buy_and_hold, run_backtest

log = logging.getLogger("backtest")


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SMA crossover backtester (long-only, all-in).",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--data", default="prices.csv", help="raw price CSV")
    p.add_argument("--output", default="output", help="folder for all outputs")
    p.add_argument("--fast", type=int, default=20, help="fast SMA period (days)")
    p.add_argument("--slow", type=int, default=50, help="slow SMA period (days)")
    p.add_argument("--capital", type=float, default=100_000, help="starting cash per stock (USD)")
    p.add_argument("--fee", type=float, default=0.001, help="cost per buy or sell, as a fraction (0.001 = 0.1%%)")
    p.add_argument("--risk-free", type=float, default=0.04, help="annual risk-free rate for Sharpe")
    p.add_argument("--execution", choices=EXECUTION_MODES, default="next_open",
                   help="fill at the next day's open (realistic) or the signal day's close")
    p.add_argument("--symbols", nargs="+", help="only these symbols (default: all in the file)")
    p.add_argument("--start", help="first date to use, YYYY-MM-DD (SMA warm-up starts here too)")
    p.add_argument("--end", help="last date to use, YYYY-MM-DD")
    p.add_argument("--sweep", action="store_true", help="also run the fast/slow parameter sweep (bonus B3)")
    p.add_argument("--fast-grid", default="5:50:5", help="sweep fast periods, start:stop:step or a,b,c")
    p.add_argument("--slow-grid", default="20:200:10", help="sweep slow periods, start:stop:step or a,b,c")
    p.add_argument("--split", type=float, default=0.67, help="sweep: share of dates used to pick parameters")
    p.add_argument("--quiet", action="store_true", help="less logging")
    return p.parse_args(argv)


def select(prices: pd.DataFrame, args) -> pd.DataFrame:
    if args.symbols:
        wanted = [s.upper() for s in args.symbols]
        unknown = sorted(set(wanted) - set(prices["symbol"]))
        if unknown:
            raise SystemExit(f"Unknown symbol(s) {unknown}. Available: {sorted(prices['symbol'].unique())}")
        prices = prices[prices["symbol"].isin(wanted)]
    if args.start:
        prices = prices[prices["date"] >= pd.Timestamp(args.start)]
    if args.end:
        prices = prices[prices["date"] <= pd.Timestamp(args.end)]
    if prices.empty:
        raise SystemExit("No data left after applying --symbols/--start/--end.")
    return prices


def combine_portfolio(equity: pd.DataFrame, benchmarks: dict) -> pd.DataFrame:
    """Add up the per-stock sleeves. Each symbol has a few missing days, so align on the
    union of dates and carry the last known value forward for a missing day."""
    strat = equity.pivot(index="date", columns="symbol", values="equity").sort_index().ffill()
    inmkt = equity.pivot(index="date", columns="symbol", values="in_market").sort_index()
    inmkt = inmkt.astype("float").ffill()
    bench = pd.DataFrame(benchmarks).sort_index().ffill()
    start = max(strat.apply(pd.Series.first_valid_index))  # every sleeve has started
    strat, bench, inmkt = strat.loc[start:], bench.loc[start:], inmkt.loc[start:]
    return pd.DataFrame({"date": strat.index, "equity": strat.sum(axis=1).to_numpy(),
                         "buy_and_hold": bench.sum(axis=1).to_numpy(),
                         "in_market": inmkt.mean(axis=1).to_numpy()})


def main(argv=None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.WARNING if args.quiet else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    cfg = StrategyConfig(fast=args.fast, slow=args.slow, initial_capital=args.capital,
                         fee_rate=args.fee, execution=args.execution)
    try:
        cfg.validate()
    except ValueError as e:
        raise SystemExit(f"Bad parameters: {e}")

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    # 1) Load + clean
    prices, cleaning = load_prices(args.data)
    prices = select(prices, args)
    (out / "cleaning_report.json").write_text(json.dumps(cleaning, indent=2))
    log.info("Cleaning: %d duplicates dropped, %d bad closes repaired",
             cleaning["duplicate_rows_dropped"], cleaning["bad_close_fixed"]["total"])

    # 2) Strategy, run independently per symbol
    all_trades, all_equity, benchmarks, per_symbol = [], [], {}, {}
    for sym, px in prices.groupby("symbol"):
        if len(px) <= cfg.slow + 1:
            log.warning("Skipping %s: only %d rows, need more than slow=%d", sym, len(px), cfg.slow)
            continue
        trades, equity = run_backtest(px, cfg)
        bench = buy_and_hold(px, cfg)
        equity["buy_and_hold"] = bench.to_numpy()
        # 3) Metrics
        per_symbol[sym] = compute_metrics(trades, equity, bench, cfg.initial_capital, args.risk_free)
        all_trades.append(trades)
        all_equity.append(equity)
        benchmarks[sym] = bench
        log.info("%s: %d trades, return %.2f%%", sym, len(trades), per_symbol[sym]["total_return_pct"])
    if not per_symbol:
        raise SystemExit("Nothing to backtest (not enough data for the chosen slow SMA).")

    trades = pd.concat(all_trades, ignore_index=True)
    equity = pd.concat(all_equity, ignore_index=True)
    portfolio = combine_portfolio(equity, benchmarks)
    port_bench = pd.Series(portfolio["buy_and_hold"].to_numpy(), index=pd.DatetimeIndex(portfolio["date"]))
    port_metrics = compute_metrics(trades, portfolio, port_bench,
                                   cfg.initial_capital * len(per_symbol), args.risk_free)

    # 4) Report + files
    report = {
        "config": {"fast": cfg.fast, "slow": cfg.slow, "initial_capital": cfg.initial_capital,
                   "fee_rate": cfg.fee_rate, "execution": cfg.execution, "risk_free": args.risk_free,
                   "data": args.data, "symbols": list(per_symbol)},
        "per_symbol": per_symbol,
        "portfolio": port_metrics,
        "data_cleaning": {k: v for k, v in cleaning.items() if k != "bad_close_rows"},
    }
    trades_out = trades.copy()
    for c in ["entry_date", "exit_date"]:
        trades_out[c] = trades_out[c].dt.strftime("%Y-%m-%d")
    trades_out.round({"entry_price": 4, "exit_price": 4, "pnl": 2, "return_pct": 4,
                      "entry_fee": 2, "exit_fee": 2}).to_csv(out / "trades.csv", index=False)
    equity.assign(date=equity["date"].dt.strftime("%Y-%m-%d")).round(4).to_csv(
        out / "equity_curve.csv", index=False)
    portfolio.assign(date=portfolio["date"].dt.strftime("%Y-%m-%d")).round(4).to_csv(
        out / "portfolio_equity.csv", index=False)

    summary = format_summary(report)

    if args.sweep:
        from sweep import format_sweep, parse_grid, run_sweep
        grid, sweep_summary = run_sweep(prices, cfg, parse_grid(args.fast_grid),
                                        parse_grid(args.slow_grid), split=args.split)
        grid.to_csv(out / "sweep_results.csv", index=False)
        report["sweep"] = sweep_summary
        summary += "\n" + format_sweep(sweep_summary)

    (out / "report.json").write_text(json.dumps(report, indent=2))
    (out / "summary.txt").write_text(summary + "\n")

    from plots import plot_equity
    plot_equity(equity, trades, benchmarks, portfolio, cfg, str(out / "equity_curve.png"))
    if args.sweep:
        from plots import plot_sweep
        plot_sweep(grid, sweep_summary, str(out / "sweep_heatmap.png"))

    print(summary)
    print(f"\nOutputs written to {out.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
