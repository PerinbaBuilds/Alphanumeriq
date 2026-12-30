# SMA Crossover Backtest

Did a 20/50-day moving-average crossover make money on AAPL, GOOGL and MSFT over Jan 2023 to Nov 2025?

**Short answer: no.** It lost 5.3% on the combined $300k, and no stock beat cash by a meaningful margin on a risk-adjusted basis (the best Sharpe ratio was GOOGL's 0.02, against a 4% risk-free rate). It did lose less than buy-and-hold, mainly because it was out of the market during two big sell-offs.

---

## 1. Setup

- Python 3.10 or newer (tested on 3.13, with pandas 2.2 and 3.0)

```bash
git clone https://github.com/PerinbaBuilds/Alphanumeriq.git
cd Alphanumeriq
python -m pip install -r requirements.txt
```

## 2. How to run

One command runs the whole pipeline (load, clean, backtest, metrics, report, charts):

```bash
python main.py --sweep     # everything, including the parameter sweep (bonus)
python main.py             # main backtest only, faster
```

Both write to `output/`. Running without `--sweep` rewrites `summary.txt` and `report.json` without the sweep results.

### View the charts

The charts are created automatically on every run. To open them on Windows (PowerShell):

```powershell
start output\equity_curve.png     # prices, trades, equity and drawdown
start output\sweep_heatmap.png    # parameter sweep (made by --sweep)
```

On macOS use `open output/equity_curve.png`; on Linux use `xdg-open output/equity_curve.png`.

### View the results

```powershell
cat output\summary.txt            # results table
start output\trades.csv           # every trade, opens in Excel
```

### Try different settings

`--output` saves to a separate folder, so the original results stay untouched.

```bash
python main.py --fast 10 --slow 30 --output runs/sma_10_30             # different SMA periods
python main.py --fee 0 --output runs/no_fees                           # no trading costs
python main.py --capital 50000 --fee 0.0005 --output runs/50k          # $50k per stock, 0.05% per side
python main.py --symbols AAPL --output runs/aapl                       # one stock
python main.py --symbols AAPL MSFT --start 2024-01-01 --output runs/2024   # subset of stocks / dates
python main.py --execution close --output runs/close_fill              # fill at the signal day's close
```

Each run makes its own chart, for example:

```powershell
start runs\sma_10_30\equity_curve.png
```

### Main options

```bash
python main.py --help       # the full list
```

| Option | Meaning | Default |
|---|---|---|
| `--fast` / `--slow` | SMA periods in days | 20 / 50 |
| `--capital` | Starting cash per stock | 100000 |
| `--fee` | Cost per buy or sell (0.001 = 0.1%) | 0.001 |
| `--symbols` | Stocks to include | all |
| `--start` / `--end` | Date range, YYYY-MM-DD | full file |
| `--execution` | `next_open` or `close` | next_open |
| `--risk-free` | Annual risk-free rate for Sharpe | 0.04 |
| `--sweep` | Also run the parameter sweep | off |
| `--output` | Folder for results | output |

### Run the tests

```bash
python -m pytest -q        # 13 tests
```

## 3. Project structure

| File | What it does |
|---|---|
| `main.py` | Command-line entry point. Runs every step and writes all outputs |
| `data_loader.py` | `load_prices()` reads the raw CSV and returns a clean DataFrame plus a log of every fix |
| `strategy.py` | `run_backtest()` runs the SMA crossover for one stock and returns the trade log and the daily equity curve. Also holds the buy-and-hold benchmark |
| `metrics.py` | Computes return, CAGR, Sharpe, drawdown, trade stats and the benchmark comparison. Also prints the terminal table |
| `sweep.py` | Bonus B3: fast/slow grid search with an out-of-sample check |
| `plots.py` | Draws `equity_curve.png` and `sweep_heatmap.png` |
| `tests/test_backtest.py` | Unit tests: cleaning, fill timing, fees, no look-ahead, P&L tie-out, metrics |
| `prices.csv` | The raw input data, unchanged |

**Outputs (`output/`):**

| File | Contents |
|---|---|
| `trades.csv` | One row per round trip. Has the 8 required columns, plus fees, holding days and exit reason |
| `equity_curve.csv` | Daily close, SMAs, signal, shares, cash, equity and buy-and-hold equity for each stock |
| `equity_curve.png` | Price with SMAs and trades; strategy vs buy-and-hold equity; portfolio drawdown |
| `report.json` | All metrics for each stock and the portfolio, plus the settings used and the cleaning summary |
| `summary.txt` | The same table that prints to the terminal |
| `cleaning_report.json` | Counts of every data fix, and every repaired row with its original value |
| `portfolio_equity.csv` | The three stocks added together, day by day |
| `sweep_results.csv`, `sweep_heatmap.png` | Results for every parameter combination (bonus) |

## 4. Data cleaning decisions

The raw file had 2,271 rows; 2,226 were left after cleaning. Every fix is counted in `output/cleaning_report.json`.

- **Three date formats were mixed together:** `2023-10-10`, `12/13/2023` (US, month first) and `12-10-2023` (day first). Each is parsed by its own pattern. I checked that this reading is right: every slash date with a part above 12 has it in the day slot, and so does every dash date.
- **45 duplicate rows were removed.** 44 were the same data, three of them with the date written in a different format. One MSFT pair differed only by a blank volume, so I kept the complete row. The rows were also shuffled, so they are now sorted by stock and date.
- **54 bad closing prices were repaired:** 28 blank, 5 zero, 6 at a `-100` placeholder, and 15 "fat-finger" spikes about 5× the real price. All 54 fall outside that day's own low–high range, which is how they're caught. Open, high and low on those rows were fine, so I kept each row and set the close to the previous day's close, kept inside that day's low–high range. That uses no future data; interpolating would. Dropping the rows would shift every moving-average window.
- **Volume:** 84 values had thousands separators (`"1,462,465"`) and were converted to numbers. 53 were blank and stay blank, because the strategy doesn't use volume.
- **Not changed:** each stock is missing 6–10 weekdays. I left these gaps alone rather than invent prices. After cleaning, the largest daily move is 6.5% (it was +400% before).

## 5. Results summary

Default settings: SMA 20/50, $100k per stock, 0.1% per side, fills at the next day's open. Period: 3 Jan 2023 to 17 Nov 2025 (2.9 years).

| | AAPL | GOOGL | MSFT | Portfolio |
|---|---:|---:|---:|---:|
| Total return | -28.00% | +5.65% | +6.58% | **-5.26%** |
| CAGR | -10.81% | +1.93% | +2.24% | -1.86% |
| Sharpe (rf 4%) | -0.84 | 0.02 | -0.02 | -0.46 |
| Max drawdown | -32.9% | -30.1% | -26.9% | -17.7% |
| Drawdown dates (peak → low) | Jun 24 → Jul 25 | May 23 → Dec 23 | Dec 24 → Jun 25 | Dec 24 → Oct 25 |
| Trades / win rate | 6 / 17% | 8 / 75% | 7 / 57% | 21 / 52% |
| Avg win / avg loss | +8.3% / -7.8% | +4.3% / -9.0% | +5.3% / -4.5% | +5.0% / -7.1% |
| Profit factor | 0.21 | 1.30 | 1.43 | 0.77 |
| **Buy & hold return** | -30.46% | +15.19% | -26.64% | -13.97% |

- **Did it make money?** No. It lost $15.8k on $300k. Two of the three stocks made a small profit, but they earned less than the 4% risk-free rate. AAPL lost 28%.
- **Would I trade it for real? No.** It lost less than buy-and-hold (-5% vs -14%), but only because it sat in cash during MSFT's 2023 slide. On GOOGL, the one stock that rose, it captured only a third of the gain. The results are based on just 21 trades, and they swing a lot with small changes:
  - GOOGL makes +5.7% when orders fill at the next day's open, but +16.9% when they fill at the signal day's close.
  - With 10/30 periods the portfolio loses 16%; with 50/200 it loses 7%.
- **Tuning the periods doesn't fix it.** In the sweep below, the best periods found on 2023–24 data lost money on all three stocks in 2025.
- **Caveat:** these prices don't match real market history (e.g. AAPL around $110 in late 2025, and trading on 25 Dec). Treat the results as a test of the method on this dataset, not as a claim about the real stocks.

## How the backtest works (assumptions)

- **No look-ahead:** the crossover is only known at the close, so the order fills at the **next day's open**. You can switch to same-day close fills with `--execution close`; that is slightly optimistic. A test checks this: changing future prices never changes past equity.
- **Buy** means the fast SMA closed above the slow SMA after being at or below it the day before. If fast is already above slow when the SMAs first exist, we wait for a real crossover.
- All cash is used on a buy, in whole shares, including the 0.1% fee. Leftover cash earns 0%. No shorting and no leverage.
- A position still open on the last day is sold at the last close, with the fee, and marked `exit_reason = end_of_data`. This means trade P&L adds up exactly to the final equity (a test checks this).
- **Buy-and-hold** uses the same fill rule and the same fees on both sides, so the comparison is fair.
- **Sharpe** = (mean daily return − daily 4% risk-free) / standard deviation of daily returns × √252. **CAGR** uses calendar years (365.25 days). **Win** means P&L > 0 after fees.
- **Portfolio** = the three $100k accounts added together.
- I checked every headline number against a separate implementation, written from scratch. They match to the cent.

## Bonus B3: parameter sweep (`--sweep`)

- 174 fast/slow pairs: fast 5–50, slow 20–200 (change them with `--fast-grid` / `--slow-grid`).
- Picking the best pair on the same data you report on is curve-fitting, so the sweep works in two stages:
  - The best pair is picked on the **first 67% of dates** (Jan 2023 to early Dec 2024), ranked by Sharpe, with at least 2 trades required.
  - That pair is then tested on the **last 33%**, which it never saw.

| | AAPL | GOOGL | MSFT |
|---|---:|---:|---:|
| Best pair on 2023–24 | 25/50 | 10/20 | 15/50 |
| Its return on unseen 2025 data | -11.9% | -21.0% | -11.5% |
| Default 20/50 on the same period | -18.2% | -0.5% | -7.0% |
| Buy & hold on the same period | -36.8% | -6.0% | -11.2% |

- **Takeaway:** the "best" pairs lost money on unseen data, and did worse than the default on GOOGL and MSFT. The heatmap shows no consistent region of good settings across the three stocks. This is more evidence that there's no reliable edge here.

## With more time I would

- Test on real, adjusted prices over a longer history, with more stocks (bonus B1, yfinance).
- Let idle cash earn the risk-free rate, and model slippage on top of fees.
- Use a rolling walk-forward test (repeated re-tuning) instead of a single split, and add a trend-filter strategy to compare against (bonus B2).
