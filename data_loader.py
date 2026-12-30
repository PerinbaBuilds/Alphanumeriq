"""Load the raw broker CSV and return a clean, analysis-ready DataFrame.

Problems found in the raw prices.csv (see README for the full write-up):
  1. Three date formats mixed together: YYYY-MM-DD, MM/DD/YYYY and DD-MM-YYYY.
  2. Rows are shuffled (not in date order).
  3. Duplicate rows for the same symbol + date (mostly exact copies).
  4. Bad close prices: blank, 0, -100 (a sentinel value) and ~5x "fat-finger" spikes.
     Every bad close sits outside that day's own [low, high] range, which is how we catch them.
  5. Volume stored as text with thousands separators ("1,462,465") or left blank.

Each fix is counted and returned in a cleaning report so nothing happens silently.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

REQUIRED_COLUMNS = ["symbol", "date", "open", "high", "low", "close", "volume"]
PRICE_COLUMNS = ["open", "high", "low", "close"]

# (regex the raw string must fully match, strptime format). Each pattern is unambiguous
# because the separator tells us the layout: '-' with a 4-digit year first is ISO,
# '/' is US month-first, '-' with the year last is day-first. We checked this against the
# data: every slash date with a part > 12 has it in the 2nd slot (day), and every
# dash-year-last date with a part > 12 has it in the 1st slot (day).
DATE_FORMATS = [
    (r"\d{4}-\d{2}-\d{2}", "%Y-%m-%d"),
    (r"\d{1,2}/\d{1,2}/\d{4}", "%m/%d/%Y"),
    (r"\d{1,2}-\d{1,2}-\d{4}", "%d-%m-%Y"),
]


@dataclass
class CleaningReport:
    raw_rows: int = 0
    clean_rows: int = 0
    date_formats: dict = field(default_factory=dict)
    unparseable_dates_dropped: int = 0
    invalid_open_high_low_dropped: int = 0
    duplicate_rows_dropped: int = 0
    conflicting_duplicates_resolved: int = 0
    bad_close_fixed: dict = field(default_factory=dict)
    bad_close_rows: list = field(default_factory=list)
    volume_with_commas: int = 0
    volume_missing: int = 0
    rows_per_symbol: dict = field(default_factory=dict)
    date_range: dict = field(default_factory=dict)
    missing_weekdays_per_symbol: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def _parse_dates(raw: pd.Series, report: CleaningReport) -> pd.Series:
    raw = raw.astype("string").str.strip()
    parsed = pd.Series(pd.NaT, index=raw.index, dtype="datetime64[ns]")
    for pattern, fmt in DATE_FORMATS:
        mask = raw.str.fullmatch(pattern).fillna(False).astype(bool)
        parsed.loc[mask] = pd.to_datetime(raw[mask], format=fmt, errors="coerce")
        report.date_formats[fmt] = int(mask.sum())
    return parsed


def _to_number(raw: pd.Series) -> pd.Series:
    """Text -> float. Handles '1,234,567', blanks and stray whitespace."""
    cleaned = raw.astype("string").str.replace(",", "", regex=False).str.strip()
    return pd.to_numeric(cleaned, errors="coerce").astype("float64")


def _repair_close(df: pd.DataFrame, report: CleaningReport) -> pd.DataFrame:
    """Replace bad closes without looking into the future.

    A close is bad if it is missing, <= 0, or outside the same day's [low, high].
    Open/high/low on those rows are fine, so we keep the row (dropping it would shift
    every moving-average window) and set close = previous day's close, clipped into
    today's [low, high]. That only uses information available at today's close, so it
    cannot leak future prices into the signal. Interpolation would peek at tomorrow.
    """
    close = df["close"]
    missing = close.isna()
    non_positive = close.notna() & (close <= 0)
    outside_range = close.notna() & (close > 0) & ((close > df["high"]) | (close < df["low"]))
    bad = missing | non_positive | outside_range

    report.bad_close_fixed = {
        "missing": int(missing.sum()),
        "zero_or_negative": int(non_positive.sum()),
        "outside_day_range_spike": int(outside_range.sum()),
        "total": int(bad.sum()),
    }
    report.bad_close_rows = [
        {"symbol": r.symbol, "date": r.date.strftime("%Y-%m-%d"),
         "raw_close": None if pd.isna(r.close) else float(r.close)}
        for r in df.loc[bad, ["symbol", "date", "close"]].itertuples()
    ]

    df = df.copy()
    # df is sorted by (symbol, date). Walk forward in order so that two bad days in a
    # row chain off the already-repaired previous close.
    close_col = df.columns.get_loc("close")
    for pos in np.flatnonzero(bad.to_numpy()):
        row = df.iloc[pos]
        same_symbol_before = pos > 0 and df["symbol"].iat[pos - 1] == row["symbol"]
        prev = df.iat[pos - 1, close_col] if same_symbol_before else np.nan
        if pd.isna(prev):  # first row of a symbol: use the middle of the day's range
            prev = (row["high"] + row["low"]) / 2
        df.iat[pos, close_col] = float(np.clip(prev, row["low"], row["high"]))
    return df


def load_prices(path: str = "prices.csv") -> tuple[pd.DataFrame, dict]:
    """Read the raw CSV and return (clean DataFrame, cleaning report dict).

    Clean frame: one row per (symbol, date), sorted, columns
    symbol, date (datetime64), open, high, low, close (float), volume (float, may be NaN).
    """
    report = CleaningReport()
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    raw.columns = [c.strip().lower() for c in raw.columns]
    missing_cols = set(REQUIRED_COLUMNS) - set(raw.columns)
    if missing_cols:
        raise ValueError(f"{path} is missing columns: {sorted(missing_cols)}")
    report.raw_rows = len(raw)

    df = pd.DataFrame({"symbol": raw["symbol"].astype("string").str.strip().str.upper()})
    df["date"] = _parse_dates(raw["date"], report)
    for col in PRICE_COLUMNS:
        df[col] = _to_number(raw[col])
    vol_text = raw["volume"].astype("string").str.strip()
    report.volume_with_commas = int(vol_text.str.contains(",", regex=False).sum())
    df["volume"] = _to_number(raw["volume"])

    # Unparseable dates / empty symbols can't be placed on a timeline -> drop.
    bad_key = df["date"].isna() | df["symbol"].isna() | (df["symbol"] == "")
    report.unparseable_dates_dropped = int(bad_key.sum())
    df = df[~bad_key]

    # Open/high/low must be positive and consistent; close is repaired later.
    ohl = df[["open", "high", "low"]]
    bad_ohl = ohl.isna().any(axis=1) | (ohl <= 0).any(axis=1) | (df["high"] < df["low"])
    report.invalid_open_high_low_dropped = int(bad_ohl.sum())
    df = df[~bad_ohl]

    # Duplicates: keep the most complete copy of each (symbol, date).
    before = len(df)
    dup_groups = df[df.duplicated(["symbol", "date"], keep=False)]
    report.conflicting_duplicates_resolved = int(
        (dup_groups.groupby(["symbol", "date"]).nunique(dropna=False) > 1).any(axis=1).sum()
    )
    df = (df.assign(_filled=df.notna().sum(axis=1))
            .sort_values(["symbol", "date", "_filled"], ascending=[True, True, False])
            .drop_duplicates(["symbol", "date"], keep="first")
            .drop(columns="_filled")
            .reset_index(drop=True))
    report.duplicate_rows_dropped = before - len(df)

    df = _repair_close(df, report)

    report.volume_missing = int(df["volume"].isna().sum())  # not used by the strategy; left as NaN
    report.clean_rows = len(df)
    report.rows_per_symbol = df["symbol"].value_counts().sort_index().to_dict()
    report.date_range = {"start": df["date"].min().strftime("%Y-%m-%d"),
                         "end": df["date"].max().strftime("%Y-%m-%d")}
    for sym, g in df.groupby("symbol"):
        weekdays = pd.bdate_range(g["date"].min(), g["date"].max())
        report.missing_weekdays_per_symbol[sym] = int(len(weekdays.difference(g["date"])))

    log.info("Loaded %d raw rows -> %d clean rows", report.raw_rows, report.clean_rows)
    return df, report.to_dict()


if __name__ == "__main__":
    import json
    import sys

    frame, rep = load_prices(sys.argv[1] if len(sys.argv) > 1 else "prices.csv")
    print(frame.head())
    rep.pop("bad_close_rows")
    print(json.dumps(rep, indent=2))
