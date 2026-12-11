"""Load the raw monthly data and turn prices into returns.

Raw file: data/raw/monthly_data.csv (one row per month, month-start dates).
  SPY, VBMFX      adjusted prices (Yahoo Finance)  -> simple monthly returns
  TB3MS           3-month T-bill yield in % p.a.   -> monthly rate = TB3MS / 100 / 12
  OAT10Y, BUND10Y French and German 10y yields (%) -> OAT-Bund spread in bp
  VAL_US ... BAB_US  AQR long-short factor returns (already excess returns)
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_FILE = ROOT / "data" / "raw" / "monthly_data.csv"

FACTORS = ["VAL_US", "MOM_US", "VAL_FI", "MOM_FI", "QMJ_US", "BAB_US"]

# Common window: AQR stops updating the bond factors in Jan 2025.
START, END = "2000-01-01", "2025-01-01"


def load_raw(path: Path = RAW_FILE) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["Date"], index_col="Date")
    return df.sort_index()


def build_returns(raw: pd.DataFrame) -> pd.DataFrame:
    """Monthly returns for every series (same as the workbook's Returns sheet)."""
    out = pd.DataFrame(index=raw.index)
    out["SPX"] = raw["SPY"].pct_change()          # P_t / P_{t-1} - 1
    out["BONDS"] = raw["VBMFX"].pct_change()
    out["RF"] = raw["TB3MS"] / 100 / 12           # annual % -> monthly decimal
    for f in FACTORS:
        out[f] = raw[f]
    out["OAT_BUND_BP"] = (raw["OAT10Y"] - raw["BUND10Y"]) * 100
    return out


def load_returns(start: str = START, end: str = END) -> pd.DataFrame:
    """Returns over the common window (301 months, no gaps)."""
    rets = build_returns(load_raw()).loc[start:end]
    assert rets[["SPX", "BONDS", "RF"] + FACTORS].notna().all().all(), "gap in data"
    return rets
