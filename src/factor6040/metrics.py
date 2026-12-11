"""Performance and risk measures on monthly returns.

Conventions (same as the report):
  annual mean = monthly mean x 12, annual vol = monthly st.dev x sqrt(12)
  Sharpe  = (mean(r) - mean(rf)) x 12 / annual vol
  Sortino = same numerator / annualized downside deviation of (r - rf)
  CVaR 95% = average of months at or below the 5th percentile
"""
import numpy as np
import pandas as pd


def ann_return(r: pd.Series) -> float:
    return r.mean() * 12


def ann_vol(r: pd.Series) -> float:
    return r.std(ddof=1) * np.sqrt(12)  # ddof=1 matches Excel STDEV


def sharpe(r: pd.Series, rf: pd.Series) -> float:
    return (r.mean() - rf.mean()) * 12 / ann_vol(r)


def sortino(r: pd.Series, rf: pd.Series) -> float:
    excess = r - rf
    downside = np.sqrt((excess.clip(upper=0) ** 2).mean()) * np.sqrt(12)
    return (r.mean() - rf.mean()) * 12 / downside


def wealth(r: pd.Series, start: float = 100.0) -> pd.Series:
    return start * (1 + r).cumprod()


def drawdown(r: pd.Series) -> pd.Series:
    w = wealth(r)
    return w / w.cummax() - 1


def max_drawdown(r: pd.Series) -> float:
    return drawdown(r).min()


def cvar(r: pd.Series, level: float = 0.05) -> float:
    # Excel PERCENTILE uses linear interpolation, same as pandas' default.
    cutoff = r.quantile(level)
    return r[r <= cutoff].mean()


def beta(r: pd.Series, market: pd.Series) -> float:
    return np.cov(r, market, ddof=1)[0, 1] / market.var(ddof=1)


def summary(rets: pd.DataFrame, rf: pd.Series, market: pd.Series) -> pd.DataFrame:
    """One column per series, one row per metric (the report's Table 2)."""
    rows = {}
    for name, r in rets.items():
        rows[name] = {
            "Ann. return": ann_return(r),
            "Ann. volatility": ann_vol(r),
            "Sharpe": sharpe(r, rf),
            "Sortino": sortino(r, rf),
            "Max drawdown": max_drawdown(r),
            "Worst month": r.min(),
            "CVaR 95% (monthly)": cvar(r),
            "Corr. with S&P 500": r.corr(market),
            "Beta to S&P 500": beta(r, market),
        }
    return pd.DataFrame(rows)


def cumulative(r: pd.Series) -> float:
    """Compounded return over a window."""
    return (1 + r).prod() - 1
