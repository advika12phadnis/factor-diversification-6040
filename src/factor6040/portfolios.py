"""Steps 1-4: scale factors, build the factor portfolio (FP), mix with the 60/40.

(1) scaled_i,t = f_i,t x (target_vol / sigma_i)
(2) FP_t       = rf_t + mean_i(scaled_i,t)        fully collateralized: cash + overlay
(3) P_t        = w_spx x SPX_t + w_bonds x BONDS_t + w_fp x FP_t   (monthly rebalanced)
"""
import numpy as np
import pandas as pd

from .data import FACTORS

TARGET_VOL = 0.10

# Stocks / bonds / FP. P2 and P3 keep the 60:40 ratio inside the traditional part.
WEIGHTS = {
    "P1 60/40": (0.60, 0.40, 0.00),
    "P2 +10% FP": (0.54, 0.36, 0.10),
    "P3 +20% FP": (0.48, 0.32, 0.20),
}


def scale_full_sample(factors: pd.DataFrame, target_vol: float = TARGET_VOL):
    """Scale each factor with its full-sample volatility (uses hindsight)."""
    vol = factors.std(ddof=1) * np.sqrt(12)
    leverage = target_vol / vol
    return factors * leverage, leverage


def scale_rolling(factors: pd.DataFrame, window: int = 36, target_vol: float = TARGET_VOL):
    """Scale month t with the volatility of months t-36..t-1 (no look-ahead).

    .shift(1) is the key line: the vol estimate for month t only sees the past.
    """
    trailing_vol = factors.rolling(window).std(ddof=1).shift(1) * np.sqrt(12)
    return (factors * target_vol / trailing_vol).dropna()


def factor_portfolio(scaled: pd.DataFrame, rf: pd.Series, annual_cost: float = 0.0):
    """Equal-weight average of the scaled factors, on top of T-bill collateral."""
    return rf.loc[scaled.index] + scaled.mean(axis=1) - annual_cost / 12


def mix(spx: pd.Series, bonds: pd.Series, fp: pd.Series, weights: tuple) -> pd.Series:
    w_s, w_b, w_f = weights
    idx = fp.index
    return w_s * spx.loc[idx] + w_b * bonds.loc[idx] + w_f * fp


def build_all(rets: pd.DataFrame, annual_cost: float = 0.0) -> pd.DataFrame:
    """Every series the analysis needs, in one frame."""
    scaled, _ = scale_full_sample(rets[FACTORS])
    fp = factor_portfolio(scaled, rets["RF"], annual_cost)
    out = pd.DataFrame({"S&P 500": rets["SPX"], "Bonds": rets["BONDS"], "Factor portfolio": fp})
    for name, w in WEIGHTS.items():
        out[name] = mix(rets["SPX"], rets["BONDS"], fp, w)
    return out
