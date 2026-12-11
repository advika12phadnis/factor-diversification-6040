"""Mean-variance frontier (long-only) and the out-of-sample test of the max-Sharpe mix.

Solved with scipy instead of Excel Solver, so it re-runs automatically.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize


def moments(assets: pd.DataFrame, rf: pd.Series):
    mu = assets.mean().values * 12
    cov = assets.cov(ddof=1).values * 12
    return mu, cov, rf.mean() * 12


def port_stats(w, mu, cov, rf):
    ret = w @ mu
    vol = np.sqrt(w @ cov @ w)
    return ret, vol, (ret - rf) / vol


def _long_only(n):
    bounds = [(0.0, 1.0)] * n
    budget = {"type": "eq", "fun": lambda w: w.sum() - 1}
    return bounds, budget


def max_sharpe(mu, cov, rf) -> np.ndarray:
    n = len(mu)
    bounds, budget = _long_only(n)
    res = minimize(lambda w: -port_stats(w, mu, cov, rf)[2], np.full(n, 1 / n),
                   bounds=bounds, constraints=[budget], method="SLSQP")
    return res.x


def min_var_for_target(mu, cov, target) -> np.ndarray:
    n = len(mu)
    bounds, budget = _long_only(n)
    hit = {"type": "eq", "fun": lambda w: w @ mu - target}
    res = minimize(lambda w: w @ cov @ w, np.full(n, 1 / n),
                   bounds=bounds, constraints=[budget, hit], method="SLSQP", tol=1e-12)
    return res.x if res.success else None


def min_variance(cov) -> np.ndarray:
    n = cov.shape[0]
    bounds, budget = _long_only(n)
    res = minimize(lambda w: w @ cov @ w, np.full(n, 1 / n),
                   bounds=bounds, constraints=[budget], method="SLSQP", tol=1e-12)
    return res.x


def frontier(assets: pd.DataFrame, rf: pd.Series, points: int = 40) -> pd.DataFrame:
    """Efficient (upper) half only: from the minimum-variance mix up to the best asset."""
    mu, cov, rf_ann = moments(assets, rf)
    start = min_variance(cov) @ mu
    rows = []
    for target in np.linspace(start, mu.max(), points):
        w = min_var_for_target(mu, cov, target)
        if w is None:
            continue
        ret, vol, sr = port_stats(w, mu, cov, rf_ann)
        rows.append({**dict(zip(assets.columns, w)), "Return": ret, "Volatility": vol, "Sharpe": sr})
    return pd.DataFrame(rows)
