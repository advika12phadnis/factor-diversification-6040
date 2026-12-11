"""Run the full analysis and write tables + charts to output/.

    python scripts/run_analysis.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from factor6040 import frontier as fr
from factor6040 import metrics as m
from factor6040 import plots
from factor6040.data import FACTORS, ROOT, load_returns
from factor6040.portfolios import (WEIGHTS, build_all, factor_portfolio, mix,
                                   scale_full_sample, scale_rolling)
from factor6040.stress import stress_table

OUT = ROOT / "output"
FIG = OUT / "figures"
pd.set_option("display.width", 160, "display.float_format", "{:.4f}".format)


def section(title):
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    rets = load_returns()
    rf, spx = rets["RF"], rets["SPX"]
    print(f"Sample: {rets.index[0]:%b %Y} to {rets.index[-1]:%b %Y} ({len(rets)} months)")

    # Steps 1-2: each factor on its own, scaled to 10% vol
    section("Steps 1-2: factors scaled to 10% volatility")
    scaled, leverage = scale_full_sample(rets[FACTORS])
    fp_excess = scaled.mean(axis=1)
    alone = pd.concat([scaled, fp_excess.rename("FP (excess)")], axis=1)
    zero = pd.Series(0.0, index=alone.index)  # factor returns are already excess
    factor_tbl = pd.DataFrame({
        "Leverage": leverage,
        "Ann. excess return": alone.mean() * 12,
        "Ann. vol": alone.std() * np.sqrt(12),
        "Sharpe": {c: m.sharpe(alone[c], zero) for c in alone},
        "Max drawdown": {c: m.max_drawdown(alone[c]) for c in alone},
        "Corr. with S&P 500": alone.corrwith(spx),
    }).loc[alone.columns]
    print(factor_tbl)
    print("\nCorrelation matrix:")
    print(pd.concat([spx.rename("S&P 500"), rets["BONDS"].rename("Bonds"), rets[FACTORS]], axis=1).corr())

    # Steps 3-5: portfolios and metrics
    section("Steps 3-5: performance, Jan 2000 to Jan 2025 (gross of costs)")
    series = build_all(rets)
    table = m.summary(series, rf, spx)
    print(table)

    # Efficient frontier, full sample
    section("Efficient frontier and out-of-sample test")
    assets = series[["S&P 500", "Bonds", "Factor portfolio"]]
    with_fp = fr.frontier(assets, rf)
    without_fp = fr.frontier(assets[["S&P 500", "Bonds"]], rf)
    mu, cov, rf_ann = fr.moments(assets, rf)
    w_full = fr.max_sharpe(mu, cov, rf_ann)
    print("Max-Sharpe mix with hindsight (stocks/bonds/FP):", np.round(w_full, 3),
          f"Sharpe {fr.port_stats(w_full, mu, cov, rf_ann)[2]:.2f}")

    # Out-of-sample: optimize on 2000-2012, hold 2013-2025
    ins, oos = assets.loc[:"2012-12"], assets.loc["2013-01":]
    mu_i, cov_i, rf_i = fr.moments(ins, rf.loc[ins.index])
    w_is = fr.max_sharpe(mu_i, cov_i, rf_i)
    print("Optimized on 2000-2012 (stocks/bonds/FP):", np.round(w_is, 3))
    oos_series = pd.DataFrame({name: series[name].loc[oos.index] for name in WEIGHTS})
    oos_series["In-sample optimum"] = oos.values @ w_is
    oos_tbl = m.summary(oos_series, rf.loc[oos.index], spx.loc[oos.index]).loc[
        ["Ann. return", "Ann. volatility", "Sharpe", "Max drawdown", "Worst month"]]
    print("\nOut of sample, Jan 2013 to Jan 2025:")
    print(oos_tbl)

    # Step 6: stress tests
    section("Step 6: stress tests (cumulative return in each window)")
    stress = stress_table(series, rets["OAT_BUND_BP"])
    print(stress.drop(columns=["Start", "End"]))
    print(f"\nP3 beats the 60/40 in {stress['P3 beats P1'].sum()} of {len(stress)} episodes")

    # Robustness A: costs on the FP sleeve (re-run the whole pipeline net of costs)
    section("Robustness A: Sharpe after an annual cost on the factor portfolio")
    cost_rows = {}
    for cost in [0.0, 0.005, 0.01, 0.02]:
        s = build_all(rets, annual_cost=cost)
        cost_rows[f"{cost:.1%}"] = {c: m.sharpe(s[c], rf) for c in
                                    ["P1 60/40", "P2 +10% FP", "P3 +20% FP", "Factor portfolio"]}
    costs = pd.DataFrame(cost_rows).T
    print(costs)

    # Robustness B: rolling 36-month vol scaling, no look-ahead
    section("Robustness B: rolling 36-month volatility scaling (no look-ahead)")
    rolled = scale_rolling(rets[FACTORS])  # first full 36-month window ends Dec 2002
    fp_roll = factor_portfolio(rolled, rf)
    idx = fp_roll.index
    comp = pd.DataFrame({
        "P1 60/40": series["P1 60/40"].loc[idx],
        "P3 (full-sample scaling)": series["P3 +20% FP"].loc[idx],
        "P3 (rolling scaling)": mix(spx, rets["BONDS"], fp_roll, WEIGHTS["P3 +20% FP"]),
    })
    rolling_tbl = m.summary(comp, rf.loc[idx], spx.loc[idx]).loc[
        ["Ann. return", "Ann. volatility", "Sharpe", "Max drawdown"]]
    print(f"Window: {idx[0]:%b %Y} to {idx[-1]:%b %Y}")
    print(rolling_tbl)

    # Save everything
    factor_tbl.to_csv(OUT / "factor_stats.csv")
    table.to_csv(OUT / "performance.csv")
    oos_tbl.to_csv(OUT / "out_of_sample.csv")
    stress.to_csv(OUT / "stress_tests.csv")
    costs.to_csv(OUT / "costs.csv")
    rolling_tbl.to_csv(OUT / "rolling_scaling.csv")
    series.to_csv(OUT / "monthly_portfolio_returns.csv")

    plots.growth_and_drawdown(series, FIG / "growth_drawdown.png")
    points = {name: (table.loc["Ann. volatility", name], table.loc["Ann. return", name])
              for name in WEIGHTS}
    plots.frontiers(with_fp, without_fp, points, FIG / "frontier.png")
    print(f"\nTables and charts saved to {OUT.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
