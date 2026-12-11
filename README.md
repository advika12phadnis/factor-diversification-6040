# Can Factors Fix the 60/40?

**Do long-short factor strategies diversify a stock-bond portfolio?** A backtest of value, momentum, quality and low-risk premia in equities and government bonds, added to a 60/40 portfolio from January 2000 to January 2025.

*Advika Phadnis. Python version of a graduate course project (Advanced Portfolio Management, NYU Stern MSQF), originally built in Excel.*

![Growth and drawdown](output/figures/growth_drawdown.png)

## Key findings

| | 60/40 | 60/40 + 10% factors | 60/40 + 20% factors | Factor portfolio |
|---|---:|---:|---:|---:|
| Annual return | 6.7% | 6.5% | 6.3% | 4.5% |
| Annual volatility | 9.5% | 8.4% | 7.3% | 4.5% |
| **Sharpe ratio** | **0.51** | 0.56 | **0.61** | 0.61 |
| Sortino ratio | 0.75 | 0.82 | 0.90 | 1.02 |
| Max drawdown | -32.4% | -29.1% | -25.6% | -8.8% |
| CVaR 95% (monthly) | -5.9% | -5.2% | -4.5% | -2.5% |
| Beta to S&P 500 | 0.61 | 0.54 | 0.46 | -0.13 |

- **Factors diversify most when stocks and bonds fall together.** In 2022 (Jan–Oct) the factor portfolio gained 9.5% while the 60/40 lost 16.7%.
- **The 20% allocation beats the 60/40 in 6 of 8 crises.** It lags in the 2009 momentum crash and in the June 2024 French snap election.
- **Simple beats optimized.** A max-Sharpe mix estimated on 2000–2012 put 59% in bonds and earned a 0.46 Sharpe from 2013 to 2025. Over the same years the fixed 20% allocation earned 0.91 and the 60/40 earned 0.84.
- **The result survives costs and look-ahead checks.** With a 1% annual cost on the factor sleeve, the Sharpe ratio is 0.58 (0.56 at 2%). Scaling with trailing 36-month volatility instead of full-sample volatility gives 0.81, against 0.72 for the 60/40 over 2003–2025.

![Efficient frontier](output/figures/frontier.png)

## Method

1. **Equalize risk.** Scale each AQR factor to 10% annualized volatility: `scaled = factor × 0.10 / σ`. Bond factors need about 4x leverage, equity factors 0.55x–0.98x.
2. **Build the factor portfolio (FP).** Take the equal-weight average of the six scaled factors and add the T-bill rate, so FP is a fully collateralized, investable sleeve.
3. **Mix with the 60/40,** rebalanced monthly: P1 = 60/40/0, P2 = 54/36/10, P3 = 48/32/20 (stocks/bonds/FP). P2 and P3 keep the 60:40 ratio within the traditional part.
4. **Measure** return, volatility, Sharpe, Sortino, max drawdown, worst month, 95% CVaR and beta.
5. **Frontier and out-of-sample test.** Trace the long-only mean-variance frontier with and without FP, then estimate the max-Sharpe mix on 2000–2012 and hold it over 2013–2025.
6. **Stress tests and robustness.** Run eight crisis windows, costs from 0.5% to 2% a year on FP, and a rolling 36-month volatility scaling with no look-ahead.

## Data

Monthly, January 2000 to January 2025 (301 months). The window ends there because AQR stops updating its bond factors in January 2025.

| Series | Source |
|---|---|
| Value and momentum (US equities, ~10 government bond markets), Quality Minus Junk, Betting Against Beta | [AQR Data Library](https://www.aqr.com/Insights/Datasets) |
| S&P 500 (SPY), US aggregate bonds (VBMFX), adjusted prices | Yahoo Finance |
| 3-month T-bill (TB3MS), French and German 10-year yields | [FRED](https://fred.stlouisfed.org/) |

The raw monthly file is `data/raw/monthly_data.csv`.

## Project layout

```
src/factor6040/
  data.py         load raw data, prices -> returns
  portfolios.py   vol scaling (full-sample and rolling), factor portfolio, 60/40 mixes
  metrics.py      Sharpe, Sortino, drawdown, CVaR, beta
  frontier.py     long-only mean-variance frontier and max-Sharpe optimizer (scipy)
  stress.py       crisis windows
  plots.py        charts
scripts/run_analysis.py   runs everything, writes output/
tests/                    checks the Python results match the original workbook
```

## Run it

```bash
pip install -r requirements.txt
python scripts/run_analysis.py   # prints all tables, saves CSVs and charts to output/
pytest -q                        # 10 tests reproducing the original results
```

## Roadmap

- [ ] Robust allocation: inverse-vol, risk parity, hierarchical risk parity, Ledoit-Wolf shrinkage, walk-forward re-estimation
- [ ] Statistical tests: bootstrap Sharpe confidence intervals, Sharpe-difference test, spanning regression, deflated Sharpe ratio
- [ ] Regime analysis: when does the factor portfolio help? (stock-bond correlation and inflation regimes)
- [ ] Build the bond factors from raw yields instead of using AQR's series
- [ ] New sleeves: commodity momentum and carry, and S&P put-selling with a VIX term-structure filter

## References

Asness, Frazzini and Pedersen (2019), *Quality Minus Junk*. Asness, Moskowitz and Pedersen (2013), *Value and Momentum Everywhere*. Daniel and Moskowitz (2016), *Momentum Crashes*. Frazzini and Pedersen (2014), *Betting Against Beta*.
