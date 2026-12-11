"""Check the Python pipeline reproduces the numbers in the original Excel workbook.

    pytest -q
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from factor6040 import frontier as fr
from factor6040 import metrics as m
from factor6040.data import FACTORS, load_returns
from factor6040.portfolios import WEIGHTS, build_all, factor_portfolio, mix, scale_rolling


@pytest.fixture(scope="module")
def data():
    rets = load_returns()
    return rets, build_all(rets)


def test_sample_length(data):
    rets, _ = data
    assert len(rets) == 301


@pytest.mark.parametrize("name, expected", [
    ("P1 60/40", 0.5118), ("P2 +10% FP", 0.5556), ("P3 +20% FP", 0.6110),
    ("Factor portfolio", 0.6066), ("S&P 500", 0.4455),
])
def test_sharpe(data, name, expected):
    rets, s = data
    assert m.sharpe(s[name], rets["RF"]) == pytest.approx(expected, abs=1e-4)


def test_risk_numbers(data):
    _, s = data
    assert m.ann_vol(s["P1 60/40"]) == pytest.approx(0.0953, abs=1e-4)
    assert m.ann_vol(s["P3 +20% FP"]) == pytest.approx(0.0727, abs=1e-4)
    assert m.max_drawdown(s["P1 60/40"]) == pytest.approx(-0.3240, abs=1e-4)
    assert m.max_drawdown(s["P3 +20% FP"]) == pytest.approx(-0.2559, abs=1e-4)
    assert m.cvar(s["P3 +20% FP"]) == pytest.approx(-0.0449, abs=1e-4)


def test_2022(data):
    _, s = data
    window = s.loc["2022-01":"2022-10"]
    assert m.cumulative(window["Factor portfolio"]) == pytest.approx(0.0950, abs=1e-4)
    assert m.cumulative(window["P1 60/40"]) == pytest.approx(-0.1668, abs=1e-4)


def test_out_of_sample(data):
    rets, s = data
    assets = s[["S&P 500", "Bonds", "Factor portfolio"]]
    ins, oos = assets.loc[:"2012-12"], assets.loc["2013-01":]
    w = fr.max_sharpe(*fr.moments(ins, rets["RF"].loc[ins.index]))
    np.testing.assert_allclose(w, [0.07, 0.59, 0.34], atol=0.01)
    rf_oos = rets["RF"].loc[oos.index]
    assert m.sharpe(oos @ w, rf_oos) == pytest.approx(0.46, abs=0.01)
    assert m.sharpe(s["P3 +20% FP"].loc[oos.index], rf_oos) == pytest.approx(0.905, abs=1e-3)


def test_rolling_scaling_has_no_lookahead(data):
    rets, _ = data
    rolled = scale_rolling(rets[FACTORS])
    assert rolled.index[0].strftime("%Y-%m") == "2003-01"
    p3 = mix(rets["SPX"], rets["BONDS"], factor_portfolio(rolled, rets["RF"]), WEIGHTS["P3 +20% FP"])
    assert m.sharpe(p3, rets["RF"].loc[p3.index]) == pytest.approx(0.8112, abs=1e-4)
