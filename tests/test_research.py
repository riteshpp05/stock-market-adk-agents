"""Offline tests for the historical validation engine. No live feeds or provider calls."""
import numpy as np
import pandas as pd
import pytest

from stock_agent.research.history import training_set
from stock_agent.research.replay import mark, orders, stats
from stock_agent.tools.prediction import _strategy_evaluator


def candles(n=20):
    return pd.DataFrame(dict(Open=100., High=101., Low=99., Close=100., Volume=1000.),
                        index=pd.bdate_range("2023-01-02", periods=n))


def run(d, policy="All", signals=None):
    if signals is None:
        signals = [dict(idx=0, probability=.58, stop=95, target=110)]
    return orders(d, signals, policy, d.index[1], d.index[-1], np.full(len(d), False))


def test_maturity_purge_and_no_overlapping_setup_labels():
    events = [dict(idx=i, exit_idx=j) for i, j in
              [(129, 133), (130, 136), (136, 139), (137, 142), (148, 160), (149, 151)]]
    chosen = training_set(events, 0, 160)
    assert [r["idx"] for r in chosen] == [130,137]
    assert training_set(events, 20, 160) == []


def test_indicators_and_setups_do_not_change_with_future_data():
    df = candles(300)
    price = np.linspace(70, 105, len(df)) + np.sin(np.arange(len(df))/3)
    df["Open"] = df["Close"] = price
    df["High"] = price+2
    df["Low"] = price-2
    prefix = df.iloc[:250].copy()
    df.iloc[250:, :4] *= 4
    expected = _strategy_evaluator(prefix, "AAPL", prefix)(249)
    actual = _strategy_evaluator(df, "AAPL", df)(249)
    assert actual == expected


@pytest.mark.parametrize("opening", [95, 94, 110, 120])
def test_open_beyond_barriers_cancels_entry(opening):
    df = candles()
    df.loc[df.index[1],"Open"] = opening
    trades, counts = run(df)
    assert not trades and counts["gap_cancelled"] == 1


def test_first_bar_tie_and_next_open_fill():
    df = candles()
    df.loc[df.index[1], ["Open","Low","High"]] = [102, 94, 111]
    entries, _ = run(df)
    eq, trades, _ = mark(df, entries, df.index[1], df.index[-1], 5)
    assert trades[0]["exit"] == "SL" and trades[0]["a"] == trades[0]["b"] == 1
    assert eq.iloc[-1] == pytest.approx((95*.9995)/(102*1.0005))


def test_independent_portfolios_and_horizon():
    df = candles()
    rows = [dict(idx=i, probability=p, stop=95, target=110) for i,p in [(0,None),(1,.57),(2,.58)]]
    entries, counts = run(df, "ML58", rows)
    assert counts["abstained"] == 2
    assert (entries[0]["a"], entries[0]["b"], entries[0]["exit"]) == (3,14,"TIMEOUT")
    all_entries, counts = run(df, "All", rows)
    assert counts["busy"] == 2 and all_entries[0]["a"] == 1
    assert run(df.iloc[:8])[0][0]["exit"] == "END"


def test_exit_gap_realized_and_daily_drawdown():
    df = candles()
    df.loc[df.index[2],"Open"] = 85
    entries, _ = run(df)
    assert entries[0]["exit_price"] == pytest.approx(85)
    df = candles()
    df.loc[df.index[2], ["Low","Close"]] = [96,96]
    df.loc[df.index[4],"High"] = 111
    eq, trades, exposure = mark(df, run(df)[0], df.index[1], df.index[-1], 0)
    stats_ = stats(eq, trades, exposure)
    assert stats_["total"] == pytest.approx(.10)
    assert stats_["drawdown"] == pytest.approx(-.04)
    assert stats_["tp_rate"] == 1


def test_old_policy_cannot_capture_signal_day_return():
    df = candles(5)
    df.loc[df.index[2],"Open"] = 102
    df.loc[df.index[3],"Open"] = 98
    signal = [False, True, False, False, False]
    entries, _ = orders(df, [], "SMA_RSI", df.index[1], df.index[-1], signal)
    eq, _, _ = mark(df, entries, df.index[1], df.index[-1], 0)
    assert eq.iloc[0] == 1 and eq.iloc[-1] == pytest.approx(98/102)
