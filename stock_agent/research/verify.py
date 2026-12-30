"""Independent checks against exported ledgers and original v0.2 P&L conventions."""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from ..tools.market_data import compute_indicator_frame
from .history import END, HORIZON, OUT, RAW, START, SYMBOLS, prices
from .replay import POLICIES, cost_bps


def check_barriers(df, t):
    # Independent, chronological replay of each position until its first exit.
    a = df.index.get_loc(t.entry_date)
    assert df.index[a - 1] == pd.Timestamp(t.signal)
    assert t.stop < t.entry_price < t.target
    if pd.notna(t.last_train_exit):
        assert t.last_train_exit < t.signal
    bars = df.iloc[a:a + HORIZON]
    for bar in bars.itertuples():
        if bar.Open <= t.stop:
            expected = "SL", bar.Open
        elif bar.Open >= t.target:
            expected = "TP", t.target
        elif bar.Low <= t.stop:
            expected = "SL", t.stop
        elif bar.High >= t.target:
            expected = "TP", t.target
        else:
            continue
        break
    else:
        expected = ("TIMEOUT" if len(bars) == HORIZON else "END"), bars.Close.iloc[-1]
    assert (str(bar.Index.date()), expected[0]) == (t.exit_date, t.exit)
    np.testing.assert_allclose(expected[1], t.exit_price)


def legacy(df):
    """9e14e3c SMA rule and original close-to-close 10 bp per turnover convention."""
    ind = compute_indicator_frame(df)
    pos = ((ind.sma_20 > ind.sma_50) & (ind.rsi_14 < 70)).astype(int).shift(1).fillna(0)
    ret = df.Close.pct_change()
    strategy = (pos * ret - pos.diff().abs() * .001).loc[START:END]
    return {"legacy_sma": (1+strategy).prod()-1, "legacy_hold": (1+ret.loc[START:END]).prod()-1}


def verify():
    if not __debug__:
        raise RuntimeError("Run validation without Python optimization")
    audit = json.loads((OUT/"sources.json").read_text())
    for symbol, info in audit.items():
        assert hashlib.sha256((RAW/f"{symbol}.csv").read_bytes()).hexdigest() == info["sha256"]
    ledger = pd.read_csv(OUT/"trades.csv")
    eq = pd.read_csv(OUT/"equity.csv", parse_dates=["Date"], index_col="Date")
    summary = pd.read_csv(OUT/"scorecard.csv")
    legacy_rows = []
    for ticker in SYMBOLS:
        df, _ = prices(ticker)
        legacy_rows.append({"ticker":ticker, **legacy(df)})
        ind = compute_indicator_frame(df)
        desired = (ind.sma_20 > ind.sma_50) & (ind.rsi_14 < 70)
        for policy in POLICIES:
            trades = ledger[(ledger.ticker == ticker) & (ledger.policy == policy)]
            row = summary[(summary.ticker == ticker) & (summary.policy == policy)].iloc[0]
            path = eq[ticker+"_"+policy].dropna()
            assert len(trades) == row.trades and path.index.equals(df.loc[START:END].index)
            fee = cost_bps(ticker, "local") / 10000
            cash, previous = 1., ""
            for trade in trades.itertuples():
                assert trade.entry_date > previous
                previous = trade.exit_date
                np.testing.assert_allclose(df.loc[trade.entry_date, "Open"], trade.entry_price)
                if policy == "SMA_RSI":
                    a, b = df.index.get_loc(trade.entry_date), df.index.get_loc(trade.exit_date)
                    assert desired.iloc[a-1:b-1].all()
                    if trade.exit == "RULE":
                        assert not desired.iloc[b-1]
                        np.testing.assert_allclose(df.Open.iloc[b], trade.exit_price)
                elif policy != "Hold":
                    check_barriers(df, trade)
                    if POLICIES[policy]:
                        assert trade.probability >= POLICIES[policy]
                cash *= (1-fee) * trade.exit_price / ((1+fee)*trade.entry_price)
                np.testing.assert_allclose(path.loc[trade.exit_date], cash)
            np.testing.assert_allclose(cash, row.total + 1)
            if policy == "Hold":
                expected = df.loc[END,"Close"]/df.loc[START,"Open"]*(1-fee)/(1+fee)
                np.testing.assert_allclose(cash, expected)
            drawdown = (path/path.cummax().clip(lower=1) - 1).min()
            np.testing.assert_allclose(drawdown, row.drawdown)
    pd.DataFrame(legacy_rows).to_csv(OUT/"legacy.csv", index=False)
    print(f"Verified {len(ledger)} trades across {len(summary)} full-period books and six raw files.")


if __name__ == "__main__":
    verify()
