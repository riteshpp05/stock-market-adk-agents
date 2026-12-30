"""Independently reconcile the v0.3.2 ledger and rerun v0.3.1 controls."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .candidates import OUT, PREVIOUS, inputs
from .experiments import RULES, SCENARIOS
from .history import SYMBOLS
from .replay import POLICIES, WINDOWS, cost_bps, mark, old_signal, orders, stats


def audit_control(ticker, df, control):
    """Compare all archived v0.3.1 policies without overwriting any reference artifacts."""
    signals = pd.read_csv(PREVIOUS/f"{ticker}_signals.csv").to_dict("records")
    old = old_signal(df)
    for window, (start, end) in WINDOWS.items():
        for policy in POLICIES:
            entries, _ = orders(df, signals, policy, start, end, old)
            for scenario in SCENARIOS:
                base = control.loc[ticker,window,scenario,policy]
                metric = stats(*mark(df,entries,start,end,cost_bps(ticker,scenario)))
                for key in ["trades","total","exposure","drawdown","profit_factor","expectancy"]:
                    np.testing.assert_allclose(metric[key] if metric[key] is not None else np.nan,
                                               base[key], rtol=1e-9, atol=1e-12, equal_nan=True)


def audit_trade(t, data, atr, policy, fee):
    a, b = int(t.a), int(t.b)
    assert t.entry_date == str(data.index[a].date()) and t.exit_date == str(data.index[b].date())
    assert t.signal == str(data.index[a-1].date()) and a == t.idx+1
    assert 1 <= b-a+1 <= policy.horizon
    assert abs(t.entry_price/t.reference-1) <= .02+1e-12
    np.testing.assert_allclose(data.Open.iloc[a], t.entry_price)
    paid = t.entry_price*(1+fee)
    expected_rr = (t.target*(1-fee)-paid)/(paid-t.stop*(1-fee))
    assert t.stop < t.entry_price < t.target and expected_rr >= 1.5-1e-12
    np.testing.assert_allclose(t.fill_rr, expected_rr)
    last = min(a+policy.horizon, len(data))
    bars = data.iloc[a:last]
    # Recreate every active stop via a vector of lagged running maxima.
    stops = np.full(len(bars),t.stop)
    if policy.trail and len(bars)>1:
        candidates = bars.High.cummax() - 3*atr.iloc[a:last]
        stops[1:] = np.maximum(t.stop, candidates.cummax().iloc[:-1].to_numpy())
    hits = (bars.Low.to_numpy() <= stops)
    if not policy.trail:
        hits |= bars.High.to_numpy() >= t.target
    k = int(hits.argmax()) if hits.any() else len(bars)-1
    assert a+k == b
    np.testing.assert_allclose(stops[k], t.final_stop)
    if not hits.any():
        reason = "TIMEOUT" if k+1==policy.horizon else "END"
        price = bars.Close.iloc[k]
    elif not policy.trail and (bars.Open.iloc[k]>=t.target or bars.Low.iloc[k]>stops[k]):
        price, reason = t.target, "TP"
    else:
        price = min(stops[k],bars.Open.iloc[k])
        reason = "TRAIL" if stops[k]>t.stop else "SL"
    assert reason == t.exit
    np.testing.assert_allclose(price, t.exit_price)
    np.testing.assert_allclose(price*(1-fee)/paid-1, t.net, atol=1e-11)


def check():
    if not __debug__:
        raise RuntimeError("Verification requires Python assertions.")
    key = ["ticker","window","scenario","policy"]
    control = pd.read_csv(PREVIOUS/"comparison.csv").set_index(key)
    summary = pd.read_csv(OUT/"comparison.csv").set_index(key)
    expected = pd.MultiIndex.from_product([SYMBOLS, WINDOWS, SCENARIOS, RULES], names=key)
    assert summary.sort_index().index.equals(expected.sort_values())
    assert (summary[["trades","busy","rejected","unscored","low_rr","gap","barrier"]].sum(axis=1)
            == summary.signals).all()
    assert (summary[["tp","sl","timeout","end","trailing_exits"]].sum(axis=1)==summary.trades).all()
    assert np.isfinite(summary[["total","drawdown","exposure"]]).all().all()
    trades = pd.read_csv(OUT/"trades.csv")
    actions = pd.read_csv(OUT/"openings.csv")
    curves = pd.read_csv(OUT/"equity.csv",index_col="Date")
    for ticker in SYMBOLS:
        df, _, _, _ = inputs(ticker)
        audit_control(ticker,df,control)
        previous = df.Close.shift()
        tr = pd.concat([df.High-df.Low,(df.High-previous).abs(),(df.Low-previous).abs()],axis=1).max(axis=1)
        atr = tr.ewm(alpha=1/14,adjust=False).mean()
        fee = cost_bps(ticker,"local")/10000
        for policy, rule in RULES.items():
            book = trades[(trades.ticker==ticker)&(trades.policy==policy)]
            log = actions[(actions.ticker==ticker)&(actions.policy==policy)]
            row = summary.loc[ticker,"full","local",policy]
            assert len(log)==row.signals and len(book)==row.trades
            assert log.loc[log.status=="FILLED","signal"].tolist()==book.signal.tolist()
            nav = curves[ticker+"_"+policy].dropna()
            assert len(nav)==row.sessions
            prev,capital = -1,1.
            for t in book.itertuples():
                assert t.a>prev
                audit_trade(t,df,atr,rule,fee)
                capital *= 1+t.net
                prev = t.b
                np.testing.assert_allclose(nav.loc[t.exit_date],capital)
            np.testing.assert_allclose(capital-1,row.total,atol=1e-10)
            np.testing.assert_allclose((nav/nav.cummax().clip(lower=1)-1).min(),row.drawdown,atol=1e-10)
    print(f"Verified {len(control)} archived controls, {len(summary)} summaries, "
          f"{len(trades)} trades and {len(actions)} opening decisions.")


if __name__ == "__main__":
    check()
