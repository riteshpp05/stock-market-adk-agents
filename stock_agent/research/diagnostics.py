"""Matched forecasts, trade attribution and uncertainty. Fractions unless noted otherwise."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .history import OUT, SYMBOLS
from .replay import wilson


def logloss(y, p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -(y * np.log(p) + (1-y) * np.log1p(-p)).mean()


def metrics(d):
    y = (d.exit == "TP").astype(int)
    low, high = wilson(y.sum(), len(y))
    v = dict(n=len(d), tp=int(y.sum()), sl=int((d.exit=="SL").sum()),
             timeout=int((d.exit=="TIMEOUT").sum()), tp_rate=y.mean(), tp_low=low, tp_high=high,
             profitable=(d.net>0).mean(), expectancy=d.net.mean(), below_rr=int((d.fill_rr<1.5).sum()))
    scored = d.probability.notna()
    y = y[scored]
    p, base = d.probability[scored], d.base_rate[scored]
    if len(y):
        v.update(scored=len(y), mean_probability=p.mean(), scored_tp=y.mean(), base_probability=base.mean(),
                 brier=((y-p)**2).mean(), base_brier=((y-base)**2).mean(),
                 log_loss=logloss(y, p), base_log_loss=logloss(y, base))
    return v


def uncertainty(d):
    """Paired calendar-quarter cluster bootstrap preserves within-quarter co-movement."""
    scored = d[d.probability.notna()]
    q = pd.to_datetime(scored.entry_date).dt.to_period("Q")
    y = (scored.exit == "TP").astype(float)
    loss_gap = (y-scored.probability)**2 - (y-scored.base_rate)**2
    by_q = loss_gap.groupby(q).agg(["sum","size"]).to_numpy()
    rng = np.random.default_rng(310)
    sums = by_q[rng.integers(0, len(by_q), (5000, len(by_q)))].sum(axis=1)
    lo, hi = np.quantile(sums[:,0]/sums[:,1], [.025, .975])
    return dict(quarters=len(by_q), brier_gap=loss_gap.mean(), bootstrap_lo=lo, bootstrap_hi=hi)


def analyze(summary, ledger):
    ledger = ledger.copy()
    ledger["market"] = np.where(ledger.ticker.str.endswith(".NS"), "India", "US")
    rows, bins = [], []
    for policy in ("All", "ML58", "ML62"):
        d = ledger[(ledger.policy == policy) & (ledger.full_horizon == True)]
        rows.append(dict(policy=policy, group="overall", key="all", **metrics(d)))
        for group in ("market", "ticker", "strategy", "regime", "ticker/strategy"):
            for key, data in d.groupby(group.split("/")):
                rows.append(dict(policy=policy, group=group, key="/".join(key), **metrics(data)))
    matched = ledger[(ledger.policy == "All") & (ledger.full_horizon == True)].copy()
    # The all-signals book supplies a single non-overlapping opportunity set. A separate
    # live-style policy that ignores rejected signals can trade on later nearby dates.
    for cutoff in (0.58, 0.62):
        group = np.select([matched.probability.isna(), matched.probability >= cutoff],
                          ["unscored", "accepted"], default="rejected")
        for key, data in matched.groupby(group):
            rows.append(dict(policy="All", group=f"matched_{cutoff}", key=key, **metrics(data)))
    for lo in (0, .2, .4, .6, .8):
        hi = round(lo+.2, 1)
        d = matched[matched.probability.between(lo, hi, inclusive="both" if hi == 1 else "left")]
        if len(d):
            bins.append(dict(bin_low=lo, bin_high=hi, **metrics(d)))
    pd.DataFrame(bins).to_csv(OUT/"calibration.csv", index=False)
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT/"attribution.csv", index=False)
    gaps = [dict(key="all", **uncertainty(matched))]
    for ticker in SYMBOLS:
        d = matched[matched.ticker == ticker]
        if d.probability.notna().any():
            gaps.append(dict(key=ticker, **uncertainty(d)))
    pd.DataFrame(gaps).to_csv(OUT/"uncertainty.csv", index=False)
    full = summary.query('scenario=="local" and window=="full"').copy()
    hold = full[full.policy=="Hold"].set_index("ticker")
    old = full[full.policy=="SMA_RSI"].set_index("ticker")
    full["vs_hold"] = full.total - full.ticker.map(hold.total)
    full["vs_old"] = full.total - full.ticker.map(old.total)
    # Diagnostic only. Uses realized exposure, unavailable at the start of the test.
    full["static_hold"] = full.exposure * full.ticker.map(hold.total)
    full["vs_static_hold"] = full.total - full.static_hold
    daily = pd.read_csv(OUT/"equity.csv", index_col="Date")
    weighted_dd = []
    for r in full.itertuples():
        h = daily[r.ticker+"_Hold"].dropna().to_numpy()
        weights = np.r_[1, 1 + r.exposure * (h-1)]
        weighted_dd.append((weights/np.maximum.accumulate(weights)-1).min())
    full["static_drawdown"] = weighted_dd
    full.to_csv(OUT/"scorecard.csv", index=False)
    return tab


if __name__ == "__main__":
    analyze(pd.read_csv(OUT/"comparison.csv"), pd.read_csv(OUT/"trades.csv"))
