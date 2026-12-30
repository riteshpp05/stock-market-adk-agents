"""Cash-equity policy replay. Same starting cash, prices and fee model across policies."""
from __future__ import annotations

from collections import Counter
import math

import numpy as np
import pandas as pd

from ..tools.market_data import compute_indicator_frame
from ..tools.prediction import triple_barrier_outcome
from .history import END, HOLDOUT, HORIZON, OUT, START, SYMBOLS, prices

POLICIES = {"Hold": None, "SMA_RSI": None, "All": 0.0, "ML58": 0.58, "ML62": 0.62}
WINDOWS = {"full": (START, END), "early": (START, "2024-12-31"), "late": (HOLDOUT, END)}


def cost_bps(ticker, scenario):
    # Scenario inputs per leg, NOT a broker quote. 2 bp half-spread + 3 bp slippage.
    local = 5 + (12 if ticker.endswith(".NS") else 0)
    return {"local": local, "reference": 5, "stress": 2 * local, "gross": 0}[scenario]


def old_signal(df):
    ind = compute_indicator_frame(df)
    return ((ind.sma_20 > ind.sma_50) & (ind.rsi_14 < 70)).to_numpy()


def orders(df, setups, policy, start, end, old):
    """Decisions at close t are eligible only at open t+1. No pyramiding."""
    lo, hi = df.index.searchsorted(start), df.index.searchsorted(end, side="right") - 1
    if not 0 < lo <= hi < len(df):
        raise ValueError("Invalid evaluation range or no prior close")
    entries, counts = [], Counter()
    opens, closes = df.Open.to_numpy(), df.Close.to_numpy()
    if policy in ("Hold", "SMA_RSI"):
        entry = None
        for j in range(lo, hi + 1):
            want = policy == "Hold" or old[j-1]
            if entry is not None and not want:
                entries.append(dict(a=entry, b=j, exit_price=opens[j], exit="RULE"))
                entry = None
            if want and entry is None:
                entry = j
        if entry is not None:
            entries.append(dict(a=entry, b=hi, exit_price=closes[hi], exit="END"))
        return entries, counts

    threshold, free = POLICIES[policy], lo
    for row in setups:
        i = int(row["idx"])
        j = i + 1
        if not lo <= j <= hi:
            continue
        counts["signals"] += 1
        if j < free:
            counts["busy"] += 1
            continue
        p = row["probability"]
        if threshold and (pd.isna(p) or p < threshold):
            counts["abstained"] += 1
            continue
        if not row["stop"] < opens[j] < row["target"]:
            counts["gap_cancelled"] += 1
            continue
        # The shared barrier engine starts on the first bar AFTER the signal,
        # so the entry bar's high and low are included.
        outcome = triple_barrier_outcome(df, i, "LONG", opens[j], row["stop"], row["target"],
                                          min(HORIZON, hi-i), fee_bps_roundtrip=0)
        b = outcome["exit_idx"]
        reason = outcome["exit_reason"]
        if reason == "TIMEOUT" and b < i + HORIZON:
            reason = "END"
        entries.append({**row, "a": j, "b": b, "exit_price": opens[j] * (1 + outcome["net_return"]),
                        "exit": reason, "full_horizon": i + HORIZON <= hi,
                        "fill_rr": (row["target"] - opens[j]) / (opens[j] - row["stop"])})
        free = b + 1
    return entries, counts


def mark(df, entries, start, end, leg_bps):
    """Mark at each close. Charge costs on traded notional on both sides."""
    window = df.loc[start:end].index
    lo = df.index.get_loc(window[0])
    cash, fee, cursor = 1.0, leg_bps / 10000, lo
    values = np.empty(len(window))
    closes, opens = df.Close.to_numpy(), df.Open.to_numpy()
    invested = np.zeros(len(window), dtype=bool)
    trades = []
    for row in entries:
        a, b, price = row["a"], row["b"], row["exit_price"]
        if not cursor <= a <= b <= lo + len(window) - 1:
            raise ValueError("Overlapping or out-of-window trade")
        values[cursor-lo:a-lo] = cash
        shares = cash / (opens[a] * (1 + fee))
        values[a-lo:b-lo] = shares * closes[a:b]
        invested[a-lo:b-lo+(row["exit"] != "RULE")] = True
        ending = shares * price * (1 - fee)
        values[b-lo] = ending
        trades.append({**row, "entry_date": str(df.index[a].date()), "exit_date": str(df.index[b].date()),
                       "entry_price": opens[a], "net": ending/cash - 1, "pnl": ending-cash})
        cursor, cash = b + 1, ending
    values[cursor-lo:] = cash
    return pd.Series(values, index=window), trades, invested.mean()


def wilson(k, n):
    if not n:
        return None, None
    z = 1.96
    p = k / n
    mid = p + z*z/(2*n)
    margin = z * math.sqrt((p*(1-p) + z*z/(4*n))/n)
    return tuple((mid + sign*margin)/(1+z*z/n) for sign in (-1, 1))


def stats(equity, trades, exposure):
    nav = np.r_[1, equity.to_numpy()]
    ret = nav[1:] / nav[:-1] - 1
    years = ((equity.index[-1]-equity.index[0]).days+1) / 365.25
    outcomes = Counter(t["exit"] for t in trades)
    arr = np.array([t["net"] for t in trades])
    pnl = np.array([t["pnl"] for t in trades])
    losses = -pnl[pnl < 0].sum()
    n = outcomes["TP"] + outcomes["SL"] + outcomes["TIMEOUT"]
    low, high = wilson(outcomes["TP"], n)
    return dict(sessions=len(equity), total=nav[-1]-1, cagr=nav[-1]**(1/years)-1,
                drawdown=(nav/np.maximum.accumulate(nav)-1).min(), exposure=exposure,
                sharpe=np.sqrt(252)*ret.mean()/ret.std(ddof=1) if ret.std() else None,
                trades=len(arr), profitable=(arr > 0).mean() if len(arr) else None,
                expectancy=arr.mean() if len(arr) else None,
                profit_factor=pnl[pnl > 0].sum()/losses if losses else None,
                tp=outcomes["TP"], sl=outcomes["SL"], timeout=outcomes["TIMEOUT"], end=outcomes["END"],
                tp_rate=outcomes["TP"]/n if n else None, tp_low=low, tp_high=high)


def run():
    summaries, ledger, paths = [], [], []
    for ticker in SYMBOLS:
        df, _ = prices(ticker)
        old = old_signal(df)
        signals = pd.read_csv(OUT / f"{ticker}_signals.csv")
        if list(df.index[signals.idx].strftime("%Y-%m-%d")) != signals.signal.tolist():
            raise ValueError("Signal snapshot does not match prices")
        setups = signals.to_dict("records")
        for window, (start, end) in WINDOWS.items():
            if start not in df.index or end not in df.index:
                raise ValueError(f"Missing boundary for {ticker}: {start} to {end}")
            for policy in POLICIES:
                sequence, counts = orders(df, setups, policy, start, end, old)
                for scenario in ("local", "reference", "stress", "gross"):
                    fee = cost_bps(ticker, scenario)
                    eq, records, exposure = mark(df, sequence, start, end, fee)
                    keys = dict(ticker=ticker, window=window, policy=policy, scenario=scenario)
                    summaries.append({**keys, "leg_bps": fee, **stats(eq, records, exposure),
                                      **{k: counts[k] for k in ("signals","busy","abstained","gap_cancelled")}})
                    if scenario == "local" and window == "full":
                        ledger.extend([{**r, **keys} for r in records])
                        paths.append(eq.rename(f"{ticker}_{policy}"))
    report = pd.DataFrame(summaries)
    report.to_csv(OUT / "comparison.csv", index=False)
    pd.DataFrame(ledger).to_csv(OUT / "trades.csv", index=False)
    pd.concat(paths, axis=1, sort=True).to_csv(OUT / "equity.csv")
    return report, pd.DataFrame(ledger)


if __name__ == "__main__":
    comparison, _ = run()
    print(comparison.query('scenario=="local" and window=="full"').round(4).to_string(index=False))
