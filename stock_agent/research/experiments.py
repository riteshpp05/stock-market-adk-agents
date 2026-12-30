"""v0.3.2 research only. Rules in reports/v032/PROTOCOL.md."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json

import numpy as np
import pandas as pd

from ..tools.entries import EntryPlan
from ..tools.market_data import compute_indicator_frame
from ..tools.patterns import compute_adx
from .candidates import OUT, PREVIOUS, inputs
from .history import START, SYMBOLS
from .replay import WINDOWS, cost_bps, mark, stats

NEW = ("EMA", "Donchian", "MarketRS", "Weekly", "Contraction", "SectorRS", "Regime")
SCENARIOS = ("local","reference","stress","gross")


@dataclass(frozen=True)
class Policy:
    signals: str
    horizon: int = 12
    trail: bool = False
    ml: float = 0


RULES = {
    "Guard": Policy("selected"),
    "Guard58": Policy("selected", ml=.58),
    "Guard62": Policy("selected", ml=.62),
    "Bracket63": Policy("selected", 63),
    "Trail12": Policy("selected", 12, True),
    "Trail63": Policy("selected", 63, True),
    "ATR_bracket": Policy("adaptive"),
    "Bounce": Policy("SR_BOUNCE"),
    "Trend": Policy("TREND_BREAKOUT_PULLBACK"),
    "Breakout": Policy("BREAKOUT"),
    "Pullback": Policy("PULLBACK"),
    "Reversal": Policy("PATTERN_REVERSAL"),
}
for name in NEW:
    RULES[name+"_fixed"] = Policy(name)
    RULES[name+"_runner"] = Policy(name, 63, True)


def masks(df, index, sector, bounce):
    """Return close-time entry conditions. Nothing here reads the following opening."""
    c = df.Close
    ema20, ema50, ema200 = [c.ewm(span=k, adjust=False, min_periods=k).mean() for k in (20,50,200)]
    trend = (c > ema20) & (ema20 > ema50) & (ema50 > ema200)
    channel = c > df.High.rolling(20).max().shift(1)
    weeks = c.index.to_period("W-SUN")
    weekly = c.groupby(weeks).last()
    prior = (weekly > weekly.ewm(span=20, adjust=False, min_periods=20).mean()).shift(1, fill_value=False)
    weekly_ok = pd.Series(prior.reindex(weeks).to_numpy(), index=c.index)
    ret = c.pct_change()
    contracted = (ret.rolling(10).std() < .75*ret.rolling(50).std()).shift(1, fill_value=False)
    volume = df.Volume > df.Volume.rolling(20).mean().shift(1)
    market = index.Close.reindex(c.index)
    momentum = c.pct_change(63, fill_method=None)

    def leads(benchmark):
        return (c > ema50) & (momentum > 0) & (momentum > benchmark.pct_change(63, fill_method=None))

    benchmark_up = (index.Close > index.Close.rolling(200).mean()).reindex(c.index, fill_value=False)
    adx = compute_adx(df, 14)
    sma50 = c.rolling(50).mean()
    trending = (adx >= 20) & (ema20 > sma50) & (c >= sma50)
    rank = ret.rolling(20).std().rolling(252).rank(method="max",pct=True)
    ranging = (adx < 20) & (rank < .65)
    return pd.DataFrame({
        "EMA":trend, "Donchian":channel, "MarketRS":leads(market),
        "Weekly":trend & weekly_ok, "Contraction":channel & contracted & volume,
        "SectorRS":leads(sector.reindex(c.index)),
        "Regime":benchmark_up & ((trending & trend) | (ranging & bounce)),
    })


def candidates(ticker, df, index, sector, atr):
    triggers = pd.read_csv(OUT/f"{ticker}_triggers.csv")
    old = pd.read_csv(PREVIOUS/f"{ticker}_signals.csv")
    selected = triggers[triggers.selected]
    cols = ["idx","signal","strategy","reference","stop","target"]
    pd.testing.assert_frame_equal(selected[cols].reset_index(drop=True), old[cols], rtol=0, atol=1e-8)
    if not (df.index[old.idx].strftime("%Y-%m-%d") == old.signal.to_numpy()).all():
        raise ValueError("Mismatched historical signal dates.")
    old["branch"] = selected.branch.to_numpy()
    groups = {"selected":old.to_dict("records")}
    for key in ("SR_BOUNCE","TREND_BREAKOUT_PULLBACK","BREAKOUT","PULLBACK","PATTERN_REVERSAL"):
        groups[key] = triggers[(triggers.strategy==key) | (triggers.branch==key)].to_dict("records")
    bounce = np.zeros(len(df), dtype=bool)
    for row in groups["SR_BOUNCE"]:
        bounce[row["idx"]] = True
    flags = masks(df, index, sector, bounce)
    prices = df.Close.to_numpy()

    def adaptive(i, branch):
        c = prices[i]
        return dict(idx=int(i), branch=branch, signal=str(df.index[i].date()), reference=c,
                    stop=c-2*atr[i], target=c+4*atr[i])

    groups["adaptive"] = [adaptive(r["idx"],r["branch"]) for r in groups["selected"]]
    first = df.index.get_loc(START)-1
    for rule in NEW:
        groups[rule] = [adaptive(i,rule) for i in np.flatnonzero(flags[rule]) if first <= i < len(df)-1]
    return groups


def resolve(arrays, atr, entry, last, plan, policy):
    """Long-only. Today's high cannot protect against today's earlier low."""
    op, high, low, close = arrays
    stop = plan.stop
    peak = op[entry]
    end = min(last, entry + policy.horizon-1)
    for j in range(entry, end+1):
        if op[j] <= stop:
            return j, op[j], "TRAIL" if stop > plan.stop else "SL", stop
        if not policy.trail and op[j] >= plan.target:
            return j, plan.target, "TP", stop
        if low[j] <= stop:
            return j, stop, "TRAIL" if stop > plan.stop else "SL", stop
        if not policy.trail and high[j] >= plan.target:
            return j, plan.target, "TP", stop
        if j == end:
            return j, close[j], "TIMEOUT" if j-entry+1 == policy.horizon else "END", stop
        if policy.trail:
            peak = max(peak, high[j])
            stop = max(stop, peak - 3*atr[j])


def simulate(arrays, atr, rows, rule, first, last, fee):
    sequence, audit = [], []
    free = first
    for row in rows:
        j = row["idx"]+1
        if not first <= j <= last:
            continue
        plan = EntryPlan(row["reference"], row["stop"], row["target"], fee)
        opening = arrays[0][j]
        status, rr = plan.check(opening)
        if j < free:
            status = "BUSY"
        elif rule.ml and (pd.isna(row["probability"]) or row["probability"] < rule.ml):
            status = "UNSCORED" if pd.isna(row["probability"]) else "REJECTED"
        low, high = plan.bounds()
        audit.append(dict(signal=row["signal"], branch=row["branch"], status=status,
                          idx=j-1, opening=opening, min_open=low, max_open=high,
                          stop=plan.stop, target=plan.target, reference=plan.reference, fill_rr=rr))
        if status != "FILLED":
            continue
        b, price, reason, final_stop = resolve(arrays, atr, j, last, plan, rule)
        sequence.append({**audit[-1], "a":j, "b":b, "exit_price":price, "exit":reason,
                         "final_stop":final_stop, "held":b-j+1})
        free = b+1
    return sequence, audit


def run():
    summary, ledger, daily, decisions = [], [], [], []
    manifest = json.loads((OUT/"sources.json").read_text())
    for ticker in SYMBOLS:
        df, index, sector, audit = inputs(ticker)
        if manifest[ticker] != audit:
            raise ValueError("Data changed. Rebuild triggers before replay.")
        arrays = tuple(df[k].to_numpy() for k in ["Open","High","Low","Close"])
        atr = compute_indicator_frame(df).atr_14.to_numpy()
        groups = candidates(ticker, df, index, sector, atr)
        for window,(start,end) in WINDOWS.items():
            first,last = df.index.get_loc(start),df.index.get_loc(end)
            for name, rule in RULES.items():
                for scenario in SCENARIOS:
                    key = dict(ticker=ticker, policy=name, window=window, scenario=scenario)
                    fee = cost_bps(ticker,scenario)
                    positions, log = simulate(arrays,atr,groups[rule.signals],rule,first,last,fee)
                    equity, trades, exposure = mark(df,positions,start,end,fee)
                    counts = Counter(r["status"] for r in log)
                    result = stats(equity,trades,exposure)
                    if rule.trail:
                        result.update(tp_rate=None,tp_low=None,tp_high=None)
                    summary.append({**key, **result, "leg_bps":fee, "signals":len(log),
                                    "trailing_exits":sum(t["exit"]=="TRAIL" for t in trades),
                                    **{k.lower():counts[k] for k in
                                       ("BUSY","REJECTED","UNSCORED","GAP","LOW_RR","BARRIER")}})
                    if scenario == "local" and window == "full":
                        daily.append(equity.rename(ticker+"_"+name))
                        ledger.extend({**key, **trade} for trade in trades)
                        decisions.extend({**key, **d, "opening_date":str(df.index[d["idx"]+1].date())} for d in log)
        print(ticker, len(RULES), "variants complete", flush=True)

    result = pd.DataFrame(summary)
    previous = pd.read_csv(PREVIOUS/"comparison.csv")
    baseline = previous.pivot(index=["ticker","window","scenario"],columns="policy",values="total")
    result = result.join(baseline.add_prefix("previous_"),on=["ticker","window","scenario"])
    for label in baseline.columns:
        result["vs_"+label] = result.total-result["previous_"+label]
    result.to_csv(OUT/"comparison.csv", index=False)
    result.query("scenario=='local' and window=='full'").to_csv(OUT/"scorecard.csv",index=False)
    pd.DataFrame(ledger).to_csv(OUT/"trades.csv",index=False)
    pd.DataFrame(decisions).to_csv(OUT/"openings.csv",index=False)
    pd.concat(daily,axis=1,sort=True).to_csv(OUT/"equity.csv")
    return result


if __name__ == "__main__":
    run()
