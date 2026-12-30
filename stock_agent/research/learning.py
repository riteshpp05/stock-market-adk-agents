"""Offline, split-purged pooled model comparison. See reports/v033/PROTOCOL.md."""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..tools.market_data import compute_indicator_frame
from .experiments import RULES, masks, simulate
from .history import END, SYMBOLS, prices
from .replay import cost_bps, mark
from .universe import OUT, TRAIN, UNSEEN, bars

SPLITS = {"train":("2016-01-01","2022-12-31"), "cal":("2023-01-01","2024-12-31"),
          "test":("2025-01-01",END)}
FEATURES = ["momentum","relative","rsi","volatility","volume","distance"]
MODELS = ["logistic","lightgbm","catboost"]
FAMILIES = ["EMA","Weekly","Donchian","Contraction","MarketRS"]


def prepare(symbols=None, loader=bars, out=OUT):
    out.mkdir(exist_ok=True,parents=True)
    records, counts, manifest = [], [], {}
    indices = {key:prices(key)[0] for key in ["^GSPC","^NSEI"]}
    for ticker in symbols or TRAIN + UNSEEN + list(SYMBOLS):
        df, removed = loader(ticker)
        manifest[ticker] = dict(removed=removed,first=str(df.index.min().date()),last=str(df.index.max().date()),
                                rows=len(df),sha256=hashlib.sha256(df.to_csv().encode()).hexdigest())
        idx = indices["^NSEI" if ticker.endswith(".NS") else "^GSPC"]
        market = idx.Close.reindex(df.index)
        flags = masks(df,idx,market,np.zeros(len(df),dtype=bool))
        ind = compute_indicator_frame(df)
        mom = df.Close.pct_change(63)
        x = pd.DataFrame(dict(momentum=mom,relative=mom-market.pct_change(63,fill_method=None),
                              rsi=ind.rsi_14,volatility=ind.atr_pct,
                              volume=df.Volume/df.Volume.rolling(20).mean(),
                              distance=df.Close/ind.ema_20-1))
        arrays = tuple(df[c].to_numpy() for c in ["Open","High","Low","Close"])
        atr = ind.atr_14.to_numpy()
        fee = cost_bps(ticker,"local")
        cohort = ("pool" if ticker in TRAIN else "unseen" if ticker in UNSEEN
                  else "original" if ticker in SYMBOLS else "independent")
        for family in FAMILIES:
            eligible = np.flatnonzero(flags[family] & np.isfinite(x).all(axis=1))
            signals = []
            for i in eligible:
                ref = arrays[3][i]
                if ref > 2*atr[i] > 0:
                    signals.append(dict(idx=int(i),reference=ref,stop=ref-2*atr[i],target=ref+4*atr[i],
                                        signal=str(df.index[i].date()),branch=family))
            for suffix in ("fixed","runner"):
                name = family+"_"+suffix
                rule = RULES[name]
                for split,(start,end) in SPLITS.items():
                    if split != "test" and cohort != "pool":
                        continue
                    first,last = df.index.searchsorted(start)+1,df.index.searchsorted(end,side="right")-1
                    entries, log = simulate(arrays,atr,signals,rule,first,last,fee)
                    entries = [r for r in entries if r["a"]+rule.horizon-1<=last]
                    _,trades,_ = mark(df,entries,start,end,fee)
                    keys = dict(ticker=ticker,cohort=cohort,split=split,policy=name)
                    counts.append({**keys,"signals":len(log),"used":len(trades),
                                   "missed":sum(r["status"] in ("LOW_RR","GAP","BARRIER") for r in log),
                                   "busy":sum(r["status"]=="BUSY" for r in log)})
                    for r in trades:
                        y = r["net"]>0 if rule.trail else r["exit"]=="TP"
                        records.append({**keys,**r,**x.iloc[r["idx"]].to_dict(),"label":int(y)})
    (out/"sources.json").write_text(json.dumps(manifest,indent=2))
    pd.DataFrame(counts).to_csv(out/"coverage.csv",index=False)
    return pd.DataFrame(records)


def estimators():
    from catboost import CatBoostClassifier
    from lightgbm import LGBMClassifier
    return dict(logistic=make_pipeline(StandardScaler(),LogisticRegression(C=.2,max_iter=500)),
                lightgbm=LGBMClassifier(n_estimators=60,max_depth=3,num_leaves=7,learning_rate=.04,
                                        min_child_samples=25,n_jobs=1,random_state=33,verbosity=-1),
                catboost=CatBoostClassifier(iterations=60,depth=3,learning_rate=.04,thread_count=1,
                                             random_seed=33,verbose=False,allow_writing_files=False))


def logits(p):
    p = np.clip(np.asarray(p),1e-6,1-1e-6)
    return np.log(p/(1-p)).reshape(-1,1)


def predict(events, out=OUT):
    outputs, sizes = [], []
    for name,g in events.groupby("policy"):
        train,cal,test = [g[g.split==s].copy() for s in SPLITS]
        assert set(train.ticker) <= set(TRAIN) and set(cal.ticker)<=set(TRAIN)
        assert train.exit_date.max()<cal.signal.min() and cal.exit_date.max()<test.signal.min()
        test["base"] = train.label.mean()
        sizes.append(dict(policy=name,train=len(train),cal=len(cal),test=len(test),
                          prevalence=train.label.mean(),cal_hits=cal.label.sum()))
        for key, model in estimators().items():
            model.fit(train[FEATURES],train.label)
            p = model.predict_proba(cal[FEATURES])[:,1]
            scaler = LogisticRegression(C=1.).fit(logits(p),cal.label)
            raw = model.predict_proba(test[FEATURES])[:,1]
            test[key] = raw
            test[key+"_cal"] = scaler.predict_proba(logits(raw))[:,1]
        outputs.append(test)
    pd.DataFrame(sizes).to_csv(out/"sizes.csv",index=False)
    return pd.concat(outputs,ignore_index=True)


def evaluate(predictions, out=OUT):
    rows, bins = [], []
    for (cohort,policy),d in predictions.groupby(["cohort","policy"]):
        for model in ["base"]+MODELS+[m+"_cal" for m in MODELS]:
            y,p = d.label,d[model].clip(1e-9,1-1e-9)
            keys = dict(cohort=cohort,policy=policy,model=model)
            for cut in [0,.58,.62]:
                accepted = d[p>=cut]
                rows.append({**keys,"n":len(y),"observed":y.mean(),"forecast":p.mean(),
                             "brier":((p-y)**2).mean(),
                             "logloss":-(y*np.log(p)+(1-y)*np.log1p(-p)).mean(),
                             "threshold":cut,"accepted":len(accepted),"hit_rate":accepted.label.mean(),
                             "mean_net":accepted.net.mean(),"all_net":d.net.mean(),
                             "positive":(accepted.net>0).mean() if len(accepted) else None})
            for bucket,q in d.groupby((p*5).astype(int)):
                bins.append({**keys,"lower":bucket/5,"n":len(q),"forecast":q[model].mean(),"actual":q.label.mean()})
    pd.DataFrame(rows).to_csv(out/"scores.csv",index=False)
    pd.DataFrame(bins).to_csv(out/"reliability.csv",index=False)


def main():
    events = prepare()
    events.to_csv(OUT/"events.csv",index=False)
    predictions = predict(events)
    predictions.to_csv(OUT/"forecasts.csv",index=False)
    evaluate(predictions)
    print(len(events),"events,",len(predictions),"test events")


if __name__=="__main__":
    main()
