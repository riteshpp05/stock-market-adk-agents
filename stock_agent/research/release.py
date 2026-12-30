"""Frozen v0.3.3 replay on separate names. Research only, cannot authorize dispatch."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .history import prices, SYMBOLS
from .learning import FEATURES, prepare, predict, evaluate, estimators
from .universe import TRAIN, UNSEEN

OUT = Path("reports/v034")
NAMES = "ADBE CSCO V MA MCD NFLX BA F PFE WFC UNH AMGN".split()


def load(ticker):
    df, audit = prices(ticker, Path("data/v034"))
    return df, audit["removed"]


def download_missing():
    import yfinance as yf
    path = Path("data/v034")
    path.mkdir(parents=True, exist_ok=True)
    for ticker in NAMES:
        target = path / (ticker + ".csv")
        if target.exists():
            continue
        frame = yf.Ticker(ticker).history(start="2014-01-01", end="2026-12-29", auto_adjust=False)
        if frame.empty:
            raise ValueError(f"Missing history for {ticker}")
        frame.index = frame.index.tz_localize(None)
        frame.to_csv(target)


def run():
    from lightgbm import LGBMRanker
    OUT.mkdir(parents=True, exist_ok=True)
    assert not set(NAMES).intersection([*TRAIN,*UNSEEN,*SYMBOLS])
    previous = pd.read_csv("reports/v033/events.csv")
    prior = previous[previous.split!="test"]
    test = prepare(NAMES,load,OUT)
    assert set(test.ticker)==set(NAMES) and test.signal.min()>prior.exit_date.max()
    predictions = predict(pd.concat([prior,test],ignore_index=True),OUT)
    evaluate(predictions,OUT)
    results,importance = [],[]
    for policy, g in predictions.groupby("policy"):
        fit = prior[(prior.policy==policy)&(prior.split=="train")].sort_values("signal")
        tree = estimators()["lightgbm"].fit(fit[FEATURES],fit.label)
        contrib = tree.booster_.predict(g[FEATURES],pred_contrib=True,num_threads=1)
        for i,k in enumerate(FEATURES):
            importance.append(dict(policy=policy,feature=k,mean_abs_shap=np.abs(contrib[:,i]).mean(),
                                   mean_shift_sd=(g[k].mean()-fit[k].mean())/fit[k].std()))
        ranker = LGBMRanker(n_estimators=40,num_leaves=7,random_state=34,n_jobs=1,verbosity=-1)
        ranker.fit(fit[FEATURES],(fit.net>0).astype(int),group=fit.groupby("signal").size().tolist())
        predictions.loc[g.index,"rank_score"]=ranker.predict(g[FEATURES])
    predictions.to_csv(OUT/"forecasts.csv",index=False)
    pd.DataFrame(importance).to_csv(OUT/"drift.csv",index=False)
    for policy,g in predictions.groupby("policy"):
        concurrent=g.groupby("signal").filter(lambda x:len(x)>1)
        chosen=concurrent.sort_values("rank_score").drop_duplicates("signal",keep="last")
        for model in ("base","logistic_cal","lightgbm_cal","catboost_cal"):
            delta=(g[model]-g.label)**2-(g.base-g.label)**2
            chosen58=g[g[model]>=.58]
            dd=[]
            for _,q in chosen58.groupby("ticker"):
                eq=np.r_[1,(1+q.sort_values("entry_date").net).cumprod()]
                dd.append(float((eq/np.maximum.accumulate(eq)-1).min()))
            loss=-chosen58.loc[chosen58.net<0,"net"].sum()
            results.append(dict(policy=policy,model=model,n=len(g),brier_gap=delta.mean(),
                                trades=len(chosen58),expectancy=chosen58.net.mean(),
                                profit_factor=chosen58.net.clip(lower=0).sum()/loss if loss else None,
                                worst_closed_drawdown=min(dd,default=None),
                                rank_dates=len(chosen),rank_mean=chosen.net.mean(),
                                equal_mean=concurrent.groupby("signal").net.mean().mean()))
    table=pd.DataFrame(results)
    table.to_csv(OUT/"validation.csv",index=False)
    metrics=table.groupby("model")[["brier_gap","trades"]].agg({"brier_gap":"mean","trades":"sum"})
    report=dict(release="BLOCKED",reason="Independent paper observation and robust lift required",
                stocks=len(NAMES),events=len(test),metrics=metrics.to_dict("index"),model_version="0.3.3")
    (OUT/"release.json").write_text(json.dumps(report,indent=2))
    print(report)


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    if parser.parse_args().download:
        download_missing()
    run()
