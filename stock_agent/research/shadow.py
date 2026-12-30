"""Non-overlapping five-session directional replay and prior calibrated controls."""
import pandas as pd
from ..observation import forecast
from .forward import INDIA, RAW, OUT
from .history import SYMBOLS, prices
from .universe import bars
from .release import NAMES, load
from .learning import predict


def run():
    decisions=[]
    for group,names,loader in [("core",SYMBOLS,prices),("india",INDIA,lambda t:bars(t,RAW)),("us",NAMES,load)]:
        for ticker in names:
            c=loader(ticker)[0].Close
            for i in range(c.index.searchsorted("2025-01-01"),len(c)-5,5):
                x=forecast(c.iloc[:i+1].loc[c.index[i]-pd.DateOffset(years=2):])
                decisions.append(dict(sample=group,ticker=ticker,signal=c.index[i],exit=c.index[i+5],
                                      actual=int(c.iloc[i+5]>c.iloc[i]),**x))
    d=pd.DataFrame(decisions)
    d.to_csv(OUT/"directions.csv",index=False)
    rows=[]
    for group,g in d.groupby("sample"):
        for k in ["base","prob"]:
            rows.append(dict(sample=group,model=k,n=len(g),brier=((g[k]-g.actual)**2).mean(),
                             accuracy=((g[k]>=.5)==g.actual).mean(),always_up=g.actual.mean()))
    summary=pd.DataFrame(rows)
    summary.to_csv(OUT/"direction_scores.csv",index=False)
    print(summary.to_string(index=False))
    models=pd.read_csv(OUT/"predictions.csv")
    train=pd.read_csv("reports/v033/events.csv")
    india=models[models["sample"]=="india"][train.columns]
    legacy=predict(pd.concat([train[train.split!="test"],india],ignore_index=True),OUT)
    legacy.to_csv(OUT/"india_legacy.csv",index=False)
    old=pd.concat([pd.read_csv(f"reports/v0{v}/forecasts.csv") for v in [33,34]]+[legacy])
    matched=models.merge(old,on=["ticker","policy","signal"],validate="one_to_one",suffixes=("","_old"))
    assert (matched.label==matched.label_old).all() and len(matched)==len(models)
    pairs=[]
    for group,g in matched.groupby("sample"):
        for key in ["fixed","logistic_cal","lightgbm_cal","catboost_cal","blend"]:
            pairs.append(dict(sample=group,model=key,n=len(g),brier=((g[key]-g.label)**2).mean()))
    frame=pd.DataFrame(pairs)
    print(frame.to_string(index=False))
    frame.to_csv(OUT/"matched.csv",index=False)


if __name__=="__main__":
    run()
