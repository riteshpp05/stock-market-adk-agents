"""Paper-only expanding policy evaluation. Run with --download for new India inputs."""
import io
from pathlib import Path
import numpy as np
import pandas as pd
from .history import prices, NSE_URL
from .learning import prepare, FEATURES
from .universe import bars, TRAIN
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

INDIA = "BAJFINANCE.NS BAJAJFINSV.NS DRREDDY.NS EICHERMOT.NS GRASIM.NS HINDALCO.NS POWERGRID.NS NESTLEIND.NS NTPC.NS TECHM.NS ULTRACEMCO.NS JSWSTEEL.NS".split()
RAW = Path("data/forward")
OUT = Path("reports/forward")


def download():
    from curl_cffi import requests
    import yfinance as yf
    RAW.mkdir(exist_ok=True,parents=True)
    archive=RAW/"nse_20250318.csv"
    if not archive.exists():
        resp=requests.get(NSE_URL,timeout=40,impersonate="chrome")
        resp.raise_for_status()
        quotes=pd.read_csv(io.BytesIO(resp.content),skipinitialspace=True)
        quotes=quotes[(quotes.SERIES=="EQ") & quotes.SYMBOL.isin([t[:-3] for t in INDIA])]
        if len(quotes)!=len(INDIA):
            raise ValueError("Incomplete archive")
        quotes.to_csv(archive,index=False)
    for t in INDIA:
        f=RAW/(t+".csv")
        if not f.exists():
            frame=yf.Ticker(t).history(start="2014-01-01",end="2026-12-29",auto_adjust=False)
            if frame.empty:
                print(t,"missing",flush=True)
                continue
            frame.index=frame.index.tz_localize(None)
            frame.to_csv(f)
        try:
            print(t,len(bars(t,RAW)[0]),flush=True)
        except ValueError as err:
            print(t,str(err),flush=True)


REDUCED=["relative","volatility","rsi","distance","india"]


def walk(pool,test):
    if set(pool.ticker)-set(TRAIN) or set(pool.ticker)&set(test.ticker):
        raise ValueError("Overlapping or unauthorized training stocks")
    pool=pool.assign(india=pool.ticker.str.endswith(".NS").astype(int))
    test=test.assign(india=test.ticker.str.endswith(".NS").astype(int))
    parts=[]
    for (policy,quarter),g in test.groupby(["policy",pd.to_datetime(test.signal).dt.to_period("Q")]):
        cutoff=str(quarter.start_time.date())
        h=pool[(pool.policy==policy)&(pool.exit_date<cutoff)]
        g=g.copy()
        g["last_exit"]=h.exit_date.max()
        g["fit_n"]=len(h)
        g["fixed"]=h[h.split=="train"].label.mean()
        g["expanding"]=h.label.mean()
        configs={"blend":REDUCED,"six":FEATURES}
        configs.update({"drop_"+k:[v for v in REDUCED if v!=k] for k in REDUCED})
        for key,cols in configs.items():
            scaler=StandardScaler().fit(h[cols])
            model=LogisticRegression(C=.001,max_iter=500).fit(scaler.transform(h[cols]),h.label)
            g[key]=.5*(g["expanding"]+model.predict_proba(scaler.transform(g[cols]))[:,1])
        parts.append(g)
    return pd.concat(parts,ignore_index=True)


def scores(pred):
    rng=np.random.default_rng(904)
    rows=[]
    for group,g in pred.groupby("sample"):
        for key in ["fixed","expanding","blend","six"]+["drop_"+k for k in REDUCED]:
            p,y=g[key].clip(1e-8,1-1e-8),g.label
            delta=(p-y)**2-(g.fixed-y)**2
            stats=delta.groupby(g.ticker).agg(["sum","size"]).to_numpy()
            draws=stats[rng.integers(len(stats),size=(3000,len(stats)))].sum(axis=1)
            lo,hi=np.quantile(draws[:,0]/draws[:,1],[.025,.975])
            rows.append(dict(sample=group,model=key,n=len(g),stocks=len(stats),brier=((p-y)**2).mean(),
                logloss=-(y*np.log(p)+(1-y)*np.log1p(-p)).mean(),accuracy=((p>=.5)==y).mean(),
                gap=delta.mean(),low=lo,high=hi,selected=int((p>=.58).sum())))
    return pd.DataFrame(rows)


def run():
    prior=pd.read_csv("reports/v033/events.csv")
    us=pd.read_csv("reports/v034/forecasts.csv")
    new=prepare(INDIA,lambda t:bars(t,RAW),OUT)
    if set(new.ticker)!=set(INDIA) or set(new.ticker)&set(prior.ticker):
        raise ValueError("Invalid holdout")
    core=prior[prior.cohort=="original"]
    test=pd.concat([new.assign(sample="india"),core.assign(sample="core"),us[new.columns].assign(sample="us")])
    pred=walk(prior[prior.cohort=="pool"],test)
    pred.to_csv(OUT/"predictions.csv",index=False)
    table=scores(pred)
    table.to_csv(OUT/"scores.csv",index=False)
    print(table[table.model.isin(["fixed","expanding","blend"])].round(6).to_string(index=False))
    each=[]
    for (sample,ticker,policy),g in pred.groupby(["sample","ticker","policy"]):
        each.append(dict(sample=sample,ticker=ticker,policy=policy,n=len(g),
                         fixed=((g.fixed-g.label)**2).mean(),blend=((g.blend-g.label)**2).mean(),
                         unfiltered_mean=g.net.mean(),selected=int((g.blend>=.58).sum())))
    pd.DataFrame(each).to_csv(OUT/"policies.csv",index=False)


if __name__=="__main__":
    import sys
    if "--download" in sys.argv:
        download()
    run()
