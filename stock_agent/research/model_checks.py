"""Validate exports and quantify paired differences by resampling whole tickers."""
import numpy as np
import pandas as pd

from .learning import FEATURES, MODELS, OUT, SPLITS
from .universe import TRAIN, UNSEEN, SYMBOLS


def check():
    events = pd.read_csv(OUT/"events.csv")
    test = pd.read_csv(OUT/"forecasts.csv")
    assert set(events.ticker) == set(TRAIN+UNSEEN+list(SYMBOLS))
    assert len(test) == (events.split=="test").sum()
    assert set(test[test.cohort=="unseen"].ticker)==set(UNSEEN)
    assert set(events[events.split!="test"].ticker)==set(TRAIN)
    assert np.isfinite(events[FEATURES]).all().all()
    assert events.fill_rr.min()>=1.5-1e-10
    assert (events.signal<events.entry_date).all()
    assert (events.entry_date<=events.exit_date).all()
    for split,(a,b) in SPLITS.items():
        d=events[events.split==split]
        assert d.signal.min()>=a and d.exit_date.max()<=b
    for _,d in events.groupby(["policy","ticker"]):
        assert (d.entry_date.to_numpy()[1:]>d.exit_date.to_numpy()[:-1]).all()
    fee = np.where(events.ticker.str.endswith(".NS"),.0017,.0005)
    np.testing.assert_allclose(events.net, events.exit_price*(1-fee)/(events.entry_price*(1+fee))-1,atol=1e-10)
    labels = np.where(events.policy.str.endswith("fixed"),events.exit=="TP",events.net>0)
    assert np.array_equal(labels.astype(int),events.label)
    base = events[events.split=="train"].groupby("policy").label.mean()
    np.testing.assert_allclose(test.base,test.policy.map(base))
    rows=[]
    for cohort,d in test.groupby("cohort"):
        rng=np.random.default_rng(33)
        n=d.ticker.nunique()
        samples=rng.integers(0,n,size=(5000,n))
        for model in ["base",*MODELS,*[m+"_cal" for m in MODELS]]:
            assert d[model].between(0,1).all()
            loss=(d[model]-d.label)**2
            delta=loss-(d.base-d.label)**2
            blocks=delta.groupby(d.ticker).agg(["sum","size"]).to_numpy()
            totals=blocks[samples].sum(axis=1)
            lo,hi=np.quantile(totals[:,0]/totals[:,1],[.025,.975])
            rows.append(dict(cohort=cohort,model=model,events=len(d),stocks=n,brier=loss.mean(),
                             equal_policy_brier=loss.groupby(d.policy).mean().mean(),
                             gap=delta.mean(),lo=lo,hi=hi,peak=d[model].max(),
                             accepted58=(d[model]>=.58).sum(),accepted62=(d[model]>=.62).sum()))
    result=pd.DataFrame(rows)
    result.to_csv(OUT/"summary.csv",index=False)
    print(result.query("cohort=='unseen'").round(5).to_string(index=False))


if __name__=="__main__":
    check()
