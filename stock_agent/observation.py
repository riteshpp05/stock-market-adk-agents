"""Five-session shadow predictions, never used to reserve or dispatch."""
import numpy as np
import pandas as pd


def forecast(close):
    # Match today's sign of five-bar momentum and position against SMA50.
    # Use a single offset of five-session windows so training outcomes do not overlap.
    c=close.astype(float)
    label=c.shift(-5)/c-1
    regime=(c>c.rolling(50).mean()).astype(int)*2+(c>c.shift(5)).astype(int)
    known=label.iloc[-6:48:-5]
    if len(known)<30 or not np.isfinite(known).all():
        return None
    hits=known.gt(0)
    local=hits[regime.loc[known.index]==regime.iloc[-1]]
    base=(hits.sum()+1)/(len(hits)+2)
    return dict(base=float(base),prob=float((local.sum()+40*base)/(len(local)+40)),
                samples=len(hits),matched=len(local),version="direction5-v1")


def record(db,ticker,df,day,outlook):
    for row in db.execute("SELECT signal FROM outlook WHERE ticker=? AND actual IS NULL",(ticker,)).fetchall():
        c=df.loc[row[0]:day].Close
        if len(c)>=6 and str(c.index[0].date())==row[0]:
            db.execute("UPDATE outlook SET actual=?,resolved=? WHERE ticker=? AND signal=?",
                       (int(c.iloc[5]>c.iloc[0]),str(c.index[5].date()),ticker,row[0]))
    if outlook:
        db.execute("INSERT OR IGNORE INTO outlook(ticker,signal,base,prob,version) VALUES(?,?,?,?,?)",
                   (ticker,day,outlook["base"],outlook["prob"],outlook["version"]))


def summary(db):
    return dict(db.execute("""SELECT count(*) forecasts,count(actual) resolved,
        avg((prob-actual)*(prob-actual)) brier,avg((base-actual)*(base-actual)) baseline,
        avg((prob>=0.5)=actual) accuracy FROM outlook""").fetchone())
