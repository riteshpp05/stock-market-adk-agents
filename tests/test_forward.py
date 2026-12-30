from contextlib import closing

import numpy as np
import pandas as pd
import pytest

from stock_agent import observation, desk, exchange
from stock_agent.config import get_settings
from stock_agent.research.forward import walk, FEATURES


def test_forward_forecasts_frozen_and_resolved_once(tmp_path,monkeypatch):
    monkeypatch.setenv("SQLITE_DB_PATH",str(tmp_path/"forward.db"))
    get_settings.cache_clear()
    try:
        dates=pd.bdate_range("2024-01-01",periods=305)
        df=pd.DataFrame({"Close":np.arange(305.)+100},index=dates)
        x=observation.forecast(df.Close.iloc[:300])
        assert 0<x["prob"]<1 and x["samples"]==50
        day=str(dates[299].date())
        with closing(desk.database()) as db:
            observation.record(db,"TEST",df.iloc[:300],day,x)
            observation.record(db,"TEST",df.iloc[:300],day,{**x,"prob":0})
            observation.record(db,"TEST",df.iloc[:304],str(dates[303].date()),None)
            assert observation.summary(db)["resolved"]==0
            observation.record(db,"TEST",df,str(dates[304].date()),None)
            data=observation.summary(db)
            assert data["forecasts"]==data["resolved"]==1
            assert data["brier"]==pytest.approx((1-x["prob"])**2)
    finally:
        get_settings.cache_clear()


def test_nse_refuses_mismatched_basis(monkeypatch):
    idx=pd.bdate_range("2026-01-05",periods=3)
    day=str(idx[-1].date())
    df=pd.DataFrame({"Close":[100.,110.]},index=idx[:2])
    b=pd.DataFrame({"Close":[100.,110.,111.]},index=idx)
    rows=pd.DataFrame(dict(PREV_CLOSE=[55.],OPEN_PRICE=[110.],HIGH_PRICE=[113.],LOW_PRICE=[107.],
                           CLOSE_PRICE=[112.],TTL_TRD_QNTY=[4000],DELIV_PER=[33.]),index=["ABC"])
    monkeypatch.setattr(exchange,"daily",lambda day:(rows,"test"))
    monkeypatch.setattr(exchange,"flows",lambda day:{"DII":1})
    assert len(exchange.supplement("ABC.NS",day,df,b)[0])==2
    rows.loc["ABC","PREV_CLOSE"]=110
    filled,info=exchange.supplement("ABC.NS",day,df,b)
    assert len(filled)==3 and info["supplemented"] and info["delivery_pct"]==33
    assert len(exchange.supplement("ABC.NS",day,df.iloc[:1],b)[0])==1
    assert len(exchange.supplement("ABC.NS",day,filled,b)[0])==3


def test_pool_purge_and_disjoint_symbols():
    rows=pd.DataFrame([dict(ticker="MSFT",policy="EMA",split="train",signal="2020-01-01",
        exit_date="2025-01-01" if i==9 else "2020-01-10",label=i%2,**{k:i for k in FEATURES}) for i in range(10)])
    target=rows.iloc[:1].assign(ticker="ABC",signal="2025-03-01")
    r=walk(rows,target).iloc[0]
    assert r.fit_n==9 and r.last_exit=="2020-01-10" and 0<r.blend<1
    with pytest.raises(ValueError):
        walk(rows,target.assign(ticker="MSFT"))
