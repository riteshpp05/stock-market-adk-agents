import json
from contextlib import closing

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from stock_agent import desk
from stock_agent.config import get_settings
from stock_agent.server import api


@pytest.fixture(autouse=True)
def isolated(tmp_path,monkeypatch):
    monkeypatch.setenv("SQLITE_DB_PATH",str(tmp_path/"isolated.db"))
    monkeypatch.setenv("TRADINGVIEW_WEBHOOK_SECRET","test123")
    monkeypatch.setenv("API_AUTH_TOKEN","")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_calendar_and_members():
    assert desk.session("AAPL",pd.Timestamp("2026-12-24 18:11Z"))[0]=="2026-12-24"
    assert desk.session("AAPL",pd.Timestamp("2026-12-25 19:00Z"))[0]=="2026-12-24"
    assert desk.session("TCS.NS",pd.Timestamp("2026-12-29 10:11Z"))[0]=="2026-12-29"
    for name in desk.GROUPS:
        assert len(desk.universe(name))>=10
        for t in desk.universe(name):
            assert desk.normalize_ticker(t)==t


def test_queue_dedup_dead_letter(monkeypatch):
    c=TestClient(api)
    for count in [1,0]:
        r=c.post("/webhooks/tradingview",json={"ticker":"AAPL"},headers={"X-Webhook-Secret":"test123"})
        assert r.status_code==202 and r.json()["added"]==count
    def offline(*a):
        raise ValueError("offline")
    monkeypatch.setattr(desk,"fetch_history_df",offline)
    for _ in range(3):
        with closing(desk.database()) as db:
            db.execute("UPDATE scans SET ready=0")
        assert desk.process()
    assert c.get("/desk").json()["queue"]=={"dead":1}
    assert c.post("/desk/ask/1",json={"question":"risk"}).status_code==404


def test_paper_sizing_correlation_and_exit():
    x=dict(day="2026-01-05",ticker="TEST",sector="Tech",currency="USD",turnover=1e8,
           close=100,reasons=[],bars=[[str(i),0,0,0,100+i] for i in range(60)],
           setup=dict(stop_loss=96,target=110,entry_plan=dict(max_open=101)))
    with closing(desk.database()) as db:
        desk.reserve(db,x)
        assert 0<x["paper_qty"]<=99
        db.execute("INSERT INTO scans(ticker,state,day,result) VALUES('TEST','done',?,?)",(x["day"],json.dumps(x)))
        y={**x,"ticker":"OTHER","reasons":[]}
        desk.reserve(db,y)
        assert "correlated" in y["reasons"][0]
        bars=pd.DataFrame(dict(Open=[100,100,101],Close=[100,101,111],High=[101,102,112],Low=[99,99,100]),
                          index=pd.bdate_range(x["day"],periods=3))
        desk.settle(db,"TEST",bars.iloc[:2])
        assert desk.portfolio(db,"USD",x["day"])["positions"][0]["state"]=="open"
        desk.settle(db,"TEST",bars)
        book=desk.portfolio(db,"USD","2026-01-07")
        assert book["cash"]>100000 and not book["positions"]
        assert book["weekly"]==pytest.approx(book["cash"]-100000)
        assert book["daily"]==pytest.approx((110*.9995-101)*x["paper_qty"])
        assert desk.portfolio(db,"USD","2026-01-12")["weekly"]==0
        assert not desk.approved_scan("TEST",{})


def test_context_and_frozen_qa(monkeypatch):
    dates=pd.bdate_range("2024-01-01",periods=300)
    px=np.arange(300.)+100
    data=pd.DataFrame(dict(Open=px,High=px+2,Low=px-2,Close=px,Volume=200000),index=dates)
    day=str(dates[-1].date())
    x=desk.context("MSFT",day,data,data)
    assert x["relative"]==0 and len(x["bars"])==70
    with closing(desk.database()) as db:
        db.execute("INSERT INTO scans(ticker,state,day,result) VALUES('MSFT','done',?,?)",(day,json.dumps(x)))
    c=TestClient(api)
    assert c.get("/").status_code==200
    assert c.get("/desk").json()["market"][0]["breadth"]==1
    assert day in c.post("/desk/ask/1",json={"question":"trend"}).json()["answer"]
    assert "No orders" in desk.answer(1,"buy now")["answer"]
    with pytest.raises(ValueError):
        desk.context("MSFT",day,data.iloc[:-1],data)


def test_voice_callback(monkeypatch):
    c=TestClient(api)
    path="/voice/bolna/ask"
    payload={"question":"exposure","scan_id":1}
    monkeypatch.setenv("BOLNA_CALLBACK_SECRET","")
    assert c.post(path,json=payload).status_code==503
    monkeypatch.setenv("BOLNA_CALLBACK_SECRET","provider-test")
    get_settings.cache_clear()
    assert c.post(path,json=payload).status_code==401
    headers={"X-Bolna-Secret":"provider-test"}
    assert c.post(path,json=payload,headers=headers).status_code==404
    with closing(desk.database()) as db:
        x=dict(ticker="TEST",day="2026-01-05",currency="USD",exposure=dict(equity=100000,open_risk=46))
        db.execute("INSERT INTO scans(ticker,state,day,result) VALUES('TEST','done',?,?)",(x["day"],json.dumps(x)))
        db.commit()
    assert "46.00" in c.post(path,json=payload,headers=headers).json()["answer"]
