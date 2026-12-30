"""Persistent paper-only research desk. Worker has no delivery or brokerage tools."""
from __future__ import annotations

import hashlib
import json
import time
from contextlib import closing
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pandas_market_calendars as calendars

from .tools.alerts import _connect, manage_watchlist
from .tools.entries import EntryPlan, local_leg_bps
from .tools.market_data import fetch_history_df, normalize_ticker, get_fundamentals
from .tools.news import fetch_stock_news
from .tools.strategies import evaluate_three_strategies_df
from . import observation, exchange

ROOT = Path(__file__).resolve().parent.parent
LISTS = ROOT/"stock_agent"/"universes"
GROUPS = ("nifty50","niftynext50","nifty500","niftybank","sp500","nasdaq100")
CORE = ["AAPL","NVDA","RELIANCE.NS","TCS.NS"]
SECTORS = ["XLK","XLF","XLY","XLE","XLV","XLC","XLI","XLU","XLP","XLRE","XLB","^CNXIT","^CNXENERGY"]


def read_json(path, default):
    return json.loads(path.read_text(encoding="utf8")) if path.exists() else default


@lru_cache
def catalog():
    return {key:read_json(LISTS/f"{key}.json",{}) for key in GROUPS}


def universe(key):
    if key=="watchlist":
        return [r["ticker"] for r in manage_watchlist("list")["watchlist"]]
    if key=="core":
        return CORE
    if key=="sectors":
        return SECTORS
    if key not in GROUPS:
        raise ValueError("Unknown universe")
    return list(catalog()[key])


def india(t):
    return t.endswith((".NS",".BO")) or t.startswith("^CNX") or t=="^NSEI"


@lru_cache(maxsize=16)
def schedule(exchange, day):
    dt = pd.Timestamp(day)
    return calendars.get_calendar(exchange).schedule(dt-pd.Timedelta(days=15),dt+pd.Timedelta(days=15))


def session(ticker, now=None):
    now = pd.Timestamp.now(tz="UTC") if now is None else now
    table = schedule("NSE" if india(ticker) else "NYSE",str(now.date()))
    done = table[table.market_close+pd.Timedelta(minutes=10)<=now]
    day = done.index[-1]
    return str(day.date()), table[table.index>day].market_open.iloc[0]


def database():
    db = _connect()
    db.executescript("""
    CREATE TABLE IF NOT EXISTS scans(
      id INTEGER PRIMARY KEY, token TEXT UNIQUE, ticker TEXT, day TEXT, source TEXT,
      state TEXT, attempts INTEGER DEFAULT 0, ready REAL, result TEXT, error TEXT);
    CREATE INDEX IF NOT EXISTS scan_state ON scans(state,ready);
    CREATE TABLE IF NOT EXISTS outlook(
        ticker TEXT, signal TEXT, base REAL, prob REAL, version TEXT, actual INTEGER,
        resolved TEXT, PRIMARY KEY(ticker,signal));
    CREATE TABLE IF NOT EXISTS paper_changes(
      holding INTEGER, day TEXT, pnl REAL, PRIMARY KEY(holding,day));
    CREATE TABLE IF NOT EXISTS holdings(
      id INTEGER PRIMARY KEY, ticker TEXT, currency TEXT, sector TEXT, signal TEXT,
      qty INTEGER, price REAL, stop REAL, target REAL, mark REAL, state TEXT,
      filled TEXT, closed TEXT, pnl REAL DEFAULT 0, UNIQUE(ticker,signal));
    """)
    return db


def enqueue(symbols,source,nonce="",now=None):
    jobs=[]
    sessions={}
    for t in dict.fromkeys(map(normalize_ticker,symbols)):
        if india(t) not in sessions:
            sessions[india(t)] = session(t,now)
        day,_ = sessions[india(t)]
        token=hashlib.sha256(f"{t}|{day}|{source}|{nonce}".encode()).hexdigest()
        jobs.append((token,t,day,source,time.time()))
    with closing(database()) as db:
        db.execute("BEGIN IMMEDIATE")
        if source=="webhook" and db.execute(
                "SELECT count(*) FROM scans WHERE source='webhook' AND ready>?",(time.time()-60,)).fetchone()[0]>=60:
            db.rollback()
            raise ValueError("Webhook rate limit")
        db.executemany("INSERT OR IGNORE INTO scans(token,ticker,day,source,state,ready) VALUES(?,?,?,?,'queued',?)",jobs)
        count=db.total_changes
        db.commit()
    return {"status":"queued","added":count,"duplicates":len(jobs)-count}


def schedule_scans(groups):
    with closing(database()) as db:
        names=[r[0] for r in db.execute("SELECT DISTINCT ticker FROM holdings WHERE state IN ('open','pending')")]
    for group in groups.split(","):
        if group.strip():
            names.extend(universe(group.strip()))
    return enqueue(names,"scheduled")


def claim(db):
    now=time.time()
    db.execute("BEGIN IMMEDIATE")
    db.execute("UPDATE scans SET state='dead',error='Worker timeout' WHERE state='running' AND ready<? AND attempts>=3",(now,))
    row=db.execute("""SELECT * FROM scans WHERE state IN ('queued','running') AND ready<=?
                      ORDER BY (source='webhook') DESC,(source='repair') DESC,attempts DESC,id LIMIT 1""",(now,)).fetchone()
    if row:
        db.execute("UPDATE scans SET state='running',attempts=attempts+1,ready=? WHERE id=?",(now+600,row["id"]))
    db.commit()
    return row


def bias(s, span):
    return "up" if len(s)>=span and s.iloc[-1]>s.ewm(span=span,adjust=False).mean().iloc[-1] else "down" if len(s)>=span else "unknown"


def context(t,day,df,benchmark,deep=False):
    df=df.loc[:day].copy()
    benchmark=benchmark.loc[:day]
    if len(df)<210 or len(benchmark)<210 or any(str(d.index[-1].date())!=day for d in (df,benchmark)):
        raise ValueError("Stale market or benchmark history")
    if not df.index.is_unique or not df.index.is_monotonic_increasing or not benchmark.index.is_unique:
        raise ValueError("Invalid session ordering")
    if not np.isfinite(df.Volume).all() or (df.Volume<0).any():
        raise ValueError("Invalid volume")
    if not benchmark.tail(13).index.isin(df.index).all():
        raise ValueError("Missing recent session")
    px=df[["Open","High","Low","Close"]]
    if (not np.isfinite(px).all().all() or (px<=0).any().any() or
            (px.High<px.max(axis=1)).any() or (px.Low>px.min(axis=1)).any()):
        raise ValueError("Invalid price bars")
    c,v=df.Close,df.Volume
    daily=c.pct_change()
    turnover=float((c*v).tail(20).median())
    reasons=[]
    if not np.isfinite(turnover) or turnover<(50_000_000 if india(t) else 1_000_000) or v.iloc[-1]<=0:
        reasons.append("Low liquidity or missing volume")
    if abs(daily.iloc[-1])>.25:
        reasons.append("Extreme price change requires action review")
    b=benchmark.Close.reindex(c.index)
    if pd.isna(b.iloc[-64]):
        raise ValueError("Missing benchmark comparison date")
    rel=100*(c.iloc[-1]/c.iloc[-64]-b.iloc[-1]/b.iloc[-64])
    bars=[]
    for d,r in df.tail(70).iterrows():
        bars.append([str(d.date()),*[round(float(r[k]),4) for k in ["Open","High","Low","Close","Volume"]]])
    market="INR" if india(t) else "USD"
    sector=next((mapping[t] for mapping in catalog().values() if t in mapping and mapping[t]!="Unknown"),"Unknown")
    trends={"day":bias(c,20),"week":bias(c.groupby(c.index.to_period("W")).last().iloc[:-1],20),
            "month":bias(c.groupby(c.index.to_period("M")).last().iloc[:-1],10)}
    anchor=df.tail(63)
    typical=(anchor.High+anchor.Low+anchor.Close)/3
    hist,edges=np.histogram(typical,bins=16,weights=anchor.Volume)
    obv=np.sign(c.diff())*v
    ad=((2*c-df.Low-df.High)/(df.High-df.Low).replace(0,np.nan))*v
    ev=evaluate_three_strategies_df(df,t,benchmark_df=benchmark) if not reasons else {}
    setup=ev.get("best_setup")
    if not setup:
        reasons.append("No qualifying strategy")
    elif setup["side"]!="LONG":
        reasons.append("Long-only paper desk")
    elif ev["regime"]["regime"] in ("CHOPPY","TRENDING_DOWN") or not ev["regime"]["benchmark_above_sma200"]:
        reasons.append("Regime or benchmark veto")
    if sector=="Unknown" or t in SECTORS:
        reasons.append("No corporate sector classification")
    news,financial={},{}
    if deep:
        for interval in ("1h","15m"):
            try:
                series=fetch_history_df(t,"1mo",interval).loc[:day].Close
                trends[interval]=bias(series,20) if str(series.index[-1].date())==day else "stale"
            except Exception:
                trends[interval]="unavailable"
        financial=get_fundamentals(t)
        news=fetch_stock_news(t,max_items=6)
    volatility=None
    if deep:
        try:
            vol=fetch_history_df("^INDIAVIX" if india(t) else "^VIX","1mo","1d").loc[:day]
            if str(vol.index[-1].date())==day and np.isfinite(vol.Close.iloc[-1]):
                volatility=float(vol.Close.iloc[-1])
        except Exception:
            pass
        if volatility is None or volatility>=35:
            reasons.append("Volatility index missing or elevated")
    if not news.get("article_count") or not financial.get("applicable"):
        reasons.append("Event or company evidence unavailable")
    catalysts=[str(k) for k,n in news.get("top_catalysts",[]) if n]
    if any(k in " ".join(catalysts).lower() for k in ("earn","regulat","litigation","fraud")):
        reasons.append("Material news event")
    events=read_json(Path("data/events.json"),read_json(LISTS/"events.json",[]))
    upcoming=[e for e in events if e["ticker"] in (t,market,"*") and
              0 <= (pd.Timestamp(e["date"])-pd.Timestamp(day)).days <= 3]
    if upcoming:
        reasons.append("Upcoming event within three days")
    if setup and setup["side"]=="LONG":
        try:
            setup["entry_plan"]=EntryPlan(setup["entry"],setup["stop_loss"],setup["target"],local_leg_bps(t)).describe()
        except ValueError as exc:
            reasons.append(str(exc))
    bull=["Above SMA50"] if c.iloc[-1]>c.tail(50).mean() else []
    bear=[] if bull else ["Below SMA50"]
    (bull if rel>0 else bear).append(f"63-session relative strength {rel:+.2f} pp")
    (bull if obv.tail(20).sum()>0 else bear).append("Volume flow "+("positive" if obv.tail(20).sum()>0 else "weak"))
    return dict(ticker=t,day=day,sector=sector,currency=market,close=float(c.iloc[-1]),relative=round(rel,2),
                bull=bull,bear=bear,volatility=volatility,events=upcoming,
                change=float(daily.iloc[-1]),above50=bool(c.iloc[-1]>c.tail(50).mean()),turnover=turnover,trends=trends,
                rvol=round(float(v.iloc[-1]/max(1,v.tail(20).mean())),2),
                vwap63=round(float((typical*anchor.Volume).sum()/max(1,anchor.Volume.sum())),2),
                volume_node=round(float(edges[hist.argmax():hist.argmax()+2].mean()),2),
                obv20=float(obv.tail(20).sum()),ad20=float(ad.tail(20).sum()),
                divergence=bool((c.iloc[-1]-c.iloc[-21])*obv.tail(20).sum()<0),
                regime=ev.get("regime",{}),setup=setup,strategies=ev.get("strategies",[]),
                financial=financial.get("metrics",{}),sentiment=news.get("sentiment_bias"),
                headlines=news.get("articles",[]),catalysts=catalysts,bars=bars,reasons=reasons,
                source="Yahoo Finance · adjusted prices",model="desk-0.9")


def portfolio(db,currency,day):
    rows=[dict(x) for x in db.execute("SELECT * FROM holdings WHERE currency=?",(currency,))]
    initial=1_000_000 if currency=="INR" else 100_000
    held=[r for r in rows if r["state"] in ("pending","open")]
    done=[r for r in rows if r["state"]=="closed"]
    realized=sum(r["pnl"] for r in done)
    floating=sum((r["mark"]-r["price"]*(1+local_leg_bps(r["ticker"])/10000))*r["qty"]
                 for r in held if r["state"]=="open")
    cash=initial+realized-sum(r["price"]*r["qty"]*(1.02 if r["state"]=="pending" else 1)*
                             (1+local_leg_bps(r["ticker"])/10000) for r in held)
    gross=sum(r["mark"]*r["qty"] for r in held)
    risk=0
    for r in held:
        fee=local_leg_bps(r["ticker"])/10000
        basis=r["price"]*(1.02 if r["state"]=="pending" else 1)
        risk+=max(0,basis*(1+fee)-r["stop"]*(1-fee))*r["qty"]
    week=str((pd.Timestamp(day)-pd.Timedelta(days=pd.Timestamp(day).weekday())).date())
    daily,weekly=db.execute("""SELECT COALESCE(SUM(CASE WHEN c.day=? THEN c.pnl END),0),
                  COALESCE(SUM(c.pnl),0) FROM paper_changes c JOIN holdings h ON h.id=c.holding
                  WHERE h.currency=? AND c.day BETWEEN ? AND ?""",(day,currency,week,day)).fetchone()
    return dict(currency=currency,initial=initial,cash=cash,equity=initial+realized+floating,
                realized=realized,open_risk=risk,stress_5pct=-.05*gross,positions=held,
                daily=daily,weekly=weekly)


def settle(db,t,df):
    from .tools.prediction import triple_barrier_outcome
    for r in db.execute("SELECT * FROM holdings WHERE ticker=? AND state IN ('pending','open')",(t,)).fetchall():
        bars=df.loc[r["signal"]:]
        if len(bars)<2 or str(bars.index[0].date())!=r["signal"]:
            continue
        ref=float(r["price"]) if r["state"]=="pending" else json.loads(db.execute(
            "SELECT result FROM scans WHERE ticker=? AND day=? AND state='done' ORDER BY id LIMIT 1",
            (t,r["signal"])).fetchone()[0])["close"]
        scale=float(bars.Close.iloc[0])/ref
        plan=EntryPlan(ref,r["stop"],r["target"],local_leg_bps(t))
        fill=float(bars.Open.iloc[1])/scale if r["state"]=="pending" else r["price"]
        if plan.check(fill)[0]!="FILLED":
            db.execute("UPDATE holdings SET state='missed' WHERE id=?",(r["id"],))
            continue
        result=triple_barrier_outcome(bars,0,"LONG",fill*scale,r["stop"]*scale,r["target"]*scale,12)
        closed=result["exit_reason"]!="TIMEOUT" or len(bars)>12
        fee=plan.leg_bps/10000
        cost=fill*(1+fee)
        marks=bars.Close.iloc[1:result["exit_idx"]+1].to_numpy(dtype=float)/scale
        if closed:
            marks[-1]=result["exit_price"]/scale*(1-fee)
        profit=float((marks[-1]-cost)*r["qty"]) if closed else 0
        changes=np.diff(np.r_[cost,marks])*r["qty"]
        db.executemany("INSERT OR REPLACE INTO paper_changes VALUES(?,?,?)",
                       [(r["id"],str(d.date()),float(change)) for d,change in zip(bars.index[1:],changes)])
        db.execute("""UPDATE holdings SET price=?,mark=?,state=?,filled=?,closed=?,pnl=? WHERE id=?""",
                   (fill,float(bars.Close.iloc[-1])/scale,"closed" if closed else "open",str(bars.index[1].date()),
                    str(bars.index[result["exit_idx"]].date()) if closed else None,profit,r["id"]))


def reserve(db,x):
    book=portfolio(db,x["currency"],x["day"])
    equity=book["equity"]
    if x["reasons"]:
        return
    t,s=x["ticker"],x["setup"]
    limit=s["entry_plan"]["max_open"]
    fee=local_leg_bps(t)/10000
    risk=limit*(1+fee)-s["stop_loss"]*(1-fee)
    available=min(.1*equity,book["cash"]/(1+local_leg_bps(t)/10000),.001*x["turnover"])
    sector=sum(p["qty"]*p["mark"] for p in book["positions"] if p["sector"]==x["sector"])
    qty=int(min(.005*equity/risk,available/limit,(.25*equity-sector)/limit,
                (.02*equity-book["open_risk"])/risk))
    if qty<1 or book["daily"]<=-.02*equity or book["weekly"]<=-.04*equity:
        x["reasons"].append("Exposure or loss budget exhausted")
        return
    def returns(bars):
        return pd.Series({b[0]:b[4] for b in bars}).pct_change()
    for p in book["positions"]:
        other=db.execute("SELECT result FROM scans WHERE ticker=? AND state='done' ORDER BY id DESC LIMIT 1",
                         (p["ticker"],)).fetchone()
        corr=returns(x["bars"]).corr(returns(json.loads(other[0])["bars"]),min_periods=30) if other else None
        if p["ticker"]==t or corr is None or not np.isfinite(corr) or corr>.8:
            x["reasons"].append("Existing or correlated position, or insufficient paired history")
            return
    cur=db.execute("""INSERT OR IGNORE INTO holdings(ticker,currency,sector,signal,qty,price,stop,target,mark,state)
                      VALUES(?,?,?,?,?,?,?,?,?,'pending')""",
                   (t,x["currency"],x["sector"],x["day"],qty,x["close"],s["stop_loss"],s["target"],x["close"]))
    if cur.rowcount:
        x["paper_qty"]=qty
    else:
        x["reasons"].append("Already evaluated")


def process():
    with closing(database()) as db:
        job=claim(db)
        if not job:
            return False
        t,day=job["ticker"],job["day"]
        try:
            df=fetch_history_df(t,"2y","1d").loc[:day]
            idx=fetch_history_df("^NSEI" if india(t) else "^GSPC","2y","1d")
            df,official=exchange.supplement(t,day,df,idx)
            x=context(t,day,df,idx)
            if t in CORE or (x["setup"] and x["reasons"]==["Event or company evidence unavailable"]):
                x=context(t,day,df,idx,True)
            x["official"]=official
            if official.get("supplemented"):
                x["source"]+=" · latest session from NSE"
            current,opening=session(t)
            expired=opening<=pd.Timestamp.now(tz="UTC") or current!=day
            if expired:
                x["reasons"].append("Opening expired")
            x["recorded"]=pd.Timestamp.now(tz="UTC").isoformat()
            x["outlook"]=None if expired else observation.forecast(df.Close)
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT attempts FROM scans WHERE id=?",(job["id"],)).fetchone()[0]!=job["attempts"]+1:
                db.rollback()
                return True
            settle(db,t,df)
            observation.record(db,t,df,day,x["outlook"])
            reserve(db,x)
            book=portfolio(db,x["currency"],day)
            x["exposure"]={k:book[k] for k in ("equity","open_risk","cash","daily","weekly")}
            report=read_json(ROOT/"reports/v034/release.json",{})
            if report.get("metrics"):
                count=sum(m["trades"] for k,m in report["metrics"].items() if k.endswith("_cal"))
                x["history"]=f"{report['events']} replay events. {count} calibrated selections across models at 58 percent. Release {report['release']}."
            db.execute("UPDATE scans SET result=?,state='done',error=NULL WHERE id=?",
                       (json.dumps(x,allow_nan=False,default=str),job["id"]))
            db.commit()
        except Exception as exc:
            db.rollback()
            db.execute("UPDATE scans SET state=?,error=?,ready=? WHERE id=? AND attempts=?",
                       ("dead" if job["attempts"]>=2 else "queued",type(exc).__name__,time.time()+60,job["id"],job["attempts"]+1))
        return True


def state():
    with closing(database()) as db:
        rows=db.execute("""SELECT * FROM scans WHERE id IN (SELECT max(id) FROM scans WHERE state='done'
                        GROUP BY ticker) ORDER BY day DESC,id DESC""").fetchall()
        items=[dict(json.loads(r["result"]),id=r["id"]) for r in rows]
        summary=[]
        for currency in ("USD","INR"):
            pool=[x for x in items if x["currency"]==currency]
            if not pool: continue
            latest=max(x["day"] for x in pool)
            data=pd.DataFrame([x for x in pool if x["day"]==latest])
            change=data.get("change",pd.Series(dtype=float))
            summary.append(dict(day=latest,currency=currency,n=len(data),breadth=float(data.above50.mean()),
                            advances=int((change>0).sum()),declines=int((change<0).sum()),
                            sectors=data.groupby("sector").relative.mean().sort_values(ascending=False).round(2).to_dict()))
        return dict(items=items,market=summary,observation=observation.summary(db),queue={r[0]:r[1] for r in db.execute(
            "SELECT state,count(*) FROM scans GROUP BY state")},
            errors=[dict(r) for r in db.execute("SELECT id,ticker,error FROM scans WHERE state='dead' ORDER BY id DESC LIMIT 10")],
            portfolios=[portfolio(db,c,str(pd.Timestamp.now().date())) for c in ("USD","INR")],
            groups=["watchlist","core","sectors",*GROUPS],release=read_json(ROOT/"reports/v034/release.json",{"release":"BLOCKED"}))


def approved_scan(ticker,decision):
    if read_json(ROOT/"reports/v034/release.json",{}).get("release")!="APPROVED":
        return None
    with closing(database()) as db:
        row=db.execute("SELECT id,result FROM scans WHERE ticker=? AND day=? AND state='done' ORDER BY id DESC LIMIT 1",
                       (ticker,decision["as_of_date"])).fetchone()
    if not row:
        return None
    x=json.loads(row["result"])
    if x["reasons"] or not x.get("paper_qty") or not x["setup"]:
        return None
    if all(x["setup"][k]==decision[k] for k in ("side","name","entry","stop_loss","target")):
        return row["id"]


def answer(scan_id,question):
    with closing(database()) as db:
        row=db.execute("SELECT result FROM scans WHERE id=? AND state='done'",(scan_id,)).fetchone()
    if not row:
        raise ValueError("Unknown scan")
    x=json.loads(row[0])
    q=question.lower()
    setup=x.get("setup") or {}
    prefix=f"{x['ticker']} on {x['day']}. "
    if any(k in q for k in ("risk","why","reject","reason")):
        body=", ".join(x["reasons"]) or "Paper candidate only. Opening gaps can exceed the assumed stop."
    elif any(k in q for k in ("news","event")):
        body="Catalysts: "+(", ".join(x["catalysts"]) or "No verified catalyst data.")
    elif any(k in q for k in ("histor","backtest","validation")):
        body=x.get("history","Historical results unavailable in this record.")
    elif "exposure" in q:
        book=x.get("exposure")
        body=(f"Paper equity {book['equity']:.2f} {x['currency']}, open risk {book['open_risk']:.2f}."
              if book else "Exposure unavailable in this record.")
    elif any(k in q for k in ("size","position","quantity")):
        body=f"Paper quantity at decision: {x.get('paper_qty',0)}."
    elif any(k in q for k in ("bull","bear","evidence","case")):
        body="Bull case: "+", ".join(x["bull"])+". Bear case: "+", ".join(x["bear"])
    elif any(k in q for k in ("market","trend","sector")):
        body=f"{x['sector']}. Daily trend {x['trends']['day']}. Relative performance {x['relative']} percentage points."
    elif any(k in q for k in ("entry","stop","target","setup","invalid")):
        body=(f"{setup['name']}. Reference {setup['entry']}, stop {setup['stop_loss']}, target {setup['target']}."
              if setup else "No setup in this record.")
    else:
        body="Ask about setup, risk, position size, market trend or news. No orders are supported."
    return {"id":scan_id,"answer":prefix+body}
