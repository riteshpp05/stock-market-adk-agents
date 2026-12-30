"""Read-only NSE daily archive supplement and dated institutional observations."""
from functools import lru_cache
import io
import logging

import numpy as np
import pandas as pd

LOG=logging.getLogger(__name__)
FLOW="https://www.nseindia.com/api/fiidiiTradeReact"


def get(url):
    from curl_cffi import requests
    r=requests.get(url,impersonate="chrome",timeout=12)
    r.raise_for_status()
    return r


@lru_cache(maxsize=4)
def daily(day):
    dt=pd.Timestamp(day)
    url=f"https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_{dt:%d%m%Y}.csv"
    raw=pd.read_csv(io.BytesIO(get(url).content),skipinitialspace=True)
    rows=raw[raw.SERIES=="EQ"].set_index("SYMBOL")
    if rows.empty or not rows.index.is_unique or not (pd.to_datetime(rows.DATE1,format="%d-%b-%Y")==dt).all():
        raise ValueError("NSE session mismatch")
    return rows,url


@lru_cache(maxsize=4)
def flows(day):
    data={}
    for row in get(FLOW).json():
        if pd.to_datetime(row["date"],format="%d-%b-%Y")!=pd.Timestamp(day):
            continue
        net=float(row["netValue"])
        if np.isfinite(net) and abs(float(row["buyValue"])-float(row["sellValue"])-net)<.03:
            data[row["category"]]=net
    return data


def supplement(ticker,day,df,benchmark):
    info={}
    if not ticker.endswith(".NS"):
        return df,info
    try:
        rows,url=daily(day)
        row=rows.loc[ticker[:-3]]
        info.update(date=day,archive=url)
        delivery=pd.to_numeric(row.DELIV_PER,errors="coerce")
        if 0<=delivery<=100:
            info["delivery_pct"]=float(delivery)
        history=benchmark.loc[:day]
        if (len(history)>=2 and len(df)>0 and df.index[-1]==history.index[-2]
                and history.index[-1]==pd.Timestamp(day)
                and np.isclose(df.Close.iloc[-1],float(row.PREV_CLOSE),rtol=.0001,atol=.01)):
            quote=[float(row[k]) for k in ("OPEN_PRICE","HIGH_PRICE","LOW_PRICE","CLOSE_PRICE","TTL_TRD_QNTY")]
            if np.isfinite(quote).all() and min(quote)>0 and quote[1]>=max(quote[:4]) and quote[2]<=min(quote[:4]):
                df=df.copy()
                df.loc[pd.Timestamp(day),["Open","High","Low","Close","Volume"]]=quote
                info["supplemented"]=True
    except (KeyError,ValueError,TypeError,IndexError):
        info["archive_check"]="unavailable"
    except Exception as exc:
        LOG.warning("NSE daily unavailable %s",type(exc).__name__)
    try:
        data=flows(day)
        if data:
            info.update(institutional_net=data,flow_source=FLOW)
    except Exception as exc:
        LOG.warning("NSE flows unavailable %s",type(exc).__name__)
    return df,info
