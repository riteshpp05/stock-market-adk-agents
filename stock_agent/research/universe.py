"""Frozen v0.3.3 research sample, selected before model fitting."""
from pathlib import Path

import pandas as pd

from .history import SYMBOLS, prices, NSE_URL

RAW = Path("data/v033")
OUT = Path("reports/v033")
TRAIN = """MSFT AMZN GOOGL META JPM BAC XOM CVX WMT COST KO PEP JNJ MRK CAT IBM
HDFCBANK.NS ICICIBANK.NS INFY.NS WIPRO.NS SBIN.NS AXISBANK.NS ITC.NS HINDUNILVR.NS
LT.NS MARUTI.NS M&M.NS SUNPHARMA.NS CIPLA.NS TATASTEEL.NS ONGC.NS BHARTIARTL.NS""".split()
UNSEEN = "AMD ORCL DIS GS HCLTECH.NS KOTAKBANK.NS TITAN.NS ASIANPAINT.NS".split()


def download():
    import io
    from curl_cffi import requests
    import yfinance as yf
    RAW.mkdir(exist_ok=True, parents=True)
    archive = RAW/"nse_20250318.csv"
    if not archive.exists():
        response = requests.get(NSE_URL,timeout=40,impersonate="chrome")
        response.raise_for_status()
        quotes = pd.read_csv(io.BytesIO(response.content),skipinitialspace=True)
        names = [t[:-3] for t in TRAIN+UNSEEN if t.endswith(".NS")]
        quotes = quotes[(quotes.SERIES=="EQ") & quotes.SYMBOL.isin(names)]
        if len(quotes)!=len(names):
            raise ValueError("Incomplete NSE archive")
        quotes.to_csv(archive,index=False)
    for ticker in TRAIN + UNSEEN:
        path = RAW/f"{ticker}.csv"
        if path.exists():
            continue
        data = yf.Ticker(ticker).history(start="2014-01-01", end="2026-12-29", auto_adjust=False)
        if data.empty:
            print("Missing", ticker)
            continue
        data.index = data.index.tz_localize(None)
        data.to_csv(path)
        print(ticker,len(data),flush=True)


def bars(ticker, folder=RAW):
    if ticker in SYMBOLS:
        return prices(ticker)[0], []
    raw = pd.read_csv(folder/f"{ticker}.csv",index_col="Date",parse_dates=["Date"])
    day = "2025-03-18"
    if ticker.endswith(".NS") and raw.loc[day,"Volume"]==0:
        row = pd.read_csv(folder/"nse_20250318.csv").set_index("SYMBOL").loc[ticker[:-3]]
        ratio = raw.loc[day,"Adj Close"]/raw.loc[day,"Close"]
        scale = raw.loc["2025-03-17","Close"]/row.PREV_CLOSE
        if row.DATE1!="18-Mar-2025" or scale<=0:
            raise ValueError("Mismatched correction")
        raw.loc[day,["Open","High","Low","Close","Adj Close","Volume"]] = [
            row.OPEN_PRICE*scale,row.HIGH_PRICE*scale,row.LOW_PRICE*scale,
            row.CLOSE_PRICE*scale,row.CLOSE_PRICE*scale*ratio,round(row.TTL_TRD_QNTY/scale)]
    bad = raw.Volume.le(0) | raw[["Open","High","Low","Close","Adj Close","Volume"]].isna().any(axis=1)
    df = raw.loc[~bad,["Open","High","Low","Close","Volume"]].copy()
    cols = ["Open","High","Low","Close"]
    df[cols] = df[cols].mul(raw.loc[~bad,"Adj Close"]/df.Close,axis=0)
    if not df.index.is_monotonic_increasing or df.index.has_duplicates or (df[cols] <= 0).any().any():
        raise ValueError(ticker)
    return df, list(raw.index[bad].strftime("%Y-%m-%d"))


if __name__ == "__main__":
    download()
