"""Reproducible daily data and walk-forward forecasts. No server, journal or dispatch calls."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..tools.patterns import benchmark_for_ticker
from ..tools.prediction import _meta_classifier, _strategy_evaluator, triple_barrier_outcome

SYMBOLS = ("AAPL", "NVDA", "RELIANCE.NS", "TCS.NS")
START, HOLDOUT, END = "2020-01-02", "2025-01-02", "2026-12-28"
HORIZON = 12
RAW = Path("data/v031")
OUT = Path("reports/v031")
NSE_URL = "https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_18032025.csv"
OHLC = ["Open", "High", "Low", "Close"]


def download(folder=RAW):
    """Make a new snapshot explicitly. Never replace the pinned data by default."""
    import yfinance as yf
    from curl_cffi import requests

    folder.mkdir(exist_ok=True, parents=True)
    for ticker in (*SYMBOLS, "^GSPC", "^NSEI"):
        path = folder / f"{ticker}.csv"
        if path.exists():
            continue
        d = yf.Ticker(ticker).history(start="2014-01-01", end="2026-12-29",
                                      interval="1d", auto_adjust=False, actions=True)
        if d.empty:
            raise ValueError(f"No history returned for {ticker}")
        d.index = d.index.tz_localize(None)
        d.to_csv(path)
    path = folder / "nse_20250318.csv"
    if not path.exists():
        response = requests.get(NSE_URL, timeout=45, impersonate="chrome")
        response.raise_for_status()
        d = pd.read_csv(io.BytesIO(response.content), skipinitialspace=True)
        d = d[d.SYMBOL.isin(["TCS", "RELIANCE"]) & (d.SERIES == "EQ")]
        if len(d) != 2:
            raise ValueError("Incomplete NSE correction")
        d.to_csv(path, index=False)


def prices(ticker: str, folder=RAW):
    path = folder / f"{ticker}.csv"
    raw = pd.read_csv(path, index_col="Date", parse_dates=["Date"])
    if not raw.index.is_monotonic_increasing or raw.index.has_duplicates:
        raise ValueError(f"Invalid date order for {ticker}")
    d = raw.loc["2014-01-01":END].copy()
    ratio = d["Adj Close"] / d.Close
    repairs, dropped = [], []
    if ticker.endswith(".NS") and d.loc["2025-03-18", "Volume"] == 0:
        archive = pd.read_csv(folder / "nse_20250318.csv").set_index("SYMBOL")
        row = archive.loc[ticker.split(".")[0]]
        if row.DATE1 != "18-Mar-2025" or not np.isclose(row.PREV_CLOSE, d.loc["2025-03-17", "Close"]):
            raise ValueError("Mismatched NSE correction")
        d.loc["2025-03-18", OHLC + ["Volume"]] = [
            row.OPEN_PRICE, row.HIGH_PRICE, row.LOW_PRICE, row.CLOSE_PRICE, row.TTL_TRD_QNTY
        ]
        repairs.append("2025-03-18")
    d[OHLC] = d[OHLC].mul(ratio, axis=0)
    if not ticker.startswith("^"):
        dropped = list(d.index[d.Volume == 0].strftime("%Y-%m-%d"))
        if set(dropped) - {"2014-04-24", "2014-10-15", "2026-01-15"}:
            raise ValueError(f"Unresolved zero-volume sessions {dropped}")
        d = d[d.Volume > 0]
    if (not np.isfinite(d[OHLC + ["Volume"]]).all().all() or (d[OHLC] <= 0).any().any()
            or (d.High < d[OHLC].max(axis=1)).any() or (d.Low > d[OHLC].min(axis=1)).any()
            or d.index[-1] != pd.Timestamp(END) or d.index[0].year != 2014):
        raise ValueError(f"Unusable data for {ticker}")
    audit = dict(ticker=ticker, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                 raw_rows=len(raw), used_rows=len(d), first=str(d.index[0].date()), last=END,
                 dividends=int((d.Dividends > 0).sum()), splits=int((d["Stock Splits"] > 0).sum()),
                 repaired=repairs, removed=dropped)
    return d[OHLC + ["Volume"]], audit


def training_set(history, first, decision):
    """Mature labels only, one open event per symbol. Skip the 130-bar feature warm-up."""
    selected = []
    next_allowed = first + 130
    for event in history:
        if event["idx"] < next_allowed or event["idx"] + HORIZON > decision:
            continue
        if event["exit_idx"] >= decision:
            continue
        selected.append(event)
        next_allowed = event["exit_idx"] + 1
    return selected


def signals(ticker, prices_df, benchmark):
    """Use the production feature and strategy functions on prefixes only.

    Train on rolling three-year per-symbol setup histories. Indicators use all available
    past bars so that the initialization does not jump as the training window rolls.
    """
    evaluate = _strategy_evaluator(prices_df, ticker, benchmark)
    history, rows = [], []
    dates = prices_df.index
    for i in range(130, len(dates) - 1):
        ev, x = evaluate(i)
        setup = ev["best_setup"]
        if setup is None or x is None:
            continue
        date = dates[i]
        if dates[i+1] >= pd.Timestamp(START) and setup["side"] == "LONG":
            first = dates.searchsorted(date - pd.DateOffset(years=3))
            train = training_set(history, first, i)
            y = [t["label"] for t in train]
            prob = None
            if len(train) >= 12 and len(set(y)) == 2:
                clf = _meta_classifier().fit([t["x"] for t in train], y)
                prob = float(clf.predict_proba([x])[0, 1])
            rows.append(dict(idx=i, ticker=ticker, signal=str(date.date()),
                             strategy=setup["name"], regime=ev["regime"]["regime"],
                             score=setup["confluence_score"], coverage=setup["data_completeness"],
                             reference=setup["entry"], stop=setup["stop_loss"], target=setup["target"],
                             train_n=len(train), probability=prob, base_rate=np.mean(y) if y else None,
                             last_train_exit=str(dates[train[-1]["exit_idx"]].date()) if y else None))
        # Outcomes are never features. They enter training only after the purge above.
        if i + HORIZON < len(dates):
            outcome = triple_barrier_outcome(prices_df, i, setup["side"], setup["entry"],
                                              setup["stop_loss"], setup["target"], HORIZON)
            history.append(dict(idx=i, x=x, exit_idx=outcome["exit_idx"], label=outcome["label"]))
    return pd.DataFrame(rows)


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    audits = {}
    for ticker in SYMBOLS:
        bench = benchmark_for_ticker(ticker)
        df, audits[ticker] = prices(ticker)
        index, audits[bench] = prices(bench)
        missing = df.loc[START:].index.difference(index.index)
        audits[ticker]["benchmark_missing"] = list(missing.strftime("%Y-%m-%d"))
        print(ticker, "preparing setups", flush=True)
        result = signals(ticker, df, index)
        result.to_csv(OUT / f"{ticker}_signals.csv", index=False)
        print(ticker, len(result), "long signals", flush=True)
    (OUT / "sources.json").write_text(json.dumps(audits, indent=2), encoding="utf8")


if __name__ == "__main__":
    build()
