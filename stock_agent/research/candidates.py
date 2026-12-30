"""Prepare the v0.3.2 data snapshot and individual original strategy triggers."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .history import END, START, OUT as PREVIOUS, SYMBOLS, prices
from ..tools.patterns import benchmark_for_ticker
from ..tools.prediction import _strategy_evaluator

OUT = Path("reports/v032")
SECTOR_DATA = Path("data/v032")
SECTORS = {"AAPL":"XLK", "NVDA":"SMH", "RELIANCE.NS":"^CNXENERGY", "TCS.NS":"^CNXIT"}


def download_sectors():
    import yfinance as yf

    SECTOR_DATA.mkdir(parents=True, exist_ok=True)
    for symbol in SECTORS.values():
        path = SECTOR_DATA / f"{symbol}.csv"
        if path.exists():
            continue
        d = yf.Ticker(symbol).history(start="2014-01-01", end="2026-12-29", interval="1d",
                                       auto_adjust=False, actions=True)
        if d.empty:
            raise ValueError(f"No sector history for {symbol}")
        d.index = d.index.tz_localize(None)
        d.to_csv(path)


def inputs(ticker):
    bench = benchmark_for_ticker(ticker)
    sector = SECTORS[ticker]
    df, audit = prices(ticker)
    idx, idx_audit = prices(bench)
    previous = json.loads((PREVIOUS/"sources.json").read_text())
    for symbol, source in ((ticker, audit), (bench, idx_audit)):
        if source["sha256"] != previous[symbol]["sha256"]:
            raise ValueError(f"{symbol} changed since v0.3.1. Rebuild the baseline first.")
    path = SECTOR_DATA / f"{sector}.csv"
    raw = pd.read_csv(path, parse_dates=["Date"], index_col="Date")["Adj Close"]
    if (not raw.index.is_monotonic_increasing or raw.index.has_duplicates or
            not np.isfinite(raw).all() or (raw <= 0).any() or END not in raw.index):
        raise ValueError(f"Invalid history for {sector}")
    aligned = raw.reindex(df.index)
    missing = aligned.loc[START:END].isna()
    dates = missing[missing].index.strftime("%Y-%m-%d").tolist()
    audit.update(sector=sector, sector_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                 sector_missing=dates, sector_rows=len(raw), benchmark=bench,
                 benchmark_sha256=idx_audit["sha256"],
                 adjusted_sha256=hashlib.sha256(df.to_csv().encode()).hexdigest())
    return df, idx, aligned, audit


def original(ticker, df, benchmark):
    """Get all triggers, including cases that lost the original best-setup tie break."""
    evaluate = _strategy_evaluator(df, ticker, benchmark)
    rows = []
    for i in range(df.index.get_loc(START)-1, len(df)-1):
        ev, _ = evaluate(i)
        for s in ev["strategies"]:
            if not s["triggered"] or s["side"] != "LONG":
                continue
            rows.append(dict(idx=i, signal=ev["as_of_date"], strategy=s["name"],
                             branch=s.get("trigger_type", s["name"]), reference=s["entry"],
                             stop=s["stop_loss"], target=s["target"], selected=s==ev["best_setup"]))
    all_long = pd.DataFrame(rows)
    saved = pd.read_csv(PREVIOUS / f"{ticker}_signals.csv")
    cols = ["idx","signal","strategy","reference","stop","target"]
    selected = all_long.loc[all_long.selected, cols].reset_index(drop=True)
    pd.testing.assert_frame_equal(selected, saved[cols], check_exact=False, atol=1e-8, rtol=0)
    return all_long


def build():
    OUT.mkdir(exist_ok=True, parents=True)
    audits = {}
    for ticker in SYMBOLS:
        print("Reconstructing", ticker, flush=True)
        df, idx, _, audits[ticker] = inputs(ticker)
        data = original(ticker, df, idx)
        data.to_csv(OUT/f"{ticker}_triggers.csv", index=False)
        print(ticker, len(data), "individual long setups,", data.selected.sum(), "baseline matches", flush=True)
    (OUT/"sources.json").write_text(json.dumps(audits, indent=2), encoding="utf8")


if __name__ == "__main__":
    build()
