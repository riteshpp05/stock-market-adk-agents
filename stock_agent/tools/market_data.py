from __future__ import annotations

import re
import threading
import time
from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf

TICKER_PATTERN = re.compile(r"^(?:[A-Z0-9^][A-Z0-9.\-=]{0,19}|[A-Z0-9]+&[A-Z0-9]+\.NS)$")

_TV_EXCHANGE_MAP = {
    "NMS": "NASDAQ",
    "NGM": "NASDAQ",
    "NCM": "NASDAQ",
    "NASDAQ": "NASDAQ",
    "NYQ": "NYSE",
    "NYSE": "NYSE",
    "ASE": "AMEX",
    "PCX": "AMEX",
    "NSI": "NSE",
    "NSE": "NSE",
    "BSE": "BSE",
    "BOM": "BSE",
}

_CACHE_TTL_SECONDS = 60.0
_cache_lock = threading.Lock()
_history_cache: dict[tuple[str, str, str], tuple[float, pd.DataFrame]] = {}
_info_cache: dict[str, tuple[float, dict[str, Any]]] = {}


def clear_market_cache() -> None:
    """Clear in-memory Yahoo Finance TTL caches (useful for tests)."""
    with _cache_lock:
        _history_cache.clear()
        _info_cache.clear()


def normalize_ticker(ticker: str) -> str:
    cleaned = ticker.strip().upper()
    if not TICKER_PATTERN.match(cleaned):
        raise ValueError(
            f"Invalid ticker format '{ticker}'. Use symbols like AAPL, NVDA, RELIANCE.NS, BTC-USD, or ^NSEI."
        )
    return cleaned


def infer_tradingview_mapping(ticker: str, info: dict[str, Any] | None = None) -> tuple[str, str, str]:
    """Return (tv_symbol, tv_exchange, tv_screener) for tradingview-ta."""
    symbol = normalize_ticker(ticker)
    if symbol.endswith(".NS"):
        return symbol[:-3], "NSE", "india"
    if symbol.endswith(".BO"):
        return symbol[:-3], "BSE", "india"
    if symbol.endswith("-USD"):
        base = symbol[:-4]
        return f"{base}USDT", "BINANCE", "crypto"

    raw_exchange = str((info or {}).get("exchange") or "").upper()
    exchange = _TV_EXCHANGE_MAP.get(raw_exchange, "NASDAQ")
    screener = "india" if exchange in {"NSE", "BSE"} else "america"
    return symbol, exchange, screener


def fetch_ticker_info(ticker: str, ttl_seconds: float = _CACHE_TTL_SECONDS) -> dict[str, Any]:
    """Fetch Yahoo Finance `.info` metadata with a short thread-safe TTL cache."""
    symbol = normalize_ticker(ticker)
    now = time.monotonic()
    with _cache_lock:
        cached = _info_cache.get(symbol)
        if cached and (now - cached[0]) < ttl_seconds:
            return dict(cached[1])
    try:
        info = yf.Ticker(symbol).info or {}
    except Exception:
        info = {}
    with _cache_lock:
        _info_cache[symbol] = (now, dict(info))
    return dict(info)


def fetch_history_df(
    ticker: str,
    period: str = "2y",
    interval: str = "1d",
    ttl_seconds: float = _CACHE_TTL_SECONDS,
) -> pd.DataFrame:
    """Fetch OHLCV history via yfinance with a short TTL cache and normalized columns."""
    symbol = normalize_ticker(ticker)
    key = (symbol, period, interval)
    now = time.monotonic()
    with _cache_lock:
        cached = _history_cache.get(key)
        if cached and (now - cached[0]) < ttl_seconds:
            return cached[1].copy()

    df = yf.download(
        symbol,
        period=period,
        interval=interval,
        auto_adjust=True,
        progress=False,
        threads=False,
    )
    if df is None or df.empty:
        raise ValueError(f"No historical price data returned for '{symbol}'.")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [col[0] for col in df.columns]
    df = df.dropna(subset=["Close"]).copy()
    if df.empty:
        raise ValueError(f"Historical price series for '{symbol}' contains no valid Close prices.")

    with _cache_lock:
        _history_cache[key] = (now, df.copy())
    return df


def compute_indicator_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Compute shared technical indicator series from OHLCV history (used by TA & ML forecast)."""
    close = df["Close"].astype(float)
    high = df["High"].astype(float) if "High" in df.columns else close
    low = df["Low"].astype(float) if "Low" in df.columns else close
    volume = df["Volume"].astype(float) if "Volume" in df.columns else pd.Series(0.0, index=df.index)

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema20 = close.ewm(span=20, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    sma10 = close.rolling(10).mean()
    sma20 = close.rolling(20).mean()
    sma50 = close.rolling(50).mean()
    sma200 = close.rolling(200).mean()

    macd = ema12 - ema26
    macd_signal = macd.ewm(span=9, adjust=False).mean()
    macd_hist = macd - macd_signal

    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1 / 14, adjust=False).mean()
    # Handle flat (gain==0 & loss==0 -> 50) and pure-up (loss==0 & gain>0 -> 100) per bar
    rsi = pd.Series(
        np.where(
            loss == 0.0,
            np.where(gain > 0.0, 100.0, 50.0),
            100.0 - (100.0 / (1.0 + (gain / loss.replace(0.0, np.nan)))),
        ),
        index=df.index,
        dtype=float,
    ).fillna(50.0)

    std20 = close.rolling(20).std()
    bb_upper = sma20 + 2.0 * std20
    bb_lower = sma20 - 2.0 * std20
    bb_width = (bb_upper - bb_lower).replace(0.0, np.nan)
    bb_pct_b = ((close - bb_lower) / bb_width).fillna(0.5)

    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    atr14 = tr.ewm(alpha=1 / 14, adjust=False).mean()
    atr_pct = (atr14 / close.replace(0.0, np.nan)).fillna(0.0)

    return pd.DataFrame(
        {
            "close": close,
            "high": high,
            "low": low,
            "volume": volume,
            "ema_12": ema12,
            "ema_20": ema20,
            "ema_26": ema26,
            "sma_10": sma10,
            "sma_20": sma20,
            "sma_50": sma50,
            "sma_200": sma200,
            "macd": macd,
            "macd_signal": macd_signal,
            "macd_hist": macd_hist,
            "rsi_14": rsi,
            "bb_upper": bb_upper,
            "bb_lower": bb_lower,
            "bb_pct_b": bb_pct_b,
            "atr_14": atr14,
            "atr_pct": atr_pct,
        },
        index=df.index,
    )


def _round_or_none(value: Any, digits: int = 4) -> float | None:
    if value is None:
        return None
    try:
        num = float(value)
        if not np.isfinite(num):
            return None
        return round(num, digits)
    except (TypeError, ValueError):
        return None


def _pct_from_decimal(value: Any, digits: int = 2) -> float | None:
    num = _round_or_none(value, 6)
    return round(num * 100.0, digits) if num is not None else None


def _pct_return(series: pd.Series, bars: int) -> float | None:
    if len(series) <= bars:
        return None
    prev = float(series.iloc[-(bars + 1)])
    curr = float(series.iloc[-1])
    if prev == 0 or not np.isfinite(prev) or not np.isfinite(curr):
        return None
    return round((curr / prev - 1.0) * 100.0, 2)


def get_stock_snapshot(ticker: str) -> dict[str, Any]:
    """Fetch current price snapshot, recent returns, volume ratio, and key metadata for a ticker.

    Args:
        ticker: Stock/ETF/index/crypto symbol (e.g. 'AAPL', 'RELIANCE.NS', 'BTC-USD').

    Returns:
        Dictionary with latest close, returns (1d/5d/21d/63d), volume vs 20d avg, 52w range, and quote metadata.
    """
    try:
        symbol = normalize_ticker(ticker)
        df = fetch_history_df(symbol, period="1y", interval="1d")
        close = df["Close"].astype(float)
        volume = df["Volume"].astype(float) if "Volume" in df.columns else pd.Series(dtype=float)

        latest_close = float(close.iloc[-1])
        high_52w = float(df["High"].astype(float).max()) if "High" in df.columns else latest_close
        low_52w = float(df["Low"].astype(float).min()) if "Low" in df.columns else latest_close
        vol_latest = float(volume.iloc[-1]) if not volume.empty else 0.0
        vol_avg20 = float(volume.tail(20).mean()) if len(volume) >= 5 else vol_latest

        info = fetch_ticker_info(symbol)
        tv_symbol, tv_exchange, tv_screener = infer_tradingview_mapping(symbol, info)

        return {
            "status": "ok",
            "ticker": symbol,
            "company_name": info.get("shortName") or info.get("longName") or symbol,
            "quote_type": info.get("quoteType", "EQUITY"),
            "currency": info.get("currency", "USD"),
            "exchange": info.get("exchange", tv_exchange),
            "sector": info.get("sector"),
            "industry": info.get("industry"),
            "as_of_date": str(df.index[-1].date()),
            "price": round(latest_close, 4),
            "return_1d_pct": _pct_return(close, 1),
            "return_5d_pct": _pct_return(close, 5),
            "return_21d_pct": _pct_return(close, 21),
            "return_63d_pct": _pct_return(close, 63),
            "high_52w": round(high_52w, 4),
            "low_52w": round(low_52w, 4),
            "distance_from_52w_high_pct": round((latest_close / high_52w - 1.0) * 100.0, 2) if high_52w else None,
            "volume_latest": int(vol_latest),
            "volume_avg20": int(vol_avg20),
            "volume_ratio": round(vol_latest / vol_avg20, 2) if vol_avg20 > 0 else None,
            "market_cap": info.get("marketCap"),
            "beta": _round_or_none(info.get("beta"), 2),
            "tradingview_mapping": {
                "symbol": tv_symbol,
                "exchange": tv_exchange,
                "screener": tv_screener,
            },
        }
    except Exception as exc:
        return {"status": "error", "ticker": ticker, "error": str(exc)}


def get_fundamentals(ticker: str) -> dict[str, Any]:
    """Fetch financial ratios, valuation metrics, analyst targets, and Buffett/Graham/Lynch rule checks.

    Args:
        ticker: Stock symbol (e.g. 'MSFT', 'TCS.NS').

    Returns:
        Dictionary of verified fundamental ratios (explicitly labeled `_pct` where percentages) plus scorecard.
    """
    try:
        symbol = normalize_ticker(ticker)
        info = fetch_ticker_info(symbol)
        quote_type = str(info.get("quoteType") or "EQUITY").upper()

        if quote_type in {"CRYPTOCURRENCY", "INDEX", "CURRENCY"}:
            return {
                "status": "ok",
                "ticker": symbol,
                "quote_type": quote_type,
                "applicable": False,
                "note": f"Corporate fundamental ratios are not applicable for quote type {quote_type}.",
            }

        trailing_pe = _round_or_none(info.get("trailingPE"), 2)
        forward_pe = _round_or_none(info.get("forwardPE"), 2)
        peg = _round_or_none(info.get("pegRatio"), 2)
        price_to_book = _round_or_none(info.get("priceToBook"), 2)
        roe_pct = _pct_from_decimal(info.get("returnOnEquity"))
        profit_margin_pct = _pct_from_decimal(info.get("profitMargins"))
        revenue_growth_pct = _pct_from_decimal(info.get("revenueGrowth"))
        earnings_growth_pct = _pct_from_decimal(info.get("earningsGrowth"))
        # Yahoo Finance already reports debtToEquity and dividendYield (in 1.x) as percentage numbers.
        debt_to_equity_pct = _round_or_none(info.get("debtToEquity"), 2)
        dividend_yield_pct = _round_or_none(info.get("dividendYield"), 2)
        current_ratio = _round_or_none(info.get("currentRatio"), 2)
        fcf = info.get("freeCashflow")
        current_price = _round_or_none(info.get("currentPrice") or info.get("regularMarketPrice"), 4)
        target_mean = _round_or_none(info.get("targetMeanPrice"), 4)

        upside_pct = None
        if current_price and target_mean and current_price > 0:
            upside_pct = round((target_mean / current_price - 1.0) * 100.0, 2)

        checks = {
            "buffett_quality": {
                "high_roe_gt_15pct": (roe_pct > 15.0) if roe_pct is not None else None,
                "healthy_margin_gt_10pct": (profit_margin_pct > 10.0) if profit_margin_pct is not None else None,
                "positive_free_cash_flow": (float(fcf) > 0) if fcf is not None else None,
                "manageable_debt_lt_100pct": (debt_to_equity_pct < 100.0) if debt_to_equity_pct is not None else None,
            },
            "graham_value": {
                "pe_reasonable_lt_25": (trailing_pe < 25.0) if trailing_pe is not None else None,
                "current_ratio_gt_1_5": (current_ratio > 1.5) if current_ratio is not None else None,
                "analyst_upside_positive": (upside_pct > 0.0) if upside_pct is not None else None,
            },
            "lynch_growth": {
                "peg_under_1_5": (0 < peg < 1.5) if peg is not None else None,
                "revenue_growth_positive": (revenue_growth_pct > 0.0) if revenue_growth_pct is not None else None,
                "earnings_growth_positive": (earnings_growth_pct > 0.0) if earnings_growth_pct is not None else None,
            },
        }
        bools = [v for group in checks.values() for v in group.values() if isinstance(v, bool)]
        score = round(sum(1 for b in bools if b) / len(bools), 2) if bools else None
        bias = (
            "BULLISH"
            if score is not None and score >= 0.65
            else "BEARISH"
            if score is not None and score <= 0.35
            else "NEUTRAL"
        )

        return {
            "status": "ok",
            "ticker": symbol,
            "quote_type": quote_type,
            "applicable": True,
            "company_name": info.get("shortName") or symbol,
            "currency": info.get("currency"),
            "units_note": "All keys ending in `_pct` are percentages (e.g. 15.0 means 15%, 0.42 means 0.42%).",
            "metrics": {
                "market_cap": info.get("marketCap"),
                "trailing_pe": trailing_pe,
                "forward_pe": forward_pe,
                "peg_ratio": peg,
                "price_to_book": price_to_book,
                "return_on_equity_pct": roe_pct,
                "profit_margins_pct": profit_margin_pct,
                "revenue_growth_pct": revenue_growth_pct,
                "earnings_growth_pct": earnings_growth_pct,
                "debt_to_equity_pct": debt_to_equity_pct,
                "current_ratio": current_ratio,
                "free_cash_flow": fcf,
                "institutional_ownership_pct": _pct_from_decimal(info.get("heldPercentInstitutions")),
                "insider_ownership_pct": _pct_from_decimal(info.get("heldPercentInsiders")),
                "audit_risk_score": info.get("auditRisk"),
                "operating_cash_flow": info.get("operatingCashflow"),
                "ebitda_to_total_debt": _round_or_none(
                    info["ebitda"]/info["totalDebt"],3) if info.get("totalDebt") and info.get("ebitda") else None,
                "dividend_yield_pct": dividend_yield_pct,
                "current_price": current_price,
                "analyst_target_mean": target_mean,
                "analyst_upside_pct": upside_pct,
                "analyst_recommendation": info.get("recommendationKey"),
            },
            "investor_lens_checks": checks,
            "fundamental_score": score,
            "fundamental_bias": bias,
        }
    except Exception as exc:
        return {"status": "error", "ticker": ticker, "error": str(exc)}


def completed_daily_bars(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Exclude today's unfinished session. Use conservative regular closing times."""
    india = ticker.endswith((".NS", ".BO")) or ticker == "^NSEI"
    now = pd.Timestamp.now(tz="Asia/Kolkata" if india else "America/New_York")
    close_minutes = (15 * 60 + 30 if india else 16 * 60) + 10
    cutoff = now.date()
    if now.hour * 60 + now.minute < close_minutes:
        cutoff -= pd.Timedelta(days=1)
    bars = df[df.index.date <= cutoff]
    if bars.empty or not bars.index.is_monotonic_increasing or not bars.index.is_unique:
        raise ValueError("Missing, unordered or duplicate daily bars")
    prices = bars[["Open", "High", "Low", "Close"]].to_numpy(dtype=float)
    if not np.isfinite(prices).all() or (prices <= 0).any() or (prices[:, 1] < prices[:, 2]).any():
        raise ValueError("Invalid daily prices")
    return bars
