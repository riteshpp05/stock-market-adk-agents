from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from tradingview_ta import Interval, TA_Handler

from .market_data import (
    compute_indicator_frame,
    fetch_history_df,
    fetch_ticker_info,
    infer_tradingview_mapping,
    normalize_ticker,
)

_INTERVAL_MAP = {
    "1m": Interval.INTERVAL_1_MINUTE,
    "5m": Interval.INTERVAL_5_MINUTES,
    "15m": Interval.INTERVAL_15_MINUTES,
    "1h": Interval.INTERVAL_1_HOUR,
    "4h": Interval.INTERVAL_4_HOURS,
    "1d": Interval.INTERVAL_1_DAY,
    "1w": Interval.INTERVAL_1_WEEK,
    "1M": Interval.INTERVAL_1_MONTH,
}


def compute_local_indicators(df: pd.DataFrame) -> dict[str, Any]:
    """Compute core technical indicators purely from OHLCV history using shared formulas."""
    ind = compute_indicator_frame(df)
    price = float(ind["close"].iloc[-1])
    high = ind["high"]
    low = ind["low"]
    volume = ind["volume"]
    atr14 = float(ind["atr_14"].iloc[-1])
    atr_pct = float(ind["atr_pct"].iloc[-1] * 100.0) if np.isfinite(ind["atr_pct"].iloc[-1]) else None

    vol_latest = float(volume.iloc[-1]) if not volume.empty else 0.0
    vol_avg20 = float(volume.tail(20).mean()) if len(volume) >= 5 else vol_latest
    vol_ratio = (vol_latest / vol_avg20) if vol_avg20 > 0 else None

    def _val(col: str, digits: int = 4) -> float | None:
        v = ind[col].iloc[-1]
        return None if (pd.isna(v) or not np.isfinite(float(v))) else round(float(v), digits)

    rsi_v = _val("rsi_14")
    ema20_v = _val("ema_20")
    sma50_v = _val("sma_50")
    sma200_v = _val("sma_200")
    macd_v = _val("macd")
    macd_sig_v = _val("macd_signal")

    signals: list[int] = []
    if ema20_v is not None and price != ema20_v:
        signals.append(1 if price > ema20_v else -1)
    if sma50_v is not None and price != sma50_v:
        signals.append(1 if price > sma50_v else -1)
    if sma50_v is not None and sma200_v is not None and sma50_v != sma200_v:
        signals.append(1 if sma50_v > sma200_v else -1)
    if macd_v is not None and macd_sig_v is not None and macd_v != macd_sig_v:
        signals.append(1 if macd_v > macd_sig_v else -1)
    if rsi_v is not None:
        if rsi_v < 30:
            signals.append(1)
        elif rsi_v > 70:
            signals.append(-1)
        elif rsi_v >= 55:
            signals.append(1)
        elif rsi_v <= 45:
            signals.append(-1)
        else:
            signals.append(0)

    score = round(sum(signals) / len(signals), 2) if signals else 0.0
    bias = "BULLISH" if score >= 0.35 else "BEARISH" if score <= -0.35 else "NEUTRAL"

    return {
        "price": round(price, 4),
        "rsi_14": rsi_v,
        "ema_20": ema20_v,
        "sma_50": sma50_v,
        "sma_200": sma200_v,
        "macd": macd_v,
        "macd_signal": macd_sig_v,
        "macd_histogram": _val("macd_hist"),
        "bollinger_upper": _val("bb_upper"),
        "bollinger_mid": _val("sma_20"),
        "bollinger_lower": _val("bb_lower"),
        "bollinger_pct_b": _val("bb_pct_b", 3),
        "atr_14": round(atr14, 4) if np.isfinite(atr14) else 0.0,
        "atr_pct": round(atr_pct, 2) if atr_pct is not None else None,
        "volume_ratio_20d": round(vol_ratio, 2) if vol_ratio is not None else None,
        "support_20d": round(float(low.tail(20).min()), 4),
        "resistance_20d": round(float(high.tail(20).max()), 4),
        "support_60d": round(float(low.tail(60).min()), 4),
        "resistance_60d": round(float(high.tail(60).max()), 4),
        "suggested_stop_long": round(price - 1.5 * atr14, 4) if np.isfinite(atr14) else round(price, 4),
        "suggested_stop_short": round(price + 1.5 * atr14, 4) if np.isfinite(atr14) else round(price, 4),
        "local_consensus_score": score,
        "local_bias": bias,
    }


def get_tradingview_analysis(ticker: str, interval: str = "1d") -> dict[str, Any]:
    """Fetch live TradingView technical consensus (via tradingview-ta) plus verified local OHLCV indicators.

    Args:
        ticker: Symbol such as 'AAPL', 'NVDA', 'RELIANCE.NS', or 'BTC-USD'.
        interval: Timeframe for TradingView summary ('15m', '1h', '4h', '1d', '1w').

    Returns:
        Combined dictionary with TradingView recommendation/oscillators/moving averages and local pandas TA levels.
    """
    try:
        symbol = normalize_ticker(ticker)
    except ValueError as exc:
        return {"status": "error", "ticker": ticker, "error": str(exc)}

    result: dict[str, Any] = {
        "status": "ok",
        "ticker": symbol,
        "interval": interval,
        "tradingview_live": None,
        "local_indicators": None,
        "data_sources": [],
    }

    info = fetch_ticker_info(symbol)
    tv_symbol, tv_exchange, tv_screener = infer_tradingview_mapping(symbol, info)
    tv_interval = _INTERVAL_MAP.get(interval, Interval.INTERVAL_1_DAY)

    exchanges_to_try = [tv_exchange]
    if tv_screener == "america":
        exchanges_to_try.append("NYSE" if tv_exchange == "NASDAQ" else "NASDAQ")

    tv_errors: list[str] = []
    for exch in exchanges_to_try:
        try:
            handler = TA_Handler(
                symbol=tv_symbol,
                screener=tv_screener,
                exchange=exch,
                interval=tv_interval,
            )
            analysis = handler.get_analysis()
            indicators = analysis.indicators or {}
            result["tradingview_live"] = {
                "symbol": f"{exch}:{tv_symbol}",
                "screener": tv_screener,
                "summary": analysis.summary,
                "oscillators": analysis.oscillators,
                "moving_averages": analysis.moving_averages,
                "key_indicators": {
                    k: indicators.get(k)
                    for k in ("close", "RSI", "MACD.macd", "MACD.signal", "EMA20", "SMA50", "SMA200", "ADX", "volume")
                    if k in indicators
                },
            }
            result["data_sources"].append("tradingview_ta")
            break
        except Exception as exc:
            tv_errors.append(f"{exch}:{tv_symbol} -> {exc}")

    if result["tradingview_live"] is None:
        result["tradingview_warning"] = "; ".join(tv_errors)

    try:
        df = fetch_history_df(symbol, period="1y", interval="1d")
        result["local_indicators"] = compute_local_indicators(df)
        result["data_sources"].append("yfinance_local_ta")
    except Exception as exc:
        result["local_indicators_error"] = str(exc)

    if not result["data_sources"]:
        result["status"] = "error"
        result["error"] = "Both TradingView live analysis and local indicator calculation failed."

    return result
