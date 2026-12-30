from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .market_data import completed_daily_bars, compute_indicator_frame, fetch_history_df, get_fundamentals, normalize_ticker
from .entries import EntryPlan, local_leg_bps
from .news import fetch_stock_news
from .patterns import detect_chart_and_candlestick_patterns, detect_market_regime, detect_sr_zones


def _risk_reward(entry: float, stop: float, target: float, side: str) -> float:
    if side == "LONG":
        risk = entry - stop
        reward = target - entry
    else:
        risk = stop - entry
        reward = entry - target
    if risk <= 1e-6 or reward <= 0:
        return 0.0
    return round(reward / risk, 2)


def _confluence_score(
    *,
    side: str,
    triggered: bool,
    regime: dict[str, Any],
    vol_ratio: float,
    rr: float,
    fundamentals: dict[str, Any] | None = None,
    news: dict[str, Any] | None = None,
) -> tuple[int, dict[str, int], int]:
    """Transparent 0-100 checklist score (distinct from statistical win probability)."""
    want_bias = "BULLISH" if side == "LONG" else "BEARISH"
    breakdown: dict[str, int] = {
        "strategy_triggered": 25 if triggered else 0,
        "regime_aligned": 15 if regime.get("regime") in {"TRENDING_UP", "TRENDING_DOWN", "MEAN_REVERTING"} and (
            (side == "LONG" and regime.get("regime") != "TRENDING_DOWN")
            or (side == "SHORT" and regime.get("regime") != "TRENDING_UP")
        ) else 0,
        "volume_confirmed": 10 if vol_ratio >= 1.0 else 0,
        "risk_reward": 15 if rr >= 2.0 else 10 if rr >= 1.5 else 0,
    }
    coverage = 40
    if regime.get("regime") in {"TRENDING_UP", "TRENDING_DOWN", "MEAN_REVERTING", "CHOPPY"}:
        coverage += 15
    if np.isfinite(vol_ratio) and vol_ratio > 0:
        coverage += 10

    bench_above = regime.get("benchmark_above_sma200")
    if bench_above is not None:
        coverage += 15
        breakdown["benchmark_macro"] = 15 if ((side == "LONG" and bench_above) or (side == "SHORT" and not bench_above)) else 0

    if (fundamentals and fundamentals.get("status") == "ok" and fundamentals.get("applicable") is True
            and fundamentals.get("fundamental_score") is not None and fundamentals.get("fundamental_bias")):
        coverage += 10
        breakdown["fundamentals_aligned"] = 10 if fundamentals.get("fundamental_bias") == want_bias else 0

    if news and news.get("sentiment_bias") and news.get("status") == "ok" and news.get("scored_article_count", 0) > 0:
        coverage += 10
        breakdown["news_aligned"] = 10 if news.get("sentiment_bias") == want_bias else 0

    return sum(breakdown.values()), breakdown, coverage


def evaluate_three_strategies_df(
    df: pd.DataFrame,
    ticker: str = "UNKNOWN",
    *,
    benchmark_df: pd.DataFrame | None = None,
    use_live_benchmark: bool = False,
    ind: pd.DataFrame | None = None,
    regime: dict[str, Any] | None = None,
    sr: dict[str, Any] | None = None,
    patterns: list[dict[str, Any]] | None = None,
    fundamentals: dict[str, Any] | None = None,
    news: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate the 3 core strategies from GOAL.md purely from past OHLCV up to the latest bar."""
    if len(df) < 60:
        return {"status": "error", "ticker": ticker, "error": "Need >= 60 bars to evaluate strategies."}

    ind_df = ind if ind is not None else compute_indicator_frame(df)
    price = float(ind_df["close"].iloc[-1])
    prev_close = float(ind_df["close"].iloc[-2])
    ema20 = float(ind_df["ema_20"].iloc[-1])
    sma50 = float(ind_df["sma_50"].iloc[-1]) if pd.notna(ind_df["sma_50"].iloc[-1]) else ema20
    rsi = float(ind_df["rsi_14"].iloc[-1])
    prev_rsi = float(ind_df["rsi_14"].iloc[-2])
    atr = max(float(ind_df["atr_14"].iloc[-1]), price * 0.005)
    vol = ind_df["volume"]
    vol_avg20 = float(vol.tail(20).mean()) if len(vol) >= 5 else float(vol.iloc[-1])
    vol_ratio = float(vol.iloc[-1] / vol_avg20) if vol_avg20 > 0 else 0.0

    regime_data = (
        regime
        if regime is not None
        else detect_market_regime(df, ticker, benchmark_df=benchmark_df, use_live_benchmark=use_live_benchmark)
    )
    sr_data = sr if sr is not None else detect_sr_zones(df.iloc[:-1], lookback=120)
    pat_list = patterns if patterns is not None else detect_chart_and_candlestick_patterns(df, lookback=120)
    sup = sr_data.get("nearest_support")
    res = sr_data.get("nearest_resistance")
    next_res = sr_data["resistances"][1] if len(sr_data.get("resistances", [])) > 1 else None

    strategies: list[dict[str, Any]] = []

    # Strategy 1: Support/Resistance Bounce (Mean-Reversion Long)
    s1_trig = False
    s1_stop = round(price - 1.5 * atr, 4)
    s1_target = round(price + 2.2 * atr, 4)
    s1_reason = "Price not near a verified KDE/DBSCAN support zone with bounce confirmation."
    if sup is not None and res is not None and res["center"] > price:
        dist_sup = (price - sup["center"]) / max(price, 1e-6)
        bouncing = price >= prev_close and rsi <= 58.0 and rsi >= prev_rsi
        if -0.01 <= dist_sup <= 0.025 and bouncing and regime_data["regime"] != "TRENDING_DOWN":
            s1_stop = round(min(sup["low"] - 0.5 * atr, price - 0.75 * atr), 4)
            s1_target = round(res["center"], 4)
            s1_rr = _risk_reward(price, s1_stop, s1_target, "LONG")
            if s1_rr >= 1.5:
                s1_trig = True
                s1_reason = f"Bounce off {sup['source']} support zone ({sup['low']:.2f}-{sup['high']:.2f}), RSI rising ({prev_rsi:.1f}->{rsi:.1f})."
    s1_rr = _risk_reward(price, s1_stop, s1_target, "LONG")
    s1_conf, s1_bd, s1_coverage = _confluence_score(
        side="LONG", triggered=s1_trig, regime=regime_data, vol_ratio=vol_ratio, rr=s1_rr, fundamentals=fundamentals, news=news
    )
    strategies.append(
        {
            "name": "SR_BOUNCE",
            "side": "LONG",
            "triggered": s1_trig,
            "entry": round(price, 4),
            "stop_loss": s1_stop,
            "target": s1_target,
            "risk_reward": s1_rr,
            "confluence_score": s1_conf,
            "checklist": s1_bd,
            "data_completeness": s1_coverage,
            "reason": s1_reason,
        }
    )

    # Strategy 2: Trend Breakout / EMA-20 Pullback (Long)
    s2_trig = False
    s2_stop = round(price - 1.5 * atr, 4)
    s2_target = round(price + 2.6 * atr, 4)
    s2_reason = "Uptrend alignment, breakout volume, or EMA-20 pullback criteria not met."
    uptrend = ema20 > sma50 and price > sma50 and regime_data["regime"] == "TRENDING_UP"
    bench_ok = regime_data["benchmark_above_sma200"] is True
    breakout = res is not None and prev_close < res["high"] and price >= res["high"] and vol_ratio >= 1.1
    pullback = abs(price - ema20) / max(price, 1e-6) <= 0.015 and price >= prev_close and rsi >= 45.0
    if uptrend and bench_ok and (breakout or pullback):
        s2_stop = round(min(ema20 - 0.75 * atr, price - 1.2 * atr), 4)
        tp_ref = next_res["center"] if (breakout and next_res and next_res["center"] > price + 2.0 * atr) else (price + 2.6 * atr)
        s2_target = round(tp_ref, 4)
        s2_trig = _risk_reward(price, s2_stop, s2_target, "LONG") >= 1.5
        s2_reason = (
            f"Trend breakout above {res['high']:.2f} on {vol_ratio:.2f}x volume."
            if breakout
            else f"EMA-20 ({ema20:.2f}) pullback reclaim in ADX={regime_data['adx_14']} uptrend."
        )
        if not s2_trig:
            s2_reason = "Reward/risk below 1.5."
    s2_rr = _risk_reward(price, s2_stop, s2_target, "LONG")
    s2_conf, s2_bd, s2_coverage = _confluence_score(
        side="LONG", triggered=s2_trig, regime=regime_data, vol_ratio=vol_ratio, rr=s2_rr, fundamentals=fundamentals, news=news
    )
    strategies.append(
        {
            "name": "TREND_BREAKOUT_PULLBACK",
            "trigger_type": ("BREAKOUT" if breakout else "PULLBACK") if s2_trig else None,
            "side": "LONG",
            "triggered": s2_trig,
            "entry": round(price, 4),
            "stop_loss": s2_stop,
            "target": s2_target,
            "risk_reward": s2_rr,
            "confluence_score": s2_conf,
            "checklist": s2_bd,
            "data_completeness": s2_coverage,
            "reason": s2_reason,
        }
    )

    # Strategy 3: Confirmed Pattern Reversal (Bullish or Bearish)
    s3_trig = False
    s3_side = "LONG"
    s3_stop = round(price - 1.5 * atr, 4)
    s3_target = round(price + 2.4 * atr, 4)
    s3_reason = "No confirmed Double Bottom/Top, H&S, or Three Line Strike pattern."
    confirmed_pats = [
        p for p in pat_list
        if p.get("confirmed") and p["name"] in {
            "DOUBLE_BOTTOM", "DOUBLE_TOP", "INVERSE_HEAD_AND_SHOULDERS", "HEAD_AND_SHOULDERS_TOP",
            "BULLISH_THREE_LINE_STRIKE", "BEARISH_THREE_LINE_STRIKE",
        }
    ]
    if confirmed_pats:
        pat = confirmed_pats[0]
        is_bull = pat["direction"] == "BULLISH"
        s3_side = "LONG" if is_bull else "SHORT"
        inv = float(pat.get("invalidation") or (price - 1.5 * atr if is_bull else price + 1.5 * atr))
        s3_stop = round(inv - 0.3 * atr if is_bull else inv + 0.3 * atr, 4)
        if "target_price" in pat:
            s3_target = round(float(pat["target_price"]), 4)
        else:
            move = max(float(pat.get("target_move") or 2.0 * atr), 1.8 * atr)
            s3_target = round(price + move if is_bull else price - move, 4)
        s3_rr = _risk_reward(price, s3_stop, s3_target, s3_side)
        if s3_rr >= 1.5:
            s3_trig = True
            s3_reason = f"Confirmed {pat['name']} ({pat['direction']}) pattern with stop near {s3_stop:.2f}."
    s3_rr = _risk_reward(price, s3_stop, s3_target, s3_side)
    s3_conf, s3_bd, s3_coverage = _confluence_score(
        side=s3_side, triggered=s3_trig, regime=regime_data, vol_ratio=vol_ratio, rr=s3_rr, fundamentals=fundamentals, news=news
    )
    strategies.append(
        {
            "name": "PATTERN_REVERSAL",
            "side": s3_side,
            "triggered": s3_trig,
            "entry": round(price, 4),
            "stop_loss": s3_stop,
            "target": s3_target,
            "risk_reward": s3_rr,
            "confluence_score": s3_conf,
            "checklist": s3_bd,
            "data_completeness": s3_coverage,
            "reason": s3_reason,
        }
    )

    triggered = [s for s in strategies if s["triggered"]]
    best_setup = max(triggered, key=lambda s: (s["confluence_score"], s["risk_reward"])) if triggered else None
    return {
        "status": "ok",
        "ticker": ticker,
        "as_of_date": str(df.index[-1].date()),
        "current_price": round(price, 4),
        "atr_14": round(atr, 4),
        "volume_ratio_20d": round(vol_ratio, 2),
        "regime": regime_data,
        "support_resistance": sr_data,
        "patterns": pat_list,
        "strategies": strategies,
        "best_setup": best_setup,
    }


def evaluate_trading_strategies(ticker: str, period: str = "3y") -> dict[str, Any]:
    """Run all 3 core strategies (S/R Bounce, Trend Breakout/Pullback, Pattern Reversal) with exact Entry/SL/TP.

    Args:
        ticker: Stock/ETF/index/crypto symbol (e.g. 'AAPL', 'RELIANCE.NS', 'BTC-USD').
        period: Lookback window fetched from yfinance (default '3y').

    Returns:
        Dictionary containing regime, S/R zones, patterns, all 3 strategy evaluations, best setup, and confluence score.
    """
    try:
        symbol = normalize_ticker(ticker)
        df = fetch_history_df(symbol, period=period, interval="1d")
        df = completed_daily_bars(df, symbol)
        fund = get_fundamentals(symbol)
        news = fetch_stock_news(symbol, max_items=8)
        result = evaluate_three_strategies_df(
            df,
            symbol,
            use_live_benchmark=True,
            fundamentals=fund,
            news=news,
        )
        for setup in result.get("strategies", []):
            if setup["triggered"]:
                try:
                    setup["entry_plan"] = EntryPlan(
                        setup["entry"], setup["stop_loss"], setup["target"], local_leg_bps(symbol), setup["side"]
                    ).describe()
                except ValueError as exc:
                    setup["entry_plan"] = {"status": "unavailable", "reason": str(exc)}
        return result
    except Exception as exc:
        return {"status": "error", "ticker": ticker, "error": str(exc)}
