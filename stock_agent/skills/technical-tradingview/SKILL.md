---
name: technical-tradingview
description: Framework for analyzing TradingView technical consensus, multi-timeframe indicators (RSI, MACD, Bollinger Bands, EMA/SMA crossovers, ATR), volume confirmation, and support/resistance levels.
---

# Technical & TradingView Analysis Skill

Use this skill whenever evaluating price action, indicators, or TradingView consensus signals.

## Rules
1. **Confluence over single indicators:** Never issue a bullish or bearish technical call from one indicator alone. Look for alignment across at least 3 of:
   - Trend structure (price vs EMA-20, SMA-50, SMA-200; Golden/Death cross)
   - Momentum (RSI-14 zone & slope, MACD line vs signal & histogram trend)
   - Volatility & position (Bollinger Band %B, ATR-14 as % of price)
   - Volume confirmation (latest volume vs 20-day average)
   - TradingView summary rating (`STRONG_BUY`, `BUY`, `NEUTRAL`, `SELL`, `STRONG_SELL`) across oscillators and moving averages
2. **Avoid chasing extremes:**
   - RSI > 70 in a stretched move (>2 std dev above EMA-20) signals overbought pullback risk, not a clean entry.
   - RSI < 30 inside a strong downtrend (below SMA-50 & SMA-200) can stay oversold; require momentum stabilization or support bounce.
3. **Objective S/R & Regime First:** Prefer Volume-Weighted KDE + DBSCAN S/R zones and ADX-14/benchmark regime output from `analyze_structure_and_patterns`. Never invent prices; cite exact support, resistance, neckline, and ATR-based stop levels from tool outputs.
4. **Pattern Discipline:** Double Bottoms, H&S Bottoms, and Three Line Strike setups carry more weight only when volume-confirmed and aligned with the broader index (`^GSPC` / `^NSEI`) trend.
5. **Data hygiene:** If TradingView live consensus fails (unsupported ticker or rate limit), fall back explicitly to the local pandas indicator calculations and disclose the source.
