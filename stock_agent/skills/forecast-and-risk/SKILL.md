---
name: forecast-and-risk
description: Rules for interpreting probabilistic stock forecasts, walk-forward backtest accuracy, Bull vs Bear debate synthesis, ATR risk sizing, and Telegram/SMS/Voice escalation thresholds.
---

# Forecast Calibration, Risk & Escalation Skill

Use this skill during quantitative forecasting synthesis, Bull vs Bear debate arbitration, risk approval, and alert/call escalation.

## Rules
1. **Honest probabilities only:** Never claim a stock prediction is guaranteed or "100% correct." Always present:
   - Direction bias (`BULLISH` / `BEARISH` / `NEUTRAL`)
   - Probabilistic confidence (`0.00` to `1.00`) calibrated against the model's walk-forward directional accuracy and cross-agent agreement
   - Horizon (e.g., 5 trading days) and expected ATR/model range (`low`, `base`, `high`)
   - Key invalidation price / risk condition
2. **Penalize weak or conflicting evidence:**
   - If the quantitative walk-forward backtest directional accuracy is near or below 50%, explicitly downgrade forecast weight and flag "low historical predictability."
   - If Technical, Fundamental, News, and Quant signals strongly conflict, prefer `NEUTRAL` / `WAIT` with lower confidence rather than forcing a trade call.
3. **Risk-first framing:** Always include suggested invalidation/stop distance (e.g., 1.5x-2x ATR-14), upside/downside ratio, event risk (upcoming earnings or extreme volatility), and a concise non-financial-advice reminder.
4. **Alert & Voice Call Escalation Matrix:**
   - **Normal / Low urgency** (neutral, low confidence < 0.60, or routine summary): Save report / log only (or optional Telegram digest).
   - **Medium urgency** (directional signal with confidence 0.60-0.71 or notable catalyst move >= 2%): Telegram / Webhook alert.
   - **High urgency** (strong confluence with confidence >= 0.72, low disagreement, AND/OR urgent TradingView webhook/large move >= 4%): Telegram + SMS + optional Voice Call briefing (subject to guardrail cooldown and daily cap).
   - Never trigger repeated alerts/calls for the same ticker inside the cooldown window.
