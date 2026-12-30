---
name: forecast-and-risk
description: Rules for interpreting probabilistic stock forecasts, walk-forward backtest accuracy, Bull vs Bear debate synthesis, ATR risk sizing, and Telegram/SMS/Voice escalation thresholds.
---

# Forecast Calibration, Risk & Escalation Skill

Use this skill during quantitative forecasting synthesis, Bull vs Bear debate arbitration, risk approval, and alert/call escalation.

## Rules
1. **Honest probabilities only:** Never claim a stock prediction is guaranteed or "100% correct." Always present:
   - Direction bias (`BULLISH` / `BEARISH` / `NEUTRAL`)
   - Probabilistic confidence (`0.00` to `1.00`) with the model's walk-forward directional accuracy and sample count reported separately
   - Horizon (e.g., 5 trading days) and expected ATR/model range (`low`, `base`, `high`)
   - Key invalidation price / risk condition
2. **Penalize weak or conflicting evidence:**
   - If the quantitative walk-forward backtest directional accuracy is near or below 50%, explicitly downgrade forecast weight and flag "low historical predictability."
   - If Technical, Fundamental, News, and Quant signals strongly conflict, prefer `NEUTRAL` / `WAIT` with lower confidence rather than forcing a trade call.
3. **Risk-first framing:** Always include suggested invalidation/stop distance (e.g., 1.5x-2x ATR-14), upside/downside ratio, event risk (upcoming earnings or extreme volatility), and a concise non-financial-advice reminder.
4. **Dual Conviction Gate & Escalation Matrix (Never confuse the two scores!):**
   - `prob_tp_first` is an experimental model estimate for the exact latest setup. A timeout is a miss even if profitable. Never substitute directional confidence, increase the estimate with checklist points, or describe it as calibrated.
   - Report the fixed `confluence_score` and `data_completeness` separately. A missing estimate means abstain. Report OOS count, target-hit rate and profitable-trade rate separately.
   - For a triggered setup report its entry_plan range on the signal price basis. This expires at the next opening auction. A fill must stay strictly inside the barriers, within 2% of the reference and meet 1.5 reward/risk after both fees. A skipped opening is not a loss. Do not suggest later entries using the same signal.
   - The v0.3.2 historical alternatives are research only. Never assign an existing probability to an alternative entry or exit rule.
   - For HIGH urgency require matching setup, latest completed session, full evidence, aligned benchmark, compatible regime, reward/risk >= 1.5, at least 30 OOS observations, and configured probability and checklist minimums (defaults 0.62 and 85). These are provisional filters.
   - Call `place_voice_call` with ticker only. Respect all skips and cooldowns. Use text previews for manual tests. Never retry through another provider to bypass a rejection.
   - For MEDIUM urgency require a confirmed setup and independent research agreement. Report other cases without escalation.
