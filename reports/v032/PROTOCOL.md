# v0.3.2 experiment rules

Fixed before computing the new results. All four stocks and the full 2020–26 sample were previously inspected, so every comparison is exploratory. No tuning on the late window. Keep production model filters and live-call settings unchanged.

## Evaluation

Reuse v0.3.1 prices, adjusted OHLC, market calendars, next-open convention, full, early and late windows, flat starting accounts, local, uniform, zero and double fee cases. Carry over the same five reference policies and reconcile them against saved values. No leverage, no shorts, no interest or FX. Each stock and policy has an independent book. No overlapping trades per book.

## Entry and exit tests

- A signal expires at the next session's opening auction. Skip openings outside stop and target or more than 2% from the reference close in either direction. Require estimated reward/risk of at least 1.5 after both trading legs. This models an idealized conditional opening fill. Never retry the same decision at a later price. Track every blocked or canceled opportunity. Expose this plan to paper research without enabling live orders.
- Replay v0.3.1 all, ML58 and ML62 signals with the new entry rules alone. Keep original levels and 12 sessions. Evaluate each original trigger independently, including the breakout and pullback branches. Breakout takes priority if both are true. Score the guarded old signals with an alternative two-ATR stop and four-ATR target as a separate experiment.
- For fresh signals use Wilder ATR14 at the signal close. Initial stop is two ATR below the reference, objective four ATR above. The fixed exit takes target or stop, otherwise closes after 12 sessions. The runner uses the same entry test and initial stop, leaves the upside uncapped and ratchets the stop to the highest completed high since entry less three current ATR, effective next session. It times out after 63 sessions. The objective is a screening input only for runners. Compare a 63-session fixed bracket and 12-session trail on the old signals to separate horizon and exit effects.
- Apply stop first on ambiguous bars and opening price for a gap below the stop. Force close at the window end. Count a day with an intraday holding as exposed. Report canceled openings separately from signals blocked while already invested. Consecutive qualifying closes are independent new signals.

## Eight experiments

1. EMA trend. Close above EMA20 above EMA50 above EMA200.
2. Donchian. Close above the previous 20 sessions' highest high.
3. ATR runner. Original selected setups and original stops with the trailing exit above.
4. Market relative strength. Positive 63-session return exceeding the S&P 500 or Nifty 50, with close above EMA50.
5. Weekly and daily. Daily EMA trend and last fully completed prior calendar week's close above its 20-week EMA. Exclude the current week.
6. Volatility contraction. Yesterday's 10-session return volatility below 75% of the 50-session value, followed by a Donchian breakout on volume above the previous 20-session mean.
7. Sector relative strength. Same rule as market relative strength against XLK for Apple, SMH for NVIDIA, Nifty Energy for Reliance or Nifty IT for TCS. Use exact dates at both ends. No forward-filling.
8. Regime switching. Require the index above its 200-session average. In an uptrend (ADX14 at least 20, EMA20 above SMA50 and close at or above SMA50) use EMA trend. In a range (ADX below 20 and trailing volatility rank below 65%) use the original support bounce trigger. Otherwise stay flat.

Apply both fixed and runner exits to the seven new entry rules. Count all configurations when interpreting results. Prioritize net return, worst drawdown, exposure, sample count and robustness across stocks and costs. No automatic strategy promotion.
