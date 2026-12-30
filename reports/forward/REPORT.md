# Forward paper study · 30 December 2026

**Keep live promotion blocked.** The new quarterly model improved probability estimates versus the three previous calibrated models in each group. A fixed policy hit rate remained stronger in two of three groups. Zero blended forecasts reached 58%. No profit factor or expectancy is available for that filter.

## Strategy outcomes

Brier scores below average per event. Lower is better. Fixed exits predict target-first outcomes. Runners predict a positive net result. These labels differ from the five-session direction task below.

| Sample | Events | Historical rate | Prior logistic | Prior LightGBM | Prior CatBoost | New blend |
|---|---:|---:|---:|---:|---:|---:|
| AAPL, NVDA, RELIANCE.NS, TCS.NS | 429 | 0.123172 | 0.127153 | 0.127114 | 0.127170 | 0.124172 |
| 12 additional Indian names | 1,477 | 0.132896 | 0.136698 | 0.135944 | 0.135976 | 0.133164 |
| 12 prior US holdouts | 1,439 | 0.145601 | 0.146462 | 0.147312 | 0.147094 | 0.145499 |

The 3,345 events cover ten policies on adjusted daily data from 2025 through 28 December 2026. Some events share dates and securities. Only the Indian group has newly held-out symbols. All groups reuse previous test dates and are subject to selection and survivorship bias. Older reports also present equal-policy averages, which differ from the event weighting here.

Each quarter uses only the original training pool's resolved outcomes before that quarter. The model blends an expanding policy rate with regularized logistic regression using volatility, relative strength, RSI, distance to EMA20 and country. See the [frozen comparison](PROTOCOL.md). The 95% ticker-bootstrap interval for the Indian Brier difference versus fixed spans −0.000096 to +0.000660. The US interval also spans zero. These intervals omit common market shocks. The four original names are too few for reliable inference. Removing individual features did not rescue the Indian comparison.

[Matched old models](matched.csv) · [Scores, uncertainty and feature removal](scores.csv) · [Per-stock policies](policies.csv) · [Coverage](coverage.csv) · [Event forecasts](predictions.csv) · [New data hashes and exclusions](sources.json)

## Five-session direction

Forecast whether the adjusted close increases after five subsequent observed sessions. Condition the historical rate on momentum sign and the SMA50 regime with 40 observations of shrinkage toward the base rate. Compare at non-overlapping five-session intervals using trailing two-year histories. The forward desk also logs overlapping daily estimates. Keep those separate from the replay.

| Group | Windows | Base accuracy | Conditional accuracy | Always up | Base Brier | Conditional Brier |
|---|---:|---:|---:|---:|---:|---:|
| Core | 394 | 51.52% | 53.55% | 50.00% | 0.25047 | 0.24953 |
| India | 1,176 | 50.00% | 51.19% | 52.21% | 0.25292 | 0.25328 |
| US | 1,188 | 52.53% | 52.53% | 53.28% | 0.25039 | 0.25220 |

[Direction scores](direction_scores.csv) · [Individual forecasts](directions.csv). The directional model runs in observation mode. It cannot open a position. Paper entries use the desk's independent long-only rules and risk checks. No live release follows automatically from elapsed time or paper fills.

## Forward record

The first recorded scan was at 03:46 UTC on 30 December. At 03:52 UTC, 126 of 1,031 symbols had completed and 76 forecasts were prospective. No position had qualified. Four failed jobs remained in the audit history after successful recovery. Six missing candles were verified using the [NSE daily file](https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_29122026.csv). The [NSE flow feed](https://www.nseindia.com/api/fiidiiTradeReact) is market-wide. Session date and buy/sell arithmetic are checked. Ownership and audit scores are provider snapshots and do not establish historical ownership or auditor opinions.

The local calendar covers the next [Federal Reserve meeting](https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm) and [RBI meeting](https://www.rbi.org.in/Scripts/FS_PressRelease.aspx?prid=62422). Refresh before relying on later dates. It does not cover every earnings or corporate event.

Review on 13 and 27 January 2027 or later. Measure coverage gaps, paired forecast errors, rejection counts, missed fills, slippage, closed trades, net performance and drawdown. Extend observation when samples are sparse. No future outcomes have been inferred.
