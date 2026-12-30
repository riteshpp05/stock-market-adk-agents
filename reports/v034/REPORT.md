# Independent symbol validation · v0.3.4

**Release blocked.** Across 1,439 policy events, none of the three calibrated models cleared the fixed 58% threshold. Expectancy, profit factor and closed-trade drawdown at that threshold are undefined. A zero-trade strategy provides no evidence of trading performance.

| Forecast | Mean Brier score minus historical base rate | Selections |
|---|---:|---:|
| Logistic regression | +0.001716 | 0 |
| LightGBM | +0.003383 | 0 |
| CatBoost | +0.002413 | 0 |

Positive differences indicate worse predictions. Each of the ten policies has equal weight. The base rate also selected zero trades. The events include overlapping strategies, so they cannot be counted as independent observations.

## Design

Kept v0.3.3 training (2016–22) and calibration (2023–24) separate from the 2025 through 28 December 2026 replay. The additional stocks were ADBE, CSCO, V, MA, MCD, NFLX, BA, F, PFE, WFC, UNH and AMGN. These US names were absent from the previous sample. The calendar dates overlap the earlier test. This is a symbol holdout with selection and survivorship risk. It cannot establish performance on future dates or in India.

Used adjusted Yahoo Finance daily data with the existing opening, exit and cost rules. [Input hashes](sources.json) · [Coverage](coverage.csv) · [Forecasts](forecasts.csv) · [Calibration](reliability.csv) · [Scores](scores.csv) · [Release decision](release.json)

## v0.8.0 ranking experiment

For each policy with multiple candidates on a date, compared the highest ranked fill with the equal-weight mean of that day's fills. Five policies improved and five worsened. MarketRS runner averaged +1.40% versus −1.18% on 17 dates. Weekly runner averaged −1.90% versus −0.85% on 10 dates. These are retrospective returns conditional on fills. Future opening eligibility is unknown when ranking at the close. This comparison omits portfolio constraints and cannot justify deploying a winner.

[Policy results](validation.csv) · [Mean absolute tree SHAP values and shifts in training standard deviations](drift.csv)

Next, freeze candidate rankings before the opening, count missed entries as unused capital and compare the paper book with matched benchmarks on new US and Indian sessions. Preserve the release block until the forward sample supports review.
