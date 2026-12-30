# Pooled strategy model validation · v0.3.3

**Keep calls in dry run.** The two calibrated tree models produced only tiny gains over the training hit rate on unseen stocks. Both gains were within sampling uncertainty. None of the calibrated models qualified a single signal at 58% or 62%. Lowering thresholds to manufacture alerts would require a new independent evaluation.

[Experiment design](PROTOCOL.md) · [Model summary](summary.csv) · [Strategy results](scores.csv) · [Reliability bins](reliability.csv) · [Test forecasts](forecasts.csv) · [Event ledger](events.csv)

## Unseen companies, 2025–26

AMD, Oracle, Disney, Goldman Sachs, HCL Technologies, Kotak Mahindra Bank, Titan and Asian Paints were excluded from both fitting and calibration. There were 977 test opportunities across ten policies. Multiple strategies can trade the same stock on the same day. These are not 977 independent bets.

| Forecast | Brier per event | Brier weighting policies equally | Highest score | Count ≥58% |
|---|---:|---:|---:|---:|
| Training prevalence per policy | 0.16894 | 0.19859 | 41.4% | 0 |
| Logistic | 0.17266 | 0.20384 | 71.3% | 7 |
| LightGBM | 0.17312 | 0.20276 | 66.5% | 11 |
| CatBoost | 0.16961 | 0.19901 | 52.2% | 0 |
| Calibrated logistic | 0.17170 | 0.19810 | 49.6% | 0 |
| Calibrated LightGBM | 0.16884 | 0.19589 | 51.3% | 0 |
| Calibrated CatBoost | 0.16871 | 0.19655 | 48.2% | 0 |

Lower Brier scores mean smaller squared forecast errors. The event-weighted CatBoost difference versus baseline was −0.00023 with a descriptive 95% interval of −0.00309 to +0.00257. LightGBM's interval was −0.00335 to +0.00308. The intervals resample whole stocks 5,000 times. Eight clusters are few, and shared market shocks remain. Neither model reliably beat the baseline.

The original four stocks contributed another 429 test events. Their baseline scored 0.12317 versus 0.12711 for calibrated LightGBM and 0.12717 for calibrated CatBoost. The 32 development stocks contributed 3,865 later test events. Their baseline also beat every calibrated model. The previous [v0.3.1 system](../v031/REPORT.md) used different trade opportunities and reference-close labels, so its Brier score is not directly comparable.

## Method and constraints

- Data came from Yahoo Finance daily histories via yfinance. [Input audit](sources.json) records adjusted data hashes and removed rows. The new Indian histories use the [NSE archive](https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_18032025.csv) for March 18, 2025, rescaled using the previous close. Other zero-volume or incomplete sessions were excluded. The original four histories and indices reuse v0.3.1.
- Pooled 32 development stocks across the US and India. Training covered 2016–22 (15,631 events), logistic recalibration 2023–24 (4,816), and retrospective testing 2025 through December 28, 2026 (5,271). Every event had its entire potential horizon inside the split. [Training sizes](sizes.csv) range from 415 to 2,783 per policy.
- Five entry rules use EMA, weekly confirmation, Donchian, volatility contraction and market relative strength. Each has a 12-session fixed target and 63-session trailing variant. Fixed labels mean target first. Trailing labels mean profitable after costs. The two outcomes cannot be used interchangeably in voice alerts.
- Inputs are 63-session momentum, excess momentum, RSI14, normalized ATR, relative volume and distance from EMA20. Each strategy and exit has separate logistic, LightGBM and CatBoost fits. The model sees only signal-close inputs. Labels use qualifying next openings, 5 bp US or 17 bp Indian cost per leg, with the v0.3.2 gap and reward/risk checks. [Coverage](coverage.csv) separates missed openings from occupied periods.
- Threshold analysis uses the same filled opportunities for each model. Rejected trades do not create replacement opportunities. Mean trade returns in scores.csv are not portfolio returns. No live models or brokerage actions were activated.
- The fixed sample consists of selected survivors. Historical constituents, delisted firms and timestamped financial and news archives are still needed. Some data have already informed prior experiments. Reserve a genuinely new test period for any further optimization. Track paper performance and require evidence against the base rate before promoting a candidate.
