# Four-stock historical validation · v0.3.1

**Decision: keep calls in dry run.** On these four stocks, the original SMA/RSI rule outperformed the three-strategy system with and without its model filter over the full period. Buy-and-hold finished first for each stock. The model's high scores did not predict frequent target hits.

[Interactive results](index.html) · [Detailed scorecard](scorecard.csv) · [Every scenario](comparison.csv) · [Trade ledger](trades.csv)

## Net cumulative returns

2 January 2020 to 28 December 2026, including modeled entry and exit costs. Each column is a separate, fully funded account per stock. Values are local-currency returns, with no currency conversion.

| Stock | Hold | v0.2 SMA/RSI | v0.3 all long setups | Model ≥58% | Model ≥62% |
|---|---:|---:|---:|---:|---:|
| AAPL | +382.13% | +91.02% | +24.73% | +6.50% | +2.54% |
| NVDA | +2,294.18% | +284.64% | −52.20% | −4.72% | −4.72% |
| RELIANCE.NS | +82.13% | +0.82% | −17.46% | −9.12% | −7.85% |
| TCS.NS | +35.60% | +13.23% | −19.61% | −10.51% | −8.70% |

The default research filter is 58%. The 62% column tests only the probability part of the voice rule. Archived point-in-time news and fundamentals were unavailable. No current values were backfilled. Price, volume and benchmark checks provide at most 80 of 100 evidence points. The full phone policy requires complete evidence, a score of at least 85 and 30 out-of-sample observations. **Neither filtered column represents actual call performance.** The three-year training samples never exceeded 19 completed non-overlapping events at the 301 long signal dates. Even before accounting for warm-up, that cannot support 30 separate within-window validation observations.

### Separate late window

2 January 2025 to 28 December 2026, starting flat. Thresholds were fixed before the comparison. The model may learn from matured past outcomes during the period. This is a chronological replay on selected stocks, not a prospective trial.

| Stock | Hold | v0.2 SMA/RSI | All setups | ≥58% | ≥62% |
|---|---:|---:|---:|---:|---:|
| AAPL | +39.06% | +4.70% | +16.28% | +7.46% | +3.46% |
| NVDA | +4.64% | +13.09% | −7.03% | 0.00% | 0.00% |
| RELIANCE.NS | +1.27% | −16.06% | +4.96% | −1.38% | 0.00% |
| TCS.NS | −34.92% | −10.56% | −16.54% | −14.74% | −13.02% |

Zero returns in this table mean cash throughout. Reliance's unfiltered result reversed direction in the late period, while TCS lost money under all five approaches. The early and late periods reset positions and are not meant to compound into the full period.

## Risk, activity and costs

| Stock | 58% trades | Target / stop / timeout | Sessions exposed | 58% max drawdown | Hold max drawdown | Mean net trade |
|---|---:|---:|---:|---:|---:|---:|
| AAPL | 7 | 4 / 3 / 0 | 2.56% | −8.04% | −33.36% | +0.96% |
| NVDA | 1 | 0 / 1 / 0 | 0.17% | −4.72% | −66.34% | −4.72% |
| RELIANCE.NS | 4 | 0 / 4 / 0 | 1.50% | −9.21% | −44.08% | −2.36% |
| TCS.NS | 9 | 1 / 5 / 3 | 3.53% | −17.52% | −53.39% | −1.17% |

- Across the four independent 58% simulations, 5 of 21 trades hit target (23.8%), 13 stopped out and 3 timed out. Seven made money, including two profitable timeouts. Mean estimated probability was 75.3%. Mean net trade was −0.86%. Only Apple exceeded the project’s 1.3 profit-factor target at 1.72, based on seven trades. At 62% there were 4 target hits in 18 trades.
- Full-period unfiltered totals were 35 targets, 79 stops and 28 timeouts over 142 trades. 41 entries had reward/risk below 1.5 at the next open despite qualifying at the previous close. Three additional entries opened outside their barriers and were canceled.
- The 58% portfolio had smaller drawdowns than fully invested hold. As a scale check, investing its realized exposure fraction in the stock at inception and leaving the remainder in cash beat it on both return and drawdown in all four cases. This uses hindsight and the stock weight drifts. It is a diagnostic, not an investable or strictly risk-matched benchmark.
- US cost assumption is 5 basis points per side (2 half-spread plus 3 slippage). India adds a 12 bp allowance per side for delivery charges and taxes, for 17 bp each way. [Zerodha's STT schedule](https://support.zerodha.com/category/account-opening/resident-individual/ri-charges/articles/how-is-the-securities-transaction-tax-stt-calculated) lists 10 bp on each delivery leg. These are constant scenario assumptions, not historical broker bills. Intraday round trips, minimum charges, market impact and tax details vary. Also tested zero, uniform 10 bp round trip and double the local assumptions.
- Using 10 bp round trip instead of 34 bp, Reliance’s v0.2 return rises from +0.82% to +16.44% and TCS's from +13.23% to +26.75%. Even at zero cost, unfiltered NVDA, Reliance and TCS lost money.

## Forecast quality

[Calibration bins](calibration.csv) · [By market, regime, stock and strategy](attribution.csv) · [Paired uncertainty](uncertainty.csv)

To compare forecasts on the same opportunities, take the unfiltered portfolio’s entry dates. Exclude one TCS trade entered 14 December 2026 that stopped out before the sample ended but did not have 12 potential trading sessions available. It stays in realized portfolio returns. This leaves 141 entries, of which 63 had no model probability and 78 could be scored.

| Measure, same 78 observations | Model | Rolling training hit rate |
|---|---:|---:|
| Mean probability | 30.3% | 27.6% |
| Actual target hits | 25.6% | 25.6% |
| Brier score, lower is better | 0.270 | 0.197 |
| Log loss, lower is better | 0.797 | 0.597 |

- The paired Brier difference was +0.0735, with an exploratory 95% interval of +0.022 to +0.132 from 5,000 resamples of 24 entry-quarter clusters. This preserves within-quarter dependence but cannot correct for selecting four survivors or dependence across quarters.
- On these same dates, 2 of 13 accepted opportunities hit target (15.4%, approximate Wilson interval 4.3%–42.2%). Of the 65 scored rejections, 18 hit target (27.7%). Another 15 hits lacked a forecast. The independently simulated 58% portfolio took 21 trades because skipping an entry frees cash to take later signals.
- On the full-horizon unfiltered subset, trend breakout/pullback averaged −0.53% per trade over 107 trades. Support bounces averaged −0.96% over 27. Pattern reversals averaged +1.39% over just seven. Results by regime and ticker are too sparse to pick winners. Wilson intervals in the CSV files are descriptive and assume independent observations.

## Improvements in priority order

1. **Keep the probability gate in research mode.** There are 20 features and only 12–19 events for fitted models. Benchmark a smaller regularized feature set, an expanding training window and a pooled model on a broader point-in-time universe. Require better holdout Brier score and log loss than the training base rate. Raising the threshold alone failed here.
2. **Align decisions and execution.** Train on executable fills. Test a predeclared entry limit based on minimum reward/risk, expired setups, overnight jumps and post-cost risk. Keep a separate log of new signals, unfilled orders and rejected opportunities. Do not assume this improves performance without a new holdout.
3. **Separate the trend rules.** Breakouts and pullbacks currently share a label. Test them separately against the simpler SMA/RSI signal, including trend-following exits versus the 12-session cap. Investigate the 25 stops in 35 unfiltered NVDA trades. Avoid tuning stop distances to these four histories.
4. **Measure exposure and turnover.** Compare at an advance-set risk budget with passive and cash alternatives. Include the broker’s actual cost breakdown, especially for India. Track performance relative to the base strategy on exactly the same candidate dates.
5. **Extend coverage before live use.** Obtain as-published fundamentals and news, constituent changes, delistings, timestamped corporate actions and additional markets. Reserve fresh future data and paper-trade for at least 2–4 weeks, longer if too few independent opportunities accrue. No live-call approval follows from this report.

## Replay and data record

- Downloaded 29 December 2026 using yfinance. [Apple](https://finance.yahoo.com/quote/AAPL/history/), [NVIDIA](https://finance.yahoo.com/quote/NVDA/history/), [Reliance](https://finance.yahoo.com/quote/RELIANCE.NS/history/), [TCS](https://finance.yahoo.com/quote/TCS.NS/history/), [S&P 500](https://finance.yahoo.com/quote/%5EGSPC/history/) and [Nifty 50](https://finance.yahoo.com/quote/%5ENSEI/history/) daily bars start in 2014. The sample ends on the latest common date. [Source audit and file hashes](sources.json). Yahoo adjusted close divided by close rescales OHLC. This approximates reinvested distributions using vendor adjustments available at download time. Corporate actions can be revised.
- Replaced two stale zero-volume stock bars on 18 March 2025 with [NSE equity archive](https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_18032025.csv) OHLCV, retaining that day’s adjustment factors. Dropped remaining zero-volume Indian placeholders on 24 April and 15 October 2014 and 15 January 2026. The Nifty close was missing 14 November 2020, so benchmark confirmation was unavailable. The exceptional November 2026 NVDA move agrees with [NVIDIA's own history](https://investor.nvidia.com/stock-info/stock-quote-and-chart/default.aspx). No complete exchange calendar reconciliation was performed.
- The primary comparison uses long-only cash accounts, no interest, no leverage, fractional holdings and one open trade per stock per policy. Funds are reinvested. The stock may be flat for long periods. Performance counts each market's own sessions, 1,756 US and 1,728 India. Exposure is the fraction of days with an intraday position, excluding exits at the open. Drawdown uses daily marks from starting capital. Sharpe assumes zero risk-free rate and 252 sessions. Profit factor divides positive cash P&L by absolute negative cash P&L. Blank means undefined.
- v0.2 commit 9e14e3c uses SMA20 above SMA50 and RSI14 below 70. The comparison trades this rule at the next open under common costs. [Original accounting](legacy.csv) separately applies its shifted close-to-close return and 10 bp per change in position, with no terminal sale fee. Under that convention the old rule returned +79.64%, +294.39%, +15.24% and +15.23% in table order.
- v0.3 selects the highest-scoring triggered setup at the prior close. Cash portfolios skip short setups. Model fitting retains both directions as in the project. The training window rolls three years per stock, skipping 130 initial sessions and purging overlapping and unresolved labels. Indicators retain their full prior warm-up. Fits use the existing standardized logistic regression, a minimum of 12 events and both outcomes. The outcome is target before stop within 12 sessions. These estimates are experimental.
- Entry assumes an idealized next open inside the barrier range. The first session counts. A gap through the stop exits at the open, a gap through the target exits at the target, and ambiguous intraday touches favor the stop. Terminal positions are liquidated at the last close. Daily bars cannot establish exact intraday order or guarantee executable prices. See [Investor.gov on order execution](https://www.investor.gov/introduction-investing/investing-basics/how-stock-markets-work/types-orders).
- [Daily equity](equity.csv) and [ledger](trades.csv) cover full-period local-cost runs. [Comparison](comparison.csv) contains all 240 combinations of stock, window, policy and costs. Columns storing returns, rates and exposure are fractions. Each symbol’s signals file includes reference prices on the adjusted scale, training size, base rate and last training exit. The public-price snapshot is local in the ignored data/v031 directory. This selected sample does not demonstrate performance in a broader universe.
