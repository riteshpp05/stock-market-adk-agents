# v0.3.2 · Opening prices, trend signals and exits

**Keep the alternatives in paper research.** Eight variants had positive returns on all four stocks across the full period. Three did so under double costs. None did so in the 2025–26 replay. No variant beat buy-and-hold on any stock over the full period.

[Interactive comparison](index.html) · [Protocol](PROTOCOL.md) · [Full-period scorecard](scorecard.csv) · [All scenarios](comparison.csv) · [Original report](../v031/REPORT.md)

## What changed

1. The research tool and new paper journal entries use an opening range. Each signal expires at the next open. Price must remain strictly between stop and target, within 2% of the reference and above or at 1.5 estimated reward/risk after costs. Live call eligibility remains subject to all previous evidence and probability gates.
2. Four original stocks were retested under common rules. We separated breakouts from pullbacks and replayed the three prior strategies individually. We compared original stops, volatility-adjusted stops, fixed targets and uncapped trailing exits over 12 or 63 sessions.
3. We added seven alternative entry rules with two exit policies each. Together with the ATR trailing experiment on the old signals, these cover the eight proposed strategy families. They are offline experiments. The ML model was neither retrained nor used to score new strategies.

## How much did entry checks and exits change?

Cumulative net returns from 2 January 2020 to 28 December 2026. Each account starts flat in local currency. Costs are 5 basis points per leg for the US, 17 for India. The first four rows use the previous implementations.

| Policy | AAPL | NVDA | RELIANCE.NS | TCS.NS |
|---|---:|---:|---:|---:|
| Buy and hold | +382.13% | +2,294.18% | +82.13% | +35.60% |
| v0.2 SMA/RSI | +91.02% | +284.64% | +0.82% | +13.23% |
| v0.3.1 all long setups | +24.73% | −52.20% | −17.46% | −19.61% |
| v0.3.1 ML ≥58% | +6.50% | −4.72% | −9.12% | −10.51% |
| Opening checks alone | +19.95% | −25.39% | −7.93% | +1.36% |
| Opening checks and ML ≥58% | +0.97% | −4.72% | −9.12% | −8.86% |
| Opening checks and ML ≥62% | +0.97% | −4.72% | −7.85% | −7.03% |
| Two-ATR stop, four-ATR target, 12 sessions | +42.28% | +10.63% | −2.21% | −6.95% |
| Original barriers, 63 sessions | +15.56% | +5.73% | +14.81% | +33.22% |
| Original stop then ATR trail, 12 sessions | +51.28% | −12.17% | −6.64% | +3.46% |
| Original stop then ATR trail, 63 sessions | +30.60% | +54.75% | +2.44% | +12.49% |

Of 301 original signals, 124 arose during an open position. Of the other 177, 60 failed the post-cost reward/risk test, 12 exceeded the gap limit and three opened beyond a barrier. All 102 entries cleared the new checks. The number of trades fell from 142 to 102. These are independent portfolios, so the 75 canceled opportunities are not simply 75 removed trades.

The 58% filter plus opening checks produced only 15 trades, two target hits, 11 stops and two timeouts. Do not relax the evidence gate or use a probability trained against the old reference-close labels to justify a trailing exit.

## Strategy results

New entry rules use a two-ATR starting stop and a four-ATR objective for the opening test. Fixed exits take that objective or stop within 12 sessions. Trailing exits remove the profit cap, ratchet the stop using the highest completed high less three current ATR, and end within 63 sessions. The trailing stop takes effect on the next session. Once raised, it cannot move down.

| Entry with trailing exit | AAPL | NVDA | RELIANCE.NS | TCS.NS | Trades |
|---|---:|---:|---:|---:|---:|
| EMA 20/50/200 | +50.75% | +248.69% | +27.20% | +35.09% | 168 |
| Donchian breakout | +129.28% | +605.28% | +20.66% | −14.37% | 124 |
| Market relative strength | +88.68% | +281.83% | +20.41% | −35.88% | 200 |
| Weekly and daily EMA | +56.54% | +249.12% | +28.39% | +32.80% | 167 |
| Volatility contraction | +65.87% | +299.72% | +5.63% | +19.77% | 54 |
| Sector relative strength | +57.55% | +441.97% | +9.77% | −42.37% | 163 |
| Regime switching | +60.76% | +93.03% | −9.32% | +21.47% | 132 |

| Same entry with fixed exit | AAPL | NVDA | RELIANCE.NS | TCS.NS | Trades |
|---|---:|---:|---:|---:|---:|
| EMA 20/50/200 | +26.36% | +121.89% | +40.29% | +5.55% | 342 |
| Donchian breakout | +79.52% | +356.45% | +60.03% | −11.13% | 207 |
| Market relative strength | +107.16% | +292.30% | +8.99% | −50.79% | 366 |
| Weekly and daily EMA | +31.22% | +125.14% | +41.65% | +11.01% | 339 |
| Volatility contraction | +51.99% | +60.65% | +13.58% | +6.75% | 60 |
| Sector relative strength | +54.19% | +411.21% | −8.70% | −53.53% | 287 |
| Regime switching | +72.52% | +44.46% | −11.88% | −10.01% | 244 |

### Original triggers traded individually

| Original entry with opening checks | AAPL | NVDA | RELIANCE.NS | TCS.NS | Trades |
|---|---:|---:|---:|---:|---:|
| Support bounce | −5.57% | −11.06% | +4.30% | −3.68% | 13 |
| Breakout or pullback | +25.09% | −17.89% | −16.25% | −0.60% | 84 |
| Breakout alone | 0.00% | 0.00% | −3.58% | −3.56% | 3 |
| Pullback alone | +25.09% | −17.89% | −16.28% | +1.04% | 83 |
| Reversal | −3.76% | +2.16% | +5.40% | +0.25% | 7 |

The original resistance breakout and the new Donchian rule are different signals. Only three of ten original breakout opportunities filled and all three stopped out. Five US breakout opportunities generated no fills. The original combined trend result was driven primarily by pullbacks. The individual books contain four extra original signals that did not win the selection step.

## Robustness and next tests

| Strategy | AAPL 2025–26 | NVDA 2025–26 | RELIANCE.NS 2025–26 | TCS.NS 2025–26 |
|---|---:|---:|---:|---:|
| Original barriers, 63 sessions | +10.56% | +3.04% | +3.80% | −6.12% |
| Original stop then ATR trail, 63 sessions | +9.66% | +2.16% | +0.17% | −15.04% |
| Weekly and daily EMA with trail | −7.25% | −24.91% | +6.79% | −5.86% |
| Donchian with trail | −0.59% | +2.33% | +9.94% | −24.05% |
| Volatility contraction with trail | −5.89% | +4.69% | −1.67% | −2.86% |

- **Prioritize exit validation.** Keeping the old barriers for 63 sessions instead of 12 improved three stocks while reducing Apple's return. This variant had positive full-period results even under double costs. Test the existing 12-session limit against 63 on new dates with the entry rule held constant.
- **Keep a simple EMA control.** Weekly and daily EMA with a trail had full-period profit factors of 1.34, 1.39, 1.34 and 1.46 in table order. Drawdowns were −26.5%, −37.7%, −33.5% and −21.2%. It beat v0.3.1 all setups on each stock, but lagged v0.2 on both US stocks. Daily EMA alone yielded nearly identical returns, including the same late-window results. Removing the single best Reliance trade from the weekly strategy's compounding, holding every other trade fixed, turns +28.39% into −6.02%.
- **Test transfer across sectors.** Donchian with a trail had the strongest US returns among these variants, with drawdowns of −15.6% for Apple and −32.5% for NVIDIA. It lost money on TCS. The TCS sector-relative runner lost 42.37% and drew down 54.6%. Avoid choosing a different best historical rule per stock.
- **Require fresh evidence.** Fifteen variants beat v0.3.1 all setups on every stock. None beat the original SMA/RSI rule on all four. Only the 63-session original bracket, EMA runner and weekly EMA runner were positive across all four at double costs. Fees also affect eligibility. No variant was positive on every stock in the late window. The late sample was previously inspected, and testing 26 variants increases the chance of lucky results. Reserve unseen dates and a wider historical universe before any promotion.
- **Rebuild the model labels next.** Use the actual paper entry basis and record expired orders separately. Forecasts for trailing strategies need their own outcome definitions. Compare with simple base rates on identical opportunities and test capital allocation, turnover and exposure before considering live use.

## Data, coverage and reproducibility

[Input audit](sources.json) · [Opening decisions](openings.csv) · [Trades](trades.csv) · [Daily equity](equity.csv)

The study uses the [previous data snapshot and NSE corrections](../v031/REPORT.md) plus real daily adjusted histories for [XLK](https://finance.yahoo.com/quote/XLK/history/), [SMH](https://finance.yahoo.com/quote/SMH/history/), [Nifty Energy](https://finance.yahoo.com/quote/%5ECNXENERGY/history/) and [Nifty IT](https://finance.yahoo.com/quote/%5ECNXIT/history/). The US funds are proxies and include distributions. The Indian price indices have a different dividend basis. Reliance is diversified, so Energy is an imperfect comparison. Missing dates in the 2020–26 stock sessions numbered 17 for Nifty Energy and two for Nifty IT. Both endpoints of every sector comparison must be present.

The command reproduced 240 prior controls and ran 26 variants × four stocks × three date windows × four fee assumptions. Full-period local-cost records include 29,199 candidate decisions and 3,565 simulated trades across 104 books. Many trades overlap across strategies and are not independent observations. Returns, rates and differences in the CSVs are fractions. The opening rule is an idealized conditional fill. Daily data cannot establish auction execution, slippage or exact intraday order. No live alerts or orders were used in this historical run. The selected stocks do not represent a point-in-time market universe.
