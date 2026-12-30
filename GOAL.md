# Project Goal & Master Plan — `stock-market-adk-agents`

> **Autonomous paper study started 30 December 2026.** [Dashboard](http://127.0.0.1:8743/) · [Latest validation](reports/forward/REPORT.md) · [Protocol](reports/forward/PROTOCOL.md). Live promotion remains blocked. Keep calls in dry run.
> **Core Rule:** Honest math over fake confidence. Calls are **decision-support research briefings** (human places trades manually — no blind auto-execution).

---

## 1. The Vision (End-to-End Flow)

Build an autonomous Google ADK multi-agent system that acts like a disciplined research desk and calls the user **only** when a high-conviction, rule-verified trade setup appears:

```text
[1. INFORMATION GATHERER]
  Live OHLCV + Benchmark Index (^GSPC / ^NSEI) + TradingView ratings
  + Fundamentals (Buffett/Graham/Lynch) + News & Macro Catalysts
                │
                ▼
[2. ANALYZER]
  Objective S/R Zones (Volume-Weighted KDE + DBSCAN swing clusters)
  + Chart & Candlestick Patterns + Market Regime (ADX / Volatility / Trend)
  + News Sentiment (lexicon with optional FinBERT)
                │
                ▼
[3. 3 MAIN STRATEGIES (Pick Active Setup + Exact Price Levels)]
  • Strategy 1: S/R Bounce / Mean-Reversion
  • Strategy 2: Trend Breakout / EMA Pullback
  • Strategy 3: Confirmed Pattern Reversal (Double Bottom / H&S / 3-Line Strike)
  → Each outputs: Side, Reference Entry, Stop-Loss (SL), Target (TP), Risk:Reward
                │
                ▼
[4. META-LABEL & CONVICTION GATE]
  Purged walk-forward Triple-Barrier Meta-Labeling (P(hit TP before SL))
  + Confluence Checklist Score (Strategy + Regime + Fundamentals + News + R:R)
                │
                ▼
[5. CALLING & ALERT AGENT]
  Triggers ONLY when setup clears threshold + cooldown + daily cap:
  📞 Phone Call (Twilio Voice / Bolna AI):
     "Setup on <TICKER> via <STRATEGY>. Reference entry <ENTRY>,
      stop-loss <SL>, target <TP>, R:R <RR>. Estimated target-first probability <P>%,
      confluence <C>/100. Research only, confirm before placing."
```

---

## 2. The Crucial "90% Confidence" Reality Check

Keep **two separate numbers** — never mix them up:

- Target-first probability estimates whether the target is touched before the stop within the stated holding period. Both stop and timeout are negative labels. Report profitable trades and net expectancy separately.
- Confluence uses fixed weights totaling 100. Report available evidence separately. Never increase model probability with checklist points or directional forecasts.
- Treat thresholds as hypotheses. Start with 0.62 estimated probability, 85/100 confluence, reward/risk >= 1.5, complete evidence and a compatible regime. Validate against untouched data before enabling calls. Abstain when evidence is insufficient.
- A probability estimate is experimental until reliability has been measured. No promised accuracy or call frequency.

## 3. The 3 Core Strategies to Implement (`v0.3.0`)

1. **Strategy 1 — Support/Resistance Bounce (Mean-Reversion)**
   - **When:** Price pulls into a verified KDE High-Volume Node or DBSCAN support zone, RSI-14 stabilizes/turns up, broader index is NOT in panic breakdown.
   - **Entry:** Close near support zone with confirmation bar.
   - **Stop-Loss (SL):** Below lower edge of support zone minus buffer (`0.5–1.0× ATR-14`).
   - **Target (TP):** Nearest verified resistance zone (require `R:R >= 1.5`).

2. **Strategy 2 — Trend Breakout / EMA-20 Pullback**
   - **When:** Broader index (`^GSPC` / `^NSEI`) > SMA-200, stock EMA-20 > SMA-50, ADX-14 ≥ 20 (trending regime), and either volume-backed breakout above resistance OR pullback bounce at EMA-20.
   - **Entry:** Breakout close above resistance (or EMA-20 reclaim close).
   - **Stop-Loss (SL):** `1.5× ATR-14` below entry (or below broken resistance/EMA-20).
   - **Target (TP):** `2.5–3.0× ATR-14` or next higher KDE resistance zone.

3. **Strategy 3 — Confirmed Pattern Reversal**
   - **When:** Strict programmatic **Double Bottom**, **Head & Shoulders Bottom**, or **Three Line Strike** with volume expansion on neckline/confirmation close + macro trend filter.
   - **Entry:** Neckline breakout close.
   - **Stop-Loss (SL):** Below second trough / right shoulder / `1.5× ATR-14`.
   - **Target (TP):** Measured-move height (neckline + pattern depth) or next major resistance zone.

---

## 4. Safe Calling Rules & Spoken Call Template

- **Exact Spoken Format:**
  > *"Alert for `<TICKER>`, `<STRATEGY_NAME>`. Reference entry near `<ENTRY>`. Suggested stop-loss `<SL>`. Target `<TP>`. Risk-to-reward `<R:R>`. Estimated target-first probability `<P>` percent; checklist score `<C>` out of 100. Key risk: `<TOP_RISK>`. This is automated research, not financial advice."*
- **Safety Gates (Non-Negotiable):**
  - Default `ALLOW_LIVE_CALLS=false` until tested in `dry_run` + paper tracking for 2–4 weeks.
  - Atomic SQLite cooldown (`MIN_ALERT_COOLDOWN_SECONDS=900`) and daily call cap (`MAX_DAILY_CALLS=5`).
  - No automatic real-money brokerage order placement (human always confirms and places the trade).
  - Every called setup is logged to a dedicated `setup_journal` linked to alert records and auto-scored later (TP hit vs. SL hit vs. Timeout) to measure **real live hit rate**.

---

## 5. Delivery roadmap and acceptance criteria

### Forward observation · in progress

- [x] Started the isolated USD and INR paper books in `data/forward_paper.db`. The universe includes 1,031 distinct symbols. The scanner prioritizes active holdings. A completed scan may legitimately produce no position.
- [x] Added dated NSE delivery and institutional flow data, advance/decline counts, ownership and audit metrics when available, and the next Fed and RBI meetings. Verified six missing NSE bars against matching prior closes. The first four failed jobs remain auditable after recovery.
- [x] Compared ten policies on 3,345 replay events across 28 symbols with quarterly expanding training and feature removal. The blend beat the prior calibrated models but trailed fixed historical rates on the original four and new Indian stocks. No selection at 58%.
- [x] Evaluated 2,758 directional windows. Original four accuracy improved from 51.52% to 53.55%. Broader results were mixed. Log forward forecasts separately from paper orders and score after five observed sessions. Never treat direction as probability of hitting a price target.
- [x] Passed 73 tests and checked live HTTP responses and rendered Chrome output. Provider tests for calling remain local.
- [ ] Check completion, retries and stale data for the full first sweep. Compare live and replay decisions after fills. Review on 13 and 27 January 2027 and extend if needed.
- [ ] Obtain historical membership, delistings, publication-time news, point-in-time ownership and auditor filings, block and bulk trades, promoter pledge changes and earnings archives. Current snapshots cannot substitute for these datasets.
- [ ] Validate external TradingView delivery and two-way Bolna calls with authorized accounts. Verify weekend restarts, outage notification and long-run availability. Preserve manual release review.

### v0.3.0 | Correctness first
- Preserve Google ADK analysts, debate and risk review. Python verifies eligibility and supplies all spoken numbers. Keep manual execution and live calls off by default.
- Test target-first labels, profitable timeouts, long/short gaps, stop-first ambiguous bars and drawdown from initial equity.
- Use prior completed bars for breakout levels in research and replay. Use a fixed checklist denominator and disclose missing inputs.
- Require fresh, verified strategy evidence, valid prices, recomputed reward/risk, adequate sample history, aligned benchmark and regime. Deduplicate reservations and journal paper and live attempts before provider dispatch.
- Track target, stop and timeout outcomes separately from horizon direction. Expose counts and rates with sample sizes. Regression tests must use isolated storage and mocked providers.

**Local implementation:** Voice decisions re-evaluate the requested symbol, require 30 out-of-sample observations as a provisional minimum and use the latest weekday close plus a ten-minute buffer. Holidays may suppress calls. The API reconciles pending setups and forecasts on startup and hourly. /predictions reports directional accuracy separately from paper outcomes. These checks do not establish calibration.

### v0.3.1 | Historical validation

**29 December 2026 result** · [Report](reports/v031/REPORT.md) · [Interactive comparison](reports/v031/index.html)

- [x] Evaluated AAPL, NVDA, RELIANCE.NS and TCS.NS from 2 January 2020 to 28 December 2026 using real adjusted daily prices, next-open execution, four cost scenarios and separate early and late windows.
- [x] Compared cash buy-and-hold, v0.2 SMA/RSI, all long setups and the 58% and 62% model filters. Checked 425 simulated trades across 20 full-period books.
- [x] Measured calibration, base-rate performance, abstentions, outcomes and exposure. The 58% filter reached target in 5 of 21 trades. On 78 matched forecasts the model Brier score was 0.270 versus 0.197 for the training hit rate. Lower is better.
- [ ] Before reconsidering live use, address small training sets, align labels with actual entry fills, split breakout and pullback attribution, and validate on additional symbols and new dates. Do not lower safety thresholds to force calls.
- [ ] Full voice-policy replay still requires as-published news and fundamental archives. Universe-wide validation still requires historical membership and delistings. The current evidence covers the price-based rules on four selected stocks.

**Validation requirements**
- Compare v0.2, unfiltered strategies, filtered strategies and buy-and-hold on identical out-of-sample dates for AAPL, NVDA, RELIANCE.NS and TCS.NS. Expand to a point-in-time universe with delistings and corporate actions.
- Purge overlapping labels. Lock thresholds before the final holdout. Model next executable fills, unfilled orders, gaps, spreads, slippage, market-specific costs and a 10 bps reference case. Replay historical news and fundamentals only as known then.
- Report TP/SL/timeout counts, profitability, net expectancy, profit factor, drawdown, exposure, baseline lift, abstentions, missed opportunities and uncertainty by regime, market and strategy. Evaluate reliability curves, Brier score and log loss against a base-rate forecast.

### v0.3.2 | Opening safeguards, adaptive stops and exit experiments

**29 December 2026** · [Comparison dashboard](reports/v032/index.html) · [Findings](reports/v032/REPORT.md) · [Protocol](reports/v032/PROTOCOL.md) · [All scenarios](reports/v032/comparison.csv)

- [x] Add opening ranges and one-session expiry to research and paper tracking. Cancel entries outside the barriers, more than 2% from reference or below 1.5 reward/risk after costs. Record missed openings separately. Existing journal entries retain their original assumptions.
- [x] Reconstruct all 301 previous selected signals and separate breakout, pullback, bounce and reversal attribution. The revised opening test on the original signals filled 102 positions, skipped 124 while invested and canceled 75.
- [x] Test EMA trend, Donchian breakout, ATR trailing exits, market relative strength, weekly/daily confirmation, volatility contraction, sector relative strength and regime switching. Use adjusted US and Indian histories, seven new entry rules with two exit styles, and separate controls for the original strategies.
- [x] Reproduce 240 earlier scenarios and check 1,248 new summaries, 3,565 simulated full-period trades and 29,199 opening decisions. The test suite passed 63 tests. Results are exploratory because these four stocks and dates were already inspected.

| Cumulative return, 2 Jan 2020 to 28 Dec 2026 | AAPL | NVDA | RELIANCE.NS | TCS.NS |
|---|---:|---:|---:|---:|
| Buy and hold | +382.13% | +2,294.18% | +82.13% | +35.60% |
| v0.2 SMA/RSI | +91.02% | +284.64% | +0.82% | +13.23% |
| v0.3.1 unfiltered | +24.73% | −52.20% | −17.46% | −19.61% |
| v0.3.2 opening checks only | +19.95% | −25.39% | −7.93% | +1.36% |
| Original entries with checks and 63-session ATR trail | +30.60% | +54.75% | +2.44% | +12.49% |
| Weekly and daily EMA with ATR trail | +56.54% | +249.12% | +28.39% | +32.80% |
| Donchian with ATR trail | +129.28% | +605.28% | +20.66% | −14.37% |

**Decision:** No experimental strategy is approved for live escalation. Eight of 26 variants were profitable on all four stocks over the full period. Only the original 63-session fixed bracket, daily EMA runner and weekly EMA runner remained profitable across all four at double costs. None were profitable on all four in 2025–26. Test these three against passive exposure and the original SMA/RSI rule on fresh stocks and dates. Do not select a different historical winner per symbol.

### v0.3.3 | Rebuild training data and the probability model

**29 December 2026** · [Validation report](reports/v033/REPORT.md) · [Scores](reports/v033/scores.csv) · [Uncertainty](reports/v033/summary.csv)

- [x] Replayed 25,718 filled setup events on 44 stocks. Used 32 for training and calibration, eight independent names for evaluation, and the four prior names for a separate comparison. Training, calibration and testing were chronologically separated.
- [x] Trained 30 offline models across five signal families and two exits. Compared reduced-feature logistic regression, LightGBM and CatBoost, both raw and calibrated, against training prevalence.
- [x] Evaluated 977 held-out-stock opportunities. Calibrated CatBoost scored 0.16871 versus 0.16894 baseline. Stock-level uncertainty included zero improvement. No calibrated model passed the 58% threshold. No new model was promoted.
- [ ] Extend the fixed-window study with expanding training windows and a broader point-in-time universe. Do not reuse this test set for tuning.

- [x] Use next-open fills, include both legs of costs and exclude missed entries from trade outcomes. Track fill coverage, fixed-target hits, profitability and trailing-exit expectancy. Preserve the previous model as a separate historical control.
- [ ] Acquire point-in-time constituents, delistings, financial releases and dated news. Record provenance, signal time, entry eligibility, decision, execution and resolution. Avoid survivorship and publication-time leakage.
- [ ] Compare reduced-feature regularized models, expanding training windows and pooled models with historical base rates. Purge unresolved and overlapping events across symbols at each split. Report independent sample sizes, exposure and trading costs.

### v0.3.4 | Independent calibration and release review

- [x] Replayed ten fixed policies on 12 additional US stocks. All three calibrated models trailed the base rate on mean Brier score. Zero trades qualified. [Review the results](reports/v034/REPORT.md).
- [ ] Collect new calendar dates and Indian holdouts with frozen thresholds. Complete at least 2–4 weeks of forward observation and extend where sample sizes remain small.

- [ ] Freeze rules before evaluating previously unseen dates and symbols. Test calibration on a separate period, then evaluate Brier score, log loss, reliability, net expectancy, profit factor and drawdown on untouched data.
- [ ] Require robust improvement over simple controls after costs and sufficient paper outcomes before considering live calls. Preserve the original safety gates. Continue working on monitoring in dry run.

### v0.4.0 | Autonomous operations
- [x] Implemented exchange calendars, scheduled paper scans, six index snapshots, sector symbols, priority webhook queue, deduplication, retries and dead letters. Verified the four core symbols on real daily data.
- [ ] Verify full-universe throughput, calendar exceptions, constituent refresh, outage alerts, provider fallback and webhook delivery from the actual provider.
- Schedule finalized bars and daily journal reconciliation using NSE and US exchange calendars, holidays, special sessions, early closes and daylight saving. Validate timestamps, splits, stale or missing candles, provider availability and fallback provenance.
- Scan watchlists, Nifty 50/Next 50/500, banks and sectors, S&P 500, Nasdaq-100 and sector ETFs. Filter liquidity and data quality before technical ranking. Run expensive AI research only on finalists. Permit zero alerts.
- Authenticate, deduplicate and durably enqueue TradingView events before acknowledging within three seconds. Add retries, dead-letter inspection, rate limits, delivery metrics and outage alerts. Verify provider compatibility.

### v0.5.0 | Market context
- [x] Added timeframe trends, relative strength, breadth, volatility checks, volume flow and profile, company data, news and a local event veto. Intraday enrichment runs on core names and finalists.
- [ ] Validate incremental predictive value by feature. Source dated institutional flows, ownership, audit and economic releases. Local event coverage is incomplete.
- Test monthly and weekly structure, daily signals, hourly confirmation and 15-minute timing independently. Rank sector and stock relative strength. Measure breadth, advance/decline, VIX, India VIX, panic and recovery regimes.
- Evaluate relative/delivery volume, volume profile, anchored VWAP, OBV, accumulation/distribution, divergence, block and bulk deals and FII/DII flows. Treat activity as evidence, never proof of intent.
- Add earnings surprises, growth, cash flow, ROCE/ROE, debt coverage, promoter pledges, insider and auditor disclosures, corporate actions and RBI/Fed calendars. Flag event risk.

### v0.6.0 | Paper portfolio
- [x] Built separate USD and INR long-only books with next-open checks, gap handling, fees, stop-first resolution, exposure limits, paired-return correlation and daily and weekly P&L.
- [ ] Observe actual paper fills and reconcile with replay. Verify large gaps, suspended symbols, portfolio-wide simultaneous fills and stresses beyond a uniform 5% fall.
- Track cash, fills, open risk, sizing, concentration, correlated positions, sector exposure, gaps, liquidity stress, scenario losses and daily/weekly limits. Add portfolio and event vetoes before escalation.

### v0.7.0 | Research dashboard
- [x] FastAPI serves the polling desk at `/`. Checked HTTP responses, scan records, rejection details and frozen Q&A locally. Headless Chrome rendered four stock rows, 70 candles and two portfolio panels. Accessibility and microphone checks remain open.
- Build on FastAPI. Show market health, watchlists, sector ranks, annotated candles, levels, sources, bull/bear cases, alerts, open paper positions, historical results and explicit rejection reasons.

### v0.8.0 | Model experiments
- [x] Added same-session LambdaRank selection, tree SHAP contributions, standardized feature shifts and hashed source snapshots to the independent replay. Ranking results varied by policy.
- [ ] Repeat ranking on future dates, compare regime and Qlib factors and run paired sentiment tests. No foundation model or RL deployment.
- Benchmark logistic regression against LightGBM/CatBoost and ranking models. Test calibration on independent windows, SHAP explanations, regime models, Qlib factors and optional FinBERT versus lexicon. Monitor drift and version datasets, models and decisions. Keep Chronos, TimesFM, Kronos and reinforcement learning experimental until incremental value survives costs and holdouts.

### v0.9.0 | Research conversations
- [x] Implemented browser speech controls, typed Q&A and a secret-protected read-only Bolna callback tied to a scan ID. Local tests cover authentication and historical exposure.
- [ ] Verify provider tool mapping, transcription, interruption, privacy and spoken accuracy with an authorized test call. No external call was made.
- Deduplicate news, retain publication times and source links, summarize catalysts and conflicting evidence. Test two-way Bolna Q&A about risk, invalidation, historical results and exposure using the frozen decision record.

### v1.0 | Release criteria
- Require meaningful out-of-sample improvement after costs, profit factor above 1.3 and lower drawdown than buy-and-hold on comparable exposure. Report uncertainty and failures.
- Run at least 2-4 weeks of dry runs and extend until independent sample counts support conclusions. Reconcile live and replay behavior, duplicate suppression, stale-data failures and spoken details. Require explicit operator enablement for live calls. No automatic orders.
