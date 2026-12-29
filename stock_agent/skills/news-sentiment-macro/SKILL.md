---
name: news-sentiment-macro
description: Methodology for filtering financial news catalysts versus noise, weighing source credibility, scoring near-term sentiment impact, and separating confirmed events from rumor.
---

# News, Sentiment & Catalyst Analysis Skill

Use this skill whenever summarizing news headlines, earnings catalysts, regulatory filings, or macro drivers.

## Rules
1. **Separate material catalysts from noise:**
   - **High impact:** Earnings beats/misses, guidance changes, M&A, regulatory/legal actions, major product launches, credit/rate decisions, executive departures, supply disruptions.
   - **Low impact:** Generic listicles, opinion pieces, recycled price-action summaries ("Stock rose 1% today").
2. **Recency & source weighting:** Prioritize recent headlines (last 24-72 hours) from primary or established financial outlets. Flag stale news or thin headline coverage as lower confidence.
3. **Check expectation gap:** Good news in a heavily rallied stock can still sell off; bad news already priced in may bounce. Always cross-reference news tone against recent price change.
4. **Balanced reporting:** Report the top bullish catalysts AND top bearish/risk headlines explicitly. Do not echo hype or sensational titles.
5. **No fabrication:** Quote or paraphrase only headlines and URLs returned by the news tool.
