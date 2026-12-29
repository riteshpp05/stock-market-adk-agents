---
name: fundamental-valuation
description: Checklist combining FinRobot-style financial ratio verification with value/growth/GARP investor lenses (Buffett, Graham, Lynch) to score business quality and valuation discipline.
---

# Fundamental & Valuation Analysis Skill

Use this skill whenever evaluating company financials, earnings quality, balance-sheet health, or valuation multiples.

## Rules
1. **Compute, don't guess:** Cite only exact numbers returned by tools (`trailing_pe`, `forward_pe`, `peg_ratio`, `price_to_book`, `return_on_equity`, `revenue_growth`, `earnings_growth`, `debt_to_equity`, `free_cash_flow`, `profit_margins`, `analyst_target_mean`). Mark missing metrics as `N/A` rather than estimating.
2. **Three-lens sanity check (inspired by investor personas):**
   - **Quality / Buffett lens:** Durable margins, strong ROE (>15%), positive free cash flow, manageable debt.
   - **Value / Graham lens:** Reasonable P/E and P/B relative to growth and cash flow; margin of safety vs analyst consensus or historical trend.
   - **Growth / Lynch lens:** PEG near or below 1.5 with positive revenue and earnings momentum.
3. **Crypto / Index / ETF handling:** For non-equity assets (e.g., `BTC-USD`, `^NSEI`, ETFs) where earnings/ROE do not apply, state that fundamental equity ratios are not applicable and focus on macro/flow context instead.
4. **Red flags to highlight explicitly:** Negative free cash flow with rising debt, shrinking revenue, extreme forward multiple without matching earnings growth, or missing financial data.
