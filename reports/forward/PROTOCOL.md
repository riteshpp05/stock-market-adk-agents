# Forward protocol · 30 December 2026

Keep all 10 v0.3.3 policies and label definitions. Evaluate on 12 additional Indian stocks named in forward.py. Run the original four and the 12 previous US validation stocks as descriptive comparisons only. Reuse 2025–26 dates. No prospective claim.

For each calendar quarter, use only v0.3.3 pool rows with exits before the start of the quarter. Compare the original training rate, expanding rate and a 50/50 blend of expanding rate and standardized logistic regression with C=0.001. Include relative strength, volatility, RSI, distance to EMA20 and country. Evaluate a six-feature control and feature removals separately. Preserve 58% and local costs. Compare Brier, log loss, classification at 50%, sample size and threshold selections. Resample entire tickers for uncertainty. No automatic promotion.

Paper desk runs independently. Use only completed sessions. Record both accepted and rejected decisions, paper orders and outcomes in a separate SQLite file. Keep all external delivery disabled. Evaluate at 14 and 28 elapsed days, extending as needed. No strategy changes based on the holdout.
