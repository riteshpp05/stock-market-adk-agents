# v0.3.3 frozen research design

Use the fixed 32 training and eight unseen stocks in universe.py. Never fit on the four original stocks or the eight held-out names. Train on signals from 2016–2022, calibrate in 2023–24 and test in 2025–26 through 28 December. Require all candidate holding sessions inside each split. Do not include partial horizons or recycle the test for model selection.

Use v0.3.2 EMA, weekly, Donchian, contraction and market-relative signals. Fit a separate cross-stock model for each strategy and exit pair. Fixed 12-session labels predict target before stop. Trailing 63-session labels predict positive return after costs. Compare a training prevalence baseline, standardized logistic regression, LightGBM and CatBoost with fixed small trees. Compare raw scores and logistic recalibration. Keep identical non-overlapping filled opportunities per symbol and rule across models. Compare all entries and matched subsets at 0.58 and 0.62. No immediate replacement trades after abstention. No new alerts or trading. Existing v0.3.1 ML control stays separate because its setups differ.

The panel is purposively sampled and subject to survivor bias. Fresh dates relative to model fitting do not constitute a prospective live trial. Freeze further tuning until new data are available.
