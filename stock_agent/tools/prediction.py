from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .market_data import compute_indicator_frame, fetch_history_df, normalize_ticker


def _finite_or(value: float, fallback: float = 0.0) -> float:
    return float(value) if np.isfinite(value) else fallback


def _build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create strictly backward-looking price/volume features using shared indicators."""
    ind = compute_indicator_frame(df)
    close = ind["close"]
    volume = ind["volume"]
    ret1 = close.pct_change()

    vol_mean = volume.rolling(20).mean()
    vol_std = volume.rolling(20).std().replace(0.0, np.nan)
    vol_z = ((volume - vol_mean) / vol_std).fillna(0.0).clip(-4.0, 4.0)

    feat = pd.DataFrame(
        {
            "ret_1d": ret1,
            "ret_3d": close.pct_change(3),
            "ret_5d": close.pct_change(5),
            "ret_10d": close.pct_change(10),
            "ret_20d": close.pct_change(20),
            "dist_sma10": close / ind["sma_10"].replace(0.0, np.nan) - 1.0,
            "dist_sma20": close / ind["sma_20"].replace(0.0, np.nan) - 1.0,
            "dist_sma50": close / ind["sma_50"].replace(0.0, np.nan) - 1.0,
            "macd_hist_pct": ind["macd_hist"] / close.replace(0.0, np.nan),
            "rsi_14_scaled": (ind["rsi_14"] - 50.0) / 50.0,
            "bb_pct_b": ind["bb_pct_b"],
            "atr_pct": ind["atr_pct"],
            "vol_10d": ret1.rolling(10).std(),
            "vol_20d": ret1.rolling(20).std(),
            "volume_z": vol_z,
        },
        index=df.index,
    )
    return feat.replace([np.inf, -np.inf], np.nan)


def forecast_stock_df(
    df: pd.DataFrame,
    horizon_days: int = 5,
    ticker: str = "UNKNOWN",
) -> dict[str, Any]:
    """Run leak-free walk-forward ML ensemble forecasting over an OHLCV DataFrame.

    shortcut: Uses Ridge + LogisticRegression + HistGradientBoosting baseline on price/volume features.
    Upgrade to Chronos/TimesFM or Qlib factor pipeline when GPU/heavy ML dependencies are desired.
    """
    horizon = max(1, min(int(horizon_days), 20))
    feats = _build_features(df)
    close = df["Close"].astype(float)
    fwd_ret = close.shift(-horizon) / close.replace(0.0, np.nan) - 1.0

    dataset = feats.copy()
    dataset["target_ret"] = fwd_ret
    dataset["target_up"] = (fwd_ret > 0).astype(int)

    feature_cols = list(feats.columns)
    labeled = dataset.dropna(subset=feature_cols + ["target_ret"])
    if len(labeled) < 120:
        return {
            "status": "error",
            "ticker": ticker,
            "error": f"Insufficient history ({len(labeled)} clean samples; need >= 120).",
        }

    X = labeled[feature_cols].to_numpy(dtype=float)
    y_ret = labeled["target_ret"].to_numpy(dtype=float)
    y_up = labeled["target_up"].to_numpy(dtype=int)

    latest_price = _finite_or(float(close.iloc[-1]), 0.0)
    if latest_price <= 0:
        return {"status": "error", "ticker": ticker, "error": "Latest price is invalid (<= 0)."}

    # Handle degenerate flat series (single class throughout history) cleanly without NaNs
    if len(np.unique(y_up)) < 2:
        return {
            "status": "ok",
            "ticker": ticker,
            "as_of_date": str(df.index[-1].date()),
            "horizon_trading_days": horizon,
            "current_price": round(latest_price, 4),
            "direction_bias": "NEUTRAL",
            "probability_up": 0.5,
            "predicted_return_pct": 0.0,
            "price_range": {
                "low_1sigma": round(latest_price, 4),
                "base": round(latest_price, 4),
                "high_1sigma": round(latest_price, 4),
            },
            "calibrated_confidence": 0.25,
            "walk_forward_metrics": {
                "directional_accuracy": 0.5,
                "majority_baseline_accuracy": 1.0,
                "brier_score": 0.25,
                "mae_return_pct": 0.0,
                "oos_sample_count": 0,
                "predictability_flag": "NEAR_RANDOM",
            },
            "model_note": "Degenerate flat/single-direction series; returned neutral baseline forecast.",
        }

    # Strictly purged expanding-window walk-forward validation (gap >= horizon avoids label leakage)
    n = len(labeled)
    min_train = max(80, int(n * 0.55))
    step = max(5, horizon)

    oos_probs: list[float] = []
    oos_rets: list[float] = []
    oos_true_up: list[int] = []
    oos_true_ret: list[float] = []

    for split_end in range(min_train, n - step, step):
        train_end = max(60, split_end - horizon)
        X_tr, y_ret_tr, y_up_tr = X[:train_end], y_ret[:train_end], y_up[:train_end]
        X_te = X[split_end : split_end + step]
        if len(np.unique(y_up_tr)) < 2 or len(X_te) == 0:
            continue

        reg = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=10.0))])
        clf_lr = Pipeline(
            [("scaler", StandardScaler()), ("model", LogisticRegression(C=0.5, max_iter=500))]
        )
        clf_gb = HistGradientBoostingClassifier(
            max_depth=3, max_iter=60, learning_rate=0.05, l2_regularization=2.0, random_state=42
        )

        reg.fit(X_tr, y_ret_tr)
        clf_lr.fit(X_tr, y_up_tr)
        clf_gb.fit(X_tr, y_up_tr)

        p_ens = 0.55 * clf_lr.predict_proba(X_te)[:, 1] + 0.45 * clf_gb.predict_proba(X_te)[:, 1]
        r_pred = np.clip(reg.predict(X_te), -0.20, 0.20)

        oos_probs.extend(p_ens.tolist())
        oos_rets.extend(r_pred.tolist())
        oos_true_up.extend(y_up[split_end : split_end + step].tolist())
        oos_true_ret.extend(y_ret[split_end : split_end + step].tolist())

    if len(oos_true_up) < 15:
        return {
            "status": "error",
            "ticker": ticker,
            "error": "Not enough out-of-sample walk-forward windows to evaluate reliability.",
        }

    probs_arr = np.array(oos_probs)
    true_up_arr = np.array(oos_true_up)
    pred_up_arr = (probs_arr >= 0.5).astype(int)
    rets_arr = np.array(oos_rets)
    true_ret_arr = np.array(oos_true_ret)

    dir_acc = _finite_or(float(np.mean(pred_up_arr == true_up_arr)), 0.5)
    majority_baseline = _finite_or(float(max(np.mean(true_up_arr == 1), np.mean(true_up_arr == 0))), 0.5)
    brier = _finite_or(float(np.mean((probs_arr - true_up_arr) ** 2)), 0.25)
    mae_ret_pct = _finite_or(float(np.mean(np.abs(rets_arr - true_ret_arr)) * 100.0), 0.0)
    resid_std = _finite_or(float(np.std(true_ret_arr - rets_arr)), 0.0)

    # Fit final ensemble on all labeled data
    reg_full = Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=10.0))])
    clf_lr_full = Pipeline(
        [("scaler", StandardScaler()), ("model", LogisticRegression(C=0.5, max_iter=500))]
    )
    clf_gb_full = HistGradientBoostingClassifier(
        max_depth=3, max_iter=60, learning_rate=0.05, l2_regularization=2.0, random_state=42
    )
    reg_full.fit(X, y_ret)
    clf_lr_full.fit(X, y_up)
    clf_gb_full.fit(X, y_up)

    latest_row = feats.dropna(subset=feature_cols).iloc[[-1]][feature_cols].to_numpy(dtype=float)
    prob_up = _finite_or(
        float(0.55 * clf_lr_full.predict_proba(latest_row)[0, 1] + 0.45 * clf_gb_full.predict_proba(latest_row)[0, 1]),
        0.5,
    )
    pred_ret = _finite_or(float(np.clip(reg_full.predict(latest_row)[0], -0.20, 0.20)), 0.0)

    vol_daily = _finite_or(float(close.pct_change().tail(20).std()), 0.0)
    cone_std = max(resid_std, vol_daily * np.sqrt(horizon), 0.0)
    base_target = latest_price * (1.0 + pred_ret)
    low_target = latest_price * max(0.0, 1.0 + pred_ret - cone_std)
    high_target = latest_price * (1.0 + pred_ret + cone_std)

    edge = dir_acc - 0.5
    reliability = (
        "EDGE_DETECTED"
        if dir_acc >= 0.56 and dir_acc > majority_baseline
        else "WEAK_EDGE"
        if dir_acc >= 0.52
        else "NEAR_RANDOM"
    )
    raw_strength = abs(prob_up - 0.5) * 2.0
    calibrated_conf = round(max(0.25, min(0.88, 0.45 + 0.35 * raw_strength + 0.6 * max(-0.1, edge))), 2)
    direction = "BULLISH" if prob_up >= 0.55 else "BEARISH" if prob_up <= 0.45 else "NEUTRAL"

    return {
        "status": "ok",
        "ticker": ticker,
        "as_of_date": str(df.index[-1].date()),
        "horizon_trading_days": horizon,
        "current_price": round(latest_price, 4),
        "direction_bias": direction,
        "probability_up": round(prob_up, 3),
        "predicted_return_pct": round(pred_ret * 100.0, 2),
        "price_range": {
            "low_1sigma": round(low_target, 4),
            "base": round(base_target, 4),
            "high_1sigma": round(high_target, 4),
        },
        "calibrated_confidence": calibrated_conf,
        "walk_forward_metrics": {
            "directional_accuracy": round(dir_acc, 3),
            "majority_baseline_accuracy": round(majority_baseline, 3),
            "brier_score": round(brier, 3),
            "mae_return_pct": round(mae_ret_pct, 2),
            "oos_sample_count": len(oos_true_up),
            "predictability_flag": reliability,
        },
        "model_note": "Ensemble (Ridge + LogisticRegression + HistGradientBoosting) with purged walk-forward validation. Probabilistic signal only, not a guarantee.",
    }


def forecast_stock_price(ticker: str, horizon_days: int = 5, period: str = "2y") -> dict[str, Any]:
    """Generate a leak-free walk-forward probabilistic stock price forecast and range.

    Args:
        ticker: Stock/ETF/crypto symbol (e.g. 'AAPL', 'INFY.NS', 'BTC-USD').
        horizon_days: Forecast horizon in trading days (1..20, default 5).
        period: Historical window fetched from yfinance (default '2y').

    Returns:
        Predicted direction, probability_up, expected price range, calibrated confidence, and OOS metrics.
    """
    try:
        symbol = normalize_ticker(ticker)
        df = fetch_history_df(symbol, period=period, interval="1d")
        return forecast_stock_df(df, horizon_days=horizon_days, ticker=symbol)
    except Exception as exc:
        return {"status": "error", "ticker": ticker, "error": str(exc)}


def backtest_sma_rsi_strategy(ticker: str, period: str = "2y") -> dict[str, Any]:
    """Backtest a simple long-only SMA20/SMA50 + RSI<70 rule strategy versus buy-and-hold.

    Args:
        ticker: Stock/ETF/crypto symbol.
        period: Lookback window (default '2y').

    Returns:
        Comparison metrics: strategy vs buy-and-hold total return, max drawdown, Sharpe ratio, and trades.
    """
    try:
        symbol = normalize_ticker(ticker)
        df = fetch_history_df(symbol, period=period, interval="1d")
        ind = compute_indicator_frame(df)
        close = ind["close"]

        # Shift signal by 1 bar so we trade on next close without look-ahead bias
        signal = ((ind["sma_20"] > ind["sma_50"]) & (ind["rsi_14"] < 70.0)).astype(int).shift(1).fillna(0)
        daily_ret = close.pct_change().fillna(0.0)
        fee = 0.001  # 10 bps per turnover event
        turnover = signal.diff().abs().fillna(0.0)
        strat_ret = signal * daily_ret - turnover * fee

        valid = close.index[ind["sma_50"].notna()]
        strat_ret = strat_ret.loc[valid]
        bh_ret = daily_ret.loc[valid]
        if len(strat_ret) < 30:
            return {"status": "error", "ticker": symbol, "error": "Insufficient bars for backtest."}

        strat_eq = (1.0 + strat_ret).cumprod()
        bh_eq = (1.0 + bh_ret).cumprod()

        def _stats(eq: pd.Series, rets: pd.Series) -> dict[str, float]:
            dd = float((eq / eq.cummax() - 1.0).min())
            std = float(rets.std())
            sharpe = (float(rets.mean()) / std * np.sqrt(252)) if (np.isfinite(std) and std > 0) else 0.0
            return {
                "total_return_pct": round(_finite_or((float(eq.iloc[-1]) - 1.0) * 100.0), 2),
                "max_drawdown_pct": round(_finite_or(dd * 100.0), 2),
                "sharpe_ratio": round(_finite_or(sharpe), 2),
            }

        trades = int(turnover.loc[valid].sum())
        return {
            "status": "ok",
            "ticker": symbol,
            "period": period,
            "bars_tested": len(strat_ret),
            "fee_bps_assumed": 10,
            "strategy_sma20_50_rsi": {**_stats(strat_eq, strat_ret), "turnover_events": trades},
            "buy_and_hold": _stats(bh_eq, bh_ret),
        }
    except Exception as exc:
        return {"status": "error", "ticker": ticker, "error": str(exc)}
