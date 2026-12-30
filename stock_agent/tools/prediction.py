from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .market_data import completed_daily_bars, compute_indicator_frame, fetch_history_df, normalize_ticker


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
        from .alerts import save_prediction
        result = forecast_stock_df(completed_daily_bars(df, symbol), horizon_days=horizon_days, ticker=symbol)
        result["prediction_id"] = save_prediction(result)
        return result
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
            dd = float((eq / eq.cummax().clip(lower=1.0) - 1.0).min())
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


def triple_barrier_outcome(
    df: pd.DataFrame,
    entry_idx: int,
    side: str,
    entry_price: float,
    stop_loss: float,
    target_price: float,
    max_hold_days: int = 12,
    fee_bps_roundtrip: float = 10.0,
) -> dict[str, Any]:
    """Path-dependent Triple-Barrier evaluation (conservative: SL wins same-bar ties)."""
    if side not in {"LONG", "SHORT"} or max_hold_days < 1 or not 0 <= entry_idx < len(df):
        raise ValueError("Invalid side, entry index or holding period")
    if not np.isfinite([entry_price, stop_loss, target_price]).all() or min(entry_price, stop_loss, target_price) <= 0:
        raise ValueError("Prices must be finite and positive")
    if not (stop_loss < entry_price < target_price if side == "LONG" else target_price < entry_price < stop_loss):
        raise ValueError("Invalid barrier order")
    opens = df["Open"].to_numpy(dtype=float) if "Open" in df else None
    highs = (df["High"] if "High" in df.columns else df["Close"]).to_numpy(dtype=float)
    lows = (df["Low"] if "Low" in df.columns else df["Close"]).to_numpy(dtype=float)
    closes = df["Close"].to_numpy(dtype=float)
    end_idx = min(len(df) - 1, entry_idx + max_hold_days)
    fee = fee_bps_roundtrip / 10000.0
    is_long = side == "LONG"

    exit_idx = end_idx
    exit_price = float(closes[end_idx])
    reason = "TIMEOUT"

    for j in range(entry_idx + 1, end_idx + 1):
        # Opening prices precede intraday extremes. Stop gaps fill at the open.
        if opens is not None:
            opening = opens[j]
            if (opening <= stop_loss if is_long else opening >= stop_loss):
                exit_idx, exit_price, reason = j, float(opening), "SL"
                break
            if (opening >= target_price if is_long else opening <= target_price):
                exit_idx, exit_price, reason = j, float(target_price), "TP"
                break
        hit_sl = lows[j] <= stop_loss if is_long else highs[j] >= stop_loss
        hit_tp = highs[j] >= target_price if is_long else lows[j] <= target_price
        if hit_sl:
            exit_idx, exit_price, reason = j, float(stop_loss), "SL"
            break
        if hit_tp:
            exit_idx, exit_price, reason = j, float(target_price), "TP"
            break

    raw_ret = ((exit_price / entry_price) - 1.0) if is_long else (1.0 - (exit_price / entry_price))
    net_ret = raw_ret - fee
    return {
        "label": int(reason == "TP"),
        "net_return": float(net_ret),
        "exit_reason": reason,
        "exit_price": exit_price,
        "exit_idx": int(exit_idx),
    }


def _summarize_trades(returns: list[float]) -> dict[str, Any]:
    if not returns:
        return {"trades": 0, "win_rate": 0.0, "avg_return_pct": 0.0, "total_return_pct": 0.0, "profit_factor": 0.0, "max_drawdown_pct": 0.0}
    arr = np.array(returns, dtype=float)
    wins = arr[arr > 0]
    losses = arr[arr <= 0]
    gross_win = float(np.sum(wins))
    gross_loss = float(abs(np.sum(losses)))
    pf = round(gross_win / gross_loss, 2) if gross_loss > 1e-9 else None
    eq = np.r_[1.0, np.cumprod(1.0 + arr)]
    peaks = np.maximum.accumulate(eq)
    dd = float(np.min(eq / peaks - 1.0))
    return {
        "trades": int(len(arr)),
        "win_rate": round(_finite_or(float(np.mean(arr > 0)), 0.0), 3),
        "avg_return_pct": round(_finite_or(float(np.mean(arr) * 100.0), 0.0), 2),
        "total_return_pct": round(_finite_or(float((eq[-1] - 1.0) * 100.0), 0.0), 2),
        "profit_factor": round(pf, 2) if pf is not None else None,
        "max_drawdown_pct": round(_finite_or(dd * 100.0, 0.0), 2),
    }


def _strategy_evaluator(df: pd.DataFrame, ticker: str, benchmark_df: pd.DataFrame | None):
    """Prepare backward-looking indicators once and evaluate a requested close."""
    from .patterns import benchmark_for_ticker, compute_adx
    from .strategies import evaluate_three_strategies_df

    ind = compute_indicator_frame(df)
    adx_s = compute_adx(df, 14)
    vol20_s = ind["close"].pct_change().rolling(20).std()
    vol_pct_s = vol20_s.rolling(252, min_periods=20).rank(method="max", pct=True).fillna(0.5) * 100.0
    bench_sym = benchmark_for_ticker(ticker)
    bench_above_s: pd.Series | None = None
    if bench_sym and benchmark_df is not None and len(benchmark_df) >= 200:
        b_close = benchmark_df["Close"].astype(float)
        sma = b_close.rolling(200).mean()
        b_above = (b_close > sma).where(sma.notna()).reindex(df.index)
        bench_above_s = b_above

    feats = _build_features(df)
    feat_cols = list(feats.columns)
    strategy_map = {"SR_BOUNCE": 0.0, "TREND_BREAKOUT_PULLBACK": 1.0, "PATTERN_REVERSAL": 2.0}
    regime_map = {"CHOPPY": 0.0, "TRENDING_DOWN": 1.0, "MEAN_REVERTING": 2.0, "TRENDING_UP": 3.0}

    def _causal_regime(idx: int) -> dict[str, Any]:
        adx_val = _finite_or(float(adx_s.iloc[idx]), 0.0)
        price = float(ind["close"].iloc[idx])
        ema20 = float(ind["ema_20"].iloc[idx])
        sma50_raw = ind["sma_50"].iloc[idx]
        sma50 = float(sma50_raw) if pd.notna(sma50_raw) else ema20
        vp = _finite_or(float(vol_pct_s.iloc[idx]), 50.0)
        b_flag: bool | None = None
        if bench_above_s is not None and pd.notna(bench_above_s.iloc[idx]):
            b_flag = bool(bench_above_s.iloc[idx])
        if adx_val >= 20.0 and ema20 > sma50 and price >= sma50:
            reg = "TRENDING_UP"
        elif adx_val >= 20.0 and ema20 < sma50 and price <= sma50:
            reg = "TRENDING_DOWN"
        elif vp >= 85.0 or (adx_val < 16.0 and vp >= 65.0):
            reg = "CHOPPY"
        else:
            reg = "MEAN_REVERTING"
        return {
            "regime": reg,
            "adx_14": round(adx_val, 2),
            "vol_percentile_252d": round(vp, 1),
            "benchmark_ticker": bench_sym,
            "benchmark_above_sma200": b_flag,
        }

    def evaluate(i: int, fundamentals=None, news=None):
        row_feats = feats.iloc[i]
        ev = evaluate_three_strategies_df(
            df.iloc[: i + 1], ticker, ind=ind.iloc[: i + 1], regime=_causal_regime(i),
            fundamentals=fundamentals, news=news,
        )
        setup = ev.get("best_setup")
        if setup is None or row_feats.isna().any():
            return ev, None
        x_vec = row_feats[feat_cols].to_numpy(dtype=float).tolist() + [
            _finite_or(float(adx_s.iloc[i]), 0.0),
            float(strategy_map.get(setup["name"], 0.0)),
            float(regime_map.get(ev["regime"]["regime"], 2.0)),
            float(setup["risk_reward"]),
            float(1.0 if setup["side"] == "LONG" else -1.0),
        ]
        return ev, x_vec

    return evaluate


def _meta_classifier():
    return Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression(C=0.5, max_iter=400))])


def meta_label_backtest_df(
    df: pd.DataFrame,
    ticker: str = "UNKNOWN",
    *,
    benchmark_df: pd.DataFrame | None = None,
    max_hold_days: int = 12,
    prob_threshold: float = 0.58,
    fundamentals: dict[str, Any] | None = None,
    news: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run rolling strategy signals -> Triple-Barrier labeling -> purged walk-forward Meta-Labeling."""
    if not 1 <= max_hold_days <= 252 or not 0 <= prob_threshold <= 1:
        raise ValueError("Invalid horizon or probability threshold")
    if len(df) < 180:
        return {"status": "error", "ticker": ticker, "error": f"Insufficient history ({len(df)} bars; need >= 180)."}

    evaluate = _strategy_evaluator(df, ticker, benchmark_df)
    events: list[dict[str, Any]] = []
    start_bar = 130
    last_eval = len(df) - max_hold_days - 1
    next_allowed = start_bar

    for i in range(start_bar, last_eval + 1):
        if i < next_allowed:
            continue

        ev, x_vec = evaluate(i)
        setup = ev.get("best_setup")
        if setup is None or x_vec is None:
            continue

        outcome = triple_barrier_outcome(
            df,
            entry_idx=i,
            side=setup["side"],
            entry_price=float(setup["entry"]),
            stop_loss=float(setup["stop_loss"]),
            target_price=float(setup["target"]),
            max_hold_days=max_hold_days,
        )
        events.append(
            {
                "idx": i,
                "exit_idx": outcome["exit_idx"],
                "label": outcome["label"],
                "net_ret": outcome["net_return"],
                "exit_reason": outcome["exit_reason"],
                "strategy": setup["name"],
                "x": x_vec,
            }
        )
        # Avoid overlapping positions in the same ticker
        next_allowed = outcome["exit_idx"] + 1

    latest_ev, latest_vector = evaluate(len(df) - 1, fundamentals, news)
    latest_setup = latest_ev.get("best_setup")
    evidence = {
        "latest_setup": latest_setup,
        "latest_regime": latest_ev["regime"],
        "max_hold_days": max_hold_days,
    }
    if len(events) < 12:
        return {
            "status": "ok",
            "ticker": ticker,
            "as_of_date": str(df.index[-1].date()),
            **evidence,
            "oos_evaluated_setups": 0,
            "total_setups_found": len(events),
            "historical_setups": _summarize_trades([e["net_ret"] for e in events]),
            "unfiltered_baseline": _summarize_trades([]),
            "oos_target_hit_rate": None,
            "filtered_target_hit_rate": None,
            "oos_brier_score": None,
            "meta_labeled_filtered": _summarize_trades([]),
            "trades_skipped_pct": 0.0,
            "prob_threshold": prob_threshold,
            "latest_setup_name": latest_setup["name"] if latest_setup else None,
            "latest_meta_prob_tp_first": None,
            "note": f"Only {len(events)} historical setups found (need >= 12 to train purged meta-model).",
        }

    X = np.array([e["x"] for e in events], dtype=float)
    y = np.array([e["label"] for e in events], dtype=int)
    min_train = max(8, int(len(events) * 0.5))

    oos_labels: list[int] = []
    oos_probs: list[float] = []
    oos_rets: list[float] = []
    oos_all_rets: list[float] = []

    for j in range(min_train, len(events)):
        entry_bar = events[j]["idx"]
        # Purge: train ONLY on setups whose Triple-Barrier exit completed BEFORE entry_bar
        tr_idxs = [k for k in range(j) if events[k]["exit_idx"] < entry_bar]
        if len(tr_idxs) < 6 or len(np.unique(y[tr_idxs])) < 2:
            continue
        clf_lr = _meta_classifier()
        clf_lr.fit(X[tr_idxs], y[tr_idxs])
        p_tp = float(clf_lr.predict_proba(X[j : j + 1])[0, 1])
        oos_labels.append(int(y[j]))
        oos_probs.append(p_tp)
        oos_all_rets.append(events[j]["net_ret"])
        if p_tp >= prob_threshold:
            oos_rets.append(events[j]["net_ret"])

    latest_prob: float | None = None
    if latest_vector is not None and len(np.unique(y)) >= 2:
        clf_full = _meta_classifier()
        clf_full.fit(X, y)
        lx = np.asarray([latest_vector], dtype=float)
        latest_prob = float(clf_full.predict_proba(lx)[0, 1])

    skipped_pct = round((1.0 - len(oos_rets) / len(oos_all_rets)) * 100.0, 1) if oos_all_rets else 0.0
    return {
        "status": "ok",
        "ticker": ticker,
        "as_of_date": str(df.index[-1].date()),
        "total_setups_found": len(events),
        **evidence,
        "oos_evaluated_setups": len(oos_all_rets),
        "oos_target_hit_rate": float(np.mean(oos_labels)) if oos_labels else None,
        "oos_brier_score": float(np.mean((np.array(oos_probs) - oos_labels) ** 2)) if oos_labels else None,
        "fee_bps_roundtrip": 10,
        "prob_threshold": prob_threshold,
        "filtered_target_hit_rate": (
            float(np.mean([y for y, p in zip(oos_labels, oos_probs) if p >= prob_threshold]))
            if oos_rets else None
        ),
        "unfiltered_baseline": _summarize_trades(oos_all_rets),
        "meta_labeled_filtered": _summarize_trades(oos_rets),
        "trades_skipped_pct": skipped_pct,
        "latest_setup_name": latest_setup["name"] if latest_setup else None,
        "latest_meta_prob_tp_first": latest_prob,
        "model_note": "Experimental purged walk-forward estimate. Win rate measures profitable exits. Reference-close entries, opening gaps, stop-first ambiguous bars, 10 bps round trip. Historical selection excludes live news and fundamentals.",
    }


def evaluate_meta_labeled_strategies(
    ticker: str,
    period: str = "3y",
    max_hold_days: int = 12,
    prob_threshold: float = 0.58,
) -> dict[str, Any]:
    """Backtest the 3 strategies with Triple-Barrier labeling + purged walk-forward Meta-Labeling.

    Args:
        ticker: Stock/ETF/crypto symbol (e.g. 'AAPL', 'RELIANCE.NS').
        period: Historical window fetched from yfinance (default '3y').
        max_hold_days: Vertical barrier timeout in trading days (default 12).
        prob_threshold: Minimum P(TP before SL) for meta-filtered trades (default 0.58).

    Returns:
        Side-by-side unfiltered vs meta-filtered win rate, profit factor, drawdown, and latest setup probability.
    """
    try:
        from .patterns import benchmark_for_ticker

        symbol = normalize_ticker(ticker)
        df = fetch_history_df(symbol, period=period, interval="1d")
        from .alerts import score_setup_history
        df = completed_daily_bars(df, symbol)
        score_setup_history(symbol, df)
        bench_sym = benchmark_for_ticker(symbol)
        bench_df = None
        if bench_sym:
            try:
                bench_df = fetch_history_df(bench_sym, period=period, interval="1d")
            except Exception:
                bench_df = None
        from .market_data import get_fundamentals
        from .news import fetch_stock_news
        result = meta_label_backtest_df(
            df,
            symbol,
            benchmark_df=bench_df,
            fundamentals=get_fundamentals(symbol),
            news=fetch_stock_news(symbol, max_items=8),
            max_hold_days=max_hold_days,
            prob_threshold=prob_threshold,
        )
        return result
    except Exception as exc:
        return {"status": "error", "ticker": ticker, "error": str(exc)}
