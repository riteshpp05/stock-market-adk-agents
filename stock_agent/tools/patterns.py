from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.signal import argrelextrema, find_peaks
from scipy.stats import gaussian_kde
from sklearn.cluster import DBSCAN

from .market_data import compute_indicator_frame, fetch_history_df, normalize_ticker


def benchmark_for_ticker(ticker: str) -> str | None:
    """Return the macro equity benchmark symbol for a ticker (or None for crypto/indices)."""
    sym = normalize_ticker(ticker)
    if sym.startswith("^") or sym.endswith("-USD"):
        return None
    if sym.endswith(".NS") or sym.endswith(".BO"):
        return "^NSEI"
    return "^GSPC"


def compute_adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Compute Wilder ADX series purely from OHLCV history."""
    if len(df) < period + 2 or not {"High", "Low", "Close"}.issubset(df.columns):
        return pd.Series(0.0, index=df.index, dtype=float)

    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    close = df["Close"].astype(float)

    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=df.index)

    prev_close = close.shift(1)
    tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / period, adjust=False).mean().replace(0.0, np.nan)

    plus_di = 100.0 * (plus_dm.ewm(alpha=1.0 / period, adjust=False).mean() / atr)
    minus_di = 100.0 * (minus_dm.ewm(alpha=1.0 / period, adjust=False).mean() / atr)
    di_sum = (plus_di + minus_di).replace(0.0, np.nan)
    dx = (100.0 * (plus_di - minus_di).abs() / di_sum).fillna(0.0)
    return dx.ewm(alpha=1.0 / period, adjust=False).mean().fillna(0.0)


def detect_market_regime(
    df: pd.DataFrame,
    ticker: str,
    benchmark_df: pd.DataFrame | None = None,
    use_live_benchmark: bool = False,
) -> dict[str, Any]:
    """Classify current market regime using ADX-14, EMA/SMA alignment, vol percentile, and index SMA-200."""
    ind = compute_indicator_frame(df)
    adx_s = compute_adx(df, 14)
    close = ind["close"]

    adx_val = float(adx_s.iloc[-1]) if len(adx_s) else 0.0
    price = float(close.iloc[-1])
    ema20 = float(ind["ema_20"].iloc[-1])
    sma50 = float(ind["sma_50"].iloc[-1]) if pd.notna(ind["sma_50"].iloc[-1]) else ema20
    vol20 = close.pct_change().rolling(20).std().dropna().tail(252)
    if len(vol20) >= 10:
        cur_vol = float(vol20.iloc[-1])
        vol_pct = float((vol20 <= cur_vol).mean() * 100.0)
    else:
        vol_pct = 50.0

    bench_sym = benchmark_for_ticker(ticker)
    bench_above_200: bool | None = None
    if bench_sym:
        b_df = benchmark_df
        if b_df is None and use_live_benchmark:
            try:
                b_df = fetch_history_df(bench_sym, period="1y", interval="1d")
            except Exception:
                b_df = None
        if b_df is not None:
            b_df = b_df.loc[:df.index[-1]]
        if b_df is not None and len(b_df) >= 200 and b_df.index[-1] == df.index[-1]:
            b_close = b_df["Close"].astype(float)
            b_sma200 = float(b_close.rolling(200).mean().iloc[-1])
            bench_above_200 = bool(float(b_close.iloc[-1]) > b_sma200)

    if adx_val >= 20.0 and ema20 > sma50 and price >= sma50:
        regime = "TRENDING_UP"
    elif adx_val >= 20.0 and ema20 < sma50 and price <= sma50:
        regime = "TRENDING_DOWN"
    elif vol_pct >= 85.0 or (adx_val < 16.0 and vol_pct >= 65.0):
        regime = "CHOPPY"
    else:
        regime = "MEAN_REVERTING"

    return {
        "regime": regime,
        "adx_14": round(adx_val, 2),
        "vol_percentile_252d": round(vol_pct, 1),
        "benchmark_ticker": bench_sym,
        "benchmark_above_sma200": bench_above_200,
    }


def find_kde_sr_levels(
    df: pd.DataFrame,
    lookback: int = 120,
    decay: float = 0.015,
    num_points: int = 240,
) -> list[dict[str, Any]]:
    """Find volume-weighted High-Volume Nodes (HVNs) using Gaussian KDE with exponential time decay."""
    sl = df.tail(lookback)
    if len(sl) < 25:
        return []
    high = sl["High"].astype(float) if "High" in sl.columns else sl["Close"].astype(float)
    low = sl["Low"].astype(float) if "Low" in sl.columns else sl["Close"].astype(float)
    close = sl["Close"].astype(float)
    vol = sl["Volume"].astype(float).clip(lower=0.0) if "Volume" in sl.columns else pd.Series(1.0, index=sl.index)

    p_min, p_max = float(low.min()), float(high.max())
    if not (np.isfinite(p_min) and np.isfinite(p_max)) or p_max <= p_min:
        return []

    typical = ((high + low + close) / 3.0).to_numpy(dtype=float)
    if np.std(typical) <= 1e-9:
        return []

    age = np.arange(len(sl) - 1, -1, -1, dtype=float)
    vol_arr = vol.to_numpy(dtype=float)
    if np.sum(vol_arr) <= 0:
        vol_arr = np.ones_like(typical)
    weights = vol_arr * np.exp(-decay * age)
    if np.sum(weights) <= 0:
        return []

    try:
        kde = gaussian_kde(typical, weights=weights, bw_method=0.22)
        grid = np.linspace(p_min, p_max, num_points)
        density = kde(grid)
        d_max = float(np.max(density))
        if d_max <= 0:
            return []
        peaks, props = find_peaks(density, prominence=0.08 * d_max, distance=max(5, num_points // 25))
    except Exception:
        return []

    levels: list[dict[str, Any]] = []
    for i, idx in enumerate(peaks):
        center = float(grid[idx])
        prom = float(props["prominences"][i]) / d_max if "prominences" in props else 0.0
        half_band = 0.008 * center
        levels.append(
            {
                "center": round(center, 4),
                "low": round(center - half_band, 4),
                "high": round(center + half_band, 4),
                "strength": round(prom, 3),
                "source": "kde_hvn",
            }
        )
    return levels


def find_dbscan_sr_zones(
    df: pd.DataFrame,
    lookback: int = 120,
    window: int = 4,
    eps_pct: float = 0.015,
    min_samples: int = 2,
) -> list[dict[str, Any]]:
    """Cluster local swing highs/lows into horizontal S/R zones via DBSCAN (past window only)."""
    sl = df.tail(lookback)
    if len(sl) < window * 2 + 5:
        return []
    highs = (sl["High"] if "High" in sl.columns else sl["Close"]).to_numpy(dtype=float)
    lows = (sl["Low"] if "Low" in sl.columns else sl["Close"]).to_numpy(dtype=float)

    peak_idxs = argrelextrema(highs, np.greater, order=window)[0]
    trough_idxs = argrelextrema(lows, np.less, order=window)[0]
    # Exclude the most recent `window` bars so we never peek forward to confirm a swing
    cutoff = len(sl) - window
    pts = np.concatenate([highs[peak_idxs[peak_idxs < cutoff]], lows[trough_idxs[trough_idxs < cutoff]]])
    pts = pts[np.isfinite(pts)]
    if len(pts) < min_samples or np.mean(pts) <= 0:
        return []

    eps = max(float(np.mean(pts)) * eps_pct, 1e-6)
    labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(pts.reshape(-1, 1))
    zones: list[dict[str, Any]] = []
    for cid in sorted(set(labels)):
        if cid == -1:
            continue
        cluster = pts[labels == cid]
        center = float(np.mean(cluster))
        zones.append(
            {
                "center": round(center, 4),
                "low": round(float(np.min(cluster)), 4),
                "high": round(float(np.max(cluster)), 4),
                "touches": int(len(cluster)),
                "strength": round(min(1.0, len(cluster) / 6.0), 3),
                "source": "dbscan_swing",
            }
        )
    return zones


def detect_sr_zones(df: pd.DataFrame, lookback: int = 120) -> dict[str, Any]:
    """Merge KDE HVN and DBSCAN swing clusters into ranked support and resistance bands."""
    price = float(df["Close"].iloc[-1])
    raw = find_kde_sr_levels(df, lookback=lookback) + find_dbscan_sr_zones(df, lookback=lookback)
    raw.sort(key=lambda z: z["center"])

    # Merge zones within 1.0% of each other
    merged: list[dict[str, Any]] = []
    for z in raw:
        if merged and abs(z["center"] - merged[-1]["center"]) / max(merged[-1]["center"], 1e-6) <= 0.01:
            prev = merged[-1]
            prev["low"] = round(min(prev["low"], z["low"]), 4)
            prev["high"] = round(max(prev["high"], z["high"]), 4)
            prev["center"] = round((prev["center"] + z["center"]) / 2.0, 4)
            prev["strength"] = round(min(1.0, prev["strength"] + z["strength"] * 0.5), 3)
            prev["touches"] = int(prev.get("touches", 1)) + int(z.get("touches", 1))
            prev["source"] = "kde+dbscan" if prev["source"] != z["source"] else prev["source"]
        else:
            merged.append({**z, "touches": int(z.get("touches", 1))})

    supports = sorted([z for z in merged if z["center"] < price], key=lambda z: z["center"], reverse=True)
    resistances = sorted([z for z in merged if z["center"] > price], key=lambda z: z["center"])
    return {
        "current_price": round(price, 4),
        "supports": supports[:4],
        "resistances": resistances[:4],
        "nearest_support": supports[0] if supports else None,
        "nearest_resistance": resistances[0] if resistances else None,
    }


def _detect_candlestick_patterns(df: pd.DataFrame) -> list[dict[str, Any]]:
    if len(df) < 5 or not {"Open", "High", "Low", "Close"}.issubset(df.columns):
        return []
    o = df["Open"].astype(float).to_numpy()
    h = df["High"].astype(float).to_numpy()
    l = df["Low"].astype(float).to_numpy()
    c = df["Close"].astype(float).to_numpy()
    found: list[dict[str, Any]] = []

    # Bullish / Bearish Engulfing on latest 2 bars
    prev_body = abs(c[-2] - o[-2])
    cur_body = abs(c[-1] - o[-1])
    if prev_body > 0 and cur_body > prev_body:
        if c[-2] < o[-2] and c[-1] > o[-1] and o[-1] <= c[-2] and c[-1] >= o[-2]:
            found.append(
                {
                    "name": "BULLISH_ENGULFING",
                    "direction": "BULLISH",
                    "confirmed": True,
                    "invalidation": round(float(min(l[-1], l[-2])), 4),
                    "target_move": round(float(h[-1] - l[-1]) * 2.0, 4),
                }
            )
        elif c[-2] > o[-2] and c[-1] < o[-1] and o[-1] >= c[-2] and c[-1] <= o[-2]:
            found.append(
                {
                    "name": "BEARISH_ENGULFING",
                    "direction": "BEARISH",
                    "confirmed": True,
                    "invalidation": round(float(max(h[-1], h[-2])), 4),
                    "target_move": round(float(h[-1] - l[-1]) * 2.0, 4),
                }
            )

    # Three Line Strike (4-bar pattern ranked highly in Bulkowski's empirical database)
    if (
        c[-4] < o[-4] and c[-3] < o[-3] and c[-2] < o[-2]
        and c[-3] < c[-4] and c[-2] < c[-3]
        and c[-1] > o[-1] and o[-1] <= c[-2] and c[-1] >= o[-4]
    ):
        found.append(
            {
                "name": "BULLISH_THREE_LINE_STRIKE",
                "direction": "BULLISH",
                "confirmed": True,
                "invalidation": round(float(min(l[-4:])), 4),
                "target_move": round(float(c[-1] - min(l[-4:])), 4),
            }
        )
    elif (
        c[-4] > o[-4] and c[-3] > o[-3] and c[-2] > o[-2]
        and c[-3] > c[-4] and c[-2] > c[-3]
        and c[-1] < o[-1] and o[-1] >= c[-2] and c[-1] <= o[-4]
    ):
        found.append(
            {
                "name": "BEARISH_THREE_LINE_STRIKE",
                "direction": "BEARISH",
                "confirmed": True,
                "invalidation": round(float(max(h[-4:])), 4),
                "target_move": round(float(max(h[-4:]) - c[-1]), 4),
            }
        )
    return found


def detect_chart_and_candlestick_patterns(
    df: pd.DataFrame,
    lookback: int = 120,
    order: int = 4,
    tolerance_pct: float = 0.025,
) -> list[dict[str, Any]]:
    """Detect Double Bottom/Top, H&S Bottom/Top, Three Line Strike, and Engulfing patterns (no look-ahead)."""
    sl = df.tail(lookback)
    patterns = _detect_candlestick_patterns(sl)
    if len(sl) < 35:
        return patterns

    highs = (sl["High"] if "High" in sl.columns else sl["Close"]).to_numpy(dtype=float)
    lows = (sl["Low"] if "Low" in sl.columns else sl["Close"]).to_numpy(dtype=float)
    closes = sl["Close"].to_numpy(dtype=float)
    vols = sl["Volume"].to_numpy(dtype=float) if "Volume" in sl.columns else np.ones_like(closes)
    vol_avg20 = float(np.mean(vols[-20:])) if len(vols) >= 20 else float(np.mean(vols))
    vol_confirmed = bool(vol_avg20 > 0 and vols[-1] >= 1.1 * vol_avg20)
    price = float(closes[-1])
    cutoff = len(sl) - order

    trough_idxs = [int(i) for i in argrelextrema(lows, np.less, order=order)[0] if i < cutoff]
    peak_idxs = [int(i) for i in argrelextrema(highs, np.greater, order=order)[0] if i < cutoff]

    # Double Bottom (last two confirmed troughs)
    if len(trough_idxs) >= 2:
        i1, i2 = trough_idxs[-2], trough_idxs[-1]
        l1, l2 = float(lows[i1]), float(lows[i2])
        if (i2 - i1) >= 6 and abs(l1 - l2) / max(l1, 1e-6) <= tolerance_pct:
            neckline = float(np.max(highs[i1:i2 + 1]))
            depth = neckline - min(l1, l2)
            if depth > 0 and price >= neckline * 0.98:
                patterns.append(
                    {
                        "name": "DOUBLE_BOTTOM",
                        "direction": "BULLISH",
                        "confirmed": bool(price >= neckline),
                        "volume_confirmed": vol_confirmed,
                        "neckline": round(neckline, 4),
                        "invalidation": round(min(l1, l2), 4),
                        "target_price": round(neckline + depth, 4),
                    }
                )

    # Double Top (last two confirmed peaks)
    if len(peak_idxs) >= 2:
        i1, i2 = peak_idxs[-2], peak_idxs[-1]
        h1, h2 = float(highs[i1]), float(highs[i2])
        if (i2 - i1) >= 6 and abs(h1 - h2) / max(h1, 1e-6) <= tolerance_pct:
            neckline = float(np.min(lows[i1:i2 + 1]))
            depth = max(h1, h2) - neckline
            if depth > 0 and price <= neckline * 1.02:
                patterns.append(
                    {
                        "name": "DOUBLE_TOP",
                        "direction": "BEARISH",
                        "confirmed": bool(price <= neckline),
                        "volume_confirmed": vol_confirmed,
                        "neckline": round(neckline, 4),
                        "invalidation": round(max(h1, h2), 4),
                        "target_price": round(neckline - depth, 4),
                    }
                )

    # Inverse Head & Shoulders (last 3 troughs: left > head < right, shoulders aligned)
    if len(trough_idxs) >= 3:
        i1, i2, i3 = trough_idxs[-3], trough_idxs[-2], trough_idxs[-1]
        l1, l2, l3 = float(lows[i1]), float(lows[i2]), float(lows[i3])
        if l2 < l1 and l2 < l3 and abs(l1 - l3) / max(l1, 1e-6) <= tolerance_pct * 1.5:
            neckline = float(max(np.max(highs[i1:i2 + 1]), np.max(highs[i2:i3 + 1])))
            depth = neckline - l2
            if depth > 0 and price >= neckline * 0.98:
                patterns.append(
                    {
                        "name": "INVERSE_HEAD_AND_SHOULDERS",
                        "direction": "BULLISH",
                        "confirmed": bool(price >= neckline),
                        "volume_confirmed": vol_confirmed,
                        "neckline": round(neckline, 4),
                        "invalidation": round(l3, 4),
                        "target_price": round(neckline + depth, 4),
                    }
                )

    # Head & Shoulders Top
    if len(peak_idxs) >= 3:
        i1, i2, i3 = peak_idxs[-3], peak_idxs[-2], peak_idxs[-1]
        h1, h2, h3 = float(highs[i1]), float(highs[i2]), float(highs[i3])
        if h2 > h1 and h2 > h3 and abs(h1 - h3) / max(h1, 1e-6) <= tolerance_pct * 1.5:
            neckline = float(min(np.min(lows[i1:i2 + 1]), np.min(lows[i2:i3 + 1])))
            depth = h2 - neckline
            if depth > 0 and price <= neckline * 1.02:
                patterns.append(
                    {
                        "name": "HEAD_AND_SHOULDERS_TOP",
                        "direction": "BEARISH",
                        "confirmed": bool(price <= neckline),
                        "volume_confirmed": vol_confirmed,
                        "neckline": round(neckline, 4),
                        "invalidation": round(h3, 4),
                        "target_price": round(neckline - depth, 4),
                    }
                )

    return patterns


def analyze_structure_and_patterns(ticker: str, period: str = "1y") -> dict[str, Any]:
    """Analyze market regime, KDE+DBSCAN S/R zones, and chart/candlestick patterns for a ticker.

    Args:
        ticker: Stock/ETF/index/crypto symbol (e.g. 'AAPL', 'RELIANCE.NS', 'BTC-USD').
        period: Lookback window fetched from yfinance (default '1y').

    Returns:
        Dictionary containing market regime, benchmark trend, ranked S/R zones, and detected patterns.
    """
    try:
        symbol = normalize_ticker(ticker)
        df = fetch_history_df(symbol, period=period, interval="1d")
        regime = detect_market_regime(df, symbol, use_live_benchmark=True)
        sr = detect_sr_zones(df, lookback=120)
        patterns = detect_chart_and_candlestick_patterns(df, lookback=120)
        return {
            "status": "ok",
            "ticker": symbol,
            "as_of_date": str(df.index[-1].date()),
            "regime": regime,
            "support_resistance": sr,
            "patterns": patterns,
        }
    except Exception as exc:
        return {"status": "error", "ticker": ticker, "error": str(exc)}
