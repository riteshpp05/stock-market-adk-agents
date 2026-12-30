"""Voice decisions use only a fresh, internally computed strategy evaluation."""
from __future__ import annotations

import math
from typing import Any

import pandas as pd

from ..config import get_settings
from .prediction import evaluate_meta_labeled_strategies
from .entries import EntryPlan, local_leg_bps


def opening_expired(symbol: str, as_of: str) -> bool:
    """Conservative regular-weekday cutoff until full exchange calendars are installed."""
    india = symbol.endswith((".NS", ".BO"))
    now = pd.Timestamp.now(tz="Asia/Kolkata" if india else "America/New_York")
    first = pd.Timestamp(as_of) + pd.offsets.BDay(1)
    return now.date() > first.date() or (
        now.date() == first.date() and now.hour*60 + now.minute >= (555 if india else 570)
    )


def latest_session(ticker: str) -> str:
    """Conservative weekday cutoff. Holidays can suppress calls until the next close."""
    india = ticker.endswith((".NS", ".BO"))
    now = pd.Timestamp.now(tz="Asia/Kolkata" if india else "America/New_York")
    day = now.date()
    if now.hour * 60 + now.minute < (940 if india else 970):
        day -= pd.Timedelta(days=1)
    while day.weekday() >= 5:
        day -= pd.Timedelta(days=1)
    return str(day)


def verified_decision(symbol: str) -> dict[str, Any]:
    settings = get_settings()
    result = evaluate_meta_labeled_strategies(symbol)
    if result.get("status") != "ok" or result.get("ticker") != symbol:
        raise ValueError("No verified strategy evaluation.")
    if result.get("as_of_date") != latest_session(symbol):
        raise ValueError("Stale or incomplete session.")
    if opening_expired(symbol, result["as_of_date"]):
        raise ValueError("Next opening auction has passed.")
    setup = result.get("latest_setup")
    if not setup or setup.get("triggered") is not True:
        raise ValueError("No triggered setup.")
    name = setup["name"]
    if name != result["latest_setup_name"] or name not in {
        "SR_BOUNCE", "TREND_BREAKOUT_PULLBACK", "PATTERN_REVERSAL"
    }:
        raise ValueError("Strategy mismatch.")
    probability = result.get("latest_meta_prob_tp_first")
    if probability is None or not 0 <= settings.min_call_confidence <= probability <= 1:
        raise ValueError("Missing or insufficient target-first probability.")
    if result["oos_evaluated_setups"] < 30:
        raise ValueError("Fewer than 30 out-of-sample observations.")
    if setup["data_completeness"] != 100:
        raise ValueError("Incomplete strategy evidence.")
    score = setup["confluence_score"]
    if not 0 <= settings.min_call_confluence <= score <= 100 or score != sum(setup["checklist"].values()):
        raise ValueError("Invalid or insufficient confluence.")
    regime = result["latest_regime"]
    side = setup["side"]
    if side not in {"LONG", "SHORT"}:
        raise ValueError("Invalid side.")
    long = side == "LONG"
    if regime["regime"] not in {"MEAN_REVERTING", "TRENDING_UP" if long else "TRENDING_DOWN"}:
        raise ValueError("Incompatible regime.")
    if regime["benchmark_above_sma200"] is not long:
        raise ValueError("Benchmark unavailable or opposed.")
    entry, stop, target = (setup[k] for k in ("entry", "stop_loss", "target"))
    if not all(math.isfinite(x) and x > 0 for x in (entry, stop, target)):
        raise ValueError("Invalid price.")
    if not (stop < entry < target if long else target < entry < stop):
        raise ValueError("Invalid price order.")
    ratio = (target - entry) / (entry - stop)
    if ratio < 1.5 or round(ratio, 2) != setup["risk_reward"]:
        raise ValueError("Insufficient or inconsistent reward/risk.")
    plan = EntryPlan(entry, stop, target, local_leg_bps(symbol), side)
    return {
        **setup, "probability": probability, "as_of_date": result["as_of_date"],
        "entry_plan": plan.describe(),
        "regime": regime, "horizon": result["max_hold_days"],
        "oos_count": result["oos_evaluated_setups"],
    }
