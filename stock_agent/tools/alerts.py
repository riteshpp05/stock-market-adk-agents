from __future__ import annotations

import hashlib
import hmac
import json
import sqlite3
import threading
import time
import uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from ..config import get_settings
from .entries import EntryPlan
from .market_data import completed_daily_bars, fetch_history_df, normalize_ticker

_schema_lock = threading.Lock()
_initialized_dbs: set[str] = set()


def _utc_today() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _ensure_schema(db_path: Path) -> None:
    key = str(db_path.resolve())
    if key in _initialized_dbs:
        return
    with _schema_lock:
        if key in _initialized_dbs:
            return
        with closing(sqlite3.connect(db_path, timeout=10.0)) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA busy_timeout=10000")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    alert_group_id TEXT,
                    created_at REAL NOT NULL,
                    utc_date TEXT NOT NULL,
                    ticker TEXT NOT NULL,
                    channel TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    confidence REAL,
                    status TEXT NOT NULL,
                    message TEXT NOT NULL,
                    metadata TEXT
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_alerts_lookup ON alerts (ticker, channel, status, created_at)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_alerts_date ON alerts (utc_date, channel, status)"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS watchlist (
                    ticker TEXT PRIMARY KEY,
                    added_at TEXT NOT NULL,
                    notes TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    ticker TEXT NOT NULL,
                    as_of_date TEXT NOT NULL,
                    horizon_days INTEGER NOT NULL,
                    direction_bias TEXT NOT NULL,
                    probability_up REAL NOT NULL,
                    price_at_pred REAL NOT NULL,
                    predicted_return_pct REAL NOT NULL,
                    resolved_at TEXT,
                    actual_price REAL,
                    actual_return_pct REAL,
                    correct INTEGER
                )
                """
            )
            conn.execute("""
                CREATE TABLE IF NOT EXISTS setup_journal (
                    alert_id INTEGER PRIMARY KEY REFERENCES alerts(id),
                    ticker TEXT NOT NULL, as_of_date TEXT NOT NULL,
                    strategy TEXT NOT NULL, side TEXT NOT NULL, horizon INTEGER NOT NULL,
                    entry REAL NOT NULL, stop REAL NOT NULL, target REAL NOT NULL,
                    probability REAL NOT NULL, confluence INTEGER NOT NULL,
                    evidence TEXT NOT NULL, exit_date TEXT, outcome TEXT, net_return REAL,
                    UNIQUE(ticker, as_of_date, strategy, side)
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS paper_entries (
                    alert_id INTEGER PRIMARY KEY REFERENCES setup_journal(alert_id),
                    opening_date TEXT NOT NULL, opening_price REAL NOT NULL,
                    entry_status TEXT NOT NULL, net_rr REAL
                )
            """)
            conn.commit()
        _initialized_dbs.add(key)


def _connect() -> sqlite3.Connection:
    db_path = get_settings().db_path
    _ensure_schema(db_path)
    conn = sqlite3.connect(db_path, timeout=10.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=10000")
    return conn


def sign_twiml_id(record_id: int) -> str:
    secret = get_settings().effective_twiml_secret
    if not secret:
        return ""
    return hmac.new(secret.encode("utf-8"), str(record_id).encode("utf-8"), hashlib.sha256).hexdigest()


def verify_twiml_signature(record_id: int, signature: str) -> bool:
    expected = sign_twiml_id(record_id)
    if not expected or not signature:
        return False
    return hmac.compare_digest(expected, signature)


def record_event(
    ticker: str,
    channel: str,
    severity: str,
    status: str,
    message: str,
    confidence: float | None = None,
    metadata: dict[str, Any] | None = None,
    alert_group_id: str | None = None,
) -> int:
    now = time.time()
    group_id = alert_group_id or uuid.uuid4().hex
    with closing(_connect()) as conn:
        conn.execute("BEGIN IMMEDIATE")
        cur = conn.execute(
            """
            INSERT INTO alerts
                (alert_group_id, created_at, utc_date, ticker, channel, severity, confidence, status, message, metadata)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                group_id,
                now,
                _utc_today(),
                ticker.upper(),
                channel,
                severity,
                confidence,
                status,
                message,
                json.dumps(metadata or {}),
            ),
        )
        conn.execute("COMMIT")
        return int(cur.lastrowid)


def reserve_event(
    *,
    ticker: str,
    channels: list[str],
    cooldown_scope: tuple[str, ...],
    severity: str,
    message: str,
    confidence: float | None,
    cooldown_seconds: int,
    daily_cap: int,
    enforce_cooldown: bool = True,
    enforce_daily_cap: bool = True,
    initial_status: str = "pending",
    decision: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Atomically check cooldown & daily cap and insert pending reservation rows under BEGIN IMMEDIATE."""
    now = time.time()
    today = _utc_today()
    group_id = uuid.uuid4().hex
    placeholders = ",".join("?" for _ in cooldown_scope)

    with closing(_connect()) as conn:
        conn.execute("BEGIN IMMEDIATE")
        try:
            if enforce_cooldown and cooldown_seconds > 0:
                row = conn.execute(
                    f"""
                    SELECT MAX(created_at) AS last_ts
                    FROM alerts
                    WHERE ticker = ? AND channel IN ({placeholders})
                      AND status IN ('pending', 'sent', 'dry_run')
                    """,
                    (ticker.upper(), *cooldown_scope),
                ).fetchone()
                if row and row["last_ts"] is not None:
                    elapsed = max(0.0, now - float(row["last_ts"]))
                    if elapsed < cooldown_seconds:
                        conn.execute("ROLLBACK")
                        return {
                            "allowed": False,
                            "reason": (
                                f"Cooldown active for {ticker.upper()}. "
                                f"Wait {int(cooldown_seconds - elapsed)}s before retrying."
                            ),
                        }

            if enforce_daily_cap:
                row = conn.execute(
                    f"""
                    SELECT COUNT(DISTINCT COALESCE(alert_group_id, CAST(id AS TEXT))) AS cnt
                    FROM alerts
                    WHERE utc_date = ? AND channel IN ({placeholders})
                      AND status IN ('pending', 'sent')
                    """,
                    (today, *cooldown_scope),
                ).fetchone()
                used = int(row["cnt"]) if row else 0
                if used >= daily_cap:
                    conn.execute("ROLLBACK")
                    return {
                        "allowed": False,
                        "reason": f"Daily cap ({daily_cap}) reached for {', '.join(cooldown_scope)}.",
                    }

            record_ids: dict[str, int] = {}
            for ch in channels:
                cur = conn.execute(
                    """
                    INSERT INTO alerts
                        (alert_group_id, created_at, utc_date, ticker, channel, severity, confidence, status, message, metadata)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        group_id,
                        now,
                        today,
                        ticker.upper(),
                        ch,
                        severity,
                        confidence,
                        initial_status,
                        message,
                        json.dumps({}),
                    ),
                )
                record_ids[ch] = int(cur.lastrowid)

            if decision is not None:
                cursor = conn.execute("""
                    INSERT INTO setup_journal
                    (alert_id,ticker,as_of_date,strategy,side,horizon,entry,stop,target,
                     probability,confluence,evidence) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
                    ON CONFLICT(ticker,as_of_date,strategy,side) DO NOTHING
                """, (record_ids["voice_call"], ticker, decision["as_of_date"], decision["name"],
                      decision["side"], decision["horizon"], decision["entry"], decision["stop_loss"],
                      decision["target"], confidence, decision["confluence_score"],
                      json.dumps(decision, allow_nan=False)))
                if not cursor.rowcount:
                    conn.execute("ROLLBACK")
                    return {"allowed": False, "reason": "Setup already journaled."}
            conn.execute("COMMIT")
            return {"allowed": True, "alert_group_id": group_id, "record_ids": record_ids}
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise


def finalize_event(record_id: int, status: str, metadata: dict[str, Any] | None = None) -> None:
    with closing(_connect()) as conn:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(
            "UPDATE alerts SET status = ?, metadata = ? WHERE id = ?",
            (status, json.dumps(metadata or {}), int(record_id)),
        )
        conn.execute("COMMIT")


def get_alert_by_id(record_id: int) -> dict[str, Any] | None:
    with closing(_connect()) as conn:
        row = conn.execute("SELECT * FROM alerts WHERE id = ?", (int(record_id),)).fetchone()
    return dict(row) if row else None


def seconds_since_last(ticker: str, channels: tuple[str, ...]) -> float | None:
    placeholders = ",".join("?" for _ in channels)
    with closing(_connect()) as conn:
        row = conn.execute(
            f"""
            SELECT MAX(created_at) AS last_ts
            FROM alerts
            WHERE ticker = ? AND channel IN ({placeholders}) AND status IN ('pending', 'sent', 'dry_run')
            """,
            (ticker.upper(), *channels),
        ).fetchone()
    if row is None or row["last_ts"] is None:
        return None
    return max(0.0, time.time() - float(row["last_ts"]))


def count_daily_events(channels: tuple[str, ...]) -> int:
    placeholders = ",".join("?" for _ in channels)
    with closing(_connect()) as conn:
        row = conn.execute(
            f"""
            SELECT COUNT(DISTINCT COALESCE(alert_group_id, CAST(id AS TEXT))) AS cnt
            FROM alerts
            WHERE utc_date = ? AND channel IN ({placeholders}) AND status IN ('pending', 'sent')
            """,
            (_utc_today(), *channels),
        ).fetchone()
    return int(row["cnt"]) if row else 0


def list_recent_alerts(limit: int = 25) -> list[dict[str, Any]]:
    with closing(_connect()) as conn:
        rows = conn.execute(
            "SELECT * FROM alerts ORDER BY created_at DESC LIMIT ?",
            (max(1, min(int(limit), 200)),),
        ).fetchall()
    return [dict(r) for r in rows]


def save_prediction(forecast: dict[str, Any]) -> int | None:
    """Persist a successful forecast_stock_price output so live accuracy can be scored later."""
    if forecast.get("status") != "ok":
        return None
    with closing(_connect()) as conn:
        conn.execute("BEGIN IMMEDIATE")
        existing = conn.execute(
            "SELECT id FROM predictions WHERE ticker=? AND as_of_date=? AND horizon_days=?",
            (forecast["ticker"].upper(), forecast["as_of_date"], forecast["horizon_trading_days"]),
        ).fetchone()
        if existing:
            conn.execute("COMMIT")
            return int(existing["id"])
        cur = conn.execute(
            """
            INSERT INTO predictions
                (created_at, ticker, as_of_date, horizon_days, direction_bias, probability_up,
                 price_at_pred, predicted_return_pct)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now(timezone.utc).isoformat(),
                str(forecast["ticker"]).upper(),
                str(forecast["as_of_date"]),
                int(forecast["horizon_trading_days"]),
                str(forecast["direction_bias"]),
                float(forecast["probability_up"]),
                float(forecast["current_price"]),
                float(forecast["predicted_return_pct"]),
            ),
        )
        conn.execute("COMMIT")
        return int(cur.lastrowid)


def reconcile_pending() -> dict[str, Any]:
    """Fetch one history per pending ticker. An unavailable feed leaves records open."""
    with closing(_connect()) as conn:
        symbols = conn.execute("""
            SELECT ticker FROM predictions WHERE resolved_at IS NULL
            UNION SELECT ticker FROM setup_journal WHERE outcome IS NULL
        """).fetchall()
    report = {"directional": 0, "setups": 0, "errors": {}}
    for row in symbols:
        symbol = row["ticker"]
        try:
            df = completed_daily_bars(fetch_history_df(symbol, period="3y", interval="1d"), symbol)
            report["setups"] += score_setup_history(symbol, df)
            report["directional"] += score_direction_history(symbol, df)
        except Exception as exc:
            report["errors"][symbol] = str(exc)
    return report


def score_due_predictions() -> int:
    """Return the number of newly resolved directional forecasts."""
    return reconcile_pending()["directional"]


def score_direction_history(symbol: str, df: Any) -> int:
    dates = {str(d.date()): i for i, d in enumerate(df.index)}
    scored = 0
    with closing(_connect()) as conn:
        rows = conn.execute(
            "SELECT * FROM predictions WHERE ticker=? AND resolved_at IS NULL", (symbol,)
        ).fetchall()
        for row in rows:
            start = dates.get(row["as_of_date"])
            if start is None or start + row["horizon_days"] >= len(df):
                continue
            actual = float(df["Close"].iloc[start + row["horizon_days"]])
            base = float(df["Close"].iloc[start])
            change = (actual / base - 1) * 100
            bias = row["direction_bias"]
            correct = {"BULLISH": int(change > 0), "BEARISH": int(change < 0)}.get(bias)
            scored += conn.execute(
                """UPDATE predictions SET resolved_at=?, actual_price=?, actual_return_pct=?, correct=?
                   WHERE id=? AND resolved_at IS NULL""",
                (datetime.now(timezone.utc).isoformat(), round(actual, 4), round(change, 2), correct, row["id"]),
            ).rowcount
    return scored


def score_setup_history(ticker: str, df: Any) -> int:
    """Resolve paper barriers on finalized bars, once, without truncating pending timeouts."""
    from .prediction import triple_barrier_outcome

    dates = [str(d.date()) for d in df.index]
    if dates != sorted(set(dates)):
        raise ValueError("Daily bars must be unique and ordered")
    scored = 0
    with closing(_connect()) as conn:
        rows = conn.execute(
            "SELECT * FROM setup_journal WHERE ticker=? AND outcome IS NULL", (ticker,)
        ).fetchall()
        for row in rows:
            if row["as_of_date"] not in dates:
                continue
            start = dates.index(row["as_of_date"])
            bars = df.iloc[start:start + row["horizon"] + 1]
            # Adjust levels to the same split/dividend basis as the refreshed history.
            scale = float(bars["Close"].iloc[0]) / row["entry"]
            entry = row["entry"]
            band = json.loads(row["evidence"]).get("entry_plan")
            if band:
                if len(bars) < 2 or "Open" not in bars:
                    continue
                plan = EntryPlan(entry, row["stop"], row["target"], band["leg_bps"], row["side"])
                # Keep the opening price on the original signal's adjustment basis.
                opening = float(bars["Open"].iloc[1]) / scale
                status, rr = plan.check(opening)
                conn.execute("""
                    INSERT OR IGNORE INTO paper_entries
                    (alert_id, opening_date, opening_price, entry_status, net_rr) VALUES (?,?,?,?,?)
                """, (row["alert_id"], dates[start+1], opening, status, rr))
                fill = conn.execute("SELECT * FROM paper_entries WHERE alert_id=?", (row["alert_id"],)).fetchone()
                if fill["opening_date"] != dates[start+1]:
                    raise ValueError("Opening session changed since first observation")
                if fill["entry_status"] != "FILLED":
                    scored += conn.execute("""
                        UPDATE setup_journal SET outcome='MISSED', exit_date=?
                        WHERE alert_id=? AND outcome IS NULL
                    """, (fill["opening_date"], row["alert_id"])).rowcount
                    continue
                entry = fill["opening_price"]
            result = triple_barrier_outcome(
                bars, 0, row["side"], entry * scale, row["stop"] * scale,
                row["target"] * scale, row["horizon"],
            )
            if band:
                result["net_return"] = plan.net_return(entry, result["exit_price"]/scale)
            if result["exit_reason"] == "TIMEOUT" and len(bars) <= row["horizon"]:
                continue
            scored += conn.execute(
                """UPDATE setup_journal SET outcome=?, exit_date=?, net_return=?
                   WHERE alert_id=? AND outcome IS NULL""",
                (result["exit_reason"], dates[start + result["exit_idx"]],
                 result["net_return"], row["alert_id"]),
            ).rowcount
    return scored


def list_predictions_with_stats(limit: int = 50) -> dict[str, Any]:
    with closing(_connect()) as conn:
        rows = conn.execute(
            "SELECT * FROM predictions ORDER BY id DESC LIMIT ?",
            (max(1, min(int(limit), 200)),),
        ).fetchall()
        setups = conn.execute("""
            SELECT j.*, a.status AS delivery_status, p.opening_date, p.opening_price,
                   p.entry_status, p.net_rr FROM setup_journal j
            JOIN alerts a ON a.id=j.alert_id LEFT JOIN paper_entries p ON p.alert_id=j.alert_id
            ORDER BY j.alert_id DESC LIMIT ?
        """, (max(1, min(int(limit), 200)),)).fetchall()
        outcomes = {r["outcome"]: r["n"] for r in conn.execute(
            "SELECT outcome, COUNT(*) AS n FROM setup_journal WHERE outcome IS NOT NULL GROUP BY outcome"
        )}
        stat = conn.execute(
            """
            SELECT COUNT(*) AS resolved_count,
                   SUM(CASE WHEN correct = 1 THEN 1 ELSE 0 END) AS hits
            FROM predictions
            WHERE correct IS NOT NULL
            """
        ).fetchone()
    missed = outcomes.pop("MISSED", 0)
    resolved = int(stat["resolved_count"]) if stat and stat["resolved_count"] else 0
    hits = int(stat["hits"]) if stat and stat["hits"] else 0
    return {
        "setup_journal": [dict(r) for r in setups],
        "paper_outcomes": outcomes,
        "paper_missed_entries": missed,
        "paper_target_hit_rate": outcomes.get("TP", 0) / sum(outcomes.values()) if outcomes else None,
        "resolved_directional_count": resolved,
        "hits": hits,
        "live_hit_rate": round(hits / resolved, 3) if resolved > 0 else None,
        "predictions": [dict(r) for r in rows],
    }


def manage_watchlist(action: str, ticker: str = "", notes: str = "") -> dict[str, Any]:
    """Add, remove, or list tickers in the persistent SQLite watchlist.

    Args:
        action: One of 'list', 'add', or 'remove'.
        ticker: Stock symbol required for 'add' and 'remove'.
        notes: Optional note saved alongside the ticker.

    Returns:
        Dictionary with current watchlist entries and action status.
    """
    act = action.strip().lower()
    if act in {"add", "remove"}:
        try:
            sym = normalize_ticker(ticker)
        except ValueError as exc:
            return {"status": "error", "error": str(exc)}
    elif act != "list":
        return {"status": "error", "error": f"Unknown action '{action}'. Use list/add/remove."}
    else:
        sym = ""

    with closing(_connect()) as conn:
        conn.execute("BEGIN IMMEDIATE")
        if act == "add":
            conn.execute(
                "INSERT OR REPLACE INTO watchlist (ticker, added_at, notes) VALUES (?, ?, ?)",
                (sym, datetime.now(timezone.utc).isoformat(), notes),
            )
        elif act == "remove":
            conn.execute("DELETE FROM watchlist WHERE ticker = ?", (sym,))
        conn.execute("COMMIT")
        rows = conn.execute("SELECT ticker, added_at, notes FROM watchlist ORDER BY ticker").fetchall()
    return {"status": "ok", "action": act, "watchlist": [dict(r) for r in rows]}


def _send_telegram(message: str) -> tuple[str, dict[str, Any]]:
    s = get_settings()
    if not (s.allow_live_telegram and s.telegram_bot_token and s.telegram_chat_id):
        return "dry_run", {"reason": "ALLOW_LIVE_TELEGRAM=false or Telegram credentials not configured."}
    url = f"https://api.telegram.org/bot{s.telegram_bot_token}/sendMessage"
    resp = httpx.post(url, json={"chat_id": s.telegram_chat_id, "text": message[:4000]}, timeout=10.0)
    resp.raise_for_status()
    return "sent", {"telegram_message_id": resp.json().get("result", {}).get("message_id")}


def _send_twilio_sms(message: str) -> tuple[str, dict[str, Any]]:
    s = get_settings()
    if not (
        s.allow_live_sms
        and s.twilio_account_sid
        and s.twilio_auth_token
        and s.twilio_from_number
        and s.twilio_to_number
    ):
        return "dry_run", {"reason": "ALLOW_LIVE_SMS=false or Twilio SMS credentials not configured."}
    url = f"https://api.twilio.com/2010-04-01/Accounts/{s.twilio_account_sid}/Messages.json"
    resp = httpx.post(
        url,
        data={"From": s.twilio_from_number, "To": s.twilio_to_number, "Body": message[:1500]},
        auth=(s.twilio_account_sid, s.twilio_auth_token),
        timeout=10.0,
    )
    resp.raise_for_status()
    return "sent", {"twilio_sid": resp.json().get("sid")}


def _send_webhook(ticker: str, severity: str, message: str) -> tuple[str, dict[str, Any]]:
    s = get_settings()
    if not s.alert_webhook_url:
        return "dry_run", {"reason": "ALERT_WEBHOOK_URL not configured."}
    resp = httpx.post(
        s.alert_webhook_url,
        json={"ticker": ticker, "severity": severity, "text": message, "content": message},
        timeout=10.0,
    )
    resp.raise_for_status()
    return "sent", {"http_status": resp.status_code}


def send_alert(
    ticker: str,
    message: str,
    severity: str = "medium",
    channel: str = "auto",
    confidence: float | None = None,
) -> dict[str, Any]:
    """Dispatch a stock alert via Telegram, Twilio SMS, webhook, or log with atomic cooldown & cap guards.

    Args:
        ticker: Stock symbol the alert refers to.
        message: Concise alert text summarizing signal, confidence, and risk levels.
        severity: Alert level ('low', 'medium', 'high').
        channel: Target channel ('auto', 'telegram', 'sms', 'webhook', 'log').
        confidence: Optional calibrated confidence in 0.0..1.0.

    Returns:
        Dictionary describing dispatch status, channel(s) used, and audit record IDs.
    """
    try:
        symbol = normalize_ticker(ticker)
    except ValueError as exc:
        return {"status": "error", "error": str(exc)}

    s = get_settings()
    sev = severity.strip().lower()
    req_channel = channel.strip().lower()

    if req_channel == "auto":
        targets = (
            ["telegram", "webhook"]
            if sev == "medium"
            else ["telegram", "sms", "webhook"]
            if sev == "high"
            else ["log"]
        )
    elif req_channel in {"telegram", "sms", "webhook", "log"}:
        targets = [req_channel]
    else:
        return {"status": "error", "error": f"Unknown channel '{channel}'."}

    is_log_only = targets == ["log"]
    has_live_target = any(
        (
            ch == "telegram" and s.allow_live_telegram and s.telegram_bot_token and s.telegram_chat_id
        )
        or (
            ch == "sms"
            and s.allow_live_sms
            and s.twilio_account_sid
            and s.twilio_auth_token
            and s.twilio_from_number
            and s.twilio_to_number
        )
        or (ch == "webhook" and bool(s.alert_webhook_url))
        for ch in targets
    )

    reservation = reserve_event(
        ticker=symbol,
        channels=targets,
        cooldown_scope=("telegram", "sms", "webhook"),
        severity=sev,
        message=message,
        confidence=confidence,
        cooldown_seconds=s.min_alert_cooldown_seconds,
        daily_cap=s.max_daily_alerts,
        enforce_cooldown=not is_log_only,
        enforce_daily_cap=(not is_log_only and has_live_target),
        initial_status="pending" if has_live_target else "dry_run",
    )
    if not reservation["allowed"]:
        return {"status": "blocked", "ticker": symbol, "reason": reservation["reason"]}

    results: list[dict[str, Any]] = []
    for ch in targets:
        record_id = reservation["record_ids"][ch]
        try:
            if ch == "telegram":
                status, meta = _send_telegram(message)
            elif ch == "sms":
                status, meta = _send_twilio_sms(message)
            elif ch == "webhook":
                status, meta = _send_webhook(symbol, sev, message)
            else:
                status, meta = "dry_run", {"reason": "Logged locally only."}
        except Exception as exc:
            status, meta = "error", {"error": str(exc)}

        finalize_event(record_id, status, {**meta, "alert_group_id": reservation["alert_group_id"]})
        results.append({"channel": ch, "status": status, "record_id": record_id, **meta})

    return {
        "status": "ok",
        "ticker": symbol,
        "severity": sev,
        "alert_group_id": reservation["alert_group_id"],
        "dispatches": results,
    }
