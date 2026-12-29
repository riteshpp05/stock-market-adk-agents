from __future__ import annotations

from typing import Any
from xml.sax.saxutils import escape

import httpx

from ..config import get_settings
from .alerts import finalize_event, record_event, reserve_event, sign_twiml_id
from .market_data import normalize_ticker


def build_voice_briefing_script(
    ticker: str,
    direction: str,
    confidence: float,
    summary: str,
    price: float | None = None,
    stop_loss: float | None = None,
) -> str:
    """Create a concise, natural spoken alert script for Twilio Voice or Bolna AI."""
    parts = [
        f"Stock alert for {ticker}.",
        f"The multi-agent analysis indicates a {direction.lower()} bias with {round(confidence * 100)} percent calibrated confidence.",
    ]
    if price is not None:
        parts.append(f"Current reference price is {price:.2f}.")
    if stop_loss is not None:
        parts.append(f"Risk invalidation level is near {stop_loss:.2f}.")
    clean_summary = " ".join(summary.strip().split())[:320]
    if clean_summary:
        parts.append(clean_summary)
    parts.append("This is automated research only, not financial advice.")
    return " ".join(parts)


def build_twiml_say(script: str) -> str:
    """Wrap spoken text in valid, XML-escaped TwiML."""
    safe = escape(script)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        f'<Response><Say voice="alice">{safe}</Say><Pause length="1"/>'
        "<Say>Press hang up when finished.</Say></Response>"
    )


def place_voice_call(
    ticker: str,
    direction: str,
    confidence: float,
    summary: str,
    price: float | None = None,
    stop_loss: float | None = None,
    provider: str = "auto",
) -> dict[str, Any]:
    """Trigger an outbound voice briefing call via Twilio Voice or Bolna AI with atomic guardrails.

    Args:
        ticker: Stock symbol for the urgent alert.
        direction: Bias such as 'BULLISH', 'BEARISH', or 'NEUTRAL'.
        confidence: Calibrated confidence score between 0.0 and 1.0.
        summary: Short factual reason for the urgent call.
        price: Optional current reference price.
        stop_loss: Optional risk invalidation / stop-loss level.
        provider: Calling provider ('auto', 'twilio', 'bolna').

    Returns:
        Status, chosen provider, spoken script, TwiML preview (if dry-run), and audit record ID.
    """
    try:
        symbol = normalize_ticker(ticker)
    except ValueError as exc:
        return {"status": "error", "error": str(exc)}

    s = get_settings()
    conf = float(confidence)
    if conf < s.min_call_confidence:
        rec_id = record_event(
            ticker=symbol,
            channel="voice_call",
            severity="high",
            status="skipped",
            message=f"Confidence {conf:.2f} below MIN_CALL_CONFIDENCE={s.min_call_confidence:.2f}",
            confidence=conf,
        )
        return {
            "status": "skipped",
            "reason": f"Confidence {conf:.2f} is below MIN_CALL_CONFIDENCE ({s.min_call_confidence:.2f}).",
            "record_id": rec_id,
        }

    script = build_voice_briefing_script(symbol, direction, conf, summary, price, stop_loss)
    twiml = build_twiml_say(script)
    chosen = provider.strip().lower()
    if chosen == "auto":
        chosen = "bolna" if (s.bolna_api_key and s.bolna_agent_id) else "twilio"
    elif chosen not in {"twilio", "bolna"}:
        return {"status": "error", "error": f"Unknown voice provider '{provider}'."}

    reservation = reserve_event(
        ticker=symbol,
        channels=["voice_call"],
        cooldown_scope=("voice_call",),
        severity="high",
        message=script,
        confidence=conf,
        cooldown_seconds=s.min_alert_cooldown_seconds,
        daily_cap=s.max_daily_calls,
        enforce_cooldown=True,
        enforce_daily_cap=s.allow_live_calls,
        initial_status="pending" if s.allow_live_calls else "dry_run",
    )
    if not reservation["allowed"]:
        return {"status": "blocked", "ticker": symbol, "reason": reservation["reason"]}

    rec_id = reservation["record_ids"]["voice_call"]
    if not s.allow_live_calls:
        finalize_event(rec_id, "dry_run", {"provider": chosen, "reason": "ALLOW_LIVE_CALLS=false"})
        return {
            "status": "dry_run",
            "provider": chosen,
            "ticker": symbol,
            "script": script,
            "twiml_preview": twiml,
            "record_id": rec_id,
            "note": "Set ALLOW_LIVE_CALLS=true and valid provider credentials in .env to place real calls.",
        }

    try:
        if chosen == "bolna":
            if not (s.bolna_api_key and s.bolna_agent_id and s.twilio_to_number):
                finalize_event(rec_id, "error", {"provider": "bolna", "error": "Missing credentials."})
                return {"status": "error", "error": "Missing BOLNA_API_KEY, BOLNA_AGENT_ID, or TWILIO_TO_NUMBER."}
            resp = httpx.post(
                "https://api.bolna.ai/call",
                headers={"Authorization": f"Bearer {s.bolna_api_key}"},
                json={
                    "agent_id": s.bolna_agent_id,
                    "recipient_phone_number": s.twilio_to_number,
                    "user_data": {
                        "ticker": symbol,
                        "direction": direction,
                        "confidence": round(conf, 2),
                        "script": script,
                    },
                },
                timeout=15.0,
            )
            resp.raise_for_status()
            body = resp.json()
            meta = {"provider": "bolna", "call_id": body.get("execution_id") or body.get("id")}
        else:
            if not (s.twilio_account_sid and s.twilio_auth_token and s.twilio_from_number and s.twilio_to_number):
                finalize_event(rec_id, "error", {"provider": "twilio", "error": "Missing credentials."})
                return {"status": "error", "error": "Missing Twilio voice credentials in .env."}
            url = f"https://api.twilio.com/2010-04-01/Accounts/{s.twilio_account_sid}/Calls.json"
            payload: dict[str, str] = {
                "From": s.twilio_from_number,
                "To": s.twilio_to_number,
            }
            sig = sign_twiml_id(rec_id)
            if s.public_webhook_base_url and sig:
                payload["Url"] = f"{s.public_webhook_base_url.rstrip('/')}/voice/twiml/{rec_id}?sig={sig}"
            else:
                payload["Twiml"] = twiml
            resp = httpx.post(url, data=payload, auth=(s.twilio_account_sid, s.twilio_auth_token), timeout=15.0)
            resp.raise_for_status()
            meta = {"provider": "twilio", "call_sid": resp.json().get("sid")}

        finalize_event(rec_id, "sent", meta)
        return {"status": "sent", "ticker": symbol, "script": script, "record_id": rec_id, **meta}
    except Exception as exc:
        finalize_event(rec_id, "error", {"provider": chosen, "error": str(exc)})
        return {"status": "error", "provider": chosen, "error": str(exc), "record_id": rec_id}
