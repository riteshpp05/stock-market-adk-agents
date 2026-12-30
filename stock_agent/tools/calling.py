from __future__ import annotations

from typing import Any
from xml.sax.saxutils import escape

import httpx

from ..config import get_settings
from .alerts import finalize_event, record_event, reserve_event, sign_twiml_id
from .market_data import normalize_ticker
from .decision_engine import verified_decision


def build_voice_briefing_script(
    ticker: str,
    direction: str,
    confidence: float,
    summary: str,
    price: float | None = None,
    stop_loss: float | None = None,
    *,
    strategy_name: str = "",
    target_price: float | None = None,
    risk_reward: float | None = None,
    confluence_score: int | None = None,
) -> str:
    """Create a concise, natural spoken alert script with exact Entry, Stop-Loss, Target, and dual scores."""
    header = f"Stock setup alert for {ticker}"
    if strategy_name:
        header += f" via {strategy_name.replace('_', ' ')}"
    parts = [f"{header}.", f"Direction is {direction.lower()}."]
    if price is not None:
        parts.append(f"Reference entry near {price:.2f}.")
    if stop_loss is not None:
        parts.append(f"Suggested stop-loss {stop_loss:.2f}.")
    if target_price is not None:
        parts.append(f"Target {target_price:.2f}.")
    if risk_reward is not None and risk_reward > 0:
        parts.append(f"Reward to risk {risk_reward:.2f}.")
    parts.append(f"Estimated target-first probability {round(confidence * 100)} percent.")
    if confluence_score is not None:
        parts.append(f"Checklist confluence score {int(confluence_score)} out of 100.")
    clean_summary = " ".join(summary.strip().split())[:260]
    if clean_summary:
        parts.append(clean_summary)
    parts.append("This is automated research only, not financial advice. Confirm manually before placing any order.")
    return " ".join(parts)


def build_twiml_say(script: str) -> str:
    """Wrap spoken text in valid, XML-escaped TwiML."""
    safe = escape(script)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        f'<Response><Say voice="alice">{safe}</Say><Pause length="1"/>'
        "<Say>Press hang up when finished.</Say></Response>"
    )


def place_voice_call(ticker: str, provider: str = "auto") -> dict[str, Any]:
    """Re-evaluate a ticker and dispatch only a verified research setup.

    Args:
        ticker: Equity symbol to independently verify.
        provider: auto, twilio or bolna.
    """
    try:
        symbol = normalize_ticker(ticker)
    except ValueError as exc:
        return {"status": "error", "error": str(exc)}

    s = get_settings()
    try:
        decision = verified_decision(symbol)
    except (ValueError, KeyError, TypeError, ArithmeticError) as exc:
        reason = f"Voice verification failed: {exc}"
        rec_id = record_event(ticker=symbol, channel="voice_call", severity="high",
                              status="skipped", message=reason)
        return {"status": "skipped", "reason": reason, "record_id": rec_id}

    scan_id=None
    if s.allow_live_calls:
        from ..desk import approved_scan
        scan_id=approved_scan(symbol,decision)
        if not scan_id:
            return {"status":"blocked","reason":"Release or matching paper portfolio approval unavailable."}
    direction = "BULLISH" if decision["side"] == "LONG" else "BEARISH"
    conf = decision["probability"]
    price, stop_loss, target_price = (decision[k] for k in ("entry", "stop_loss", "target"))
    strategy_name = decision["name"]
    risk_reward = decision["risk_reward"]
    confluence_score = decision["confluence_score"]
    band = decision["entry_plan"]
    summary = (f"Next open only, from {band['min_open']:.2f} to {band['max_open']:.2f}, "
               f"strictly inside the stop and target. Horizon {decision['horizon']} sessions. "
               "Key risk: a gap can exceed the stop. " + decision["reason"])
    script = build_voice_briefing_script(
        symbol,
        direction,
        conf,
        summary,
        price,
        stop_loss,
        strategy_name=strategy_name,
        target_price=target_price,
        risk_reward=risk_reward,
        confluence_score=confluence_score,
    )
    twiml = build_twiml_say(script)
    chosen = provider.strip().lower()
    if chosen == "auto":
        chosen = "bolna" if (s.bolna_api_key and s.bolna_agent_id) else "twilio"
    elif chosen not in {"twilio", "bolna"}:
        return {"status": "error", "error": f"Unknown voice provider '{provider}'."}

    reservation = reserve_event(
        ticker=symbol,
        channels=["voice_call"],
        decision=decision,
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
                        "scan_id": scan_id,
                        "ticker": symbol,
                        "strategy": strategy_name,
                        "direction": direction,
                        "entry": price,
                        "stop_loss": stop_loss,
                        "target": target_price,
                        "risk_reward": risk_reward,
                        "confidence": round(conf, 2),
                        "confluence_score": confluence_score,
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
            payload: dict[str, str] = {"From": s.twilio_from_number, "To": s.twilio_to_number}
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
