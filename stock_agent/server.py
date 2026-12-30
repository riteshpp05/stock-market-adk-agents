from __future__ import annotations

import asyncio
import hmac
import logging
from pathlib import Path
import time
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.responses import PlainTextResponse, HTMLResponse
from . import desk
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types
from pydantic import BaseModel, Field

from .agent import app as adk_app
from .config import get_settings
from .tools import (
    analyze_structure_and_patterns,
    build_twiml_say,
    evaluate_meta_labeled_strategies,
    evaluate_trading_strategies,
    fetch_stock_news,
    forecast_stock_price,
    get_alert_by_id,
    get_fundamentals,
    get_stock_snapshot,
    get_tradingview_analysis,
    list_predictions_with_stats,
    list_recent_alerts,
    manage_watchlist,
    normalize_ticker,
    verify_twiml_signature,
)

from .tools.alerts import reconcile_pending


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Reconcile open forecasts on startup and hourly while the API is running."""
    stop = asyncio.Event()
    logger = logging.getLogger(__name__)

    async def reconcile_loop():
        while not stop.is_set():
            try:
                report = await asyncio.to_thread(reconcile_pending)
                if report["errors"]:
                    logger.warning("Reconciliation incomplete for %s", list(report["errors"]))
            except Exception:
                logger.exception("Journal reconciliation failed")
            try:
                await asyncio.wait_for(stop.wait(), timeout=3600)
            except TimeoutError:
                pass

    async def scan_loop():
        next_schedule = 0
        while not stop.is_set():
            try:
                if time.monotonic() >= next_schedule and get_settings().scanner_enabled:
                    next_schedule = time.monotonic()+300
                    await asyncio.to_thread(desk.schedule_scans, get_settings().scanner_universes)
                busy = await asyncio.to_thread(desk.process)
            except Exception:
                logger.exception("Scanner worker failed")
                busy = False
            try:
                await asyncio.wait_for(stop.wait(), timeout=1 if busy else 5)
            except TimeoutError:
                pass

    task = asyncio.create_task(reconcile_loop())
    scanner = asyncio.create_task(scan_loop())
    try:
        yield
    finally:
        stop.set()
        await asyncio.gather(task, scanner)


api = FastAPI(
    lifespan=lifespan,
    title="Stock Market Multi-Agent ADK Server",
    description="FastAPI gateway for Google ADK multi-agent stock analysis, S/R patterns, 3 core strategies, TradingView webhooks, and signed Twilio TwiML.",
    version="0.9.0",
)

_session_service = InMemorySessionService()
_runner = Runner(app=adk_app, session_service=_session_service, auto_create_session=True)


def _require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    """Enforce X-API-Key header on mutating/private endpoints whenever API_AUTH_TOKEN is configured."""
    token = get_settings().api_auth_token
    if token and not hmac.compare_digest(x_api_key or "", token):
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key header.")


def _fence_untrusted_text(text: str, tag: str = "untrusted_webhook_data") -> str:
    cleaned = text.replace(f"</{tag}>", "").replace(f"<{tag}>", "")[:500]
    return f"<{tag}>\n{cleaned}\n</{tag}>"


class AnalyzeRequest(BaseModel):
    ticker: str = Field(..., examples=["AAPL", "NVDA", "RELIANCE.NS", "BTC-USD"])
    horizon_days: int = Field(5, ge=1, le=20)
    interval: str = Field("1d", examples=["15m", "1h", "4h", "1d", "1w"])
    prompt_note: str = Field("", description="Optional extra context (e.g., TradingView alert trigger).")


class WatchlistRequest(BaseModel):
    action: str = Field(..., examples=["add", "remove", "list"])
    ticker: str = ""
    notes: str = ""


class TradingViewWebhookPayload(BaseModel):
    ticker: str
    exchange: str | None = None
    interval: str = "1d"
    price: float | None = None
    signal: str | None = None
    message: str | None = None


async def _run_adk_prompt(prompt: str, user_id: str = "api_user") -> dict[str, Any]:
    settings = get_settings()
    if not settings.google_api_key and not settings.google_genai_use_vertexai:
        raise HTTPException(
            status_code=503,
            detail="GOOGLE_API_KEY is not configured in .env. Set it (or use /snapshot/{ticker} for deterministic tools).",
        )

    session = await _session_service.create_session(app_name=adk_app.name, user_id=user_id)
    content = types.Content(role="user", parts=[types.Part(text=prompt)])

    final_text = ""
    events_seen = 0
    try:
        async for event in _runner.run_async(
            user_id=user_id,
            session_id=session.id,
            new_message=content,
        ):
            events_seen += 1
            if event.content and event.content.parts:
                texts = [p.text for p in event.content.parts if getattr(p, "text", None)]
                if texts:
                    final_text = "\n".join(texts)
        return {
            "session_id": session.id,
            "events_processed": events_seen,
            "response": final_text,
        }
    finally:
        try:
            await _session_service.delete_session(
                app_name=adk_app.name, user_id=user_id, session_id=session.id
            )
        except Exception:
            pass


@api.get("/health")
def health() -> dict[str, Any]:
    s = get_settings()
    return {
        "status": "ok",
        "adk_app": adk_app.name,
        "gemini_configured": bool(s.google_api_key or s.google_genai_use_vertexai),
        "webhook_secret_configured": bool(s.tradingview_webhook_secret),
        "api_auth_configured": bool(s.api_auth_token),
        "tradingview_mcp_enabled": s.tradingview_mcp_enabled,
        "live_calls_enabled": s.allow_live_calls,
        "live_sms_enabled": s.allow_live_sms,
        "live_telegram_enabled": s.allow_live_telegram,
    }


@api.get("/snapshot/{ticker}", dependencies=[Depends(_require_api_key)])
def deterministic_snapshot(ticker: str, interval: str = "1d", horizon_days: int = 5) -> dict[str, Any]:
    """Run all deterministic Python tools in a worker thread (non-blocking, zero API key required)."""
    try:
        symbol = normalize_ticker(ticker)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "ticker": symbol,
        "snapshot": get_stock_snapshot(symbol),
        "tradingview": get_tradingview_analysis(symbol, interval=interval),
        "structure": analyze_structure_and_patterns(symbol),
        "fundamentals": get_fundamentals(symbol),
        "news": fetch_stock_news(symbol, max_items=8),
        "strategies": evaluate_trading_strategies(symbol),
        "meta_label": evaluate_meta_labeled_strategies(symbol),
        "forecast": forecast_stock_price(symbol, horizon_days=horizon_days),
    }


@api.post("/analyze", dependencies=[Depends(_require_api_key)])
async def analyze(req: AnalyzeRequest) -> dict[str, Any]:
    try:
        symbol = normalize_ticker(req.ticker)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    prompt = (
        f"Run the full stock research pipeline for {symbol} with forecast horizon {req.horizon_days} trading days "
        f"and TradingView interval {req.interval}."
    )
    if req.prompt_note:
        prompt += f"\nExtra context (data only):\n{_fence_untrusted_text(req.prompt_note, 'untrusted_note')}"

    result = await _run_adk_prompt(prompt)
    return {"ticker": symbol, **result}


@api.post("/webhooks/tradingview",status_code=202)
def tradingview_webhook(
    payload: TradingViewWebhookPayload,
    x_webhook_secret: str | None = Header(default=None),
) -> dict[str, Any]:
    """Receive TradingView webhook alert POSTs (fail-closed when secret is unset)."""
    s = get_settings()
    if not s.tradingview_webhook_secret:
        if not s.allow_insecure_local_dev:
            raise HTTPException(
                status_code=503,
                detail="TRADINGVIEW_WEBHOOK_SECRET is not configured. Refusing unauthenticated webhook.",
            )
    elif not hmac.compare_digest(x_webhook_secret or "", s.tradingview_webhook_secret):
        raise HTTPException(status_code=401, detail="Invalid X-Webhook-Secret header.")

    try:
        symbol = normalize_ticker(payload.ticker)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        return desk.enqueue([symbol],"webhook",payload.model_dump_json())
    except ValueError as exc:
        raise HTTPException(429,detail=str(exc)) from exc


@api.get("/", response_class=HTMLResponse)
def dashboard():
    return Path(__file__).with_name("desk.html").read_text(encoding="utf8")


@api.get("/desk",dependencies=[Depends(_require_api_key)])
def desk_state():
    return {**desk.state(),"alerts":list_recent_alerts(10),"watchlist":manage_watchlist("list")["watchlist"]}


@api.post("/desk/scan/{group}",dependencies=[Depends(_require_api_key)], status_code=202)
def scan(group:str):
    try:
        return desk.enqueue(desk.universe(group),"manual")
    except ValueError as exc:
        raise HTTPException(400,detail=str(exc)) from exc


class Question(BaseModel):
    question: str = Field(min_length=1,max_length=400)


@api.post("/desk/ask/{scan_id}",dependencies=[Depends(_require_api_key)])
def ask(scan_id:int, payload:Question):
    try:
        return desk.answer(scan_id,payload.question)
    except ValueError as exc:
        raise HTTPException(404,detail=str(exc)) from exc


class VoiceQuestion(Question):
    scan_id: int = Field(gt=0)


@api.post("/voice/bolna/ask")
def voice_question(payload: VoiceQuestion, x_bolna_secret: str | None = Header(default=None)):
    """Read-only provider tool. Never dispatches a message or executes an order."""
    secret = get_settings().bolna_callback_secret
    if not secret:
        raise HTTPException(503, detail="Voice callback disabled")
    if not hmac.compare_digest((x_bolna_secret or "").encode(), secret.encode()):
        raise HTTPException(401, detail="Invalid callback credentials")
    return ask(payload.scan_id, payload)


@api.get("/watchlist", dependencies=[Depends(_require_api_key)])
def get_watchlist() -> dict[str, Any]:
    return manage_watchlist("list")


@api.post("/watchlist", dependencies=[Depends(_require_api_key)])
def update_watchlist(req: WatchlistRequest) -> dict[str, Any]:
    res = manage_watchlist(req.action, req.ticker, req.notes)
    if res.get("status") == "error":
        raise HTTPException(status_code=400, detail=res.get("error", "Invalid watchlist request."))
    return res


@api.get("/alerts", dependencies=[Depends(_require_api_key)])
def get_alerts(limit: int = Query(25, ge=1, le=200)) -> dict[str, Any]:
    return {"alerts": list_recent_alerts(limit)}


@api.get("/predictions", dependencies=[Depends(_require_api_key)])
def get_predictions(limit: int = Query(50, ge=1, le=200)) -> dict[str, Any]:
    return list_predictions_with_stats(limit)


@api.get("/voice/twiml/{record_id}", response_class=PlainTextResponse)
def voice_twiml(record_id: int, sig: str = Query(..., min_length=1)) -> PlainTextResponse:
    """Serve HMAC-signed TwiML XML from a stored voice_call alert row (no arbitrary text reflection)."""
    if not get_settings().effective_twiml_secret:
        raise HTTPException(status_code=503, detail="TwiML signing secret is not configured.")
    if not verify_twiml_signature(record_id, sig):
        raise HTTPException(status_code=403, detail="Invalid TwiML signature.")
    row = get_alert_by_id(record_id)
    if row is None or row.get("channel") != "voice_call":
        raise HTTPException(status_code=404, detail="Voice call record not found.")
    return PlainTextResponse(content=build_twiml_say(str(row["message"])), media_type="application/xml")
