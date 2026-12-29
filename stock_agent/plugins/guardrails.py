from __future__ import annotations

import threading
from collections import OrderedDict
from typing import Any

from google.adk.plugins.base_plugin import BasePlugin

from ..tools.market_data import normalize_ticker

_BLOCKED_LIVE_ORDER_KEYWORDS = ("place_order", "execute_trade", "submit_order", "buy_stock", "sell_stock")
_MAX_CONF_CACHE = 500
_MAX_CONFLUENCE_BONUS = 0.15


class RiskAndCompliancePlugin(BasePlugin):
    """Global ADK guardrail plugin: blocks live orders, validates tickers, and caps LLM-inflated call confidence.

    Cooldowns and daily alert/call caps are enforced atomically inside SQLite in `tools/alerts.py`
    and `tools/calling.py` so direct Python callers cannot bypass them.
    """

    def __init__(self) -> None:
        super().__init__(name="risk_and_compliance")
        self._lock = threading.Lock()
        self._verified_confidence: OrderedDict[tuple[str, str], float] = OrderedDict()

    def _inv_id(self, tool_context: Any) -> str:
        return str(getattr(tool_context, "invocation_id", "inv"))

    async def before_tool_callback(
        self, *, tool: Any, tool_args: dict[str, Any], tool_context: Any
    ) -> dict[str, Any] | None:
        name = tool.name.lower()

        if any(kw in name for kw in _BLOCKED_LIVE_ORDER_KEYWORDS):
            return {
                "status": "blocked",
                "reason": f"Tool '{tool.name}' blocked by RiskAndCompliancePlugin (live order execution disabled).",
            }

        raw_ticker = tool_args.get("ticker")
        ticker = ""
        if isinstance(raw_ticker, str) and raw_ticker.strip():
            try:
                ticker = normalize_ticker(raw_ticker)
                tool_args["ticker"] = ticker
            except ValueError as exc:
                return {"status": "blocked", "reason": str(exc)}

        # Prevent prompt-injected LLM calls from inflating voice-call confidence far above verified quant output.
        if name == "place_voice_call" and ticker and "confidence" in tool_args:
            key = (self._inv_id(tool_context), ticker)
            with self._lock:
                verified = self._verified_confidence.get(key)
            if verified is not None:
                try:
                    requested = float(tool_args["confidence"])
                except (TypeError, ValueError):
                    return {"status": "blocked", "reason": "Invalid confidence value."}
                ceiling = round(min(1.0, verified + _MAX_CONFLUENCE_BONUS), 2)
                if requested > ceiling:
                    tool_args["confidence"] = ceiling

        return None

    async def after_tool_callback(
        self,
        *,
        tool: Any,
        tool_args: dict[str, Any],
        tool_context: Any,
        result: dict[str, Any],
    ) -> None:
        if tool.name.lower() == "forecast_stock_price" and isinstance(result, dict):
            if result.get("status") == "ok" and "calibrated_confidence" in result:
                ticker = str(result.get("ticker") or tool_args.get("ticker") or "").upper()
                if ticker:
                    key = (self._inv_id(tool_context), ticker)
                    with self._lock:
                        self._verified_confidence[key] = float(result["calibrated_confidence"])
                        self._verified_confidence.move_to_end(key)
                        while len(self._verified_confidence) > _MAX_CONF_CACHE:
                            self._verified_confidence.popitem(last=False)
        return None
