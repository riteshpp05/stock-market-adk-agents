from __future__ import annotations

from typing import Any

from google.adk.plugins.base_plugin import BasePlugin

from ..tools.market_data import normalize_ticker

_BLOCKED_LIVE_ORDER_KEYWORDS = ("place_order", "execute_trade", "submit_order", "buy_stock", "sell_stock")


class RiskAndCompliancePlugin(BasePlugin):
    """Restrict order tools and prevent model-supplied voice evidence."""

    def __init__(self) -> None:
        super().__init__(name="risk_and_compliance")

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

        if name == "place_voice_call" and (not ticker or set(tool_args) - {"ticker", "provider"}):
            return {"status": "blocked", "reason": "Voice evidence must be computed internally."}
        return None
