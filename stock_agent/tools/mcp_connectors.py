from __future__ import annotations

import logging
from typing import Any

from ..config import get_settings

logger = logging.getLogger(__name__)


def build_tradingview_mcp_toolset() -> Any | None:
    """Build an optional ADK McpToolset for an external TradingView MCP server.

    Supports either SSE (`TRADINGVIEW_MCP_SSE_URL`) or stdio (`TRADINGVIEW_MCP_COMMAND` +
    `TRADINGVIEW_MCP_ARGS`, defaulting to `atilaahmettaner/tradingmcp`).
    Returns None when disabled or if the optional `mcp` extra is not installed.
    """
    settings = get_settings()
    if not settings.tradingview_mcp_enabled:
        return None

    try:
        from google.adk.tools.mcp_tool import (
            McpToolset,
            SseConnectionParams,
            StdioConnectionParams,
        )
        from mcp import StdioServerParameters
    except ImportError as exc:
        logger.warning(
            "TRADINGVIEW_MCP_ENABLED=true, but MCP dependencies are missing (%s). "
            "Install with: uv pip install 'google-adk[mcp]' mcp",
            exc,
        )
        return None

    if settings.tradingview_mcp_sse_url:
        logger.info("Connecting TradingView MCP via SSE: %s", settings.tradingview_mcp_sse_url)
        return McpToolset(
            connection_params=SseConnectionParams(url=settings.tradingview_mcp_sse_url)
        )

    logger.info(
        "Connecting TradingView MCP via stdio: %s %s",
        settings.tradingview_mcp_command,
        " ".join(settings.tradingview_mcp_arg_list),
    )
    return McpToolset(
        connection_params=StdioConnectionParams(
            server_params=StdioServerParameters(
                command=settings.tradingview_mcp_command,
                args=settings.tradingview_mcp_arg_list,
            )
        )
    )
