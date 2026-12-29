from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timezone
from typing import Any

from google.adk.plugins.base_plugin import BasePlugin

from ..config import get_settings

_MAX_LOG_BYTES = 5 * 1024 * 1024  # 5 MB simple rotation


class AuditAndTelemetryPlugin(BasePlugin):
    """Global ADK plugin recording agent/tool timings, arguments, and errors to rotated JSONL."""

    def __init__(self) -> None:
        super().__init__(name="audit_and_telemetry")
        self._lock = threading.Lock()
        self._tool_starts: dict[str, float] = {}
        self._agent_starts: dict[str, float] = {}

    def _tool_key(self, tool: Any, tool_context: Any) -> str:
        inv = getattr(tool_context, "invocation_id", "inv")
        call_id = getattr(tool_context, "function_call_id", None) or id(tool_context)
        return f"{inv}:{call_id}:{tool.name}"

    def _agent_key(self, agent: Any, callback_context: Any) -> str:
        return f"{getattr(callback_context, 'invocation_id', 'inv')}:{agent.name}"

    def _write_event(self, payload: dict[str, Any]) -> None:
        record = {"ts": datetime.now(timezone.utc).isoformat(), **payload}
        line = json.dumps(record, default=str) + "\n"
        path = get_settings().audit_path
        with self._lock:
            if path.exists() and path.stat().st_size >= _MAX_LOG_BYTES:
                backup = path.with_suffix(path.suffix + ".1")
                path.replace(backup)
            with path.open("a", encoding="utf-8") as f:
                f.write(line)

    async def before_agent_callback(self, *, agent: Any, callback_context: Any) -> None:
        with self._lock:
            self._agent_starts[self._agent_key(agent, callback_context)] = time.perf_counter()
        self._write_event({"event": "agent_start", "agent": agent.name})
        return None

    async def after_agent_callback(self, *, agent: Any, callback_context: Any) -> None:
        with self._lock:
            started = self._agent_starts.pop(self._agent_key(agent, callback_context), None)
        ms = round((time.perf_counter() - started) * 1000, 1) if started else None
        self._write_event({"event": "agent_end", "agent": agent.name, "duration_ms": ms})
        return None

    async def on_agent_error_callback(self, *, agent: Any, callback_context: Any, error: Exception) -> None:
        with self._lock:
            self._agent_starts.pop(self._agent_key(agent, callback_context), None)
        self._write_event(
            {"event": "agent_error", "agent": agent.name, "error": f"{type(error).__name__}: {error}"}
        )
        return None

    async def before_tool_callback(
        self, *, tool: Any, tool_args: dict[str, Any], tool_context: Any
    ) -> None:
        with self._lock:
            self._tool_starts[self._tool_key(tool, tool_context)] = time.perf_counter()
        self._write_event(
            {
                "event": "tool_start",
                "tool": tool.name,
                "args": {k: (str(v)[:200] if isinstance(v, str) else v) for k, v in tool_args.items()},
            }
        )
        return None

    async def after_tool_callback(
        self,
        *,
        tool: Any,
        tool_args: dict[str, Any],
        tool_context: Any,
        result: dict[str, Any],
    ) -> None:
        with self._lock:
            started = self._tool_starts.pop(self._tool_key(tool, tool_context), None)
        ms = round((time.perf_counter() - started) * 1000, 1) if started else None
        status = result.get("status") if isinstance(result, dict) else "ok"
        self._write_event(
            {"event": "tool_end", "tool": tool.name, "duration_ms": ms, "status": status}
        )
        return None

    async def on_tool_error_callback(
        self,
        *,
        tool: Any,
        tool_args: dict[str, Any],
        tool_context: Any,
        error: Exception,
    ) -> dict[str, Any]:
        with self._lock:
            self._tool_starts.pop(self._tool_key(tool, tool_context), None)
        self._write_event(
            {"event": "tool_error", "tool": tool.name, "error": f"{type(error).__name__}: {error}"}
        )
        return {"status": "error", "tool": tool.name, "error": str(error)}

    async def on_model_error_callback(
        self, *, callback_context: Any, llm_request: Any, error: Exception
    ) -> None:
        self._write_event(
            {"event": "model_error", "error": f"{type(error).__name__}: {error}"}
        )
        return None
