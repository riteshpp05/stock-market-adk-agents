from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

# Export .env values into os.environ (without overwriting shell env vars) so
# google-genai / Google ADK see GOOGLE_API_KEY even when launched via uvicorn.
load_dotenv(override=False)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Core LLM / ADK
    google_api_key: str = ""
    google_genai_use_vertexai: bool = False
    adk_analyst_model: str = "gemini-2.5-flash"
    adk_synthesis_model: str = "gemini-2.5-flash"

    # Optional TradingView MCP connector
    tradingview_mcp_enabled: bool = False
    tradingview_mcp_command: str = "uvx"
    tradingview_mcp_args: str = "--from,git+https://github.com/atilaahmettaner/tradingmcp,tradingmcp"
    tradingview_mcp_sse_url: str = ""

    # Optional News API & FinBERT local sentiment model
    marketaux_api_key: str = ""
    use_finbert_sentiment: bool = False

    # Alert & Calling Channels
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""
    twilio_account_sid: str = ""
    twilio_auth_token: str = ""
    twilio_from_number: str = ""
    twilio_to_number: str = ""
    public_webhook_base_url: str = ""
    bolna_api_key: str = ""
    bolna_agent_id: str = ""
    bolna_callback_secret: str = ""
    alert_webhook_url: str = ""

    # API & Webhook Security
    tradingview_webhook_secret: str = ""
    api_auth_token: str = ""
    twiml_signing_secret: str = ""
    allow_insecure_local_dev: bool = False

    # Safety & Escalation Guardrails
    allow_live_calls: bool = False
    scanner_enabled: bool = True
    scanner_universes: str = "watchlist"
    allow_live_sms: bool = False
    allow_live_telegram: bool = False
    min_call_confidence: float = 0.62
    min_call_confluence: int = 85
    min_alert_cooldown_seconds: int = 900
    max_daily_calls: int = 5
    max_daily_alerts: int = 30

    # Storage
    sqlite_db_path: str = "data/stock_agent.db"
    audit_log_path: str = "data/audit.jsonl"

    @property
    def db_path(self) -> Path:
        path = Path(self.sqlite_db_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def audit_path(self) -> Path:
        path = Path(self.audit_log_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def effective_twiml_secret(self) -> str:
        return self.twiml_signing_secret or self.tradingview_webhook_secret or self.api_auth_token

    @property
    def tradingview_mcp_arg_list(self) -> list[str]:
        return [part.strip() for part in self.tradingview_mcp_args.split(",") if part.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
