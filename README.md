# Stock Market Multi-Agent System (Google ADK)

A unified **Google Agent Development Kit (`google-adk` 2.x)** multi-agent stock research, TradingView analysis, news gathering, walk-forward forecasting, alerting, and voice-calling system.

> **Disclaimer:** Financial markets are stochastic — no AI agent can guarantee accurate stock predictions. Forecasts are calibrated probabilistic signals for **research and education only**, not financial advice. Live brokerage order execution is blocked at the plugin level.

For full architecture diagrams, `.env` tables, security audit history, and module reference, see **[PROJECT_DOCUMENTATION.md](PROJECT_DOCUMENTATION.md)**.

## Reference Repos Synthesized
- **[TauricResearch/TradingAgents](https://github.com/TauricResearch/TradingAgents)** — Parallel Analyst Team → Bull vs. Bear debate → Synthesizer → Risk Officer.
- **[AI4Finance-Foundation/FinRobot](https://github.com/AI4Finance-Foundation/FinRobot)** — Deterministic Python tools compute verified numbers; LLM agents reason over them.
- **[virattt/ai-hedge-fund](https://github.com/virattt/ai-hedge-fund)** — Buffett / Graham / Lynch investor-lens rule checks encoded in tools & skills.
- **[atilaahmettaner/tradingmcp](https://github.com/atilaahmettaner/tradingmcp)** — Optional external TradingView `McpToolset` connector.
- **[IvanWng97/TradingAgents-Telegram](https://github.com/IvanWng97/TradingAgents-Telegram)** & **[IAmTomShaw/stock-tracker-agent](https://github.com/IAmTomShaw/stock-tracker-agent)** — Watchlist, Telegram, SMS, and webhook alerts with atomic SQLite cooldowns & daily caps.
- **[bolna-ai/bolna](https://github.com/bolna-ai/bolna)** & Twilio Voice — Outbound spoken briefing call agent (safe `dry_run` by default).
- **[kweinmeister/agentic-trading](https://github.com/kweinmeister/agentic-trading)** — Google ADK separation of signal generation vs. risk guardrails.

## Architecture (`stock_agent/`)
- **ADK Root App:** `stock_agent.agent:app` (`stock_market_coordinator`)
  - **Quick path tools:** `manage_watchlist`, `list_recent_alerts`, `send_alert`, `place_voice_call`
  - **Full pipeline (`stock_research_pipeline` — `SequentialAgent`):**
    1. `market_analyst_team` (`ParallelAgent`): `technical_tradingview_agent`, `fundamental_valuation_agent`, `news_sentiment_agent`, `quant_forecast_agent`
    2. `research_debate_team` (`ParallelAgent`): `bull_researcher` vs. `bear_researcher`
    3. `forecast_synthesizer_trader`: calibrated bias, probability, 1-sigma range, invalidation stop, escalation tier
    4. `risk_and_alert_officer`: audits escalation rules and dispatches alerts/calls safely
- **ADK Plugins (`stock_agent/plugins/`):**
  - `AuditAndTelemetryPlugin` — logs agent/tool timings, arguments, status, and errors to `data/audit.jsonl` (thread-safe, 5 MB rotated)
  - `RiskAndCompliancePlugin` — blocks live-order tools, validates/normalizes tickers, and caps LLM-inflated voice-call confidence against verified forecast output *(cooldowns & daily caps are enforced atomically in SQLite inside `alerts.py` / `calling.py`)*
- **ADK Skills (`stock_agent/skills/*/SKILL.md`):** Cached and loaded lazily via `SkillToolset` + `load_skill_from_dir`
  - `technical-tradingview` · `fundamental-valuation` · `news-sentiment-macro` · `forecast-and-risk`

## Installation & Quick Start

1. **Clone & install dependencies** (Python 3.11+):
   ```powershell
   uv venv .venv --python 3.11
   uv pip install --python .venv\Scripts\python.exe -e ".[dev]"
   ```
   *(Or use `python -m venv .venv` + `.venv\Scripts\pip install -e ".[dev]"`.)*
2. **Configure environment:**
   ```powershell
   Copy-Item .env.example .env
   ```
   Fill in `GOOGLE_API_KEY` from Google AI Studio (and `TRADINGVIEW_WEBHOOK_SECRET` + `API_AUTH_TOKEN` before exposing the server outside localhost). Never commit `.env`.
3. **Run tests:**
   ```powershell
   .venv\Scripts\python.exe -m pytest -v
   ```
4. **Interactive ADK Web UI** (recommended):
   ```powershell
   .venv\Scripts\adk.exe web .
   ```
   Select `stock_agent` and try: *"Analyze AAPL for the next 5 days"* or *"Analyze RELIANCE.NS and check if it warrants an alert"*.
5. **ADK CLI:**
   ```powershell
   .venv\Scripts\adk.exe run stock_agent
   ```
6. **FastAPI Server & TradingView Webhook Receiver:**
   ```powershell
   .venv\Scripts\uvicorn.exe stock_agent.server:api --host 0.0.0.0 --port 8000
   ```
   - `GET /health`
   - `GET /snapshot/AAPL?interval=1d&horizon_days=5` *(works even without `GOOGLE_API_KEY`)*
   - `POST /analyze` — body `{"ticker": "AAPL", "horizon_days": 5}` *(requires `X-API-Key` if `API_AUTH_TOKEN` is set)*
   - `POST /webhooks/tradingview` — body `{"ticker": "AAPL", "signal": "BUY", "price": 230.5, "interval": "1h"}` *(fail-closed: requires `X-Webhook-Secret` matching `TRADINGVIEW_WEBHOOK_SECRET` unless `ALLOW_INSECURE_LOCAL_DEV=true`)*
   - `GET /watchlist` · `POST /watchlist` · `GET /alerts` · `GET /predictions` *(protected by `X-API-Key` if `API_AUTH_TOKEN` is set)*
   - `GET /voice/twiml/{record_id}?sig=...` *(HMAC-signed TwiML from saved SQLite scripts)*

## Optional Upgrades
- **External TradingView MCP:**
  ```powershell
  uv pip install --python .venv\Scripts\python.exe -e ".[mcp]"
  ```
  Set `TRADINGVIEW_MCP_ENABLED=true` in `.env` (uses `atilaahmettaner/tradingmcp` via stdio or your `TRADINGVIEW_MCP_SSE_URL`).
- **Live Alerts & Calls:** Keep `ALLOW_LIVE_TELEGRAM=false`, `ALLOW_LIVE_SMS=false`, and `ALLOW_LIVE_CALLS=false` while testing (`dry_run` previews save to SQLite). Flip to `true` only after configuring credentials.
- **Stronger Forecast Models:** `stock_agent/tools/prediction.py` uses a purged walk-forward `Ridge` + `LogisticRegression` + `HistGradientBoostingClassifier` ensemble. Upgrade to Chronos/Qlib if you install heavier ML stacks.

## Security Notes Before Pushing to GitHub
- `.env`, `data/`, SQLite files (`*.db`, `*.db-wal`, `*.db-shm`), `*.jsonl`, `.adk/`, `.venv/`, caches, and OS/IDE files are ignored via `.gitignore`.
- Commit `.env.example` (placeholders only) — never real API keys, tokens, or phone numbers.
