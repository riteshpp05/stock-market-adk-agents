# Stock Market Multi-Agent System (Google ADK)

A unified **Google Agent Development Kit (`google-adk` 2.x)** multi-agent stock research, TradingView analysis, news gathering, walk-forward forecasting, alerting, and voice-calling system.

> **Disclaimer:** Financial markets are stochastic — no AI agent can guarantee accurate stock predictions. Forecasts are experimental probabilistic signals for **research and education only**, not financial advice. Live brokerage order execution is blocked at the plugin level.

For full architecture diagrams, `.env` tables, security audit history, and module reference, see **[PROJECT_DOCUMENTATION.md](PROJECT_DOCUMENTATION.md)**.

## v0.9.0 paper research desk

### Active forward study

Use [the forward desk](http://127.0.0.1:8743/) for the isolated study. [Results and data limitations](reports/forward/REPORT.md) · [Review checklist](GOAL.md). The prior 8742 preview is separate. The process requires this computer to be awake and connected. No Windows startup service is installed. If the desk stops, resume from the project root with `.\start-paper.ps1`. Run only one copy. Existing positions and completed decisions persist in `data/forward_paper.db`. Failed jobs stay in the audit trail after a successful repair.

Run `.venv\Scripts\python.exe -B -m stock_agent.research.paper_review` to read progress without starting another scanner. It separates recovered failures from outstanding ones. A review date alone never authorizes live calls.

To reproduce the historical comparisons after preparing v0.3.3 and v0.3.4 inputs, run `python -m stock_agent.research.forward --download` followed by `python -m stock_agent.research.shadow`. Omit `--download` to reuse local histories. The additional Indian data uses the split-aware NSE repair from v0.3.3. The bundled event file covers only the next policy meetings. A local `data/events.json` replaces the bundled file.

### Smaller manual preview

Run from the project root after installing the project dependencies. Keep the server on loopback. The paper scanner works without a Gemini or telephone account.

```powershell
$env:ALLOW_LIVE_CALLS="false"
$env:SCANNER_UNIVERSES="watchlist,core"
.venv\Scripts\python.exe -m uvicorn stock_agent.server:api --host 127.0.0.1 --port 8742
```

Open [the dashboard](http://127.0.0.1:8742/). Enter the API key if configured, queue **core**, then select a completed stock. Ask about risk, exposure, historical results, entry, invalidation or catalysts. Speech depends on browser support and permissions. Answers come from the selected record. Refreshes occur every 30 seconds. Prices reflect completed sessions.

- The worker checks the watchlist and active holdings every five minutes while the server runs. Scheduled scans deduplicate per symbol and finalized exchange session. Use one worker. `SCANNER_ENABLED=false` disables scheduling while leaving manual and webhook processing available.
- Available groups are `core`, `watchlist`, `sectors`, `nifty50`, `niftynext50`, `niftybank`, `nifty500`, `sp500` and `nasdaq100`. Bundled constituents are snapshots from Nifty Indices, Wikipedia (S&P 500) and Nasdaq. Use for current screening only. Large lists can encounter provider throttling. Inspect failed jobs in the dashboard.
- For optional event vetoes, put an array such as `[{"ticker":"USD","date":"2027-01-15","title":"Example event"}]` in `data/events.json`. Replace the example with verified dates. Use USD, INR, a ticker or * for scope. Missing calendars leave scheduled risks unverified.
- USD 100,000 and INR 1,000,000 are separate simulated books. Limits include 0.5% stop risk per candidate, 2% aggregate stop risk, 10% per name, 25% per sector and daily/weekly loss limits of 2%/4%. Price gaps can exceed those budgets. The desk uses long-only paper entries. The model validation block separately prevents live calls.
- TradingView requests enqueue research with HTTP 202. A sender must support the secret header or use a trusted relay. For an authorized Bolna integration, configure a separate `BOLNA_CALLBACK_SECRET`. The read-only tool expects `POST /voice/bolna/ask`, header `X-Bolna-Secret` and JSON `{"scan_id":1,"question":"What is my exposure?"}`. Bind the ID to the call's user data. Keep the secret out of prompts. The callback defaults to disabled.

### Reproduce independent validation

Prepare the earlier benchmark data and v0.3.3 events below, then run `python -m stock_agent.research.release --download` to fetch missing Yahoo histories. Omit the flag to reuse cached files. Compare input hashes if providers revise data. [Independent report](reports/v034/REPORT.md) · [Roadmap and remaining checks](GOAL.md)

## v0.3.3 pooled research

[Validation report](reports/v033/REPORT.md) · [Scores](reports/v033/scores.csv). After preparing the v0.3.1 stock and benchmark snapshot, run these commands from the project root. The download command is only needed for missing inputs.

```powershell
uv pip install --python .venv\Scripts\python.exe -e ".[research]"
.venv\Scripts\python.exe -m stock_agent.research.universe
.venv\Scripts\python.exe -m stock_agent.research.learning
.venv\Scripts\python.exe -m stock_agent.research.model_checks
```

Models are fitted in memory for offline evaluation. The commands regenerate CSV and JSON artifacts, leaving the written interpretation and live model unchanged.

## v0.3.2 opening and exit experiments

See the [interactive comparison](reports/v032/index.html), [results and limitations](reports/v032/REPORT.md) and [experiment rules](reports/v032/PROTOCOL.md). The experimental strategies run offline. Live escalation thresholds are unchanged. The new paper entry check also applies to verified voice setups.

Run from the project root after preparing the v0.3.1 baseline below. Pick one command. The first uses the saved inputs and verifies all archived controls. The second rebuilds triggers and fetches missing sector data.

```powershell
.venv\Scripts\python.exe -m stock_agent.research.v032 --reuse-triggers
.venv\Scripts\python.exe -m stock_agent.research.v032 --download
```

Derived v0.3.2 CSV and HTML files are regenerated in `reports/v032`. The written report describes the original snapshot. Keep copies before replacing a run. Missing sector observations suppress relative-strength signals that depend on them. A weekday cutoff guards against expired calls. Special sessions and exchange holidays still require full calendar integration.

## v0.3.1 historical validation

Open the [four-stock report](reports/v031/REPORT.md) or [interactive comparison](reports/v031/index.html). The model did not beat its base-rate benchmark. Keep voice calls in dry run.

From the project root, run the following PowerShell commands. Use one research command per run.

```powershell
# Recalculate portfolios and verify the ledger using existing local signals and data
.venv\Scripts\python.exe -m stock_agent.research --reuse-signals
# Rebuild signals and reports from the local price snapshot
.venv\Scripts\python.exe -m stock_agent.research
# On a fresh checkout, fetch missing public inputs first and rebuild
.venv\Scripts\python.exe -m stock_agent.research --download
```

The raw snapshot lives in the ignored `data/v031` directory. Review source hashes before comparing runs. Downloads on another date may include vendor revisions. The CLI rewrites derived CSVs and the HTML comparison in `reports/v031`. The interpretation in REPORT.md and the narrative in the HTML template describe the pinned run. Review both if data or rules change. These research commands do not dispatch alerts or record live predictions.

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
  - **Quick path tools:** `manage_watchlist`, `list_recent_alerts`, `send_alert`
  - **Full pipeline (`stock_research_pipeline` — `SequentialAgent`):**
    1. `market_analyst_team` (`ParallelAgent`): `technical_tradingview_agent`, `fundamental_valuation_agent`, `news_sentiment_agent`, `quant_forecast_agent`
    2. `research_debate_team` (`ParallelAgent`): `bull_researcher` vs. `bear_researcher`
    3. `forecast_synthesizer_trader`: directional bias, probability, 1-sigma range, invalidation stop, escalation tier
    4. `risk_and_alert_officer`: audits escalation rules and dispatches alerts/calls safely
- **ADK Plugins (`stock_agent/plugins/`):**
  - `AuditAndTelemetryPlugin` — logs agent/tool timings, arguments, status, and errors to `data/audit.jsonl` (thread-safe, 5 MB rotated)
  - `RiskAndCompliancePlugin` — blocks live-order tools, validates/normalizes tickers, and rejects model-supplied voice evidence *(cooldowns & daily caps are enforced atomically in SQLite inside `alerts.py` / `calling.py`)*
- **ADK Skills (`stock_agent/skills/*/SKILL.md`):** Cached and loaded lazily via `SkillToolset` + `load_skill_from_dir`
  - `technical-tradingview` · `fundamental-valuation` · `news-sentiment-macro` · `forecast-and-risk`

## Research decision and paper tracking

The voice API is now `place_voice_call(ticker, provider="auto")`. Remove caller-supplied levels, summary and scores. The risk officer uses the verified setup from a fresh evaluation. Keep `ALLOW_LIVE_CALLS=false` during validation. Even dry runs require full evidence, at least 30 out-of-sample observations and the latest completed weekday. The weekday cutoff can suppress calls over holidays.

The default minimum probability is 0.62 and confluence is 85/100. These experimental filters do not establish calibration or profitability. Confluence and evidence coverage are distinct. A profitable timeout is a target miss.

`GET /predictions` separates directional forecasts from paper barrier outcomes. FastAPI reconciles pending records on startup and hourly. Repeated research on a symbol also scores its paper setups. Each voice reservation and journal row commit together before dispatch. A recorded setup is unique per ticker, session, strategy and side, including failed delivery attempts. Provider status is separate from paper performance.

New journal records check the first subsequent daily opening against the stored plan. They require a maximum 2% gap and 1.5 post-cost reward/risk using 5 bp per leg in the US or 17 bp in India. Missed entries appear separately and do not count toward the target-hit rate. Existing pre-v0.3.2 records retain their reference-close assumptions. Paper records do not represent broker fills.

When `API_AUTH_TOKEN` is set, include `X-API-Key` on `/snapshot/{ticker}` as it now persists research. See [GOAL.md](GOAL.md) for validation and rollout.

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
