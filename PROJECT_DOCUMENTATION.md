# Stock Market Multi-Agent System (Google ADK) — Complete Documentation

> **Current build · v0.9.0 paper preview.** Read the [current operations guide](README.md#v090-paper-research-desk), [validation report](reports/v034/REPORT.md) and [acceptance checklist](GOAL.md). The architecture reference below describes the original v0.2.0 system. TradingView now queues paper scans and live voice delivery requires independent approval.
> **Framework:** Google Agent Development Kit (`google-adk==2.17.1`)  
> **Workspace:** `Stock market agent/`  
> **Status:** Safe & verified for local dry-run testing, live market/TradingView/news/forecast tool execution, and hardened FastAPI endpoints. Live Gemini LLM runs, Telegram/SMS/Voice delivery, and external MCP connections require credentials in `.env`.

> [!WARNING]
> **Disclaimer & Reality Check:** No AI agent can guarantee accurate stock predictions. Markets are noisy and non-stationary. Every forecast produced here is a **calibrated probabilistic research signal**, validated with purged walk-forward out-of-sample testing — **never guaranteed profit or financial advice**. Live brokerage order execution is hard-blocked inside `RiskAndCompliancePlugin`.

---

## 1. What Was Built (Summary)

You asked to combine multiple stock-market capabilities — **TradingView analysis, news gathering, stock price prediction, alerting, and voice calling** — into one unified **Google ADK** multi-agent system using existing open-source repos as references, complete with **tools, MCP connector, plugins, skills, safety guardrails, and tests**.

This project implements:
1. **Multi-agent Google ADK hierarchy** (`stock_agent/agent.py`) running 4 parallel analysts → parallel Bull vs. Bear debate → calibrated synthesis trader → risk & escalation officer.
2. **Deterministic Python tools** (`stock_agent/tools/`) for live US, Indian (NSE/BSE), and Crypto market data, TradingView live consensus + local TA fallback, news + dampened sentiment, purged walk-forward ML forecasting + backtesting, SQLite watchlist/alerts/predictions, Telegram/SMS/webhook alerts, and Twilio/Bolna voice calls.
3. **Optional TradingView MCP connector** (`McpToolset` in `stock_agent/tools/mcp_connectors.py`) supporting stdio (`atilaahmettaner/tradingmcp`) or SSE.
4. **Global ADK Plugins** (`stock_agent/plugins/`) for rotated JSONL audit logging and safety guardrails (live-order block, ticker validation, voice-call evidence validation).
5. **Progressive-disclosure ADK Skills** (`stock_agent/skills/*/SKILL.md`) loaded lazily via `SkillToolset` + `load_skill_from_dir`.
6. **Hardened FastAPI Gateway** (`stock_agent/server.py`) with fail-closed TradingView webhooks, optional `X-API-Key` auth, HMAC-signed TwiML endpoint, non-blocking worker threads, and automatic ADK session cleanup.
7. **Automated Security & Unit Test Suite** (`tests/test_suite.py`) verifying every core path, race condition, edge case, and API guard.

---

## 2. Reference Repositories Synthesized

No single GitHub repo included all requested features together, so we combined the strongest patterns from each verified open-source project into one Google ADK architecture:

| Capability | Reference Repo(s) | How It Was Used Here |
| :--- | :--- | :--- |
| **Multi-agent trading floor** | [TauricResearch/TradingAgents](https://github.com/TauricResearch/TradingAgents) | Parallel Analyst Team → Bull vs. Bear debate → Synthesizer → Risk Officer |
| **Verifiable financial computation** | [AI4Finance-Foundation/FinRobot](https://github.com/AI4Finance-Foundation/FinRobot) | Deterministic Python tools compute exact ratios/indicators; LLMs reason over verified numbers |
| **Investor persona rules** | [virattt/ai-hedge-fund](https://github.com/virattt/ai-hedge-fund) | Buffett (quality), Graham (value), and Lynch (growth) checklists encoded in `get_fundamentals` & skill |
| **TradingView MCP integration** | [atilaahmettaner/tradingmcp](https://github.com/atilaahmettaner/tradingmcp), [bottradingnet/tradingview-mcp](https://github.com/bottradingnet/tradingview-mcp), [bidouilles/mcp-tradingview-server](https://github.com/bidouilles/mcp-tradingview-server) | Optional `McpToolset` connector (defaults to `tradingmcp`) + built-in `tradingview-ta` live ratings |
| **Forecasting references** | [microsoft/qlib](https://github.com/microsoft/qlib), [amazon-science/chronos-forecasting](https://github.com/amazon-science/chronos-forecasting), [AI4Finance-Foundation/FinGPT](https://github.com/AI4Finance-Foundation/FinGPT) | Baseline purged walk-forward ensemble (`Ridge` + `LogisticRegression` + `HistGradientBoostingClassifier`) with upgrade note for Chronos/Qlib |
| **Telegram & SMS alerting** | [IvanWng97/TradingAgents-Telegram](https://github.com/IvanWng97/TradingAgents-Telegram), [IAmTomShaw/stock-tracker-agent](https://github.com/IAmTomShaw/stock-tracker-agent) | SQLite watchlist, Telegram Bot API, Twilio SMS, webhook alerts, atomic cooldown & daily caps |
| **Voice calling agent** | [bolna-ai/bolna](https://github.com/bolna-ai/bolna) | Outbound voice briefing via Bolna AI REST API or Twilio Voice (XML-escaped TwiML) |
| **Google ADK patterns** | [kweinmeister/agentic-trading](https://github.com/kweinmeister/agentic-trading), [WilliamDenniss/agent-examples](https://github.com/WilliamDenniss/agent-examples), [google/adk-recipes](https://github.com/google/adk-recipes) | Standard ADK `App` discovery (`root_agent`), separation of signal vs. risk agent, clean tool schemas |

---

## 3. Architecture & Data Flow

```mermaid
flowchart TD
    T1["User Chat (adk web / adk run)"] --> COORD["stock_market_coordinator (LlmAgent)"]
    T2["FastAPI POST /analyze"] --> COORD
    T3["TradingView POST /webhooks/tradingview"] --> COORD

    COORD -->|"Watchlist / History / Manual test"| QUICK["manage_watchlist / list_recent_alerts / send_alert"]
    COORD -->|"Full Analysis"| PIPE["stock_research_pipeline (SequentialAgent)"]

    subgraph P1["Stage 1: market_analyst_team (ParallelAgent)"]
        A1["technical_tradingview_agent (TA + TV MCP)"]
        A2["fundamental_valuation_agent (Buffett/Graham/Lynch)"]
        A3["news_sentiment_agent (Yahoo + RSS + Marketaux)"]
        A4["quant_forecast_agent (Walk-Forward ML + Backtest)"]
    end

    subgraph P2["Stage 2: research_debate_team (ParallelAgent)"]
        B1["bull_researcher"]
        B2["bear_researcher"]
    end

    PIPE --> P1
    P1 --> P2
    P2 --> SYN["Stage 3: forecast_synthesizer_trader"]
    SYN --> RISK["Stage 4: risk_and_alert_officer"]

    RISK -->|"MEDIUM (0.60-0.71)"| ALERT["send_alert (Telegram + Webhook)"]
    RISK -->|"HIGH (verified setup)"| ESC["send_alert (TG + SMS + Webhook) + place_voice_call (Twilio / Bolna)"]

    PLUG["Global ADK Plugins: AuditAndTelemetryPlugin + RiskAndCompliancePlugin"] -.->|"Observe & Guard"| COORD
    DB[("SQLite WAL: alerts, watchlist, predictions")] --- ALERT
    DB --- ESC
    LOG[("data/audit.jsonl (5 MB rotated)")] --- PLUG
```

### Session State Flow (`output_key` contracts)
1. `market_analyst_team` writes: `technical_report`, `fundamental_report`, `news_report`, `quant_report`.
2. `research_debate_team` reads all 4 reports and writes: `bull_case`, `bear_case`.
3. `forecast_synthesizer_trader` reads all 6 keys and writes: `final_decision`.
4. `risk_and_alert_officer` reads `final_decision`, audits escalation rules, calls `send_alert` / `place_voice_call` if warranted, and writes: `risk_and_alert_summary`.

> **ADK 2.17.1 note:** `ParallelAgent` and `SequentialAgent` emit a `DeprecationWarning` favoring `Workflow`, which currently notes *"Workflow cannot yet be used as an LlmAgent sub-agent."* Keeping them is required for `stock_research_pipeline` inside `root_agent.sub_agents` in ADK `2.17.1`.

---

## 4. Complete Project Structure

```text
Stock market agent/
├── pyproject.toml                   # Version 0.2.0, pinned dependency ranges, pytest config
├── .env.example                     # Safe template for API keys, auth, MCP, live flags, caps
├── .gitignore                       # Ignores .venv, .env, data/, *.db, *.jsonl, .adk
├── README.md                        # Short quick-start guide
├── PROJECT_DOCUMENTATION.md         # This complete reference document
├── stock_agent/
│   ├── __init__.py                  # Exports app, build_app, root_agent for ADK discovery
│   ├── config.py                    # load_dotenv() + Pydantic Settings + secret helpers
│   ├── agent.py                     # Multi-agent ADK graph, cached SkillToolset, App(plugins=...)
│   ├── server.py                    # Hardened FastAPI server & TradingView webhook receiver
│   ├── tools/
│   │   ├── __init__.py              # Public tool exports
│   │   ├── market_data.py           # Ticker validation, TV mapping, 60s TTL cache, shared TA frame, fundamentals
│   │   ├── tradingview.py           # Live tradingview-ta consensus + shared local TA fallback
│   │   ├── news.py                  # yfinance + timed Google News RSS + Marketaux + dampened sentiment
│   │   ├── prediction.py            # Purged walk-forward ML ensemble + SMA20/50+RSI backtest
│   │   ├── alerts.py                # SQLite WAL, atomic reserve/finalize guards, Telegram/SMS/Webhook, predictions log
│   │   ├── calling.py               # Twilio Voice (signed TwiML) + Bolna AI outbound call agent
│   │   └── mcp_connectors.py        # Optional TradingView McpToolset (stdio or SSE)
│   ├── plugins/
│   │   ├── __init__.py
│   │   ├── audit.py                 # AuditAndTelemetryPlugin (locked, 5 MB rotated JSONL, leak-free)
│   │   └── guardrails.py            # RiskAndCompliancePlugin (live-order block, ticker check, call evidence validation)
│   └── skills/
│       ├── technical-tradingview/SKILL.md
│       ├── fundamental-valuation/SKILL.md
│       ├── news-sentiment-macro/SKILL.md
│       └── forecast-and-risk/SKILL.md
└── tests/
    └── test_suite.py                # 10 unit, concurrency, security, ADK graph, and API tests
```

---

## 5. Module Reference

### 5.1 Tools (`stock_agent/tools/`)
- **`market_data.py`**
  - `normalize_ticker(ticker)` — uppercases and validates against `^[A-Z0-9^][A-Z0-9.\-=]{0,19}$` (supports US like `AAPL`, India NSE `RELIANCE.NS`, BSE `TCS.BO`, Crypto `BTC-USD`, Indices `^NSEI`).
  - `infer_tradingview_mapping(ticker, info)` — maps `.NS` → `(SYM, NSE, india)`, `.BO` → `(SYM, BSE, india)`, `-USD` → `(SYMUSDT, BINANCE, crypto)`, US → `NASDAQ`/`NYSE`.
  - `fetch_ticker_info(ticker)` & `fetch_history_df(ticker, period, interval)` — thread-safe 60-second TTL cache cutting duplicate Yahoo calls by ~75%.
  - `compute_indicator_frame(df)` — single shared calculation for EMA-12/20/26, SMA-10/20/50/200, MACD/signal/hist, RSI-14 (flat bar = `50.0`, pure-up = `100.0`), Bollinger Bands/%B, and ATR-14/%.
  - `get_stock_snapshot(ticker)` — price, 1d/5d/21d/63d returns, 52w range, volume ratio vs. 20d avg, beta, market cap.
  - `get_fundamentals(ticker)` — valuation, profitability, growth, debt, FCF, analyst target, all percentage metrics explicitly labeled `_pct` (e.g. `dividend_yield_pct: 0.31` = `0.31%`), plus deterministic Buffett/Graham/Lynch checks. Skips cleanly for crypto/indices/currencies.
- **`tradingview.py`**
  - `get_tradingview_analysis(ticker, interval)` — fetches live `tradingview-ta` summary, oscillators, and moving averages (tries alternate US exchange `NASDAQ`/`NYSE` automatically), always paired with local pandas indicators as fallback/verification.
- **`news.py`**
  - `fetch_stock_news(ticker, max_items)` — merges `yfinance` news (supports nested `content` and legacy flat schemas), Google News RSS fetched via `httpx.get(..., timeout=8.0)` → `feedparser.parse(resp.content)`, and optional Marketaux API.
  - `score_headline_sentiment(text)` — negation-aware finance lexicon score (`-1.0` to `+1.0`).
  - `aggregate_sentiment(scores)` — shrinks toward zero (`sum(non_zero) / (len(non_zero) + 3)`) so 1–2 hits don't falsely output `1.0`.
  - `detect_catalysts(text)` — tags `earnings`, `guidance`, `analyst`, `m_and_a`, `regulatory`, `macro`, `capital_return`.
  - Includes `untrusted_content_warning` and `scored_article_count`.
- **`prediction.py`**
  - `forecast_stock_price(ticker, horizon_days, period)` / `forecast_stock_df(df, ...)` — strictly backward-looking 15-feature dataset, purged expanding walk-forward validation (gap = `horizon_days` to prevent label leakage), ensemble of `Ridge` + `LogisticRegression` + `HistGradientBoostingClassifier`. Outputs `direction_bias`, `probability_up`, `predicted_return_pct`, `price_range` (`low_1sigma`, `base`, `high_1sigma`), `calibrated_confidence`, and OOS metrics (`directional_accuracy`, `majority_baseline_accuracy`, `brier_score`, `mae_return_pct`, `oos_sample_count`, `predictability_flag`). Handles flat/degenerate series cleanly with finite JSON numbers.
  - `backtest_sma_rsi_strategy(ticker, period)` — next-bar shifted (no look-ahead) SMA20/SMA50 + RSI<70 backtest assuming 10 bps fee per turnover vs. Buy & Hold.
- **`alerts.py`**
  - SQLite (`WAL` mode + `busy_timeout=10000` + `contextlib.closing` + one-time schema init per DB path) with 3 tables:
    - `alerts` (with `alert_group_id` so 1 multi-channel `auto` alert counts as **1** toward `MAX_DAILY_ALERTS`)
    - `watchlist`
    - `predictions` (logs forecasts and tracks live hit rate via `save_prediction`, `score_due_predictions`, `list_predictions_with_stats`)
  - Atomic `reserve_event` (`BEGIN IMMEDIATE` transaction) + `finalize_event` prevent double-alert/double-call races and enforce cooldown/caps even on direct Python calls.
  - `send_alert(ticker, message, severity, channel, confidence)` — routes `medium` → `telegram` + `webhook`, `high` → `telegram` + `sms` + `webhook`, `low` → `log`. Defaults to safe `dry_run`.
  - `sign_twiml_id` / `verify_twiml_signature` — HMAC-SHA256 signing for Twilio TwiML retrieval.
  - `manage_watchlist(action, ticker, notes)` — catches invalid tickers cleanly (returns error dict instead of throwing).
- **`calling.py`**
  - `place_voice_call(ticker, provider="auto")` — recomputes the setup and enforces probability, completeness, confluence, benchmark, regime, reward/risk, sample count, atomic journal reservation, cooldown, and `MAX_DAILY_CALLS`. Auto-selects **Bolna AI** if `BOLNA_API_KEY` + `BOLNA_AGENT_ID` are set, otherwise **Twilio Voice**. Uses signed `/voice/twiml/{record_id}?sig=...` when `PUBLIC_WEBHOOK_BASE_URL` and signing secret are configured; otherwise inline XML-escaped TwiML. Defaults to `dry_run`.
- **`mcp_connectors.py`**
  - `build_tradingview_mcp_toolset()` — returns `McpToolset` via SSE or stdio when `TRADINGVIEW_MCP_ENABLED=true` and `google-adk[mcp]` / `mcp` are installed; safely returns `None` otherwise.

### 5.2 ADK Plugins (`stock_agent/plugins/`)
- **`AuditAndTelemetryPlugin`** — thread-safe, 5 MB rotated JSONL writer (`data/audit.jsonl` → `audit.jsonl.1`), keyed by `(invocation_id, function_call_id, tool_name)`, records `agent_start`/`end`/`error`, `tool_start`/`end`/`error`, `model_error`, and pops timing entries cleanly on errors (zero memory leak).
- **`RiskAndCompliancePlugin`** — hard-blocks any tool matching live-order keywords (`place_order`, `execute_trade`, `submit_order`, `buy_stock`, `sell_stock`), validates/normalizes `ticker` arguments, and rejects caller-supplied voice evidence. See `tools/decision_engine.py` and the README for eligibility and paper tracking.

### 5.3 ADK Skills (`stock_agent/skills/*/SKILL.md`)
Cached via `@lru_cache(maxsize=8)` and loaded lazily by `SkillToolset`:
- `technical-tradingview` — confluence rules (3+ aligned signals), overbought/oversold caution, numeric levels, fallback disclosure.
- `fundamental-valuation` — Buffett/Graham/Lynch checks, exact metrics only, non-equity handling, red flags.
- `news-sentiment-macro` — catalyst vs. noise filtering, recency weighting, balanced reporting, no fabrication.
- `forecast-and-risk` — honest probabilistic framing, penalizing near-random OOS accuracy, ATR stop distance, escalation matrix (`NONE` / `MEDIUM` / `HIGH`).

---

## 6. `.env` Parameters & Safety Switches

Copy `.env.example` to `.env` before running LLM or live integrations:

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `GOOGLE_API_KEY` | *(empty)* | Gemini API key from Google AI Studio (exported to `os.environ` by `config.py`) |
| `GOOGLE_GENAI_USE_VERTEXAI` | `FALSE` | Set `TRUE` to use Vertex AI instead of AI Studio key |
| `ADK_ANALYST_MODEL` | `gemini-2.5-flash` | Model for the 4 parallel analyst agents |
| `ADK_SYNTHESIS_MODEL` | `gemini-2.5-flash` | Model for Bull/Bear debate, synthesizer, risk officer, and coordinator |
| `TRADINGVIEW_MCP_ENABLED` | `false` | Enable optional external TradingView MCP (`McpToolset`) |
| `TRADINGVIEW_MCP_COMMAND` | `uvx` | Stdio MCP launcher command |
| `TRADINGVIEW_MCP_ARGS` | `--from,git+https://github.com/atilaahmettaner/tradingmcp,tradingmcp` | Comma-separated stdio MCP args |
| `TRADINGVIEW_MCP_SSE_URL` | *(empty)* | Use SSE MCP server URL instead of stdio |
| `MARKETAUX_API_KEY` | *(empty)* | Optional extra news source |
| `TELEGRAM_BOT_TOKEN` / `TELEGRAM_CHAT_ID` | *(empty)* | Telegram Bot alert credentials |
| `TWILIO_ACCOUNT_SID` / `TWILIO_AUTH_TOKEN` | *(empty)* | Twilio credentials for SMS & Voice |
| `TWILIO_FROM_NUMBER` / `TWILIO_TO_NUMBER` | *(empty)* | Verified Twilio sender & recipient phone numbers |
| `PUBLIC_WEBHOOK_BASE_URL` | *(empty)* | Public HTTPS base URL so Twilio can fetch signed `/voice/twiml/{record_id}` |
| `BOLNA_API_KEY` / `BOLNA_AGENT_ID` | *(empty)* | Bolna AI conversational calling agent (preferred automatically when set) |
| `ALERT_WEBHOOK_URL` | *(empty)* | Generic JSON webhook (Slack/Discord/custom) |
| `TRADINGVIEW_WEBHOOK_SECRET` | *(empty)* | **Required** for `POST /webhooks/tradingview` unless `ALLOW_INSECURE_LOCAL_DEV=true` |
| `API_AUTH_TOKEN` | *(empty)* | If set, requires `X-API-Key` header on `/analyze`, `/watchlist`, `/alerts`, `/predictions` |
| `TWIML_SIGNING_SECRET` | *(empty)* | HMAC secret for TwiML URLs (falls back to `TRADINGVIEW_WEBHOOK_SECRET`, then `API_AUTH_TOKEN`) |
| `ALLOW_INSECURE_LOCAL_DEV` | `false` | Keep `false` anywhere reachable outside localhost |
| `ALLOW_LIVE_TELEGRAM` | `false` | Must be `true` to send real Telegram messages |
| `ALLOW_LIVE_SMS` | `false` | Must be `true` to send real Twilio SMS |
| `ALLOW_LIVE_CALLS` | `false` | Must be `true` to place real Twilio/Bolna phone calls |
| `MIN_CALL_CONFIDENCE` | `0.62` | Minimum estimated target-first probability |
| `MIN_CALL_CONFLUENCE` | `85` | Minimum fixed checklist score |
| `MIN_ALERT_COOLDOWN_SECONDS` | `900` | Per-ticker cooldown (15 minutes) preventing repeat alert/call spam |
| `MAX_DAILY_ALERTS` | `30` | Max live unique alert groups per UTC day |
| `MAX_DAILY_CALLS` | `5` | Max live voice calls per UTC day |
| `SQLITE_DB_PATH` | `data/stock_agent.db` | SQLite storage path |
| `AUDIT_LOG_PATH` | `data/audit.jsonl` | JSONL audit log path |

---

## 7. How to Operate (Step-by-Step)

### Setup Once
```powershell
Copy-Item .env.example .env
# Edit .env and add GOOGLE_API_KEY (plus webhook/API secrets if exposing publicly)
```

### Mode A — Zero-Key Live Data Server (Works Immediately)
```powershell
.venv\Scripts\uvicorn.exe stock_agent.server:api --port 8000
```
- `GET http://127.0.0.1:8000/health` — shows active config flags
- `GET http://127.0.0.1:8000/snapshot/AAPL?interval=1d&horizon_days=5` — US stock live snapshot, TradingView, fundamentals, news, forecast
- `GET http://127.0.0.1:8000/snapshot/RELIANCE.NS?interval=1d&horizon_days=5` — NSE India stock
- `GET http://127.0.0.1:8000/alerts` — inspect dry-run / sent alerts & calls
- `GET http://127.0.0.1:8000/predictions` — inspect saved predictions & live hit rate

### Mode B — Interactive Google ADK Web UI
```powershell
.venv\Scripts\adk.exe web .
```
Open the local URL printed in the terminal, select `stock_agent`, and chat:
- *"Analyze AAPL for the next 5 days"*
- *"Add RELIANCE.NS and NVDA to my watchlist"*
- *"Analyze TCS.NS and trigger a dry-run alert"*
- *"Show my recent alerts"*

### Mode C — ADK Terminal CLI
```powershell
.venv\Scripts\adk.exe run stock_agent
```

### Mode D — Automated TradingView Webhooks
Start FastAPI on a public HTTPS endpoint (via ngrok, Cloudflare Tunnel, or cloud deploy) with `TRADINGVIEW_WEBHOOK_SECRET` and `API_AUTH_TOKEN` set in `.env`:
```powershell
.venv\Scripts\uvicorn.exe stock_agent.server:api --host 0.0.0.0 --port 8000
```
Configure TradingView Alert Webhook:
- **URL:** `https://<your-host>/webhooks/tradingview`
- **Header:** `X-Webhook-Secret: <TRADINGVIEW_WEBHOOK_SECRET>`
- **Body:**
  ```json
  {"ticker": "AAPL", "signal": "BUY", "price": 343.76, "interval": "1h", "message": "EMA crossover"}
  ```
The webhook message is fenced inside `<untrusted_webhook_data>` tags, verified independently by the full multi-agent pipeline, and escalated only if thresholds and guardrails pass.

### FastAPI Endpoints Summary
| Method & Path | Auth | Purpose |
| :--- | :--- | :--- |
| `GET /health` | None | Status & feature flags |
| `GET /snapshot/{ticker}` | X-API-Key when configured | Deterministic tools (runs in threadpool, no LLM key needed) |
| `POST /analyze` | `X-API-Key` *(if configured)* | Full Google ADK multi-agent analysis |
| `POST /webhooks/tradingview` | `X-Webhook-Secret` *(fail-closed)* | TradingView trigger → ADK pipeline |
| `GET /watchlist` / `POST /watchlist` | `X-API-Key` *(if configured)* | Manage persistent SQLite watchlist (`400` on invalid ticker) |
| `GET /alerts` | `X-API-Key` *(if configured)* | Recent alert & voice call records |
| `GET /predictions` | `X-API-Key` *(if configured)* | Logged predictions & live hit-rate stats |
| `GET /voice/twiml/{record_id}?sig=...` | HMAC-SHA256 `sig` | Serves stored voice-call TwiML XML (no arbitrary text reflection) |

### Optional External TradingView MCP
```powershell
uv pip install --python .venv\Scripts\python.exe "google-adk[mcp]" mcp
```
Then set `TRADINGVIEW_MCP_ENABLED=true` in `.env`.

---

## 8. Security & Reliability Audit — All Fixes Applied (Items 1–18)

After building `v0.1.0`, we ran a full senior-engineer audit (`ponytail-audit`) and fixed **18 findings** in `v0.2.0`:

| # | Issue Found | Fix Applied |
| :---: | :--- | :--- |
| 1 | Open webhooks when secret blank; unauthenticated endpoints & TwiML reflection | Fail-closed `/webhooks/tradingview` (503), optional `X-API-Key` (`API_AUTH_TOKEN`), HMAC-signed `/voice/twiml/{record_id}` from SQLite |
| 2 | Check-then-send race & direct-call bypass on cooldown/daily cap; multi-channel alert counted 3× | Atomic `BEGIN IMMEDIATE` `reserve_event` + `finalize_event` inside `alerts.py`/`calling.py`; `COUNT(DISTINCT alert_group_id)` |
| 3 | Prompt injection via news headlines, webhook `message`, and LLM-inflated call confidence | `<untrusted_webhook_data>` fencing + untrusted-data prompt rules + `RiskAndCompliancePlugin` rejects caller-supplied probabilities |
| 4 | `uvicorn` didn't export `.env` `GOOGLE_API_KEY` to `os.environ` | Added `load_dotenv(override=False)` in `config.py` |
| 5 | SQLite connection leaks & lock contention | `contextlib.closing`, `PRAGMA journal_mode=WAL`, `busy_timeout=10000`, one-time schema init |
| 6 | Blocking sync calls inside `async def` froze FastAPI event loop | Converted `deterministic_snapshot` & sync DB routes to `def` (threadpool) |
| 7 | Google News RSS (`feedparser.parse(url)`) had no timeout | Fetch via `httpx.get(..., timeout=8.0)` → `feedparser.parse(resp.content)` |
| 8 | Invalid ticker crashed `POST /watchlist` with HTTP 500 | Caught `ValueError` in `manage_watchlist` → clean HTTP `400` |
| 9 | Flat-stock `RSI=100` bug & potential `NaN` forecast JSON crash | Per-bar RSI guard (`flat → 50.0`), degenerate series handler, `_finite_or` checks |
| 10 | Duplicate `.info` and `yf.download` calls (4× per run) | Shared thread-safe 60s TTL caches in `market_data.py` |
| 11 | Unbounded session RAM, `_tool_starts` leak on error, unlocked JSONL | `delete_session` in `finally:`, error-callback pops, `threading.Lock` + 5 MB rotation |
| 12 | Small-sample news sentiment read `1.0` from 1–2 hits | Shrinkage `sum(scores) / (len(scores) + 3)` + `scored_article_count` |
| 13 | Mixed decimal vs. percentage units in fundamentals | Explicit `_pct` keys + `units_note` |
| 14 | Missing tests on races, caps, auth, mocks, backtest, flat series | Expanded `tests/test_suite.py` from 7 to 10 comprehensive tests |
| 15 | Duplicated indicator math between `tradingview.py` & `prediction.py` | Shared `compute_indicator_frame` in `market_data.py` |
| 16 | Unpinned dependency ranges | Pinned major/minor ranges in `pyproject.toml` |
| 17 | `SkillToolset` reloaded `SKILL.md` from disk 5× | Added `@lru_cache(maxsize=8)` on `_load_skill_toolset` |
| 18 | No live prediction hit-rate tracking | Added `predictions` SQLite table + `save_prediction`, `score_due_predictions`, `GET /predictions` |

---

## 9. Verified Test & Live Smoke Evidence

- **Test Suite:** `.venv\Scripts\python.exe -m pytest -v` → **`10 passed, 3 warnings in 16.41s`**
  - Covers ticker validation & mapping, local TA + purged walk-forward forecast + flat-stock `RSI=50` & finite JSON, SMA/RSI backtest, RSS timeout + sentiment dampening, concurrent 5-thread cooldown race (only 1 allowed), `alert_group_id` daily cap counting, Bolna/Twilio mocked calls, prediction persistence & scoring, plugin error cleanup & voice input validation, ADK graph & `{state_key}` contract check, MCP disabled fallback, fail-closed webhook auth, `API_AUTH_TOKEN`, invalid watchlist `400`, and signed TwiML (`200`/`403`/`404`).
  - Only warnings: 3 expected `google-adk 2.17.1` `ParallelAgent`/`SequentialAgent` deprecation warnings.
- **Live Tool Smoke Checks (zero LLM key required):**
  - `AAPL` (`v0.2.0`, 5 tools combined in `10.26s`): price `343.76 USD`, `dividend_yield_pct: 0.31`, `return_on_equity_pct: 142.26`, TradingView `BUY` (`13` buy / `3` sell / `10` neutral), local `RSI: 51.0108`, news `5` items (`scored: 2`, dampened sentiment `0.4` vs. `1.0` before), forecast `BULLISH` (`conf: 0.49`, OOS `NEAR_RANDOM`).
  - `RELIANCE.NS` (`v0.1.0` baseline check): price `1221.0 INR`, TradingView `STRONG_SELL` (`1` buy / `16` sell / `9` neutral), local `BEARISH`, fundamentals `0.6` (`NEUTRAL`), news `5` items (`yfinance` + `google_news_rss`), forecast `BEARISH` (`prob_up: 0.415`, OOS accuracy `0.467` → `NEAR_RANDOM`).

---

## 10. Current Limits & Next Upgrades (Items 19–20)

### Not Yet Tested (Requires Your Credentials)
- Live Gemini LLM multi-agent runs through `adk web`, `adk run`, or `POST /analyze` (needs `GOOGLE_API_KEY`).
- Live delivery to Telegram, Twilio SMS, Twilio Voice, or Bolna AI (needs provider credentials + flipping `ALLOW_LIVE_*=true`).
- External `McpToolset` subprocess connection (`TRADINGVIEW_MCP_ENABLED=true`).

### Recommended Future Upgrades
- **Item 19 — Background Watchlist Scheduler:** Poll watchlist tickers automatically only during market hours (NSE `09:15–15:30 IST`, US `09:30–16:00 ET`), triggering the full ADK pipeline only on threshold moves (e.g., `>= 2%`) to save Gemini quota.
- **Item 20 — Stronger Forecasting Models:** Replace/augment the `Ridge` + `LogisticRegression` + `HistGradientBoostingClassifier` baseline in `stock_agent/tools/prediction.py` with a pretrained time-series model (e.g., [Chronos](https://github.com/amazon-science/chronos-forecasting)) or richer cross-sectional/earnings features (e.g., [Qlib](https://github.com/microsoft/qlib)), and only trust it where out-of-sample Brier score and directional accuracy beat the majority baseline.
- **Prediction Auto-Logging:** Wire `save_prediction` + periodic `score_due_predictions` once you start running scheduled scans so `GET /predictions` accumulates real live accuracy automatically.
