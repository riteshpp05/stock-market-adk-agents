$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:SQLITE_DB_PATH = 'data/forward_paper.db'
$env:AUDIT_LOG_PATH = 'data/forward_audit.jsonl'
$env:ALLOW_LIVE_CALLS = 'false'
$env:ALLOW_LIVE_SMS = 'false'
$env:ALLOW_LIVE_TELEGRAM = 'false'
$env:SCANNER_ENABLED = 'true'
$env:SCANNER_UNIVERSES = 'core,watchlist,nifty50,nasdaq100,niftynext50,niftybank,nifty500,sp500,sectors'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
& .\.venv\Scripts\python.exe -B -m uvicorn stock_agent.server:api --host 127.0.0.1 --port 8743 --log-level warning
