# News agent sweep, for Windows Task Scheduler (pre-market and before the daily trading run).
# Writes theses and risk flags to the ledger only; it never places orders.
$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
New-Item -ItemType Directory -Force (Join-Path $repo "var") | Out-Null
$log = Join-Path $repo "var\agent_run.log"
"=== $(Get-Date -Format o) ===" | Out-File -Append -Encoding utf8 $log
& (Join-Path $repo ".venv\Scripts\python.exe") -m tradebot agent-run *>&1 |
    Out-File -Append -Encoding utf8 $log
exit $LASTEXITCODE
