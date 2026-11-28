# Daily paper-trading run, for Windows Task Scheduler.
# Runs from the repo root so .env and var/ resolve, and appends output to var/daily_run.log.
$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
New-Item -ItemType Directory -Force (Join-Path $repo "var") | Out-Null
$log = Join-Path $repo "var\daily_run.log"
"=== $(Get-Date -Format o) ===" | Out-File -Append -Encoding utf8 $log
& (Join-Path $repo ".venv\Scripts\python.exe") -m tradebot daily-run --broker alpaca *>&1 |
    Out-File -Append -Encoding utf8 $log
exit $LASTEXITCODE
