<#
.SYNOPSIS
    Verify environment and start Smart Retail Inventory Detection locally on Windows.
#>
param(
    [string]$BindHost = "127.0.0.1",
    [int]$Port = 8000
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

$PythonExe = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $PythonExe)) {
    $PythonExe = "python"
}

Write-Host "[1/2] Verifying Python environment & model checkpoint..." -ForegroundColor Cyan
& $PythonExe scripts/verify_environment.py
if ($LASTEXITCODE -ne 0) {
    Write-Warning "Environment check flagged a missing dependency or checkpoint. Attempting startup anyway or review output above."
}

Write-Host "[2/2] Starting Retail Vision FastAPI server at http://${BindHost}:${Port} ..." -ForegroundColor Green
& $PythonExe scripts/run_backend.py --host $BindHost --port $Port
