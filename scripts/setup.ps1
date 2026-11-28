# One-time setup for Windows (PowerShell):  powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\pip.exe install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
Write-Host "`nChecking setup (downloads the ~70 MB embedding model once)..."
.\.venv\Scripts\python.exe -m mxrag doctor
Write-Host ""
.\.venv\Scripts\python.exe -m mxrag mcp-config
Write-Host "`nNext: put your Mendix docs / .mpr in .\knowledge, run '.\.venv\Scripts\python -m mxrag ingest',"
Write-Host "then '.\.venv\Scripts\python -m mxrag mcp-config --install' and restart the Claude desktop app."
