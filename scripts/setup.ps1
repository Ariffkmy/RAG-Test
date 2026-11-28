# One-time setup for Windows (PowerShell):  powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\pip.exe install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
if (Get-Command ollama -ErrorAction SilentlyContinue) {
    ollama pull llama3.1:8b
    ollama pull nomic-embed-text
} else {
    Write-Host "Ollama not found - install it from https://ollama.com/download and re-run this script."
}
Write-Host "Done. Put your docs in .\knowledge, then: .\.venv\Scripts\activate; python -m mxrag ingest; streamlit run app.py"
