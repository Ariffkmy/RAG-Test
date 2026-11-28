#!/usr/bin/env bash
# One-time setup for macOS / Linux.
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
[ -f .env ] || cp .env.example .env
echo
echo "Checking setup (downloads the ~70 MB embedding model once)..."
python -m mxrag doctor || true
echo
python -m mxrag mcp-config
echo
echo "Next: put your Mendix docs / .mpr in ./knowledge, run 'python -m mxrag ingest',"
echo "then 'python -m mxrag mcp-config --install' and restart the Claude desktop app."
